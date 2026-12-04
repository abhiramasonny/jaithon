#: The planning pipeline behind move_group: a `MotionPlanRequest` checked like MoveIt's request adapters, goal
#: constraints turned into a goal state (joint values directly, poses through collision-aware IK), the planner,
#: OMPL-style simplification and interpolation, and TOTG timing.
from std.random import Random
from std.time import monotonic_ns
from jairos.msg.moveit_msgs import MotionPlanRequest, MoveItErrorCodes, Constraints
from jairos.msg.geometry_msgs import Pose
from .model import JointModelGroup
from .state import RobotState
from .ik import IKSolver
from .planning_scene import PlanningScene, pose_to_12, mul_12
from .planning import GroupSpace, RRTConnect, PRMstar, PathSimplifier, interpolate_path
from .optimize import CHOMP, STOMP
from .trajectory import RobotTrajectory

#: What the pipeline returns: a MoveIt error code, the start state, the timed trajectory and the planning time.
pub class PlanResponse {
    pub var error_code: int
    pub var message: str
    pub var start_state: RobotState?
    pub var trajectory: RobotTrajectory?
    pub var planning_time: float

    pub fn init(self, error_code: int, message: str = "") {
        self.error_code = error_code
        self.message = message
        self.start_state = null
        self.trajectory = null
        self.planning_time = 0.0
    }
}

#: The pose a position and orientation constraint pair asks of `link`: the region's first primitive pose
#: (in the constraint frame) and the orientation, as a 12-float pose in the model frame; null without both.
pub fn constraint_pose(
    scene: PlanningScene,
    c: Constraints,
    state: RobotState
) -> (str, list[float])? {
    if c.position_constraints.is_empty() or c.orientation_constraints.is_empty() { return null }
    let pc = c.position_constraints[0]
    let oc = c.orientation_constraints[0]
    if pc.constraint_region.primitive_poses.is_empty() { return null }
    let p = pc.constraint_region.primitive_poses[0].position
    let pframe = scene.frame_transform(pc.header.frame_id, state)
    let oframe = scene.frame_transform(oc.header.frame_id, state)
    let rot = mul_12(oframe, pose_to_12(Pose(orientation: oc.orientation)))
    let pos = mul_12(pframe, pose_to_12(Pose(position: p)))
    var target = rot
    target[3] = pos[3]
    target[7] = pos[7]
    target[11] = pos[11]
    let off = pc.target_point_offset
    target[3] -= target[0] * off.x + target[1] * off.y + target[2] * off.z
    target[7] -= target[4] * off.x + target[5] * off.y + target[6] * off.z
    target[11] -= target[8] * off.x + target[9] * off.y + target[10] * off.z
    return (pc.link_name, target)
}

#: Collision-free IK for `group` putting `link` at `target`: seeded from `seed`, then random restarts until
#: `timeout` seconds pass. Null when nothing valid is found.
pub fn solve_ik(
    scene: PlanningScene,
    group: JointModelGroup,
    link: str,
    target: list[float],
    seed: RobotState,
    timeout: float = 0.5,
    avoid_collisions: bool = true
) -> list[float]? {
    let solver = IKSolver(scene.model, group, tip: link, timeout: 0.01)
    solver.set_reference_state(seed)
    let probe = seed.copy()
    let rng = Random()
    rng.reseed(17)
    var start = seed.group_positions(group)
    let t0 = monotonic_ns()
    while float(monotonic_ns() - t0) / 1e9 < timeout {
        let q = solver.solve(target, start)
        if q != null {
            let sol = q ?? []
            probe.set_group_positions(group, sol)
            if not avoid_collisions or not scene.is_state_colliding(probe) { return sol }
        }
        probe.set_to_random(group, rng)
        start = probe.group_positions(group)
    }
    return null
}

#: The goal state of `group` that `c` asks for, from `start`: joint constraints set their joints, pose
#: constraints go through IK. Null (with a MoveIt error code) when there is none.
pub fn goal_state(
    scene: PlanningScene,
    group: JointModelGroup,
    c: Constraints,
    start: RobotState,
    timeout: float
) -> (list[float]?, int) {
    let goal = start.copy()
    if not c.joint_constraints.is_empty() {
        for jc in c.joint_constraints {
            if not scene.model.variable_index.has(jc.joint_name) {
                return (null, MoveItErrorCodes.INVALID_GOAL_CONSTRAINTS)
            }
            goal.set_variable(jc.joint_name, jc.position)
        }
        return (goal.group_positions(group), MoveItErrorCodes.SUCCESS)
    }
    let pose = constraint_pose(scene, c, start)
    if pose == null { return (null, MoveItErrorCodes.INVALID_GOAL_CONSTRAINTS) }
    let (link, target) = pose ?? ("", [])
    let q = solve_ik(scene, group, link, target, start, timeout: timeout)
    if q == null { return (null, MoveItErrorCodes.NO_IK_SOLUTION) }
    return (q, MoveItErrorCodes.SUCCESS)
}

#: The planning pipeline: planners by `pipeline_id` and `planner_id` (RRTConnect by default, PRM*, CHOMP,
#: STOMP), each of `num_planning_attempts` run (sampling planners simplified) and the shortest kept, as MoveIt
#: picks among parallel attempts, then interpolation and TOTG, as MoveIt's pipelines with their default adapters.
pub class PlanningPipeline {
    pub var seed: int
    pub var simplify: bool
    pub var longest_valid_segment_fraction: float

    pub fn init(self, seed: int = 1) {
        self.seed = seed
        self.simplify = true
        self.longest_valid_segment_fraction = 0.005
    }

    #: Plan `req` in `scene`, starting from the scene's current state updated by `req.start_state`.
    pub fn plan(self, scene: PlanningScene, req: MotionPlanRequest) -> PlanResponse {
        let t0 = monotonic_ns()
        let elapsed = || float(monotonic_ns() - t0) / 1e9
        let budget = if req.allowed_planning_time > 0.0 { req.allowed_planning_time } else { 5.0 }
        if not scene.model.groups.has(req.group_name) {
            return PlanResponse(MoveItErrorCodes.INVALID_GROUP_NAME, f"no group '{req.group_name}'")
        }
        let group = scene.model.group(req.group_name)
        let start = scene.current_state.copy()
        for (i, name) in req.start_state.joint_state.name.enumerate() {
            if scene.model.variable_index.has(name) and
                i < req.start_state.joint_state.position.len() {
                start.set_variable(name, req.start_state.joint_state.position[i])
            }
        }
        start.update()
        if not start.satisfies_bounds(group, 1e-6) {
            return PlanResponse(
                MoveItErrorCodes.START_STATE_INVALID,
                "start state outside the joint bounds"
            )
        }
        start.enforce_bounds(group)
        let hit = scene.check_collision(start)
        if hit.collision {
            let c = hit.contacts[0]
            return PlanResponse(
                MoveItErrorCodes.START_STATE_IN_COLLISION,
                f"start state in collision: {c.a} and {c.b}"
            )
        }
        if req.goal_constraints.is_empty() {
            return PlanResponse(MoveItErrorCodes.INVALID_GOAL_CONSTRAINTS, "no goal constraints")
        }
        var goal: list[float]? = null
        var code = MoveItErrorCodes.INVALID_GOAL_CONSTRAINTS
        for c in req.goal_constraints {
            let (q, err) = goal_state(scene, group, c, start, budget / 4.0)
            code = err
            if q != null {
                goal = q
                break
            }
        }
        if goal == null {
            return PlanResponse(code, "no goal state satisfies the goal constraints")
        }
        let gq = goal ?? []
        let space = GroupSpace(
            scene,
            group,
            start: start,
            longest_valid_segment_fraction: self.longest_valid_segment_fraction
        )
        if not space.valid(gq) {
            return PlanResponse(
                MoveItErrorCodes.GOAL_IN_COLLISION,
                "goal state in collision or outside the bounds"
            )
        }
        let sq = start.group_positions(group)
        let left = budget - elapsed()
        let attempts = max(1, req.num_planning_attempts)
        var path: list[list[float]]? = null
        for a in 0..attempts {
            let pid = req.pipeline_id.lower() + " " + req.planner_id.lower()
            let optimizer = pid.contains("chomp") or pid.contains("stomp")
            let res = if pid.contains("chomp") {
                CHOMP(space).solve(sq, gq, left / float(attempts))
            } elif pid.contains("stomp") {
                STOMP(space, seed: self.seed + a).solve(sq, gq, left / float(attempts))
            } elif pid.contains("prmstar") {
                PRMstar(space, seed: self.seed + a).solve(sq, gq, left / float(attempts))
            } else {
                RRTConnect(space, seed: self.seed + a).solve(sq, gq, left / float(attempts))
            }
            if res.path != null {
                var p = res.path ?? []
                if self.simplify and not optimizer {
                    p = PathSimplifier(space, seed: self.seed + a).simplify(
                        p,
                        max(0.0, min(1.0, budget - elapsed()))
                    )
                }
                if path == null or space.path_length(p) < space.path_length(path ?? []) { path = p }
            }
        }
        self.seed += attempts
        if path == null {
            let r = PlanResponse(
                MoveItErrorCodes.PLANNING_FAILED,
                "no plan found in the allowed time"
            )
            r.planning_time = elapsed()
            return r
        }
        let p = interpolate_path(space, path ?? [])
        let traj = RobotTrajectory(scene.model, group)
        for q in p {
            let s = start.copy()
            s.set_group_positions(group, q)
            traj.add_suffix(s, 0.0)
        }
        if not traj.apply_totg(req.max_velocity_scaling_factor, req.max_acceleration_scaling_factor) {
            return PlanResponse(MoveItErrorCodes.FAILURE, "time parameterization failed")
        }
        let r = PlanResponse(MoveItErrorCodes.SUCCESS)
        r.start_state = start
        r.trajectory = traj
        r.planning_time = elapsed()
        return r
    }
}
