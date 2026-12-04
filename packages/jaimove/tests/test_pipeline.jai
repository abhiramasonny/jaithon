#: The planning pipeline on MotionPlanRequests: a joint goal and a pose goal around a table, a goal in collision
#: and an unknown group rejected with MoveIt's error codes, and the timed result valid and within limits.
from jaimove import PlanningScene, RobotState, panda_model
from jaimove.pipeline import PlanningPipeline
from jaimove.cartesian import cartesian_states
from jaimove.planning import GroupSpace
from jairos.msg.moveit_msgs import MotionPlanRequest, Constraints, JointConstraint, PositionConstraint, OrientationConstraint, MoveItErrorCodes, CollisionObject
from jairos.msg.shape_msgs import SolidPrimitive
from jairos.msg.geometry_msgs import Pose, Point, Quaternion
from std.test import assert_eq, assert_true

fn _scene() -> PlanningScene {
    let scene = PlanningScene(panda_model())
    scene.current_state.set_named_target(scene.model.group("panda_arm"), "ready")
    let c = CollisionObject()
    c.id = "table"
    c.header.frame_id = "panda_link0"
    c.pose = Pose(position: Point(x: 0.55, y: 0.0, z: 0.2), orientation: Quaternion(w: 1.0))
    c.primitives = [SolidPrimitive(type_: SolidPrimitive.BOX, dimensions: [0.6, 1.2, 0.04])]
    c.primitive_poses = [Pose(orientation: Quaternion(w: 1.0))]
    scene.apply_collision_object(c)
    return scene
}

fn _joint_request(q: list[float]) -> MotionPlanRequest {
    let req = MotionPlanRequest()
    req.group_name = "panda_arm"
    req.allowed_planning_time = 5.0
    req.num_planning_attempts = 1
    let c = Constraints()
    for (i, v) in q.enumerate() {
        c.joint_constraints.push(
            JointConstraint(
                joint_name: f"panda_joint{i + 1}",
                position: v,
                tolerance_above: 1e-4,
                tolerance_below: 1e-4,
                weight: 1.0
            )
        )
    }
    req.goal_constraints = [c]
    return req
}

fn _check_trajectory(scene: PlanningScene, traj: any) -> void {
    let arm = scene.model.group("panda_arm")
    let space = GroupSpace(scene, arm)
    for i in 1..traj.len() {
        assert_true(
            space.motion_valid(
                traj.waypoints[i - 1].group_positions(arm),
                traj.waypoints[i].group_positions(arm)
            )
        )
        for k in arm.variable_indices {
            assert_true(
                abs(traj.waypoints[i].velocities[k]) <=
                    scene.model.variable_bounds[k].max_velocity + 1e-6
            )
        }
    }
}

fn test_joint_goal_under_the_table_edge() -> void {
    let scene = _scene()
    let goal = [1.2, 0.6, 0.3, -1.4, 0.0, 2.0, 0.8]
    let res = PlanningPipeline().plan(scene, _joint_request(goal))
    assert_eq(res.error_code, MoveItErrorCodes.SUCCESS, res.message)
    let traj = res.trajectory ?? (throw ValueError("trajectory"))
    let last = traj.waypoints[traj.len() - 1].group_positions(scene.model.group("panda_arm"))
    for k in 0..7 { assert_true(abs(last[k] - goal[k]) < 1e-9) }
    _check_trajectory(scene, traj)
}

fn test_pose_goal_reaches_the_pose() -> void {
    let scene = _scene()
    let req = MotionPlanRequest()
    req.group_name = "panda_arm"
    req.allowed_planning_time = 5.0
    let c = Constraints()
    let pc = PositionConstraint()
    pc.header.frame_id = "panda_link0"
    pc.link_name = "panda_link8"
    pc.constraint_region.primitives = [
        SolidPrimitive(
            type_: SolidPrimitive.SPHERE,
            dimensions: [0.001]
        ),
    ]
    pc.constraint_region.primitive_poses = [
        Pose(
            position: Point(x: 0.45, y: -0.3, z: 0.5),
            orientation: Quaternion(w: 1.0)
        ),
    ]
    let oc = OrientationConstraint()
    oc.header.frame_id = "panda_link0"
    oc.link_name = "panda_link8"
    oc.orientation = Quaternion(x: 1.0, w: 0.0)
    c.position_constraints = [pc]
    c.orientation_constraints = [oc]
    req.goal_constraints = [c]
    let res = PlanningPipeline().plan(scene, req)
    assert_eq(res.error_code, MoveItErrorCodes.SUCCESS, res.message)
    let traj = res.trajectory ?? (throw ValueError("trajectory"))
    let tip = traj.waypoints[traj.len() - 1].global_transform("panda_link8")
    assert_true(
        abs(tip[3] - 0.45) < 1e-4 and abs(tip[7] + 0.3) < 1e-4 and abs(tip[11] - 0.5) < 1e-4
    )
    assert_true(tip[10] < -0.9999)
    _check_trajectory(scene, traj)
}

fn test_errors() -> void {
    let scene = _scene()
    let bad = _joint_request([0.0, 1.0, 0.0, -1.0, 0.0, 2.0, 0.8])
    assert_eq(PlanningPipeline().plan(scene, bad).error_code, MoveItErrorCodes.GOAL_IN_COLLISION)
    let req = _joint_request([0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0])
    req.group_name = "nope"
    assert_eq(PlanningPipeline().plan(scene, req).error_code, MoveItErrorCodes.INVALID_GROUP_NAME)
}

fn test_cartesian_line_and_blocked_line() -> void {
    let scene = _scene()
    let start = scene.current_state.copy()
    let tip = start.global_transform("panda_link8")
    var down = tip.slice(0, 12)
    down[11] -= 0.1
    let (states, fraction) = cartesian_states(
        scene,
        "panda_arm",
        "panda_link8",
        [down],
        start,
        0.01
    )
    assert_true(fraction > 0.999)
    assert_eq(states.len(), 11)
    for (i, s) in states.enumerate() {
        let p = s.global_transform("panda_link8")
        assert_true(
            abs(p[3] - tip[3]) < 1e-4 and
                abs(p[7] - tip[7]) < 1e-4 and
                abs(p[11] - (tip[11] - 0.01 * float(i))) < 1e-4
        )
    }
    var deep = tip.slice(0, 12)
    deep[11] = 0.1
    let (_, partial) = cartesian_states(scene, "panda_arm", "panda_link8", [deep], start, 0.01)
    assert_true(partial > 0.2 and partial < 0.999, f"fraction {partial}")
}
