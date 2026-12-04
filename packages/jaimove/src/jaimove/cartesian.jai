#: Cartesian paths as MoveIt's `CartesianInterpolator`: the link moved along straight lines (position linear,
#: orientation slerped) in steps of at most `max_step`, IK seeded from the previous step, stopped at the first
#: failure or collision, truncated at joint-space jumps, then timed with TOTG.
from std.math import sqrt, acos, sin, floor
from jairos.msg.moveit_msgs import MoveItErrorCodes
from .state import RobotState, rotation_vector_of
from .ik import IKSolver
from .planning_scene import PlanningScene, pose_to_12, mul_12
from .trajectory import RobotTrajectory

#: The outcome of a Cartesian path request: the fraction of the path achieved, an error code and the timed
#: trajectory (null when not even one step was made).
pub class CartesianResult {
    pub var fraction: float
    pub var error_code: int
    pub var message: str
    pub var trajectory: RobotTrajectory?

    pub fn init(self, fraction: float, error_code: int, message: str = "") {
        self.fraction = fraction
        self.error_code = error_code
        self.message = message
        self.trajectory = null
    }
}

fn _quat(t: list[float]) -> list[float] {
    let tr = t[0] + t[5] + t[10]
    if tr > 0.0 {
        let s = sqrt(tr + 1.0) * 2.0
        return [(t[9] - t[6]) / s, (t[2] - t[8]) / s, (t[4] - t[1]) / s, 0.25 * s]
    }
    if t[0] > t[5] and t[0] > t[10] {
        let s = sqrt(1.0 + t[0] - t[5] - t[10]) * 2.0
        return [0.25 * s, (t[1] + t[4]) / s, (t[2] + t[8]) / s, (t[9] - t[6]) / s]
    }
    if t[5] > t[10] {
        let s = sqrt(1.0 + t[5] - t[0] - t[10]) * 2.0
        return [(t[1] + t[4]) / s, 0.25 * s, (t[6] + t[9]) / s, (t[2] - t[8]) / s]
    }
    let s = sqrt(1.0 + t[10] - t[0] - t[5]) * 2.0
    return [(t[2] + t[8]) / s, (t[6] + t[9]) / s, 0.25 * s, (t[4] - t[1]) / s]
}

fn _slerp(a: list[float], b0: list[float], t: float) -> list[float] {
    var b = b0
    var d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
    if d < 0.0 {
        b = b.map(|x| -x)
        d = -d
    }
    var wa = 1.0 - t
    var wb = t
    if d < 0.9995 {
        let th = acos(d)
        wa = sin((1.0 - t) * th) / sin(th)
        wb = sin(t * th) / sin(th)
    }
    let q = [0, 1, 2, 3].map(|k| wa * a[k] + wb * b[k])
    let n = sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
    return q.map(|x| x / n)
}

fn _pose(q: list[float], p: list[float]) -> list[float] {
    let (x, y, z, w) = (q[0], q[1], q[2], q[3])
    return [
        1.0 - 2.0 * (y * y + z * z),
        2.0 * (x * y - z * w),
        2.0 * (x * z + y * w),
        p[0],
        2.0 * (x * y + z * w),
        1.0 - 2.0 * (x * x + z * z),
        2.0 * (y * z - x * w),
        p[1],
        2.0 * (x * z - y * w),
        2.0 * (y * z + x * w),
        1.0 - 2.0 * (x * x + y * y),
        p[2],
    ]
}

#: Cartesian path of `link` for `group` through `waypoints` (12-float poses in the model frame) from `start`.
#: `max_step` bounds each step's translation (m) and rotation (rad); `jump_threshold` > 0 truncates at a step
#: longer than that many times the mean step (MoveIt's relative jump test). Returns (states, fraction).
pub fn cartesian_states(
    scene: PlanningScene,
    group_name: str,
    link: str,
    waypoints: list[list[float]],
    start: RobotState,
    max_step: float,
    jump_threshold: float = 0.0,
    avoid_collisions: bool = true
) -> (list[RobotState], float) {
    let group = scene.model.group(group_name)
    let solver = IKSolver(scene.model, group, tip: link, timeout: 0.005)
    solver.set_reference_state(start)
    var states: list[RobotState] = [start.copy()]
    var current = start.global_transform(link)
    var total_steps = 0
    var plans: list[(list[float], list[float], int)] = []
    for wp in waypoints {
        let dp = sqrt(
            (wp[3] - current[3]) ** 2 +
                (wp[7] - current[7]) ** 2 +
                (wp[11] - current[11]) ** 2
        )
        let rel = [
            wp[0] * current[0] + wp[4] * current[4] + wp[8] * current[8],
            wp[0] * current[1] + wp[4] * current[5] + wp[8] * current[9],
            wp[0] * current[2] + wp[4] * current[6] + wp[8] * current[10],
            0.0,
            wp[1] * current[0] + wp[5] * current[4] + wp[9] * current[8],
            wp[1] * current[1] + wp[5] * current[5] + wp[9] * current[9],
            wp[1] * current[2] + wp[5] * current[6] + wp[9] * current[10],
            0.0,
            wp[2] * current[0] + wp[6] * current[4] + wp[10] * current[8],
            wp[2] * current[1] + wp[6] * current[5] + wp[10] * current[9],
            wp[2] * current[2] + wp[6] * current[6] + wp[10] * current[10],
            0.0,
        ]
        let rv = rotation_vector_of(rel, 0)
        let angle = sqrt(rv[0] * rv[0] + rv[1] * rv[1] + rv[2] * rv[2])
        let steps = int(floor(max(dp, angle) / max_step)) + 1
        plans.push((current, wp, steps))
        total_steps += steps
        current = wp
    }
    var done = 0
    var failed = false
    let probe = start.copy()
    for (a, b, steps) in plans {
        let qa = _quat(a)
        let qb = _quat(b)
        for k in 1..steps + 1 {
            let t = float(k) / float(steps)
            let target = _pose(
                _slerp(qa, qb, t),
                [
                    a[3] + (b[3] - a[3]) * t,
                    a[7] + (b[7] - a[7]) * t,
                    a[11] + (b[11] - a[11]) * t,
                ]
            )
            let prev = states[states.len() - 1]
            let q = solver.solve(target, prev.group_positions(group))
            if q == null {
                failed = true
                break
            }
            probe.set_group_positions(group, q ?? [])
            if avoid_collisions and scene.is_state_colliding(probe) {
                failed = true
                break
            }
            states.push(probe.copy())
            done += 1
        }
        if failed { break }
    }
    if jump_threshold > 0.0 and states.len() > 2 {
        var dists: list[float] = []
        for i in 1..states.len() { dists.push(states[i - 1].distance(states[i], group)) }
        var mean = 0.0
        for d in dists { mean += d }
        mean /= float(dists.len())
        for (i, d) in dists.enumerate() {
            if d > jump_threshold * mean {
                states = states.slice(0, i + 1)
                break
            }
        }
    }
    let fraction = if total_steps > 0 { float(states.len() - 1) / float(total_steps) } else { 1.0 }
    return (states, fraction)
}

#: Serve a `GetCartesianPath` request from `start`.
pub fn compute_cartesian_path(
    scene: PlanningScene,
    req: any,
    start: RobotState
) -> CartesianResult {
    if not scene.model.groups.has(req.group_name) {
        return CartesianResult(
            0.0,
            MoveItErrorCodes.INVALID_GROUP_NAME,
            f"no group '{req.group_name}'"
        )
    }
    let group = scene.model.group(req.group_name)
    let link = if req.link_name != "" { req.link_name } else { group.tip() }
    if not scene.model.link_index.has(link) {
        return CartesianResult(0.0, MoveItErrorCodes.INVALID_LINK_NAME, link)
    }
    let frame = scene.frame_transform(req.header.frame_id, start)
    let wps = req.waypoints.map(|p| mul_12(frame, pose_to_12(p)))
    let step = if req.max_step > 0.0 { req.max_step } else { 0.01 }
    let (states, fraction) = cartesian_states(
        scene,
        req.group_name,
        link,
        wps,
        start,
        step,
        req.jump_threshold,
        req.avoid_collisions
    )
    let r = CartesianResult(fraction, MoveItErrorCodes.SUCCESS)
    if states.len() < 2 { return r }
    let traj = RobotTrajectory(scene.model, group)
    for s in states { traj.add_suffix(s, 0.0) }
    if not traj.apply_totg(req.max_velocity_scaling_factor, req.max_acceleration_scaling_factor) {
        return CartesianResult(fraction, MoveItErrorCodes.FAILURE, "time parameterization failed")
    }
    r.trajectory = traj
    return r
}
