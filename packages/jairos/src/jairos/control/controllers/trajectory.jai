#: joint_trajectory_controller/JointTrajectoryController: samples a JointTrajectory with linear, cubic or
#: quintic splines, checks path and goal tolerances, and serves `~/follow_joint_trajectory`.
from ...lifecycle import LifecycleState, TransitionCallbackReturn
from ...time import Time, Duration
from ...action import ActionServer, ServerGoalHandle, GoalResponse, CancelResponse
from ...msg.trajectory_msgs import JointTrajectory, JointTrajectoryPoint
from ...msg.control_msgs import FollowJointTrajectory, JointTrajectoryControllerState
from ...msg.builtin_interfaces import Duration as DurationMsg
from ..hardware import ReturnType, ACTIVE
from ..controller import ControllerInterface, InterfaceConfiguration, InterfaceConfigurationType, register_controller
from ..kernels import spline, errors, first_violation, store_from, load_into, fill, pid_step, is_finite

let _ALLOWED = ["position", "velocity", "acceleration", "effort"]

fn _dur_ns(d: any) -> int { return d.sec * 1_000_000_000 + d.nanosec }

fn _find(names: list[str], name: str) -> int {
    for (i, n) in names.enumerate() {
        if n == name { return i }
    }
    return -1
}

#: A trajectory that holds `positions` (the first `dim` values) with zero velocity and acceleration.
pub fn hold_trajectory(dim: int, positions: list[float]) -> SampledTrajectory {
    var p: list[float] = []
    for i in 0..dim { p.push(positions[i]) }
    for i in 0..2 * dim { p.push(0.0) }
    return SampledTrajectory(dim, [p], [0], false, false, 0)
}

#: A trajectory in controller joint order: each point is `[positions..., velocities..., accelerations...]`.
pub class SampledTrajectory {
    pub var dim: int
    pub var points: list[list[float]]
    pub var times: list[int]
    pub var has_vel: bool
    pub var has_acc: bool
    pub var start_ns: int
    pub var sampled: bool
    pub var before: list[float]
    pub var before_ns: int
    pub var last_idx: int
    pub var after_last: bool
    pub var segment_ns: int

    pub fn init(
        self,
        dim: int,
        points: list[list[float]],
        times: list[int],
        has_vel: bool,
        has_acc: bool,
        start_ns: int
    ) {
        self.dim = dim
        self.points = points
        self.times = times
        self.has_vel = has_vel
        self.has_acc = has_acc
        self.start_ns = start_ns
        self.sampled = false
        self.before = []
        self.before_ns = 0
        self.last_idx = 0
        self.after_last = false
        self.segment_ns = 0
    }

    #: Anchor the trajectory at `state` (`3 * dim` values) at time `t`, as JTC does before the first sample.
    pub fn set_point_before(self, t: int, state: list[float]) -> void {
        self.before_ns = t
        self.before = state.slice(0, 3 * self.dim)
    }

    #: When the trajectory started (its stamp, or the first sample time when the stamp was zero).
    pub fn time_from_start(self) -> int { return self.start_ns }

    #: Sample at `t` into `out`. Returns false when `t` is before the anchor; sets `after_last` and
    #: `segment_ns` (absolute time of the segment's start point).
    pub fn sample(
        self,
        t: int,
        out: list[float],
        interpolate: bool,
        monotonic: bool = true
    ) -> bool {
        if not self.sampled {
            if self.start_ns == 0 { self.start_ns = t }
            self.sampled = true
        }
        if t < self.before_ns { return false }
        let dim = self.dim
        let first_t = self.start_ns + self.times[0]
        if t < first_t {
            if not interpolate {
                for i in 0..3 * dim { out[i] = self.before[i] }
            } else {
                spline(
                    out,
                    self.before,
                    self.points[0],
                    dim,
                    self.has_vel,
                    self.has_acc,
                    float(t - self.before_ns) / 1e9,
                    float(first_t - self.before_ns) / 1e9
                )
            }
            self.after_last = false
            self.segment_ns = first_t
            return true
        }
        let last = self.points.len() - 1
        var i = self.last_idx
        while i < last {
            let t0 = self.start_ns + self.times[i]
            let t1 = self.start_ns + self.times[i + 1]
            if t >= t0 and t < t1 {
                if not interpolate {
                    let p = self.points[i + 1]
                    for k in 0..3 * dim { out[k] = p[k] }
                } else {
                    spline(
                        out,
                        self.points[i],
                        self.points[i + 1],
                        dim,
                        self.has_vel,
                        self.has_acc,
                        float(t - t0) / 1e9,
                        float(t1 - t0) / 1e9
                    )
                }
                self.after_last = false
                self.segment_ns = t0
                if monotonic { self.last_idx = i }
                return true
            }
            i += 1
        }
        if monotonic { self.last_idx = last }
        let p = self.points[last]
        for k in 0..dim { out[k] = p[k] }
        for k in dim..3 * dim { out[k] = if self.has_vel or self.has_acc { p[k] } else { 0.0 } }
        self.after_last = true
        self.segment_ns = self.start_ns + self.times[last]
        return true
    }
}

fn _point(dim: int, data: list[float], with_acc: bool) -> JointTrajectoryPoint {
    let p = JointTrajectoryPoint()
    p.positions = data.slice(0, dim)
    p.velocities = data.slice(dim, 2 * dim)
    if with_acc { p.accelerations = data.slice(2 * dim, 3 * dim) }
    return p
}

#: The trajectory controller. Parameters as in ros2_controllers: `joints`, `command_joints`,
#: `command_interfaces`, `state_interfaces`, `allow_partial_joints_goal`, `open_loop_control`,
#: `interpolate_from_desired_state`, `interpolation_method` (`splines` or `none`),
#: `allow_nonzero_velocity_at_trajectory_end`, `cmd_timeout`, `action_monitor_rate`,
#: `set_last_command_interface_value_as_state_on_activation`, `constraints.stopped_velocity_tolerance`,
#: `constraints.goal_time`, `constraints.<joint>.trajectory|goal`, `gains.<joint>.p|i|d|i_clamp|ff_velocity_scale|angle_wraparound`,
#: plus jaiROS's `state_publish_rate` (0: every update, as Jazzy).
pub class JointTrajectoryController extends ControllerInterface {
    pub var joints: list[str]
    pub var command_kinds: list[str]
    pub var state_kinds: list[str]
    pub var dim: int
    pub var interpolate: bool
    pub var open_loop: bool
    pub var from_desired: bool
    pub var allow_partial: bool
    pub var allow_nonzero_end: bool
    pub var cmd_timeout: float
    pub var monitor_period_ns: int
    pub var state_period_ns: int
    pub var use_pid: bool
    pub var gains: list[list[float]]
    pub var pid_state: list[list[float]]
    pub var ff_scale: list[float]
    pub var wrap: list[bool]
    pub var default_path: list[float]
    pub var default_goal: list[float]
    pub var default_goal_time: float
    pub var path_tol: list[float]
    pub var goal_tol: list[float]
    pub var goal_time: float
    pub var cmd_pos: list[int]
    pub var cmd_vel: list[int]
    pub var cmd_acc: list[int]
    pub var cmd_eff: list[int]
    pub var st_pos: list[int]
    pub var st_vel: list[int]
    pub var st_acc: list[int]
    pub var current: list[float]
    pub var desired: list[float]
    pub var next_cmd: list[float]
    pub var err: list[float]
    pub var last_cmd: list[float]
    pub var last_cmd_ns: int
    pub var trajectory: SampledTrajectory?
    pub var pending: SampledTrajectory?
    pub var holding: bool
    pub var traj_time: int
    pub var goal: ServerGoalHandle?
    pub var pending_goal: ServerGoalHandle?
    pub var last_feedback_ns: int
    pub var last_state_ns: int
    pub var state_pub: any
    pub var server: any
    pub var topic_sub: any
    pub var update_period_ns: int
    pub var tmp: list[float]

    pub fn init(self) {
        super.init()
        self.joints = []
        self.command_kinds = []
        self.state_kinds = []
        self.dim = 0
        self.interpolate = true
        self.open_loop = false
        self.from_desired = false
        self.allow_partial = false
        self.allow_nonzero_end = false
        self.cmd_timeout = 0.0
        self.monitor_period_ns = 50_000_000
        self.state_period_ns = 0
        self.use_pid = false
        self.gains = []
        self.pid_state = []
        self.ff_scale = []
        self.wrap = []
        self.default_path = []
        self.default_goal = []
        self.default_goal_time = 0.0
        self.path_tol = []
        self.goal_tol = []
        self.goal_time = 0.0
        self.cmd_pos = []
        self.cmd_vel = []
        self.cmd_acc = []
        self.cmd_eff = []
        self.st_pos = []
        self.st_vel = []
        self.st_acc = []
        self.current = []
        self.desired = []
        self.next_cmd = []
        self.err = []
        self.last_cmd = []
        self.last_cmd_ns = 0
        self.trajectory = null
        self.pending = null
        self.holding = true
        self.traj_time = 0
        self.goal = null
        self.pending_goal = null
        self.last_feedback_ns = -1
        self.last_state_ns = -1
        self.state_pub = null
        self.server = null
        self.topic_sub = null
        self.update_period_ns = 0
        self.tmp = []
    }

    pub fn on_init(self) -> TransitionCallbackReturn {
        self.strings("joints")
        self.strings("command_joints")
        self.strings("command_interfaces")
        self.strings("state_interfaces")
        self.param("allow_partial_joints_goal", false)
        self.param("open_loop_control", false)
        self.param("interpolate_from_desired_state", false)
        self.param("allow_integration_in_goal_trajectories", false)
        self.param("set_last_command_interface_value_as_state_on_activation", true)
        self.param("action_monitor_rate", 20.0)
        self.param("interpolation_method", "splines")
        self.param("allow_nonzero_velocity_at_trajectory_end", false)
        self.param("cmd_timeout", 0.0)
        self.param("state_publish_rate", 0.0)
        self.param("constraints.stopped_velocity_tolerance", 0.01)
        self.param("constraints.goal_time", 0.0)
        return TransitionCallbackReturn.SUCCESS
    }

    pub fn on_configure(self, previous: LifecycleState) -> TransitionCallbackReturn {
        let log = self.get_logger()
        self.joints = self.strings("joints")
        if self.joints.is_empty() {
            log.error("'joints' parameter is empty.")
            return TransitionCallbackReturn.FAILURE
        }
        let cj = self.strings("command_joints")
        if cj.len() > 0 and cj != self.joints {
            log.error("'command_joints' different from 'joints' is not supported")
            return TransitionCallbackReturn.FAILURE
        }
        self.dim = self.joints.len()
        self.command_kinds = self.strings("command_interfaces")
        self.state_kinds = self.strings("state_interfaces")
        for k in self.command_kinds + self.state_kinds {
            if not _ALLOWED.contains(k) {
                log.error(f"Invalid interface type '{k}'")
                return TransitionCallbackReturn.FAILURE
            }
        }
        if self.command_kinds.is_empty() {
            log.error("'command_interfaces' parameter is empty.")
            return TransitionCallbackReturn.FAILURE
        }
        if not self.state_kinds.contains("position") {
            log.error("'position' state interface is required.")
            return TransitionCallbackReturn.FAILURE
        }
        let has_p = self.command_kinds.contains("position")
        let has_v = self.command_kinds.contains("velocity")
        let has_e = self.command_kinds.contains("effort")
        if self.command_kinds.contains("acceleration") and not (has_p and has_v) {
            log.error(
                "'acceleration' command interface can only be used if 'velocity' and 'position' command interfaces are present"
            )
            return TransitionCallbackReturn.FAILURE
        }
        if has_e and (has_v or self.command_kinds.contains("acceleration")) {
            log.error("'effort' command interface can only be used alone or with 'position'")
            return TransitionCallbackReturn.FAILURE
        }
        self.use_pid = not has_p and (has_v or has_e)
        if self.use_pid and not self.state_kinds.contains("velocity") {
            log.error(
                "'velocity' state interface is required for velocity or effort commands without position"
            )
            return TransitionCallbackReturn.FAILURE
        }
        self.interpolate = self.param("interpolation_method", "splines") != "none"
        self.open_loop = self.param("open_loop_control", false)
        self.from_desired = self.param("interpolate_from_desired_state", false)
        self.allow_partial = self.param("allow_partial_joints_goal", false)
        self.allow_nonzero_end = self.param("allow_nonzero_velocity_at_trajectory_end", false)
        self.cmd_timeout = self.param("cmd_timeout", 0.0)
        let monitor: float = self.param("action_monitor_rate", 20.0)
        self.monitor_period_ns = if monitor > 0.0 { int(1e9 / monitor) } else { 0 }
        let spr: float = self.param("state_publish_rate", 0.0)
        self.state_period_ns = if spr > 0.0 { int(1e9 / spr) } else { 0 }
        let stopped: float = self.param("constraints.stopped_velocity_tolerance", 0.01)
        self.default_goal_time = self.param("constraints.goal_time", 0.0)
        let n = self.dim
        self.default_path = [0.0] * (3 * n)
        self.default_goal = [0.0] * (3 * n)
        self.gains = []
        self.pid_state = []
        self.ff_scale = []
        self.wrap = []
        for (i, j) in self.joints.enumerate() {
            self.default_path[i] = self.param(f"constraints.{j}.trajectory", 0.0)
            self.default_goal[i] = self.param(f"constraints.{j}.goal", 0.0)
            self.default_goal[n + i] = stopped
            let p: float = self.param(f"gains.{j}.p", 0.0)
            let ig: float = self.param(f"gains.{j}.i", 0.0)
            let d: float = self.param(f"gains.{j}.d", 0.0)
            let clamp: float = self.param(f"gains.{j}.i_clamp", float("inf"))
            self.gains.push([p, ig, d, clamp, -clamp])
            self.pid_state.push([0.0, 0.0, 0.0, 0.0])
            self.ff_scale.push(self.param(f"gains.{j}.ff_velocity_scale", 0.0))
            self.wrap.push(self.param(f"gains.{j}.angle_wraparound", false))
        }
        self.current = [0.0] * (3 * n)
        self.desired = [0.0] * (3 * n)
        self.next_cmd = [0.0] * (3 * n)
        self.err = [0.0] * (3 * n)
        self.last_cmd = [float("nan")] * (3 * n)
        self.tmp = [0.0] * n
        let node = self.get_node()
        if self.state_pub == null {
            self.state_pub = node.publisher(JointTrajectoryControllerState, "~/controller_state")
            self.topic_sub = node.subscribe(JointTrajectory, "~/joint_trajectory", self.on_topic)
            self.server = ActionServer(
                node,
                FollowJointTrajectory,
                "~/follow_joint_trajectory",
                self.on_execute,
                goal_callback: self.on_goal,
                cancel_callback: self.on_cancel
            )
        }
        self.update_period_ns = 1_000_000_000 // max(1, self.update_rate)
        return TransitionCallbackReturn.SUCCESS
    }

    pub fn command_interface_configuration(self) -> InterfaceConfiguration {
        var names: list[str] = []
        for k in self.command_kinds {
            for j in self.joints { names.push(j + "/" + k) }
        }
        return InterfaceConfiguration(InterfaceConfigurationType.INDIVIDUAL, names)
    }

    pub fn state_interface_configuration(self) -> InterfaceConfiguration {
        var names: list[str] = []
        for k in self.state_kinds {
            for j in self.joints { names.push(j + "/" + k) }
        }
        return InterfaceConfiguration(InterfaceConfigurationType.INDIVIDUAL, names)
    }

    fn cmd_slots(self, kind: str) -> list[int] {
        if not self.command_kinds.contains(kind) { return [] }
        return self.joints.map(
            |j| self.command_interfaces.filter(|c| c.name == j + "/" + kind)[0].slot
        )
    }

    fn state_slots(self, kind: str) -> list[int] {
        if not self.state_kinds.contains(kind) { return self.joints.map(|j| -1) }
        return self.joints.map(
            |j| self.state_interfaces.filter(|c| c.name == j + "/" + kind)[0].slot
        )
    }

    pub fn on_activate(self, previous: LifecycleState) -> TransitionCallbackReturn {
        self.cmd_pos = self.cmd_slots("position")
        self.cmd_vel = self.cmd_slots("velocity")
        self.cmd_acc = self.cmd_slots("acceleration")
        self.cmd_eff = self.cmd_slots("effort")
        self.st_pos = self.state_slots("position")
        self.st_vel = self.state_slots("velocity")
        self.st_acc = self.state_slots("acceleration")
        let n = self.dim
        self.read_state()
        let use_last: bool = self.param(
            "set_last_command_interface_value_as_state_on_activation",
            true
        )
        for i in 0..3 * n { self.last_cmd[i] = self.current[i] }
        if use_last and self.cmd_pos.len() > 0 {
            for i in 0..n {
                let v = self.values[self.cmd_pos[i]]
                if is_finite(v) { self.last_cmd[i] = v }
            }
        }
        if self.cmd_pos.len() > 0 { store_from(self.values, self.cmd_pos, self.last_cmd, 0) }
        self.zero(self.cmd_vel)
        self.zero(self.cmd_acc)
        self.zero(self.cmd_eff)
        for s in self.pid_state { for k in 0..4 { s[k] = 0.0 } }
        self.path_tol = self.default_path
        self.goal_tol = self.default_goal
        self.goal_time = self.default_goal_time
        self.trajectory = null
        self.pending = hold_trajectory(n, if use_last { self.last_cmd } else { self.current })
        self.holding = true
        self.last_cmd_ns = 0
        return TransitionCallbackReturn.SUCCESS
    }

    pub fn on_deactivate(self, previous: LifecycleState) -> TransitionCallbackReturn {
        let g = self.goal
        if g != null {
            let r = FollowJointTrajectory.Result()
            r.error_code = FollowJointTrajectory.Result.INVALID_GOAL
            r.error_string = "Current goal cancelled during deactivate transition."
            (g ?? (throw RuntimeError("goal"))).abort(r)
            self.goal = null
        }
        let n = self.dim
        self.zero(self.cmd_vel)
        self.zero(self.cmd_acc)
        self.zero(self.cmd_eff)
        self.trajectory = null
        self.pending = null
        return TransitionCallbackReturn.SUCCESS
    }

    fn zero(self, slots: list[int]) -> void {
        if slots.len() == 0 { return }
        fill(self.tmp, 0, self.dim, 0.0)
        store_from(self.values, slots, self.tmp, 0)
    }

    #: Read the state interfaces into `current` (`[positions..., velocities..., accelerations...]`).
    pub fn read_state(self) -> void {
        let n = self.dim
        load_into(self.values, self.st_pos, self.current, 0)
        if self.st_vel.len() > 0 and self.st_vel[0] >= 0 {
            load_into(self.values, self.st_vel, self.current, n)
        } else {
            fill(self.current, n, n, 0.0)
        }
        if self.st_acc.len() > 0 and self.st_acc[0] >= 0 {
            load_into(self.values, self.st_acc, self.current, 2 * n)
        } else {
            fill(self.current, 2 * n, n, 0.0)
        }
    }

    #: Why `traj` would be rejected, or "" when it is valid.
    pub fn validate(self, traj: JointTrajectory, now_ns: int) -> str {
        if not self.allow_partial and traj.joint_names.len() != self.dim {
            return "Joints on incoming trajectory don't match the controller joints."
        }
        if traj.joint_names.is_empty() { return "Empty joint names on incoming trajectory." }
        if traj.points.is_empty() { return "Empty trajectory received." }
        for j in traj.joint_names {
            if not self.joints.contains(j) {
                return f"Incoming joint {j} doesn't match the controller's joints."
            }
        }
        let k = traj.joint_names.len()
        if not self.allow_nonzero_end {
            let last = traj.points[traj.points.len() - 1]
            for (i, v) in last.velocities.enumerate() {
                if v > 1.1920929e-07 or v < -1.1920929e-07 {
                    return f"Velocity of last trajectory point of joint {traj.joint_names[i]} is not zero: {v}"
                }
            }
        }
        let start = _dur_ns(traj.header.stamp)
        if start != 0 and
            start + _dur_ns(traj.points[traj.points.len() - 1].time_from_start) < now_ns {
            return f"Received trajectory with non-zero start time ({float(start) / 1e9}) that ends in the past ({float(now_ns) / 1e9})"
        }
        var prev = 0
        for (i, p) in traj.points.enumerate() {
            let t = _dur_ns(p.time_from_start)
            if i > 0 and t <= prev {
                return f"Time between points {i - 1} and {i} is not strictly increasing, it is {float(prev) / 1e9} and {float(t) / 1e9} respectively"
            }
            prev = t
            if p.positions.len() != k {
                return f"Mismatch between joint_names size ({k}) and positions ({p.positions.len()}) at point #{i}."
            }
            if p.velocities.len() != 0 and p.velocities.len() != k {
                return f"Mismatch between joint_names size ({k}) and velocities ({p.velocities.len()}) at point #{i}."
            }
            if p.accelerations.len() != 0 and p.accelerations.len() != k {
                return f"Mismatch between joint_names size ({k}) and accelerations ({p.accelerations.len()}) at point #{i}."
            }
            if self.cmd_eff.len() == 0 and
                not self.command_kinds.contains("effort") and
                p.effort.len() > 0 {
                return "Trajectories with effort fields are only supported for controllers using the 'effort' command interface."
            }
        }
        return ""
    }

    #: Convert a validated message into controller joint order, filling joints it leaves out with their
    #: last commanded (or current) position.
    pub fn convert(self, traj: JointTrajectory) -> SampledTrajectory {
        let n = self.dim
        var index: list[int] = []
        for j in self.joints { index.push(_find(traj.joint_names, j)) }
        let has_vel = traj.points.all(|p| p.velocities.len() > 0)
        let has_acc = has_vel and traj.points.all(|p| p.accelerations.len() > 0)
        var pts: list[list[float]] = []
        var times: list[int] = []
        for p in traj.points {
            var row: list[float] = [0.0] * (3 * n)
            for i in 0..n {
                let k = index[i]
                if k >= 0 {
                    row[i] = p.positions[k]
                    if has_vel { row[n + i] = p.velocities[k] }
                    if has_acc { row[2 * n + i] = p.accelerations[k] }
                } else {
                    let held = self.last_cmd[i]
                    row[i] = if is_finite(held) { held } else { self.current[i] }
                }
            }
            pts.push(row)
            times.push(_dur_ns(p.time_from_start))
        }
        return SampledTrajectory(n, pts, times, has_vel, has_acc, _dur_ns(traj.header.stamp))
    }

    fn on_topic(self, msg: JointTrajectory) -> void {
        if self.lifecycle_id != ACTIVE { return }
        let why = self.validate(msg, self.get_node().now().nanoseconds)
        if why != "" {
            self.get_logger().error(why)
            return
        }
        self.pending = self.convert(msg)
        self.holding = false
    }

    fn on_goal(self, request: any) -> GoalResponse {
        if self.lifecycle_id != ACTIVE {
            self.get_logger().error("Can't accept new action goals. Controller is not running.")
            return GoalResponse.REJECT
        }
        let why = self.validate(request.trajectory, self.get_node().now().nanoseconds)
        if why != "" {
            self.get_logger().error(why)
            return GoalResponse.REJECT
        }
        self.get_logger().info("Received new action goal")
        return GoalResponse.ACCEPT
    }

    fn on_cancel(self, goal: ServerGoalHandle) -> CancelResponse {
        self.get_logger().info("Got request to cancel goal")
        return CancelResponse.ACCEPT
    }

    fn on_execute(self, goal: ServerGoalHandle) -> any {
        let old = self.goal
        if old != null {
            let o = old ?? (throw RuntimeError("goal"))
            if o.is_active() {
                let r = FollowJointTrajectory.Result()
                r.error_code = FollowJointTrajectory.Result.INVALID_GOAL
                r.error_string = "Current goal preempted by new incoming action."
                o.abort(r)
            }
        }
        self.pending = self.convert(goal.request.trajectory)
        self.holding = false
        self.goal = goal
        self.apply_tolerances(goal.request)
        self.last_feedback_ns = -1
        return null
    }

    fn apply_tolerances(self, request: any) -> void {
        let n = self.dim
        self.path_tol = self.default_path.slice(0, 3 * n)
        self.goal_tol = self.default_goal.slice(0, 3 * n)
        self.goal_time = self.default_goal_time
        let gt = float(_dur_ns(request.goal_time_tolerance)) / 1e9
        if gt > 0.0 {
            self.goal_time = gt
        } elif gt < -0.99 and gt > -1.01 {
            self.goal_time = 0.0
        }
        for (src, dst) in [(request.path_tolerance, self.path_tol), (request.goal_tolerance, self.goal_tol)] {
            for t in src {
                let i = _find(self.joints, t.name)
                if i < 0 {
                    self.get_logger().error(
                        f"joint '{t.name}' specified in goal tolerance does not exist. Using default tolerances."
                    )
                    self.path_tol = self.default_path.slice(0, 3 * n)
                    self.goal_tol = self.default_goal.slice(0, 3 * n)
                    return
                }
                let vals = [t.position, t.velocity, t.acceleration]
                for k in 0..3 {
                    let v = vals[k]
                    if v > 0.0 {
                        dst[k * n + i] = v
                    } elif v < -0.99 and v > -1.01 {
                        dst[k * n + i] = 0.0
                    }
                }
            }
        }
    }

    fn hold_here(self) -> void {
        self.pending = hold_trajectory(self.dim, self.current)
        self.holding = true
    }

    fn hold_last_point(self) -> void {
        let t = self.trajectory
        if t == null { return }
        let tr = t ?? (throw RuntimeError("trajectory"))
        self.pending = hold_trajectory(self.dim, tr.points[tr.points.len() - 1])
        self.holding = true
    }

    fn finish(self, code: int, text: str, succeeded: bool) -> void {
        let g = self.goal
        if g == null { return }
        let r = FollowJointTrajectory.Result()
        r.error_code = code
        r.error_string = text
        let h = g ?? (throw RuntimeError("goal"))
        if succeeded { h.succeed(r) } else { h.abort(r) }
        self.goal = null
    }

    pub fn update(self, time: Time, period: Duration) -> ReturnType {
        let now = time.nanoseconds
        let n = self.dim
        let g = self.goal
        if g != null and (g ?? (throw RuntimeError("goal"))).is_cancel_requested() {
            self.get_logger().info("Canceling active action goal because cancel callback received.")
            (g ?? (throw RuntimeError("goal"))).canceled(FollowJointTrajectory.Result())
            self.goal = null
            self.read_state()
            self.hold_here()
        }
        let incoming = self.pending
        if incoming != null {
            self.trajectory = incoming
            self.pending = null
        }
        self.read_state()
        let traj = self.trajectory
        if traj != null {
            let tr = traj ?? (throw RuntimeError("trajectory"))
            var first = false
            if not tr.sampled {
                first = true
                if self.from_desired or self.open_loop {
                    if self.last_cmd_ns == 0 { self.last_cmd_ns = now }
                    tr.set_point_before(self.last_cmd_ns, self.last_cmd)
                } else {
                    tr.set_point_before(now, self.current)
                }
                self.traj_time = now
            } else {
                self.traj_time += period.nanoseconds
            }
            tr.sample(self.traj_time, self.desired, self.interpolate)
            let valid = tr.sample(
                self.traj_time + self.update_period_ns,
                self.next_cmd,
                self.interpolate,
                false
            )
            if valid {
                let before_last = not tr.after_last
                let time_difference = float(self.traj_time - tr.segment_ns) / 1e9
                errors(self.err, self.desired, self.current, self.wrap, n)
                let has_vel = self.st_vel.len() > 0 and self.st_vel[0] >= 0
                let has_acc = self.st_acc.len() > 0 and self.st_acc[0] >= 0
                var path_bad = -1
                var goal_bad = -1
                var within_goal_time = true
                if (before_last or first) and not self.holding {
                    path_bad = first_violation(self.err, self.path_tol, n, has_vel, has_acc)
                }
                if not before_last and not self.holding {
                    goal_bad = first_violation(self.err, self.goal_tol, n, has_vel, has_acc)
                    if goal_bad >= 0 and self.goal_time != 0.0 and time_difference > self.goal_time {
                        within_goal_time = false
                    }
                }
                if not before_last and
                    not self.holding and
                    self.cmd_timeout > 0.0 and
                    time_difference > self.cmd_timeout {
                    self.get_logger().warn("Aborted due to command timeout")
                    self.hold_here()
                }
                if path_bad < 0 and within_goal_time { self.write_commands(period) }
                if self.goal != null {
                    self.feedback(now)
                    if path_bad >= 0 {
                        self.finish(
                            FollowJointTrajectory.Result.PATH_TOLERANCE_VIOLATED,
                            "Aborted due to path tolerance violation",
                            false
                        )
                        self.get_logger().warn(
                            f"Aborted due to state tolerance violation (joint {self.joints[path_bad]})"
                        )
                        self.hold_here()
                    } elif not before_last {
                        if goal_bad < 0 {
                            self.finish(
                                FollowJointTrajectory.Result.SUCCESSFUL,
                                "Goal successfully reached!",
                                true
                            )
                            self.get_logger().info("Goal reached, success!")
                            self.hold_last_point()
                        } elif not within_goal_time {
                            let text = f"Aborted due to goal_time_tolerance exceeding by {time_difference} seconds"
                            self.finish(
                                FollowJointTrajectory.Result.GOAL_TOLERANCE_VIOLATED,
                                text,
                                false
                            )
                            self.get_logger().warn(text)
                            self.hold_here()
                        }
                    }
                } elif path_bad >= 0 and self.pending == null {
                    self.get_logger().error("Holding position due to state tolerance violation")
                    self.hold_here()
                } elif not before_last and not within_goal_time and self.pending == null {
                    self.get_logger().error("Exceeded goal_time_tolerance: holding position...")
                    self.hold_here()
                }
            }
        }
        self.publish_state(now)
        return ReturnType.OK
    }

    fn write_commands(self, period: Duration) -> void {
        let n = self.dim
        if self.use_pid {
            let dt = float(period.nanoseconds) / 1e9
            for i in 0..n {
                let ff = self.next_cmd[n + i] * self.ff_scale[i]
                self.tmp[i] = ff +
                    pid_step(self.pid_state[i], self.gains[i], self.err[i], self.err[n + i], dt, true)
            }
        }
        if self.cmd_pos.len() > 0 { store_from(self.values, self.cmd_pos, self.next_cmd, 0) }
        if self.cmd_vel.len() > 0 {
            if self.use_pid {
                store_from(self.values, self.cmd_vel, self.tmp, 0)
            } else {
                store_from(self.values, self.cmd_vel, self.next_cmd, n)
            }
        }
        if self.cmd_acc.len() > 0 { store_from(self.values, self.cmd_acc, self.next_cmd, 2 * n) }
        if self.cmd_eff.len() > 0 {
            if self.use_pid {
                store_from(self.values, self.cmd_eff, self.tmp, 0)
            } else {
                fill(self.tmp, 0, n, 0.0)
                store_from(self.values, self.cmd_eff, self.tmp, 0)
            }
        }
        for i in 0..3 * n { self.last_cmd[i] = self.next_cmd[i] }
    }

    fn feedback(self, now: int) -> void {
        if self.monitor_period_ns > 0 and
            self.last_feedback_ns >= 0 and
            now - self.last_feedback_ns < self.monitor_period_ns {
            return
        }
        self.last_feedback_ns = now
        let g = self.goal ?? (throw RuntimeError("goal"))
        let fb = FollowJointTrajectory.Feedback()
        fb.header.stamp = Time(nanoseconds: now).to_msg()
        fb.joint_names = self.joints
        fb.desired = _point(self.dim, self.desired, true)
        fb.actual = _point(self.dim, self.current, true)
        fb.error = _point(self.dim, self.err, true)
        g.publish_feedback(fb)
    }

    fn publish_state(self, now: int) -> void {
        if self.state_period_ns > 0 and
            self.last_state_ns >= 0 and
            now - self.last_state_ns < self.state_period_ns {
            return
        }
        self.last_state_ns = now
        let m = JointTrajectoryControllerState()
        m.header.stamp = Time(nanoseconds: now).to_msg()
        m.joint_names = self.joints
        m.reference = _point(self.dim, self.desired, true)
        m.feedback = _point(self.dim, self.current, true)
        m.error = _point(self.dim, self.err, true)
        m.output = _point(self.dim, self.last_cmd, true)
        self.state_pub.publish(m)
    }

    #: Whether a goal is being executed.
    pub fn has_active_goal(self) -> bool { return self.goal != null }

    #: Whether the controller is holding a position rather than following a trajectory.
    pub fn is_holding(self) -> bool { return self.holding }
}

register_controller(
    "joint_trajectory_controller/JointTrajectoryController",
    JointTrajectoryController
)
