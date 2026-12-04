#: RobotTrajectory: a group's waypoints with the time from the previous one, converted to and from
#: `moveit_msgs/RobotTrajectory`, retimed with TOTG under the model's limits and sampled at any time.
from jairos.msg.moveit_msgs import RobotTrajectory as RobotTrajectoryMsg
from jairos.msg.trajectory_msgs import JointTrajectoryPoint
from jairos.msg.builtin_interfaces import Duration
from .model import RobotModel, JointModelGroup, ModelError
from .state import RobotState
from .totg import time_optimal
from .ruckig import min_duration

fn _clamped(values: list[float], idx: list[int], limits: list[float]) -> list[float] {
    var out: list[float] = []
    for (j, k) in idx.enumerate() { out.push(max(-limits[j], min(limits[j], values[k]))) }
    return out
}

#: Seconds as a `builtin_interfaces/Duration`.
pub fn duration_msg(t: float) -> Duration {
    var sec = int(t)
    if float(sec) > t { sec -= 1 }
    var ns = int((t - float(sec)) * 1e9 + 0.5)
    if ns >= 1000000000 {
        sec += 1
        ns -= 1000000000
    }
    return Duration(sec: sec, nanosec: ns)
}

#: A trajectory of `group`: waypoint states and the duration from each one's predecessor (0 for the first).
pub class RobotTrajectory {
    pub let model: RobotModel
    pub let group: JointModelGroup
    pub var waypoints: list[RobotState]
    pub var durations: list[float]

    pub fn init(self, model: RobotModel, group: JointModelGroup) {
        self.model = model
        self.group = group
        self.waypoints = []
        self.durations = []
    }

    #: Append `state` reached `dt` seconds after the last waypoint.
    pub fn add_suffix(self, state: RobotState, dt: float) -> void {
        self.waypoints.push(state)
        self.durations.push(dt)
    }

    #: Number of waypoints.
    pub fn len(self) -> int { return self.waypoints.len() }

    #: Total duration in seconds.
    pub fn duration(self) -> float {
        var t = 0.0
        for d in self.durations { t += d }
        return t
    }

    #: Time from start of every waypoint.
    pub fn times(self) -> list[float] {
        var out: list[float] = []
        var t = 0.0
        for d in self.durations {
            t += d
            out.push(t)
        }
        return out
    }

    #: Joint-space length of the path (sum of Euclidean steps over the group's variables).
    pub fn path_length(self) -> float {
        var total = 0.0
        for i in 1..self.waypoints.len() {
            let a = self.waypoints[i - 1].group_positions(self.group)
            let b = self.waypoints[i].group_positions(self.group)
            var s = 0.0
            for k in 0..a.len() { s += (b[k] - a[k]) * (b[k] - a[k]) }
            total += s ** 0.5
        }
        return total
    }

    #: The state at time `t`: positions, velocities and accelerations interpolated linearly between waypoints.
    pub fn state_at(self, t: float) -> RobotState {
        let times = self.times()
        if t <= 0.0 or self.waypoints.len() == 1 { return self.waypoints[0].copy() }
        for i in 1..times.len() {
            if t <= times[i] {
                let span = times[i] - times[i - 1]
                let f = if span > 0.0 { (t - times[i - 1]) / span } else { 1.0 }
                let a = self.waypoints[i - 1]
                let b = self.waypoints[i]
                let out = a.interpolate(b, f)
                for k in self.group.variable_indices {
                    out.velocities[k] = a.velocities[k] + (b.velocities[k] - a.velocities[k]) * f
                    out.accelerations[k] = a.accelerations[k] +
                        (b.accelerations[k] - a.accelerations[k]) * f
                }
                return out
            }
        }
        return self.waypoints[self.waypoints.len() - 1].copy()
    }

    #: The trajectory as a `moveit_msgs/RobotTrajectory` over the group's active joints.
    pub fn to_msg(self) -> RobotTrajectoryMsg {
        let msg = RobotTrajectoryMsg()
        let idx = self.group.variable_indices
        msg.joint_trajectory.joint_names = self.group.variable_names
        if not self.waypoints.is_empty() {
            msg.joint_trajectory.header.frame_id = self.model.root_frame
        }
        var t = 0.0
        for (i, w) in self.waypoints.enumerate() {
            t += self.durations[i]
            let p = JointTrajectoryPoint()
            p.positions = idx.map(|k| w.positions[k])
            p.velocities = idx.map(|k| w.velocities[k])
            p.accelerations = idx.map(|k| w.accelerations[k])
            p.time_from_start = duration_msg(t)
            msg.joint_trajectory.points.push(p)
        }
        return msg
    }

    #: Replace the waypoints with those of `msg`, starting from `reference` for joints the message leaves out.
    pub fn set_from_msg(self, reference: RobotState, msg: RobotTrajectoryMsg) -> void {
        let jt = msg.joint_trajectory
        let idx = jt.joint_names.map(
            |n| self.model.variable_index.get(n) ?? (throw ModelError(f"unknown joint '{n}'"))
        )
        self.waypoints = []
        self.durations = []
        var last = 0.0
        var prev = reference
        for p in jt.points {
            let s = prev.copy()
            for (j, k) in idx.enumerate() {
                s.positions[k] = p.positions[j]
                s.velocities[k] = if j < p.velocities.len() { p.velocities[j] } else { 0.0 }
                s.accelerations[k] = if j < p.accelerations.len() {
                    p.accelerations[j]
                } else {
                    0.0
                }
            }
            s.update()
            let t = float(p.time_from_start.sec) + float(p.time_from_start.nanosec) * 1e-9
            self.add_suffix(s, t - last)
            last = t
            prev = s
        }
    }

    #: Velocity and acceleration limits of the group's variables, scaled, as TOTG reads them.
    pub fn limits(
        self,
        velocity_scaling: float,
        acceleration_scaling: float
    ) -> (list[float], list[float])? {
        var v: list[float] = []
        var a: list[float] = []
        for k in self.group.variable_indices {
            let b = self.model.variable_bounds[k]
            if not b.velocity_bounded or
                b.max_velocity <= 0.0 or
                not b.acceleration_bounded or
                b.max_acceleration < 0.0 {
                return null
            }
            v.push(b.max_velocity * velocity_scaling)
            a.push(b.max_acceleration * acceleration_scaling)
        }
        return (v, a)
    }

    #: MoveIt's `RuckigSmoothing::applySmoothing`: every segment checked for a jerk-limited move between its
    #: waypoint states (velocities and accelerations clamped to the scaled limits); the last segment takes the
    #: synchronized jerk-limited duration, and a segment without a move gets its duration stretched by 10% steps
    #: (up to 50 times) from the original. Jerk limits come from the model (1000 when unset).
    pub fn apply_ruckig_smoothing(
        self,
        velocity_scaling: float = 1.0,
        acceleration_scaling: float = 1.0
    ) -> bool {
        let n = self.waypoints.len()
        if n < 2 { return true }
        let idx = self.group.variable_indices
        var vmax: list[float] = []
        var amax: list[float] = []
        var jmax: list[float] = []
        for k in idx {
            let b = self.model.variable_bounds[k]
            vmax.push(velocity_scaling * (if b.velocity_bounded { b.max_velocity } else { 5.0 }))
            amax.push(acceleration_scaling * (if b.acceleration_bounded {
                b.max_acceleration
            } else {
                10.0
            }))
            jmax.push(if b.jerk_bounded { b.max_jerk } else { 1000.0 })
        }
        let original = self.waypoints.map(|w| w.copy())
        let original_durations = self.durations.slice(0, n)
        var factor = 1.0
        var i = 0
        var complete = false
        var failed = false
        while factor <= 50.0 and not complete {
            while i < n - 1 {
                let a = self.waypoints[i]
                let b = self.waypoints[i + 1]
                let t = min_duration(
                    idx.map(|k| a.positions[k]),
                    _clamped(a.velocities, idx, vmax),
                    _clamped(a.accelerations, idx, amax),
                    idx.map(|k| b.positions[k]),
                    _clamped(b.velocities, idx, vmax),
                    _clamped(b.accelerations, idx, amax),
                    vmax,
                    amax,
                    jmax
                )
                if t != null and i == n - 2 {
                    self.durations[i + 1] = t ?? 0.0
                    complete = true
                    break
                }
                if t == null {
                    factor *= 1.1
                    self.waypoints = original.map(|w| w.copy())
                    self.durations = original_durations.slice(0, n)
                    self.durations[i + 1] = factor * original_durations[i + 1]
                    let target = self.waypoints[i + 1]
                    let prev = self.waypoints[i]
                    for k in idx {
                        target.velocities[k] = target.velocities[k] / factor
                        target.accelerations[k] = (target.velocities[k] - prev.velocities[k]) /
                            self.durations[i + 1]
                    }
                    break
                }
                i += 1
            }
        }
        return complete
    }

    #: Retime with Time-Optimal Trajectory Generation, as MoveIt's `computeTimeStamps`: scaling factors outside
    #: (0, 1] fall back to 1, and the result is resampled every `resample_dt`. False when it fails.
    pub fn apply_totg(
        self,
        velocity_scaling: float = 1.0,
        acceleration_scaling: float = 1.0,
        path_tolerance: float = 0.1,
        resample_dt: float = 0.1,
        min_angle_change: float = 0.001
    ) -> bool {
        if self.waypoints.is_empty() { return true }
        let vs = if velocity_scaling > 0.0 and velocity_scaling <= 1.0 {
            velocity_scaling
        } else {
            1.0
        }
        let acs = if acceleration_scaling > 0.0 and acceleration_scaling <= 1.0 {
            acceleration_scaling
        } else {
            1.0
        }
        let lim = self.limits(vs, acs)
        if lim == null { return false }
        let (vmax, amax) = lim ?? ([], [])
        let points = self.waypoints.map(|w| w.group_positions(self.group))
        let res = time_optimal(points, vmax, amax, path_tolerance, resample_dt, min_angle_change)
        if res == null { return false }
        let (times, qs, vels, accs) = res ?? ([], [], [], [])
        let first = self.waypoints[0]
        self.waypoints = []
        self.durations = []
        var last = 0.0
        let idx = self.group.variable_indices
        for i in 0..times.len() {
            let s = first.copy()
            for (j, k) in idx.enumerate() {
                s.positions[k] = qs[i][j]
                s.velocities[k] = vels[i][j]
                s.accelerations[k] = accs[i][j]
            }
            s.update()
            self.add_suffix(s, times[i] - last)
            last = times[i]
        }
        return true
    }
}
