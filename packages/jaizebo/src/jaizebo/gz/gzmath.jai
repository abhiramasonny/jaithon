#: Ports of the gz-math helpers the systems use: PID, SpeedLimiter, RollingMean, DiffDriveOdometry, and gz-transport's
#: `TopicUtils::AsValidTopic`.
from std.math import cos, sin, fabs, INF, NAN

fn _clamp(v: float, lo: float, hi: float) -> float {
    return if v < lo { lo } elif v > hi { hi } else { v }
}

fn _bad(v: float) -> bool { return v != v or v == INF or v == -INF }

#: `topic` made valid as gz-transport's `AsValidTopic`: spaces to `_`, `@`, `~`, `:=` and doubled slashes dropped;
#: "" when nothing valid remains.
pub fn valid_topic(topic: str) -> str {
    var out = ""
    let chars = topic.chars()
    var i = 0
    while i < chars.len() {
        let c = chars[i]
        if c == " " {
            out += "_"
        } elif c == "@" or c == "~" {
            out += ""
        } elif c == ":" and i + 1 < chars.len() and chars[i + 1] == "=" {
            i += 1
        } elif c == "/" and i + 1 < chars.len() and chars[i + 1] == "/" {
            i += 1
            out += "/"
            while i + 1 < chars.len() and chars[i + 1] == "/" { i += 1 }
        } else {
            out += c
        }
        i += 1
    }
    return out
}

#: The first of `topics` that is valid after `valid_topic`, or "".
pub fn first_valid_topic(topics: list[str]) -> str {
    for t in topics {
        let v = valid_topic(t)
        if v != "" { return v }
    }
    return ""
}

#: gz-math's PID: `update(error, dt)` returns the command `offset - p e - i_err - d de`.
pub class Pid {
    pub var p: float
    pub var i: float
    pub var d: float
    pub var i_max: float
    pub var i_min: float
    pub var cmd_max: float
    pub var cmd_min: float
    pub var cmd_offset: float
    pub var p_err_last: float
    pub var i_err: float
    pub var cmd: float

    pub fn init(
        self,
        p: float = 0.0,
        i: float = 0.0,
        d: float = 0.0,
        i_max: float = -1.0,
        i_min: float = 0.0,
        cmd_max: float = -1.0,
        cmd_min: float = 0.0,
        cmd_offset: float = 0.0
    ) {
        self.p = p
        self.i = i
        self.d = d
        self.i_max = i_max
        self.i_min = i_min
        self.cmd_max = cmd_max
        self.cmd_min = cmd_min
        self.cmd_offset = cmd_offset
        self.p_err_last = 0.0
        self.i_err = 0.0
        self.cmd = 0.0
    }

    pub fn reset(self) -> void {
        self.p_err_last = 0.0
        self.i_err = 0.0
        self.cmd = 0.0
    }

    #: Command for `error` over `dt` seconds; the error rate is the finite difference from the last call.
    pub fn update(self, error: float, dt: float) -> float {
        if dt == 0.0 or _bad(error) { return 0.0 }
        return self.update_rate(error, (error - self.p_err_last) / dt, dt)
    }

    #: Command for `error` and a given `rate`.
    pub fn update_rate(self, error: float, rate: float, dt: float) -> float {
        if dt == 0.0 or _bad(error) or _bad(rate) { return 0.0 }
        let p_term = self.p * error
        self.i_err = self.i_err + self.i * dt * error
        if self.i_max >= self.i_min { self.i_err = _clamp(self.i_err, self.i_min, self.i_max) }
        self.p_err_last = error
        let d_term = self.d * rate
        self.cmd = self.cmd_offset - p_term - self.i_err - d_term
        if self.cmd_max >= self.cmd_min { self.cmd = _clamp(self.cmd, self.cmd_min, self.cmd_max) }
        return self.cmd
    }
}

#: gz-math's SpeedLimiter: velocity, acceleration and jerk bounds (unbounded by default).
pub class SpeedLimiter {
    pub var min_velocity: float
    pub var max_velocity: float
    pub var min_acceleration: float
    pub var max_acceleration: float
    pub var min_jerk: float
    pub var max_jerk: float

    pub fn init(self) {
        self.min_velocity = -INF
        self.max_velocity = INF
        self.min_acceleration = -INF
        self.max_acceleration = INF
        self.min_jerk = -INF
        self.max_jerk = INF
    }

    #: `vel` limited by jerk, then acceleration, then velocity, given the two previous commands.
    pub fn limit(self, vel: float, prev: float, prev_prev: float, dt: float) -> float {
        var v = vel
        if dt != 0.0 {
            let acc = (v - prev) / dt
            let acc_prev = (prev - prev_prev) / dt
            let jerk = _clamp((acc - acc_prev) / dt, self.min_jerk, self.max_jerk)
            v = prev + (acc_prev + jerk * dt) * dt
            let acc2 = _clamp((v - prev) / dt, self.min_acceleration, self.max_acceleration)
            v = prev + acc2 * dt
        }
        return _clamp(v, self.min_velocity, self.max_velocity)
    }
}

#: gz-math's RollingMean over the last `window` values (NaN when empty).
pub class RollingMean {
    pub var window: int
    pub var values: list[float]

    pub fn init(self, window: int = 10) {
        self.window = window
        self.values = []
    }

    pub fn push(self, v: float) -> void {
        self.values.push(v)
        while self.values.len() > self.window and self.values.len() > 0 {
            let _a = self.values.remove_at(0)
        }
    }

    pub fn clear(self) -> void { self.values = [] }

    pub fn mean(self) -> float {
        if self.values.len() == 0 { return NAN }
        var s = 0.0
        for v in self.values { s += v }
        return s / float(self.values.len())
    }
}

#: gz-math's DiffDriveOdometry: pose and velocity from wheel angles, exact arc integration.
pub class DiffDriveOdometry {
    pub var x: float
    pub var y: float
    pub var heading: float
    pub var linear_vel: float
    pub var angular_vel: float
    pub var separation: float
    pub var left_radius: float
    pub var right_radius: float
    pub var initialized: bool
    var _left_old: float
    var _right_old: float
    var _last: float
    var _lin: RollingMean
    var _ang: RollingMean

    pub fn init(self, window: int = 10) {
        self.x = 0.0
        self.y = 0.0
        self.heading = 0.0
        self.linear_vel = 0.0
        self.angular_vel = 0.0
        self.separation = 1.0
        self.left_radius = 0.5
        self.right_radius = 0.5
        self.initialized = false
        self._left_old = 0.0
        self._right_old = 0.0
        self._last = 0.0
        self._lin = RollingMean(window)
        self._ang = RollingMean(window)
    }

    pub fn set_wheel_params(
        self,
        separation: float,
        left_radius: float,
        right_radius: float
    ) -> void {
        self.separation = separation
        self.left_radius = left_radius
        self.right_radius = right_radius
    }

    pub fn start(self, t: float) -> void {
        self._lin.clear()
        self._ang.clear()
        self.x = 0.0
        self.y = 0.0
        self.heading = 0.0
        self.linear_vel = 0.0
        self.angular_vel = 0.0
        self._left_old = 0.0
        self._right_old = 0.0
        self._last = t
        self.initialized = true
    }

    #: Integrate new wheel angles at time `t`; false when no time passed.
    pub fn update(self, left: float, right: float, t: float) -> bool {
        let dt = t - self._last
        let lc = left * self.left_radius
        let rc = right * self.right_radius
        let lv = lc - self._left_old
        let rv = rc - self._right_old
        self._left_old = lc
        self._right_old = rc
        let linear = (rv + lv) * 0.5
        let angular = (rv - lv) / self.separation
        if fabs(angular) < 1e-6 {
            let dir = self.heading + angular * 0.5
            self.x += linear * cos(dir)
            self.y += linear * sin(dir)
            self.heading += angular
        } else {
            let old = self.heading
            let ratio = linear / angular
            self.heading += angular
            self.x += ratio * (sin(self.heading) - sin(old))
            self.y += -ratio * (cos(self.heading) - cos(old))
        }
        if dt == 0.0 { return false }
        self._last = t
        self._lin.push(linear / dt)
        self._ang.push(angular / dt)
        self.linear_vel = self._lin.mean()
        self.angular_vel = self._ang.mean()
        return true
    }
}
