#: control_toolbox::RateLimiter: limits a value, its first derivative (separately when moving away from and
#: back towards zero) and its second derivative, as the drive controllers' speed limiters do.
fn _nan(x: float) -> bool { return x != x }

fn _clamp(v: float, lo: float, hi: float) -> float {
    if v < lo { return lo }
    if hi < v { return hi }
    return v
}

#: A limit that cannot hold (a minimum above its maximum).
pub class RateLimiterError extends ValueError {
    pub fn init(self, message: str) { ValueError.init(self, message) }
}

#: Value, first and second derivative limits; NaN disables a limit, a NaN minimum mirrors its maximum.
pub class RateLimiter {
    pub var has_value_limits: bool
    pub var has_first_derivative_limits: bool
    pub var has_second_derivative_limits: bool
    pub var min_value: float
    pub var max_value: float
    pub var min_first_derivative_neg: float
    pub var max_first_derivative_pos: float
    pub var min_first_derivative_pos: float
    pub var max_first_derivative_neg: float
    pub var min_second_derivative: float
    pub var max_second_derivative: float

    pub fn init(
        self,
        min_value: float = float("nan"),
        max_value: float = float("nan"),
        min_first_derivative_neg: float = float("nan"),
        max_first_derivative_pos: float = float("nan"),
        min_first_derivative_pos: float = float("nan"),
        max_first_derivative_neg: float = float("nan"),
        min_second_derivative: float = float("nan"),
        max_second_derivative: float = float("nan")
    ) {
        self.has_value_limits = true
        self.has_first_derivative_limits = true
        self.has_second_derivative_limits = true
        self.set_params(
            min_value,
            max_value,
            min_first_derivative_neg,
            max_first_derivative_pos,
            min_first_derivative_pos,
            max_first_derivative_neg,
            min_second_derivative,
            max_second_derivative
        )
    }

    #: Replace every limit, with control_toolbox's defaulting and validation.
    pub fn set_params(
        self,
        min_value: float,
        max_value: float,
        min_first_derivative_neg: float,
        max_first_derivative_pos: float,
        min_first_derivative_pos: float,
        max_first_derivative_neg: float,
        min_second_derivative: float,
        max_second_derivative: float
    ) -> void {
        var has_value = self.has_value_limits
        var has_first = self.has_first_derivative_limits
        var has_second = self.has_second_derivative_limits
        var lo = min_value
        if _nan(max_value) { has_value = false }
        if _nan(lo) { lo = -max_value }
        if has_value and lo > max_value { throw RateLimiterError("Invalid value limits") }
        var neg = min_first_derivative_neg
        var pos_min = min_first_derivative_pos
        var neg_max = max_first_derivative_neg
        if _nan(max_first_derivative_pos) { has_first = false }
        if _nan(neg) { neg = -max_first_derivative_pos }
        if has_first and neg > max_first_derivative_pos {
            throw RateLimiterError("Invalid first derivative limits")
        }
        if has_first {
            if _nan(neg_max) { neg_max = max_first_derivative_pos }
            if _nan(pos_min) { pos_min = neg }
            if pos_min > neg_max { throw RateLimiterError("Invalid first derivative limits") }
        }
        var second_lo = min_second_derivative
        if _nan(max_second_derivative) { has_second = false }
        if _nan(second_lo) { second_lo = -max_second_derivative }
        if has_second and second_lo > max_second_derivative {
            throw RateLimiterError("Invalid second derivative limits")
        }
        self.min_value = lo
        self.max_value = max_value
        self.min_first_derivative_neg = neg
        self.max_first_derivative_pos = max_first_derivative_pos
        self.min_first_derivative_pos = pos_min
        self.max_first_derivative_neg = neg_max
        self.min_second_derivative = second_lo
        self.max_second_derivative = max_second_derivative
        self.has_value_limits = has_value
        self.has_first_derivative_limits = has_first
        self.has_second_derivative_limits = has_second
    }

    #: `v` limited given the last two outputs `v0` (newest) and `v1`, over `dt` seconds.
    pub fn limit(self, v: float, v0: float, v1: float, dt: float) -> float {
        var out = v
        if self.has_second_derivative_limits {
            let dv = out - v0
            let dv0 = v0 - v1
            if (dv - dv0) * (out - v0) > 0.0 {
                let dt2 = dt * dt
                let da = _clamp(
                    dv - dv0,
                    self.min_second_derivative * dt2,
                    self.max_second_derivative * dt2
                )
                out = v0 + dv0 + da
            }
        }
        if self.has_first_derivative_limits {
            var dv_min = self.min_first_derivative_neg * dt
            var dv_max = self.max_first_derivative_pos * dt
            if v0 > 0.0 {
                dv_max = self.max_first_derivative_pos * dt
                dv_min = self.min_first_derivative_pos * dt
            } elif v0 < 0.0 {
                dv_min = self.min_first_derivative_neg * dt
                dv_max = self.max_first_derivative_neg * dt
            }
            out = v0 + _clamp(out - v0, dv_min, dv_max)
        }
        if self.has_value_limits { out = _clamp(out, self.min_value, self.max_value) }
        return out
    }
}
