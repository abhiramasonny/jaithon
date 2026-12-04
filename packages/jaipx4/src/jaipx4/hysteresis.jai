#: PX4's `systemlib::Hysteresis` (src/lib/hysteresis): a boolean that follows its requested value only after it has
#: been requested for a set time, per direction. Times in microseconds.

#: One hysteresis state.
pub class Hysteresis {
    pub var state: bool
    var _requested: bool
    var _last_change: int
    var _from_true: int
    var _from_false: int

    pub fn init(self, initial: bool) {
        self.state = initial
        self._requested = initial
        self._last_change = 0
        self._from_true = 0
        self._from_false = 0
    }

    #: Time the state must be requested away from `from_state` before it changes.
    pub fn set_hysteresis_time_from(self, from_state: bool, time_us: int) -> void {
        if from_state {
            self._from_true = time_us
        } else {
            self._from_false = time_us
        }
    }

    #: Request `new_state` at `now_us` and apply it once its hysteresis time has passed.
    pub fn set_state_and_update(self, new_state: bool, now_us: int) -> void {
        if new_state != self.state {
            if new_state != self._requested {
                self._requested = new_state
                self._last_change = now_us
            }
        } else {
            self._requested = self.state
        }
        self.update(now_us)
    }

    #: Apply a pending request whose time has passed.
    pub fn update(self, now_us: int) -> void {
        if self._requested != self.state {
            if self.state and not self._requested {
                if now_us >= self._last_change + self._from_true { self.state = false }
            } elif not self.state and self._requested {
                if now_us >= self._last_change + self._from_false { self.state = true }
            }
        }
    }
}

#: `hrt_elapsed_time` on uint64 timestamps: `now - then`, with a time in the future wrapping to a huge value.
pub fn elapsed_us(now_us: int, then_us: int) -> int {
    let d = now_us - then_us
    if d < 0 { return 4611686018427387904 }
    return d
}

#: A uint64 microsecond difference as C converts it to float (`static_cast<float>` of the wrapped value).
pub fn diff_as_float(now_us: int, then_us: int) -> float {
    let d = now_us - then_us
    if d < 0 { return float(d) + 18446744073709551616.0 }
    return float(d)
}
