#: JaiPX4 takeoff handling: PX4's `TakeoffHandling` (mc_pos_control/Takeoff) state machine with its
#: spool-up hysteresis and the climb-rate ramp, on small typed buffers.
from std.linalg import f32, round32, zeros32

#: `takeoff_status` states.
pub const TAKEOFF_STATE_UNINITIALIZED: int = 0
pub const TAKEOFF_STATE_DISARMED: int = 1
pub const TAKEOFF_STATE_SPOOLUP: int = 2
pub const TAKEOFF_STATE_READY_FOR_TAKEOFF: int = 3
pub const TAKEOFF_STATE_RAMPUP: int = 4
pub const TAKEOFF_STATE_FLIGHT: int = 5

#: Float slots: ramp time, initial ramp velocity, ramp progress.
pub const TK_RAMP_T: int = 0
pub const TK_VZ_INIT: int = 1
pub const TK_PROGRESS: int = 2
pub const TK_F_SIZE: int = 3

#: Int slots: state, hysteresis change time and its false-to-true and true-to-false delays (us).
pub const TK_STATE: int = 0
pub const TK_HYST_CHANGE: int = 1
pub const TK_HYST_FROM_FALSE: int = 2
pub const TK_HYST_FROM_TRUE: int = 3
pub const TK_I_SIZE: int = 4

#: Bool slots: hysteresis state and requested state.
pub const TK_HYST_STATE: int = 0
pub const TK_HYST_REQ: int = 1
pub const TK_B_SIZE: int = 2

const ONE_G: f32 = 9.80665

@ieee
fn _hysteresis(i: list[int], b: list[bool], new_state: bool, now_us: int) -> void {
    if new_state != b[TK_HYST_STATE] {
        if new_state != b[TK_HYST_REQ] {
            b[TK_HYST_REQ] = new_state
            i[TK_HYST_CHANGE] = now_us
        }
    } else {
        b[TK_HYST_REQ] = b[TK_HYST_STATE]
    }
    if b[TK_HYST_REQ] != b[TK_HYST_STATE] {
        if b[TK_HYST_STATE] and not b[TK_HYST_REQ] {
            if now_us >= i[TK_HYST_CHANGE] + i[TK_HYST_FROM_TRUE] { b[TK_HYST_STATE] = false }
        } elif not b[TK_HYST_STATE] and b[TK_HYST_REQ] {
            if now_us >= i[TK_HYST_CHANGE] + i[TK_HYST_FROM_FALSE] { b[TK_HYST_STATE] = true }
        }
    }
}

#: `TakeoffHandling::generateInitialRampValue`: the climb rate that gives zero thrust.
@ieee
pub fn takeoff_initial_ramp(f: list[f32], velocity_p_gain: f32) -> void {
    let lo: f32 = 0.01
    let gain: f32 = if velocity_p_gain > lo { velocity_p_gain } else { lo }
    let g: f32 = ONE_G
    f[TK_VZ_INIT] = -g / gain
}

#: `TakeoffHandling::updateTakeoffState`: disarmed, spool-up (`COM_SPOOLUP_TIME` after arming),
#: ready, ramp-up and flight, falling through as far as the inputs allow.
@ieee
pub fn takeoff_update_state(
    f: list[f32],
    i: list[int],
    b: list[bool],
    armed: bool,
    landed: bool,
    want_takeoff: bool,
    skip_takeoff: bool,
    now_us: int
) -> void {
    _hysteresis(i, b, armed, now_us)
    var s = i[TK_STATE]
    var go = true
    if s == TAKEOFF_STATE_DISARMED or s == TAKEOFF_STATE_UNINITIALIZED {
        if s == TAKEOFF_STATE_DISARMED and armed {
            s = TAKEOFF_STATE_SPOOLUP
        } else {
            go = false
        }
    }
    if go and s == TAKEOFF_STATE_SPOOLUP {
        if b[TK_HYST_STATE] { s = TAKEOFF_STATE_READY_FOR_TAKEOFF } else { go = false }
    }
    if go and s == TAKEOFF_STATE_READY_FOR_TAKEOFF {
        if want_takeoff {
            s = TAKEOFF_STATE_RAMPUP
            f[TK_PROGRESS] = 0.0
        } else {
            go = false
        }
    }
    if go and s == TAKEOFF_STATE_RAMPUP {
        let p: f32 = f[TK_PROGRESS]
        if p >= 1.0 { s = TAKEOFF_STATE_FLIGHT } else { go = false }
    }
    if go and s == TAKEOFF_STATE_FLIGHT {
        if landed { s = TAKEOFF_STATE_READY_FOR_TAKEOFF }
    }
    if armed and skip_takeoff { s = TAKEOFF_STATE_FLIGHT }
    if not armed { s = TAKEOFF_STATE_DISARMED }
    i[TK_STATE] = s
}

#: `TakeoffHandling::updateRamp`: the upward velocity limit, the zero-thrust rate before ramp-up,
#: ramping to `takeoff_desired_vz` over `MPC_TKO_RAMP_T`.
@ieee
pub fn takeoff_update_ramp(f: list[f32], i: list[int], dt: f32, takeoff_desired_vz: f32) -> f32 {
    var limit = takeoff_desired_vz
    let s = i[TK_STATE]
    let vz_init: f32 = f[TK_VZ_INIT]
    if s < TAKEOFF_STATE_RAMPUP { limit = vz_init }
    if s == TAKEOFF_STATE_RAMPUP {
        let ramp_t: f32 = f[TK_RAMP_T]
        var p: f32 = f[TK_PROGRESS]
        if ramp_t > dt {
            p = p + dt / ramp_t
        } else {
            p = 1.0
        }
        f[TK_PROGRESS] = p
        if p < 1.0 { limit = vz_init + p * (takeoff_desired_vz - vz_init) }
    }
    return limit
}

#: PX4's multicopter takeoff handling, configured like mc_pos_control does from `COM_SPOOLUP_TIME`,
#: `MPC_TKO_RAMP_T` and `MPC_Z_VEL_P_ACC`.
#:
#: ```
#: let tk = Takeoff(1.0, 3.0, 4.0)
#: tk.update_state(true, true, true, 1.5, false, 2000000)
#: tk.update_ramp(0.02, 1.5)
#: ```
pub class Takeoff {
    pub var f: list[f32]
    pub var i: list[int]
    pub var b: list[bool]

    pub fn init(self, spoolup_time: float, ramp_time: float, velocity_p_gain: float) {
        self.f = zeros32(TK_F_SIZE)
        self.i = [0] * TK_I_SIZE
        self.b = [false] * TK_B_SIZE
        self.i[TK_STATE] = TAKEOFF_STATE_DISARMED
        self.i[TK_HYST_FROM_FALSE] = int(round32(round32(spoolup_time) * 1000000.0))
        self.f[TK_RAMP_T] = ramp_time
        takeoff_initial_ramp(self.f, velocity_p_gain)
    }

    #: `updateTakeoffState`; `takeoff_desired_vz` is unused, as in PX4.
    pub fn update_state(
        self,
        armed: bool,
        landed: bool,
        want_takeoff: bool,
        takeoff_desired_vz: float,
        skip_takeoff: bool,
        now_us: int
    ) -> void {
        takeoff_update_state(
            self.f,
            self.i,
            self.b,
            armed,
            landed,
            want_takeoff,
            skip_takeoff,
            now_us
        )
    }

    #: `updateRamp`: the upward speed limit for this cycle.
    pub fn update_ramp(self, dt: float, takeoff_desired_vz: float) -> float {
        return takeoff_update_ramp(self.f, self.i, dt, takeoff_desired_vz)
    }

    #: The `takeoff_status.takeoff_state` value.
    pub fn state(self) -> int { return self.i[TK_STATE] }
}
