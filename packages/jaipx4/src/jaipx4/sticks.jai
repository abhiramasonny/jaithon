#: JaiPX4 stick shaping in float32: PX4's `math::expo`, `deadzone`, `superexpo` (lib/mathlib), `Sticks::expoDeadzone`
#: (lib/sticks) and StickYaw (lib/stick_yaw) over a `list[f32]` block, for the manual flight tasks and mc_att_control.
from std.linalg import f32
from std.math import fabs
from jaipx4.fmath import finite as _finite, fmin as _min, constrain as _constrain, nan as _nan
from jaipx4.outer import wrap_pi

const FLT_EPS: f32 = 1.1920928955078125e-07
const BIG: f32 = 3.0e38

#: StickYaw block: the yawspeed AlphaFilter (alpha, state), the yaw error low-pass (alpha, state), the error
#: reference, the correction, the converging and unaided-invalid flags (0 or 1), the yawspeed constraint,
#: MPC_MAN_Y_MAX (deg), MPC_MAN_Y_TAU, and the outputs of the last `sy_generate`.
pub const SY_YS_ALPHA: int = 0
pub const SY_YS_STATE: int = 1
pub const SY_ERR_ALPHA: int = 2
pub const SY_ERR_STATE: int = 3
pub const SY_ERR_REF: int = 4
pub const SY_CORR: int = 5
pub const SY_CONVERGING: int = 6
pub const SY_UNAIDED_INVALID: int = 7
pub const SY_CONSTRAINT: int = 8
pub const SY_Y_MAX: int = 9
pub const SY_Y_TAU: int = 10
pub const SY_OUT_YAWSPEED: int = 11
pub const SY_OUT_YAW: int = 12
pub const SY_SIZE: int = 13

const ERR_TAU: f32 = 1.0

#: PX4 `math::expo`: `(1 - e) x + e x^3` with `x` and `e` clamped.
@compile
@ieee
pub fn expo(value: f32, e: f32) -> f32 {
    let x = _constrain(value, -1.0, 1.0)
    let ec = _constrain(e, 0.0, 1.0)
    let one: f32 = 1.0
    return (one - ec) * x + ec * x * x * x
}

#: PX4 `math::deadzone`: linear outside `[-dz, dz]`, zero inside.
@compile
@ieee
pub fn deadzone(value: f32, dz: f32) -> f32 {
    let x = _constrain(value, -1.0, 1.0)
    let dzc = _constrain(dz, 0.0, 0.99)
    var s: f32 = 0.0
    if x > 0.0 {
        s = 1.0
    } elif x < 0.0 {
        s = -1.0
    }
    let one: f32 = 1.0
    let out: f32 = (x - s * dzc) / (one - dzc)
    let gate: f32 = if fabs(x) > dzc { 1.0 } else { 0.0 }
    return out * gate
}

#: `Sticks::expoDeadzone`: `expo(deadzone(value, deadzone), expo)`.
@compile
@ieee
pub fn expo_deadzone(value: f32, e: f32, dz: f32) -> f32 {
    return expo(deadzone(value, dz), e)
}

#: PX4 `math::superexpo`: expo bent by `1 / (1 - |x| g)` keeping the [-1, 1] scale.
@compile
@ieee
pub fn superexpo(value: f32, e: f32, g: f32) -> f32 {
    let x = _constrain(value, -1.0, 1.0)
    let gc = _constrain(g, 0.0, 0.99)
    let one: f32 = 1.0
    return expo(x, e) * (one - gc) / (one - fabs(x) * gc)
}

@ieee
fn _alpha_set(b: list[f32], o: int, dt: f32, tau: f32) -> void {
    let den: f32 = tau + dt
    if den > FLT_EPS { b[o] = dt / den }
}

@ieee
fn _alpha_update(b: list[f32], o: int, sample: f32) -> f32 {
    let a: f32 = b[o]
    let s: f32 = b[o + 1]
    let n: f32 = s + a * (sample - s)
    b[o + 1] = n
    return n
}

#: A constructed StickYaw with MPC_MAN_Y_MAX `y_max_deg` and MPC_MAN_Y_TAU `y_tau`.
@compile
@ieee
pub fn sy_init(b: list[f32], o: int, y_max_deg: f32, y_tau: f32) -> void {
    for k in 0..SY_SIZE { b[o + k] = 0.0 }
    let inf: f32 = BIG * 10.0
    b[o + SY_CONSTRAINT] = inf
    b[o + SY_Y_MAX] = y_max_deg
    b[o + SY_Y_TAU] = y_tau
}

#: `StickYaw::resetYawspeed`.
@compile
@ieee
pub fn sy_reset_yawspeed(b: list[f32], o: int) -> void {
    b[o + SY_YS_STATE] = 0.0
}

#: `StickYaw::reset(yaw, unaided_yaw)`.
@compile
@ieee
pub fn sy_reset(b: list[f32], o: int, yaw: f32, unaided_yaw: f32) -> void {
    b[o + SY_YS_STATE] = 0.0
    if _finite(unaided_yaw) { b[o + SY_ERR_STATE] = wrap_pi(yaw - unaided_yaw) }
}

#: `StickYaw::ekfResetHandler(delta_yaw)`.
@compile
@ieee
pub fn sy_ekf_reset(b: list[f32], o: int, delta_yaw: f32) -> void {
    let s: f32 = b[o + SY_ERR_STATE]
    b[o + SY_ERR_STATE] = wrap_pi(s + delta_yaw)
    let r: f32 = b[o + SY_ERR_REF]
    b[o + SY_ERR_REF] = wrap_pi(r + delta_yaw)
}

@ieee
fn _update_yaw_correction(b: list[f32], o: int, yaw: f32, unaided_yaw: f32, dt: f32) -> bool {
    if not _finite(unaided_yaw) {
        b[o + SY_UNAIDED_INVALID] = 1.0
        return false
    }
    let err = wrap_pi(yaw - unaided_yaw)
    let was_invalid: f32 = b[o + SY_UNAIDED_INVALID]
    if was_invalid != 0.0 {
        b[o + SY_UNAIDED_INVALID] = 0.0
        b[o + SY_ERR_STATE] = err
        b[o + SY_ERR_REF] = err
        b[o + SY_CORR] = 0.0
        b[o + SY_CONVERGING] = 0.0
        return true
    }
    let lpf: f32 = b[o + SY_ERR_STATE]
    let hpf = wrap_pi(err - lpf)
    _alpha_set(b, o + SY_ERR_ALPHA, dt, ERR_TAU)
    let _l = _alpha_update(b, o + SY_ERR_ALPHA, err)
    let prev: f32 = b[o + SY_CONVERGING]
    let pi: f32 = 3.141592653589793
    let deg: f32 = pi / 180.0
    let one: f32 = 1.0
    let threshold: f32 = one * deg
    let converging = fabs(hpf) > threshold
    b[o + SY_CONVERGING] = if converging { 1.0 } else { 0.0 }
    var reset = false
    if not converging {
        b[o + SY_ERR_REF] = err
        if prev != 0.0 { reset = true }
    }
    let ref: f32 = b[o + SY_ERR_REF]
    b[o + SY_CORR] = wrap_pi(err - ref)
    return reset
}

#: `StickYaw::generateYawSetpoint`: from the shaped yaw stick, the heading, dt and the unaided heading (NaN when
#: unavailable), the yawspeed and yaw setpoints into `SY_OUT_YAWSPEED` and `SY_OUT_YAW`; `yaw_sp` is the
#: caller's yaw setpoint going in.
@compile
@ieee
pub fn sy_generate(
    b: list[f32],
    o: int,
    stick_yaw: f32,
    yaw: f32,
    dt: f32,
    unaided_yaw: f32,
    yaw_sp: f32
) -> void {
    let corr_prev: f32 = b[o + SY_CORR]
    var ysp = yaw_sp
    if _update_yaw_correction(b, o, yaw, unaided_yaw, dt) { ysp = _nan() }
    let tau: f32 = b[o + SY_Y_TAU]
    _alpha_set(b, o + SY_YS_ALPHA, dt, tau)
    let pi: f32 = 3.141592653589793
    let k: f32 = pi / 180.0
    let ymax: f32 = b[o + SY_Y_MAX]
    let cons: f32 = b[o + SY_CONSTRAINT]
    let scale = _min(ymax * k, cons)
    let rate = _alpha_update(b, o + SY_YS_ALPHA, stick_yaw * scale)
    b[o + SY_OUT_YAWSPEED] = rate
    if fabs(rate) > FLT_EPS {
        b[o + SY_OUT_YAW] = _nan()
    } elif not _finite(ysp) {
        b[o + SY_OUT_YAW] = yaw
    } else {
        let corr: f32 = b[o + SY_CORR]
        b[o + SY_OUT_YAW] = wrap_pi(ysp - corr_prev + corr)
    }
}
