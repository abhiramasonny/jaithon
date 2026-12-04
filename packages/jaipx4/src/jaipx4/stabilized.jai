#: PX4's manual attitude paths in float32 over one `list[f32]` block: mc_att_control's `generate_attitude_setpoint`
#: (stick tilt, StickYaw, `throttle_curve` and its slews), heading reset handling with `adaptAttitudeSetpoint`, and
#: mc_rate_control's acro stick mapping.
from std.linalg import f32, vec3, quat
from std.math import fabs, sqrt
from jaipx4.fmath import finite as _finite, fmin as _min, constrain as _constrain, nan as _nan
from jaipx4.outer import sinf, cosf, asinf, atan2f, wrap_pi
from jaipx4.sticks import expo_deadzone, superexpo, sy_init, sy_reset, sy_reset_yawspeed, sy_ekf_reset, sy_generate

const FLT_EPS: f32 = 1.1920928955078125e-07
const AC_QREF: int = 11
const SY_OUT_YAWSPEED: int = 11
const SY_OUT_YAW: int = 12

#: Parameters: MPC_MAN_TILT_MAX (rad), MC_MAN_TILT_TAU, MAN_DEADZONE, MC_AIRMODE, MPC_THR_CURVE, MPC_THR_HOVER,
#: MPC_THR_MAX, MPC_MANTHR_MIN, the acro rate limits (rad/s) and MC_ACRO_EXPO, MC_ACRO_SUPEXPO, MC_ACRO_EXPO_Y,
#: MC_ACRO_SUPEXPOY.
pub const S_TILT_MAX: int = 0
pub const S_TILT_TAU: int = 1
pub const S_DEADZONE: int = 2
pub const S_AIRMODE: int = 3
pub const S_THR_CURVE: int = 4
pub const S_THR_HOVER: int = 5
pub const S_THR_MAX: int = 6
pub const S_MANTHR_MIN: int = 7
pub const S_ACRO_MAX: int = 8
pub const S_ACRO_EXPO: int = 11
pub const S_ACRO_SUPEXPO: int = 12
pub const S_ACRO_EXPO_Y: int = 13
pub const S_ACRO_SUPEXPOY: int = 14
#: State: the roll and pitch input AlphaFilters (alpha, state), the stabilized yaw setpoint, the manual throttle
#: minimum and maximum and hover thrust SlewRates, and the hover thrust estimate in use (NaN for none).
pub const S_ROLL_F: int = 15
pub const S_PITCH_F: int = 17
pub const S_YAW_SP: int = 19
pub const S_THR_MIN_V: int = 20
pub const S_THR_MAX_V: int = 21
pub const S_HOVER_V: int = 22
pub const S_HTE: int = 23
#: Inputs: manual_control_setpoint roll, pitch, yaw, throttle; the attitude; dt; the unaided heading.
pub const S_IN_MAN: int = 24
pub const S_IN_Q: int = 28
pub const S_IN_DT: int = 32
pub const S_IN_UNAIDED: int = 33
#: Outputs: the attitude setpoint `q_d`, `yaw_sp_move_rate`, `thrust_body[2]`, and the acro rate setpoint.
pub const S_OUT_QD: int = 34
pub const S_OUT_YAWRATE: int = 38
pub const S_OUT_THRUST: int = 39
pub const S_OUT_RATES: int = 40
#: The StickYaw block.
pub const S_SY: int = 43
pub const S_SIZE: int = 56

@ieee
fn _q(w: f32, x: f32, y: f32, z: f32) -> quat {
    return quat(x, y, z, w)
}

@ieee
fn _qmul(q: quat, p: quat) -> quat {
    let w: f32 = q.w * p.w - q.x * p.x - q.y * p.y - q.z * p.z
    let x: f32 = q.x * p.w + q.w * p.x - q.z * p.y + q.y * p.z
    let y: f32 = q.y * p.w + q.z * p.x + q.w * p.y - q.x * p.z
    let z: f32 = q.z * p.w - q.y * p.x + q.x * p.y + q.w * p.z
    return _q(w, x, y, z)
}

@ieee
fn _loadq(b: list[f32], o: int) -> quat {
    let w: f32 = b[o]
    let x: f32 = b[o + 1]
    let y: f32 = b[o + 2]
    let z: f32 = b[o + 3]
    return _q(w, x, y, z)
}

@ieee
fn _storeq(b: list[f32], o: int, q: quat) -> void {
    b[o] = q.w
    b[o + 1] = q.x
    b[o + 2] = q.y
    b[o + 3] = q.z
}

@ieee
fn _radians(deg: f32) -> f32 {
    let pi: f32 = 3.141592653589793
    let k: f32 = pi / 180.0
    return deg * k
}

#: `matrix::Eulerf(q).psi()`: the yaw of the 3-2-1 Euler angles through the DCM, with the gimbal lock branches.
@compile
@ieee
pub fn euler_psi(b: list[f32], o: int) -> f32 {
    let q = _loadq(b, o)
    let a = q.w
    let bb = q.x
    let c = q.y
    let d = q.z
    let one: f32 = 1.0
    let two: f32 = 2.0
    let ac: f32 = a * c
    let bd: f32 = bb * d
    let dcm20: f32 = two * (bd - ac)
    let theta = asinf(-dcm20)
    let half_pi: f32 = 1.5707963267948966
    let dcm02: f32 = two * (ac + bd)
    let dcm12: f32 = two * (c * d - a * bb)
    let lock: f32 = 1e-3
    if fabs(theta - half_pi) < lock { return atan2f(dcm12, dcm02) }
    if fabs(theta + half_pi) < lock { return atan2f(-dcm12, -dcm02) }
    let dcm10: f32 = two * (bb * c + a * d)
    let dcm00: f32 = one - two * (c * c + d * d)
    return atan2f(dcm10, dcm00)
}

#: Constructor and `parameters_updated`: parameters in their PX4 units, the slews, the StickYaw block.
@compile
@ieee
pub fn stab_init(
    b: list[f32],
    tilt_max_deg: f32,
    y_max_deg: f32,
    y_tau: f32,
    acro_r: f32,
    acro_p: f32,
    acro_y: f32
) -> void {
    b[S_TILT_MAX] = _radians(tilt_max_deg)
    b[S_ACRO_MAX] = _radians(acro_r)
    b[S_ACRO_MAX + 1] = _radians(acro_p)
    b[S_ACRO_MAX + 2] = _radians(acro_y)
    b[S_YAW_SP] = 0.0
    b[S_HTE] = _nan()
    b[S_HOVER_V] = b[S_THR_HOVER]
    sy_init(b, S_SY, y_max_deg, y_tau)
}

#: A later `parameters_updated` (state kept): the converted parameters, StickYaw's limits, and the hover thrust
#: slew forced to MPC_THR_HOVER while no estimate is in use.
@compile
@ieee
pub fn stab_params(
    b: list[f32],
    tilt_max_deg: f32,
    y_max_deg: f32,
    y_tau: f32,
    acro_r: f32,
    acro_p: f32,
    acro_y: f32
) -> void {
    b[S_TILT_MAX] = _radians(tilt_max_deg)
    b[S_ACRO_MAX] = _radians(acro_r)
    b[S_ACRO_MAX + 1] = _radians(acro_p)
    b[S_ACRO_MAX + 2] = _radians(acro_y)
    b[S_SY + 9] = y_max_deg
    b[S_SY + 10] = y_tau
    let hte: f32 = b[S_HTE]
    if not _finite(hte) { b[S_HOVER_V] = b[S_THR_HOVER] }
}

@ieee
fn _alpha(b: list[f32], o: int, dt: f32, tau: f32, sample: f32) -> f32 {
    let den: f32 = tau + dt
    if den > FLT_EPS { b[o] = dt / den }
    let a: f32 = b[o]
    let s: f32 = b[o + 1]
    let n: f32 = s + a * (sample - s)
    b[o + 1] = n
    return n
}

@ieee
fn _interpolate(value: f32, x_low: f32, x_high: f32, y_low: f32, y_high: f32) -> f32 {
    if value <= x_low { return y_low }
    if value > x_high { return y_high }
    let a: f32 = (y_high - y_low) / (x_high - x_low)
    let c: f32 = y_low - a * x_low
    return a * value + c
}

@ieee
fn _throttle_curve(b: list[f32], thr: f32) -> f32 {
    let lo: f32 = b[S_THR_MIN_V]
    let hi: f32 = b[S_THR_MAX]
    let curve: f32 = b[S_THR_CURVE]
    var thrust: f32 = 0.0
    if curve == 1.0 {
        thrust = _interpolate(thr, -1.0, 1.0, lo, hi)
    } else {
        let mid: f32 = if curve == 2.0 { b[S_THR_HOVER] } else { b[S_HOVER_V] }
        if thr > 0.0 {
            thrust = _interpolate(thr, 0.0, 1.0, mid, hi)
        } else {
            thrust = _interpolate(thr, -1.0, 0.0, lo, mid)
        }
    }
    let cap: f32 = b[S_THR_MAX_V]
    return _min(thrust, cap)
}

#: `MulticopterAttitudeControl::generate_attitude_setpoint(q, dt)` on the inputs: `S_OUT_QD`, `S_OUT_YAWRATE`,
#: `S_OUT_THRUST`.
@compile
@ieee
pub fn stab_generate(b: list[f32]) -> void {
    let roll: f32 = b[S_IN_MAN]
    let pitch: f32 = b[S_IN_MAN + 1]
    let yaw_stick: f32 = b[S_IN_MAN + 2]
    let thr: f32 = b[S_IN_MAN + 3]
    let dt: f32 = b[S_IN_DT]
    let airmode: f32 = b[S_AIRMODE]
    let low: f32 = -0.9
    let gesture = thr < low and airmode != 2.0
    if gesture {
        b[S_YAW_SP] = _nan()
        sy_reset_yawspeed(b, S_SY)
    }
    let yaw = euler_psi(b, S_IN_Q)
    let dz: f32 = b[S_DEADZONE]
    let yaw_in: f32 = if gesture { 0.0 } else { expo_deadzone(yaw_stick, 0.6, dz) }
    let unaided: f32 = b[S_IN_UNAIDED]
    let ysp_in: f32 = b[S_YAW_SP]
    sy_generate(b, S_SY, yaw_in, yaw, dt, unaided, ysp_in)
    b[S_OUT_YAWRATE] = b[S_SY + SY_OUT_YAWSPEED]
    b[S_YAW_SP] = b[S_SY + SY_OUT_YAW]
    let tau: f32 = b[S_TILT_TAU]
    let tilt: f32 = b[S_TILT_MAX]
    var vx = _alpha(b, S_ROLL_F, dt, tau, roll * tilt)
    var vy = -_alpha(b, S_PITCH_F, dt, tau, pitch * tilt)
    let zero: f32 = 0.0
    let n: f32 = sqrt(zero + vx * vx + vy * vy)
    if n > tilt {
        let k: f32 = tilt / n
        vx = vx * k
        vy = vy * k
    }
    let angle: f32 = sqrt(zero + vx * vx + vy * vy + zero * zero)
    var q_rp = _q(1.0, 0.0, 0.0, 0.0)
    let tiny: f32 = 1e-10
    if not angle < tiny {
        let one: f32 = 1.0
        let inv: f32 = one / angle
        let half: f32 = angle / 2.0
        let mag: f32 = sinf(half)
        q_rp = _q(cosf(half), vx * inv * mag, vy * inv * mag, zero * inv * mag)
    }
    let ys: f32 = b[S_YAW_SP]
    let ysp: f32 = if _finite(ys) { ys } else { yaw }
    let h: f32 = ysp / 2.0
    let q_yaw = _q(cosf(h), 0.0, 0.0, sinf(h))
    _storeq(b, S_OUT_QD, _qmul(q_yaw, q_rp))
    b[S_OUT_THRUST] = -_throttle_curve(b, thr)
}

#: The branch for every other mode: input filters reset, yaw setpoint NaN, StickYaw reset to the current heading.
@compile
@ieee
pub fn stab_reset(b: list[f32]) -> void {
    b[S_ROLL_F + 1] = 0.0
    b[S_PITCH_F + 1] = 0.0
    b[S_YAW_SP] = _nan()
    let yaw = euler_psi(b, S_IN_Q)
    let unaided: f32 = b[S_IN_UNAIDED]
    sy_reset(b, S_SY, yaw, unaided)
}

#: A heading reset by `delta_q_reset` (in `dq`, offset `o`): the locked yaw setpoint and StickYaw move with it, and
#: with `adapt` the attitude controller's reference `ac` turns by it (`adaptAttitudeSetpoint`).
@compile
@ieee
pub fn stab_heading_reset(b: list[f32], dq: list[f32], o: int, ac: list[f32], adapt: bool) -> void {
    let dpsi = euler_psi(dq, o)
    let ys: f32 = b[S_YAW_SP]
    if _finite(ys) { b[S_YAW_SP] = wrap_pi(ys + dpsi) }
    sy_ekf_reset(b, S_SY, dpsi)
    if adapt {
        let r = _qmul(_loadq(dq, o), _loadq(ac, AC_QREF))
        let zero: f32 = 0.0
        let one: f32 = 1.0
        let k: f32 = one / sqrt(zero + r.w * r.w + r.x * r.x + r.y * r.y + r.z * r.z)
        _storeq(ac, AC_QREF, _q(r.w * k, r.x * k, r.y * k, r.z * k))
    }
}

@ieee
fn _slew(b: list[f32], o: int, rate: f32, target: f32, dt: f32) -> void {
    let v: f32 = b[o]
    let mx: f32 = rate * dt
    b[o] = v + _constrain(target - v, -mx, mx)
}

#: The end of each `Run`: the manual throttle minimum (MPC_MANTHR_MIN in the air), maximum (after spool-up) and
#: hover thrust slews.
@compile
@ieee
pub fn stab_slews(b: list[f32], landed: bool, spooled_up: bool) -> void {
    let dt: f32 = b[S_IN_DT]
    let zero: f32 = 0.0
    let mn: f32 = if landed { zero } else { b[S_MANTHR_MIN] }
    _slew(b, S_THR_MIN_V, 0.05, mn, dt)
    if spooled_up {
        _slew(b, S_THR_MAX_V, 0.5, 1.0, dt)
    } else {
        b[S_THR_MAX_V] = 0.0
    }
    let hte: f32 = b[S_HTE]
    if _finite(hte) { _slew(b, S_HOVER_V, 0.05, hte, dt) }
}

#: A `hover_thrust_estimate`: valid ones are clamped to [0.05, 0.9], invalid ones fall back to MPC_THR_HOVER.
@compile
@ieee
pub fn stab_hover_estimate(b: list[f32], hover: f32, valid: bool) -> void {
    b[S_HTE] = if valid { _constrain(hover, 0.05, 0.9) } else { b[S_THR_HOVER] }
}

#: mc_rate_control acro: the rate setpoint from superexpo sticks and the thrust from the throttle, into
#: `S_OUT_RATES` and `S_OUT_THRUST`.
@compile
@ieee
pub fn acro_setpoint(b: list[f32]) -> void {
    let roll: f32 = b[S_IN_MAN]
    let pitch: f32 = b[S_IN_MAN + 1]
    let yaw: f32 = b[S_IN_MAN + 2]
    let thr: f32 = b[S_IN_MAN + 3]
    let e: f32 = b[S_ACRO_EXPO]
    let g: f32 = b[S_ACRO_SUPEXPO]
    let ey: f32 = b[S_ACRO_EXPO_Y]
    let gy: f32 = b[S_ACRO_SUPEXPOY]
    let r0: f32 = b[S_ACRO_MAX]
    let r1: f32 = b[S_ACRO_MAX + 1]
    let r2: f32 = b[S_ACRO_MAX + 2]
    b[S_OUT_RATES] = superexpo(roll, e, g) * r0
    b[S_OUT_RATES + 1] = superexpo(-pitch, e, g) * r1
    b[S_OUT_RATES + 2] = superexpo(yaw, ey, gy) * r2
    let one: f32 = 1.0
    let half: f32 = 0.5
    b[S_OUT_THRUST] = -(thr + one) * half
}
