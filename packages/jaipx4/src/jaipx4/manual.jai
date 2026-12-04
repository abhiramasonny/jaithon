#: JaiPX4 manual flight tasks: PX4's FlightTaskManualAltitude, ManualAltitudeSmoothVel, ManualPosition and
#: ManualAcceleration with Sticks, StickTiltXY, StickYaw, StickAccelerationXY and ManualVelocitySmoothingZ, on auto.jai's buffers.
from std.linalg import f32, vec3
from std.math import fabs, sqrt
from jaipx4.fmath import finite as _finite, fmin as _min, fmax as _max, constrain as _constrain, nan as _nan
from jaipx4.outer import sinf, cosf, wrap_pi
from jaipx4.motion import tanf, vs_reset, vs_update_durations, vs_update_traj
from jaipx4.sticks import expo_deadzone, sy_init, sy_reset, sy_ekf_reset, sy_generate

const FLT_EPS: f32 = 1.1920928955078125e-07
const BIG: f32 = 3.0e38
const ONE_G: f32 = 9.80665
const TIMEOUT_US: int = 500000

#: Task indices (auto.jai's `TASK_*`).
const TASK_MANUAL_ALTITUDE: int = 2
const TASK_MANUAL_ALTITUDE_SMOOTH_VEL: int = 3
const TASK_MANUAL_POSITION: int = 4
const TASK_MANUAL_ACCELERATION: int = 5

#: auto.jai slots the manual tasks share (compiled code reads only its own module's constants).
const F_DELTA_XY: int = 10
const F_DELTA_HEADING: int = 16
const F_DIST_BOTTOM: int = 18
const P_ACC_HOR: int = 40
const P_ACC_UP_MAX: int = 41
const P_ACC_DOWN_MAX: int = 42
const P_LAND_SPEED: int = 47
const P_LAND_ALT2: int = 50
const P_TKO_SPEED: int = 54
const P_Z_VEL_MAX_DN: int = 57
const P_Z_VEL_MAX_UP: int = 58
const L_POS: int = 75
const L_VEL: int = 78
const L_ACC: int = 81
const T_POS: int = 86
const T_VEL: int = 89
const T_ACC: int = 92
const T_YAW: int = 95
const T_DIST_BOTTOM: int = 96
const T_DIST_GROUND: int = 97
const T_DT: int = 98
const T_POS_SP: int = 99
const T_VEL_SP: int = 102
const T_ACC_SP: int = 105
const T_JERK_SP: int = 108
const T_YAW_SP: int = 111
const T_YAWSPEED_SP: int = 112
const T_CON_UP: int = 113
const T_CON_DN: int = 114
const I_NOW: int = 0
const I_TIMESTAMP: int = 3
const I_XY_RESET: int = 5
const I_Z_RESET: int = 7
const T_COUNTERS: int = 18
const B_T_CON_WANT: int = 21

#: motion.jai VelocitySmoothing and sticks.jai StickYaw offsets.
const VS_MAX_JERK: int = 1
const VS_MAX_ACCEL: int = 2
const VS_MAX_VEL: int = 3
const VS_J: int = 4
const VS_A: int = 5
const VS_V: int = 6
const VS_X: int = 7
const VS_INIT_V: int = 11
const VS_INIT_X: int = 12
const SY_OUT_YAWSPEED: int = 11
const SY_OUT_YAW: int = 12

#: Float32 inputs: `vehicle_local_position` extras, the manual_control_setpoint sticks (roll, pitch, yaw, throttle),
#: vehicle_local_position_setpoint velocity and the takeoff_status tilt limit.
pub const F_UNAIDED: int = 250
pub const F_HAGL_MIN: int = 251
pub const F_HAGL_MAX_Z: int = 252
pub const F_HAGL_MAX_XY: int = 253
pub const F_VXY_MAX: int = 254
pub const F_STICKS: int = 255
pub const F_LPSP_V: int = 259
pub const F_TILT_LIMIT: int = 262
#: Parameters (`P_TILT_MAXACC` is StickTiltXY's maximum acceleration from MPC_MAN_TILT_MAX).
pub const P_DEADZONE: int = 263
pub const P_TILT_MAXACC: int = 264
pub const P_MAN_TILT_TAU: int = 265
pub const P_MAN_Y_MAX: int = 266
pub const P_MAN_Y_TAU: int = 267
pub const P_HOLD_MAX_Z: int = 268
pub const P_HOLD_MAX_XY: int = 269
pub const P_Z_P: int = 270
pub const P_JERK_MAX: int = 271
pub const P_VEL_MANUAL: int = 272
pub const P_VEL_MAN_SIDE: int = 273
pub const P_VEL_MAN_BACK: int = 274
pub const P_LAND_ALT1_RAW: int = 275
pub const P_MAN_TILT_MAX: int = 276
#: Task state, reset when a task is constructed.
pub const M_START: int = 277
const M_UNAIDED: int = 277
const M_VSP_FB: int = 278
const M_STICK: int = 281
const M_TILT_ALPHA: int = 285
const M_TILT_STATE: int = 286
const M_SY: int = 288
const M_MIN_DIST: int = 301
const M_MAX_DIST: int = 302
const M_DIST_LOCK: int = 303
const M_VS: int = 304
const M_LOCKED: int = 321
const M_VEL_FB: int = 322
const M_POS_EST: int = 323
const M_ACC_UP: int = 324
const M_ACC_DN: int = 325
const M_VEL_UP: int = 326
const M_VEL_DN: int = 327
const M_SA_TILT: int = 328
const M_SA_SX: int = 329
const M_SA_SY: int = 331
const M_SA_SV: int = 333
const M_SA_BRAKE: int = 335
const M_SA_POS: int = 337
const M_SA_VEL: int = 339
const M_SA_ACC: int = 341
const M_SA_ACC_PREV: int = 343
const M_SA_VCONS: int = 345
pub const F_SIZE: int = 346

#: Int slots: MPC_POS_MODE, MPC_ALT_MODE, publication generations (manual_control_setpoint, failsafe_flags,
#: takeoff_status), the vehicle_local_position_setpoint timestamp (-1 before the first), then task state.
pub const I_POS_MODE: int = 32
pub const I_ALT_MODE: int = 33
pub const I_STICK_GEN: int = 34
pub const I_FS_GEN: int = 35
pub const I_TKO_GEN: int = 36
pub const I_LPSP_TS: int = 37
pub const M_I_START: int = 38
const M_STICK_SEEN: int = 38
const M_FS_SEEN: int = 39
const M_TKO_SEEN: int = 40
const M_Z_CNT: int = 41
const M_XY_CNT: int = 42
pub const I_SIZE: int = 43

#: Bool slots: manual_control_setpoint `valid`, failsafe_flags `manual_control_signal_lost`, then task state.
pub const B_STICK_VALID: int = 22
pub const B_FS_LOST: int = 23
pub const M_B_START: int = 24
const M_AVAIL: int = 24
const M_TERRAIN_HOLD: int = 25
const M_Z_TERRAIN: int = 26
const M_Z_TERRAIN_PREV: int = 27
const M_LOCK: int = 28
pub const B_SIZE: int = 29

@ieee
fn _inf() -> f32 {
    let i: f32 = BIG * 10.0
    return i
}

@ieee
fn _fminf(a: f32, b: f32) -> f32 {
    if a != a { return b }
    if b != b { return a }
    return if a < b { a } else { b }
}

@ieee
fn _sq2(x: f32, y: f32) -> f32 {
    let s: f32 = 0.0
    return s + x * x + y * y
}

@ieee
fn _len2(x: f32, y: f32) -> f32 {
    return sqrt(_sq2(x, y))
}

@ieee
fn _isign(x: f32) -> int {
    var s = 0
    if 0.0 < x { s += 1 }
    if x < 0.0 { s -= 1 }
    return s
}

@ieee
fn _interpolate(value: f32, x_low: f32, x_high: f32, y_low: f32, y_high: f32) -> f32 {
    if value <= x_low { return y_low }
    if value > x_high { return y_high }
    let a: f32 = (y_high - y_low) / (x_high - x_low)
    let b: f32 = y_low - a * x_low
    return a * value + b
}

#: Sticks::rotateIntoHeadingFrameXY on the pair at `o`.
@ieee
fn _rotate(f: list[f32], o: int, yaw: f32, yaw_sp: f32) -> void {
    let r = if _finite(yaw_sp) { yaw_sp } else { yaw }
    let s = sinf(r)
    let c = cosf(r)
    let x: f32 = f[o]
    let y: f32 = f[o + 1]
    let z: f32 = 0.0
    let ns: f32 = -s
    f[o] = z + c * x + ns * y
    f[o + 1] = z + s * x + c * y
}

#: Sticks::limitStickUnitLengthXY on the pair at `o`.
@ieee
fn _limit_unit(f: list[f32], o: int) -> void {
    let x: f32 = f[o]
    let y: f32 = f[o + 1]
    let vl = _len2(x, y)
    if vl > 1.0 {
        let one: f32 = 1.0
        let k: f32 = one / vl
        f[o] = x * k
        f[o + 1] = y * k
    }
}

@ieee
fn _slew(f: list[f32], o: int, target: f32, dt: f32) -> f32 {
    let rate: f32 = f[o]
    let v: f32 = f[o + 1]
    let dmax: f32 = rate * dt
    let d = _constrain(target - v, -dmax, dmax)
    let n: f32 = v + d
    f[o + 1] = n
    return n
}

@ieee
fn _alpha_set(f: list[f32], o: int, dt: f32, tau: f32) -> void {
    let den: f32 = tau + dt
    if den > FLT_EPS { f[o] = dt / den }
}

@ieee
fn _expo(f: list[f32], k: int) -> f32 {
    let v: f32 = f[M_STICK + k]
    let e: f32 = 0.6
    let dz: f32 = f[P_DEADZONE]
    return expo_deadzone(v, e, dz)
}

#: StickTiltXY's maximum acceleration from MPC_MAN_TILT_MAX (`StickTiltXY::updateParams`).
@compile
@ieee
pub fn man_init_params(f: list[f32]) -> void {
    let pi: f32 = 3.141592653589793
    let k: f32 = pi / 180.0
    let deg: f32 = f[P_MAN_TILT_MAX]
    let tilt: f32 = _constrain(deg, 0.0, 89.0) * k
    let g: f32 = ONE_G
    f[P_TILT_MAXACC] = _constrain(tanf(tilt), 0.02, 3.0) * g
}

#: Construct the manual task members (every FlightModeManager `_initTask`).
@compile
@ieee
pub fn man_reset(f: list[f32], iv: list[int], b: list[bool]) -> void {
    for k in M_START..F_SIZE { f[k] = 0.0 }
    for k in M_I_START..I_SIZE { iv[k] = 0 }
    for k in M_B_START..B_SIZE { b[k] = false }
    let ymax: f32 = f[P_MAN_Y_MAX]
    let ytau: f32 = f[P_MAN_Y_TAU]
    sy_init(f, M_SY, ymax, ytau)
    let inf = _inf()
    let n = _nan()
    f[M_MIN_DIST] = -inf
    f[M_MAX_DIST] = inf
    f[M_DIST_LOCK] = n
    f[M_SA_BRAKE + 1] = 1.0
    f[M_SA_POS] = n
    f[M_SA_POS + 1] = n
    f[M_SA_SV] = f[P_ACC_HOR]
    f[M_SA_SV + 1] = f[P_VEL_MANUAL]
    f[M_SA_VCONS] = inf
}

#: FlightTask::_evaluateVehicleLocalPosition's unaided heading and _evaluateVehicleLocalPositionSetpoint.
@compile
@ieee
pub fn man_base_inputs(f: list[f32], iv: list[int]) -> void {
    let now = iv[I_NOW]
    let age = now - iv[I_TIMESTAMP]
    if age >= 0 and age < TIMEOUT_US { f[M_UNAIDED] = f[F_UNAIDED] }
    let ts = iv[I_LPSP_TS]
    let sp_age = now - ts
    if ts >= 0 and sp_age >= 0 and sp_age < TIMEOUT_US {
        for k in 0..3 { f[M_VSP_FB + k] = f[F_LPSP_V + k] }
    } else {
        let n = _nan()
        for k in 0..3 { f[M_VSP_FB + k] = n }
    }
}

@ieee
fn _sticks_update(f: list[f32], iv: list[int], b: list[bool]) -> void {
    let gen = iv[I_STICK_GEN]
    if gen > 0 and gen != iv[M_STICK_SEEN] {
        iv[M_STICK_SEEN] = gen
        var fin = true
        for k in 0..4 {
            let v: f32 = f[F_STICKS + k]
            f[M_STICK + k] = v
            if not _finite(v) { fin = false }
        }
        b[M_AVAIL] = b[B_STICK_VALID] and fin
    } else {
        let fg = iv[I_FS_GEN]
        if fg > 0 and fg != iv[M_FS_SEEN] {
            iv[M_FS_SEEN] = fg
            if b[B_FS_LOST] { b[M_AVAIL] = false }
        }
    }
    if not b[M_AVAIL] {
        for k in 0..4 { f[M_STICK + k] = 0.0 }
    }
}

#: FlightTaskManualAltitude::updateInitialize after the base (and ManualPosition's horizontal requirement).
@compile
@ieee
pub fn man_update_initialize(f: list[f32], iv: list[int], b: list[bool], task: int) -> bool {
    _sticks_update(f, iv, b)
    let pz: f32 = f[T_POS + 2]
    let vz: f32 = f[T_VEL + 2]
    let yaw: f32 = f[T_YAW]
    var ret = b[M_AVAIL] and _finite(pz) and _finite(vz) and _finite(yaw)
    if task == TASK_MANUAL_POSITION {
        let px: f32 = f[T_POS]
        let py: f32 = f[T_POS + 1]
        let vx: f32 = f[T_VEL]
        let vy: f32 = f[T_VEL + 1]
        ret = ret and _finite(px) and _finite(py) and _finite(vx) and _finite(vy)
    }
    return ret
}

@ieee
fn _constraints_from_estimator(f: list[f32]) -> void {
    let hmin: f32 = f[F_HAGL_MIN]
    f[M_MIN_DIST] = if _finite(hmin) { hmin } else { -_inf() }
    let mx: f32 = f[M_MAX_DIST]
    let hz: f32 = f[F_HAGL_MAX_Z]
    if not _finite(mx) and _finite(hz) { f[M_MAX_DIST] = hz }
}

@ieee
fn _vs_set_position(f: list[f32], pos: f32) -> void {
    f[M_VS + VS_X] = pos
    f[M_VS + VS_INIT_X] = pos
}

#: ManualVelocitySmoothingZ::setCurrentPosition.
@ieee
fn _mvs_set_position(f: list[f32], b: list[bool], pos: f32) -> void {
    _vs_set_position(f, pos)
    f[M_POS_EST] = pos
    if b[M_LOCK] { f[M_LOCKED] = pos }
}

@ieee
fn _sa_reset_velocity(f: list[f32], x: f32, y: f32) -> void {
    if _finite(x) and _finite(y) {
        f[M_SA_VEL] = x
        f[M_SA_VEL + 1] = y
    }
}

#: The activate() chain of the manual task `task` after FlightTask::activate, with the last setpoint in `L_*`.
@compile
@ieee
pub fn man_activate(f: list[f32], iv: list[int], b: list[bool], task: int) -> void {
    let n = _nan()
    f[T_YAW_SP] = n
    f[T_YAWSPEED_SP] = 0.0
    f[T_ACC_SP] = 0.0
    f[T_ACC_SP + 1] = 0.0
    f[T_ACC_SP + 2] = n
    let pz: f32 = f[T_POS + 2]
    f[T_POS_SP + 2] = pz
    f[T_VEL_SP + 2] = 0.0
    b[M_TERRAIN_HOLD] = false
    f[M_DIST_LOCK] = n
    let yaw: f32 = f[T_YAW]
    let unaided: f32 = f[M_UNAIDED]
    sy_reset(f, M_SY, yaw, unaided)
    f[T_CON_UP] = f[P_Z_VEL_MAX_UP]
    f[T_CON_DN] = f[P_Z_VEL_MAX_DN]
    b[B_T_CON_WANT] = false
    _constraints_from_estimator(f)
    if task == TASK_MANUAL_POSITION {
        f[T_POS_SP] = f[T_POS]
        f[T_POS_SP + 1] = f[T_POS + 1]
        f[T_VEL_SP] = 0.0
        f[T_VEL_SP + 1] = 0.0
    }
    if task == TASK_MANUAL_ALTITUDE_SMOOTH_VEL or task == TASK_MANUAL_ACCELERATION {
        let lz: f32 = f[L_POS + 2]
        let lvz: f32 = f[L_VEL + 2]
        let laz: f32 = f[L_ACC + 2]
        let vz: f32 = f[T_VEL + 2]
        let az: f32 = f[T_ACC + 2]
        let z_last = if _finite(lz) { lz } else { pz }
        let vz_last = if _finite(lvz) { lvz } else { vz }
        let az_last = if _finite(laz) { laz } else { az }
        vs_reset(f, M_VS, az_last, vz_last, z_last)
        b[M_LOCK] = false
        f[M_LOCKED] = n
    }
    if task == TASK_MANUAL_ACCELERATION {
        f[M_SA_POS] = n
        f[M_SA_POS + 1] = n
        let lvx: f32 = f[L_VEL]
        let lvy: f32 = f[L_VEL + 1]
        if _finite(lvx) and _finite(lvy) {
            _sa_reset_velocity(f, lvx, lvy)
        } else {
            let vx: f32 = f[T_VEL]
            let vy: f32 = f[T_VEL + 1]
            _sa_reset_velocity(f, vx, vy)
        }
        let lax: f32 = f[L_ACC]
        let lay: f32 = f[L_ACC + 1]
        var ax: f32 = lax
        var ay: f32 = lay
        if not (_finite(lax) and _finite(lay)) {
            ax = f[T_ACC]
            ay = f[T_ACC + 1]
        }
        if _finite(ax) and _finite(ay) {
            f[M_SA_SX + 1] = ax
            f[M_SA_SY + 1] = ay
        }
    }
}

@ieee
fn _check_ekf_resets(f: list[f32], iv: list[int], b: list[bool], task: int) -> void {
    let smooth = task == TASK_MANUAL_ALTITUDE_SMOOTH_VEL or task == TASK_MANUAL_ACCELERATION
    let acc = task == TASK_MANUAL_ACCELERATION
    if iv[I_XY_RESET] != iv[T_COUNTERS] {
        if acc {
            let dx: f32 = f[F_DELTA_XY]
            let dy: f32 = f[F_DELTA_XY + 1]
            let px: f32 = f[M_SA_POS]
            let py: f32 = f[M_SA_POS + 1]
            f[M_SA_POS] = px + dx
            f[M_SA_POS + 1] = py + dy
        }
        iv[T_COUNTERS] = iv[I_XY_RESET]
    }
    if iv[I_XY_RESET + 1] != iv[T_COUNTERS + 1] {
        if acc {
            let vx: f32 = f[T_VEL]
            let vy: f32 = f[T_VEL + 1]
            _sa_reset_velocity(f, vx, vy)
        }
        iv[T_COUNTERS + 1] = iv[I_XY_RESET + 1]
    }
    if iv[I_XY_RESET + 2] != iv[T_COUNTERS + 2] {
        if smooth {
            let pz: f32 = f[T_POS + 2]
            _mvs_set_position(f, b, pz)
        }
        iv[T_COUNTERS + 2] = iv[I_XY_RESET + 2]
    }
    if iv[I_XY_RESET + 3] != iv[T_COUNTERS + 3] {
        f[M_DIST_LOCK] = _nan()
        iv[T_COUNTERS + 3] = iv[I_XY_RESET + 3]
        f[T_DIST_BOTTOM] = _nan()
    }
    if iv[I_XY_RESET + 4] != iv[T_COUNTERS + 4] {
        if smooth {
            let vz: f32 = f[T_VEL + 2]
            f[M_VS + VS_V] = vz
            f[M_VS + VS_INIT_V] = vz
        }
        iv[T_COUNTERS + 4] = iv[I_XY_RESET + 4]
    }
    if iv[I_XY_RESET + 5] != iv[T_COUNTERS + 5] {
        let dpsi: f32 = f[F_DELTA_HEADING]
        let ysp: f32 = f[T_YAW_SP]
        if _finite(ysp) { f[T_YAW_SP] = wrap_pi(ysp + dpsi) }
        sy_ekf_reset(f, M_SY, dpsi)
        iv[T_COUNTERS + 5] = iv[I_XY_RESET + 5]
    }
}

@ieee
fn _scale_sticks(f: list[f32], task: int) -> void {
    let inf = _inf()
    let pup: f32 = f[P_Z_VEL_MAX_UP]
    let pdn: f32 = f[P_Z_VEL_MAX_DN]
    let up = _fminf(pup, inf)
    let dn = _fminf(pdn, inf)
    let thr: f32 = f[M_STICK + 3]
    let vmax = if thr < 0.0 { dn } else { up }
    let te = _expo(f, 3)
    f[T_VEL_SP + 2] = vmax * -te
    if task != TASK_MANUAL_POSITION { return }
    let sx = _expo(f, 1)
    let sy = _expo(f, 0)
    f[T_VEL_SP] = sx
    f[T_VEL_SP + 1] = sy
    _limit_unit(f, T_VEL_SP)
    let manual: f32 = f[P_VEL_MANUAL]
    let side: f32 = f[P_VEL_MAN_SIDE]
    let back: f32 = f[P_VEL_MAN_BACK]
    if side >= 0.0 {
        let y: f32 = f[T_VEL_SP + 1]
        f[T_VEL_SP + 1] = y * (side / manual)
    }
    let x0: f32 = f[T_VEL_SP]
    if back >= 0.0 and x0 < 0.0 { f[T_VEL_SP] = x0 * (back / manual) }
    let vmx: f32 = f[F_VXY_MAX]
    var scale: f32 = manual
    if _finite(vmx) { scale = _constrain(scale, 0.3, vmx) }
    let x: f32 = f[T_VEL_SP]
    let y: f32 = f[T_VEL_SP + 1]
    f[T_VEL_SP] = x * scale
    f[T_VEL_SP + 1] = y * scale
    let yaw: f32 = f[T_YAW]
    let ysp: f32 = f[T_YAW_SP]
    _rotate(f, T_VEL_SP, yaw, ysp)
}

@ieee
fn _update_yaw(f: list[f32]) -> void {
    let stick = _expo(f, 2)
    let yaw: f32 = f[T_YAW]
    let dt: f32 = f[T_DT]
    let unaided: f32 = f[M_UNAIDED]
    let ysp: f32 = f[T_YAW_SP]
    sy_generate(f, M_SY, stick, yaw, dt, unaided, ysp)
    f[T_YAWSPEED_SP] = f[M_SY + SY_OUT_YAWSPEED]
    f[T_YAW_SP] = f[M_SY + SY_OUT_YAW]
}

@ieee
fn _update_xy(f: list[f32]) -> void {
    let o = M_TILT_STATE
    let pitch: f32 = f[M_STICK + 1]
    let roll: f32 = f[M_STICK]
    f[T_ACC_SP] = pitch
    f[T_ACC_SP + 1] = roll
    _limit_unit(f, T_ACC_SP)
    let dt: f32 = f[T_DT]
    let tau: f32 = f[P_MAN_TILT_TAU]
    _alpha_set(f, M_TILT_ALPHA, dt, tau)
    let a: f32 = f[M_TILT_ALPHA]
    for k in 0..2 {
        let s: f32 = f[o + k]
        let x: f32 = f[T_ACC_SP + k]
        let n: f32 = s + a * (x - s)
        f[o + k] = n
        f[T_ACC_SP + k] = n
    }
    let yaw: f32 = f[T_YAW]
    let ysp: f32 = f[T_YAW_SP]
    _rotate(f, T_ACC_SP, yaw, ysp)
    let m: f32 = f[P_TILT_MAXACC]
    let x: f32 = f[T_ACC_SP]
    let y: f32 = f[T_ACC_SP + 1]
    f[T_ACC_SP] = x * m
    f[T_ACC_SP + 1] = y * m
}

@ieee
fn _respect_min_altitude(f: list[f32]) -> void {
    let dtb: f32 = f[T_DIST_BOTTOM]
    let mn: f32 = f[M_MIN_DIST]
    if _finite(dtb) and dtb < mn {
        let pz: f32 = f[T_POS + 2]
        f[T_POS_SP + 2] = pz - (mn - dtb)
    }
}

@ieee
fn _terrain_following(f: list[f32], b: list[bool], brake: bool, stopped: bool) -> void {
    let lock: f32 = f[M_DIST_LOCK]
    let dtb: f32 = f[T_DIST_BOTTOM]
    let pz: f32 = f[T_POS + 2]
    if brake and stopped and not _finite(lock) {
        f[T_POS_SP + 2] = pz
        _respect_min_altitude(f)
        let sz: f32 = f[T_POS_SP + 2]
        f[M_DIST_LOCK] = dtb - (sz - pz)
    } elif brake and _finite(lock) {
        let delta: f32 = lock - dtb
        f[T_POS_SP + 2] = pz - delta
    } else {
        let n = _nan()
        f[M_DIST_LOCK] = n
        f[T_POS_SP + 2] = n
    }
    let sz: f32 = f[T_POS_SP + 2]
    b[M_Z_TERRAIN] = _finite(sz)
}

@ieee
fn _respect_max_altitude(f: list[f32]) -> void {
    let dtb: f32 = f[T_DIST_BOTTOM]
    if not _finite(dtb) { return }
    let zp: f32 = f[P_Z_P]
    let mx: f32 = f[M_MAX_DIST]
    let up: f32 = f[P_Z_VEL_MAX_UP]
    let dn: f32 = f[P_Z_VEL_MAX_DN]
    let vc: f32 = zp * (mx - dtb)
    if _finite(mx) {
        f[T_CON_UP] = _constrain(vc, -dn, up)
    } else {
        f[T_CON_UP] = up
    }
    let te = _expo(f, 3)
    if dtb > mx and not te < FLT_EPS { f[T_VEL_SP + 2] = _constrain(-vc, 0.0, dn) }
    f[T_CON_DN] = dn
}

@ieee
fn _update_altitude_lock(f: list[f32], iv: list[int], b: list[bool]) -> void {
    b[M_Z_TERRAIN] = false
    let te = _expo(f, 3)
    let brake = fabs(te) <= FLT_EPS
    let hz: f32 = f[P_HOLD_MAX_Z]
    let vz: f32 = f[T_VEL + 2]
    let stopped = hz < FLT_EPS or fabs(vz) < hz
    let dtb: f32 = f[T_DIST_BOTTOM]
    let pz: f32 = f[T_POS + 2]
    let mode = iv[I_ALT_MODE]
    if mode == 2 {
        let vx: f32 = f[T_VEL]
        let vy: f32 = f[T_VEL + 1]
        let spd = _len2(vx, vy)
        let sx = _expo(f, 1)
        let sy = _expo(f, 0)
        let stick_input = _len2(sx, sy) > 0.001
        let hxy: f32 = f[P_HOLD_MAX_XY]
        if b[M_TERRAIN_HOLD] {
            let too_fast = spd > hxy
            if stick_input or too_fast or not _finite(dtb) {
                b[M_TERRAIN_HOLD] = false
                let lock: f32 = f[M_DIST_LOCK]
                if _finite(lock) and _finite(dtb) {
                    f[T_POS_SP + 2] = pz - (lock - dtb)
                } else {
                    f[T_POS_SP + 2] = pz
                }
                f[M_DIST_LOCK] = _nan()
            }
        } else {
            let half: f32 = 0.5
            let not_moving = spd < half * hxy and stopped
            if not stick_input and not_moving and _finite(dtb) {
                b[M_TERRAIN_HOLD] = true
                let sz: f32 = f[T_POS_SP + 2]
                if _finite(sz) { f[M_DIST_LOCK] = dtb - (sz - pz) }
            }
        }
    }
    if (mode == 1 or b[M_TERRAIN_HOLD]) and _finite(dtb) {
        _terrain_following(f, b, brake, stopped)
    } else {
        let sz: f32 = f[T_POS_SP + 2]
        if brake and stopped and not _finite(sz) {
            f[T_POS_SP + 2] = pz
            let mn: f32 = f[M_MIN_DIST]
            if _finite(dtb) and dtb < mn {
                _terrain_following(f, b, brake, stopped)
            } else {
                f[M_DIST_LOCK] = _nan()
            }
        } elif _finite(sz) and brake {
            if iv[I_Z_RESET] != iv[M_Z_CNT] {
                f[T_POS_SP + 2] = pz
                iv[M_Z_CNT] = iv[I_Z_RESET]
            }
        } else {
            f[T_POS_SP + 2] = _nan()
        }
    }
    _respect_max_altitude(f)
}

@ieee
fn _ground_slowdown(f: list[f32]) -> void {
    let dg: f32 = f[T_DIST_GROUND]
    if not _finite(dg) { return }
    let a2: f32 = f[P_LAND_ALT2]
    let a1: f32 = f[P_LAND_ALT1_RAW]
    let ls: f32 = f[P_LAND_SPEED]
    let ts: f32 = f[P_TKO_SPEED]
    let cdn: f32 = f[T_CON_DN]
    let cup: f32 = f[T_CON_UP]
    let down = _interpolate(dg, a2, a1, ls, cdn)
    let up = _interpolate(dg, a2, a1, ts, cup)
    let vz: f32 = f[T_VEL_SP + 2]
    f[T_VEL_SP + 2] = _constrain(vz, -up, down)
}

@ieee
fn _altitude_setpoints(f: list[f32], iv: list[int], b: list[bool]) -> void {
    _update_yaw(f)
    _update_xy(f)
    _update_altitude_lock(f, iv, b)
    _ground_slowdown(f)
}

@ieee
fn _update_xy_lock(f: list[f32], iv: list[int]) -> void {
    let vx: f32 = f[T_VEL]
    let vy: f32 = f[T_VEL + 1]
    let norm = _len2(vx, vy)
    let sx: f32 = f[T_VEL_SP]
    let sy: f32 = f[T_VEL_SP + 1]
    let brake = _len2(sx, sy) < FLT_EPS
    let hxy: f32 = f[P_HOLD_MAX_XY]
    let stopped = hxy < FLT_EPS or norm < hxy
    let px: f32 = f[T_POS_SP]
    let py: f32 = f[T_POS_SP + 1]
    let locked = _finite(px) and _finite(py)
    if brake and stopped and not locked {
        f[T_POS_SP] = f[T_POS]
        f[T_POS_SP + 1] = f[T_POS + 1]
    } elif locked and brake {
        if iv[I_XY_RESET] != iv[M_XY_CNT] {
            f[T_POS_SP] = f[T_POS]
            f[T_POS_SP + 1] = f[T_POS + 1]
            iv[M_XY_CNT] = iv[I_XY_RESET]
        }
    } else {
        let n = _nan()
        f[T_POS_SP] = n
        f[T_POS_SP + 1] = n
    }
}

@ieee
fn _smooth_vel_setpoints(f: list[f32], iv: list[int], b: list[bool]) -> void {
    f[M_VS + VS_MAX_JERK] = f[P_JERK_MAX]
    f[M_ACC_UP] = f[P_ACC_UP_MAX]
    f[M_VEL_UP] = f[T_CON_UP]
    f[M_ACC_DN] = f[P_ACC_DOWN_MAX]
    f[M_VEL_DN] = f[T_CON_DN]
    f[M_VEL_FB] = f[M_VSP_FB + 2]
    f[M_POS_EST] = f[T_POS + 2]
    _altitude_setpoints(f, iv, b)
    let dt: f32 = f[T_DT]
    let target: f32 = f[T_VEL_SP + 2]
    _mvsz_update(f, b, dt, target)
    f[T_JERK_SP + 2] = f[M_VS + VS_J]
    f[T_ACC_SP + 2] = f[M_VS + VS_A]
    f[T_VEL_SP + 2] = f[M_VS + VS_V]
    if b[M_Z_TERRAIN] {
        let sz: f32 = f[T_POS_SP + 2]
        _mvs_set_position(f, b, sz)
    } else {
        if b[M_Z_TERRAIN_PREV] {
            let pz: f32 = f[T_POS + 2]
            _mvs_set_position(f, b, pz)
        }
        f[T_POS_SP + 2] = f[M_LOCKED]
    }
    b[M_Z_TERRAIN_PREV] = b[M_Z_TERRAIN]
}

#: ManualVelocitySmoothingZ::update.
@ieee
fn _mvsz_update(f: list[f32], b: list[bool], dt: f32, target: f32) -> void {
    if target < 0.0 {
        f[M_VS + VS_MAX_ACCEL] = f[M_ACC_UP]
        f[M_VS + VS_MAX_VEL] = f[M_VEL_UP]
    } else {
        f[M_VS + VS_MAX_ACCEL] = f[M_ACC_DN]
        f[M_VS + VS_MAX_VEL] = f[M_VEL_DN]
    }
    let v: f32 = f[M_VS + VS_V]
    let a: f32 = f[M_VS + VS_A]
    if fabs(v) < 0.1 and fabs(a) < 0.2 and fabs(target) <= FLT_EPS {
        b[M_LOCK] = true
        f[M_LOCKED] = f[M_VS + VS_X]
    } else {
        if b[M_LOCK] {
            let fb: f32 = f[M_VEL_FB]
            f[M_VS + VS_V] = fb
            f[M_VS + VS_INIT_V] = fb
            b[M_LOCK] = false
            f[M_LOCKED] = _nan()
        }
        let est: f32 = f[M_POS_EST]
        _vs_set_position(f, est)
    }
    vs_update_durations(f, M_VS, target)
    let one: f32 = 1.0
    vs_update_traj(f, M_VS, dt, one)
}

#: ManualVelocitySmoothingZ on a manual task buffer: `reset(accel, vel, pos)` with the limits (jerk, accel up and
#: down, velocity up and down), for unit tests.
@compile
@ieee
pub fn mvsz_reset(
    f: list[f32],
    b: list[bool],
    accel: f32,
    vel: f32,
    pos: f32,
    jerk: f32,
    acc_up: f32,
    acc_dn: f32,
    vel_up: f32,
    vel_dn: f32
) -> void {
    f[M_VS + VS_MAX_JERK] = jerk
    f[M_ACC_UP] = acc_up
    f[M_ACC_DN] = acc_dn
    f[M_VEL_UP] = vel_up
    f[M_VEL_DN] = vel_dn
    vs_reset(f, M_VS, accel, vel, pos)
    b[M_LOCK] = false
    f[M_LOCKED] = _nan()
}

#: ManualVelocitySmoothingZ::update(dt, velocity_target); returns getCurrentPosition (the locked position).
@compile
@ieee
pub fn mvsz_update(f: list[f32], b: list[bool], dt: f32, target: f32) -> f32 {
    _mvsz_update(f, b, dt, target)
    return f[M_LOCKED]
}

#: StickTiltXY::generateAccelerationSetpoints from a constructed manual task buffer (MPC_MAN_TILT_MAX in
#: `P_MAN_TILT_MAX`, `man_init_params` run); the acceleration is (x, y, 0).
@compile
@ieee
pub fn stick_tilt_xy(f: list[f32], pitch: f32, roll: f32, dt: f32, yaw: f32, yaw_sp: f32) -> vec3 {
    f[M_STICK] = roll
    f[M_STICK + 1] = pitch
    f[T_DT] = dt
    f[T_YAW] = yaw
    f[T_YAW_SP] = yaw_sp
    _update_xy(f)
    let x: f32 = f[T_ACC_SP]
    let y: f32 = f[T_ACC_SP + 1]
    return vec3(x, y, 0.0)
}

@ieee
fn _sa_generate(f: list[f32], iv: list[int]) -> void {
    let dt: f32 = f[T_DT]
    let manual: f32 = f[P_VEL_MANUAL]
    let cons: f32 = f[M_SA_VCONS]
    let vcons = _slew(f, M_SA_SV, cons, dt)
    f[M_SA_VCONS] = manual
    let vsc = _fminf(manual, vcons)
    let acc_hor: f32 = f[P_ACC_HOR]
    let asc0: f32 = acc_hor * (vsc / manual)
    let two: f32 = 2.0
    let asc: f32 = asc0 * two
    let sx0 = _expo(f, 1)
    let sy0 = _expo(f, 0)
    f[M_SA_ACC] = sx0
    f[M_SA_ACC + 1] = sy0
    _limit_unit(f, M_SA_ACC)
    let side: f32 = f[P_VEL_MAN_SIDE]
    let back: f32 = f[P_VEL_MAN_BACK]
    if side >= 0.0 {
        let y: f32 = f[M_SA_ACC + 1]
        f[M_SA_ACC + 1] = y * (side / manual)
    }
    let x0: f32 = f[M_SA_ACC]
    if back >= 0.0 and x0 < 0.0 { f[M_SA_ACC] = x0 * (back / manual) }
    let yaw: f32 = f[T_YAW]
    let ysp: f32 = f[T_YAW_SP]
    _rotate(f, M_SA_ACC, yaw, ysp)
    let sx: f32 = f[M_SA_ACC]
    let sy: f32 = f[M_SA_ACC + 1]
    var ax: f32 = sx * asc
    var ay: f32 = sy * asc
    let dcoef: f32 = asc / vsc
    _alpha_set(f, M_SA_BRAKE, dt, 0.8)
    let ba: f32 = f[M_SA_BRAKE]
    let bs: f32 = f[M_SA_BRAKE + 1]
    var target: f32 = 1.0
    if _sq2(sx, sy) < FLT_EPS { target = _max(2.0, sqrt(manual)) }
    let state: f32 = bs + ba * (target - bs)
    f[M_SA_BRAKE + 1] = state
    let dc: f32 = dcoef * state
    var vx: f32 = f[M_SA_VEL]
    var vy: f32 = f[M_SA_VEL + 1]
    let vn = _len2(vx, vy)
    var ux: f32 = 0.0
    var uy: f32 = 0.0
    let eps5: f32 = 1e-5
    if vn > eps5 {
        let one: f32 = 1.0
        let k: f32 = one / vn
        ux = vx * k
        uy = vy * k
    }
    var sl: f32 = vn
    if vn < 0.0 {
        sl = 0.0
    } elif vn < 1.0 {
        sl = sqrt(vn)
    }
    let bx: f32 = ux * sl
    let by: f32 = uy * sl
    let bscale = _interpolate(state, 1.0, 2.0, 0.0, 1.0)
    let one: f32 = 1.0
    let rest: f32 = one - bscale
    let mx: f32 = bscale * bx + rest * vx
    let my: f32 = bscale * by + rest * vy
    var dx: f32 = dc * mx
    var dy: f32 = dc * my
    let px: f32 = f[M_SA_ACC_PREV]
    let py: f32 = f[M_SA_ACC_PREV + 1]
    let flip = _sq2(ax, ay) < FLT_EPS or _isign(px) != _isign(ax) or _isign(py) != _isign(ay)
    let dn2: f32 = _sq2(dx, dy)
    if flip and _sq2(vx, vy) < dn2 * dt * dt {
        dx = 0.0
        dy = 0.0
        vx = 0.0
        vy = 0.0
    }
    ax = ax - dx
    ay = ay - dy
    let ddx: f32 = ax - px
    let ddy: f32 = ay - py
    let dlen = _len2(ddx, ddy)
    var dirx: f32 = 0.0
    var diry: f32 = 0.0
    if dlen > eps5 {
        let k: f32 = one / dlen
        dirx = ddx * k
        diry = ddy * k
    }
    let jerk: f32 = f[P_JERK_MAX]
    f[M_SA_SX] = fabs(dirx) * jerk
    f[M_SA_SY] = fabs(diry) * jerk
    ax = _slew(f, M_SA_SX, ax, dt)
    ay = _slew(f, M_SA_SY, ay, dt)
    let tg = iv[I_TKO_GEN]
    if tg > 0 and tg != iv[M_TKO_SEEN] {
        iv[M_TKO_SEEN] = tg
        let tl: f32 = f[F_TILT_LIMIT]
        let g: f32 = ONE_G
        f[M_SA_TILT] = tanf(tl) * g
    }
    let al = _len2(ax, ay)
    let tmax: f32 = f[M_SA_TILT]
    if al > tmax {
        let k: f32 = tmax / al
        ax = ax * k
        ay = ay * k
    }
    vx = vx + ax * dt
    vy = vy + ay * dt
    f[M_SA_ACC] = ax
    f[M_SA_ACC + 1] = ay
    let moving = _sq2(vx, vy) > FLT_EPS
    let spx: f32 = f[M_SA_POS]
    let spy: f32 = f[M_SA_POS + 1]
    let locked = _finite(spx) and _finite(spy)
    if not moving and not locked {
        f[M_SA_POS] = f[T_POS]
        f[M_SA_POS + 1] = f[T_POS + 1]
    }
    if moving and locked {
        let n = _nan()
        f[M_SA_POS] = n
        f[M_SA_POS + 1] = n
        let fx: f32 = f[M_VSP_FB]
        let fy: f32 = f[M_VSP_FB + 1]
        if _finite(fx) and _finite(fy) {
            vx = fx
            vy = fy
        }
    }
    f[M_SA_VEL] = vx
    f[M_SA_VEL + 1] = vy
    f[M_SA_ACC_PREV] = ax
    f[M_SA_ACC_PREV + 1] = ay
}

@ieee
fn _sa_set_velocity_constraint(f: list[f32], vel: f32) -> void {
    let c: f32 = f[M_SA_VCONS]
    if vel < c and vel >= FLT_EPS { f[M_SA_VCONS] = vel }
}

#: The update() chain of the manual task `task` (after updateInitialize).
@compile
@ieee
pub fn man_update(f: list[f32], iv: list[int], b: list[bool], task: int) -> bool {
    let acc = task == TASK_MANUAL_ACCELERATION
    if acc { f[M_MAX_DIST] = f[F_HAGL_MAX_XY] }
    _check_ekf_resets(f, iv, b, task)
    _constraints_from_estimator(f)
    _scale_sticks(f, task)
    if task == TASK_MANUAL_ALTITUDE_SMOOTH_VEL or acc {
        _smooth_vel_setpoints(f, iv, b)
    } elif task == TASK_MANUAL_POSITION {
        _altitude_setpoints(f, iv, b)
        let n = _nan()
        for k in 0..3 { f[T_ACC_SP + k] = n }
        _update_xy_lock(f, iv)
    } else {
        _altitude_setpoints(f, iv, b)
    }
    let thr: f32 = f[M_STICK + 3]
    b[B_T_CON_WANT] = thr > 0.3
    f[M_MAX_DIST] = _inf()
    if acc {
        let hmx: f32 = f[F_HAGL_MAX_XY]
        var ratio: f32 = 0.0
        if _finite(hmx) and hmx > FLT_EPS {
            let db: f32 = f[F_DIST_BOTTOM]
            ratio = db / hmx
        }
        let thr_ratio: f32 = 0.8
        let vmx: f32 = f[F_VXY_MAX]
        if ratio > thr_ratio {
            let manual: f32 = f[P_VEL_MANUAL]
            let vxy_max = _min(vmx, manual)
            _sa_set_velocity_constraint(f, _interpolate(ratio, thr_ratio, 1.0, vxy_max, 2.0))
        } elif _finite(vmx) {
            _sa_set_velocity_constraint(f, vmx)
        }
        _sa_generate(f, iv)
        for k in 0..2 {
            f[T_POS_SP + k] = f[M_SA_POS + k]
            f[T_VEL_SP + k] = f[M_SA_VEL + k]
            f[T_ACC_SP + k] = f[M_SA_ACC + k]
        }
        b[B_T_CON_WANT] = thr > 0.3
    }
    return true
}
