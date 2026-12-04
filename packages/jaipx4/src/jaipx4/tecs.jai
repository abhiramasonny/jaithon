#: JaiPX4 TECS: PX4's total energy control system for fixed-wing pitch and throttle (TECSAirspeedFilter,
#: TECSAltitudeReferenceModel with ManualVelocitySmoothingZ, TECSControl and the TECS wrapper) in float32 on one buffer.
#: Port of PX4 src/lib/tecs/TECS.cpp and src/lib/motion_planning/ManualVelocitySmoothingZ.cpp, Copyright (c) PX4 Development Team, BSD-3-Clause (see packages/jaipx4/NOTICE-PX4).
from std.linalg import f32, round32, zeros32
from std.math import fabs
from jaipx4.fmath import finite as _finite, fmin as _min, fmax as _max, constrain as _constrain, nan as _nan
from jaipx4.motion import vs_reset, vs_update_durations, vs_update_traj, max_speed_from_distance

#: `jaipx4.motion`'s VelocitySmoothing slots, mirrored because compiled code cannot read another module's constants.
pub const MV_MAX_JERK: int = 1
pub const MV_MAX_ACCEL: int = 2
pub const MV_MAX_VEL: int = 3
pub const MV_A: int = 5
pub const MV_V: int = 6
pub const MV_X: int = 7
pub const MV_INIT_V: int = 11
pub const MV_INIT_X: int = 12
pub const MV_SIZE: int = 17

const FLT_EPS: f32 = 1.1920928955078125e-07
const ONE_G: f32 = 9.80665
const JERK_MAX: f32 = 1000.0
const DT_MIN: f32 = 0.001
const DT_MAX: f32 = 1.0
const KG00: f32 = 1.91940287
const KG01: f32 = 0.25925926
const KG10: f32 = 2.11640212
const KG11: f32 = 0.67179101
const TWO_TO_64: f32 = 18446744073709551616.0

#: TECSControl::Param slots.
pub const TP_MAX_SINK: int = 0
pub const TP_MIN_SINK: int = 1
pub const TP_MAX_CLIMB: int = 2
pub const TP_VERT_ACC: int = 3
pub const TP_EAS_TRIM: int = 4
pub const TP_TAS_MIN: int = 5
pub const TP_TAS_STALL: int = 6
pub const TP_TAS_MAX: int = 7
pub const TP_TAS_TRIM: int = 8
pub const TP_PITCH_MAX: int = 9
pub const TP_PITCH_MIN: int = 10
pub const TP_LEVEL_PITCH: int = 11
pub const TP_THR_TRIM: int = 12
pub const TP_THR_MAX: int = 13
pub const TP_THR_MIN: int = 14
pub const TP_ALT_GAIN: int = 15
pub const TP_ALT_FF: int = 16
pub const TP_ASPD_GAIN: int = 17
pub const TP_STE_TC: int = 18
pub const TP_SEB_FF: int = 19
pub const TP_SPEED_WEIGHT: int = 20
pub const TP_I_PITCH: int = 21
pub const TP_PITCH_DAMP: int = 22
pub const TP_I_THR: int = 23
pub const TP_THR_DAMP: int = 24
pub const TP_THR_SLEW: int = 25
pub const TP_LOAD_CORR: int = 26
pub const TP_LOAD: int = 27
pub const TP_FAST: int = 28

#: TECSAltitudeReferenceModel::Param, TECSAirspeedFilter::Param and the wrapper's own settings.
pub const TR_CLIMB_TGT: int = 29
pub const TR_SINK_TGT: int = 30
pub const TR_VERT_ACC: int = 31
pub const TR_MAX_CLIMB: int = 32
pub const TR_MAX_SINK: int = 33
pub const TA_EAS_TRIM: int = 34
pub const TW_EAS_MIN: int = 35
pub const TW_EAS_STALL: int = 36
pub const TW_EAS_MAX: int = 37
pub const TW_FD_ALT_ERR: int = 38
pub const TW_FD: int = 39

#: Airspeed filter state, reference model state (two VelocitySmoothing blocks and the z smoother's settings).
pub const TF_SPEED: int = 40
pub const TF_RATE: int = 41
pub const TM_HR_DIRECT: int = 42
pub const TM_ACC_UP: int = 43
pub const TM_ACC_DOWN: int = 44
pub const TM_VEL_UP: int = 45
pub const TM_VEL_DOWN: int = 46
pub const TM_LOCKED: int = 47
pub const TM_FEEDBACK: int = 48
pub const TM_ESTIMATE: int = 49
pub const TM_ALT: int = 50
pub const TM_VEL: int = 67

#: TECSControl state and debug output.
pub const TC_STE_TAU: int = 84
pub const TC_STE_ALPHA: int = 85
pub const TC_STE: int = 86
pub const TC_PITCH_I: int = 87
pub const TC_FD_PREV: int = 88
pub const TC_THR_I: int = 89
pub const TC_PITCH_SP: int = 90
pub const TC_THR_SP: int = 91
pub const TC_UNDERSPEED: int = 92
pub const TD_ALT_RATE: int = 93
pub const TD_TAS_RATE: int = 94
pub const TD_STE_EST: int = 95
pub const TD_STE_SP: int = 96
pub const TD_SEB_EST: int = 97
pub const TD_SEB_SP: int = 98
pub const TD_PITCH_I: int = 99
pub const TD_THR_I: int = 100

#: TECS::DebugOutput beyond the control part.
pub const TS_TAS_SP: int = 101
pub const TS_TAS: int = 102
pub const TS_TAS_RATE: int = 103
pub const TS_ALT_REF: int = 104
pub const TS_HR_REF: int = 105
pub const TS_HR_DIRECT: int = 106
pub const TS_FD: int = 107

#: TECS::Input slots.
pub const TI_ALT: int = 108
pub const TI_ALT_RATE: int = 109
pub const TI_ALT_SP: int = 110
pub const TI_ALT_RATE_SP: int = 111
pub const TI_EAS: int = 112
pub const TI_ACCEL: int = 113
pub const TI_EAS_SP: int = 114
pub const TI_EAS2TAS: int = 115
pub const TI_THR_MIN: int = 116
pub const TI_THR_MAX: int = 117
pub const TI_THR_TRIM: int = 118
pub const TI_PITCH_MIN: int = 119
pub const TI_PITCH_MAX: int = 120
pub const TI_CLIMB_TGT: int = 121
pub const TI_SINK_TGT: int = 122

#: TECSControl::Setpoint and TECSControl::Input of one control step.
pub const CS_ALT: int = 123
pub const CS_ALT_RATE: int = 124
pub const CS_HR_DIRECT: int = 125
pub const CS_TAS_SP: int = 126
pub const CI_ALT: int = 127
pub const CI_ALT_RATE: int = 128
pub const CI_TAS: int = 129
pub const CI_TAS_RATE: int = 130

const E_SPE_SP: int = 131
const E_SPE_EST: int = 132
const E_SKE_SP: int = 133
const E_SKE_EST: int = 134
const E_SEB_SP: int = 135
const E_SEB_EST: int = 136
const E_STE_SP: int = 137
const E_STE_EST: int = 138
pub const T_SIZE: int = 139

#: Int slots: the wrapper's last update time, fast descend start time, and the current time (us).
pub const TT_UPDATE: int = 0
pub const TT_FD_START: int = 1
pub const TT_NOW: int = 2
pub const TT_SIZE: int = 3

#: Flag slots: airspeed enabled, underspeed detection enabled, the z smoother's position lock.
pub const TB_AIRSPEED: int = 0
pub const TB_UNDERSPEED: int = 1
pub const TB_LOCK: int = 2
pub const TB_SIZE: int = 3

@ieee
fn _valid_dt(dt: f32) -> bool {
    return _finite(dt) and dt > FLT_EPS
}

@ieee
fn _lerp(a: f32, b: f32, s: f32) -> f32 {
    let one: f32 = 1.0
    return (one - s) * a + s * b
}

@ieee
fn _fmaxf(a: f32, b: f32) -> f32 {
    if a != a { return b }
    if b != b { return a }
    return if a > b { a } else { b }
}

@ieee
fn _sign_no_zero(x: f32) -> f32 {
    let zero: f32 = 0.0
    var s: f32 = 0.0
    if zero <= x { s = s + 1.0 }
    if x < zero { s = s - 1.0 }
    return s
}

@ieee
fn _interpolate(v: f32, x_low: f32, x_high: f32, y_low: f32, y_high: f32) -> f32 {
    if v <= x_low { return y_low }
    if v > x_high { return y_high }
    let a: f32 = (y_high - y_low) / (x_high - x_low)
    let b: f32 = y_low - a * x_low
    return a * v + b
}

@ieee
fn _us_to_f32(diff: int) -> f32 {
    if diff < 0 {
        let big: f32 = TWO_TO_64
        return big
    }
    let d: f32 = diff
    return d
}

#: `TECSAirspeedFilter::initialize`.
@compile
@ieee
pub fn tecs_af_initialize(f: list[f32], eas: f32, eas_trim: f32, sensor: bool) -> void {
    if sensor and _finite(eas) {
        f[TF_SPEED] = eas
    } else {
        f[TF_SPEED] = eas_trim
    }
    f[TF_RATE] = 0.0
}

#: `TECSAirspeedFilter::update`: the steady-state Kalman filter on airspeed and its rate.
@compile
@ieee
pub fn tecs_af_update(
    f: list[f32],
    dt: f32,
    eas: f32,
    eas_rate: f32,
    eas_trim: f32,
    sensor: bool
) -> void {
    if not _valid_dt(dt) { return }
    var airspeed = eas_trim
    if _finite(eas) and sensor { airspeed = eas }
    var derivative: f32 = 0.0
    if _finite(eas_rate) and sensor { derivative = eas_rate }
    let speed: f32 = f[TF_SPEED]
    let rate: f32 = f[TF_RATE]
    let p0: f32 = speed + dt * rate
    let p1: f32 = rate
    let i0: f32 = airspeed - p0
    let i1: f32 = derivative - p1
    let k00: f32 = KG00
    let k01: f32 = KG01
    let k10: f32 = KG10
    let k11: f32 = KG11
    var n0: f32 = p0 + dt * (k00 * i0 + k01 * i1)
    var n1: f32 = p1 + dt * (k10 * i0 + k11 * i1)
    if n0 < FLT_EPS {
        n0 = 0.0
        let desired: f32 = (-p0 / dt - k01 * i1) / k00
        n1 = p1 + dt * (k10 * desired + k11 * i1)
    }
    f[TF_SPEED] = n0
    f[TF_RATE] = n1
}

@ieee
fn _mv_reset(f: list[f32], b: list[bool], accel: f32, vel: f32, pos: f32) -> void {
    vs_reset(f, TM_VEL, accel, vel, pos)
    b[TB_LOCK] = false
    f[TM_LOCKED] = _nan()
}

@ieee
fn _vs_set_velocity(f: list[f32], o: int, v: f32) -> void {
    f[o + MV_V] = v
    f[o + MV_INIT_V] = v
}

@ieee
fn _vs_set_position(f: list[f32], o: int, x: f32) -> void {
    f[o + MV_X] = x
    f[o + MV_INIT_X] = x
}

@ieee
fn _mv_update(f: list[f32], b: list[bool], dt: f32, target: f32) -> void {
    if target < 0.0 {
        f[TM_VEL + MV_MAX_ACCEL] = f[TM_ACC_UP]
        f[TM_VEL + MV_MAX_VEL] = f[TM_VEL_UP]
    } else {
        f[TM_VEL + MV_MAX_ACCEL] = f[TM_ACC_DOWN]
        f[TM_VEL + MV_MAX_VEL] = f[TM_VEL_DOWN]
    }
    let v: f32 = f[TM_VEL + MV_V]
    let a: f32 = f[TM_VEL + MV_A]
    let v_lock: f32 = 0.1
    let a_lock: f32 = 0.2
    if fabs(v) < v_lock and fabs(a) < a_lock and fabs(target) <= FLT_EPS {
        b[TB_LOCK] = true
        f[TM_LOCKED] = f[TM_VEL + MV_X]
    } else {
        if b[TB_LOCK] {
            let fb: f32 = f[TM_FEEDBACK]
            _vs_set_velocity(f, TM_VEL, fb)
            b[TB_LOCK] = false
            f[TM_LOCKED] = _nan()
        }
        let est: f32 = f[TM_ESTIMATE]
        _vs_set_position(f, TM_VEL, est)
    }
    vs_update_durations(f, TM_VEL, target)
    vs_update_traj(f, TM_VEL, dt, 1.0)
}

#: `TECSAltitudeReferenceModel::initialize`: both trajectories restart at the given altitude and rate.
@compile
@ieee
pub fn tecs_ref_initialize(f: list[f32], b: list[bool], alt: f32, alt_rate: f32) -> void {
    let a: f32 = if _finite(alt) { alt } else { 0.0 }
    let r: f32 = if _finite(alt_rate) { alt_rate } else { 0.0 }
    vs_reset(f, TM_ALT, 0.0, r, a)
    _mv_reset(f, b, 0.0, r, a)
}

#: `TECSAltitudeReferenceModel::update` with the reference parameters from the buffer.
@compile
@ieee
pub fn tecs_ref_update(
    f: list[f32],
    b: list[bool],
    dt: f32,
    sp_alt: f32,
    sp_alt_rate: f32,
    altitude: f32,
    height_rate: f32
) -> void {
    if not _valid_dt(dt) { return }
    let current_alt: f32 = if _finite(altitude) { altitude } else { 0.0 }
    let vacc: f32 = f[TR_VERT_ACC]
    let max_climb: f32 = f[TR_MAX_CLIMB]
    let max_sink: f32 = f[TR_MAX_SINK]
    f[TM_VEL + MV_MAX_JERK] = JERK_MAX
    f[TM_ACC_UP] = vacc
    f[TM_ACC_DOWN] = vacc
    f[TM_VEL_UP] = max_sink
    f[TM_VEL_DOWN] = max_climb
    f[TM_ALT + MV_MAX_JERK] = JERK_MAX
    f[TM_ALT + MV_MAX_ACCEL] = vacc
    f[TM_ALT + MV_MAX_VEL] = _fmaxf(max_climb, max_sink)
    f[TM_FEEDBACK] = sp_alt_rate
    var control_altitude = true
    var altitude_setpoint = sp_alt
    if not _finite(sp_alt) and not _finite(sp_alt_rate) {
        _mv_reset(f, b, 0.0, 0.0, current_alt)
        altitude_setpoint = current_alt
    } elif _finite(sp_alt_rate) {
        f[TM_ESTIMATE] = current_alt
        _mv_update(f, b, dt, sp_alt_rate)
        altitude_setpoint = f[TM_LOCKED]
        control_altitude = _finite(altitude_setpoint)
    } else {
        _mv_reset(f, b, 0.0, height_rate, altitude_setpoint)
    }
    if control_altitude {
        let climb_tgt: f32 = f[TR_CLIMB_TGT]
        let sink_tgt: f32 = f[TR_SINK_TGT]
        let target_climb = _min(climb_tgt, max_climb)
        let target_sink = _min(sink_tgt, max_sink)
        let traj_alt: f32 = f[TM_ALT + MV_X]
        let delta: f32 = altitude_setpoint - traj_alt
        let zero: f32 = 0.0
        var hr_target: f32 = _sign_no_zero(delta) *
            max_speed_from_distance(JERK_MAX, vacc, fabs(delta), zero)
        hr_target = _constrain(hr_target, -target_sink, target_climb)
        vs_update_durations(f, TM_ALT, hr_target)
        vs_update_traj(f, TM_ALT, dt, 1.0)
        f[TM_HR_DIRECT] = _nan()
    } else {
        let v: f32 = f[TM_VEL + MV_V]
        _vs_set_velocity(f, TM_ALT, v)
        _vs_set_position(f, TM_ALT, current_alt)
        f[TM_HR_DIRECT] = v
    }
}

@ieee
fn _ste_max(f: list[f32]) -> f32 {
    let c: f32 = f[TP_MAX_CLIMB]
    return _max(c, FLT_EPS) * ONE_G
}

@ieee
fn _ste_min(f: list[f32]) -> f32 {
    let s: f32 = f[TP_MIN_SINK]
    return -_max(s, FLT_EPS) * ONE_G
}

@ieee
fn _airspeed_output(f: list[f32], b: list[bool], tas_sp: f32, tas: f32) -> f32 {
    var out: f32 = 0.0
    if b[TB_AIRSPEED] {
        let fd: f32 = f[TP_FAST]
        let half: f32 = 0.5
        let k: f32 = fd * half + half
        let m = _max(tas, FLT_EPS)
        let max_rate: f32 = k * _ste_max(f) / m
        let min_rate: f32 = k * _ste_min(f) / m
        let gain: f32 = f[TP_ASPD_GAIN]
        out = _constrain((tas_sp - tas) * gain, min_rate, max_rate)
    }
    return out
}

@ieee
fn _altitude_output(f: list[f32]) -> f32 {
    let alt_ref: f32 = f[CS_ALT]
    let alt_rate_ref: f32 = f[CS_ALT_RATE]
    let alt: f32 = f[CI_ALT]
    let gain: f32 = f[TP_ALT_GAIN]
    let ff: f32 = f[TP_ALT_FF]
    let max_sink: f32 = f[TP_MAX_SINK]
    let max_climb: f32 = f[TP_MAX_CLIMB]
    let out: f32 = (alt_ref - alt) * gain + ff * alt_rate_ref
    return _constrain(out, -max_sink, max_climb)
}

@ieee
fn _detect_underspeed(f: list[f32], b: list[bool]) -> void {
    if not b[TB_UNDERSPEED] or not b[TB_AIRSPEED] {
        f[TC_UNDERSPEED] = 0.0
        return
    }
    let stall: f32 = f[TP_TAS_STALL]
    let tas_min: f32 = f[TP_TAS_MIN]
    let tas: f32 = f[CI_TAS]
    let two: f32 = 2.0
    let three: f32 = 3.0
    let half: f32 = 0.5
    let start: f32 = (stall + two * tas_min) / three
    let complete = _fmaxf(half * (stall + start), start - two)
    f[TC_UNDERSPEED] = _interpolate(tas, complete, start, 1.0, 0.0)
}

@ieee
fn _outer_loops(f: list[f32], b: list[bool], hr_direct: f32) -> void {
    let tas_sp: f32 = f[CS_TAS_SP]
    let tas: f32 = f[CI_TAS]
    let tas_rate_sp = _airspeed_output(f, b, tas_sp, tas)
    var alt_rate_sp = hr_direct
    if not _finite(hr_direct) { alt_rate_sp = _altitude_output(f) }
    let alt_rate: f32 = f[CI_ALT_RATE]
    let tas_rate: f32 = f[CI_TAS_RATE]
    let g: f32 = ONE_G
    f[E_SPE_SP] = alt_rate_sp * g
    f[E_SKE_SP] = tas * tas_rate_sp
    f[E_SPE_EST] = alt_rate * g
    f[E_SKE_EST] = tas * tas_rate
    _detect_underspeed(f, b)
    f[TD_ALT_RATE] = alt_rate_sp
    f[TD_TAS_RATE] = tas_rate_sp
}

@ieee
fn _pitch_speed_weight(f: list[f32], b: list[bool]) -> f32 {
    let w: f32 = f[TP_SPEED_WEIGHT]
    var weight = _constrain(w, 0.0, 2.0)
    let ratio: f32 = f[TC_UNDERSPEED]
    let fd: f32 = f[TP_FAST]
    let max_ratio = _fmaxf(ratio, fd)
    let two: f32 = 2.0
    let one: f32 = 1.0
    weight = max_ratio * two + (one - max_ratio) * weight
    if not b[TB_AIRSPEED] { weight = 0.0 }
    return weight
}

@ieee
fn _pitch_seb(f: list[f32], b: list[bool]) -> void {
    let weight = _pitch_speed_weight(f, b)
    let two: f32 = 2.0
    let one: f32 = 1.0
    let spe_w = _constrain(two - weight, 0.0, 2.0)
    let ske_w = _constrain(weight, 0.0, 2.0)
    let tas_sp: f32 = f[CS_TAS_SP]
    let tas: f32 = f[CI_TAS]
    let tas_trim: f32 = f[TP_TAS_TRIM]
    let capped = _min(tas_sp, _max(tas_trim, tas))
    let fade = _constrain(ske_w - one, 0.0, 1.0)
    let pitch_tas_sp = _lerp(capped, tas_sp, fade)
    let ske_sp: f32 = tas * _airspeed_output(f, b, pitch_tas_sp, tas)
    let accelerates = tas > tas_trim and tas < tas_sp
    let gain: f32 = if accelerates { fade } else { 1.0 }
    let ske_est0: f32 = f[E_SKE_EST]
    let ske_est: f32 = ske_est0 * gain
    let spe_sp: f32 = f[E_SPE_SP]
    let spe_est: f32 = f[E_SPE_EST]
    f[E_SEB_SP] = spe_sp * spe_w - ske_sp * ske_w
    f[E_SEB_EST] = spe_est * spe_w - ske_est * ske_w
}

@ieee
fn _climb_angle_to_seb_rate(f: list[f32]) -> f32 {
    let tas: f32 = f[CI_TAS]
    let tas_min: f32 = f[TP_TAS_MIN]
    return _max(_max(tas, tas_min), FLT_EPS) * ONE_G
}

@ieee
fn _pitch_update(f: list[f32], dt: f32) -> void {
    let fd: f32 = f[TP_FAST]
    let fd_prev: f32 = f[TC_FD_PREV]
    var integ: f32 = f[TC_PITCH_I]
    if fd < fd_prev and fd_prev > FLT_EPS { integ = integ * (fd / fd_prev) }
    f[TC_FD_PREV] = fd
    let gain: f32 = f[TP_I_PITCH]
    if gain > FLT_EPS {
        let seb_sp: f32 = f[E_SEB_SP]
        let seb_est: f32 = f[E_SEB_EST]
        var input: f32 = (seb_sp - seb_est) * gain / _climb_angle_to_seb_rate(f)
        if not _finite(input) { input = 0.0 }
        let pitch_sp: f32 = f[TC_PITCH_SP]
        let pitch_max: f32 = f[TP_PITCH_MAX]
        let pitch_min: f32 = f[TP_PITCH_MIN]
        let zero: f32 = 0.0
        if pitch_sp >= pitch_max {
            input = _min(input, zero)
        } elif pitch_sp <= pitch_min {
            input = _max(input, zero)
        }
        integ = integ + input * dt
        if not _finite(integ) { integ = 0.0 }
    } else {
        integ = 0.0
    }
    f[TC_PITCH_I] = integ
}

@ieee
fn _pitch_output(f: list[f32]) -> f32 {
    let seb_sp: f32 = f[E_SEB_SP]
    let seb_est: f32 = f[E_SEB_EST]
    let damp: f32 = f[TP_PITCH_DAMP]
    let ff: f32 = f[TP_SEB_FF]
    let integ: f32 = f[TC_PITCH_I]
    let level: f32 = f[TP_LEVEL_PITCH]
    let correction: f32 = (seb_sp - seb_est) * damp + ff * seb_sp
    var unc: f32 = correction / _climb_angle_to_seb_rate(f) + integ + level
    if not _finite(unc) { unc = integ + level }
    let pitch_min: f32 = f[TP_PITCH_MIN]
    let pitch_max: f32 = f[TP_PITCH_MAX]
    return _constrain(unc, pitch_min, pitch_max)
}

@ieee
fn _ste_rate(f: list[f32]) -> void {
    let spe_sp: f32 = f[E_SPE_SP]
    let ske_sp: f32 = f[E_SKE_SP]
    let corr: f32 = f[TP_LOAD_CORR]
    let load: f32 = f[TP_LOAD]
    let one: f32 = 1.0
    var sp: f32 = spe_sp + ske_sp
    sp = sp + corr * (load - one)
    f[E_STE_SP] = _constrain(sp, _ste_min(f), _ste_max(f))
    f[E_STE_EST] = f[TC_STE]
}

@ieee
fn _ste_to_throttle(f: list[f32]) -> f32 {
    let one: f32 = 1.0
    return one / (_ste_max(f) - _ste_min(f))
}

@ieee
fn _throttle_update(f: list[f32], b: list[bool], dt: f32) -> void {
    let s2t = _ste_to_throttle(f)
    if b[TB_AIRSPEED] {
        let gain: f32 = f[TP_I_THR]
        if gain > FLT_EPS {
            let sp: f32 = f[E_STE_SP]
            let est: f32 = f[E_STE_EST]
            let ratio: f32 = f[TC_UNDERSPEED]
            let one: f32 = 1.0
            let zero: f32 = 0.0
            var input: f32 = (sp - est) * gain * dt * s2t * (one - ratio)
            let thr_sp: f32 = f[TC_THR_SP]
            let thr_max: f32 = f[TP_THR_MAX]
            let thr_min: f32 = f[TP_THR_MIN]
            if thr_sp >= thr_max { input = _min(zero, input) }
            if thr_sp <= thr_min { input = _max(zero, input) }
            let integ: f32 = f[TC_THR_I]
            f[TC_THR_I] = if _finite(input) { integ + input } else { 0.0 }
        } else {
            f[TC_THR_I] = 0.0
        }
    }
}

@ieee
fn _throttle_output(f: list[f32], b: list[bool]) -> f32 {
    let s2t = _ste_to_throttle(f)
    let thr_max: f32 = f[TP_THR_MAX]
    let thr_min: f32 = f[TP_THR_MIN]
    let thr_trim: f32 = f[TP_THR_TRIM]
    let above: f32 = (thr_max - thr_trim) / _ste_max(f)
    let below: f32 = (thr_trim - thr_min) / _ste_min(f)
    let sp: f32 = f[E_STE_SP]
    let est: f32 = f[E_STE_EST]
    var predicted: f32 = 0.0
    if sp >= FLT_EPS {
        predicted = thr_trim + sp * above
    } else {
        predicted = thr_trim - sp * below
    }
    let damp: f32 = f[TP_THR_DAMP]
    var thr: f32 = (sp - est) * damp * s2t + predicted
    let integ: f32 = f[TC_THR_I]
    if b[TB_AIRSPEED] {
        thr = thr + integ
    } else {
        let zero: f32 = 0.0
        thr = thr + _max(zero, integ)
    }
    let ratio: f32 = f[TC_UNDERSPEED]
    let one: f32 = 1.0
    thr = ratio * thr_max + (one - ratio) * thr
    return _constrain(thr, thr_min, thr_max)
}

@ieee
fn _throttle_control(f: list[f32], b: list[bool], dt: f32) -> void {
    let spe_est: f32 = f[E_SPE_EST]
    let ske_est: f32 = f[E_SKE_EST]
    let raw: f32 = spe_est + ske_est
    let tau: f32 = f[TP_STE_TC]
    let den: f32 = tau + dt
    if den > FLT_EPS { f[TC_STE_ALPHA] = dt / den }
    f[TC_STE_TAU] = tau
    let s: f32 = f[TC_STE]
    let alpha: f32 = f[TC_STE_ALPHA]
    f[TC_STE] = s + alpha * (raw - s)
    _ste_rate(f)
    let fd: f32 = f[TP_FAST]
    let thr_min: f32 = f[TP_THR_MIN]
    let thr_max: f32 = f[TP_THR_MAX]
    let one: f32 = 1.0
    var thr = thr_min
    if not one - fd < FLT_EPS {
        _throttle_update(f, b, dt)
        thr = (one - fd) * _throttle_output(f, b) + fd * thr_min
    }
    let slew: f32 = f[TP_THR_SLEW]
    if fabs(slew) > FLT_EPS {
        let limit: f32 = dt * (thr_max - thr_min) * slew
        let last: f32 = f[TC_THR_SP]
        thr = _constrain(thr, last - limit, last + limit)
    }
    f[TC_THR_SP] = _constrain(thr, thr_min, thr_max)
    f[TD_STE_EST] = f[E_STE_EST]
    f[TD_STE_SP] = f[E_STE_SP]
    f[TD_THR_I] = f[TC_THR_I]
}

#: `TECSControl::resetIntegrals`.
@compile
@ieee
pub fn tecs_reset_integrals(f: list[f32]) -> void {
    f[TC_PITCH_I] = 0.0
    f[TC_THR_I] = 0.0
}

#: `TECSControl::initialize` on the setpoint and input in the `CS_*`/`CI_*` slots.
@compile
@ieee
pub fn tecs_control_initialize(f: list[f32], b: list[bool]) -> void {
    tecs_reset_integrals(f)
    _outer_loops(f, b, _nan())
    _pitch_seb(f, b)
    f[TC_PITCH_SP] = _pitch_output(f)
    let spe_est: f32 = f[E_SPE_EST]
    let ske_est: f32 = f[E_SKE_EST]
    f[TC_STE] = spe_est + ske_est
    _ste_rate(f)
    f[TC_THR_SP] = _throttle_output(f, b)
    f[TD_STE_EST] = f[E_STE_EST]
    f[TD_STE_SP] = f[E_STE_SP]
    f[TD_THR_I] = f[TC_THR_I]
    f[TD_SEB_EST] = f[E_SEB_EST]
    f[TD_SEB_SP] = f[E_SEB_SP]
    f[TD_PITCH_I] = f[TC_PITCH_I]
}

#: `TECSControl::update` on the setpoint and input in the `CS_*`/`CI_*` slots.
@compile
@ieee
pub fn tecs_control_update(f: list[f32], b: list[bool], dt: f32) -> void {
    if not _valid_dt(dt) { return }
    let hr_direct: f32 = f[CS_HR_DIRECT]
    _outer_loops(f, b, hr_direct)
    _pitch_seb(f, b)
    _pitch_update(f, dt)
    let pitch_sp = _pitch_output(f)
    let vacc: f32 = f[TP_VERT_ACC]
    let tas: f32 = f[CI_TAS]
    let increment: f32 = dt * vacc / _max(tas, FLT_EPS)
    let last: f32 = f[TC_PITCH_SP]
    var limited = _constrain(pitch_sp, last - increment, last + increment)
    let pitch_min: f32 = f[TP_PITCH_MIN]
    let pitch_max: f32 = f[TP_PITCH_MAX]
    limited = _constrain(limited, pitch_min, pitch_max)
    f[TC_PITCH_SP] = limited
    f[TD_SEB_EST] = f[E_SEB_EST]
    f[TD_SEB_SP] = f[E_SEB_SP]
    f[TD_PITCH_I] = f[TC_PITCH_I]
    _throttle_control(f, b, dt)
}

@ieee
fn _init_control_params(f: list[f32]) -> void {
    f[TR_CLIMB_TGT] = f[TI_CLIMB_TGT]
    f[TR_SINK_TGT] = f[TI_SINK_TGT]
    let e2t: f32 = f[TI_EAS2TAS]
    let eas_min: f32 = f[TW_EAS_MIN]
    let eas_stall: f32 = f[TW_EAS_STALL]
    let eas_max: f32 = f[TW_EAS_MAX]
    let eas_trim: f32 = f[TP_EAS_TRIM]
    f[TP_TAS_MIN] = e2t * eas_min
    f[TP_TAS_STALL] = e2t * eas_stall
    f[TP_TAS_MAX] = e2t * eas_max
    f[TP_TAS_TRIM] = e2t * eas_trim
    f[TP_PITCH_MAX] = f[TI_PITCH_MAX]
    f[TP_PITCH_MIN] = f[TI_PITCH_MIN]
    f[TP_THR_TRIM] = f[TI_THR_TRIM]
    f[TP_THR_MAX] = f[TI_THR_MAX]
    f[TP_THR_MIN] = f[TI_THR_MIN]
}

@ieee
fn _tas_setpoint(f: list[f32]) -> f32 {
    let e2t: f32 = f[TI_EAS2TAS]
    let eas_sp: f32 = f[TI_EAS_SP]
    let tas_max: f32 = f[TP_TAS_MAX]
    let fd: f32 = f[TW_FD]
    return _lerp(e2t * eas_sp, tas_max, fd)
}

@ieee
fn _initialize(f: list[f32], i: list[int], b: list[bool]) -> void {
    let alt: f32 = f[TI_ALT]
    let alt_rate: f32 = f[TI_ALT_RATE]
    let eas: f32 = f[TI_EAS]
    let e2t: f32 = f[TI_EAS2TAS]
    tecs_ref_initialize(f, b, alt, alt_rate)
    let trim: f32 = f[TA_EAS_TRIM]
    tecs_af_initialize(f, eas, trim, b[TB_AIRSPEED])
    let speed: f32 = f[TF_SPEED]
    let tas: f32 = e2t * speed
    f[CS_ALT] = f[TM_ALT + MV_X]
    f[CS_ALT_RATE] = f[TM_ALT + MV_V]
    f[CS_HR_DIRECT] = _nan()
    f[CS_TAS_SP] = tas
    f[CI_ALT] = alt
    f[CI_ALT_RATE] = alt_rate
    f[CI_TAS] = tas
    f[CI_TAS_RATE] = 0.0
    tecs_control_initialize(f, b)
    f[TW_FD] = 0.0
    i[TT_FD_START] = 0
}

@ieee
fn _set_fast_descend(f: list[f32], i: list[int], b: list[bool], alt_sp: f32, alt: f32) -> void {
    let err: f32 = f[TW_FD_ALT_ERR]
    let fd: f32 = f[TW_FD]
    if _finite(alt_sp) and b[TB_AIRSPEED] and err > FLT_EPS and alt_sp + err < alt {
        let now = i[TT_NOW]
        if i[TT_FD_START] == 0 { i[TT_FD_START] = now }
        let ramp: f32 = 2000000.0
        let elapsed = _us_to_f32(now - i[TT_FD_START])
        f[TW_FD] = _constrain(_max(fd, elapsed / ramp), 0.0, 1.0)
    } elif _finite(alt_sp) and fd > FLT_EPS and err > FLT_EPS {
        let margin: f32 = 5.0
        f[TW_FD] = _constrain((alt - alt_sp - margin) / err, 0.0, 1.0)
        i[TT_FD_START] = 0
    } else {
        f[TW_FD] = 0.0
        i[TT_FD_START] = 0
    }
}

#: `TECS::update` at time `i[TT_NOW]` on the input in the `TI_*` slots: dt from the last call, a reset
#: when it is over 1 s (or the first call), fast descend, the airspeed filter, the reference model, the control
#: loops, and the status in the `TD_*`/`TS_*` slots.
@compile
@ieee
pub fn tecs_update(f: list[f32], i: list[int], b: list[bool]) -> void {
    let now = i[TT_NOW]
    let last = i[TT_UPDATE]
    let k: f32 = 1e-6
    let dt: f32 = _us_to_f32(now - last) * k
    _init_control_params(f)
    if dt < DT_MIN { return }
    var tas_sp: f32 = 0.0
    if dt > DT_MAX or last == 0 {
        _initialize(f, i, b)
        tas_sp = _tas_setpoint(f)
    } else {
        let alt_sp: f32 = f[TI_ALT_SP]
        let alt: f32 = f[TI_ALT]
        let alt_rate: f32 = f[TI_ALT_RATE]
        _set_fast_descend(f, i, b, alt_sp, alt)
        let fd: f32 = f[TW_FD]
        f[TP_FAST] = fd
        let e2t: f32 = f[TI_EAS2TAS]
        let eas: f32 = f[TI_EAS]
        let accel: f32 = f[TI_ACCEL]
        let trim: f32 = f[TA_EAS_TRIM]
        tecs_af_update(f, dt, eas, accel / e2t, trim, b[TB_AIRSPEED])
        let one: f32 = 1.0
        let half: f32 = 0.5
        let ratio: f32 = f[TC_UNDERSPEED]
        if one - fd < FLT_EPS {
            tecs_ref_initialize(f, b, alt, alt_rate)
        } elif ratio > half {
            tecs_ref_initialize(f, b, alt, alt_rate)
        } else {
            let alt_rate_sp: f32 = f[TI_ALT_RATE_SP]
            tecs_ref_update(f, b, dt, alt_sp, alt_rate_sp, alt, alt_rate)
        }
        f[CS_ALT] = f[TM_ALT + MV_X]
        f[CS_ALT_RATE] = f[TM_ALT + MV_V]
        f[CS_HR_DIRECT] = f[TM_HR_DIRECT]
        tas_sp = _tas_setpoint(f)
        f[CS_TAS_SP] = tas_sp
        let speed: f32 = f[TF_SPEED]
        let rate: f32 = f[TF_RATE]
        f[CI_ALT] = alt
        f[CI_ALT_RATE] = alt_rate
        f[CI_TAS] = e2t * speed
        f[CI_TAS_RATE] = e2t * rate
        tecs_control_update(f, b, dt)
    }
    let e2t: f32 = f[TI_EAS2TAS]
    let speed: f32 = f[TF_SPEED]
    let rate: f32 = f[TF_RATE]
    f[TS_TAS_SP] = tas_sp
    f[TS_TAS] = e2t * speed
    f[TS_TAS_RATE] = e2t * rate
    f[TS_ALT_REF] = f[TM_ALT + MV_X]
    f[TS_HR_REF] = f[TM_ALT + MV_V]
    f[TS_HR_DIRECT] = f[TM_HR_DIRECT]
    f[TS_FD] = f[TW_FD]
    i[TT_UPDATE] = now
}

#: `TECS::set_altitude_error_time_constant`.
@compile
@ieee
pub fn tecs_set_alt_time_constant(f: list[f32], tc: f32) -> void {
    let one: f32 = 1.0
    let lo: f32 = 0.1
    f[TP_ALT_GAIN] = one / _max(tc, lo)
}

#: `TECS::set_airspeed_error_time_constant`.
@compile
@ieee
pub fn tecs_set_airspeed_time_constant(f: list[f32], tc: f32) -> void {
    let one: f32 = 1.0
    let lo: f32 = 0.1
    f[TP_ASPD_GAIN] = one / _max(tc, lo)
}

#: `TECS::get_altitude_error_time_constant`.
@compile
@ieee
pub fn tecs_alt_time_constant(f: list[f32]) -> f32 {
    let one: f32 = 1.0
    let gain: f32 = f[TP_ALT_GAIN]
    return one / gain
}

#: Run `tecs_update` `steps` times over recorded rows (15 inputs each), the clock advancing by `span` every lap;
#: returns the sum of pitch and throttle setpoints in float64 (the benchmark's checksum).
@compile
@ieee
pub fn tecs_run(
    f: list[f32],
    i: list[int],
    b: list[bool],
    inputs: list[f32],
    stamps: list[int],
    span: int,
    steps: int
) -> float {
    var total = 0.0
    let rows = stamps.len()
    for k in 0..steps {
        let r = k % rows
        i[TT_NOW] = stamps[r] + k // rows * span
        for j in 0..15 { f[TI_ALT + j] = inputs[r * 15 + j] }
        tecs_update(f, i, b)
        let p: float = f[TC_PITCH_SP]
        let t: float = f[TC_THR_SP]
        total = total + (p + t)
    }
    return total
}

#: A TECS buffer with the wrapper's member defaults (TECS.hpp).
pub fn tecs_buffer() -> list[f32] {
    var f = zeros32(T_SIZE)
    let defaults: list[float] = [
        5.0,
        2.0,
        5.0,
        0.0,
        15.0,
        10.0,
        7.0,
        20.0,
        15.0,
        0.5,
        -0.5,
        0.0,
        0.0,
        1.0,
        0.1,
        0.2,
        0.0,
        0.1,
        0.1,
        1.0,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        2.0,
        2.0,
        0.0,
        2.0,
        2.0,
        15.0,
        10.0,
        7.0,
        20.0,
        -1.0,
        0.0,
    ]
    for k in 0..defaults.len() { f[k] = round32(defaults[k]) }
    f[TM_HR_DIRECT] = _nan()
    return f
}

#: PX4's TECS, with the setters and getters FwLateralLongitudinalControl uses.
#:
#: ```
#: from std.math import NAN
#: from jaipx4.tecs import Tecs
#: let t = Tecs()
#: t.enable_airspeed(true)
#: t.update(1000000, 100.0, 0.0, 110.0, NAN, 15.0, 0.0, 15.0, 1.0, 0.1, 1.0, 0.5, -0.26, 0.52, 3.0, 3.0)
#: t.pitch_setpoint()
#: ```
pub class Tecs {
    pub var f: list[f32]
    pub var i: list[int]
    pub var b: list[bool]

    pub fn init(self) {
        self.f = tecs_buffer()
        self.i = [0] * TT_SIZE
        self.b = [false] * TB_SIZE
    }

    fn _set(self, slot: int, v: float) -> void { self.f[slot] = round32(v) }

    #: `enable_airspeed`.
    pub fn enable_airspeed(self, enabled: bool) -> void { self.b[TB_AIRSPEED] = enabled }

    #: `set_detect_underspeed_enabled`.
    pub fn set_detect_underspeed_enabled(self, enabled: bool) -> void {
        self.b[TB_UNDERSPEED] = enabled
    }

    #: `resetIntegrals`.
    pub fn reset_integrals(self) -> void { tecs_reset_integrals(self.f) }

    #: `set_integrator_gain_throttle`.
    pub fn set_integrator_gain_throttle(self, v: float) -> void { self._set(TP_I_THR, v) }

    #: `set_integrator_gain_pitch`.
    pub fn set_integrator_gain_pitch(self, v: float) -> void { self._set(TP_I_PITCH, v) }

    #: `set_max_sink_rate` (control and reference model).
    pub fn set_max_sink_rate(self, v: float) -> void {
        self._set(TP_MAX_SINK, v)
        self._set(TR_MAX_SINK, v)
    }

    #: `set_min_sink_rate`.
    pub fn set_min_sink_rate(self, v: float) -> void { self._set(TP_MIN_SINK, v) }

    #: `set_max_climb_rate` (control and reference model).
    pub fn set_max_climb_rate(self, v: float) -> void {
        self._set(TP_MAX_CLIMB, v)
        self._set(TR_MAX_CLIMB, v)
    }

    #: `set_altitude_rate_ff`.
    pub fn set_altitude_rate_ff(self, v: float) -> void { self._set(TP_ALT_FF, v) }

    #: `set_altitude_error_time_constant`: the gain is `1 / max(tc, 0.1)`.
    pub fn set_altitude_error_time_constant(self, v: float) -> void {
        tecs_set_alt_time_constant(self.f, v)
    }

    #: `set_fast_descend_altitude_error`.
    pub fn set_fast_descend_altitude_error(self, v: float) -> void { self._set(TW_FD_ALT_ERR, v) }

    #: `set_equivalent_airspeed_min`.
    pub fn set_equivalent_airspeed_min(self, v: float) -> void { self._set(TW_EAS_MIN, v) }

    #: `set_equivalent_airspeed_stall`.
    pub fn set_equivalent_airspeed_stall(self, v: float) -> void { self._set(TW_EAS_STALL, v) }

    #: `set_equivalent_airspeed_max`.
    pub fn set_equivalent_airspeed_max(self, v: float) -> void { self._set(TW_EAS_MAX, v) }

    #: `set_equivalent_airspeed_trim` (control and airspeed filter).
    pub fn set_equivalent_airspeed_trim(self, v: float) -> void {
        self._set(TP_EAS_TRIM, v)
        self._set(TA_EAS_TRIM, v)
    }

    #: `set_pitch_damping`.
    pub fn set_pitch_damping(self, v: float) -> void { self._set(TP_PITCH_DAMP, v) }

    #: `set_vertical_accel_limit` (reference model and control).
    pub fn set_vertical_accel_limit(self, v: float) -> void {
        self._set(TR_VERT_ACC, v)
        self._set(TP_VERT_ACC, v)
    }

    #: `set_speed_weight`.
    pub fn set_speed_weight(self, v: float) -> void { self._set(TP_SPEED_WEIGHT, v) }

    #: `set_airspeed_error_time_constant`: the gain is `1 / max(tc, 0.1)`.
    pub fn set_airspeed_error_time_constant(self, v: float) -> void {
        tecs_set_airspeed_time_constant(self.f, v)
    }

    #: `set_throttle_damp`.
    pub fn set_throttle_damp(self, v: float) -> void { self._set(TP_THR_DAMP, v) }

    #: `set_throttle_slewrate`.
    pub fn set_throttle_slewrate(self, v: float) -> void { self._set(TP_THR_SLEW, v) }

    #: `set_roll_throttle_compensation`.
    pub fn set_roll_throttle_compensation(self, v: float) -> void { self._set(TP_LOAD_CORR, v) }

    #: `set_load_factor`.
    pub fn set_load_factor(self, v: float) -> void { self._set(TP_LOAD, v) }

    #: `set_ste_rate_time_const`.
    pub fn set_ste_rate_time_const(self, v: float) -> void { self._set(TP_STE_TC, v) }

    #: `set_seb_rate_ff_gain`.
    pub fn set_seb_rate_ff_gain(self, v: float) -> void { self._set(TP_SEB_FF, v) }

    #: `set_level_flight_pitch` [rad].
    pub fn set_level_flight_pitch(self, v: float) -> void { self._set(TP_LEVEL_PITCH, v) }

    #: `handle_alt_step`: restart the altitude reference at the new altitude.
    pub fn handle_alt_step(self, altitude: float, altitude_rate: float) -> void {
        tecs_ref_initialize(self.f, self.b, altitude, altitude_rate)
    }

    #: `update` at `now_us` with the fields of `TECS::Input` in PX4's order.
    pub fn update(
        self,
        now_us: int,
        altitude: float,
        altitude_rate: float,
        altitude_setpoint: float,
        altitude_rate_setpoint: float,
        equivalent_airspeed: float,
        speed_deriv_forward: float,
        equivalent_airspeed_setpoint: float,
        eas_to_tas: float,
        throttle_min: float,
        throttle_max: float,
        throttle_trim: float,
        pitch_min: float,
        pitch_max: float,
        target_climbrate: float,
        target_sinkrate: float
    ) -> void {
        let values = [
            altitude,
            altitude_rate,
            altitude_setpoint,
            altitude_rate_setpoint,
            equivalent_airspeed,
            speed_deriv_forward,
            equivalent_airspeed_setpoint,
            eas_to_tas,
            throttle_min,
            throttle_max,
            throttle_trim,
            pitch_min,
            pitch_max,
            target_climbrate,
            target_sinkrate,
        ]
        for k in 0..15 { self.f[TI_ALT + k] = round32(values[k]) }
        self.i[TT_NOW] = now_us
        tecs_update(self.f, self.i, self.b)
    }

    #: `get_pitch_setpoint` [rad].
    pub fn pitch_setpoint(self) -> float { return self.f[TC_PITCH_SP] }

    #: `get_throttle_setpoint`.
    pub fn throttle_setpoint(self) -> float { return self.f[TC_THR_SP] }

    #: `get_underspeed_ratio`.
    pub fn underspeed_ratio(self) -> float { return self.f[TC_UNDERSPEED] }

    #: `get_altitude_error_time_constant`.
    pub fn altitude_error_time_constant(self) -> float { return tecs_alt_time_constant(self.f) }

    #: `getStatus()` as a list: the eight control debug values, then the airspeed setpoint, filtered airspeed and
    #: its derivative, altitude and height rate reference, direct height rate and fast descend.
    pub fn status(self) -> list[float] { return [self.f[k] for k in TD_ALT_RATE..TS_FD + 1] }
}
