#: JaiPX4 fixed-wing rate and attitude controllers: PX4's fw_rate_control (airspeed scaling, trim scheduling, rate PID
#: with feed-forward, gain compression, torque limits) and fw_att_control (attitude error with yaw offset, turn
#: coordination, rate limits, the runway wheel controller) in float32 on one buffer.
#: Port of PX4 src/modules/fw_rate_control, src/modules/fw_att_control and src/lib/rate_control, Copyright (c) PX4 Development Team, BSD-3-Clause (see packages/jaipx4/NOTICE-PX4).
from std.linalg import f32, zeros32
from std.math import fabs, sqrt, asin, acos, atan2
from jaipx4.fmath import finite as _finite, lt as _lt, gt as _gt, fmin as _min, fmax as _max, constrain as _constrain
from jaipx4.fmath import nan as _nan
from jaipx4.outer import wrap_pi
from jaipx4.inner import rate_axis, alpha_set_parameters, alpha_update, AF_STATE, AF_SIZE, RC_P, RC_I, RC_D, RC_FF
from jaipx4.inner import RC_LIM, RC_INT, RC_SIZE, BV_SAT_POS, BV_SAT_NEG

const FLT_EPS: f32 = 1.1920928955078125e-07
const ONE_G: f32 = 9.80665016174316406
const AIR_DENSITY_SEA_LEVEL: f32 = 1.22500002384185791
const PI_F: f32 = 3.14159274101257324
const TWO_PI_F: f32 = 6.28318548202514648
const BIG: f32 = 3.0e38

#: Buffer. The rate controller block comes first (`jaipx4.inner`'s layout) so its integrator and gains are read there.
pub const FW_TRIM: int = 21
pub const FW_ASP_TRIM: int = 24
pub const FW_ASP_MIN: int = 25
pub const FW_ASP_MAX: int = 26
pub const FW_ASP_STALL: int = 27
pub const FW_DTRIM_VMIN: int = 28
pub const FW_DTRIM_VMAX: int = 31
pub const FW_GAIN_FF: int = 34
pub const FW_RLL_TO_YAW: int = 37
pub const FW_SCALING: int = 38
pub const FW_ASP_FILTER: int = 39
pub const FW_GC_MIN: int = 42
pub const FW_GC: int = 43
pub const FW_GC_GAINS: int = 70
pub const FW_PROP: int = 73
pub const FW_R_RMAX: int = 76
pub const FW_P_RMAX_NEG: int = 77
pub const FW_P_RMAX_POS: int = 78
pub const FW_Y_RMAX: int = 79
pub const FW_MAN_YR_MAX: int = 80
pub const FW_RHO: int = 81
pub const FW_WHEEL: int = 82
pub const FW_GS: int = 91
pub const FW_WHEEL_YSP: int = 92
pub const FW_RATES_SP: int = 93
pub const FW_QMC: int = 96
pub const FW_SIZE: int = 100

#: Gain compression block per axis: gain, gain minimum, high-pass factor, high-pass state, previous input,
#: initialized flag, then the low-pass `AlphaFilter` block.
const GC_GAIN: int = 0
const GC_MIN: int = 1
const GC_ALPHA_HPF: int = 2
const GC_HPF: int = 3
const GC_PREV: int = 4
const GC_INIT: int = 5
const GC_LPF: int = 6
const GC_STRIDE: int = 9

#: Wheel controller block: P, I, feed-forward, integrator limit, maximum rate, time constant, integrator, rate setpoint, last output.
pub const WH_P: int = 0
pub const WH_I: int = 1
pub const WH_FF: int = 2
pub const WH_IMAX: int = 3
pub const WH_MAX_RATE: int = 4
pub const WH_TC: int = 5
pub const WH_INT: int = 6
pub const WH_RATE_SP: int = 7
pub const WH_LAST: int = 8

#: Flags in `bv` (slots 0 to 7 are the saturation flags `jaipx4.inner` reads).
pub const FB_USE_AIRSPD: int = 8
pub const FB_SCALE_EN: int = 9
pub const FB_GC_EN: int = 10
pub const FB_BAT_EN: int = 11
pub const FB_TAILSITTER: int = 12
pub const FB_VTOL_HOVER: int = 13
pub const FB_LANDED: int = 14
pub const FB_IN_FW: int = 15
pub const FB_RATES_EN: int = 16
pub const FB_ATT_EN: int = 17
pub const FB_MANUAL: int = 18
pub const FB_LOCKED: int = 19
pub const FB_RESET_IN: int = 20
pub const FB_UPDATED0: int = 21
pub const FB_UPDATED1: int = 22
pub const FB_DIFFTHR: int = 23
pub const FB_ACRO_YAW: int = 26
pub const FB_AUTOTUNE: int = 27
pub const FB_WHEEL_ON: int = 28
pub const FB_RESET_OUT: int = 29
pub const FB_SIZE: int = 30

#: Rate step input and output slots.
pub const IR_RATES: int = 0
pub const IR_ACCEL: int = 3
pub const IR_RATE_SP: int = 6
pub const IR_THRUST: int = 9
pub const IR_DT: int = 10
pub const IR_AIRSPEED: int = 11
pub const IR_BATTERY: int = 12
pub const IR_UNALLOC0: int = 13
pub const IR_UNALLOC1: int = 16
pub const IR_ACRO_YAW: int = 19
pub const IR_TORQUE_IN: int = 20
pub const OR_TORQUE: int = 23
pub const OR_THRUST: int = 26
pub const OR_AIRSPEED: int = 27
pub const OR_SCALING: int = 28
pub const OR_INTEG: int = 29
pub const OR_GAINS: int = 32
pub const OR_CONTROL: int = 35
pub const IR_SIZE: int = 38

#: Attitude step input and output slots.
pub const IA_Q: int = 0
pub const IA_QSP: int = 4
pub const IA_AIRSPEED: int = 8
pub const IA_RHO: int = 9
pub const IA_MAN_YAW: int = 10
pub const IA_AUTOTUNE: int = 11
pub const IA_RUNWAY_YAW: int = 14
pub const IA_NUDGE: int = 15
pub const IA_GS: int = 16
pub const IA_BODY_YAW_RATE: int = 17
pub const IA_DT: int = 18
pub const OA_RATE_SP: int = 19
pub const OA_WHEEL: int = 22
pub const OA_ERR: int = 23
pub const OA_V: int = 26
pub const OA_YAW: int = 27
pub const OA_PUBLISHED: int = 28
pub const IA_SIZE: int = 29

@ieee
fn _radians(deg: f32) -> f32 {
    let pi: f32 = 3.141592653589793
    let k: f32 = pi / 180.0
    return deg * k
}

@ieee
fn _le(a: f32, b: f32) -> bool {
    return a <= b
}

#: PX4 `math::interpolate`.
@ieee
fn _interpolate(value: f32, x_low: f32, x_high: f32, y_low: f32, y_high: f32) -> f32 {
    if _le(value, x_low) { return y_low }
    if _gt(value, x_high) { return y_high }
    let a: f32 = (y_high - y_low) / (x_high - x_low)
    let b: f32 = y_low - a * x_low
    return a * value + b
}

#: A fresh buffer.
pub fn fw_buffer() -> list[f32] {
    var f = zeros32(FW_SIZE)
    f[FW_SCALING] = 1.0
    for i in 0..3 { f[FW_GC_GAINS + i] = 1.0 }
    for i in 0..3 {
        f[FW_GC + GC_STRIDE * i + GC_GAIN] = 1.0
        f[FW_GC + GC_STRIDE * i + GC_MIN] = 0.3
    }
    f[FW_GC_MIN] = 0.3
    f[FW_RHO] = 1.225
    f[FW_WHEEL_YSP] = float("nan")
    return f
}

#: Reset the gain compression state of every axis (`GainCompression3d::reset`).
@compile
@ieee
pub fn gc_reset(f: list[f32]) -> void {
    for i in 0..3 {
        let o = FW_GC + GC_STRIDE * i
        f[o + GC_GAIN] = 1.0
        f[o + GC_HPF] = 0.0
        f[o + GC_LPF + AF_STATE] = 0.0
        f[o + GC_INIT] = 0.0
        f[FW_GC_GAINS + i] = 1.0
    }
}

#: `AlphaFilter::setCutoffFreq(sample_freq, cutoff)`: invalid parameters leave the filter unchanged.
@ieee
fn _alpha_cutoff(f: list[f32], o: int, sample_freq: f32, cutoff: f32) -> void {
    let half: f32 = sample_freq / 2.0
    if _le(sample_freq, 0.0) or
        _le(cutoff, 0.0) or
        not _lt(cutoff, half) or
        not _finite(sample_freq) or
        not _finite(cutoff) {
        return
    }
    let dt: f32 = 1.0 / sample_freq
    let tau: f32 = 1.0 / (TWO_PI_F * cutoff)
    alpha_set_parameters(f, o, dt, tau)
}

#: `GainCompression::update` for one axis.
@ieee
fn _gc_axis(f: list[f32], o: int, input: f32, dt: f32) -> f32 {
    if not _finite(input) { return f[o + GC_GAIN] }
    if f[o + GC_INIT] == 0.0 {
        f[o + GC_PREV] = input
        f[o + GC_INIT] = 1.0
    }
    let alpha: f32 = f[o + GC_ALPHA_HPF]
    let held: f32 = alpha * f[o + GC_HPF]
    let diff: f32 = input - f[o + GC_PREV]
    let fresh: f32 = alpha * diff
    let hpf: f32 = held + fresh
    f[o + GC_HPF] = hpf
    let hpf_sq: f32 = hpf * hpf
    alpha_update(f, o + GC_LPF, hpf_sq)
    f[o + GC_PREV] = input
    let gain: f32 = f[o + GC_GAIN]
    let gain_min: f32 = f[o + GC_MIN]
    let ka: f32 = _max(gain - gain_min, 0.0)
    let k_spectral: f32 = 200.0
    let spectral: f32 = -k_spectral * ka * f[o + GC_LPF + AF_STATE]
    let k_leak: f32 = 0.1
    let leakage: f32 = k_leak * (1.0 - gain)
    let ka_dot: f32 = spectral + leakage
    let step: f32 = ka_dot * dt
    let raw: f32 = gain + step
    let next: f32 = _constrain(raw, gain_min, 1.0)
    f[o + GC_GAIN] = next
    return next
}

#: `GainCompression3d::update` on the three control signals.
@ieee
fn _gc_update(f: list[f32], bv: list[bool], u: list[f32], uo: int, dt: f32) -> void {
    if not bv[FB_GC_EN] {
        gc_reset(f)
        return
    }
    let sample_freq: f32 = 1.0 / _constrain(dt, 0.000125, 0.1)
    for i in 0..3 {
        let o = FW_GC + GC_STRIDE * i
        _alpha_cutoff(f, o + GC_LPF, sample_freq, 5.0)
        let hpf_rad: f32 = 2.0 * PI_F * 10.0
        f[o + GC_ALPHA_HPF] = sample_freq / (sample_freq + hpf_rad)
        f[FW_GC_GAINS + i] = _gc_axis(f, o, u[uo + i], dt)
    }
}

#: Configure the gain compression minimum on every axis (`setCompressionGainMin`).
pub fn gc_set_min(f: list[f32], gain_min: f32) -> void {
    f[FW_GC_MIN] = gain_min
    for i in 0..3 { f[FW_GC + GC_STRIDE * i + GC_MIN] = gain_min }
}

#: `FixedwingRateControl::get_airspeed_and_update_scaling`: the airspeed used for scheduling, and the torque scaling.
@ieee
fn _airspeed_and_scaling(f: list[f32], bv: list[bool], io: list[f32], dt: f32) -> f32 {
    let trim: f32 = f[FW_ASP_TRIM]
    let measured: f32 = io[IR_AIRSPEED]
    var airspeed: f32 = trim
    if bv[FB_USE_AIRSPD] and _finite(measured) {
        airspeed = _max(0.5, measured)
        if dt > 1.0 {
            f[FW_ASP_FILTER + AF_STATE] = airspeed
        } else {
            alpha_set_parameters(f, FW_ASP_FILTER, dt, f[FW_ASP_FILTER + 1])
            airspeed = alpha_update(f, FW_ASP_FILTER, airspeed)
        }
    } elif bv[FB_VTOL_HOVER] {
        airspeed = f[FW_ASP_STALL]
    }
    if bv[FB_SCALE_EN] {
        let min_airspeed: f32 = _max(f[FW_ASP_STALL], 0.1)
        let constrained: f32 = _max(airspeed, min_airspeed)
        var scaling: f32 = trim / constrained
        if bv[FB_LANDED] { scaling = _min(scaling, 1.0) }
        f[FW_SCALING] = scaling
    } else {
        f[FW_SCALING] = 1.0
    }
    return airspeed
}

#: `FixedwingRateControl::Run` for one cycle after `dt` is known: torque and thrust setpoints from the rate setpoint.
@compile
@ieee
pub fn fw_rate_step(f: list[f32], bv: list[bool], io: list[f32]) -> void {
    let dt: f32 = io[IR_DT]
    if not bv[FB_RATES_EN] {
        gc_reset(f)
        for i in 0..3 { f[RC_INT + i] = 0.0 }
        for i in 0..3 { io[OR_TORQUE + i] = io[IR_TORQUE_IN + i] }
        io[OR_THRUST] = io[IR_THRUST]
        io[OR_AIRSPEED] = _nan()
        io[OR_SCALING] = f[FW_SCALING]
        for i in 0..3 { io[OR_CONTROL + i] = 0.0 }
    } else {
        let airspeed = _airspeed_and_scaling(f, bv, io, dt)
        if bv[FB_RESET_IN] {
            for i in 0..3 { f[RC_INT + i] = 0.0 }
        }
        if bv[FB_LANDED] or not bv[FB_IN_FW] or bv[FB_LOCKED] {
            gc_reset(f)
            for i in 0..3 { f[RC_INT + i] = 0.0 }
        }
        let eps: f32 = FLT_EPS
        if bv[FB_UPDATED0] {
            for i in 0..3 {
                var diff: bool = bv[FB_DIFFTHR + i]
                if bv[FB_TAILSITTER] {
                    diff = bv[FB_DIFFTHR + 2 - i]
                }
                if diff {
                    let u: f32 = io[IR_UNALLOC0 + i]
                    bv[BV_SAT_POS + i] = u > eps
                    bv[BV_SAT_NEG + i] = u < -eps
                }
            }
        }
        if bv[FB_UPDATED1] {
            for i in 0..3 {
                var diff: bool = bv[FB_DIFFTHR + i]
                if bv[FB_TAILSITTER] {
                    diff = bv[FB_DIFFTHR + 2 - i]
                }
                if not diff {
                    let u: f32 = io[IR_UNALLOC1 + i]
                    bv[BV_SAT_POS + i] = u > eps
                    bv[BV_SAT_NEG + i] = u < -eps
                }
            }
        }
        let scaling: f32 = f[FW_SCALING]
        let s2: f32 = scaling * scaling
        var trim0: f32 = f[FW_TRIM] * s2
        var trim1: f32 = f[FW_TRIM + 1] * s2
        var trim2: f32 = f[FW_TRIM + 2] * s2
        let asp_trim: f32 = f[FW_ASP_TRIM]
        if _lt(airspeed, asp_trim) {
            let lo: f32 = f[FW_ASP_MIN]
            trim0 = trim0 + _interpolate(airspeed, lo, asp_trim, f[FW_DTRIM_VMIN], 0.0)
            trim1 = trim1 + _interpolate(airspeed, lo, asp_trim, f[FW_DTRIM_VMIN + 1], 0.0)
            trim2 = trim2 + _interpolate(airspeed, lo, asp_trim, f[FW_DTRIM_VMIN + 2], 0.0)
        } else {
            let hi: f32 = f[FW_ASP_MAX]
            trim0 = trim0 + _interpolate(airspeed, asp_trim, hi, 0.0, f[FW_DTRIM_VMAX])
            trim1 = trim1 + _interpolate(airspeed, asp_trim, hi, 0.0, f[FW_DTRIM_VMAX + 1])
            trim2 = trim2 + _interpolate(airspeed, asp_trim, hi, 0.0, f[FW_DTRIM_VMAX + 2])
        }
        let sp_roll: f32 = io[IR_RATE_SP]
        let sp_pitch: f32 = io[IR_RATE_SP + 1]
        let sp_yaw: f32 = io[IR_RATE_SP + 2]
        var sp0: f32 = sp_roll
        var sp1: f32 = sp_pitch
        var sp2: f32 = sp_yaw
        var r0: f32 = io[IR_RATES]
        var r1: f32 = io[IR_RATES + 1]
        var r2: f32 = io[IR_RATES + 2]
        var a0: f32 = io[IR_ACCEL]
        var a1: f32 = io[IR_ACCEL + 1]
        var a2: f32 = io[IR_ACCEL + 2]
        if bv[FB_TAILSITTER] {
            r0 = -io[IR_RATES + 2]
            r2 = io[IR_RATES]
            a0 = -io[IR_ACCEL + 2]
            a2 = io[IR_ACCEL]
            sp0 = -sp_yaw
            sp2 = sp_roll
        }
        for i in 0..3 {
            let g: f32 = f[FW_GAIN_FF + i]
            f[RC_FF + i] = if g >= 0.0 { g / scaling } else { g }
        }
        let landed = bv[FB_LANDED]
        let t0: f32 = rate_axis(f, bv, 0, r0, sp0, a0, dt, landed)
        let t1: f32 = rate_axis(f, bv, 1, r1, sp1, a1, dt, landed)
        let t2: f32 = rate_axis(f, bv, 2, r2, sp2, a2, dt, landed)
        io[OR_CONTROL] = f[FW_GC_GAINS] * (t0 * scaling * scaling)
        io[OR_CONTROL + 1] = f[FW_GC_GAINS + 1] * (t1 * scaling * scaling)
        io[OR_CONTROL + 2] = f[FW_GC_GAINS + 2] * (t2 * scaling * scaling)
        _gc_update(f, bv, io, OR_CONTROL, dt)
        if not bv[FB_ATT_EN] and bv[FB_MANUAL] and not bv[FB_ACRO_YAW] {
            io[OR_CONTROL + 2] = io[IR_ACRO_YAW]
            f[RC_INT + 2] = 0.0
        }
        let c0: f32 = io[OR_CONTROL]
        let c1: f32 = io[OR_CONTROL + 1]
        let c2: f32 = io[OR_CONTROL + 2]
        if _finite(c0) and _finite(c1) and _finite(c2) {
            io[OR_TORQUE] = _constrain(c0 + trim0, -1.0, 1.0)
            io[OR_TORQUE + 1] = _constrain(c1 + trim1, -1.0, 1.0)
            io[OR_TORQUE + 2] = _constrain(c2 + trim2, -1.0, 1.0)
        } else {
            for i in 0..3 { f[RC_INT + i] = 0.0 }
            io[OR_TORQUE] = trim0
            io[OR_TORQUE + 1] = trim1
            io[OR_TORQUE + 2] = trim2
        }
        var thrust: f32 = io[IR_THRUST]
        if _finite(thrust) {
            if bv[FB_BAT_EN] { thrust = thrust * io[IR_BATTERY] }
        } else {
            thrust = _nan()
        }
        io[OR_THRUST] = thrust
        io[OR_AIRSPEED] = airspeed
        io[OR_SCALING] = scaling
    }
    io[OR_INTEG] = f[RC_INT]
    io[OR_INTEG + 1] = f[RC_INT + 1]
    io[OR_INTEG + 2] = f[RC_INT + 2]
    io[OR_GAINS] = f[FW_GC_GAINS]
    io[OR_GAINS + 1] = f[FW_GC_GAINS + 1]
    io[OR_GAINS + 2] = f[FW_GC_GAINS + 2]
    let yaw_ff: f32 = f[FW_RLL_TO_YAW]
    io[OR_TORQUE + 2] = _constrain(io[OR_TORQUE + 2] + yaw_ff * io[OR_TORQUE], -1.0, 1.0)
    if bv[FB_TAILSITTER] {
        let helper: f32 = io[OR_TORQUE]
        io[OR_TORQUE] = io[OR_TORQUE + 2]
        io[OR_TORQUE + 2] = -helper
    }
}

@ieee
fn _asinf(x: f32) -> f32 {
    if x != x or fabs(x) > 1.0 { return _nan() }
    return asin(x)
}

@ieee
fn _acosf(x: f32) -> f32 {
    if x != x or fabs(x) > 1.0 { return _nan() }
    return acos(x)
}

@ieee
fn _atan2f(y: f32, x: f32) -> f32 {
    if y != y or x != x { return _nan() }
    return atan2(y, x)
}

#: `matrix::Eulerf(q).psi()`.
@ieee
fn _euler_psi(q0: f32, q1: f32, q2: f32, q3: f32) -> f32 {
    let two: f32 = 2.0
    let one: f32 = 1.0
    let ac: f32 = q0 * q2
    let ad: f32 = q0 * q3
    let bb: f32 = q1 * q1
    let bc: f32 = q1 * q2
    let bd: f32 = q1 * q3
    let cc: f32 = q2 * q2
    let cd: f32 = q2 * q3
    let ab: f32 = q0 * q1
    let dd: f32 = q3 * q3
    let d00: f32 = one - two * (cc + dd)
    let d02: f32 = two * (ac + bd)
    let d10: f32 = two * (bc + ad)
    let d12: f32 = two * (cd - ab)
    let d20: f32 = two * (bd - ac)
    let theta: f32 = _asinf(-d20)
    let half_pi: f32 = 1.5707963705062866
    if _lt(fabs(theta - half_pi), 1.0e-3) { return _atan2f(d12, d02) }
    if _lt(fabs(theta + half_pi), 1.0e-3) { return _atan2f(-d12, -d02) }
    return _atan2f(d10, d00)
}

#: `FixedwingAttitudeControl::get_true_airspeed_constrained`.
@ieee
fn _true_airspeed(f: list[f32], bv: list[bool], io: list[f32]) -> f32 {
    let trim: f32 = f[FW_ASP_TRIM]
    let measured: f32 = io[IA_AIRSPEED]
    var airspeed: f32 = trim
    if bv[FB_USE_AIRSPD] and _finite(measured) {
        airspeed = _max(0.5, measured)
    } elif bv[FB_VTOL_HOVER] {
        airspeed = f[FW_ASP_STALL]
    }
    let rho_in: f32 = io[IA_RHO]
    if _finite(rho_in) and rho_in > FLT_EPS { f[FW_RHO] = rho_in }
    let constrained: f32 = _constrain(airspeed, f[FW_ASP_STALL], f[FW_ASP_MAX])
    return constrained * sqrt(AIR_DENSITY_SEA_LEVEL / f[FW_RHO])
}

#: `WheelController::control_attitude`.
@ieee
fn _wheel_attitude(f: list[f32], yaw_sp: f32, yaw: f32) -> void {
    let o = FW_WHEEL
    if not (_finite(yaw_sp) and _finite(yaw)) { return }
    let e: f32 = wrap_pi(yaw_sp - yaw)
    var sp: f32 = e / f[o + WH_TC]
    let max_rate: f32 = f[o + WH_MAX_RATE]
    if _gt(max_rate, 0.01) {
        if _gt(sp, 0.0) {
            sp = if _gt(sp, max_rate) { max_rate } else { sp }
        } else {
            sp = if _lt(sp, -max_rate) { -max_rate } else { sp }
        }
    }
    f[o + WH_RATE_SP] = sp
}

#: `WheelController::control_bodyrate`.
@ieee
fn _wheel_bodyrate(f: list[f32], dt: f32, body_z_rate: f32, groundspeed: f32, scaler: f32) -> f32 {
    let o = FW_WHEEL
    if not (_finite(body_z_rate) and _finite(groundspeed) and _finite(scaler)) {
        return _constrain(f[o + WH_LAST], -1.0, 1.0)
    }
    let sp: f32 = f[o + WH_RATE_SP]
    let rate_error: f32 = sp - body_z_rate
    let k_i: f32 = f[o + WH_I]
    if _gt(k_i, 0.0) and _gt(groundspeed, 1.0) {
        var id: f32 = rate_error * dt * scaler * scaler
        let last: f32 = f[o + WH_LAST]
        if _lt(last, -1.0) {
            id = _max(id, 0.0)
        } elif _gt(last, 1.0) {
            id = _min(id, 0.0)
        }
        let imax: f32 = f[o + WH_IMAX]
        f[o + WH_INT] = _constrain(f[o + WH_INT] + id * k_i, -imax, imax)
    }
    let out: f32 = sp * f[o + WH_FF] * scaler +
        scaler * scaler * (rate_error * f[o + WH_P]) +
        f[o + WH_INT]
    f[o + WH_LAST] = out
    return _constrain(out, -1.0, 1.0)
}

#: `FixedwingAttitudeControl::Run` for one cycle: attitude error, turn coordination and rate limits give the rate
#: setpoint; the steering wheel output follows.
@compile
@ieee
pub fn fw_att_step(f: list[f32], bv: list[bool], io: list[f32]) -> void {
    let dt: f32 = io[IA_DT]
    var c0: f32 = io[IA_Q]
    var c1: f32 = io[IA_Q + 1]
    var c2: f32 = io[IA_Q + 2]
    var c3: f32 = io[IA_Q + 3]
    if bv[FB_TAILSITTER] {
        let n0: f32 = f[FW_QMC]
        let n1: f32 = f[FW_QMC + 1]
        let n2: f32 = f[FW_QMC + 2]
        let n3: f32 = f[FW_QMC + 3]
        let norm_sq: f32 = 0.0 + n0 * n0 + n1 * n1 + n2 * n2 + n3 * n3
        let p0: f32 = n0 / norm_sq
        let p1: f32 = -n1 / norm_sq
        let p2: f32 = -n2 / norm_sq
        let p3: f32 = -n3 / norm_sq
        let w: f32 = c0 * p0 - c1 * p1 - c2 * p2 - c3 * p3
        let x: f32 = c1 * p0 + c0 * p1 - c3 * p2 + c2 * p3
        let y: f32 = c2 * p0 + c3 * p1 + c0 * p2 - c1 * p3
        let z: f32 = c3 * p0 - c2 * p1 + c1 * p2 + c0 * p3
        c0 = w
        c1 = x
        c2 = y
        c3 = z
    }
    let psi: f32 = _euler_psi(c0, c1, c2, c3)
    io[OA_YAW] = psi
    io[OA_PUBLISHED] = 0.0
    for k in 0..3 { io[OA_ERR + k] = 0.0 }
    io[OA_V] = 0.0
    if bv[FB_RATES_EN] {
        if bv[FB_LANDED] or not bv[FB_IN_FW] {
            bv[FB_RESET_OUT] = true
            f[FW_WHEEL + WH_INT] = 0.0
        } else {
            bv[FB_RESET_OUT] = false
        }
        if bv[FB_ATT_EN] and bv[FB_IN_FW] {
            let s0: f32 = io[IA_QSP]
            let s1: f32 = io[IA_QSP + 1]
            let s2: f32 = io[IA_QSP + 2]
            let s3: f32 = io[IA_QSP + 3]
            if _finite(s0) and _finite(s1) and _finite(s2) and _finite(s3) {
                let yaw_offset: f32 = -2.0 * (c0 * s3 - c1 * s2 + c2 * s1 - c3 * s0) /
                    (c0 * s0 - c1 * s1 - c2 * s2 + c3 * s3)
                let yh: f32 = yaw_offset / 2.0
                let yn: f32 = 0.0 + 1.0 * 1.0 + 0.0 * 0.0 + 0.0 * 0.0 + yh * yh
                let yinv: f32 = 1.0 / sqrt(yn)
                let o0: f32 = 1.0 * yinv
                let o1: f32 = 0.0 * yinv
                let o2: f32 = 0.0 * yinv
                let o3: f32 = yh * yinv
                let cn: f32 = 0.0 + c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3
                let i0: f32 = c0 / cn
                let i1: f32 = -c1 / cn
                let i2: f32 = -c2 / cn
                let i3: f32 = -c3 / cn
                let a0: f32 = i0 * o0 - i1 * o1 - i2 * o2 - i3 * o3
                let a1: f32 = i1 * o0 + i0 * o1 - i3 * o2 + i2 * o3
                let a2: f32 = i2 * o0 + i3 * o1 + i0 * o2 - i1 * o3
                let a3: f32 = i3 * o0 - i2 * o1 + i1 * o2 + i0 * o3
                var e0: f32 = a0 * s0 - a1 * s1 - a2 * s2 - a3 * s3
                var e1: f32 = a1 * s0 + a0 * s1 - a3 * s2 + a2 * s3
                var e2: f32 = a2 * s0 + a3 * s1 + a0 * s2 - a1 * s3
                var e3: f32 = a3 * s0 - a2 * s1 + a1 * s2 + a0 * s3
                var sign: f32 = 0.0
                if _gt(fabs(e0), FLT_EPS) {
                    sign = if e0 < 0.0 { -1.0 } else { 1.0 }
                } elif _gt(fabs(e1), FLT_EPS) {
                    sign = if e1 < 0.0 { -1.0 } else { 1.0 }
                } elif _gt(fabs(e2), FLT_EPS) {
                    sign = if e2 < 0.0 { -1.0 } else { 1.0 }
                } elif _gt(fabs(e3), FLT_EPS) {
                    sign = if e3 < 0.0 { -1.0 } else { 1.0 }
                }
                if sign != 0.0 {
                    e1 = e1 * sign
                    e2 = e2 * sign
                    e3 = e3 * sign
                }
                let two: f32 = 2.0
                let err0: f32 = two * e1
                let err1: f32 = two * e2
                let err2: f32 = two * e3
                io[OA_ERR] = err0
                io[OA_ERR + 1] = err1
                io[OA_ERR + 2] = err2
                var b0: f32 = f[FW_PROP] * err0
                var b1: f32 = f[FW_PROP + 1] * err1
                var b2: f32 = f[FW_PROP + 2] * err2
                let v_ts: f32 = _true_airspeed(f, bv, io)
                let v: f32 = _max(v_ts, 0.1)
                io[OA_V] = v
                let q1: f32 = 2.0 * (c0 * c1 + c2 * c3)
                let yawrate_ff: f32 = ONE_G * q1 / v
                let pitchrate_ff: f32 = q1 * yawrate_ff / (1.0 - 2.0 * c1 * c1 - 2.0 * c2 * c2)
                let cos_tilt: f32 = 1.0 - 2.0 * (c1 * c1 + c2 * c2)
                let tilt: f32 = _acosf(_constrain(cos_tilt, -1.0, 1.0))
                let ff_scale: f32 = _interpolate(tilt, _radians(70.0), _radians(75.0), 1.0, 0.0)
                b1 = b1 + ff_scale * pitchrate_ff
                b2 = b2 + ff_scale * yawrate_ff
                let r_lim: f32 = _radians(f[FW_R_RMAX])
                b0 = _constrain(b0, -r_lim, r_lim)
                b1 = _constrain(b1, -_radians(f[FW_P_RMAX_NEG]), _radians(f[FW_P_RMAX_POS]))
                let y_lim: f32 = _radians(f[FW_Y_RMAX])
                b2 = _constrain(b2, -y_lim, y_lim)
                if bv[FB_AUTOTUNE] {
                    b0 = b0 + io[IA_AUTOTUNE]
                    b1 = b1 + io[IA_AUTOTUNE + 1]
                    b2 = b2 + io[IA_AUTOTUNE + 2]
                }
                if bv[FB_MANUAL] {
                    b2 = b2 + _constrain(io[IA_MAN_YAW] * _radians(f[FW_MAN_YR_MAX]), -y_lim, y_lim)
                }
                if bv[FB_TAILSITTER] {
                    let n0: f32 = f[FW_QMC]
                    let n1: f32 = f[FW_QMC + 1]
                    let n2: f32 = f[FW_QMC + 2]
                    let n3: f32 = f[FW_QMC + 3]
                    let zero: f32 = 0.0
                    let nn: f32 = 0.0 + n0 * n0 + n1 * n1 + n2 * n2 + n3 * n3
                    let m0: f32 = n0 / nn
                    let m1: f32 = -n1 / nn
                    let m2: f32 = -n2 / nn
                    let m3: f32 = -n3 / nn
                    let w0: f32 = m0 * zero - m1 * b0 - m2 * b1 - m3 * b2
                    let w1: f32 = m1 * zero + m0 * b0 - m3 * b1 + m2 * b2
                    let w2: f32 = m2 * zero + m3 * b0 + m0 * b1 - m1 * b2
                    let w3: f32 = m3 * zero - m2 * b0 + m1 * b1 + m0 * b2
                    let r0: f32 = w0 * n0 - w1 * n1 - w2 * n2 - w3 * n3
                    let r1: f32 = w1 * n0 + w0 * n1 - w3 * n2 + w2 * n3
                    let r2: f32 = w2 * n0 + w3 * n1 + w0 * n2 - w1 * n3
                    let r3: f32 = w3 * n0 - w2 * n1 + w1 * n2 + w0 * n3
                    b0 = r1
                    b1 = r2
                    b2 = r3
                }
                f[FW_RATES_SP] = b0
                f[FW_RATES_SP + 1] = b1
                f[FW_RATES_SP + 2] = b2
                io[OA_PUBLISHED] = 1.0
            }
        }
    }
    io[OA_RATE_SP] = f[FW_RATES_SP]
    io[OA_RATE_SP + 1] = f[FW_RATES_SP + 1]
    io[OA_RATE_SP + 2] = f[FW_RATES_SP + 2]
    var wheel_u: f32 = 0.0
    if bv[FB_WHEEL_ON] {
        let gs_in: f32 = io[IA_GS]
        if _finite(gs_in) { f[FW_GS] = gs_in }
        let gs: f32 = f[FW_GS]
        var scale: f32 = 1.0
        let trim_gs: f32 = f[FW_ASP_STALL]
        if _gt(gs, trim_gs) { scale = trim_gs / gs }
        let runway_yaw: f32 = io[IA_RUNWAY_YAW]
        if _finite(runway_yaw) {
            f[FW_WHEEL_YSP] = runway_yaw
        } elif not _finite(f[FW_WHEEL_YSP]) {
            f[FW_WHEEL_YSP] = psi
        }
        _wheel_attitude(f, f[FW_WHEEL_YSP], psi)
        let out: f32 = _wheel_bodyrate(f, dt, io[IA_BODY_YAW_RATE], gs, scale)
        wheel_u = out + io[IA_NUDGE]
    } else {
        f[FW_WHEEL + WH_INT] = 0.0
        f[FW_WHEEL_YSP] = _nan()
        wheel_u = io[IA_MAN_YAW]
    }
    io[OA_WHEEL] = if _finite(wheel_u) { wheel_u } else { 0.0 }
}

#: `FixedwingRateControl` and `FixedwingAttitudeControl` `dt`: from the sample timestamps in microseconds, clamped to
#: [2 ms, 40 ms]; `last` is the previous sample time. A timestamp that steps back clamps high.
@compile
@ieee
pub fn fw_dt(now: int, last: int) -> f32 {
    var span: f32 = now - last
    if now < last { span = BIG }
    return _constrain(span * 1e-6, 0.002, 0.04)
}

#: `FixedwingAttitudeControl::parameters_update`: the proportional gains from the time constants.
pub fn att_set_gains(f: list[f32], r_tc: f32, p_tc: f32) -> void {
    let one: f32 = 1.0
    let lo: f32 = 0.01
    f[FW_PROP] = one / _max(lo, r_tc)
    f[FW_PROP + 1] = one / _max(lo, p_tc)
    f[FW_PROP + 2] = 1.0
}

#: The wheel controller's setters as `FixedwingAttitudeControl::parameters_update` applies them.
pub fn wheel_configure(
    f: list[f32],
    k_p: f32,
    k_i: f32,
    k_ff: f32,
    imax: f32,
    max_rate_deg: f32
) -> void {
    f[FW_WHEEL + WH_P] = k_p
    f[FW_WHEEL + WH_I] = k_i
    f[FW_WHEEL + WH_FF] = k_ff
    f[FW_WHEEL + WH_IMAX] = imax
    f[FW_WHEEL + WH_MAX_RATE] = _radians(max_rate_deg)
    f[FW_WHEEL + WH_TC] = 0.1
}
