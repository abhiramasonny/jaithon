#: JaiPX4 inner loop: PX4's gyro filters, multicopter rate controller and control allocation.
#: Allocation-free typed Jaithon in float32, written to match PX4's C++ operation by operation.
from std.linalg import f32
from std.math import fabs, sqrt

#: Most actuators an allocator drives, as PX4's `ActuatorEffectiveness::NUM_ACTUATORS`.
pub const NUM_ACTUATORS: int = 16
#: Control axes: roll, pitch, yaw torque and x, y, z thrust.
pub const NUM_AXES: int = 6

const FLT_EPS: f32 = 1.1920928955078125e-07
const BIG: f32 = 3.0e38

#: `AlphaFilter` block offsets: smoothing factor, time constant, state.
pub const AF_ALPHA: int = 0
pub const AF_TAU: int = 1
pub const AF_STATE: int = 2
pub const AF_SIZE: int = 3

#: `LowPassFilter2p` block offsets: coefficients, then the two delay elements.
pub const LP_A1: int = 0
pub const LP_A2: int = 1
pub const LP_B0: int = 2
pub const LP_B1: int = 3
pub const LP_B2: int = 4
pub const LP_D1: int = 5
pub const LP_D2: int = 6
pub const LP_SIZE: int = 7

#: `NotchFilter` block offsets: coefficients, notch frequency, delays and the initialized flag.
pub const NF_A1: int = 0
pub const NF_A2: int = 1
pub const NF_B0: int = 2
pub const NF_B1: int = 3
pub const NF_B2: int = 4
pub const NF_FREQ: int = 5
pub const NF_D1: int = 6
pub const NF_D2: int = 7
pub const NF_Y1: int = 8
pub const NF_Y2: int = 9
pub const NF_INIT: int = 10
pub const NF_SIZE: int = 11

#: Gyro buffer: per axis two notches, the low-pass, the D-term alpha filter and the last sample.
pub const GY_NOTCH0: int = 0
pub const GY_NOTCH1: int = 11
pub const GY_LPF: int = 22
pub const GY_DTERM: int = 29
pub const GY_PREV: int = 32
pub const GY_AXIS: int = 33
pub const GY_FS: int = 99
pub const GY_SIZE: int = 100

#: Rate controller buffer: gains P, I, D, feed-forward, integrator limits, integrator, yaw filter.
pub const RC_P: int = 0
pub const RC_I: int = 3
pub const RC_D: int = 6
pub const RC_FF: int = 9
pub const RC_LIM: int = 12
pub const RC_INT: int = 15
pub const RC_YAW: int = 18
pub const RC_SIZE: int = 21

#: Allocator buffer: mix (actuator-major), effectiveness (axis-major), per-actuator vectors, per-axis vectors.
pub const CA_MIX: int = 0
pub const CA_EFF: int = 96
pub const CA_TRIM: int = 192
pub const CA_MIN: int = 208
pub const CA_MAX: int = 224
pub const CA_SP: int = 240
pub const CA_PREV: int = 256
pub const CA_SLEW: int = 272
pub const CA_ESC_MIN: int = 288
pub const CA_ESC_MAX: int = 304
pub const CA_ESC_DIS: int = 320
pub const CA_CTRIM: int = 336
pub const CA_SCALE: int = 342
pub const CA_C: int = 348
pub const CA_THR_MDL: int = 354
pub const CA_SIZE: int = 355
#: Scratch the pseudo-inverse needs: six 6x6 matrices.
pub const TMP_SIZE: int = 216

#: Integer state: timestamps in microseconds, allocator configuration and diagnostics.
pub const IV_TS: int = 0
pub const IV_GYRO_LAST: int = 1
pub const IV_RATE_LAST: int = 2
pub const IV_N: int = 3
pub const IV_AIRMODE: int = 4
pub const IV_RANK: int = 5
pub const IV_DROPPED: int = 6
pub const IV_REVERSIBLE: int = 7
pub const IV_SIZE: int = 8

#: Boolean state: arming and landing inputs, saturation feedback, allocator results.
pub const BV_ARMED: int = 0
pub const BV_LANDED: int = 1
pub const BV_SAT_POS: int = 2
pub const BV_SAT_NEG: int = 5
pub const BV_ACHIEVED: int = 8
pub const BV_PINV_OK: int = 9
pub const BV_SIZE: int = 10

#: Inner-step input and output slots.
pub const IN_GYRO: int = 0
pub const IN_RATE_SP: int = 3
pub const IN_THRUST_SP: int = 6
pub const OUT_RATES: int = 9
pub const OUT_ACCEL: int = 12
pub const OUT_TORQUE: int = 15
pub const OUT_MOTORS: int = 18
pub const OUT_ESC: int = 34
pub const OUT_UNALLOC: int = 50
pub const IO_SIZE: int = 56

@ieee
fn _finite(x: f32) -> bool { return x - x == 0.0 }

@ieee
fn _lt(a: f32, b: f32) -> bool { return a < b }

@ieee
fn _gt(a: f32, b: f32) -> bool { return a > b }

@ieee
fn _min(a: f32, b: f32) -> f32 { return if _lt(a, b) { a } else { b } }

@ieee
fn _max(a: f32, b: f32) -> f32 { return if _gt(a, b) { a } else { b } }

@ieee
fn _constrain(v: f32, lo: f32, hi: f32) -> f32 {
    if _lt(v, lo) { return lo }
    if _gt(v, hi) { return hi }
    return v
}

@ieee
fn _radians(deg: f32) -> f32 {
    let pi: f32 = 3.141592653589793
    let k: f32 = pi / 180.0
    return deg * k
}

@ieee
fn _nan() -> f32 {
    let inf: f32 = BIG * 10.0
    return inf - inf
}

#: PX4 `AlphaFilter::setParameters(dt, tau)`.
@compile
@ieee
pub fn alpha_set_parameters(b: list[float], o: int, dt: f32, tau: f32) -> void {
    let den: f32 = tau + dt
    if _gt(den, FLT_EPS) { b[o + AF_ALPHA] = dt / den }
    b[o + AF_TAU] = tau
}

#: PX4 `AlphaFilter::update(sample)`.
@compile
@ieee
pub fn alpha_update(b: list[float], o: int, x: f32) -> f32 {
    let s: f32 = b[o + AF_STATE]
    let a: f32 = b[o + AF_ALPHA]
    let y: f32 = s + a * (x - s)
    b[o + AF_STATE] = y
    return y
}

#: PX4 `AlphaFilter::update(sample, dt)`: retune for `dt`, then filter.
@compile
@ieee
pub fn alpha_update_dt(b: list[float], o: int, x: f32, dt: f32) -> f32 {
    let tau: f32 = b[o + AF_TAU]
    alpha_set_parameters(b, o, dt, tau)
    return alpha_update(b, o, x)
}

#: PX4 `LowPassFilter2p::apply`: one sample through the direct form II biquad.
@compile
@ieee
pub fn lpf_apply(b: list[float], o: int, x: f32) -> f32 {
    let a1: f32 = b[o + LP_A1]
    let a2: f32 = b[o + LP_A2]
    let b0: f32 = b[o + LP_B0]
    let b1: f32 = b[o + LP_B1]
    let b2: f32 = b[o + LP_B2]
    let d1: f32 = b[o + LP_D1]
    let d2: f32 = b[o + LP_D2]
    let d0: f32 = x - d1 * a1 - d2 * a2
    let y: f32 = d0 * b0 + d1 * b1 + d2 * b2
    b[o + LP_D2] = d1
    b[o + LP_D1] = d0
    return y
}

#: PX4 `LowPassFilter2p::reset(sample)`: settle the delays at `sample`, then filter it.
@compile
@ieee
pub fn lpf_reset(b: list[float], o: int, sample: f32) -> f32 {
    var input: f32 = 0.0
    if _finite(sample) { input = sample }
    let a1: f32 = b[o + LP_A1]
    let a2: f32 = b[o + LP_A2]
    let den: f32 = 1.0 + a1 + a2
    var d: f32 = input
    if _gt(fabs(den), FLT_EPS) {
        d = input / den
        if not _finite(d) { d = input }
    }
    b[o + LP_D1] = d
    b[o + LP_D2] = d
    return lpf_apply(b, o, input)
}

#: PX4 `NotchFilter::reset(sample)`.
@compile
@ieee
pub fn notch_reset(b: list[float], o: int, sample: f32) -> void {
    var input: f32 = 0.0
    if _finite(sample) { input = sample }
    let a1: f32 = b[o + NF_A1]
    let a2: f32 = b[o + NF_A2]
    let b0: f32 = b[o + NF_B0]
    let b1: f32 = b[o + NF_B1]
    let b2: f32 = b[o + NF_B2]
    var y: f32 = input * (b0 + b1 + b2) / (1.0 + a1 + a2)
    if not _finite(input) { y = 0.0 }
    b[o + NF_D1] = input
    b[o + NF_D2] = input
    b[o + NF_Y1] = y
    b[o + NF_Y2] = y
    b[o + NF_INIT] = 1.0
}

#: PX4 `NotchFilter::apply`: reset on the first sample, then the direct form I biquad.
@compile
@ieee
pub fn notch_apply(b: list[float], o: int, x: f32) -> f32 {
    let init: f32 = b[o + NF_INIT]
    if init == 0.0 { notch_reset(b, o, x) }
    let a1: f32 = b[o + NF_A1]
    let a2: f32 = b[o + NF_A2]
    let b0: f32 = b[o + NF_B0]
    let b1: f32 = b[o + NF_B1]
    let b2: f32 = b[o + NF_B2]
    let d1: f32 = b[o + NF_D1]
    let d2: f32 = b[o + NF_D2]
    let y1: f32 = b[o + NF_Y1]
    let y2: f32 = b[o + NF_Y2]
    let y: f32 = b0 * x + b1 * d1 + b2 * d2 - a1 * y1 - a2 * y2
    b[o + NF_D2] = d1
    b[o + NF_D1] = x
    b[o + NF_Y2] = y1
    b[o + NF_Y1] = y
    return y
}

#: PX4 `VehicleAngularVelocity` for one gyro sample (identity calibration, no dynamic notches):
#: notches and low-pass on each axis, then the filtered derivative for the D-term.
@compile
@ieee
pub fn gyro_update(gy: list[float], iv: list[int], io: list[float]) -> void {
    let ts = iv[IV_TS]
    var last = iv[IV_GYRO_LAST]
    if last == 0 or ts <= last {
        let fs: f32 = gy[GY_FS]
        let tsf: f32 = ts
        let back: f32 = tsf - 1e6 / fs
        last = int(back)
    }
    let span: f32 = ts - last
    let inv_dt: f32 = 1.0 / _constrain(span * 1e-6, 0.00002, 0.02)
    iv[IV_GYRO_LAST] = ts
    for axis in 0..3 {
        let base = axis * GY_AXIS
        var x: f32 = io[IN_GYRO + axis]
        let f0: f32 = gy[base + GY_NOTCH0 + NF_FREQ]
        if f0 > 0.0 { x = notch_apply(gy, base + GY_NOTCH0, x) }
        let f1: f32 = gy[base + GY_NOTCH1 + NF_FREQ]
        if f1 > 0.0 { x = notch_apply(gy, base + GY_NOTCH1, x) }
        x = lpf_apply(gy, base + GY_LPF, x)
        let prev: f32 = gy[base + GY_PREV]
        let accel: f32 = (x - prev) * inv_dt
        let filtered: f32 = alpha_update(gy, base + GY_DTERM, accel)
        gy[base + GY_PREV] = x
        io[OUT_RATES + axis] = x
        io[OUT_ACCEL + axis] = filtered
    }
}

#: PX4 `RateControl::update` plus `updateIntegral` for one axis: returns the axis torque.
@compile
@ieee
pub fn rate_axis(
    rc: list[float],
    bv: list[bool],
    i: int,
    rate: f32,
    sp: f32,
    accel: f32,
    dt: f32,
    landed: bool
) -> f32 {
    let p: f32 = rc[RC_P + i]
    let gi: f32 = rc[RC_I + i]
    let d: f32 = rc[RC_D + i]
    let ff: f32 = rc[RC_FF + i]
    let integ: f32 = rc[RC_INT + i]
    var e: f32 = sp - rate
    let torque: f32 = p * e + integ - d * accel + ff * sp
    if not landed {
        if bv[BV_SAT_POS + i] { e = _min(e, 0.0) }
        if bv[BV_SAT_NEG + i] { e = _max(e, 0.0) }
        var i_factor: f32 = e / _radians(400.0)
        i_factor = _max(0.0, 1.0 - i_factor * i_factor)
        let rate_i: f32 = integ + i_factor * gi * e * dt
        if _finite(rate_i) {
            let lim: f32 = rc[RC_LIM + i]
            rc[RC_INT + i] = _constrain(rate_i, -lim, lim)
        }
    }
    return torque
}

#: PX4 `MulticopterRateControl::Run` after the setpoint is chosen: dt from the sample time, the
#: PID with saturation-aware integrator, the yaw torque low-pass and the non-finite guard.
@compile
@ieee
pub fn rate_update(rc: list[float], iv: list[int], bv: list[bool], io: list[float]) -> void {
    let now = iv[IV_TS]
    let last = iv[IV_RATE_LAST]
    var span: f32 = now - last
    if now < last { span = BIG }
    let dt: f32 = _constrain(span * 1e-6, 0.000125, 0.02)
    iv[IV_RATE_LAST] = now
    if not bv[BV_ARMED] {
        rc[RC_INT] = 0.0
        rc[RC_INT + 1] = 0.0
        rc[RC_INT + 2] = 0.0
    }
    let landed = bv[BV_LANDED]
    for i in 0..3 {
        let rate: f32 = io[OUT_RATES + i]
        let accel: f32 = io[OUT_ACCEL + i]
        var sp: f32 = io[IN_RATE_SP + i]
        if not _finite(sp) { sp = rate }
        var torque: f32 = rate_axis(rc, bv, i, rate, sp, accel, dt, landed)
        if i == 2 { torque = alpha_update_dt(rc, RC_YAW, torque, dt) }
        if not _finite(torque) { torque = 0.0 }
        io[OUT_TORQUE + i] = torque
    }
}

@ieee
fn _desat_gain(ca: list[float], n: int, col: int, yaw_margin: bool) -> f32 {
    var k_min: f32 = 0.0
    var k_max: f32 = 0.0
    for i in 0..n {
        let v: f32 = ca[CA_MIX + i * NUM_AXES + col]
        if fabs(v) < 0.2 { continue }
        let sp: f32 = ca[CA_SP + i]
        let lo: f32 = ca[CA_MIN + i]
        var hi: f32 = ca[CA_MAX + i]
        if yaw_margin { hi = hi + (hi - lo) * 0.15 }
        if sp < lo {
            let k: f32 = (lo - sp) / v
            if k < k_min { k_min = k }
            if k > k_max { k_max = k }
        }
        if sp > hi {
            let k: f32 = (hi - sp) / v
            if k < k_min { k_min = k }
            if k > k_max { k_max = k }
        }
    }
    return k_min + k_max
}

@ieee
fn _desaturate(ca: list[float], n: int, col: int, increase_only: bool, yaw_margin: bool) -> void {
    var gain: f32 = _desat_gain(ca, n, col, yaw_margin)
    if increase_only and gain < 0.0 { return }
    for i in 0..n {
        let sp: f32 = ca[CA_SP + i]
        let v: f32 = ca[CA_MIX + i * NUM_AXES + col]
        ca[CA_SP + i] = sp + gain * v
    }
    let half: f32 = _desat_gain(ca, n, col, yaw_margin)
    gain = 0.5 * half
    for i in 0..n {
        let sp: f32 = ca[CA_SP + i]
        let v: f32 = ca[CA_MIX + i * NUM_AXES + col]
        ca[CA_SP + i] = sp + gain * v
    }
}

@ieee
fn _mix_axes(ca: list[float], n: int, with_yaw: bool) -> void {
    let c0: f32 = ca[CA_C]
    let c1: f32 = ca[CA_C + 1]
    let c2: f32 = ca[CA_C + 2]
    let c3: f32 = ca[CA_C + 3]
    let c4: f32 = ca[CA_C + 4]
    let c5: f32 = ca[CA_C + 5]
    let t0: f32 = ca[CA_CTRIM]
    let t1: f32 = ca[CA_CTRIM + 1]
    let t2: f32 = ca[CA_CTRIM + 2]
    let t3: f32 = ca[CA_CTRIM + 3]
    let t4: f32 = ca[CA_CTRIM + 4]
    let t5: f32 = ca[CA_CTRIM + 5]
    for i in 0..n {
        let m = CA_MIX + i * NUM_AXES
        let trim: f32 = ca[CA_TRIM + i]
        let m0: f32 = ca[m]
        let m1: f32 = ca[m + 1]
        let m2: f32 = ca[m + 2]
        let m3: f32 = ca[m + 3]
        let m4: f32 = ca[m + 4]
        let m5: f32 = ca[m + 5]
        if with_yaw {
            ca[CA_SP + i] = trim +
                m0 * (c0 - t0) +
                m1 * (c1 - t1) +
                m2 * (c2 - t2) +
                m3 * (c3 - t3) +
                m4 * (c4 - t4) +
                m5 * (c5 - t5)
        } else {
            ca[CA_SP + i] = trim +
                m0 * (c0 - t0) +
                m1 * (c1 - t1) +
                m3 * (c3 - t3) +
                m4 * (c4 - t4) +
                m5 * (c5 - t5)
        }
    }
}

@ieee
fn _mix_yaw(ca: list[float], n: int) -> void {
    let c2: f32 = ca[CA_C + 2]
    let t2: f32 = ca[CA_CTRIM + 2]
    for i in 0..n {
        let sp: f32 = ca[CA_SP + i]
        let m2: f32 = ca[CA_MIX + i * NUM_AXES + 2]
        ca[CA_SP + i] = sp + m2 * (c2 - t2)
    }
    _desaturate(ca, n, 2, false, true)
    _desaturate(ca, n, 5, true, false)
}

#: PX4 `ControlAllocationSequentialDesaturation::allocate` for `MC_AIRMODE` 0, 1 or 2.
@compile
@ieee
pub fn allocate(ca: list[float], iv: list[int]) -> void {
    let n = iv[IV_N]
    let mode = iv[IV_AIRMODE]
    for i in 0..n { ca[CA_PREV + i] = ca[CA_SP + i] }
    if mode == 1 {
        _mix_axes(ca, n, false)
        _desaturate(ca, n, 5, false, false)
        _mix_yaw(ca, n)
    } elif mode == 2 {
        _mix_axes(ca, n, true)
        _desaturate(ca, n, 5, false, false)
        _desaturate(ca, n, 2, false, false)
    } else {
        _mix_axes(ca, n, false)
        _desaturate(ca, n, 5, true, false)
        _desaturate(ca, n, 0, false, false)
        _desaturate(ca, n, 1, false, false)
        _mix_yaw(ca, n)
    }
}

#: PX4 `ControlAllocation::applySlewRateLimit`, where NaN means a stopped motor.
@compile
@ieee
pub fn slew_limit(ca: list[float], iv: list[int], dt: f32) -> void {
    let n = iv[IV_N]
    for i in 0..n {
        let slew: f32 = ca[CA_SLEW + i]
        if not slew > FLT_EPS { continue }
        var input: f32 = ca[CA_SP + i]
        var previous: f32 = ca[CA_PREV + i]
        let input_is_nan = not _finite(input)
        if input_is_nan { input = 0.0 }
        if not _finite(previous) { previous = 0.0 }
        let lo: f32 = ca[CA_MIN + i]
        let hi: f32 = ca[CA_MAX + i]
        let delta_max: f32 = dt * (hi - lo) / slew
        let delta: f32 = input - previous
        var output: f32 = input
        if delta > delta_max {
            output = previous + delta_max
        } elif delta < -delta_max {
            output = previous - delta_max
        }
        if input_is_nan and fabs(output) < FLT_EPS { output = _nan() }
        ca[CA_SP + i] = output
    }
}

#: PX4 `ControlAllocation::clipActuatorSetpoint` on the allocator's setpoint.
@compile
@ieee
pub fn clip_setpoint(ca: list[float], iv: list[int]) -> void {
    let n = iv[IV_N]
    for i in 0..n {
        let lo: f32 = ca[CA_MIN + i]
        let hi: f32 = ca[CA_MAX + i]
        let sp: f32 = ca[CA_SP + i]
        if hi < lo {
            ca[CA_SP + i] = ca[CA_TRIM + i]
        } elif _lt(sp, lo) {
            ca[CA_SP + i] = lo
        } elif _gt(sp, hi) {
            ca[CA_SP + i] = hi
        }
    }
}

#: PX4 `ControlAllocator::publish_control_allocator_status`: the unallocated control into `io`, and
#: the per-axis torque saturation flags the rate controller reads back.
@compile
@ieee
pub fn allocator_status(ca: list[float], iv: list[int], bv: list[bool], io: list[float]) -> void {
    let n = iv[IV_N]
    for j in 0..NUM_AXES {
        var acc: f32 = 0.0
        for i in 0..n {
            var sp: f32 = ca[CA_SP + i]
            if not _finite(sp) { sp = 0.0 }
            let trim: f32 = ca[CA_TRIM + i]
            let e: f32 = ca[CA_EFF + j * NUM_ACTUATORS + i]
            acc = acc + e * (sp - trim)
        }
        let scale: f32 = ca[CA_SCALE + j]
        let c: f32 = ca[CA_C + j]
        io[OUT_UNALLOC + j] = c - acc * scale
    }
    let u0: f32 = io[OUT_UNALLOC]
    let u1: f32 = io[OUT_UNALLOC + 1]
    let u2: f32 = io[OUT_UNALLOC + 2]
    let achieved = _lt(u0 * u0 + u1 * u1 + u2 * u2, 1e-6)
    bv[BV_ACHIEVED] = achieved
    for i in 0..3 {
        let u: f32 = io[OUT_UNALLOC + i]
        bv[BV_SAT_POS + i] = not achieved and _gt(u, FLT_EPS)
        bv[BV_SAT_NEG + i] = not achieved and not _gt(u, FLT_EPS) and _lt(u, -FLT_EPS)
    }
}

#: PX4's motor output path: `actuator_motors` (NaN for a stopped motor), the `THR_MDL_FAC` thrust
#: model and the [-1, 1] remap of `FunctionMotors::updateValues`, then `output_limit_calc_single`.
@compile
@ieee
pub fn motor_outputs(ca: list[float], iv: list[int], io: list[float]) -> void {
    let n = iv[IV_N]
    let reversible = iv[IV_REVERSIBLE]
    let factor: f32 = ca[CA_THR_MDL]
    let use_model = factor > FLT_EPS and factor <= 1.0
    let a: f32 = factor
    let b: f32 = 1.0 - factor
    var tmp1: f32 = 0.0
    var tmp2: f32 = 0.0
    if use_model {
        tmp1 = b / (2.0 * a)
        tmp2 = b * b / (4.0 * a * a)
    }
    for i in 0..NUM_ACTUATORS {
        var v: f32 = _nan()
        if i < n {
            let sp: f32 = ca[CA_SP + i]
            if _finite(sp) { v = sp }
        }
        io[OUT_MOTORS + i] = v
        if use_model and _finite(v) {
            if v > FLT_EPS {
                v = -tmp1 + sqrt(tmp2 + v / a)
            } elif v < -FLT_EPS {
                v = tmp1 - sqrt(tmp2 - v / a)
            }
        }
        if reversible >> i & 1 == 0 {
            if _lt(v, -FLT_EPS) {
                v = _nan()
            } else {
                v = v * 2.0 - 1.0
            }
        }
        var out: f32 = ca[CA_ESC_DIS + i]
        if _finite(v) {
            let lo: f32 = ca[CA_ESC_MIN + i]
            let hi: f32 = ca[CA_ESC_MAX + i]
            if v <= -1.0 {
                out = lo
            } elif v > 1.0 {
                out = hi
            } else {
                let slope: f32 = (hi - lo) / 2.0
                let offset: f32 = lo - slope * -1.0
                out = slope * v + offset
            }
        }
        io[OUT_ESC + i] = out
    }
}

#: PX4 `ControlAllocator::Run` for one torque setpoint: the control vector (non-finite torque and
#: thrust zeroed), allocation, clipping, then status and motor outputs.
@compile
@ieee
pub fn allocator_update(ca: list[float], iv: list[int], bv: list[bool], io: list[float]) -> void {
    for j in 0..3 {
        var t: f32 = io[OUT_TORQUE + j]
        if not _finite(t) { t = 0.0 }
        ca[CA_C + j] = t
        var f: f32 = io[IN_THRUST_SP + j]
        if not _finite(f) { f = 0.0 }
        ca[CA_C + 3 + j] = f
    }
    allocate(ca, iv)
    clip_setpoint(ca, iv)
    allocator_status(ca, iv, bv, io)
    motor_outputs(ca, iv, io)
}

#: One inner-loop cycle as PX4 runs it on a gyro sample: angular velocity filtering, the rate
#: controller and the control allocator, with the allocator's saturation fed back next cycle.
@compile
@ieee
pub fn inner_step(
    gy: list[float],
    rc: list[float],
    ca: list[float],
    iv: list[int],
    bv: list[bool],
    io: list[float]
) -> void {
    gyro_update(gy, iv, io)
    rate_update(rc, iv, bv, io)
    allocator_update(ca, iv, bv, io)
}

#: `steps` inner cycles over recorded inputs: row `k` of `inputs` holds the gyro sample, rate
#: setpoint and thrust setpoint, and `stamps[k]` its time. Returns the sum of motor outputs.
@compile
@ieee
pub fn inner_run(
    gy: list[float],
    rc: list[float],
    ca: list[float],
    iv: list[int],
    bv: list[bool],
    io: list[float],
    inputs: list[float],
    stamps: list[int],
    steps: int
) -> float {
    var total: f32 = 0.0
    let rows = stamps.len()
    for k in 0..steps {
        let r = k % rows
        iv[IV_TS] = stamps[r]
        for j in 0..9 { io[j] = inputs[r * 9 + j] }
        inner_step(gy, rc, ca, iv, bv, io)
        let m: f32 = io[OUT_MOTORS]
        total = total + m
    }
    return total
}

@ieee
fn _row_dot(ca: list[float], a: int, b: int) -> f32 {
    var s: f32 = 0.0
    for i in 0..NUM_ACTUATORS {
        let x: f32 = ca[CA_EFF + a * NUM_ACTUATORS + i]
        let y: f32 = ca[CA_EFF + b * NUM_ACTUATORS + i]
        s = s + x * y
    }
    return s
}

#: PX4 `ControlAllocationPseudoInverse::dropDependentAxes`: zero the effectiveness rows that are
#: not independent of higher-priority ones. Returns the bitmask of dropped axes.
@compile
@ieee
pub fn drop_dependent_axes(ca: list[float], tmp: list[float]) -> int {
    let chol = 0
    let inv_norm = 36
    let accepted = 42
    let projection = 48
    var num = 0
    var dropped = 0
    for p in 0..NUM_AXES {
        var axis = 5
        if p == 1 { axis = 0 }
        if p == 2 { axis = 1 }
        if p == 3 { axis = 3 }
        if p == 4 { axis = 4 }
        if p == 5 { axis = 2 }
        let norm_squared: f32 = _row_dot(ca, axis, axis)
        if norm_squared < FLT_EPS { continue }
        let inv: f32 = 1.0 / sqrt(norm_squared)
        var projected: f32 = 0.0
        for i in 0..num {
            let other = int(tmp[accepted + i])
            let inv_i: f32 = tmp[inv_norm + i]
            var sum: f32 = _row_dot(ca, axis, other) * inv * inv_i
            for j in 0..i {
                let c: f32 = tmp[chol + i * NUM_AXES + j]
                let pj: f32 = tmp[projection + j]
                sum = sum - c * pj
            }
            let cii: f32 = tmp[chol + i * NUM_AXES + i]
            let pi: f32 = sum / cii
            tmp[projection + i] = pi
            projected = projected + pi * pi
        }
        let independence: f32 = 1.0 - projected
        if independence < 0.01 {
            for i in 0..NUM_ACTUATORS { ca[CA_EFF + axis * NUM_ACTUATORS + i] = 0.0 }
            dropped = dropped | 1 << axis
        } else {
            for j in 0..num { tmp[chol + num * NUM_AXES + j] = tmp[projection + j] }
            tmp[chol + num * NUM_AXES + num] = sqrt(independence)
            tmp[inv_norm + num] = inv
            tmp[accepted + num] = float(axis)
            num += 1
        }
    }
    return dropped
}

@ieee
fn _mm(t: list[float], d: int, a: int, at: bool, b: int, bt: bool) -> void {
    for i in 0..NUM_AXES {
        for k in 0..NUM_AXES {
            var s: f32 = 0.0
            for j in 0..NUM_AXES {
                let x: f32 = if at { t[a + j * NUM_AXES + i] } else { t[a + i * NUM_AXES + j] }
                let y: f32 = if bt { t[b + k * NUM_AXES + j] } else { t[b + j * NUM_AXES + k] }
                s = s + x * y
            }
            t[d + i * NUM_AXES + k] = s
        }
    }
}

@ieee
fn _swap_rows(t: list[float], m: int, a: int, b: int) -> void {
    for j in 0..NUM_AXES {
        let x = t[m + a * NUM_AXES + j]
        t[m + a * NUM_AXES + j] = t[m + b * NUM_AXES + j]
        t[m + b * NUM_AXES + j] = x
    }
}

@ieee
fn _swap_cols(t: list[float], m: int, a: int, b: int) -> void {
    for i in 0..NUM_AXES {
        let x = t[m + i * NUM_AXES + a]
        t[m + i * NUM_AXES + a] = t[m + i * NUM_AXES + b]
        t[m + i * NUM_AXES + b] = x
    }
}

@ieee
fn _identity(t: list[float], m: int) -> void {
    for i in 0..NUM_AXES {
        for j in 0..NUM_AXES { t[m + i * NUM_AXES + j] = if i == j { 1.0 } else { 0.0 } }
    }
}

@ieee
fn _inv(t: list[float], a: int, x: int, l: int, u: int, rank: int) -> bool {
    _identity(t, l)
    _identity(t, x)
    for k in 0..36 { t[u + k] = t[a + k] }
    for n in 0..rank {
        let unn: f32 = t[u + n * NUM_AXES + n]
        if fabs(unn) < FLT_EPS {
            for i in n + 1..rank {
                let uin: f32 = t[u + i * NUM_AXES + n]
                if fabs(uin) > FLT_EPS {
                    _swap_rows(t, u, i, n)
                    _swap_rows(t, x, i, n)
                    _swap_rows(t, l, i, n)
                    _swap_cols(t, l, i, n)
                    break
                }
            }
        }
        let pivot: f32 = t[u + n * NUM_AXES + n]
        if fabs(pivot) < FLT_EPS { return false }
        for i in n + 1..rank {
            let uin: f32 = t[u + i * NUM_AXES + n]
            let lin: f32 = uin / pivot
            t[l + i * NUM_AXES + n] = lin
            for k in n..rank {
                let uik: f32 = t[u + i * NUM_AXES + k]
                let unk: f32 = t[u + n * NUM_AXES + k]
                t[u + i * NUM_AXES + k] = uik - lin * unk
            }
        }
    }
    for c in 0..rank {
        for i in 0..rank {
            for j in 0..i {
                let pic: f32 = t[x + i * NUM_AXES + c]
                let lij: f32 = t[l + i * NUM_AXES + j]
                let pjc: f32 = t[x + j * NUM_AXES + c]
                t[x + i * NUM_AXES + c] = pic - lij * pjc
            }
        }
    }
    for c in 0..rank {
        for k in 0..rank {
            let i = rank - 1 - k
            for j in i + 1..rank {
                let pic: f32 = t[x + i * NUM_AXES + c]
                let uij: f32 = t[u + i * NUM_AXES + j]
                let pjc: f32 = t[x + j * NUM_AXES + c]
                t[x + i * NUM_AXES + c] = pic - uij * pjc
            }
            let pic: f32 = t[x + i * NUM_AXES + c]
            let uii: f32 = t[u + i * NUM_AXES + i]
            t[x + i * NUM_AXES + c] = pic / uii
        }
    }
    for i in 0..rank {
        for j in 0..rank {
            let v: f32 = t[x + i * NUM_AXES + j]
            if not _finite(v) { return false }
        }
    }
    return true
}

@ieee
fn _full_rank_cholesky(t: list[float], a: int, l: int) -> int {
    var dmax: f32 = t[a]
    for i in 0..NUM_AXES {
        let v: f32 = t[a + i * NUM_AXES + i]
        if v > dmax { dmax = v }
    }
    let six: f32 = 6.0
    let tol: f32 = six * FLT_EPS * dmax
    for k in 0..36 { t[l + k] = 0.0 }
    var r = 0
    for k in 0..NUM_AXES {
        if r == 0 {
            for i in k..NUM_AXES { t[l + i * NUM_AXES + r] = t[a + i * NUM_AXES + k] }
        } else {
            for i in k..NUM_AXES {
                var ll: f32 = 0.0
                for j in 0..r {
                    let lij: f32 = t[l + i * NUM_AXES + j]
                    let lkj: f32 = t[l + k * NUM_AXES + j]
                    ll = ll + lij * lkj
                }
                let aik: f32 = t[a + i * NUM_AXES + k]
                t[l + i * NUM_AXES + r] = aik - ll
            }
        }
        let lkr: f32 = t[l + k * NUM_AXES + r]
        if lkr > tol {
            let root: f32 = sqrt(lkr)
            t[l + k * NUM_AXES + r] = root
            for i in k + 1..NUM_AXES {
                let lir: f32 = t[l + i * NUM_AXES + r]
                t[l + i * NUM_AXES + r] = lir / root
            }
            r += 1
        }
    }
    return r
}

#: PX4 `matrix::geninv` of the effectiveness into the allocator's mix (`M <= N` branch).
#: Returns the rank, or -1 when the inverse failed and the mix was zeroed.
@compile
@ieee
pub fn pseudo_inverse(ca: list[float], tmp: list[float]) -> int {
    let a = 0
    let l = 36
    let x = 72
    let u = 108
    let s = 144
    let w = 180
    for i in 0..NUM_AXES {
        for k in 0..NUM_AXES {
            var acc: f32 = 0.0
            for j in 0..NUM_ACTUATORS {
                let gij: f32 = ca[CA_EFF + i * NUM_ACTUATORS + j]
                let gkj: f32 = ca[CA_EFF + k * NUM_ACTUATORS + j]
                acc = acc + gij * gkj
            }
            tmp[a + i * NUM_AXES + k] = acc
        }
    }
    let rank = _full_rank_cholesky(tmp, a, l)
    _mm(tmp, a, l, true, l, false)
    if not _inv(tmp, a, x, w, u, rank) {
        for k in 0..NUM_ACTUATORS * NUM_AXES { ca[CA_MIX + k] = 0.0 }
        return -1
    }
    _mm(tmp, s, x, false, x, false)
    _mm(tmp, a, s, false, l, true)
    _mm(tmp, s, l, false, a, false)
    for i in 0..NUM_ACTUATORS {
        for k in 0..NUM_AXES {
            var acc: f32 = 0.0
            for j in 0..NUM_AXES {
                let gji: f32 = ca[CA_EFF + j * NUM_ACTUATORS + i]
                let sjk: f32 = tmp[s + j * NUM_AXES + k]
                acc = acc + gji * sjk
            }
            ca[CA_MIX + i * NUM_AXES + k] = acc
        }
    }
    return rank
}

#: PX4 `updateControlAllocationMatrixScale` with `normalize_rpy` (multirotors), then
#: `normalizeControlAllocationMatrix`.
@compile
@ieee
pub fn normalize_mix(ca: list[float], iv: list[int], normalize_rpy: bool) -> void {
    let n = iv[IV_N]
    if normalize_rpy {
        var roll_n = 0
        var pitch_n = 0
        for i in 0..n {
            let r: f32 = ca[CA_MIX + i * NUM_AXES]
            let p: f32 = ca[CA_MIX + i * NUM_AXES + 1]
            if fabs(r) > 1e-3 { roll_n += 1 }
            if fabs(p) > 1e-3 { pitch_n += 1 }
        }
        var roll_scale: f32 = 1.0
        if roll_n > 0 {
            var sq: f32 = 0.0
            for i in 0..NUM_ACTUATORS {
                let r: f32 = ca[CA_MIX + i * NUM_AXES]
                sq = sq + r * r
            }
            let half: f32 = roll_n
            roll_scale = sqrt(sq / (half / 2.0))
        }
        var pitch_scale: f32 = 1.0
        if pitch_n > 0 {
            var sq: f32 = 0.0
            for i in 0..NUM_ACTUATORS {
                let p: f32 = ca[CA_MIX + i * NUM_AXES + 1]
                sq = sq + p * p
            }
            let half: f32 = pitch_n
            pitch_scale = sqrt(sq / (half / 2.0))
        }
        let rp: f32 = if roll_scale > pitch_scale { roll_scale } else { pitch_scale }
        ca[CA_SCALE] = rp
        ca[CA_SCALE + 1] = rp
        var ymax: f32 = ca[CA_MIX + 2]
        for i in 0..NUM_ACTUATORS {
            let y: f32 = ca[CA_MIX + i * NUM_AXES + 2]
            if y > ymax { ymax = y }
        }
        ca[CA_SCALE + 2] = ymax
    } else {
        ca[CA_SCALE] = 1.0
        ca[CA_SCALE + 1] = 1.0
        ca[CA_SCALE + 2] = 1.0
    }
    ca[CA_SCALE + 5] = 1.0
    for k in 0..3 {
        let axis = 2 - k
        var count = 0
        var total: f32 = 0.0
        for i in 0..n {
            let v: f32 = ca[CA_MIX + i * NUM_AXES + 3 + axis]
            let mag: f32 = fabs(v)
            total = total + mag
            if mag > FLT_EPS { count += 1 }
        }
        if count > 0 {
            let cnt: f32 = count
            ca[CA_SCALE + 3 + axis] = total / cnt
        } else {
            ca[CA_SCALE + 3 + axis] = ca[CA_SCALE + 5]
        }
    }
    let s0: f32 = ca[CA_SCALE]
    let s1: f32 = ca[CA_SCALE + 1]
    let s2: f32 = ca[CA_SCALE + 2]
    let s3: f32 = ca[CA_SCALE + 3]
    let s4: f32 = ca[CA_SCALE + 4]
    let s5: f32 = ca[CA_SCALE + 5]
    if s0 > FLT_EPS {
        _scale_col(ca, 0, 1.0 / s0)
        _scale_col(ca, 1, 1.0 / s1)
    }
    if s2 > FLT_EPS { _scale_col(ca, 2, 1.0 / s2) }
    if s3 > FLT_EPS {
        _scale_col(ca, 3, 1.0 / s3)
        _scale_col(ca, 4, 1.0 / s4)
        _scale_col(ca, 5, 1.0 / s5)
    }
    for i in 0..n {
        for j in 0..NUM_AXES {
            let v: f32 = ca[CA_MIX + i * NUM_AXES + j]
            if fabs(v) < 1e-3 { ca[CA_MIX + i * NUM_AXES + j] = 0.0 }
        }
    }
}

@ieee
fn _scale_col(ca: list[float], col: int, k: f32) -> void {
    for i in 0..NUM_ACTUATORS {
        let v: f32 = ca[CA_MIX + i * NUM_AXES + col]
        ca[CA_MIX + i * NUM_AXES + col] = v * k
    }
}

#: PX4 `ActuatorEffectivenessRotors::computeEffectivenessMatrix` for `n` rotors given as rows
#: `[px, py, pz, ax, ay, az, ct, km]` in `rotors`, then the allocator's weak-row pruning.
@compile
@ieee
pub fn rotor_effectiveness(ca: list[float], iv: list[int], rotors: list[float]) -> void {
    let n = iv[IV_N]
    for k in 0..NUM_AXES * NUM_ACTUATORS { ca[CA_EFF + k] = 0.0 }
    for i in 0..n {
        let r = i * 8
        var ax: f32 = rotors[r + 3]
        var ay: f32 = rotors[r + 4]
        var az: f32 = rotors[r + 5]
        let norm: f32 = sqrt(ax * ax + ay * ay + az * az)
        if not norm > FLT_EPS { continue }
        let k: f32 = 1.0 / norm
        ax = ax * k
        ay = ay * k
        az = az * k
        let px: f32 = rotors[r]
        let py: f32 = rotors[r + 1]
        let pz: f32 = rotors[r + 2]
        let ct: f32 = rotors[r + 6]
        let km: f32 = rotors[r + 7]
        if fabs(ct) < FLT_EPS { continue }
        let cx: f32 = py * az - pz * ay
        let cy: f32 = -px * az + pz * ax
        let cz: f32 = px * ay - py * ax
        let ctkm: f32 = ct * km
        ca[CA_EFF + i] = cx * ct - ax * ctkm
        ca[CA_EFF + NUM_ACTUATORS + i] = cy * ct - ay * ctkm
        ca[CA_EFF + 2 * NUM_ACTUATORS + i] = cz * ct - az * ctkm
        ca[CA_EFF + 3 * NUM_ACTUATORS + i] = ax * ct
        ca[CA_EFF + 4 * NUM_ACTUATORS + i] = ay * ct
        ca[CA_EFF + 5 * NUM_ACTUATORS + i] = az * ct
    }
    for j in 0..NUM_AXES {
        var small = true
        for i in 0..n {
            let v: f32 = ca[CA_EFF + j * NUM_ACTUATORS + i]
            if fabs(v) > 0.05 { small = false }
        }
        if small {
            for i in 0..NUM_ACTUATORS { ca[CA_EFF + j * NUM_ACTUATORS + i] = 0.0 }
        }
    }
}

#: The allocator's configuration pass for a multirotor: effectiveness from `rotors`, dependent
#: axes dropped, the pseudo-inverse and its normalization. Trim and control trim are zero.
@compile
@ieee
pub fn configure_allocator(
    ca: list[float],
    iv: list[int],
    bv: list[bool],
    rotors: list[float],
    tmp: list[float]
) -> void {
    rotor_effectiveness(ca, iv, rotors)
    for i in 0..NUM_ACTUATORS { ca[CA_TRIM + i] = 0.0 }
    for j in 0..NUM_AXES { ca[CA_CTRIM + j] = 0.0 }
    iv[IV_DROPPED] = drop_dependent_axes(ca, tmp)
    let rank = pseudo_inverse(ca, tmp)
    iv[IV_RANK] = rank
    bv[BV_PINV_OK] = rank >= 0
    normalize_mix(ca, iv, true)
}
