#: Float32 kernels of the sensor port, in PX4's operation order: the IMU integrators (Integrator.hpp), WelfordMean,
#: calibration `Correct`, VehicleIMU's publish math, the gyro FIFO filters and the 3-axis low-pass of
#: VehicleAcceleration.
from std.linalg import f32
from std.math import sqrt
from jaipx4.fmath import finite as _finite, gt as _gt
from jaipx4.inner import lpf_apply, alpha_update, notch_apply

#: Integrator float slots: alpha, beta (coning), last value, last delta, integral dt, reset interval.
pub const IF_ALPHA: int = 0
pub const IF_BETA: int = 3
pub const IF_LAST: int = 6
pub const IF_LAST_DELTA: int = 9
pub const IF_DT: int = 12
pub const IF_RESET_INTERVAL: int = 13
pub const IF_SIZE: int = 14
#: Integrator int slots: integrated samples (uint8), reset samples (uint8).
pub const IN_SAMPLES: int = 0
pub const IN_RESET_SAMPLES: int = 1
pub const IN_SIZE: int = 2

#: Calibration slots: rotation (row major), offset, scale, thermal offset.
pub const CAL_ROT: int = 0
pub const CAL_OFF: int = 9
pub const CAL_SCALE: int = 12
pub const CAL_THERM: int = 15
pub const CAL_SIZE: int = 18

#: WelfordMean slots: mean, M2, mean accumulator, M2 accumulator.
pub const WM_MEAN: int = 0
pub const WM_M2: int = 1
pub const WM_MEAN_ACC: int = 2
pub const WM_M2_ACC: int = 3
pub const WM_SIZE: int = 4

#: 3-axis LowPassFilter2p slots: a1, a2, b0, b1, b2, delay 1 (3), delay 2 (3).
pub const L3_A1: int = 0
pub const L3_A2: int = 1
pub const L3_B0: int = 2
pub const L3_B1: int = 3
pub const L3_B2: int = 4
pub const L3_D1: int = 5
pub const L3_D2: int = 8
pub const L3_SIZE: int = 11

const DT_MIN: f32 = 0.000001
const FLT_EPS: f32 = 0.00000011920928955078125

#: `Integrator::put` / `IntegratorConing::put`.
@compile
@ieee
pub fn integ_put(
    f: list[f32],
    n: list[int],
    vx: f32,
    vy: f32,
    vz: f32,
    dt: f32,
    coning: bool
) -> void {
    let idt: f32 = f[IF_DT]
    let sum: f32 = idt + dt
    let dtmin: f32 = DT_MIN
    let big: f32 = 4294967296.0
    let dtmax: f32 = big * dtmin
    var ok = _gt(dt, dtmin)
    if ok { ok = _gt(dtmax, sum) }
    if ok {
        n[IN_SAMPLES] = n[IN_SAMPLES] + 1 & 255
        f[IF_DT] = sum
        let half: f32 = 0.5
        let lx: f32 = f[IF_LAST]
        let ly: f32 = f[IF_LAST + 1]
        let lz: f32 = f[IF_LAST + 2]
        let dx: f32 = (vx + lx) * dt * half
        let dy: f32 = (vy + ly) * dt * half
        let dz: f32 = (vz + lz) * dt * half
        f[IF_LAST] = vx
        f[IF_LAST + 1] = vy
        f[IF_LAST + 2] = vz
        let ax: f32 = f[IF_ALPHA]
        let ay: f32 = f[IF_ALPHA + 1]
        let az: f32 = f[IF_ALPHA + 2]
        if coning {
            let sixth: f32 = 1.0 / 6.0
            let px: f32 = f[IF_LAST_DELTA]
            let py: f32 = f[IF_LAST_DELTA + 1]
            let pz: f32 = f[IF_LAST_DELTA + 2]
            let cx: f32 = ax + px * sixth
            let cy: f32 = ay + py * sixth
            let cz: f32 = az + pz * sixth
            let bx: f32 = f[IF_BETA]
            let by: f32 = f[IF_BETA + 1]
            let bz: f32 = f[IF_BETA + 2]
            f[IF_BETA] = bx + (cy * dz - cz * dy) * half
            f[IF_BETA + 1] = by + (cz * dx - cx * dz) * half
            f[IF_BETA + 2] = bz + (cx * dy - cy * dx) * half
            f[IF_LAST_DELTA] = dx
            f[IF_LAST_DELTA + 1] = dy
            f[IF_LAST_DELTA + 2] = dz
        }
        f[IF_ALPHA] = ax + dx
        f[IF_ALPHA + 1] = ay + dy
        f[IF_ALPHA + 2] = az + dz
    } else {
        for k in 0..3 { f[IF_ALPHA + k] = 0.0 }
        f[IF_DT] = 0.0
        n[IN_SAMPLES] = 0
        f[IF_LAST] = vx
        f[IF_LAST + 1] = vy
        f[IF_LAST + 2] = vz
        if coning {
            for k in 0..3 {
                f[IF_BETA + k] = 0.0
                f[IF_LAST_DELTA + k] = 0.0
            }
        }
    }
}

#: `Integrator::integral_ready`.
@compile
@ieee
pub fn integ_ready(f: list[f32], n: list[int]) -> bool {
    if n[IN_SAMPLES] >= n[IN_RESET_SAMPLES] { return true }
    let d: f32 = f[IF_DT]
    let r: f32 = f[IF_RESET_INTERVAL]
    return d >= r
}

#: `Integrator::reset(integral, dt)` (plus the coning corrections): the integral goes to `out[0..3]`; returns
#: the integration time in microseconds, or -1 when not ready.
@compile
@ieee
pub fn integ_reset(f: list[f32], n: list[int], out: list[f32], coning: bool) -> int {
    if not integ_ready(f, n) { return -1 }
    let d: f32 = f[IF_DT]
    let m: f32 = 1000000.0
    let us_f: f32 = d * m
    let us = round_half_away(us_f)
    for k in 0..3 {
        let a: f32 = f[IF_ALPHA + k]
        out[k] = a
        f[IF_ALPHA + k] = 0.0
    }
    f[IF_DT] = 0.0
    n[IN_SAMPLES] = 0
    if coning {
        for k in 0..3 {
            let o: f32 = out[k]
            let b: f32 = f[IF_BETA + k]
            out[k] = o + b
            f[IF_BETA + k] = 0.0
        }
    }
    return us
}

#: C `roundf` to an integer (half away from zero) for non-negative finite values.
@compile
@ieee
pub fn round_half_away(x: f32) -> int {
    let t = int(x)
    let tf: f32 = t
    let half: f32 = 0.5
    if x - tf >= half { return t + 1 }
    if tf - x >= half { return t - 1 }
    return t
}

#: `math::WelfordMean<float>::update`; `c[0]` is the uint16 count. Returns `valid()`.
@compile
@ieee
pub fn welford_update(w: list[f32], c: list[int], x: f32) -> bool {
    var count = c[0]
    if count == 0 {
        c[0] = 1
        w[WM_MEAN] = x
        w[WM_M2] = 0.0
        w[WM_MEAN_ACC] = 0.0
        w[WM_M2_ACC] = 0.0
        return false
    } elif count == 65535 {
        let m2: f32 = w[WM_M2]
        let cf: f32 = count
        w[WM_M2] = m2 / cf
        w[WM_M2_ACC] = 0.0
        count = 1
    } else {
        count = count + 1
    }
    c[0] = count
    let mean: f32 = w[WM_MEAN]
    let delta: f32 = x - mean
    let cnt: f32 = count
    let mean_change: f32 = delta / cnt
    let macc: f32 = w[WM_MEAN_ACC]
    let y: f32 = mean_change - macc
    let t: f32 = mean + y
    w[WM_MEAN_ACC] = t - mean - y
    w[WM_MEAN] = t
    let m2c: f32 = delta * (x - t)
    let m2: f32 = w[WM_M2]
    let m2acc: f32 = w[WM_M2_ACC]
    let y2: f32 = m2c - m2acc
    let t2: f32 = m2 + y2
    w[WM_M2_ACC] = t2 - m2 - y2
    let zero: f32 = 0.0
    var m2n: f32 = t2
    if not _gt(m2n, zero) { m2n = zero }
    w[WM_M2] = m2n
    if not _finite(t) or not _finite(m2n) {
        c[0] = 0
        for k in 0..WM_SIZE { w[k] = 0.0 }
        return false
    }
    return count > 2
}

#: `WelfordMean::variance()`.
@compile
@ieee
pub fn welford_variance(w: list[f32], c: list[int]) -> f32 {
    let m2: f32 = w[WM_M2]
    let n: f32 = c[0] - 1
    return m2 / n
}

fn _row(cal: list[f32], i: int, x: f32, y: f32, z: f32) -> f32 {
    let r0: f32 = cal[CAL_ROT + 3 * i]
    let r1: f32 = cal[CAL_ROT + 3 * i + 1]
    let r2: f32 = cal[CAL_ROT + 3 * i + 2]
    var s: f32 = 0.0
    s = s + r0 * x
    s = s + r1 * y
    s = s + r2 * z
    return s
}

fn _col(cal: list[f32], i: int, x: f32, y: f32, z: f32) -> f32 {
    let r0: f32 = cal[CAL_ROT + i]
    let r1: f32 = cal[CAL_ROT + 3 + i]
    let r2: f32 = cal[CAL_ROT + 6 + i]
    var s: f32 = 0.0
    s = s + r0 * x
    s = s + r1 * y
    s = s + r2 * z
    return s
}

fn _pre(cal: list[f32], k: int, x: f32) -> f32 {
    let th: f32 = cal[CAL_THERM + k]
    let of: f32 = cal[CAL_OFF + k]
    let sc: f32 = cal[CAL_SCALE + k]
    return (x - th - of) * sc
}

fn _norm(x: f32, y: f32, z: f32) -> f32 {
    var s: f32 = 0.0
    s = s + x * x
    s = s + y * y
    s = s + z * z
    return sqrt(s)
}

#: Calibration `Correct`: `rotation * ((v - thermal_offset - offset) .* scale)`, matrix product summed from zero.
@compile
@ieee
pub fn cal_correct(cal: list[f32], v: list[f32], out: list[f32]) -> void {
    let x: f32 = v[0]
    let y: f32 = v[1]
    let z: f32 = v[2]
    let t0: f32 = _pre(cal, 0, x)
    let t1: f32 = _pre(cal, 1, y)
    let t2: f32 = _pre(cal, 2, z)
    out[0] = _row(cal, 0, t0, t1, t2)
    out[1] = _row(cal, 1, t0, t1, t2)
    out[2] = _row(cal, 2, t0, t1, t2)
}

#: `rotation * v` with the matrix library's summation order.
@compile
@ieee
pub fn rot_mul(cal: list[f32], v: list[f32], out: list[f32]) -> void {
    let x: f32 = v[0]
    let y: f32 = v[1]
    let z: f32 = v[2]
    out[0] = _row(cal, 0, x, y, z)
    out[1] = _row(cal, 1, x, y, z)
    out[2] = _row(cal, 2, x, y, z)
}

#: `rotation.T() * v`.
@compile
@ieee
pub fn rot_mul_t(cal: list[f32], v: list[f32], out: list[f32]) -> void {
    let x: f32 = v[0]
    let y: f32 = v[1]
    let z: f32 = v[2]
    out[0] = _col(cal, 0, x, y, z)
    out[1] = _col(cal, 1, x, y, z)
    out[2] = _col(cal, 2, x, y, z)
}

#: `Vector3f::norm()`.
@compile
@ieee
pub fn norm3(v: list[f32], o: int) -> f32 {
    let x: f32 = v[o]
    let y: f32 = v[o + 1]
    let z: f32 = v[o + 2]
    return _norm(x, y, z)
}

#: VehicleIMU::Publish for one sensor: `rate = Correct(delta / dt_s)`, the vibration metric update in `st`
#: (`[metric, prev x, prev y, prev z]`) and `out = rate * dt_s`. Returns `dt_s`.
@compile
@ieee
pub fn imu_publish(
    cal: list[f32],
    delta: list[f32],
    dt_us: int,
    st: list[f32],
    out: list[f32]
) -> f32 {
    let us: f32 = dt_us
    let e6: f32 = 0.000001
    let dt_s: f32 = e6 * us
    let one: f32 = 1.0
    let inv: f32 = one / dt_s
    let d0: f32 = delta[0]
    let d1: f32 = delta[1]
    let d2: f32 = delta[2]
    let t0: f32 = _pre(cal, 0, d0 * inv)
    let t1: f32 = _pre(cal, 1, d1 * inv)
    let t2: f32 = _pre(cal, 2, d2 * inv)
    let r0: f32 = _row(cal, 0, t0, t1, t2)
    let r1: f32 = _row(cal, 1, t0, t1, t2)
    let r2: f32 = _row(cal, 2, t0, t1, t2)
    let p0: f32 = st[1]
    let p1: f32 = st[2]
    let p2: f32 = st[3]
    let m: f32 = st[0]
    let a: f32 = 0.99
    let b: f32 = 0.01
    st[0] = a * m + b * _norm(r0 - p0, r1 - p1, r2 - p2)
    st[1] = r0
    st[2] = r1
    st[3] = r2
    out[0] = r0 * dt_s
    out[1] = r1 * dt_s
    out[2] = r2 * dt_s
    return dt_s
}

#: The coning metric accumulation: `accum += |beta| * dt_s; total += dt_s` in `acc[0]`, `acc[1]`.
@compile
@ieee
pub fn coning_accumulate(acc: list[f32], beta: list[f32], dt_s: f32) -> void {
    let a: f32 = acc[0]
    let t: f32 = acc[1]
    acc[0] = a + norm3(beta, 0) * dt_s
    acc[1] = t + dt_s
}

#: `v * (1e6f / (float)dt_us)`: sensor_combined from a vehicle_imu delta.
@compile
@ieee
pub fn per_second(v: list[f32], dt_us: int, out: list[f32]) -> void {
    let e6: f32 = 1000000.0
    let d: f32 = dt_us
    let inv: f32 = e6 / d
    for k in 0..3 {
        let x: f32 = v[k]
        out[k] = x * inv
    }
}

fn _incons(diff: list[f32], k: int, x: f32) -> void {
    let z: f32 = 0.0
    let one: f32 = 1.0
    let inv: f32 = one / one
    let m: f32 = (z + x) * inv
    let d: f32 = diff[k]
    let a: f32 = 0.95
    let b: f32 = 0.05
    diff[k] = a * d + b * (x - m)
}

#: voted_sensors_update's inconsistency filter for a single sensor: `diff = 0.95 diff + 0.05 (v - mean)` with
#: the mean of one sample; returns `|diff|`.
@compile
@ieee
pub fn inconsistency_one(diff: list[f32], v: list[f32]) -> f32 {
    let x: f32 = v[0]
    let y: f32 = v[1]
    let z: f32 = v[2]
    _incons(diff, 0, x)
    _incons(diff, 1, y)
    _incons(diff, 2, z)
    return norm3(diff, 0)
}

const K_GY_AXIS: int = 33
const K_GY_NOTCH0: int = 0
const K_GY_NOTCH1: int = 11
const K_GY_LPF: int = 22
const K_GY_DTERM: int = 29
const K_NF_FREQ: int = 5

#: VehicleAngularVelocity's FIFO path for one sample of 3 axes: scale the raw counts, the static notches and
#: IMU_GYRO_CUTOFF low-pass, then the D-term derivative filter (`jaipx4.inner`'s gyro block layout). `prev` holds
#: the last filtered sample per axis; `out` gets the filtered rates and the filtered derivatives.
@compile
@ieee
pub fn gyro_fifo_filter(
    gy: list[f32],
    raw: list[int],
    scale: f32,
    inv_dt: f32,
    prev: list[f32],
    out: list[f32]
) -> void {
    for axis in 0..3 {
        let base = axis * K_GY_AXIS
        let r: f32 = raw[axis]
        var x: f32 = scale * r
        let f0: f32 = gy[base + K_GY_NOTCH0 + K_NF_FREQ]
        let zero: f32 = 0.0
        if _gt(f0, zero) { x = notch_apply(gy, base + K_GY_NOTCH0, x) }
        let f1: f32 = gy[base + K_GY_NOTCH1 + K_NF_FREQ]
        if _gt(f1, zero) { x = notch_apply(gy, base + K_GY_NOTCH1, x) }
        x = lpf_apply(gy, base + K_GY_LPF, x)
        let p: f32 = prev[axis]
        let acc: f32 = (x - p) * inv_dt
        let filt: f32 = alpha_update(gy, base + K_GY_DTERM, acc)
        prev[axis] = x
        out[axis] = x
        out[3 + axis] = filt
    }
}

#: `(float)us * 1e-6f` for a non-negative microsecond count.
@compile
@ieee
pub fn us_to_s(us: int) -> f32 {
    let u: f32 = us
    let e6: f32 = 0.000001
    return u * e6
}

#: `LowPassFilter2p<Vector3f>::apply`.
@compile
@ieee
pub fn lpf3_apply(b: list[f32], v: list[f32], out: list[f32]) -> void {
    let a1: f32 = b[L3_A1]
    let a2: f32 = b[L3_A2]
    let b0: f32 = b[L3_B0]
    let b1: f32 = b[L3_B1]
    let b2: f32 = b[L3_B2]
    for k in 0..3 {
        let x: f32 = v[k]
        let d1: f32 = b[L3_D1 + k]
        let d2: f32 = b[L3_D2 + k]
        let d0: f32 = x - d1 * a1 - d2 * a2
        out[k] = d0 * b0 + d1 * b1 + d2 * b2
        b[L3_D2 + k] = d1
        b[L3_D1 + k] = d0
    }
}

#: `LowPassFilter2p<Vector3f>::reset(sample)`: the vector is divided by `1 + a1 + a2` through its reciprocal.
#: `v` is replaced by the reset input (zero when not finite).
@compile
@ieee
pub fn lpf3_reset(b: list[f32], v: list[f32], out: list[f32]) -> void {
    let x0: f32 = v[0]
    let x1: f32 = v[1]
    let x2: f32 = v[2]
    if not (_finite(x0) and _finite(x1) and _finite(x2)) {
        v[0] = 0.0
        v[1] = 0.0
        v[2] = 0.0
    }
    let a1: f32 = b[L3_A1]
    let a2: f32 = b[L3_A2]
    let one: f32 = 1.0
    let den: f32 = one + a1 + a2
    let eps: f32 = FLT_EPS
    let zero: f32 = 0.0
    let ad: f32 = if _gt(den, zero) { den } else { zero - den }
    var all = false
    if _gt(ad, eps) {
        let inv: f32 = one / den
        all = true
        for k in 0..3 {
            let x: f32 = v[k]
            let d: f32 = x * inv
            b[L3_D1 + k] = d
            b[L3_D2 + k] = d
            if not _finite(d) { all = false }
        }
    }
    if not all {
        for k in 0..3 {
            let x: f32 = v[k]
            b[L3_D1 + k] = x
            b[L3_D2 + k] = x
        }
    }
    lpf3_apply(b, v, out)
}
