#: Fused float32 kernels of the sensor path's per-sample work (FIFO conversion, VehicleIMU accumulation and publish),
#: so each driver sample or work item run crosses into compiled code once or twice.
from std.linalg import f32
from std.math import sqrt
from jaipx4.fmath import finite as _finite, lt as _lt, gt as _gt
import jaipx4.sensor_kernels as k

const U64: float = 18446744073709551616.0

#: Flat WelfordMean block: 4 float slots per mean (sensor_kernels' WM_* layout), the uint16 counts in an int list.
pub const WF_SIZE: int = 24
pub const WN_SIZE: int = 6

const WM_MEAN: int = 0
const WM_M2: int = 1
const WM_MEAN_ACC: int = 2
const WM_M2_ACC: int = 3
const WM_SIZE: int = 4
const IF_BETA: int = 3
const CAL_ROT: int = 0
const CAL_OFF: int = 9
const CAL_SCALE: int = 12
const CAL_THERM: int = 15

@ieee
fn _dge(a: float, b: float) -> bool {
    return a >= b
}

@ieee
fn _dle(a: float, b: float) -> bool {
    return a <= b
}

@ieee
fn _dgt(a: float, b: float) -> bool {
    return a > b
}

@ieee
fn _isnum(x: f32) -> bool {
    return x == x
}

#: float to int16 as clang emits it on arm64: saturate to int32 (NaN to 0), keep the low 16 bits.
@compile
@ieee
pub fn to_i16(x: f32) -> int {
    var t = 0
    if _finite(x) {
        let d: float = x
        if _dge(d, 2147483647.0) {
            t = 2147483647
        } elif _dle(d, -2147483648.0) {
            t = -2147483648
        } else {
            t = int(d)
        }
    } elif _isnum(x) {
        let zero: f32 = 0.0
        t = if _gt(x, zero) { 2147483647 } else { -2147483648 }
    }
    return (t & 0xFFFF ^ 0x8000) - 0x8000
}

#: `(float)(uint64_t)i`: an int as the uint64 it wraps to, rounded to float32 through double.
@compile
@ieee
pub fn uf(i: int) -> f32 {
    var d: float = i
    if i < 0 { d = d + U64 }
    let r: f32 = d
    return r
}

#: simulator_mavlink's FIFO sample: `raw[i] = (int16_t)(v[i] / scale)`.
@compile
@ieee
pub fn fifo_raw(v: list[float], scale: f32, raw: list[int]) -> void {
    for i in 0..3 {
        let x: f32 = v[i]
        let q: f32 = x / scale
        raw[i] = to_i16(q)
    }
}

#: PX4Accelerometer/PX4Gyroscope `updateFIFO` for one sample: `out` gets the trapezoid of the last and new raw
#: counts times the scale, `clip` the clipping flags against `clip_limit` (capped at 32766); `last` takes `raw`.
@compile
@ieee
pub fn fifo_sample(
    raw: list[int],
    last: list[int],
    scale: f32,
    clip_limit: f32,
    out: list[f32],
    clip: list[int]
) -> void {
    let one: f32 = 1.0
    let sc: f32 = scale / one
    let cap: f32 = 32766.0
    var l: f32 = cap
    if _lt(clip_limit, cap) { l = clip_limit }
    let lim = to_i16(l)
    let half: f32 = 0.5
    let zero: f32 = 0.0
    for i in 0..3 {
        let r = raw[i]
        let s: f32 = last[i] + r
        let h: f32 = half * s
        let h0: f32 = h + zero
        out[i] = h0 * sc
        last[i] = r
        clip[i] = if r <= -lim or r >= lim { 1 } else { 0 }
    }
}

#: `WelfordMean<float>::update` on mean `i` of a flat block; returns `valid()`.
@compile
@ieee
pub fn welford(w: list[f32], c: list[int], i: int, x: f32) -> bool {
    let o = i * WM_SIZE
    var count = c[i]
    if count == 0 {
        c[i] = 1
        w[o + WM_MEAN] = x
        w[o + WM_M2] = 0.0
        w[o + WM_MEAN_ACC] = 0.0
        w[o + WM_M2_ACC] = 0.0
        return false
    } elif count == 65535 {
        let m2: f32 = w[o + WM_M2]
        let cf: f32 = count
        w[o + WM_M2] = m2 / cf
        w[o + WM_M2_ACC] = 0.0
        count = 1
    } else {
        count = count + 1
    }
    c[i] = count
    let mean: f32 = w[o + WM_MEAN]
    let delta: f32 = x - mean
    let cnt: f32 = count
    let mean_change: f32 = delta / cnt
    let macc: f32 = w[o + WM_MEAN_ACC]
    let y: f32 = mean_change - macc
    let t: f32 = mean + y
    w[o + WM_MEAN_ACC] = t - mean - y
    w[o + WM_MEAN] = t
    let m2c: f32 = delta * (x - t)
    let m2: f32 = w[o + WM_M2]
    let m2acc: f32 = w[o + WM_M2_ACC]
    let y2: f32 = m2c - m2acc
    let t2: f32 = m2 + y2
    w[o + WM_M2_ACC] = t2 - m2 - y2
    let zero: f32 = 0.0
    var m2n: f32 = t2
    if not _gt(m2n, zero) { m2n = zero }
    w[o + WM_M2] = m2n
    if not _finite(t) or not _finite(m2n) {
        c[i] = 0
        for j in 0..WM_SIZE { w[o + j] = 0.0 }
        return false
    }
    return count > 2
}

#: VehicleIMU's `UpdateAccel`/`UpdateGyro` after the message checks: the interval statistics (means `mi` and
#: `mi + 1`) when `interval` is set, the temperature sum (`tf[ti]`, count `tn[ti]`), and `Integrator::put` with
#: dt from the sample times. Returns true when the integrator needs reconfiguring.
@compile
@ieee
pub fn imu_accumulate(
    f: list[f32],
    n: list[int],
    w: list[f32],
    c: list[int],
    mi: int,
    interval: bool,
    ts: int,
    last: int,
    samples: int,
    member: f32,
    tf: list[f32],
    tn: list[int],
    ti: int,
    temperature: f32,
    x: f32,
    y: f32,
    z: f32,
    coning: bool
) -> bool {
    var reconfigure = false
    if interval {
        let iv: f32 = uf(ts - last)
        let _a = welford(w, c, mi, iv)
        let sn = if samples > 1 { samples } else { 1 }
        let sf: f32 = sn
        let _b = welford(w, c, mi + 1, iv / sf)
        let cnt = c[mi]
        if cnt > 2 and cnt % 10 == 0 {
            let mean: f32 = w[mi * WM_SIZE + WM_MEAN]
            let d: f32 = mean - member
            let m2: f32 = w[mi * WM_SIZE + WM_M2]
            let den: f32 = cnt - 1
            let var_: f32 = m2 / den
            if not _finite(member) or _gt(d * d, var_) { reconfigure = true }
        }
    }
    if _finite(temperature) {
        let s: f32 = tf[ti]
        if tn[ti] == 0 or not _finite(s) {
            tf[ti] = temperature
            tn[ti] = 1
        } else {
            tf[ti] = s + temperature
            tn[ti] = tn[ti] + 1
        }
    }
    let e6: f32 = 0.000001
    let dt: f32 = uf(ts - last) * e6
    k.integ_put(f, n, x, y, z, dt, coning)
    return reconfigure
}

#: VehicleIMU::Publish's integration: reset both integrators (accel first), then with both calibrations enabled
#: correct the deltas (`out[0..3]` delta angle, `out[3..6]` delta velocity, vibration metrics, coning metric).
#: `dts` gets the gyro and accel integration times (us). Returns false when not published.
@compile
@ieee
pub fn imu_publish(
    af: list[f32],
    an: list[int],
    gf: list[f32],
    gn: list[int],
    acal: list[f32],
    gcal: list[f32],
    avib: list[f32],
    gvib: list[f32],
    coning: list[f32],
    enabled: bool,
    tmp: list[f32],
    out: list[f32],
    dts: list[int]
) -> bool {
    for i in 0..3 { tmp[6 + i] = gf[IF_BETA + i] }
    let dv_dt = k.integ_reset(af, an, tmp, false)
    if dv_dt < 0 { return false }
    for i in 0..3 { tmp[3 + i] = tmp[i] }
    let da_dt = k.integ_reset(gf, gn, tmp, true)
    if da_dt < 0 { return false }
    if not enabled { return false }
    for i in 0..3 { tmp[9 + i] = tmp[i] }
    let gyro_dt_s: f32 = _correct(gcal, tmp, 9, da_dt, gvib, out, 0)
    let a: f32 = coning[0]
    let t: f32 = coning[1]
    coning[0] = a + k.norm3(tmp, 6) * gyro_dt_s
    coning[1] = t + gyro_dt_s
    let _adt: f32 = _correct(acal, tmp, 3, dv_dt, avib, out, 3)
    dts[0] = da_dt
    dts[1] = dv_dt
    return true
}

fn _correct(
    cal: list[f32],
    d: list[f32],
    o: int,
    dt_us: int,
    st: list[f32],
    out: list[f32],
    oo: int
) -> f32 {
    let us: f32 = dt_us
    let e6: f32 = 0.000001
    let dt_s: f32 = e6 * us
    let one: f32 = 1.0
    let inv: f32 = one / dt_s
    let d0: f32 = d[o]
    let d1: f32 = d[o + 1]
    let d2: f32 = d[o + 2]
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
    out[oo] = r0 * dt_s
    out[oo + 1] = r1 * dt_s
    out[oo + 2] = r2 * dt_s
    return dt_s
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

fn _pre(cal: list[f32], i: int, x: f32) -> f32 {
    let th: f32 = cal[CAL_THERM + i]
    let of: f32 = cal[CAL_OFF + i]
    let sc: f32 = cal[CAL_SCALE + i]
    return (x - th - of) * sc
}

fn _norm(x: f32, y: f32, z: f32) -> f32 {
    var s: f32 = 0.0
    s = s + x * x
    s = s + y * y
    s = s + z * z
    return sqrt(s)
}

#: The latency means after a vehicle_imu publish: mean 5 from the last gyro publication time, mean 4 from the last
#: gyro sample time, both to `now`.
@compile
@ieee
pub fn imu_latency(
    w: list[f32],
    c: list[int],
    now: int,
    gyro_timestamp: int,
    gyro_sample: int
) -> void {
    let _a = welford(w, c, 5, uf(now - gyro_timestamp))
    let _b = welford(w, c, 4, uf(now - gyro_sample))
}

#: VehicleIMU::Run's catch-up test: the accel is behind when `accel_ts < gyro_ts - 0.5 * accel_interval`.
@compile
@ieee
pub fn accel_behind(accel_ts: int, gyro_ts: int, accel_interval: f32) -> bool {
    let half: f32 = 0.5
    let g: f32 = uf(gyro_ts)
    let a: f32 = uf(accel_ts)
    return _lt(a, g - half * accel_interval)
}

#: VehicleIMU::Run's gyro catch-up test: both latency means valid and the publication latency above the gyro
#: interval.
@compile
@ieee
pub fn gyro_lagging(w: list[f32], c: list[int]) -> bool {
    if c[5] <= 2 or c[2] <= 2 { return false }
    let a: f32 = w[5 * WM_SIZE + WM_MEAN]
    let b: f32 = w[2 * WM_SIZE + WM_MEAN]
    return _gt(a, b)
}
