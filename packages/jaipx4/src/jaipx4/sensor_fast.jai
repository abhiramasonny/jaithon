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
#: correct the deltas (`da` delta angle, `dv` delta velocity, vibration metrics, coning metric). `dts` gets the
#: gyro and accel integration times (us). Returns false when not published.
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
    da: list[float],
    dv: list[float],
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
    let gyro_dt_s: f32 = _correct(gcal, tmp, 9, da_dt, gvib, da)
    let a: f32 = coning[0]
    let t: f32 = coning[1]
    coning[0] = a + k.norm3(tmp, 6) * gyro_dt_s
    coning[1] = t + gyro_dt_s
    let _adt: f32 = _correct(acal, tmp, 3, dv_dt, avib, dv)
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
    out: list[float]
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
    let o0: f32 = r0 * dt_s
    let o1: f32 = r1 * dt_s
    let o2: f32 = r2 * dt_s
    out[0] = o0
    out[1] = o1
    out[2] = o2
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

#: DataValidatorGroup in flat buffers: `vi` holds the header (V_*) then V_STRIDE ints per DataValidator (VD_*),
#: `vf` the 3 last values per validator. At most V_MAX validators.
pub const V_CURR: int = 0
pub const V_PREV: int = 1
pub const V_TOGGLES: int = 2
pub const V_N: int = 3
pub const V_TIMEOUT: int = 4
pub const V_THRESHOLD: int = 5
pub const V_HDR: int = 6
pub const VD_TIME_LAST: int = 0
pub const VD_PRIORITY: int = 4
pub const VD_MASK: int = 6
pub const V_STRIDE: int = 8
pub const V_MAX: int = 4
pub const VI_SIZE: int = 38
pub const VF_SIZE: int = 12

const C_HDR: int = 6
const C_STRIDE: int = 8
const C_TL: int = 0
const C_EV: int = 1
const C_EC: int = 2
const C_ED: int = 3
const C_PR: int = 4
const C_EQ: int = 5
const C_MASK: int = 6

@ieee
fn _ge(a: f32, b: f32) -> bool {
    return a >= b
}

fn _abs(x: f32) -> f32 {
    let zero: f32 = 0.0
    return if _lt(x, zero) { zero - x } else { x }
}

fn _flag(v: int, bit: int) -> int { return if v & bit != 0 { v } else { v + bit } }

fn _put1(vi: list[int], vf: list[f32], b: int, o: int, x: f32) -> void {
    if _finite(x) {
        if vi[b + C_TL] != 0 {
            let p: f32 = vf[o]
            let eps: f32 = 0.000001
            if _lt(_abs(p - x), eps) {
                vi[b + C_EQ] = vi[b + C_EQ] + 1
            } else {
                vi[b + C_EQ] = 0
            }
        }
        vf[o] = x
    }
}

#: `DataValidatorGroup::put` of a 3-value sample to validator `index`.
@compile
@ieee
pub fn voter_put(
    vi: list[int],
    vf: list[f32],
    index: int,
    ts: int,
    x: f32,
    y: f32,
    z: f32,
    error_count: int,
    priority: int
) -> void {
    if index >= vi[V_N] { return }
    let b = C_HDR + index * C_STRIDE
    vi[b + C_EV] = vi[b + C_EV] + 1
    let ec = vi[b + C_EC]
    if error_count > ec {
        vi[b + C_ED] = vi[b + C_ED] + error_count - ec
    } elif vi[b + C_ED] > 0 {
        vi[b + C_ED] = vi[b + C_ED] - 1
    }
    vi[b + C_EC] = error_count
    vi[b + C_PR] = priority & 255
    _put1(vi, vf, b, 3 * index, x)
    _put1(vi, vf, b, 3 * index + 1, y)
    _put1(vi, vf, b, 3 * index + 2, z)
    vi[b + C_TL] = ts
}

fn _confidence(vi: list[int], j: int, ts: int) -> f32 {
    let b = C_HDR + j * C_STRIDE
    let zero: f32 = 0.0
    var ret: f32 = 1.0
    let tl = vi[b + C_TL]
    if tl == 0 {
        vi[b + C_MASK] = _flag(vi[b + C_MASK], 1)
        ret = zero
    } elif ts > tl + vi[V_TIMEOUT] {
        vi[b + C_MASK] = _flag(vi[b + C_MASK], 4)
        ret = zero
    } elif vi[b + C_EQ] > vi[V_THRESHOLD] {
        vi[b + C_MASK] = _flag(vi[b + C_MASK], 2)
        ret = zero
    } elif vi[b + C_EC] > 10000 {
        vi[b + C_MASK] = _flag(vi[b + C_MASK], 8)
        ret = zero
    } elif vi[b + C_ED] > 100 {
        vi[b + C_MASK] = _flag(vi[b + C_MASK], 16)
        vi[b + C_ED] = 100
    }
    if _gt(ret, zero) {
        let ed: f32 = vi[b + C_ED]
        let w: f32 = 100.0
        let one: f32 = 1.0
        ret = one - ed / w
        if _gt(ret, zero) { vi[b + C_MASK] = 0 }
    }
    return ret
}

#: `DataValidatorGroup::get_best`: the index of the best validator (-1 if none), with the failover bookkeeping.
@compile
@ieee
pub fn voter_best(vi: list[int], ts: int) -> int {
    let n = vi[V_N]
    let pre_best = vi[V_CURR]
    let zero: f32 = 0.0
    let regular: f32 = 0.9
    let close: f32 = 0.01
    let near: f32 = 0.1
    let eps: f32 = 0.00000011920928955078125
    var pre_conf: f32 = 1.0
    var pre_prio = -1
    var max_conf: f32 = -1.0
    var max_prio = -1000
    var max_index = -1
    var best = -1
    if pre_best >= 0 and pre_best < n {
        let prio = vi[C_HDR + pre_best * C_STRIDE + C_PR]
        let conf: f32 = _confidence(vi, pre_best, ts)
        pre_prio = prio
        pre_conf = conf
        if prio > 0 {
            max_index = pre_best
            max_conf = conf
            max_prio = prio
            best = pre_best
        }
    }
    for i in 0..n {
        let conf: f32 = _confidence(vi, i, ts)
        let pr = vi[C_HDR + i * C_STRIDE + C_PR]
        if pr != 0 {
            var take = false
            if _lt(max_conf, regular) and _ge(conf, regular) {
                take = true
            } elif _gt(conf, max_conf) and pr >= max_prio {
                take = true
            } elif _lt(_abs(conf - max_conf), close) and pr > max_prio {
                take = true
            }
            if take and _gt(conf, zero) {
                max_index = i
                max_conf = conf
                max_prio = pr
                best = i
            }
        }
    }
    let curr = vi[V_CURR]
    if max_index != curr or _lt(max_conf, eps) and curr >= 0 {
        var true_failsafe = true
        if pre_prio == 0 or
            pre_prio != -1 and pre_prio < max_prio and _lt(_abs(pre_conf - max_conf), near) {
            true_failsafe = false
            if best >= 0 { vi[C_HDR + best * C_STRIDE + C_MASK] = 0 }
        }
        if curr < 0 {
            vi[V_PREV] = max_index
        } else {
            vi[V_PREV] = pre_best
            if true_failsafe {
                vi[V_TOGGLES] = vi[V_TOGGLES] + 1
                if _lt(max_conf, eps) { max_index = -1 }
            }
        }
        vi[V_CURR] = max_index
    }
    return max_index
}

#: voted_sensors_update for one vehicle_imu: accel and gyro per second into `out[0..3]` and `out[3..6]`
#: (`delta * (1e6f / dt_us)`), then put into the accel and gyro voters at validator `i`.
@compile
@ieee
pub fn imu_vote(
    dv: list[float],
    dv_dt: int,
    da: list[float],
    da_dt: int,
    acc: list[float],
    gyr: list[float],
    avi: list[int],
    avf: list[f32],
    gvi: list[int],
    gvf: list[f32],
    i: int,
    ts: int,
    acc_err: int,
    gyr_err: int,
    acc_prio: int,
    gyr_prio: int
) -> void {
    let e6: f32 = 1000000.0
    let dvd: f32 = dv_dt
    let dad: f32 = da_dt
    let inv_v: f32 = e6 / dvd
    let inv_a: f32 = e6 / dad
    let v0: f32 = dv[0]
    let v1: f32 = dv[1]
    let v2: f32 = dv[2]
    let a0: f32 = da[0]
    let a1: f32 = da[1]
    let a2: f32 = da[2]
    let x0: f32 = v0 * inv_v
    let x1: f32 = v1 * inv_v
    let x2: f32 = v2 * inv_v
    let g0: f32 = a0 * inv_a
    let g1: f32 = a1 * inv_a
    let g2: f32 = a2 * inv_a
    acc[0] = x0
    acc[1] = x1
    acc[2] = x2
    gyr[0] = g0
    gyr[1] = g1
    gyr[2] = g2
    voter_put(avi, avf, i, ts, x0, x1, x2, acc_err, acc_prio)
    voter_put(gvi, gvf, i, ts, g0, g1, g2, gyr_err, gyr_prio)
}

fn _incons1(diff: list[f32], o: int, x: f32) -> void {
    let z: f32 = 0.0
    let one: f32 = 1.0
    let inv: f32 = one / one
    let m: f32 = (z + x) * inv
    let d: f32 = diff[o]
    let a: f32 = 0.95
    let b: f32 = 0.05
    diff[o] = a * d + b * (x - m)
}

#: voted_sensors_update's inconsistency filter for a single sensor at `diff[o..o + 3]`; returns `|diff|`.
@compile
@ieee
pub fn inconsistency(diff: list[f32], o: int, v: list[float]) -> f32 {
    let x: f32 = v[0]
    let y: f32 = v[1]
    let z: f32 = v[2]
    _incons1(diff, o, x)
    _incons1(diff, o + 1, y)
    _incons1(diff, o + 2, z)
    let a: f32 = diff[o]
    let b: f32 = diff[o + 1]
    let c: f32 = diff[o + 2]
    return _norm(a, b, c)
}

fn _correct3(cal: list[f32], x: f32, y: f32, z: f32, out: list[f32], o: int) -> void {
    let t0: f32 = _pre(cal, 0, x)
    let t1: f32 = _pre(cal, 1, y)
    let t2: f32 = _pre(cal, 2, z)
    out[o] = _row(cal, 0, t0, t1, t2)
    out[o + 1] = _row(cal, 1, t0, t1, t2)
    out[o + 2] = _row(cal, 2, t0, t1, t2)
}

#: VehicleAngularVelocity's FIFO filtering of one sample (`1e6f / dt` as the derivative rate) into `out[0..6]`.
@compile
@ieee
pub fn av_filter(
    gy: list[f32],
    raw: list[int],
    scale: f32,
    dt: f32,
    prev: list[f32],
    out: list[f32]
) -> void {
    let e6: f32 = 1000000.0
    k.gyro_fifo_filter(gy, raw, scale, e6 / dt, prev, out)
}

#: VehicleAngularVelocity::Publish's math: `av = Correct(filtered) - bias`, `aa = rotation * filtered derivative`.
@compile
@ieee
pub fn av_publish(
    cal: list[f32],
    filt: list[f32],
    bias: list[f32],
    av: list[f32],
    aa: list[f32],
    xyz: list[float],
    dxyz: list[float]
) -> void {
    let x: f32 = filt[0]
    let y: f32 = filt[1]
    let z: f32 = filt[2]
    _correct3(cal, x, y, z, av, 0)
    for i in 0..3 {
        let c: f32 = av[i]
        let b: f32 = bias[i]
        let r: f32 = c - b
        av[i] = r
        xyz[i] = r
    }
    let dx: f32 = filt[3]
    let dy: f32 = filt[4]
    let dz: f32 = filt[5]
    let a0: f32 = _row(cal, 0, dx, dy, dz)
    let a1: f32 = _row(cal, 1, dx, dy, dz)
    let a2: f32 = _row(cal, 2, dx, dy, dz)
    aa[0] = a0
    aa[1] = a1
    aa[2] = a2
    dxyz[0] = a0
    dxyz[1] = a1
    dxyz[2] = a2
}

#: VehicleAcceleration for one finite sample: calibrated, bias removed (kept in `prev`), low-passed into `out`.
#: Returns false (nothing changed) when an axis is not finite.
@compile
@ieee
pub fn acc_sample(
    cal: list[f32],
    lp: list[f32],
    x: f32,
    y: f32,
    z: f32,
    bias: list[f32],
    prev: list[f32],
    out: list[f32]
) -> bool {
    if not (_finite(x) and _finite(y) and _finite(z)) { return false }
    _correct3(cal, x, y, z, prev, 0)
    for i in 0..3 {
        let c: f32 = prev[i]
        let b: f32 = bias[i]
        prev[i] = c - b
    }
    k.lpf3_apply(lp, prev, out)
    return true
}

#: VehicleMagnetometer for one sensor_mag of instance `i`: calibrated into `last[3i..3i + 3]`, put into the voter
#: and, when `enabled`, added to `sums[3i..3i + 3]`.
@compile
@ieee
pub fn mag_sample(
    cal: list[f32],
    x: f32,
    y: f32,
    z: f32,
    vi: list[int],
    vf: list[f32],
    i: int,
    ts: int,
    error_count: int,
    priority: int,
    enabled: bool,
    last: list[f32],
    sums: list[f32]
) -> void {
    let o = 3 * i
    _correct3(cal, x, y, z, last, o)
    let zero: f32 = 0.0
    for j in 0..3 {
        let c: f32 = last[o + j]
        last[o + j] = c - zero
    }
    voter_put(vi, vf, i, ts, last[o], last[o + 1], last[o + 2], error_count, priority)
    if enabled {
        for j in 0..3 {
            let s: f32 = sums[o + j]
            let v: f32 = last[o + j]
            sums[o + j] = s + v
        }
    }
}

#: VehicleMagnetometer's inconsistency with one magnetometer: `diff = 0.95 diff + 0.05 (v - mean)`, mean of the
#: single enabled sample (`last[0..3]`); returns `|diff|`.
@compile
@ieee
pub fn mag_inconsistency(diff: list[f32], last: list[f32]) -> f32 {
    let zero: f32 = 0.0
    let one: f32 = 1.0
    let inv: f32 = one / one
    let a: f32 = 0.95
    let b: f32 = 0.05
    for j in 0..3 {
        let v: f32 = last[j]
        let s: f32 = zero + v
        let m: f32 = s * inv
        let d: f32 = diff[j]
        diff[j] = a * d + b * (v - m)
    }
    let x: f32 = diff[0]
    let y: f32 = diff[1]
    let z: f32 = diff[2]
    return _norm(x, y, z)
}
