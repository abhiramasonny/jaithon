#: Typed-tier kernels for the control loop on flat lists: command mirroring, mock dynamics, trajectory
#: splines, tolerance checks, diff drive odometry and PID steps. A slot of -1 means "no such interface".
from std.math import sin, cos, fabs, sqrt

@compile
fn is_finite(x: float) -> bool {
    return x - x == 0.0
}

@compile
fn copy_slots(values: list[float], src: list[int], dst: list[int]) -> void {
    for i in 0..src.len() { values[dst[i]] = values[src[i]] }
}

@compile
fn store(values: list[float], slots: list[int], data: list[float]) -> void {
    for i in 0..slots.len() { values[slots[i]] = data[i] }
}

@compile
fn load(values: list[float], slots: list[int], data: list[float]) -> void {
    for i in 0..slots.len() { data[i] = values[slots[i]] }
}

@compile
fn store_from(values: list[float], slots: list[int], data: list[float], offset: int) -> void {
    for i in 0..slots.len() { values[slots[i]] = data[offset + i] }
}

@compile
fn load_into(values: list[float], slots: list[int], data: list[float], offset: int) -> void {
    for i in 0..slots.len() {
        if slots[i] >= 0 { data[offset + i] = values[slots[i]] }
    }
}

@compile
fn fill(data: list[float], start: int, count: int, value: float) -> void {
    for i in start..start + count { data[i] = value }
}

@compile
fn mirror(values: list[float], cmd: list[int], state: list[int], offset: float) -> int {
    var bad: int = 0
    for i in 0..cmd.len() {
        let c: float = values[cmd[i]]
        if is_finite(c) {
            values[state[i]] = c + offset
        } elif c == c {
            bad += 1
        }
    }
    return bad
}

@compile
fn mock_dynamics(
    values: list[float],
    mode: list[int],
    sp: list[int],
    sv: list[int],
    sa: list[int],
    cp: list[int],
    cv: list[int],
    ca: list[int],
    dt: float,
    offset: float
) -> void {
    for j in 0..mode.len() {
        var p: float = 0.0
        var v: float = 0.0
        var a: float = 0.0
        if sp[j] >= 0 { p = values[sp[j]] }
        if sv[j] >= 0 { v = values[sv[j]] }
        if sa[j] >= 0 { a = values[sa[j]] }
        if not is_finite(v) { v = 0.0 }
        if not is_finite(p) { p = 0.0 }
        let m: int = mode[j]
        if m == 0 and cp[j] >= 0 {
            let c: float = values[cp[j]]
            if is_finite(c) {
                let old: float = p
                let old_v: float = v
                p = c + offset
                v = (p - old) / dt
                a = (v - old_v) / dt
            }
        } elif m == 1 and cv[j] >= 0 {
            let c: float = values[cv[j]]
            if is_finite(c) {
                a = (c - v) / dt
                v = c
            }
            p = p + v * dt
        } elif m == 2 and ca[j] >= 0 {
            let c: float = values[ca[j]]
            if is_finite(c) { a = c }
            if not is_finite(a) { a = 0.0 }
            v = v + a * dt
            p = p + v * dt
        }
        if sp[j] >= 0 { values[sp[j]] = p }
        if sv[j] >= 0 { values[sv[j]] = v }
        if sa[j] >= 0 { values[sa[j]] = a }
    }
}

@compile
fn spline(
    out: list[float],
    a: list[float],
    b: list[float],
    dim: int,
    has_vel: bool,
    has_acc: bool,
    elapsed: float,
    span: float
) -> void {
    var t: float = elapsed
    var hv: bool = has_vel
    var ha: bool = has_acc
    if t < 0.0 {
        t = 0.0
        hv = false
        ha = false
    }
    if t > span {
        t = span
        hv = false
        ha = false
    }
    let t2: float = t * t
    let t3: float = t2 * t
    let t4: float = t3 * t
    let t5: float = t4 * t
    let T2: float = span * span
    let T3: float = T2 * span
    let T4: float = T3 * span
    let T5: float = T4 * span
    for i in 0..dim {
        let p0: float = a[i]
        let v0: float = a[dim + i]
        let a0: float = a[2 * dim + i]
        let p1: float = b[i]
        let v1: float = b[dim + i]
        let a1: float = b[2 * dim + i]
        if not hv and not ha {
            var c1: float = 0.0
            if span != 0.0 { c1 = (p1 - p0) / span }
            out[i] = p0 + t * c1
            out[dim + i] = c1
            out[2 * dim + i] = 0.0
        } elif hv and not ha {
            var c2: float = 0.0
            var c3: float = 0.0
            if span != 0.0 {
                c2 = (-3.0 * p0 + 3.0 * p1 - 2.0 * v0 * span - v1 * span) / T2
                c3 = (2.0 * p0 - 2.0 * p1 + v0 * span + v1 * span) / T3
            }
            out[i] = p0 + t * v0 + t2 * c2 + t3 * c3
            out[dim + i] = v0 + t * 2.0 * c2 + t2 * 3.0 * c3
            out[2 * dim + i] = 2.0 * c2 + t * 6.0 * c3
        } else {
            let c2: float = 0.5 * a0
            var c3: float = 0.0
            var c4: float = 0.0
            var c5: float = 0.0
            if span != 0.0 {
                c3 = (-20.0 * p0 + 20.0 * p1 - 3.0 * a0 * T2 + a1 * T2 - 12.0 * v0 * span - 8.0 * v1 * span) /
                    (2.0 * T3)
                c4 = (30.0 * p0 - 30.0 * p1 + 3.0 * a0 * T2 - 2.0 * a1 * T2 + 16.0 * v0 * span + 14.0 * v1 * span) /
                    (2.0 * T4)
                c5 = (-12.0 * p0 + 12.0 * p1 - a0 * T2 + a1 * T2 - 6.0 * v0 * span - 6.0 * v1 * span) /
                    (2.0 * T5)
            }
            out[i] = p0 + t * v0 + t2 * c2 + t3 * c3 + t4 * c4 + t5 * c5
            out[dim + i] = v0 + t * 2.0 * c2 + t2 * 3.0 * c3 + t3 * 4.0 * c4 + t4 * 5.0 * c5
            out[2 * dim + i] = 2.0 * c2 + t * 6.0 * c3 + t2 * 12.0 * c4 + t3 * 20.0 * c5
        }
    }
}

@compile
fn errors(
    err: list[float],
    desired: list[float],
    current: list[float],
    wrap: list[bool],
    dim: int
) -> void {
    let pi: float = 3.141592653589793
    for i in 0..dim {
        var e: float = desired[i] - current[i]
        if wrap[i] {
            let two: float = 2.0 * pi
            var d: float = e - two * float(int(e / two))
            if d > pi { d = d - two }
            if d < -pi { d = d + two }
            e = d
        }
        err[i] = e
        err[dim + i] = desired[dim + i] - current[dim + i]
        err[2 * dim + i] = desired[2 * dim + i] - current[2 * dim + i]
    }
}

@compile
fn first_violation(
    err: list[float],
    tol: list[float],
    dim: int,
    has_vel: bool,
    has_acc: bool
) -> int {
    for i in 0..dim {
        let tp: float = tol[i]
        let tv: float = tol[dim + i]
        let ta: float = tol[2 * dim + i]
        if tp > 0.0 and fabs(err[i]) > tp { return i }
        if has_vel and tv > 0.0 and fabs(err[dim + i]) > tv { return i }
        if has_acc and ta > 0.0 and fabs(err[2 * dim + i]) > ta { return i }
    }
    return -1
}

@compile
fn integrate_exact(s: list[float], linear: float, angular: float) -> void {
    if fabs(angular) < 1e-6 {
        let direction: float = s[2] + angular * 0.5
        s[0] = s[0] + linear * cos(direction)
        s[1] = s[1] + linear * sin(direction)
        s[2] = s[2] + angular
    } else {
        let old: float = s[2]
        let r: float = linear / angular
        s[2] = s[2] + angular
        s[0] = s[0] + r * (sin(s[2]) - sin(old))
        s[1] = s[1] - r * (cos(s[2]) - cos(old))
    }
}

@compile
fn pid_step(
    st: list[float],
    gains: list[float],
    err: float,
    err_dot: float,
    dt: float,
    use_dot: bool
) -> float {
    let p: float = gains[0]
    let i: float = gains[1]
    let d: float = gains[2]
    let imax: float = gains[3]
    let imin: float = gains[4]
    if dt <= 0.0 or not is_finite(err) { return 0.0 }
    var de: float = err_dot
    if not use_dot { de = (err - st[1]) / dt }
    st[0] = st[0] + i * dt * err
    if st[0] > imax { st[0] = imax }
    if st[0] < imin { st[0] = imin }
    st[1] = err
    let out: float = p * err + st[0] + d * de
    st[2] = p * err
    st[3] = d * de
    return out
}

@compile
fn norm3(x: float, y: float, z: float) -> float {
    return sqrt(x * x + y * y + z * z)
}

@compile
fn cmin(a: float, b: float) -> float {
    if b < a { return b }
    return a
}

@compile
fn cmax(a: float, b: float) -> float {
    if a < b { return b }
    return a
}

@compile
fn cclamp(v: float, lo: float, hi: float) -> float {
    if v < lo { return lo }
    if hi < v { return hi }
    return v
}

@compile
fn outside(v: float, lo: float, hi: float) -> bool {
    return v < lo or v > hi
}

@compile
fn position_bounds(
    lim: list[float],
    l: int,
    have_ap: bool,
    ap: float,
    have_av: bool,
    av: float,
    have_ref: bool,
    ref: float,
    dt: float,
    out: list[float]
) -> bool {
    let has_pos: bool = lim[l] > 0.5
    let min_pos: float = lim[l + 1]
    let max_pos: float = lim[l + 2]
    let max_vel: float = lim[l + 4]
    var lo: float = min_pos
    var hi: float = max_pos
    if have_ap and has_pos {
        if ap > max_pos + 0.0087 or ap < min_pos - 0.0087 { return false }
    }
    if lim[l + 3] > 0.5 {
        var avabs: float = 0.0
        if have_av { avabs = fabs(av) }
        var delta_vel: float = max_vel
        if lim[l + 5] > 0.5 { delta_vel = avabs + lim[l + 6] * dt }
        let step: float = cmin(max_vel, delta_vel) * dt
        if have_ref {
            lo = cmax(cmin(ref - step, hi), lo)
            hi = cmin(cmax(ref + step, lo), hi)
        }
    }
    if lo > hi {
        let t: float = lo
        lo = hi
        hi = t
    }
    out[0] = lo
    out[1] = hi
    return true
}

@compile
fn velocity_bounds(
    lim: list[float],
    l: int,
    want: float,
    have_ap: bool,
    ap: float,
    have_prev: bool,
    prev_vel: float,
    dt: float,
    out: list[float]
) -> void {
    let inf: float = 1.0e308 * 10.0
    if lim[l + 3] < 0.5 {
        out[0] = -inf
        out[1] = inf
        return
    }
    let min_pos: float = lim[l + 1]
    let max_pos: float = lim[l + 2]
    let max_vel: float = lim[l + 4]
    let tol: float = 0.002
    var lo: float = -max_vel
    var hi: float = max_vel
    if lim[l] > 0.5 and have_ap {
        lo = cmax((min_pos - ap) / dt, lo)
        hi = cmin((max_pos - ap) / dt, hi)
        if ap > max_pos or ap < min_pos {
            if ap < max_pos + tol and ap > min_pos and want >= 0.0 or
                ap > min_pos - tol and ap < max_pos and want <= 0.0 {
                lo = 0.0
                hi = 0.0
            } elif ap > max_pos + tol or ap < min_pos - tol {
                lo = 0.0
                hi = 0.0
            }
        }
    }
    if lim[l + 5] > 0.5 and have_prev {
        let dv: float = lim[l + 6] * dt
        lo = cmax(prev_vel - dv, lo)
        hi = cmin(prev_vel + dv, hi)
    }
    if lo > hi {
        let t: float = lo
        lo = hi
        hi = t
    }
    out[0] = lo
    out[1] = hi
}

@compile
fn effort_bounds(
    lim: list[float],
    l: int,
    have_ap: bool,
    ap: float,
    have_av: bool,
    av: float,
    out: list[float]
) -> void {
    let inf: float = 1.0e308 * 10.0
    if lim[l + 11] < 0.5 {
        out[0] = -inf
        out[1] = inf
        return
    }
    let max_eff: float = lim[l + 12]
    var lo: float = -max_eff
    var hi: float = max_eff
    if lim[l] > 0.5 and have_ap and have_av {
        if ap <= lim[l + 1] and av <= 0.0 {
            lo = 0.0
        } elif ap >= lim[l + 2] and av >= 0.0 {
            hi = 0.0
        }
    }
    if lim[l + 3] > 0.5 and have_av {
        if av < -lim[l + 4] {
            lo = 0.0
        } elif av > lim[l + 4] {
            hi = 0.0
        }
    }
    if lo > hi {
        let t: float = lo
        lo = hi
        hi = t
    }
    out[0] = lo
    out[1] = hi
}

@compile
fn acceleration_bound(lim: list[float], l: int, want: float, have_av: bool, av: float) -> float {
    let braking: bool = want < 0.0 and have_av and av > 0.0 or want > 0.0 and have_av and av < 0.0
    if lim[l + 7] > 0.5 and braking { return fabs(lim[l + 8]) }
    if lim[l + 5] > 0.5 { return fabs(lim[l + 6]) }
    return 1.0e308 * 10.0
}

@compile
fn signed(magnitude: float, sign: float) -> float {
    if sign < 0.0 or sign == 0.0 and 1.0 / sign < 0.0 { return -magnitude }
    return magnitude
}

@compile
fn limit_joints(
    values: list[float],
    lim: list[float],
    soft: list[float],
    slots: list[int],
    prev: list[float],
    dt: float,
    bounds: list[float]
) -> int {
    let inf: float = 1.0e308 * 10.0
    var limited: int = 0
    if dt <= 0.0 { return 0 }
    let n: int = slots.len() // 10
    for j in 0..n {
        let l: int = j * 14
        let s: int = j * 10
        let p: int = j * 5
        let q: int = j * 4
        let has_vel: bool = lim[l + 3] > 0.5
        let max_vel: float = lim[l + 4]
        let max_jerk: float = lim[l + 10]
        let soft_mode: bool = lim[l + 13] > 0.5
        let have_ap: bool = slots[s] >= 0
        let have_av: bool = slots[s + 1] >= 0
        var ap: float = 0.0
        var av: float = 0.0
        if have_ap { ap = values[slots[s]] }
        if have_av { av = values[slots[s + 1]] }
        var pp: float = prev[p]
        var have_pp: bool = prev[p + 1] > 0.5
        var pv: float = prev[p + 2]
        var have_pv: bool = prev[p + 3] > 0.5
        var has_data: bool = prev[p + 4] > 0.5
        if not has_data {
            if slots[s + 5] >= 0 {
                let d: float = values[slots[s + 5]]
                if have_ap {
                    pp = ap
                    have_pp = true
                } elif d == d {
                    pp = d
                    have_pp = true
                }
            }
            if slots[s + 6] >= 0 {
                let d: float = values[slots[s + 6]]
                if have_av {
                    pv = av
                    have_pv = true
                } elif d == d {
                    pv = d
                    have_pv = true
                }
            }
            for k in 7..10 {
                if slots[s + k] >= 0 {
                    let d: float = values[slots[s + k]]
                    if slots[s + k - 5] >= 0 or d == d { has_data = true }
                }
            }
            if have_pp or have_pv { has_data = true }
        }
        var soft_min_vel: float = -inf
        var soft_max_vel: float = inf
        let smin: float = soft[q]
        let smax: float = soft[q + 1]
        let kp: float = soft[q + 2]
        let kv: float = soft[q + 3]
        let has_soft_pos: bool = is_finite(smin) and is_finite(smax) and smax - smin > 1e-10
        let has_soft: bool = has_soft_pos and is_finite(kp) and fabs(kp) > 1e-10
        var act_position: float = inf
        var prev_position: float = inf
        if soft_mode {
            if have_ap {
                act_position = ap
            } elif have_pp and is_finite(pp) {
                act_position = pp
            }
            if have_pp and is_finite(pp) {
                prev_position = pp
            } elif have_ap {
                prev_position = ap
            }
            if has_vel {
                soft_min_vel = -max_vel
                soft_max_vel = max_vel
                if lim[l] > 0.5 and has_soft and is_finite(prev_position) {
                    soft_min_vel = cclamp(-kp * (prev_position - smin), -max_vel, max_vel)
                    soft_max_vel = cclamp(-kp * (prev_position - smax), -max_vel, max_vel)
                    if is_finite(act_position) and
                        (act_position < lim[l + 1] - 0.002 or act_position > lim[l + 2] + 0.002) {
                        soft_min_vel = 0.0
                        soft_max_vel = 0.0
                    } elif act_position < smin or act_position > smax {
                        let reach: float = 3.14159265358979323846 / 180.0
                        soft_min_vel = signed(reach, soft_min_vel)
                        soft_max_vel = signed(reach, soft_max_vel)
                    }
                }
            }
        }
        if slots[s + 5] >= 0 {
            let want: float = values[slots[s + 5]]
            if want == want {
                if not position_bounds(lim, l, have_ap, ap, have_av, av, have_pp or have_ap, if have_pp {
                    pp
                } else {
                    ap
                }, dt, bounds) {
                    return -(j + 1)
                }
                var lo: float = bounds[0]
                var hi: float = bounds[1]
                if soft_mode {
                    var low: float = -inf
                    var high: float = inf
                    if has_soft_pos {
                        low = smin
                        high = smax
                    }
                    if has_vel and is_finite(prev_position) {
                        low = cclamp(prev_position + soft_min_vel * dt, low, high)
                        high = cclamp(prev_position + soft_max_vel * dt, low, high)
                    }
                    let soft_high: float = high
                    low = cmax(low, lo)
                    high = cmin(high, hi)
                    if low > high {
                        var closest: float = hi
                        if soft_high < lo { closest = lo }
                        low = closest
                        high = closest
                    }
                    lo = low
                    hi = high
                }
                if outside(want, lo, hi) { limited += 1 }
                let got: float = cclamp(want, lo, hi)
                values[slots[s + 5]] = got
                pp = got
                have_pp = true
                has_data = true
            }
        }
        if slots[s + 6] >= 0 {
            let want: float = values[slots[s + 6]]
            if want == want {
                velocity_bounds(lim, l, want, have_ap, ap, have_pv, pv, dt, bounds)
                var lo: float = bounds[0]
                var hi: float = bounds[1]
                if soft_mode {
                    if has_vel and lim[l + 5] > 0.5 and have_av {
                        soft_min_vel = cmax(av - lim[l + 6] * dt, soft_min_vel)
                        soft_max_vel = cmin(av + lim[l + 6] * dt, soft_max_vel)
                    }
                    soft_min_vel = cmax(soft_min_vel, lo)
                    soft_max_vel = cmin(soft_max_vel, hi)
                    lo = soft_min_vel
                    hi = soft_max_vel
                }
                if outside(want, lo, hi) { limited += 1 }
                let got: float = cclamp(want, lo, hi)
                values[slots[s + 6]] = got
                pv = got
                have_pv = true
                has_data = true
            }
        }
        if slots[s + 7] >= 0 {
            let want: float = values[slots[s + 7]]
            if want == want {
                effort_bounds(lim, l, have_ap, ap, have_av, av, bounds)
                var lo: float = bounds[0]
                var hi: float = bounds[1]
                if soft_mode and lim[l + 11] > 0.5 and is_finite(kv) and have_av {
                    let max_eff: float = lim[l + 12]
                    let slo: float = cclamp(-kv * (av - soft_min_vel), -max_eff, max_eff)
                    let shi: float = cclamp(-kv * (av - soft_max_vel), -max_eff, max_eff)
                    lo = cmax(slo, lo)
                    hi = cmin(shi, hi)
                }
                if outside(want, lo, hi) { limited += 1 }
                values[slots[s + 7]] = cclamp(want, lo, hi)
                has_data = true
            }
        }
        if slots[s + 8] >= 0 {
            let want: float = values[slots[s + 8]]
            if want == want {
                let bound: float = acceleration_bound(lim, l, want, have_av, av)
                if outside(want, -bound, bound) { limited += 1 }
                values[slots[s + 8]] = cclamp(want, -bound, bound)
                has_data = true
            }
        }
        if slots[s + 9] >= 0 {
            let want: float = values[slots[s + 9]]
            if want == want {
                if outside(want, -max_jerk, max_jerk) { limited += 1 }
                values[slots[s + 9]] = cclamp(want, -max_jerk, max_jerk)
                has_data = true
            }
        }
        prev[p] = pp
        prev[p + 1] = if have_pp { 1.0 } else { 0.0 }
        prev[p + 2] = pv
        prev[p + 3] = if have_pv { 1.0 } else { 0.0 }
        prev[p + 4] = if has_data { 1.0 } else { 0.0 }
    }
    return limited
}
