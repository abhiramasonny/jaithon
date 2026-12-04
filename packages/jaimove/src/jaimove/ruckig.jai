#: Jerk-limited state-to-state durations in the manner of Ruckig: per joint the fastest of two profile families
#: (ramp, cruise, ramp through zero acceleration; one acceleration excursion with a hold) between two (position,
#: velocity, acceleration) states, synchronized to the slowest joint. Not every Ruckig profile type is covered.
from std.math import sqrt

#: Advance (p, v, a) by `t` seconds under constant jerk `j`.
pub fn integrate(p: float, v: float, a: float, j: float, t: float) -> (float, float, float) {
    return (
        p + v * t + a * t * t / 2.0 + j * t * t * t / 6.0,
        v + a * t + j * t * t / 2.0,
        a + j * t
    )
}

fn _ramp(
    v0: float,
    a0: float,
    v1: float,
    a1: float,
    amax: float,
    jmax: float,
    out: list[float],
    o: int
) -> bool {
    let s = if v1 - v0 >= (a0 + a1) / 2.0 * abs(a1 - a0) / jmax { 1.0 } else { -1.0 }
    let b0 = s * a0
    let b1 = s * a1
    let dv = s * (v1 - v0)
    var ap = amax
    var hold = (dv - (2.0 * amax * amax - b0 * b0 - b1 * b1) / (2.0 * jmax)) / amax
    if hold < 0.0 {
        let arg = jmax * dv + (b0 * b0 + b1 * b1) / 2.0
        if arg < 0.0 { return false }
        ap = sqrt(arg)
        hold = 0.0
    }
    if ap < max(b0, b1) - 1e-12 { return false }
    let t1 = max(0.0, (ap - b0) / jmax)
    let t3 = max(0.0, (ap - b1) / jmax)
    var p = 0.0
    var v = v0
    var a = a0
    let (p1, v1a, a1a) = integrate(p, v, a, s * jmax, t1)
    let (p2, v2, a2) = integrate(p1, v1a, a1a, 0.0, hold)
    let (p3, _v3, _a3) = integrate(p2, v2, a2, -s * jmax, t3)
    out[o] = t1 + hold + t3
    out[o + 1] = p3
    return true
}

fn _three(
    dp: float,
    v0: float,
    a0: float,
    vf: float,
    af: float,
    vmax: float,
    ap: float,
    jmax: float,
    out: list[float]
) -> bool {
    if abs(ap) < 1e-12 { return false }
    let t1 = abs(ap - a0) / jmax
    let t3 = abs(af - ap) / jmax
    let hold = (vf - v0 - (a0 + ap) / 2.0 * t1 - (ap + af) / 2.0 * t3) / ap
    if hold < 0.0 { return false }
    let j1 = if ap >= a0 { jmax } else { -jmax }
    let j3 = if af >= ap { jmax } else { -jmax }
    let (p1, v1, a1) = integrate(0.0, v0, a0, j1, t1)
    let (p2, v2, a2) = integrate(p1, v1, a1, 0.0, hold)
    let (p3, _v3, _a3) = integrate(p2, v2, a2, j3, t3)
    if abs(v1) > vmax + 1e-9 or abs(v2) > vmax + 1e-9 { return false }
    out[0] = t1 + hold + t3
    out[1] = p3 - dp
    return true
}

fn _three_phase(
    dp: float,
    v0: float,
    a0: float,
    vf: float,
    af: float,
    vmax: float,
    amax: float,
    jmax: float
) -> float {
    var best = 1.0e300
    var r: list[float] = [0.0, 0.0]
    let steps = 400
    var prev_ok = _three(dp, v0, a0, vf, af, vmax, -amax, jmax, r)
    var prev_e = r[1]
    var prev_a = -amax
    for k in 1..steps + 1 {
        let ap = -amax + 2.0 * amax * float(k) / float(steps)
        let fine = _three(dp, v0, a0, vf, af, vmax, ap, jmax, r)
        let e = r[1]
        if prev_ok and fine and prev_e * e <= 0.0 {
            var lo = prev_a
            var hi = ap
            var flo = prev_e
            var it = 0
            while it < 200 and hi - lo > 1e-15 {
                it += 1
                let mid = (lo + hi) / 2.0
                if not _three(dp, v0, a0, vf, af, vmax, mid, jmax, r) { break }
                if r[1] * flo <= 0.0 {
                    hi = mid
                } else {
                    lo = mid
                    flo = r[1]
                }
            }
            if _three(dp, v0, a0, vf, af, vmax, (lo + hi) / 2.0, jmax, r) and abs(r[1]) < 1e-9 {
                best = min(best, r[0])
            }
        }
        prev_ok = fine
        prev_e = e
        prev_a = ap
    }
    return best
}

fn _profile(
    v0: float,
    a0: float,
    vf: float,
    af: float,
    vc: float,
    amax: float,
    jmax: float,
    out: list[float]
) -> bool {
    if not _ramp(v0, a0, vc, 0.0, amax, jmax, out, 2) or
        not _ramp(vc, 0.0, vf, af, amax, jmax, out, 4) {
        return false
    }
    out[0] = out[2] + out[4]
    out[1] = out[3] + out[5]
    return true
}

#: The shortest time to move one joint from (p0, v0, a0) to (pf, vf, af) with |v| <= vmax, |a| <= amax and
#: |jerk| <= jmax: a peak (or cruise) velocity between an acceleration ramp and a deceleration ramp, chosen as the
#: fastest one whose distance matches. Null when no profile of that family reaches the target.
pub fn min_time(
    p0: float,
    v0: float,
    a0: float,
    pf: float,
    vf: float,
    af: float,
    vmax: float,
    amax: float,
    jmax: float
) -> float? {
    let dp = pf - p0
    if abs(dp) < 1e-15 and abs(v0 - vf) < 1e-15 and abs(a0 - af) < 1e-15 { return 0.0 }
    var best = 1.0e300
    var r: list[float] = [0.0] * 6
    for vc in [vmax, -vmax] {
        if _profile(v0, a0, vf, af, vc, amax, jmax, r) {
            let cruise = (dp - r[1]) / vc
            if cruise >= 0.0 { best = min(best, r[0] + cruise) }
        }
    }
    best = min(best, _three_phase(dp, v0, a0, vf, af, vmax, amax, jmax))
    let steps = 400
    var prev_ok = _profile(v0, a0, vf, af, -vmax, amax, jmax, r)
    var prev_d = r[1]
    var prev_v = -vmax
    for k in 1..steps + 1 {
        let vc = -vmax + 2.0 * vmax * float(k) / float(steps)
        let ok = _profile(v0, a0, vf, af, vc, amax, jmax, r)
        let d = r[1]
        if prev_ok and ok and (prev_d - dp) * (d - dp) <= 0.0 {
            var lo = prev_v
            var hi = vc
            var flo = prev_d - dp
            var it = 0
            while it < 200 and hi - lo > 1e-15 {
                it += 1
                let mid = (lo + hi) / 2.0
                if not _profile(v0, a0, vf, af, mid, amax, jmax, r) { break }
                if (r[1] - dp) * flo <= 0.0 {
                    hi = mid
                } else {
                    lo = mid
                    flo = r[1] - dp
                }
            }
            if _profile(v0, a0, vf, af, (lo + hi) / 2.0, amax, jmax, r) { best = min(best, r[0]) }
        }
        prev_ok = ok
        prev_d = d
        prev_v = vc
    }
    if best < 1.0e299 { return best }
    return null
}

#: The synchronized duration of a multi-joint jerk-limited move: the slowest joint's shortest time, or null when
#: some joint has no profile.
pub fn min_duration(
    p0: list[float],
    v0: list[float],
    a0: list[float],
    pf: list[float],
    vf: list[float],
    af: list[float],
    vmax: list[float],
    amax: list[float],
    jmax: list[float]
) -> float? {
    var t = 0.0
    for i in 0..p0.len() {
        let ti = min_time(p0[i], v0[i], a0[i], pf[i], vf[i], af[i], vmax[i], amax[i], jmax[i])
        if ti == null { return null }
        t = max(t, ti ?? 0.0)
    }
    return t
}
