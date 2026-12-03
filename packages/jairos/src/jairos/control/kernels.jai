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
