#: Typed-tier kernels for the tf2 buffer: per-frame sample search, interpolation and the tree walk, on flat lists.
#: Frame meta `fm` holds 6 ints per frame id (base, head, count, cap, static, 0); `si` holds (stamp, parent) per sample, `dt` 7 floats.
from std.math import sqrt, trunc

const MAX_DEPTH: int = 1000

@compile
fn k_cos(x: float) -> float {
    let z: float = x * x
    let r: float = z *
        (4.16666666666666019037e-02 + z * (-1.38888888888741095749e-03 + z * (2.48015872894767294178e-05 + z * (-2.75573143513906633035e-07 + z * (2.08757232129817482790e-09 + z * -1.13596475577881948265e-11)))))
    return 1.0 - (0.5 * z - z * r)
}

@compile
fn k_sin(x: float) -> float {
    var a: float = x
    var sign: float = 1.0
    if a < 0.0 {
        a = -a
        sign = -1.0
    }
    if a > 0.7853981633974483 {
        let y: float = 1.5707963267948966 - a + 6.123233995736766e-17
        return sign * k_cos(y)
    }
    let z: float = a * a
    let v: float = z * a
    let r: float = 8.33333333332248946124e-03 +
        z * (-1.98412698298579493134e-04 + z * (2.75573137070700676789e-06 + z * (-2.50507602534068634195e-08 + z * 1.58969099521155010221e-10)))
    return sign * (a + v * (-1.66666666666666324348e-01 + z * r))
}

@compile
fn k_acos(x: float) -> float {
    if x < 0.5 {
        let z: float = x * x
        let p: float = z *
            (1.66666666666666657415e-01 + z * (-3.25565818622400915405e-01 + z * (2.01212532134862925881e-01 + z * (-4.00555345006794114027e-02 + z * (7.91534994289814532176e-04 + z * 3.47933107596021167570e-05)))))
        let q: float = 1.0 +
            z * (-2.40339491173441421878e+00 + z * (2.02094576023350569471e+00 + z * (-6.88283971605453293030e-01 + z * 7.70381505559019352791e-02)))
        let r: float = p / q
        return 1.57079632679489655800e+00 - (x - (6.12323399573676603587e-17 - x * r))
    }
    let z: float = (1.0 - x) * 0.5
    let s: float = sqrt(z)
    let p: float = z *
        (1.66666666666666657415e-01 + z * (-3.25565818622400915405e-01 + z * (2.01212532134862925881e-01 + z * (-4.00555345006794114027e-02 + z * (7.91534994289814532176e-04 + z * 3.47933107596021167570e-05)))))
    let q: float = 1.0 +
        z * (-2.40339491173441421878e+00 + z * (2.02094576023350569471e+00 + z * (-6.88283971605453293030e-01 + z * 7.70381505559019352791e-02)))
    let df: float = trunc(s * 1048576.0) / 1048576.0
    let c: float = (z - df * df) / (s + df)
    let r: float = p / q
    let w: float = r * s + c
    return 2.0 * (df + w)
}

@compile
fn find_closest(si: list[int], fm: list[int], f: int, t: int, res: list[int]) -> int {
    let o: int = f * 6
    let n: int = fm[o + 2]
    if n == 0 {
        res[2] = 1
        return 0
    }
    let first: int = fm[o] + fm[o + 1]
    let last: int = first + n - 1
    if fm[o + 4] == 1 or t == 0 {
        res[0] = last
        return 1
    }
    let latest: int = si[2 * last]
    let earliest: int = si[2 * first]
    if n == 1 {
        if latest == t {
            res[0] = last
            return 1
        }
        res[2] = 2
        res[3] = t
        res[4] = latest
        return 0
    }
    if t == latest {
        res[0] = last
        return 1
    }
    if t == earliest {
        res[0] = first
        return 1
    }
    if t > latest {
        res[2] = 4
        res[3] = t
        res[4] = latest
        return 0
    }
    if t < earliest {
        res[2] = 3
        res[3] = t
        res[4] = earliest
        return 0
    }
    var lo: int = first
    var hi: int = last
    while hi - lo > 1 {
        let mid: int = (lo + hi) // 2
        if si[2 * mid] <= t {
            lo = mid
        } else {
            hi = mid
        }
    }
    res[0] = lo
    res[1] = lo + 1
    return 2
}

@compile
fn sample_at(
    si: list[int],
    dt: list[float],
    fm: list[int],
    f: int,
    t: int,
    res: list[int],
    tmp: list[float]
) -> int {
    let n: int = find_closest(si, fm, f, t, res)
    if n == 0 {
        return 0
    }
    let one: int = res[0]
    res[5] = si[2 * one + 1]
    let a: int = one * 7
    if n == 2 and si[2 * one + 1] == si[2 * res[1] + 1] {
        let two: int = res[1]
        let b: int = two * 7
        let ratio: float = float(t - si[2 * one]) / float(si[2 * two] - si[2 * one])
        let rt: float = 1.0 - ratio
        tmp[0] = rt * dt[a] + ratio * dt[b]
        tmp[1] = rt * dt[a + 1] + ratio * dt[b + 1]
        tmp[2] = rt * dt[a + 2] + ratio * dt[b + 2]
        let x0: float = dt[a + 3]
        let y0: float = dt[a + 4]
        let z0: float = dt[a + 5]
        let w0: float = dt[a + 6]
        let x1: float = dt[b + 3]
        let y1: float = dt[b + 4]
        let z1: float = dt[b + 5]
        let w1: float = dt[b + 6]
        let magnitude: float = sqrt(
            (x0 * x0 + y0 * y0 + z0 * z0 + w0 * w0) *
                (x1 * x1 + y1 * y1 + z1 * z1 + w1 * w1)
        )
        let product: float = (x0 * x1 + y0 * y1 + z0 * z1 + w0 * w1) / magnitude
        var mag: float = product
        if mag < 0.0 {
            mag = -mag
        }
        if mag < 1.0 {
            var sign: float = 1.0
            if product < 0.0 {
                sign = -1.0
            }
            let theta: float = k_acos(sign * product)
            let s1: float = k_sin(sign * ratio * theta)
            let d: float = 1.0 / k_sin(theta)
            let s0: float = k_sin((1.0 - ratio) * theta)
            tmp[3] = (x0 * s0 + x1 * s1) * d
            tmp[4] = (y0 * s0 + y1 * s1) * d
            tmp[5] = (z0 * s0 + z1 * s1) * d
            tmp[6] = (w0 * s0 + w1 * s1) * d
        } else {
            tmp[3] = x0
            tmp[4] = y0
            tmp[5] = z0
            tmp[6] = w0
        }
        return 2
    }
    tmp[0] = dt[a]
    tmp[1] = dt[a + 1]
    tmp[2] = dt[a + 2]
    tmp[3] = dt[a + 3]
    tmp[4] = dt[a + 4]
    tmp[5] = dt[a + 5]
    tmp[6] = dt[a + 6]
    return 1
}

@compile
fn rotate(
    acc: list[float],
    o: int,
    qx: float,
    qy: float,
    qz: float,
    qw: float,
    vx: float,
    vy: float,
    vz: float
) -> void {
    let ix: float = -qx
    let iy: float = -qy
    let iz: float = -qz
    let iw: float = qw
    let px: float = qw * vx + qy * vz - qz * vy
    let py: float = qw * vy + qz * vx - qx * vz
    let pz: float = qw * vz + qx * vy - qy * vx
    let pw: float = -qx * vx - qy * vy - qz * vz
    acc[o] = pw * ix + px * iw + py * iz - pz * iy
    acc[o + 1] = pw * iy + py * iw + pz * ix - px * iz
    acc[o + 2] = pw * iz + pz * iw + px * iy - py * ix
}

@compile
fn accumulate(acc: list[float], o: int, tmp: list[float]) -> void {
    let qx: float = tmp[3]
    let qy: float = tmp[4]
    let qz: float = tmp[5]
    let qw: float = tmp[6]
    let vx: float = acc[o]
    let vy: float = acc[o + 1]
    let vz: float = acc[o + 2]
    rotate(acc, o, qx, qy, qz, qw, vx, vy, vz)
    acc[o] = acc[o] + tmp[0]
    acc[o + 1] = acc[o + 1] + tmp[1]
    acc[o + 2] = acc[o + 2] + tmp[2]
    let ax: float = acc[o + 3]
    let ay: float = acc[o + 4]
    let az: float = acc[o + 5]
    let aw: float = acc[o + 6]
    acc[o + 3] = qw * ax + qx * aw + qy * az - qz * ay
    acc[o + 4] = qw * ay + qy * aw + qz * ax - qx * az
    acc[o + 5] = qw * az + qz * aw + qx * ay - qy * ax
    acc[o + 6] = qw * aw - qx * ax - qy * ay - qz * az
}

@compile
fn build(acc: list[float], out: list[float], mode: int) -> void {
    if mode == 2 {
        out[0] = acc[0]
        out[1] = acc[1]
        out[2] = acc[2]
        out[3] = acc[3]
        out[4] = acc[4]
        out[5] = acc[5]
        out[6] = acc[6]
        return
    }
    let tx: float = acc[7]
    let ty: float = acc[8]
    let tz: float = acc[9]
    let tqx: float = acc[10]
    let tqy: float = acc[11]
    let tqz: float = acc[12]
    let tqw: float = acc[13]
    let iqx: float = -tqx
    let iqy: float = -tqy
    let iqz: float = -tqz
    let iqw: float = tqw
    rotate(out, 0, iqx, iqy, iqz, iqw, -tx, -ty, -tz)
    if mode == 1 {
        out[3] = iqx
        out[4] = iqy
        out[5] = iqz
        out[6] = iqw
        return
    }
    let ix: float = out[0]
    let iy: float = out[1]
    let iz: float = out[2]
    rotate(out, 0, iqx, iqy, iqz, iqw, acc[0], acc[1], acc[2])
    out[0] = out[0] + ix
    out[1] = out[1] + iy
    out[2] = out[2] + iz
    let sx: float = acc[3]
    let sy: float = acc[4]
    let sz: float = acc[5]
    let sw: float = acc[6]
    out[3] = iqw * sx + iqx * sw + iqy * sz - iqz * sy
    out[4] = iqw * sy + iqy * sw + iqz * sx - iqx * sz
    out[5] = iqw * sz + iqz * sw + iqx * sy - iqy * sx
    out[6] = iqw * sw - iqx * sx - iqy * sy - iqz * sz
}

@compile
fn finalize(acc: list[float], out: list[float], mode: int) -> void {
    build(acc, out, mode)
    let x: float = out[3]
    let y: float = out[4]
    let z: float = out[5]
    let w: float = out[6]
    let s: float = 2.0 / (x * x + y * y + z * z + w * w)
    let xs: float = x * s
    let ys: float = y * s
    let zs: float = z * s
    let wx: float = w * xs
    let wy: float = w * ys
    let wz: float = w * zs
    let xx: float = x * xs
    let xy: float = x * ys
    let xz: float = x * zs
    let yy: float = y * ys
    let yz: float = y * zs
    let zz: float = z * zs
    let m00: float = 1.0 - (yy + zz)
    let m01: float = xy - wz
    let m02: float = xz + wy
    let m10: float = xy + wz
    let m11: float = 1.0 - (xx + zz)
    let m12: float = yz - wx
    let m20: float = xz - wy
    let m21: float = yz + wx
    let m22: float = 1.0 - (xx + yy)
    let trace: float = m00 + m11 + m22
    if trace > 0.0 {
        var r: float = sqrt(trace + 1.0)
        out[6] = r * 0.5
        r = 0.5 / r
        out[3] = (m21 - m12) * r
        out[4] = (m02 - m20) * r
        out[5] = (m10 - m01) * r
        return
    }
    var i: int = 0
    if m00 < m11 {
        if m11 < m22 {
            i = 2
        } else {
            i = 1
        }
    } elif m00 < m22 {
        i = 2
    }
    if i == 0 {
        var r: float = sqrt(m00 - m11 - m22 + 1.0)
        out[3] = r * 0.5
        r = 0.5 / r
        out[6] = (m21 - m12) * r
        out[4] = (m10 + m01) * r
        out[5] = (m20 + m02) * r
    } elif i == 1 {
        var r: float = sqrt(m11 - m22 - m00 + 1.0)
        out[4] = r * 0.5
        r = 0.5 / r
        out[6] = (m02 - m20) * r
        out[5] = (m21 + m12) * r
        out[3] = (m01 + m10) * r
    } else {
        var r: float = sqrt(m22 - m00 - m11 + 1.0)
        out[5] = r * 0.5
        r = 0.5 / r
        out[6] = (m10 - m01) * r
        out[3] = (m02 + m20) * r
        out[4] = (m12 + m21) * r
    }
}

@compile
fn latest_common_time(
    si: list[int],
    fm: list[int],
    nframes: int,
    target: int,
    source: int,
    path: list[int],
    res: list[int]
) -> int {
    var common: int = 9223372036854775807
    var frame: int = source
    var count: int = 0
    while frame != 0 and frame < nframes {
        let o: int = frame * 6
        let n: int = fm[o + 2]
        if n == 0 {
            break
        }
        let last: int = fm[o] + fm[o + 1] + n - 1
        var stamp: int = si[2 * last]
        if fm[o + 4] == 1 {
            stamp = 0
        }
        let parent: int = si[2 * last + 1]
        if parent == 0 {
            break
        }
        if stamp != 0 and stamp < common {
            common = stamp
        }
        path[2 * count] = stamp
        path[2 * count + 1] = parent
        count += 1
        frame = parent
        if frame == target {
            if common == 9223372036854775807 {
                common = 0
            }
            res[0] = common
            return 0
        }
        if count >= MAX_DEPTH {
            return 3
        }
    }
    frame = target
    common = 9223372036854775807
    var common_parent: int = 0
    var depth: int = 0
    while frame != 0 and frame < nframes {
        let o: int = frame * 6
        let n: int = fm[o + 2]
        if n == 0 {
            break
        }
        let last: int = fm[o] + fm[o + 1] + n - 1
        var stamp: int = si[2 * last]
        if fm[o + 4] == 1 {
            stamp = 0
        }
        let parent: int = si[2 * last + 1]
        if parent == 0 {
            break
        }
        if stamp != 0 and stamp < common {
            common = stamp
        }
        for i in 0..count {
            if path[2 * i + 1] == parent {
                common_parent = parent
                break
            }
        }
        if parent == source {
            common_parent = parent
            count = 0
        }
        if common_parent != 0 {
            break
        }
        frame = parent
        depth += 1
        if depth >= MAX_DEPTH {
            return 3
        }
    }
    if common_parent == 0 {
        return 1
    }
    for i in 0..count {
        if path[2 * i] != 0 and path[2 * i] < common {
            common = path[2 * i]
        }
        if path[2 * i + 1] == common_parent {
            break
        }
    }
    if common == 9223372036854775807 {
        common = 0
    }
    res[0] = common
    return 0
}

@compile
fn frame_latest(si: list[int], fm: list[int], f: int) -> int {
    let n: int = fm[f * 6 + 2]
    if n == 0 {
        return 0
    }
    return si[2 * (fm[f * 6] + fm[f * 6 + 1] + n - 1)]
}

@compile
fn walk(
    si: list[int],
    dt: list[float],
    fm: list[int],
    nframes: int,
    target: int,
    source: int,
    time: int,
    acc: list[float],
    out: list[float],
    res: list[int],
    tmp: list[float]
) -> int {
    for i in 0..14 {
        acc[i] = 0.0
    }
    acc[6] = 1.0
    acc[13] = 1.0
    res[2] = 0
    var frame: int = source
    var top_parent: int = frame
    var depth: int = 0
    var extrapolated: bool = false
    var kind: int = 0
    var ea: int = 0
    var eb: int = 0
    var first_latest: int = 0
    while frame != 0 {
        if frame >= nframes or fm[frame * 6 + 3] == 0 {
            top_parent = frame
            break
        }
        let n: int = sample_at(si, dt, fm, frame, time, res, tmp)
        if n == 0 {
            top_parent = frame
            extrapolated = true
            kind = res[2]
            ea = res[3]
            eb = res[4]
            first_latest = frame_latest(si, fm, frame)
            break
        }
        let parent: int = res[5]
        if frame == target {
            finalize(acc, out, 2)
            return 0
        }
        accumulate(acc, 0, tmp)
        top_parent = frame
        frame = parent
        depth += 1
        if depth > MAX_DEPTH {
            return 3
        }
    }
    frame = target
    depth = 0
    while frame != top_parent {
        if frame >= nframes or fm[frame * 6 + 3] == 0 {
            break
        }
        let n: int = sample_at(si, dt, fm, frame, time, res, tmp)
        if n == 0 {
            let here: int = frame_latest(si, fm, frame)
            if not extrapolated or here > first_latest {
                extrapolated = true
                kind = res[2]
                ea = res[3]
                eb = res[4]
            }
            break
        }
        let parent: int = res[5]
        if frame == source {
            finalize(acc, out, 1)
            return 0
        }
        accumulate(acc, 7, tmp)
        frame = parent
        depth += 1
        if depth > MAX_DEPTH {
            return 3
        }
    }
    if frame != top_parent {
        if extrapolated {
            res[2] = kind
            res[3] = ea
            res[4] = eb
            return 2
        }
        return 1
    }
    finalize(acc, out, 0)
    return 0
}
