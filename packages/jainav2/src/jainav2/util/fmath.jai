#: Fused multiply-add for matching arm64 builds of Nav2, where GCC contracts `a * b + c` into one fmadd.
#: Error-free transforms (Veltkamp split, TwoSum) give a*b + c with a single rounding in all but rare ties.
from std.math import sqrt

@compile
pub fn fma(a: float, b: float, c: float) -> float {
    let p: float = a * b
    let split: float = 134217729.0
    let ta: float = split * a
    let ah: float = ta - (ta - a)
    let al: float = a - ah
    let tb: float = split * b
    let bh: float = tb - (tb - b)
    let bl: float = b - bh
    let e: float = ah * bh - p + ah * bl + al * bh + al * bl
    let s: float = p + c
    let bb: float = s - p
    let t: float = p - (s - bb) + (c - bb)
    return s + (t + e)
}

#: Exact product error: a * b - fl(a * b), by Veltkamp splitting.
@compile
pub fn two_prod_err(a: float, b: float, p: float) -> float {
    let split: float = 134217729.0
    let ta: float = split * a
    let ah: float = ta - (ta - a)
    let al: float = a - ah
    let tb: float = split * b
    let bh: float = tb - (tb - b)
    let bl: float = b - bh
    return ah * bh - p + ah * bl + al * bh + al * bl
}

#: sqrt(x * x + y * y) rounded once, like a correctly rounded libm hypot (typed-tier friendly).
@compile
pub fn hypot(x0: float, y0: float) -> float {
    var x: float = x0
    if x < 0.0 { x = -x }
    var y: float = y0
    if y < 0.0 { y = -y }
    if y > x {
        let t: float = x
        x = y
        y = t
    }
    if x == 0.0 { return y }
    if y == 0.0 { return x }
    var scale: float = 1.0
    if x > 1.0e150 {
        scale = 1.0e150
        x = x / 1.0e150
        y = y / 1.0e150
    } elif x < 1.0e-150 {
        scale = 1.0e-150
        x = x / 1.0e-150
        y = y / 1.0e-150
    }
    let p: float = x * x
    let ep: float = two_prod_err(x, x, p)
    let q: float = y * y
    let eq: float = two_prod_err(y, y, q)
    let s: float = p + q
    let bb: float = s - p
    let es: float = p - (s - bb) + (q - bb)
    let lo: float = es + ep + eq
    let r: float = sqrt(s)
    let rr: float = r * r
    let err: float = two_prod_err(r, r, rr)
    let corr: float = (s - rr - err + lo) / (2.0 * r)
    return (r + corr) * scale
}

#: glibc 2.39's double hypot on arm64 (fma kernel): sqrt of a fused sum, so results can differ from a correctly
#: rounded hypot in the last bit. Finite arguments of ordinary magnitude only.
@compile
pub fn libm_hypot(x0: float, y0: float) -> float {
    var ax: float = x0
    if ax < 0.0 { ax = -ax }
    var ay: float = y0
    if ay < 0.0 { ay = -ay }
    if ay > ax {
        let t: float = ax
        ax = ay
        ay = t
    }
    let t1: float = ay + ay
    let t2: float = ax - ay
    if t1 >= ax { return sqrt(fma(t1, ax, t2 * t2)) }
    return sqrt(fma(ax, ax, ay * ay))
}
