#: Double-precision helpers with C's NaN semantics for JaiPX4's interpreted module glue: comparisons are false on
#: NaN, `fmin`/`fmax`/`constrain` follow PX4's `a < b ? a : b`, `sqrt` of a negative or NaN is NaN.
import std.math as math

#: True when `x` is neither infinite nor NaN (`PX4_ISFINITE`).
@ieee
pub fn finite(x: float) -> bool {
    return x - x == 0.0
}

#: `a < b`, false when either is NaN.
@ieee
pub fn lt(a: float, b: float) -> bool {
    return a < b
}

#: `a > b`, false when either is NaN.
@ieee
pub fn gt(a: float, b: float) -> bool {
    return a > b
}

#: `a <= b`, false when either is NaN.
@ieee
pub fn le(a: float, b: float) -> bool {
    return a <= b
}

#: `a >= b`, false when either is NaN.
@ieee
pub fn ge(a: float, b: float) -> bool {
    return a >= b
}

#: PX4 `math::min`: `a < b ? a : b`.
@ieee
pub fn fmin(a: float, b: float) -> float {
    return if lt(a, b) { a } else { b }
}

#: PX4 `math::max`: `a > b ? a : b`.
@ieee
pub fn fmax(a: float, b: float) -> float {
    return if gt(a, b) { a } else { b }
}

#: PX4 `math::constrain`.
@ieee
pub fn constrain(v: float, lo: float, hi: float) -> float {
    if lt(v, lo) { return lo }
    if gt(v, hi) { return hi }
    return v
}

#: `sqrtf`: NaN for a negative or NaN argument.
@ieee
pub fn sqrt(x: float) -> float {
    if ge(x, 0.0) { return math.sqrt(x) }
    return math.NAN
}

#: `a / b` with C's infinities and NaN on a zero divisor.
@ieee
pub fn div(a: float, b: float) -> float {
    return a / b
}

#: Euclidean norm of `(x, y)`, NaN when either is NaN.
@ieee
pub fn hypot(x: float, y: float) -> float {
    return sqrt(x * x + y * y)
}
