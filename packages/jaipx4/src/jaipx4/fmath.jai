#: Float32 helpers the inner and outer loops share, with PX4's comparison semantics (`math::min` is
#: `a < b ? a : b`); compiled callers inline them across modules.
from std.linalg import f32

const BIG: f32 = 3.0e38

#: True when `x` is neither infinite nor NaN.
@ieee
pub fn finite(x: f32) -> bool {
    return x - x == 0.0
}

#: `a < b`, false when either is NaN.
@ieee
pub fn lt(a: f32, b: f32) -> bool {
    return a < b
}

#: `a > b`, false when either is NaN.
@ieee
pub fn gt(a: f32, b: f32) -> bool {
    return a > b
}

#: PX4 `math::min`: `a < b ? a : b`.
@ieee
pub fn fmin(a: f32, b: f32) -> f32 {
    return if lt(a, b) { a } else { b }
}

#: PX4 `math::max`: `a > b ? a : b`.
@ieee
pub fn fmax(a: f32, b: f32) -> f32 {
    return if gt(a, b) { a } else { b }
}

#: PX4 `math::constrain`.
@ieee
pub fn constrain(v: f32, lo: f32, hi: f32) -> f32 {
    if lt(v, lo) { return lo }
    if gt(v, hi) { return hi }
    return v
}

#: A float32 quiet NaN.
@ieee
pub fn nan() -> f32 {
    let inf: f32 = BIG * 10.0
    return inf - inf
}
