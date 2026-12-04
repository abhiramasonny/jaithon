#: Helpers `test_tier_cross_module.jai` calls from compiled code in another module: small ones
#: the tier inlines, a large one it calls as a compiled copy, float32 and `@ieee` ones.
from std.linalg import f32

pub fn axpy(a: float, x: float, y: float) -> float { return a * x + y }

pub fn scale32(x: f32, k: f32) -> f32 { return x * k + 0.1 }

@ieee
pub fn safe_ratio(a: float, b: float) -> float {
    if a < b { return a / b }
    return b / a
}

pub fn sum_list(xs: list[float], n: int) -> float {
    var s = 0.0
    var t = 0.0
    var u = 0.0
    for i in 0..n {
        let v = xs[i]
        if v > 2.0 {
            s += v * 0.5 + t
            t = t * 0.25 + v
        } elif v < -2.0 {
            s -= v * 0.75 - u
            u = u * 0.5 + v * v
        } else {
            s += v
            t += v * 0.125
            u -= v * 0.0625
        }
        if s > 1.0e6 { s = s * 0.5 }
        if t > 1.0e6 { t = t * 0.5 }
        if u > 1.0e6 { u = u * 0.5 }
    }
    let w = s + t * 0.5 + u * 0.25
    let z = w * w + s * t - u * 0.5
    return z / (1.0 + w * w) + s - t + u
}

@compile
pub fn twice(x: float) -> float {
    return x + x
}
