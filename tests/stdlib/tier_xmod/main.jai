#: The program `test_tier_cross_module.jai` runs: compiled functions calling functions of other
#: modules (inlined, direct, float32, `@ieee`) and one call the tier refuses.
from std.linalg import f32
from xmod_lib import axpy, scale32, safe_ratio, sum_list
from xmod_plain import plain_add
import xmod_lib as lib

@compile
fn use_small(a: float, n: int) -> float {
    var s = 0.0
    for i in 0..n { s = axpy(a, float(i), s) }
    return s + lib.twice(a)
}

@compile
fn use_large(xs: list[float], n: int) -> float {
    return sum_list(xs, n) + sum_list(xs, n - 1)
}

@compile
fn use_f32(x: f32, n: int) -> f32 {
    var v: f32 = x
    for _i in 0..n { v = scale32(v, 0.9) }
    return v
}

@compile
@ieee
fn use_ieee(a: float, b: float) -> float {
    return safe_ratio(a, b)
}

@compile
fn use_plain(a: float) -> float {
    return plain_add(a, 1.0)
}

fn main() -> int {
    var xs: list[float] = [0.0] * 40
    for i in 0..40 { xs[i] = float(i % 9) - 4.0 }
    let before = __prim__.tier_stats()[0]
    print(use_small(0.5, 10))
    print(use_large(xs, 40))
    print(use_f32(0.3, 5))
    print(use_ieee(0.0, 0.0))
    print(use_ieee(1.0, 0.0))
    print(use_ieee(-1.0, 0.0))
    print(use_plain(2.0))
    print(__prim__.tier_stats()[0] - before)
    return 0
}
