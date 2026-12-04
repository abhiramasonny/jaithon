#: The interpreted glue's C float semantics: NaN-false comparisons, PX4's min/max/constrain, sqrt and division.
from std.test import assert_eq, assert_true, assert_false
import std.math as math
import jaipx4.ieee as ie

fn test_comparisons_are_false_on_nan() -> void {
    let n = math.NAN
    assert_false(ie.lt(n, 1.0))
    assert_false(ie.gt(1.0, n))
    assert_false(ie.le(n, n))
    assert_false(ie.ge(n, 0.0))
    assert_true(ie.lt(1.0, 2.0))
    assert_true(ie.ge(2.0, 2.0))
}

fn test_min_max_constrain_follow_px4() -> void {
    let n = math.NAN
    assert_eq(ie.fmin(n, 1.0), 1.0)
    assert_true(math.is_nan(ie.fmin(1.0, n)))
    assert_eq(ie.fmax(1.0, 3.0), 3.0)
    assert_true(math.is_nan(ie.constrain(n, 0.0, 1.0)))
    assert_eq(ie.constrain(2.0, 0.0, 1.0), 1.0)
    assert_eq(ie.constrain(-2.0, 0.0, 1.0), 0.0)
}

fn test_sqrt_division_and_hypot() -> void {
    assert_true(math.is_nan(ie.sqrt(-1.0)))
    assert_true(math.is_nan(ie.sqrt(math.NAN)))
    assert_eq(ie.sqrt(4.0), 2.0)
    assert_eq(ie.div(1.0, 0.0), math.INF)
    assert_eq(ie.div(-1.0, 0.0), -math.INF)
    assert_true(math.is_nan(ie.div(0.0, 0.0)))
    assert_true(math.is_nan(ie.hypot(math.NAN, 1.0)))
    assert_eq(ie.hypot(3.0, 4.0), 5.0)
    assert_true(ie.finite(1.0))
    assert_false(ie.finite(math.INF))
}
