import std.math as m
from std.test import assert_eq, assert_false, assert_true

fn test_unary_functions_return_nan_for_nan() {
    assert_true(m.is_nan(m.fabs(m.NAN)))
    assert_true(m.is_nan(m.asin(m.NAN)))
    assert_true(m.is_nan(m.acos(m.NAN)))
    assert_true(m.is_nan(m.ln(m.NAN)))
    assert_true(m.is_nan(m.log(m.NAN)))
    assert_true(m.is_nan(m.log1p(m.NAN)))
    assert_true(m.is_nan(m.expm1(m.NAN)))
}

fn test_binary_functions_return_nan_for_nan() {
    assert_true(m.is_nan(m.hypot(m.NAN, 1.0)))
    assert_true(m.is_nan(m.hypot(1.0, m.NAN)))
    assert_true(m.is_nan(m.log_base(m.NAN, 3.0)))
    assert_true(m.is_nan(m.log_base(3.0, m.NAN)))
    assert_true(m.is_nan(m.clamp(m.NAN, 0.0, 1.0)))
    assert_true(m.is_nan(m.clamp(0.5, m.NAN, 1.0)))
    assert_eq(m.copysign(2.0, m.NAN), 2.0)
    assert_true(m.is_nan(m.copysign(m.NAN, -1.0)))
}

fn test_approx_eq_never_matches_nan() {
    assert_false(m.approx_eq(m.NAN, m.NAN))
    assert_false(m.approx_eq(1.0, m.NAN))
}

fn test_domain_errors_still_raise() {
    var raised = 0
    try {
        m.sqrt(-1.0)
    } catch _e: ValueError {
        raised += 1
    }
    try {
        m.asin(2.0)
    } catch _e: ValueError {
        raised += 1
    }
    try {
        m.ln(-1.0)
    } catch _e: ValueError {
        raised += 1
    }
    assert_eq(raised, 3)
}
