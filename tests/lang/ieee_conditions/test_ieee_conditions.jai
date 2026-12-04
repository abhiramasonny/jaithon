import ieee_cases as cases
import std.math as m
from std.test import assert_eq

fn test_a_nan_compare_in_an_if_condition_is_false() {
    assert_eq(cases.if_ge(m.NAN), 0.0)
    assert_eq(cases.if_ge(2.0), 1.0)
}

fn test_a_nan_compare_in_an_elif_is_false() {
    assert_eq(cases.if_elif(m.NAN), 0.0)
    assert_eq(cases.if_elif(-3.0), -1.0)
}

fn test_logical_conditions() {
    assert_eq(cases.if_and_not(m.NAN, 1.0), 2.0)
    assert_eq(cases.if_and_not(0.5, 1.0), 1.0)
}

fn test_loop_and_expression_conditions() {
    assert_eq(cases.loop_cond(m.NAN), 6.0)
    assert_eq(cases.loop_cond(1.0), 7.0)
}
