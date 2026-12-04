import sibling_helper as helper
from sibling_helper import Token, make
from std.test import assert_eq

fn test_import_reaches_the_sibling() { assert_eq(helper.origin(), "a") }

fn test_from_import_reaches_the_sibling() {
    let token: Token = make("x")
    assert_eq(token.label, "x")
}

fn test_a_guard_on_a_sibling_class_is_checked() {
    let value: any = helper.make("y")
    assert_eq(value is Token, true)
    assert_eq(value is helper.Token, true)
}
