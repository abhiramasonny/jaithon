from std.test import assert_eq

fn test_a_nested_field_sets_the_precision() {
    let x = 3.14159
    let n = 2
    assert_eq(f"{x:.{n}f}", "3.14")
}

fn test_nested_fields_set_width_and_precision() {
    let x = 3.14159
    let n = 2
    assert_eq(f"{x:{n + 6}.{n}f}", "    3.14")
}

fn test_a_nested_field_sets_the_width_of_text() {
    let n = 3
    assert_eq(f"{n:>{n * 2}}|", "     3|")
}

fn test_a_plain_spec_is_unchanged() {
    assert_eq(f"{2.5:.3f} {7:03d}", "2.500 007")
}
