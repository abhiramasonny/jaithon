import shapes as m
import shapes
from shapes import Color
from std.test import assert_eq

fn name_of(color: m.Color) -> str {
    return match color {
        m.Color.Red => "red",
        m.Color.Green | m.Color.Blue => "cool",
        m.Color.Rgb(r, g, b) => f"rgb {r} {g} {b}",
    }
}

fn test_a_qualified_variant_matches() {
    assert_eq(name_of(m.Color.Red), "red")
    assert_eq(name_of(m.Color.Blue), "cool")
    assert_eq(name_of(m.Color.Rgb(1, 2, 3)), "rgb 1 2 3")
}

fn test_the_module_name_itself_qualifies() {
    let color = shapes.red()
    let word = match color {
        shapes.Color.Red => "yes",
        _ => "no",
    }
    assert_eq(word, "yes")
}

fn test_a_qualified_and_a_bare_enum_are_the_same_type() {
    let got = match m.red() {
        Color.Red => "bare",
        _ => "other",
    }
    assert_eq(got, "bare")
    let back = match Color.Green {
        m.Color.Green => "qualified",
        _ => "other",
    }
    assert_eq(back, "qualified")
}

fn depth_of(shade: m.Shade) -> str {
    return match shade {
        m.Shade.Dark(m.Color.Red) => "dark red",
        m.Shade.Dark(m.Color.Rgb(r, _, _)) => f"dark rgb {r}",
        m.Shade.Dark(_) => "dark",
        m.Shade.Light(_c) => "light",
    }
}

fn test_nested_qualified_variants() {
    assert_eq(depth_of(m.shaded(m.Color.Red)), "dark red")
    assert_eq(depth_of(m.shaded(m.Color.Rgb(7, 8, 9))), "dark rgb 7")
    assert_eq(depth_of(m.shaded(m.Color.Blue)), "dark")
    assert_eq(depth_of(m.Shade.Light(m.Color.Red)), "light")
}

fn describe(value: any) -> str {
    return match value {
        m.Point(x, y) => f"point {x} {y}",
        m.Segment{start: m.Point{x: 0}, end} => f"from the y axis to {end.x}",
        m.Segment{start: _, end: _} => "segment",
        _ => "other",
    }
}

fn test_qualified_class_patterns() {
    assert_eq(describe(m.Point(1, 2)), "point 1 2")
    assert_eq(describe(m.Segment(m.Point(0, 5), m.Point(3, 4))), "from the y axis to 3")
    assert_eq(describe(m.Segment(m.Point(1, 5), m.Point(3, 4))), "segment")
    assert_eq(describe("x"), "other")
}

fn limit_kind(n: int) -> str {
    return match n {
        m.LIMIT => "limit",
        0..m.LIMIT => "under",
        m.OFFSET..=m.TOP => "band",
        _ => "over",
    }
}

fn test_qualified_constants() {
    assert_eq(limit_kind(10), "limit")
    assert_eq(limit_kind(3), "under")
    assert_eq(limit_kind(11), "over")
    assert_eq(limit_kind(20), "band")
    assert_eq(limit_kind(30), "band")
    assert_eq(limit_kind(31), "over")
    assert_eq(limit_kind(-4), "over")
}

fn name_kind(text: str) -> str {
    return match text {
        m.NAME | "alias" => "known",
        _ => "unknown",
    }
}

fn test_qualified_constants_in_or_patterns() {
    assert_eq(name_kind("shapes"), "known")
    assert_eq(name_kind("alias"), "known")
    assert_eq(name_kind("zzz"), "unknown")
}

fn classify(i: int) -> m.Color {
    if i % 3 == 0 { return m.Color.Red }
    if i % 3 == 1 { return m.Color.Green }
    return m.Color.Rgb(i, 0, 0)
}

fn test_a_hot_loop_through_qualified_patterns() {
    var total = 0
    for i in 0..3000 {
        total += match classify(i) {
            m.Color.Red => 1,
            m.Color.Green => 2,
            m.Color.Rgb(r, _, _) => r % 2,
            m.Color.Blue => 0,
        }
    }
    assert_eq(total, 1000 + 2000 + 500)
}
