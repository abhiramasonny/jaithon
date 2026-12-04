from std.test import assert_eq

class Pair {
    pub var left: int
    pub var right: int

    pub fn init(self, left: int, right: int) {
        self.left = left
        self.right = right
    }
}

fn describe(value: any) -> str {
    return match value {
        Pair(0, r) => f"zero then {r}",
        Pair(l, r) => f"{l} and {r}",
        _ => "other",
    }
}

fn test_positional_class_patterns_bind_fields_in_declaration_order() {
    assert_eq(describe(Pair(0, 5)), "zero then 5")
    assert_eq(describe(Pair(3, 4)), "3 and 4")
    assert_eq(describe(7), "other")
}
