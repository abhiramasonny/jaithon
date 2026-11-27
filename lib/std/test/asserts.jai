from std.core import cmp

# Truncated past this length -- an unclipped list makes a failure message unreadable.
const _QUOTE_LIMIT = 240

# --- Assertions --------------------------------------------------------------

#: Fail unless `value` is true.
#:
#: ```
#: assert_true(1 < 2)
#: ```
pub fn assert_true(value: bool, message: str = "") -> void {
    if value { return }
    throw AssertionError(_explain("expected true, got false", message))
}

#: Fail unless `value` is false.
#:
#: ```
#: assert_false("a" == "b")
#: ```
pub fn assert_false(value: bool, message: str = "") -> void {
    if not value { return }
    throw AssertionError(_explain("expected false, got true", message))
}

#: Fail unless `actual` equals `expected`.
#:
#: Types are named too when the two reprs come out identical, as `1` vs `1.0`
#: does once the type is the only difference left.
#:
#: ```
#: assert_eq(2 + 2, 4)
#: assert_eq("ab".upper(), "AB")
#: ```
pub fn assert_eq(actual: any, expected: any, message: str = "") -> void {
    if actual == expected { return }
    let shown_actual = _quote(actual)
    let shown_expected = _quote(expected)
    var detail = f"expected {shown_expected}, got {shown_actual}"
    if shown_actual == shown_expected {
        detail = detail + f" (types {type_of(expected)} and {type_of(actual)})"
    }
    throw AssertionError(_explain(detail, message))
}

#: Fail when `actual` equals `forbidden`.
#:
#: ```
#: assert_ne(1, 2)
#: ```
pub fn assert_ne(actual: any, forbidden: any, message: str = "") -> void {
    if actual != forbidden { return }
    throw AssertionError(_explain(f"expected any value other than {_quote(forbidden)}", message))
}

#: Fail unless `smaller` sorts strictly before `larger`.
#:
#: ```
#: assert_lt(1, 2)
#: assert_lt("apple", "banana")
#: ```
pub fn assert_lt(smaller: any, larger: any, message: str = "") -> void {
    if cmp(smaller, larger) < 0 { return }
    throw AssertionError(_explain(f"expected {_quote(smaller)} < {_quote(larger)}", message))
}

#: Fail unless `larger` sorts strictly after `smaller`.
#:
#: ```
#: assert_gt(2, 1)
#: ```
pub fn assert_gt(larger: any, smaller: any, message: str = "") -> void {
    if cmp(larger, smaller) > 0 { return }
    throw AssertionError(_explain(f"expected {_quote(larger)} > {_quote(smaller)}", message))
}

#: Fail unless `actual` is within `tolerance` of `expected`.
#:
#: The tolerance is absolute. Computed floats rarely match bit-for-bit, so
#: `assert_eq` fails on them for no real reason — this is the assertion for
#: those cases.
#:
#: ```
#: assert_near(0.1 + 0.2, 0.3)
#: assert_near(22.0 / 7.0, 3.14159, 0.01)
#: ```
pub fn assert_near(
    actual: float,
    expected: float,
    tolerance: float = 1e-9,
    message: str = ""
) -> void {
    if tolerance < 0.0 { throw ValueError(f"tolerance must be non-negative, got {tolerance}") }
    if actual != actual or expected != expected {
        throw AssertionError(
            _explain(f"expected {expected} within {tolerance}, got {actual}", message)
        )
    }
    let difference = actual - expected
    let distance = difference < 0.0 ? -difference : difference
    if distance <= tolerance { return }
    throw AssertionError(
        _explain(
            f"expected {expected} within {tolerance}, got {actual} (off by {distance})",
            message
        )
    )
}

#: Fail unless `body` raises an exception of class `expected`, and return it.
#:
#: A subclass counts: `assert_throws(LookupError, body)` accepts a `KeyError`.
#: The exception is returned so its message can be checked too — asserting
#: only the class lets a test pass when the code raised for the wrong reason.
#:
#: ```
#: let error = assert_throws(IndexError, || [1][5])
#: error.message.len() > 0    # true
#: ```
pub fn assert_throws(expected: any, body: fn() -> any, message: str = "") -> Error {
    try {
        body()
    } catch caught: Error {
        if isinstance(caught, expected) { return caught }
        throw AssertionError(
            _explain(f"expected {expected}, got {type_of(caught)}: {caught.message}", message)
        )
    }
    throw AssertionError(_explain(f"expected {expected} to be raised, but nothing was", message))
}

#: Fail unless `container` holds `value`.
#:
#: Works on whatever `in` works on: a list, a str, a set, or a dict's keys.
#:
#: ```
#: assert_contains([1, 2, 3], 2)
#: assert_contains("hello", "ell")
#: assert_contains({"a": 1}, "a")
#: ```
pub fn assert_contains(container: any, value: any, message: str = "") -> void {
    if value in container { return }
    throw AssertionError(
        _explain(f"expected {_quote(container)} to contain {_quote(value)}", message)
    )
}

#: Fail unless `items` is in order, naming the first pair that is not.
#:
#: Ordered by `std.core.cmp`. Equal neighbours are in order either way.
#:
#: ```
#: assert_sorted([1, 2, 2, 3])
#: assert_sorted([3, 2, 1], descending: true)
#: ```
pub fn assert_sorted(items: list[any], descending: bool = false, message: str = "") -> void {
    for index in 1..items.len() {
        let ordering = cmp(items[index - 1], items[index])
        let out_of_order = descending ? ordering < 0 : ordering > 0
        if out_of_order {
            let direction = descending ? "descending" : "ascending"
            throw AssertionError(
                _explain(
                    f"expected {direction} order, but element {index - 1} is " +
                        f"{_quote(items[index - 1])} and element {index} is {_quote(items[index])}",
                    message
                )
            )
        }
    }
}

#: Fail unless `container` holds exactly `expected` elements.
#:
#: ```
#: assert_len([1, 2, 3], 3)
#: assert_len("hello", 5)
#: ```
pub fn assert_len(container: any, expected: int, message: str = "") -> void {
    let actual = len(container)
    if actual == expected { return }
    throw AssertionError(
        _explain(
            f"expected {expected} elements, got {actual} in {_quote(container)}",
            message
        )
    )
}

#: Fail unconditionally with `message`.
#:
#: For the branch that should not have been reached: the match arm that proves
#: the value was wrong, the line after a call that should have raised.
pub fn fail(message: str) -> void { throw AssertionError(message) }

#: Run `body` once per row of `cases`, reporting which row failed.
#:
#: A plain loop over the same cases would lose the one thing table-driven
#: tests need: knowing which row broke.
#:
#: ```
#: for_each_case(
#:     [(1, 1), (2, 4), (3, 9)],
#:     fn(row) { assert_eq(row[0] * row[0], row[1]) }
#: )
#: ```
pub fn for_each_case(cases: list[any], body: fn(any) -> any) -> void {
    for (index, row) in cases.enumerate() {
        try {
            body(row)
        } catch failure: AssertionError {
            throw AssertionError(f"case {index} {_quote(row)}: {failure.message}")
        }
    }
}

fn _explain(detail: str, note: str) -> str {
    if note.len() == 0 { return detail }
    return note + ": " + detail
}

#: Return `repr(value)`, cut short when it is too long to read in a failure.
fn _quote(value: any) -> str {
    let text = repr(value)
    if text.len() <= _QUOTE_LIMIT { return text }
    return text[0:_QUOTE_LIMIT] + f"... ({text.len()} characters)"
}
