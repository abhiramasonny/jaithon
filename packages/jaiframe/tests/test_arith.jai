#: Elementwise arithmetic, comparison, logic and the host callbacks.
#:
#: Almost nothing here is checked against a number this module printed. What
#: is checked is the definition: that `a` equals `(a // b) * b + (a % b)` for
#: both signs, that exactly one of `<`, `==`, `>` holds on every row, that
#: `exp` undoes `log`, that a comparison agrees with the host's own `<` over
#: the same strings. Golden numbers only appear where the definition is the
#: number — the tie-breaking of `round`, the truth table of a three-valued
#: `and`.
#:
#: Two shapes matter beyond the maths. The kernel takes four rows a thread when
#: the row count divides by four, which is a different code path from the one
#: every small test exercises, so a 1024-row column and a 1022-row column have
#: to agree. And a scalar operand is a one-slot column read with a stride of
#: zero rather than a full-length copy, so it has to give what a full-length
#: operand gives.
import std.gpu as gpu
from std.math import NAN, is_nan
from std.test import assert_eq, assert_false, assert_near, assert_throws, assert_true
from jaiframe.column import Column, DataFrame, Dtype, Index, Series, Value
from jaiframe.arith import absolute, add, and_, ceiling, clip, combine, divide, equal
from jaiframe.arith import exp, floor, floor_divide, greater, greater_equal, less
from jaiframe.arith import less_equal, log, map, modulo, multiply, negate, not_
from jaiframe.arith import not_equal, or_, power, promote, reciprocal, round, sign
from jaiframe.arith import sqrt, square, subtract, truncate, xor
from jaiframe.arith import apply, applymap, pipe

#: The ramp a range index materialises, as floats, built on the device.
fn ramp(rows: int) -> Column {
    let levels = Index.range(rows).materialize()
    let counted = levels[0]
    let out = counted.cast(Dtype.Float64)
    counted.free()
    return out
}

fn test_frames_align_on_rows_and_columns() -> void {
    if not gpu.is_available() { return }
    let left = DataFrame(
        ["a", "b"],
        [Column.from_floats([1.0, 2.0]), Column.from_floats([3.0, 4.0])],
        index: Index.of([Column.from_strs(["r0", "r1"])])
    )
    defer { left.free() }
    let right = DataFrame(
        ["b", "c"],
        [Column.from_floats([10.0, 20.0]), Column.from_floats([30.0, 40.0])],
        index: Index.of([Column.from_strs(["r1", "r2"])])
    )
    defer { right.free() }
    let total = add(left, right, fill_value: Value.of_float(0.0))
    defer { total.free() }
    assert_eq(total.names, ["a", "b", "c"])
    assert_eq(total.len(), 3)
    #: A row one frame lacks meets the fill; a row neither frame has a value
    #: for stays missing, which is what pandas' fill_value does and does not do.
    assert_eq(total.column("a").null_mask(), [false, false, true])
    assert_near(total.column("a").to_floats()[1], 2.0, tolerance: 1e-6)
    assert_eq(total.column("b").to_floats(), [3.0, 14.0, 20.0])
    assert_eq(total.column("c").null_mask(), [true, false, false])
    assert_near(total.column("c").to_floats()[2], 40.0, tolerance: 1e-6)
}

fn test_arithmetic_refuses_what_it_cannot_mean() -> void {
    if not gpu.is_available() { return }
    let cities = Column.from_strs(["austin"])
    defer { cities.free() }
    let stamps = Column.from_ints([1000], dtype: Dtype.Datetime)
    defer { stamps.free() }
    let numbers = Column.from_floats([1.0])
    defer { numbers.free() }
    let pair = Column.from_floats([1.0, 2.0])
    defer { pair.free() }
    assert_throws(TypeError, || add(cities, 1))
    assert_throws(TypeError, || less(cities, 1))
    assert_throws(TypeError, || subtract(stamps, stamps))
    assert_throws(TypeError, || not_(numbers))
    assert_throws(TypeError, || log(cities))
    assert_throws(ValueError, || add(numbers, pair))
}

fn total_of(cells: list[Value]) -> float {
    var sum = 0.0
    for cell in cells {
        if cell.is_na() { continue }
        sum += cell.to_float()
    }
    return sum
}

fn pick_larger(a: Value, b: Value) -> Value {
    if a.is_na() { return b }
    if b.is_na() { return a }
    return if a.to_float() >= b.to_float() { a } else { b }
}
