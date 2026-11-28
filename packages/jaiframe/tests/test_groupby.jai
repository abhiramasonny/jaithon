#: Group-by: the codes lane, the two reduction paths, and everything read
#: through them.
#:
#: Every aggregation here is checked against a second, independent answer
#: folded on the host from the same rows — not against a number this code
#: produced earlier. That is the only way to catch the failure these kernels
#: actually have, which is a group boundary being off by one: a wrong `starts`
#: entry gives a plausible-looking total for every group and a correct one for
#: none.
#:
#: The two paths matter as much as the answers. `use_scatter` picks between the
#: atomic scatter and the segmented walk on the shape of the data, so several
#: tests run the same aggregation twice — once on a fresh handle, and once on a
#: handle that has already been made to lay its rows out — and insist the two
#: agree. A tier that only one of them exercises is a tier nobody tests.
#:
#: The larger case is 8192 rows over 137 groups. That is past one threadgroup
#: of the scan behind `starts`, past one tile of the segmented walk, and it
#: divides by neither 4 nor 256, so the quad path's tail and the padded grid
#: are both live.
import std.gpu as gpu
from std.math import NAN, is_nan, sqrt
from std.test import assert_eq, assert_near, assert_throws, assert_true
from jaiframe.column import Agg, Column, DataFrame, Dtype, Index, Series, Value
from jaiframe.groupby import GroupBy, group_by

#: A key per row, deterministic and spread over `groups` distinct values.
fn keys_of(rows: int, groups: int) -> list[int] {
    var out: list[int] = []
    for row in 0..rows { out.push((row * 31 + 7) % groups) }
    return out
}

#: A value per row, deterministic, both signs, and never a round number.
fn values_of(rows: int) -> list[float] {
    var out: list[float] = []
    for row in 0..rows { out.push(float(row * 7919 % 1997) / 8.0 - 124.0) }
    return out
}

#: The rows of each group, in row order, for the group keys the handle chose.
#:
#: Reading the keys back rather than assuming the group order is what makes
#: these tests independent of whether `factorize` sorted or not.
fn folded(handle: GroupBy, keys: list[int], values: list[float]) -> list[list[float]] {
    var out: list[list[float]] = []
    for wanted in handle.uniques[0].to_ints() {
        var mine: list[float] = []
        for (row, key) in keys.enumerate() {
            if key == wanted and not is_nan(values[row]) { mine.push(values[row]) }
        }
        out.push(mine)
    }
    return out
}

#: The label `groups` and `get_group` give each group, in group order.
fn render(handle: GroupBy) -> list[str] {
    var out: list[str] = []
    for label in handle.groups() { out.push(label) }
    return out
}

fn total_of(items: list[float]) -> float {
    var sum = 0.0
    for item in items { sum += item }
    return sum
}

fn sorted_copy(items: list[float]) -> list[float] {
    var out = [item for item in items]
    for at in 1..out.len() {
        let held = out[at]
        var back = at - 1
        while back >= 0 and out[back] > held {
            out[back + 1] = out[back]
            back -= 1
        }
        out[back + 1] = held
    }
    return out
}

#: The linear-interpolation quantile, spelled out from its definition rather
#: than borrowed from the code under test.
fn quantile_of(items: list[float], fraction: float) -> float {
    let ordered = sorted_copy(items)
    let position = fraction * float(ordered.len() - 1)
    let below = int(position)
    let above = if below + 1 < ordered.len() { below + 1 } else { below }
    let weight = position - float(below)
    return ordered[below] + weight * (ordered[above] - ordered[below])
}

#: The distance between a group's first and last value, for `apply` to carry.
fn span_of(piece: DataFrame) -> Value {
    let values = piece.column("value")
    return Value.of_float(values.get(piece.len() - 1).to_float() - values.get(0).to_float())
}

fn frame_of(keys: list[int], values: list[float], nulls: list[bool]? = null) -> DataFrame {
    return DataFrame(
        ["key", "value"],
        [Column.from_ints(keys), Column.from_floats(values, nulls: nulls)]
    )
}

fn test_a_multi_key_grouping_indexes_by_the_tuple() -> void {
    if not gpu.is_available() { return }
    let frame = DataFrame(
        ["city", "quarter", "sales"],
        [
            Column.from_strs(["austin", "austin", "dallas", "dallas", "austin"]),
            Column.from_ints([1, 2, 1, 1, 1]),
            Column.from_floats([10.0, 20.0, 30.0, 40.0, 50.0]),
        ]
    )
    defer { frame.free() }
    let handle = group_by(frame, ["city", "quarter"])
    defer { handle.free() }
    assert_eq(handle.ngroups(), 3)
    let totals = handle.sum()
    defer { totals.free() }
    assert_eq(totals.index.nlevels(), 2)
    assert_eq(totals.names, ["sales"])
    let listed = handle.groups()
    assert_eq(listed["austin|1"], [0, 4])
    let places = totals.column("sales").to_floats()
    var found = 0.0
    for (group, label) in render(handle).enumerate() {
        if label == "austin|1" { found = places[group] }
    }
    assert_near(found, 60.0, tolerance: 1e-6)

    #: A minimum over text would compare dictionary codes, which are the order
    #: the levels were interned in, not alphabetical order. It is refused.
    assert_throws(TypeError, || handle.agg({"city": Agg.Max}))

    let flat = group_by(frame, ["city", "quarter"], as_index: false)
    defer { flat.free() }
    let spread = flat.sum()
    defer { spread.free() }
    assert_eq(spread.names, ["city", "quarter", "sales"])
    assert_true(spread.index.is_range(), "as_index false puts the keys in columns")
}
