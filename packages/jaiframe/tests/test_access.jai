#: Selection: `iloc`, `loc`, masks, `query`, and item assignment.
#:
#: Nearly every test here computes the answer a second way and compares. A
#: slice is checked against a brute-force walk rather than against the closed
#: form the module uses; `isin` and `between` against the host predicate they
#: are named for; `query` against the vectorised mask the module claims is
#: equivalent to it. Two of them cross the 256-row threadgroup boundary the
#: scan and the `isin` tile are blocked into, which is where every bug in one
#: of those lives.
import std.gpu as gpu
from std.math import NAN, is_nan
from std.test import assert_eq, assert_false, assert_near, assert_throws, assert_true
from jaiframe.column import Column, DataFrame, Dtype, Index, Series, Value
from jaiframe.column import NA
from jaiframe.access import Labels, Pick, Row, SelectKind
from jaiframe.access import at, at_series, between, drop_rows, filter_names, filter_rows
from jaiframe.access import filter_rows_series, first, frame_isin, frame_mask, frame_where
from jaiframe.access import head, head_series, iat, iat_series, iloc, iloc_series
from jaiframe.access import insert_rows, isin, last, loc, loc_series, mask, nth
from jaiframe.access import query, query_flags, query_mask, sample, sample_series
from jaiframe.access import set_column_values, set_iloc, set_loc, tail, take
from jaiframe.access import take_series, where

#: A name list an `Index` will take: its names are optional, one per level.
fn level_names(names: list[str]) -> list[str?] {
    var out: list[str?] = []
    for name in names { out.push(name) }
    return out
}

#: A frame whose one column holds each row's own position, built on the device
#: so a tall one costs a dispatch rather than a host list.
fn ramp_frame(length: int) -> DataFrame {
    let levels = Index.range(length).materialize()
    return DataFrame(["row"], [levels[0]])
}

#: The positions a slice names, walked one step at a time.
#:
#: The definition of a slice rather than the arithmetic the module uses, so
#: that a wrong count and a wrong stride cannot agree with each other. Every
#: case fed to it keeps both ends inside the frame, since the walk knows
#: nothing about the negative-index and clamping rules a bound goes through
#: first — those are checked separately.
fn walked_span(start: int, stop: int, step: int) -> list[int] {
    var out: list[int] = []
    var at = start
    while step > 0 and at < stop or step < 0 and at > stop {
        out.push(at)
        at += step
    }
    return out
}

fn labelled_frame() -> DataFrame {
    return DataFrame(
        ["v"],
        [Column.from_ints([10, 20, 30, 40])],
        index: Index.of([Column.from_strs(["a", "b", "a", "c"])], level_names(["k"]))
    )
}

fn test_a_series_selects_the_same_five_shapes() -> void {
    if not gpu.is_available() { return }
    let series = Series(
        Column.from_ints([1, 2, 3, 4]),
        index: Index.of([Column.from_strs(["a", "b", "c", "d"])]),
        name: "v"
    )
    defer { series.free() }
    let sliced = iloc_series(series, Pick.span(1, 4, 2))
    defer { sliced.free() }
    assert_eq(sliced.values.to_ints(), [2, 4])
    let byname = loc_series(series, Labels.of([Value.of_str("d")]))
    defer { byname.free() }
    assert_eq(byname.values.to_ints(), [4])
    assert_eq(iat_series(series, -1).to_int(), 4)
    assert_eq(at_series(series, Value.of_str("c")).to_int(), 3)
    let listed = take_series(series, [3, 3, 0])
    defer { listed.free() }
    assert_eq(listed.values.to_ints(), [4, 4, 1])
    let flags = Column.from_bools([false, true, true, false])
    defer { flags.free() }
    let kept = filter_rows_series(series, flags)
    defer { kept.free() }
    assert_eq(kept.values.to_ints(), [2, 3])
    assert_eq(kept.index.label_at(0)[0].to_str(), "b")
    let short = head_series(series, 2)
    defer { short.free() }
    assert_eq(short.values.to_ints(), [1, 2])
}

fn adult(row: Row) -> bool {
    let age = row.integer("age")
    return age >= 18 and age <= 65
}

fn named_frame() -> DataFrame {
    return DataFrame(
        ["alpha", "beta", "alps"],
        [Column.from_ints([1]), Column.from_ints([2]), Column.from_ints([3])]
    )
}

fn test_filter_names_picks_columns_three_ways() -> void {
    if not gpu.is_available() { return }
    let frame = named_frame()
    defer { frame.free() }
    assert_eq(filter_names(frame, items: ["beta", "gamma"]).names, ["beta"])
    assert_eq(filter_names(frame, like: "alp").names, ["alpha", "alps"])
    assert_eq(filter_names(frame, regex: "a$").names, ["alpha", "beta"])
    assert_throws(ValueError, || filter_names(frame))
    assert_throws(ValueError, || filter_names(frame, like: "a", regex: "a"))
}
