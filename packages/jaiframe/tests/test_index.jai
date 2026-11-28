#: Index lookup, set algebra, alignment and levels.
#:
#: Almost everything here is checked against a second computation rather than
#: against a number this module printed once. A lookup is checked against a
#: host dictionary of first occurrences; a searchsorted against a count of the
#: labels below the value; a set operation against the same operation on host
#: lists; a reindex method against the neighbour a host scan picks. Where the
#: answer is a lane of positions, the check is to take the index by it and ask
#: `equals` whether the labels came back — which reaches the answer through
#: `Column.equal_rows` instead of through the table that produced it.
#:
#: Three lookup plans have to be reached separately, because they share no
#: code: a range index is arithmetic, a monotonic one bisects, and everything
#: else goes through the hash table. Each test below says which one it is on.
import std.gpu as gpu
from std.gpu import Buffer
from std.math import NAN
from std.test import assert_eq, assert_false, assert_near, assert_throws, assert_true
from jaiframe.column import Column, DataFrame, Dtype, Index, Series, Value
from jaiframe.column import NA
from jaiframe.index import IndexLookup, NOT_FOUND, PLAN_HASHED, PLAN_RANGE, PLAN_SORTED
from jaiframe.index import align, align_frame_series, align_series, append, difference
from jaiframe.index import droplevel, equals, from_arrays, from_product, from_tuples
from jaiframe.index import get_indexer, get_indexer_for_index, get_level_values
from jaiframe.index import get_loc, get_loc_tuple
from jaiframe.index import identical, intersection, is_monotonic_decreasing
from jaiframe.index import is_monotonic_increasing, is_unique, joint_index, reindex
from jaiframe.index import reindex_series, rename_axis, reorder_levels, reset_index
from jaiframe.index import searchsorted, set_index, set_names, swaplevel
from jaiframe.index import symmetric_difference, union, unique, xs

#: Where each target first appears among the labels, worked out with a plain
#: dictionary. This is the definition `get_indexer` implements.
fn host_indexer(labels: list[int], targets: list[int]) -> list[int] {
    var first: dict[int, int] = {}
    for (at, label) in labels.enumerate() {
        if first.get(label, -1) < 0 { first[label] = at }
    }
    return targets.map(|target| first.get(target, -1))
}

fn host_text_indexer(labels: list[str], targets: list[str]) -> list[int] {
    var first: dict[str, int] = {}
    for (at, label) in labels.enumerate() {
        if first.get(label, -1) < 0 { first[label] = at }
    }
    return targets.map(|target| first.get(target, -1))
}

fn positions_of(lane: Buffer, count: int) -> list[int] {
    return lane.download(0, count).map(|slot| int(slot))
}

fn int_index(labels: list[int], name: str? = null) -> Index {
    let names: list[str?] = [name]
    return Index.of([Column.from_ints(labels)], names)
}

fn text_index(labels: list[str], name: str? = null) -> Index {
    let names: list[str?] = [name]
    var cells: list[str?] = []
    for label in labels { cells.push(label) }
    return Index.of([Column.from_strs(cells)], names)
}

fn labels_of(index: Index) -> list[int] {
    let levels = index.materialize()
    let values = levels[0].to_ints()
    for level in levels { level.free() }
    return values
}

fn text_labels_of(index: Index) -> list[str?] {
    let levels = index.materialize()
    let values = levels[0].to_strs()
    for level in levels { level.free() }
    return values
}

fn test_set_operations_are_set_algebra() -> void {
    if not gpu.is_available() { return }
    let left_labels = [3, 1, 4, 1, 5]
    let right_labels = [5, 9, 1]
    let left = int_index(left_labels)
    defer { left.free() }
    let right = int_index(right_labels)
    defer { right.free() }

    var seen: dict[int, bool] = {}
    var expected_union: list[int] = []
    for label in left_labels + right_labels {
        if seen.get(label, false) { continue }
        seen[label] = true
        expected_union.push(label)
    }
    let joined = union(left, right)
    defer { joined.free() }
    assert_eq(labels_of(joined), expected_union)

    var in_right: dict[int, bool] = {}
    for label in right_labels { in_right[label] = true }
    var shared: list[int] = []
    var only_left: list[int] = []
    var picked: dict[int, bool] = {}
    for label in left_labels {
        if picked.get(label, false) { continue }
        picked[label] = true
        if in_right.get(label, false) { shared.push(label) } else { only_left.push(label) }
    }
    let both = intersection(left, right)
    defer { both.free() }
    assert_eq(labels_of(both), shared)
    let apart = difference(left, right)
    defer { apart.free() }
    assert_eq(labels_of(apart), only_left)
    let either = symmetric_difference(left, right)
    defer { either.free() }
    assert_eq(labels_of(either), only_left + [9])
}
