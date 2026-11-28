#: Hashing, factorization and ordering — checked against the definitions of the
#: operations rather than against numbers this module produced.
#:
#: Almost nothing here compares against a written-down answer. A sort is
#: checked by walking the permutation and confirming it never goes downhill,
#: and by confirming it is a permutation at all; stability is checked by
#: confirming tied rows keep their row numbers in order; a factorization is
#: checked by confirming rows share a code exactly when they carry the same
#: value; a rank is checked against the definition of the tie rule, computed on
#: the host from the values. That is the only way a test of a device sort says
#: anything a second run of the same kernel would not.
#:
#: The sizes matter. `RADIX_GROUP` is 256, so a column of a few rows exercises
#: one block and cannot catch a bug in the offsets pass that stitches blocks
#: together; the 70000-row cases here are 274 blocks. The hash table is sized
#: at 1.5x the rows, so the collision-heavy case deliberately uses far more
#: rows than distinct values.
import std.gpu as gpu
from std.gpu import Buffer
from std.math import NAN, is_nan
from std.test import assert_eq, assert_false, assert_near, assert_throws, assert_true
from jaiframe.column import Column, DataFrame, Dtype, Index, Series
from jaiframe.keys import NO_GROUP
from jaiframe.keys import argsort, drop_duplicates, duplicated, encode_keys, factorize
from jaiframe.keys import hash_keys, mode, nlargest, nsmallest, nunique, rank
from jaiframe.keys import sort_index, sort_values, unique, value_counts

#: A deterministic spread of small integers, so a case can be big enough to
#: cross a threadgroup without a literal of seventy thousand numbers.
fn scattered(count: int, span: int, seed: int) -> list[int] {
    var state = seed
    var out: list[int] = []
    for _at in 0..count {
        state = state * 1103515245 + 12345 & 0x7FFFFFFF
        out.push(state - state // span * span)
    }
    return out
}

#: Whether `order` visits every row exactly once.
fn is_permutation(order: list[float], count: int) -> bool {
    var seen = [false for _at in 0..count]
    for slot in order {
        let at = int(slot)
        if at < 0 or at >= count { return false }
        if seen[at] { return false }
        seen[at] = true
    }
    return order.len() == count
}

fn test_nlargest_decides_its_ties_by_keep() -> void {
    if not gpu.is_available() { return }
    let series = Series(Column.from_floats([5.0, 5.0, 5.0, 1.0]))
    defer { series.free() }
    let first = nlargest(series, 2)
    defer { first.free() }
    assert_eq(first.index.label_at(0)[0].to_int(), 0)
    assert_eq(first.index.label_at(1)[0].to_int(), 1)
    let last = nlargest(series, 2, keep: "last")
    defer { last.free() }
    assert_eq(last.index.label_at(0)[0].to_int(), 2)
    assert_eq(last.index.label_at(1)[0].to_int(), 1)
    let all_of_them = nlargest(series, 2, keep: "all")
    defer { all_of_them.free() }
    assert_eq(all_of_them.values.len(), 3)
    assert_throws(ValueError, || nlargest(series, 1, keep: "some"))
}

#: The host's answer for a float key: missing rows at the `first_missing` end,
#: present rows by value (down when `descending`), ties in row order.
fn reference_order(values: list[float], descending: bool, first_missing: bool) -> list[int] {
    let count = float(values.len())
    let missing_end = if first_missing { -1.0e12 } else { 1.0e12 }
    let sign = if descending { -1.0 } else { 1.0 }
    var rows: list[int] = []
    var ranks: list[float] = []
    for (row, value) in values.enumerate() {
        rows.push(row)
        if is_nan(value) {
            ranks.push(missing_end + float(row))
            continue
        }
        let clamped = max(-1000.0, min(1000.0, value * sign))
        ranks.push(clamped * 4.0 * count + float(row))
    }
    return rows.sort(key: |row| ranks[row])
}
