#: Tests for jainum's sort, search and set operations.
#:
#: Nothing here compares against numbers this module printed once and kept.
#: Every check is either the definition of the operation -- a sort is a
#: non-decreasing permutation, `searchsorted` left is the count of elements
#: strictly below the key, `unique`'s inverse reconstructs the input -- or a
#: second implementation that shares no code with the one under test: the VM's
#: own `list.sort`, and host loops over downloaded values.
#:
#: Sizes are chosen around `HOST_SORT_LIMIT`, because the module has two
#: implementations behind one entry point and a test that only ever sees one of
#: them proves half as much as it looks like it does. `crosses_the_limit` names
#: a size on the far side; the small cases stay on the host path.
#:
#: Data comes from a linear congruential generator seeded per test rather than
#: from hand-picked lists, so a bug that survives one arrangement of ties has
#: several thousand more to survive.
import std.gpu as gpu
import std.math
from std.test import assert_eq, assert_false, assert_throws, assert_true
from jainum.array import COMPLEX64, INT32, NDArray
from jainum.sorting import HOST_SORT_LIMIT, argpartition, argsort, in1d
from jainum.sorting import intersect1d, isin, lexsort, partition, searchsorted
from jainum.sorting import setdiff1d, setxor1d, sort, union1d, unique

fn have_gpu() -> bool { return gpu.is_available() }

#: A size the device network has to handle, whatever the threshold is set to.
fn crosses_the_limit() -> int { return HOST_SORT_LIMIT * 2 + 137 }

#: `n` pseudorandom whole numbers below `span`.
#:
#: An LCG rather than a literal list: the point of a span far smaller than `n`
#: is that every value repeats, which is where a stable sort and a `unique`
#: have something to get wrong.
fn noise(n: int, span: int, seed: int) -> list[float] {
    var state = seed
    var out: list[float] = []
    for _ in 0..n {
        state = (state * 1103515245 + 12345) % 2147483648
        out.push(float(state % span))
    }
    return out
}

fn uploaded(shape: list[int], values: list[float]) -> NDArray {
    let a = NDArray(shape)
    a.upload(values)
    return a
}

#: Whether the list never steps backwards. Together with a matching multiset
#: this is the whole definition of a sorted result.
fn ascends(values: list[float]) -> bool {
    for at in 1..values.len() {
        if values[at] < values[at - 1] { return false }
    }
    return true
}

fn descends(values: list[float]) -> bool {
    for at in 1..values.len() {
        if values[at] > values[at - 1] { return false }
    }
    return true
}

#: Whether two lists hold the same values in some order.
#:
#: `list.sort` is the VM's merge sort in C, which the device network shares no
#: line of code with, so agreeing with it is evidence and not a tautology.
fn same_values(left: list[float], right: list[float]) -> bool {
    return left.copy().sort() == right.copy().sort()
}

#: Whether `order` names each of `n` slots exactly once.
fn is_a_permutation(order: list[float], n: int) -> bool {
    return order.copy().sort() == [float(slot) for slot in 0..n]
}

fn gathered(data: list[float], order: list[float]) -> list[float] {
    return [data[int(slot)] for slot in order]
}

#: How many elements sit strictly below `key`, which is what a left insertion
#: point counts.
fn count_below(values: list[float], key: float) -> int {
    var total = 0
    for value in values {
        if value < key { total += 1 }
    }
    return total
}

#: How many sit at or below it, which is the right insertion point.
fn count_at_most(values: list[float], key: float) -> int {
    var total = 0
    for value in values {
        if value <= key { total += 1 }
    }
    return total
}

#: Whether `order` runs the right way and never swaps two equal elements.
#:
#: Descending stability is the case worth stating: the values reverse, the
#: indices behind equal values do not.
fn stable_in(data: list[float], order: list[float], descending: bool) -> bool {
    for at in 1..order.len() {
        let before = data[int(order[at - 1])]
        let now = data[int(order[at])]
        if before == now {
            if order[at - 1] > order[at] { return false }
            continue
        }
        if descending and before < now { return false }
        if not descending and before > now { return false }
    }
    return true
}

#: Whether every 1-d lane along `axis` of `got` is the sorted lane of `data`.
#:
#: The walk here is written from the shape and a flat index rather than from
#: anything the module computed, so a stride bug in `_axis_last` has nowhere to
#: hide.
fn lanes_agree(data: list[float], got: list[float], shape: list[int], axis: int) -> bool {
    let at = if axis < 0 { axis + shape.len() } else { axis }
    var step = 1
    for other in at + 1..shape.len() { step *= shape[other] }
    let extent = shape[at]
    let outer = data.len() // (extent * step)
    for high in 0..outer {
        for low in 0..step {
            let base = high * extent * step + low
            var lane: list[float] = []
            var mine: list[float] = []
            for slot in 0..extent {
                lane.push(data[base + slot * step])
                mine.push(got[base + slot * step])
            }
            if mine != lane.sort() { return false }
        }
    }
    return true
}

fn test_unique_reports_index_inverse_and_counts() -> void {
    if not have_gpu() { return }
    let n = crosses_the_limit()
    let data = noise(n, 29, 1234)
    let a = uploaded([n // 7, 7], data.slice(0, n // 7 * 7))
    defer { a.free() }
    let flat = a.to_list()

    let found = unique(a, true, true, true)
    defer { found.free() }
    let values = found.values.to_list()
    let indices = found.indices.to_list()
    let inverse = found.inverse.to_list()
    let counts = found.counts.to_list()

    assert_eq(found.inverse.shape, a.shape, "the inverse is shaped like the input")
    assert_eq(gathered(values, inverse), flat, "values[inverse] rebuilds the input")
    assert_eq(gathered(flat, indices), values, "each index names its own value")
    for at in 0..values.len() {
        assert_eq(int(indices[at]), flat.index(values[at]), "and names the first one")
        assert_eq(int(counts[at]), flat.count(values[at]), f"{values[at]} is counted")
    }
    assert_eq(counts.sum(), float(flat.len()), "the counts account for every element")
}
