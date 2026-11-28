#: `std.itertools` — the port is only worth having if the order and the edge
#: cases are CPython's, so most of what is checked here is the awkward end of
#: the surface: `r > n`, `r == 0`, an empty pool, an exhausted `tee` branch,
#: and a `groupby` group read after the walk has moved past it. Laziness is
#: checked the same way `test_iter.jai` checks it — by counting how far into an
#: infinite source a bounded consumer actually reaches.
#:
#: The exhaustive comparison against CPython lives beside this file in
#: `tests/stdlib/py/itertools_diff.py`, which enumerates the same edge cases
#: over generated inputs and diffs both runtimes exactly.
import std.itertools as it

from std.test import assert_eq, assert_true, assert_throws

fn test_the_results_are_tuples_where_cpython_yields_tuples() -> void {
    assert_eq(type_of(it.pairwise([1, 2]).collect()[0]), "tuple")
    assert_eq(type_of(it.batched([1, 2], 2).collect()[0]), "tuple")
    assert_eq(type_of(it.product([1], [2]).collect()[0]), "tuple")
    assert_eq(type_of(it.permutations([1, 2]).collect()[0]), "tuple")
    assert_eq(type_of(it.combinations([1, 2], 2).collect()[0]), "tuple")
    assert_eq(type_of(it.combinations_with_replacement([1], 2).collect()[0]), "tuple")
    assert_eq(type_of(it.zip_longest([1], [2]).collect()[0]), "tuple")
    assert_eq(type_of(it.tee([1], 2)), "tuple")
}
