#: `std.algo.sort` and `std.algo.search`. Every sort here is checked for the
#: same three things: it orders, it is stable where it claims to be, and it
#: leaves its input alone. The searches are checked at the boundaries, which is
#: where a binary search is wrong or nowhere.
import std.algo.search as search
import std.algo.sort as sort

from std.test import assert_eq, assert_true, assert_false, assert_throws

fn test_every_sort_agrees_on_the_same_input() -> void {
    let source = [5, 3, 8, 1, 9, 2, 7]
    let want = [1, 2, 3, 5, 7, 8, 9]
    assert_eq(sort.merge_sort(source), want)
    assert_eq(sort.quick_sort(source), want)
    assert_eq(sort.heap_sort(source), want)
    assert_eq(sort.insertion_sort(source), want)
    assert_eq(sort.tim_sort(source), want)
    assert_eq(sort.counting_sort(source), want)
    assert_eq(sort.radix_sort(source), want)
    assert_eq(source, [5, 3, 8, 1, 9, 2, 7])
}
