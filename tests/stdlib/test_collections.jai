#: `std.collections` and the containers under it. A `Counter` measures and may
#: go negative; a `Bag` counts multiplicities and may not. The tests below turn
#: on exactly that difference, and on the invariants of the heap and the deque.
import std.collections as collections

from std.collections.heap import Heap
from std.collections.ring import Deque
from std.test import assert_eq, assert_true, assert_false, assert_throws

fn test_counter_total_and_most_common() -> void {
    let counts = collections.Counter[str].from_list(["a", "b", "a", "c", "a", "b"])
    assert_eq(counts.total(), 6)
    assert_eq(counts.most_common(2), [("a", 3), ("b", 2)])
    assert_eq(counts.most_common(0), [])
    assert_eq(counts.most_common(99).len(), 3)
}
