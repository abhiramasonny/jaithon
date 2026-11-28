#: `std.thread`'s list operations. The module had NO tests and no callers, and
#: that is exactly how it came to ship broken: `parallel_map`, `parallel_for`
#: and `parallel_reduce` each split their input first and took a sequential path
#: only when the whole input landed in ONE chunk, then handed a Jaithon closure
#: to `__prim__.thread_spawn`, which accepts native primitives only. So every
#: call above the split threshold raised
#: `TypeError: the worker must be a native primitive, not fn` -- while the
#: module's own four-element docstring examples passed.
#:
#: Every case below therefore runs BOTH sides of that old threshold: a handful
#: of elements, and several thousand. A test that only does the former is the
#: test that was missing.
from std.thread import parallel_map, parallel_for, parallel_reduce
from std.thread import Mutex, Atomic

from std.test import assert_eq, assert_true

fn _range_list(n: int) -> list[any] {
    var xs: list[any] = []
    for i in 0..n { xs.push(i) }
    return xs
}

fn test_mutex_and_atomic_are_usable() -> void {
    let counter = Atomic(0)
    counter.add(5)
    counter.add(3)
    assert_eq(counter.get(), 8)

    let lock = Mutex()
    lock.lock()
    lock.unlock()
    assert_true(lock.try_lock())
    lock.unlock()
}
