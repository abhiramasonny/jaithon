#: `std.thread`'s list operations and `ThreadPool`, which run on worker
#: isolates. Every case runs both below and above `MIN_PARALLEL_ITEMS`, since
#: the two sides take different paths.
from std.thread import parallel_map, parallel_for, parallel_reduce, ThreadPool, MIN_PARALLEL_ITEMS
from std.thread import Mutex, Atomic
from std.isolate import Atomic as SharedAtomic, IsolateError, performance_cores
from std.time import monotonic_ns

from std.test import assert_eq, assert_true, assert_throws

fn _range_list(n: int) -> list[any] {
    var xs: list[any] = []
    for i in 0..n { xs.push(i) }
    return xs
}

fn square(x: int) -> int { return x * x }

fn plus(a: int, b: int) -> int { return a + b }

fn joined(a: str, b: str) -> str { return a + b }

fn spin(n: int) -> int {
    var x = 0
    for i in 0..n { x = (x * 31 + i) % 1000003 }
    return x
}

fn fail_at_70(x: int) -> int {
    if x == 70 { throw ValueError("seventy") }
    return x
}

fn count_into(pair: (SharedAtomic, int)) -> void { pair[0].add(pair[1]) }

fn nested(n: int) -> int { return parallel_reduce(_range_list(n), 0, plus) }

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

fn test_parallel_map_matches_map() -> void {
    for n in [0, 4, MIN_PARALLEL_ITEMS - 1, 5000] {
        let xs = _range_list(n)
        assert_eq(parallel_map(xs, square), xs.map(square))
        assert_eq(parallel_map(xs, square, workers: 3), xs.map(square))
    }
}

fn test_parallel_reduce_and_for() -> void {
    for n in [4, 5000] {
        assert_eq(parallel_reduce(_range_list(n), 0, plus), n * (n - 1) // 2)
        let total = SharedAtomic(0)
        parallel_for([(total, i) for i in 0..n], count_into)
        assert_eq(total.load(), n * (n - 1) // 2)
    }
    let words: list[any] = [f"{i}," for i in 0..200]
    assert_eq(parallel_reduce(words, "", joined), "".join(words))
    assert_eq(nested(100), 4950)
    assert_eq(parallel_map([10, 20, 30, 40] * 20, nested)[3], 780)
}

fn test_callbacks_must_be_top_level() -> void {
    let e = assert_throws(TypeError, || parallel_map([1, 2], |x| x))
    assert_true(e.message.starts_with("parallel_map() needs a top-level function"))
    assert_throws(TypeError, || parallel_reduce(_range_list(500), 0, |a, b| a + b))
    assert_throws(TypeError, || ThreadPool(workers: 1).submit(|| 1))
}

fn test_errors_come_back_as_isolate_error() -> void {
    let e = assert_throws(IsolateError, || parallel_map(_range_list(100), fail_at_70))
    assert_eq(e.message, "ValueError: seventy")
    assert_throws(ValueError, || parallel_map(_range_list(71)[60:71], fail_at_70))
}

fn test_thread_pool_runs_submitted_calls() -> void {
    let pool = ThreadPool(workers: 3)
    assert_eq(pool.size(), 3)
    let futures = [pool.submit(plus, i, 100) for i in 0..20]
    assert_eq([f.get() for f in futures], [i + 100 for i in 0..20])
    let bad = pool.submit(fail_at_70, 70)
    assert_throws(IsolateError, || bad.get())
    pool.join()
    pool.join()
    assert_throws(RuntimeError, || pool.submit(square, 2))
}

fn test_parallel_map_scales() -> void {
    let workers = 8
    let need = if performance_cores() >= workers { 3.0 } else { performance_cores() * 0.4 }
    let items = [100000 for _ in 0..MIN_PARALLEL_ITEMS * 2]
    let _ = parallel_map(items[0:workers], spin, workers: workers)
    var best = 0.0
    for _ in 0..3 {
        let t0 = monotonic_ns()
        let one = items.map(spin)
        let t1 = monotonic_ns()
        let many = parallel_map(items, spin, workers: workers)
        let t2 = monotonic_ns()
        assert_eq(many, one)
        let speedup = (t1 - t0) / (t2 - t1 + 1.0)
        if speedup > best { best = speedup }
        if best > need { break }
    }
    assert_true(
        best > need,
        f"parallel_map ran {best:.2f}x faster on {workers} workers, wanted {need:.1f}x"
    )
}
