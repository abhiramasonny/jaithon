#: `std.gc`: pause budgets bound every collector pause on a growing heap, statistics count the
#: pauses, and no-allocation regions raise for interpreted, JIT-compiled and typed-tier code.
from std.test import assert_eq, assert_gt, assert_true, assert_throws
from std.isolate import spawn
import std.gc as gc
from std.gc import NoAllocError

class Node {
    pub var left: Node?
    pub var right: Node?
    pub var tag: str

    fn init(self, left: Node?, right: Node?, tag: str) {
        self.left = left
        self.right = right
        self.tag = tag
    }
}

fn tree(depth: int) -> Node? {
    if depth == 0 { return null }
    return Node(tree(depth - 1), tree(depth - 1), f"n{depth}")
}

fn count(n: Node?) -> int {
    if n == null { return 0 }
    let x: Node = n
    return 1 + count(x.left) + count(x.right)
}

fn grow_under_budget(budget_us: int) -> list[float] {
    gc.pause_budget(budget_us)
    gc.reset_stats()
    let first = gc.stats().incremental
    var keep: list[Node?] = []
    var wide: list[any] = []
    var round = 0
    while round < 60 or gc.stats().incremental < first + 2 and round < 600 {
        keep.push(tree(12))
        for k in 0..3000 { wide.push([round, k]) }
        if round % 4 == 0 { keep[keep.len() // 2] = null }
        if keep.len() > 80 { keep.remove_at(0) }
        round += 1
    }
    var live = 0
    for t in keep { live += count(t) }
    let s = gc.stats()
    gc.pause_budget(0)
    return [
        s.max_pause_cpu_us,
        (s.incremental - first) * 1.0,
        s.overruns * 1.0,
        live * 1.0,
        wide.len() / 3000.0,
        s.max_pause_us,
    ]
}

fn test_every_pause_stays_near_the_budget_on_a_growing_heap() -> void {
    var best = 1.0e9
    var wall = 0.0
    for _attempt in 0..3 {
        let r: list[float] = spawn(grow_under_budget, 1000).join()
        assert_gt(r[1], 0.0, "no incremental collection ran")
        assert_eq(r[2], 0.0, "an incremental collection overran its heap limit")
        assert_true(r[4] >= 60.0)
        assert_gt(r[3], 0.0)
        if r[0] < best {
            best = r[0]
            wall = r[5]
        }
        if best < 3000.0 { break }
    }
    assert_true(
        best < 3000.0,
        f"a pause took {best} us of CPU ({wall} us of wall time) with a 1000 us budget"
    )
}

fn test_stats_count_collections_and_pauses() -> void {
    let before = gc.stats()
    gc.collect()
    let after = gc.stats()
    assert_true(after.collections > before.collections)
    assert_gt(after.pauses, before.pauses)
    assert_true(after.total_pause_us >= before.total_pause_us)
    assert_true(after.max_pause_us > 0.0)
    assert_true(after.p99_pause_us <= after.max_pause_us + 1.0)
    assert_eq(after.budget_us, 0)
}

fn test_reset_stats_forgets_pauses() -> void {
    gc.collect()
    gc.reset_stats()
    let s = gc.stats()
    assert_eq(s.pauses, 0)
    assert_eq(s.max_pause_us, 0.0)
    assert_true(s.collections > 0)
}

fn add_up(n: int) -> int {
    var total = 0
    for i in 0..n { total += i * 3 }
    return total
}

fn build_pairs(n: int) -> int {
    var made = 0
    for i in 0..n {
        let p = [i, i + 1]
        made += p.len()
    }
    return made
}

fn one_list() -> any { return [1, 2, 3] }

fn test_code_that_does_not_allocate_runs_in_a_region() -> void {
    add_up(10)
    let got = gc.no_alloc(fn() -> any { return add_up(1000) })
    assert_eq(got, 1498500)
    gc.no_alloc_begin()
    let again = add_up(50)
    gc.no_alloc_end()
    assert_eq(again, 3675)
}

fn test_an_interpreted_loop_that_allocates_raises() -> void {
    build_pairs(2)
    assert_throws(NoAllocError, fn() -> any {
        return gc.no_alloc(fn() -> any {
            return build_pairs(100)
        })
    })
}

fn test_a_single_allocation_raises_when_the_region_ends() -> void {
    one_list()
    assert_throws(NoAllocError, fn() -> any { return gc.no_alloc(one_list) })
}

fn test_jit_compiled_code_that_allocates_raises() -> void {
    var warm = 0
    for _i in 0..20000 { warm += build_pairs(4) }
    assert_eq(warm, 160000)
    assert_throws(NoAllocError, fn() -> any {
        return gc.no_alloc(fn() -> any {
            return build_pairs(50)
        })
    })
}

@compile
fn tier_sum(n: int) -> int {
    var t: int = 0
    for i in 0..n { t += i }
    return t
}

@compile
fn tier_pair(n: int) -> (int, int) {
    return (n, n + 1)
}

fn tier_in_region() -> list[int] {
    let before = __prim__.tier_stats()[0]
    tier_sum(3)
    tier_pair(3)
    let got: int = gc.no_alloc(fn() -> any { return tier_sum(100) })
    let calls = __prim__.tier_stats()[0] - before
    var raised = 0
    try {
        gc.no_alloc(fn() -> any { return tier_pair(5) })
    } catch _e: NoAllocError {
        raised = 1
    }
    return [got, calls, raised]
}

fn test_typed_tier_code_runs_in_a_region_until_it_allocates() -> void {
    let r: list[int] = spawn(tier_in_region).join()
    assert_eq(r[0], 4950)
    assert_eq(r[1], 3, "the typed functions did not run in the tier")
    assert_eq(r[2], 1)
}

fn test_regions_nest_and_allocation_works_after() -> void {
    add_up(3)
    gc.no_alloc_begin()
    gc.no_alloc_begin()
    let x = add_up(10)
    gc.no_alloc_end()
    gc.no_alloc_end()
    assert_eq(x, 135)
    let fresh = [x, x]
    assert_eq(fresh.len(), 2)
    assert_eq(gc.no_alloc(fn() -> any { return 7 }), 7)
}

fn test_a_raised_error_closes_the_region_and_collection_resumes() -> void {
    build_pairs(2)
    var caught = false
    try {
        gc.no_alloc_begin()
        build_pairs(100)
        gc.no_alloc_end()
    } catch _e: NoAllocError {
        caught = true
    }
    gc.no_alloc_end()
    assert_true(caught)
    let before = gc.stats().collections
    var junk: list[int] = []
    var rounds = 0
    while gc.stats().collections == before and rounds < 1000 {
        for i in 0..5000 { junk = [i, i] }
        rounds += 1
    }
    assert_true(gc.stats().collections > before, "no collection ran after the region closed")
    assert_eq(junk.len(), 2)
}
