#: `std.isolate`: functions running in parallel isolates, the values that move
#: between them, channels, and the shared Atomic, Mutex and Condition.
#:
#: Every worker below is a top-level function, because a spawned isolate loads
#: this file again and looks the worker up by name.
from std.isolate import spawn, spawn_with, select, is_main, current_id
from std.isolate import Isolate, Channel, Atomic, Mutex, Condition
from std.isolate import Policy, Priority, IsolateError, ChannelClosed
from std.test import assert_eq, assert_true, assert_false

class Pose {
    pub var x: float
    pub var y: float
    pub var tag: str

    fn init(self, x: float, y: float, tag: str) {
        self.x = x
        self.y = y
        self.tag = tag
    }
}

enum Shape { Dot, Circle(r: float) }

fn add(a: int, b: int) -> int { return a + b }

fn mutate(xs: list[any], d: dict[str, int]) -> list[any] {
    xs.push(99)
    d["seen"] = 1
    return xs
}

fn scale(p: Pose, k: float) -> Pose { return Pose(p.x * k, p.y * k, p.tag + "!") }

fn echo(v: any) -> any { return v }

fn produce(ch: Channel[int], start: int, n: int) -> int {
    for i in 0..n { ch.send(start + i) }
    return n
}

fn bump(counter: Atomic, n: int) -> int {
    for _ in 0..n { counter.add(1) }
    return current_id()
}

fn fail_with(message: str) -> int { throw ValueError(message) }

fn ping(inbox: Channel[int], outbox: Channel[int], n: int) -> int {
    for _ in 0..n { outbox.send(inbox.recv() + 1) }
    return n
}

fn guarded(lock: Mutex, total: Atomic, slot: list[int], n: int) -> int {
    for _ in 0..n {
        lock.lock()
        total.store(total.load() + 1)
        lock.unlock()
    }
    return 0
}

fn wait_for(lock: Mutex, cond: Condition, flag: Atomic) -> int {
    lock.lock()
    while flag.load() == 0 { cond.wait(lock) }
    lock.unlock()
    return flag.load()
}

fn test_spawn_join_returns_the_value() -> void {
    assert_eq(spawn(add, 2, 3).join(), 5)
    let w = spawn_with(add, [40, 2], name: "adder", priority: Priority.HIGH)
    assert_eq(w.join(), 42)
    assert_eq(w.join(), 42)
    assert_eq(w.name, "adder")
    assert_true(w.id > 0)
    assert_false(w.is_alive())
}

fn test_arguments_are_deep_copies() -> void {
    let xs: list[any] = [1, [2, 3], "four"]
    let d = {"a": 1}
    let back = spawn(mutate, xs, d).join()
    assert_eq(xs, [1, [2, 3], "four"])
    assert_eq(d, {"a": 1})
    assert_eq(back, [1, [2, 3], "four", 99])
}

fn test_class_instances_and_enums_round_trip() -> void {
    let p = spawn(scale, Pose(1.5, -2.0, "p"), 2.0).join()
    assert_true(p is Pose)
    assert_eq(p.x, 3.0)
    assert_eq(p.y, -4.0)
    assert_eq(p.tag, "p!")
    assert_eq(spawn(echo, Shape.Circle(2.5)).join(), Shape.Circle(2.5))
    assert_eq(spawn(echo, Shape.Dot).join(), Shape.Dot)
}

fn test_aliasing_and_cycles_survive_a_copy() -> void {
    let inner = [1, 2]
    var outer: list[any] = [inner, inner]
    outer.push(outer)
    let back = spawn(echo, outer).join()
    back[0].push(3)
    assert_eq(back[1], [1, 2, 3])
    assert_true(back[2] is back)
}

fn test_unboxed_lists_keep_their_values() -> void {
    let floats: list[float] = [0.5, 1.5, 2.5]
    let ints: list[int] = [1, 2, 3]
    assert_eq(
        spawn(echo, (floats, ints, {1, 2}, __prim__.str_encode("xy"))).join(),
        (floats, ints, {1, 2}, __prim__.str_encode("xy"))
    )
}

fn test_four_producers_one_consumer_count_exactly() -> void {
    let ch = Channel[int](capacity: 16)
    let workers = [spawn(produce, ch, k * 1000, 1000) for k in 0..4]
    var sum = 0
    var count = 0
    for _ in 0..4000 {
        sum += ch.recv()
        count += 1
    }
    for w in workers { assert_eq(w.join(), 1000) }
    assert_eq(count, 4000)
    assert_eq(sum, 7998000)
    assert_eq(ch.len(), 0)
}

fn test_exceptions_propagate_as_isolate_error() -> void {
    var caught = false
    try {
        spawn(fail_with, "it broke").join()
    } catch e: IsolateError {
        caught = true
        assert_eq(e.message, "ValueError: it broke")
        assert_eq(e.remote_type, "ValueError")
        assert_true(e.remote_traceback.contains("it broke"))
    }
    assert_true(caught)
}

fn test_closures_and_functions_are_rejected() -> void {
    let k = 3
    var message = ""
    try {
        spawn(|x| x + k, 1)
    } catch e: TypeError {
        message = e.message
    }
    assert_true(message.contains("top-level function"))
    message = ""
    try {
        spawn(echo, {"cb": add})
    } catch e: TypeError {
        message = e.message
    }
    assert_true(message.contains("argument[0][\"cb\"]"))
}

fn test_atomic_add_from_eight_isolates_is_exact() -> void {
    let counter = Atomic(0)
    let workers = [spawn(bump, counter, 2000) for _ in 0..8]
    var ids: set[int] = set()
    for w in workers { ids.add(w.join()) }
    assert_eq(counter.load(), 16000)
    assert_eq(ids.len(), 8)
    let f = Atomic(0.5)
    assert_eq(f.add(1.0), 1.5)
    assert_true(f.cas(1.5, 4.0))
    assert_eq(f.exchange(0.0), 4.0)
}

fn test_drop_oldest_keeps_the_newest() -> void {
    let ch = Channel[int](capacity: 3, policy: Policy.DROP_OLDEST)
    for i in 0..10 { ch.send(i) }
    assert_eq(ch.len(), 3)
    assert_eq([ch.recv(), ch.recv(), ch.recv()], [7, 8, 9])
    let newest = Channel[int](capacity: 2, policy: Policy.DROP_NEWEST)
    assert_true(newest.try_send(1))
    assert_true(newest.try_send(2))
    assert_false(newest.try_send(3))
    assert_eq([newest.recv(), newest.recv()], [1, 2])
}

fn test_select_picks_the_ready_channel() -> void {
    let a = Channel[int](capacity: 4)
    let b = Channel[int](capacity: 4)
    assert_eq(select([a, b], 10), -1)
    b.send(5)
    assert_eq(select([a, b], 1000), 1)
    assert_eq(b.recv(), 5)
    let w = spawn(produce, a, 7, 1)
    assert_eq(select([a, b]), 0)
    assert_eq(a.recv(), 7)
    w.join()
}

fn test_recv_timeout_and_close() -> void {
    let ch = Channel[str](capacity: 2)
    let (got, value) = ch.recv_timeout(20)
    assert_false(got)
    assert_eq(value, null)
    ch.send("x")
    assert_eq(ch.recv_timeout(20), (true, "x"))
    assert_eq(ch.try_recv(), (false, null))
    ch.send("y")
    ch.close()
    assert_eq(ch.recv(), "y")
    var closed = false
    try { ch.recv() } catch e: ChannelClosed { closed = true }
    assert_true(closed)
    closed = false
    try { ch.send("z") } catch e: ChannelClosed { closed = true }
    assert_true(closed)
}

fn test_iteration_ends_when_closed() -> void {
    let inbox = Channel[int](capacity: 4)
    let outbox = Channel[int](capacity: 4)
    let w = spawn(ping, inbox, outbox, 3)
    var seen: list[int] = []
    for i in 0..3 {
        inbox.send(i * 10)
        seen.push(outbox.recv())
    }
    assert_eq(w.join(), 3)
    outbox.close()
    for x in outbox { seen.push(x) }
    assert_eq(seen, [1, 11, 21])
}

fn test_mutex_and_condition_across_isolates() -> void {
    let lock = Mutex()
    let total = Atomic(0)
    let workers = [spawn(guarded, lock, total, [0], 500) for _ in 0..4]
    for w in workers { w.join() }
    assert_eq(total.load(), 2000)

    let cond = Condition()
    let flag = Atomic(0)
    let waiter = spawn(wait_for, lock, cond, flag)
    lock.lock()
    flag.store(7)
    cond.notify_all()
    lock.unlock()
    assert_eq(waiter.join(), 7)
    lock.lock()
    assert_false(cond.wait_timeout(lock, 10))
    lock.unlock()
}

fn test_main_isolate_identity() -> void {
    assert_true(is_main())
    assert_eq(current_id(), 0)
}

fn test_a_thousand_spawn_join_cycles() -> void {
    var total = 0
    for i in 0..1000 { total += spawn(add, i, 1).join() }
    assert_eq(total, 500500)
}
