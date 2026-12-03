#: `std.isolate`'s shared memory: `SharedBuffer`, its typed views, the atomic
#: functions on views, and `@shared` classes, within one isolate and across several.
from std.isolate import spawn, spawn_with, is_main, SharedBuffer, atomic, Channel, Cores, Priority
from std.isolate import performance_cores
from std.isolate import atomic_add, atomic_cas, atomic_load, atomic_store, atomic_exchange
from std.test import assert_eq, assert_true, assert_false, assert_throws

@shared
class Pose {
    pub var x: float
    pub var y: float
    pub var seen: bool
    pub var count: int
    pub var hits: atomic[int]
    pub var energy: atomic[float]

    fn init(self, x: float, y: float) {
        self.x = x
        self.y = y
    }

    pub fn norm2(self) -> float { return self.x * self.x + self.y * self.y }
}

@shared
class Cell {
    pub var v: int

    fn init(self, v: int) { self.v = v }
}

fn build_cells(n: int) -> int {
    var total = 0
    for i in 0..n {
        let c = Cell(i)
        let p = Pose(i * 1.0, 1.0)
        total += c.v + p.count
        c.v = c.v + 1
        total += c.v
    }
    return total
}

class Sample {
    pub var t: float
    pub var n: int
    pub var ok: bool

    fn init(self, t: float, n: int, ok: bool) {
        self.t = t
        self.n = n
        self.ok = ok
    }
}

fn relay(inbox: Channel[any], outbox: Channel[any]) -> int {
    var n = 0
    for v in inbox {
        outbox.send(v)
        n += 1
    }
    return n
}

class Loose {
    pub var name: str
}

fn fill(xs: list[float], base: float) -> int {
    for i in 0..xs.len() { xs[i] = base + i }
    return xs.len()
}

fn read_back(xs: list[float]) -> float {
    var total = 0.0
    for x in xs { total += x }
    return total
}

fn bump(counts: list[int], n: int) -> int {
    for _ in 0..n { atomic_add(counts, 0, 1) }
    for _ in 0..n { atomic_add(counts, 1, 2) }
    return n
}

fn bump_float(sums: list[float], n: int) -> int {
    for _ in 0..n { atomic_add(sums, 0, 0.5) }
    return n
}

fn claim(slots: list[int], me: int) -> int {
    var won = 0
    for i in 0..slots.len() {
        if atomic_cas(slots, i, 0, me) { won += 1 }
    }
    return won
}

fn move_pose(p: Pose, n: int) -> float {
    for _ in 0..n {
        p.hits.add(1)
        p.energy.add(0.25)
    }
    p.count = 7
    p.seen = true
    return p.x + p.y
}

fn wait_and_read(p: Pose, ready: Channel[int], done: Channel[float]) -> int {
    ready.recv()
    done.send(p.x)
    return 0
}

fn add(a: int, b: int) -> int { return a + b }

fn view_of(buf: SharedBuffer) -> list[int] { return buf.i64(offset: 8, count: 2) }

fn test_views_read_and_write_the_buffer() -> void {
    let buf = SharedBuffer(64)
    assert_eq(buf.len(), 64)
    let xs = buf.f64(count: 4)
    assert_eq(xs, [0.0, 0.0, 0.0, 0.0])
    xs[1] = 2.5
    xs[2] = 3
    assert_eq(buf.f64(offset: 8, count: 2), [2.5, 3.0])
    let ints = buf.i64(offset: 32)
    assert_eq(ints.len(), 4)
    ints[3] = -7
    assert_eq(buf.i64()[7], -7)
    let flags = buf.u8(offset: 32, count: 8)
    assert_true(flags[0] == false and flags.len() == 8)
    flags[0] = true
    assert_eq(ints[0], 1)
}

fn test_views_stay_views() -> void {
    let buf = SharedBuffer(32)
    let xs = buf.f64()
    xs[0] = 1.0
    let (a, b, c, d) = xs
    assert_eq([a, b, c, d], [1.0, 0.0, 0.0, 0.0])
    let joined = xs + [9]
    assert_eq(joined.len(), 5)
    let copy = xs[0:2]
    copy.push(5.0)
    xs[0] = 4
    assert_eq(xs[0], 4.0)
    assert_eq(copy, [1.0, 0.0, 5.0])
    var total = 0.0
    for i in 0..200000 {
        xs[i % 4] = xs[(i + 1) % 4] + 1.0
        total += xs[i % 4]
    }
    assert_true(total > 0.0)
    assert_eq(buf.f64().len(), 4)
    xs.sort()
    assert_true(xs[0] <= xs[3])
}

fn test_growth_raises() -> void {
    let xs = SharedBuffer(16).f64()
    let e = assert_throws(ValueError, || xs.push(1.0))
    assert_eq(e.message, "fixed-size shared view")
    assert_throws(ValueError, || xs.pop())
    assert_throws(ValueError, || xs.insert(0, 1.0))
    assert_throws(ValueError, || xs.extend([1.0]))
    assert_throws(ValueError, || xs.clear())
    assert_throws(ValueError, || xs.remove_at(0))
    assert_eq(xs.len(), 2)
    let loose: list[any] = SharedBuffer(8).i64()
    assert_throws(TypeError, || loose.set(0, "no"))
    assert_throws(ValueError, || SharedBuffer(16).f64(offset: 4))
    assert_throws(ValueError, || SharedBuffer(16).f64(offset: 8, count: 2))
}

fn test_views_cross_isolates_by_reference() -> void {
    let buf = SharedBuffer(80)
    let xs = buf.f64()
    assert_eq(spawn(fill, xs, 10.0).join(), 10)
    assert_eq(xs[9], 19.0)
    assert_eq(spawn(read_back, buf.f64(offset: 40)).join(), 15.0 + 16.0 + 17.0 + 18.0 + 19.0)
    let back = spawn(view_of, buf).join()
    back[0] = 99
    assert_eq(buf.i64()[1], 99)
}

fn test_buffer_freed_with_its_last_view() -> void {
    __prim__.gc_collect()
    let before = __prim__.shared_buffer_live()
    var view = SharedBuffer(4096).f64(count: 3)
    assert_eq(__prim__.shared_buffer_live(), before + 1)
    __prim__.gc_collect()
    assert_eq(__prim__.shared_buffer_live(), before + 1)
    assert_eq(spawn(read_back, view).join(), 0.0)
    view = [0.0]
    __prim__.gc_collect()
    assert_eq(__prim__.shared_buffer_live(), before)
}

fn test_atomics_from_eight_isolates_are_exact() -> void {
    let buf = SharedBuffer(32)
    let counts = buf.i64(count: 2)
    let sums = buf.f64(offset: 16, count: 1)
    let workers = [spawn(bump, counts, 5000) for _ in 0..8]
    let floaters = [spawn(bump_float, sums, 1000) for _ in 0..8]
    for w in workers { w.join() }
    for w in floaters { w.join() }
    assert_eq(atomic_load(counts, 0), 40000)
    assert_eq(counts[1], 80000)
    assert_eq(atomic_load(sums, 0), 4000.0)
    atomic_store(counts, 0, 3)
    assert_eq(atomic_exchange(counts, 0, 4), 3)
    assert_false(atomic_cas(counts, 0, 3, 5))
    assert_true(atomic_cas(counts, 0, 4, 5))
    assert_eq(counts[0], 5)
    assert_throws(TypeError, || atomic_add([1, 2], 0, 1))
}

fn test_cas_lets_one_isolate_win_each_slot() -> void {
    let slots = SharedBuffer(8 * 64).i64()
    let workers = [spawn(claim, slots, k + 1) for k in 0..8]
    var won = 0
    for w in workers { won += w.join() }
    assert_eq(won, 64)
    for s in slots { assert_true(s >= 1 and s <= 8) }
}

fn test_shared_class_fields_live_in_shared_memory() -> void {
    let p = Pose(3.0, 4.0)
    assert_eq(p.norm2(), 25.0)
    assert_false(p.seen)
    assert_eq(p.count, 0)
    p.count = 2
    p.x = 1
    assert_eq(p.x, 1.0)
    var total = 0
    for i in 0..100000 {
        p.count = i
        total += p.count
    }
    assert_eq(total, 4999950000)
    assert_eq(p.hits.add(3), 3)
    assert_eq(p.hits.load(), 3)
    assert_true(p.hits.cas(3, 10))
    assert_eq(p.hits.exchange(0), 10)
}

fn test_shared_class_crosses_isolates_by_reference() -> void {
    let p = Pose(1.0, 2.0)
    let workers = [spawn(move_pose, p, 1000) for _ in 0..8]
    for w in workers { assert_eq(w.join(), 3.0) }
    assert_eq(p.hits.load(), 8000)
    assert_eq(p.energy.load(), 2000.0)
    assert_eq(p.count, 7)
    assert_true(p.seen)

    let fresh = Pose(0.0, 0.0)
    let ready = Channel[int](capacity: 1)
    let done = Channel[float](capacity: 1)
    let w = spawn(wait_and_read, fresh, ready, done)
    fresh.x = 6.5
    ready.send(1)
    assert_eq(done.recv(), 6.5)
    w.join()
}

fn test_shared_class_rejects_other_field_types() -> void {
    let e = assert_throws(TypeError, || __prim__.shared_class(Loose, ["name", "str"]))
    assert_true(e.message.contains("field 'name' is declared 'str'"))
    let again = assert_throws(TypeError, || __prim__.shared_class(Pose, ["x", "float"]))
    assert_true(again.message.contains("already shared"))
}

fn test_cores_are_accepted() -> void {
    assert_true(performance_cores() >= 1)
    for cores in [Cores.ANY, Cores.PERFORMANCE, Cores.EFFICIENCY] {
        assert_eq(spawn_with(add, [2, 3], cores: cores).join(), 5)
    }
    assert_eq(spawn_with(add, [1, 1], priority: Priority.HIGH, cores: Cores.PERFORMANCE).join(), 2)
}

fn test_small_and_large_messages_round_trip() -> void {
    for capacity in [1, 4, 2000] {
        let inbox = Channel[any](capacity: capacity)
        let outbox = Channel[any](capacity: capacity)
        let w = spawn(relay, inbox, outbox)
        for i in 0..300 {
            inbox.send((i, i * 0.5, i % 2 == 0))
            assert_eq(outbox.recv(), (i, i * 0.5, i % 2 == 0))
            inbox.send(Sample(i * 1.5, i, true))
            let back = outbox.recv()
            assert_eq(back.n, i)
            assert_eq(back.t, i * 1.5)
            inbox.send("x" * (i * 3))
            assert_eq(outbox.recv(), "x" * (i * 3))
        }
        inbox.close()
        assert_eq(w.join(), 900)
    }
}

fn test_shared_instances_built_in_hot_code() -> void {
    for _ in 0..3 { assert_eq(build_cells(3000), 2 * (2999 * 3000 // 2) + 3000) }
    assert_eq(spawn(build_cells, 3000).join(), 2 * (2999 * 3000 // 2) + 3000)
}
