#: Executors: callback order, spin variants, futures, tasks, guard conditions, wait sets, callback
#: groups, and nodes in different isolates exchanging messages.
import jairos as ros
from jairos import Context, Node, QoS, TimeSource, History, Future, GuardHandle, CallbackGroupType
from jairos import SingleThreadedExecutor, StaticSingleThreadedExecutor, EventsExecutor, MultiThreadedExecutor, WaitSet
from jairos.msg.std_msgs import Int32, String
from jairos.msg.geometry_msgs import Twist, Vector3
from std.time import monotonic_ns
from std.test import assert_eq, assert_true, assert_false, assert_throws

fn fresh() -> Context { return Context(args: [], time: TimeSource.manual_at()) }

fn quiet(ctx: Context, name: str) -> Node { return Node(name, context: ctx, enable_rosout: false) }

fn test_deterministic_order_timers_then_subscriptions_then_guards() -> void {
    let ctx = fresh()
    let n = quiet(ctx, "order")
    var log: list[str] = []
    let b = n.subscribe(Int32, "b", |m| log.push(f"sub b {m.data}"))
    let a = n.subscribe(Int32, "a", |m| log.push(f"sub a {m.data}"))
    let g = n.create_guard_condition(|| log.push("guard"))
    n.every(ros.ms(20), || log.push("timer 20"))
    n.every(ros.ms(10), || log.push("timer 10"))
    let pa = n.publisher(Int32, "a")
    let pb = n.publisher(Int32, "b")
    pa.publish(Int32(data: 1))
    pb.publish(Int32(data: 2))
    pb.publish(Int32(data: 3))
    g.trigger()
    ctx.domain.time.advance(ros.ms(25))
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(n)
    assert_eq(ex.spin_some(), 5)
    assert_eq(log, ["timer 10", "timer 20", "sub b 2", "sub a 1", "guard"])
    assert_true(ex.spin_once(0))
    assert_eq(log[5], "sub b 3")
    assert_false(ex.spin_once(0))
    ctx.shutdown()
}

fn test_events_executor_runs_messages_in_arrival_order() -> void {
    let ctx = fresh()
    let n = quiet(ctx, "events")
    var log: list[int] = []
    n.subscribe(Int32, "x", |m| log.push(m.data))
    n.subscribe(Int32, "y", |m| log.push(m.data))
    let px = n.publisher(Int32, "x")
    let py = n.publisher(Int32, "y")
    py.publish(Int32(data: 1))
    px.publish(Int32(data: 2))
    py.publish(Int32(data: 3))
    let ex = EventsExecutor(ctx)
    ex.add_node(n)
    ex.spin_all()
    assert_eq(log, [1, 2, 3])
    ctx.shutdown()
}

fn test_static_executor_collects_once() -> void {
    let ctx = fresh()
    let n = quiet(ctx, "static")
    var hits = 0
    n.subscribe(Int32, "s", fn(m: Int32) -> void { hits += 1 })
    let p = n.publisher(Int32, "s")
    let ex = StaticSingleThreadedExecutor(ctx)
    ex.add_node(n)
    p.publish(Int32(data: 1))
    ex.spin_all()
    n.subscribe(Int32, "s", fn(m: Int32) -> void { hits += 10 })
    p.publish(Int32(data: 2))
    ex.spin_all()
    assert_eq(hits, 2)
    ex.refresh()
    ex.spin_all()
    assert_eq(hits, 12)
    ctx.shutdown()
}

fn test_futures_tasks_and_spin_until_complete() -> void {
    let ctx = fresh()
    let n = quiet(ctx, "fut")
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(n)
    let f = Future()
    n.every(ros.ms(10), || f.set_result(42))
    ctx.domain.time.advance(ros.ms(10))
    assert_true(ex.spin_until_future_complete(f, 1.0))
    assert_eq(f.result(), 42)
    let task = ex.create_task(|a, b| a + b, 2, 3)
    ex.spin_once(0)
    assert_eq(task.result(), 5)
    let never = Future()
    let t0 = monotonic_ns()
    assert_false(ex.spin_until_future_complete(never, 0.05))
    assert_true(monotonic_ns() - t0 >= 40_000_000)
    var called: list[bool] = []
    never.add_done_callback(|fu| called.push(fu.cancelled()))
    never.cancel()
    assert_eq(called, [true])
    assert_throws(RuntimeError, || Future().result())
    ctx.shutdown()
}

fn test_callback_groups_and_node_membership() -> void {
    let ctx = fresh()
    let n = quiet(ctx, "groups")
    let own = n.create_callback_group(CallbackGroupType.MUTUALLY_EXCLUSIVE, false)
    let re = n.create_callback_group(CallbackGroupType.REENTRANT)
    var log: list[str] = []
    n.subscribe(Int32, "g", |m| log.push("own"), group: own)
    n.subscribe(Int32, "g", |m| log.push("re"), group: re)
    let p = n.publisher(Int32, "g")
    let main_ex = SingleThreadedExecutor(ctx)
    main_ex.add_node(n)
    let side = SingleThreadedExecutor(ctx)
    side.add_callback_group(own, n)
    p.publish(Int32(data: 1))
    main_ex.spin_all()
    assert_eq(log, ["re"])
    side.spin_all()
    assert_eq(log, ["re", "own"])
    assert_eq(main_ex.get_all_callback_groups().len(), 2)
    assert_throws(RuntimeError, || SingleThreadedExecutor(ctx).add_node(n))
    ctx.shutdown()
}

fn test_wait_set_take() -> void {
    let ctx = fresh()
    let n = quiet(ctx, "ws")
    let s = n.subscribe(Int32, "w", |m| null)
    let g = n.create_guard_condition()
    let ws = WaitSet(ctx)
    ws.add_subscription(s)
    ws.add_guard_condition(g)
    assert_true(ws.wait(0).is_empty())
    n.publisher(Int32, "w").publish(Int32(data: 5))
    let r = ws.wait(0.1)
    assert_eq(r.subscriptions.len(), 1)
    assert_eq(r.subscriptions[0].take().data, 5)
    g.handle().trigger()
    assert_eq(ws.wait(0.1).guard_conditions.len(), 1)
    ctx.shutdown()
}

class Doubler extends Node {
    var out: any

    fn init(self) {
        super.init("doubler", enable_rosout: false)
        self.out = self.publisher(Twist, "doubled")
        self.subscribe(Twist, "raw", self.on_raw)
    }

    fn on_raw(self, m: Twist) -> void {
        self.out.publish(Twist(Vector3(m.linear.x * 2.0, 0.0, 0.0), Vector3()))
    }
}

fn doubler_isolate(ctx: Context) -> int {
    ros.init(context: ctx)
    ros.run(Doubler())
    return 7
}

fn names_isolate(ctx: Context, chatter: str, n: int) -> int {
    ros.init(context: ctx)
    let node = Node("remote_talker", enable_rosout: false)
    let p = node.publisher(String, chatter, qos: QoS(depth: 100, history: History.KEEP_ALL))
    let t0 = monotonic_ns()
    while p.get_subscription_count() == 0 and monotonic_ns() - t0 < 5_000_000_000 {
        node.wait_for_graph_change(timeout: 0.1)
    }
    for i in 0..n { p.publish(String(data: f"m{i}")) }
    p.wait_for_all_acked(ros.sec(5.0))
    return n
}

fn wait_until(ex: any, cond: any, seconds: float = 10.0) -> bool {
    let deadline = monotonic_ns() + int(seconds * 1e9)
    while not cond() {
        if monotonic_ns() > deadline { return false }
        ex.spin_once(0.05)
    }
    return true
}

fn test_multi_isolate_nodes_exchange_messages() -> void {
    let ctx = Context(args: [], host: false)
    let ex = MultiThreadedExecutor(context: ctx)
    let worker = ex.add_isolate(doubler_isolate, name: "doubler")
    let n = quiet(ctx, "driver")
    var got: list[float] = []
    let p = n.publisher(Twist, "raw")
    n.subscribe(Twist, "doubled", |m| got.push(m.linear.x))
    ex.add_node(n)
    assert_true(
        wait_until(ex, || p.get_subscription_count() == 1 and n.count_publishers("doubled") == 1)
    )
    assert_eq(p.link_stats()[0].transport, "cross-isolate")
    let names = n.get_node_names()
    assert_true(names.contains("doubler") and names.contains("driver"))
    for i in 0..3 { p.publish(Twist(Vector3(float(i), 0.0, 0.0), Vector3())) }
    assert_true(wait_until(ex, || got.len() == 3))
    assert_eq(got, [0.0, 2.0, 4.0])
    ctx.shutdown()
    assert_eq(ex.join(), [7])
    assert_false(worker.is_alive())
}

fn test_keep_all_across_isolates_loses_nothing() -> void {
    let ctx = Context(args: [], host: false)
    let ex = MultiThreadedExecutor(context: ctx)
    let n = quiet(ctx, "sink")
    var got: list[str] = []
    n.subscribe(String, "bulk", |m| got.push(m.data), qos: QoS(depth: 8, history: History.KEEP_ALL))
    ex.add_node(n)
    ex.add_isolate(names_isolate, ["bulk", 200], name: "talker")
    assert_true(wait_until(ex, || got.len() == 200))
    assert_eq(got[0], "m0")
    assert_eq(got[199], "m199")
    assert_eq(ex.join(), [200])
    ctx.shutdown()
}

fn guard_isolate(ctx: Context, handle: GuardHandle) -> int {
    handle.trigger()
    return 1
}

fn test_guard_condition_triggered_from_another_isolate() -> void {
    let ctx = Context(args: [], host: false)
    let n = quiet(ctx, "guarded")
    var hits = 0
    let g = n.create_guard_condition(fn() -> void { hits += 1 })
    let ex = MultiThreadedExecutor(context: ctx)
    ex.add_node(n)
    ex.add_isolate(guard_isolate, [g.handle()])
    assert_true(wait_until(ex, || hits == 1))
    ex.join()
    ctx.shutdown()
}

fn test_spawned_isolate_without_context_is_an_error() -> void {
    let ctx = Context(args: [], host: false)
    let ex = MultiThreadedExecutor(context: ctx)
    let w = ex.add_isolate(orphan_isolate)
    var message = ""
    try { w.join() } catch e: Error { message = e.message }
    assert_true(message.contains("ros.init(context: ctx)"))
    ctx.shutdown()
}

fn orphan_isolate(ctx: Context) -> int {
    let _n = Node("orphan")
    return 0
}
