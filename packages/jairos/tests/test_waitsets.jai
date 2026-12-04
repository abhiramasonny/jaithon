#: Wait sets with services, clients, QoS events and custom waitables; static wait sets; waitables run by
#: executors after the other entities.
import jairos as ros
from jairos import Context, Node, TimeSource, SingleThreadedExecutor, MultiThreadedExecutor, WaitSet, Waitable, static_wait_set
from jairos.msg.std_msgs import Int32
from jairos.msg.example_interfaces import AddTwoInts
from std.time import monotonic_ns
from std.test import assert_eq, assert_true, assert_false, assert_throws

fn fresh() -> Context { return Context(args: [], time: TimeSource.manual_at()) }

fn quiet(ctx: Context, name: str) -> Node {
    return Node(name, context: ctx, enable_rosout: false, start_parameter_services: false)
}

class Flag extends Waitable {
    pub var ready: bool
    pub var runs: list[str]

    pub fn init(self, runs: list[str]) {
        super()
        self.ready = false
        self.runs = runs
    }

    pub fn is_ready(self) -> bool { return self.ready }

    pub fn execute(self) -> void {
        self.ready = false
        self.runs.push("waitable")
    }
}

fn test_wait_set_takes_requests_and_responses() -> void {
    let ctx = fresh()
    let n = quiet(ctx, "manual")
    let srv = n.service(AddTwoInts, "manual_add", fn(rq: any, rs: any) -> any {
        throw RuntimeError("the callback must not run")
    })
    let cli = n.client(AddTwoInts, "manual_add")
    let ws = WaitSet(ctx)
    ws.add_service(srv)
    ws.add_client(cli)
    let f = cli.call_async(AddTwoInts.Request(a: 20, b: 22))
    let r1 = ws.wait(1.0)
    assert_eq(r1.services.len(), 1)
    assert_eq(r1.clients.len(), 0)
    let (header, req) = srv.take_request()
    assert_eq(header.writer_guid, cli.gid)
    assert_eq(header.sequence_number, 1)
    assert_eq(srv.take_request(), null)
    let resp = AddTwoInts.Response()
    resp.sum = req.a + req.b
    srv.send_response(header, resp)
    let r2 = ws.wait(1.0)
    assert_eq(r2.clients.len(), 1)
    let (rh, got) = cli.take_response()
    assert_eq(rh.sequence_number, 1)
    assert_eq(got.sum, 42)
    assert_false(f.done(), "take_response leaves the future to the caller")
    assert_true(ws.wait(0.0).is_empty())
    ctx.shutdown()
}

fn test_wait_set_events_and_waitables() -> void {
    let ctx = fresh()
    let n = quiet(ctx, "evented")
    var matched = 0
    let s = n.subscribe(Int32, "ev", |m| null, on_matched: fn(st: any) -> void { matched += 1 })
    let flag = Flag([])
    let ws = WaitSet(ctx)
    ws.add_event(s)
    ws.add_waitable(flag)
    n.publisher(Int32, "ev")
    let r = ws.wait(1.0)
    assert_eq(r.events.len(), 1)
    assert_true(r.events[0].run_event())
    assert_eq(matched, 1)
    flag.ready = true
    let r2 = ws.wait(0.0)
    assert_eq(r2.waitables.len(), 1)
    ctx.shutdown()
}

fn test_static_wait_set_is_fixed() -> void {
    let ctx = fresh()
    let n = quiet(ctx, "fixed")
    let s = n.subscribe(Int32, "fixed", |m| null)
    let ws = static_wait_set(ctx, subscriptions: [s])
    assert_throws(RuntimeError, || ws.add_subscription(s))
    assert_throws(RuntimeError, || ws.clear())
    n.publisher(Int32, "fixed").publish(Int32(data: 1))
    assert_eq(ws.wait(1.0).subscriptions.len(), 1)
    ctx.shutdown()
}

fn test_executor_runs_waitables_after_subscriptions() -> void {
    let ctx = fresh()
    let n = quiet(ctx, "custom")
    var runs: list[str] = []
    let flag = Flag(runs)
    n.add_waitable(flag)
    n.subscribe(Int32, "c", fn(m: any) -> void { runs.push("sub") })
    let p = n.publisher(Int32, "c")
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(n)
    flag.ready = true
    p.publish(Int32(data: 1))
    ex.spin_some()
    assert_eq(runs, ["sub", "waitable"])
    ex.spin_some()
    assert_eq(runs, ["sub", "waitable"])
    n.remove_waitable(flag)
    flag.ready = true
    ex.spin_some()
    assert_eq(runs, ["sub", "waitable"])
    ctx.shutdown()
}

fn test_waitable_notify_wakes_a_sleeping_executor() -> void {
    let ctx = Context(args: [], host: false)
    let n = quiet(ctx, "woken")
    var runs: list[str] = []
    let flag = Flag(runs)
    n.add_waitable(flag)
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(n)
    n.create_timer(0.02, fn() -> void {
        flag.ready = true
        flag.notify()
    })
    let t0 = monotonic_ns()
    while runs.len() == 0 and monotonic_ns() - t0 < 2_000_000_000 { ex.spin_once(1.0) }
    assert_eq(runs, ["waitable"])
    ctx.shutdown()
}

fn remote_adder(ctx: Context) -> int {
    ros.init(context: ctx)
    let n = Node("ws_remote_adder", enable_rosout: false, start_parameter_services: false)
    n.service(AddTwoInts, "ws_remote_add", fn(rq: any, rs: any) -> any {
        rs.sum = rq.a + rq.b
        return rs
    })
    ros.run(n)
    return 1
}

fn remote_caller(ctx: Context) -> int {
    ros.init(context: ctx)
    let n = Node("ws_remote_caller", enable_rosout: false, start_parameter_services: false)
    let cli = n.client(AddTwoInts, "ws_local_add")
    if not cli.wait_for_service(5.0) { return -1 }
    let sum = cli.call(AddTwoInts.Request(a: 40, b: 2), 5.0).sum
    n.destroy_node()
    return sum
}

fn test_wait_set_takes_responses_from_another_isolate() -> void {
    let ctx = Context(args: [])
    let ex = MultiThreadedExecutor(context: ctx)
    ex.add_isolate(remote_adder, name: "adder")
    let n = quiet(ctx, "ws_caller")
    let cli = n.client(AddTwoInts, "ws_remote_add")
    assert_true(cli.wait_for_service(5.0))
    let ws = WaitSet(ctx)
    ws.add_client(cli)
    cli.call_async(AddTwoInts.Request(a: 5, b: 6))
    assert_eq(ws.wait(5.0).clients.len(), 1)
    let (h, resp) = cli.take_response()
    assert_eq(h.sequence_number, 1)
    assert_eq(resp.sum, 11)
    ws.remove_client(cli)
    assert_eq(cli.call(AddTwoInts.Request(a: 1, b: 2), 5.0).sum, 3)
    ctx.shutdown()
    assert_eq(ex.join(), [1])
}

fn test_wait_set_takes_requests_from_another_isolate() -> void {
    let ctx = Context(args: [])
    let n = quiet(ctx, "ws_server")
    let srv = n.service(AddTwoInts, "ws_local_add", fn(rq: any, rs: any) -> any {
        throw RuntimeError("the callback must not run")
    })
    let ws = WaitSet(ctx)
    ws.add_service(srv)
    let ex = MultiThreadedExecutor(context: ctx)
    ex.add_isolate(remote_caller, name: "caller")
    assert_eq(ws.wait(5.0).services.len(), 1)
    let (h, rq) = srv.take_request()
    assert_eq((rq.a, rq.b), (40, 2))
    let rs = AddTwoInts.Response()
    rs.sum = rq.a + rq.b
    srv.send_response(h, rs)
    var done: list[any] = []
    let t0 = monotonic_ns()
    while done.len() == 0 and monotonic_ns() - t0 < 5_000_000_000 {
        ws.wait(0.02)
        try {
            done = ex.join(0.02)
        } catch e: RuntimeError {
        }
    }
    ws.remove_service(srv)
    ctx.shutdown()
    assert_eq(done, [42])
}
