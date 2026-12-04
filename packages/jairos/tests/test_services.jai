#: Services and clients: async and blocking calls, headers, deferred and future responses, the
#: in-callback guard, graph queries, introspection, multiple servers and other isolates.
import jairos as ros
from jairos import Context, Node, QoS, TimeSource, Future, Reliability, SingleThreadedExecutor, MultiThreadedExecutor
from jairos import Service, Client, RequestHeader, ServiceIntrospectionState, SyncCallError, ServiceTimeoutError, TypeMismatchError
from jairos.service import ServiceFrame
from jairos import QoSIncompatibleError
from jairos.msg.example_interfaces import AddTwoInts, AddTwoInts_Event
from jairos.msg.std_srvs import Trigger, SetBool
from jairos.msg.service_msgs import ServiceEventInfo
from std.time import monotonic_ns
from std.test import assert_eq, assert_true, assert_false, assert_throws

fn fresh() -> Context { return Context(args: [], time: TimeSource.manual_at()) }

fn quiet(ctx: Context, name: str) -> Node { return Node(name, context: ctx, enable_rosout: false) }

fn add(req: any, resp: any) -> any {
    resp.sum = req.a + req.b
    return resp
}

fn test_call_async_and_blocking_call() -> void {
    let ctx = fresh()
    let server = quiet(ctx, "adder")
    let srv = server.service(AddTwoInts, "add_two_ints", add)
    let caller = quiet(ctx, "caller")
    let cli = caller.client(AddTwoInts, "add_two_ints")
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(server)
    ex.add_node(caller)
    assert_true(cli.wait_for_service(1.0))
    assert_true(cli.service_is_ready())
    let f = cli.call_async(AddTwoInts.Request(a: 2, b: 3))
    assert_false(f.done())
    assert_true(ex.spin_until_future_complete(f, 1.0))
    assert_eq(f.result().sum, 5)
    assert_eq(cli.call(AddTwoInts.Request(a: 40, b: 2), 1.0).sum, 42)
    assert_eq(srv.handled, 2)
    assert_eq(cli.pending_count(), 0)
    ctx.shutdown()
}

fn test_request_header_carries_client_gid_and_sequence() -> void {
    let ctx = fresh()
    let n = quiet(ctx, "hdr")
    var seen: list[RequestHeader] = []
    n.service(Trigger, "~/trigger", fn(h: RequestHeader, req: any, resp: any) -> any {
        seen.push(h)
        resp.success = true
        resp.message = f"seq {h.sequence_number}"
        return resp
    }, with_header: true)
    let cli = n.client(Trigger, "~/trigger")
    assert_eq(cli.get_service_name(), "/hdr/trigger")
    let a = cli.call(Trigger.Request(), 1.0)
    let b = cli.call(Trigger.Request(), 1.0)
    assert_eq(a.message, "seq 1")
    assert_eq(b.message, "seq 2")
    assert_eq(seen[0].writer_guid, cli.gid)
    assert_eq(seen[0].writer_guid.len(), 16)
    assert_true(seen[1].received_timestamp >= seen[1].source_timestamp)
    ctx.shutdown()
}

fn test_deferred_and_future_responses() -> void {
    let ctx = fresh()
    let n = quiet(ctx, "later")
    var waiting: list[any] = []
    let deferred = n.service(SetBool, "deferred", fn(h: RequestHeader, req: any) -> void {
        waiting.push([h, req])
    }, deferred: true)
    let gate = Future()
    n.service(AddTwoInts, "async_add", fn(req: any, resp: any) -> any {
        return gate.then(fn(bonus: int) -> any {
            resp.sum = req.a + req.b + bonus
            return resp
        })
    })
    let c1 = n.client(SetBool, "deferred")
    let c2 = n.client(AddTwoInts, "async_add")
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(n)
    let f1 = c1.call_async(SetBool.Request(data: true))
    let f2 = c2.call_async(AddTwoInts.Request(a: 1, b: 1))
    ex.spin_all()
    assert_eq(waiting.len(), 1)
    assert_false(f1.done() or f2.done())
    let resp = SetBool.Response(success: waiting[0][1].data, message: "done")
    deferred.send_response(waiting[0][0], resp)
    gate.set_result(100)
    assert_true(ex.spin_until_future_complete(f1, 1.0))
    assert_true(ex.spin_until_future_complete(f2, 1.0))
    assert_eq(f1.result().message, "done")
    assert_eq(f2.result().sum, 102)
    assert_throws(TypeError, || deferred.send_response(waiting[0][0], Trigger.Response()))
    ctx.shutdown()
}

fn test_blocking_call_inside_callback_raises() -> void {
    let ctx = fresh()
    let n = quiet(ctx, "guard")
    n.service(AddTwoInts, "add", add)
    let cli = n.client(AddTwoInts, "add")
    var message = ""
    var via_async = 0
    n.every(ros.ms(10), fn() -> void {
        try {
            cli.call(AddTwoInts.Request(a: 1, b: 2))
        } catch e: SyncCallError {
            message = e.message
        }
        cli.call_async(AddTwoInts.Request(a: 1, b: 2)).then(fn(r: any) -> any {
            via_async = r.sum
            return null
        })
    })
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(n)
    ctx.domain.time.advance(ros.ms(10))
    ex.spin_once(0)
    assert_true(message.contains("would deadlock"))
    assert_true(message.contains("call_async"))
    ex.spin_all()
    assert_eq(via_async, 3)
    ctx.shutdown()
}

fn test_returning_null_is_an_error_not_a_silent_hang() -> void {
    let ctx = fresh()
    let n = quiet(ctx, "forgetful")
    n.service(AddTwoInts, "add", fn(req: any, resp: any) -> any { return null })
    let cli = n.client(AddTwoInts, "add")
    cli.call_async(AddTwoInts.Request())
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(n)
    var message = ""
    try { ex.spin_all() } catch e: TypeError { message = e.message }
    assert_true(message.contains("returned null"))
    ctx.shutdown()
}

fn test_timeout_and_pending_requests() -> void {
    let ctx = fresh()
    let n = quiet(ctx, "lonely")
    let cli = n.client(AddTwoInts, "nobody")
    assert_false(cli.wait_for_service(0.02))
    assert_false(cli.service_is_ready())
    assert_throws(ServiceTimeoutError, || cli.call(AddTwoInts.Request(), 0.02))
    assert_eq(cli.pending_count(), 0)
    let f1 = cli.call_async(AddTwoInts.Request())
    let f2 = cli.call_async(AddTwoInts.Request())
    let f3 = cli.call_async(AddTwoInts.Request())
    assert_eq(cli.pending_count(), 3)
    assert_true(cli.remove_pending_request(f1))
    assert_false(cli.remove_pending_request(f1))
    f2.cancel()
    assert_eq(cli.pending_count(), 1)
    assert_eq(cli.prune_requests_older_than(ctx.domain.time.system_ns() + 1), 1)
    assert_eq(cli.prune_pending_requests(), 0)
    assert_false(f3.done())
    ctx.shutdown()
}

fn test_requests_sent_before_a_server_exists_are_delivered() -> void {
    let ctx = fresh()
    let n = quiet(ctx, "early")
    let cli = n.client(AddTwoInts, "late_add")
    let f = cli.call_async(AddTwoInts.Request(a: 5, b: 6))
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(n)
    ex.spin_all()
    n.service(AddTwoInts, "late_add", add)
    assert_true(ex.spin_until_future_complete(f, 1.0))
    assert_eq(f.result().sum, 11)
    ctx.shutdown()
}

fn test_graph_queries_and_hidden_wire_topics() -> void {
    let ctx = fresh()
    let a = quiet(ctx, "server_node")
    let b = quiet(ctx, "client_node")
    a.service(AddTwoInts, "add", add)
    b.client(AddTwoInts, "add")
    b.client(Trigger, "/other/trigger")
    let services = a.get_service_names_and_types().filter(|s| not s[0].contains("_node/"))
    assert_eq(services, [("/add", ["example_interfaces/srv/AddTwoInts"])])
    let mine = a.get_service_names_and_types_by_node("server_node", "/")
    assert_true(mine.contains(("/add", ["example_interfaces/srv/AddTwoInts"])))
    assert_true(
        mine.contains(("/server_node/get_parameters", ["rcl_interfaces/srv/GetParameters"]))
    )
    assert_true(
        mine.contains(
            (
                "/server_node/get_type_description",
                ["type_description_interfaces/srv/GetTypeDescription"]
            )
        )
    )
    assert_eq(mine.len(), 8)
    assert_eq(a.get_client_names_and_types_by_node("client_node", "/").len(), 2)
    assert_eq(a.count_services("add"), 1)
    assert_eq(a.count_clients("add"), 1)
    assert_eq(a.count_clients("/other/trigger"), 1)
    for t in a.get_topic_names_and_types(true) { assert_true(t[0].starts_with("/")) }
    ctx.shutdown()
}

fn test_type_and_qos_mismatches_are_errors() -> void {
    let ctx = fresh()
    let n = quiet(ctx, "strict")
    n.service(AddTwoInts, "svc", add)
    var message = ""
    try { n.client(Trigger, "svc") } catch e: TypeMismatchError { message = e.message }
    assert_true(message.contains("service /svc already has type example_interfaces/srv/AddTwoInts"))
    assert_throws(
        QoSIncompatibleError,
        || n.client(AddTwoInts, "svc", qos: QoS(10, reliability: Reliability.BEST_EFFORT))
    )
    ctx.shutdown()
}

fn test_two_servers_client_keeps_first_reply() -> void {
    let ctx = fresh()
    let n = quiet(ctx, "dup")
    var hits = 0
    for _ in 0..2 {
        n.service(AddTwoInts, "twice", fn(req: any, resp: any) -> any {
            hits += 1
            resp.sum = hits
            return resp
        })
    }
    let cli = n.client(AddTwoInts, "twice")
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(n)
    assert_eq(cli.call(AddTwoInts.Request(), 1.0).sum, 1)
    ex.spin_all()
    assert_eq(hits, 2)
    assert_eq(cli.pending_count(), 0)
    ctx.shutdown()
}

fn test_introspection_publishes_service_events() -> void {
    let ctx = fresh()
    let n = quiet(ctx, "intro")
    let srv = n.service(AddTwoInts, "add", add)
    let cli = n.client(AddTwoInts, "add")
    var events: list[AddTwoInts_Event] = []
    n.subscribe(AddTwoInts_Event, "/add/_service_event", |e| events.push(e), qos: 100)
    srv.configure_introspection(n.get_clock(), QoS(100), ServiceIntrospectionState.CONTENTS)
    cli.configure_introspection(n.get_clock(), QoS(100), ServiceIntrospectionState.METADATA)
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(n)
    cli.call(AddTwoInts.Request(a: 1, b: 2), 1.0)
    ex.spin_all()
    let kinds = events.map(|e| e.info.event_type)
    assert_eq(
        kinds,
        [
            ServiceEventInfo.REQUEST_SENT,
            ServiceEventInfo.REQUEST_RECEIVED,
            ServiceEventInfo.RESPONSE_SENT,
            ServiceEventInfo.RESPONSE_RECEIVED,
        ]
    )
    for e in events {
        assert_eq(e.info.client_gid, cli.gid)
        assert_eq(e.info.sequence_number, 1)
        let mine = e.info.event_type == ServiceEventInfo.REQUEST_SENT or
            e.info.event_type == ServiceEventInfo.RESPONSE_RECEIVED
        if mine { assert_eq(e.request.len() + e.response.len(), 0) }
    }
    let received = events.filter(|e| e.info.event_type == ServiceEventInfo.REQUEST_RECEIVED)[0]
    assert_eq(received.request[0].b, 2)
    let sent = events.filter(|e| e.info.event_type == ServiceEventInfo.RESPONSE_SENT)[0]
    assert_eq(sent.response[0].sum, 3)
    srv.configure_introspection(n.get_clock(), QoS(100), ServiceIntrospectionState.OFF)
    assert_eq(srv.introspection, null)
    ctx.shutdown()
}

fn test_destroyed_service_leaves_the_graph() -> void {
    let ctx = fresh()
    let n = quiet(ctx, "gone")
    let s = n.service(AddTwoInts, "add", add)
    let c = n.client(AddTwoInts, "add")
    assert_true(c.service_is_ready())
    n.destroy_service(s)
    assert_false(c.service_is_ready())
    assert_eq(n.count_services("add"), 0)
    n.destroy_node()
    assert_eq(n.count_clients("add"), 0)
    ctx.shutdown()
}

fn adder_isolate(ctx: Context) -> int {
    ros.init(context: ctx)
    let n = Node("remote_adder", enable_rosout: false)
    n.service(AddTwoInts, "remote_add", add)
    ros.run(n)
    return 1
}

fn test_cross_isolate_service() -> void {
    let ctx = Context(args: [])
    let ex = MultiThreadedExecutor(context: ctx)
    ex.add_isolate(adder_isolate, name: "adder")
    let n = quiet(ctx, "remote_caller")
    ex.add_node(n)
    let cli = n.client(AddTwoInts, "remote_add")
    assert_true(cli.wait_for_service(5.0))
    for i in 0..20 { assert_eq(cli.call(AddTwoInts.Request(a: i, b: i), 5.0).sum, 2 * i) }
    var got: list[int] = []
    for i in 0..5 {
        cli.call_async(AddTwoInts.Request(a: i, b: 1)).add_done_callback(
            |f| got.push(f.result().sum)
        )
    }
    let t0 = monotonic_ns()
    while got.len() < 5 and monotonic_ns() - t0 < 5_000_000_000 { ex.spin_once(0.05) }
    assert_eq(sorted(got), [1, 2, 3, 4, 5])
    ctx.shutdown()
    assert_eq(ex.join(), [1])
}

fn test_generic_client_and_service_by_type_name() -> void {
    let ctx = fresh()
    let n = quiet(ctx, "generic")
    n.create_generic_service("example_interfaces/srv/AddTwoInts", "gadd", add)
    let cli = n.create_generic_client("example_interfaces/srv/AddTwoInts", "gadd")
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(n)
    assert_eq(cli.call(AddTwoInts.Request(a: 4, b: 5), 1.0).sum, 9)
    assert_throws(KeyError, || n.create_generic_client("nope/srv/Missing", "x"))
    ctx.shutdown()
}

fn test_burst_beyond_depth_is_not_lost() -> void {
    let ctx = fresh()
    let n = quiet(ctx, "burst")
    n.service(AddTwoInts, "add", add)
    let cli = n.client(AddTwoInts, "add")
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(n)
    var fs: list[Future] = []
    for i in 0..25 { fs.push(cli.call_async(AddTwoInts.Request(a: i, b: 1))) }
    fs[3].cancel()
    ex.spin_all()
    var sums: list[int] = []
    for f in fs { if f.done() and not f.cancelled() { sums.push(f.result().sum) } }
    var want: list[int] = []
    for x in 1..26 { if x != 4 { want.push(x) } }
    assert_eq(sums, want)
    assert_eq(cli.pending_count(), 0)
    ctx.shutdown()
}

fn test_same_isolate_call_takes_one_pass_and_keeps_headers_and_counters() -> void {
    let ctx = fresh()
    let n = quiet(ctx, "fast")
    var headers: list[RequestHeader] = []
    n.service(AddTwoInts, "fast_add", fn(h: RequestHeader, req: any, resp: any) -> any {
        headers.push(h)
        resp.sum = req.a + req.b
        return resp
    }, with_header: true)
    let cli = n.client(AddTwoInts, "fast_add")
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(n)
    ex.spin_all()
    var order: list[str] = []
    for i in 0..3 {
        let f = cli.call_async(AddTwoInts.Request(a: i, b: 10))
        f.add_done_callback(fn(fu: Future) -> void { order.push(f"done {fu.result().sum}") })
        assert_true(ex.spin_once(1.0))
        assert_true(f.done(), "a same-isolate call completes in the server's pass")
    }
    assert_eq(order, ["done 10", "done 11", "done 12"])
    assert_eq(headers.map(|h| h.sequence_number), [1, 2, 3])
    for h in headers { assert_eq(h.writer_guid, cli.gid) }
    let links = cli.request_pub.link_stats()
    assert_eq(links.len(), 1)
    assert_eq(links[0].transport, "same-isolate")
    assert_eq(links[0].sent, 3)
    assert_eq(cli.request_pub.get_publish_count(), 3)
    assert_eq(cli.pending_count(), 0)
    ctx.shutdown()
}

fn test_held_requests_and_a_late_server_use_the_direct_path() -> void {
    let ctx = fresh()
    let n = quiet(ctx, "late")
    let cli = n.client(AddTwoInts, "late_add")
    let early = cli.call_async(AddTwoInts.Request(a: 1, b: 1))
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(n)
    ex.spin_some()
    assert_false(early.done())
    n.service(AddTwoInts, "late_add", add)
    assert_true(ex.spin_until_future_complete(early, 1.0))
    assert_eq(early.result().sum, 2)
    var burst: list[Future] = []
    for i in 0..25 { burst.push(cli.call_async(AddTwoInts.Request(a: i, b: 0))) }
    ex.spin_until_future_complete(burst[24], 2.0)
    var sums: list[int] = []
    for f in burst { sums.push(f.result().sum) }
    var want: list[int] = []
    for i in 0..25 { want.push(i) }
    assert_eq(sums, want)
    ctx.shutdown()
}

fn test_lean_frames_round_trip_and_ignore_other_clients() -> void {
    let ctx = fresh()
    let n = quiet(ctx, "framer")
    let cli = n.client(AddTwoInts, "framed_add")
    let other = n.client(AddTwoInts, "framed_add")
    let frame = ServiceFrame(2, cli.gid, 9, 1234, AddTwoInts.Response(sum: 42))
    let raw = frame.to_native()
    assert_eq(raw[0], 0xEE)
    let back = cli.reply_sub.framed(raw)
    assert_eq(back.kind, 2)
    assert_eq(back.gid, cli.gid)
    assert_eq(back.seq, 9)
    assert_eq(back.stamp, 1234)
    assert_eq(back.body.sum, 42)
    let f = cli.call_async(AddTwoInts.Request(a: 1, b: 2))
    let reply = ServiceFrame(2, cli.gid, 1, 5, AddTwoInts.Response(sum: 3)).to_native()
    let entry: list[any] = [0, cli.reply_sub.id, reply, 0, 0, 1, 1, 0, null, 0]
    assert_true(other.reply_sub.intercept(entry), "another client's reply is consumed and ignored")
    assert_false(f.done())
    assert_true(cli.reply_sub.intercept(entry))
    assert_true(f.done())
    assert_eq(f.result().sum, 3)
    assert_false(cli.reply_sub.intercept([0, 0, bytes([1, 2, 3]), 0, 0, 1, 1, 0, null, 0]))
    ctx.shutdown()
}
