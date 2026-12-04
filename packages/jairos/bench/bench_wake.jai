#: Cross-isolate wake-up tails: a service and a topic ping-pong between two spawned isolates at a chosen
#: priority. `./jaithon run packages/jairos/bench/bench_wake.jai -- [normal|high|realtime]`; spin caps via
#: JAIROS_SPIN_MAX_NS / JAIROS_SPIN_START_NS. `bench/ros2/run_wake_compare.sh` interleaves it with rclcpp.
import jairos as ros
from jairos import Context, Node, QoS, SingleThreadedExecutor, MultiThreadedExecutor
from jairos.msg.example_interfaces import AddTwoInts
from jairos.msg.std_msgs import Int64
from std.isolate import is_main, Priority
from std.os import argv
from std.time import monotonic_ns

const CALLS: int = 20000

fn add(req: any, resp: any) -> any {
    resp.sum = req.a + req.b
    return resp
}

fn server(ctx: Context) -> int {
    ros.init(context: ctx)
    let n = Node("wake_server", enable_rosout: false)
    n.service(AddTwoInts, "wake_add", add)
    let p = n.publisher(Int64, "wake_pong", qos: QoS(10))
    n.subscribe(Int64, "wake_ping", fn(m: any) -> void { p.publish(m) }, qos: QoS(10))
    ros.run(n)
    return 0
}

fn stats(lat: list[int]) -> list[float] {
    let s = sorted(lat)
    var slow = 0
    for x in s { if x > 50_000 { slow += 1 } }
    let at = fn(q: float) -> float {
        return float(s[min(s.len() - 1, int(float(s.len()) * q))]) / 1000.0
    }
    return [at(0.5), at(0.99), at(0.999), float(slow)]
}

fn client(ctx: Context) -> list[list[float]] {
    ros.init(context: ctx)
    let n = Node("wake_client", enable_rosout: false)
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(n)
    let cli = n.client(AddTwoInts, "wake_add")
    cli.wait_for_service(10.0)
    var got = 0
    n.subscribe(Int64, "wake_pong", fn(m: any) -> void { got += 1 }, qos: QoS(10))
    let p = n.publisher(Int64, "wake_ping", qos: QoS(10))
    while p.get_subscription_count() == 0 or n.count_publishers("wake_pong") == 0 {
        ex.spin_once(0.01)
    }
    let req = AddTwoInts.Request(a: 1, b: 2)
    for _w in 0..1000 { ex.spin_until_future_complete(cli.call_async(req), 5.0) }
    var call_lat: list[int] = []
    for _i in 0..CALLS {
        let t0 = monotonic_ns()
        let f = cli.call_async(req)
        while not f.done() { ex.spin_once(1.0) }
        call_lat.push(monotonic_ns() - t0)
    }
    let msg = Int64(data: 1)
    var topic_lat: list[int] = []
    for i in 0..CALLS {
        let t0 = monotonic_ns()
        p.publish(msg)
        while got <= i { ex.spin_once(1.0) }
        topic_lat.push(monotonic_ns() - t0)
    }
    return [stats(call_lat), stats(topic_lat)]
}

fn main() -> int {
    let args = argv()
    let name = if args.len() > 1 { args[args.len() - 1] } else { "normal" }
    let priority = if name == "high" {
        Priority.HIGH
    } elif name == "realtime" {
        Priority.REALTIME
    } else {
        Priority.NORMAL
    }
    let ctx = Context(args: [])
    let ex = MultiThreadedExecutor(context: ctx)
    ex.add_isolate(server, name: "wake_server", priority: priority)
    let c = ex.add_isolate(client, name: "wake_client", priority: priority)
    let (done, result) = c.join_timeout(600_000)
    ctx.shutdown()
    ex.join(20.0)
    if not done { throw RuntimeError("the client isolate did not finish") }
    let caps = f"spin max {(__prim__.os_env().get("JAIROS_SPIN_MAX_NS") ?? "200000")} start {(__prim__.os_env().get("JAIROS_SPIN_START_NS") ?? "20000")}"
    for (label, r) in [("service round trip", result[0]), ("topic round trip", result[1])] {
        print(
            f"| jaiROS cross isolate {name} {caps} | {label} | {r[0]:.1f} | {r[1]:.1f} | {r[2]:.1f} | {int(r[3])} slow > 50 us of {CALLS} |"
        )
    }
    return 0
}
