#: Publish-to-callback latency (p50/p99/p99.9) and throughput, in one isolate and across isolates.
#:     ./jaithon run packages/jairos/bench/bench_pubsub.jai [-- --quick]
import jairos as ros
from jairos import Context, Node, QoS, History, SingleThreadedExecutor
from jairos.msg.geometry_msgs import Twist, Vector3
from jairos.msg.std_msgs import UInt8MultiArray, Header
from jairos.msg.sensor_msgs import Image
from std.isolate import Atomic, is_main
from std.os import argv
from std.time import monotonic_ns

fn make(kind: str, size: int) -> any {
    if kind == "twist" { return Twist(Vector3(1.0, 2.0, 3.0), Vector3(0.1, 0.2, 0.3)) }
    let data = __prim__.bytes_new([7] * size)
    if kind == "image" { return Image(Header(), 512, size // 2048, "rgba8", 0, 2048, data) }
    return UInt8MultiArray(data: data)
}

fn type_of_kind(kind: str) -> any {
    if kind == "twist" { return Twist }
    if kind == "image" { return Image }
    return UInt8MultiArray
}

@compile
fn mean_of(xs: list[int]) -> float {
    var total: float = 0.0
    for x in xs { total += float(x) }
    return total / float(xs.len())
}

fn pct(sorted_ns: list[int], p: float) -> float {
    var i = int(float(sorted_ns.len()) * p)
    if i >= sorted_ns.len() { i = sorted_ns.len() - 1 }
    return float(sorted_ns[i]) / 1000.0
}

fn summary(lat: list[int]) -> list[float] {
    let s = sorted(lat)
    return [pct(s, 0.5), pct(s, 0.99), pct(s, 0.999), mean_of(lat) / 1000.0]
}

fn intra(kind: str, size: int, n: int) -> list[float] {
    let ctx = Context(args: [])
    let node = Node("bench_intra", context: ctx, enable_rosout: false)
    let cls = type_of_kind(kind)
    var lat: list[int] = []
    var t0 = 0
    var received = 0
    node.subscribe(cls, "intra", fn(m: any) -> void {
        lat.push(monotonic_ns() - t0)
        received += 1
    }, qos: QoS(depth: 1000, history: History.KEEP_ALL))
    let p = node.publisher(cls, "intra")
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(node)
    let msg = make(kind, size)
    for _w in 0..50 {
        t0 = monotonic_ns()
        p.publish(msg)
        ex.spin_once(0)
    }
    lat = []
    for _i in 0..n {
        t0 = monotonic_ns()
        p.publish(msg)
        ex.spin_once(0)
    }
    let out = summary(lat)
    received = 0
    let start = monotonic_ns()
    for _i in 0..n {
        p.publish(msg)
        ex.spin_once(0)
    }
    let secs = float(monotonic_ns() - start) / 1e9
    out.push(float(received) / secs)
    ctx.shutdown()
    return out
}

fn sink_isolate(ctx: Context, kind: str, n: int, stamp: Atomic, done: Atomic) -> list[int] {
    ros.init(context: ctx)
    let node = Node("bench_sink", enable_rosout: false)
    var lat: list[int] = []
    node.subscribe(type_of_kind(kind), "cross", fn(m: any) -> void {
        lat.push(monotonic_ns() - stamp.load())
        done.add(1)
    }, qos: QoS(depth: 64, history: History.KEEP_ALL))
    let ex = SingleThreadedExecutor()
    ex.add_node(node)
    while ctx.ok() and done.load() < n { ex.spin_once(0.05) }
    return lat
}

fn cross(kind: str, size: int, n: int) -> list[float] {
    let ctx = Context(args: [])
    let node = Node("bench_source", context: ctx, enable_rosout: false)
    let cls = type_of_kind(kind)
    let p = node.publisher(cls, "cross")
    let msg = make(kind, size)
    let warm = 20
    let stamp = Atomic(0)
    let done = Atomic(0)
    let ex = ros.MultiThreadedExecutor(context: ctx)
    let w = ex.add_isolate(sink_isolate, [kind, warm + 2 * n, stamp, done], name: "sink")
    while p.get_subscription_count() == 0 { node.wait_for_graph_change(timeout: 0.1) }
    for i in 0..warm + n {
        stamp.store(monotonic_ns())
        p.publish(msg)
        while done.load() <= i { }
    }
    let start = monotonic_ns()
    for _i in 0..n { p.publish(msg) }
    while done.load() < warm + 2 * n { }
    let secs = float(monotonic_ns() - start) / 1e9
    let lat: list[int] = w.join()
    let out = summary(lat.slice(warm, warm + n))
    out.push(float(n) / secs)
    ctx.shutdown()
    return out
}

fn fmt(x: float) -> str {
    let r = float(int(x * 10.0 + 0.5)) / 10.0
    return str(r)
}

fn row(path: str, label: str, size: int, r: list[float]) -> void {
    let mbs = r[4] * float(size) / 1e6
    print(
        f"| {path} | {label} | {fmt(r[0])} | {fmt(r[1])} | {fmt(r[2])} | {int(r[4])} | {fmt(mbs)} |"
    )
}

if is_main() {
    let quick = argv().contains("--quick")
    let scale = if quick { 10 } else { 1 }
    let cases: list[(str, str, int, int)] = [
        ("Twist 64 B", "twist", 48, 5000),
        ("bytes 1 KB", "bytes", 1024, 5000),
        ("bytes 64 KB", "bytes", 65536, 2000),
        ("bytes 1 MB", "bytes", 1048576, 300),
        ("Image 1 MB", "image", 1048576, 300),
    ]
    print("| path | message | p50 us | p99 us | p99.9 us | msg/s | MB/s |")
    print("|---|---|---|---|---|---|---|")
    for c in cases { row("same isolate", c[0], c[2], intra(c[1], c[2], c[3] // scale)) }
    for c in cases { row("cross isolate", c[0], c[2], cross(c[1], c[2], c[3] // scale)) }
}
