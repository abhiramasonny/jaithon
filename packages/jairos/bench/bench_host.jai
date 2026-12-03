#: Inter-process latency (p50/p99/p99.9, one way) and throughput over the same-host transport, with
#: the method of bench/ros2/bench_rclcpp_ipc.cpp: one message in flight, acked on a second topic.
#:     ./jaithon run packages/jairos/bench/bench_host.jai [-- --quick] [-- --only KIND SIZE]
import jairos as ros
from jairos import Context, Node, QoS, SingleThreadedExecutor
from jairos.msg.geometry_msgs import Twist, Vector3
from jairos.msg.std_msgs import UInt8MultiArray, MultiArrayLayout, MultiArrayDimension, Header, Float64, Int64
from jairos.msg.sensor_msgs import Image
from jairos.msg.builtin_interfaces import Time
from std.io import Path, read_file, write_file
from std.os import argv, exe_path, pid, spawn, temp_dir
from std.time import monotonic_ns

const DOMAIN: int = 61
const WARM: int = 200

fn type_of_kind(kind: str) -> any {
    if kind == "twist" { return Twist }
    if kind == "image" { return Image }
    if kind == "loan" { return Float64 }
    return UInt8MultiArray
}

fn make(kind: str, size: int) -> any {
    if kind == "twist" { return Twist(Vector3(1.0, 2.0, 3.0), Vector3(0.1, 0.2, 0.3)) }
    let data = __prim__.bytes_new([7] * size)
    if kind == "image" { return Image(Header(), size // 2048, 512, "rgba8", 0, 2048, data) }
    return UInt8MultiArray(MultiArrayLayout([MultiArrayDimension("0", size, size)], 0), data)
}

fn stamp(kind: str, msg: any, t: int) -> void {
    if kind == "twist" {
        msg.linear.x = float(t)
    } elif kind == "image" {
        msg.header.stamp = Time(t // 1_000_000_000, t % 1_000_000_000)
    } else {
        msg.layout.dim[0].label = str(t)
    }
}

fn read_stamp(kind: str, msg: any) -> int {
    if kind == "twist" { return int(msg.linear.x) }
    if kind == "image" { return msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec }
    if kind == "loan" { return int(msg.f64(0, 1)[0]) }
    return msg.layout.dim[0].label.to_int() ?? 0
}

fn pct(sorted_ns: list[int], p: float) -> float {
    var i = int(float(sorted_ns.len()) * p)
    if i >= sorted_ns.len() { i = sorted_ns.len() - 1 }
    return float(sorted_ns[i]) / 1000.0
}

fn pong(kind: str, size: int, n: int, report: str) -> int {
    let ctx = Context(args: [], domain_id: DOMAIN, host: true)
    let node = Node("bench_pong", context: ctx, enable_rosout: false)
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(node)
    let ack = node.publisher(Int64, "bench_pong", qos: QoS(depth: 10))
    var lat: list[int] = []
    var seen = 0
    let s = node.subscribe(type_of_kind(kind), "bench_ping", fn(m: any) -> void {
        lat.push(monotonic_ns() - read_stamp(kind, m))
        seen += 1
        ack.publish(Int64(data: seen))
    }, qos: QoS(depth: 10))
    if kind == "loan" { s.receive_loans() }
    let deadline = monotonic_ns() + 600_000_000_000
    while seen < WARM + n and monotonic_ns() < deadline { ex.spin_once(0.1) }
    let tail = sorted(lat.slice(WARM, lat.len()))
    write_file(report, f"{pct(tail, 0.5)} {pct(tail, 0.99)} {pct(tail, 0.999)}\n")
    ex.spin_once(0.2)
    ctx.shutdown()
    return 0
}

fn ping(kind: str, size: int, n: int) -> list[float] {
    let report = f"{temp_dir()}/jairos_bench_{pid()}.txt"
    if Path(report).exists() { Path(report).remove() }
    let child = spawn([exe_path(), "run", argv()[0], "pong", kind, f"{size}", f"{n}", report])
    child.close_stdin()
    let ctx = Context(args: [], domain_id: DOMAIN, host: true)
    let node = Node("bench_ping", context: ctx, enable_rosout: false)
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(node)
    var acked = 0
    node.subscribe(Int64, "bench_pong", fn(m: any) -> void { acked = m.data }, qos: QoS(depth: 10))
    let p = node.publisher(type_of_kind(kind), "bench_ping", qos: QoS(depth: 10))
    let msg = if kind == "loan" { null } else { make(kind, size) }
    let deadline = monotonic_ns() + 30_000_000_000
    while (p.get_subscription_count() == 0 or node.count_publishers("bench_pong") == 0) and
        monotonic_ns() < deadline {
        ex.spin_once(0.01)
    }
    var start = 0
    for i in 0..WARM + n {
        if i == WARM { start = monotonic_ns() }
        if kind == "loan" {
            let loan = p.loan_slot(size)
            loan.f64(0, 1)[0] = float(monotonic_ns())
            loan.length = size
            p.publish(loan)
        } else {
            stamp(kind, msg, monotonic_ns())
            p.publish(msg)
        }
        while acked <= i { ex.spin_once(1.0) }
    }
    let rate = float(n) / (float(monotonic_ns() - start) / 1e9)
    child.wait()
    let parts = read_file(report).strip().split(" ")
    Path(report).remove()
    ctx.shutdown()
    return [
        parts[0].to_float() ?? 0.0,
        parts[1].to_float() ?? 0.0,
        parts[2].to_float() ?? 0.0,
        rate,
    ]
}

fn fmt(x: float) -> str {
    let r = float(int(x * 10.0 + 0.5)) / 10.0
    return str(r)
}

fn main() -> int {
    let args = argv()
    if args.len() >= 6 and args[1] == "pong" {
        return pong(args[2], args[3].to_int() ?? 0, args[4].to_int() ?? 0, args[5])
    }
    let quick = args.contains("--quick")
    let scale = if quick { 10 } else { 1 }
    var cases: list[(str, str, int, int)] = [
        ("Twist 64 B", "twist", 64, 5000),
        ("bytes 1 KB", "bytes", 1024, 5000),
        ("bytes 64 KB", "bytes", 65536, 3000),
        ("bytes 1 MB", "bytes", 1048576, 1000),
        ("bytes 4 MB", "bytes", 4194304, 500),
        ("Image 1 MB", "image", 1048576, 1000),
        ("Image 4 MB", "image", 4194304, 500),
        ("loan 64 B", "loan", 64, 5000),
        ("loan 1 KB", "loan", 1024, 5000),
        ("loan 64 KB", "loan", 65536, 3000),
        ("loan 1 MB", "loan", 1048576, 1000),
        ("loan 4 MB", "loan", 4194304, 500),
    ]
    for i in 0..args.len() - 2 {
        if args[i] == "--only" {
            let kind = args[i + 1]
            let size = args[i + 2].to_int() ?? 0
            cases = cases.filter(|c| c[1] == kind and c[2] == size)
        }
    }
    print("| path | message | p50 us | p99 us | p99.9 us | msg/s |")
    print("|---|---|---|---|---|---|")
    for c in cases {
        let r = ping(c[1], c[2], c[3] // scale)
        print(
            f"| jaiROS inter-process | {c[0]} | {fmt(r[0])} | {fmt(r[1])} | {fmt(r[2])} | {int(r[3])} |"
        )
    }
    return 0
}
