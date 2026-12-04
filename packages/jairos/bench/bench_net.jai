#: Network latency and throughput, one message in flight, between two simulated hosts on loopback or with a pong on another machine.
#:     ./jaithon run packages/jairos/bench/bench_net.jai [-- --quick] [-- --only KIND SIZE]
import jairos as ros
from jairos import Context, Node, QoS, SingleThreadedExecutor, NetConfig
from jairos.msg.geometry_msgs import Twist, Vector3
from jairos.msg.std_msgs import UInt8MultiArray, MultiArrayLayout, MultiArrayDimension, Header, Int64
from jairos.msg.sensor_msgs import Image
from jairos.msg.builtin_interfaces import Time
from jairos.host import registry_name
from std.io import Path, read_file, write_file
from std.net import UdpSocket
from std.os import argv, exe_path, pid, spawn, temp_dir, env, environ
from std.shm import SharedMemory
from std.time import monotonic_ns

const DOMAIN: int = 63
const WARM: int = 100
let REMOTE = env("JAIROS_BENCH_REMOTE") ?? ""
let LOCAL_IP = env("JAIROS_BENCH_LOCAL_IP") ?? "127.0.0.1"
let REMOTE_IP = env("JAIROS_BENCH_REMOTE_IP") ?? "127.0.0.1"
let MTU = (env("JAIROS_NET_MTU") ?? "1400").to_int() ?? 1400

fn type_of_kind(kind: str) -> any {
    if kind == "twist" { return Twist }
    if kind == "image" { return Image }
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
    return msg.layout.dim[0].label.to_int() ?? 0
}

fn warmup(n: int) -> int { return min(WARM, max(5, n // 2)) }

fn pct(sorted_ns: list[int], p: float) -> float {
    var i = int(float(sorted_ns.len()) * p)
    if i >= sorted_ns.len() { i = sorted_ns.len() - 1 }
    return float(sorted_ns[i]) / 1000.0
}

fn free_port() -> int {
    let s = UdpSocket()
    s.bind("127.0.0.1", 0)
    let p = s.local_addr()[1]
    s.close()
    return p
}

fn pong(kind: str, size: int, n: int, report: str) -> int {
    let ctx = Context(args: [], domain_id: DOMAIN)
    let node = Node("bench_net_pong", context: ctx, enable_rosout: false)
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(node)
    let echo = report == "-"
    let ack = node.publisher(Int64, "bench_net_ack", qos: QoS(depth: 10))
    let back = node.publisher(type_of_kind(kind), "bench_net_pong", qos: QoS(depth: 10))
    var lat: list[int] = []
    var seen = 0
    node.subscribe(type_of_kind(kind), "bench_net_ping", fn(m: any) -> void {
        seen += 1
        if echo {
            back.publish(m)
        } else {
            lat.push(monotonic_ns() - read_stamp(kind, m))
            ack.publish(Int64(data: seen))
        }
    }, qos: QoS(depth: 10))
    let deadline = monotonic_ns() + 600_000_000_000
    while seen < warmup(n) + n and monotonic_ns() < deadline { ex.spin_once(0.1) }
    if echo { let _acked = back.wait_for_all_acked(ros.sec(10.0)) }
    if not echo {
        let tail = sorted(lat.slice(warmup(n), lat.len()))
        write_file(report, f"{pct(tail, 0.5)} {pct(tail, 0.99)} {pct(tail, 0.999)}\n")
    }
    ex.spin_once(0.3)
    ctx.shutdown()
    return 0
}

fn ping(kind: str, size: int, n: int) -> list[float] {
    let report = f"{temp_dir()}/jairos_bench_net_{pid()}.txt"
    if Path(report).exists() { Path(report).remove() }
    let echo = REMOTE != ""
    var port_a = 7700 + 2 * DOMAIN
    var port_b = port_a
    var tag = ""
    var child: any = null
    if echo {
        let at = REMOTE.find(":")
        let home = env("HOME") ?? ""
        let line = f"cd {REMOTE.slice(at + 1, REMOTE.len())} && JAIROS_NET={REMOTE_IP} JAIROS_PEERS={LOCAL_IP} JAIROS_NET_MULTICAST=0 JAIROS_NET_MTU={MTU} ./jaithon run packages/jairos/bench/bench_net.jai pong {kind} {size} {n} -"
        child = spawn(
            [
                "ssh",
                "-o",
                "IdentityAgent=none",
                "-i",
                f"{home}/.ssh/id_ed25519",
                "-o",
                "BatchMode=yes",
                REMOTE.slice(0, at),
                line,
            ]
        )
    } else {
        port_a = free_port()
        port_b = free_port()
        tag = f"bp{pid() % 100000}"
        var e = environ()
        e["JAIROS_NET"] = "127.0.0.1"
        e["JAIROS_DISCOVERY_PORT"] = f"{port_b}"
        e["JAIROS_PEERS"] = f"127.0.0.1:{port_a}"
        e["JAIROS_NET_MULTICAST"] = "0"
        e["JAIROS_HOST_TAG"] = f"bq{pid() % 100000}"
        child = spawn(
            [exe_path(), "run", argv()[0], "pong", kind, f"{size}", f"{n}", report],
            environment: e
        )
    }
    child.close_stdin()
    let cfg = NetConfig(
        address: LOCAL_IP,
        port: port_a,
        peers: [f"{REMOTE_IP}:{port_b}"],
        tag: tag,
        mtu: MTU
    )
    let ctx = Context(args: [], domain_id: DOMAIN, net: cfg)
    let node = Node("bench_net_ping", context: ctx, enable_rosout: false)
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(node)
    var acked = 0
    var rtts: list[int] = []
    node.subscribe(Int64, "bench_net_ack", fn(m: any) -> void {
        acked = m.data
    }, qos: QoS(depth: 10))
    node.subscribe(type_of_kind(kind), "bench_net_pong", fn(m: any) -> void {
        rtts.push(monotonic_ns() - read_stamp(kind, m))
        acked += 1
    }, qos: QoS(depth: 10))
    let p = node.publisher(type_of_kind(kind), "bench_net_ping", qos: QoS(depth: 10))
    let msg = make(kind, size)
    let back = if echo { "bench_net_pong" } else { "bench_net_ack" }
    let deadline = monotonic_ns() + 60_000_000_000
    while (p.get_subscription_count() == 0 or node.count_publishers(back) == 0) and
        monotonic_ns() < deadline {
        ex.spin_once(0.01)
    }
    var start = 0
    for i in 0..warmup(n) + n {
        if i == warmup(n) { start = monotonic_ns() }
        stamp(kind, msg, monotonic_ns())
        p.publish(msg)
        let sent_at = monotonic_ns()
        while acked <= i and monotonic_ns() - sent_at < 30_000_000_000 { ex.spin_once(1.0) }
        if acked <= i { throw RuntimeError(f"no answer to message {i} within 30 s") }
    }
    let rate = float(n) / (float(monotonic_ns() - start) / 1e9)
    child.wait()
    var out: list[float] = []
    if echo {
        let tail = sorted(rtts.slice(warmup(n), rtts.len()).map(|r| r // 2))
        out = [pct(tail, 0.5), pct(tail, 0.99), pct(tail, 0.999), rate]
    } else {
        let parts = read_file(report).strip().split(" ")
        Path(report).remove()
        out = [
            parts[0].to_float() ?? 0.0,
            parts[1].to_float() ?? 0.0,
            parts[2].to_float() ?? 0.0,
            rate,
        ]
        for t in [tag, f"bq{pid() % 100000}"] {
            let name = registry_name(DOMAIN, t)
            if SharedMemory.exists(name) { SharedMemory.unlink(name) }
        }
    }
    ctx.shutdown()
    return out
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
        ("Twist 64 B", "twist", 64, 3000),
        ("bytes 1 KB", "bytes", 1024, 3000),
        ("bytes 64 KB", "bytes", 65536, 1000),
        ("bytes 1 MB", "bytes", 1048576, 200),
        ("Image 1 MB", "image", 1048576, 200),
    ]
    for i in 0..args.len() - 2 {
        if args[i] == "--only" {
            let kind = args[i + 1]
            let size = args[i + 2].to_int() ?? 0
            cases = cases.filter(|c| c[1] == kind and c[2] == size)
        }
    }
    let path = if REMOTE != "" { "jaiROS network (RTT/2)" } else { "jaiROS UDP loopback" }
    print("| path | message | p50 us | p99 us | p99.9 us | msg/s |")
    print("|---|---|---|---|---|---|")
    for c in cases {
        let r = ping(c[1], c[2], c[3] // scale)
        let rate = if r[3] < 100.0 { fmt(r[3]) } else { str(int(r[3])) }
        print(f"| {path} | {c[0]} | {fmt(r[0])} | {fmt(r[1])} | {fmt(r[2])} | {rate} |")
    }
    return 0
}
