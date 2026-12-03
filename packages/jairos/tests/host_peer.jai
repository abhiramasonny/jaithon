#: The other process in test_host.jai: `jaithon run host_peer.jai ROLE DOMAIN PREFIX N REPORT` runs
#: one role and writes what it saw to the file REPORT, one `key value` line each.
import jairos as ros
from jairos import Context, Node, QoS, Durability, History, SingleThreadedExecutor
from jairos.msg.std_msgs import String, Int32, Empty
from jairos.msg.geometry_msgs import Twist
from std.io import write_file
from std.os import argv
from std.time import monotonic_ns

var _lines: list[str] = []
var _report = ""

fn say(key: str, value: any) -> void {
    _lines.push(f"{key} {value}")
    write_file(_report, "\n".join(_lines) + "\n")
}

fn main() -> int {
    let args = argv()
    let role = args[1]
    let domain = args[2].to_int() ?? 0
    let prefix = args[3]
    let n = args[4].to_int() ?? 0
    _report = args[5]
    say("start", monotonic_ns())
    let ctx = Context(args: [], domain_id: domain, host: true)
    let node = Node(f"peer_{role}", context: ctx, enable_rosout: false)
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(node)
    var quit = false
    node.subscribe(Empty, prefix + "/quit", fn(_m: any) -> void {
        quit = true
    }, qos: QoS(depth: 10))
    let deadline = monotonic_ns() + 20_000_000_000
    if role == "listener" {
        var got: list[str] = []
        let before = monotonic_ns()
        node.subscribe(String, prefix + "/chatter", |m| got.push(m.data), qos: QoS(depth: 100))
        say("before", before)
        while not quit and got.len() < n and monotonic_ns() < deadline { ex.spin_once(0.05) }
        say("count", got.len())
        let last = if got.len() > 0 { got[got.len() - 1] } else { "-" }
        say("last", last.slice(0, min(last.len(), 12)))
        say("lastlen", last.len())
        while not quit and monotonic_ns() < deadline { ex.spin_once(0.05) }
    } elif role == "best_effort_pub" {
        var incompatible = 0
        let p = node.publisher(Int32, prefix + "/qos", qos: QoS.sensor_data(), on_incompatible_qos: fn(st: any) -> void {
            incompatible = st.total_count
        })
        say("ready", p.get_topic_name())
        while not quit and incompatible == 0 and monotonic_ns() < deadline { ex.spin_once(0.05) }
        say("incompatible", incompatible)
        while not quit and monotonic_ns() < deadline { ex.spin_once(0.05) }
    } elif role == "latched_pub" {
        let p = node.publisher(
            Int32,
            prefix + "/latched",
            qos: QoS(depth: 5, durability: Durability.TRANSIENT_LOCAL)
        )
        for i in 0..n { p.publish(Int32(data: i)) }
        say("ready", n)
        while not quit and monotonic_ns() < deadline { ex.spin_once(0.05) }
    } elif role == "spinning_pub" {
        let p = node.publisher(Int32, prefix + "/alive", qos: QoS(depth: 10))
        say("ready", p.get_topic_name())
        while not quit and monotonic_ns() < deadline {
            p.publish(Int32(data: 1))
            ex.spin_once(0.01)
        }
    } elif role == "stalled_sub" {
        let q = if n == 1 { QoS(depth: 64, history: History.KEEP_ALL) } else { QoS(depth: 5) }
        let s = node.subscribe(Int32, prefix + "/stall", |m| null, qos: q)
        while ctx.runtime().port.attached(s.id) < 1 and monotonic_ns() < deadline {
            ex.spin_once(0.01)
        }
        say("ready", 1)
        __prim__.sleep(3.0)
    } elif role == "loan_listener" {
        var lines: list[str] = []
        let s = node.subscribe(Twist, prefix + "/loan", fn(m: any) -> void {
            let v = m.f64(0, 6)
            lines.push(f"{m.address()} {v[0]} {v[5]}")
        }, qos: QoS(depth: 10))
        s.receive_loans()
        while not quit and lines.len() < n and monotonic_ns() < deadline { ex.spin_once(0.05) }
        for l in lines { say("loan", l) }
        let stats = ctx.runtime().port.reader_stats(s.id)
        say("copied", stats[0])
        say("loans", stats[1])
    }
    say("done", role)
    ctx.shutdown()
    return 0
}
