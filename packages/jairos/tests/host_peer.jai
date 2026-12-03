#: The other process in test_host.jai: `jaithon run host_peer.jai ROLE DOMAIN PREFIX [N]` runs one
#: role and prints what it saw, one `key value` line each, until PREFIX/quit arrives.
import jairos as ros
from jairos import Context, Node, QoS, Durability, History, Reliability, SingleThreadedExecutor
from jairos.msg.std_msgs import String, Int32, Empty
from jairos.msg.geometry_msgs import Twist
from std.os import argv
from std.time import monotonic_ns

fn say(key: str, value: any) -> void {
    print(f"{key} {value}")
    __prim__.io_flush(1)
}

fn main() -> int {
    let args = argv()
    let role = args[1]
    let domain = args[2].to_int() ?? 0
    let prefix = args[3]
    let n = if args.len() > 4 { args[4].to_int() ?? 0 } else { 0 }
    let ctx = Context(args: [], domain_id: domain, host: true)
    let node = Node(f"peer_{role}", context: ctx, enable_rosout: false)
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(node)
    var quit = false
    node.subscribe(Empty, prefix + "/quit", fn(_m: any) -> void { quit = true }, qos: QoS(depth: 10))
    var got: list[str] = []
    let deadline = monotonic_ns() + 20_000_000_000
    if role == "listener" {
        node.subscribe(String, prefix + "/chatter", |m| got.push(m.data), qos: QoS(depth: 100))
        say("ready", monotonic_ns())
        while not quit and got.len() < n and monotonic_ns() < deadline { ex.spin_once(0.05) }
        say("count", got.len())
        say("last", if got.len() > 0 { got[got.len() - 1] } else { "" })
    } elif role == "talker" {
        let p = node.publisher(String, prefix + "/chatter", qos: QoS(depth: 100))
        say("created", monotonic_ns())
        while p.get_subscription_count() < 1 and monotonic_ns() < deadline { ex.spin_once(0.01) }
        for i in 0..n { p.publish(String(data: f"hello {i}")) }
        say("sent", n)
        while not quit and monotonic_ns() < deadline { ex.spin_once(0.05) }
    } elif role == "best_effort_pub" {
        var incompatible = 0
        let p = node.publisher(Int32, prefix + "/qos", qos: QoS.sensor_data(), on_incompatible_qos: fn(st: any) -> void { incompatible = st.total_count })
        say("ready", p.get_topic_name())
        while not quit and incompatible == 0 and monotonic_ns() < deadline { ex.spin_once(0.05) }
        say("incompatible", incompatible)
        while not quit and monotonic_ns() < deadline { ex.spin_once(0.05) }
    } elif role == "latched_pub" {
        let p = node.publisher(Int32, prefix + "/latched", qos: QoS(depth: 5, durability: Durability.TRANSIENT_LOCAL))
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
    } elif role == "loan_listener" {
        var lines: list[str] = []
        let s = node.subscribe(Twist, prefix + "/loan", fn(m: any) -> void {
            let v = m.f64(0, 6)
            lines.push(f"{m.address()} {v[0]} {v[5]}")
        }, qos: QoS(depth: 10))
        s.receive_loans()
        say("ready", monotonic_ns())
        while not quit and lines.len() < n and monotonic_ns() < deadline { ex.spin_once(0.05) }
        for l in lines { say("loan", l) }
        let copied = ctx.runtime().port.reader_stats(s.id)
        say("copied", copied[0])
        say("loans", copied[1])
    }
    say("done", role)
    ctx.shutdown()
    return 0
}
