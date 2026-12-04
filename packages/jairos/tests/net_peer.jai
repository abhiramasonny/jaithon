#: The other host in test_net.jai and the cross-machine runs: `jaithon run net_peer.jai ROLE DOMAIN
#: PREFIX N REPORT`, configured by the JAIROS_* environment, reporting `key value` lines to REPORT.
import jairos as ros
from jairos import Context, Node, QoS, Durability, History, Reliability, Liveliness, SingleThreadedExecutor
from jairos import ActionServer, ServerGoalHandle
from jairos.msg.std_msgs import String, Int32, Empty, UInt8MultiArray, MultiArrayLayout
from jairos.msg.example_interfaces import AddTwoInts, Fibonacci
from jairos.msg.tf2_msgs import TFMessage
from jairos.msg.geometry_msgs import TransformStamped, Transform, Vector3, Quaternion
from jairos.msg.std_msgs import Header
from jairos.msg.sensor_msgs import Image
from jairos.msg.builtin_interfaces import Time
from std.io import write_file, stdout
from std.os import argv
from std.time import monotonic_ns

var _lines: list[str] = []
var _report = ""

fn say(key: str, value: any) -> void {
    _lines.push(f"{key} {value}")
    if _report == "-" {
        print(f"{key} {value}")
        stdout.flush()
    } else {
        write_file(_report, "\n".join(_lines) + "\n")
    }
}

fn checksum(data: bytes) -> int {
    var h = 0
    var i = 0
    while i < data.len() {
        h = h * 31 + data.at(i) & 0xFFFFFF
        i += 4093
    }
    return h
}

fn main() -> int {
    let args = argv()
    let role = args[1]
    let domain = args[2].to_int() ?? 0
    let prefix = args[3]
    let n = args[4].to_int() ?? 0
    _report = args[5]
    let ctx = Context(args: [], domain_id: domain)
    let node = Node(f"net_{role}", context: ctx, enable_rosout: false)
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(node)
    var quit = false
    node.subscribe(Empty, prefix + "/quit", fn(_m: any) -> void {
        quit = true
    }, qos: QoS(depth: 10))
    say("start", monotonic_ns())
    let deadline = monotonic_ns() + 60_000_000_000
    if role == "listener" {
        var got: list[str] = []
        var lost = 0
        node.subscribe(String, prefix + "/chatter", |m| got.push(m.data), qos: QoS(depth: 1000), on_message_lost: fn(st: any) -> void {
            lost = st.total_count
        })
        say("ready", 1)
        while not quit and got.len() < n and monotonic_ns() < deadline { ex.spin_once(0.05) }
        say("count", got.len())
        say("last", if got.len() > 0 { got[got.len() - 1] } else { "-" })
        say("lost", lost)
        while not quit and monotonic_ns() < deadline { ex.spin_once(0.05) }
    } elif role == "big" {
        var sizes: list[int] = []
        var sums: list[int] = []
        node.subscribe(UInt8MultiArray, prefix + "/big", fn(m: any) -> void {
            sizes.push(m.data.len())
            sums.push(checksum(m.data))
        }, qos: QoS(depth: 4))
        say("ready", 1)
        while not quit and sizes.len() < n and monotonic_ns() < deadline { ex.spin_once(0.05) }
        say("count", sizes.len())
        say("sizes", sizes)
        say("sums", sums)
    } elif role == "image_sub" {
        var count = 0
        var size = 0
        node.subscribe(Image, prefix + "/image", fn(m: any) -> void {
            count += 1
            size = m.data.len()
        }, qos: QoS(depth: 4, history: History.KEEP_ALL))
        say("ready", 1)
        while not quit and count < n and monotonic_ns() < deadline { ex.spin_once(0.05) }
        say("count", count)
        say("size", size)
        while not quit and monotonic_ns() < deadline { ex.spin_once(0.05) }
    } elif role == "talker" {
        let p = node.publisher(String, prefix + "/chatter", qos: QoS(depth: 10))
        say("ready", p.get_topic_name())
        var i = 0
        while not quit and monotonic_ns() < deadline {
            if p.get_subscription_count() > 0 {
                p.publish(String(data: f"hello {i}"))
                i += 1
            }
            ex.spin_once(0.01)
        }
    } elif role == "manual_pub" {
        let p = node.publisher(
            Int32,
            prefix + "/manual",
            qos: QoS(
                depth: 10,
                liveliness: Liveliness.MANUAL_BY_TOPIC,
                lease: 0.4,
                deadline: 0.15
            )
        )
        say("ready", p.get_topic_name())
        while p.get_subscription_count() < 1 and monotonic_ns() < deadline { ex.spin_once(0.01) }
        for i in 0..n {
            p.publish(Int32(data: i))
            ex.spin_once(0.02)
        }
        say("sent", n)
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
    } elif role == "best_effort_pub" {
        var incompatible = 0
        let p = node.publisher(Int32, prefix + "/qos", qos: QoS.sensor_data(), on_incompatible_qos: fn(st: any) -> void {
            incompatible = st.total_count
        })
        say("ready", p.get_topic_name())
        while not quit and incompatible == 0 and monotonic_ns() < deadline { ex.spin_once(0.05) }
        say("incompatible", incompatible)
        while not quit and monotonic_ns() < deadline { ex.spin_once(0.05) }
    } elif role == "string_pub" {
        let p = node.publisher(String, prefix + "/typed", qos: QoS(depth: 10))
        say("ready", p.get_topic_name())
        while not quit and monotonic_ns() < deadline { ex.spin_once(0.05) }
    } elif role == "stalled_sub" {
        let s = node.subscribe(
            Int32,
            prefix + "/stall",
            |m| null,
            qos: QoS(depth: 16, history: History.KEEP_ALL)
        )
        say("ready", s.get_topic_name())
        while s.get_publisher_count() < 1 and monotonic_ns() < deadline { ex.spin_once(0.01) }
        say("matched", 1)
        __prim__.sleep(3.0)
    } elif role == "server" {
        node.service(AddTwoInts, prefix + "/add", fn(req: any, resp: any) -> any {
            resp.sum = req.a + req.b
            return resp
        })
        say("ready", 1)
        while not quit and monotonic_ns() < deadline { ex.spin_once(0.05) }
    } elif role == "action_server" {
        ActionServer(node, Fibonacci, prefix + "/fib", fn(goal: ServerGoalHandle) -> any {
            var seq = [0, 1]
            while seq.len() <= goal.request.order {
                seq.push(seq[seq.len() - 1] + seq[seq.len() - 2])
                goal.publish_feedback(Fibonacci.Feedback(sequence: seq))
            }
            goal.succeed()
            return Fibonacci.Result(sequence: seq)
        })
        say("ready", 1)
        while not quit and monotonic_ns() < deadline { ex.spin_once(0.05) }
    } elif role == "tf_pub" {
        let p = node.publisher(TFMessage, "/tf", qos: QoS(depth: 100))
        say("ready", 1)
        var k = 0
        while not quit and monotonic_ns() < deadline {
            let ns = ctx.domain.time.system_ns()
            let stamp = Time(ns // 1_000_000_000, ns % 1_000_000_000)
            let tf = TransformStamped(
                Header(stamp, "map"),
                "base_link",
                Transform(
                    Vector3(1.0 + float(k) * 0.001, 2.0, 0.0),
                    Quaternion(0.0, 0.0, 0.0, 1.0)
                )
            )
            if p.get_subscription_count() > 0 { p.publish(TFMessage(transforms: [tf])) }
            k += 1
            ex.spin_once(0.02)
        }
    }
    say("done", role)
    ctx.shutdown()
    return 0
}
