#: A process of the demo system the `jros` tests run against: `jaithon run cli_peer.jai ROLE DOMAIN
#: REPORT [RATE]` runs one demo_nodes_cpp-like node and writes `ready <role>` and what it saw to REPORT.
import jairos as ros
from jairos import Context, Node, QoS, Durability, SingleThreadedExecutor, ActionServer, ServerGoalHandle
from jairos import LifecycleNode, ComponentContainer, ServiceIntrospectionState, ParameterDescriptor
from jairos.msg.std_msgs import String
from jairos.msg.geometry_msgs import PoseStamped
from jairos.msg.example_interfaces import AddTwoInts, Fibonacci
from std.io import write_file
from std.os import argv
from std.time import monotonic_ns

var _lines: list[str] = []
var _report = ""

fn say(key: str, value: any) -> void {
    _lines.push(f"{key} {value}")
    write_file(_report, "\n".join(_lines) + "\n")
}

fn fibonacci(goal_handle: ServerGoalHandle) -> any {
    var seq = [0, 1]
    for i in 1..goal_handle.request.order {
        seq.push(seq[i] + seq[i - 1])
        goal_handle.publish_feedback(Fibonacci.Feedback(sequence: list(seq)))
    }
    goal_handle.succeed()
    return Fibonacci.Result(sequence: seq)
}

fn add(req: any, resp: any) -> any {
    resp.sum = req.a + req.b
    return resp
}

fn build(role: str, ctx: Context, rate: float) -> list[Node] {
    if role == "talker" {
        let n = Node("talker", context: ctx)
        let p = n.publisher(String, "chatter", qos: 7)
        var count = 0
        n.every(ros.sec(1.0 / rate), fn() -> void {
            count += 1
            p.publish(String(data: f"Hello World: {count}"))
        })
        return [n]
    }
    if role == "listener" {
        let n = Node("listener", context: ctx)
        var heard = 0
        n.subscribe(String, "chatter", fn(_m: any) -> void {
            heard += 1
            if heard == 1 {
                say("heard", 1)
            }
        }, qos: 10)
        return [n]
    }
    if role == "introspected" {
        let n = Node("introspected_server", context: ctx)
        let s = n.service(AddTwoInts, "add_ints", add)
        s.configure_introspection(n.get_clock(), QoS(10), ServiceIntrospectionState.CONTENTS)
        return [n]
    }
    if role == "add_two_ints_server" {
        let n = Node("add_two_ints_server", context: ctx)
        n.service(AddTwoInts, "add_two_ints", add)
        return [n]
    }
    if role == "fibonacci" {
        let n = Node("minimal_action_server", context: ctx)
        ActionServer(n, Fibonacci, "fibonacci", fibonacci)
        return [n]
    }
    if role == "lifecycle" {
        let n = LifecycleNode("lc_talker", context: ctx)
        return [n]
    }
    if role == "params" {
        let n = Node("param_node", context: ctx)
        n.declare_parameter("rate", 10)
        n.declare_parameter("gain", 0.5)
        n.declare_parameter("label", "hello")
        n.declare_parameter("enabled", true)
        n.declare_parameter("names", ["a", "b"])
        n.declare_parameter("ns.inner", 3)
        n.declare_parameter("temp", 1, ParameterDescriptor(dynamic_typing: true))
        return [n]
    }
    if role == "stamped" {
        let n = Node("pose_talker", context: ctx)
        let p = n.publisher(PoseStamped, "pose", qos: 10)
        n.every(ros.sec(1.0 / rate), fn() -> void {
            let msg = PoseStamped()
            msg.header.stamp = n.now().to_msg()
            msg.header.frame_id = "map"
            p.publish(msg)
        })
        return [n]
    }
    if role == "latched" {
        let n = Node("latched_talker", context: ctx)
        let p = n.publisher(String, "latched", qos: QoS(1, durability: Durability.TRANSIENT_LOCAL))
        p.publish(String(data: "kept"))
        return [n]
    }
    if role == "be_pub" {
        let n = Node("be_pub", context: ctx)
        n.publisher(String, "mismatch", qos: QoS.sensor_data())
        return [n]
    }
    if role == "rel_sub" {
        let n = Node("rel_sub", context: ctx)
        try {
            n.subscribe(String, "mismatch", fn(_m: any) -> void {}, qos: QoS(10))
        } catch e: Error {
            say("refused", e.message.split("\n")[0])
        }
        return [n]
    }
    if role == "sink" {
        let n = Node("sink", context: ctx)
        var got = 0
        n.subscribe(String, "jros_out", fn(m: any) -> void {
            got += 1
            say("got", m.data)
        }, qos: 10)
        return [n]
    }
    throw ValueError(f"unknown role {role}")
}

fn main() -> int {
    let args = argv()
    let role = args[1]
    let domain = args[2].to_int() ?? 0
    _report = args[3]
    let rate = if args.len() > 4 { args[4].to_float() ?? 1.0 } else { 1.0 }
    let ctx = Context(args: [], domain_id: domain, host: true)
    let ex = SingleThreadedExecutor(ctx)
    if role == "container" {
        let c = ComponentContainer("ComponentManager", context: ctx, executor: ex)
        say("ready", role)
        let deadline = monotonic_ns() + 120_000_000_000
        while monotonic_ns() < deadline { ex.spin_once(0.05) }
        c.destroy()
        return 0
    }
    for n in build(role, ctx, rate) { ex.add_node(n) }
    say("ready", role)
    let deadline = monotonic_ns() + 120_000_000_000
    while monotonic_ns() < deadline { ex.spin_once(0.05) }
    return 0
}
