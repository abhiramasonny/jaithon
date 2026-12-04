#: The other process in test_security.jai: `jaithon run security_peer.jai ROLE DOMAIN TOPIC REPORT`
#: publishes on TOPIC with the security its environment sets until told to quit.
import jairos as ros
from jairos import Context, Node, QoS, SingleThreadedExecutor
from jairos.msg.std_msgs import String, Empty
from jairos.msg.geometry_msgs import Twist
from jairos.security.policy import Permissions
from std.io import write_file
from std.os import argv
from std.time import monotonic_ns

fn main() -> int {
    let args = argv()
    let role = args[1]
    let domain = args[2].to_int() ?? 0
    let topic = args[3]
    let report = args[4]
    let ctx = Context(args: [], domain_id: domain, host: true)
    if role == "rogue" {
        let sec = ctx.security
        sec.identity.permissions.rules = Permissions.allow_all(sec.identity.enclave).rules
    }
    let node = Node(
        f"peer_{role}",
        context: ctx,
        enable_rosout: false,
        start_parameter_services: false
    )
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(node)
    var quit = false
    node.subscribe(Empty, topic + "_quit", fn(_m: any) -> void { quit = true }, qos: QoS(depth: 10))
    let loans = role == "loan_talker"
    let p = node.publisher(if loans { Twist } else { String }, topic, qos: QoS(depth: 100))
    write_file(
        report,
        f"ready {if ctx.security != null { ctx.security.identity.enclave } else { "none" }}\n"
    )
    let deadline = monotonic_ns() + 60_000_000_000
    var i = 0
    while not quit and monotonic_ns() < deadline {
        if loans {
            if p.get_subscription_count() > 0 {
                let loan = p.loan_slot()
                let v = loan.f64(0, 6)
                v[0] = float(i)
                loan.length = 48
                p.publish(loan)
            }
        } else {
            p.publish(String(data: f"secret message {i}"))
        }
        i += 1
        ex.spin_once(0.005)
    }
    ctx.shutdown()
    return 0
}
