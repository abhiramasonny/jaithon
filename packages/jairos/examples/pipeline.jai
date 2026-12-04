#: A three-stage pipeline across isolates (like ROS 2's intra_process_demo two_node_pipeline):
#: a producer, a doubler in its own isolate, and a consumer that checks every value arrives in order.
#:     ./jaithon run packages/jairos/examples/pipeline.jai
import jairos as ros
from jairos import Context, Node, QoS, History, MultiThreadedExecutor
from jairos.msg.std_msgs import Int32
from std.isolate import is_main, current_id

class Doubler extends Node {
    var out: any

    fn init(self) {
        super.init("doubler")
        self.out = self.publisher(Int32, "doubled", qos: QoS(depth: 100, history: History.KEEP_ALL))
        self.subscribe(
            Int32,
            "numbers",
            self.on_number,
            qos: QoS(depth: 100, history: History.KEEP_ALL)
        )
        self.get_logger().info(f"running in isolate {current_id()}")
    }

    fn on_number(self, msg: Int32) -> void { self.out.publish(Int32(data: msg.data * 2)) }
}

fn doubler_isolate(ctx: Context) -> void {
    ros.init(context: ctx)
    ros.run(Doubler())
}

if is_main() {
    let ctx = ros.init()
    let exec = MultiThreadedExecutor()
    exec.add_isolate(doubler_isolate, name: "doubler")
    let node = Node("pipeline")
    var seen: list[int] = []
    let numbers = node.publisher(Int32, "numbers", qos: QoS(depth: 100, history: History.KEEP_ALL))
    node.subscribe(
        Int32,
        "doubled",
        |m| seen.push(m.data),
        qos: QoS(depth: 100, history: History.KEEP_ALL)
    )
    exec.add_node(node)
    while numbers.get_subscription_count() == 0 { exec.spin_once(0.05) }
    for i in 0..1000 {
        numbers.publish(Int32(data: i))
        exec.spin_some()
    }
    while seen.len() < 1000 { exec.spin_once(0.1) }
    var ordered = true
    for i in 0..1000 { if seen[i] != 2 * i { ordered = false } }
    node.get_logger().info(
        f"main isolate {current_id()} received {seen.len()} values, in order: {ordered}"
    )
    for s in numbers.link_stats() {
        node.get_logger().info(
            f"link to subscription {s.peer}: {s.transport}, sent {s.sent}, dropped {s.dropped}"
        )
    }
    ros.shutdown()
    exec.join()
}
