#: The ROS 2 demo_nodes talker and listener: "Hello World: N" on /chatter at 1 Hz, in one process.
#:     ./jaithon run packages/jairos/examples/talker_listener.jai [-- --count 5]
import jairos as ros
from jairos import Node, Publisher, SingleThreadedExecutor
from jairos.msg.std_msgs import String
from std.os import argv

class Talker extends Node {
    var chatter: Publisher[String]
    var count: int

    fn init(self) {
        super.init("talker")
        self.count = 1
        self.chatter = self.publisher(String, "chatter", qos: 10)
        self.every(ros.sec(1.0), self.tick)
    }

    fn tick(self) -> void {
        let msg = String(data: f"Hello World: {self.count}")
        self.get_logger().info(f"Publishing: '{msg.data}'")
        self.chatter.publish(msg)
        self.count += 1
    }
}

class Listener extends Node {
    pub var heard: int

    fn init(self) {
        super.init("listener")
        self.heard = 0
        self.subscribe(String, "chatter", self.on_chatter, qos: 10)
    }

    fn on_chatter(self, msg: String) -> void {
        self.get_logger().info(f"I heard: [{msg.data}]")
        self.heard += 1
    }
}

let args = argv()
let at = args.index("--count")
let limit = if at >= 0 and at + 1 < args.len() { args[at + 1].to_int() ?? 5 } else { 5 }
ros.init()
let listener = Listener()
let ex = SingleThreadedExecutor()
ex.add_node(Talker())
ex.add_node(listener)
while ros.ok() and listener.heard < limit { ex.spin_once(1.5) }
ros.shutdown()
