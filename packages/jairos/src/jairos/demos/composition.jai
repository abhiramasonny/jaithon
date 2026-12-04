#: The components of ROS 2's `composition` demo package (Talker, Listener, Server, Client),
#: registered as `composition::<Name>` so a container can load them by name.
import jairos as ros
from jairos import Node
from jairos.component import register_component
from jairos.msg.std_msgs import String
from jairos.msg.example_interfaces import AddTwoInts

#: Publishes "Hello World: <n>" on `chatter` every second.
pub class Talker extends Node {
    pub var count: int
    pub var pub_: any

    pub fn init(self) {
        super.init("talker")
        self.count = 0
        self.pub_ = self.publisher(String, "chatter", qos: 10)
        self.every(ros.sec(1.0), self.on_timer)
    }

    #: Publish the next message.
    pub fn on_timer(self) -> void {
        self.count += 1
        let msg = String(data: f"Hello World: {self.count}")
        self.get_logger().info(f"Publishing: '{msg.data}'")
        self.pub_.publish(msg)
    }
}

#: Logs every message on `chatter`.
pub class Listener extends Node {
    pub var heard: list[str]

    pub fn init(self) {
        super.init("listener")
        self.heard = []
        self.subscribe(String, "chatter", self.on_message, qos: 10)
    }

    #: One message arrived.
    pub fn on_message(self, msg: String) -> void {
        self.heard.push(msg.data)
        self.get_logger().info(f"I heard: [{msg.data}]")
    }
}

#: Serves `add_two_ints`.
pub class Server extends Node {
    pub fn init(self) {
        super.init("Server")
        self.service(AddTwoInts, "add_two_ints", self.on_request)
    }

    #: Answer one request.
    pub fn on_request(self, req: any, resp: any) -> any {
        resp.sum = req.a + req.b
        self.get_logger().info(f"Incoming request: [a: {req.a}, b: {req.b}]")
        return resp
    }
}

#: Calls `add_two_ints` every two seconds without blocking.
pub class Client extends Node {
    pub var add_client: any
    pub var sums: list[int]

    pub fn init(self) {
        super.init("Client")
        self.sums = []
        self.add_client = self.client(AddTwoInts, "add_two_ints")
        self.every(ros.sec(2.0), self.on_timer)
    }

    #: Send one request.
    pub fn on_timer(self) -> void {
        if not self.add_client.service_is_ready() { return }
        self.add_client.call_async(AddTwoInts.Request(a: 2, b: 3)).then(self.on_response)
    }

    #: One response arrived.
    pub fn on_response(self, resp: any) -> any {
        self.sums.push(resp.sum)
        self.get_logger().info(f"Got result: [{resp.sum}]")
        return null
    }
}

register_component("composition::Talker", Talker)
register_component("composition::Listener", Listener)
register_component("composition::Server", Server)
register_component("composition::Client", Client)
