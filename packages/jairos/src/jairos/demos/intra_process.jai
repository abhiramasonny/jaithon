#: ROS 2's `intra_process_demo` pipelines that need no camera or GUI: `two_node_pipeline` and
#: `cyclic_pipeline`. Addresses are object identities, so a handed-off message keeps its address.
import jairos as ros
from jairos import Node
from jairos.component import register_component
from jairos.msg.std_msgs import Int32
from std.io import stdout

fn _addr(msg: any) -> str { return f"0x{id(msg):X}" }

fn _say(text: str) -> void {
    print(text)
    stdout.flush()
}

#: `two_node_pipeline`'s producer: a fresh Int32 every second.
pub class Producer extends Node {
    pub var count: int
    pub var pub_: any
    pub var consumer: Node

    pub fn init(self) {
        super.init("producer")
        self.count = 0
        self.pub_ = self.publisher(Int32, "number", qos: 10)
        self.create_wall_timer(ros.sec(1.0), self.on_timer)
        self.consumer = Consumer()
    }

    #: Publish the next number.
    pub fn on_timer(self) -> void {
        let msg = Int32(data: self.count)
        self.count += 1
        _say(f"Published message with value: {msg.data}, and address: {_addr(msg)}")
        self.pub_.publish(msg)
    }

    #: The consumer spins in the same executor.
    pub fn spin_driver(self, executor: any) -> bool {
        executor.add_node(self.consumer)
        return false
    }
}

#: `two_node_pipeline`'s consumer.
pub class Consumer extends Node {
    pub fn init(self) {
        super.init("consumer")
        self.subscribe(Int32, "number", self.on_message, qos: 10)
    }

    #: One number.
    pub fn on_message(self, msg: Int32) -> void {
        _say(f" Received message with value: {msg.data}, and address: {_addr(msg)}")
    }
}

#: One stage of `cyclic_pipeline`: takes a number, waits a second, increments it and passes the
#: same message on.
pub class IncrementerPipe extends Node {
    pub var pub_: any

    pub fn init(self, name: str, input: str, output: str) {
        super.init(name)
        self.pub_ = self.publisher(Int32, output, qos: 10)
        self.subscribe(Int32, input, self.on_message, qos: 10)
    }

    #: One number.
    pub fn on_message(self, msg: Int32) -> void {
        _say(f"Received message with value:         {msg.data}, and address: {_addr(msg)}")
        _say("  sleeping for 1 second...")
        if not ros.ok(self.context) { return }
        __prim__.sleep(1.0)
        _say("  done.")
        msg.data += 1
        _say(f"Incrementing and sending with value: {msg.data}, and address: {_addr(msg)}")
        self.pub_.publish(msg)
    }
}

#: `cyclic_pipeline`: two pipes in a ring, started with 42.
pub class CyclicPipeline extends IncrementerPipe {
    pub var pipe2: IncrementerPipe

    pub fn init(self) {
        super.init("pipe1", "topic1", "topic2")
        self.pipe2 = IncrementerPipe("pipe2", "topic2", "topic1")
        __prim__.sleep(1.0)
        let msg = Int32(data: 42)
        _say(f"Published first message with value:  {msg.data}, and address: {_addr(msg)}")
        self.pub_.publish(msg)
    }

    #: The second pipe spins in the same executor.
    pub fn spin_driver(self, executor: any) -> bool {
        executor.add_node(self.pipe2)
        return false
    }
}

register_component("intra_process_demo::TwoNodePipeline", Producer)
register_component("intra_process_demo::CyclicPipeline", CyclicPipeline)
