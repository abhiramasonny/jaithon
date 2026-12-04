#: jaiROS equivalents of the ROS 2 `demo_nodes_cpp` and `lifecycle` demo executables, registered as
#: components so `jros run demo_nodes_cpp talker` and the vendored demo launch files find them.
import jairos as ros
from jairos import Node, LifecycleNode, LifecycleState, TransitionCallbackReturn, QoS
from jairos.component import register_component
from jairos.msg.std_msgs import String
from jairos.msg.example_interfaces import AddTwoInts
from jairos.msg.lifecycle_msgs import ChangeState, GetState, Transition, TransitionEvent

#: demo_nodes_cpp `talker`: "Hello World: <n>" on `chatter` every second, keep last 7.
pub class Talker extends Node {
    pub var count: int
    pub var pub_: any

    pub fn init(self) {
        super.init("talker")
        self.count = 0
        self.pub_ = self.publisher(String, "chatter", qos: 7)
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

#: demo_nodes_cpp `listener`: logs every message on `chatter`.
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

#: demo_nodes_cpp `listener_best_effort`: the listener with the sensor data profile.
pub class ListenerBestEffort extends Node {
    pub fn init(self) {
        super.init("listener")
        self.subscribe(String, "chatter", self.on_message, qos: QoS.sensor_data())
    }

    #: One message arrived.
    pub fn on_message(self, msg: String) -> void {
        self.get_logger().info(f"I heard: [{msg.data}]")
    }
}

#: demo_nodes_cpp `add_two_ints_server`.
pub class AddTwoIntsServer extends Node {
    pub fn init(self) {
        super.init("add_two_ints_server")
        self.service(AddTwoInts, "add_two_ints", self.on_request)
    }

    #: Answer one request.
    pub fn on_request(self, req: any, resp: any) -> any {
        self.get_logger().info(f"Incoming request\na: {req.a} b: {req.b}")
        resp.sum = req.a + req.b
        return resp
    }
}

#: demo_nodes_cpp `add_two_ints_client`: asks for 2 + 3 once the server is up, logs the sum and
#: shuts its context down, as the demo exits after one call.
pub class AddTwoIntsClient extends Node {
    pub var add_client: any
    pub var sent: bool

    pub fn init(self) {
        super.init("add_two_ints_client")
        self.add_client = self.client(AddTwoInts, "add_two_ints")
        self.sent = false
        self.every(ros.ms(100), self.poll)
    }

    #: Send the request once the service is ready.
    pub fn poll(self) -> void {
        if self.sent { return }
        if not self.add_client.service_is_ready() {
            self.get_logger().info("service not available, waiting again...")
            return
        }
        self.sent = true
        self.add_client.call_async(AddTwoInts.Request(a: 2, b: 3)).then(self.on_result)
    }

    #: The sum arrived.
    pub fn on_result(self, result: any) -> void {
        self.get_logger().info(f"Result of add_two_ints: {result.sum}")
        self.context.shutdown("add_two_ints_client is done")
    }
}

#: lifecycle `lifecycle_talker`: `lc_talker` publishes on `lifecycle_chatter` while active.
pub class LifecycleTalker extends LifecycleNode {
    pub var pub_: any
    pub var count: int

    pub fn init(self) {
        super.init("lc_talker")
        self.pub_ = null
        self.count = 0
        self.every(ros.sec(1.0), self.on_timer)
    }

    #: Publish when configured.
    pub fn on_timer(self) -> void {
        if self.pub_ == null { return }
        self.count += 1
        let msg = String(data: f"Lifecycle HelloWorld #{self.count}")
        if self.pub_.is_activated() {
            self.get_logger().info(f"Lifecycle publisher is active. Publishing: [{msg.data}]")
        } else {
            self.get_logger().info(
                "Lifecycle publisher is currently inactive. Messages are not published."
            )
        }
        self.pub_.publish(msg)
    }

    #: Create the publisher.
    pub fn on_configure(self, state: LifecycleState) -> TransitionCallbackReturn {
        self.pub_ = self.create_lifecycle_publisher(String, "lifecycle_chatter")
        self.get_logger().info(f"on_configure() is called.")
        return TransitionCallbackReturn.SUCCESS
    }

    #: Start publishing.
    pub fn on_activate(self, state: LifecycleState) -> TransitionCallbackReturn {
        self.get_logger().info("on_activate() is called.")
        return TransitionCallbackReturn.SUCCESS
    }

    #: Stop publishing.
    pub fn on_deactivate(self, state: LifecycleState) -> TransitionCallbackReturn {
        self.get_logger().info("on_deactivate() is called.")
        return TransitionCallbackReturn.SUCCESS
    }

    #: Drop the publisher.
    pub fn on_cleanup(self, state: LifecycleState) -> TransitionCallbackReturn {
        self.pub_ = null
        self.get_logger().info("on cleanup is called.")
        return TransitionCallbackReturn.SUCCESS
    }

    #: Drop the publisher for good.
    pub fn on_shutdown(self, state: LifecycleState) -> TransitionCallbackReturn {
        self.pub_ = null
        self.get_logger().info(f"on shutdown is called from state {state.label}.")
        return TransitionCallbackReturn.SUCCESS
    }
}

#: lifecycle `lifecycle_listener`: prints `lifecycle_chatter` and lc_talker's transition events.
pub class LifecycleListener extends Node {
    pub fn init(self) {
        super.init("lc_listener")
        self.subscribe(String, "lifecycle_chatter", self.on_data)
        self.subscribe(TransitionEvent, "/lc_talker/transition_event", self.on_notify)
    }

    #: A message from the talker.
    pub fn on_data(self, msg: String) -> void {
        self.get_logger().info(f"data_callback: {msg.data}")
    }

    #: A transition of the talker.
    pub fn on_notify(self, e: TransitionEvent) -> void {
        self.get_logger().info(
            f"notify callback: Transition from state {e.start_state.label} to {e.goal_state.label}"
        )
    }
}

let _SCRIPT: list[int] = [
    Transition.TRANSITION_CONFIGURE,
    Transition.TRANSITION_ACTIVATE,
    Transition.TRANSITION_DEACTIVATE,
    Transition.TRANSITION_ACTIVATE,
    Transition.TRANSITION_DEACTIVATE,
    Transition.TRANSITION_CLEANUP,
    Transition.TRANSITION_UNCONFIGURED_SHUTDOWN,
]

#: lifecycle `lifecycle_service_client`: `lc_client` walks lc_talker through configure, activate,
#: deactivate, activate, deactivate, cleanup and shutdown, then shuts its context down.
pub class LifecycleServiceClient extends Node {
    pub var change: any
    pub var get: any
    pub var step: int
    pub var busy: bool

    pub fn init(self) {
        super.init("lc_client")
        self.change = self.client(ChangeState, "/lc_talker/change_state")
        self.get = self.client(GetState, "/lc_talker/get_state")
        self.step = 0
        self.busy = false
        self.every(ros.sec(1.0), self.on_tick)
    }

    #: Request the next transition.
    pub fn on_tick(self) -> void {
        if self.busy or not self.change.service_is_ready() { return }
        if self.step >= _SCRIPT.len() {
            self.context.shutdown("lifecycle_service_client is done")
            return
        }
        self.busy = true
        let id = _SCRIPT[self.step]
        self.step += 1
        self.change.call_async(ChangeState.Request(transition: Transition(id, ""))).then(
            self.on_changed
        )
    }

    #: A transition finished; read the new state.
    pub fn on_changed(self, result: any) -> void {
        let ok = result.success
        let id = _SCRIPT[self.step - 1]
        self.get_logger().info(
            f"Transition {id} {if ok { "successfully triggered." } else { "failed." }}"
        )
        self.get.call_async(GetState.Request()).then(self.on_state)
    }

    #: The talker's state arrived.
    pub fn on_state(self, result: any) -> void {
        self.get_logger().info(f"Node lc_talker has current state {result.current_state.label}.")
        self.busy = false
    }
}

register_component("demo_nodes_cpp::Talker", Talker)
register_component("demo_nodes_cpp::Listener", Listener)
register_component("demo_nodes_cpp::ListenerBestEffort", ListenerBestEffort)
register_component("demo_nodes_cpp::AddTwoIntsServer", AddTwoIntsServer)
register_component("demo_nodes_cpp::AddTwoIntsClient", AddTwoIntsClient)
register_component("lifecycle::LifecycleTalker", LifecycleTalker)
register_component("lifecycle::LifecycleListener", LifecycleListener)
register_component("lifecycle::LifecycleServiceClient", LifecycleServiceClient)
