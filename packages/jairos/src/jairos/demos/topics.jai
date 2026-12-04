#: The topic, timer, event, service and logging demos of ROS 2's `demo_nodes_cpp`, as components.
#: Demos that are a `main()` in ROS do their work in the constructor and shut the context down.
import jairos as ros
from jairos import Node, QoS, Future, SerializedMessage, SingleThreadedExecutor
from jairos import PublisherEventCallbacks, SubscriptionEventCallbacks
from jairos import Parameter, ParameterType, SetParametersResult, ServiceIntrospectionState
from jairos.component import register_component
from jairos.msg.std_msgs import String, Float32, Float64
from jairos.msg.example_interfaces import AddTwoInts
from jairos.msg.rcl_interfaces import LoggerLevel, SetLoggerLevels, GetLoggerLevels
from std.io import stdout

#: demo_nodes_cpp `add_two_ints_client_async`: waits for the service, sends 2 + 3 and shuts down
#: from the response callback.
pub class AddTwoIntsClientAsync extends Node {
    pub var add_client: any

    pub fn init(self) {
        super.init("add_two_ints_client")
        self.add_client = self.client(AddTwoInts, "add_two_ints")
        while not self.add_client.wait_for_service(1.0) {
            self.get_logger().info("service not available, waiting again...")
        }
        self.add_client.call_async(AddTwoInts.Request(a: 2, b: 3)).then(self.on_result)
    }

    #: The sum arrived.
    pub fn on_result(self, result: any) -> void {
        self.get_logger().info(f"Result of add_two_ints: {result.sum}")
        self.context.shutdown("add_two_ints_client_async is done")
    }
}

#: demo_nodes_cpp `one_off_timer`: a 2 s timer that creates a fresh 1 s one-off timer every third
#: tick.
pub class OneOffTimerNode extends Node {
    pub var count: int
    pub var one_off: any

    pub fn init(self) {
        super.init("one_off_timer")
        self.count = 0
        self.one_off = null
        self.create_wall_timer(ros.sec(2.0), self.on_periodic)
    }

    #: The periodic timer.
    pub fn on_periodic(self) -> void {
        self.get_logger().info("in periodic_timer callback")
        let c = self.count
        self.count += 1
        if c % 3 == 0 {
            self.get_logger().info("  resetting one off timer")
            self.one_off = self.create_wall_timer(ros.sec(1.0), self.on_one_off)
        } else {
            self.get_logger().info("  not resetting one off timer")
        }
    }

    #: The one-off timer cancels itself.
    pub fn on_one_off(self) -> void {
        self.get_logger().info("in one_off_timer callback")
        self.one_off.cancel()
    }
}

#: demo_nodes_cpp `reuse_timer`: the same, resetting one canceled timer instead of creating one.
pub class ReuseTimerNode extends Node {
    pub var count: int
    pub var one_off: any

    pub fn init(self) {
        super.init("reuse_timer")
        self.count = 0
        self.one_off = self.create_wall_timer(ros.sec(1.0), self.on_one_off)
        self.one_off.cancel()
        self.create_wall_timer(ros.sec(2.0), self.on_periodic)
    }

    #: The periodic timer.
    pub fn on_periodic(self) -> void {
        self.get_logger().info("in periodic_timer callback")
        let c = self.count
        self.count += 1
        if c % 3 == 0 {
            self.get_logger().info("  resetting one off timer")
            self.one_off.reset()
        } else {
            self.get_logger().info("  not resetting one off timer")
        }
    }

    #: The one-off timer cancels itself.
    pub fn on_one_off(self) -> void {
        self.get_logger().info("in one_off_timer callback")
        self.one_off.cancel()
    }
}

#: demo_nodes_cpp `content_filtering_publisher`: a temperature sweep from -100 to 150 in steps
#: of 10 on `temperature`.
pub class ContentFilteringPublisher extends Node {
    pub var temperature: float
    pub var pub_: any

    pub fn init(self) {
        super.init("content_filtering_publisher")
        self.temperature = -100.0
        self.pub_ = self.publisher(Float32, "temperature", qos: 7)
        let ms: int = self.declare_parameter("publish_ms", 1000).value
        self.create_wall_timer(ros.ms(ms), self.on_timer)
    }

    #: Publish the next reading.
    pub fn on_timer(self) -> void {
        let msg = Float32(data: self.temperature)
        self.temperature += 10.0
        if self.temperature > 150.0 { self.temperature = -100.0 }
        self.get_logger().info(f"Publishing: '{msg.data:.6f}'")
        self.pub_.publish(msg)
    }
}

#: demo_nodes_cpp `content_filtering_subscriber`: only readings below -30 or above 100 arrive.
pub class ContentFilteringSubscriber extends Node {
    pub var sub: any

    pub fn init(self) {
        super.init("content_filtering_subscriber")
        let params = [f"{-30.0:.6f}", f"{100.0:.6f}"]
        let expression = "data < %0 OR data > %1"
        self.sub = self.subscribe(
            Float32,
            "temperature",
            self.on_message,
            qos: 10,
            content_filter: (expression, params)
        )
        if not self.sub.is_cft_enabled() {
            self.get_logger().warn("Content filter is not enabled since it's not supported")
        } else {
            self.get_logger().info(
                f"subscribed to topic \"{self.sub.get_topic_name()}\" with content filter options \"{expression}, {{{", ".join(params)}}}\""
            )
        }
    }

    #: One reading.
    pub fn on_message(self, msg: Float32) -> void {
        if msg.data < -30.0 or msg.data > 100.0 {
            self.get_logger().info(f"I receive an emergency temperature data: [{msg.data:.6f}]")
        } else {
            self.get_logger().info(f"I receive a temperature data: [{msg.data:.6f}]")
        }
    }
}

fn _hex(data: bytes) -> str {
    var text = ""
    for b in list(data) { text += f"{b:02x} " }
    return text
}

#: demo_nodes_cpp `talker_serialized_message`: serializes each String by hand, prints the bytes
#: and publishes the serialized form.
pub class SerializedMessageTalker extends Node {
    pub var count: int
    pub var pub_: any

    pub fn init(self) {
        super.init("serialized_message_talker")
        self.count = 1
        self.pub_ = self.publisher(String, "chatter", qos: 7)
        self.create_wall_timer(ros.sec(1.0), self.on_timer)
    }

    #: Serialize and publish the next message.
    pub fn on_timer(self) -> void {
        let msg = String(data: f"Hello World:{self.count}")
        self.count += 1
        let data = msg.to_cdr()
        print("ROS message:")
        print(msg.data)
        print("serialized message:")
        print(_hex(data))
        stdout.flush()
        self.pub_.publish(SerializedMessage(data))
    }
}

#: demo_nodes_cpp `listener_serialized_message`: takes `chatter` in serialized form.
pub class SerializedMessageListener extends Node {
    pub fn init(self) {
        super.init("serialized_message_listener")
        self.subscribe(String, "chatter", self.on_message, qos: 10, raw: true)
    }

    #: One serialized message.
    pub fn on_message(self, msg: SerializedMessage) -> void {
        print(f"I heard data of length: {msg.data.len()}")
        print(_hex(msg.data))
        print(f"serialized data after deserialization: {String.from_cdr(msg.data).data}")
        stdout.flush()
    }
}

#: demo_nodes_cpp `talker_loaned_message`: a Float64 and a String every second, both through
#: `borrow_loaned_message`.
pub class LoanedMessageTalker extends Node {
    pub var count: int
    pub var pod_pub: any
    pub var non_pod_pub: any

    pub fn init(self) {
        super.init("loaned_message_talker")
        self.count = 1
        self.pod_pub = self.publisher(Float64, "chatter_pod", qos: 7)
        self.non_pod_pub = self.publisher(String, "chatter", qos: 7)
        self.create_wall_timer(ros.sec(1.0), self.on_timer)
    }

    #: Publish the next pair.
    pub fn on_timer(self) -> void {
        let pod = self.pod_pub.borrow_loaned_message()
        pod.data = float(self.count)
        self.get_logger().info(f"Publishing: '{pod.data:.6f}'")
        self.pod_pub.publish(pod)
        let non_pod = self.non_pod_pub.borrow_loaned_message()
        non_pod.data = f"Hello World: {self.count}"
        self.get_logger().info(f"Publishing: '{non_pod.data}'")
        self.non_pod_pub.publish(non_pod)
        self.count += 1
    }
}

#: The node of `matched_event_detect` that watches matched events on its publisher and
#: subscription.
pub class MatchedEventDetectNode extends Node {
    pub var any_subscription: bool
    pub var any_publisher: bool
    pub var promise: Future
    pub var pub_: any
    pub var sub: any

    pub fn init(self, pub_topic: str, sub_topic: str) {
        super.init("matched_event_detect_node")
        self.any_subscription = false
        self.any_publisher = false
        self.promise = Future()
        self.pub_ = self.create_publisher(
            String,
            pub_topic,
            10,
            event_callbacks: PublisherEventCallbacks(matched: self.on_pub_matched)
        )
        self.sub = self.create_subscription(
            String,
            sub_topic,
            fn(m: String) -> void {},
            10,
            event_callbacks: SubscriptionEventCallbacks(matched: self.on_sub_matched)
        )
    }

    #: A future completed by the next matched event.
    pub fn get_future(self) -> Future {
        self.promise = Future()
        return self.promise
    }

    #: The publisher's matched subscriptions changed.
    pub fn on_pub_matched(self, s: any) -> void {
        if self.any_subscription {
            if s.current_count == 0 {
                self.get_logger().info("Last subscription is disconnected.")
                self.any_subscription = false
            } else {
                self.get_logger().info(
                    f"The changed number of connected subscription is {s.current_count_change} and current number of connected subscription is {s.current_count}."
                )
            }
        } elif s.current_count != 0 {
            self.get_logger().info("First subscription is connected.")
            self.any_subscription = true
        }
        if not self.promise.done() { self.promise.set_result(true) }
    }

    #: The subscription's matched publishers changed.
    pub fn on_sub_matched(self, s: any) -> void {
        if self.any_publisher {
            if s.current_count == 0 {
                self.get_logger().info("Last publisher is disconnected.")
                self.any_publisher = false
            } else {
                self.get_logger().info(
                    f"The changed number of connected publisher is {s.current_count_change} and current number of connected publisher is {s.current_count}."
                )
            }
        } elif s.current_count != 0 {
            self.get_logger().info("First publisher is connected.")
            self.any_publisher = true
        }
        if not self.promise.done() { self.promise.set_result(true) }
    }
}

#: demo_nodes_cpp `matched_event_detect`: two subscriptions and two publishers come and go
#: while the detect node logs each matched event.
pub class MatchedEventDetect extends MatchedEventDetectNode {
    pub fn init(self) {
        let pub_topic = "pub_topic_matched_event_detect"
        let sub_topic = "sub_topic_matched_event_detect"
        super.init(pub_topic, sub_topic)
        let subs = Node("multi_sub_node", context: self.context)
        let pubs = Node("multi_pub_node", context: self.context)
        let ex = SingleThreadedExecutor(self.context)
        ex.add_node(self)
        ex.add_node(subs)
        ex.add_node(pubs)
        let wait = fn() -> void { ex.spin_until_future_complete(self.get_future(), 10.0) }
        subs.get_logger().info("Create a new subscription.")
        let sub1 = subs.create_subscription(String, pub_topic, fn(m: String) -> void {}, 10)
        wait()
        subs.get_logger().info("Create a new subscription.")
        let sub2 = subs.create_subscription(String, pub_topic, fn(m: String) -> void {}, 10)
        wait()
        subs.get_logger().info("Destroy a subscription.")
        subs.destroy_subscription(sub1)
        wait()
        subs.get_logger().info("Destroy a subscription.")
        subs.destroy_subscription(sub2)
        wait()
        pubs.get_logger().info("Create a new publisher.")
        let pub1 = pubs.create_publisher(String, sub_topic, 10)
        wait()
        pubs.get_logger().info("Create a new publisher.")
        let pub2 = pubs.create_publisher(String, sub_topic, 10)
        wait()
        pubs.get_logger().info("Destroy a publisher.")
        pubs.destroy_publisher(pub1)
        wait()
        pubs.get_logger().info("Destroy a publisher.")
        pubs.destroy_publisher(pub2)
        wait()
        ex.remove_node(self)
        self.context.shutdown("matched_event_detect is done")
    }
}

#: The node of `use_logger_service` whose level is changed remotely.
pub class LoggerServiceNode extends Node {
    pub fn init(self) {
        super.init("LoggerServiceNode", enable_logger_service: true)
        self.subscribe(String, "output", self.on_message, qos: 10)
    }

    #: Log the message at every level.
    pub fn on_message(self, msg: String) -> void {
        self.get_logger().debug(f"{msg.data} with DEBUG logger level.")
        self.get_logger().info(f"{msg.data} with INFO logger level.")
        self.get_logger().warn(f"{msg.data} with WARN logger level.")
        self.get_logger().error(f"{msg.data} with ERROR logger level.")
    }
}

#: demo_nodes_cpp `use_logger_service`: `TestNode` sets and reads `LoggerServiceNode`'s level
#: through the logger services and publishes a line at each level.
pub class UseLoggerService extends Node {
    pub var target: LoggerServiceNode
    pub var ex: SingleThreadedExecutor
    pub var pub_: any
    pub var set_client: any
    pub var get_client: any

    pub fn init(self) {
        let target = LoggerServiceNode()
        super.init("TestNode", context: target.context)
        self.target = target
        self.pub_ = self.publisher(String, "output", qos: 10)
        self.set_client = self.client(SetLoggerLevels, "LoggerServiceNode/set_logger_levels")
        self.get_client = self.client(GetLoggerLevels, "LoggerServiceNode/get_logger_levels")
        self.ex = SingleThreadedExecutor(self.context)
        self.ex.add_node(self.target)
        self.ex.add_node(self)
        let log = self.get_logger()
        log.info("Output with default logger level:")
        self.output("Output 1")
        self.report_level()
        let steps = [
            ("Output with debug logger level:", 10, "Output 2", "debug"),
            ("Output with warn logger level:", 30, "Output 3", "warn"),
            ("Output with error logger level:", 40, "Output 4", "error"),
        ]
        for (title, level, text, name) in steps {
            log.info(title)
            if self.set_level(level) {
                self.output(text)
            } else {
                log.error(f"Failed to set {name} logger level via logger service !")
            }
            self.report_level()
        }
        self.ex.remove_node(self.target)
        self.ex.remove_node(self)
        self.context.shutdown("use_logger_service is done")
    }

    #: Publish `text` and let the target log it for 200 ms.
    pub fn output(self, text: str) -> void {
        self.pub_.publish(String(data: text))
        self.ex.spin_until_future_complete(Future(), 0.2)
    }

    fn call(self, client: any, request: any) -> any {
        if not client.wait_for_service(2.0) { return null }
        let f = client.call_async(request)
        if not self.ex.spin_until_future_complete(f) { return null }
        return f.result()
    }

    #: Set the target's level through its service.
    pub fn set_level(self, level: int) -> bool {
        let r = self.call(
            self.set_client,
            SetLoggerLevels.Request(
                levels: [LoggerLevel(name: "LoggerServiceNode", level: level)]
            )
        )
        if r == null { return false }
        if not r.results[0].successful {
            self.get_logger().error(f"Failed to change logger level: {r.results[0].reason}")
            return false
        }
        return true
    }

    #: Log the target's level as the service reports it.
    pub fn report_level(self) -> void {
        let r = self.call(self.get_client, GetLoggerLevels.Request(names: ["LoggerServiceNode"]))
        if r == null {
            self.get_logger().error("Failed to get logger level via logger service !")
        } else {
            self.get_logger().info(f"Current logger level: {r.levels[0].level}")
        }
    }
}

fn _introspection_state(value: str) -> ServiceIntrospectionState {
    if value == "metadata" { return ServiceIntrospectionState.METADATA }
    if value == "contents" { return ServiceIntrospectionState.CONTENTS }
    return ServiceIntrospectionState.OFF
}

fn _check_introspection(name: str, parameters: list[Parameter]) -> SetParametersResult {
    for p in parameters {
        if p.name != name { continue }
        if p.type_ != ParameterType.STRING { return SetParametersResult(false, "must be a string") }
        let v: str = p.value
        if v != "disabled" and v != "metadata" and v != "contents" {
            return SetParametersResult(
                false,
                "must be one of 'disabled', 'metadata', or 'contents'"
            )
        }
    }
    return SetParametersResult(true)
}

#: demo_nodes_cpp `introspection_service`: add_two_ints with `service_configure_introspection`
#: switching service introspection between disabled, metadata and contents.
pub class IntrospectionServiceNode extends Node {
    pub var srv: any

    pub fn init(self) {
        super.init("introspection_service")
        self.srv = self.service(AddTwoInts, "add_two_ints", self.on_request)
        self.add_on_set_parameters_callback(fn(ps: list[Parameter]) -> SetParametersResult {
            return _check_introspection("service_configure_introspection", ps)
        })
        self.add_post_set_parameters_callback(self.on_params)
        self.declare_parameter("service_configure_introspection", "disabled")
    }

    #: Answer one request.
    pub fn on_request(self, req: any, resp: any) -> any {
        self.get_logger().info(f"Incoming request\na: {req.a} b: {req.b}")
        resp.sum = req.a + req.b
        return resp
    }

    #: Apply the introspection setting.
    pub fn on_params(self, parameters: list[Parameter]) -> void {
        for p in parameters {
            if p.name != "service_configure_introspection" { continue }
            self.srv.configure_introspection(
                self.get_clock(),
                QoS.system_default(),
                _introspection_state(p.value)
            )
        }
    }
}

#: demo_nodes_cpp `introspection_client`: asks for 2 + 3 every 500 ms, one request at a time, with
#: `client_configure_introspection` for the client side.
pub class IntrospectionClientNode extends Node {
    pub var add_client: any
    pub var in_progress: bool

    pub fn init(self) {
        super.init("introspection_client")
        self.add_client = self.client(AddTwoInts, "add_two_ints")
        self.in_progress = false
        self.add_on_set_parameters_callback(fn(ps: list[Parameter]) -> SetParametersResult {
            return _check_introspection("client_configure_introspection", ps)
        })
        self.add_post_set_parameters_callback(self.on_params)
        self.declare_parameter("client_configure_introspection", "disabled")
        self.create_wall_timer(ros.ms(500), self.on_timer)
    }

    #: Apply the introspection setting.
    pub fn on_params(self, parameters: list[Parameter]) -> void {
        for p in parameters {
            if p.name != "client_configure_introspection" { continue }
            self.add_client.configure_introspection(
                self.get_clock(),
                QoS.system_default(),
                _introspection_state(p.value)
            )
        }
    }

    #: Send a request when none is in flight.
    pub fn on_timer(self) -> void {
        if not self.add_client.service_is_ready() or self.in_progress { return }
        self.in_progress = true
        self.add_client.call_async(AddTwoInts.Request(a: 2, b: 3)).then(self.on_result)
    }

    #: The sum arrived.
    pub fn on_result(self, result: any) -> void {
        self.in_progress = false
        self.get_logger().info(f"Result of add_two_ints: {result.sum}")
    }
}

register_component("demo_nodes_cpp::AddTwoIntsClientAsync", AddTwoIntsClientAsync)
register_component("demo_nodes_cpp::OneOffTimerNode", OneOffTimerNode)
register_component("demo_nodes_cpp::ReuseTimerNode", ReuseTimerNode)
register_component("demo_nodes_cpp::ContentFilteringPublisher", ContentFilteringPublisher)
register_component("demo_nodes_cpp::ContentFilteringSubscriber", ContentFilteringSubscriber)
register_component("demo_nodes_cpp::SerializedMessageTalker", SerializedMessageTalker)
register_component("demo_nodes_cpp::SerializedMessageListener", SerializedMessageListener)
register_component("demo_nodes_cpp::LoanedMessageTalker", LoanedMessageTalker)
register_component("demo_nodes_cpp::MatchedEventDetect", MatchedEventDetect)
register_component("demo_nodes_cpp::UseLoggerService", UseLoggerService)
register_component("demo_nodes_cpp::IntrospectionServiceNode", IntrospectionServiceNode)
register_component("demo_nodes_cpp::IntrospectionClientNode", IntrospectionClientNode)
