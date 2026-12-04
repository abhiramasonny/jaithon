#: The ROS 2 Jazzy tutorial examples (ros2/examples: examples_rclcpp_minimal_*,
#: examples_rclcpp_multithreaded_executor and examples_rclpy_*) as components. The C++ and Python
#: variants differ in node names and log text, which these follow exactly.
import jairos as ros
from std.time import monotonic_ns
from jairos import Node, QoS, ActionServer, ActionClient, ServerGoalHandle, GoalResponse
from jairos import CancelResponse, Future, SingleThreadedExecutor, WaitSet, CallbackGroupType
from jairos.component import register_component
from jairos.msg.std_msgs import String
from jairos.msg.example_interfaces import AddTwoInts, Fibonacci
from jairos.msg.action_msgs import GoalStatus

fn _py_array(values: list[int]) -> str {
    return "array('i', [" + ", ".join(values.map(|v| str(v))) + "])"
}

#: `examples_rclcpp_minimal_publisher` (all variants): "Hello, world! <n>" on `topic` every 500 ms.
pub class CppPublisher extends Node {
    pub var count: int
    pub var pub_: any
    pub var label: str

    pub fn init(self, name: str = "minimal_publisher", label: str = "Publishing", qos: any = 10) {
        super.init(name)
        self.count = 0
        self.label = label
        self.pub_ = self.publisher(String, "topic", qos: qos)
        self.create_wall_timer(ros.ms(500), self.on_timer)
    }

    #: Publish the next message.
    pub fn on_timer(self) -> void {
        let msg = String(data: f"Hello, world! {self.count}")
        self.count += 1
        self.get_logger().info(f"{self.label}: '{msg.data}'")
        self.pub_.publish(msg)
    }
}

#: `publisher_member_function_with_wait_for_all_acked`: reliable, and waits for every subscriber to
#: acknowledge before shutting down.
pub class CppPublisherAcked extends CppPublisher {
    pub fn init(self) { super.init("minimal_publisher_with_wait_for_all_acked", qos: QoS(10)) }

    #: Wait for acknowledgements as the context goes down.
    pub fn destroy_node(self) -> void {
        if self.pub_.wait_for_all_acked(ros.ms(5000)) {
            self.get_logger().info("All subscribers acknowledge messages")
        } else {
            self.get_logger().info("Not all subscribers acknowledge messages during 5000 ms")
        }
        super.destroy_node()
    }
}

#: `examples_rclcpp_minimal_subscriber` (all variants): logs each message on `topic`.
pub class CppSubscriber extends Node {
    pub var label: str

    pub fn init(
        self,
        name: str = "minimal_subscriber",
        label: str = "I heard",
        statistics: bool = false
    ) {
        super.init(name, enable_topic_statistics: statistics)
        self.label = label
        self.subscribe(String, "topic", self.on_message, qos: 10)
    }

    #: One message.
    pub fn on_message(self, msg: String) -> void {
        self.get_logger().info(f"{self.label}: '{msg.data}'")
    }
}

#: `wait_set_subscriber`, `static_wait_set_subscriber` and `time_triggered_wait_set_subscriber`: the
#: subscription lives in a callback group the executor does not run, and a wait-set loop (501 ms
#: timeout, as the examples) takes from it; the time-triggered variant takes from a 500 ms timer in
#: that group instead and warns when nothing is there.
pub class WaitSetSubscriber extends Node {
    pub var sub: any
    pub var timer: any
    pub var wait_set: WaitSet

    pub fn init(self, name: str, time_triggered: bool = false) {
        super.init(name)
        let group = self.create_callback_group(CallbackGroupType.MUTUALLY_EXCLUSIVE, false)
        self.sub = self.subscribe(String, "topic", fn(m: String) -> void {}, qos: 10, group: group)
        self.wait_set = WaitSet(self.context)
        self.timer = null
        if time_triggered {
            self.timer = self.create_wall_timer(ros.ms(500), self.on_timer, group)
            self.wait_set.add_timer(self.timer)
        } else {
            self.wait_set.add_subscription(self.sub)
        }
    }

    #: Take one message on the timer, or warn.
    pub fn on_timer(self) -> void {
        let m = self.sub.take()
        if m == null {
            self.get_logger().warn("No message available")
        } else {
            self.get_logger().info(f"I heard: '{m.data}'")
        }
    }

    #: The wait-set loop, with the node's own executor entities served between waits.
    pub fn spin_driver(self, executor: any) -> bool {
        while self.context.ok() {
            let r = self.wait_set.wait(0.501)
            if r.is_empty() {
                self.get_logger().warn("Timeout. No message received after given wait-time")
            } elif self.timer != null {
                self.timer.execute()
            } else {
                let m = self.sub.take()
                if m != null { self.get_logger().info(f"I heard: '{m.data}'") }
            }
            executor.spin_once(0.0)
        }
        return true
    }
}

#: `subscriber_content_filtering`: only "Hello, world! 10", then 20, 30, ... pass the filter.
pub class CppContentFilteringSubscriber extends Node {
    pub var count: int
    pub var sub: any

    pub fn init(self) {
        super.init("minimal_contentfiltering_subscriber")
        self.count = 10
        self.sub = self.subscribe(
            String,
            "topic",
            self.on_message,
            qos: 10,
            content_filter: ("data = %0", [f"'Hello, world! {self.count}'"])
        )
        if not self.sub.is_cft_enabled() {
            self.get_logger().warn("Content filter is not enabled since it's not supported")
        } else {
            self.get_logger().info(
                f"Subscribed to topic \"{self.sub.get_topic_name()}\" with content filtering"
            )
            self.print_filter()
        }
    }

    #: One message; move the filter on by ten.
    pub fn on_message(self, msg: String) -> void {
        self.get_logger().info(f"I heard: '{msg.data}'")
        if self.sub.is_cft_enabled() {
            self.count += 10
            self.sub.set_content_filter("data = %0", [f"'Hello, world! {self.count}'"])
        }
        self.print_filter()
    }

    fn print_filter(self) -> void {
        if not self.sub.is_cft_enabled() { return }
        let (expression, params) = self.sub.get_content_filter()
        self.get_logger().info(
            f"Content filtering expression and parameter are \"{expression}\" and \"{params[0]}\""
        )
    }
}

#: `examples_rclcpp_minimal_timer`: "Hello, world!" every 500 ms.
pub class CppTimer extends Node {
    pub fn init(self) {
        super.init("minimal_timer")
        self.create_wall_timer(ros.ms(500), fn() -> void {
            self.get_logger().info("Hello, world!")
        })
    }
}

#: `examples_rclcpp_minimal_service` `service_main`.
pub class CppService extends Node {
    pub fn init(self) {
        super.init("minimal_service")
        self.service(AddTwoInts, "add_two_ints", self.on_request)
    }

    #: One request.
    pub fn on_request(self, req: any, resp: any) -> any {
        self.get_logger().info(f"request: {req.a} + {req.b}")
        resp.sum = req.a + req.b
        return resp
    }
}

#: `examples_rclcpp_minimal_client` `client_main`: 41 + 1, then exit.
pub class CppClient extends Node {
    pub fn init(self) {
        super.init("minimal_client")
        let c = self.client(AddTwoInts, "add_two_ints")
        while not c.wait_for_service(1.0) {
            if not self.context.ok() {
                self.get_logger().error("client interrupted while waiting for service to appear.")
                return
            }
            self.get_logger().info("waiting for service to appear...")
        }
        let f = c.call_async(AddTwoInts.Request(a: 41, b: 1))
        if not ros.spin_until_future_complete(self, f) {
            self.get_logger().error("service call failed :(")
        } else {
            self.get_logger().info(f"result of 41 + 1 = {f.result().sum}")
        }
        self.context.shutdown("client_main is done")
    }
}

#: `composition_publisher` (and the publisher of `composition_composed`).
pub class CompositionPublisher extends CppPublisher {
    pub fn init(self) { super.init("publisher_node", "Publisher") }
}

#: `composition_subscriber`.
pub class CompositionSubscriber extends CppSubscriber {
    pub fn init(self) { super.init("subscriber_node", "Subscriber") }
}

#: `composition_composed`: both in one executor.
pub class CompositionComposed extends CompositionPublisher {
    pub var other: Node

    pub fn init(self) {
        super.init()
        self.other = CompositionSubscriber()
    }

    #: The subscriber spins after the publisher.
    pub fn spin_driver(self, executor: any) -> bool {
        executor.add_node(self.other)
        return false
    }
}

#: One Fibonacci goal at a step a second, as the examples' loops with `Rate(1)`.
pub class FibonacciLoop {
    pub let node: Node
    pub let goal: ServerGoalHandle
    pub let style: str
    pub var sequence: list[int]
    pub var i: int
    pub var timer: any

    pub fn init(self, node: Node, goal: ServerGoalHandle, style: str) {
        self.node = node
        self.goal = goal
        self.style = style
        self.sequence = [0, 1]
        self.i = 1
        self.timer = null
    }

    fn log(self, text: str) -> void {
        if self.style == "server" {
            ros.get_logger("server").info(text)
        } else {
            self.node.get_logger().info(text)
        }
    }

    #: One iteration.
    pub fn step(self) -> void {
        let order: int = self.goal.request.order
        if self.i >= order {
            self.stop()
            self.goal.succeed(Fibonacci.Result(sequence: self.sequence))
            if self.style == "py" {
                self.log(f"Returning result: {_py_array(self.sequence)}")
            } else {
                self.log("Goal Succeeded")
            }
            return
        }
        if self.goal.is_canceling() {
            self.stop()
            self.goal.canceled(Fibonacci.Result(sequence: self.sequence))
            self.log(if self.style == "py" { "Goal canceled" } else { "Goal Canceled" })
            return
        }
        let n = self.sequence.len()
        self.sequence = self.sequence + [self.sequence[n - 1] + self.sequence[n - 2]]
        self.goal.publish_feedback(Fibonacci.Feedback(sequence: self.sequence))
        if self.style == "py" {
            self.log(f"Publishing feedback: {_py_array(self.sequence)}")
        } else {
            self.log("Publish Feedback")
        }
        self.i += 1
    }

    fn stop(self) -> void {
        if self.timer != null {
            self.node.destroy_timer(self.timer)
            self.timer = null
        }
    }
}

#: The examples' Fibonacci action servers. `style` is "member" (`action_server_member_functions`),
#: "server" (`action_server_not_composable`, logger `server`) or "py" (the rclpy servers);
#: `defer_s` delays execution (`server_defer`); `log_goals` is false for `server_not_composable`.
pub class FibonacciServer extends Node {
    pub var style: str
    pub var defer_s: float
    pub var log_goals: bool
    pub var server: ActionServer

    pub fn init(self, style: str = "member", defer_s: float = 0.0, log_goals: bool = true) {
        super.init("minimal_action_server")
        self.style = style
        self.defer_s = defer_s
        self.log_goals = log_goals
        self.server = ActionServer(
            self,
            Fibonacci,
            "fibonacci",
            self.execute,
            goal_callback: self.on_goal,
            cancel_callback: self.on_cancel,
            handle_accepted_callback: self.on_accepted
        )
    }

    fn log(self, text: str) -> void {
        if self.style == "server" {
            ros.get_logger("server").info(text)
        } else {
            self.get_logger().info(text)
        }
    }

    #: A goal request.
    pub fn on_goal(self, goal: any) -> GoalResponse {
        if self.log_goals {
            if self.style == "py" {
                self.log("Received goal request")
            } elif self.style == "server" {
                self.log(f"Got goal request with order {goal.order}")
            } else {
                self.log(f"Received goal request with order {goal.order}")
            }
        }
        if self.style != "py" and goal.order > 9000 { return GoalResponse.REJECT }
        return GoalResponse.ACCEPT
    }

    #: A cancel request.
    pub fn on_cancel(self, goal: ServerGoalHandle) -> CancelResponse {
        self.log(if self.style == "py" {
            "Received cancel request"
        } elif self.style == "server" {
            "Got request to cancel goal"
        } else {
            "Received request to cancel goal"
        })
        return CancelResponse.ACCEPT
    }

    #: Execute now or after the deferral.
    pub fn on_accepted(self, goal: ServerGoalHandle) -> void {
        if self.defer_s <= 0.0 {
            goal.execute()
            return
        }
        self.log("Deferring execution...")
        var t: any = null
        t = self.create_wall_timer(ros.sec(self.defer_s), fn() -> void {
            self.destroy_timer(t)
            goal.execute()
        })
    }

    #: Start the one-second loop.
    pub fn execute(self, goal: ServerGoalHandle) -> any {
        self.log(if self.style == "py" { "Executing goal..." } else { "Executing goal" })
        let run = FibonacciLoop(self, goal, self.style)
        run.step()
        if goal.is_active() { run.timer = self.create_wall_timer(ros.sec(1.0), run.step) }
        return null
    }
}

#: rclpy `server_defer`.
pub class FibonacciServerDefer extends FibonacciServer {
    pub fn init(self) { super.init("py", 3.0) }
}

#: rclpy `server`, `server_queue_goals` and `server_single_goal` (one goal at a time here).
pub class FibonacciServerPy extends FibonacciServer {
    pub fn init(self) { super.init("py") }
}

#: rclpy `server_not_composable` (default goal callback: no "Received goal request").
pub class FibonacciServerPyNotComposable extends FibonacciServer {
    pub fn init(self) { super.init("py", 0.0, false) }
}

#: rclcpp `action_server_not_composable`.
pub class FibonacciServerNotComposable extends FibonacciServer {
    pub fn init(self) { super.init("server") }
}

#: The examples' Fibonacci action clients, by `mode`: "member" (`action_client_member_functions`),
#: "plain" (`action_client_not_composable`), "feedback" (`..._with_feedback`), "cancel"
#: (`..._with_cancel`), "py", "py_plain" (`client_not_composable`) and "py_cancel" (`client_cancel`).
pub class FibonacciClient extends Node {
    pub var mode: str
    pub var action_client: ActionClient
    pub var handle: any
    pub var timer: any

    pub fn init(self, mode: str) {
        super.init("minimal_action_client")
        self.mode = mode
        self.action_client = ActionClient(self, Fibonacci, "fibonacci")
        self.handle = null
        self.timer = null
        if mode == "member" {
            self.timer = self.create_wall_timer(ros.ms(500), self.send_member)
        } elif mode.starts_with("py") {
            self.run_py()
        } else {
            self.run_plain()
        }
    }

    fn done(self, why: str) -> void { self.context.shutdown(why) }

    fn numbers(self, result: any) -> void {
        for n in result.sequence { self.get_logger().info(f"{n}") }
    }

    #: `action_client_member_functions`: callbacks, then shutdown.
    pub fn send_member(self) -> void {
        self.timer.cancel()
        if not self.action_client.wait_for_server(10.0) {
            self.get_logger().error("Action server not available after waiting")
            self.done("no server")
            return
        }
        self.get_logger().info("Sending goal")
        self.action_client.send_goal_async(Fibonacci.Goal(order: 10), feedback_callback: fn(m: any) -> void {
            let s: list[int] = m.feedback.sequence
            self.get_logger().info(f"Next number in sequence received: {s[s.len() - 1]}")
        }, goal_response_callback: fn(h: any) -> void {
            if not h.accepted {
                self.get_logger().error("Goal was rejected by server")
            } else {
                self.get_logger().info("Goal accepted by server, waiting for result")
            }
        }, result_callback: fn(r: any) -> void {
            if r.status != GoalStatus.STATUS_SUCCEEDED {
                self.get_logger().error(if r.status == GoalStatus.STATUS_ABORTED {
                    "Goal was aborted"
                } elif r.status == GoalStatus.STATUS_CANCELED {
                    "Goal was canceled"
                } else {
                    "Unknown result code"
                })
                return
            }
            self.get_logger().info("Result received")
            self.numbers(r.result)
            self.done("result received")
        })
    }

    fn wait(self, f: Future, timeout: any = null) -> bool {
        return ros.spin_until_future_complete(self, f, timeout)
    }

    #: The not-composable C++ clients: a straight-line main.
    pub fn run_plain(self) -> void {
        if not self.action_client.wait_for_server(20.0) {
            self.get_logger().error("Action server not available after waiting")
            return self.done("no server")
        }
        self.get_logger().info("Sending goal")
        let feedback = if self.mode == "feedback" {
            fn(m: any) -> void {
                let s: list[int] = m.feedback.sequence
                self.get_logger().info(f"Next number in sequence received: {s[s.len() - 1]}")
            }
        } else {
            null
        }
        let sent = self.action_client.send_goal_async(
            Fibonacci.Goal(order: 10),
            feedback_callback: feedback
        )
        if not self.wait(sent) {
            self.get_logger().error("send goal call failed :(")
            return self.done("failed")
        }
        let h = sent.result()
        if not h.accepted {
            self.get_logger().error("Goal was rejected by server")
            return self.done("rejected")
        }
        let result = h.get_result_async()
        if self.mode == "cancel" {
            if not self.wait(result, 3.0) {
                self.get_logger().info("canceling goal")
                let c = h.cancel_goal_async()
                if not self.wait(c) {
                    self.get_logger().error("failed to cancel goal")
                    return self.done("failed")
                }
                self.get_logger().info("goal is being canceled")
            }
        }
        self.get_logger().info("Waiting for result")
        if not self.wait(result) {
            self.get_logger().error("get result call failed :(")
            return self.done("failed")
        }
        let r = result.result()
        if r.status != GoalStatus.STATUS_SUCCEEDED {
            self.get_logger().error(if r.status == GoalStatus.STATUS_ABORTED {
                "Goal was aborted"
            } elif r.status == GoalStatus.STATUS_CANCELED {
                "Goal was canceled"
            } else {
                "Unknown result code"
            })
            return self.done("not succeeded")
        }
        self.get_logger().info("result received")
        self.numbers(r.result)
        self.done("result received")
    }

    #: The rclpy clients.
    pub fn run_py(self) -> void {
        self.get_logger().info("Waiting for action server...")
        self.action_client.wait_for_server()
        self.get_logger().info("Sending goal request...")
        let sent = self.action_client.send_goal_async(Fibonacci.Goal(order: 10), feedback_callback: fn(m: any) -> void {
            self.get_logger().info(f"Received feedback: {_py_array(m.feedback.sequence)}")
        })
        self.wait(sent)
        let h = sent.result()
        if not h.accepted {
            self.get_logger().info("Goal rejected :(")
            return self.done("rejected")
        }
        self.get_logger().info("Goal accepted :)")
        self.handle = h
        let result = h.get_result_async()
        if self.mode == "py_cancel" {
            self.wait(result, 2.0)
            self.get_logger().info("Canceling goal")
            let c = h.cancel_goal_async()
            self.wait(c)
            if c.result().goals_canceling.len() > 0 {
                self.get_logger().info("Goal successfully canceled")
            } else {
                self.get_logger().info("Goal failed to cancel")
            }
            return self.done("canceled")
        }
        self.wait(result)
        let r = result.result()
        if r.status == GoalStatus.STATUS_SUCCEEDED {
            self.get_logger().info(f"Goal succeeded! Result: {_py_array(r.result.sequence)}")
        } elif self.mode == "py_plain" {
            self.get_logger().info(f"Goal failed with status code: {r.status}")
        } else {
            self.get_logger().info(f"Goal failed with status: {r.status}")
        }
        self.done("result")
    }
}

#: `action_client_member_functions`.
pub class FibonacciClientMember extends FibonacciClient {
    pub fn init(self) { super.init("member") }
}

#: `action_client_not_composable`.
pub class FibonacciClientPlain extends FibonacciClient {
    pub fn init(self) { super.init("plain") }
}

#: `action_client_not_composable_with_feedback`.
pub class FibonacciClientFeedback extends FibonacciClient {
    pub fn init(self) { super.init("feedback") }
}

#: `action_client_not_composable_with_cancel`.
pub class FibonacciClientCancel extends FibonacciClient {
    pub fn init(self) { super.init("cancel") }
}

#: rclpy `client`.
pub class FibonacciClientPy extends FibonacciClient {
    pub fn init(self) { super.init("py") }
}

#: rclpy `client_not_composable`.
pub class FibonacciClientPyPlain extends FibonacciClient {
    pub fn init(self) { super.init("py_plain") }
}

#: rclpy `client_cancel`.
pub class FibonacciClientPyCancel extends FibonacciClient {
    pub fn init(self) { super.init("py_cancel") }
}

#: `examples_rclcpp_multithreaded_executor`: a publisher and two subscriptions in separate callback
#: groups. jaiROS runs a node's callbacks in one isolate, so both subscriptions report one thread.
pub class MultithreadedExecutorDemo extends Node {
    pub var count: int
    pub var pub_: any
    pub var dual: Node

    pub fn init(self) {
        super.init("PublisherNode")
        self.count = 0
        self.pub_ = self.publisher(String, "topic", qos: 10)
        self.create_wall_timer(ros.ms(500), self.on_timer)
        self.dual = Node("DualThreadedNode", context: self.context)
        let thread = __prim__.isolate_id()
        for _ in 0..2 {
            self.dual.subscribe(String, "topic", fn(m: String) -> void {
                self.dual.get_logger().info(f"THREAD {thread} => Heard '{m.data}' at {ros.Time(nanoseconds: __prim__.time_wall()).nanoseconds}")
            }, qos: 10)
        }
    }

    #: Publish the next message.
    pub fn on_timer(self) -> void {
        let msg = String(data: f"Hello World! {self.count}")
        self.count += 1
        self.get_logger().info(f"\n<<THREAD {__prim__.isolate_id()}>> Publishing '{msg.data}'")
        self.pub_.publish(msg)
    }

    #: The subscriber node spins in the same executor.
    pub fn spin_driver(self, executor: any) -> bool {
        executor.add_node(self.dual)
        return false
    }
}

#: rclpy minimal publishers (all variants): 'Hello World: <n>' on `topic` every 0.5 s.
pub class PyPublisher extends Node {
    pub var i: int
    pub var pub_: any

    pub fn init(self, name: str = "minimal_publisher", topic: str = "topic", period: float = 0.5) {
        super.init(name)
        self.i = 0
        self.pub_ = self.publisher(String, topic, qos: 10)
        self.create_wall_timer(ros.sec(period), self.on_timer)
    }

    #: Publish the next message.
    pub fn on_timer(self) -> void {
        let msg = String(data: f"Hello World: {self.i}")
        self.i += 1
        self.get_logger().info(f"Publishing: \"{msg.data}\"")
        self.pub_.publish(msg)
    }
}

#: rclpy `publisher_member_function_with_wait_for_all_acked`.
pub class PyPublisherAcked extends PyPublisher {
    pub fn init(self) { super.init("minimal_publisher_with_wait_for_all_acked") }
}

#: rclpy minimal subscribers (all variants).
pub class PySubscriber extends Node {
    pub fn init(self, name: str = "minimal_subscriber", topic: str = "topic") {
        super.init(name)
        self.subscribe(String, topic, fn(m: String) -> void {
            self.get_logger().info(f"I heard: \"{m.data}\"")
        }, qos: 10)
    }
}

#: rclpy minimal services.
pub class PyService extends Node {
    pub fn init(self) {
        super.init("minimal_service")
        self.service(AddTwoInts, "add_two_ints", self.on_request)
    }

    #: One request.
    pub fn on_request(self, req: any, resp: any) -> any {
        resp.sum = req.a + req.b
        self.get_logger().info(f"Incoming request\na: {req.a} b: {req.b}")
        return resp
    }
}

#: rclpy minimal clients: 41 + 1 under the node name of each variant, then exit.
pub class PyClient extends Node {
    pub fn init(self, name: str = "minimal_client") {
        super.init(name)
        let c = self.client(AddTwoInts, "add_two_ints")
        while not c.wait_for_service(1.0) {
            self.get_logger().info("service not available, waiting again...")
        }
        let f = c.call_async(AddTwoInts.Request(a: 41, b: 1))
        ros.spin_until_future_complete(self, f)
        self.get_logger().info(f"Result of add_two_ints: for 41 + 1 = {f.result().sum}")
        self.context.shutdown("client is done")
    }
}

#: rclpy `client_async` and `client_async_member_function`.
pub class PyClientAsync extends PyClient {
    pub fn init(self) { super.init("minimal_client_async") }
}

#: examples_rclpy_executors `talker`: chatter every second.
pub class PyTalker extends PyPublisher {
    pub fn init(self) { super.init("talker", "chatter", 1.0) }
}

#: examples_rclpy_executors `listener`.
pub class PyListener extends PySubscriber {
    pub fn init(self) { super.init("listener", "chatter") }
}

#: examples_rclpy_executors `composed`: talker and listener in one executor.
pub class PyComposed extends PyTalker {
    pub var other: Node

    pub fn init(self) {
        super.init()
        self.other = PyListener()
    }

    #: The listener spins after the talker.
    pub fn spin_driver(self, executor: any) -> bool {
        executor.add_node(self.other)
        return false
    }
}

#: examples_rclpy_executors `custom_callback_group`: a 10 Hz talker throttled by a token bucket of
#: ten that refills one token every 0.5 s.
pub class PyThrottledTalker extends PyPublisher {
    pub var bucket: int

    pub fn init(self) {
        super.init("intermittent_talker", "chatter", 0.1)
        self.bucket = 10
        self.create_wall_timer(ros.sec(0.5), fn() -> void {
            if self.bucket < 10 {
                self.bucket += 1
            }
        })
    }

    #: Publish when the bucket allows.
    pub fn on_timer(self) -> void {
        if self.bucket <= 0 { return }
        self.bucket -= 1
        super.on_timer()
    }
}

register_component("examples_rclcpp_minimal_publisher::Publisher", CppPublisher)
register_component("examples_rclcpp_minimal_publisher::PublisherAcked", CppPublisherAcked)
register_component("examples_rclcpp_minimal_subscriber::Subscriber", CppSubscriber)
register_component("examples_rclcpp_minimal_subscriber::SubscriberStatistics", fn() -> any {
    return CppSubscriber("minimal_subscriber_with_topic_statistics", statistics: true)
})
register_component("examples_rclcpp_minimal_subscriber::StaticWaitSet", fn() -> any {
    return WaitSetSubscriber("static_wait_set_subscriber")
})
register_component("examples_rclcpp_minimal_subscriber::TimeTriggeredWaitSet", fn() -> any {
    return WaitSetSubscriber("time_triggered_wait_set_subscriber", true)
})
register_component("examples_rclcpp_minimal_subscriber::WaitSet", fn() -> any {
    return WaitSetSubscriber("wait_set_subscriber")
})
register_component(
    "examples_rclcpp_minimal_subscriber::ContentFiltering",
    CppContentFilteringSubscriber
)
register_component("examples_rclcpp_minimal_timer::Timer", CppTimer)
register_component("examples_rclcpp_minimal_service::Service", CppService)
register_component("examples_rclcpp_minimal_client::Client", CppClient)
register_component("examples_rclcpp_minimal_composition::Publisher", CompositionPublisher)
register_component("examples_rclcpp_minimal_composition::Subscriber", CompositionSubscriber)
register_component("examples_rclcpp_minimal_composition::Composed", CompositionComposed)
register_component("examples_rclcpp_minimal_action_server::Member", FibonacciServer)
register_component(
    "examples_rclcpp_minimal_action_server::NotComposable",
    FibonacciServerNotComposable
)
register_component("examples_rclcpp_minimal_action_client::Member", FibonacciClientMember)
register_component("examples_rclcpp_minimal_action_client::NotComposable", FibonacciClientPlain)
register_component("examples_rclcpp_minimal_action_client::WithFeedback", FibonacciClientFeedback)
register_component("examples_rclcpp_minimal_action_client::WithCancel", FibonacciClientCancel)
register_component("examples_rclcpp_multithreaded_executor::Demo", MultithreadedExecutorDemo)
register_component("examples_rclpy_minimal_publisher::Publisher", PyPublisher)
register_component("examples_rclpy_minimal_publisher::PublisherAcked", PyPublisherAcked)
register_component("examples_rclpy_minimal_subscriber::Subscriber", PySubscriber)
register_component("examples_rclpy_minimal_service::Service", PyService)
register_component("examples_rclpy_minimal_client::Client", PyClient)
register_component("examples_rclpy_minimal_client::ClientAsync", PyClientAsync)
register_component("examples_rclpy_minimal_action_server::Server", FibonacciServerPy)
register_component("examples_rclpy_minimal_action_server::Defer", FibonacciServerDefer)
register_component(
    "examples_rclpy_minimal_action_server::NotComposable",
    FibonacciServerPyNotComposable
)
register_component("examples_rclpy_minimal_action_client::Client", FibonacciClientPy)
register_component("examples_rclpy_minimal_action_client::NotComposable", FibonacciClientPyPlain)
register_component("examples_rclpy_minimal_action_client::Cancel", FibonacciClientPyCancel)
register_component("examples_rclpy_executors::Talker", PyTalker)
register_component("examples_rclpy_executors::Listener", PyListener)
register_component("examples_rclpy_executors::Composed", PyComposed)
register_component("examples_rclpy_executors::CustomCallbackGroup", PyThrottledTalker)
