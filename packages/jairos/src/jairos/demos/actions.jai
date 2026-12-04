#: ROS 2's `action_tutorials_cpp`: the Fibonacci action server and client, as components.
import jairos as ros
from jairos import Node, ActionServer, ActionClient, ServerGoalHandle, GoalResponse, CancelResponse
from jairos.component import register_component
from jairos.msg.action_tutorials_interfaces import Fibonacci
from jairos.msg.action_msgs import GoalStatus

fn _numbers(values: list[int]) -> str {
    var text = ""
    for v in values { text += f"{v} " }
    return text
}

#: One goal being executed: a step a second, as the tutorial's loop with `Rate(1)`.
pub class FibonacciRun {
    pub let node: Node
    pub let goal: ServerGoalHandle
    pub var sequence: list[int]
    pub var i: int
    pub var timer: any

    pub fn init(self, node: Node, goal: ServerGoalHandle) {
        self.node = node
        self.goal = goal
        self.sequence = [0, 1]
        self.i = 1
        self.timer = null
    }

    #: One iteration of the loop; the last one succeeds the goal.
    pub fn step(self) -> void {
        let order: int = self.goal.request.order
        if self.i >= order or not self.node.context.ok() {
            self.stop()
            if self.node.context.ok() {
                self.goal.succeed(Fibonacci.Result(sequence: self.sequence))
                self.node.get_logger().info("Goal succeeded")
            }
            return
        }
        if self.goal.is_canceling() {
            self.stop()
            self.goal.canceled(Fibonacci.Result(sequence: self.sequence))
            self.node.get_logger().info("Goal canceled")
            return
        }
        let n = self.sequence.len()
        self.sequence = self.sequence + [self.sequence[n - 1] + self.sequence[n - 2]]
        self.goal.publish_feedback(Fibonacci.Feedback(partial_sequence: self.sequence))
        self.node.get_logger().info("Publish feedback")
        self.i += 1
    }

    fn stop(self) -> void {
        if self.timer != null {
            self.node.destroy_timer(self.timer)
            self.timer = null
        }
    }
}

#: action_tutorials_cpp `fibonacci_action_server`: rejects orders above 46, accepts cancels.
pub class FibonacciActionServer extends Node {
    pub var server: ActionServer

    pub fn init(self) {
        super.init("fibonacci_action_server")
        self.server = ActionServer(
            self,
            Fibonacci,
            "fibonacci",
            self.execute,
            goal_callback: self.on_goal,
            cancel_callback: self.on_cancel
        )
    }

    #: A goal request.
    pub fn on_goal(self, goal: any) -> GoalResponse {
        self.get_logger().info(f"Received goal request with order {goal.order}")
        if goal.order > 46 { return GoalResponse.REJECT }
        return GoalResponse.ACCEPT
    }

    #: A cancel request.
    pub fn on_cancel(self, goal: ServerGoalHandle) -> CancelResponse {
        self.get_logger().info("Received request to cancel goal")
        return CancelResponse.ACCEPT
    }

    #: Start the loop; it finishes the goal from its timer.
    pub fn execute(self, goal: ServerGoalHandle) -> any {
        self.get_logger().info("Executing goal")
        let run = FibonacciRun(self, goal)
        run.step()
        if goal.is_active() { run.timer = self.create_wall_timer(ros.sec(1.0), run.step) }
        return null
    }
}

#: action_tutorials_cpp `fibonacci_action_client`: sends order 10 after 500 ms, logs feedback and
#: the result, then shuts down.
pub class FibonacciActionClient extends Node {
    pub var action_client: ActionClient
    pub var timer: any

    pub fn init(self) {
        super.init("fibonacci_action_client")
        self.action_client = ActionClient(self, Fibonacci, "fibonacci")
        self.timer = self.create_wall_timer(ros.ms(500), self.send_goal)
    }

    #: Send the goal (once).
    pub fn send_goal(self) -> void {
        self.timer.cancel()
        if not self.action_client.wait_for_server(10.0) {
            self.get_logger().error("Action server not available after waiting")
            self.context.shutdown("fibonacci_action_client gave up")
            return
        }
        self.get_logger().info("Sending goal")
        self.action_client.send_goal_async(
            Fibonacci.Goal(order: 10),
            feedback_callback: self.on_feedback,
            goal_response_callback: self.on_response,
            result_callback: self.on_result
        )
    }

    #: The server accepted or rejected the goal.
    pub fn on_response(self, handle: any) -> void {
        if not handle.accepted {
            self.get_logger().error("Goal was rejected by server")
        } else {
            self.get_logger().info("Goal accepted by server, waiting for result")
        }
    }

    #: One feedback message.
    pub fn on_feedback(self, msg: any) -> void {
        self.get_logger().info(
            f"Next number in sequence received: {_numbers(msg.feedback.partial_sequence)}"
        )
    }

    #: The result.
    pub fn on_result(self, response: any) -> void {
        if response.status == GoalStatus.STATUS_ABORTED {
            self.get_logger().error("Goal was aborted")
            return
        }
        if response.status == GoalStatus.STATUS_CANCELED {
            self.get_logger().error("Goal was canceled")
            return
        }
        if response.status != GoalStatus.STATUS_SUCCEEDED {
            self.get_logger().error("Unknown result code")
            return
        }
        self.get_logger().info(f"Result received: {_numbers(response.result.sequence)}")
        self.context.shutdown("fibonacci_action_client is done")
    }
}

register_component("action_tutorials_cpp::FibonacciActionServer", FibonacciActionServer)
register_component("action_tutorials_cpp::FibonacciActionClient", FibonacciActionClient)
