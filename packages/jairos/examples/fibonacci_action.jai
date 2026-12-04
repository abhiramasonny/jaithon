#: The ROS 2 action tutorial: a Fibonacci action server in its own isolate and a client that sends
#: a goal, prints feedback and the result, then sends a second goal and cancels it midway.
#:     ./jaithon run packages/jairos/examples/fibonacci_action.jai [-- --order 10]
import jairos as ros
from jairos import Context, Node, MultiThreadedExecutor, ActionServer, ActionClient, ServerGoalHandle, CancelResponse
from jairos.msg.example_interfaces import Fibonacci
from std.isolate import is_main
from std.os import argv

class FibonacciServer extends Node {
    var goals: list[ServerGoalHandle]
    var sequences: dict[int, list[int]]

    fn init(self) {
        super.init("fibonacci_action_server")
        self.goals = []
        self.sequences = {}
        ActionServer(self, Fibonacci, "fibonacci", self.execute, cancel_callback: self.on_cancel)
        self.every(ros.ms(100), self.step)
    }

    fn on_cancel(self, goal: ServerGoalHandle) -> CancelResponse {
        self.get_logger().info("Received cancel request")
        return CancelResponse.ACCEPT
    }

    fn execute(self, goal: ServerGoalHandle) -> any {
        self.get_logger().info(f"Executing goal of order {goal.request.order}")
        self.goals.push(goal)
        self.sequences[id(goal)] = [0, 1]
        return null
    }

    fn step(self) -> void {
        var running: list[ServerGoalHandle] = []
        for goal in self.goals {
            let seq = self.sequences[id(goal)]
            if goal.is_cancel_requested() {
                self.get_logger().info("Goal canceled")
                goal.canceled(Fibonacci.Result(sequence: seq))
            } elif seq.len() > goal.request.order {
                goal.succeed(Fibonacci.Result(sequence: seq))
            } else {
                let next = seq + [seq[seq.len() - 1] + seq[seq.len() - 2]]
                self.sequences[id(goal)] = next
                goal.publish_feedback(Fibonacci.Feedback(sequence: next))
                running.push(goal)
            }
        }
        self.goals = running
    }
}

fn server_isolate(ctx: Context) -> int {
    ros.init(context: ctx)
    ros.run(FibonacciServer())
    return 0
}

if is_main() {
    let args = argv()
    let at = if args.contains("--order") { args.index("--order") } else { -1 }
    let order = if at >= 0 and at + 1 < args.len() { args[at + 1].to_int() ?? 10 } else { 10 }
    let ctx = ros.init()
    let ex = MultiThreadedExecutor(context: ctx)
    ex.add_isolate(server_isolate, name: "fibonacci_server")
    let node = Node("fibonacci_action_client")
    ex.add_node(node)
    let log = node.get_logger()
    let client = ActionClient(node, Fibonacci, "fibonacci")
    client.wait_for_server()
    let goal = client.send_goal(
        Fibonacci.Goal(order: order),
        feedback_callback: |m| log.info(f"Received feedback: {m.feedback.sequence}")
    )
    log.info(if goal.accepted { "Goal accepted" } else { "Goal rejected" })
    let result = goal.get_result_async()
    ex.spin_until_future_complete(result)
    log.info(
        f"Result: {result.result().result.sequence} ({ros.status_name(result.result().status)})"
    )
    let second = client.send_goal(Fibonacci.Goal(order: 50))
    let stop_at = node.context.domain.time.steady_ns() + 350_000_000
    while node.context.domain.time.steady_ns() < stop_at { ex.spin_once(0.05) }
    let cancel = second.cancel_goal_async()
    ex.spin_until_future_complete(cancel)
    log.info(
        f"Cancel request answered with {cancel.result().goals_canceling.len()} goal(s) canceling"
    )
    let partial = second.get_result_async()
    ex.spin_until_future_complete(partial)
    log.info(
        f"Canceled goal result: {partial.result().result.sequence} ({ros.status_name(partial.result().status)})"
    )
    ros.shutdown()
    ex.join()
}
