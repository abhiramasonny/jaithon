#: `jros action send_goal`, through one hidden node.
from jairos.action import ActionClient, status_name
from .args import Parser, eprint, expand
from .live import Live, emit
from .msgfmt import resolve, full_name, parse_values, build, message_yaml, Abbrev

#: `jros action send_goal [-h] [-f] action_name action_type goal`.
pub fn cmd_send_goal(args: list[str]) -> int {
    let p = Parser("jros action send_goal", "Send an action goal")
    p.flag("-f --feedback", "feedback", help: "Echo feedback messages for the goal")
    p.positional("action_name", help: "Name of the ROS action (e.g. '/fibonacci')")
    p.positional(
        "action_type",
        help: "Type of the ROS action (e.g. 'example_interfaces/action/Fibonacci')"
    )
    p.positional("goal", help: "Goal request values in YAML format (e.g. '{order: 10}')")
    let a = p.parse(args)
    if a == null { return p.status }
    let name = expand(a["action_name"])
    let action = resolve(full_name(a["action_type"], ["action"]), ["action"])
    let values = parse_values(a["goal"])
    let abbrev = Abbrev(0)
    let goal = build(action.Goal, values)
    let goal_type: str = action.Goal.TYPE_NAME
    let result_type: str = action.Result.TYPE_NAME
    let feedback_type: str = action.Feedback.TYPE_NAME
    let live = Live()
    try {
        let client = ActionClient(live.node, action, name)
        emit("Waiting for an action server to become available...")
        client.wait_for_server()
        emit(f"Sending goal:\n     {message_yaml(goal, goal_type, abbrev)}")
        let show = a["feedback"]
        let on_feedback = fn(msg: any) -> void {
            if show {
                emit(f"Feedback:\n    {message_yaml(msg.feedback, feedback_type, abbrev)}")
            }
        }
        let handle = client.send_goal(goal, feedback_callback: on_feedback)
        if not handle.accepted {
            emit("Goal was rejected.")
            return 1
        }
        emit(f"Goal accepted with ID: {bytes(handle.goal_id.uuid).hex()}\n")
        let f = handle.get_result_async()
        live.spin_until(|| f.done(), -1.0)
        live.spin_for(0.1)
        let response = f.result()
        emit(f"Result:\n    {message_yaml(response.result, result_type, abbrev)}")
        emit(f"Goal finished with status: {status_name(response.status)}")
    } finally {
        live.close()
    }
    return 0
}
