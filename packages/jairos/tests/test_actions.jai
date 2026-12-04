#: Actions: goal acceptance, execution with feedback, the goal state machine, cancel rules, result
#: caching and expiry, goal policies, graph queries and a server in another isolate.
import jairos as ros
from jairos import Context, Node, TimeSource, Future, SingleThreadedExecutor, MultiThreadedExecutor
from jairos import ActionServer, ActionClient, ServerGoalHandle, ClientGoalHandle, GoalResponse, CancelResponse
from jairos import GoalTransitionError, goal_transition, SyncCallError
from jairos.msg.example_interfaces import Fibonacci
from jairos.msg.action_msgs import GoalStatus, GoalStatusArray, CancelGoal
from std.time import monotonic_ns
from std.test import assert_eq, assert_true, assert_false, assert_throws

fn fresh() -> Context { return Context(args: [], time: TimeSource.manual_at()) }

fn quiet(ctx: Context, name: str) -> Node { return Node(name, context: ctx, enable_rosout: false) }

fn fib(order: int) -> list[int] {
    var s = [0, 1]
    for i in 1..order { s.push(s[i] + s[i - 1]) }
    return s
}

fn sync_execute(goal_handle: ServerGoalHandle) -> any {
    var seq = [0, 1]
    for i in 1..goal_handle.request.order {
        seq.push(seq[i] + seq[i - 1])
        goal_handle.publish_feedback(Fibonacci.Feedback(sequence: list(seq)))
    }
    goal_handle.succeed()
    return Fibonacci.Result(sequence: seq)
}

class Rig {
    pub let ctx: Context
    pub let server_node: Node
    pub let client_node: Node
    pub let ex: SingleThreadedExecutor

    pub fn init(self) {
        self.ctx = fresh()
        self.server_node = quiet(self.ctx, "fib_server")
        self.client_node = quiet(self.ctx, "fib_client")
        self.ex = SingleThreadedExecutor(self.ctx)
        self.ex.add_node(self.server_node)
        self.ex.add_node(self.client_node)
    }

    pub fn wait(self, f: Future) -> any {
        assert_true(self.ex.spin_until_future_complete(f, 2.0))
        return f.result()
    }
}

fn test_goal_feedback_and_result() -> void {
    let r = Rig()
    ActionServer(r.server_node, Fibonacci, "fibonacci", sync_execute)
    let client = ActionClient(r.client_node, Fibonacci, "fibonacci")
    assert_true(client.wait_for_server(1.0))
    var feedback: list[int] = []
    let h: ClientGoalHandle = r.wait(
        client.send_goal_async(
            Fibonacci.Goal(order: 5),
            feedback_callback: |m| feedback.push(m.feedback.sequence.len())
        )
    )
    assert_true(h.accepted)
    let res = r.wait(h.get_result_async())
    assert_eq(res.status, GoalStatus.STATUS_SUCCEEDED)
    assert_eq(res.result.sequence, fib(5))
    r.ex.spin_all()
    assert_eq(feedback, [3, 4, 5, 6])
    assert_eq(h.status, GoalStatus.STATUS_SUCCEEDED)
    r.ctx.shutdown()
}

fn test_state_machine_transitions() -> void {
    assert_eq(goal_transition(GoalStatus.STATUS_ACCEPTED, "execute"), GoalStatus.STATUS_EXECUTING)
    assert_eq(
        goal_transition(GoalStatus.STATUS_ACCEPTED, "cancel_goal"),
        GoalStatus.STATUS_CANCELING
    )
    assert_eq(goal_transition(GoalStatus.STATUS_EXECUTING, "succeed"), GoalStatus.STATUS_SUCCEEDED)
    assert_eq(goal_transition(GoalStatus.STATUS_CANCELING, "abort"), GoalStatus.STATUS_ABORTED)
    assert_eq(goal_transition(GoalStatus.STATUS_CANCELING, "canceled"), GoalStatus.STATUS_CANCELED)
    assert_eq(goal_transition(GoalStatus.STATUS_EXECUTING, "canceled"), -1)
    assert_eq(goal_transition(GoalStatus.STATUS_ACCEPTED, "succeed"), -1)
    assert_eq(goal_transition(GoalStatus.STATUS_SUCCEEDED, "abort"), -1)
}

class Stepper {
    pub var handles: list[ServerGoalHandle]
    pub var log: list[str]

    pub fn init(self) {
        self.handles = []
        self.log = []
    }

    pub fn execute(self, gh: ServerGoalHandle) -> any {
        self.handles.push(gh)
        return null
    }

    pub fn tick(self) -> void {
        for gh in self.handles {
            if not gh.is_active() { continue }
            if gh.is_cancel_requested() {
                self.log.push("canceled")
                gh.canceled(Fibonacci.Result(sequence: [-1]))
            } else {
                gh.publish_feedback(Fibonacci.Feedback(sequence: [1]))
            }
        }
    }
}

fn test_cancel_while_executing() -> void {
    let r = Rig()
    let st = Stepper()
    ActionServer(
        r.server_node,
        Fibonacci,
        "steps",
        st.execute,
        cancel_callback: |gh| CancelResponse.ACCEPT
    )
    r.server_node.every(ros.ms(10), st.tick)
    let client = ActionClient(r.client_node, Fibonacci, "steps")
    var feedback = 0
    let h: ClientGoalHandle = r.wait(client.send_goal_async(Fibonacci.Goal(order: 3), feedback_callback: fn(m: any) -> void {
        feedback += 1
    }))
    r.ex.spin_all()
    assert_eq(st.handles[0].status, GoalStatus.STATUS_EXECUTING)
    r.ctx.domain.time.advance(ros.ms(10))
    r.ex.spin_all()
    assert_eq(feedback, 1)
    let c = r.wait(h.cancel_goal_async())
    assert_eq(c.return_code, CancelGoal.Response.ERROR_NONE)
    assert_eq(c.goals_canceling.len(), 1)
    assert_eq(st.handles[0].status, GoalStatus.STATUS_CANCELING)
    r.ctx.domain.time.advance(ros.ms(10))
    let res = r.wait(h.get_result_async())
    assert_eq(res.status, GoalStatus.STATUS_CANCELED)
    assert_eq(res.result.sequence, [-1])
    assert_eq(st.log, ["canceled"])
    let again = r.wait(h.cancel_goal_async())
    assert_eq(again.return_code, CancelGoal.Response.ERROR_GOAL_TERMINATED)
    r.ctx.shutdown()
}

fn test_reject_goal_and_reject_cancel() -> void {
    let r = Rig()
    let st = Stepper()
    ActionServer(r.server_node, Fibonacci, "picky", st.execute, goal_callback: |g| if g.order > 10 {
        GoalResponse.REJECT
    } else {
        GoalResponse.ACCEPT
    })
    let client = ActionClient(r.client_node, Fibonacci, "picky")
    let no: ClientGoalHandle = r.wait(client.send_goal_async(Fibonacci.Goal(order: 50)))
    assert_false(no.accepted)
    let yes: ClientGoalHandle = r.wait(client.send_goal_async(Fibonacci.Goal(order: 5)))
    assert_true(yes.accepted)
    let c = r.wait(yes.cancel_goal_async())
    assert_eq(c.return_code, CancelGoal.Response.ERROR_REJECTED)
    let unknown = r.wait(
        client.cancel_client.call_async(
            CancelGoal.Request(
                goal_info: ros.ServerGoalHandle(null, ros.new_goal_uuid(), null, ros.Time()).goal_info()
            )
        )
    )
    assert_eq(unknown.return_code, CancelGoal.Response.ERROR_UNKNOWN_GOAL_ID)
    r.ctx.shutdown()
}

fn test_cancel_all_and_cancel_before_stamp() -> void {
    let r = Rig()
    let st = Stepper()
    ActionServer(
        r.server_node,
        Fibonacci,
        "many",
        st.execute,
        cancel_callback: |gh| CancelResponse.ACCEPT
    )
    let client = ActionClient(r.client_node, Fibonacci, "many")
    var hs: list[ClientGoalHandle] = []
    for i in 0..3 {
        hs.push(r.wait(client.send_goal_async(Fibonacci.Goal(order: i))))
        r.ctx.domain.time.advance(ros.ms(5))
    }
    r.ex.spin_all()
    let before = r.wait(client.cancel_goals_before_async(hs[1].stamp))
    assert_eq(before.goals_canceling.len(), 2)
    assert_eq(st.handles[2].status, GoalStatus.STATUS_EXECUTING)
    let all = r.wait(client.cancel_all_goals_async())
    assert_eq(all.goals_canceling.len(), 3)
    for gh in st.handles { assert_true(gh.is_cancel_requested()) }
    r.ctx.shutdown()
}

fn test_deferred_execution_and_future_results() -> void {
    let r = Rig()
    var held: list[ServerGoalHandle] = []
    let gate = Future()
    ActionServer(r.server_node, Fibonacci, "deferred", fn(gh: ServerGoalHandle) -> any {
        return gate.then(fn(v: int) -> any {
            gh.succeed()
            return Fibonacci.Result(sequence: [v])
        })
    }, goal_callback: |g| GoalResponse.ACCEPT_AND_DEFER, handle_accepted_callback: |gh| held.push(gh))
    let client = ActionClient(r.client_node, Fibonacci, "deferred")
    let h: ClientGoalHandle = r.wait(client.send_goal_async(Fibonacci.Goal(order: 1)))
    let result = h.get_result_async()
    r.ex.spin_all()
    assert_eq(held[0].status, GoalStatus.STATUS_ACCEPTED)
    assert_false(result.done())
    held[0].execute()
    r.ex.spin_all()
    assert_eq(held[0].status, GoalStatus.STATUS_EXECUTING)
    gate.set_result(42)
    assert_eq(r.wait(result).result.sequence, [42])
    r.ctx.shutdown()
}

fn test_execute_without_terminal_state_aborts() -> void {
    let r = Rig()
    ActionServer(r.server_node, Fibonacci, "lazy", |gh| Fibonacci.Result(sequence: [7]))
    let client = ActionClient(r.client_node, Fibonacci, "lazy")
    let h: ClientGoalHandle = r.wait(client.send_goal_async(Fibonacci.Goal(order: 1)))
    let res = r.wait(h.get_result_async())
    assert_eq(res.status, GoalStatus.STATUS_ABORTED)
    assert_eq(res.result.sequence, [7])
    r.ctx.shutdown()
}

fn test_single_goal_preemption() -> void {
    let r = Rig()
    let st = Stepper()
    ActionServer(r.server_node, Fibonacci, "single", st.execute, single_goal: true)
    let client = ActionClient(r.client_node, Fibonacci, "single")
    let first: ClientGoalHandle = r.wait(client.send_goal_async(Fibonacci.Goal(order: 1)))
    r.ex.spin_all()
    let second: ClientGoalHandle = r.wait(client.send_goal_async(Fibonacci.Goal(order: 2)))
    r.ex.spin_all()
    assert_eq(r.wait(first.get_result_async()).status, GoalStatus.STATUS_ABORTED)
    assert_eq(st.handles[1].status, GoalStatus.STATUS_EXECUTING)
    r.ctx.shutdown()
}

fn test_result_caching_and_expiry() -> void {
    let r = Rig()
    let server = ActionServer(
        r.server_node,
        Fibonacci,
        "cached",
        sync_execute,
        result_timeout: 0.05
    )
    let client = ActionClient(r.client_node, Fibonacci, "cached")
    var statuses: list[int] = []
    r.client_node.subscribe(
        GoalStatusArray,
        "/cached/_action/status",
        |m| statuses.push(m.status_list.len()),
        qos: ros.QoS.action_status()
    )
    let h: ClientGoalHandle = r.wait(client.send_goal_async(Fibonacci.Goal(order: 3)))
    assert_eq(r.wait(h.get_result_async()).status, GoalStatus.STATUS_SUCCEEDED)
    let again = r.wait(client.request_result(h))
    assert_eq(again.result.sequence, fib(3))
    assert_eq(server.goal_handles().len(), 1)
    r.ctx.domain.time.advance(ros.ms(60))
    r.ex.spin_all()
    r.ctx.domain.time.advance(ros.ms(30))
    r.ex.spin_all()
    assert_eq(server.goal_handles().len(), 0)
    assert_eq(r.wait(client.request_result(h)).status, GoalStatus.STATUS_UNKNOWN)
    assert_eq(statuses[statuses.len() - 1], 0)
    r.ctx.shutdown()
}

fn test_invalid_transitions_raise() -> void {
    let r = Rig()
    let st = Stepper()
    ActionServer(r.server_node, Fibonacci, "strict", st.execute)
    let client = ActionClient(r.client_node, Fibonacci, "strict")
    r.wait(client.send_goal_async(Fibonacci.Goal(order: 1)))
    r.ex.spin_all()
    let gh = st.handles[0]
    assert_throws(GoalTransitionError, || gh.canceled())
    gh.succeed(Fibonacci.Result())
    assert_throws(GoalTransitionError, || gh.abort())
    assert_throws(GoalTransitionError, || gh.publish_feedback(Fibonacci.Feedback()))
    assert_throws(TypeError, || client.send_goal_async(Fibonacci.Result()))
    r.ctx.shutdown()
}

fn test_action_graph_queries_and_blocking_guard() -> void {
    let r = Rig()
    ActionServer(r.server_node, Fibonacci, "fibonacci", sync_execute)
    let client = ActionClient(r.client_node, Fibonacci, "fibonacci")
    assert_eq(
        ros.get_action_names_and_types(r.client_node),
        [("/fibonacci", ["example_interfaces/action/Fibonacci"])]
    )
    assert_eq(
        ros.get_action_server_names_and_types_by_node(r.client_node, "fib_server", "/").len(),
        1
    )
    assert_eq(
        ros.get_action_client_names_and_types_by_node(r.client_node, "fib_client", "/").len(),
        1
    )
    let topics = r.client_node.get_topic_names_and_types(true).map(|t| t[0])
    assert_true(topics.contains("/fibonacci/_action/feedback"))
    assert_true(topics.contains("/fibonacci/_action/status"))
    assert_false(
        r.client_node.get_topic_names_and_types().map(|t| t[0]).contains(
            "/fibonacci/_action/status"
        )
    )
    let h = client.send_goal(Fibonacci.Goal(order: 2), timeout_sec: 1.0)
    assert_true(h.accepted)
    var message = ""
    r.client_node.every(ros.ms(1), fn() -> void {
        try {
            client.send_goal(Fibonacci.Goal(order: 2))
        } catch e: SyncCallError {
            message = e.message
        }
    })
    r.ctx.domain.time.advance(ros.ms(2))
    r.ex.spin_all()
    assert_true(message.contains("deadlock"))
    r.ctx.shutdown()
}

fn fib_isolate(ctx: Context) -> int {
    ros.init(context: ctx)
    let n = Node("remote_fib", enable_rosout: false)
    ActionServer(n, Fibonacci, "remote_fibonacci", sync_execute)
    ros.run(n)
    return 1
}

fn test_action_server_in_another_isolate() -> void {
    let ctx = Context(args: [])
    let ex = MultiThreadedExecutor(context: ctx)
    ex.add_isolate(fib_isolate, name: "fib")
    let n = quiet(ctx, "remote_client")
    ex.add_node(n)
    let client = ActionClient(n, Fibonacci, "remote_fibonacci")
    assert_true(client.wait_for_server(5.0))
    var feedback = 0
    let gf = client.send_goal_async(Fibonacci.Goal(order: 8), feedback_callback: fn(m: any) -> void {
        feedback += 1
    })
    assert_true(ex.spin_until_future_complete(gf, 5.0))
    let h: ClientGoalHandle = gf.result()
    let rf = h.get_result_async()
    assert_true(ex.spin_until_future_complete(rf, 5.0))
    assert_eq(rf.result().result.sequence, fib(8))
    let t0 = monotonic_ns()
    while feedback < 7 and monotonic_ns() - t0 < 2_000_000_000 { ex.spin_once(0.05) }
    assert_eq(feedback, 7)
    ctx.shutdown()
    assert_eq(ex.join(), [1])
}
