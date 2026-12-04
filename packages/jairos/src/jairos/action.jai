#: Actions: ActionServer and ActionClient over three services (`<action>/_action/send_goal`,
#: `cancel_goal`, `get_result`) and two topics (`feedback`, `status`), with the goal state machine of
#: rcl_action, cancel rules, result caching, and goal policies.
from std.random import next_int
from std.time import monotonic_ns
from std.os import pid
from .qos import QoS
from .time import Time, Duration
from .entities import Future, in_callback, spin_node_until
from .service import RequestHeader, SyncCallError, ServiceTimeoutError, service_of_topic
from jairos.msg.action_msgs import GoalInfo, GoalStatus, GoalStatusArray, CancelGoal
from jairos.msg.unique_identifier_msgs import UUID

#: What a goal callback returns. ACCEPT executes the goal through `handle_accepted` (which calls
#: `execute()` by default); ACCEPT_AND_DEFER leaves it ACCEPTED until `execute()` is called.
pub enum GoalResponse { REJECT, ACCEPT, ACCEPT_AND_DEFER }

#: What a cancel callback returns.
pub enum CancelResponse { REJECT, ACCEPT }

#: A goal state change the state machine does not allow.
pub class GoalTransitionError extends RuntimeError {
    pub fn init(self, message: str) { super(message) }
}

let _STATUS_NAMES: list[str] = [
    "UNKNOWN",
    "ACCEPTED",
    "EXECUTING",
    "CANCELING",
    "SUCCEEDED",
    "CANCELED",
    "ABORTED",
]

#: The name of a `GoalStatus` value.
pub fn status_name(status: int) -> str {
    if status < 0 or status >= _STATUS_NAMES.len() { return f"STATUS_{status}" }
    return _STATUS_NAMES[status]
}

var _uuid_counter = 0

#: A fresh random goal id.
pub fn new_goal_uuid() -> UUID {
    _uuid_counter += 1
    let a = next_int() ^ monotonic_ns() ^ pid() << 20
    let b = next_int() ^ _uuid_counter << 16
    var out: list[int] = []
    for i in 0..8 { out.push(a >> 8 * i & 255) }
    for i in 0..8 { out.push(b >> 8 * i & 255) }
    out[6] = out[6] & 15 | 64
    out[8] = out[8] & 63 | 128
    return UUID(bytes(out))
}

fn _key(uuid: any) -> str { return uuid.uuid.hex() }

fn _zero_uuid(uuid: any) -> bool {
    for b in list(uuid.uuid) { if b != 0 { return false } }
    return true
}

fn _stamp_ns(t: any) -> int { return t.sec * 1_000_000_000 + t.nanosec }

#: The goal state machine of rcl_action: the status after `event` in `status`, or -1.
pub fn goal_transition(status: int, event: str) -> int {
    if event == "execute" and status == GoalStatus.STATUS_ACCEPTED {
        return GoalStatus.STATUS_EXECUTING
    }
    if event == "cancel_goal" and
        (status == GoalStatus.STATUS_ACCEPTED or status == GoalStatus.STATUS_EXECUTING) {
        return GoalStatus.STATUS_CANCELING
    }
    if event == "succeed" and
        (status == GoalStatus.STATUS_EXECUTING or status == GoalStatus.STATUS_CANCELING) {
        return GoalStatus.STATUS_SUCCEEDED
    }
    if event == "abort" and
        (status == GoalStatus.STATUS_EXECUTING or status == GoalStatus.STATUS_CANCELING) {
        return GoalStatus.STATUS_ABORTED
    }
    if event == "canceled" and status == GoalStatus.STATUS_CANCELING {
        return GoalStatus.STATUS_CANCELED
    }
    return -1
}

fn _terminal(status: int) -> bool { return status >= GoalStatus.STATUS_SUCCEEDED }

#: The server side of one goal. Execution is asynchronous: the execute callback may return the
#: result, a `Future` of it, or null and finish the goal later (from timers or other callbacks)
#: with `succeed`, `abort` or `canceled`. A cancel request moves an executing goal to CANCELING;
#: the code driving it sees `is_cancel_requested` and calls `canceled(result)`.
pub class ServerGoalHandle {
    pub let server: any
    pub let goal_id: UUID
    #: The goal message.
    pub let request: any
    pub let stamp: Time
    pub var status: int
    pub var result: any
    pub var waiting: list[RequestHeader]
    pub var expires_ns: int
    #: True while the execute callback (or the future it returned) is still running.
    pub var in_execute: bool
    pub var reported: bool

    pub fn init(self, server: any, goal_id: UUID, request: any, stamp: Time) {
        self.server = server
        self.goal_id = goal_id
        self.request = request
        self.stamp = stamp
        self.status = GoalStatus.STATUS_ACCEPTED
        self.result = null
        self.waiting = []
        self.expires_ns = -1
        self.in_execute = false
        self.reported = false
    }

    #: Not yet finished?
    pub fn is_active(self) -> bool { return not _terminal(self.status) }

    #: EXECUTING (or CANCELING, which is still running)?
    pub fn is_executing(self) -> bool { return self.status == GoalStatus.STATUS_EXECUTING }

    #: Did a client ask to cancel, and the cancel callback accept?
    pub fn is_cancel_requested(self) -> bool { return self.status == GoalStatus.STATUS_CANCELING }

    #: rclcpp's `is_canceling`.
    pub fn is_canceling(self) -> bool { return self.is_cancel_requested() }

    #: The goal info (id and acceptance stamp).
    pub fn goal_info(self) -> GoalInfo { return GoalInfo(self.goal_id, self.stamp.to_msg()) }

    #: Apply state machine event `event` (execute, cancel_goal, succeed, abort, canceled) and publish
    #: the status; raises `GoalTransitionError` when the current state does not allow it.
    pub fn move(self, event: str) -> void {
        let next = goal_transition(self.status, event)
        if next < 0 {
            throw GoalTransitionError(
                f"goal {_key(self.goal_id)} of {self.server.name} cannot {event} in state {status_name(self.status)}"
            )
        }
        self.status = next
        self.server.publish_status()
    }

    #: Start executing: ACCEPTED to EXECUTING, then run `execute_callback` (default: the server's)
    #: from the executor, after the current callback returns.
    pub fn execute(self, execute_callback: any = null) -> void {
        self.move("execute")
        self.server.schedule(self, execute_callback)
    }

    #: Publish feedback (a `Feedback` message of the action) for this goal.
    pub fn publish_feedback(self, feedback: any) -> void {
        if not self.is_active() {
            throw GoalTransitionError(
                f"goal {_key(self.goal_id)} is finished; it cannot publish feedback"
            )
        }
        self.server.publish_feedback(self.goal_id, feedback)
    }

    fn finish(self, event: str, result: any) -> void {
        self.move(event)
        if result != null { self.result = result }
        if not self.in_execute { self.server.finished(self) }
    }

    #: Finish as SUCCEEDED with `result` (or the execute callback's return value).
    pub fn succeed(self, result: any = null) -> void { self.finish("succeed", result) }

    #: Finish as ABORTED.
    pub fn abort(self, result: any = null) -> void { self.finish("abort", result) }

    #: Finish as CANCELED (only after a cancel request was accepted).
    pub fn canceled(self, result: any = null) -> void { self.finish("canceled", result) }

    #: rclcpp's `is_active`-style state name.
    pub fn status_name(self) -> str { return status_name(self.status) }

    fn __repr__(self) -> str {
        return f"ServerGoalHandle({_key(self.goal_id)}, {status_name(self.status)})"
    }
}

fn _accept_all(goal: any) -> GoalResponse { return GoalResponse.ACCEPT }

fn _reject_cancel(handle: any) -> CancelResponse { return CancelResponse.REJECT }

#: An action server (rclpy's ActionServer, rclcpp_action's Server).
#:
#: `execute_callback(goal_handle)` runs for each executing goal. `goal_callback(goal)` decides
#: acceptance (default: accept), `cancel_callback(goal_handle)` decides cancels (default: reject,
#: as in rclpy), `handle_accepted_callback(goal_handle)` runs after acceptance (default: execute
#: now). `single_goal: true` aborts the goal running before each new one starts executing (the
#: preemption policy ROS leaves to every server). Results stay available for `result_timeout`
#: seconds after a goal finishes (900, as rclpy); a negative timeout keeps them forever.
pub class ActionServer {
    pub let node: any
    pub let action_type: any
    #: The fully qualified action name.
    pub let name: str
    pub let execute_callback: any
    pub let goal_callback: any
    pub let cancel_callback: any
    pub let handle_accepted_callback: any
    pub let result_timeout_ns: int
    pub let single_goal: bool
    pub var goals: dict[str, ServerGoalHandle]
    pub var order: list[str]
    pub var pending: list[any]
    pub var send_goal_service: any
    pub var cancel_service: any
    pub var result_service: any
    pub var feedback_pub: any
    pub var status_pub: any
    pub var guard: any
    pub var expiry_timer: any
    pub var closed: bool

    pub fn init(
        self,
        node: any,
        action_type: any,
        action_name: str,
        execute_callback: any,
        goal_callback: any = null,
        cancel_callback: any = null,
        handle_accepted_callback: any = null,
        result_timeout: float = 900.0,
        single_goal: bool = false,
        goal_service_qos: QoS? = null,
        result_service_qos: QoS? = null,
        cancel_service_qos: QoS? = null,
        feedback_pub_qos: QoS? = null,
        status_pub_qos: QoS? = null,
        callback_group: any = null
    ) {
        self.node = node
        self.action_type = action_type
        self.name = node.resolve_topic_name(action_name)
        self.execute_callback = execute_callback
        self.goal_callback = goal_callback ?? _accept_all
        self.cancel_callback = cancel_callback ?? _reject_cancel
        self.handle_accepted_callback = handle_accepted_callback
        self.result_timeout_ns = if result_timeout < 0.0 { -1 } else { int(result_timeout * 1e9) }
        self.single_goal = single_goal
        self.goals = {}
        self.order = []
        self.pending = []
        self.closed = false
        let base = self.name + "/_action/"
        self.feedback_pub = node.publisher(
            action_type.FeedbackMessage,
            base + "feedback",
            qos: feedback_pub_qos ?? QoS(10)
        )
        self.status_pub = node.publisher(
            GoalStatusArray,
            base + "status",
            qos: status_pub_qos ?? QoS.action_status()
        )
        self.send_goal_service = node.service(
            action_type.SendGoal,
            base + "send_goal",
            self.on_send_goal,
            qos: goal_service_qos,
            group: callback_group
        )
        self.cancel_service = node.service(
            CancelGoal,
            base + "cancel_goal",
            self.on_cancel,
            qos: cancel_service_qos,
            group: callback_group
        )
        self.result_service = node.service(
            action_type.GetResult,
            base + "get_result",
            self.on_get_result,
            qos: result_service_qos,
            group: callback_group,
            deferred: true
        )
        self.guard = node.create_guard_condition(self.run_pending, group: callback_group)
        self.expiry_timer = null
        node.own(self)
    }

    #: Every goal the server still remembers (active ones and unexpired results).
    pub fn goal_handles(self) -> list[ServerGoalHandle] { return self.order.map(|k| self.goals[k]) }

    #: Goals that are not finished.
    pub fn active_goals(self) -> list[ServerGoalHandle] {
        return self.goal_handles().filter(|g| g.is_active())
    }

    #: Publish the status of every remembered goal on `<action>/_action/status`.
    pub fn publish_status(self) -> void {
        if self.closed { return }
        self.status_pub.publish(
            GoalStatusArray(self.goal_handles().map(|g| GoalStatus(g.goal_info(), g.status)))
        )
    }

    #: Publish feedback for goal `goal_id`.
    pub fn publish_feedback(self, goal_id: UUID, feedback: any) -> void {
        self.feedback_pub.publish(
            self.action_type.FeedbackMessage(goal_id: goal_id, feedback: feedback)
        )
    }

    #: Queue `handle`'s execute callback to run from the executor.
    pub fn schedule(self, handle: ServerGoalHandle, callback: any) -> void {
        if self.single_goal {
            for g in self.active_goals() {
                if id(g) != id(handle) and g.status != GoalStatus.STATUS_ACCEPTED {
                    g.abort(null)
                    self.node.get_logger().info(
                        f"action {self.name}: goal {_key(g.goal_id)} aborted, preempted by {_key(handle.goal_id)}"
                    )
                }
            }
        }
        self.pending.push([handle, callback ?? self.execute_callback])
        self.guard.trigger()
    }

    #: Run the queued execute callbacks (the guard condition's callback).
    pub fn run_pending(self) -> void {
        let batch = self.pending
        self.pending = []
        for item in batch { self.run_execute(item[0], item[1]) }
    }

    fn run_execute(self, handle: ServerGoalHandle, callback: any) -> void {
        if not handle.is_active() { return }
        handle.in_execute = true
        var out: any = null
        try {
            out = callback(handle)
        } catch e: Error {
            handle.in_execute = false
            self.node.get_logger().error(
                f"action {self.name}: the execute callback of goal {_key(handle.goal_id)} raised {e}; aborting it"
            )
            if handle.is_active() { handle.abort(null) } else { self.finished(handle) }
            throw e
        }
        if out is Future {
            let fut: Future = out
            fut.add_done_callback(fn(f: Future) -> void { _settle(handle, f) })
            return
        }
        handle.in_execute = false
        _conclude(handle, out)
    }

    #: Record a finished goal: answer waiting result requests and start its expiry clock.
    pub fn finished(self, handle: ServerGoalHandle) -> void {
        if handle.reported { return }
        handle.reported = true
        if handle.result == null { handle.result = self.action_type.Result() }
        for h in handle.waiting { self.answer(h, handle) }
        handle.waiting = []
        if self.result_timeout_ns >= 0 {
            handle.expires_ns = self.node.context.domain.time.steady_ns() + self.result_timeout_ns
            if self.expiry_timer == null {
                let period = min(max(self.result_timeout_ns // 2, 1_000_000), 1_000_000_000)
                self.expiry_timer = self.node.create_wall_timer(
                    Duration.from_ns(period),
                    self.expire
                )
            }
        }
    }

    #: Forget finished goals whose result timeout passed.
    pub fn expire(self) -> void {
        let now = self.node.context.domain.time.steady_ns()
        var keep: list[str] = []
        var dropped = 0
        for k in self.order {
            let g = self.goals[k]
            if not g.is_active() and g.expires_ns >= 0 and now >= g.expires_ns {
                self.goals.remove(k)
                dropped += 1
            } else {
                keep.push(k)
            }
        }
        self.order = keep
        if dropped > 0 { self.publish_status() }
    }

    fn answer(self, header: RequestHeader, handle: ServerGoalHandle) -> void {
        self.result_service.send_response(
            header,
            self.action_type.GetResult.Response(status: handle.status, result: handle.result)
        )
    }

    #: `send_goal`: ask the goal callback, then remember and accept or reject.
    pub fn on_send_goal(self, req: any, resp: any) -> any {
        let key = _key(req.goal_id)
        if self.goals.has(key) {
            self.node.get_logger().warn(
                f"action {self.name}: goal id {key} is already known; rejected"
            )
            resp.accepted = false
            return resp
        }
        let verdict = self.goal_callback(req.goal)
        resp.accepted = verdict != GoalResponse.REJECT
        if not resp.accepted { return resp }
        let stamp = self.node.get_clock().now()
        resp.stamp = stamp.to_msg()
        let handle = ServerGoalHandle(self, req.goal_id, req.goal, stamp)
        self.goals[key] = handle
        self.order.push(key)
        self.publish_status()
        if self.handle_accepted_callback != null {
            self.handle_accepted_callback(handle)
        } elif verdict == GoalResponse.ACCEPT {
            handle.execute()
        }
        return resp
    }

    #: `cancel_goal` with rcl_action's rules: a zero id and zero stamp cancel every goal, a zero id
    #: and a stamp cancel goals accepted at or before it, an id cancels that goal (plus older ones
    #: when a stamp is given too).
    pub fn on_cancel(self, req: any, resp: any) -> any {
        let info = req.goal_info
        let all_ids = _zero_uuid(info.goal_id)
        let before = _stamp_ns(info.stamp)
        var candidates: list[ServerGoalHandle] = []
        if not all_ids {
            let g = self.goals.get(_key(info.goal_id))
            if g == null {
                resp.return_code = CancelGoal.Response.ERROR_UNKNOWN_GOAL_ID
                return resp
            }
            if not g.is_active() {
                resp.return_code = CancelGoal.Response.ERROR_GOAL_TERMINATED
                return resp
            }
            candidates.push(g)
        }
        for g in self.goal_handles() {
            if not g.is_active() or candidates.contains(g) { continue }
            if all_ids and before == 0 or before > 0 and g.stamp.nanoseconds <= before {
                candidates.push(g)
            }
        }
        var canceling: list[GoalInfo] = []
        for g in candidates {
            if g.status == GoalStatus.STATUS_CANCELING {
                canceling.push(g.goal_info())
                continue
            }
            if self.cancel_callback(g) == CancelResponse.ACCEPT {
                g.move("cancel_goal")
                canceling.push(g.goal_info())
            }
        }
        resp.goals_canceling = canceling
        resp.return_code = if canceling.len() == 0 and candidates.len() > 0 {
            CancelGoal.Response.ERROR_REJECTED
        } else {
            CancelGoal.Response.ERROR_NONE
        }
        return resp
    }

    #: `get_result`: answer now for finished or unknown goals, otherwise when the goal finishes.
    pub fn on_get_result(self, header: RequestHeader, req: any) -> void {
        let g = self.goals.get(_key(req.goal_id))
        if g == null {
            self.result_service.send_response(
                header,
                self.action_type.GetResult.Response(status: GoalStatus.STATUS_UNKNOWN)
            )
        } elif g.is_active() {
            g.waiting.push(header)
        } else {
            self.answer(header, g)
        }
    }

    #: Remove the services, topics and timer.
    pub fn destroy(self) -> void {
        if self.closed { return }
        self.closed = true
        for e in [self.send_goal_service, self.cancel_service, self.result_service] { e.destroy() }
        self.node.destroy_publisher(self.feedback_pub)
        self.node.destroy_publisher(self.status_pub)
        self.node.destroy_guard_condition(self.guard)
        if self.expiry_timer != null { self.node.destroy_timer(self.expiry_timer) }
    }
}

fn _conclude(handle: ServerGoalHandle, value: any) -> void {
    if value == null {
        if not handle.is_active() { handle.server.finished(handle) }
        return
    }
    handle.result = value
    if handle.is_active() {
        handle.server.node.get_logger().warn(
            f"action {handle.server.name}: the execute callback of goal {_key(handle.goal_id)} returned without succeed(), abort() or canceled(); assuming aborted"
        )
        handle.abort(value)
    } else {
        handle.server.finished(handle)
    }
}

fn _settle(handle: ServerGoalHandle, f: Future) -> void {
    handle.in_execute = false
    if f.cancelled() or f.exception() != null {
        if handle.is_active() { handle.abort(null) } else { handle.server.finished(handle) }
        return
    }
    _conclude(handle, f.result())
}

#: The client side of one goal (rclpy's ClientGoalHandle).
pub class ClientGoalHandle {
    pub let client: any
    pub let goal_id: UUID
    pub let accepted: bool
    pub let stamp: Time
    pub var status: int
    pub var feedback_callback: any
    pub var result_future: any
    #: Feedback that arrived before the goal was answered, delivered at the next feedback or status.
    pub var early: list[any]

    pub fn init(
        self,
        client: any,
        goal_id: UUID,
        accepted: bool,
        stamp: Time,
        feedback_callback: any
    ) {
        self.client = client
        self.goal_id = goal_id
        self.accepted = accepted
        self.stamp = stamp
        self.status = if accepted { GoalStatus.STATUS_ACCEPTED } else { GoalStatus.STATUS_UNKNOWN }
        self.feedback_callback = feedback_callback
        self.result_future = null
        self.early = []
    }

    #: Deliver feedback held back until the goal was answered.
    pub fn flush_early(self) -> void {
        if self.early.len() == 0 { return }
        let held = self.early
        self.early = []
        if self.feedback_callback != null { for m in held { self.feedback_callback(m) } }
    }

    #: A future of the `GetResult` response (`status` and `result`), requested once.
    pub fn get_result_async(self) -> Future {
        if self.result_future == null { self.result_future = self.client.request_result(self) }
        return self.result_future
    }

    #: Ask the server to cancel this goal; completes with the `CancelGoal` response.
    pub fn cancel_goal_async(self) -> Future { return self.client.cancel_goal_async(self) }

    #: The goal info.
    pub fn goal_info(self) -> GoalInfo { return GoalInfo(self.goal_id, self.stamp.to_msg()) }

    fn __repr__(self) -> str {
        return f"ClientGoalHandle({_key(self.goal_id)}, accepted={self.accepted}, {status_name(self.status)})"
    }
}

#: An action client (rclpy's ActionClient, rclcpp_action's Client).
pub class ActionClient {
    pub let node: any
    pub let action_type: any
    pub let name: str
    pub var handles: dict[str, ClientGoalHandle]
    #: Feedback of goals sent and not answered yet (it can overtake the answer), held for the handle.
    pub var early: dict[str, list[any]]
    pub var send_goal_client: any
    pub var cancel_client: any
    pub var result_client: any
    pub var feedback_sub: any
    pub var status_sub: any

    pub fn init(
        self,
        node: any,
        action_type: any,
        action_name: str,
        goal_service_qos: QoS? = null,
        result_service_qos: QoS? = null,
        cancel_service_qos: QoS? = null,
        feedback_sub_qos: QoS? = null,
        status_sub_qos: QoS? = null,
        callback_group: any = null
    ) {
        self.node = node
        self.action_type = action_type
        self.name = node.resolve_topic_name(action_name)
        self.handles = {}
        self.early = {}
        let base = self.name + "/_action/"
        self.feedback_sub = node.subscribe(
            action_type.FeedbackMessage,
            base + "feedback",
            self.on_feedback,
            qos: feedback_sub_qos ?? QoS(10),
            group: callback_group
        )
        self.status_sub = node.subscribe(
            GoalStatusArray,
            base + "status",
            self.on_status,
            qos: status_sub_qos ?? QoS.action_status(),
            group: callback_group
        )
        self.send_goal_client = node.client(
            action_type.SendGoal,
            base + "send_goal",
            qos: goal_service_qos,
            group: callback_group
        )
        self.cancel_client = node.client(
            CancelGoal,
            base + "cancel_goal",
            qos: cancel_service_qos,
            group: callback_group
        )
        self.result_client = node.client(
            action_type.GetResult,
            base + "get_result",
            qos: result_service_qos,
            group: callback_group
        )
        node.own(self)
    }

    #: Are the server's three services available?
    pub fn server_is_ready(self) -> bool {
        return self.send_goal_client.service_is_ready() and
            self.cancel_client.service_is_ready() and
            self.result_client.service_is_ready()
    }

    #: rclcpp's `action_server_is_ready`.
    pub fn action_server_is_ready(self) -> bool { return self.server_is_ready() }

    #: Wait until the server is available or `timeout_sec` passes.
    pub fn wait_for_server(self, timeout_sec: any = null) -> bool {
        for c in [self.send_goal_client, self.cancel_client, self.result_client] {
            if not c.wait_for_service(timeout_sec) { return false }
        }
        return true
    }

    #: Send `goal`. Completes with a `ClientGoalHandle` (check `accepted`). `feedback_callback`
    #: gets each `FeedbackMessage`; `goal_response_callback(handle)` runs on the answer and
    #: `result_callback(response)` on the result, which is then requested automatically.
    pub fn send_goal_async(
        self,
        goal: any,
        feedback_callback: any = null,
        goal_uuid: UUID? = null,
        goal_response_callback: any = null,
        result_callback: any = null
    ) -> Future {
        if not isinstance(goal, self.action_type.Goal) {
            throw TypeError(
                f"action {self.name} takes {self.action_type.Goal.TYPE_NAME}, got {type_of(goal)}"
            )
        }
        let gid = goal_uuid ?? new_goal_uuid()
        let req = self.action_type.SendGoal.Request(goal_id: gid, goal: goal)
        if feedback_callback != null { self.early[_key(gid)] = [] }
        return self.send_goal_client.call_async(req).then(fn(resp: any) -> any {
            let h = _client_handle(self, gid, resp, feedback_callback)
            h.early = self.early.get(_key(gid)) ?? []
            self.early.remove(_key(gid))
            if resp.accepted {
                self.handles[_key(gid)] = h
            }
            if goal_response_callback != null {
                goal_response_callback(h)
            }
            if resp.accepted and result_callback != null {
                h.get_result_async().add_done_callback(|f| result_callback(f.result()))
            }
            return h
        })
    }

    #: Send `goal` and wait for the goal handle (spins the node's executor; not from a callback).
    pub fn send_goal(
        self,
        goal: any,
        feedback_callback: any = null,
        timeout_sec: any = null
    ) -> ClientGoalHandle {
        return _wait(
            self.node,
            self.send_goal_async(goal, feedback_callback),
            timeout_sec,
            self.name
        )
    }

    #: Request the result of `handle`'s goal.
    pub fn request_result(self, handle: ClientGoalHandle) -> Future {
        return self.result_client.call_async(self.action_type.GetResult.Request(goal_id: handle.goal_id)).then(fn(resp: any) -> any {
            handle.status = resp.status
            return resp
        })
    }

    #: Ask the server to cancel `handle`'s goal.
    pub fn cancel_goal_async(self, handle: ClientGoalHandle) -> Future {
        return self.cancel_client.call_async(
            CancelGoal.Request(goal_info: GoalInfo(handle.goal_id, Time().to_msg()))
        )
    }

    #: Ask the server to cancel every goal.
    pub fn cancel_all_goals_async(self) -> Future {
        return self.cancel_client.call_async(
            CancelGoal.Request(goal_info: GoalInfo(UUID(), Time().to_msg()))
        )
    }

    #: Ask the server to cancel every goal accepted at or before `stamp` (a `Time`).
    pub fn cancel_goals_before_async(self, stamp: Time) -> Future {
        return self.cancel_client.call_async(
            CancelGoal.Request(goal_info: GoalInfo(UUID(), stamp.to_msg()))
        )
    }

    #: Route one feedback message to its goal handle (the feedback subscription's callback).
    pub fn on_feedback(self, msg: any) -> void {
        let k = _key(msg.goal_id)
        let h = self.handles.get(k)
        if h != null {
            h.flush_early()
            if h.feedback_callback != null { h.feedback_callback(msg) }
            return
        }
        let held = self.early.get(k)
        if held != null { held.push(msg) }
    }

    #: Update goal handles from a status array (the status subscription's callback); finished goals
    #: the server no longer lists (their results expired) are forgotten.
    pub fn on_status(self, msg: any) -> void {
        var listed: dict[str, bool] = {}
        for s in msg.status_list {
            let k = _key(s.goal_info.goal_id)
            listed[k] = true
            let h = self.handles.get(k)
            if h != null {
                h.flush_early()
                h.status = s.status
            }
        }
        var gone: list[str] = []
        for (k, h) in self.handles.items() {
            if _terminal(h.status) and not listed.has(k) { gone.push(k) }
        }
        for k in gone { self.handles.remove(k) }
    }

    #: Remove the clients and subscriptions.
    pub fn destroy(self) -> void {
        for c in [self.send_goal_client, self.cancel_client, self.result_client] { c.destroy() }
        self.node.destroy_subscription(self.feedback_sub)
        self.node.destroy_subscription(self.status_sub)
    }
}

fn _client_handle(
    client: ActionClient,
    gid: UUID,
    resp: any,
    feedback_callback: any
) -> ClientGoalHandle {
    let stamp = Time.from_msg(resp.stamp)
    return ClientGoalHandle(client, gid, resp.accepted, stamp, feedback_callback)
}

fn _wait(node: any, f: Future, timeout_sec: any, name: str) -> any {
    if in_callback() {
        throw SyncCallError(
            f"a blocking call to action {name} inside a callback would deadlock; use send_goal_async(...).then(...)"
        )
    }
    if not spin_node_until(node, f, timeout_sec) {
        throw ServiceTimeoutError(f"no answer from action server {name} within {timeout_sec} s")
    }
    return f.result()
}

fn _action_names(node: any, kind: str, filter: any) -> list[(str, list[str])] {
    var by_name: dict[str, list[str]] = {}
    for e in node.context.domain.snapshot()["endpoints"].values() {
        if e["kind"] != kind or not filter(e) { continue }
        let svc = service_of_topic(e["topic"])
        if svc == null or not svc.ends_with("/_action/send_goal") { continue }
        let name = svc.slice(0, svc.len() - 18)
        let t = e["type"]
        let ty = if t.ends_with("_SendGoal_Event") { t.slice(0, t.len() - 15) } else { t }
        let types = by_name.get(name) ?? []
        if not types.contains(ty) { types.push(ty) }
        by_name[name] = types
    }
    var out: list[(str, list[str])] = []
    for n in sorted(by_name.keys()) { out.push((n, by_name[n])) }
    return out
}

#: `(action, [types])` for every action with a server.
pub fn get_action_names_and_types(node: any) -> list[(str, list[str])] {
    return _action_names(node, "sub", |e| true)
}

#: Actions served by node `name` in `namespace`.
pub fn get_action_server_names_and_types_by_node(
    node: any,
    name: str,
    namespace: str
) -> list[(str, list[str])] {
    return _action_names(node, "sub", |e| e["node_name"] == name and e["node_ns"] == namespace)
}

#: Actions node `name` in `namespace` has clients for.
pub fn get_action_client_names_and_types_by_node(
    node: any,
    name: str,
    namespace: str
) -> list[(str, list[str])] {
    return _action_names(node, "pub", |e| e["node_name"] == name and e["node_ns"] == namespace)
}
