#: Lifecycle (managed) nodes: the standard state machine of rcl_lifecycle, transition callbacks,
#: lifecycle publishers, the lifecycle services and events, and a manager that drives other nodes.
from .qos import QoS
from .node import Node, NodeOptions
from .runtime import Context
from .time import ClockType
from .endpoint import Publisher
from .entities import Future
from .log import Logger, get_logger
import jairos.msg.lifecycle_msgs as lm

#: What a transition callback returns.
pub enum TransitionCallbackReturn { SUCCESS, FAILURE, ERROR }

#: A lifecycle state: an id from `lifecycle_msgs/LifecycleState` and its label.
pub class LifecycleState {
    pub let id: int
    pub let label: str

    pub fn init(self, id: int, label: str) {
        self.id = id
        self.label = label
    }

    #: As a `lifecycle_msgs/LifecycleState`.
    pub fn to_msg(self) -> any { return lm.State(self.id, self.label) }

    fn __eq__(self, other: any) -> bool { return other is LifecycleState and other.id == self.id }

    fn __repr__(self) -> str { return f"LifecycleState({self.id}, {self.label})" }
}

#: A transition of the state machine: id, label, start and goal state ids.
pub class TransitionInfo {
    pub let id: int
    pub let label: str
    pub let start: int
    pub let goal: int

    pub fn init(self, id: int, label: str, start: int, goal: int) {
        self.id = id
        self.label = label
        self.start = start
        self.goal = goal
    }
}

let _LABELS: dict[int, str] = {
    0: "unknown",
    1: "unconfigured",
    2: "inactive",
    3: "active",
    4: "finalized",
    10: "configuring",
    11: "cleaningup",
    12: "shuttingdown",
    13: "activating",
    14: "deactivating",
    15: "errorprocessing",
}

#: The state with id `id`.
pub fn lifecycle_state(id: int) -> LifecycleState {
    return LifecycleState(id, _LABELS.get(id) ?? "unknown")
}

fn _t(id: int, label: str, start: int, goal: int) -> TransitionInfo {
    return TransitionInfo(id, label, start, goal)
}

#: Every transition of the default state machine, as rcl_lifecycle defines it.
pub let TRANSITIONS: list[TransitionInfo] = [
    _t(1, "configure", 1, 10),
    _t(10, "transition_success", 10, 2),
    _t(11, "transition_failure", 10, 1),
    _t(12, "transition_error", 10, 15),
    _t(2, "cleanup", 2, 11),
    _t(20, "transition_success", 11, 1),
    _t(21, "transition_failure", 11, 2),
    _t(22, "transition_error", 11, 15),
    _t(3, "activate", 2, 13),
    _t(30, "transition_success", 13, 3),
    _t(31, "transition_failure", 13, 2),
    _t(32, "transition_error", 13, 15),
    _t(4, "deactivate", 3, 14),
    _t(40, "transition_success", 14, 2),
    _t(41, "transition_failure", 14, 3),
    _t(42, "transition_error", 14, 15),
    _t(5, "shutdown", 1, 12),
    _t(6, "shutdown", 2, 12),
    _t(7, "shutdown", 3, 12),
    _t(50, "transition_success", 12, 4),
    _t(51, "transition_failure", 12, 4),
    _t(52, "transition_error", 12, 15),
    _t(60, "transition_success", 15, 1),
    _t(61, "transition_failure", 15, 4),
    _t(62, "transition_error", 15, 4),
]

let _DONE_BASE: dict[int, int] = {10: 10, 11: 20, 12: 50, 13: 30, 14: 40}

#: A change of state that the state machine does not allow from the current state.
pub class InvalidTransitionError extends RuntimeError {
    pub fn init(self, message: str) { super(message) }
}

#: A publisher that only publishes while its lifecycle node is active; publishing otherwise logs
#: a warning (once per deactivation) and drops the message, as rclcpp_lifecycle does.
pub class LifecyclePublisher {
    pub let publisher: Publisher[any]
    pub var activated: bool
    pub var warned: bool
    let logger: Logger

    pub fn init(self, publisher: Publisher[any], logger: Logger) {
        self.publisher = publisher
        self.logger = logger
        self.activated = false
        self.warned = false
    }

    #: Publish `msg` when activated.
    pub fn publish(self, msg: any) -> void {
        if not self.activated {
            if not self.warned {
                self.warned = true
                get_logger("LifecyclePublisher").warn(
                    f"Trying to publish message on the topic '{self.publisher.topic}', but the publisher is not activated"
                )
            }
            return
        }
        self.publisher.publish(msg)
    }

    #: Start publishing.
    pub fn on_activate(self) -> void {
        self.activated = true
        self.warned = false
    }

    #: Stop publishing.
    pub fn on_deactivate(self) -> void { self.activated = false }

    #: Is it publishing?
    pub fn is_activated(self) -> bool { return self.activated }

    #: The topic name.
    pub fn get_topic_name(self) -> str { return self.publisher.topic }

    #: Matched subscriptions.
    pub fn get_subscription_count(self) -> int { return self.publisher.get_subscription_count() }

    #: Remove the publisher.
    pub fn destroy(self) -> void { self.publisher.destroy() }
}

#: A managed node (rclcpp_lifecycle's LifecycleNode, rclpy's `lifecycle.Node`). Subclass it, call
#: `super.init(name, ...)` like any node, and override the `on_*` callbacks; each gets the state the
#: transition started from and returns a `TransitionCallbackReturn`. An exception in a callback
#: counts as ERROR, which runs `on_error`.
#:
#: Lifecycle publishers and other managed entities are activated before `on_activate` runs and
#: deactivated before `on_deactivate`, so overriding these callbacks never needs a call to the base
#: class (in rclcpp, forgetting that call leaves publishers inactive). The node serves
#: `~/change_state`, `~/get_state`, `~/get_available_states`, `~/get_available_transitions` and
#: `~/get_transition_graph`, and publishes `~/transition_event`, unless `enable_communication_interface`
#: is false (as ros2_control creates controller nodes).
pub class LifecycleNode extends Node {
    pub var current: int
    pub var managed: list[any]
    pub var transition_pub: any
    pub var busy: bool

    #: A `Node` with its state machine, services and event topic; the arguments are `Node`'s.
    pub fn init(
        self,
        name: str,
        namespace: str = "",
        context: Context? = null,
        cli_args: list[str] = [],
        use_global_arguments: bool = true,
        enable_rosout: bool = true,
        parameter_overrides: dict[str, any] = {},
        allow_undeclared_parameters: bool = false,
        automatically_declare_parameters_from_overrides: bool = false,
        clock_type: ClockType = ClockType.ROS_TIME,
        start_parameter_services: bool = true,
        enable_logger_service: bool = false,
        start_parameter_event_publisher: bool = true,
        start_type_description_service: bool = true,
        options: NodeOptions? = null,
        enable_communication_interface: bool = true
    ) {
        super.init(
            name,
            namespace,
            context,
            cli_args,
            use_global_arguments,
            enable_rosout,
            parameter_overrides,
            allow_undeclared_parameters,
            automatically_declare_parameters_from_overrides,
            clock_type,
            start_parameter_services,
            enable_logger_service,
            start_parameter_event_publisher,
            start_type_description_service,
            options
        )
        self.current = 1
        self.managed = []
        self.busy = false
        self.transition_pub = null
        if not enable_communication_interface { return }
        self.transition_pub = self.publisher(lm.TransitionEvent, "~/transition_event", qos: QoS(10))
        self.service(lm.ChangeState, "~/change_state", self.srv_change_state)
        self.service(lm.GetState, "~/get_state", self.srv_get_state)
        self.service(lm.GetAvailableStates, "~/get_available_states", self.srv_available_states)
        self.service(
            lm.GetAvailableTransitions,
            "~/get_available_transitions",
            self.srv_available_transitions
        )
        self.service(
            lm.GetAvailableTransitions,
            "~/get_transition_graph",
            self.srv_transition_graph
        )
    }

    #: Shuts the node down first when it is not finalized (as Jazzy's rclcpp destructor does).
    pub fn destroy_node(self) -> void {
        if self.destroyed { return }
        if self.current != 4 and not self.busy and self.context.ok() { self.shutdown() }
        super.destroy_node()
    }

    #: Configure: load settings, create resources. Default SUCCESS.
    pub fn on_configure(self, state: LifecycleState) -> TransitionCallbackReturn {
        return TransitionCallbackReturn.SUCCESS
    }

    #: Activate: start processing. Default SUCCESS.
    pub fn on_activate(self, state: LifecycleState) -> TransitionCallbackReturn {
        return TransitionCallbackReturn.SUCCESS
    }

    #: Deactivate: pause processing. Default SUCCESS.
    pub fn on_deactivate(self, state: LifecycleState) -> TransitionCallbackReturn {
        return TransitionCallbackReturn.SUCCESS
    }

    #: Clean up: release what `on_configure` made. Default SUCCESS.
    pub fn on_cleanup(self, state: LifecycleState) -> TransitionCallbackReturn {
        return TransitionCallbackReturn.SUCCESS
    }

    #: Shut down from any primary state. Default SUCCESS.
    pub fn on_shutdown(self, state: LifecycleState) -> TransitionCallbackReturn {
        return TransitionCallbackReturn.SUCCESS
    }

    #: Handle an ERROR from another callback: SUCCESS returns to unconfigured, anything else
    #: finalizes. Default SUCCESS.
    pub fn on_error(self, state: LifecycleState) -> TransitionCallbackReturn {
        return TransitionCallbackReturn.SUCCESS
    }

    #: A publisher that publishes only while the node is active.
    pub fn create_lifecycle_publisher(
        self,
        msg_type: any,
        topic: str,
        qos: any = null
    ) -> LifecyclePublisher {
        let lp = LifecyclePublisher(self.publisher(msg_type, topic, qos: qos), self.get_logger())
        if self.current == 3 { lp.on_activate() }
        self.managed.push(lp)
        return lp
    }

    #: Add any object with `on_activate()` and `on_deactivate()` to the managed entities.
    pub fn add_managed_entity(self, entity: any) -> void {
        self.managed.push(entity)
        if self.current == 3 { entity.on_activate() }
    }

    #: The current state.
    pub fn get_current_state(self) -> LifecycleState { return lifecycle_state(self.current) }

    #: Every state of the machine.
    pub fn get_available_states(self) -> list[LifecycleState] {
        return [0, 1, 2, 3, 4, 10, 11, 12, 13, 14, 15].map(|i| lifecycle_state(i))
    }

    #: The transitions that start in the current state.
    pub fn get_available_transitions(self) -> list[TransitionInfo] {
        return TRANSITIONS.filter(|t| t.start == self.current)
    }

    #: Every transition of the machine.
    pub fn get_transition_graph(self) -> list[TransitionInfo] { return TRANSITIONS }

    fn find(self, id: int, start: int) -> TransitionInfo? {
        for t in TRANSITIONS { if t.id == id and t.start == start { return t } }
        return null
    }

    fn need(self, id: int, start: int) -> TransitionInfo {
        for t in TRANSITIONS { if t.id == id and t.start == start { return t } }
        throw InvalidTransitionError(f"the state machine has no transition {id} from state {start}")
    }

    fn by_label(self, label: str) -> int {
        for t in TRANSITIONS { if t.label == label and t.start == self.current { return t.id } }
        return -1
    }

    fn emit(self, t: TransitionInfo) -> void {
        let ev = lm.TransitionEvent(
            self.clock.now().nanoseconds,
            lm.Transition(t.id, t.label),
            lifecycle_state(t.start).to_msg(),
            lifecycle_state(t.goal).to_msg()
        )
        if self.transition_pub != null { self.transition_pub.publish(ev) }
        self.current = t.goal
    }

    fn run_callback(self, intermediate: int, previous: LifecycleState) -> TransitionCallbackReturn {
        var r = TransitionCallbackReturn.ERROR
        try {
            if intermediate == 10 {
                r = self.on_configure(previous)
            } elif intermediate == 11 {
                r = self.on_cleanup(previous)
            } elif intermediate == 12 {
                r = self.on_shutdown(previous)
            } elif intermediate == 13 {
                r = self.on_activate(previous)
            } elif intermediate == 14 {
                r = self.on_deactivate(previous)
            } else {
                r = self.on_error(previous)
            }
        } catch e: Error {
            self.get_logger().error(
                f"lifecycle callback in state {_LABELS[intermediate]} raised {e}; treating it as ERROR"
            )
            r = TransitionCallbackReturn.ERROR
        }
        return r
    }

    fn set_entities(self, on: bool) -> void {
        for e in self.managed { if on { e.on_activate() } else { e.on_deactivate() } }
    }

    #: Run transition `id` (a `lifecycle_msgs/Transition` constant) or `label` from the current
    #: state, with its callback. Returns the callback's result; raises `InvalidTransitionError`
    #: when the transition does not start in the current state.
    pub fn trigger_transition(self, id: int = -1, label: str = "") -> TransitionCallbackReturn {
        let tid = if id < 0 { self.by_label(label) } else { id }
        if self.busy {
            throw InvalidTransitionError(
                f"{self.get_fully_qualified_name()} is already in transition state {_LABELS[self.current]}"
            )
        }
        let t = self.find(tid, self.current)
        if t == null {
            let what = if id < 0 { f"'{label}'" } else { f"{id}" }
            let names = self.get_available_transitions().map(|x| x.label)
            throw InvalidTransitionError(
                f"transition {what} is not available in state {_LABELS[self.current]} of {self.get_fully_qualified_name()}; available: {names}"
            )
        }
        let start: TransitionInfo = t
        let previous = lifecycle_state(self.current)
        self.busy = true
        try {
            self.emit(start)
            let inter = start.goal
            if inter == 13 { self.set_entities(true) }
            if inter == 14 or inter == 12 and previous.id == 3 { self.set_entities(false) }
            let r = self.run_callback(inter, previous)
            let code = if r == TransitionCallbackReturn.SUCCESS {
                0
            } elif r == TransitionCallbackReturn.FAILURE {
                1
            } else {
                2
            }
            let done = self.need(_DONE_BASE[inter] + code, inter)
            self.emit(done)
            if self.current == 15 {
                let er = self.run_callback(15, lifecycle_state(inter))
                let ecode = if er == TransitionCallbackReturn.SUCCESS {
                    0
                } elif er == TransitionCallbackReturn.FAILURE {
                    1
                } else {
                    2
                }
                self.emit(self.need(60 + ecode, 15))
            }
            self.set_entities(self.current == 3)
            return r
        } finally {
            self.busy = false
        }
    }

    fn primary(self, id: int) -> LifecycleState {
        self.trigger_transition(id)
        return self.get_current_state()
    }

    #: Configure; returns the new state (rclcpp's `configure()`).
    pub fn configure(self) -> LifecycleState { return self.primary(1) }

    #: Clean up; returns the new state.
    pub fn cleanup(self) -> LifecycleState { return self.primary(2) }

    #: Activate; returns the new state.
    pub fn activate(self) -> LifecycleState { return self.primary(3) }

    #: Deactivate; returns the new state.
    pub fn deactivate(self) -> LifecycleState { return self.primary(4) }

    #: Shut down from whatever primary state the node is in; returns the new state.
    pub fn shutdown(self) -> LifecycleState {
        let id = if self.current == 1 { 5 } elif self.current == 2 { 6 } else { 7 }
        return self.primary(id)
    }

    #: rclpy's `trigger_configure()`.
    pub fn trigger_configure(self) -> TransitionCallbackReturn { return self.trigger_transition(1) }

    #: rclpy's `trigger_activate()`.
    pub fn trigger_activate(self) -> TransitionCallbackReturn { return self.trigger_transition(3) }

    #: rclpy's `trigger_deactivate()`.
    pub fn trigger_deactivate(self) -> TransitionCallbackReturn {
        return self.trigger_transition(4)
    }

    #: rclpy's `trigger_cleanup()`.
    pub fn trigger_cleanup(self) -> TransitionCallbackReturn { return self.trigger_transition(2) }

    #: rclpy's `trigger_shutdown()`.
    pub fn trigger_shutdown(self) -> TransitionCallbackReturn {
        let id = if self.current == 1 { 5 } elif self.current == 2 { 6 } else { 7 }
        return self.trigger_transition(id)
    }

    #: `~/change_state`: success only when the callback returned SUCCESS.
    pub fn srv_change_state(self, req: any, resp: any) -> any {
        let t = req.transition
        var ok = false
        try {
            let r = if t.id == 0 and t.label != "" {
                self.trigger_transition(label: t.label)
            } else {
                self.trigger_transition(t.id)
            }
            ok = r == TransitionCallbackReturn.SUCCESS
        } catch e: InvalidTransitionError {
            self.get_logger().warn(e.message)
        }
        resp.success = ok
        return resp
    }

    #: `~/get_state`.
    pub fn srv_get_state(self, req: any, resp: any) -> any {
        resp.current_state = self.get_current_state().to_msg()
        return resp
    }

    #: `~/get_available_states`.
    pub fn srv_available_states(self, req: any, resp: any) -> any {
        resp.available_states = self.get_available_states().map(|s| s.to_msg())
        return resp
    }

    #: `~/get_available_transitions`.
    pub fn srv_available_transitions(self, req: any, resp: any) -> any {
        resp.available_transitions = self.get_available_transitions().map(|t| _describe(t))
        return resp
    }

    #: `~/get_transition_graph`.
    pub fn srv_transition_graph(self, req: any, resp: any) -> any {
        resp.available_transitions = TRANSITIONS.map(|t| _describe(t))
        return resp
    }
}

fn _describe(t: TransitionInfo) -> any {
    return lm.TransitionDescription(
        lm.Transition(t.id, t.label),
        lifecycle_state(t.start).to_msg(),
        lifecycle_state(t.goal).to_msg()
    )
}

#: Drives other lifecycle nodes through their services, in order: `startup` configures then
#: activates each node in the given order, `shutdown` deactivates, cleans up and shuts down in
#: reverse order. Every call returns a `Future` of whether all steps succeeded, and stops at the
#: first failure. This is the declarative startup ordering ROS leaves to each project (Nav2's
#: lifecycle manager is the usual answer).
pub class LifecycleManager {
    pub let node: Node
    pub let node_names: list[str]
    pub var change: dict[str, any]
    pub var state: dict[str, any]

    pub fn init(self, node: Node, node_names: list[str]) {
        self.node = node
        self.node_names = node_names
        self.change = {}
        self.state = {}
        for n in node_names {
            self.change[n] = node.client(lm.ChangeState, n + "/change_state")
            self.state[n] = node.client(lm.GetState, n + "/get_state")
        }
    }

    #: Wait until every managed node's services are available.
    pub fn wait_for_services(self, timeout_sec: any = null) -> bool {
        for n in self.node_names {
            if not self.change[n].wait_for_service(timeout_sec) or
                not self.state[n].wait_for_service(timeout_sec) {
                return false
            }
        }
        return true
    }

    #: Run transition `id` on node `name`; completes with whether it succeeded.
    pub fn change_state(self, name: str, id: int) -> Future {
        return self.change[name].call_async(lm.ChangeState.Request(transition: lm.Transition(id, ""))).then(
            |r| r.success
        )
    }

    #: The current `LifecycleState` of node `name`.
    pub fn get_state(self, name: str) -> Future {
        return self.state[name].call_async(lm.GetState.Request()).then(
            |r| LifecycleState(r.current_state.id, r.current_state.label)
        )
    }

    fn run(self, steps: list[(str, int)]) -> Future {
        let out = Future()
        _step(self, steps, 0, out)
        return out
    }

    #: Configure every node, then activate every node, in order.
    pub fn startup(self) -> Future {
        var steps: list[(str, int)] = []
        for n in self.node_names { steps.push((n, 1)) }
        for n in self.node_names { steps.push((n, 3)) }
        return self.run(steps)
    }

    #: Deactivate, clean up and shut down every node, in reverse order.
    pub fn shutdown(self) -> Future {
        let rev = self.node_names.reversed()
        var steps: list[(str, int)] = []
        for n in rev { steps.push((n, 4)) }
        for n in rev { steps.push((n, 2)) }
        for n in rev { steps.push((n, 5)) }
        return self.run(steps)
    }

    #: Deactivate every node in reverse order.
    pub fn pause(self) -> Future { return self.run(self.node_names.reversed().map(|n| (n, 4))) }

    #: Activate every node in order.
    pub fn resume(self) -> Future { return self.run(self.node_names.map(|n| (n, 3))) }

    #: Deactivate and clean up every node in reverse order, back to unconfigured.
    pub fn reset(self) -> Future {
        let rev = self.node_names.reversed()
        var steps: list[(str, int)] = []
        for n in rev { steps.push((n, 4)) }
        for n in rev { steps.push((n, 2)) }
        return self.run(steps)
    }
}

fn _step(m: LifecycleManager, steps: list[(str, int)], i: int, out: Future) -> void {
    if i >= steps.len() {
        out.set_result(true)
        return
    }
    let (name, id) = steps[i]
    m.change_state(name, id).add_done_callback(fn(f: Future) -> void {
        if f.exception() == null and f.result() == true {
            _step(m, steps, i + 1, out)
        } else {
            m.node.get_logger().error(f"lifecycle manager: transition {id} of {name} failed; stopping")
            out.set_result(false)
        }
    })
}
