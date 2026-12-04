#: Lifecycle nodes: the state machine and its callbacks, error handling, lifecycle publishers,
#: the lifecycle services and transition events, and the lifecycle manager.
import jairos as ros
from jairos import Context, Node, TimeSource, SingleThreadedExecutor
from jairos import LifecycleNode, LifecycleManager, LifecycleState, TransitionCallbackReturn, InvalidTransitionError
from jairos.msg.lifecycle_msgs import ChangeState, GetState, GetAvailableStates, GetAvailableTransitions, Transition, TransitionEvent
from jairos.msg.lifecycle_msgs import State as StateMsg
from jairos.msg.std_msgs import String
from std.test import assert_eq, assert_true, assert_false, assert_throws

fn fresh() -> Context { return Context(args: [], time: TimeSource.manual_at()) }

class Talker extends LifecycleNode {
    pub var log: list[str]
    pub var pub_: any
    pub var fail_activate: bool
    pub var error_cleanup: bool
    pub var error_result: TransitionCallbackReturn

    fn init(self, ctx: Context, name: str = "lc_talker") {
        super.init(name, context: ctx, enable_rosout: false)
        self.log = []
        self.pub_ = null
        self.fail_activate = false
        self.error_cleanup = false
        self.error_result = TransitionCallbackReturn.SUCCESS
    }

    pub fn on_configure(self, state: LifecycleState) -> TransitionCallbackReturn {
        self.log.push(f"configure from {state.label}")
        self.pub_ = self.create_lifecycle_publisher(String, "lifecycle_chatter")
        return TransitionCallbackReturn.SUCCESS
    }

    pub fn on_activate(self, state: LifecycleState) -> TransitionCallbackReturn {
        self.log.push("activate")
        if self.fail_activate { return TransitionCallbackReturn.FAILURE }
        self.pub_.publish(String(data: "first"))
        return TransitionCallbackReturn.SUCCESS
    }

    pub fn on_deactivate(self, state: LifecycleState) -> TransitionCallbackReturn {
        self.log.push("deactivate")
        return TransitionCallbackReturn.SUCCESS
    }

    pub fn on_cleanup(self, state: LifecycleState) -> TransitionCallbackReturn {
        self.log.push("cleanup")
        if self.error_cleanup { throw RuntimeError("cleanup broke") }
        return TransitionCallbackReturn.SUCCESS
    }

    pub fn on_shutdown(self, state: LifecycleState) -> TransitionCallbackReturn {
        self.log.push(f"shutdown from {state.label}")
        return TransitionCallbackReturn.SUCCESS
    }

    pub fn on_error(self, state: LifecycleState) -> TransitionCallbackReturn {
        self.log.push(f"error in {state.label}")
        return self.error_result
    }
}

fn test_primary_transitions_and_publisher_activation() -> void {
    let ctx = fresh()
    let t = Talker(ctx)
    let listener = Node("lc_listener", context: ctx, enable_rosout: false)
    var got: list[str] = []
    listener.subscribe(String, "lifecycle_chatter", |m| got.push(m.data))
    assert_eq(t.get_current_state().label, "unconfigured")
    assert_eq(t.configure().label, "inactive")
    t.pub_.publish(String(data: "dropped"))
    assert_false(t.pub_.is_activated())
    assert_eq(t.activate().label, "active")
    assert_true(t.pub_.is_activated())
    t.pub_.publish(String(data: "live"))
    assert_eq(t.deactivate().label, "inactive")
    t.pub_.publish(String(data: "dropped again"))
    assert_eq(t.cleanup().label, "unconfigured")
    assert_eq(t.shutdown().label, "finalized")
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(listener)
    ex.spin_all()
    assert_eq(got, ["first", "live"])
    assert_eq(
        t.log,
        [
            "configure from unconfigured",
            "activate",
            "deactivate",
            "cleanup",
            "shutdown from unconfigured",
        ]
    )
    assert_throws(InvalidTransitionError, || t.activate())
    ctx.shutdown()
}

fn test_failure_and_error_paths() -> void {
    let ctx = fresh()
    let t = Talker(ctx)
    t.configure()
    t.fail_activate = true
    assert_eq(t.trigger_activate(), TransitionCallbackReturn.FAILURE)
    assert_eq(t.get_current_state().label, "inactive")
    assert_false(t.pub_.is_activated())
    t.error_cleanup = true
    assert_eq(t.trigger_cleanup(), TransitionCallbackReturn.ERROR)
    assert_eq(t.get_current_state().label, "unconfigured")
    assert_eq(t.log[t.log.len() - 1], "error in cleaningup")
    t.error_cleanup = false
    t.configure()
    t.error_cleanup = true
    t.error_result = TransitionCallbackReturn.FAILURE
    t.cleanup()
    assert_eq(t.get_current_state().label, "finalized")
    var message = ""
    try { t.configure() } catch e: InvalidTransitionError { message = e.message }
    assert_true(message.contains("not available in state finalized"))
    ctx.shutdown()
}

fn test_services_events_and_labels() -> void {
    let ctx = fresh()
    let t = Talker(ctx, "managed")
    let probe = Node("probe", context: ctx, enable_rosout: false)
    var events: list[TransitionEvent] = []
    probe.subscribe(TransitionEvent, "/managed/transition_event", |e| events.push(e))
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(t)
    ex.add_node(probe)
    let change = probe.client(ChangeState, "/managed/change_state")
    let get = probe.client(GetState, "/managed/get_state")
    assert_true(
        change.call(ChangeState.Request(transition: Transition(Transition.TRANSITION_CONFIGURE, "")), 1.0).success
    )
    assert_true(
        change.call(ChangeState.Request(transition: Transition(0, "activate")), 1.0).success
    )
    assert_eq(get.call(GetState.Request(), 1.0).current_state.id, StateMsg.PRIMARY_STATE_ACTIVE)
    assert_false(
        change.call(ChangeState.Request(transition: Transition(Transition.TRANSITION_CONFIGURE, "")), 1.0).success
    )
    let states = probe.client(GetAvailableStates, "/managed/get_available_states").call(
        GetAvailableStates.Request(),
        1.0
    )
    assert_eq(states.available_states.len(), 11)
    let avail = probe.client(GetAvailableTransitions, "/managed/get_available_transitions").call(
        GetAvailableTransitions.Request(),
        1.0
    )
    assert_eq(avail.available_transitions.map(|d| d.transition.label), ["deactivate", "shutdown"])
    let graph = probe.client(GetAvailableTransitions, "/managed/get_transition_graph").call(
        GetAvailableTransitions.Request(),
        1.0
    )
    assert_eq(graph.available_transitions.len(), 25)
    ex.spin_all()
    assert_eq(
        events.map(|e| e.goal_state.label),
        ["configuring", "inactive", "activating", "active"]
    )
    assert_eq(events[1].transition.id, Transition.TRANSITION_ON_CONFIGURE_SUCCESS)
    ctx.shutdown()
}

fn test_destroy_shuts_down() -> void {
    let ctx = fresh()
    let t = Talker(ctx)
    t.configure()
    t.activate()
    t.destroy_node()
    assert_eq(t.log[t.log.len() - 1], "shutdown from active")
    assert_eq(t.get_current_state().label, "finalized")
    ctx.shutdown()
}

fn test_lifecycle_manager_orders_startup_and_shutdown() -> void {
    let ctx = fresh()
    let a = Talker(ctx, "camera")
    let b = Talker(ctx, "detector")
    let mgr_node = Node("lifecycle_manager", context: ctx, enable_rosout: false)
    let mgr = LifecycleManager(mgr_node, ["/camera", "/detector"])
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(a)
    ex.add_node(b)
    ex.add_node(mgr_node)
    assert_true(mgr.wait_for_services(1.0))
    var order: list[str] = []
    a.log = []
    b.log = []
    let up = mgr.startup()
    assert_true(ex.spin_until_future_complete(up, 2.0))
    assert_true(up.result())
    assert_eq(a.get_current_state().label, "active")
    assert_eq(b.get_current_state().label, "active")
    let st = mgr.get_state("/detector")
    ex.spin_until_future_complete(st, 1.0)
    assert_eq(st.result().label, "active")
    let down = mgr.shutdown()
    assert_true(ex.spin_until_future_complete(down, 2.0))
    assert_true(down.result())
    assert_eq(
        b.log,
        [
            "configure from unconfigured",
            "activate",
            "deactivate",
            "cleanup",
            "shutdown from unconfigured",
        ]
    )
    let again = mgr.startup()
    ex.spin_until_future_complete(again, 2.0)
    assert_false(again.result())
    ctx.shutdown()
}
