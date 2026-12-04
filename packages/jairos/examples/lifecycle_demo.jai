#: The ROS 2 lifecycle demo: lc_talker publishes only while active, a listener prints messages
#: and transition events, and a service client walks the talker through configure, activate,
#: deactivate, cleanup and shutdown with `~/change_state` and `~/get_state`.
#:     ./jaithon run packages/jairos/examples/lifecycle_demo.jai
import jairos as ros
from jairos import Node, LifecycleNode, LifecycleState, TransitionCallbackReturn, SingleThreadedExecutor
from jairos.msg.std_msgs import String
from jairos.msg.lifecycle_msgs import ChangeState, GetState, Transition, TransitionEvent

class LifecycleTalker extends LifecycleNode {
    pub var pub_: any
    pub var count: int

    fn init(self) {
        super.init("lc_talker")
        self.pub_ = null
        self.count = 0
        self.every(ros.ms(200), self.publish)
    }

    fn publish(self) -> void {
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

    pub fn on_configure(self, state: LifecycleState) -> TransitionCallbackReturn {
        self.pub_ = self.create_lifecycle_publisher(String, "lifecycle_chatter")
        self.get_logger().info(f"on_configure() is called from {state.label}")
        return TransitionCallbackReturn.SUCCESS
    }

    pub fn on_activate(self, state: LifecycleState) -> TransitionCallbackReturn {
        self.get_logger().info("on_activate() is called.")
        return TransitionCallbackReturn.SUCCESS
    }

    pub fn on_deactivate(self, state: LifecycleState) -> TransitionCallbackReturn {
        self.get_logger().info("on_deactivate() is called.")
        return TransitionCallbackReturn.SUCCESS
    }

    pub fn on_cleanup(self, state: LifecycleState) -> TransitionCallbackReturn {
        self.pub_ = null
        self.get_logger().info("on_cleanup() is called.")
        return TransitionCallbackReturn.SUCCESS
    }

    pub fn on_shutdown(self, state: LifecycleState) -> TransitionCallbackReturn {
        self.pub_ = null
        self.get_logger().info(f"on_shutdown() is called from state {state.label}.")
        return TransitionCallbackReturn.SUCCESS
    }
}

class LifecycleListener extends Node {
    fn init(self) {
        super.init("listener")
        self.subscribe(
            String,
            "lifecycle_chatter",
            |m| self.get_logger().info(f"data_callback: {m.data}")
        )
        self.subscribe(
            TransitionEvent,
            "/lc_talker/transition_event",
            |e| self.get_logger().info(f"notify callback: Transition from state {e.start_state.label} to {e.goal_state.label}")
        )
    }
}

ros.init()
let talker = LifecycleTalker()
let listener = LifecycleListener()
let service_client = Node("lc_client")
let ex = SingleThreadedExecutor()
ex.add_node(talker)
ex.add_node(listener)
ex.add_node(service_client)
let change = service_client.client(ChangeState, "/lc_talker/change_state")
let get = service_client.client(GetState, "/lc_talker/get_state")
let log = service_client.get_logger()
change.wait_for_service(2.0)

fn wait_a_bit(ex: SingleThreadedExecutor, seconds: float) -> void {
    let stop_at = ros.default_context().domain.time.steady_ns() + int(seconds * 1e9)
    while ros.default_context().domain.time.steady_ns() < stop_at { ex.spin_once(0.05) }
}

for id in [
    Transition.TRANSITION_CONFIGURE,
    Transition.TRANSITION_ACTIVATE,
    Transition.TRANSITION_DEACTIVATE,
    Transition.TRANSITION_CLEANUP,
    Transition.TRANSITION_UNCONFIGURED_SHUTDOWN,
] {
    let ok = change.call(ChangeState.Request(transition: Transition(id, "")), 2.0).success
    let state = get.call(GetState.Request(), 2.0).current_state
    log.info(
        f"Transition {id} {if ok { "successfully triggered" } else { "failed" }}. Node lc_talker has current state {state.label}."
    )
    wait_a_bit(ex, 0.5)
}
ros.shutdown()
