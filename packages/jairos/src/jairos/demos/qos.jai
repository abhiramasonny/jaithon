#: The demos of ROS 2's `quality_of_service_demo_cpp` (deadline, lifespan, liveliness,
#: incompatible_qos, qos_overrides), as components. The demos that are a `main()` in ROS take the
#: same command line arguments after `jros run quality_of_service_demo_cpp <name>`.
import jairos as ros
from jairos import Node, QoS, Reliability, Durability, Liveliness, PolicyKind, History
from jairos import SingleThreadedExecutor, QosOverridingOptions, QosCallbackResult
from jairos.component import register_component
from jairos.msg.std_msgs import String
from jairos.msg.sensor_msgs import Image
from std.io import stdout, stderr
from std.tty import isatty, with_cbreak, read_key

#: quality_of_service_demo's `Talker`: "Talker says <n>" every `period_ms`, at most `count`
#: messages when `count` is not 0.
pub class Talker extends Node {
    pub var qos: QoS
    pub var topic: str
    pub var stop_at: int
    pub var period_ms: int
    pub var assert_ms: int
    pub var published: int
    pub var pub_: any
    pub var publish_timer: any
    pub var pause_timer: any
    pub var assert_timer: any
    pub var on_deadline: any
    pub var on_incompatible: any

    pub fn init(
        self,
        qos: QoS,
        topic: str,
        count: int = 0,
        period_ms: int = 500,
        assert_ms: int = 0
    ) {
        super.init("talker")
        self.qos = qos
        self.topic = topic
        self.stop_at = count
        self.period_ms = period_ms
        self.assert_ms = assert_ms
        self.published = 0
        self.pub_ = null
        self.publish_timer = null
        self.pause_timer = null
        self.assert_timer = null
        self.on_deadline = null
        self.on_incompatible = null
    }

    #: Create the publisher and the timers.
    pub fn initialize(self) -> void {
        self.get_logger().info("Talker starting up")
        self.pub_ = self.publisher(
            String,
            self.topic,
            qos: self.qos,
            on_deadline_missed: self.on_deadline,
            on_incompatible_qos: self.on_incompatible
        )
        self.publish_timer = self.create_wall_timer(ros.ms(self.period_ms), self.publish)
        if self.assert_ms != 0 {
            self.assert_timer = self.create_wall_timer(
                ros.ms(self.assert_ms),
                self.assert_liveliness
            )
        }
    }

    #: Publish the next message.
    pub fn publish(self) -> void {
        let msg = String(data: f"Talker says {self.published}")
        self.get_logger().info(f"Publishing: '{msg.data}'")
        self.pub_.publish(msg)
        self.published += 1
        if self.stop_at > 0 and self.published >= self.stop_at { self.publish_timer.cancel() }
    }

    #: Assert the publisher's liveliness (MANUAL_BY_TOPIC).
    pub fn assert_liveliness(self) -> void {
        print("asserting publisher liveliness")
        stdout.flush()
        self.pub_.assert_liveliness()
    }

    #: Stop publishing for `ms`, then publish once and resume.
    pub fn pause_publish_for(self, ms: int) -> void {
        if self.pause_timer != null { return }
        self.publish_timer.cancel()
        self.pause_timer = self.create_wall_timer(ros.ms(ms), self.on_resume)
    }

    #: The pause is over.
    pub fn on_resume(self) -> void {
        self.publish()
        self.publish_timer.reset()
        self.destroy_timer(self.pause_timer)
        self.pause_timer = null
    }

    #: Stop publishing and asserting (the MANUAL_BY_TOPIC liveliness demo's "kill").
    pub fn stop_publish_and_assert_liveliness(self) -> void {
        self.publish_timer.cancel()
        if self.assert_timer != null {
            self.assert_timer.cancel()
            self.assert_timer = null
        }
    }
}

#: quality_of_service_demo's `Listener`: logs what it hears; can subscribe later.
pub class Listener extends Node {
    pub var qos: QoS
    pub var topic: str
    pub var deferred: bool
    pub var sub: any
    pub var on_deadline: any
    pub var on_liveliness: any
    pub var on_incompatible: any

    pub fn init(self, qos: QoS, topic: str, deferred: bool = false) {
        super.init("listener")
        self.qos = qos
        self.topic = topic
        self.deferred = deferred
        self.sub = null
        self.on_deadline = null
        self.on_liveliness = null
        self.on_incompatible = null
    }

    #: Log start-up and subscribe unless deferred.
    pub fn initialize(self) -> void {
        self.get_logger().info("Listener starting up")
        if not self.deferred { self.start_listening() }
    }

    #: Subscribe (once).
    pub fn start_listening(self) -> void {
        if self.sub != null { return }
        self.sub = self.subscribe(
            String,
            self.topic,
            self.on_message,
            qos: self.qos,
            on_deadline_missed: self.on_deadline,
            on_liveliness_changed: self.on_liveliness,
            on_incompatible_qos: self.on_incompatible
        )
    }

    #: One message.
    pub fn on_message(self, msg: String) -> void {
        self.get_logger().info(f"Listener heard: [{msg.data}]")
    }
}

fn _option(args: list[str], name: str) -> str? {
    for i in range(args.len() - 1) {
        if args[i] == name { return args[i + 1] }
    }
    return null
}

fn _int_option(args: list[str], name: str, default: int) -> int {
    let v = _option(args, name)
    if v == null { return default }
    return int(v)
}

fn _policy_number(kind: PolicyKind) -> int { return 1 << kind.ordinal() }

#: `deadline <ms> [--publish-for ms] [--pause-for ms]`: deadline missed events while the talker
#: pauses.
pub class DeadlineDemo extends Listener {
    pub var talker: Talker

    pub fn init(self) {
        let args = ros.default_context().args.unparsed
        let deadline = int(args[0])
        let publish_for = _int_option(args, "--publish-for", 5000)
        let pause_for = _int_option(args, "--pause-for", 1000)
        let topic = "qos_deadline_chatter"
        let qos = QoS(10, deadline: ros.ms(deadline))
        let talker = Talker(qos, topic)
        talker.on_deadline = fn(e: any) -> void {
            talker.get_logger().info(f"Offered deadline missed - total {e.total_count} delta {e.total_count_change}")
        }
        super.init(qos, topic)
        self.talker = talker
        self.on_deadline = self.on_requested_deadline
        talker.initialize()
        self.initialize()
        talker.create_wall_timer(ros.ms(publish_for), fn() -> void {
            talker.pause_publish_for(pause_for)
        })
    }

    #: The listener missed its deadline.
    pub fn on_requested_deadline(self, e: any) -> void {
        self.get_logger().info(
            f"Requested deadline missed - total {e.total_count} delta {e.total_count_change}"
        )
    }

    #: The talker spins in the same executor, added before the listener as in the demo.
    pub fn spin_driver(self, executor: any) -> bool {
        executor.remove_node(self)
        executor.add_node(self.talker)
        executor.add_node(self)
        return false
    }
}

#: `lifespan <ms> [--history n] [--publish-count n] [--subscribe-after ms]`: a late subscriber
#: gets only the transient-local samples younger than the lifespan.
pub class LifespanDemo extends Listener {
    pub var talker: Talker

    pub fn init(self) {
        let args = ros.default_context().args.unparsed
        let lifespan = int(args[0])
        let history = _int_option(args, "--history", 10)
        let count = _int_option(args, "--publish-count", 5)
        let after = _int_option(args, "--subscribe-after", 5000)
        let topic = "qos_lifespan_chatter"
        let qos = QoS(
            history,
            reliability: Reliability.RELIABLE,
            durability: Durability.TRANSIENT_LOCAL,
            lifespan: ros.ms(lifespan)
        )
        let talker = Talker(qos, topic, count)
        super.init(qos, topic, true)
        self.talker = talker
        talker.initialize()
        self.initialize()
        self.create_wall_timer(ros.ms(after), self.start_listening)
    }

    #: The talker spins in the same executor, added before the listener as in the demo.
    pub fn spin_driver(self, executor: any) -> bool {
        executor.remove_node(self)
        executor.add_node(self.talker)
        executor.add_node(self)
        return false
    }
}

#: `liveliness <lease ms> [--policy AUTOMATIC|MANUAL_BY_TOPIC] [--topic-assert-period ms]
#: [--kill-publisher-after ms]`: liveliness changed events when the talker goes away.
pub class LivelinessDemo extends Listener {
    pub var talker: Talker?
    pub var automatic: bool
    pub var ex: any

    pub fn init(self) {
        let args = ros.default_context().args.unparsed
        let lease = int(args[0])
        let assert_ms = _int_option(args, "--topic-assert-period", 0)
        let kill_after = _int_option(args, "--kill-publisher-after", 3000)
        let policy = _option(args, "--policy") ?? "AUTOMATIC"
        let kind = if policy == "MANUAL_BY_TOPIC" {
            Liveliness.MANUAL_BY_TOPIC
        } else {
            Liveliness.AUTOMATIC
        }
        let topic = "qos_liveliness_chatter"
        let qos = QoS(10, liveliness: kind, lease: ros.ms(lease))
        let talker = Talker(qos, topic, 0, 500, assert_ms)
        super.init(qos, topic)
        self.talker = talker
        self.automatic = kind == Liveliness.AUTOMATIC
        self.ex = null
        self.on_liveliness = self.on_changed
        talker.initialize()
        self.initialize()
        self.create_wall_timer(ros.ms(kill_after), self.kill_talker)
    }

    #: Liveliness of the talker changed.
    pub fn on_changed(self, e: any) -> void {
        let log = self.get_logger()
        log.info("Liveliness changed event:")
        log.info(f"  alive_count: {e.alive_count}")
        log.info(f"  not_alive_count: {e.not_alive_count}")
        log.info(f"  alive_count_change: {e.alive_count_change}")
        log.info(f"  not_alive_count_change: {e.not_alive_count_change}")
    }

    #: AUTOMATIC: remove and destroy the talker; MANUAL_BY_TOPIC: stop it asserting.
    pub fn kill_talker(self) -> void {
        let t = self.talker
        if t == null { return }
        if self.automatic {
            if self.ex != null { self.ex.remove_node(t) }
            t.destroy_node()
            self.talker = null
        } else {
            t.stop_publish_and_assert_liveliness()
        }
    }

    #: The talker spins in the same executor, added before the listener as in the demo.
    pub fn spin_driver(self, executor: any) -> bool {
        self.ex = executor
        executor.remove_node(self)
        executor.add_node(self.talker)
        executor.add_node(self)
        return false
    }
}

#: `incompatible_qos <policy>`: a talker and a listener whose QoS cannot match, reporting the
#: incompatibility events while the talker publishes five messages.
pub class IncompatibleQosDemo extends Listener {
    pub fn init(self) {
        let args = ros.default_context().args.unparsed
        let name = if args.len() > 0 { args[0] } else { "" }
        var pub_qos = QoS(10)
        var sub_qos = QoS(10)
        if name == "durability" {
            print(
                "Durability incompatibility selected.\nIncompatibility condition: publisher durability kind < subscription durability kind.\nSetting publisher durability to: VOLATILE\nSetting subscription durability to: TRANSIENT_LOCAL"
            )
            pub_qos = QoS(10, durability: Durability.VOLATILE)
            sub_qos = QoS(10, durability: Durability.TRANSIENT_LOCAL)
        } elif name == "deadline" {
            print(
                "Deadline incompatibility selected.\nIncompatibility condition: publisher deadline > subscription deadline\nSetting publisher deadline to: 2 seconds\nSetting subscription deadline to: 1 second"
            )
            pub_qos = QoS(10, deadline: ros.ms(2000))
            sub_qos = QoS(10, deadline: ros.ms(1000))
        } elif name == "liveliness_policy" {
            print(
                "Liveliness Policy incompatibility selected.\nIncompatibility condition: publisher liveliness policy < subscripition liveliness policy.\nSetting publisher liveliness policy to: AUTOMATIC\nSetting subscription liveliness policy to: MANUAL_BY_TOPIC"
            )
            pub_qos = QoS(10, liveliness: Liveliness.AUTOMATIC)
            sub_qos = QoS(10, liveliness: Liveliness.MANUAL_BY_TOPIC)
        } elif name == "liveliness_lease_duration" {
            print(
                "Liveliness lease duration incompatibility selected.\nIncompatibility condition: publisher liveliness lease duration > subscription liveliness lease duration\nSetting publisher liveliness lease duration to: 2 seconds\nSetting subscription liveliness lease duration to: 1 seconds"
            )
            pub_qos = QoS(10, lease: ros.ms(2000))
            sub_qos = QoS(10, lease: ros.ms(1000))
        } elif name == "reliability" {
            print(
                "Reliability incompatibility selected.\nIncompatibility condition: publisher reliability < subscripition reliability.\nSetting publisher reliability to: BEST_EFFORT\nSetting subscription reliability to: RELIABLE"
            )
            pub_qos = QoS(10, reliability: Reliability.BEST_EFFORT)
            sub_qos = QoS(10, reliability: Reliability.RELIABLE)
        }
        print("")
        stdout.flush()
        let topic = "qos_incompatible_qos_chatter"
        let talker = Talker(pub_qos, topic, 5)
        talker.on_incompatible = fn(e: any) -> void {
            talker.get_logger().info(f"Offered incompatible qos - total {e.total_count} delta {e.total_count_change} last_policy_kind: {_policy_number(e.last_policy_kind)}")
        }
        super.init(sub_qos, topic)
        self.on_incompatible = self.on_requested
        talker.initialize()
        self.initialize()
        let ex = SingleThreadedExecutor(self.context)
        ex.add_node(talker)
        ex.add_node(self)
        while talker.published < 5 { ex.spin_once() }
        ex.remove_node(talker)
        ex.remove_node(self)
        self.context.shutdown("incompatible_qos is done")
    }

    #: The listener's side of the incompatibility.
    pub fn on_requested(self, e: any) -> void {
        self.get_logger().info(
            f"Requested incompatible qos - total {e.total_count} delta {e.total_count_change} last_policy_kind: {_policy_number(e.last_policy_kind)}"
        )
    }
}

fn _depth_at_most_10(q: QoS) -> QosCallbackResult {
    if q.depth > 10 {
        return QosCallbackResult(false, "expected history depth less or equal than 10")
    }
    return QosCallbackResult(true)
}

fn _override_policies() -> list[PolicyKind] {
    return [PolicyKind.DEPTH, PolicyKind.DURABILITY, PolicyKind.HISTORY, PolicyKind.RELIABILITY]
}

#: `qos_overrides_talker`: a 1 MB-growing Image every 3 s on a publisher whose depth, durability,
#: history and reliability are parameters; depth above 10 is rejected.
pub class QosOverridesTalker extends Node {
    pub var msg: Image
    pub var pub_: any

    pub fn init(self) {
        super.init("qos_overrides_talker")
        self.msg = Image()
        self.pub_ = self.publisher(
            Image,
            "qos_overrides_chatter",
            qos: 1,
            qos_overriding_options: QosOverridingOptions(_override_policies(), _depth_at_most_10)
        )
        self.create_wall_timer(ros.sec(3.0), self.on_timer)
    }

    #: Grow the image by 1 MB, stamp and publish it.
    pub fn on_timer(self) -> void {
        self.msg.data = bytes(list(self.msg.data) + [0] * (1024 * 1024))
        let now = self.get_clock().now()
        self.msg.header.stamp = now.to_msg()
        self.get_logger().info(f"Publishing an image, sent at [{now.nanoseconds / 1e9:.6f}]")
        self.pub_.publish(self.msg)
    }
}

#: `qos_overrides_listener`: the matching subscription, its QoS also overridable.
pub class QosOverridesListener extends Node {
    pub fn init(self) {
        super.init("qos_overrides_listener")
        self.subscribe(
            Image,
            "qos_overrides_chatter",
            self.on_image,
            qos: 1,
            qos_overriding_options: QosOverridingOptions(_override_policies(), _depth_at_most_10)
        )
    }

    #: One image.
    pub fn on_image(self, msg: Image) -> void {
        let now = self.get_clock().now()
        let sent = ros.Time.from_msg(msg.header.stamp)
        self.get_logger().info(
            f"I heard an image. Message single trip latency: [{(now.nanoseconds - sent.nanoseconds) / 1e9:.6f}]"
        )
    }
}

#: `message_lost_talker [-s KiB]`: a large Image (8 MiB by default) every 3 s on a depth-1 topic.
pub class MessageLostTalker extends Node {
    pub var msg: Image
    pub var pub_: any

    pub fn init(self) {
        let args = ros.default_context().args.unparsed
        super.init("message_lost_talker")
        let size = _int_option(args, "-s", 8192)
        self.msg = Image(data: bytes([0] * (size * 1024)))
        self.pub_ = self.publisher(Image, "message_lost_chatter", qos: 1)
        self.create_wall_timer(ros.sec(3.0), self.on_timer)
    }

    #: Stamp and publish the image.
    pub fn on_timer(self) -> void {
        let now = self.get_clock().now()
        self.msg.header.stamp = now.to_msg()
        self.get_logger().info(f"Publishing an image, sent at [{now.nanoseconds / 1e9:.6f}]")
        self.pub_.publish(self.msg)
    }
}

#: `message_lost_listener`: logs each image and every message lost event.
pub class MessageLostListener extends Node {
    pub fn init(self) {
        super.init("MessageLostListener")
        self.subscribe(
            Image,
            "message_lost_chatter",
            self.on_image,
            qos: 1,
            on_message_lost: self.on_lost
        )
    }

    #: One image.
    pub fn on_image(self, msg: Image) -> void {
        let now = self.get_clock().now()
        let sent = ros.Time.from_msg(msg.header.stamp)
        self.get_logger().info(
            f"I heard an image. Message single trip latency: [{(now.nanoseconds - sent.nanoseconds) / 1e9:.6f}]"
        )
    }

    #: Samples were lost.
    pub fn on_lost(self, info: any) -> void {
        self.get_logger().info(
            f"Some messages were lost:\n>\tNumber of new lost messages: {info.total_count_change} \n>\tTotal number of messages lost: {info.total_count}"
        )
    }
}

fn _seconds_g(ns: int) -> str {
    let s = if ns <= 0 { 9223372036.854775807 } else { float(ns) / 1e9 }
    return f"{s:g}"
}

#: quality_of_service_demo's `print_qos`: the profile as the interactive demos print it.
pub fn print_qos(q: QoS) -> void {
    let history = if q.history == History.KEEP_LAST {
        "keep last"
    } elif q.history == History.KEEP_ALL {
        "keep all"
    } else {
        "invalid"
    }
    print(f"HISTORY POLICY: {history} (depth: {q.depth})")
    print(
        f"RELIABILITY POLICY: {if q.reliability == Reliability.RELIABLE { "reliable" } elif q.reliability == Reliability.BEST_EFFORT { "best effort" } else { "invalid" }}"
    )
    print(
        f"DURABILITY POLICY: {if q.durability == Durability.TRANSIENT_LOCAL { "transient local" } elif q.durability == Durability.VOLATILE { "volatile" } else { "invalid" }}"
    )
    print(f"DEADLINE: {_seconds_g(q.deadline_ns)}")
    print(f"LIFESPAN: {_seconds_g(q.lifespan_ns)}")
    let kind = if q.liveliness == Liveliness.MANUAL_BY_TOPIC {
        "manual by topic"
    } elif q.liveliness == Liveliness.AUTOMATIC or q.liveliness == Liveliness.SYSTEM_DEFAULT {
        "automatic"
    } else {
        "invalid"
    }
    print(f"LIVELINESS POLICY: {kind} (lease duration: {_seconds_g(q.lease_ns)})")
    stdout.flush()
}

fn _interactive_qos(args: list[str]) -> QoS? {
    var q = QoS(10)
    let deadline = _option(args, "--deadline")
    if deadline != null {
        q = q.replace(deadline: ros.ms(int(1000.0 * (deadline.to_float() ?? 0.0))))
    }
    let kind = _option(args, "--liveliness")
    if kind != null {
        if kind == "AUTOMATIC" {
            q = q.replace(liveliness: Liveliness.AUTOMATIC)
        } elif kind == "MANUAL_BY_TOPIC" {
            q = q.replace(liveliness: Liveliness.MANUAL_BY_TOPIC)
        } else {
            print("error: invalid liveliness kind specified")
            print("must be one of: AUTOMATIC, MANUAL_BY_TOPIC")
            return null
        }
    }
    let lease = _option(args, "--lease")
    if lease != null { q = q.replace(lease: ros.ms(int(1000.0 * (lease.to_float() ?? 0.0)))) }
    return q
}

#: The interactive demos' key loop: `on_key(key)` for each key until it returns false; the node's
#: callbacks run between keys.
fn _key_loop(node: Node, executor: any, on_key: any) -> void {
    if not isatty(0) {
        stderr.write(
            "terminate called after throwing an instance of 'std::runtime_error'\n  what():  Failed to get old console mode\n"
        )
        node.context.shutdown("no terminal")
        return
    }
    with_cbreak(fn() -> any {
        loop {
            if not node.context.ok() {
                break
            }
            executor.spin_once(0.0)
            let key = read_key(timeout_ms: 100)
            if key == null {
                continue
            }
            if not on_key(key.lower()) {
                break
            }
        }
        return null
    })
    node.context.shutdown("interactive demo quit")
}

#: `interactive_publisher [--delay s] [--deadline s] [--liveliness KIND] [--lease s]`: p asserts
#: liveliness, s toggles publishing, q prints the QoS, x exits.
pub class InteractivePublisher extends Talker {
    pub fn init(self) {
        let args = ros.default_context().args.unparsed
        let q = _interactive_qos(args)
        let delay = _option(args, "--delay")
        super.init(q ?? QoS(10), "qos_chatter", 0, if delay != null {
            int(1000.0 * (delay.to_float() ?? 0.5))
        } else {
            500
        })
        if q == null {
            self.context.shutdown("bad arguments")
            return
        }
        self.on_deadline = fn(e: any) -> void {
            self.get_logger().info(f"Deadline missed - total {e.total_count} (delta {e.total_count_change})")
        }
        self.initialize()
        print_qos(self.pub_.qos)
    }

    #: Keys.
    pub fn spin_driver(self, executor: any) -> bool {
        _key_loop(self, executor, fn(k: str) -> bool {
            if k == "x" {
                return false
            }
            if k == "p" {
                self.assert_liveliness()
            }
            if k == "s" {
                self.toggle_publish()
            }
            if k == "q" {
                print_qos(self.pub_.qos)
            }
            return true
        })
        return true
    }

    #: Start or stop the publish timer.
    pub fn toggle_publish(self) -> void {
        if self.publish_timer.is_canceled() {
            print("start sending messages")
            self.publish_timer.reset()
        } else {
            print("stop sending messages")
            self.publish_timer.cancel()
        }
        stdout.flush()
    }
}

#: `interactive_subscriber [--deadline s] [--liveliness KIND] [--lease s]`: q prints the QoS, x exits.
pub class InteractiveSubscriber extends Listener {
    pub fn init(self) {
        let q = _interactive_qos(ros.default_context().args.unparsed)
        super.init(q ?? QoS(10), "qos_chatter")
        if q == null {
            self.context.shutdown("bad arguments")
            return
        }
        self.on_deadline = fn(e: any) -> void {
            self.get_logger().info(f"Deadline missed - total {e.total_count} (delta {e.total_count_change})")
        }
        self.on_liveliness = fn(e: any) -> void {
            self.get_logger().info(f"Liveliness changed - alive {e.alive_count} (delta {e.alive_count_change}), not alive {e.not_alive_count} (delta {e.not_alive_count_change})")
        }
        self.initialize()
        print_qos(self.sub.qos)
    }

    #: Keys.
    pub fn spin_driver(self, executor: any) -> bool {
        _key_loop(self, executor, fn(k: str) -> bool {
            if k == "x" {
                return false
            }
            if k == "q" {
                print_qos(self.sub.qos)
            }
            return true
        })
        return true
    }
}

register_component("quality_of_service_demo::Deadline", DeadlineDemo)
register_component("quality_of_service_demo::InteractivePublisher", InteractivePublisher)
register_component("quality_of_service_demo::InteractiveSubscriber", InteractiveSubscriber)
register_component("quality_of_service_demo::Lifespan", LifespanDemo)
register_component("quality_of_service_demo::Liveliness", LivelinessDemo)
register_component("quality_of_service_demo::IncompatibleQos", IncompatibleQosDemo)
register_component("quality_of_service_demo::QosOverridesTalker", QosOverridesTalker)
register_component("quality_of_service_demo::QosOverridesListener", QosOverridesListener)
register_component("quality_of_service_demo::MessageLostTalker", MessageLostTalker)
register_component("quality_of_service_demo::MessageLostListener", MessageLostListener)
