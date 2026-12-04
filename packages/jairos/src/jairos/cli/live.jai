#: What verbs that need endpoints share: one hidden node `_jros_<pid>` (no parameter services,
#: parameter events, rosout or type description service), its executor, and the `--qos-*` options.
from std.io import stdout
from std.os import pid, env
from std.time import monotonic_ns
from jairos.runtime import Context
from jairos.node import Node
from jairos.executor import SingleThreadedExecutor
from jairos.qos import QoS, History, Reliability, Durability, Liveliness
from .args import Parser
from .graphview import GraphView, domain_id, is_reliable, is_transient_local

#: How long a verb waits for a service to appear or answer: `seconds`, or `JROS_SERVICE_WAIT` when
#: that is longer (a loaded machine, slow peers). Waits end as soon as the service answers.
pub fn service_wait(seconds: float) -> float {
    let extra = (env("JROS_SERVICE_WAIT") ?? "").to_float() ?? 0.0
    return max(seconds, extra)
}

#: The CLI's own presence in the graph.
pub class Live {
    pub let ctx: Context
    pub let node: Node
    pub let ex: SingleThreadedExecutor
    pub var closed: bool

    #: Join the domain as `name` (default `_jros_<pid>`).
    pub fn init(self, name: str = "") {
        let node_name = if name.is_empty() { f"_jros_{pid()}" } else { name }
        self.ctx = Context(args: [], domain_id: domain_id(), host: true)
        self.node = Node(
            node_name,
            context: self.ctx,
            enable_rosout: false,
            start_parameter_services: false,
            start_parameter_event_publisher: false,
            start_type_description_service: false
        )
        self.ex = SingleThreadedExecutor(self.ctx)
        self.ex.add_node(self.node)
        self.closed = false
    }

    #: The graph as the registry lists it now.
    pub fn view(self) -> GraphView {
        self.ctx.domain.snapshot()
        return GraphView(self.ctx.domain.host.reg)
    }

    #: Spin until `done()` or `timeout` seconds (negative: forever); returns `done()`.
    pub fn spin_until(self, done: any, timeout: float) -> bool {
        let deadline = if timeout < 0.0 { -1 } else { monotonic_ns() + int(timeout * 1e9) }
        while not done() {
            if deadline >= 0 and monotonic_ns() >= deadline { return false }
            self.ex.spin_once(0.01)
        }
        return true
    }

    #: `service_wait(seconds)`, for verbs that only hold the module.
    pub fn wait(self, seconds: float) -> float { return service_wait(seconds) }

    #: Spin for `seconds`.
    pub fn spin_for(self, seconds: float) -> void { self.spin_until(|| false, seconds) }

    #: Remove the node and leave the domain, so the registry forgets this process at once.
    pub fn close(self) -> void {
        if self.closed { return }
        self.closed = true
        self.ex.remove_node(self.node)
        self.node.destroy_node()
        if self.ctx.ok() { self.ctx.shutdown() }
    }
}

#: Print and flush, so a reader on a pipe sees each record as it happens.
pub fn emit(text: str) -> void {
    stdout.write(text + "\n")
    stdout.flush()
}

#: Add ros2's `--qos-*` options.
pub fn qos_options(p: Parser) -> Parser {
    p.value(
        "--qos-profile",
        "qos_profile",
        help: "Quality of service preset profile to use (system_default, sensor_data, services_default, parameters, parameter_events, action_status_default, rosbag2_storage_default)"
    )
    p.value("--qos-depth", "qos_depth", help: "Queue size setting to use")
    p.value(
        "--qos-history",
        "qos_history",
        help: "History of samples setting to use (system_default, keep_last, keep_all)"
    )
    p.value(
        "--qos-reliability",
        "qos_reliability",
        help: "Quality of service reliability setting to use (system_default, reliable, best_effort, best_available)"
    )
    p.value(
        "--qos-durability",
        "qos_durability",
        help: "Quality of service durability setting to use (system_default, transient_local, volatile, best_available)"
    )
    p.value(
        "--qos-liveliness",
        "qos_liveliness",
        help: "Quality of service liveliness setting to use (system_default, automatic, manual_by_topic, best_available)"
    )
    p.value(
        "--qos-liveliness-lease-duration-seconds",
        "qos_lease",
        help: "Quality of service liveliness lease duration in seconds"
    )
    return p
}

fn _preset(name: str) -> QoS {
    if name == "sensor_data" { return QoS.sensor_data() }
    if name == "parameters" { return QoS.parameters() }
    if name == "parameter_events" { return QoS.parameter_events() }
    if name == "action_status_default" { return QoS.action_status() }
    if name == "services_default" { return QoS.services() }
    if name == "rosbag2_storage_default" { return QoS(0, History.KEEP_ALL) }
    if name == "system_default" or name == "default" { return QoS(10) }
    throw ValueError(f"unknown QoS profile '{name}'")
}

fn _reliability(name: str) -> Reliability {
    if name == "reliable" { return Reliability.RELIABLE }
    if name == "best_effort" { return Reliability.BEST_EFFORT }
    if name == "best_available" { return Reliability.BEST_AVAILABLE }
    if name == "system_default" { return Reliability.SYSTEM_DEFAULT }
    throw ValueError(f"unknown reliability '{name}'")
}

fn _durability(name: str) -> Durability {
    if name == "transient_local" { return Durability.TRANSIENT_LOCAL }
    if name == "volatile" { return Durability.VOLATILE }
    if name == "best_available" { return Durability.BEST_AVAILABLE }
    if name == "system_default" { return Durability.SYSTEM_DEFAULT }
    throw ValueError(f"unknown durability '{name}'")
}

fn _liveliness(name: str) -> Liveliness {
    if name == "automatic" { return Liveliness.AUTOMATIC }
    if name == "manual_by_topic" { return Liveliness.MANUAL_BY_TOPIC }
    if name == "best_available" { return Liveliness.BEST_AVAILABLE }
    if name == "system_default" { return Liveliness.SYSTEM_DEFAULT }
    throw ValueError(f"unknown liveliness '{name}'")
}

#: Apply the `--qos-*` values in `a` over `base`.
pub fn apply_qos(a: dict[str, any], base: QoS) -> QoS {
    var q = if a.get("qos_profile") != null { _preset(a["qos_profile"]) } else { base }
    if a.get("qos_history") == "keep_all" { q = q.replace(history: History.KEEP_ALL) }
    if a.get("qos_history") == "keep_last" and q.history != History.KEEP_LAST {
        q = q.replace(history: History.KEEP_LAST, depth: max(1, q.depth))
    }
    if a.get("qos_depth") != null { q = q.replace(depth: a["qos_depth"].to_int() ?? q.depth) }
    if a.get("qos_reliability") != null {
        q = q.replace(reliability: _reliability(a["qos_reliability"]))
    }
    if a.get("qos_durability") != null {
        q = q.replace(durability: _durability(a["qos_durability"]))
    }
    if a.get("qos_liveliness") != null {
        q = q.replace(liveliness: _liveliness(a["qos_liveliness"]))
    }
    if a.get("qos_lease") != null { q = q.replace(lease: a["qos_lease"].to_float() ?? 0.0) }
    return q
}

#: A reader profile that matches every publisher in `pubs` (registry records) without slowing any
#: down: KEEP_LAST `depth`, BEST_EFFORT (which a reliable publisher also serves), and TRANSIENT_LOCAL
#: only when every publisher offers it. `--qos-*` options in `a` override.
pub fn reader_qos(a: dict[str, any], pubs: list[dict[str, any]], depth: int = 10) -> QoS {
    let latched = pubs.len() > 0 and pubs.all(|e| is_transient_local(e["qos"]))
    let durability = if latched { Durability.TRANSIENT_LOCAL } else { Durability.VOLATILE }
    var q = apply_qos(a, QoS(depth, reliability: Reliability.BEST_EFFORT, durability: durability))
    if q.history == History.KEEP_ALL { q = q.replace(history: History.KEEP_LAST, depth: depth) }
    return q
}

#: Whether any publisher in `pubs` is reliable.
pub fn any_reliable(pubs: list[dict[str, any]]) -> bool {
    return pubs.any(|e| is_reliable(e["qos"]))
}
