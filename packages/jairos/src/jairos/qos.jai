#: Quality of service: every ROS 2 policy, the named profiles, BEST_AVAILABLE resolution, and the
#: offered-versus-requested compatibility check, which jaiROS turns into an error naming the fix.
from .time import Duration, to_ns

#: How many samples a queue keeps.
pub enum History { SYSTEM_DEFAULT, KEEP_LAST, KEEP_ALL, UNKNOWN }

#: Whether every sample must arrive.
pub enum Reliability { SYSTEM_DEFAULT, RELIABLE, BEST_EFFORT, UNKNOWN, BEST_AVAILABLE }

#: Whether late joiners get the samples published before they matched.
pub enum Durability { SYSTEM_DEFAULT, TRANSIENT_LOCAL, VOLATILE, UNKNOWN, BEST_AVAILABLE }

#: Who asserts that a publisher is alive. MANUAL_BY_NODE was removed from ROS 2 and is not offered.
pub enum Liveliness {
    SYSTEM_DEFAULT,
    AUTOMATIC,
    MANUAL_BY_NODE_REMOVED,
    MANUAL_BY_TOPIC,
    UNKNOWN,
    BEST_AVAILABLE,
}

#: The policy an incompatibility or event is about, numbered like rmw's `rmw_qos_policy_kind_t`.
pub enum PolicyKind {
    INVALID,
    DURABILITY,
    DEADLINE,
    LIVELINESS,
    RELIABILITY,
    HISTORY,
    LIFESPAN,
    DEPTH,
    LIVELINESS_LEASE_DURATION,
    AVOID_ROS_NAMESPACE_CONVENTIONS,
}

#: The upper-case policy name rclpy's `qos_policy_name_from_kind` returns.
pub fn policy_name(kind: PolicyKind) -> str {
    return match kind {
        PolicyKind.DURABILITY => "DURABILITY_QOS_POLICY",
        PolicyKind.DEADLINE => "DEADLINE_QOS_POLICY",
        PolicyKind.LIVELINESS => "LIVELINESS_QOS_POLICY",
        PolicyKind.RELIABILITY => "RELIABILITY_QOS_POLICY",
        PolicyKind.HISTORY => "HISTORY_QOS_POLICY",
        PolicyKind.LIFESPAN => "LIFESPAN_QOS_POLICY",
        PolicyKind.DEPTH => "DEPTH_QOS_POLICY",
        PolicyKind.LIVELINESS_LEASE_DURATION => "LIVELINESS_LEASE_DURATION_QOS_POLICY",
        PolicyKind.AVOID_ROS_NAMESPACE_CONVENTIONS => "AVOID_ROS_NAMESPACE_CONVENTIONS_QOS_POLICY",
        _ => "INVALID_QOS_POLICY",
    }
}

#: Raised when an endpoint would match a peer whose QoS it cannot talk to. The message names both
#: endpoints, both profiles and the change that fixes it.
pub class QoSIncompatibleError extends ValueError {
    #: The first incompatible policy.
    pub var policy: PolicyKind

    pub fn init(self, message: str, policy: PolicyKind = PolicyKind.INVALID) {
        super(message)
        self.policy = policy
    }
}

fn _ns(value: any) -> int {
    if value == null { return 0 }
    return to_ns(value)
}

fn _dur(ns: int) -> str {
    if ns == 0 { return "infinite" }
    return f"{float(ns) / 1e9}s"
}

#: A QoS profile. Durations are stored in nanoseconds, where 0 means infinite (the ROS default).
#:
#: ```
#: ros.QoS.reliable(depth: 10)
#: ros.QoS.sensor_data()
#: ros.QoS(depth: 1).replace(durability: Durability.TRANSIENT_LOCAL)
#: ```
pub class QoS {
    pub var history: History
    pub var depth: int
    pub var reliability: Reliability
    pub var durability: Durability
    #: Longest allowed gap between samples; 0 is infinite.
    pub var deadline_ns: int
    #: How long a sample stays deliverable after publish; 0 is infinite.
    pub var lifespan_ns: int
    pub var liveliness: Liveliness
    #: How long a publisher counts as alive after its last assertion; 0 is infinite.
    pub var lease_ns: int
    pub var avoid_ros_namespace_conventions: bool
    #: How long a KEEP_ALL publisher waits for room before raising; 0 waits forever.
    pub var keep_all_timeout_ns: int

    #: Keyword arguments for every policy. Durations take a `Duration` or seconds.
    pub fn init(
        self,
        depth: int = 10,
        history: History = History.KEEP_LAST,
        reliability: Reliability = Reliability.RELIABLE,
        durability: Durability = Durability.VOLATILE,
        deadline: any = null,
        lifespan: any = null,
        liveliness: Liveliness = Liveliness.SYSTEM_DEFAULT,
        lease: any = null,
        avoid_ros_namespace_conventions: bool = false,
        keep_all_timeout: any = null
    ) {
        if depth < 0 { throw ValueError(f"QoS depth must be non-negative, got {depth}") }
        if history == History.KEEP_LAST and depth == 0 {
            throw ValueError("QoS KEEP_LAST needs a depth of at least 1")
        }
        self.history = history
        self.depth = depth
        self.reliability = reliability
        self.durability = durability
        self.deadline_ns = _ns(deadline)
        self.lifespan_ns = _ns(lifespan)
        self.liveliness = liveliness
        self.lease_ns = _ns(lease)
        self.avoid_ros_namespace_conventions = avoid_ros_namespace_conventions
        self.keep_all_timeout_ns = if keep_all_timeout == null {
            1_000_000_000
        } else {
            _ns(keep_all_timeout)
        }
    }

    #: A copy with the given policies changed.
    pub fn replace(
        self,
        depth: int? = null,
        history: History? = null,
        reliability: Reliability? = null,
        durability: Durability? = null,
        deadline: any = null,
        lifespan: any = null,
        liveliness: Liveliness? = null,
        lease: any = null,
        avoid_ros_namespace_conventions: bool? = null,
        keep_all_timeout: any = null
    ) -> QoS {
        let q = self.copy()
        if depth != null { q.depth = depth }
        if history != null { q.history = history }
        if reliability != null { q.reliability = reliability }
        if durability != null { q.durability = durability }
        if deadline != null { q.deadline_ns = _ns(deadline) }
        if lifespan != null { q.lifespan_ns = _ns(lifespan) }
        if liveliness != null { q.liveliness = liveliness }
        if lease != null { q.lease_ns = _ns(lease) }
        if avoid_ros_namespace_conventions != null {
            q.avoid_ros_namespace_conventions = avoid_ros_namespace_conventions
        }
        if keep_all_timeout != null { q.keep_all_timeout_ns = _ns(keep_all_timeout) }
        return q
    }

    #: An independent copy.
    pub fn copy(self) -> QoS {
        let q = QoS(self.depth, self.history, self.reliability, self.durability)
        q.deadline_ns = self.deadline_ns
        q.lifespan_ns = self.lifespan_ns
        q.liveliness = self.liveliness
        q.lease_ns = self.lease_ns
        q.avoid_ros_namespace_conventions = self.avoid_ros_namespace_conventions
        q.keep_all_timeout_ns = self.keep_all_timeout_ns
        return q
    }

    #: The deadline as a Duration (zero is infinite).
    pub fn deadline(self) -> Duration { return Duration.from_ns(self.deadline_ns) }

    #: The lifespan as a Duration (zero is infinite).
    pub fn lifespan(self) -> Duration { return Duration.from_ns(self.lifespan_ns) }

    #: The liveliness lease as a Duration (zero is infinite).
    pub fn liveliness_lease_duration(self) -> Duration { return Duration.from_ns(self.lease_ns) }

    #: rmw_qos_profile_default: reliable, volatile, keep last `depth`.
    pub static fn reliable(depth: int = 10) -> QoS { return QoS(depth) }

    #: Best effort, volatile, keep last `depth`.
    pub static fn best_effort(depth: int = 5) -> QoS {
        return QoS(depth, reliability: Reliability.BEST_EFFORT)
    }

    #: Reliable, transient local, keep last `depth`: late joiners get the last `depth` samples.
    pub static fn latched(depth: int = 1) -> QoS {
        return QoS(depth, durability: Durability.TRANSIENT_LOCAL)
    }

    #: Keep every sample, reliable.
    pub static fn keep_all() -> QoS { return QoS(0, History.KEEP_ALL) }

    #: Keep the last `depth` samples, reliable.
    pub static fn keep_last(depth: int) -> QoS { return QoS(depth) }

    #: rmw_qos_profile_sensor_data: best effort, volatile, depth 5.
    pub static fn sensor_data() -> QoS { return QoS(5, reliability: Reliability.BEST_EFFORT) }

    #: rmw_qos_profile_parameters: reliable, volatile, depth 1000.
    pub static fn parameters() -> QoS { return QoS(1000) }

    #: rmw_qos_profile_parameter_events: reliable, volatile, depth 1000.
    pub static fn parameter_events() -> QoS { return QoS(1000) }

    #: rmw_qos_profile_services_default: reliable, volatile, depth 10.
    pub static fn services() -> QoS { return QoS(10) }

    #: rcl_action_qos_profile_status_default: reliable, transient local, depth 1.
    pub static fn action_status() -> QoS { return QoS(1, durability: Durability.TRANSIENT_LOCAL) }

    #: rclcpp ClockQoS: best effort, volatile, depth 1.
    pub static fn clock() -> QoS { return QoS(1, reliability: Reliability.BEST_EFFORT) }

    #: The /rosout profile: reliable, transient local, depth 1000, lifespan 10 s.
    pub static fn rosout() -> QoS {
        return QoS(1000, durability: Durability.TRANSIENT_LOCAL, lifespan: 10)
    }

    #: rmw_qos_profile_system_default: every policy SYSTEM_DEFAULT (resolved as documented in `resolve`).
    pub static fn system_default() -> QoS {
        let q = QoS(
            0,
            History.SYSTEM_DEFAULT,
            Reliability.SYSTEM_DEFAULT,
            Durability.SYSTEM_DEFAULT
        )
        return q
    }

    #: rmw_qos_profile_best_available: match whatever the discovered peers offer or request.
    pub static fn best_available(depth: int = 10) -> QoS {
        return QoS(
            depth,
            reliability: Reliability.BEST_AVAILABLE,
            durability: Durability.BEST_AVAILABLE,
            liveliness: Liveliness.BEST_AVAILABLE
        )
    }

    #: SYSTEM_DEFAULT policies made concrete: keep last 1 (depth 1 when 0), reliable, volatile,
    #: automatic liveliness. Those are the defaults of jaiROS's own transport.
    pub fn resolve(self) -> QoS {
        let q = self.copy()
        if q.history == History.SYSTEM_DEFAULT or q.history == History.UNKNOWN {
            q.history = History.KEEP_LAST
        }
        if q.history == History.KEEP_LAST and q.depth == 0 { q.depth = 1 }
        if q.reliability == Reliability.SYSTEM_DEFAULT or q.reliability == Reliability.UNKNOWN {
            q.reliability = Reliability.RELIABLE
        }
        if q.durability == Durability.SYSTEM_DEFAULT or q.durability == Durability.UNKNOWN {
            q.durability = Durability.VOLATILE
        }
        if q.liveliness == Liveliness.SYSTEM_DEFAULT or q.liveliness == Liveliness.UNKNOWN {
            q.liveliness = Liveliness.AUTOMATIC
        }
        return q
    }

    #: Does any policy still say BEST_AVAILABLE?
    pub fn has_best_available(self) -> bool {
        return self.reliability == Reliability.BEST_AVAILABLE or
            self.durability == Durability.BEST_AVAILABLE or
            self.liveliness == Liveliness.BEST_AVAILABLE
    }

    #: Plain data for the graph registry.
    pub fn to_dict(self) -> dict[str, any] {
        return {
            "history": self.history.ordinal(),
            "depth": self.depth,
            "reliability": self.reliability.ordinal(),
            "durability": self.durability.ordinal(),
            "deadline": self.deadline_ns,
            "lifespan": self.lifespan_ns,
            "liveliness": self.liveliness.ordinal(),
            "lease": self.lease_ns,
            "avoid": self.avoid_ros_namespace_conventions,
            "keep_all_timeout": self.keep_all_timeout_ns,
        }
    }

    #: Read `to_dict` output.
    pub static fn from_dict(d: dict[str, any]) -> QoS {
        let q = QoS(1)
        q.history = _HISTORIES[d["history"]]
        q.depth = d["depth"]
        q.reliability = _RELIABILITIES[d["reliability"]]
        q.durability = _DURABILITIES[d["durability"]]
        q.deadline_ns = d["deadline"]
        q.lifespan_ns = d["lifespan"]
        q.liveliness = _LIVELINESSES[d["liveliness"]]
        q.lease_ns = d["lease"]
        q.avoid_ros_namespace_conventions = d["avoid"]
        q.keep_all_timeout_ns = d["keep_all_timeout"]
        return q
    }

    fn __eq__(self, other: any) -> bool {
        if not other is QoS { return false }
        return self.to_dict() == other.to_dict()
    }

    #: One line naming every policy, used in error messages.
    pub fn describe(self) -> str {
        let hist = if self.history == History.KEEP_ALL {
            "KEEP_ALL"
        } else {
            f"KEEP_LAST({self.depth})"
        }
        return f"{hist}, {_name(self.reliability)}, {_name(self.durability)}, deadline {_dur(self.deadline_ns)}, lifespan {_dur(self.lifespan_ns)}, liveliness {_name(self.liveliness)} lease {_dur(self.lease_ns)}"
    }

    fn __repr__(self) -> str { return f"QoS({self.describe()})" }
}

let _HISTORIES: list[History] = [
    History.SYSTEM_DEFAULT,
    History.KEEP_LAST,
    History.KEEP_ALL,
    History.UNKNOWN,
]
let _RELIABILITIES: list[Reliability] = [
    Reliability.SYSTEM_DEFAULT,
    Reliability.RELIABLE,
    Reliability.BEST_EFFORT,
    Reliability.UNKNOWN,
    Reliability.BEST_AVAILABLE,
]
let _DURABILITIES: list[Durability] = [
    Durability.SYSTEM_DEFAULT,
    Durability.TRANSIENT_LOCAL,
    Durability.VOLATILE,
    Durability.UNKNOWN,
    Durability.BEST_AVAILABLE,
]
let _LIVELINESSES: list[Liveliness] = [
    Liveliness.SYSTEM_DEFAULT,
    Liveliness.AUTOMATIC,
    Liveliness.MANUAL_BY_NODE_REMOVED,
    Liveliness.MANUAL_BY_TOPIC,
    Liveliness.UNKNOWN,
    Liveliness.BEST_AVAILABLE,
]

fn _name(value: any) -> str {
    let text = str(value)
    let dot = text.find(".")
    if dot < 0 { return text }
    return text.slice(dot + 1, text.len())
}

fn _inf(ns: int) -> int {
    if ns == 0 { return 9_223_372_036_854_775_807 }
    return ns
}

#: One reason an offered and a requested profile cannot match.
pub class Incompatibility {
    pub let policy: PolicyKind
    pub let reason: str
    pub let fix: str

    pub fn init(self, policy: PolicyKind, reason: str, fix: str) {
        self.policy = policy
        self.reason = reason
        self.fix = fix
    }
}

#: Every reason `offered` (a publisher's resolved QoS) cannot serve `requested` (a subscription's),
#: by ROS 2's rules: reliability, durability, deadline, liveliness kind and lease duration. History,
#: depth and lifespan are local and never conflict. A BEST_AVAILABLE policy on either side is
#: resolved per match and never conflicts. An empty list means compatible.
pub fn check_compatible(offered: QoS, requested: QoS) -> list[Incompatibility] {
    var out: list[Incompatibility] = []
    if offered.reliability == Reliability.BEST_EFFORT and
        requested.reliability == Reliability.RELIABLE {
        out.push(
            Incompatibility(
                PolicyKind.RELIABILITY,
                "the publisher offers BEST_EFFORT but the subscription requests RELIABLE",
                "make the subscription best effort (QoS.sensor_data() or .replace(reliability: Reliability.BEST_EFFORT)) or the publisher reliable"
            )
        )
    }
    if offered.durability == Durability.VOLATILE and
        requested.durability == Durability.TRANSIENT_LOCAL {
        out.push(
            Incompatibility(
                PolicyKind.DURABILITY,
                "the publisher offers VOLATILE but the subscription requests TRANSIENT_LOCAL",
                "make the publisher transient local (.replace(durability: Durability.TRANSIENT_LOCAL)) or the subscription volatile"
            )
        )
    }
    if _inf(offered.deadline_ns) > _inf(requested.deadline_ns) {
        out.push(
            Incompatibility(
                PolicyKind.DEADLINE,
                f"the publisher offers a deadline of {_dur(offered.deadline_ns)}, longer than the {_dur(requested.deadline_ns)} the subscription requests",
                "give the publisher a deadline no longer than the subscription's, or lengthen the subscription's"
            )
        )
    }
    if offered.liveliness == Liveliness.AUTOMATIC and
        requested.liveliness == Liveliness.MANUAL_BY_TOPIC {
        out.push(
            Incompatibility(
                PolicyKind.LIVELINESS,
                "the publisher offers AUTOMATIC liveliness but the subscription requests MANUAL_BY_TOPIC",
                "make the publisher MANUAL_BY_TOPIC or the subscription AUTOMATIC"
            )
        )
    }
    if _inf(offered.lease_ns) > _inf(requested.lease_ns) {
        out.push(
            Incompatibility(
                PolicyKind.LIVELINESS_LEASE_DURATION,
                f"the publisher offers a liveliness lease of {_dur(offered.lease_ns)}, longer than the {_dur(requested.lease_ns)} the subscription requests",
                "shorten the publisher's lease or lengthen the subscription's"
            )
        )
    }
    return out
}

#: Resolve a subscription's BEST_AVAILABLE policies against the offers of `publishers` (resolved
#: QoS values), the way rmw_dds_common does: best effort if any publisher is, volatile if any is,
#: automatic liveliness if any is, and the largest deadline and lease when every publisher sets one.
pub fn best_available_for_subscription(requested: QoS, publishers: list[QoS]) -> QoS {
    let q = requested.copy()
    if q.reliability == Reliability.BEST_AVAILABLE {
        q.reliability = Reliability.RELIABLE
        for p in publishers {
            if p.reliability == Reliability.BEST_EFFORT { q.reliability = Reliability.BEST_EFFORT }
        }
    }
    if q.durability == Durability.BEST_AVAILABLE {
        q.durability = Durability.TRANSIENT_LOCAL
        for p in publishers {
            if p.durability == Durability.VOLATILE { q.durability = Durability.VOLATILE }
        }
    }
    if q.liveliness == Liveliness.BEST_AVAILABLE {
        q.liveliness = Liveliness.MANUAL_BY_TOPIC
        for p in publishers {
            if p.liveliness == Liveliness.AUTOMATIC { q.liveliness = Liveliness.AUTOMATIC }
        }
        var deadline = 0
        var lease = 0
        var every_deadline = publishers.len() > 0
        var every_lease = publishers.len() > 0
        for p in publishers {
            if p.deadline_ns == 0 {
                every_deadline = false
            } else {
                deadline = max(deadline, p.deadline_ns)
            }
            if p.lease_ns == 0 { every_lease = false } else { lease = max(lease, p.lease_ns) }
        }
        if q.deadline_ns == 0 and every_deadline { q.deadline_ns = deadline }
        if q.lease_ns == 0 and every_lease { q.lease_ns = lease }
    }
    return q
}

#: Resolve a publisher's BEST_AVAILABLE policies against `subscriptions`: reliable and transient
#: local (both serve every request), manual liveliness when any subscription asks for it, and the
#: shortest requested deadline and lease.
pub fn best_available_for_publisher(offered: QoS, subscriptions: list[QoS]) -> QoS {
    let q = offered.copy()
    if q.reliability == Reliability.BEST_AVAILABLE { q.reliability = Reliability.RELIABLE }
    if q.durability == Durability.BEST_AVAILABLE { q.durability = Durability.TRANSIENT_LOCAL }
    if q.liveliness == Liveliness.BEST_AVAILABLE {
        q.liveliness = Liveliness.AUTOMATIC
        for s in subscriptions {
            if s.liveliness == Liveliness.MANUAL_BY_TOPIC {
                q.liveliness = Liveliness.MANUAL_BY_TOPIC
            }
            if s.deadline_ns > 0 and (q.deadline_ns == 0 or s.deadline_ns < q.deadline_ns) {
                q.deadline_ns = s.deadline_ns
            }
            if s.lease_ns > 0 and (q.lease_ns == 0 or s.lease_ns < q.lease_ns) {
                q.lease_ns = s.lease_ns
            }
        }
    }
    return q
}

#: The error text for an incompatible pair: both endpoints, both profiles, every reason and its fix.
pub fn incompatible_message(
    topic: str,
    publisher: str,
    offered: QoS,
    subscription: str,
    requested: QoS,
    reasons: list[Incompatibility]
) -> str {
    var lines: list[str] = [
        f"QoS mismatch on {topic}: publisher {publisher} and subscription {subscription} cannot match.",
    ]
    lines.push(f"  publisher offers:      {offered.describe()}")
    lines.push(f"  subscription requests: {requested.describe()}")
    for r in reasons { lines.push(f"  {policy_name(r.policy)}: {r.reason}. Fix: {r.fix}.") }
    return "\n".join(lines)
}

#: rclpy's `QoSPresetProfiles`: the named rmw profiles.
pub enum QoSPresetProfiles {
    UNKNOWN,
    DEFAULT,
    SYSTEM_DEFAULT,
    SENSOR_DATA,
    SERVICES_DEFAULT,
    PARAMETERS,
    PARAMETER_EVENTS,
    ACTION_STATUS_DEFAULT,
    BEST_AVAILABLE,
}

let _PRESET_KEYS: list[str] = [
    "unknown",
    "default",
    "system_default",
    "sensor_data",
    "services_default",
    "parameters",
    "parameter_events",
    "action_status_default",
    "best_available",
]

let _PRESETS: list[QoSPresetProfiles] = [
    QoSPresetProfiles.UNKNOWN,
    QoSPresetProfiles.DEFAULT,
    QoSPresetProfiles.SYSTEM_DEFAULT,
    QoSPresetProfiles.SENSOR_DATA,
    QoSPresetProfiles.SERVICES_DEFAULT,
    QoSPresetProfiles.PARAMETERS,
    QoSPresetProfiles.PARAMETER_EVENTS,
    QoSPresetProfiles.ACTION_STATUS_DEFAULT,
    QoSPresetProfiles.BEST_AVAILABLE,
]

#: The profile of a preset (`QoSPresetProfiles.SENSOR_DATA.value` in rclpy).
pub fn preset_profile(p: QoSPresetProfiles) -> QoS {
    if p == QoSPresetProfiles.UNKNOWN {
        return QoS(
            0,
            History.UNKNOWN,
            Reliability.UNKNOWN,
            Durability.UNKNOWN,
            liveliness: Liveliness.UNKNOWN
        )
    }
    if p == QoSPresetProfiles.DEFAULT { return QoS(10) }
    if p == QoSPresetProfiles.SYSTEM_DEFAULT { return QoS.system_default() }
    if p == QoSPresetProfiles.SENSOR_DATA { return QoS.sensor_data() }
    if p == QoSPresetProfiles.SERVICES_DEFAULT { return QoS.services() }
    if p == QoSPresetProfiles.PARAMETERS { return QoS.parameters() }
    if p == QoSPresetProfiles.PARAMETER_EVENTS { return QoS.parameter_events() }
    if p == QoSPresetProfiles.ACTION_STATUS_DEFAULT { return QoS.action_status() }
    return QoS.best_available()
}

#: The short keys rclpy accepts (`QoSPresetProfiles.short_keys()`).
pub fn preset_short_keys() -> list[str] { return _PRESET_KEYS.copy() }

#: The profile for a short key such as `"sensor_data"` (`QoSPresetProfiles.get_from_short_key`).
pub fn qos_profile_from_short_key(key: str) -> QoS {
    let k = key.lower()
    for i in 0.._PRESET_KEYS.len() {
        if _PRESET_KEYS[i] == k { return preset_profile(_PRESETS[i]) }
    }
    throw ValueError(f"unknown QoS profile '{key}'; use one of {_PRESET_KEYS}")
}
