#: rclcpp's QoS overriding options: chosen policies of an endpoint become read-only parameters
#: `qos_overrides.<topic>.<publisher|subscription>[_<id>].<policy>` that parameter overrides
#: (`-p`, parameter files) can set before the endpoint is created.
from .qos import QoS, History, Reliability, Durability, Liveliness, PolicyKind
from .params import ParameterDescriptor

#: What a QoS validation callback returns.
pub class QosCallbackResult {
    pub let successful: bool
    pub let reason: str

    pub fn init(self, successful: bool = true, reason: str = "") {
        self.successful = successful
        self.reason = reason
    }
}

#: The overridden profile failed its validation callback, or an override has a bad value.
pub class InvalidQosOverridesError extends ValueError {
    pub fn init(self, message: str) { ValueError.init(self, message) }
}

#: Which policies of an endpoint can be overridden, an optional `callback(qos) ->
#: QosCallbackResult` that checks the result, and an `id` for several endpoints on one topic.
pub class QosOverridingOptions {
    pub let policies: list[PolicyKind]
    pub let callback: any
    pub let id: str

    pub fn init(self, policies: list[PolicyKind], callback: any = null, id: str = "") {
        self.policies = policies
        self.callback = callback
        self.id = id
    }

    #: History, depth and reliability (and durability), as rclcpp's `with_default_policies`.
    pub static fn with_default_policies(
        callback: any = null,
        id: str = ""
    ) -> QosOverridingOptions {
        return QosOverridingOptions(
            [
                PolicyKind.DEPTH,
                PolicyKind.DURABILITY,
                PolicyKind.HISTORY,
                PolicyKind.RELIABILITY,
            ],
            callback,
            id
        )
    }
}

fn _policy_key(kind: PolicyKind) -> str {
    return match kind {
        PolicyKind.DEPTH => "depth",
        PolicyKind.DURABILITY => "durability",
        PolicyKind.HISTORY => "history",
        PolicyKind.RELIABILITY => "reliability",
        PolicyKind.DEADLINE => "deadline",
        PolicyKind.LIFESPAN => "lifespan",
        PolicyKind.LIVELINESS => "liveliness",
        PolicyKind.LIVELINESS_LEASE_DURATION => "liveliness_lease_duration",
        PolicyKind.AVOID_ROS_NAMESPACE_CONVENTIONS => "avoid_ros_namespace_conventions",
        _ => "invalid",
    }
}

fn _history_text(h: History) -> str {
    return match h {
        History.KEEP_LAST => "keep_last",
        History.KEEP_ALL => "keep_all",
        History.SYSTEM_DEFAULT => "system_default",
        _ => "unknown",
    }
}

fn _reliability_text(r: Reliability) -> str {
    return match r {
        Reliability.RELIABLE => "reliable",
        Reliability.BEST_EFFORT => "best_effort",
        Reliability.SYSTEM_DEFAULT => "system_default",
        Reliability.BEST_AVAILABLE => "best_available",
        _ => "unknown",
    }
}

fn _durability_text(d: Durability) -> str {
    return match d {
        Durability.VOLATILE => "volatile",
        Durability.TRANSIENT_LOCAL => "transient_local",
        Durability.SYSTEM_DEFAULT => "system_default",
        Durability.BEST_AVAILABLE => "best_available",
        _ => "unknown",
    }
}

fn _liveliness_text(l: Liveliness) -> str {
    return match l {
        Liveliness.AUTOMATIC => "automatic",
        Liveliness.MANUAL_BY_TOPIC => "manual_by_topic",
        Liveliness.SYSTEM_DEFAULT => "system_default",
        Liveliness.BEST_AVAILABLE => "best_available",
        _ => "unknown",
    }
}

fn _value_of(q: QoS, kind: PolicyKind) -> any {
    return match kind {
        PolicyKind.DEPTH => q.depth,
        PolicyKind.DURABILITY => _durability_text(q.durability),
        PolicyKind.HISTORY => _history_text(q.history),
        PolicyKind.RELIABILITY => _reliability_text(q.reliability),
        PolicyKind.DEADLINE => q.deadline_ns,
        PolicyKind.LIFESPAN => q.lifespan_ns,
        PolicyKind.LIVELINESS => _liveliness_text(q.liveliness),
        PolicyKind.LIVELINESS_LEASE_DURATION => q.lease_ns,
        _ => q.avoid_ros_namespace_conventions,
    }
}

fn _bad(name: str, value: any) -> InvalidQosOverridesError {
    return InvalidQosOverridesError(f"invalid QoS override {name}: {repr(value)}")
}

fn _apply(q: QoS, kind: PolicyKind, name: str, v: any) -> void {
    if kind == PolicyKind.DEPTH {
        q.depth = v
    } elif kind == PolicyKind.HISTORY {
        q.history = if v == "keep_last" {
            History.KEEP_LAST
        } elif v == "keep_all" {
            History.KEEP_ALL
        } elif v == "system_default" {
            History.SYSTEM_DEFAULT
        } else {
            throw _bad(name, v)
        }
    } elif kind == PolicyKind.RELIABILITY {
        q.reliability = if v == "reliable" {
            Reliability.RELIABLE
        } elif v == "best_effort" {
            Reliability.BEST_EFFORT
        } elif v == "system_default" {
            Reliability.SYSTEM_DEFAULT
        } elif v == "best_available" {
            Reliability.BEST_AVAILABLE
        } else {
            throw _bad(name, v)
        }
    } elif kind == PolicyKind.DURABILITY {
        q.durability = if v == "volatile" {
            Durability.VOLATILE
        } elif v == "transient_local" {
            Durability.TRANSIENT_LOCAL
        } elif v == "system_default" {
            Durability.SYSTEM_DEFAULT
        } elif v == "best_available" {
            Durability.BEST_AVAILABLE
        } else {
            throw _bad(name, v)
        }
    } elif kind == PolicyKind.LIVELINESS {
        q.liveliness = if v == "automatic" {
            Liveliness.AUTOMATIC
        } elif v == "manual_by_topic" {
            Liveliness.MANUAL_BY_TOPIC
        } elif v == "system_default" {
            Liveliness.SYSTEM_DEFAULT
        } else {
            throw _bad(name, v)
        }
    } elif kind == PolicyKind.DEADLINE {
        q.deadline_ns = v
    } elif kind == PolicyKind.LIFESPAN {
        q.lifespan_ns = v
    } elif kind == PolicyKind.LIVELINESS_LEASE_DURATION {
        q.lease_ns = v
    } else {
        q.avoid_ros_namespace_conventions = v
    }
}

#: Declare the override parameters of one endpoint on `node` and return its QoS with the
#: overrides applied. `topic` is the fully resolved topic name, `kind` "publisher" or
#: "subscription".
pub fn declare_qos_overrides(
    node: any,
    topic: str,
    kind: str,
    qos: QoS,
    options: QosOverridingOptions
) -> QoS {
    let entity = if options.id == "" { kind } else { f"{kind}_{options.id}" }
    let q = qos.copy()
    for policy in options.policies {
        let name = f"qos_overrides.{topic}.{entity}.{_policy_key(policy)}"
        let value = if node.has_parameter(name) {
            node.get_parameter(name).value
        } else {
            node.declare_parameter(name, _value_of(qos, policy), ParameterDescriptor(read_only: true)).value
        }
        _apply(q, policy, name, value)
    }
    let check = options.callback
    if check != null {
        let r = check(q)
        if not r.successful {
            throw InvalidQosOverridesError(
                f"validation callback failed: {r.reason} (qos_overrides.{topic}.{entity})"
            )
        }
    }
    return q
}
