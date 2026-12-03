#: The ROS graph as `jros` list, info, type and find verbs see it: one read of the host registry
#: (every process's nodes and endpoints), with no Context or Node of its own.
from std.os import env, pid
from jairos.host import HostRegistry
from jairos.names import is_hidden, node_fqn

#: The domain `jros` talks to: `ROS_DOMAIN_ID`, default 0.
pub fn domain_id() -> int { return (env("ROS_DOMAIN_ID") ?? "0").to_int() ?? 0 }

#: One node as listed in the registry.
pub class NodeRec {
    pub let name: str
    pub let ns: str
    pub let pid: int
    pub let enclave: str

    pub fn init(self, name: str, ns: str, pid: int, enclave: str) {
        self.name = name
        self.ns = ns
        self.pid = pid
        self.enclave = enclave
    }

    #: `/ns/name`.
    pub fn fqn(self) -> str { return node_fqn(self.name, self.ns) }
}

#: A snapshot of the registry: nodes, endpoint records (`k` is "pub" or "sub", plus `pid`) and
#: incompatibility records.
pub class GraphView {
    pub let nodes: list[NodeRec]
    pub let endpoints: list[dict[str, any]]
    pub let incompat: list[dict[str, any]]
    pub let segments: list[(int, str)]
    pub let registry: HostRegistry

    pub fn init(self, registry: HostRegistry) {
        self.registry = registry
        self.nodes = []
        self.endpoints = []
        self.incompat = []
        self.segments = []
        for (slot, owner, rec) in registry.others() {
            let kind = rec["k"]
            if kind == "node" {
                self.nodes.push(NodeRec(rec["name"], rec["ns"], owner, rec["enclave"]))
            } elif kind == "pub" or kind == "sub" {
                rec["pid"] = owner
                self.endpoints.push(rec)
            } elif kind == "incompat" {
                rec["pid"] = owner
                self.incompat.push(rec)
            } elif kind == "seg" {
                self.segments.push((owner, rec["seg"]))
            }
        }
        self.nodes = sorted(self.nodes, |n| n.fqn())
    }

    #: Node fully qualified names, sorted; hidden ones (a `_` name) only with `include_hidden`.
    pub fn node_names(self, include_hidden: bool = false) -> list[str] {
        var out: list[str] = []
        for n in self.nodes {
            if not include_hidden and n.name.starts_with("_") { continue }
            out.push(n.fqn())
        }
        return out
    }

    #: The node records named `fqn`.
    pub fn find_nodes(self, fqn: str) -> list[NodeRec] {
        return self.nodes.filter(|n| n.fqn() == fqn)
    }

    #: Endpoint records on real topics (not the hidden service topics) of `kind` ("pub", "sub" or "").
    pub fn topic_endpoints(self, kind: str = "") -> list[dict[str, any]] {
        return self.endpoints.filter(
            |e| e["topic"].starts_with("/") and (kind == "" or e["k"] == kind)
        )
    }

    #: `(topic, [types])`, sorted; hidden topics only with `include_hidden`.
    pub fn topics(self, include_hidden: bool = false) -> list[(str, list[str])] {
        return _group(
            self.topic_endpoints().filter(|e| include_hidden or not is_hidden(e["topic"])),
            |e| e["topic"],
            |e| e["type"]
        )
    }

    #: Publisher (`kind` "pub") or subscription ("sub") records on `topic`, ordered by process and id.
    pub fn on_topic(self, topic: str, kind: str) -> list[dict[str, any]] {
        let found = self.endpoints.filter(|e| e["topic"] == topic and e["k"] == kind)
        return sorted(found, |e| f"{e["pid"]:012d}{e["id"]:012d}")
    }

    #: The types seen on `topic`.
    pub fn topic_types(self, topic: str) -> list[str] {
        var out: list[str] = []
        for e in self.endpoints {
            if e["topic"] == topic and not out.contains(e["type"]) { out.push(e["type"]) }
        }
        return sorted(out)
    }

    #: `(topic, [types])` that node `fqn` publishes (`kind` "pub") or subscribes to ("sub").
    pub fn node_topics(
        self,
        fqn: str,
        kind: str,
        include_hidden: bool = false
    ) -> list[(str, list[str])] {
        let mine = self.topic_endpoints(kind).filter(
            |e| node_fqn(e["node_name"], e["node_ns"]) == fqn
        )
        return _group(
            mine.filter(|e| include_hidden or not is_hidden(e["topic"])),
            |e| e["topic"],
            |e| e["type"]
        )
    }

    #: Service endpoint records: servers subscribe to and clients publish on `rq<service>Request`.
    pub fn service_endpoints(self, role: str) -> list[dict[str, any]] {
        let kind = if role == "server" { "sub" } else { "pub" }
        return self.endpoints.filter(|e| e["k"] == kind and service_name(e["topic"]) != null)
    }

    #: `(service, [types])` of every service with a server (or, with `clients`, a client too), sorted.
    pub fn services(
        self,
        include_hidden: bool = false,
        clients: bool = false
    ) -> list[(str, list[str])] {
        var recs = self.service_endpoints("server")
        if clients { recs = recs + self.service_endpoints("client") }
        let shown = recs.filter(|e| include_hidden or not is_hidden(service_name(e["topic"]) ?? ""))
        return _group(shown, |e| service_name(e["topic"]) ?? "", |e| service_type(e["type"]))
    }

    #: `(service, [types])` node `fqn` serves (`role` "server") or calls ("client").
    pub fn node_services(
        self,
        fqn: str,
        role: str,
        include_hidden: bool = false
    ) -> list[(str, list[str])] {
        let mine = self.service_endpoints(role).filter(
            |e| node_fqn(e["node_name"], e["node_ns"]) == fqn
        )
        let shown = mine.filter(|e| include_hidden or not is_hidden(service_name(e["topic"]) ?? ""))
        return _group(shown, |e| service_name(e["topic"]) ?? "", |e| service_type(e["type"]))
    }

    #: Server (`role` "server") or client records of `service`.
    pub fn service_peers(self, service: str, role: str) -> list[dict[str, any]] {
        return self.service_endpoints(role).filter(|e| service_name(e["topic"]) == service)
    }

    #: `(action, [types])`: services named `<action>/_action/send_goal` give the action and its type.
    pub fn actions(self, role: str = "server", fqn: str = "") -> list[(str, list[str])] {
        var recs = self.service_endpoints(role)
        if fqn != "" { recs = recs.filter(|e| node_fqn(e["node_name"], e["node_ns"]) == fqn) }
        let goals = recs.filter(
            |e| (service_name(e["topic"]) ?? "").ends_with("/_action/send_goal")
        )
        return _group(
            goals,
            |e| action_name(service_name(e["topic"]) ?? ""),
            |e| action_type(e["type"])
        )
    }

    #: Every publisher and subscription pair on `topic` with its link kind and counters
    #: (`link.TopicLink`), read from the registry and the publishers' segments.
    pub fn links(self, topic: str) -> list[any] {
        var eps: dict[int, any] = {}
        for e in self.endpoints {
            if e["topic"] != topic { continue }
            let rec: dict[str, any] = {
                "id": e["pid"] << 32 | e["id"],
                "kind": e["k"],
                "topic": e["topic"],
                "type": e["type"],
                "qos": e["qos"],
                "node_name": e["node_name"],
                "node_ns": e["node_ns"],
                "remote": true,
                "pid": e["pid"],
                "src_id": e["id"],
                "seg": e.get("seg") ?? "",
            }
            eps[rec["id"]] = rec
        }
        let g: dict[str, any] = {"endpoints": eps}
        let link = __prim__.import_module("jairos.link")
        return link.topic_links(g, topic, pid(), -1, null, |_id| null)
    }

    #: Node names (fully qualified) serving (`role` "server") or using ("client") action `name`.
    pub fn action_nodes(self, name: str, role: str) -> list[(str, list[str])] {
        let goal = name + "/_action/send_goal"
        let recs = self.service_endpoints(role).filter(|e| service_name(e["topic"]) == goal)
        return _group(recs, |e| node_fqn(e["node_name"], e["node_ns"]), |e| action_type(e["type"]))
    }
}

fn _group(recs: list[dict[str, any]], key: any, value: any) -> list[(str, list[str])] {
    var by: dict[str, list[str]] = {}
    for e in recs {
        let k = key(e)
        let v = value(e)
        let have = by.get(k) ?? []
        if not have.contains(v) { have.push(v) }
        by[k] = have
    }
    var out: list[(str, list[str])] = []
    for k in sorted(by.keys()) { out.push((k, sorted(by[k]))) }
    return out
}

#: The service behind a hidden request topic `rq<service>Request`, else null.
pub fn service_name(topic: str) -> str? {
    if topic.starts_with("rq/") and topic.ends_with("Request") {
        return topic.slice(2, topic.len() - 7)
    }
    return null
}

#: `pkg/srv/X_Event` as `pkg/srv/X`.
pub fn service_type(wire: str) -> str {
    if wire.ends_with("_Event") { return wire.slice(0, wire.len() - 6) }
    return wire
}

#: `/x/_action/send_goal` as `/x`.
pub fn action_name(service: str) -> str { return service.slice(0, service.len() - 18) }

#: `pkg/action/X_SendGoal` (or its `_Event`) as `pkg/action/X`.
pub fn action_type(wire: str) -> str {
    let t = service_type(wire)
    if t.ends_with("_SendGoal") { return t.slice(0, t.len() - 9) }
    return t
}

let _RELIABILITY: list[str] = [
    "SYSTEM_DEFAULT",
    "RELIABLE",
    "BEST_EFFORT",
    "UNKNOWN",
    "BEST_AVAILABLE",
]
let _DURABILITY: list[str] = [
    "SYSTEM_DEFAULT",
    "TRANSIENT_LOCAL",
    "VOLATILE",
    "UNKNOWN",
    "BEST_AVAILABLE",
]
let _LIVELINESS: list[str] = [
    "AUTOMATIC",
    "AUTOMATIC",
    "MANUAL_BY_NODE",
    "MANUAL_BY_TOPIC",
    "UNKNOWN",
    "BEST_AVAILABLE",
]

fn _duration(ns: any) -> str {
    let n = int(ns)
    if n <= 0 or n >= 9_223_372_036_854_775_807 { return "Infinite" }
    return f"{n} nanoseconds"
}

#: The `QoS profile:` lines `ros2 topic info -v` prints for a registry QoS record.
pub fn qos_lines(q: dict[str, any], indent: str = "  ") -> list[str] {
    let history = if int(q["history"]) == 2 { "KEEP_ALL" } else { "KEEP_LAST" }
    return [
        f"{indent}Reliability: {_RELIABILITY[int(q["reliability"])]}",
        f"{indent}History (Depth): {history} ({int(q["depth"])})",
        f"{indent}Durability: {_DURABILITY[int(q["durability"])]}",
        f"{indent}Lifespan: {_duration(q["lifespan"])}",
        f"{indent}Deadline: {_duration(q["deadline"])}",
        f"{indent}Liveliness: {_LIVELINESS[int(q["liveliness"])]}",
        f"{indent}Liveliness lease duration: {_duration(q["lease"])}",
    ]
}

#: Whether a registry QoS record is reliable.
pub fn is_reliable(q: dict[str, any]) -> bool { return int(q["reliability"]) != 2 }

#: Whether a registry QoS record is transient local.
pub fn is_transient_local(q: dict[str, any]) -> bool { return int(q["durability"]) == 1 }

#: The 16 gid bytes as `ros2` prints them, dot separated hex.
pub fn gid_text(gid: any) -> str {
    var parts: list[str] = []
    for b in gid { parts.push(f"{int(b):02x}") }
    return ".".join(parts)
}

var _registry: HostRegistry? = null

#: This process's handle on the domain's registry, opened once.
pub fn registry() -> HostRegistry {
    let have = _registry
    if have != null { return have }
    let r = HostRegistry(domain_id(), pid())
    _registry = r
    return r
}

#: Read the registry now.
pub fn snapshot() -> GraphView { return GraphView(registry()) }
