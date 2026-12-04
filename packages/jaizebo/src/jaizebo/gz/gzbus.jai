#: gz-transport's Node API over an in-process bus: topics with typed protobuf messages, services, namespaces and
#: partitions. A wire link (`gzwire.jai`) can attach to a bus to reach real gz-transport processes.
from std.os import env as os_env
from .gzmsgs import GzMsg, full_name, decode, encode

#: A topic name made valid and absolute the way gz-transport's `TopicUtils::FullyQualifiedName` does, without the
#: partition: `ns` + `topic`, one leading slash, no trailing slash, no doubled slashes. Empty when invalid.
pub fn resolve_topic(ns: str, topic: str) -> str {
    let t = topic.strip()
    if t == "" or t.contains(" ") or t.contains("@") or t.contains("~") or t.contains(":=") {
        return ""
    }
    var out = if t.starts_with("/") { t } else { "/" + ns.strip("/") + "/" + t }
    while out.contains("//") { out = out.replace("//", "/") }
    if out.len() > 1 and out.ends_with("/") { out = out.slice(0, out.len() - 1) }
    return out
}

#: The partition gz-transport uses: `GZ_PARTITION`, else `hostname:username`.
pub fn default_partition() -> str {
    let p = os_env("GZ_PARTITION") ?? ""
    if p != "" { return p }
    return (os_env("HOSTNAME") ?? "localhost") + ":" + (os_env("USER") ?? "user")
}

#: A subscription: the callback gets a `GzMsg`; `raw` subscriptions get (bytes, type name).
pub class Subscription {
    pub var topic: str
    pub var type_name: str
    pub var callback: fn(GzMsg) -> void
    pub var raw: (fn(bytes, str) -> void)?
    pub var node: int

    pub fn init(self, topic: str, type_name: str, callback: fn(GzMsg) -> void, node: int) {
        self.topic = topic
        self.type_name = type_name
        self.callback = callback
        self.raw = null
        self.node = node
    }
}

#: An advertised service: `handler(request) -> response or null` (null means the call failed).
pub class ServiceDef {
    pub var name: str
    pub var req_type: str
    pub var rep_type: str
    pub var handler: fn(GzMsg) -> GzMsg?
    pub var node: int

    pub fn init(
        self,
        name: str,
        req_type: str,
        rep_type: str,
        handler: fn(GzMsg) -> GzMsg?,
        node: int
    ) {
        self.name = name
        self.req_type = req_type
        self.rep_type = rep_type
        self.handler = handler
        self.node = node
    }
}

#: Publishers of a topic in this process: message type and count.
pub class TopicDef {
    pub var name: str
    pub var type_name: str
    pub var publishers: int

    pub fn init(self, name: str, type_name: str) {
        self.name = name
        self.type_name = type_name
        self.publishers = 0
    }
}

#: The process-wide registry of topics, subscriptions and services. `link` is an optional wire transport with
#: `on_advertise`, `on_subscribe`, `on_publish(topic, type, bytes)`, `request(name, req, rep_type, timeout)`.
pub class GzBus {
    pub var partition: str
    pub var topics: dict[str, TopicDef]
    pub var subs: dict[str, list[Subscription]]
    pub var services: dict[str, ServiceDef]
    pub var link: any
    pub var published: int
    var _next_node: int

    pub fn init(self, partition: str? = null) {
        self.partition = partition ?? default_partition()
        self.topics = {}
        self.subs = {}
        self.services = {}
        self.link = null
        self.published = 0
        self._next_node = 1
    }

    pub fn new_node_id(self) -> int {
        let n = self._next_node
        self._next_node += 1
        return n
    }

    #: Deliver an encoded message that arrived from outside the process to local subscribers.
    pub fn deliver_raw(self, topic: str, type_name: str, data: bytes) -> void {
        let subs = self.subs.get(topic)
        if subs is null { return }
        var msg: GzMsg? = null
        for s in subs ?? [] {
            if s.raw is not null {
                let f = s.raw ?? (throw RuntimeError("unreachable"))
                f(data, type_name)
                continue
            }
            if s.type_name != "" and s.type_name != type_name { continue }
            if msg is null { msg = decode(type_name, data) }
            s.callback(msg ?? GzMsg(type_name))
        }
    }

    #: Deliver `msg` on `topic` to local subscribers and to the wire link.
    pub fn deliver(self, topic: str, msg: GzMsg) -> void {
        self.published += 1
        let subs = self.subs.get(topic)
        if subs is not null {
            var raw: bytes? = null
            for s in subs ?? [] {
                if s.raw is not null {
                    if raw is null { raw = encode(msg) }
                    let f = s.raw ?? (throw RuntimeError("unreachable"))
                    f(raw ?? bytes([]), msg.type_name)
                    continue
                }
                if s.type_name == "" or s.type_name == msg.type_name { s.callback(msg) }
            }
        }
        if self.link is not null { self.link.on_publish(topic, msg) }
    }

    #: Topic names with publishers here or (through the link) elsewhere, sorted.
    pub fn topic_list(self) -> list[str] {
        let out: list[str] = self.topics.keys()
        if self.link is not null {
            for t in self.link.remote_topics() {
                if not out.contains(t) { out.push(t) }
            }
        }
        return out.sorted()
    }

    #: Service names, sorted.
    pub fn service_list(self) -> list[str] {
        let out: list[str] = self.services.keys()
        if self.link is not null {
            for t in self.link.remote_services() {
                if not out.contains(t) { out.push(t) }
            }
        }
        return out.sorted()
    }
}

#: A publisher handle (gz `Node::Publisher`).
pub class Publisher {
    pub var topic: str
    pub var type_name: str
    pub var bus: GzBus

    pub fn init(self, bus: GzBus, topic: str, type_name: str) {
        self.bus = bus
        self.topic = topic
        self.type_name = type_name
    }

    #: Publish `msg`; false if its type is not the advertised one.
    pub fn publish(self, msg: GzMsg) -> bool {
        if msg.type_name != self.type_name { return false }
        self.bus.deliver(self.topic, msg)
        return true
    }

    #: True when anyone (here or remote) subscribes to the topic.
    pub fn has_connections(self) -> bool {
        let s = self.bus.subs.get(self.topic)
        if s is not null and (s ?? []).len() > 0 { return true }
        if self.bus.link is not null { return self.bus.link.has_remote_subscribers(self.topic) }
        return false
    }
}

let _default_bus: list[GzBus] = []

#: The process-wide default bus.
pub fn default_bus() -> GzBus {
    if _default_bus.len() == 0 { _default_bus.push(GzBus()) }
    return _default_bus[0]
}

#: gz-transport's `Node`: advertise, subscribe, services, with an optional namespace.
pub class GzNode {
    pub var bus: GzBus
    pub var namespace: str
    pub var id: int

    pub fn init(self, bus: GzBus? = null, namespace: str = "") {
        self.bus = bus ?? default_bus()
        self.namespace = namespace
        self.id = self.bus.new_node_id()
    }

    #: Advertise `topic` with message type `type_name`; null when the name is invalid or the type unknown.
    pub fn advertise(self, topic: str, type_name: str) -> Publisher? {
        let t = resolve_topic(self.namespace, topic)
        let ty = full_name(type_name)
        if t == "" or ty == "" { return null }
        var td = self.bus.topics.get(t)
        if td is null {
            let made = TopicDef(t, ty)
            self.bus.topics[t] = made
            td = made
        }
        let d = td ?? TopicDef(t, ty)
        d.publishers += 1
        if self.bus.link is not null { self.bus.link.on_advertise(t, ty) }
        return Publisher(self.bus, t, ty)
    }

    #: Subscribe `callback` to `topic` (only messages of `type_name` when given); false when the name is invalid.
    pub fn subscribe(self, topic: str, callback: fn(GzMsg) -> void, type_name: str = "") -> bool {
        let t = resolve_topic(self.namespace, topic)
        if t == "" { return false }
        let ty = if type_name == "" { "" } else { full_name(type_name) }
        var l = self.bus.subs.get(t)
        if l is null {
            let made: list[Subscription] = []
            self.bus.subs[t] = made
            l = made
        }
        (l ?? []).push(Subscription(t, ty, callback, self.id))
        if self.bus.link is not null { self.bus.link.on_subscribe(t) }
        return true
    }

    #: Subscribe to encoded messages of any type: `callback(data, type_name)`.
    pub fn subscribe_raw(self, topic: str, callback: fn(bytes, str) -> void) -> bool {
        let ok = self.subscribe(topic, fn(m: GzMsg) -> void {}, "")
        if not ok { return false }
        let l = self.bus.subs[resolve_topic(self.namespace, topic)]
        l[l.len() - 1].raw = callback
        return true
    }

    #: Remove this node's subscriptions to `topic`.
    pub fn unsubscribe(self, topic: str) -> void {
        let t = resolve_topic(self.namespace, topic)
        let l = self.bus.subs.get(t)
        if l is null { return }
        self.bus.subs[t] = (l ?? []).filter(|s| s.node != self.id)
    }

    #: Offer service `name`: `handler(request) -> response` (null for failure).
    pub fn advertise_service(
        self,
        name: str,
        req_type: str,
        rep_type: str,
        handler: fn(GzMsg) -> GzMsg?
    ) -> bool {
        let t = resolve_topic(self.namespace, name)
        if t == "" { return false }
        self.bus.services[t] = ServiceDef(
            t,
            full_name(req_type),
            full_name(rep_type),
            handler,
            self.id
        )
        if self.bus.link is not null {
            self.bus.link.on_advertise_service(t, full_name(req_type), full_name(rep_type))
        }
        return true
    }

    #: Call service `name`: the response, or null on failure or timeout.
    pub fn request(self, name: str, req: GzMsg, rep_type: str, timeout: float = 1.0) -> GzMsg? {
        let t = resolve_topic(self.namespace, name)
        let s = self.bus.services.get(t)
        if s is not null {
            let sd = s ?? (throw RuntimeError("unreachable"))
            if sd.req_type != req.type_name { return null }
            return sd.handler(req)
        }
        if self.bus.link is not null {
            return self.bus.link.request(t, req, full_name(rep_type), timeout)
        }
        return null
    }

    #: Advertised topics.
    pub fn topic_list(self) -> list[str] { return self.bus.topic_list() }

    #: Advertised services.
    pub fn service_list(self) -> list[str] { return self.bus.service_list() }
}
