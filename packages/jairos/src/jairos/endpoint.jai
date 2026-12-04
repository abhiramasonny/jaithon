#: Publishers and subscriptions: matching with QoS and type checks, per-link transport (a reference
#: in the same isolate, the native encoding or a copy through the inbox across isolates), history,
#: drop counters, back-pressure, QoS events, content filters, serialized and loaned messages, and
#: type adaptation.
from std.isolate import Atomic
from std.time import monotonic_ns, sleep_until_ns
from .graph import endpoints_on, make_gid
from .qos import QoS, History, Reliability, Durability, Liveliness, PolicyKind, QoSIncompatibleError
from .qos import check_compatible, incompatible_message, best_available_for_publisher, best_available_for_subscription
from .filter import ContentFilter
from .log import get_logger
from .runtime import DATA
from .transport import Loan, ENC_LOAN, PUSH_EVICTED, PUSH_FULL, PUSH_DROPPED
from .entities import in_callback

const ENC_OBJECT: int = 0
const ENC_NATIVE: int = 1
const ENC_CUSTOM: int = 3
const KEEP_ALL_DEFAULT_CAP: int = 1000

#: A topic already carries a different message type.
pub class TypeMismatchError extends TypeError {
    pub fn init(self, message: str) { super(message) }
}

#: A KEEP_ALL publisher found no room in a subscription queue within its timeout.
pub class BackPressureError extends RuntimeError {
    pub fn init(self, message: str) { super(message) }
}

#: A message changed after it was published (debug mode).
pub class MessageMutatedError extends RuntimeError {
    pub fn init(self, message: str) { super(message) }
}

#: `loan()` on a type that has no fixed layout.
pub class LoanError extends TypeError {
    pub fn init(self, message: str) { super(message) }
}

var _loan_notices: dict[str, bool] = {}

#: `data` padded with zeros to a multiple of 4 bytes, as Fast DDS and Cyclone DDS deliver CDR
#: samples to serialized subscriptions.
fn _wire_padded(data: bytes) -> bytes {
    let pad = (4 - data.len() % 4) % 4
    if pad == 0 { return data }
    return bytes(list(data) + [0, 0, 0].slice(0, pad))
}

#: A message in its CDR wire form, for serialized publish and `raw` subscriptions.
pub class SerializedMessage {
    pub let data: bytes
    pub let encoding: str

    pub fn init(self, data: bytes, encoding: str = "cdr") {
        self.data = data
        self.encoding = encoding
    }

    fn __len__(self) -> int { return self.data.len() }

    fn __eq__(self, other: any) -> bool {
        return other is SerializedMessage and other.data == self.data
    }
}

#: REP-2007 type adaptation: a subscription or publisher works with `custom` values and converts
#: with `to_ros` and `from_ros`. Endpoints in one isolate that share the adapter pass the custom
#: value through without converting.
pub class TypeAdapter {
    pub let ros_type: any
    pub let to_ros: any
    pub let from_ros: any

    pub fn init(self, ros_type: any, to_ros: any, from_ros: any) {
        self.ros_type = ros_type
        self.to_ros = to_ros
        self.from_ros = from_ros
    }
}

#: What a subscription callback with `with_info: true` receives next to the message.
pub class MessageInfo {
    #: Publish time, system clock nanoseconds.
    pub let source_timestamp: int
    #: Arrival time, system clock nanoseconds.
    pub let received_timestamp: int
    pub let publication_sequence_number: int
    pub let reception_sequence_number: int
    pub let publisher_gid: list[int]

    pub fn init(
        self,
        source_timestamp: int,
        received_timestamp: int,
        publication_sequence_number: int,
        reception_sequence_number: int,
        publisher_gid: list[int]
    ) {
        self.source_timestamp = source_timestamp
        self.received_timestamp = received_timestamp
        self.publication_sequence_number = publication_sequence_number
        self.reception_sequence_number = reception_sequence_number
        self.publisher_gid = publisher_gid
    }
}

#: Deadline missed (offered on a publisher, requested on a subscription).
pub class DeadlineMissedStatus {
    pub let total_count: int
    pub let total_count_change: int

    pub fn init(self, total_count: int, total_count_change: int) {
        self.total_count = total_count
        self.total_count_change = total_count_change
    }
}

#: A publisher failed to assert its liveliness within its lease.
pub class LivelinessLostStatus {
    pub let total_count: int
    pub let total_count_change: int

    pub fn init(self, total_count: int, total_count_change: int) {
        self.total_count = total_count
        self.total_count_change = total_count_change
    }
}

#: The number of alive and not-alive publishers a subscription sees changed.
pub class LivelinessChangedStatus {
    pub let alive_count: int
    pub let not_alive_count: int
    pub let alive_count_change: int
    pub let not_alive_count_change: int

    pub fn init(
        self,
        alive_count: int,
        not_alive_count: int,
        alive_count_change: int,
        not_alive_count_change: int
    ) {
        self.alive_count = alive_count
        self.not_alive_count = not_alive_count
        self.alive_count_change = alive_count_change
        self.not_alive_count_change = not_alive_count_change
    }
}

#: Samples a subscription lost: its KEEP_LAST queue overflowed before the callback ran.
pub class MessageLostStatus {
    pub let total_count: int
    pub let total_count_change: int

    pub fn init(self, total_count: int, total_count_change: int) {
        self.total_count = total_count
        self.total_count_change = total_count_change
    }
}

#: A peer with incompatible QoS tried to match. A lease mismatch is reported as LIVELINESS, as
#: DDS (and so every ROS 2 RMW) reports it.
pub class IncompatibleQoSStatus {
    pub let total_count: int
    pub let total_count_change: int
    pub let last_policy_kind: PolicyKind

    pub fn init(self, total_count: int, total_count_change: int, last_policy_kind: PolicyKind) {
        self.total_count = total_count
        self.total_count_change = total_count_change
        self.last_policy_kind = if last_policy_kind == PolicyKind.LIVELINESS_LEASE_DURATION {
            PolicyKind.LIVELINESS
        } else {
            last_policy_kind
        }
    }
}

#: The set of matched peers changed.
pub class MatchedStatus {
    pub let total_count: int
    pub let total_count_change: int
    pub let current_count: int
    pub let current_count_change: int

    pub fn init(
        self,
        total_count: int,
        total_count_change: int,
        current_count: int,
        current_count_change: int
    ) {
        self.total_count = total_count
        self.total_count_change = total_count_change
        self.current_count = current_count
        self.current_count_change = current_count_change
    }
}

#: rclpy's `PublisherEventCallbacks`: each is `fn(status)` or null.
pub class PublisherEventCallbacks {
    pub let deadline: any
    pub let liveliness: any
    pub let incompatible_qos: any
    pub let matched: any
    pub let incompatible_type: any

    pub fn init(
        self,
        deadline: any = null,
        liveliness: any = null,
        incompatible_qos: any = null,
        matched: any = null,
        incompatible_type: any = null
    ) {
        self.deadline = deadline
        self.liveliness = liveliness
        self.incompatible_qos = incompatible_qos
        self.matched = matched
        self.incompatible_type = incompatible_type
    }
}

#: `incompatible_type` event: how many endpoints on the topic use another type (Iron+). Registering
#: the callback turns the type mismatch error into this event, as rcl does.
pub class IncompatibleTypeStatus {
    pub let total_count: int
    pub let total_count_change: int

    pub fn init(self, total_count: int, total_count_change: int) {
        self.total_count = total_count
        self.total_count_change = total_count_change
    }
}

#: rclpy's `SubscriptionEventCallbacks`: each is `fn(status)` or null.
pub class SubscriptionEventCallbacks {
    pub let deadline: any
    pub let liveliness: any
    pub let incompatible_qos: any
    pub let message_lost: any
    pub let matched: any
    pub let incompatible_type: any

    pub fn init(
        self,
        deadline: any = null,
        liveliness: any = null,
        incompatible_qos: any = null,
        message_lost: any = null,
        matched: any = null,
        incompatible_type: any = null
    ) {
        self.deadline = deadline
        self.liveliness = liveliness
        self.incompatible_qos = incompatible_qos
        self.message_lost = message_lost
        self.matched = matched
        self.incompatible_type = incompatible_type
    }
}

#: Counters for one publisher-to-subscription link.
pub class LinkStats {
    #: The id of the endpoint at the other end.
    pub let peer: int
    #: "same-isolate" (reference handoff), "cross-isolate" (inbox) or "shared-memory" (another
    #: process).
    pub let transport: str
    pub let sent: int
    #: Samples that never reached the peer's queue (full inbox) or were evicted from it.
    pub let dropped: int
    #: Samples a content filter rejected.
    pub let filtered: int

    pub fn init(self, peer: int, transport: str, sent: int, dropped: int, filtered: int) {
        self.peer = peer
        self.transport = transport
        self.sent = sent
        self.dropped = dropped
        self.filtered = filtered
    }

    fn __repr__(self) -> str {
        return f"LinkStats(peer={self.peer}, {self.transport}, sent={self.sent}, dropped={self.dropped}, filtered={self.filtered})"
    }
}

class _Link {
    pub let sub_id: int
    pub let local: any
    pub let inbox: any
    pub let pending: any
    pub let reliable: bool
    pub let keep_all: bool
    pub let cap: int
    pub let transient: bool
    pub let adapter_id: int
    pub var filter: any
    pub var filter_key: str
    pub var sent: int
    pub var dropped: int
    pub var filtered: int
    #: The subscriber's reader slot in this publisher's shared memory segment, or -1.
    pub var shm: int
    pub var shm_gen: int
    #: The network stream (`network.NetLink`) to a subscription on another host, or null.
    pub var net: any

    pub fn init(
        self,
        sub_id: int,
        local: any,
        inbox: any,
        pending: any,
        reliable: bool,
        keep_all: bool,
        cap: int,
        transient: bool,
        adapter_id: int
    ) {
        self.sub_id = sub_id
        self.local = local
        self.inbox = inbox
        self.pending = pending
        self.reliable = reliable
        self.keep_all = keep_all
        self.cap = cap
        self.transient = transient
        self.adapter_id = adapter_id
        self.filter = null
        self.filter_key = ""
        self.sent = 0
        self.dropped = 0
        self.filtered = 0
        self.shm = -1
        self.shm_gen = 0
        self.net = null
    }
}

fn _filter_key(rec: dict[str, any]) -> str {
    let f = rec["filter"]
    if f == null { return "" }
    return f[0] + "\u{1}" + "\u{1}".join(f[1])
}

fn _check_type(topic: str, mine: str, my_hash: str, other: dict[str, any]) -> void {
    if other["type"] != mine or other["hash"] != my_hash {
        throw TypeMismatchError(
            f"topic {topic} already carries {other["type"]} ({other["node_ns"]} {other["node_name"]}); cannot also use {mine}. Use another topic name or the same type"
        )
    }
}

fn _type_peers(
    g: dict[str, any],
    topic: str,
    mine: str,
    my_hash: str,
    own_id: int
) -> dict[int, bool] {
    var out: dict[int, bool] = {}
    for e in g["endpoints"].values() {
        if e["topic"] == topic and e["id"] != own_id and (e["type"] != mine or e["hash"] != my_hash) {
            out[e["id"]] = true
        }
    }
    return out
}

fn _who(rec: dict[str, any]) -> str {
    let ns = rec["node_ns"]
    let fq = if ns == "/" { "/" + rec["node_name"] } else { ns + "/" + rec["node_name"] }
    return f"{fq} ({rec["type"]})"
}

fn _late_mismatch(
    node: any,
    warned: dict[int, bool],
    topic: str,
    pub_rec: any,
    sub_rec: any,
    mine_is_pub: bool,
    my_type: str,
    my_hash: str,
    offered: QoS,
    requested: QoS
) -> void {
    let other = if mine_is_pub { sub_rec } else { pub_rec }
    if other.get("host") == null or warned.has(other["id"]) { return }
    let me = f"{node.get_fully_qualified_name()} ({my_type})"
    let them = _who(other)
    let (who_pub, who_sub) = if mine_is_pub { (me, them) } else { (them, me) }
    if other["type"] != my_type or other["hash"] != my_hash {
        warned[other["id"]] = true
        node.get_logger().error(
            f"topic {topic}: {them} on another host uses {other["type"]} ({other["hash"]}), this side {my_type} ({my_hash}); they will not connect. Use the same type and interface version"
        )
        return
    }
    let reasons = check_compatible(offered, requested)
    if reasons.len() == 0 { return }
    warned[other["id"]] = true
    node.get_logger().error(
        incompatible_message(topic, who_pub, offered, who_sub, requested, reasons)
    )
}

fn _id_record(g: dict[str, any], rec: dict[str, any]) -> any {
    if rec.get("net") != null {
        if rec.get("signed") != true { return null }
        return (g.get("net_ids") ?? {}).get(f"{rec["host"]}/{rec["pid"]}")
    }
    return (g.get("ids") ?? {}).get(rec["pid"])
}

fn _record_incompat(node: any, peer: int, policy: PolicyKind) -> void {
    node.rt.domain.update(fn(g: dict[str, any]) -> any {
        let seen = g["incompat"].get(peer) ?? [0, 0]
        g["incompat"][peer] = [seen[0] + 1, policy.ordinal()]
        return null
    })
}

let _POLICIES: list[PolicyKind] = [
    PolicyKind.INVALID,
    PolicyKind.DURABILITY,
    PolicyKind.DEADLINE,
    PolicyKind.LIVELINESS,
    PolicyKind.RELIABILITY,
    PolicyKind.HISTORY,
    PolicyKind.LIFESPAN,
    PolicyKind.DEPTH,
    PolicyKind.LIVELINESS_LEASE_DURATION,
    PolicyKind.AVOID_ROS_NAMESPACE_CONVENTIONS,
]

#: A sample that carries its own wire framing instead of being a message of the topic's type (the
#: lean request and reply frames of services). Subclasses provide `to_native()`, whose bytes start
#: with 0xEE; subscriptions that set `framed` read them back.
pub class Framed {
    pub fn init(self) { }
}

#: Publishes messages of one type on one topic. Create with `node.publisher(...)` or rclpy's
#: `node.create_publisher(...)`.
pub class Publisher[T] {
    pub let msg_type: any
    #: The fully qualified, remapped topic name.
    pub let topic: str
    #: The resolved QoS this publisher offers.
    pub var qos: QoS
    pub let id: int
    pub let gid: list[int]
    let node: any
    let rt: any
    let type_name: str
    let type_hash: str
    let plain: bool
    let adapter: any
    let assert_ns: Atomic
    var links: list[_Link]
    var by_sub: dict[int, _Link]
    var history: list[list[any]]
    var seq: int
    var closed: bool
    var events: list[list[any]]
    var cb_deadline: any
    var cb_liveliness: any
    var cb_incompatible: any
    var cb_matched: any
    var cb_type: any
    var type_seen: dict[int, bool]
    var deadline_due: int
    var deadline_total: int
    var alive: bool
    var lost_total: int
    var matched_total: int
    var incompat_seen: int
    var published: int
    var refreshed: int
    var warned: dict[int, bool]

    pub fn init(
        self,
        node: any,
        msg_type: any,
        topic: str,
        qos: QoS,
        callbacks: PublisherEventCallbacks,
        adapter: TypeAdapter? = null
    ) {
        let ros_type = if adapter != null { adapter.ros_type } else { msg_type }
        self.node = node
        self.rt = node.rt
        self.msg_type = ros_type
        self.topic = topic
        self.adapter = adapter
        self.type_name = ros_type.TYPE_NAME
        self.type_hash = ros_type.TYPE_HASH
        self.plain = ros_type.PLAIN
        self.id = node.rt.domain.next_id()
        self.gid = make_gid(node.rt.domain.pid, self.id)
        self.assert_ns = Atomic(node.rt.domain.time.steady_ns())
        self.links = []
        self.by_sub = {}
        self.history = []
        self.seq = 0
        self.closed = false
        self.events = []
        self.cb_deadline = callbacks.deadline
        self.cb_liveliness = callbacks.liveliness
        self.cb_incompatible = callbacks.incompatible_qos
        self.cb_matched = callbacks.matched
        self.cb_type = callbacks.incompatible_type
        self.type_seen = {}
        self.deadline_total = 0
        self.alive = true
        self.lost_total = 0
        self.matched_total = 0
        self.incompat_seen = 0
        self.published = 0
        self.refreshed = -1
        self.warned = {}
        let g = node.rt.domain.snapshot()
        let peers = endpoints_on(g, topic, "sub")
        var resolved = qos.resolve()
        if resolved.has_best_available() {
            resolved = best_available_for_publisher(
                resolved,
                peers.map(|p| QoS.from_dict(p["qos"]))
            )
        }
        self.qos = resolved
        self.deadline_due = if resolved.deadline_ns > 0 {
            node.rt.domain.time.steady_ns() + resolved.deadline_ns
        } else {
            -1
        }
        let me = self.describe_self()
        for p in peers {
            if self.cb_type == null { _check_type(topic, self.type_name, self.type_hash, p) }
            if p["type"] != self.type_name or p["hash"] != self.type_hash { continue }
            let requested = QoS.from_dict(p["qos"])
            let reasons = check_compatible(resolved, requested)
            if reasons.len() > 0 {
                _record_incompat(node, p["id"], reasons[0].policy)
                if self.cb_incompatible == null {
                    throw QoSIncompatibleError(
                        incompatible_message(topic, me, resolved, _who(p), requested, reasons),
                        reasons[0].policy
                    )
                }
                self.push_event(
                    [self.cb_incompatible, IncompatibleQoSStatus(1, 1, reasons[0].policy)]
                )
            }
        }
        if self.cb_type == null {
            for p in endpoints_on(g, topic, "pub") {
                _check_type(topic, self.type_name, self.type_hash, p)
            }
        }
        let rec: dict[str, any] = {
            "id": self.id,
            "kind": "pub",
            "topic": topic,
            "type": self.type_name,
            "hash": self.type_hash,
            "qos": resolved.to_dict(),
            "node_id": node.id,
            "node_name": node.get_name(),
            "node_ns": node.get_namespace(),
            "gid": self.gid,
            "rid": node.rt.rid,
            "assert": self.assert_ns,
        }
        let sec = node.context.security
        if sec != null { sec.check_local(topic, true, me) }
        node.rt.domain.check_open(f"publisher on {self.topic}")
        node.rt.pubs[self.id] = self
        node.rt.domain.update(fn(gr: dict[str, any]) -> any {
            gr["endpoints"][rec["id"]] = rec
            return null
        })
        node.rt.refresh()
    }

    #: `/node (type)`, as error messages name this endpoint.
    pub fn describe_self(self) -> str {
        return f"{self.node.get_fully_qualified_name()} ({self.type_name})"
    }

    #: Update links from the graph `g`; delivers history to new transient-local matches and queues
    #: matched and incompatible-QoS events.
    pub fn refresh(self, g: dict[str, any]) -> void {
        if self.closed { return }
        let rt = self.rt
        var links: list[_Link] = []
        var by_sub: dict[int, _Link] = {}
        var fresh: list[_Link] = []
        for rec in endpoints_on(g, self.topic, "sub") {
            if rec.get("host") != null and not self.warned.has(rec["id"]) {
                _late_mismatch(
                    self.node,
                    self.warned,
                    self.topic,
                    null,
                    rec,
                    true,
                    self.type_name,
                    self.type_hash,
                    self.qos,
                    QoS.from_dict(rec["qos"])
                )
            }
            if rec["type"] != self.type_name or rec["hash"] != self.type_hash { continue }
            let requested = QoS.from_dict(rec["qos"])
            if check_compatible(self.qos, requested).len() > 0 { continue }
            if rec["ignore_local"] and rec["node_id"] == self.node.id { continue }
            var link = self.by_sub.get(rec["id"])
            if link == null {
                let remote = rec.get("remote") == true
                var peer: any = null
                let sec = rt.ctx.security
                if remote and sec != null {
                    peer = sec.peer_from(rt.domain.domain_id, rec["pid"], _id_record(g, rec))
                    if not sec.admit(peer, rec, false) { continue }
                }
                let reliable = self.qos.reliability == Reliability.RELIABLE and
                    requested.reliability != Reliability.BEST_EFFORT
                let keep_all = requested.history == History.KEEP_ALL
                let cap = if requested.depth > 0 { requested.depth } else { KEEP_ALL_DEFAULT_CAP }
                let over_net = rec.get("net") != null
                let local = if rec["rid"] == rt.rid { rt.subs.get(rec["id"]) } else { null }
                let inbox = if local == null { g["inboxes"].get(rec["rid"]) } else { null }
                let shm = if remote and not over_net {
                    rt.port.link_for(self, rec, peer)
                } else {
                    (-1, 0)
                }
                let net = if over_net and rt.port != null {
                    rt.port.net_link(self, rec, reliable, keep_all, cap, peer)
                } else {
                    null
                }
                if local == null and inbox == null and shm[0] < 0 and net == null { continue }
                let transient = self.qos.durability == Durability.TRANSIENT_LOCAL and
                    requested.durability != Durability.VOLATILE
                let made = _Link(
                    rec["id"],
                    local,
                    inbox,
                    rec["pending"],
                    reliable,
                    keep_all,
                    cap,
                    transient,
                    rec["adapter"]
                )
                made.shm = shm[0]
                made.shm_gen = shm[1]
                made.net = net
                fresh.push(made)
                link = made
            }
            let l: _Link = link
            let key = _filter_key(rec)
            if key != l.filter_key {
                l.filter_key = key
                l.filter = if rec["filter"] == null {
                    null
                } else {
                    ContentFilter(rec["filter"][0], rec["filter"][1])
                }
            }
            links.push(l)
            by_sub[l.sub_id] = l
        }
        let before = self.links.len()
        var removed = 0
        for sid in self.by_sub.keys() {
            if not by_sub.has(sid) {
                removed += 1
                let gone = self.by_sub[sid]
                if gone.net != null { rt.port.net_close(gone.net) }
            }
        }
        self.links = links
        self.by_sub = by_sub
        if fresh.len() > 0 or removed > 0 {
            self.matched_total += fresh.len()
            if self.cb_matched != null {
                self.push_event(
                    [
                        self.cb_matched,
                        MatchedStatus(
                            self.matched_total,
                            fresh.len(),
                            links.len(),
                            links.len() - before
                        ),
                    ]
                )
            }
        }
        for l in fresh {
            if l.transient {
                for h in self.history { self.deliver(l, h[0], h[1], h[2], h[3], h[4]) }
            }
        }
        if fresh.len() > 0 and rt.port != null { rt.port.published(self) }
        let inc = g["incompat"].get(self.id)
        if inc != null and inc[0] > self.incompat_seen {
            let change = inc[0] - self.incompat_seen
            self.incompat_seen = inc[0]
            if self.cb_incompatible != null {
                self.push_event(
                    [self.cb_incompatible, IncompatibleQoSStatus(inc[0], change, _POLICIES[inc[1]])]
                )
            }
        }
        if self.cb_type != null { self.note_types(g) }
    }

    fn note_types(self, g: dict[str, any]) -> void {
        let now = _type_peers(g, self.topic, self.type_name, self.type_hash, self.id)
        var fresh = 0
        for k in now.keys() { if not self.type_seen.has(k) { fresh += 1 } }
        for k in now.keys() { self.type_seen[k] = true }
        if fresh > 0 {
            self.push_event([self.cb_type, IncompatibleTypeStatus(self.type_seen.len(), fresh)])
        }
    }

    fn deliver(
        self,
        link: _Link,
        ros_msg: any,
        custom: any,
        ts: int,
        seq: int,
        expires: int
    ) -> void {
        if link.filter != null and not ros_msg is Framed {
            let f = link.filter
            if not f.matches(ros_msg) {
                link.filtered += 1
                return
            }
        }
        if link.net != null {
            let status = self.rt.port.net_push(self, link.net, ros_msg, ts, seq)
            if status == PUSH_FULL {
                throw BackPressureError(
                    f"KEEP_ALL subscription {link.sub_id} on {self.topic} on another host stayed {link.cap} samples behind for {self.qos.keep_all_timeout_ns // 1_000_000} ms"
                )
            }
            link.sent += 1
            return
        }
        if link.shm >= 0 {
            let status = self.rt.port.push(self, link.shm, link.shm_gen, ros_msg, ts, seq, expires)
            if status == PUSH_FULL {
                throw BackPressureError(
                    f"KEEP_ALL subscription {link.sub_id} on {self.topic} in another process stayed full ({link.cap} unread) for {self.qos.keep_all_timeout_ns // 1_000_000} ms"
                )
            }
            if status == PUSH_DROPPED {
                link.dropped += 1
                return
            }
            if status == PUSH_EVICTED { link.dropped += 1 }
            link.sent += 1
            return
        }
        let snap = if self.rt.ctx.debug and ros_msg != null { ros_msg.to_native() } else { null }
        if link.local != null {
            let sub = link.local
            let entry: list[any] = if custom != null and link.adapter_id == id(self.adapter) {
                [DATA, link.sub_id, custom, ts, self.id, seq, ENC_CUSTOM, expires, snap, 0]
            } else {
                [DATA, link.sub_id, ros_msg, ts, self.id, seq, ENC_OBJECT, expires, snap, 0]
            }
            if link.keep_all and sub.queued() >= link.cap {
                throw BackPressureError(
                    f"KEEP_ALL subscription {link.sub_id} on {self.topic} in this isolate holds {link.cap} unread messages; spin the executor or raise its depth"
                )
            }
            link.dropped += sub.enqueue(entry, self.gid)
            link.sent += 1
            return
        }
        let packed = self.plain or ros_msg is Framed
        let payload = if packed { ros_msg.to_native() } else { ros_msg }
        let enc = if packed { ENC_NATIVE } else { ENC_OBJECT }
        let counted = if link.keep_all { 1 } else { 0 }
        let entry: list[any] = [
            DATA,
            link.sub_id,
            payload,
            ts,
            self.id,
            seq,
            enc,
            expires,
            null,
            counted,
        ]
        if link.keep_all {
            let deadline = if self.qos.keep_all_timeout_ns > 0 {
                monotonic_ns() + self.qos.keep_all_timeout_ns
            } else {
                -1
            }
            while link.pending.load() >= link.cap {
                if deadline >= 0 and monotonic_ns() > deadline {
                    throw BackPressureError(
                        f"KEEP_ALL subscription {link.sub_id} on {self.topic} stayed full ({link.cap} unread) for {self.qos.keep_all_timeout_ns // 1_000_000} ms"
                    )
                }
                sleep_until_ns(monotonic_ns() + 20_000)
            }
            link.pending.add(1)
        }
        if not link.inbox.try_send(entry) {
            if link.reliable {
                let deadline = monotonic_ns() + max(self.qos.keep_all_timeout_ns, 100_000_000)
                var sent = false
                while not sent {
                    sleep_until_ns(monotonic_ns() + 20_000)
                    sent = link.inbox.try_send(entry)
                    if not sent and monotonic_ns() > deadline {
                        if counted == 1 { link.pending.add(-1) }
                        throw BackPressureError(
                            f"the inbox of the isolate holding subscription {link.sub_id} on {self.topic} stayed full; that isolate is not spinning"
                        )
                    }
                }
            } else {
                if counted == 1 { link.pending.add(-1) }
                link.dropped += 1
                return
            }
        }
        link.sent += 1
    }

    #: Publish `msg` (a `T`, a `SerializedMessage`, a `Loan` from `loan_slot`, or the adapted custom
    #: type). The message must not change afterwards: subscriptions in this isolate receive this very
    #: object, and a loan goes to other processes without a copy.
    pub fn publish(self, msg: any) -> void {
        if self.closed { throw RuntimeError(f"publisher on {self.topic} was destroyed") }
        let rt = self.rt
        if rt.domain.version.load() != rt.seen_version or rt.port != null and rt.port.poll() {
            rt.refresh()
        }
        var ros_msg: any = null
        var custom: any = null
        var loan: any = null
        if msg is Loan {
            loan = msg
            if self.qos.durability == Durability.TRANSIENT_LOCAL or
                self.links.any(|l| l.shm < 0 or l.filter != null) {
                ros_msg = msg.get(self.msg_type)
            }
        } elif msg is Framed {
            ros_msg = msg
        } elif msg is SerializedMessage {
            ros_msg = self.msg_type.from_cdr(msg.data)
        } elif self.adapter != null and not isinstance(msg, self.msg_type) {
            custom = msg
        } else {
            if not isinstance(msg, self.msg_type) {
                throw TypeError(
                    f"publisher on {self.topic} takes {self.type_name}, got {type_of(msg)}"
                )
            }
            ros_msg = msg
        }
        if ros_msg == null and
            loan == null and
            (self.links.len() > 0 and self.needs_ros() or self.qos.durability == Durability.TRANSIENT_LOCAL) {
            let a = self.adapter
            ros_msg = a.to_ros(custom)
        }
        let time = rt.domain.time
        let ts = time.system_ns()
        let steady = time.steady_ns()
        self.seq += 1
        let expires = if self.qos.lifespan_ns > 0 { ts + self.qos.lifespan_ns } else { 0 }
        self.assert_ns.store(steady)
        if not self.alive { self.alive = true }
        if self.qos.deadline_ns > 0 { self.deadline_due = steady + self.qos.deadline_ns }
        if self.qos.durability == Durability.TRANSIENT_LOCAL {
            self.history.push([ros_msg, null, ts, self.seq, expires])
            if self.qos.history == History.KEEP_LAST and self.history.len() > self.qos.depth {
                self.history = self.history.slice(1, self.history.len())
            }
        }
        if loan != null { rt.port.stage_loan(self, loan, ts, self.seq, expires) }
        try {
            for link in self.links { self.deliver(link, ros_msg, custom, ts, self.seq, expires) }
        } finally {
            if rt.port != null { rt.port.published(self, in_callback()) }
            if loan != null { loan.hand_off() }
        }
        self.published += 1
    }

    #: The subscription in this isolate that this publisher's only link goes to, when a message can
    #: be handed to it as is (no content filter, lifespan, deadline, history or KEEP_ALL, and not in
    #: debug mode); otherwise null.
    pub fn sole_local(self) -> any {
        let rt = self.rt
        if rt.domain.version.load() != rt.seen_version or rt.port != null and rt.port.poll() {
            rt.refresh()
        }
        if self.links.len() != 1 or rt.ctx.debug { return null }
        let q = self.qos
        if q.lifespan_ns > 0 or q.deadline_ns > 0 or q.durability == Durability.TRANSIENT_LOCAL {
            return null
        }
        let l = self.links[0]
        if l.local == null or l.filter != null or l.keep_all { return null }
        return l.local
    }

    #: Hand `payload` to the subscription `sole_local` returned, without encoding: its callback
    #: gets `payload` itself. Counts as one publish on the link.
    pub fn hand(self, sub: any, payload: any) -> void {
        let l = self.links[0]
        let time = self.rt.domain.time
        self.seq += 1
        self.assert_ns.store(time.steady_ns())
        let entry: list[any] = [
            DATA,
            l.sub_id,
            payload,
            time.system_ns(),
            self.id,
            self.seq,
            ENC_CUSTOM,
            0,
            null,
            0,
        ]
        l.dropped += sub.enqueue(entry, self.gid)
        l.sent += 1
        self.published += 1
    }

    fn needs_ros(self) -> bool {
        let mine = id(self.adapter)
        for link in self.links {
            if link.local == null or link.adapter_id != mine or link.filter != null { return true }
        }
        return false
    }

    #: A fresh message to fill and publish. Only plain types (fixed layout) can be loaned, as in ROS;
    #: in this sub-phase the loan is an ordinary allocation.
    pub fn loan(self) -> T {
        if not self.plain {
            throw LoanError(
                f"{self.type_name} has variable-size fields and cannot be loaned; publish a regular message"
            )
        }
        return self.msg_type()
    }

    #: A slot of this publisher's shared memory segment, `size` bytes (default: the plain type's
    #: native size), to fill in place (`set(msg)`, or the typed views) and pass to `publish`.
    #: Subscribers in other processes read it where it is; nothing is copied.
    pub fn loan_slot(self, size: int = 0) -> Loan {
        if self.rt.port == null {
            throw LoanError(
                f"loan_slot needs the host transport, and this context is process-local"
            )
        }
        if size <= 0 and not self.plain {
            throw LoanError(
                f"{self.type_name} has variable-size fields; pass loan_slot(size) and write its native encoding"
            )
        }
        let n = if size > 0 { size } else { self.msg_type.NATIVE_SIZE }
        return self.rt.port.loan(self, n)
    }

    #: rclcpp's `borrow_loaned_message`: a loan for plain types; other types get an ordinary
    #: message and, once per type, rclcpp's notice that the middleware cannot loan them.
    pub fn borrow_loaned_message(self) -> T {
        if self.plain { return self.loan() }
        if not _loan_notices.has(self.type_name) {
            _loan_notices[self.type_name] = true
            get_logger("rclcpp").info(
                "Currently used middleware can't loan messages. Local allocator will be used."
            )
        }
        return self.msg_type()
    }

    #: Whether `loan()` works for this type.
    pub fn can_loan_messages(self) -> bool { return self.plain }

    #: Assert liveliness without publishing (MANUAL_BY_TOPIC).
    pub fn assert_liveliness(self) -> void {
        self.assert_ns.store(self.rt.domain.time.steady_ns())
        self.alive = true
    }

    #: How many subscriptions were matched at the last refresh (no refresh).
    pub fn matched(self) -> int { return self.links.len() }

    #: How many subscriptions are matched now.
    pub fn get_subscription_count(self) -> int {
        self.rt.refresh()
        return self.links.len()
    }

    #: Matched subscriptions in this process (all of them, until phase 1d adds other processes).
    pub fn get_intra_process_subscription_count(self) -> int {
        return self.get_subscription_count()
    }

    #: Wait until every queued sample was taken by KEEP_ALL peers in other isolates.
    pub fn wait_for_all_acked(self, timeout: any = null) -> bool {
        let deadline = if timeout == null { -1 } else { monotonic_ns() + timeout.nanoseconds }
        loop {
            var busy = false
            for l in self.links {
                if l.net != null {
                    if l.reliable and l.net.acked.load() < l.net.seq { busy = true }
                } elif l.local == null and l.keep_all and l.pending.load() > 0 {
                    busy = true
                }
            }
            if not busy { return true }
            if deadline >= 0 and monotonic_ns() > deadline { return false }
            sleep_until_ns(monotonic_ns() + 100_000)
        }
    }

    #: Per-link counters, one per matched subscription.
    pub fn link_stats(self) -> list[LinkStats] {
        self.rt.refresh()
        var out: list[LinkStats] = []
        for l in self.links {
            if l.net != null {
                out.push(LinkStats(l.sub_id, "network", l.sent, l.dropped, l.filtered))
            } elif l.shm >= 0 {
                let (sent, dropped) = self.rt.port.counters(self, l.shm)
                out.push(LinkStats(l.sub_id, "shared-memory", sent, dropped, l.filtered))
            } else {
                out.push(LinkStats(l.sub_id, if l.local != null {
                    "same-isolate"
                } else {
                    "cross-isolate"
                }, l.sent, l.dropped, l.filtered))
            }
        }
        return out
    }

    #: How many messages `publish` accepted.
    pub fn get_publish_count(self) -> int { return self.published }

    #: The resolved QoS (rclcpp's `get_actual_qos`).
    pub fn get_actual_qos(self) -> QoS { return self.qos }

    #: The topic name (rclpy's `topic_name`).
    pub fn get_topic_name(self) -> str { return self.topic }

    #: Whether `check_timing` has anything to check (a deadline or a manual liveliness lease).
    pub fn timed(self) -> bool {
        return self.qos.deadline_ns > 0 or
            self.qos.liveliness == Liveliness.MANUAL_BY_TOPIC and self.qos.lease_ns > 0
    }

    #: Check deadline and liveliness at steady time `now`; returns when to check next, or -1.
    pub fn check_timing(self, now: int) -> int {
        var next = -1
        if self.qos.deadline_ns > 0 {
            if now >= self.deadline_due {
                self.deadline_total += 1
                if self.cb_deadline != null {
                    self.push_event(
                        [self.cb_deadline, DeadlineMissedStatus(self.deadline_total, 1)]
                    )
                }
                self.deadline_due = now + self.qos.deadline_ns
            }
            next = self.deadline_due
        }
        if self.qos.liveliness == Liveliness.MANUAL_BY_TOPIC and self.qos.lease_ns > 0 {
            let expiry = self.assert_ns.load() + self.qos.lease_ns
            if self.alive and now >= expiry {
                self.alive = false
                self.lost_total += 1
                if self.cb_liveliness != null {
                    self.push_event([self.cb_liveliness, LivelinessLostStatus(self.lost_total, 1)])
                }
            }
            if self.alive and (next < 0 or expiry < next) { next = expiry }
        }
        return next
    }

    #: Are QoS event callbacks waiting to run?
    pub fn has_events(self) -> bool { return self.events.len() > 0 }

    fn push_event(self, e: list[any]) -> void {
        self.events.push(e)
        self.rt.event_backlog += 1
    }

    #: Run the oldest queued QoS event callback.
    pub fn run_event(self) -> bool {
        if self.events.len() == 0 { return false }
        let e = self.events[0]
        self.events = self.events.slice(1, self.events.len())
        self.rt.event_backlog -= 1
        e[0](e[1])
        return true
    }

    #: Remove this publisher from the graph.
    pub fn destroy(self) -> void {
        if self.closed { return }
        self.closed = true
        let me = self.id
        self.rt.pubs.remove(me)
        if self.rt.port != null {
            for l in self.links { if l.net != null { self.rt.port.net_close(l.net) } }
            self.rt.port.close_pub(me)
        }
        self.rt.domain.update(fn(g: dict[str, any]) -> any {
            g["endpoints"].remove(me)
            return null
        })
    }

    fn __repr__(self) -> str { return f"Publisher({self.topic}, {self.type_name})" }
}

class _PeerState {
    pub let assert_ns: any
    pub let lease: int
    pub let manual: bool
    pub var alive: bool

    pub fn init(self, assert_ns: any, lease: int, manual: bool) {
        self.assert_ns = assert_ns
        self.lease = lease
        self.manual = manual
        self.alive = true
    }
}

#: Receives messages of one type on one topic and runs its callback from an executor. Create with
#: `node.subscribe(...)` or rclpy's `node.create_subscription(...)`.
pub class Subscription[T] {
    pub let msg_type: any
    pub let topic: str
    #: The requested QoS.
    pub let qos: QoS
    pub let id: int
    pub let gid: list[int]
    pub let callback: any
    #: The callback group this subscription belongs to.
    pub var group: any
    #: Whether messages from other processes arrive as `Loan`s read in place (see `receive_loans`).
    pub var loaned: bool
    #: Whether this subscription is in its runtime's `ready` list.
    pub var listed: bool
    #: Topic statistics fed after each callback (`topic_stats.SubscriptionStatistics`), or null.
    pub var stats: any
    #: Reads `Framed` samples that arrive as bytes (first byte 0xEE), or null.
    pub var framed: any
    #: Sees each sample from another isolate or process before it is queued; returning true
    #: consumes it (service clients complete their futures this way, without an executor pass).
    pub var intercept: any
    let node: any
    let rt: any
    let type_name: str
    let with_info: bool
    let raw: bool
    let adapter: any
    let pending: Atomic
    var queue: list[any]
    var head: int
    var filter: any
    var events: list[list[any]]
    var cb_deadline: any
    var cb_liveliness: any
    var cb_incompatible: any
    var cb_lost: any
    var cb_matched: any
    var cb_type: any
    var type_seen: dict[int, bool]
    var peers: dict[int, _PeerState]
    var alive_count: int
    var not_alive_count: int
    var matched_total: int
    var incompat_seen: int
    var deadline_due: int
    var deadline_total: int
    var lost_total: int
    var expired: int
    var received: int
    var drops_by_pub: dict[int, int]
    var closed: bool
    var warned: dict[int, bool]

    pub fn init(
        self,
        node: any,
        msg_type: any,
        topic: str,
        callback: any,
        qos: QoS,
        callbacks: SubscriptionEventCallbacks,
        with_info: bool = false,
        raw: bool = false,
        content_filter: ContentFilter? = null,
        ignore_local_publications: bool = false,
        adapter: TypeAdapter? = null,
        group: any = null
    ) {
        let ros_type = if adapter != null { adapter.ros_type } else { msg_type }
        self.node = node
        self.rt = node.rt
        self.msg_type = ros_type
        self.topic = topic
        self.callback = callback
        self.group = group
        self.loaned = false
        self.listed = false
        self.stats = null
        self.framed = null
        self.intercept = null
        self.type_name = ros_type.TYPE_NAME
        self.with_info = with_info
        self.raw = raw
        self.adapter = adapter
        self.pending = Atomic(0)
        self.queue = []
        self.head = 0
        self.filter = content_filter
        self.events = []
        self.cb_deadline = callbacks.deadline
        self.cb_liveliness = callbacks.liveliness
        self.cb_incompatible = callbacks.incompatible_qos
        self.cb_lost = callbacks.message_lost
        self.cb_matched = callbacks.matched
        self.cb_type = callbacks.incompatible_type
        self.type_seen = {}
        self.peers = {}
        self.alive_count = 0
        self.not_alive_count = 0
        self.matched_total = 0
        self.incompat_seen = 0
        self.deadline_total = 0
        self.lost_total = 0
        self.expired = 0
        self.received = 0
        self.drops_by_pub = {}
        self.closed = false
        self.warned = {}
        self.id = node.rt.domain.next_id()
        self.gid = make_gid(node.rt.domain.pid, self.id)
        let resolved = qos.resolve()
        self.qos = resolved
        self.deadline_due = if resolved.deadline_ns > 0 {
            node.rt.domain.time.steady_ns() + resolved.deadline_ns
        } else {
            -1
        }
        if content_filter != null { content_filter.validate(ros_type()) }
        let g = node.rt.domain.snapshot()
        let me = f"{node.get_fully_qualified_name()} ({self.type_name})"
        for p in endpoints_on(g, topic, "pub") {
            if self.cb_type == null { _check_type(topic, self.type_name, ros_type.TYPE_HASH, p) }
            if p["type"] != self.type_name or p["hash"] != ros_type.TYPE_HASH { continue }
            let offered = QoS.from_dict(p["qos"])
            let reasons = check_compatible(offered, resolved)
            if reasons.len() > 0 {
                _record_incompat(node, p["id"], reasons[0].policy)
                if self.cb_incompatible == null {
                    throw QoSIncompatibleError(
                        incompatible_message(topic, _who(p), offered, me, resolved, reasons),
                        reasons[0].policy
                    )
                }
                self.push_event(
                    [self.cb_incompatible, IncompatibleQoSStatus(1, 1, reasons[0].policy)]
                )
            }
        }
        if self.cb_type == null {
            for p in endpoints_on(g, topic, "sub") {
                _check_type(topic, self.type_name, ros_type.TYPE_HASH, p)
            }
        }
        let filt = if content_filter != null {
            [content_filter.expression, content_filter.parameters]
        } else {
            null
        }
        let rec: dict[str, any] = {
            "id": self.id,
            "kind": "sub",
            "topic": topic,
            "type": self.type_name,
            "hash": ros_type.TYPE_HASH,
            "qos": resolved.to_dict(),
            "node_id": node.id,
            "node_name": node.get_name(),
            "node_ns": node.get_namespace(),
            "gid": self.gid,
            "rid": node.rt.rid,
            "pending": self.pending,
            "filter": filt,
            "ignore_local": ignore_local_publications,
            "adapter": id(adapter),
        }
        if node.rt.port != null and node.rt.port.recv != null { rec["np"] = node.rt.port.recv.port }
        let sec = node.context.security
        if sec != null { sec.check_local(topic, false, me) }
        node.rt.domain.check_open(f"subscription to {self.topic}")
        node.rt.subs[self.id] = self
        node.rt.domain.update(fn(gr: dict[str, any]) -> any {
            gr["endpoints"][rec["id"]] = rec
            return null
        })
        node.rt.refresh()
    }

    #: Messages waiting in the queue.
    pub fn queued(self) -> int { return self.queue.len() - self.head }

    #: Queue one inbox entry; returns 1 when the KEEP_LAST queue evicted its oldest sample.
    pub fn enqueue(self, entry: list[any], publisher_gid: list[int]) -> int {
        if self.closed { return 0 }
        self.queue.push(entry)
        self.rt.backlog += 1
        if not self.listed {
            self.listed = true
            self.rt.ready.push(self)
        }
        self.received += 1
        if self.qos.deadline_ns > 0 {
            self.deadline_due = self.rt.domain.time.steady_ns() + self.qos.deadline_ns
        }
        entry.push(self.rt.domain.time.system_ns())
        entry.push(publisher_gid)
        entry.push(self.rt.arrival())
        if self.qos.history == History.KEEP_LAST and self.queued() > self.qos.depth {
            let old = self.queue[self.head]
            self.queue[self.head] = null
            self.head += 1
            self.rt.backlog -= 1
            if old[9] == 1 { self.pending.add(-1) }
            if old[6] == ENC_LOAN { old[2].release() }
            self.lost_total += 1
            let pub_id = old[4]
            self.drops_by_pub[pub_id] = (self.drops_by_pub.get(pub_id) ?? 0) + 1
            if self.cb_lost != null {
                self.push_event([self.cb_lost, MessageLostStatus(self.lost_total, 1)])
            }
            self.compact()
            return 1
        }
        return 0
    }

    #: Accept an entry that arrived through the inbox.
    pub fn receive_remote(self, entry: list[any]) -> void {
        let hook = self.intercept
        if hook != null and hook(entry) {
            self.rt.completions += 1
            return
        }
        self.enqueue(entry, make_gid(self.rt.domain.pid, entry[4]))
    }

    #: Count `n` samples from another host that the network gave up on (`message_lost`).
    pub fn note_lost(self, n: int) -> void {
        self.lost_total += n
        if self.cb_lost != null {
            self.events.push([self.cb_lost, MessageLostStatus(self.lost_total, n)])
        }
    }

    fn compact(self) -> void {
        if self.head > 64 and self.head * 2 > self.queue.len() {
            self.queue = self.queue.slice(self.head, self.queue.len())
            self.head = 0
        }
    }

    #: The arrival number of the oldest queued message, or -1.
    pub fn first_arrival(self) -> int {
        if self.head >= self.queue.len() { return -1 }
        return self.queue[self.head][12]
    }

    #: Take the oldest live entry, skipping samples whose lifespan ran out.
    pub fn take_entry(self) -> any {
        while self.head < self.queue.len() {
            let e = self.queue[self.head]
            self.queue[self.head] = null
            self.head += 1
            self.rt.backlog -= 1
            if e[9] == 1 { self.pending.add(-1) }
            if e[7] > 0 and self.rt.domain.time.system_ns() > e[7] {
                if e[6] == ENC_LOAN { e[2].release() }
                self.expired += 1
                continue
            }
            self.compact()
            if not self.listed and self.head < self.queue.len() {
                self.listed = true
                self.rt.ready.push(self)
            }
            return e
        }
        return null
    }

    fn check_frozen(self, e: list[any], msg: any, when: str) -> void {
        let snap = e[8]
        if snap != null and msg.to_native() != snap {
            throw MessageMutatedError(
                f"a {self.type_name} published on {self.topic} was changed {when}; messages are immutable after publish, so copy it before changing it"
            )
        }
    }

    fn decode(self, e: list[any]) -> any {
        let enc = e[6]
        if enc == ENC_CUSTOM { return e[2] }
        if enc == ENC_LOAN and self.loaned { return e[2] }
        var msg = e[2]
        if enc == ENC_LOAN { msg = e[2].get(self.msg_type) }
        if enc == ENC_NATIVE {
            let framed = self.framed
            if framed != null and msg.len() > 0 and msg[0] == 0xEE { return framed(msg) }
            msg = self.msg_type.from_native(msg)
        }
        if self.raw { return SerializedMessage(_wire_padded(msg.to_cdr())) }
        if self.adapter != null {
            let a = self.adapter
            return a.from_ros(msg)
        }
        return msg
    }

    fn info(self, e: list[any]) -> MessageInfo {
        return MessageInfo(e[3], e[10], e[5], e[12], e[11])
    }

    #: Take one message without a callback (`null` when empty). Use with wait sets.
    pub fn take(self) -> any {
        let e = self.take_entry()
        if e == null { return null }
        self.check_frozen(e, e[2], "before it was taken")
        return self.decode(e)
    }

    #: Take one message and its `MessageInfo`, or `null`.
    pub fn take_with_info(self) -> any {
        let e = self.take_entry()
        if e == null { return null }
        return (self.decode(e), self.info(e))
    }

    #: Run the callback on the oldest message; false when there was none.
    pub fn execute(self) -> bool {
        let e = self.take_entry()
        if e == null { return false }
        let snap = e[8]
        if snap != null { self.check_frozen(e, e[2], "between publish and delivery") }
        let msg = self.decode(e)
        let stats = self.stats
        let now = if stats != null { self.rt.domain.time.system_ns() } else { 0 }
        try {
            if self.with_info { self.callback(msg, self.info(e)) } else { self.callback(msg) }
        } finally {
            if e[6] == ENC_LOAN { e[2].release() }
        }
        if stats != null { stats.record(e[3], now) }
        if snap != null { self.check_frozen(e, e[2], "by a subscription callback") }
        return true
    }

    #: Receive messages from other processes as `Loan`s that read the publisher's slot in place
    #: (zero copy). The loan is valid during the callback; `take()` hands it over and the caller
    #: releases it.
    pub fn receive_loans(self, on: bool = true) -> void { self.loaned = on }

    #: Change the content filter (`""` clears it). Publishers pick it up at their next publish.
    pub fn set_content_filter(self, expression: str, parameters: list[str] = []) -> void {
        let me = self.id
        if expression == "" {
            self.filter = null
        } else {
            let f = ContentFilter(expression, parameters)
            f.validate(self.msg_type())
            self.filter = f
        }
        let filt = if expression == "" { null } else { [expression, parameters] }
        self.rt.domain.update(fn(g: dict[str, any]) -> any {
            let rec = g["endpoints"].get(me)
            if rec != null {
                rec["filter"] = filt
            }
            return null
        })
        self.rt.refresh()
    }

    #: The content filter as `(expression, parameters)`, or null.
    pub fn get_content_filter(self) -> any {
        if self.filter == null { return null }
        let f = self.filter
        return (f.expression, f.parameters)
    }

    #: Content filtering is always available.
    pub fn is_cft_enabled(self) -> bool { return self.filter != null }

    #: How many publishers are matched now.
    pub fn get_publisher_count(self) -> int {
        self.rt.refresh()
        return self.peers.len()
    }

    #: The topic name.
    pub fn get_topic_name(self) -> str { return self.topic }

    #: The resolved QoS (BEST_AVAILABLE policies resolved against the publishers matched now).
    pub fn get_actual_qos(self) -> QoS {
        if not self.qos.has_best_available() { return self.qos }
        let g = self.rt.domain.snapshot()
        let pubs = endpoints_on(g, self.topic, "pub").map(|p| QoS.from_dict(p["qos"]))
        return best_available_for_subscription(self.qos, pubs)
    }

    #: Counters per matched publisher: samples evicted from this queue and samples that expired.
    pub fn link_stats(self) -> list[LinkStats] {
        self.rt.refresh()
        var out: list[LinkStats] = []
        for pid in sorted(self.peers.keys()) {
            out.push(LinkStats(pid, "inbound", 0, self.drops_by_pub.get(pid) ?? 0, 0))
        }
        return out
    }

    #: Messages received, evicted (lost) and expired (lifespan) so far.
    pub fn counts(self) -> dict[str, int] {
        return {"received": self.received, "lost": self.lost_total, "expired": self.expired}
    }

    #: Update matched publishers and liveliness from the graph.
    pub fn refresh(self, g: dict[str, any]) -> void {
        if self.closed { return }
        var now_ids: dict[int, bool] = {}
        var added = 0
        var remote: list[dict[str, any]] = []
        let sec = self.rt.ctx.security
        for rec in endpoints_on(g, self.topic, "pub") {
            if rec.get("host") != null and not self.warned.has(rec["id"]) {
                _late_mismatch(
                    self.node,
                    self.warned,
                    self.topic,
                    rec,
                    null,
                    false,
                    self.type_name,
                    self.msg_type.TYPE_HASH,
                    QoS.from_dict(rec["qos"]),
                    self.qos
                )
            }
            if rec["type"] != self.type_name or rec["hash"] != self.msg_type.TYPE_HASH { continue }
            let offered = QoS.from_dict(rec["qos"])
            if check_compatible(offered, self.qos).len() > 0 { continue }
            if sec != null and rec.get("remote") == true {
                let peer = sec.peer_from(self.rt.domain.domain_id, rec["pid"], _id_record(g, rec))
                if not sec.admit(peer, rec, true) { continue }
                rec["xpub"] = if peer != null { peer.x_public } else { null }
            }
            now_ids[rec["id"]] = true
            if rec.get("remote") == true and rec.get("net") == null { remote.push(rec) }
            if not self.peers.has(rec["id"]) {
                let manual = offered.liveliness == Liveliness.MANUAL_BY_TOPIC
                self.peers[rec["id"]] = _PeerState(rec["assert"], offered.lease_ns, manual)
                added += 1
                self.alive_count += 1
                self.liveliness_event(1, 0)
            }
        }
        if self.rt.port != null { self.rt.port.sync_sub(self, remote) }
        var removed = 0
        for pid in self.peers.keys() {
            if not now_ids.has(pid) {
                let p = self.peers[pid]
                self.peers.remove(pid)
                removed += 1
                if p.alive {
                    self.alive_count -= 1
                    self.liveliness_event(-1, 0)
                } else {
                    self.not_alive_count -= 1
                    self.liveliness_event(0, -1)
                }
            }
        }
        if added > 0 or removed > 0 {
            self.matched_total += added
            if self.cb_matched != null {
                self.push_event(
                    [
                        self.cb_matched,
                        MatchedStatus(self.matched_total, added, self.peers.len(), added - removed),
                    ]
                )
            }
        }
        let inc = g["incompat"].get(self.id)
        if inc != null and inc[0] > self.incompat_seen {
            let change = inc[0] - self.incompat_seen
            self.incompat_seen = inc[0]
            if self.cb_incompatible != null {
                self.push_event(
                    [self.cb_incompatible, IncompatibleQoSStatus(inc[0], change, _POLICIES[inc[1]])]
                )
            }
        }
        if self.cb_type != null {
            let now = _type_peers(g, self.topic, self.type_name, self.msg_type.TYPE_HASH, self.id)
            var fresh = 0
            for k in now.keys() { if not self.type_seen.has(k) { fresh += 1 } }
            for k in now.keys() { self.type_seen[k] = true }
            if fresh > 0 {
                self.push_event([self.cb_type, IncompatibleTypeStatus(self.type_seen.len(), fresh)])
            }
        }
    }

    fn liveliness_event(self, alive_change: int, not_alive_change: int) -> void {
        if self.cb_liveliness != null {
            self.push_event(
                [
                    self.cb_liveliness,
                    LivelinessChangedStatus(
                        self.alive_count,
                        self.not_alive_count,
                        alive_change,
                        not_alive_change
                    ),
                ]
            )
        }
    }

    #: Whether `check_timing` has anything to check (a deadline or a manual liveliness peer).
    pub fn timed(self) -> bool {
        if self.qos.deadline_ns > 0 { return true }
        for p in self.peers.values() { if p.manual and p.lease > 0 { return true } }
        return false
    }

    #: Check deadline and liveliness at steady time `now`; returns when to check next, or -1.
    pub fn check_timing(self, now: int) -> int {
        var next = -1
        if self.qos.deadline_ns > 0 {
            if now >= self.deadline_due {
                self.deadline_total += 1
                if self.cb_deadline != null {
                    self.push_event(
                        [self.cb_deadline, DeadlineMissedStatus(self.deadline_total, 1)]
                    )
                }
                self.deadline_due = now + self.qos.deadline_ns
            }
            next = self.deadline_due
        }
        for p in self.peers.values() {
            if not p.manual or p.lease <= 0 { continue }
            let expiry = p.assert_ns.load() + p.lease
            let alive = now < expiry
            if alive != p.alive {
                p.alive = alive
                if alive {
                    self.alive_count += 1
                    self.not_alive_count -= 1
                    self.liveliness_event(1, -1)
                } else {
                    self.alive_count -= 1
                    self.not_alive_count += 1
                    self.liveliness_event(-1, 1)
                }
            }
            if alive and (next < 0 or expiry < next) { next = expiry }
        }
        if self.peers.len() > 0 and next < 0 {
            for p in self.peers.values() {
                if p.manual and p.lease > 0 and not p.alive {
                    let poll = now + 1_000_000
                    if next < 0 or poll < next { next = poll }
                }
            }
        }
        return next
    }

    #: Are QoS event callbacks waiting to run?
    pub fn has_events(self) -> bool { return self.events.len() > 0 }

    fn push_event(self, e: list[any]) -> void {
        self.events.push(e)
        self.rt.event_backlog += 1
    }

    #: Run the oldest queued QoS event callback.
    pub fn run_event(self) -> bool {
        if self.events.len() == 0 { return false }
        let e = self.events[0]
        self.events = self.events.slice(1, self.events.len())
        self.rt.event_backlog -= 1
        e[0](e[1])
        return true
    }

    #: Remove this subscription from the graph.
    pub fn destroy(self) -> void {
        if self.closed { return }
        self.closed = true
        if self.stats != null { self.stats.destroy() }
        let me = self.id
        self.rt.subs.remove(me)
        if self.rt.port != null { self.rt.port.close_sub(me) }
        for i in self.head..self.queue.len() {
            let e = self.queue[i]
            if e != null and e[6] == ENC_LOAN { e[2].release() }
        }
        self.rt.backlog -= self.queued()
        self.queue = []
        self.head = 0
        self.rt.domain.update(fn(g: dict[str, any]) -> any {
            g["endpoints"].remove(me)
            return null
        })
    }

    fn __repr__(self) -> str { return f"Subscription({self.topic}, {self.type_name})" }
}
