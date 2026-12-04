#: The ROS graph of one process: nodes and endpoints with QoS, type hash and gid, shared by every
#: isolate through a `Domain`, with a version counter and wake-ups for graph events.
from std.isolate import Atomic, Channel, Condition, Mutex
from std.time import monotonic_ns
from .qos import QoS
from .time import TimeSource

#: Whether an endpoint publishes or subscribes.
pub enum EndpointType { INVALID, PUBLISHER, SUBSCRIPTION }

#: One publisher or subscription as the graph reports it (rclpy's `TopicEndpointInfo`).
pub class TopicEndpointInfo {
    pub let node_name: str
    pub let node_namespace: str
    pub let topic_type: str
    #: The RIHS01 hash of the type.
    pub let topic_type_hash: str
    pub let endpoint_type: EndpointType
    #: A 16-byte globally unique id.
    pub let endpoint_gid: list[int]
    pub let qos_profile: QoS

    pub fn init(
        self,
        node_name: str,
        node_namespace: str,
        topic_type: str,
        topic_type_hash: str,
        endpoint_type: EndpointType,
        endpoint_gid: list[int],
        qos_profile: QoS
    ) {
        self.node_name = node_name
        self.node_namespace = node_namespace
        self.topic_type = topic_type
        self.topic_type_hash = topic_type_hash
        self.endpoint_type = endpoint_type
        self.endpoint_gid = endpoint_gid
        self.qos_profile = qos_profile
    }

    fn __repr__(self) -> str {
        return f"TopicEndpointInfo({self.endpoint_type} {self.node_namespace} {self.node_name} {self.topic_type} {self.qos_profile.describe()})"
    }
}

#: Raised when a sealed app (`ros.App(sealed: true)`) is asked to add a node or endpoint after start.
pub class SealedError extends RuntimeError {
    pub fn init(self, message: str) { RuntimeError.init(self, message) }
}

#: The 16-byte gid of entity `id` in process `pid`.
pub fn make_gid(pid: int, id: int) -> list[int] {
    var out: list[int] = []
    for i in 0..8 { out.push(pid >> 8 * i & 255) }
    for i in 0..8 { out.push(id >> 8 * i & 255) }
    return out
}

#: The shared state of one ROS domain inside this process. Copies sent to other isolates share the
#: same graph, counters and time source. The graph itself is a dict held in a one-slot channel: taking
#: it is the lock, and putting it back publishes the change. The host registry of phase 1d replaces
#: this class behind the same methods.
pub class Domain {
    pub let domain_id: int
    #: The injected time source every executor and clock in the domain reads.
    pub let time: TimeSource
    #: Bumped on every graph change.
    pub let version: Atomic
    #: Nonzero once the context is shut down.
    pub let down: Atomic
    #: Allocates entity ids.
    pub let ids: Atomic
    pub let pid: int
    let uid: int
    #: The host registry link (`link.HostGraph`), or null when this domain is process-local.
    pub let host: any
    #: The registry change count this isolate last took into the graph.
    pub var host_seen: int
    #: What this process shares with its network isolate (`network.NetShared`), or null.
    pub var net: any
    let host_handle: int
    let box: Channel[any]
    let lock: Mutex
    let changed: Condition
    var cache: dict[str, any]
    var cache_version: int
    var held: dict[str, any]
    var holds: int

    pub fn init(self, domain_id: int, time: TimeSource, pid: int, host: any = null) {
        self.domain_id = domain_id
        self.time = time
        self.version = Atomic(0)
        self.down = Atomic(0)
        self.ids = Atomic(0)
        self.pid = pid
        self.uid = monotonic_ns()
        self.host = host
        self.host_seen = -1
        self.net = null
        self.host_handle = if host == null { 0 } else { host.reg.handle }
        self.box = Channel[any](capacity: 1)
        self.lock = Mutex()
        self.changed = Condition()
        self.cache = {"nodes": {}, "endpoints": {}, "inboxes": {}, "isolates": {}, "incompat": {}}
        self.cache_version = -1
        self.held = {}
        self.holds = 0
        self.box.send(self.cache)
    }

    #: A key that is the same in every isolate holding this domain.
    pub fn key(self) -> int { return self.uid }

    #: A fresh id for an entity.
    pub fn next_id(self) -> int { return self.ids.add(1) }

    #: The graph as of now: a snapshot shared by readers in this isolate until the next change.
    pub fn snapshot(self) -> dict[str, any] {
        if self.holds > 0 { return self.held }
        if self.host_moved() { self.update(fn(g: dict[str, any]) -> any { return null }) }
        let v = self.version.load()
        if v == self.cache_version { return self.cache }
        let g = self.box.recv()
        self.box.send(g)
        self.cache = g
        self.cache_version = v
        return g
    }

    #: Refuse graph changes from now on: new nodes and endpoints raise `SealedError`.
    pub fn seal(self) -> void {
        self.update(fn(g: dict[str, any]) -> any {
            g["sealed"] = true
            return null
        })
    }

    #: Raise `SealedError` naming `what` when the graph is sealed.
    pub fn check_open(self, what: str) -> void {
        if self.snapshot().get("sealed") == true {
            throw SealedError(
                f"cannot add {what}: this app is sealed (ros.App(sealed: true) fixes the graph at start); declare it in the app or drop sealed"
            )
        }
    }

    #: Whether other processes changed the host registry since this isolate last looked.
    pub fn host_moved(self) -> bool {
        return self.host_handle > 0 and
            __prim__.shm_load_u64(self.host_handle, 16) != self.host_seen
    }

    #: Run `change(graph)` with the graph locked, then publish the result, bump the version and wake
    #: every isolate's inbox and every `wait_for_change` caller.
    pub fn update(self, change: any) -> any {
        if self.holds > 0 { return change(self.held) }
        let g = self.box.recv()
        var result: any = null
        try {
            result = change(g)
        } finally {
            self.publish(g)
        }
        return result
    }

    #: Batch graph changes: until the matching `release`, this isolate keeps the graph locked,
    #: `update` changes it in place and `snapshot` returns it; `release` publishes everything as one
    #: change. Holds nest. Nothing that waits on another isolate may run while held.
    pub fn hold(self) -> void {
        if self.holds == 0 { self.held = self.box.recv() }
        self.holds += 1
    }

    #: End a `hold`; the outermost one publishes the batched changes.
    pub fn release(self) -> void {
        self.holds -= 1
        if self.holds > 0 { return }
        let g = self.held
        self.held = {}
        self.publish(g)
    }

    fn publish(self, g: dict[str, any]) -> void {
        var inboxes: list[any] = []
        try {
            inboxes = g["inboxes"].values()
            if self.host != null {
                self.host.sync(g)
                self.host_seen = g["host_seen"]
            }
        } finally {
            self.version.add(1)
            self.box.send(g)
        }
        for ch in inboxes { ch.try_send([1, 0, null, 0, 0, 0, 0]) }
        self.lock.lock()
        self.changed.notify_all()
        self.lock.unlock()
    }

    #: Wait until the version moves past `seen` or `timeout_ns` passes (negative waits forever).
    #: Returns whether it changed.
    pub fn wait_for_change(self, seen: int, timeout_ns: int) -> bool {
        let deadline = if timeout_ns < 0 { -1 } else { monotonic_ns() + timeout_ns }
        self.lock.lock()
        var changed = true
        while self.version.load() == seen {
            if self.host != null and self.host.moved(self.host_seen) {
                self.lock.unlock()
                self.snapshot()
                self.lock.lock()
                continue
            }
            if self.down.load() != 0 {
                changed = false
                break
            }
            let step = if self.host != null { 1 } else { 100 }
            if deadline < 0 {
                self.changed.wait_timeout(self.lock, step)
            } else {
                let left = deadline - monotonic_ns()
                if left <= 0 {
                    changed = false
                    break
                }
                self.changed.wait_timeout(self.lock, max(1, min(step, left // 1_000_000)))
            }
        }
        self.lock.unlock()
        return changed
    }

    #: Wake every isolate's inbox without changing the graph.
    pub fn wake_all(self) -> void {
        for ch in self.snapshot()["inboxes"].values() { ch.try_send([1, 0, null, 0, 0, 0, 0]) }
        self.lock.lock()
        self.changed.notify_all()
        self.lock.unlock()
    }
}

#: Every endpoint record on `topic` of `kind` ("pub" or "sub").
pub fn endpoints_on(graph: dict[str, any], topic: str, kind: str) -> list[dict[str, any]] {
    var out: list[dict[str, any]] = []
    for e in graph["endpoints"].values() {
        if e["topic"] == topic and e["kind"] == kind { out.push(e) }
    }
    return sorted(out, |e| e["id"])
}

#: The info view of an endpoint record.
pub fn endpoint_info(e: dict[str, any]) -> TopicEndpointInfo {
    let kind = if e["kind"] == "pub" { EndpointType.PUBLISHER } else { EndpointType.SUBSCRIPTION }
    return TopicEndpointInfo(
        e["node_name"],
        e["node_ns"],
        e["type"],
        e["hash"],
        kind,
        e["gid"],
        QoS.from_dict(e["qos"])
    )
}
