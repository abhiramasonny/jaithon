#: Services and clients. A request and its reply travel as `<Srv>_Event` messages on two hidden
#: topics per service, `rq<service>Request` and `rr<service>Reply`, over the ordinary topic links.
from std.time import monotonic_ns
from .qos import QoS, History
from .time import Clock, Time, to_ns
from .graph import endpoints_on
from .endpoint import Publisher, Subscription, PublisherEventCallbacks, SubscriptionEventCallbacks, TypeMismatchError, Framed
from .entities import Future, in_callback, spin_node_until, enter_callback, exit_callback
from jairos.msg.service_msgs import ServiceEventInfo
from jairos.msg.builtin_interfaces import Time as StampMsg

#: How much a service or client publishes on `<service>/_service_event`.
pub enum ServiceIntrospectionState { OFF, METADATA, CONTENTS }

#: A blocking `call()` from inside an executor callback, which would wait forever for a reply that
#: only the same executor can deliver.
pub class SyncCallError extends RuntimeError {
    pub fn init(self, message: str) { super(message) }
}

#: A blocking `call()` got no reply within its timeout.
pub class ServiceTimeoutError extends RuntimeError {
    pub fn init(self, message: str) { super(message) }
}

#: The hidden topic that carries requests of service `name` (a fully qualified service name).
pub fn request_topic(name: str) -> str { return "rq" + name + "Request" }

#: The hidden topic that carries replies of service `name`.
pub fn reply_topic(name: str) -> str { return "rr" + name + "Reply" }

#: The service name behind a request topic, or null for any other topic.
pub fn service_of_topic(topic: str) -> str? {
    if topic.starts_with("rq/") and topic.ends_with("Request") {
        return topic.slice(2, topic.len() - 7)
    }
    return null
}

#: The service type name behind a wire type name (`pkg/srv/X_Event` becomes `pkg/srv/X`).
pub fn service_type_of(wire_type: str) -> str {
    if wire_type.ends_with("_Event") { return wire_type.slice(0, wire_type.len() - 6) }
    return wire_type
}

#: rmw's request id plus timestamps: who sent a request and its sequence number.
pub class RequestHeader {
    #: The 16-byte gid of the client's request writer.
    pub let writer_guid: bytes
    pub let sequence_number: int
    #: When the client sent it, system clock nanoseconds.
    pub let source_timestamp: int
    #: When the service received it.
    pub let received_timestamp: int
    #: The client in this isolate that sent it, answered directly; null for requests that came
    #: over a link.
    pub var reply_to: any

    pub fn init(
        self,
        writer_guid: bytes,
        sequence_number: int,
        source_timestamp: int = 0,
        received_timestamp: int = 0
    ) {
        self.writer_guid = writer_guid
        self.sequence_number = sequence_number
        self.source_timestamp = source_timestamp
        self.received_timestamp = received_timestamp
        self.reply_to = null
    }

    fn __repr__(self) -> str {
        return f"RequestHeader({self.writer_guid.hex()}, seq={self.sequence_number})"
    }
}

fn _stamp(ns: int) -> any { return StampMsg(ns // 1_000_000_000, ns % 1_000_000_000) }

var _servers: dict[int, any] = {}

const FRAME_REQUEST: int = 1
const FRAME_REPLY: int = 2

#: A request or a reply in the lean service framing: 0xEE, kind, sequence number, source stamp,
#: the client's 16-byte gid, then the request or response in native encoding. Services and clients
#: send these on their hidden topics instead of `<Srv>_Event` envelopes.
pub class ServiceFrame extends Framed {
    pub let kind: int
    pub let gid: bytes
    pub let seq: int
    pub let stamp: int
    pub let body: any

    pub fn init(self, kind: int, gid: bytes, seq: int, stamp: int, body: any) {
        super()
        self.kind = kind
        self.gid = gid
        self.seq = seq
        self.stamp = stamp
        self.body = body
    }

    pub fn to_native(self) -> bytes {
        return __prim__.bytes_pack(0, "BBqq", [0xEE, self.kind, self.seq, self.stamp]).concat(self.gid).concat(
            self.body.to_native()
        )
    }
}

fn _frame_reader(body_type: any) -> any {
    return fn(raw: bytes) -> any {
        let head = __prim__.bytes_unpack("BBqq", raw, 0, 0)
        return ServiceFrame(head[1], raw.slice(18, 34), head[2], head[3], body_type.from_native(raw.slice(34, raw.len())))
    }
}

class _Direct {
    pub let client: any
    pub let seq: int
    pub let sent_ns: int
    pub let request: any

    pub fn init(self, client: any, seq: int, sent_ns: int, request: any) {
        self.client = client
        self.seq = seq
        self.sent_ns = sent_ns
        self.request = request
    }
}

fn _wire_types(node: any, name: str, wire: str, role: str) -> void {
    let g = node.rt.domain.snapshot()
    for kind in ["pub", "sub"] {
        for rec in endpoints_on(g, request_topic(name), kind) {
            if rec["type"] != wire {
                throw TypeMismatchError(
                    f"service {name} already has type {service_type_of(rec["type"])} ({rec["node_ns"]} {rec["node_name"]}); cannot create a {role} of type {service_type_of(wire)}. Use another service name or the same type"
                )
            }
        }
    }
}

#: Publishes `<Srv>_Event` messages describing the calls of one service or client.
pub class Introspection {
    pub let publisher: Publisher[any]
    pub let state: ServiceIntrospectionState
    pub let clock: Clock
    let srv_type: any

    pub fn init(
        self,
        node: any,
        srv_type: any,
        name: str,
        clock: Clock,
        qos: QoS,
        state: ServiceIntrospectionState
    ) {
        self.srv_type = srv_type
        self.state = state
        self.clock = clock
        self.publisher = Publisher[any](
            node,
            srv_type.Event,
            name + "/_service_event",
            qos,
            PublisherEventCallbacks()
        )
    }

    #: Publish one event; requests and responses are included only in CONTENTS mode.
    pub fn emit(self, event_type: int, gid: bytes, seq: int, request: any, response: any) -> void {
        let info = ServiceEventInfo(event_type, self.clock.now().to_msg(), gid, seq)
        let contents = self.state == ServiceIntrospectionState.CONTENTS
        let req: list[any] = if contents and request != null { [request] } else { [] }
        let resp: list[any] = if contents and response != null { [response] } else { [] }
        self.publisher.publish(self.srv_type.Event(info: info, request: req, response: resp))
    }

    #: Remove the event publisher.
    pub fn destroy(self) -> void { self.publisher.destroy() }
}

fn _configure(
    node: any,
    srv_type: any,
    name: str,
    current: any,
    clock: Clock,
    qos: QoS,
    state: ServiceIntrospectionState
) -> any {
    if current != null { current.destroy() }
    if state == ServiceIntrospectionState.OFF { return null }
    return Introspection(node, srv_type, name, clock, qos, state)
}

#: A service server. Create with `node.service(...)` or rclpy's `node.create_service(...)`.
#:
#: The callback gets `(request, response)` and returns the response, or a `Future` of it to answer
#: later (async by default: the executor keeps running meanwhile). With `with_header: true` it gets
#: `(header, request, response)`. With `deferred: true` it gets `(header, request)`, returns nothing,
#: and the answer goes out with `send_response(header, response)`.
pub class Service {
    pub let srv_type: any
    #: The fully qualified, remapped service name.
    pub let srv_name: str
    pub let qos: QoS
    pub let callback: any
    pub var group: any
    pub let node: any
    pub let with_header: bool
    pub let deferred: bool
    pub var request_sub: any
    pub var reply_pub: any
    pub var introspection: any
    pub var handled: int
    pub var closed: bool
    #: Added to a `WaitSet`: requests wait in the queue for `take_request()`.
    pub var waited: bool

    pub fn init(
        self,
        node: any,
        srv_type: any,
        name: str,
        callback: any,
        qos: QoS,
        group: any,
        with_header: bool = false,
        deferred: bool = false
    ) {
        _wire_types(node, name, srv_type.Event.TYPE_NAME, "service")
        self.node = node
        self.srv_type = srv_type
        self.srv_name = name
        self.qos = qos
        self.callback = callback
        self.group = group
        self.with_header = with_header
        self.deferred = deferred
        self.introspection = null
        self.handled = 0
        self.closed = false
        self.waited = false
        if endpoints_on(node.rt.domain.snapshot(), request_topic(name), "sub").filter(|e| e.get("remote") != true).len() >
            0 {
            node.get_logger().warn(
                f"service {name} already has a server; as in ROS every server answers each request and the client keeps the first reply"
            )
        }
        self.reply_pub = Publisher[any](
            node,
            srv_type.Event,
            reply_topic(name),
            qos,
            PublisherEventCallbacks()
        )
        self.request_sub = Subscription[any](
            node,
            srv_type.Event,
            request_topic(name),
            self.on_request,
            qos,
            SubscriptionEventCallbacks(),
            group: group
        )
        let read_request = _frame_reader(srv_type.Request)
        self.request_sub.framed = read_request
        self.request_sub.intercept = fn(entry: list[any]) -> bool {
            let raw = entry[2]
            if self.waited or entry[6] != 1 or not raw is bytes or raw.len() < 34 or raw[0] != 0xEE {
                return false
            }
            enter_callback()
            try {
                self.on_request(read_request(raw))
            } finally {
                exit_callback()
            }
            return true
        }
        _servers[self.request_sub.id] = self
        group.add(self.request_sub)
        node.rt.structure += 1
    }

    fn unpack(self, ev: any) -> any {
        let now = self.node.rt.domain.time.system_ns()
        if ev is _Direct {
            let header = RequestHeader(ev.client.gid, ev.seq, ev.sent_ns, now)
            header.reply_to = ev.client
            return (header, ev.request)
        }
        if ev is ServiceFrame { return (RequestHeader(ev.gid, ev.seq, ev.stamp, now), ev.body) }
        if ev.request.len() == 0 { return null }
        let info = ev.info
        let src = info.stamp.sec * 1_000_000_000 + info.stamp.nanosec
        return (RequestHeader(info.client_gid, info.sequence_number, src, now), ev.request[0])
    }

    #: Take the oldest queued request as `(header, request)`, or null (wait-set use: answer with
    #: `send_response(header, response)`).
    pub fn take_request(self) -> any {
        loop {
            let ev = self.request_sub.take()
            if ev == null { return null }
            let got = self.unpack(ev)
            if got != null {
                self.handled += 1
                return got
            }
        }
    }

    #: Handle one request event (the request subscription's callback).
    pub fn on_request(self, ev: any) -> void {
        if self.closed { return }
        let got = self.unpack(ev)
        if got == null { return }
        let (header, req) = got
        self.handled += 1
        if self.introspection != null {
            self.introspection.emit(
                ServiceEventInfo.REQUEST_RECEIVED,
                header.writer_guid,
                header.sequence_number,
                req,
                null
            )
        }
        if self.deferred {
            self.callback(header, req)
            return
        }
        let resp = self.srv_type.Response()
        let out = if self.with_header {
            self.callback(header, req, resp)
        } else {
            self.callback(req, resp)
        }
        if out is Future {
            let fut: Future = out
            fut.add_done_callback(fn(f: Future) -> void { _reply_later(self, header, f) })
        } elif out == null {
            throw TypeError(
                f"the callback of service {self.srv_name} returned null; return the response (or a Future of it), or create the service with deferred: true and call send_response"
            )
        } else {
            self.send_response(header, out)
        }
    }

    #: Answer the request `header` identifies (the deferred-response path).
    pub fn send_response(self, header: RequestHeader, response: any) -> void {
        if self.closed { throw RuntimeError(f"service {self.srv_name} was destroyed") }
        if not isinstance(response, self.srv_type.Response) {
            throw TypeError(
                f"service {self.srv_name} answers with {self.srv_type.Response.TYPE_NAME}, got {type_of(response)}"
            )
        }
        let direct = header.reply_to
        if direct == null {
            self.reply_pub.publish(
                ServiceFrame(
                    FRAME_REPLY,
                    header.writer_guid,
                    header.sequence_number,
                    self.node.rt.domain.time.system_ns(),
                    response
                )
            )
        }
        if self.introspection != null {
            self.introspection.emit(
                ServiceEventInfo.RESPONSE_SENT,
                header.writer_guid,
                header.sequence_number,
                null,
                response
            )
        }
        if direct != null and not direct.closed {
            direct.complete(header.sequence_number, response)
        }
    }

    #: Publish call events on `<service>/_service_event` (Jazzy's service introspection).
    pub fn configure_introspection(
        self,
        clock: Clock,
        qos: QoS,
        state: ServiceIntrospectionState
    ) -> void {
        self.introspection = _configure(
            self.node,
            self.srv_type,
            self.srv_name,
            self.introspection,
            clock,
            qos,
            state
        )
    }

    #: The service name (rclpy's `srv_name`).
    pub fn get_service_name(self) -> str { return self.srv_name }

    #: Remove the service from the graph.
    pub fn destroy(self) -> void {
        if self.closed { return }
        self.closed = true
        _servers.remove(self.request_sub.id)
        self.request_sub.destroy()
        self.reply_pub.destroy()
        if self.introspection != null { self.introspection.destroy() }
        self.group.remove(self.request_sub)
        self.node.rt.structure += 1
    }

    fn __repr__(self) -> str { return f"Service({self.srv_name}, {self.srv_type.TYPE_NAME})" }
}

fn _reply_later(service: Service, header: RequestHeader, f: Future) -> void {
    if f.cancelled() or service.closed { return }
    if f.exception() != null {
        service.node.get_logger().error(
            f"service {service.srv_name}: the response future failed: {f.exception()}; the client gets no reply"
        )
        return
    }
    service.send_response(header, f.result())
}

class _Pending {
    pub let future: Future
    pub let sent_ns: int
    pub var request: any

    pub fn init(self, future: Future, sent_ns: int, request: any) {
        self.future = future
        self.sent_ns = sent_ns
        self.request = request
    }
}

#: A service client. Create with `node.client(...)` or rclpy's `node.create_client(...)`.
#:
#: `call_async` returns a `Future` and never blocks. Requests sent before any server exists are held
#: and go out when one appears (ROS drops them); with KEEP_LAST at most `depth` requests are in
#: flight and later ones wait in the client, so a burst is never evicted from the server's queue. `call` blocks by spinning the node's executor and
#: raises `SyncCallError` when used from inside a callback, where it could only deadlock.
pub class Client {
    pub let srv_type: any
    pub let srv_name: str
    pub let qos: QoS
    pub var group: any
    pub let node: any
    #: The 16-byte gid that identifies this client in request headers.
    pub let gid: bytes
    pub var request_pub: any
    pub var reply_sub: any
    pub var introspection: any
    pub var pending: dict[int, any]
    pub var held: list[int]
    #: Sequence numbers sent and not answered yet (requests the server may still hold).
    pub var in_flight: dict[int, bool]
    pub var seq: int
    pub var closed: bool
    #: Added to a `WaitSet`: responses wait in the queue for `take_response()`.
    pub var waited: bool

    pub fn init(self, node: any, srv_type: any, name: str, qos: QoS, group: any) {
        _wire_types(node, name, srv_type.Event.TYPE_NAME, "client")
        self.node = node
        self.srv_type = srv_type
        self.srv_name = name
        self.qos = qos
        self.group = group
        self.introspection = null
        self.pending = {}
        self.held = []
        self.in_flight = {}
        self.seq = 0
        self.closed = false
        self.waited = false
        self.reply_sub = Subscription[any](
            node,
            srv_type.Event,
            reply_topic(name),
            self.on_reply,
            qos,
            SubscriptionEventCallbacks(),
            group: group
        )
        let read_reply = _frame_reader(srv_type.Response)
        self.reply_sub.framed = read_reply
        self.reply_sub.intercept = fn(entry: list[any]) -> bool {
            let raw = entry[2]
            if self.waited or entry[6] != 1 or not raw is bytes or raw.len() < 34 or raw[0] != 0xEE {
                return false
            }
            if raw.slice(18, 34) != self.gid {
                return true
            }
            let frame = read_reply(raw)
            self.complete(frame.seq, frame.body)
            return true
        }
        self.request_pub = Publisher[any](
            node,
            srv_type.Event,
            request_topic(name),
            qos,
            PublisherEventCallbacks(matched: self.on_server_matched)
        )
        self.gid = bytes(self.request_pub.gid)
        group.add(self.reply_sub)
        group.add(self.request_pub)
        node.rt.structure += 1
    }

    #: Send `request`; the returned future completes with the response. `callback(future)` runs
    #: when it does.
    pub fn call_async(self, request: any, callback: any = null) -> Future {
        if self.closed { throw RuntimeError(f"client of {self.srv_name} was destroyed") }
        if not isinstance(request, self.srv_type.Request) {
            throw TypeError(
                f"client of {self.srv_name} sends {self.srv_type.Request.TYPE_NAME}, got {type_of(request)}"
            )
        }
        self.seq += 1
        let seq = self.seq
        let now = self.node.rt.domain.time.system_ns()
        let f = Future()
        let p = _Pending(f, now, null)
        self.pending[seq] = p
        f.add_done_callback(fn(fu: Future) -> void { if fu.cancelled() { self.forget(seq) } })
        if callback != null { f.add_done_callback(callback) }
        if self.held.len() == 0 and self.has_room() {
            self.send(seq, now, request)
        } else {
            p.request = request
            self.held.push(seq)
        }
        if self.introspection != null {
            self.introspection.emit(ServiceEventInfo.REQUEST_SENT, self.gid, seq, request, null)
        }
        return f
    }

    #: Send `request` and wait for the response, spinning the node's executor meanwhile. Raises
    #: `ServiceTimeoutError` after `timeout_sec` and `SyncCallError` inside a callback.
    pub fn call(self, request: any, timeout_sec: any = null) -> any {
        if in_callback() {
            throw SyncCallError(
                f"client of {self.srv_name}: call() inside a callback would deadlock, because the reply is delivered by the executor running this callback. Use call_async(request).then(fn(response) ...) or add_done_callback, or move the caller to another isolate"
            )
        }
        let f = self.call_async(request)
        if not spin_node_until(self.node, f, timeout_sec) {
            self.remove_pending_request(f)
            if f.done() { return f.result() }
            throw ServiceTimeoutError(
                f"no reply from service {self.srv_name} within {timeout_sec} s"
            )
        }
        return f.result()
    }

    fn send(self, seq: int, sent_ns: int, request: any) -> void {
        self.in_flight[seq] = true
        let sub = if self.waited { null } else { self.request_pub.sole_local() }
        if sub != null {
            let server = _servers.get(sub.id)
            if server != null and id(server.request_sub) == id(sub) and not server.closed {
                self.request_pub.hand(sub, _Direct(self, seq, sent_ns, request))
                return
            }
        }
        self.request_pub.publish(ServiceFrame(FRAME_REQUEST, self.gid, seq, sent_ns, request))
    }

    #: Take the oldest queued response of this client as `(header, response)` (the header carries the
    #: sequence number `call_async` used), or null. Wait-set use; the futures stay as they are.
    pub fn take_response(self) -> any {
        loop {
            let ev = self.reply_sub.take()
            if ev == null { return null }
            if ev is ServiceFrame {
                if ev.gid == self.gid {
                    self.in_flight.remove(ev.seq)
                    return (RequestHeader(ev.gid, ev.seq, ev.stamp), ev.body)
                }
            } elif ev.info.client_gid == self.gid {
                let seq = ev.info.sequence_number
                self.in_flight.remove(seq)
                return (RequestHeader(self.gid, seq), if ev.response.len() > 0 {
                    ev.response[0]
                } else {
                    null
                })
            }
        }
    }

    #: Handle one reply event (the reply subscription's callback).
    pub fn on_reply(self, ev: any) -> void {
        if ev is ServiceFrame {
            if ev.gid == self.gid { self.complete(ev.seq, ev.body) }
            return
        }
        if ev.info.client_gid != self.gid { return }
        self.complete(ev.info.sequence_number, if ev.response.len() > 0 {
            ev.response[0]
        } else {
            null
        })
    }

    #: Complete request `seq` with `response` (a reply event's payload, or a server in this
    #: isolate answering directly).
    pub fn complete(self, seq: int, response: any) -> void {
        if self.in_flight.has(seq) {
            self.in_flight.remove(seq)
            if self.held.len() > 0 { self.flush() }
        }
        let p = self.pending.get(seq)
        if p == null { return }
        self.pending.remove(seq)
        if self.introspection != null {
            self.introspection.emit(
                ServiceEventInfo.RESPONSE_RECEIVED,
                self.gid,
                seq,
                null,
                response
            )
        }
        p.future.set_result(response)
    }

    #: Send requests held while no server existed (runs when the request publisher matches).
    pub fn on_server_matched(self, status: any) -> void { self.flush() }

    #: Send every held request if a server is matched now.
    pub fn flush(self) -> void {
        while self.held.len() > 0 and self.has_room() {
            let seq = self.held[0]
            self.held = self.held.slice(1, self.held.len())
            let p = self.pending.get(seq)
            if p == null or p.request == null { continue }
            let request = p.request
            p.request = null
            self.send(seq, p.sent_ns, request)
        }
    }

    #: Can one more request go out now? A server must be matched, and with KEEP_LAST at most
    #: `depth` requests are in flight, so a burst never overruns the server's request queue.
    pub fn has_room(self) -> bool {
        if self.request_pub.matched() == 0 and self.request_pub.get_subscription_count() == 0 {
            return false
        }
        if self.qos.history == History.KEEP_ALL or self.qos.depth <= 0 { return true }
        return self.in_flight.len() < self.qos.depth
    }

    #: Forget the request with sequence number `seq`.
    pub fn forget(self, seq: int) -> void {
        self.pending.remove(seq)
        self.held = self.held.filter(|s| s != seq)
        self.flush()
    }

    #: Is a server matched, so a request sent now is delivered?
    pub fn service_is_ready(self) -> bool {
        return not self.closed and self.request_pub.get_subscription_count() > 0
    }

    #: Wait until a server is available or `timeout_sec` passes (null waits forever). Blocks the
    #: isolate without running callbacks. Returns whether one is.
    pub fn wait_for_service(self, timeout_sec: any = null) -> bool {
        let time = self.node.rt.domain.time
        let limit = if timeout_sec == null { -1 } else { to_ns(timeout_sec) }
        let start = monotonic_ns()
        loop {
            let seen = self.node.get_graph_event()
            if self.service_is_ready() { return true }
            var step = 100_000_000
            if limit >= 0 {
                let left = limit - (monotonic_ns() - start)
                if left <= 0 { return false }
                step = min(step, left)
            }
            if not self.node.context.ok() { return false }
            self.node.wait_for_graph_change(seen, step / 1e9)
        }
    }

    #: Stop waiting for the response of `future`. Returns whether it was pending.
    pub fn remove_pending_request(self, future: Future) -> bool {
        for (seq, p) in self.pending.items() {
            if id(p.future) == id(future) {
                self.pending.remove(seq)
                self.held = self.held.filter(|s| s != seq)
                self.flush()
                return true
            }
        }
        return false
    }

    #: Forget every pending request; returns how many there were.
    pub fn prune_pending_requests(self) -> int {
        let n = self.pending.len()
        self.pending = {}
        self.held = []
        self.in_flight = {}
        return n
    }

    #: Forget requests sent before `time` (a `Time` or system nanoseconds); returns how many.
    pub fn prune_requests_older_than(self, time: any) -> int {
        let limit = if time is Time { time.nanoseconds } else { int(time) }
        var old: list[int] = []
        for (seq, p) in self.pending.items() { if p.sent_ns < limit { old.push(seq) } }
        for seq in old { self.forget(seq) }
        return old.len()
    }

    #: Requests sent and not answered yet.
    pub fn pending_count(self) -> int { return self.pending.len() }

    #: Publish call events on `<service>/_service_event` (Jazzy's service introspection).
    pub fn configure_introspection(
        self,
        clock: Clock,
        qos: QoS,
        state: ServiceIntrospectionState
    ) -> void {
        self.introspection = _configure(
            self.node,
            self.srv_type,
            self.srv_name,
            self.introspection,
            clock,
            qos,
            state
        )
    }

    #: The service name.
    pub fn get_service_name(self) -> str { return self.srv_name }

    #: Remove the client from the graph; pending futures stay incomplete.
    pub fn destroy(self) -> void {
        if self.closed { return }
        self.closed = true
        self.reply_sub.destroy()
        self.request_pub.destroy()
        if self.introspection != null { self.introspection.destroy() }
        self.group.remove(self.reply_sub)
        self.group.remove(self.request_pub)
        self.node.rt.structure += 1
    }

    fn __repr__(self) -> str { return f"Client({self.srv_name}, {self.srv_type.TYPE_NAME})" }
}
