#: gz-transport 13's wire protocol, so real `gz topic`, `gz service` and gz-transport nodes see a `GzBus`: UDP discovery
#: (`gz.msgs.Discovery`, wire version 10) and ZeroMQ's ZMTP 3 over TCP (PUB/SUB for topics, ROUTER for services).
from std.net import TcpListener, TcpStream, UdpSocket, WouldBlockError, NetError
from std.os import env as os_env
from std.time import monotonic_ns
from .gzmsgs import GzMsg, encode, decode
from .gzbus import GzBus

pub let WIRE_VERSION = 10
pub let DEFAULT_GROUP = "239.255.0.7"
pub let MSG_PORT = 10317
pub let SRV_PORT = 10318
pub let UNTHROTTLED = -1

fn _now() -> float { return float(monotonic_ns()) * 1e-9 }

#: A random gz-style UUID string.
pub fn new_uuid() -> str {
    let h = __prim__.bytes_random(16).hex()
    return h.slice(0, 8) +
        "-" +
        h.slice(8, 12) +
        "-" +
        h.slice(12, 16) +
        "-" +
        h.slice(16, 20) +
        "-" +
        h.slice(20, 32)
}

#: `@/partition@/topic` as gz-transport's `FullyQualifiedName` (topic already absolute).
pub fn qualify(partition: str, topic: str) -> str {
    var p = partition
    if p != "" and not p.starts_with("/") { p = "/" + p }
    if p.ends_with("/") { p = p.slice(0, p.len() - 1) }
    return "@" + p + "@" + topic
}

#: The partition and topic of a fully qualified name, or null.
pub fn unqualify(fqn: str) -> (str, str)? {
    if not fqn.starts_with("@") { return null }
    let last = fqn.rfind("@")
    if last <= 0 or last == fqn.len() - 1 { return null }
    var p = fqn.slice(1, last)
    if p.starts_with("/") { p = p.slice(1, p.len()) }
    return (p, fqn.slice(last + 1, fqn.len()))
}

fn _be64(n: int) -> list[int] {
    let out: list[int] = []
    for k in 0..8 { out.push(n >> 8 * (7 - k) & 255) }
    return out
}

#: ZMTP frame bytes for `body`: `more` sets the MORE flag, `command` the COMMAND flag.
pub fn zmtp_frame(body: bytes, more: bool = false, command: bool = false) -> bytes {
    var flags = 0
    if more { flags = flags | 1 }
    if command { flags = flags | 4 }
    let n = body.len()
    if n < 256 { return __prim__.bytes_join([bytes([flags, n]), body]) }
    return __prim__.bytes_join([bytes([flags | 2] + _be64(n)), body])
}

#: A ZMTP READY command with `props` (name to value).
pub fn zmtp_ready(props: list[(str, bytes)]) -> bytes {
    let parts: list[bytes] = [bytes([5]), bytes("READY")]
    for (name, value) in props {
        let n = value.len()
        parts.push(bytes([name.len()]))
        parts.push(bytes(name))
        parts.push(bytes([n >> 24 & 255, n >> 16 & 255, n >> 8 & 255, n & 255]))
        parts.push(value)
    }
    return zmtp_frame(__prim__.bytes_join(parts), command: true)
}

#: The 64-byte ZMTP 3.1 greeting with the NULL mechanism.
pub fn zmtp_greeting() -> bytes {
    let g: list[int] = [255, 0, 0, 0, 0, 0, 0, 0, 1, 127, 3, 1]
    for ch in bytes("NULL") { g.push(ch) }
    while g.len() < 64 { g.push(0) }
    return bytes(g)
}

#: The properties of a READY command body (after the name), keys lowercased.
pub fn ready_props(rest: bytes) -> dict[str, str] {
    let out: dict[str, str] = {}
    var p = 0
    while p + 1 <= rest.len() {
        let kl = rest[p]
        let key = rest.slice(p + 1, p + 1 + kl).decode()
        p += 1 + kl
        if p + 4 > rest.len() { break }
        let vl = rest[p] << 24 | rest[p + 1] << 16 | rest[p + 2] << 8 | rest[p + 3]
        out[key.lower()] = rest.slice(p + 4, p + 4 + vl).decode()
        p += 4 + vl
    }
    return out
}

#: The peer's ZMTP minor version and READY properties from the first bytes it sent (greeting then READY), or null.
pub fn zmtp_handshake(raw: bytes) -> (int, dict[str, str])? {
    if raw.len() < 66 or raw[0] != 255 or raw[9] != 127 { return null }
    let flags = raw[64]
    if flags & 4 == 0 { return null }
    let size = raw[65]
    if raw.len() < 66 + size { return null }
    let body = raw.slice(66, 66 + size)
    let nlen = body[0]
    if body.slice(1, 1 + nlen).decode() != "READY" { return null }
    return (raw[11], ready_props(body.slice(1 + nlen, body.len())))
}

#: One ZMTP connection: greeting and READY exchange, then multipart messages in and out (non-blocking).
pub class ZmtpConn {
    pub var stream: TcpStream
    pub var socket_type: str
    pub var identity: str
    pub var peer_type: str
    pub var peer_identity: str
    pub var peer_minor: int
    pub var ready: bool
    pub var closed: bool
    pub var subscriptions: list[bytes]
    pub var inbox: list[list[bytes]]
    pub var address: str
    pub var received: bytes
    var _in: bytes
    var _out: list[bytes]
    var _greeted: bool
    var _frames: list[bytes]
    var _pending: list[list[bytes]]

    pub fn init(self, stream: TcpStream, socket_type: str, identity: str = "", address: str = "") {
        self.stream = stream
        self.socket_type = socket_type
        self.identity = identity
        self.peer_type = ""
        self.peer_identity = ""
        self.peer_minor = 1
        self.ready = false
        self.closed = false
        self.subscriptions = []
        self.inbox = []
        self.address = address
        self.received = bytes([])
        self._in = bytes([])
        self._out = []
        self._greeted = false
        self._frames = []
        self._pending = []
        stream.set_nonblocking(true)
        try {
            stream.set_nodelay(true)
        } catch _e: OSError {
        }
        self._out.push(zmtp_greeting())
        let props: list[(str, bytes)] = [("Socket-Type", bytes(socket_type))]
        if socket_type == "ROUTER" or socket_type == "DEALER" {
            props.push(("Identity", bytes(identity)))
        }
        self._out.push(zmtp_ready(props))
    }

    #: Queue a multipart message (sent once the handshake is done).
    pub fn send(self, frames: list[bytes]) -> void {
        if self.closed { return }
        if not self.ready {
            self._pending.push(frames)
            return
        }
        self._queue(frames)
    }

    fn _queue(self, frames: list[bytes]) -> void {
        let parts: list[bytes] = []
        for (k, f) in frames.enumerate() { parts.push(zmtp_frame(f, more: k + 1 < frames.len())) }
        self._out.push(__prim__.bytes_join(parts))
    }

    #: Subscribe a SUB connection to `prefix`, in the form the peer's ZMTP revision expects.
    pub fn subscribe(self, prefix: bytes) -> void {
        if self.peer_minor >= 1 and self.ready {
            self._out.push(
                zmtp_frame(
                    __prim__.bytes_join([bytes([9]), bytes("SUBSCRIBE"), prefix]),
                    command: true
                )
            )
        } elif self.ready {
            self._queue([__prim__.bytes_join([bytes([1]), prefix])])
        } else {
            self._pending.push([bytes([0, 115, 117, 98]), prefix])
        }
    }

    #: True if a PUB connection's peer subscribed to a prefix of `topic`.
    pub fn wants(self, topic: bytes) -> bool {
        for s in self.subscriptions {
            if topic.starts_with(s) { return true }
        }
        return false
    }

    #: Write what is queued and read what arrived; complete messages go to `inbox`.
    pub fn pump(self) -> void {
        if self.closed { return }
        self._flush()
        var reads = 0
        while reads < 64 {
            reads += 1
            var got: bytes? = null
            try {
                got = self.stream.try_recv(262144, 0.0)
            } catch _e: OSError {
                self.closed = true
                return
            }
            if got is null { break }
            let data = got ?? bytes([])
            if data.len() == 0 {
                self.closed = true
                return
            }
            if self.received.len() < 256 {
                self.received = __prim__.bytes_join([self.received, data])
            }
            self._in = if self._in.len() == 0 {
                data
            } else {
                __prim__.bytes_join([self._in, data])
            }
        }
        self._parse()
        self._flush()
    }

    fn _flush(self) -> void {
        while self._out.len() > 0 {
            let chunk = self._out[0]
            var n = 0
            try {
                n = self.stream.send(chunk)
            } catch _e: WouldBlockError {
                return
            } catch _e: OSError {
                self.closed = true
                return
            }
            if n >= chunk.len() {
                let _a = self._out.remove_at(0)
            } else {
                self._out[0] = chunk.slice(n, chunk.len())
                return
            }
        }
    }

    fn _parse(self) -> void {
        var pos = 0
        let buf = self._in
        if not self._greeted {
            if buf.len() < 64 { return }
            self.peer_minor = buf[11]
            pos = 64
            self._greeted = true
        }
        while true {
            if pos + 2 > buf.len() { break }
            let flags = buf[pos]
            var size = 0
            var head = 2
            if flags & 2 != 0 {
                if pos + 9 > buf.len() { break }
                for k in 0..8 { size = size << 8 | buf[pos + 1 + k] }
                head = 9
            } else {
                size = buf[pos + 1]
            }
            if pos + head + size > buf.len() { break }
            let body = buf.slice(pos + head, pos + head + size)
            pos += head + size
            if flags & 4 != 0 {
                self._command(body)
                continue
            }
            self._frames.push(body)
            if flags & 1 == 0 {
                let msg = self._frames
                self._frames = []
                self._message(msg)
            }
        }
        self._in = if pos >= buf.len() { bytes([]) } else { buf.slice(pos, buf.len()) }
    }

    fn _command(self, body: bytes) -> void {
        if body.len() == 0 { return }
        let nlen = body[0]
        let name = body.slice(1, 1 + nlen).decode()
        let rest = body.slice(1 + nlen, body.len())
        if name == "READY" {
            let props = ready_props(rest)
            self.peer_type = props.get("socket-type") ?? ""
            self.peer_identity = props.get("identity") ?? ""
            self.ready = true
            let pend = self._pending
            self._pending = []
            for frames in pend {
                if frames.len() == 2 and frames[0] == bytes([0, 115, 117, 98]) {
                    self.subscribe(frames[1])
                } else {
                    self._queue(frames)
                }
            }
        } elif name == "SUBSCRIBE" {
            if not self.subscriptions.contains(rest) { self.subscriptions.push(rest) }
        } elif name == "CANCEL" {
            self.subscriptions = self.subscriptions.filter(|s| s != rest)
        }
    }

    fn _message(self, frames: list[bytes]) -> void {
        if self.socket_type == "PUB" and frames.len() == 1 and frames[0].len() > 0 {
            let f = frames[0]
            let topic = f.slice(1, f.len())
            if f[0] == 1 {
                if not self.subscriptions.contains(topic) { self.subscriptions.push(topic) }
            } elif f[0] == 0 {
                self.subscriptions = self.subscriptions.filter(|s| s != topic)
            }
            return
        }
        self.inbox.push(frames)
    }

    pub fn close(self) -> void {
        if not self.closed {
            self.closed = true
            try {
                self.stream.close()
            } catch _e: OSError {
            }
        }
    }
}

fn _split_endpoint(addr: str) -> (str, int) {
    let a = if addr.starts_with("tcp://") { addr.slice(6, addr.len()) } else { addr }
    let c = a.rfind(":")
    return (a.slice(0, c), a.slice(c + 1, a.len()).to_int() ?? 0)
}

#: A publisher known through discovery.
pub class RemotePub {
    pub var topic: str
    pub var address: str
    pub var process: str
    pub var node: str
    pub var type_name: str
    pub var req_type: str
    pub var rep_type: str
    pub var socket_id: str

    pub fn init(self, d: GzMsg) {
        let p = d.get("pub")
        self.topic = p.get("topic")
        self.address = p.get("address")
        self.process = p.get("process_uuid")
        self.node = p.get("node_uuid")
        self.type_name = p.get("msg_pub").get("msg_type")
        self.req_type = p.get("srv_pub").get("request_type")
        self.rep_type = p.get("srv_pub").get("response_type")
        self.socket_id = p.get("srv_pub").get("socket_id")
    }
}

class _Discovery {
    pub var sock: UdpSocket
    pub var port: int
    pub var relays: list[str]

    pub fn init(self, sock: UdpSocket, port: int) {
        self.sock = sock
        self.port = port
        self.relays = []
    }
}

#: The wire side of a `GzBus`. Attach with `GzWire(bus)`, then call `poll()` often (the server loop does).
pub class GzWire {
    pub var bus: GzBus
    pub var host: str
    pub var group: str
    pub var process_uuid: str
    pub var node_uuid: str
    pub var replier_id: str
    pub var response_id: str
    pub var pub_address: str
    pub var replier_address: str
    pub var response_address: str
    pub var remote_pubs: dict[str, list[RemotePub]]
    pub var remote_srvs: dict[str, list[RemotePub]]
    pub var remote_subs: dict[str, list[str]]
    pub var remote_subscribed: dict[str, list[str]]
    pub var heartbeat: float
    pub var captured: list[bytes]
    pub var connections: list[(str, ZmtpConn)]
    pub var capture: bool
    var _pub_listen: TcpListener
    var _rep_listen: TcpListener
    var _resp_listen: TcpListener
    var _pub_conns: list[ZmtpConn]
    var _rep_conns: list[ZmtpConn]
    var _reply_out: dict[str, ZmtpConn]
    var _sub_conns: dict[str, ZmtpConn]
    var _req_out: dict[str, ZmtpConn]
    var _resp_conns: list[ZmtpConn]
    var _subscribed: dict[str, list[str]]
    var _local_srvs: dict[str, (str, str)]
    var _disc: _Discovery
    var _srv_disc: _Discovery
    var _next_beat: float
    var _activity: dict[str, float]
    var _responses: dict[str, (bytes, bool)]

    #: Bind data sockets on `host` (`GZ_IP`, default 127.0.0.1) and the discovery ports on the multicast group.
    pub fn init(self, bus: GzBus, host: str? = null) {
        self.bus = bus
        let env_ip = os_env("GZ_IP") ?? "127.0.0.1"
        self.host = host ?? env_ip
        if self.host == "" { self.host = "127.0.0.1" }
        self.group = os_env("GZ_DISCOVERY_MULTICAST_IP") ?? DEFAULT_GROUP
        self.process_uuid = new_uuid()
        self.node_uuid = new_uuid()
        self.replier_id = new_uuid()
        self.response_id = new_uuid()
        self.remote_pubs = {}
        self.remote_srvs = {}
        self.remote_subs = {}
        self.remote_subscribed = {}
        self.heartbeat = 1.0
        self.captured = []
        self.connections = []
        self.capture = false
        self._pub_listen = TcpListener.bind(self.host, 0)
        self._rep_listen = TcpListener.bind(self.host, 0)
        self._resp_listen = TcpListener.bind(self.host, 0)
        self.pub_address = f"tcp://{self.host}:{self._pub_listen.local_addr()[1]}"
        self.replier_address = f"tcp://{self.host}:{self._rep_listen.local_addr()[1]}"
        self.response_address = f"tcp://{self.host}:{self._resp_listen.local_addr()[1]}"
        self._pub_conns = []
        self._rep_conns = []
        self._reply_out = {}
        self._sub_conns = {}
        self._req_out = {}
        self._resp_conns = []
        self._subscribed = {}
        self._local_srvs = {}
        let msg_port = (os_env("GZ_DISCOVERY_MSG_PORT") ?? "").to_int() ?? MSG_PORT
        let srv_port = (os_env("GZ_DISCOVERY_SRV_PORT") ?? "").to_int() ?? SRV_PORT
        self._disc = _Discovery(self._udp(msg_port), msg_port)
        self._srv_disc = _Discovery(self._udp(srv_port), srv_port)
        for r in (os_env("GZ_RELAY") ?? "").split(":") {
            if r != "" {
                self._disc.relays.push(r)
                self._srv_disc.relays.push(r)
            }
        }
        self._next_beat = 0.0
        self._activity = {}
        self._responses = {}
        bus.link = self
        for (t, td) in bus.topics.items() { self.on_advertise(t, td.type_name) }
        for (t, sd) in bus.services.items() {
            self.on_advertise_service(t, sd.req_type, sd.rep_type)
        }
        for t in bus.subs.keys() { self.on_subscribe(t) }
    }

    fn _udp(self, port: int) -> UdpSocket {
        let s = UdpSocket()
        s.set_reuse_addr(true)
        s.set_reuse_port(true)
        s.bind("", port)
        s.join_multicast(self.group, self.host)
        s.set_multicast_interface(self.host)
        s.set_multicast_ttl(1)
        s.set_multicast_loop(true)
        s.set_nonblocking(true)
        return s
    }

    fn _disc_msg(self, kind: str) -> GzMsg {
        let d = GzMsg("gz.msgs.Discovery")
        let _v = d.set("version", WIRE_VERSION)
        let _p = d.set("process_uuid", self.process_uuid)
        let _t = d.set("type", kind)
        return d
    }

    fn _send_disc(self, disc: _Discovery, d: GzMsg) -> void {
        let body = encode(d)
        let n = body.len()
        let pkt = __prim__.bytes_join([bytes([n & 255, n >> 8 & 255]), body])
        try {
            let _s = disc.sock.send_to(pkt, self.group, disc.port)
        } catch _e: OSError {
        }
        if disc.relays.len() > 0 {
            let _f = d.msg("flags").set("relay", true)
            let body2 = encode(d)
            let n2 = body2.len()
            let pkt2 = __prim__.bytes_join([bytes([n2 & 255, n2 >> 8 & 255]), body2])
            for r in disc.relays {
                try {
                    let _s = disc.sock.send_to(pkt2, r, disc.port)
                } catch _e: OSError {
                }
            }
        }
    }

    fn _advert(self, topic: str, type_name: str) -> GzMsg {
        let d = self._disc_msg("ADVERTISE")
        let p = d.msg("pub")
        let _a = p.set("topic", qualify(self.bus.partition, topic))
        let _b = p.set("address", self.pub_address)
        let _c = p.set("process_uuid", self.process_uuid)
        let _d = p.set("node_uuid", self.node_uuid)
        let _e = p.set("scope", "ALL")
        let mp = p.msg("msg_pub")
        let _f = mp.set("ctrl", "")
        let _g = mp.set("msg_type", type_name)
        let _h = mp.set("throttled", false)
        let _i = mp.set("msgs_per_sec", UNTHROTTLED)
        return d
    }

    fn _srv_advert(self, name: str, req: str, rep: str, kind: str = "ADVERTISE") -> GzMsg {
        let d = self._disc_msg(kind)
        let p = d.msg("pub")
        let _a = p.set("topic", qualify(self.bus.partition, name))
        let _b = p.set("address", self.replier_address)
        let _c = p.set("process_uuid", self.process_uuid)
        let _d = p.set("node_uuid", self.node_uuid)
        let _e = p.set("scope", "ALL")
        let sp = p.msg("srv_pub")
        let _f = sp.set("socket_id", self.replier_id)
        let _g = sp.set("request_type", req)
        let _h = sp.set("response_type", rep)
        return d
    }

    pub fn on_advertise(self, topic: str, type_name: str) -> void {
        self._send_disc(self._disc, self._advert(topic, type_name))
    }

    pub fn on_advertise_service(self, name: str, req: str, rep: str) -> void {
        self._local_srvs[name] = (req, rep)
        self._send_disc(self._srv_disc, self._srv_advert(name, req, rep))
    }

    pub fn on_subscribe(self, topic: str) -> void {
        let d = self._disc_msg("SUBSCRIBE")
        let _t = d.msg("sub").set("topic", qualify(self.bus.partition, topic))
        self._send_disc(self._disc, d)
        self._connect_remote(topic)
    }

    #: Send `msg` on `topic` to every remote subscriber whose ZMQ subscription matches.
    pub fn on_publish(self, topic: str, msg: GzMsg) -> void {
        if self._pub_conns.len() == 0 { return }
        let fqn = bytes(qualify(self.bus.partition, topic))
        var data: bytes? = null
        for c in self._pub_conns {
            if not c.ready or not c.wants(fqn) { continue }
            if data is null { data = encode(msg) }
            c.send([fqn, bytes(self.pub_address), data ?? bytes([]), bytes(msg.type_name)])
            c.pump()
        }
    }

    pub fn has_remote_subscribers(self, topic: str) -> bool {
        let fqn = bytes(qualify(self.bus.partition, topic))
        for c in self._pub_conns {
            if c.wants(fqn) { return true }
        }
        return false
    }

    pub fn remote_topics(self) -> list[str] {
        let out: list[str] = []
        for k in self.remote_pubs.keys() + self.remote_subscribed.keys() {
            let u = unqualify(k)
            if u is not null {
                let (p, t) = u ?? ("", "")
                if (p == self.bus.partition.strip("/") or p == self.bus.partition) and
                    not out.contains(t) {
                    out.push(t)
                }
            }
        }
        return out
    }

    pub fn remote_services(self) -> list[str] {
        let out: list[str] = []
        for k in self.remote_srvs.keys() {
            let u = unqualify(k)
            if u is not null {
                let (p, t) = u ?? ("", "")
                if p == self.bus.partition.strip("/") or p == self.bus.partition { out.push(t) }
            }
        }
        return out
    }

    fn _connect_remote(self, topic: str) -> void {
        if not self.bus.subs.has(topic) { return }
        let fqn = qualify(self.bus.partition, topic)
        for rp in self.remote_pubs.get(fqn) ?? [] {
            if rp.process == self.process_uuid { continue }
            var c = self._sub_conns.get(rp.address)
            if c is null or (c ?? (throw RuntimeError("unreachable"))).closed {
                let (h, port) = _split_endpoint(rp.address)
                try {
                    let made = ZmtpConn(TcpStream.connect(h, port, 1.0), "SUB", "", rp.address)
                    self._sub_conns[rp.address] = made
                    c = made
                } catch _e: OSError {
                    continue
                }
            }
            let conn = c ?? (throw RuntimeError("unreachable"))
            let done = self._subscribed.get(rp.address) ?? []
            if done.contains(fqn) { continue }
            done.push(fqn)
            self._subscribed[rp.address] = done
            conn.subscribe(bytes(fqn))
            let d = self._disc_msg("NEW_CONNECTION")
            let p = d.msg("pub")
            let _a = p.set("topic", fqn)
            let _b = p.set("address", rp.address)
            let _c = p.set("process_uuid", self.process_uuid)
            let _d = p.set("node_uuid", self.node_uuid)
            let _e = p.set("scope", "ALL")
            let mp = p.msg("msg_pub")
            let _f = mp.set("ctrl", rp.process)
            let _g = mp.set("msg_type", rp.type_name)
            let _h = mp.set("msgs_per_sec", UNTHROTTLED)
            self._send_disc(self._disc, d)
        }
    }

    fn _on_discovery(self, disc: _Discovery, raw: bytes, from_ip: str, services: bool) -> void {
        if raw.len() < 2 { return }
        let n = raw[0] | raw[1] << 8
        if n + 2 != raw.len() { return }
        var d: GzMsg? = null
        try {
            d = decode("gz.msgs.Discovery", raw.slice(2, raw.len()))
        } catch _e: ValueError {
            return
        }
        let m = d ?? GzMsg("gz.msgs.Discovery")
        if m.get("version") != WIRE_VERSION { return }
        let proc: str = m.get("process_uuid")
        if proc == self.process_uuid { return }
        if m.has("flags") and m.get("flags").get("relay") == true {
            if not disc.relays.contains(from_ip) { disc.relays.push(from_ip) }
        }
        self._activity[proc] = _now()
        let kind: int = m.get("type")
        let book = if services { self.remote_srvs } else { self.remote_pubs }
        if kind == 1 {
            let rp = RemotePub(m)
            let l = book.get(rp.topic) ?? []
            var known = false
            for x in l {
                if x.process == rp.process and x.node == rp.node and x.address == rp.address {
                    known = true
                }
            }
            if not known {
                l.push(rp)
                book[rp.topic] = l
                if not services {
                    let u = unqualify(rp.topic)
                    if u is not null { self._connect_remote((u ?? ("", ""))[1]) }
                }
            }
        } elif kind == 2 {
            let fqn: str = m.get("sub").get("topic")
            let u = unqualify(fqn)
            if u is null { return }
            let (_p, topic) = u ?? ("", "")
            if fqn != qualify(self.bus.partition, topic) { return }
            if services {
                let s = self._local_srvs.get(topic)
                if s is not null {
                    let (rq, rp) = s ?? ("", "")
                    self._send_disc(self._srv_disc, self._srv_advert(topic, rq, rp))
                }
            } else {
                let td = self.bus.topics.get(topic)
                if td is not null {
                    self.on_advertise(topic, (td ?? (throw RuntimeError("unreachable"))).type_name)
                }
            }
        } elif kind == 3 {
            let rp = RemotePub(m)
            book[rp.topic] = (book.get(rp.topic) ?? []).filter(
                |x| not (x.process == rp.process and x.node == rp.node)
            )
        } elif kind == 5 {
            self._forget(proc)
        } elif kind == 6 {
            let p = m.get("pub")
            if p.get("msg_pub").get("ctrl") == self.process_uuid {
                let t: str = p.get("topic")
                let l = self.remote_subs.get(t) ?? []
                let who: str = p.get("process_uuid") + "/" + p.get("node_uuid")
                if not l.contains(who) { l.push(who) }
                self.remote_subs[t] = l
            }
        } elif kind == 8 {
            if not services { self._subscribers_rep() }
        } elif kind == 9 {
            let p = m.get("pub")
            let t: str = p.get("topic")
            let l = self.remote_subscribed.get(t) ?? []
            if not l.contains(proc) { l.push(proc) }
            self.remote_subscribed[t] = l
        } elif kind == 7 {
            let p = m.get("pub")
            let t: str = p.get("topic")
            let who: str = p.get("process_uuid") + "/" + p.get("node_uuid")
            self.remote_subs[t] = (self.remote_subs.get(t) ?? []).filter(|x| x != who)
        }
    }

    fn _subscribers_rep(self) -> void {
        for t in self.bus.subs.keys() {
            let subs = self.bus.subs[t]
            if subs.len() == 0 { continue }
            let ty = if subs[0].type_name == "" {
                "google.protobuf.Message"
            } else {
                subs[0].type_name
            }
            let d = self._disc_msg("SUBSCRIBERS_REP")
            let p = d.msg("pub")
            let _a = p.set("topic", qualify(self.bus.partition, t))
            let _b = p.set("address", self.pub_address)
            let _c = p.set("process_uuid", self.process_uuid)
            let _d = p.set("node_uuid", self.node_uuid)
            let _e = p.set("scope", "ALL")
            let mp = p.msg("msg_pub")
            let _f = mp.set("ctrl", "")
            let _g = mp.set("msg_type", ty)
            let _h = mp.set("throttled", false)
            let _i = mp.set("msgs_per_sec", UNTHROTTLED)
            self._send_disc(self._disc, d)
        }
    }

    fn _forget(self, proc: str) -> void {
        for k in self.remote_pubs.keys() {
            self.remote_pubs[k] = self.remote_pubs[k].filter(|x| x.process != proc)
        }
        for k in self.remote_srvs.keys() {
            self.remote_srvs[k] = self.remote_srvs[k].filter(|x| x.process != proc)
        }
        if self._activity.has(proc) { self._activity.remove(proc) }
    }

    fn _beat(self) -> void {
        self._send_disc(self._disc, self._disc_msg("HEARTBEAT"))
        self._send_disc(self._srv_disc, self._disc_msg("HEARTBEAT"))
        for t in self.bus.topics.keys() { self.on_advertise(t, self.bus.topics[t].type_name) }
        for t in self._local_srvs.keys() {
            let s = self._local_srvs[t]
            let (rq, rp) = s
            self._send_disc(self._srv_disc, self._srv_advert(t, rq, rp))
        }
        let now = _now()
        for proc in self._activity.keys() {
            if now - self._activity[proc] > 3.0 { self._forget(proc) }
        }
    }

    fn _read_disc(self, disc: _Discovery, services: bool) -> void {
        for _k in 0..64 {
            var got: (bytes, str, int)? = null
            try {
                got = disc.sock.try_recv_from(65535, 0.0)
            } catch _e: OSError {
                return
            }
            if got is null { return }
            let (raw, ip, _port) = got ?? (bytes([]), "", 0)
            if self.capture and
                self.captured.len() < 200 and
                raw.find(bytes("@/" + self.bus.partition + "@")) >= 0 {
                self.captured.push(raw)
            }
            self._on_discovery(disc, raw, ip, services)
        }
    }

    fn _accept(self, l: TcpListener, kind: str, identity: str, into: list[ZmtpConn]) -> void {
        for _k in 0..16 {
            var s: TcpStream? = null
            try {
                s = l.try_accept(0.0)
            } catch _e: OSError {
                return
            }
            if s is null { return }
            let c = ZmtpConn(s ?? (throw RuntimeError("unreachable")), kind, identity)
            into.push(c)
            if self.capture and self.connections.len() < 64 { self.connections.push((kind, c)) }
        }
    }

    #: Do the network work that is due: discovery, accepts, reads, writes, incoming messages and requests.
    pub fn poll(self) -> void {
        let now = _now()
        if now >= self._next_beat {
            self._next_beat = now + self.heartbeat
            self._beat()
        }
        self._read_disc(self._disc, false)
        self._read_disc(self._srv_disc, true)
        self._accept(self._pub_listen, "PUB", "", self._pub_conns)
        self._accept(self._rep_listen, "ROUTER", self.replier_id, self._rep_conns)
        self._accept(self._resp_listen, "ROUTER", self.response_id, self._resp_conns)
        for c in self._pub_conns { c.pump() }
        self._pub_conns = self._pub_conns.filter(|c| not c.closed)
        for addr in self._sub_conns.keys() {
            let c = self._sub_conns[addr]
            c.pump()
            let inbox = c.inbox
            c.inbox = []
            for frames in inbox {
                if frames.len() < 4 { continue }
                let u = unqualify(frames[0].decode())
                if u is null { continue }
                let (_p, topic) = u ?? ("", "")
                self.bus.deliver_raw(topic, frames[3].decode(), frames[2])
            }
            c.inbox = []
        }
        for c in self._rep_conns[:] {
            c.pump()
            let inbox = c.inbox
            c.inbox = []
            for frames in inbox { self._serve(frames) }
        }
        self._rep_conns = self._rep_conns.filter(|c| not c.closed)
        for a in self._reply_out.keys() { self._reply_out[a].pump() }
        for a in self._req_out.keys() { self._req_out[a].pump() }
        for c in self._resp_conns {
            c.pump()
            for frames in c.inbox {
                if frames.len() >= 5 {
                    self._responses[frames[2].decode()] = (frames[3], frames[4].decode() == "1")
                }
            }
            c.inbox = []
        }
    }

    fn _serve(self, frames: list[bytes]) -> void {
        if frames.len() < 8 { return }
        let topic = frames[0].decode()
        let sender = frames[1].decode()
        let node = frames[3]
        let req_uuid = frames[4]
        let req_type = frames[6].decode()
        let rep_type = frames[7].decode()
        let u = unqualify(topic)
        if u is null { return }
        let (_p, name) = u ?? ("", "")
        let sd = self.bus.services.get(name)
        if sd is null { return }
        let s = sd ?? (throw RuntimeError("unreachable"))
        if s.req_type != req_type or s.rep_type != rep_type { return }
        var rep: GzMsg? = null
        try {
            rep = s.handler(decode(req_type, frames[5]))
        } catch _e {
            rep = null
        }
        if rep_type == "gz.msgs.Empty" { return }
        var out = self._reply_out.get(sender)
        if out is null or (out ?? (throw RuntimeError("unreachable"))).closed {
            let (h, port) = _split_endpoint(sender)
            try {
                let made = ZmtpConn(
                    TcpStream.connect(h, port, 1.0),
                    "ROUTER",
                    self.replier_id,
                    sender
                )
                self._reply_out[sender] = made
                out = made
            } catch _e: OSError {
                return
            }
        }
        let body = if rep is null { bytes([]) } else { encode(rep ?? GzMsg(rep_type)) }
        let conn = out ?? (throw RuntimeError("unreachable"))
        conn.send([bytes(topic), node, req_uuid, body, bytes(if rep is null { "0" } else { "1" })])
        conn.pump()
    }

    #: Call remote service `name`; the response or null on failure or `timeout` seconds.
    pub fn request(self, name: str, req: GzMsg, rep_type: str, timeout: float) -> GzMsg? {
        let deadline = _now() + timeout
        let fqn = qualify(self.bus.partition, name)
        var target: RemotePub? = null
        while target is null and _now() < deadline {
            for rp in self.remote_srvs.get(fqn) ?? [] {
                if rp.req_type == req.type_name and rp.rep_type == rep_type { target = rp }
            }
            if target is null {
                self.poll()
                let _w = __prim__.time_sleep_until_ns(monotonic_ns() + 2000000)
            }
        }
        if target is null { return null }
        let t = target ?? (throw RuntimeError("unreachable"))
        var c = self._req_out.get(t.address)
        if c is null or (c ?? (throw RuntimeError("unreachable"))).closed {
            let (h, port) = _split_endpoint(t.address)
            try {
                let made = ZmtpConn(TcpStream.connect(h, port, 1.0), "ROUTER", "", t.address)
                self._req_out[t.address] = made
                c = made
            } catch _e: OSError {
                return null
            }
        }
        let conn = c ?? (throw RuntimeError("unreachable"))
        let req_uuid = new_uuid()
        conn.send(
            [
                bytes(fqn),
                bytes(self.response_address),
                bytes(self.response_id),
                bytes(self.node_uuid),
                bytes(req_uuid),
                encode(req),
                bytes(req.type_name),
                bytes(rep_type),
            ]
        )
        while _now() < deadline {
            self.poll()
            let r = self._responses.get(req_uuid)
            if r is not null {
                self._responses.remove(req_uuid)
                let (body, ok) = r ?? (bytes([]), false)
                if not ok { return null }
                return decode(rep_type, body)
            }
            let _w = __prim__.time_sleep_until_ns(monotonic_ns() + 1000000)
        }
        return null
    }

    #: One line per data connection: kind, peer type, readiness, ZMTP minor and subscriptions.
    pub fn describe(self) -> list[str] {
        let out: list[str] = []
        for c in self._pub_conns {
            out.push(
                f"pub-in peer={c.peer_type} ready={c.ready} minor={c.peer_minor} closed={c.closed} subs={c.subscriptions}"
            )
        }
        for (a, c) in self._sub_conns.items() {
            out.push(f"sub-out {a} peer={c.peer_type} ready={c.ready} minor={c.peer_minor}")
        }
        for c in self._rep_conns {
            out.push(f"rep-in peer={c.peer_type} ready={c.ready} id={c.peer_identity}")
        }
        for (a, c) in self._reply_out.items() { out.push(f"reply-out {a} ready={c.ready}") }
        for c in self._resp_conns {
            out.push(
                f"resp-in peer={c.peer_type} ready={c.ready} id={c.peer_identity} closed={c.closed}"
            )
        }
        for (a, c) in self._req_out.items() {
            out.push(
                f"req-out {a} peer={c.peer_type} ready={c.ready} minor={c.peer_minor} closed={c.closed}"
            )
        }
        out.push(f"responses {self._responses.keys()}")
        return out
    }

    #: The first bytes each peer sent on accepted connections (kept while `capture` is on), with this side's socket type.
    pub fn peer_handshakes(self) -> list[(str, bytes)] {
        let out: list[(str, bytes)] = []
        for (kind, c) in self.connections { out.push((kind, c.received)) }
        return out
    }

    #: Poll for `seconds` (for tools without a server loop).
    pub fn spin(self, seconds: float) -> void {
        let end = _now() + seconds
        while _now() < end {
            self.poll()
            let _w = __prim__.time_sleep_until_ns(monotonic_ns() + 1000000)
        }
    }

    #: Say BYE and close every socket.
    pub fn close(self) -> void {
        self._send_disc(self._disc, self._disc_msg("BYE"))
        self._send_disc(self._srv_disc, self._disc_msg("BYE"))
        for c in self._pub_conns + self._rep_conns + self._resp_conns { c.close() }
        for (_a, c) in self._sub_conns.items() { c.close() }
        for (_a, c) in self._reply_out.items() { c.close() }
        for (_a, c) in self._req_out.items() { c.close() }
        for l in [self._pub_listen, self._rep_listen, self._resp_listen] { l.close() }
        self._disc.sock.close()
        self._srv_disc.sock.close()
        if self.bus.link == self { self.bus.link = null }
    }
}
