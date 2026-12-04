#: Network configuration (ROS_AUTOMATIC_DISCOVERY_RANGE, ROS_STATIC_PEERS, JAIROS_NET...), the state
#: a process shares with its network isolate, and the publishing side of network links.
from std.isolate import Atomic, Channel, Policy
from std.net import UdpSocket, resolve
from std.os import env
from std.time import monotonic_ns, sleep_until_ns
from .security.guard import seal_payload
from .netsec import control_keys, net_label
from .jaiwire import Batch, data_frame, fits_one, mtu_for, send_fragments, is_loopback, is_ipv6, ACK_REQ, MAGIC, VERSION

#: Network isolate command: open a stream to a subscription in another host.
pub const CMD_OPEN: int = 1
#: Network isolate command: close a stream.
pub const CMD_CLOSE: int = 2
#: Network isolate command: a published sample for one or more streams.
pub const CMD_SAMPLE: int = 3
#: Network isolate command: a datagram the publishing isolate could not send now.
pub const CMD_RAW: int = 4
#: Network isolate command: ring runtime slot `c[2]` when its receive socket `c[1]` becomes readable
#: while the isolate sleeps (the isolate arms the socket in the shared poller before it sleeps).
pub const CMD_RX: int = 5
#: Multicast group jaiROS scouts on.
pub const DEFAULT_GROUP: str = "239.255.74.82"
#: First discovery port; domain `d` uses `BASE_PORT + 2 * d` (unicast) and the next one (multicast).
pub const BASE_PORT: int = 7700

const PUSH_OK: int = 0
const PUSH_FULL: int = 2

#: How this process takes part in the network: the interface address it binds (never the
#: wildcard), the discovery port, static peers, multicast scouting, datagram size and the lease
#: after which a silent host's endpoints are dropped.
pub class NetConfig {
    pub var address: str
    pub var port: int
    pub var peers: list[(str, int)]
    pub var multicast: bool
    pub var group: str
    #: The multicast scouting port (0: the discovery port plus one).
    pub var scout_port: int
    pub var mtu: int
    #: Ceiling of the paced send rate towards one remote process, in Mbit/s (fragments of large
    #: samples and repairs; lowered on loss and raised again while acknacks come back clean).
    pub var rate_mbps: int
    pub var lease_ms: int
    #: The host registry tag (several simulated hosts on one machine), or "".
    pub var tag: str
    #: Test fault injection on received datagrams (`JAIROS_NET_FAULT=drop=10,reorder=10,max=1300`:
    #: percent dropped, percent held back behind the next one, larger datagrams dropped). While
    #: set, loopback peers are treated like remote ones (paced, normal datagram size).
    pub var fault: str

    #: `address` is the IPv4 address of the interface to use ("" picks the one that routes to the
    #: first peer). `port` 0 means the domain's default discovery port.
    pub fn init(
        self,
        address: str = "",
        port: int = 0,
        peers: list[str] = [],
        multicast: bool = false,
        mtu: int = 1200,
        lease_ms: int = 5000,
        tag: str = ""
    ) {
        self.address = address
        self.port = port
        self.peers = []
        for p in peers { self.peers.push(parse_peer(p, 0)) }
        self.multicast = multicast
        self.group = DEFAULT_GROUP
        self.scout_port = 0
        self.mtu = mtu
        self.rate_mbps = 200
        self.lease_ms = lease_ms
        self.tag = tag
        self.fault = ""
    }

    #: Fill defaults that depend on the domain: the discovery port, peer ports and the address.
    pub fn resolve_for(self, domain_id: int) -> NetConfig {
        if self.port == 0 { self.port = BASE_PORT + 2 * domain_id }
        if self.scout_port == 0 { self.scout_port = self.port + 1 }
        var fixed: list[(str, int)] = []
        let six = is_ipv6(self.address)
        for (h, p) in self.peers {
            fixed.push((_ip_of(h, six), if p == 0 { self.port } else { p }))
        }
        self.peers = fixed
        if self.address == "" or self.address == "auto" {
            if self.peers.len() > 0 and is_ipv6(self.peers[0][0]) { self.multicast = false }
            if self.peers.len() == 0 {
                throw ValueError(
                    "jaiROS networking needs an interface address (JAIROS_NET=<ipv4>) or static peers"
                )
            }
            self.address = route_to(self.peers[0][0])
        }
        return self
    }

    fn __repr__(self) -> str {
        return f"NetConfig({self.address}:{self.port}, peers={self.peers}, multicast={self.multicast}, mtu={self.mtu}, lease={self.lease_ms} ms)"
    }
}

#: `host`, `host:port`, an IPv6 address, or `[ipv6]:port` as `(host, port)`, with `default_port`
#: when none is given.
pub fn parse_peer(text: str, default_port: int) -> (str, int) {
    let t = text.strip()
    if t.starts_with("[") {
        let close = t.find("]")
        if close > 0 {
            let rest = t.slice(close + 1, t.len())
            let port = if rest.starts_with(":") {
                rest.slice(1, rest.len()).to_int() ?? default_port
            } else {
                default_port
            }
            return (t.slice(1, close), port)
        }
    }
    let colon = t.rfind(":")
    if colon > 0 and t.find(":") == colon {
        return (t.slice(0, colon), t.slice(colon + 1, t.len()).to_int() ?? default_port)
    }
    return (t, default_port)
}

fn _ip_of(host: str, six: bool) -> str {
    let family = if six { 6 } else { 4 }
    for (f, ip, _port) in resolve(host, 0, family) {
        if f == family { return ip }
    }
    return host
}

#: The local IPv4 address the kernel picks to reach `ip` (a connected UDP socket; nothing is sent).
pub fn route_to(ip: str) -> str {
    let s = UdpSocket(is_ipv6(ip))
    try {
        s.connect(ip, 9)
        return s.local_addr()[0]
    } finally {
        s.close()
    }
}

fn _split_peers(text: str) -> list[str] {
    var out: list[str] = []
    for part in text.replace(";", ",").split(",") {
        if part.strip() != "" { out.push(part.strip()) }
    }
    return out
}

#: The network configuration from the environment, or null when this process stays off the
#: network. Networking starts only when asked: `JAIROS_NET=<ipv4|auto>`, or static peers in
#: `JAIROS_PEERS` / `ROS_STATIC_PEERS` (comma or semicolon separated, `host[:port]`).
#: `ROS_AUTOMATIC_DISCOVERY_RANGE`, as Jazzy's RMWs behave (checked against Cyclone DDS and Fast DDS
#: on this machine): OFF discovers nothing, static peers included; LOCALHOST reaches this host
#: and the static peers; SUBNET and SYSTEM_DEFAULT (the default) also scout by multicast on the
#: interface (`JAIROS_NET_MULTICAST=0` turns that off). Also read:
#: `JAIROS_DISCOVERY_PORT`, `JAIROS_SCOUT_PORT`, `JAIROS_NET_MTU`, `JAIROS_NET_RATE_MBPS`, `JAIROS_NET_LEASE_MS`, `JAIROS_HOST_TAG`.
pub fn net_config_from_env() -> NetConfig? {
    let range = (env("ROS_AUTOMATIC_DISCOVERY_RANGE") ?? "SYSTEM_DEFAULT").upper()
    let own = env("JAIROS_PEERS") ?? ""
    let peers = _split_peers(if own != "" { own } else { env("ROS_STATIC_PEERS") ?? "" })
    let address = env("JAIROS_NET") ?? ""
    if range == "OFF" or address == "" and peers.len() == 0 { return null }
    if range == "LOCALHOST" and peers.len() == 0 { return null }
    let cfg = NetConfig(
        address: address,
        port: (env("JAIROS_DISCOVERY_PORT") ?? "0").to_int() ?? 0,
        peers: peers,
        multicast: range != "OFF" and
            range != "LOCALHOST" and
            (env("JAIROS_NET_MULTICAST") ?? "1") != "0",
        mtu: (env("JAIROS_NET_MTU") ?? "1200").to_int() ?? 1200,
        lease_ms: (env("JAIROS_NET_LEASE_MS") ?? "5000").to_int() ?? 5000,
        tag: env("JAIROS_HOST_TAG") ?? ""
    )
    cfg.scout_port = (env("JAIROS_SCOUT_PORT") ?? "0").to_int() ?? 0
    cfg.rate_mbps = (env("JAIROS_NET_RATE_MBPS") ?? "200").to_int() ?? 200
    cfg.fault = env("JAIROS_NET_FAULT") ?? ""
    return cfg
}

#: What a process and its network isolate share: the command channel, the sleeping flag the
#: isolate raises before it blocks in the poller, and its data socket address and key.
pub class NetShared {
    pub let commands: Channel[any]
    pub let sleeping: Atomic
    pub let stop: Atomic
    pub let domain_id: int
    pub let key: int
    pub let ip: str
    pub let port: int
    pub let mtu: int
    #: The data socket's descriptor: every datagram this process sends to another host leaves from
    #: it, so a peer that pinged it is let back in by stateful filters.
    pub let fd: int
    #: Treat loopback peers like remote ones (fault injection is on).
    pub let like_remote: bool
    #: The network isolate's poller, which isolates arm with their receive sockets before sleeping.
    pub let poller_fd: int
    #: Test fault injection on received datagrams (`NetConfig.fault`).
    pub let fault: str
    #: The registry entry that publishes this process's data address.
    pub var slot: int

    pub fn init(
        self,
        domain_id: int,
        key: int,
        ip: str,
        port: int,
        mtu: int,
        fd: int,
        poller_fd: int,
        fault: str = ""
    ) {
        self.commands = Channel[any](capacity: 65536, policy: Policy.BLOCK)
        self.sleeping = Atomic(0)
        self.stop = Atomic(0)
        self.domain_id = domain_id
        self.key = key
        self.ip = ip
        self.port = port
        self.mtu = mtu
        self.fd = fd
        self.like_remote = fault != ""
        self.poller_fd = poller_fd
        self.fault = fault
        self.slot = -1
    }
}

#: The graph id of entity `id` of process `hpid` on host `host`: a high bit plus a hash of the host
#: and process, so network records never collide with this host's.
pub fn net_id(host: int, hpid: int, id: int) -> int {
    let spread = hpid *% 0x2545F4914F6CDD1D
    let mixed = host ^ spread
    let mix = mixed & 0x3FFFFFFF
    let top = 1 << 62
    let middle = mix << 32
    let low = id & 0xFFFFFFFF
    return top | middle | low
}

#: The liveliness assertion time of a publisher on another host: the local steady time its last
#: sample arrived, or the time it was discovered.
pub class NetAssert {
    pub let atom: Atomic
    pub let created: int

    pub fn init(self, atom: Atomic, created: int) {
        self.atom = atom
        self.created = created
    }

    #: The assertion time in local steady nanoseconds.
    pub fn load(self) -> int { return max(self.created, self.atom.load()) }
}

#: One publisher-to-remote-subscription stream as the publishing isolate sees it.
pub class NetLink {
    pub let sid: int
    pub let ip: str
    pub let port: int
    pub let rkey: int
    pub let sub: int
    pub let reliable: bool
    pub let keep_all: bool
    pub let cap: int
    #: Highest stream sequence the subscriber acknowledged (written by the network isolate).
    pub let acked: Atomic
    pub var seq: int
    pub var sent: int
    pub var dropped: int
    #: Where this stream's frames are batched (`ip:port`), the datagram size limit towards it, and
    #: whether large samples go straight out of the publishing isolate (an unpaced loopback peer).
    pub var key: str
    pub var mtu: int
    pub var unpaced: bool
    #: Payload protection (`PROTECT_*`), the stream's data key and cipher (see `netsec`).
    pub var mode: int
    pub var secret: bytes
    pub var alg: int

    pub fn init(
        self,
        sid: int,
        ip: str,
        port: int,
        rkey: int,
        sub: int,
        reliable: bool,
        keep_all: bool,
        cap: int
    ) {
        self.sid = sid
        self.ip = ip
        self.port = port
        self.rkey = rkey
        self.sub = sub
        self.reliable = reliable
        self.keep_all = keep_all
        self.cap = cap
        self.acked = Atomic(0)
        self.seq = 0
        self.sent = 0
        self.dropped = 0
        self.key = f"{ip}:{port}"
        self.mtu = 1200
        self.unpaced = false
        self.mode = 0
        self.secret = bytes("")
        self.alg = 0
    }
}

class _Staged {
    pub let pseq: int
    pub let payload: bytes
    pub let ts: int
    pub var dests: list[list[any]]
    pub var hand_off: bool

    pub fn init(self, pseq: int, payload: bytes, ts: int) {
        self.pseq = pseq
        self.payload = payload
        self.ts = ts
        self.dests = []
        self.hand_off = false
    }
}

#: The publishing side of network links in one isolate: small samples go straight out of the
#: process's data socket (batched per destination until the callback ends; a connected socket of
#: its own for loopback peers), large ones and the retransmit history go to the network isolate.
pub class NetSender {
    pub let shared: NetShared
    var batches: dict[str, Batch]
    var where_: dict[str, (str, int)]
    var dirty: dict[str, bool]
    var conns: dict[str, int]
    var staged: dict[int, _Staged]

    pub fn init(self, shared: NetShared) {
        self.shared = shared
        self.batches = {}
        self.where_ = {}
        self.dirty = {}
        self.conns = {}
        self.staged = {}
    }

    fn conn(self, k: str, ip: str, port: int) -> int {
        let found = self.conns.get(k)
        if found != null { return found }
        if not is_loopback(ip) or self.shared.like_remote {
            self.conns[k] = -1
            return -1
        }
        let s = UdpSocket(is_ipv6(ip))
        s.bind(self.shared.ip, 0)
        s.connect(ip, port)
        s.set_nonblocking(true)
        try { s.set_send_buffer(4 * 1024 * 1024) } catch _e: Error { }
        self.conns[k] = s.fd
        return s.fd
    }

    #: Open a stream from publisher `pub_id` to the remote subscription record `rec`.
    #: Open a stream to remote subscription `rec`, protected with `mode` under `secret` and cipher
    #: `alg` when `mode` is not PROTECT_NONE (control frames then carry MACs too).
    pub fn open(
        self,
        sid: int,
        pub_id: int,
        rec: dict[str, any],
        reliable: bool,
        keep_all: bool,
        cap: int,
        mode: int = 0,
        secret: bytes = bytes(""),
        alg: int = 0
    ) -> NetLink {
        let addr = rec["net"]
        let link = NetLink(sid, addr[0], addr[1], addr[2], rec["src_id"], reliable, keep_all, cap)
        link.mode = mode
        link.secret = secret
        link.alg = alg
        link.mtu = mtu_for(link.ip, self.shared.mtu, self.shared.like_remote)
        link.unpaced = is_loopback(link.ip) and not self.shared.like_remote
        let _b = self.batch(link.ip, link.port)
        let macs = if mode != 0 { control_keys(secret) } else { null }
        self.shared.commands.send(
            [
                CMD_OPEN,
                sid,
                addr[0],
                addr[1],
                addr[2],
                rec["src_id"],
                pub_id,
                reliable,
                keep_all,
                cap,
                link.acked,
                macs,
            ]
        )
        return link
    }

    #: Close stream `link`.
    pub fn close(self, link: NetLink) -> void { self.shared.commands.send([CMD_CLOSE, link.sid]) }

    fn batch(self, ip: str, port: int) -> Batch {
        let k = f"{ip}:{port}"
        let found = self.batches.get(k)
        if found != null { return found }
        let b = Batch(
            self.shared.domain_id,
            self.shared.key,
            mtu_for(ip, self.shared.mtu, self.shared.like_remote)
        )
        self.batches[k] = b
        self.where_[k] = (ip, port)
        return b
    }

    #: Queue sample `pseq` of publisher `pub_id` (native encoding `payload`) on `link`. Returns
    #: PUSH_FULL when a KEEP_ALL subscriber stayed `timeout_ns` behind.
    pub fn push(
        self,
        pub_id: int,
        link: NetLink,
        payload: any,
        pseq: int,
        ts: int,
        timeout_ns: int
    ) -> int {
        if link.mode != 0 {
            self.post(pub_id)
            let plain: bytes = if payload is bytes { payload } else { payload.to_native() }
            let sealed = _Staged(
                pseq,
                seal_payload(
                    link.mode,
                    link.secret,
                    net_label(link.seq + 1),
                    pseq,
                    ts,
                    plain,
                    link.alg
                ),
                ts
            )
            self.staged[pub_id] = sealed
            let code = self.send_staged(pub_id, link, sealed, timeout_ns)
            self.post(pub_id)
            return code
        }
        var st = self.staged.get(pub_id)
        if st != null and st.pseq != pseq {
            self.post(pub_id)
            st = null
        }
        if st == null {
            let data: bytes = if payload is bytes { payload } else { payload.to_native() }
            st = _Staged(pseq, data, ts)
            self.staged[pub_id] = st
        }
        return self.send_staged(pub_id, link, st, timeout_ns)
    }

    fn send_staged(self, pub_id: int, link: NetLink, st: any, timeout_ns: int) -> int {
        let s: _Staged = st
        if link.reliable and link.keep_all and link.seq - link.acked.load() >= link.cap {
            self.post(pub_id)
            self.flush()
            self.staged[pub_id] = s
            s.dests = []
            let deadline = monotonic_ns() + timeout_ns
            while link.seq - link.acked.load() >= link.cap {
                if monotonic_ns() > deadline { return PUSH_FULL }
                sleep_until_ns(monotonic_ns() + 20_000)
            }
        }
        link.seq += 1
        let mtu = link.mtu
        var direct = fits_one(s.payload.len(), mtu)
        let ask = link.keep_all and
            link.reliable and
            link.seq - link.acked.load() >= max(1, link.cap // 2)
        let flags = if ask { ACK_REQ } else { 0 }
        if direct {
            self.batches[link.key].add_data(
                link.sub,
                pub_id,
                link.seq,
                s.pseq,
                s.ts,
                s.payload,
                flags
            )
            self.dirty[link.key] = true
        } elif link.unpaced {
            let fd = self.conn(link.key, link.ip, link.port)
            let head: list[any] = [MAGIC, VERSION, self.shared.domain_id, self.shared.key]
            send_fragments(
                fd,
                head,
                link.sub,
                pub_id,
                link.seq,
                s.pseq,
                s.ts,
                s.payload,
                mtu,
                flags
            )
            direct = true
        } else {
            s.hand_off = true
        }
        if link.reliable or not direct { s.dests.push([link.sid, link.seq, direct]) }
        link.sent += 1
        return PUSH_OK
    }

    fn post(self, pub_id: int) -> void {
        let st = self.staged.get(pub_id)
        if st == null { return }
        self.staged.remove(pub_id)
        let s: _Staged = st
        if s.dests.len() == 0 { return }
        self.shared.commands.send([CMD_SAMPLE, s.payload, s.pseq, s.ts, s.dests])
        if s.hand_off { self.wake() }
    }

    #: Finish publisher `pub_id`'s publish; send now unless `batching` (inside a callback).
    pub fn published(self, pub_id: int, batching: bool) -> void {
        self.post(pub_id)
        if not batching { self.flush() }
    }

    #: Send every batched datagram. Datagrams the socket refuses now go to the network isolate.
    pub fn flush(self) -> void {
        if self.staged.len() > 0 {
            for pid in self.staged.keys() { self.post(pid) }
        }
        if self.dirty.len() == 0 { return }
        var handed = false
        for k in self.dirty.keys() {
            let b = self.batches[k]
            let (ip, port) = self.where_[k]
            let fd = self.conn(k, ip, port)
            for d in b.take() {
                let n = if fd >= 0 {
                    __prim__.net_send(fd, d)
                } else {
                    __prim__.net_send_to(self.shared.fd, d, ip, port)
                }
                if n < 0 {
                    self.shared.commands.send([CMD_RAW, ip, port, d])
                    handed = true
                }
            }
        }
        self.dirty = {}
        if handed { self.wake() }
    }

    #: Wake the network isolate if it sleeps in its poller.
    pub fn wake(self) -> void {
        if self.shared.sleeping.load() != 0 {
            let _sent = __prim__.net_send_to(
                self.shared.fd,
                bytes("w"),
                self.shared.ip,
                self.shared.port
            )
        }
    }

    #: Close the loopback sockets.
    pub fn close_socket(self) -> void {
        for fd in self.conns.values() { if fd >= 0 { let _closed = __prim__.net_close(fd) } }
        self.conns = {}
    }
}
