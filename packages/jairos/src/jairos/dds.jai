#: A DDS participant speaking RTPS on UDP: SPDP and SEDP discovery and reliable user data, what
#: the DDS bridge runs to meet ROS 2 nodes on Cyclone DDS and Fast DDS.
from std.net import UdpSocket
from std.time import monotonic_ns
from .rtps import Builder, parse, Sub, ParamList, entity_at
from .rtps import DATA, DATA_FRAG, HEARTBEAT, ACKNACK, GAP, ENTITY_UNKNOWN, BUILTIN_ENDPOINTS
from .rtps import SPDP_WRITER, SPDP_READER, SEDP_PUB_WRITER, SEDP_PUB_READER, SEDP_SUB_WRITER, SEDP_SUB_READER, PID_KEY_HASH
from .discovery import Participant, Endpoint, parse_participant, parse_endpoint, disposed, meta_unicast_port, user_unicast_port
from .discovery import RELIABLE, BEST_EFFORT, TRANSIENT_LOCAL, VOLATILE

const SPDP_PERIOD_NS: int = 1_000_000_000
const HB_PERIOD_NS: int = 200_000_000
const RECV_MAX: int = 65536
const MAX_INDEX: int = 32

#: A reliable writer's history and per-reader state (builtin SEDP writers and user writers).
pub class RWriter {
    pub let entity: int
    pub var history: dict[int, (bytes?, bytes?)]
    pub var next_sn: int
    pub var readers: dict[str, list[any]]
    pub var hb_count: int

    pub fn init(self, entity: int) {
        self.entity = entity
        self.history = {}
        self.next_sn = 1
        self.readers = {}
        self.hb_count = 0
    }

    #: Keep a sample (`payload`, inline QoS `qos`); returns its sequence number.
    pub fn write(self, payload: bytes?, qos: bytes? = null) -> int {
        let sn = self.next_sn
        self.history[sn] = (payload, qos)
        self.next_sn += 1
        return sn
    }

    #: First and last sequence numbers held.
    pub fn range(self) -> (int, int) {
        var first = self.next_sn
        for sn in self.history.keys() { if sn < first { first = sn } }
        return (first, self.next_sn - 1)
    }
}

#: A remote endpoint matched with one of ours: its participant prefix, entity id and where its
#: traffic goes (a port on this host).
pub class Peer {
    pub let prefix: bytes
    pub let entity: int
    pub let port: int
    pub let reliable: bool
    pub var next: int
    pub var held: dict[int, bytes]

    pub fn init(self, prefix: bytes, entity: int, port: int, reliable: bool) {
        self.prefix = prefix
        self.entity = entity
        self.port = port
        self.reliable = reliable
        self.next = 0
        self.held = {}
    }
}

#: One of our DDS writers: its SEDP description, history (KEEP_LAST `depth`) and matched readers.
pub class UserWriter {
    pub let info: Endpoint
    pub let rw: RWriter
    pub var matched: dict[str, Peer]

    pub fn init(self, info: Endpoint, entity: int) {
        self.info = info
        self.rw = RWriter(entity)
        self.matched = {}
    }
}

#: One of our DDS readers: its SEDP description, what to call per sample, and matched writers.
pub class UserReader {
    pub let info: Endpoint
    pub let entity: int
    pub let on_data: any
    pub var matched: dict[str, Peer]

    pub fn init(self, info: Endpoint, entity: int, on_data: any) {
        self.info = info
        self.entity = entity
        self.on_data = on_data
        self.matched = {}
    }
}

#: Our participant: sockets on the first free participant index, the remote participants and
#: endpoints it knows, and the builtin SEDP endpoints.
pub class DdsParticipant {
    pub let domain: int
    pub let prefix: bytes
    pub var index: int
    pub var meta: UdpSocket
    pub var user: UdpSocket
    pub let me: Participant
    #: Remote participants by GUID prefix (hex) and remote endpoints by GUID (hex).
    pub var participants: dict[str, Participant]
    pub var endpoints: dict[str, Endpoint]
    pub let sedp_pub: RWriter
    pub let sedp_sub: RWriter
    var next_spdp: int
    var next_hb: int
    var acked: dict[str, int]
    var got: dict[str, dict[int, bool]]
    #: Our user writers and readers by entity id.
    pub var writers: dict[int, UserWriter]
    pub var readers: dict[int, UserReader]
    var next_key: int
    var matched_version: int
    var version: int

    pub fn init(self, domain: int) {
        self.domain = domain
        var prefix: list[int] = [0x01, 0xFA]
        for b in __prim__.bytes_random(10) { prefix.push(b) }
        self.prefix = bytes(prefix)
        self.index = -1
        var meta: UdpSocket? = null
        var user: UdpSocket? = null
        for i in 0..MAX_INDEX {
            let m = UdpSocket()
            let u = UdpSocket()
            try {
                m.bind("127.0.0.1", meta_unicast_port(domain, i))
                u.bind("127.0.0.1", user_unicast_port(domain, i))
            } catch _e: Error {
                m.close()
                u.close()
                continue
            }
            self.index = i
            meta = m
            user = u
            break
        }
        if meta == null or user == null {
            throw RuntimeError(f"no free DDS participant index in domain {domain}")
        }
        self.meta = meta ?? (throw RuntimeError("meta"))
        self.user = user ?? (throw RuntimeError("user"))
        self.meta.set_nonblocking(true)
        self.user.set_nonblocking(true)
        self.me = Participant(self.prefix)
        self.me.domain = domain
        self.me.meta = [("127.0.0.1", meta_unicast_port(domain, self.index))]
        self.me.user = [("127.0.0.1", user_unicast_port(domain, self.index))]
        self.me.endpoints = BUILTIN_ENDPOINTS
        self.me.user_data = "enclave=/;"
        self.participants = {}
        self.endpoints = {}
        self.sedp_pub = RWriter(SEDP_PUB_WRITER)
        self.sedp_sub = RWriter(SEDP_SUB_WRITER)
        self.next_spdp = 0
        self.next_hb = 0
        self.acked = {}
        self.got = {}
        self.writers = {}
        self.readers = {}
        self.next_key = 1
        self.matched_version = -1
        self.version = 0
    }

    #: Announce endpoint `e` (ours) on SEDP; returns its sequence number on the builtin writer.
    pub fn announce(self, e: Endpoint) -> int {
        let q = ParamList()
        q.add(PID_KEY_HASH, e.guid)
        let w = if e.writer { self.sedp_pub } else { self.sedp_sub }
        return w.write(e.payload(), q.take())
    }

    fn new_endpoint(
        self,
        writer: bool,
        topic: str,
        type_name: str,
        type_hash: str,
        reliable: bool,
        transient: bool,
        depth: int
    ) -> (Endpoint, int) {
        let entity = self.next_key << 8 | (if writer { 0x03 } else { 0x04 })
        self.next_key += 1
        let e = Endpoint(
            self.prefix.concat(
                bytes(
                    [
                        entity >> 24 & 255,
                        entity >> 16 & 255,
                        entity >> 8 & 255,
                        entity & 255,
                    ]
                )
            ),
            writer
        )
        e.topic = topic
        e.type_name = type_name
        e.type_hash = type_hash
        e.reliability = if reliable { RELIABLE } else { BEST_EFFORT }
        e.durability = if transient { TRANSIENT_LOCAL } else { VOLATILE }
        e.depth = depth
        e.locators = self.me.user
        return (e, entity)
    }

    #: A writer on DDS topic `topic` of DDS type `type_name`.
    pub fn add_writer(
        self,
        topic: str,
        type_name: str,
        type_hash: str,
        reliable: bool = true,
        transient: bool = false,
        depth: int = 10
    ) -> UserWriter {
        let (e, entity) = self.new_endpoint(
            true,
            topic,
            type_name,
            type_hash,
            reliable,
            transient,
            depth
        )
        let w = UserWriter(e, entity)
        self.writers[entity] = w
        self.announce(e)
        self.version += 1
        return w
    }

    #: A reader on DDS topic `topic`; `on_data(payload, writer_guid_hex)` gets each sample's
    #: serialized payload in order.
    pub fn add_reader(
        self,
        topic: str,
        type_name: str,
        type_hash: str,
        on_data: any,
        reliable: bool = true,
        transient: bool = false,
        depth: int = 10
    ) -> UserReader {
        let (e, entity) = self.new_endpoint(
            false,
            topic,
            type_name,
            type_hash,
            reliable,
            transient,
            depth
        )
        let r = UserReader(e, entity, on_data)
        self.readers[entity] = r
        self.announce(e)
        self.version += 1
        return r
    }

    fn port_of(self, e: Endpoint) -> int {
        if e.locators.len() > 0 { return e.locators[0][1] }
        let p = self.participants.get(e.guid.slice(0, 12).hex())
        if p == null or p.user.len() == 0 { return 0 }
        return p.user[0][1]
    }

    fn rematch(self) -> void {
        if self.matched_version == self.version { return }
        self.matched_version = self.version
        for w in self.writers.values() {
            var keep: dict[str, bool] = {}
            for (k, e) in self.endpoints.items() {
                if e.writer or e.topic != w.info.topic { continue }
                if e.reliability == RELIABLE and w.info.reliability != RELIABLE { continue }
                keep[k] = true
                if w.matched.has(k) { continue }
                let port = self.port_of(e)
                if port == 0 { continue }
                w.matched[k] = Peer(
                    e.guid.slice(0, 12),
                    entity_at(e.guid, 12),
                    port,
                    e.reliability == RELIABLE
                )
                self.heartbeat_to(w, w.matched[k], false)
            }
            for k in w.matched.keys() { if not keep.has(k) { w.matched.remove(k) } }
        }
        for r in self.readers.values() {
            var keep: dict[str, bool] = {}
            for (k, e) in self.endpoints.items() {
                if not e.writer or e.topic != r.info.topic { continue }
                if r.info.reliability == RELIABLE and e.reliability != RELIABLE { continue }
                keep[k] = true
                if r.matched.has(k) { continue }
                let port = self.port_of(e)
                if port == 0 { continue }
                let peer = Peer(
                    e.guid.slice(0, 12),
                    entity_at(e.guid, 12),
                    port,
                    r.info.reliability == RELIABLE
                )
                r.matched[k] = peer
                if peer.reliable {
                    let b = Builder(self.prefix)
                    b.info_dst(peer.prefix)
                    b.acknack(r.entity, peer.entity, 1, [], 1, false)
                    self.send(self.user, b.take(), "127.0.0.1", port)
                }
            }
            for k in r.matched.keys() { if not keep.has(k) { r.matched.remove(k) } }
        }
    }

    #: Publish `payload` (a serialized sample, encapsulation header first) on writer `w`.
    pub fn publish(self, w: UserWriter, payload: bytes) -> void {
        let sn = w.rw.write(payload)
        while w.rw.history.len() > max(1, w.info.depth) {
            let (first, _last) = w.rw.range()
            w.rw.history.remove(first)
        }
        let now = __prim__.time_wall()
        for peer in w.matched.values() {
            let b = Builder(self.prefix)
            b.info_dst(peer.prefix)
            b.info_ts(now)
            b.data(peer.entity, w.rw.entity, sn, payload)
            if peer.reliable {
                let (first, last) = w.rw.range()
                w.rw.hb_count += 1
                b.heartbeat(peer.entity, w.rw.entity, first, last, w.rw.hb_count, true)
            }
            self.send(self.user, b.take(), "127.0.0.1", peer.port)
        }
    }

    fn heartbeat_to(self, w: UserWriter, peer: Peer, final: bool) -> void {
        if not peer.reliable { return }
        let (first, last) = w.rw.range()
        let b = Builder(self.prefix)
        b.info_dst(peer.prefix)
        w.rw.hb_count += 1
        b.heartbeat(peer.entity, w.rw.entity, first, last, w.rw.hb_count, final)
        self.send(self.user, b.take(), "127.0.0.1", peer.port)
    }

    fn repair(self, w: UserWriter, peer: Peer, missing: list[int]) -> void {
        let b = Builder(self.prefix)
        b.info_dst(peer.prefix)
        for sn in missing {
            let h = w.rw.history.get(sn)
            if h == null {
                b.gap(peer.entity, w.rw.entity, sn, sn + 1)
            } else {
                let (payload, qos) = h
                b.data(peer.entity, w.rw.entity, sn, payload, qos)
            }
        }
        let (first, last) = w.rw.range()
        w.rw.hb_count += 1
        b.heartbeat(peer.entity, w.rw.entity, first, last, w.rw.hb_count, true)
        self.send(self.user, b.take(), "127.0.0.1", peer.port)
    }

    fn reader_for(self, s: Sub) -> (UserReader?, Peer?) {
        let key = s.src.concat(bytes([s.writer >> 24 & 255, s.writer >> 16 & 255, s.writer >> 8 & 255, s.writer & 255])).hex()
        if s.reader != ENTITY_UNKNOWN {
            let r = self.readers.get(s.reader)
            if r == null { return (null, null) }
            return (r, r.matched.get(key))
        }
        for r in self.readers.values() {
            let peer = r.matched.get(key)
            if peer != null { return (r, peer) }
        }
        return (null, null)
    }

    fn deliver(self, r: UserReader, peer: Peer, sn: int, payload: bytes, writer_key: str) -> void {
        if not peer.reliable {
            if sn >= peer.next {
                peer.next = sn + 1
                r.on_data(payload, writer_key)
            }
            return
        }
        if peer.next == 0 { peer.next = sn }
        if sn < peer.next { return }
        peer.held[sn] = payload
        while peer.held.has(peer.next) {
            let p = peer.held[peer.next]
            peer.held.remove(peer.next)
            peer.next += 1
            if p.len() > 0 { r.on_data(p, writer_key) }
        }
    }

    fn on_user(self, s: Sub) -> void {
        if s.kind == DATA or s.kind == GAP or s.kind == HEARTBEAT {
            let (rr, pp) = self.reader_for(s)
            if rr == null or pp == null { return }
            let r: UserReader = rr
            let peer: Peer = pp
            let writer_key = s.src.hex() + f"{s.writer:08x}"
            if s.kind == DATA {
                if s.flags & 0x04 != 0 { self.deliver(r, peer, s.sn, s.payload, writer_key) }
                return
            }
            if s.kind == GAP {
                var skip: list[int] = []
                for sn in s.first..s.last { skip.push(sn) }
                for sn in s.members { skip.push(sn) }
                for sn in skip { self.deliver(r, peer, sn, bytes([]), writer_key) }
                return
            }
            if not peer.reliable { return }
            if peer.next == 0 or peer.next < s.first { peer.next = max(1, s.first) }
            while peer.held.has(peer.next) {
                let p = peer.held[peer.next]
                peer.held.remove(peer.next)
                peer.next += 1
                if p.len() > 0 { r.on_data(p, writer_key) }
            }
            var missing: list[int] = []
            for sn in peer.next..s.last + 1 {
                if not peer.held.has(sn) and sn - peer.next < 256 { missing.push(sn) }
            }
            if missing.len() == 0 and s.final() { return }
            let b = Builder(self.prefix)
            b.info_dst(s.src)
            b.acknack(r.entity, s.writer, peer.next, missing, s.count, missing.len() == 0)
            self.send(self.user, b.take(), "127.0.0.1", peer.port)
            return
        }
        if s.kind == ACKNACK {
            let w = self.writers.get(s.writer)
            if w == null { return }
            let key = s.src.concat(bytes([s.reader >> 24 & 255, s.reader >> 16 & 255, s.reader >> 8 & 255, s.reader & 255])).hex()
            let peer = w.matched.get(key)
            if peer == null { return }
            if s.members.len() > 0 { self.repair(w, peer, s.members) }
        }
    }

    fn send(self, sock: UdpSocket, data: bytes, ip: str, port: int) -> void {
        let _n = __prim__.net_send_to(sock.fd, data, "127.0.0.1", port)
    }

    fn spdp(self) -> void {
        let b = Builder(self.prefix)
        b.info_ts(__prim__.time_wall())
        b.data(ENTITY_UNKNOWN, SPDP_WRITER, 1, self.me.payload())
        let msg = b.take()
        for i in 0..MAX_INDEX {
            if i != self.index {
                self.send(self.meta, msg, "127.0.0.1", meta_unicast_port(self.domain, i))
            }
        }
    }

    fn meta_of(self, p: Participant) -> int {
        if p.meta.len() == 0 { return 0 }
        return p.meta[0][1]
    }

    #: Send our SEDP history to participant `p` (whose readers have acknowledged below `from`),
    #: and a heartbeat for each builtin writer.
    fn sedp_to(self, p: Participant, force: bool) -> void {
        let port = self.meta_of(p)
        if port == 0 { return }
        for (w, reader) in [(self.sedp_pub, SEDP_PUB_READER), (self.sedp_sub, SEDP_SUB_READER)] {
            let key = f"{p.prefix.hex()}:{w.entity}"
            let have = self.acked.get(key) ?? 1
            let (first, last) = w.range()
            var b = Builder(self.prefix)
            b.info_dst(p.prefix)
            for sn in first..last + 1 {
                if sn < have and not force { continue }
                let h = w.history.get(sn)
                if h == null { continue }
                let (payload, qos) = h
                b.data(reader, w.entity, sn, payload, qos)
                if b.len() > 50_000 {
                    self.send(self.meta, b.take(), "127.0.0.1", port)
                    let nb = Builder(self.prefix)
                    nb.info_dst(p.prefix)
                    b = nb
                }
            }
            w.hb_count += 1
            b.heartbeat(reader, w.entity, first, last, w.hb_count, false)
            self.send(self.meta, b.take(), "127.0.0.1", port)
        }
    }

    #: Read every waiting datagram on both sockets. Returns how many.
    pub fn receive(self) -> int {
        var n = 0
        for sock in [self.meta, self.user] {
            while n < 256 {
                let got = __prim__.net_recv_from(sock.fd, RECV_MAX, 0)
                if isinstance(got, int) { break }
                n += 1
                let m = parse(got[0])
                if m == null { continue }
                for s in m.subs { self.on_sub(m.vendor, s) }
            }
        }
        return n
    }

    #: Handle one received submessage.
    pub fn on_sub(self, vendor: int, s: Sub) -> void {
        if s.dst != null and s.dst != self.prefix { return }
        if s.src == self.prefix { return }
        if s.writer & 0xC0 == 0 and s.reader & 0xC0 == 0 {
            self.on_user(s)
            return
        }
        if s.kind == DATA and s.writer == SPDP_WRITER {
            let p = parse_participant(s.payload)
            if p == null { return }
            let part: Participant = p
            if part.domain != self.domain and part.vendor != 0x010F { return }
            if part.vendor == 0 { part.vendor = vendor }
            let key = part.prefix.hex()
            let fresh = not self.participants.has(key)
            part.seen = monotonic_ns()
            self.participants[key] = part
            if fresh {
                self.spdp()
                self.preemptive_acknack(part)
                self.sedp_to(part, true)
            }
            return
        }
        if s.kind == DATA and (s.writer == SEDP_PUB_WRITER or s.writer == SEDP_SUB_WRITER) {
            let gk = f"{s.src.hex()}:{s.writer}"
            if not self.got.has(gk) { self.got[gk] = {} }
            self.got[gk][s.sn] = true
            let e = parse_endpoint(s.payload, s.writer == SEDP_PUB_WRITER)
            if e == null {
                if disposed(s.qos) {
                    let kh = s.qos.get(PID_KEY_HASH)
                    if kh != null { self.endpoints.remove(kh[0].hex()) }
                }
                return
            }
            let ep: Endpoint = e
            if disposed(s.qos) {
                self.endpoints.remove(ep.guid.hex())
            } else {
                self.endpoints[ep.guid.hex()] = ep
            }
            self.version += 1
            return
        }
        if s.kind == HEARTBEAT and (s.writer == SEDP_PUB_WRITER or s.writer == SEDP_SUB_WRITER) {
            let p = self.participants.get(s.src.hex())
            if p == null or s.final() { return }
            let reader = if s.writer == SEDP_PUB_WRITER { SEDP_PUB_READER } else { SEDP_SUB_READER }
            let have = self.got.get(f"{s.src.hex()}:{s.writer}") ?? {}
            var base = max(1, s.first)
            while base <= s.last and have.has(base) { base += 1 }
            var missing: list[int] = []
            for sn in base..s.last + 1 {
                if not have.has(sn) and sn - base < 256 { missing.push(sn) }
            }
            let b = Builder(self.prefix)
            b.info_dst(s.src)
            b.acknack(reader, s.writer, base, missing, s.count, missing.len() == 0)
            self.send(self.meta, b.take(), "127.0.0.1", self.meta_of(p))
            return
        }
        if s.kind == ACKNACK and (s.writer == SEDP_PUB_WRITER or s.writer == SEDP_SUB_WRITER) {
            let p = self.participants.get(s.src.hex())
            if p == null { return }
            self.acked[f"{s.src.hex()}:{s.writer}"] = s.first
            if s.members.len() > 0 { self.sedp_to(p, true) }
        }
    }

    fn preemptive_acknack(self, p: Participant) -> void {
        let b = Builder(self.prefix)
        b.info_dst(p.prefix)
        b.acknack(SEDP_PUB_READER, SEDP_PUB_WRITER, 1, [], 1, false)
        b.acknack(SEDP_SUB_READER, SEDP_SUB_WRITER, 1, [], 1, false)
        self.send(self.meta, b.take(), "127.0.0.1", self.meta_of(p))
    }

    #: Periodic work: SPDP announcements, SEDP heartbeats, participant leases.
    pub fn tick(self) -> void {
        let now = monotonic_ns()
        if now >= self.next_spdp {
            self.next_spdp = now + SPDP_PERIOD_NS
            self.spdp()
        }
        self.rematch()
        if now >= self.next_hb {
            self.next_hb = now + HB_PERIOD_NS
            for p in self.participants.values() { self.sedp_to(p, false) }
            for w in self.writers.values() {
                for peer in w.matched.values() { self.heartbeat_to(w, peer, false) }
            }
        }
        for key in self.participants.keys() {
            let p = self.participants[key]
            if p.lease_ns > 0 and now - p.seen > p.lease_ns {
                self.participants.remove(key)
                for ek in self.endpoints.keys() {
                    if ek.starts_with(key) { self.endpoints.remove(ek) }
                }
                self.version += 1
            }
        }
    }

    #: Close the sockets.
    pub fn close(self) -> void {
        self.meta.close()
        self.user.close()
    }
}
