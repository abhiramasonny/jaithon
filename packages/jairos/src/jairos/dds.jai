#: A DDS participant speaking RTPS on UDP: SPDP and SEDP discovery and reliable user data, what
#: the DDS bridge runs to meet ROS 2 nodes on Cyclone DDS and Fast DDS.
from std.net import UdpSocket
from std.time import monotonic_ns
from .rtps import Builder, parse, Sub, ParamList
from .rtps import DATA, DATA_FRAG, HEARTBEAT, ACKNACK, GAP, ENTITY_UNKNOWN, BUILTIN_ENDPOINTS
from .rtps import SPDP_WRITER, SPDP_READER, SEDP_PUB_WRITER, SEDP_PUB_READER, SEDP_SUB_WRITER, SEDP_SUB_READER, PID_KEY_HASH
from .discovery import Participant, Endpoint, parse_participant, parse_endpoint, disposed, meta_unicast_port, user_unicast_port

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
    }

    #: Announce endpoint `e` (ours) on SEDP; returns its sequence number on the builtin writer.
    pub fn announce(self, e: Endpoint) -> int {
        let q = ParamList()
        q.add(PID_KEY_HASH, e.guid)
        let w = if e.writer { self.sedp_pub } else { self.sedp_sub }
        return w.write(e.payload(), q.take())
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
        if now >= self.next_hb {
            self.next_hb = now + HB_PERIOD_NS
            for p in self.participants.values() { self.sedp_to(p, false) }
        }
        for key in self.participants.keys() {
            let p = self.participants[key]
            if p.lease_ns > 0 and now - p.seen > p.lease_ns {
                self.participants.remove(key)
                for ek in self.endpoints.keys() {
                    if ek.starts_with(key) { self.endpoints.remove(ek) }
                }
            }
        }
    }

    #: Close the sockets.
    pub fn close(self) -> void {
        self.meta.close()
        self.user.close()
    }
}
