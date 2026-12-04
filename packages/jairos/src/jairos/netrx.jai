#: The receiving side of network links, run in the subscribing isolate itself: its own socket,
#: reassembly and RELIABLE acknowledgements, and delivery straight into its subscriptions.
from std.net import UdpSocket
from std.time import monotonic_ns
from .jaiwire import Batch, RxStream, parse_header, parse_frames, parse_single_data, acknack_frame, ping_frame
from .jaiwire import K_DATA, K_FRAG, K_HB
from .network import NetShared, net_id
from .netsec import net_key, net_cipher, net_ciphers, net_label, alg_of, control_keys
from .security.guard import open_payload, PROTECT_NONE

const DATA: int = 0
const ENC_NATIVE: int = 1
const RECV_MAX: int = 65536
const PING_NS: int = 2_000_000_000
const KEEP_ALL_DEFAULT_CAP: int = 1000

#: Fault injection for tests: drops, reorders and size limits applied to received datagrams.
pub class Fault {
    let drop_pct: int
    let reorder_pct: int
    let max_bytes: int
    let flip_pct: int
    let bw: float
    var tokens: float
    var refilled: int
    var held: bytes?
    var state: int

    #: Parse `drop=N,reorder=N,max=N,bw=N,flip=N` (bw: a bottleneck of N Mbit/s with a 64 KB buffer
    #: that drops what does not fit; flip: percent of datagrams whose last byte is changed).
    pub fn init(self, spec: str) {
        var drop_pct = 0
        var reorder_pct = 0
        var max_bytes = 0
        var bw = 0
        var flip_pct = 0
        for part in spec.split(",") {
            let kv = part.strip().split("=")
            if kv.len() != 2 { continue }
            let v = kv[1].to_int() ?? 0
            if kv[0] == "drop" { drop_pct = v }
            if kv[0] == "reorder" { reorder_pct = v }
            if kv[0] == "max" { max_bytes = v }
            if kv[0] == "bw" { bw = v }
            if kv[0] == "flip" { flip_pct = v }
        }
        self.drop_pct = drop_pct
        self.reorder_pct = reorder_pct
        self.max_bytes = max_bytes
        self.flip_pct = flip_pct
        self.bw = float(bw) * 125_000.0
        self.tokens = 65_536.0
        self.refilled = monotonic_ns()
        self.held = null
        self.state = 88172645463325252
    }

    fn roll(self) -> int {
        self.state = self.state *% 6364136223846793005 +% 1442695040888963407 & 0x7FFFFFFFFFFFFFFF
        return (self.state >> 33) % 100
    }

    #: The datagram to process instead of `d`, or null to drop it. A held datagram is released in
    #: place of the next one, which is held in turn.
    pub fn filter(self, d: bytes) -> bytes? {
        if self.max_bytes > 0 and d.len() > self.max_bytes { return null }
        if self.bw > 0.0 {
            let now = monotonic_ns()
            self.tokens = min(65_536.0, self.tokens + self.bw * float(now - self.refilled) / 1e9)
            self.refilled = now
            if self.tokens < float(d.len()) { return null }
            self.tokens -= float(d.len())
        }
        if self.roll() < self.drop_pct { return null }
        if self.flip_pct > 0 and d.len() > 0 and self.roll() < self.flip_pct {
            var b: list[int] = []
            for x in d { b.push(x) }
            b[b.len() - 1] = b[b.len() - 1] ^ 0x5A
            return bytes(b)
        }
        if self.roll() < self.reorder_pct {
            let before = self.held
            self.held = d
            return before
        }
        return d
    }
}

class _Rx {
    pub let stream: RxStream
    pub let ip: str
    pub let port: int
    pub let sub: int
    pub let pub_id: int
    pub let gid_id: int
    pub var lost_told: int
    #: What delivery needs from the graph, cached until the graph changes.
    pub var seen: int
    pub var target: any
    pub var gid: any
    pub var lifespan: int
    pub var atom: any
    pub var cap: int
    pub var mode: int
    pub var secret: bytes
    pub var alg: int
    pub var macs: any
    pub var ctl_last: int
    pub var last_pseq: int

    pub fn init(self, stream: RxStream, ip: str, port: int, sub: int, pub_id: int, gid_id: int) {
        self.stream = stream
        self.ip = ip
        self.port = port
        self.sub = sub
        self.pub_id = pub_id
        self.gid_id = gid_id
        self.lost_told = 0
        self.seen = -1
        self.target = null
        self.gid = null
        self.lifespan = 0
        self.atom = null
        self.cap = 0
        self.mode = 0
        self.secret = bytes("")
        self.alg = 0
        self.macs = null
        self.ctl_last = 0
        self.last_pseq = 0
    }

    #: The payload of stream sample `seq` (publication `pseq` stamped `ts`), opened when the stream
    #: is protected; null when it does not authenticate.
    pub fn open(self, seq: int, pseq: int, ts: int, payload: bytes) -> bytes? {
        if self.mode == 0 { return payload }
        return open_payload(self.mode, self.secret, net_label(seq), pseq, ts, payload, self.alg)
    }

    #: Whether publication `pseq` is newer than the last one delivered (always, when unprotected);
    #: a protected stream drops replays.
    pub fn fresh(self, pseq: int) -> bool {
        if self.mode == 0 { return true }
        if pseq <= self.last_pseq { return false }
        self.last_pseq = pseq
        return true
    }
}

class _Proc {
    pub let host: int
    pub let hpid: int
    pub let ip: str
    pub let port: int

    pub fn init(self, host: int, hpid: int, ip: str, port: int) {
        self.host = host
        self.hpid = hpid
        self.ip = ip
        self.port = port
    }
}

#: One isolate's network receiver: a socket of its own (its subscriptions advertise its port), the
#: per-stream reliability state, and delivery into the isolate's subscriptions with no hop through
#: the network isolate.
pub class NetReceiver {
    pub let sock: UdpSocket
    pub let port: int
    let shared: NetShared
    let rt: any
    var rx: dict[str, _Rx]
    var stalled: dict[str, bool]
    var procs: dict[int, _Proc]
    var pinged: dict[int, int]
    var graph_version: int
    var fault: any

    pub fn init(self, rt: any, shared: NetShared, fault: str) {
        self.rt = rt
        self.shared = shared
        let s = UdpSocket(shared.ip.contains(":"))
        s.bind(shared.ip, 0)
        s.set_nonblocking(true)
        try { s.set_recv_buffer(8 * 1024 * 1024) } catch _e: Error { }
        self.sock = s
        self.port = s.local_addr()[1]
        self.rx = {}
        self.stalled = {}
        self.procs = {}
        self.pinged = {}
        self.graph_version = -1
        self.fault = if fault != "" { Fault(fault) } else { null }
    }

    #: Whether a datagram is waiting.
    pub fn readable(self) -> bool { return __prim__.net_wait(self.sock.fd, 1, 0) > 0 }

    fn graph(self) -> dict[str, any] {
        let domain = self.rt.domain
        let g = domain.snapshot()
        let v = domain.version.load()
        if v != self.graph_version {
            self.graph_version = v
            var procs: dict[int, _Proc] = {}
            for e in g["endpoints"].values() {
                let addr = e.get("net")
                if addr == null or e["kind"] != "pub" { continue }
                procs[addr[2]] = _Proc(e["host"], e["pid"], addr[0], addr[1])
            }
            self.procs = procs
            for key in self.pinged.keys() { if not procs.has(key) { self.pinged.remove(key) } }
            for k in self.rx.keys() {
                let key = k.slice(0, k.find(":")).to_int() ?? 0
                if not procs.has(key) {
                    self.rx.remove(k)
                    self.stalled.remove(k)
                }
            }
        }
        return g
    }

    fn send(self, ip: str, port: int, frames: list[any], macs: any = null) -> void {
        let b = Batch(self.shared.domain_id, self.shared.key, 1200)
        for f in frames { b.add_signed(f, macs) }
        for d in b.take() { let _n = __prim__.net_send_to(self.sock.fd, d, ip, port) }
    }

    #: Ping every remote process that publishes to us (at once when new, then every 2 s), so
    #: stateful filters on this side let its datagrams in.
    pub fn housekeep(self, now: int) -> void {
        let _g = self.graph()
        for (key, p) in self.procs.items() {
            let last = self.pinged.get(key) ?? 0
            if last == 0 or now - last >= PING_NS {
                self.pinged[key] = now
                self.send(p.ip, p.port, [ping_frame()])
            }
        }
    }

    #: Read every waiting datagram and deliver what completes. Returns how many datagrams came.
    pub fn drain(self) -> int {
        var n = 0
        var touched: dict[str, _Rx] = {}
        var acks: dict[str, bool] = {}
        var g: dict[str, any]? = null
        while n < 512 {
            let got = __prim__.net_recv(self.sock.fd, RECV_MAX, 0)
            if isinstance(got, int) { break }
            n += 1
            var d: bytes = got
            if self.fault != null {
                let passed = self.fault.filter(d)
                if passed == null { continue }
                d = passed
            }
            let one = parse_single_data(d)
            if one != null {
                let v: list[any] = one
                if v[2] != self.shared.domain_id { continue }
                if g == null { g = self.graph() }
                let gr1: dict[str, any] = g ?? {}
                let rk = f"{v[3]}:{v[5]}:{v[6]}"
                var r = self.rx.get(rk)
                if r == null {
                    let proc = self.procs.get(v[3])
                    if proc == null { continue }
                    r = self.open_rx(gr1, proc, v[5], v[6])
                    if r == null { continue }
                    self.rx[rk] = r
                }
                let rx: _Rx = r
                let req = v[4] & 0x80 != 0
                let plain = rx.open(v[7], v[8], v[9], v[10])
                if plain == null {
                    self.rt.ctx.security.rejected += 1
                    continue
                }
                if not self.stalled.has(rk) and
                    rx.stream.take_next(v[7], req) and
                    self.hand_over(gr1, rx, v[8], v[9], plain) {
                    if req or rx.stream.ack_now { touched[rk] = rx }
                    continue
                }
                rx.stream.on_data(v[7], v[8], v[9], v[10], req)
                touched[rk] = rx
                continue
            }
            let head = parse_header(d)
            if head == null { continue }
            let (dom, key) = head
            if dom != self.shared.domain_id { continue }
            if g == null { g = self.graph() }
            let gr: dict[str, any] = g ?? {}
            let proc = self.procs.get(key)
            if proc == null { continue }
            let peer: _Proc = proc
            for f in parse_frames(d) {
                if f.kind != K_DATA and f.kind != K_FRAG and f.kind != K_HB { continue }
                let rk = f"{key}:{f.sub}:{f.pub_id}"
                var r = self.rx.get(rk)
                if r == null {
                    r = self.open_rx(gr, peer, f.sub, f.pub_id)
                    if r == null { continue }
                    self.rx[rk] = r
                }
                let rx: _Rx = r
                let st = rx.stream
                if f.kind == K_DATA {
                    let plain = rx.open(f.a, f.b, f.ts, f.payload)
                    if plain == null {
                        self.rt.ctx.security.rejected += 1
                        continue
                    }
                    if not self.stalled.has(rk) and
                        st.take_next(f.a, f.ack_req) and
                        self.hand_over(gr, rx, f.b, f.ts, plain) {
                        touched[rk] = rx
                        continue
                    }
                    st.on_data(f.a, f.b, f.ts, f.payload, f.ack_req)
                } elif f.kind == K_FRAG {
                    st.on_frag(
                        f.a,
                        f.b,
                        f.ts,
                        f.total,
                        f.index,
                        f.count,
                        f.payload,
                        f.off,
                        f.n,
                        f.ack_req
                    )
                } else {
                    if rx.macs != null {
                        if not f.fresh(rx.macs, d, rx.ctl_last) {
                            self.rt.ctx.security.rejected += 1
                            continue
                        }
                        rx.ctl_last = f.counter
                    }
                    if st.on_heartbeat(f.a, f.b) { acks[rk] = true }
                }
                touched[rk] = rx
            }
        }
        if n == 0 and self.stalled.len() == 0 { return 0 }
        let gr: dict[str, any] = g ?? self.graph()
        let now = monotonic_ns()
        for rk in self.stalled.keys() {
            if not touched.has(rk) and self.rx.has(rk) { touched[rk] = self.rx[rk] }
        }
        for (rk, rx) in touched.items() {
            self.deliver(gr, rk, rx)
            let st = rx.stream
            if st.reliable and (acks.has(rk) or st.ack_now or st.has_gap() and st.nack_due(now)) {
                let (next, missing) = st.acknack(now)
                self.send(
                    rx.ip,
                    rx.port,
                    [acknack_frame(rx.sub, rx.pub_id, next, missing)],
                    rx.macs
                )
            }
        }
        return n
    }

    fn open_rx(self, g: dict[str, any], peer: _Proc, sub: int, pub_id: int) -> _Rx? {
        let s = g["endpoints"].get(sub)
        if s == null or s.get("remote") == true or s["kind"] != "sub" or s["rid"] != self.rt.rid {
            return null
        }
        let gid_id = net_id(peer.host, peer.hpid, pub_id)
        let p = g["endpoints"].get(gid_id)
        if p == null { return null }
        let reliable = p["qos"]["reliability"] == 1 and s["qos"]["reliability"] != 2
        let rx = _Rx(RxStream(reliable), peer.ip, peer.port, sub, pub_id, gid_id)
        if not self.guard(g, rx, p, s) { return null }
        return rx
    }

    fn guard(self, g: dict[str, any], rx: _Rx, p: dict[str, any], s: dict[str, any]) -> bool {
        let sec = self.rt.ctx.security
        if sec == null { return true }
        let id_rec = (g.get("net_ids") ?? {}).get(f"{p["host"]}/{p["pid"]}")
        let who = if p.get("signed") == true {
            sec.peer_from(self.rt.domain.domain_id, p["pid"], id_rec)
        } else {
            null
        }
        if not sec.admit(who, p, true) { return false }
        let mode = sec.net_protection(p["topic"])
        rx.mode = PROTECT_NONE
        rx.macs = null
        if mode == PROTECT_NONE { return true }
        if who == null { return sec.protection(p["topic"]) == PROTECT_NONE or id_rec == null }
        let cipher = net_cipher(net_ciphers(), p.get("ciph"))
        if cipher == "" { return false }
        if rx.mode != mode or rx.secret.len() == 0 {
            rx.secret = net_key(sec, who.x_public, p["gid"], s["gid"], cipher)
            rx.macs = control_keys(rx.secret)
        }
        rx.mode = mode
        rx.alg = alg_of(cipher)
        return true
    }

    #: How many open receive streams are signed or encrypted.
    pub fn protected(self) -> int { return self.protections().len() }

    #: `[mode, alg]` of each open receive stream that is signed or encrypted (`PROTECT_*`, `ALG_*`).
    pub fn protections(self) -> list[list[int]] {
        var out: list[list[int]] = []
        for rx in self.rx.values() { if rx.mode != PROTECT_NONE { out.push([rx.mode, rx.alg]) } }
        return out
    }

    fn hand_over(self, g: dict[str, any], rx: _Rx, pseq: int, ts: int, payload: bytes) -> bool {
        if rx.seen != self.graph_version {
            rx.seen = self.graph_version
            let p = g["endpoints"].get(rx.gid_id)
            let sub = self.rt.subs.get(rx.sub)
            rx.target = if p == null { null } else { sub }
            let s_rec = g["endpoints"].get(rx.sub)
            if p != null and s_rec != null and not self.guard(g, rx, p, s_rec) { rx.target = null }
            if p != null {
                rx.gid = p["gid"]
                rx.lifespan = p["qos"]["lifespan"]
                rx.atom = (g.get("net_assert") ?? {}).get(rx.gid_id)
            }
            rx.cap = 0
            if sub != null and sub.qos.history.ordinal() == 2 {
                rx.cap = if sub.qos.depth > 0 { sub.qos.depth } else { KEEP_ALL_DEFAULT_CAP }
            }
        }
        let s = rx.target
        if s == null { return true }
        if rx.cap > 0 and s.queued() >= rx.cap {
            if not rx.stream.reliable { return true }
            rx.stream.next -= 1
            return false
        }
        if not rx.fresh(pseq) {
            self.rt.ctx.security.rejected += 1
            return true
        }
        let expires = if rx.lifespan > 0 {
            self.rt.domain.time.system_ns() + rx.lifespan
        } else {
            0
        }
        s.enqueue(
            [DATA, rx.sub, payload, ts, rx.gid_id, pseq, ENC_NATIVE, expires, null, 0],
            rx.gid
        )
        if rx.atom != null { rx.atom.store(monotonic_ns()) }
        if rx.stream.lost > rx.lost_told {
            s.note_lost(rx.stream.lost - rx.lost_told)
            rx.lost_told = rx.stream.lost
        }
        return true
    }

    fn deliver(self, g: dict[str, any], rk: str, rx: _Rx) -> void {
        let st = rx.stream
        let s = self.rt.subs.get(rx.sub)
        let p = g["endpoints"].get(rx.gid_id)
        if s == null or p == null { return }
        let keep_all = s.qos.history.ordinal() == 2
        let cap = if s.qos.depth > 0 { s.qos.depth } else { KEEP_ALL_DEFAULT_CAP }
        let lifespan = p["qos"]["lifespan"]
        let assert_ = g.get("net_assert")
        var blocked = false
        let was_stalled = self.stalled.has(rk)
        loop {
            let nx = st.peek()
            if nx == null { break }
            let (seq, sample) = nx
            if keep_all and s.queued() >= cap {
                if st.reliable {
                    blocked = true
                    break
                }
                st.delivered(seq)
                continue
            }
            let data = rx.open(seq, sample.pseq, sample.ts, sample.payload)
            if data == null or not rx.fresh(sample.pseq) {
                self.rt.ctx.security.rejected += 1
                st.delivered(seq)
                continue
            }
            let expires = if lifespan > 0 { self.rt.domain.time.system_ns() + lifespan } else { 0 }
            let entry: list[any] = [
                DATA,
                rx.sub,
                data,
                sample.ts,
                rx.gid_id,
                sample.pseq,
                ENC_NATIVE,
                expires,
                null,
                0,
            ]
            s.enqueue(entry, p["gid"])
            st.delivered(seq)
            if assert_ != null {
                let a = assert_.get(rx.gid_id)
                if a != null { a.store(monotonic_ns()) }
            }
        }
        if st.lost > rx.lost_told {
            s.note_lost(st.lost - rx.lost_told)
            rx.lost_told = st.lost
        }
        if blocked {
            self.stalled[rk] = true
        } elif was_stalled {
            self.stalled.remove(rk)
            if st.reliable {
                let (next, missing) = st.acknack(monotonic_ns())
                self.send(
                    rx.ip,
                    rx.port,
                    [acknack_frame(rx.sub, rx.pub_id, next, missing)],
                    rx.macs
                )
            }
        }
    }

    #: Close the socket.
    pub fn close(self) -> void { self.sock.close() }
}
