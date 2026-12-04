#: The network isolate of a process: the retransmit side of RELIABLE streams, paced sends to other
#: hosts, wake-ups for isolates asleep on their network sockets, and the per-host gossip speaker.
from std.json import parse, stringify
from std.net import UdpSocket, Poller, READABLE
from std.time import monotonic_ns
from .jaiwire import Batch, Sample, TxStream, RxStream, RateControl, parse_header, parse_frames, sample_frames
from .jaiwire import frag_datagrams, fits_one, mtu_for, ping_frame, is_loopback, is_ipv6, MAGIC, VERSION, ACK_REQ
from .jaiwire import acknack_frame, K_DATA, K_FRAG, K_HB, K_ACKNACK
from .log import Logger
from .network import NetConfig, NetShared, CMD_OPEN, CMD_CLOSE, CMD_SAMPLE, CMD_RAW, CMD_RX
from .netrx import Fault

const NET: int = 3
const NET_LOST: int = 4
const ENC_NATIVE: int = 1
const BURST: int = 64
const SPIN_MAX_NS: int = 0
const SPIN_MIN_NS: int = 0
const ELECT_NS: int = 500_000_000
const SCOUT_NS: int = 1_000_000_000
const REQ_NS: int = 50_000_000
const KEEP_ALL_DEFAULT_CAP: int = 1000
const RECV_MAX: int = 65536
const PING_NS: int = 2_000_000_000
const RATE_BURST: float = 65_536.0
const GRAPH_NS: int = 20_000_000

#: Entry point of the network isolate (spawned by `Context`).
const REPLAY_WINDOW_NS: int = 2_000_000_000
const REPLAY_FIRST_NS: int = 30_000_000_000

pub fn net_main(
    ctx: any,
    shared: NetShared,
    cfg: NetConfig,
    data: UdpSocket,
    poller: Poller
) -> void {
    let d = NetDaemon(ctx, shared, cfg, data, poller)
    try {
        d.run()
    } catch err: Error {
        Logger("jairos.net").error(f"the network isolate stopped: {err}")
    } finally {
        d.close()
    }
}

#: The network isolate's state and loop.
pub class NetDaemon {
    let ctx: any
    let domain: any
    let reg: any
    let shared: NetShared
    let cfg: NetConfig
    let data: UdpSocket
    let poller: Poller
    var tx: dict[int, TxStream]
    var tx_by_key: dict[str, TxStream]
    var wakers: dict[int, int]
    var out: dict[str, Batch]
    var backlog: dict[str, list[bytes]]
    var where_: dict[str, (str, int)]
    var rate: dict[str, float]
    var queued: dict[str, int]
    var tokens: dict[str, float]
    var refilled: dict[str, int]
    var control: dict[str, RateControl]
    let rate_max: float
    var spin: int
    var next_hb: int
    var gossip: Gossip?
    var next_elect: int
    var fault: Fault?

    pub fn init(
        self,
        ctx: any,
        shared: NetShared,
        cfg: NetConfig,
        data: UdpSocket,
        poller: Poller
    ) {
        self.ctx = ctx
        self.domain = ctx.domain
        self.reg = ctx.domain.host.reg
        self.shared = shared
        self.cfg = cfg
        self.data = data
        self.poller = poller
        self.poller.register(data, READABLE)
        self.tx = {}
        self.tx_by_key = {}
        self.wakers = {}
        self.out = {}
        self.backlog = {}
        self.where_ = {}
        self.rate = {}
        self.queued = {}
        self.tokens = {}
        self.refilled = {}
        self.control = {}
        self.rate_max = float(cfg.rate_mbps) * 125_000.0
        self.spin = 0
        self.next_hb = 0
        self.gossip = null
        self.next_elect = 0
        self.fault = if cfg.fault != "" { Fault(cfg.fault) } else { null }
    }

    #: Serve until the context shuts down.
    pub fn run(self) -> void {
        var idle_since = monotonic_ns()
        loop {
            if not self.ctx.ok() or self.shared.stop.load() != 0 { return }
            let now = monotonic_ns()
            var n = self.commands()
            n += self.receive()
            self.timers(now)
            self.send_out()
            if n > 0 {
                let waited = now - idle_since
                if waited < SPIN_MAX_NS { self.spin = min(SPIN_MAX_NS, max(self.spin, waited * 2)) }
                idle_since = monotonic_ns()
                continue
            }
            if self.backlog.len() > 0 {
                self.wait_poll(0.0005)
                continue
            }
            if monotonic_ns() - idle_since < self.spin { continue }
            self.spin = max(SPIN_MIN_NS, self.spin // 2)
            self.shared.sleeping.store(1)
            if self.shared.commands.len() == 0 {
                var timeout = 0.05
                if self.next_hb > 0 {
                    let left = float(self.next_hb - monotonic_ns()) / 1_000_000_000.0
                    if left < timeout { timeout = max(0.0, left) }
                }
                self.wait_poll(timeout)
            }
            self.shared.sleeping.store(0)
            idle_since = monotonic_ns()
        }
    }

    fn wait_poll(self, timeout: float) -> void {
        for (fd, _events) in self.poller.wait(timeout) {
            let slot = self.wakers.get(fd)
            if slot == null { continue }
            self.poller.unregister(fd)
            self.reg.ring(slot)
        }
    }

    #: Stop gossiping, drop the records this process imported and close the sockets.
    pub fn close(self) -> void {
        let g = self.gossip
        if g != null { g.stop(self.reg.pid) }
        self.data.close()
        self.poller.close()
    }

    fn batch(self, ip: str, port: int) -> Batch {
        let k = f"{ip}:{port}"
        let found = self.out.get(k)
        if found != null { return found }
        let b = Batch(
            self.shared.domain_id,
            self.shared.key,
            mtu_for(ip, self.cfg.mtu, self.shared.like_remote)
        )
        self.out[k] = b
        self.where_[k] = (ip, port)
        return b
    }

    fn commands(self) -> int {
        var n = 0
        loop {
            let (got, cmd) = self.shared.commands.try_recv()
            if not got { break }
            n += 1
            let c: any = cmd
            let kind = c[0]
            if kind == CMD_SAMPLE {
                let sample = Sample(c[1], c[2], c[3])
                let now = monotonic_ns()
                for d in c[4] {
                    let t = self.tx.get(d[0])
                    if t == null { continue }
                    let s: TxStream = t
                    s.store(d[1], sample, now)
                    if not d[2] {
                        if fits_one(sample.payload.len(), s.mtu) {
                            let b = self.batch(s.ip, s.port)
                            for f in sample_frames(
                                s.sub,
                                s.pub_id,
                                d[1],
                                sample.pseq,
                                sample.ts,
                                sample.payload,
                                s.mtu
                            ) {
                                b.add(f)
                            }
                        } else {
                            let head: list[any] = [
                                MAGIC,
                                VERSION,
                                self.shared.domain_id,
                                self.shared.key,
                            ]
                            let ask = if s.wants_ack(d[1]) { ACK_REQ } else { 0 }
                            for dg in frag_datagrams(
                                head,
                                s.sub,
                                s.pub_id,
                                d[1],
                                sample.pseq,
                                sample.ts,
                                sample.payload,
                                s.mtu,
                                ask
                            ) {
                                self.queue_raw(s.ip, s.port, dg)
                            }
                        }
                    }
                    if s.hb_due >= 0 and (self.next_hb == 0 or s.hb_due < self.next_hb) {
                        self.next_hb = s.hb_due
                    }
                }
            } elif kind == CMD_OPEN {
                let s = TxStream(c[1], c[2], c[3], c[5], c[6], c[7], c[8], c[9], c[10])
                s.macs = c[11]
                s.mtu = mtu_for(s.ip, self.cfg.mtu, self.shared.like_remote)
                self.tx[c[1]] = s
                self.tx_by_key[f"{c[4]}:{c[5]}:{c[6]}"] = s
            } elif kind == CMD_CLOSE {
                let t = self.tx.get(c[1])
                if t != null {
                    self.tx.remove(c[1])
                    for k in self.tx_by_key.keys() {
                        if self.tx_by_key[k].sid == c[1] { self.tx_by_key.remove(k) }
                    }
                }
            } elif kind == CMD_RX {
                self.wakers[c[1]] = c[2]
            } elif kind == CMD_RAW {
                self.queue_raw(c[1], c[2], c[3])
            }
        }
        return n
    }

    fn queue_raw(self, ip: str, port: int, d: bytes) -> void {
        let k = f"{ip}:{port}"
        self.where_[k] = (ip, port)
        var q = self.backlog.get(k)
        if q == null {
            q = []
            self.backlog[k] = q
        }
        let list_: list[bytes] = q
        list_.push(d)
        self.queued[k] = (self.queued.get(k) ?? 0) + d.len()
    }

    fn queue_delay(self, ip: str, port: int) -> int {
        let k = f"{ip}:{port}"
        let bytes_ = self.queued.get(k) ?? 0
        if bytes_ == 0 { return 0 }
        let r = self.rate.get(k) ?? self.rate_max
        return int(float(bytes_) / r * 1_000_000_000.0)
    }

    fn send_out(self) -> void {
        for (k, b) in self.out.items() {
            if not b.pending() { continue }
            let (ip, port) = self.where_[k]
            for d in b.take() { self.queue_raw(ip, port, d) }
        }
        if self.backlog.len() == 0 { return }
        let now = monotonic_ns()
        for k in self.backlog.keys() {
            let q: list[bytes] = self.backlog[k]
            let (ip, port) = self.where_[k]
            let paced = not is_loopback(ip) or self.shared.like_remote
            var budget = 0.0
            if paced {
                let r = self.rate.get(k) ?? self.rate_max
                let last = self.refilled.get(k) ?? now
                budget = min(
                    RATE_BURST,
                    (self.tokens.get(k) ?? RATE_BURST) +
                        r * float(now - last) / 1_000_000_000.0
                )
                self.refilled[k] = now
            }
            var i = 0
            while i < q.len() and i < BURST {
                if paced and budget < float(q[i].len()) { break }
                let n = __prim__.net_send_to(self.data.fd, q[i], ip, port)
                if n < 0 and __prim__.net_error_kind(-n) == 1 { break }
                if paced { budget -= float(q[i].len()) }
                i += 1
            }
            if paced { self.tokens[k] = budget }
            var sent_bytes = 0
            for j in 0..i { sent_bytes += q[j].len() }
            self.queued[k] = max(0, (self.queued.get(k) ?? 0) - sent_bytes)
            if i >= q.len() {
                self.backlog.remove(k)
            } else {
                self.backlog[k] = q.slice(i, q.len())
            }
        }
    }

    fn adapt_rate(self, s: TxStream) -> void {
        if s.rtt_sample <= 0 and s.loss == 0.0 { return }
        let k = f"{s.ip}:{s.port}"
        var c = self.control.get(k)
        if c == null {
            c = RateControl(self.rate_max)
            self.control[k] = c
        }
        let rc: RateControl = c
        self.rate[k] = rc.update(s.rtt_sample, s.rtt, s.loss, monotonic_ns())
    }

    fn receive(self) -> int {
        var n = 0
        while n < 256 {
            let got = __prim__.net_recv_from(self.data.fd, RECV_MAX, 0)
            if isinstance(got, int) { break }
            n += 1
            var d: bytes = got[0]
            if self.fault != null {
                let f: any = self.fault
                let passed = f.filter(d)
                if passed == null { continue }
                d = passed
            }
            let head = parse_header(d)
            if head == null { continue }
            let (dom, key) = head
            if dom != self.shared.domain_id { continue }
            self.datagram(key, d)
        }
        let gs = self.gossip
        if gs != null { n += gs.receive(monotonic_ns()) }
        return n
    }

    fn datagram(self, key: int, d: bytes) -> void {
        for f in parse_frames(d) {
            if f.kind == K_ACKNACK {
                let t = self.tx_by_key.get(f"{key}:{f.sub}:{f.pub_id}")
                if t == null { continue }
                let s: TxStream = t
                if s.macs != null {
                    if not f.fresh(s.macs, d, s.ctl_last) { continue }
                    s.ctl_last = f.counter
                }
                let resend = s.on_acknack(
                    f.a,
                    f.missing,
                    s.mtu,
                    monotonic_ns(),
                    256,
                    self.queue_delay(s.ip, s.port)
                )
                self.adapt_rate(s)
                if resend.len() > 0 {
                    let b = self.batch(s.ip, s.port)
                    for r in resend { b.add(r) }
                }
                if s.hb_due >= 0 and (self.next_hb == 0 or s.hb_due < self.next_hb) {
                    self.next_hb = s.hb_due
                }
                continue
            }
        }
    }

    fn timers(self, now: int) -> void {
        if self.next_hb > 0 and now >= self.next_hb {
            var next = 0
            for s in self.tx.values() {
                let hb = s.heartbeat(now, self.queue_delay(s.ip, s.port))
                if hb != null { self.batch(s.ip, s.port).add_signed(hb, s.macs) }
                if s.hb_due >= 0 and (next == 0 or s.hb_due < next) { next = s.hb_due }
            }
            self.next_hb = next
        }
        if self.gossip == null {
            if now >= self.next_elect {
                self.next_elect = now + ELECT_NS
                let gs = Gossip.try_start(
                    self.reg,
                    self.cfg,
                    self.shared.domain_id,
                    self.poller,
                    self.ctx.security
                )
                if gs != null { gs.adopt(now) }
                self.gossip = gs
            }
        } else {
            let gs: any = self.gossip
            gs.tick(now)
            let due = gs.next_due
            if self.next_hb == 0 or due < self.next_hb { self.next_hb = due }
        }
    }
}

class _Remote {
    pub let host: int
    pub var epoch: int
    pub var have: int
    pub var ip: str
    pub var port: int
    pub var last_seen: int
    pub var last_req: int
    pub var slots: dict[str, int]
    pub var hashes: dict[str, str]
    pub var pids: dict[str, int]
    pub var stage: list[list[any]]
    pub var stage_to: int
    pub var stage_full: bool

    pub fn init(self, host: int, ip: str, port: int) {
        self.host = host
        self.epoch = -1
        self.have = 0
        self.ip = ip
        self.port = port
        self.last_seen = 0
        self.last_req = 0
        self.slots = {}
        self.hashes = {}
        self.pids = {}
        self.stage = []
        self.stage_to = -1
        self.stage_full = false
    }
}

fn _kind_rank(k: str) -> int {
    if k == "net" or k == "id" { return 0 }
    if k == "node" { return 1 }
    if k == "sub" { return 2 }
    if k == "pub" { return 3 }
    return 4
}

fn _record_key(pid: int, rec: dict[str, any]) -> str? {
    let k = rec["k"]
    if k == "net" { return f"{pid}a" }
    if k == "id" { return f"{pid}d" }
    if k == "node" { return f"{pid}n{rec["id"]}" }
    if k == "pub" or k == "sub" { return f"{pid}e{rec["id"]}" }
    if k == "incompat" {
        return f"{pid}i{rec.get("target_host") ?? 0}:{rec["target_pid"]}:{rec["target"]}"
    }
    return null
}

#: Per-host discovery, run by the one process that holds the domain's discovery port on this host:
#: versioned deltas of the host registry to peers (static, learned, or scouted by multicast),
#: imports of theirs into the registry, and leases that drop a silent host's records.
pub class Gossip {
    let reg: any
    let cfg: NetConfig
    let domain_id: int
    let sock: UdpSocket
    let msock: UdpSocket?
    pub let host: int
    pub let epoch: int
    var hv: int
    var recs: dict[str, list[any]]
    var tombs: dict[str, int]
    var reg_seen: int
    var peers: dict[str, (str, int)]
    var shared_from: int
    var remotes: dict[int, _Remote]
    var next_hb: int
    var next_scout: int
    var scouts: int
    pub var next_due: int
    #: This process's security when it has some: then every datagram is signed and hosts that
    #: proved their speaker's identity (in `signers`) are believed only when signed.
    pub var sec: any
    var signers: dict[int, dict[str, any]]
    var sent_n: int
    var heard_n: dict[int, int]
    var recent_n: dict[int, dict[int, bool]]

    pub fn init(
        self,
        reg: any,
        cfg: NetConfig,
        domain_id: int,
        sock: UdpSocket,
        msock: UdpSocket?
    ) {
        self.reg = reg
        self.cfg = cfg
        self.domain_id = domain_id
        self.sock = sock
        self.msock = msock
        self.host = reg.host_id()
        self.epoch = __prim__.random_u64() & 0x3FFFFFFF | 1
        self.hv = 0
        self.recs = {}
        self.tombs = {}
        self.reg_seen = -1
        self.peers = {}
        self.shared_from = 0
        for (ip, port) in cfg.peers { self.add_peer(ip, port) }
        self.remotes = {}
        self.next_hb = 0
        self.next_scout = 0
        self.scouts = 0
        self.next_due = 0
        self.sec = null
        self.signers = {}
        self.sent_n = 0
        self.heard_n = {}
        self.recent_n = {}
    }

    #: Take the discovery port if it is free; null when another process on this host has it.
    pub static fn try_start(
        reg: any,
        cfg: NetConfig,
        domain_id: int,
        poller: Poller,
        sec: any = null
    ) -> Gossip? {
        if sec != null and not sec.speaks() { return null }
        let s = UdpSocket(is_ipv6(cfg.address))
        try {
            s.bind(cfg.address, cfg.port)
        } catch _e: Error {
            s.close()
            return null
        }
        s.set_nonblocking(true)
        var m: UdpSocket? = null
        if cfg.multicast and not is_ipv6(cfg.address) {
            let ms = UdpSocket()
            try {
                ms.set_reuse_addr()
                ms.set_reuse_port()
                ms.bind(cfg.group, cfg.scout_port)
                ms.join_multicast(cfg.group, cfg.address)
                ms.set_nonblocking(true)
                m = ms
            } catch _e2: Error {
                ms.close()
            }
            s.set_multicast_interface(cfg.address)
            s.set_multicast_ttl(1)
            s.set_multicast_loop(true)
        }
        poller.register(s, READABLE)
        if m != null { poller.register(m, READABLE) }
        let g = Gossip(reg, cfg, domain_id, s, m)
        g.sec = sec
        return g
    }

    fn add_peer(self, ip: str, port: int) -> bool {
        if ip == self.cfg.address and port == self.cfg.port { return false }
        let k = f"{ip}:{port}"
        if self.peers.has(k) { return false }
        self.peers[k] = (ip, port)
        return true
    }

    fn send(self, msg: dict[str, any], ip: str, port: int) -> void {
        msg["d"] = self.domain_id
        msg["h"] = self.host
        if self.sec != null {
            self.sent_n = max(self.sent_n + 1, __prim__.time_wall())
            msg["n"] = self.sent_n
        }
        var text = stringify(msg)
        if self.sec != null { text = text + "\n" + self.sec.sign_text(text) }
        let _n = __prim__.net_send_to(self.sock.fd, bytes(text), ip, port)
    }

    fn hello(self) -> dict[str, any] {
        var known: list[list[any]] = []
        let all = self.peers.values()
        let n = all.len()
        if n > 0 {
            for i in 0..min(n, 16) {
                let (ip, port) = all[(self.shared_from + i) % n]
                known.push([ip, port])
            }
            self.shared_from = (self.shared_from + 16) % n
        }
        var hb: dict[str, any] = {
            "t": "hb",
            "e": self.epoch,
            "v": self.hv,
            "a": [self.cfg.address, self.cfg.port],
            "p": known,
        }
        if self.sec != null { hb["who"] = self.sec.signer() }
        return hb
    }

    #: Periodic work at `now`: registry changes, heartbeats, scouting, leases.
    pub fn tick(self, now: int) -> void {
        self.rebuild()
        let period = max(20_000_000, self.cfg.lease_ms * 1_000_000 // 10)
        if now >= self.next_hb {
            self.next_hb = now + period
            let hb = self.hello()
            for (ip, port) in self.peers.values() { self.send(hb, ip, port) }
        }
        let ms = self.msock
        if ms != null and now >= self.next_scout {
            self.scouts += 1
            let step = if self.scouts < 5 { 50_000_000 * self.scouts } else { SCOUT_NS }
            self.next_scout = now + step
            self.send(
                {"t": "scout", "a": [self.cfg.address, self.cfg.port]},
                self.cfg.group,
                self.cfg.scout_port
            )
        }
        let lease = self.cfg.lease_ms * 1_000_000
        var dropped = false
        for h in self.remotes.keys() {
            let r = self.remotes[h]
            if r.last_seen > 0 and now - r.last_seen > lease {
                self.forget(r)
                self.remotes.remove(h)
                self.signers.remove(h)
                dropped = true
            }
        }
        if dropped { self.reg.bump() }
        var due = self.next_hb
        if ms != null and self.next_scout < due { due = self.next_scout }
        self.next_due = due
    }

    fn rebuild(self) -> void {
        let seen = self.reg.changes()
        if seen == self.reg_seen { return }
        self.reg_seen = seen
        var net_pids: dict[int, bool] = {}
        let entries = self.reg.entries()
        for (_slot, owner, rec) in entries {
            if rec.get("host") == null and rec["k"] == "net" { net_pids[owner] = true }
        }
        var cur: dict[str, list[any]] = {}
        for (_slot, owner, rec) in entries {
            if rec.get("host") != null or not net_pids.has(owner) { continue }
            let key = _record_key(owner, rec)
            if key == null { continue }
            cur[key] = [owner, stringify(rec), _kind_rank(rec["k"])]
        }
        var fresh: list[(int, str)] = []
        for (key, v) in cur.items() {
            let old = self.recs.get(key)
            if old == null or old[2] != v[1] { fresh.push((v[2], key)) }
        }
        for (_rank, key) in sorted(fresh, |x| x[0]) {
            self.hv += 1
            let v = cur[key]
            self.recs[key] = [self.hv, v[0], v[1]]
            self.tombs.remove(key)
        }
        for key in self.recs.keys() {
            if not cur.has(key) {
                self.hv += 1
                self.recs.remove(key)
                self.tombs[key] = self.hv
            }
        }
        if fresh.len() > 0 { self.next_hb = 0 }
    }

    #: Read pending discovery datagrams. Returns how many.
    pub fn receive(self, now: int) -> int {
        var n = self.drain(self.sock, now)
        let ms = self.msock
        if ms != null { n += self.drain(ms, now) }
        return n
    }

    fn drain(self, s: UdpSocket, now: int) -> int {
        var n = 0
        while n < 64 {
            let got = __prim__.net_recv_from(s.fd, 65536, 0)
            if isinstance(got, int) { break }
            n += 1
            var msg: any = null
            var text = ""
            var sig: str? = null
            try {
                text = got[0].decode()
                let cut = text.rfind("\n")
                if cut > 0 {
                    sig = text.slice(cut + 1, text.len())
                    text = text.slice(0, cut)
                }
                msg = parse(text)
            } catch _e: Error {
                continue
            }
            if not msg is dict or msg.get("d") != self.domain_id or msg.get("h") == self.host {
                continue
            }
            if not self.believed(msg, text, sig) { continue }
            self.handle(msg, now)
        }
        return n
    }

    fn believed(self, msg: dict[str, any], text: str, sig: str?) -> bool {
        let sec = self.sec
        if sec == null { return true }
        let h = msg["h"]
        let known = self.signers.get(h)
        if sig == null { return known == null }
        let who = msg.get("who")
        if who is dict and sec.signed_by(who, text, sig, false) {
            if not sec.may_speak(who) or not self.fresh_n(h, msg.get("n")) { return false }
            if known == null or known.get("csig") != who.get("csig") { self.signers[h] = who }
            return true
        }
        return known != null and
            sec.signed_by(known, text, sig, false) and
            self.fresh_n(h, msg.get("n"))
    }

    fn fresh_n(self, h: int, n: any) -> bool {
        if not n is int { return false }
        let last = self.heard_n.get(h)
        if last == null {
            if n < __prim__.time_wall() - REPLAY_FIRST_NS { return false }
            self.heard_n[h] = n
            self.recent_n[h] = {n: true}
            return true
        }
        let recent = self.recent_n[h]
        if n <= last - REPLAY_WINDOW_NS or recent.has(n) { return false }
        recent[n] = true
        if n > last {
            self.heard_n[h] = n
            for k in recent.keys() { if k <= n - REPLAY_WINDOW_NS { recent.remove(k) } }
        }
        return true
    }

    fn remote(self, h: int, addr: list[any]) -> _Remote {
        var r = self.remotes.get(h)
        if r == null {
            r = _Remote(h, addr[0], addr[1])
            self.remotes[h] = r
        }
        let rem: _Remote = r
        rem.ip = addr[0]
        rem.port = addr[1]
        return rem
    }

    fn handle(self, msg: dict[str, any], now: int) -> void {
        let t = msg.get("t")
        let h = msg["h"]
        if t == "scout" {
            let a = msg["a"]
            if self.add_peer(a[0], a[1]) { self.next_hb = 0 }
            self.send(self.hello(), a[0], a[1])
            return
        }
        if t == "hb" {
            let a = msg["a"]
            if self.add_peer(a[0], a[1]) { self.send(self.hello(), a[0], a[1]) }
            for p in msg.get("p") ?? [] { self.add_peer(p[0], p[1]) }
            let r = self.remote(h, a)
            r.last_seen = now
            if msg["e"] != r.epoch {
                r.epoch = msg["e"]
                r.have = 0
                r.last_req = 0
            }
            if msg["v"] > r.have and now - r.last_req >= REQ_NS {
                r.last_req = now
                r.stage = []
                r.stage_to = -1
                self.send(
                    {
                        "t": "req",
                        "to": h,
                        "e": r.epoch,
                        "since": r.have,
                        "a": [self.cfg.address, self.cfg.port],
                    },
                    a[0],
                    a[1]
                )
            }
            return
        }
        if t == "req" {
            if msg["to"] != self.host or msg["e"] != self.epoch { return }
            self.rebuild()
            let a = msg["a"]
            self.sync_to(msg["since"], a[0], a[1])
            return
        }
        if t == "sync" {
            let r = self.remotes.get(h)
            if r == null { return }
            let rem: _Remote = r
            rem.last_seen = now
            if msg["e"] != rem.epoch { return }
            let start = msg["from"]
            let expect = if rem.stage_to < 0 { rem.have } else { rem.stage_to }
            if start != 0 and start != expect {
                rem.stage = []
                rem.stage_to = -1
                rem.stage_full = false
                return
            }
            if start == 0 {
                rem.stage = []
                rem.stage_full = true
            }
            rem.stage.push(msg["r"])
            rem.stage_to = msg["to"]
            if msg["last"] == true {
                self.apply(rem, rem.stage_full)
                rem.stage_full = false
                rem.have = msg["to"]
                rem.stage = []
                rem.stage_to = -1
                rem.last_req = 0
            }
            return
        }
        if t == "bye" {
            let r = self.remotes.get(h)
            if r == null { return }
            let rem: _Remote = r
            let gone = msg.get("pid") ?? -1
            for key in rem.slots.keys() {
                if rem.pids.get(key) == gone {
                    self.reg.drop_any(rem.slots[key])
                    rem.slots.remove(key)
                    rem.hashes.remove(key)
                    rem.pids.remove(key)
                }
            }
            self.reg.bump()
        }
    }

    fn sync_to(self, since: int, ip: str, port: int) -> void {
        var items: list[list[any]] = []
        var full = since == 0
        if not full {
            for (key, ver) in self.tombs.items() {
                if ver > since { items.push([key, ver, 0, ""]) }
            }
        }
        for (key, v) in self.recs.items() {
            if v[0] > since { items.push([key, v[0], v[1], v[2]]) }
        }
        items = sorted(items, |x| x[1])
        var lo = if full { 0 } else { since }
        var chunk: list[list[any]] = []
        var size = 0
        let limit = self.cfg.mtu - (if self.sec != null { 260 } else { 120 })
        var i = 0
        loop {
            let at_end = i >= items.len()
            if not at_end {
                let it = items[i]
                let n = it[0].len() + it[3].len() + 24
                if chunk.len() > 0 and size + n > limit {
                    let to = chunk[chunk.len() - 1][1]
                    self.send(
                        {
                            "t": "sync",
                            "e": self.epoch,
                            "from": lo,
                            "to": to,
                            "r": chunk,
                            "last": false,
                        },
                        ip,
                        port
                    )
                    lo = to
                    chunk = []
                    size = 0
                }
                chunk.push(it)
                size += n
                i += 1
                continue
            }
            self.send(
                {"t": "sync", "e": self.epoch, "from": lo, "to": self.hv, "r": chunk, "last": true},
                ip,
                port
            )
            break
        }
    }

    fn apply(self, r: _Remote, reset: bool) -> void {
        var listed: dict[str, bool] = {}
        for chunk in r.stage {
            for it in chunk {
                let key: str = it[0]
                listed[key] = true
                let old = r.slots.get(key)
                if it[3] == "" {
                    if old != null {
                        self.reg.drop_any(old)
                        r.slots.remove(key)
                        r.hashes.remove(key)
                        r.pids.remove(key)
                    }
                    continue
                }
                let digest = __prim__.bytes_sha256(it[3]).hex().slice(0, 16)
                if old != null and r.hashes.get(key) == digest { continue }
                let rec = parse(it[3])
                rec["host"] = r.host
                rec["hpid"] = it[2]
                rec["gk"] = key
                rec["gh"] = digest
                try {
                    r.slots[key] = self.reg.put(rec, true)
                } catch _e: Error {
                    continue
                }
                r.hashes[key] = digest
                r.pids[key] = it[2]
                if old != null { self.reg.drop_any(old) }
            }
        }
        if reset {
            for key in r.slots.keys() {
                if not listed.has(key) {
                    self.reg.drop_any(r.slots[key])
                    r.slots.remove(key)
                    r.hashes.remove(key)
                    r.pids.remove(key)
                }
            }
        }
        self.reg.bump()
    }

    fn forget(self, r: _Remote) -> void {
        for slot in r.slots.values() { self.reg.drop_any(slot) }
        r.slots = {}
        r.hashes = {}
        r.pids = {}
    }

    #: Take over the records an earlier speaker on this host imported (they stay listed while the
    #: speaker changes, so other hosts' endpoints do not flap); each host gets a lease to show up.
    pub fn adopt(self, now: int) -> void {
        for (slot, owner, rec) in self.reg.entries() {
            if owner != 0 or rec.get("host") == null or rec.get("gk") == null { continue }
            let h = rec["host"]
            var r = self.remotes.get(h)
            if r == null {
                r = _Remote(h, "", 0)
                self.remotes[h] = r
            }
            let rem: _Remote = r
            rem.last_seen = now
            let key: str = rec["gk"]
            let old = rem.slots.get(key)
            if old != null { self.reg.drop_any(old) }
            rem.slots[key] = slot
            rem.hashes[key] = rec["gh"]
            rem.pids[key] = rec["hpid"]
        }
    }

    #: Tell every peer this process is leaving. The imported records stay for the next speaker on
    #: this host, which adopts them, unless no other process here is on the network.
    pub fn stop(self, pid: int) -> void {
        for (ip, port) in self.peers.values() { self.send({"t": "bye", "pid": pid}, ip, port) }
        var others = false
        for (_slot, owner, rec) in self.reg.entries() {
            if owner != pid and owner != 0 and rec["k"] == "net" and rec.get("host") == null {
                others = true
            }
        }
        if not others {
            for r in self.remotes.values() { self.forget(r) }
            self.reg.bump()
        }
        self.sock.close()
        let ms = self.msock
        if ms != null { ms.close() }
    }
}
