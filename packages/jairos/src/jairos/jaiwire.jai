#: jaiwire, the UDP protocol between hosts: datagram and frame codecs, batching per destination,
#: fragmentation, and the per-stream reliability state machines (no sockets, time passed in).
from std.isolate import Atomic
from std.time import monotonic_ns
from .netsec import mac16, mac_ok

var _counter = 0

#: The first two bytes of every jaiwire datagram ("JW").
pub const MAGIC: int = 0x4A57
#: The protocol version every datagram carries.
pub const VERSION: int = 1
#: Datagram header: magic, version, domain id, sender process key.
pub const HEADER_FMT: str = "HBBI"
#: Size of the datagram header.
pub const HEADER_BYTES: int = 8
#: A whole sample: kind, subscription, publisher, stream sequence, publish sequence, source stamp, payload.
pub const DATA_FMT: str = "BIIIIq*B"
#: A datagram that carries exactly one DATA frame.
pub const HEADER_DATA_FMT: str = "HBBIBIIIIq*B"
#: Size of a DATA frame without its payload.
pub const DATA_BYTES: int = 29
#: One fragment: the DATA fields plus total length, index and count.
pub const FRAG_FMT: str = "BIIIIqIHH*B"
#: The FRAG fields up to and including the chunk length, so the chunk can be read in place.
pub const FRAG_HEAD_FMT: str = "BIIIIqIHHI"
#: Size of a FRAG frame without its chunk.
pub const FRAG_BYTES: int = 37
#: Heartbeat: kind, subscription, publisher, first sequence still held, last sequence sent.
pub const HB_FMT: str = "BIIII"
#: Size of a heartbeat frame.
pub const HB_BYTES: int = 17
#: Acknack: kind, subscription, publisher, next expected sequence, entry count, then per entry the
#: sequence, a fragment count and that many fragment indices (no indices: the whole sample).
pub const ACKNACK_FMT: str = "BIIIH"
#: Size of an acknack frame with no entries.
pub const ACKNACK_BYTES: int = 15
#: Frame kind: a whole sample.
pub const K_DATA: int = 1
#: Frame kind: one fragment of a sample.
pub const K_FRAG: int = 2
#: Frame kind: a heartbeat.
pub const K_HB: int = 3
#: Frame kind: an acknack.
pub const K_ACKNACK: int = 4
#: An empty frame a receiver sends to every remote process it knows, so stateful filters on its
#: side (Tailscale, NAT) let that process's datagrams in.
pub const K_PING: int = 5
#: Frame kind: the MAC of the frame before it (secured streams' heartbeats and acknacks).
pub const K_MAC: int = 6
#: MAC frame: kind, the sender's control counter (strictly increasing, inside the MAC) and the
#: 16-byte tag.
pub const MAC_FMT: str = "Bq*B"
#: Size of a MAC frame.
pub const MAC_BYTES: int = 29
#: Set on the kind byte when the sender wants an acknack right away.
pub const ACK_REQ: int = 0x80
#: Default datagram size limit in bytes (UDP payload) towards other hosts: fits a 1280-byte path
#: (Tailscale, WireGuard, IPv6 minimum) without IP fragmentation, which loses whole datagrams.
pub const DEFAULT_MTU: int = 1200
#: Datagram size limit towards loopback addresses, where the kernel moves large datagrams whole.
pub const LOOPBACK_MTU: int = 60000
const MAX_NACK_SEQS: int = 64
const MAX_NACK_FRAGS: int = 256
const MAX_PARTS: int = 64
const HB_FIRST_NS: int = 2_000_000
const HB_MAX_NS: int = 250_000_000
const NACK_GAP_NS: int = 2_000_000
const RATE_FLOOR: float = 0.0625
const RATE_STEP: float = 0.05
const QUEUE_TARGET_NS: int = 2_000_000
const LOSS_CONGESTION: float = 0.3
const BASE_RTT_NS: int = 10_000_000_000

#: Whether `ip` is a loopback address (127.0.0.0/8 or ::1).
pub fn is_loopback(ip: str) -> bool { return ip.starts_with("127.") or ip == "::1" }

#: Whether `ip` is an IPv6 address.
pub fn is_ipv6(ip: str) -> bool { return ip.contains(":") }

#: The datagram size limit towards `ip`: `LOOPBACK_MTU` for loopback (unless `like_remote`, as
#: under fault injection), else `mtu`.
pub fn mtu_for(ip: str, mtu: int, like_remote: bool = false) -> int {
    if is_loopback(ip) and not like_remote { return max(mtu, LOOPBACK_MTU) }
    return mtu
}

#: Every fragment of a sample (or those in `only`) as finished datagrams, one fragment each:
#: `head` is the datagram header values (magic, version, domain id, sender key).
pub fn frag_datagrams(
    head: list[any],
    sub: int,
    pub_id: int,
    seq: int,
    pseq: int,
    ts: int,
    payload: bytes,
    mtu: int,
    flags: int = 0
) -> list[bytes] {
    let size = frag_size(mtu)
    let total = payload.len()
    let count = (total + size - 1) // size
    let fmt = HEADER_FMT + FRAG_FMT
    var out: list[bytes] = []
    for i in 0..count {
        let start = i * size
        let kind = if i == count - 1 { K_FRAG | flags } else { K_FRAG }
        let chunk = payload.slice(start, min(total, start + size))
        out.push(
            __prim__.bytes_pack(
                0,
                fmt,
                [
                    head[0],
                    head[1],
                    head[2],
                    head[3],
                    kind,
                    sub,
                    pub_id,
                    seq,
                    pseq & 0xFFFFFFFF,
                    ts,
                    total,
                    i,
                    count,
                    chunk,
                ]
            )
        )
    }
    return out
}

#: Payload bytes that fit one fragment in a datagram of `mtu` bytes.
pub fn frag_size(mtu: int) -> int { return mtu - HEADER_BYTES - FRAG_BYTES }

#: Whether a payload of `n` bytes travels as one DATA frame in a datagram of `mtu` bytes.
pub fn fits_one(n: int, mtu: int) -> bool { return n + DATA_BYTES + HEADER_BYTES <= mtu }

#: One encoded frame waiting for a datagram: its pack format, values and size.
pub class Frame {
    pub let fmt: str
    pub let values: list[any]
    pub let size: int

    pub fn init(self, fmt: str, values: list[any], size: int) {
        self.fmt = fmt
        self.values = values
        self.size = size
    }
}

#: A whole-sample frame.
pub fn data_frame(
    sub: int,
    pub_id: int,
    seq: int,
    pseq: int,
    ts: int,
    payload: bytes,
    flags: int = 0
) -> Frame {
    return Frame(
        DATA_FMT,
        [K_DATA | flags, sub, pub_id, seq, pseq & 0xFFFFFFFF, ts, payload],
        DATA_BYTES + payload.len()
    )
}

#: The fragment frames of a sample, all of them or only the indices in `only`.
pub fn frag_frames(
    sub: int,
    pub_id: int,
    seq: int,
    pseq: int,
    ts: int,
    payload: bytes,
    mtu: int,
    only: list[int]? = null,
    flags: int = 0
) -> list[Frame] {
    let size = frag_size(mtu)
    let total = payload.len()
    let count = (total + size - 1) // size
    var out: list[Frame] = []
    let indices = if only == null { 0..count } else { only }
    for i in indices {
        if i < 0 or i >= count { continue }
        let start = i * size
        let chunk = payload.slice(start, min(total, start + size))
        let kind = if i == count - 1 { K_FRAG | flags } else { K_FRAG }
        out.push(
            Frame(
                FRAG_FMT,
                [kind, sub, pub_id, seq, pseq & 0xFFFFFFFF, ts, total, i, count, chunk],
                FRAG_BYTES + chunk.len()
            )
        )
    }
    return out
}

#: Send every fragment of a sample through the connected socket `fd`, each a header packed here
#: plus the chunk read in place from `payload` (no copy of the payload in this process).
pub fn send_fragments(
    fd: int,
    head: list[any],
    sub: int,
    pub_id: int,
    seq: int,
    pseq: int,
    ts: int,
    payload: bytes,
    mtu: int,
    flags: int = 0
) -> void {
    let size = frag_size(mtu)
    let total = payload.len()
    let count = (total + size - 1) // size
    let fmt = HEADER_FMT + FRAG_HEAD_FMT
    for i in 0..count {
        let start = i * size
        let n = min(total, start + size) - start
        let kind = if i == count - 1 { K_FRAG | flags } else { K_FRAG }
        let h = __prim__.bytes_pack(
            0,
            fmt,
            [
                head[0],
                head[1],
                head[2],
                head[3],
                kind,
                sub,
                pub_id,
                seq,
                pseq & 0xFFFFFFFF,
                ts,
                total,
                i,
                count,
                n,
            ]
        )
        let _sent = __prim__.net_send_parts(fd, h, payload, start, n)
    }
}

#: The frames that carry a sample: one DATA frame, or its fragments.
pub fn sample_frames(
    sub: int,
    pub_id: int,
    seq: int,
    pseq: int,
    ts: int,
    payload: bytes,
    mtu: int,
    flags: int = 0
) -> list[Frame] {
    if fits_one(payload.len(), mtu) {
        return [data_frame(sub, pub_id, seq, pseq, ts, payload, flags)]
    }
    return frag_frames(sub, pub_id, seq, pseq, ts, payload, mtu, null, flags)
}

#: A heartbeat frame.
pub fn hb_frame(sub: int, pub_id: int, first: int, last: int) -> Frame {
    return Frame(HB_FMT, [K_HB, sub, pub_id, first, last], HB_BYTES)
}

#: An acknack frame: everything before `next` arrived; `missing` lists `(seq, fragment indices)`,
#: where no indices means the whole sample.
pub fn acknack_frame(sub: int, pub_id: int, next: int, missing: list[(int, list[int])]) -> Frame {
    var fmt = ACKNACK_FMT
    var values: list[any] = [K_ACKNACK, sub, pub_id, next, missing.len()]
    var size = ACKNACK_BYTES
    for (seq, frags) in missing {
        fmt = fmt + "IH"
        values.push(seq)
        values.push(frags.len())
        size += 6
        for f in frags {
            fmt = fmt + "H"
            values.push(f)
            size += 2
        }
    }
    return Frame(fmt, values, size)
}

#: A ping frame.
pub fn ping_frame() -> Frame { return Frame("B", [K_PING], 1) }

#: Frames bound for one destination, packed into datagrams of at most `mtu` bytes.
pub class Batch {
    pub let mtu: int
    let head: list[any]
    var fmts: list[str]
    var values: list[any]
    var size: int
    #: Datagrams completed and not yet sent.
    pub var ready: list[bytes]

    pub fn init(self, domain_id: int, key: int, mtu: int) {
        self.mtu = mtu
        self.head = [MAGIC, VERSION, domain_id, key]
        self.fmts = [HEADER_FMT]
        self.values = [MAGIC, VERSION, domain_id, key]
        self.size = 0
        self.ready = []
    }

    #: Add `f`, closing the current datagram first when `f` does not fit.
    pub fn add(self, f: Frame) -> void {
        if self.size > 0 and self.size + f.size > self.mtu - HEADER_BYTES { self.close() }
        self.fmts.push(f.fmt)
        for v in f.values { self.values.push(v) }
        self.size += f.size
    }

    #: Add `f` followed by its MAC under `keys` (see `netsec.control_keys`), both in one datagram;
    #: just `f` when `keys` is null.
    pub fn add_signed(self, f: Frame, keys: any) -> void {
        if keys == null {
            self.add(f)
            return
        }
        if self.size > 0 and self.size + f.size + MAC_BYTES > self.mtu - HEADER_BYTES {
            self.close()
        }
        _counter = max(_counter + 1, monotonic_ns())
        let head = __prim__.bytes_pack(0, HEADER_FMT, self.head)
        let body = __prim__.bytes_pack(0, f.fmt, f.values)
        let ctr = __prim__.bytes_pack(0, "q", [_counter])
        self.add(f)
        self.add(
            Frame(MAC_FMT, [K_MAC, _counter, mac16(keys, head.concat(body).concat(ctr))], MAC_BYTES)
        )
    }

    #: Add a whole-sample frame (what `data_frame` builds) without building it first.
    pub fn add_data(
        self,
        sub: int,
        pub_id: int,
        seq: int,
        pseq: int,
        ts: int,
        payload: bytes,
        flags: int
    ) -> void {
        let n = DATA_BYTES + payload.len()
        if self.size > 0 and self.size + n > self.mtu - HEADER_BYTES { self.close() }
        self.fmts.push(DATA_FMT)
        let v = self.values
        v.push(K_DATA | flags)
        v.push(sub)
        v.push(pub_id)
        v.push(seq)
        v.push(pseq & 0xFFFFFFFF)
        v.push(ts)
        v.push(payload)
        self.size += n
    }

    #: Whether frames are waiting.
    pub fn pending(self) -> bool { return self.size > 0 or self.ready.len() > 0 }

    #: Close the current datagram.
    pub fn close(self) -> void {
        if self.size == 0 { return }
        let fmt = if self.fmts.len() == 2 and self.fmts[1] == DATA_FMT {
            HEADER_DATA_FMT
        } else {
            "".join(self.fmts)
        }
        self.ready.push(__prim__.bytes_pack(0, fmt, self.values))
        self.fmts = [HEADER_FMT]
        self.values = [self.head[0], self.head[1], self.head[2], self.head[3]]
        self.size = 0
    }

    #: Every complete datagram, closing the open one.
    pub fn take(self) -> list[bytes] {
        self.close()
        let out = self.ready
        self.ready = []
        return out
    }
}

#: One parsed frame: kind (without flags), whether an acknack was requested, and its fields.
pub class Parsed {
    pub let kind: int
    pub let ack_req: bool
    pub let sub: int
    pub let pub_id: int
    pub let a: int
    pub let b: int
    pub let ts: int
    pub let payload: any
    pub let total: int
    pub let index: int
    pub let count: int
    pub let missing: list[(int, list[int])]
    #: For a fragment: where its chunk starts in `payload` (the whole datagram) and how long it is.
    pub var off: int
    pub var n: int
    #: Where the frame sits in the datagram, and the tag of the MAC frame after it (or null).
    pub var start: int
    pub var end: int
    pub var tag: bytes?
    pub var counter: int

    pub fn init(
        self,
        kind: int,
        ack_req: bool,
        sub: int,
        pub_id: int,
        a: int,
        b: int,
        ts: int,
        payload: any,
        total: int,
        index: int,
        count: int,
        missing: list[(int, list[int])]
    ) {
        self.kind = kind
        self.ack_req = ack_req
        self.sub = sub
        self.pub_id = pub_id
        self.a = a
        self.b = b
        self.ts = ts
        self.payload = payload
        self.total = total
        self.index = index
        self.count = count
        self.missing = missing
        self.off = 0
        self.n = 0
        self.start = 0
        self.end = 0
        self.tag = null
        self.counter = 0
    }

    #: Whether this frame of datagram `data` carries a valid MAC under `keys`.
    pub fn authentic(self, keys: list[bytes], data: bytes) -> bool {
        let ctr = __prim__.bytes_pack(0, "q", [self.counter])
        return mac_ok(
            keys,
            data.slice(0, HEADER_BYTES).concat(data.slice(self.start, self.end)).concat(ctr),
            self.tag
        )
    }

    #: Whether this frame carries a valid MAC under `keys` and a control counter above `last`
    #: (the highest accepted so far from that sender on that stream), so replays are refused.
    pub fn fresh(self, keys: list[bytes], data: bytes, last: int) -> bool {
        return self.counter > last and self.authentic(keys, data)
    }
}

#: The `(domain id, sender key)` of datagram `data`, or null when it is not jaiwire.
pub fn parse_header(data: bytes) -> (int, int)? {
    if data.len() < HEADER_BYTES { return null }
    let h = __prim__.bytes_unpack(HEADER_FMT, data, 0, 0)
    if h[0] != MAGIC or h[1] != VERSION { return null }
    return (h[2], h[3])
}

#: The fields of a datagram holding exactly one DATA frame, as `bytes_unpack` returns them
#: (magic, version, domain, key, kind, sub, pub, seq, pseq, ts, payload, end), or null.
pub fn parse_single_data(data: bytes) -> list[any]? {
    if data.len() < HEADER_BYTES + DATA_BYTES or data.at(HEADER_BYTES) & 0x7F != K_DATA {
        return null
    }
    try {
        let v = __prim__.bytes_unpack(HEADER_DATA_FMT, data, 0, 0)
        if v[11] != data.len() or v[0] != MAGIC or v[1] != VERSION { return null }
        return v
    } catch _e: ValueError {
        return null
    }
}

#: Every frame of datagram `data` (after its header). Stops at the first malformed frame.
pub fn parse_frames(data: bytes) -> list[Parsed] {
    var out: list[Parsed] = []
    var pos = HEADER_BYTES
    let n = data.len()
    let none: list[(int, list[int])] = []
    try {
        while pos < n {
            let raw = data.at(pos)
            let kind = raw & 0x7F
            let req = raw & ACK_REQ != 0
            if kind == K_DATA {
                let v = __prim__.bytes_unpack(DATA_FMT, data, pos, 0)
                out.push(
                    Parsed(kind, req, v[1], v[2], v[3], v[4], v[5], v[6], v[6].len(), 0, 1, none)
                )
                pos = v[7]
            } elif kind == K_FRAG {
                let v = __prim__.bytes_unpack(FRAG_HEAD_FMT, data, pos, 0)
                let f = Parsed(
                    kind,
                    req,
                    v[1],
                    v[2],
                    v[3],
                    v[4],
                    v[5],
                    data,
                    v[6],
                    v[7],
                    v[8],
                    none
                )
                f.off = v[10]
                f.n = v[9]
                if f.off + f.n > n { break }
                out.push(f)
                pos = f.off + f.n
            } elif kind == K_HB {
                let v = __prim__.bytes_unpack(HB_FMT, data, pos, 0)
                let f = Parsed(kind, req, v[1], v[2], v[3], v[4], 0, null, 0, 0, 0, none)
                f.start = pos
                f.end = v[5]
                out.push(f)
                pos = v[5]
            } elif kind == K_MAC {
                let v = __prim__.bytes_unpack(MAC_FMT, data, pos, 0)
                if out.len() > 0 and v[2].len() == 16 {
                    out[out.len() - 1].tag = v[2]
                    out[out.len() - 1].counter = v[1]
                }
                pos = v[3]
            } elif kind == K_ACKNACK {
                let start = pos
                let v = __prim__.bytes_unpack(ACKNACK_FMT, data, pos, 0)
                pos = v[5]
                var missing: list[(int, list[int])] = []
                for _ in 0..v[4] {
                    let e = __prim__.bytes_unpack("IH", data, pos, 0)
                    pos = e[2]
                    var frags: list[int] = []
                    if e[1] > 0 {
                        let f = __prim__.bytes_unpack(f"{e[1]}H", data, pos, 0)
                        frags = f[0]
                        pos = f[1]
                    }
                    missing.push((e[0], frags))
                }
                let f = Parsed(kind, req, v[1], v[2], v[3], 0, 0, null, 0, 0, 0, missing)
                f.start = start
                f.end = pos
                out.push(f)
            } elif kind == K_PING {
                pos += 1
            } else {
                break
            }
        }
    } catch _err: ValueError {
        return out
    }
    return out
}

#: A held or received sample: payload, publish sequence and source stamp.
pub class Sample {
    pub let payload: bytes
    pub let pseq: int
    pub let ts: int

    pub fn init(self, payload: bytes, pseq: int, ts: int) {
        self.payload = payload
        self.pseq = pseq
        self.ts = ts
    }
}

#: The sending end of one publisher/subscription stream: the retransmit history (RELIABLE),
#: acknowledgements and heartbeat schedule. `acked` is shared with the publishing isolate, which
#: blocks KEEP_ALL publishes on it.
pub class TxStream {
    pub let sid: int
    pub let ip: str
    pub let port: int
    pub let sub: int
    pub let pub_id: int
    pub let reliable: bool
    pub let keep_all: bool
    pub let cap: int
    pub let acked: Atomic
    #: Control frame MAC keys of a secured stream (`netsec.control_keys`), or null, and the
    #: highest control counter accepted from the subscriber.
    pub var macs: any
    pub var ctl_last: int
    #: The datagram size limit towards the subscriber.
    pub var mtu: int
    pub var held: dict[int, Sample]
    pub var first: int
    pub var last: int
    pub var acked_seq: int
    pub var hb_due: int
    pub var hb_step: int
    pub var evicted: int
    pub var resent: int
    #: Smoothed round trip from a heartbeat to the acknack it draws (0 until measured).
    pub var rtt: int
    #: The round trip measured by the last acknack, or 0 when it answered no heartbeat.
    pub var rtt_sample: int
    #: The share of the unacknowledged fragments the last acknack reported missing (0 to 1).
    pub var loss: float
    var hb_sent_at: int
    var resent_at: dict[int, int]

    pub fn init(
        self,
        sid: int,
        ip: str,
        port: int,
        sub: int,
        pub_id: int,
        reliable: bool,
        keep_all: bool,
        cap: int,
        acked: Atomic
    ) {
        self.sid = sid
        self.ip = ip
        self.port = port
        self.sub = sub
        self.pub_id = pub_id
        self.reliable = reliable
        self.keep_all = keep_all
        self.cap = max(cap, 1)
        self.acked = acked
        self.macs = null
        self.ctl_last = 0
        self.mtu = DEFAULT_MTU
        self.held = {}
        self.first = 1
        self.last = 0
        self.acked_seq = 0
        self.hb_due = -1
        self.hb_step = HB_FIRST_NS
        self.evicted = 0
        self.resent = 0
        self.rtt = 0
        self.rtt_sample = 0
        self.loss = 0.0
        self.hb_sent_at = 0
        self.resent_at = {}
    }

    #: Record sample `seq` as sent at `now`; RELIABLE streams keep it until acknowledged or, for
    #: KEEP_LAST, until `cap` newer samples push it out.
    pub fn store(self, seq: int, sample: Sample, now: int) -> void {
        if seq > self.last { self.last = seq }
        if not self.reliable {
            self.first = self.last + 1
            return
        }
        self.held[seq] = sample
        let limit = if self.keep_all { self.cap * 4 } else { self.cap }
        while self.held.len() > limit {
            if self.held.has(self.first) {
                self.held.remove(self.first)
                self.evicted += 1
            }
            self.first += 1
        }
        if self.hb_due < 0 or self.hb_due > now + HB_FIRST_NS {
            self.hb_due = now + HB_FIRST_NS
            self.hb_step = HB_FIRST_NS
        }
    }

    #: Whether the receiver should acknowledge sample `seq` at once (KEEP_ALL window half full).
    pub fn wants_ack(self, seq: int) -> bool {
        return self.reliable and self.keep_all and seq - self.acked_seq >= max(1, self.cap // 2)
    }

    #: The lowest sequence still held (or the next one when nothing is).
    pub fn first_held(self) -> int {
        while self.first <= self.last and not self.held.has(self.first) { self.first += 1 }
        return self.first
    }

    #: The heartbeat to send at `now`, or null when none is due. `queued_ns` is how long it will wait
    #: in the local send queue, which is left out of the round trip it measures.
    pub fn heartbeat(self, now: int, queued_ns: int = 0) -> Frame? {
        if not self.reliable or self.hb_due < 0 or now < self.hb_due { return null }
        if self.acked_seq >= self.last {
            self.hb_due = -1
            return null
        }
        self.hb_step = min(HB_MAX_NS, self.hb_step * 4)
        self.hb_due = now + self.hb_step
        self.hb_sent_at = now + queued_ns
        return hb_frame(self.sub, self.pub_id, self.first_held(), self.last)
    }

    #: Apply an acknack: release acknowledged samples and return the frames to resend (fragments
    #: only where the receiver listed them), at most `budget` frames. A sample resent less than one
    #: and a half round trips ago is not resent again (its repair may still be on the way).
    pub fn on_acknack(
        self,
        next: int,
        missing: list[(int, list[int])],
        mtu: int,
        now: int,
        budget: int = 256,
        queued_ns: int = 0
    ) -> list[Frame] {
        self.rtt_sample = 0
        if self.hb_sent_at > 0 {
            let sample = max(1, now - self.hb_sent_at)
            self.rtt = if self.rtt == 0 { sample } else { (7 * self.rtt + sample) // 8 }
            self.rtt_sample = sample
            self.hb_sent_at = 0
        }
        let gap = max(HB_FIRST_NS, self.rtt + self.rtt // 2) + queued_ns
        let upto = min(next - 1, self.last)
        if upto > self.acked_seq {
            for s in self.acked_seq + 1..upto + 1 {
                self.held.remove(s)
                self.resent_at.remove(s)
            }
            self.acked_seq = upto
            self.acked.store(upto)
            if self.first <= upto { self.first = upto + 1 }
        }
        var outstanding = 0
        let size = frag_size(mtu)
        for seq in self.held.keys() {
            outstanding += max(1, (self.held[seq].payload.len() + size - 1) // size)
        }
        var lost = 0
        for (seq, frags) in missing {
            let h = self.held.get(seq)
            if h == null { continue }
            lost += if frags.len() > 0 {
                frags.len()
            } else {
                max(1, (h.payload.len() + size - 1) // size)
            }
        }
        self.loss = if outstanding > 0 { min(1.0, float(lost) / float(outstanding)) } else { 0.0 }
        var out: list[Frame] = []
        var gone = false
        for (seq, frags) in missing {
            if out.len() >= budget { break }
            let s = self.held.get(seq)
            if s == null {
                if seq <= self.last { gone = true }
                continue
            }
            let before = self.resent_at.get(seq)
            if before != null and now - before < gap { continue }
            self.resent_at[seq] = now
            let sample: Sample = s
            let only = if frags.len() == 0 { null } else { frags }
            if only == null and fits_one(sample.payload.len(), mtu) {
                out.push(
                    data_frame(self.sub, self.pub_id, seq, sample.pseq, sample.ts, sample.payload)
                )
            } else {
                for f in frag_frames(
                    self.sub,
                    self.pub_id,
                    seq,
                    sample.pseq,
                    sample.ts,
                    sample.payload,
                    mtu,
                    only
                ) {
                    out.push(f)
                }
            }
            self.resent += 1
        }
        if gone or out.len() > 0 {
            self.hb_due = now
            self.hb_step = HB_FIRST_NS
        } elif self.acked_seq < self.last and self.hb_due < 0 {
            self.hb_due = now + HB_FIRST_NS
        }
        return out
    }
}

#: The paced send rate towards one destination. Congestion is a round trip that grows past the
#: smallest one seen recently (a queue building up somewhere) or more than 30 % of the outstanding
#: fragments reported missing (a shallow buffer overflowing); scattered random loss is neither, so
#: it costs repairs but not rate. On congestion the rate drops by 15 % (once per round trip, never
#: below 1/16 of the ceiling); otherwise each clean round trip adds 5 % of the ceiling.
pub class RateControl {
    pub let ceiling: float
    pub var rate: float
    pub var base: int
    var base_at: int
    var cut_at: int

    pub fn init(self, ceiling: float) {
        self.ceiling = ceiling
        self.rate = ceiling
        self.base = 0
        self.base_at = 0
        self.cut_at = 0
    }

    #: Take in one acknack's report: the round trip it measured (0 when none), the smoothed round
    #: trip and the missing share. Returns the new rate in bytes per second.
    pub fn update(self, sample: int, srtt: int, loss: float, now: int) -> float {
        if sample > 0 and (self.base == 0 or sample < self.base or now - self.base_at > BASE_RTT_NS) {
            self.base = sample
            self.base_at = now
        }
        let queued = sample > 0 and sample - self.base > max(QUEUE_TARGET_NS, self.base // 4)
        if queued or loss > LOSS_CONGESTION {
            if now - self.cut_at > max(srtt, 2_000_000) {
                self.rate = max(self.ceiling * RATE_FLOOR, self.rate * 0.85)
                self.cut_at = now
            }
        } elif sample > 0 {
            self.rate = min(self.ceiling, self.rate + self.ceiling * RATE_STEP)
        }
        return self.rate
    }
}

class _Partial {
    pub let count: int
    pub let total: int
    pub let pseq: int
    pub let ts: int
    pub var chunks: list[any]
    pub var offs: list[int]
    pub var lens: list[int]
    pub var have: int

    pub fn init(self, count: int, total: int, pseq: int, ts: int) {
        self.count = count
        self.total = total
        self.pseq = pseq
        self.ts = ts
        self.chunks = [null] * count
        self.offs = [0] * count
        self.lens = [0] * count
        self.have = 0
    }

    #: Indices of the fragments not received yet, at most `limit`.
    pub fn missing(self, limit: int) -> list[int] {
        var out: list[int] = []
        for i in 0..self.count {
            if self.chunks[i] == null {
                out.push(i)
                if out.len() >= limit { break }
            }
        }
        return out
    }

    #: The reassembled payload.
    pub fn join(self) -> bytes {
        return __prim__.bytes_join_ranges(self.chunks, self.offs, self.lens)
    }
}

#: The receiving end of one stream: reassembly, in-order delivery for RELIABLE (gaps held until
#: repaired or given up by the sender's heartbeat), newest-wins for BEST_EFFORT, and acknacks.
pub class RxStream {
    pub let reliable: bool
    pub var next: int
    pub var skip_to: int
    pub var top: int
    pub var done: dict[int, Sample]
    pub var parts: dict[int, _Partial]
    pub var lost: int
    pub var last_nack: int
    pub var ack_now: bool

    pub fn init(self, reliable: bool) {
        self.reliable = reliable
        self.next = 1
        self.skip_to = 1
        self.top = 0
        self.done = {}
        self.parts = {}
        self.lost = 0
        self.last_nack = 0
        self.ack_now = false
    }

    fn complete(self, seq: int, sample: Sample) -> void {
        if seq < self.next or self.done.has(seq) { return }
        if not self.reliable {
            var stale: list[int] = []
            for s in self.parts.keys() { if s < seq { stale.push(s) } }
            for s in stale { self.parts.remove(s) }
        }
        self.done[seq] = sample
    }

    #: Whether whole sample `seq` can be handed over at once, skipping the reorder state: it is the
    #: next one expected and nothing is held back. Marks it delivered when so.
    pub fn take_next(self, seq: int, ack_req: bool) -> bool {
        if self.done.len() > 0 or self.parts.len() > 0 { return false }
        if self.reliable {
            if seq != self.next or self.next < self.skip_to { return false }
        } elif seq < self.next {
            return false
        } else {
            self.lost += seq - self.next
        }
        if seq > self.top { self.top = seq }
        if ack_req { self.ack_now = true }
        self.next = seq + 1
        return true
    }

    #: Take in a whole sample.
    pub fn on_data(self, seq: int, pseq: int, ts: int, payload: bytes, ack_req: bool) -> void {
        if seq > self.top { self.top = seq }
        if ack_req { self.ack_now = true }
        self.complete(seq, Sample(payload, pseq, ts))
    }

    #: Take in one fragment: `n` bytes at `off` in `buf`.
    pub fn on_frag(
        self,
        seq: int,
        pseq: int,
        ts: int,
        total: int,
        index: int,
        count: int,
        buf: bytes,
        off: int,
        n: int,
        ack_req: bool
    ) -> void {
        if seq > self.top { self.top = seq }
        if ack_req { self.ack_now = true }
        if seq < self.next or self.done.has(seq) or index >= count { return }
        var p = self.parts.get(seq)
        if p == null {
            if self.parts.len() >= MAX_PARTS {
                var oldest = seq
                for s in self.parts.keys() { if s < oldest { oldest = s } }
                if oldest == seq { return }
                self.parts.remove(oldest)
            }
            p = _Partial(count, total, pseq, ts)
            self.parts[seq] = p
        }
        let part: _Partial = p
        if part.chunks[index] != null { return }
        part.chunks[index] = buf
        part.offs[index] = off
        part.lens[index] = n
        part.have += 1
        if part.have == part.count {
            self.parts.remove(seq)
            self.complete(seq, Sample(part.join(), part.pseq, part.ts))
        }
    }

    #: Take in a heartbeat: samples before `first` are gone at the sender. Returns whether an
    #: acknack should go out now.
    pub fn on_heartbeat(self, first: int, last: int) -> bool {
        if last > self.top { self.top = last }
        if first > self.skip_to { self.skip_to = first }
        if not self.reliable {
            if first > self.next { self.next = first }
            return false
        }
        return true
    }

    #: The next sample to deliver, or null. RELIABLE streams deliver strictly in order; call
    #: `delivered` after handing it over.
    pub fn peek(self) -> (int, Sample)? {
        if not self.reliable {
            var best = -1
            for s in self.done.keys() { if s >= self.next and (best < 0 or s < best) { best = s } }
            if best < 0 { return null }
            return (best, self.done[best])
        }
        loop {
            let s = self.done.get(self.next)
            if s != null { return (self.next, s) }
            if self.next < self.skip_to {
                self.parts.remove(self.next)
                self.lost += 1
                self.next += 1
                continue
            }
            return null
        }
    }

    #: Mark sample `seq` (from `peek`) as handed over.
    pub fn delivered(self, seq: int) -> void {
        self.done.remove(seq)
        if not self.reliable {
            var stale: list[int] = []
            for s in self.done.keys() { if s < seq { stale.push(s) } }
            for s in stale { self.done.remove(s) }
            if seq >= self.next {
                self.lost += seq - self.next
                self.next = seq + 1
            }
            return
        }
        if seq == self.next { self.next += 1 }
    }

    #: Whether samples after a gap are waiting (a NACK is worth sending before the heartbeat).
    pub fn has_gap(self) -> bool {
        return self.reliable and self.top > self.next and not self.done.has(self.next)
    }

    #: The acknack for this stream: `(next, missing)`.
    pub fn acknack(self, now: int) -> (int, list[(int, list[int])]) {
        self.last_nack = now
        self.ack_now = false
        var missing: list[(int, list[int])] = []
        var frags_left = MAX_NACK_FRAGS
        var s = self.next
        while s <= self.top and missing.len() < MAX_NACK_SEQS and frags_left > 0 {
            if not self.done.has(s) {
                let p = self.parts.get(s)
                if p == null {
                    missing.push((s, []))
                } else {
                    let part: _Partial = p
                    let m = part.missing(frags_left)
                    frags_left -= m.len()
                    missing.push((s, m))
                }
            }
            s += 1
        }
        return (self.next, missing)
    }

    #: Whether a gap NACK may go out at `now` (rate limited).
    pub fn nack_due(self, now: int) -> bool { return now - self.last_nack >= NACK_GAP_NS }
}
