#: RTPS 2.3 messages (OMG DDSI-RTPS), what DDS implementations such as Cyclone DDS and Fast DDS
#: speak: building and parsing submessages, parameter lists, locators and sequence number sets.

#: Our RTPS vendor id (not assigned by the OMG; implementations ignore vendor-specific fields of
#: vendors they do not know).
pub let VENDOR: list[int] = [0x01, 0xFA]
#: Vendor ids of the DDS implementations ROS 2 ships.
pub const VENDOR_CYCLONE: int = 0x0110
pub const VENDOR_FASTDDS: int = 0x010F

pub const PAD: int = 0x01
pub const ACKNACK: int = 0x06
pub const HEARTBEAT: int = 0x07
pub const GAP: int = 0x08
pub const INFO_TS: int = 0x09
pub const INFO_SRC: int = 0x0C
pub const INFO_DST: int = 0x0E
pub const NACK_FRAG: int = 0x12
pub const HEARTBEAT_FRAG: int = 0x13
pub const DATA: int = 0x15
pub const DATA_FRAG: int = 0x16

#: Entity ids (the four octets as one big-endian int).
pub const ENTITY_UNKNOWN: int = 0
pub const ENTITY_PARTICIPANT: int = 0x000001C1
pub const SPDP_WRITER: int = 0x000100C2
pub const SPDP_READER: int = 0x000100C7
pub const SEDP_PUB_WRITER: int = 0x000003C2
pub const SEDP_PUB_READER: int = 0x000003C7
pub const SEDP_SUB_WRITER: int = 0x000004C2
pub const SEDP_SUB_READER: int = 0x000004C7
pub const PMD_WRITER: int = 0x000200C2
pub const PMD_READER: int = 0x000200C7
#: User entity kinds: writer and reader without a key (all ROS 2 topics).
pub const KIND_WRITER_NO_KEY: int = 0x03
pub const KIND_READER_NO_KEY: int = 0x04

pub const PID_PAD: int = 0x0000
pub const PID_SENTINEL: int = 0x0001
pub const PID_PARTICIPANT_LEASE_DURATION: int = 0x0002
pub const PID_TOPIC_NAME: int = 0x0005
pub const PID_TYPE_NAME: int = 0x0007
pub const PID_DOMAIN_ID: int = 0x000F
pub const PID_PROTOCOL_VERSION: int = 0x0015
pub const PID_VENDORID: int = 0x0016
pub const PID_RELIABILITY: int = 0x001A
pub const PID_LIVELINESS: int = 0x001B
pub const PID_DURABILITY: int = 0x001D
pub const PID_OWNERSHIP: int = 0x001F
pub const PID_DEADLINE: int = 0x0023
pub const PID_DESTINATION_ORDER: int = 0x0025
pub const PID_LATENCY_BUDGET: int = 0x0027
pub const PID_PARTITION: int = 0x0029
pub const PID_LIFESPAN: int = 0x002B
pub const PID_USER_DATA: int = 0x002C
pub const PID_UNICAST_LOCATOR: int = 0x002F
pub const PID_MULTICAST_LOCATOR: int = 0x0030
pub const PID_DEFAULT_UNICAST_LOCATOR: int = 0x0031
pub const PID_METATRAFFIC_UNICAST_LOCATOR: int = 0x0032
pub const PID_METATRAFFIC_MULTICAST_LOCATOR: int = 0x0033
pub const PID_HISTORY: int = 0x0040
pub const PID_PARTICIPANT_GUID: int = 0x0050
pub const PID_BUILTIN_ENDPOINT_SET: int = 0x0058
pub const PID_ENDPOINT_GUID: int = 0x005A
pub const PID_ENTITY_NAME: int = 0x0062
pub const PID_KEY_HASH: int = 0x0070
pub const PID_STATUS_INFO: int = 0x0071
pub const PID_DATA_REPRESENTATION: int = 0x0073
pub const PID_RELATED_SAMPLE_IDENTITY: int = 0x0083
pub const PID_FASTDDS_SAMPLE_IDENTITY: int = 0x800F

#: Encapsulation identifiers of serialized payloads.
pub const CDR_LE: int = 0x0001
pub const PL_CDR_LE: int = 0x0003

pub const LOCATOR_UDPV4: int = 1
pub const LOCATOR_UDPV6: int = 2

#: Builtin endpoint set bits a participant announces.
pub const BUILTIN_ENDPOINTS: int = 0x0C3F

fn _p(fmt: str, values: list[any]) -> bytes { return __prim__.bytes_pack(0, fmt, values) }

fn _u(fmt: str, data: bytes, at: int) -> list[any] {
    return __prim__.bytes_unpack(fmt, data, at, 0)
}

#: The four octets of entity id `e`.
pub fn entity_bytes(e: int) -> bytes {
    return bytes([e >> 24 & 255, e >> 16 & 255, e >> 8 & 255, e & 255])
}

#: The entity id in the four octets of `data` at `at`.
pub fn entity_at(data: bytes, at: int) -> int {
    return data.at(at) << 24 | data.at(at + 1) << 16 | data.at(at + 2) << 8 | data.at(at + 3)
}

#: A sequence number as RTPS writes it: high signed 32 bits, then low unsigned 32 bits.
pub fn sn_bytes(sn: int) -> bytes { return _p("iI", [sn >> 32, sn & 0xFFFFFFFF]) }

fn sn_at(data: bytes, at: int) -> int {
    let v = _u("iI", data, at)
    return v[0] << 32 | v[1]
}

#: An RTPS Time_t for `ns` nanoseconds since the epoch.
pub fn time_bytes(ns: int) -> bytes {
    let secs = ns // 1_000_000_000
    let frac = (ns % 1_000_000_000 << 32) // 1_000_000_000
    return _p("iI", [secs, frac])
}

#: A Duration_t of `ns` nanoseconds (negative: infinite).
pub fn duration_bytes(ns: int) -> bytes {
    if ns < 0 { return _p("iI", [0x7FFFFFFF, 0xFFFFFFFF]) }
    return time_bytes(ns)
}

#: Nanoseconds in the Duration_t at `at` (-1: infinite).
pub fn duration_at(data: bytes, at: int) -> int {
    let v = _u("iI", data, at)
    if v[0] == 0x7FFFFFFF { return -1 }
    return v[0] * 1_000_000_000 + (v[1] * 1_000_000_000 >> 32)
}

fn _hex(text: str) -> int {
    var n = 0
    for c in text.lower() {
        let d = "0123456789abcdef".find(c)
        if d < 0 { return 0 }
        n = n * 16 + d
    }
    return n
}

fn _v6_bytes(ip: str) -> list[int] {
    let halves = ip.split("::")
    let head = if halves[0] == "" { [] } else { halves[0].split(":") }
    let tail = if halves.len() < 2 or halves[1] == "" { [] } else { halves[1].split(":") }
    var groups: list[int] = []
    for g in head { groups.push(_hex(g)) }
    for _ in 0..8 - head.len() - tail.len() { groups.push(0) }
    for g in tail { groups.push(_hex(g)) }
    var out: list[int] = []
    for g in groups {
        out.push(g >> 8 & 255)
        out.push(g & 255)
    }
    return out
}

#: A UDP locator for `ip` (IPv4 dotted or IPv6) and `port`.
pub fn locator_bytes(ip: str, port: int) -> bytes {
    var addr: list[int] = []
    var kind = LOCATOR_UDPV4
    if ip.contains(":") {
        kind = LOCATOR_UDPV6
        addr = _v6_bytes(ip)
    } else {
        for _ in 0..12 { addr.push(0) }
        for part in ip.split(".") { addr.push(part.to_int() ?? 0) }
    }
    return _p("iI", [kind, port]).concat(bytes(addr))
}

#: `(ip, port)` of the locator at `at`, or null for a kind other than UDP.
pub fn locator_at(data: bytes, at: int) -> (str, int)? {
    let v = _u("iI", data, at)
    if v[0] == LOCATOR_UDPV4 {
        return (
            f"{data.at(at + 20)}.{data.at(at + 21)}.{data.at(at + 22)}.{data.at(at + 23)}",
            v[1]
        )
    }
    if v[0] == LOCATOR_UDPV6 {
        var groups: list[str] = []
        for i in 0..8 { groups.push(f"{data.at(at + 8 + 2 * i) << 8 | data.at(at + 9 + 2 * i):x}") }
        return (":".join(groups), v[1])
    }
    return null
}

#: A parameter list being written (PL_CDR_LE): parameters padded to 4 bytes, then the sentinel.
pub class ParamList {
    var parts: list[bytes]

    pub fn init(self) { self.parts = [] }

    #: Add parameter `pid` with value `value` (padded here).
    pub fn add(self, pid: int, value: bytes) -> void {
        let pad = (4 - value.len() % 4) % 4
        var v = value
        if pad > 0 { v = v.concat(bytes([0] * pad)) }
        self.parts.push(_p("HH", [pid, v.len()]))
        self.parts.push(v)
    }

    #: Add a CDR string parameter.
    pub fn add_str(self, pid: int, text: str) -> void {
        let raw = bytes(text)
        self.add(pid, _p("I", [raw.len() + 1]).concat(raw).concat(bytes([0])))
    }

    #: Add a 32-bit unsigned parameter.
    pub fn add_u32(self, pid: int, value: int) -> void { self.add(pid, _p("I", [value])) }

    #: The parameters and the sentinel.
    pub fn take(self) -> bytes {
        var out = bytes([])
        for p in self.parts { out = out.concat(p) }
        return out.concat(_p("HH", [PID_SENTINEL, 0]))
    }

    #: The parameters as a PL_CDR_LE serialized payload (encapsulation header first).
    pub fn payload(self) -> bytes { return bytes([0, PL_CDR_LE, 0, 0]).concat(self.take()) }
}

#: The parameters of the list in `data` from `at` (little endian) as pid to values, stopping at the
#: sentinel; also returns where the list ended.
pub fn params_at(data: bytes, at: int) -> (dict[int, list[bytes]], int) {
    var out: dict[int, list[bytes]] = {}
    var pos = at
    while pos + 4 <= data.len() {
        let h = _u("HH", data, pos)
        let pid = h[0]
        let n = h[1]
        pos += 4
        if pid == PID_SENTINEL { break }
        if pos + n > data.len() { break }
        let key = pid & 0x3FFF | pid & 0x8000
        if not out.has(key) { out[key] = [] }
        out[key].push(data.slice(pos, pos + n))
        pos += n
    }
    return (out, pos)
}

#: The parameters of a PL_CDR_LE serialized payload, or null when it is another encapsulation.
pub fn payload_params(payload: bytes) -> dict[int, list[bytes]]? {
    if payload.len() < 4 or payload.at(1) != PL_CDR_LE or payload.at(0) != 0 { return null }
    return params_at(payload, 4)[0]
}

#: The CDR string in parameter value `v`.
pub fn param_str(v: bytes) -> str {
    let n = _u("I", v, 0)[0]
    if n < 1 or 4 + n > v.len() { return "" }
    return v.slice(4, 4 + n - 1).decode()
}

#: A sequence number set: `base` and which of the next `bits.len()` numbers are in it.
pub fn snset_bytes(base: int, bits: list[bool]) -> bytes {
    let n = bits.len()
    var words: list[int] = []
    for w in 0..(n + 31) // 32 {
        var word = 0
        for i in 0..32 {
            let k = w * 32 + i
            if k < n and bits[k] { word = word | 1 << 31 - i }
        }
        words.push(word)
    }
    var out = sn_bytes(base).concat(_p("I", [n]))
    for w in words { out = out.concat(_p("I", [w])) }
    return out
}

fn snset_at(data: bytes, at: int, frag: bool) -> (int, list[int], int) {
    let base = if frag { _u("I", data, at)[0] } else { sn_at(data, at) }
    let p = at + (if frag { 4 } else { 8 })
    let n = _u("I", data, p)[0]
    var members: list[int] = []
    var pos = p + 4
    for w in 0..(n + 31) // 32 {
        let word = _u("I", data, pos)[0]
        for i in 0..32 {
            let k = w * 32 + i
            if k < n and word & 1 << 31 - i != 0 { members.push(base + k) }
        }
        pos += 4
    }
    return (base, members, pos)
}

#: A fragment number set (NACK_FRAG): `base` and which of the next `bits.len()` fragments.
pub fn fragset_bytes(base: int, bits: list[bool]) -> bytes {
    let full = snset_bytes(0, bits)
    return _p("I", [base]).concat(full.slice(8, full.len()))
}

#: One submessage as parsed, with the context earlier submessages set (source prefix, destination
#: prefix, timestamp).
pub class Sub {
    pub let kind: int
    pub let flags: int
    pub var src: bytes
    pub var dst: bytes?
    pub var ts: int
    pub var reader: int
    pub var writer: int
    pub var sn: int
    #: DATA, DATA_FRAG: inline QoS parameters and the serialized payload (or fragments).
    pub var qos: dict[int, list[bytes]]
    pub var payload: bytes
    #: HEARTBEAT: first and last sequence numbers; ACKNACK, GAP: base and member numbers;
    #: DATA_FRAG and HEARTBEAT_FRAG: fragment numbers and sizes.
    pub var first: int
    pub var last: int
    pub var members: list[int]
    pub var count: int
    pub var frag_start: int
    pub var frags: int
    pub var frag_size: int
    pub var sample_size: int

    pub fn init(self, kind: int, flags: int) {
        self.kind = kind
        self.flags = flags
        self.src = bytes([])
        self.dst = null
        self.ts = 0
        self.reader = 0
        self.writer = 0
        self.sn = 0
        self.qos = {}
        self.payload = bytes([])
        self.first = 0
        self.last = 0
        self.members = []
        self.count = 0
        self.frag_start = 0
        self.frags = 0
        self.frag_size = 0
        self.sample_size = 0
    }

    #: Whether the final flag (HEARTBEAT, ACKNACK) is set.
    pub fn final(self) -> bool { return self.flags & 0x02 != 0 }
}

#: A parsed RTPS message: the sender's protocol version, vendor id and GUID prefix, and its
#: submessages in order.
pub class Message {
    pub let vendor: int
    pub let prefix: bytes
    pub let subs: list[Sub]

    pub fn init(self, vendor: int, prefix: bytes, subs: list[Sub]) {
        self.vendor = vendor
        self.prefix = prefix
        self.subs = subs
    }
}

#: The RTPS message in `data`, or null when it is not one. Big-endian submessages and unknown
#: kinds are skipped.
pub fn parse(data: bytes) -> Message? {
    if data.len() < 20 or data.slice(0, 4) != bytes("RTPS") { return null }
    let vendor = data.at(6) << 8 | data.at(7)
    let prefix = data.slice(8, 20)
    var subs: list[Sub] = []
    var src = prefix
    var dst: bytes? = null
    var ts = 0
    var pos = 20
    try {
        while pos + 4 <= data.len() {
            let kind = data.at(pos)
            let flags = data.at(pos + 1)
            let little = flags & 1 != 0
            var n = if little {
                data.at(pos + 2) | data.at(pos + 3) << 8
            } else {
                data.at(pos + 2) << 8 | data.at(pos + 3)
            }
            let body = pos + 4
            if n == 0 and kind != PAD and kind != INFO_TS { n = data.len() - body }
            let end = body + n
            if end > data.len() { break }
            if not little {
                pos = end
                continue
            }
            if kind == INFO_TS {
                ts = if flags & 0x02 != 0 { 0 } else { duration_at(data, body) }
            } elif kind == INFO_DST {
                let d = data.slice(body, body + 12)
                dst = if d == bytes([0] * 12) { null } else { d }
            } elif kind == INFO_SRC {
                src = data.slice(body + 8, body + 20)
            } elif kind == DATA or
                kind == DATA_FRAG or
                kind == HEARTBEAT or
                kind == ACKNACK or
                kind == GAP or
                kind == NACK_FRAG or
                kind == HEARTBEAT_FRAG {
                let s = Sub(kind, flags)
                s.src = src
                s.dst = dst
                s.ts = ts
                s.reader = entity_at(data, body + 4 * (if kind == DATA or kind == DATA_FRAG {
                    1
                } else {
                    0
                }))
                s.writer = entity_at(data, body + 4 * (if kind == DATA or kind == DATA_FRAG {
                    2
                } else {
                    1
                }))
                if kind == DATA or kind == DATA_FRAG {
                    let to_qos = _u("H", data, body + 2)[0]
                    s.sn = sn_at(data, body + 12)
                    var at = body + 4 + to_qos
                    if kind == DATA_FRAG {
                        let f = _u("IHHI", data, body + 20)
                        s.frag_start = f[0]
                        s.frags = f[1]
                        s.frag_size = f[2]
                        s.sample_size = f[3]
                    }
                    if flags & 0x02 != 0 {
                        let (q, after) = params_at(data, at)
                        s.qos = q
                        at = after
                    }
                    s.payload = data.slice(at, end)
                } elif kind == HEARTBEAT {
                    s.first = sn_at(data, body + 8)
                    s.last = sn_at(data, body + 16)
                    s.count = _u("I", data, body + 24)[0]
                } elif kind == ACKNACK or kind == GAP {
                    if kind == GAP {
                        s.first = sn_at(data, body + 8)
                        let (base, members, _e) = snset_at(data, body + 16, false)
                        s.last = base
                        s.members = members
                    } else {
                        let (base, members, after) = snset_at(data, body + 8, false)
                        s.first = base
                        s.members = members
                        if after + 4 <= end { s.count = _u("I", data, after)[0] }
                    }
                } elif kind == NACK_FRAG {
                    s.sn = sn_at(data, body + 8)
                    let (base, members, after) = snset_at(data, body + 16, true)
                    s.first = base
                    s.members = members
                    if after + 4 <= end { s.count = _u("I", data, after)[0] }
                } else {
                    s.sn = sn_at(data, body + 8)
                    s.last = _u("I", data, body + 16)[0]
                    s.count = _u("I", data, body + 20)[0]
                }
                subs.push(s)
            }
            pos = end
        }
    } catch _e: ValueError {
        return Message(vendor, prefix, subs)
    }
    return Message(vendor, prefix, subs)
}

#: An RTPS message being written: the header, then submessages (all little endian).
pub class Builder {
    var parts: list[bytes]
    var size: int

    pub fn init(self, prefix: bytes) {
        self.parts = [bytes("RTPS"), bytes([2, 3, VENDOR[0], VENDOR[1]]), prefix]
        self.size = 20
    }

    #: Bytes written so far.
    pub fn len(self) -> int { return self.size }

    fn sub(self, kind: int, flags: int, body: bytes) -> void {
        self.parts.push(_p("BBH", [kind, flags | 1, body.len()]))
        self.parts.push(body)
        self.size += 4 + body.len()
    }

    #: INFO_TS with `ns` (wall clock nanoseconds).
    pub fn info_ts(self, ns: int) -> void { self.sub(INFO_TS, 0, time_bytes(ns)) }

    #: INFO_DST for participant `prefix`.
    pub fn info_dst(self, prefix: bytes) -> void { self.sub(INFO_DST, 0, prefix) }

    #: DATA of sample `sn` from `writer` to `reader`, with inline QoS `qos` (a ParamList's
    #: `take()`, or null) and serialized payload `payload` (or null: no data, as in a dispose).
    pub fn data(
        self,
        reader: int,
        writer: int,
        sn: int,
        payload: bytes?,
        qos: bytes? = null
    ) -> void {
        var flags = 0
        var body = _p("HH", [0, 16]).concat(entity_bytes(reader)).concat(entity_bytes(writer)).concat(
            sn_bytes(sn)
        )
        if qos != null {
            flags = flags | 0x02
            body = body.concat(qos)
        }
        if payload != null {
            flags = flags | 0x04
            let p: bytes = payload
            body = body.concat(p)
            let pad = (4 - p.len() % 4) % 4
            if pad > 0 { body = body.concat(bytes([0] * pad)) }
        }
        self.sub(DATA, flags, body)
    }

    #: DATA_FRAG carrying fragments from `start` (1-based) of sample `sn`, whose whole serialized
    #: size is `sample_size`, cut in fragments of `frag_size`.
    pub fn data_frag(
        self,
        reader: int,
        writer: int,
        sn: int,
        start: int,
        count: int,
        frag_size: int,
        sample_size: int,
        chunk: bytes,
        qos: bytes? = null
    ) -> void {
        var flags = 0
        var body = _p("HH", [0, 28]).concat(entity_bytes(reader)).concat(entity_bytes(writer)).concat(
            sn_bytes(sn)
        )
        body = body.concat(_p("IHHI", [start, count, frag_size, sample_size]))
        if qos != null {
            flags = flags | 0x02
            body = body.concat(qos)
        }
        body = body.concat(chunk)
        let pad = (4 - chunk.len() % 4) % 4
        if pad > 0 { body = body.concat(bytes([0] * pad)) }
        self.sub(DATA_FRAG, flags, body)
    }

    #: HEARTBEAT announcing samples `first` to `last`; `final` asks for no reply when in step.
    pub fn heartbeat(
        self,
        reader: int,
        writer: int,
        first: int,
        last: int,
        count: int,
        final: bool = false,
        liveliness: bool = false
    ) -> void {
        var flags = if final { 0x02 } else { 0 }
        if liveliness { flags = flags | 0x04 }
        self.sub(
            HEARTBEAT,
            flags,
            entity_bytes(reader).concat(entity_bytes(writer)).concat(sn_bytes(first)).concat(sn_bytes(last)).concat(
                _p("I", [count])
            )
        )
    }

    #: ACKNACK: everything below `base` arrived; `missing` (each at least `base`, fewer than 256
    #: past it) are requested.
    pub fn acknack(
        self,
        reader: int,
        writer: int,
        base: int,
        missing: list[int],
        count: int,
        final: bool = false
    ) -> void {
        var top = 0
        for m in missing { if m - base + 1 > top { top = m - base + 1 } }
        var bits: list[bool] = []
        for _ in 0..top { bits.push(false) }
        for m in missing { bits[m - base] = true }
        self.sub(ACKNACK, if final {
            0x02
        } else {
            0
        }, entity_bytes(reader).concat(entity_bytes(writer)).concat(snset_bytes(base, bits)).concat(_p("I", [count])))
    }

    #: GAP: samples `start` up to (not including) `end` are not coming.
    pub fn gap(self, reader: int, writer: int, start: int, end: int) -> void {
        self.sub(
            GAP,
            0,
            entity_bytes(reader).concat(entity_bytes(writer)).concat(sn_bytes(start)).concat(
                snset_bytes(end, [])
            )
        )
    }

    #: NACK_FRAG: fragments `missing` (1-based, fewer than 256 past the first) of sample `sn`.
    pub fn nack_frag(
        self,
        reader: int,
        writer: int,
        sn: int,
        missing: list[int],
        count: int
    ) -> void {
        var base = missing[0]
        for m in missing { if m < base { base = m } }
        var top = 0
        for m in missing { if m - base + 1 > top { top = m - base + 1 } }
        var bits: list[bool] = []
        for _ in 0..top { bits.push(false) }
        for m in missing { bits[m - base] = true }
        self.sub(
            NACK_FRAG,
            0,
            entity_bytes(reader).concat(entity_bytes(writer)).concat(sn_bytes(sn)).concat(fragset_bytes(base, bits)).concat(
                _p("I", [count])
            )
        )
    }

    #: HEARTBEAT_FRAG: fragments up to `last` of sample `sn` are available.
    pub fn heartbeat_frag(self, reader: int, writer: int, sn: int, last: int, count: int) -> void {
        self.sub(
            HEARTBEAT_FRAG,
            0,
            entity_bytes(reader).concat(entity_bytes(writer)).concat(sn_bytes(sn)).concat(
                _p("II", [last, count])
            )
        )
    }

    #: The message.
    pub fn take(self) -> bytes {
        var out = bytes([])
        for p in self.parts { out = out.concat(p) }
        return out
    }
}
