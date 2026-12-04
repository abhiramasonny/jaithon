#: MAVLink framing for JaiPX4 over the generated `development` dialect: X.25 checksums with CRC_EXTRA, v2 frames
#: with trailing-zero truncation, a stream parser for v1 and v2, and field-name encode and decode.
from .mavlink_specs import Spec, ALL

fn _by_id() -> dict[int, Spec] {
    let out: dict[int, Spec] = {}
    for s in ALL { out[s.id] = s }
    return out
}

fn _by_name() -> dict[str, Spec] {
    let out: dict[str, Spec] = {}
    for s in ALL { out[s.name] = s }
    return out
}

#: Message specs by id and by name.
pub let SPECS: dict[int, Spec] = _by_id()
pub let NAMES: dict[str, Spec] = _by_name()

#: X.25 CRC over `data[start:stop]` continuing from `crc`.
pub fn crc_x25(data: bytes, start: int = 0, stop: int = -1, crc: int = 0xFFFF) -> int {
    let end = if stop < 0 { data.len() } else { stop }
    var c = crc
    for i in start..end { c = crc_accumulate(data[i], c) }
    return c
}

#: One byte into an X.25 CRC.
pub fn crc_accumulate(byte: int, crc: int) -> int {
    var tmp = byte ^ crc & 0xFF
    tmp = (tmp ^ tmp << 4) & 0xFF
    return (crc >> 8 ^ tmp << 8 ^ tmp << 3 ^ tmp >> 4) & 0xFFFF
}

fn _pad_chars(text: str, n: int) -> bytes {
    let raw = text.to_bytes().to_list()
    let out: list[int] = [0] * n
    for i in 0..min(raw.len(), n) { out[i] = raw[i] }
    return bytes(out)
}

fn _chars_to_str(raw: bytes) -> str {
    var text = ""
    for c in raw.to_list() {
        if c == 0 { break }
        text += __prim__.str_from_codepoint(c)
    }
    return text
}

fn _array_len(fmt: str, k: int) -> int {
    var idx = 0
    var i = 0
    while i < fmt.len() {
        var n = 0
        while fmt[i] >= "0" and fmt[i] <= "9" {
            n = n * 10 + (fmt[i].to_int() ?? 0)
            i += 1
        }
        if idx == k { return n }
        idx += 1
        i += 1
    }
    return 0
}

fn _kind(fmt: str, k: int) -> str {
    var idx = 0
    var i = 0
    while i < fmt.len() {
        while fmt[i] >= "0" and fmt[i] <= "9" { i += 1 }
        if idx == k { return fmt[i] }
        idx += 1
        i += 1
    }
    return "B"
}

#: Per-spec field metadata (array length and pack code), cached.
class Layout {
    pub var lens: list[int]
    pub var kinds: list[str]
    pub var chars: list[bool]

    pub fn init(self, s: Spec) {
        self.lens = []
        self.kinds = []
        self.chars = []
        for k in 0..s.fields.len() {
            self.lens.push(_array_len(s.fmt, k))
            self.kinds.push(_kind(s.fmt, k))
            self.chars.push(s.fields[k] in s.chars)
        }
    }
}

let _LAYOUTS: dict[int, Layout] = {}

fn _layout(s: Spec) -> Layout {
    let l = _LAYOUTS.get(s.id)
    if l is not null { return l }
    let made = Layout(s)
    _LAYOUTS[s.id] = made
    return made
}

#: The payload of `spec` from named `fields`; missing fields are zero, char arrays take a `str`.
pub fn pack(s: Spec, fields: dict[str, any]) -> bytes {
    let lay = _layout(s)
    let values: list[any] = []
    for k in 0..s.fields.len() {
        let name = s.fields[k]
        let n = lay.lens[k]
        let kind = lay.kinds[k]
        let v = fields.get(name)
        if n > 0 {
            if lay.chars[k] {
                let text: str = if v is null { "" } else { v }
                values.push(_pad_chars(text, n))
            } elif v is null {
                if kind == "B" {
                    values.push(bytes([0] * n))
                } elif kind == "f" or kind == "d" {
                    let z: list[float] = [0.0] * n
                    values.push(z)
                } else {
                    let z: list[int] = [0] * n
                    values.push(z)
                }
            } else {
                values.push(v)
            }
        } elif v is null {
            if kind == "f" or kind == "d" { values.push(0.0) } else { values.push(0) }
        } elif kind == "f" or kind == "d" {
            let fv: float = float(v)
            values.push(fv)
        } else {
            let iv: int = int(v)
            values.push(iv)
        }
    }
    return __prim__.bytes_pack(0, s.fmt, values)
}

#: Named field values of a payload (zero-extended to the full size); char arrays become `str`.
pub fn unpack(s: Spec, payload: bytes) -> dict[str, any] {
    var data = payload
    if data.len() < s.size { data = data.concat(bytes([0] * (s.size - data.len()))) }
    let raw: list[any] = __prim__.bytes_unpack(s.fmt, data.slice(0, s.size), 0, 0)
    let lay = _layout(s)
    let out: dict[str, any] = {}
    for k in 0..s.fields.len() {
        if lay.chars[k] {
            out[s.fields[k]] = _chars_to_str(raw[k])
        } else {
            out[s.fields[k]] = raw[k]
        }
    }
    return out
}

#: A MAVLink v2 frame for `payload` of message `msgid`, trailing zero bytes removed.
pub fn frame(msgid: int, payload: bytes, seq: int, sysid: int, compid: int) -> bytes {
    var n = payload.len()
    while n > 1 and payload[n - 1] == 0 { n -= 1 }
    let head: list[any] = [
        0xFD,
        n,
        0,
        0,
        seq & 0xFF,
        sysid,
        compid,
        msgid & 0xFF,
        msgid >> 8 & 0xFF,
        msgid >> 16,
    ]
    let body = __prim__.bytes_pack(0, "BBBBBBBBBB", head).concat(payload.slice(0, n))
    var crc = crc_x25(body, 1, body.len())
    crc = crc_accumulate(SPECS[msgid].crc_extra, crc)
    let tail: list[any] = [crc]
    return body.concat(__prim__.bytes_pack(0, "H", tail))
}

#: A MAVLink v1 frame (message ids up to 255).
pub fn frame_v1(msgid: int, payload: bytes, seq: int, sysid: int, compid: int) -> bytes {
    let head: list[any] = [0xFE, payload.len(), seq & 0xFF, sysid, compid, msgid]
    let body = __prim__.bytes_pack(0, "BBBBBB", head).concat(payload)
    var crc = crc_x25(body, 1, body.len())
    crc = crc_accumulate(SPECS[msgid].crc_extra, crc)
    let tail: list[any] = [crc]
    return body.concat(__prim__.bytes_pack(0, "H", tail))
}

#: Encode message `name` from named fields as a v2 frame.
pub fn encode(
    name: str,
    fields: dict[str, any],
    seq: int,
    sysid: int = 1,
    compid: int = 1
) -> bytes {
    let s = NAMES[name]
    return frame(s.id, pack(s, fields), seq, sysid, compid)
}

#: One received frame.
pub class Message {
    pub var msgid: int
    pub var name: str
    pub var sysid: int
    pub var compid: int
    pub var seq: int
    pub var v2: bool
    pub var payload: bytes
    pub var values: dict[str, any]

    pub fn init(
        self,
        msgid: int,
        name: str,
        sysid: int,
        compid: int,
        seq: int,
        v2: bool,
        payload: bytes,
        values: dict[str, any]
    ) {
        self.msgid = msgid
        self.name = name
        self.sysid = sysid
        self.compid = compid
        self.seq = seq
        self.v2 = v2
        self.payload = payload
        self.values = values
    }

    #: Field `name`.
    pub fn get(self, name: str) -> any { return self.values[name] }

    #: Field `name` as an int (0 when missing).
    pub fn int_of(self, name: str) -> int {
        let v = self.values.get(name)
        if v is null { return 0 }
        return int(v)
    }

    #: Field `name` as a float (0 when missing).
    pub fn float_of(self, name: str) -> float {
        let v = self.values.get(name)
        if v is null { return 0.0 }
        return float(v)
    }
}

#: Splits a byte stream or datagrams into checked frames (unknown ids and bad checksums are counted and dropped).
pub class Parser {
    var buf: bytes
    pub var bad_crc: int
    pub var unknown: int
    pub var dropped: int

    pub fn init(self) {
        self.buf = bytes([])
        self.bad_crc = 0
        self.unknown = 0
        self.dropped = 0
    }

    #: Append `data` and return every complete frame now available.
    pub fn feed(self, data: bytes) -> list[Message] {
        self.buf = if self.buf.len() == 0 { data } else { self.buf.concat(data) }
        let out: list[Message] = []
        var pos = 0
        let n = self.buf.len()
        while pos < n {
            let stx = self.buf[pos]
            if stx != 0xFD and stx != 0xFE {
                pos += 1
                self.dropped += 1
                continue
            }
            if pos + 2 > n { break }
            let plen = self.buf[pos + 1]
            let v2 = stx == 0xFD
            let head = if v2 { 10 } else { 6 }
            var sig = 0
            if v2 and pos + 3 <= n and self.buf[pos + 2] & 1 == 1 { sig = 13 }
            let total = head + plen + 2 + sig
            if pos + total > n { break }
            let msgid = if v2 {
                self.buf[pos + 7] | self.buf[pos + 8] << 8 | self.buf[pos + 9] << 16
            } else {
                self.buf[pos + 5]
            }
            let seq = self.buf[pos + (if v2 { 4 } else { 2 })]
            let sysid = self.buf[pos + (if v2 { 5 } else { 3 })]
            let compid = self.buf[pos + (if v2 { 6 } else { 4 })]
            let s = SPECS.get(msgid)
            if s is null {
                self.unknown += 1
                pos += total
                continue
            }
            var crc = crc_x25(self.buf, pos + 1, pos + head + plen)
            crc = crc_accumulate(s.crc_extra, crc)
            let got = self.buf[pos + head + plen] | self.buf[pos + head + plen + 1] << 8
            if crc != got {
                self.bad_crc += 1
                pos += 1
                continue
            }
            let payload = self.buf.slice(pos + head, pos + head + plen)
            out.push(Message(msgid, s.name, sysid, compid, seq, v2, payload, unpack(s, payload)))
            pos += total
        }
        self.buf = if pos >= n { bytes([]) } else { self.buf.slice(pos, n) }
        return out
    }
}
