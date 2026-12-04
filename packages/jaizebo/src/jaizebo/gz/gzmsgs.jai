#: gz-msgs: a schema-driven protobuf codec for every gz.msgs type, with proto3 presence rules and the protobuf text
#: format that `gz topic -e` prints. The schema is generated from gz-msgs' descriptor set (`gzmsgs_schema.jai`).
from std.math import INF
from .gzmsgs_schema import MESSAGES, ENUMS

pub const T_DOUBLE: int = 1
pub const T_FLOAT: int = 2
pub const T_INT64: int = 3
pub const T_UINT64: int = 4
pub const T_INT32: int = 5
pub const T_FIXED64: int = 6
pub const T_FIXED32: int = 7
pub const T_BOOL: int = 8
pub const T_STRING: int = 9
pub const T_GROUP: int = 10
pub const T_MESSAGE: int = 11
pub const T_BYTES: int = 12
pub const T_UINT32: int = 13
pub const T_ENUM: int = 14
pub const T_SFIXED32: int = 15
pub const T_SFIXED64: int = 16
pub const T_SINT32: int = 17
pub const T_SINT64: int = 18

#: A field of a message type.
pub class FieldDef {
    pub var name: str
    pub var number: int
    pub var kind: int
    pub var repeated: bool
    pub var type_name: str
    pub var packed: bool
    pub var oneof: int
    pub var optional: bool

    pub fn init(
        self,
        name: str,
        number: int,
        kind: int,
        repeated: bool,
        type_name: str,
        packed: bool,
        oneof: int,
        optional: bool
    ) {
        self.name = name
        self.number = number
        self.kind = kind
        self.repeated = repeated
        self.type_name = type_name
        self.packed = packed
        self.oneof = oneof
        self.optional = optional
    }

    #: True when the field tracks presence (message, proto3 `optional`, oneof member).
    pub fn has_presence(self) -> bool {
        return not self.repeated and (self.kind == T_MESSAGE or self.optional or self.oneof >= 0)
    }
}

#: A message type: fields in declaration order, indexed by number and name.
pub class MsgDef {
    pub var name: str
    pub var fields: list[FieldDef]
    pub var by_number: dict[int, FieldDef]
    pub var by_name: dict[str, FieldDef]
    pub var sorted: list[FieldDef]

    pub fn init(self, name: str) {
        self.name = name
        self.fields = []
        self.by_number = {}
        self.by_name = {}
        self.sorted = []
    }
}

#: An enum type: value names to numbers and back (the first name wins for aliases).
pub class EnumDef {
    pub var name: str
    pub var values: dict[str, int]
    pub var names: dict[int, str]
    pub var first: int

    pub fn init(self, name: str) {
        self.name = name
        self.values = {}
        self.names = {}
        self.first = 0
    }
}

let _msgs: dict[str, MsgDef] = {}
let _enums: dict[str, EnumDef] = {}
let _short: dict[str, str] = {}

fn _load() -> void {
    if _msgs.len() > 0 { return }
    for line in MESSAGES {
        let parts = line.split("|")
        let d = MsgDef(parts[0])
        for k in 1..parts.len() {
            let f = parts[k].split(",")
            let fd = FieldDef(
                f[0],
                f[1].to_int() ?? 0,
                f[2].to_int() ?? 0,
                f[3] == "3",
                f[4],
                f[5] == "1",
                f[6].to_int() ?? -1,
                f[7] == "1"
            )
            d.fields.push(fd)
            d.by_number[fd.number] = fd
            d.by_name[fd.name] = fd
        }
        d.sorted = d.fields.sorted(key: |x| x.number)
        _msgs[d.name] = d
        let dot = d.name.rfind(".")
        let short = d.name.slice(dot + 1, d.name.len())
        if d.name.starts_with("gz.msgs.") and not _short.has(short) { _short[short] = d.name }
    }
    for line in ENUMS {
        let parts = line.split("|")
        let e = EnumDef(parts[0])
        for k in 1..parts.len() {
            let kv = parts[k].split(",")
            let n = kv[1].to_int() ?? 0
            e.values[kv[0]] = n
            if not e.names.has(n) { e.names[n] = kv[0] }
            if k == 1 { e.first = n }
        }
        _enums[e.name] = e
    }
}

#: The full name of a message type given as `gz.msgs.Pose`, `.gz.msgs.Pose`, `gz::msgs::Pose` or `Pose`; "" if unknown.
pub fn full_name(name: str) -> str {
    _load()
    var n = name.strip().replace("::", ".")
    if n.starts_with(".") { n = n.slice(1, n.len()) }
    if _msgs.has(n) { return n }
    if n.starts_with("ignition.msgs.") {
        let g = "gz.msgs." + n.slice(14, n.len())
        if _msgs.has(g) { return g }
    }
    return _short.get(n) ?? ""
}

#: The definition of message type `name`.
pub fn msg_def(name: str) -> MsgDef {
    _load()
    let f = full_name(name)
    if f == "" { throw ValueError(f"unknown gz message type {name}") }
    return _msgs[f]
}

#: The definition of enum type `name` (fully qualified, leading dot allowed), or null.
pub fn enum_def(name: str) -> EnumDef? {
    _load()
    let n = if name.starts_with(".") { name.slice(1, name.len()) } else { name }
    return _enums.get(n)
}

#: Every known message type name, sorted.
pub fn message_types() -> list[str] {
    _load()
    return _msgs.keys().sorted()
}

fn _default(fd: FieldDef) -> any {
    if fd.repeated { return [] }
    let k = fd.kind
    if k == T_DOUBLE or k == T_FLOAT { return 0.0 }
    if k == T_BOOL { return false }
    if k == T_STRING { return "" }
    if k == T_BYTES { return bytes([]) }
    if k == T_MESSAGE { return GzMsg(fd.type_name) }
    if k == T_ENUM {
        let e = enum_def(fd.type_name)
        return if e is null { 0 } else { e.first }
    }
    return 0
}

#: A gz message: its type and the fields set on it. Unset fields read as proto3 defaults.
pub class GzMsg {
    pub var type_name: str
    pub var fields: dict[str, any]

    pub fn init(self, type_name: str, fields: dict[str, any]? = null) {
        let f = full_name(type_name)
        if f == "" { throw ValueError(f"unknown gz message type {type_name}") }
        self.type_name = f
        self.fields = {}
        if fields is not null {
            for (k, v) in (fields ?? {}).items() { self.set(k, v) }
        }
    }

    #: The definition of this message's type.
    pub fn def(self) -> MsgDef { return _msgs[self.type_name] }

    #: Field `name` (its default when unset; a nested message read this way is not attached).
    pub fn get(self, name: str) -> any {
        let v = self.fields.get(name)
        if v is not null { return v }
        let fd = self.def().by_name.get(name) ?? (throw ValueError(f"{self.type_name} has no field {name}"))
        return _default(fd)
    }

    pub fn __getitem__(self, name: str) -> any { return self.get(name) }

    pub fn __setitem__(self, name: str, value: any) -> void {
        let _m = self.set(name, value)
    }

    #: True if field `name` was set (or decoded).
    pub fn has(self, name: str) -> bool { return self.fields.has(name) }

    #: Set field `name`; dicts become nested messages, ints for enum fields may also be value names. Returns self.
    pub fn set(self, name: str, value: any) -> GzMsg {
        let fd = self.def().by_name.get(name) ?? (throw ValueError(f"{self.type_name} has no field {name}"))
        if fd.repeated {
            let out: list[any] = []
            for v in value { out.push(_coerce(fd, v)) }
            self.fields[name] = out
        } else {
            self.fields[name] = _coerce(fd, value)
        }
        if fd.oneof >= 0 {
            for other in self.def().fields {
                if other.oneof == fd.oneof and other.name != name and self.fields.has(other.name) {
                    self.fields.remove(other.name)
                }
            }
        }
        return self
    }

    #: The nested message in field `name`, created and attached when unset.
    pub fn msg(self, name: str) -> GzMsg {
        let v = self.fields.get(name)
        if v is not null { return v }
        let fd = self.def().by_name.get(name) ?? (throw ValueError(f"{self.type_name} has no field {name}"))
        if fd.kind != T_MESSAGE or fd.repeated {
            throw ValueError(f"{self.type_name}.{name} is not a singular message")
        }
        let m = GzMsg(fd.type_name)
        self.fields[name] = m
        return m
    }

    #: Append `value` to repeated field `name` (a new empty message when `value` is null for message fields);
    #: returns the appended value.
    pub fn add(self, name: str, value: any = null) -> any {
        let fd = self.def().by_name.get(name) ?? (throw ValueError(f"{self.type_name} has no field {name}"))
        if not fd.repeated { throw ValueError(f"{self.type_name}.{name} is not repeated") }
        var l = self.fields.get(name)
        if l is null {
            let made: list[any] = []
            self.fields[name] = made
            l = made
        }
        let v = if value is null and fd.kind == T_MESSAGE {
            GzMsg(fd.type_name)
        } else {
            _coerce(fd, value)
        }
        (l ?? []).push(v)
        return v
    }

    #: Remove field `name`.
    pub fn clear(self, name: str) -> void {
        if self.fields.has(name) { self.fields.remove(name) }
    }

    pub fn __eq__(self, other: any) -> bool {
        if not other is GzMsg { return false }
        return self.type_name == other.type_name and encode(self) == encode(other)
    }

    pub fn __repr__(self) -> str {
        return f"{self.type_name} {{ {to_text(self).strip().replace(chr(10), ' ')} }}"
    }

    #: Protobuf text format, as `gz topic -e` prints it.
    pub fn text(self) -> str { return to_text(self) }
}

fn _coerce(fd: FieldDef, v: any) -> any {
    let k = fd.kind
    if k == T_MESSAGE {
        if v is GzMsg { return v }
        if v is dict { return GzMsg(fd.type_name, v) }
        throw TypeError(f"field {fd.name} wants a {fd.type_name} message")
    }
    if k == T_DOUBLE or k == T_FLOAT { return float(v) }
    if k == T_BOOL { return v == true }
    if k == T_STRING { return str(v) }
    if k == T_BYTES {
        if v is str { return bytes(v) }
        return v
    }
    if k == T_ENUM and v is str {
        let e = enum_def(fd.type_name)
        if e is not null {
            let n = (e ?? EnumDef("")).values.get(v)
            if n is not null { return n ?? 0 }
        }
        throw ValueError(f"{v} is not a value of {fd.type_name}")
    }
    return int(v)
}

fn _is_default(fd: FieldDef, v: any) -> bool {
    let k = fd.kind
    if k == T_DOUBLE or k == T_FLOAT {
        return v == 0.0 and __prim__.bytes_pack(0, "d", [v])[7] < 128
    }
    if k == T_BOOL { return v == false }
    if k == T_STRING { return v == "" }
    if k == T_BYTES { return v.len() == 0 }
    if k == T_MESSAGE { return false }
    return v == 0
}

class _Out {
    pub var chunks: list[bytes]
    pub var cur: list[int]

    pub fn init(self) {
        self.chunks = []
        self.cur = []
    }

    pub fn varint(self, v: int) -> void {
        var x = v
        if x >= 0 and x < 128 {
            self.cur.push(x)
            return
        }
        for _i in 0..10 {
            let low = x & 127
            x = __prim__.i64_ushr(x, 7)
            if x == 0 {
                self.cur.push(low)
                return
            }
            self.cur.push(low | 128)
        }
    }

    pub fn raw(self, b: bytes) -> void {
        if self.cur.len() > 0 {
            self.chunks.push(bytes(self.cur))
            self.cur = []
        }
        self.chunks.push(b)
    }

    pub fn ints(self, b: bytes) -> void {
        for x in b { self.cur.push(x) }
    }

    pub fn done(self) -> bytes {
        if self.cur.len() > 0 {
            self.chunks.push(bytes(self.cur))
            self.cur = []
        }
        if self.chunks.len() == 1 { return self.chunks[0] }
        return __prim__.bytes_join(self.chunks)
    }
}

fn _wire(kind: int) -> int {
    if kind == T_DOUBLE or kind == T_FIXED64 or kind == T_SFIXED64 { return 1 }
    if kind == T_FLOAT or kind == T_FIXED32 or kind == T_SFIXED32 { return 5 }
    if kind == T_STRING or kind == T_BYTES or kind == T_MESSAGE { return 2 }
    return 0
}

fn _zig(v: int, bits: int) -> int {
    if bits == 32 { return (v << 1 ^ v >> 31) & 0xFFFFFFFF }
    return v << 1 ^ v >> 63
}

fn _put_scalar(out: _Out, kind: int, v: any) -> void {
    if kind == T_DOUBLE {
        out.ints(__prim__.bytes_pack(0, "d", [v]))
    } elif kind == T_FLOAT {
        out.ints(__prim__.bytes_pack(0, "f", [v]))
    } elif kind == T_FIXED64 or kind == T_SFIXED64 {
        out.ints(__prim__.bytes_pack(0, "q", [v]))
    } elif kind == T_FIXED32 {
        out.ints(__prim__.bytes_pack(0, "I", [v & 0xFFFFFFFF]))
    } elif kind == T_SFIXED32 {
        out.ints(__prim__.bytes_pack(0, "i", [v]))
    } elif kind == T_BOOL {
        out.varint(if v { 1 } else { 0 })
    } elif kind == T_SINT32 {
        out.varint(_zig(v, 32))
    } elif kind == T_SINT64 {
        out.varint(_zig(v, 64))
    } elif kind == T_UINT32 {
        out.varint(v & 0xFFFFFFFF)
    } else {
        out.varint(v)
    }
}

fn _put_len(out: _Out, number: int, payload: bytes) -> void {
    out.varint(number << 3 | 2)
    out.varint(payload.len())
    if payload.len() < 64 { out.ints(payload) } else { out.raw(payload) }
}

fn _encode_into(m: GzMsg, out: _Out) -> void {
    let d = m.def()
    for fd in d.sorted {
        let v0 = m.fields.get(fd.name)
        if v0 is null { continue }
        let v: any = v0
        let k = fd.kind
        if fd.repeated {
            let items: list[any] = v
            if items.len() == 0 { continue }
            if fd.packed and _wire(k) != 2 {
                let body = _Out()
                if k == T_DOUBLE {
                    body.raw(__prim__.bytes_pack(0, f"{items.len()}d", [items]))
                } elif k == T_FLOAT {
                    body.raw(__prim__.bytes_pack(0, f"{items.len()}f", [items]))
                } else {
                    for x in items { _put_scalar(body, k, x) }
                }
                _put_len(out, fd.number, body.done())
                continue
            }
            for x in items { _put_one(out, fd, x) }
            continue
        }
        if not fd.has_presence() and _is_default(fd, v) { continue }
        _put_one(out, fd, v)
    }
}

fn _put_one(out: _Out, fd: FieldDef, v: any) -> void {
    let k = fd.kind
    if k == T_MESSAGE {
        let inner = _Out()
        _encode_into(v, inner)
        _put_len(out, fd.number, inner.done())
    } elif k == T_STRING {
        _put_len(out, fd.number, bytes(v))
    } elif k == T_BYTES {
        _put_len(out, fd.number, v)
    } else {
        out.varint(fd.number << 3 | _wire(k))
        _put_scalar(out, k, v)
    }
}

#: The protobuf encoding of `m`.
pub fn encode(m: GzMsg) -> bytes {
    let out = _Out()
    _encode_into(m, out)
    return out.done()
}

class _In {
    pub var data: bytes
    pub var pos: int
    pub var end: int

    pub fn init(self, data: bytes, pos: int, end: int) {
        self.data = data
        self.pos = pos
        self.end = end
    }

    pub fn varint(self) -> int {
        var shift = 0
        var result = 0
        while true {
            if self.pos >= self.end { throw ValueError("protobuf: truncated varint") }
            let b = self.data[self.pos]
            self.pos += 1
            if shift < 64 { result = result | (b & 127) << shift }
            if b < 128 { return result }
            shift += 7
            if shift >= 70 { throw ValueError("protobuf: varint too long") }
        }
        return result
    }

    pub fn take(self, n: int) -> int {
        let at = self.pos
        if n < 0 or self.pos + n > self.end { throw ValueError("protobuf: truncated field") }
        self.pos += n
        return at
    }
}

fn _signed32(v: int) -> int {
    let x = v & 0xFFFFFFFF
    return if x >= 0x80000000 { x - 0x100000000 } else { x }
}

fn _scalar(inp: _In, kind: int, wire: int) -> any {
    if wire == 1 {
        let at = inp.take(8)
        if kind == T_DOUBLE { return __prim__.bytes_unpack("d", inp.data, at, 0)[0] }
        return __prim__.bytes_unpack("q", inp.data, at, 0)[0]
    }
    if wire == 5 {
        let at = inp.take(4)
        if kind == T_FLOAT { return __prim__.bytes_unpack("f", inp.data, at, 0)[0] }
        if kind == T_SFIXED32 { return __prim__.bytes_unpack("i", inp.data, at, 0)[0] }
        return __prim__.bytes_unpack("I", inp.data, at, 0)[0]
    }
    let v = inp.varint()
    if kind == T_BOOL { return v != 0 }
    if kind == T_INT32 or kind == T_ENUM { return _signed32(v) }
    if kind == T_UINT32 { return v & 0xFFFFFFFF }
    if kind == T_SINT32 or kind == T_SINT64 { return __prim__.i64_ushr(v, 1) ^ -(v & 1) }
    return v
}

fn _skip(inp: _In, wire: int) -> void {
    if wire == 0 {
        let _v = inp.varint()
    } elif wire == 1 {
        let _a = inp.take(8)
    } elif wire == 5 {
        let _a = inp.take(4)
    } elif wire == 2 {
        let _a = inp.take(inp.varint())
    } else {
        throw ValueError(f"protobuf: unsupported wire type {wire}")
    }
}

fn _decode_into(m: GzMsg, inp: _In) -> void {
    let d = m.def()
    while inp.pos < inp.end {
        let tag = inp.varint()
        let number = __prim__.i64_ushr(tag, 3)
        let wire = tag & 7
        let fd0 = d.by_number.get(number)
        if fd0 is null {
            _skip(inp, wire)
            continue
        }
        let fd = fd0 ?? FieldDef("", 0, 0, false, "", false, -1, false)
        let k = fd.kind
        if k == T_MESSAGE {
            let n = inp.varint()
            let at = inp.take(n)
            var sub: GzMsg? = null
            if fd.repeated {
                sub = GzMsg(fd.type_name)
                let _a = m.add(fd.name, sub)
            } else {
                let existing = m.fields.get(fd.name)
                sub = if existing is null { GzMsg(fd.type_name) } else { existing }
                m.fields[fd.name] = sub
            }
            _decode_into(sub ?? m, _In(inp.data, at, at + n))
            continue
        }
        if k == T_STRING or k == T_BYTES {
            let n = inp.varint()
            let at = inp.take(n)
            let raw = inp.data.slice(at, at + n)
            let v: any = if k == T_STRING { raw.decode() } else { raw }
            if fd.repeated { let _a = m.add(fd.name, v) } else { m.fields[fd.name] = v }
            continue
        }
        if wire == 2 and fd.repeated {
            let n = inp.varint()
            let at = inp.take(n)
            var l = m.fields.get(fd.name)
            if l is null {
                let made: list[any] = []
                m.fields[fd.name] = made
                l = made
            }
            let lst: list[any] = l ?? []
            if k == T_DOUBLE and n % 8 == 0 {
                for x in __prim__.bytes_unpack(f"{n // 8}d", inp.data, at, 0)[0] { lst.push(x) }
                continue
            }
            if k == T_FLOAT and n % 4 == 0 {
                for x in __prim__.bytes_unpack(f"{n // 4}f", inp.data, at, 0)[0] { lst.push(x) }
                continue
            }
            let sub = _In(inp.data, at, at + n)
            let w = _wire(k)
            while sub.pos < sub.end { lst.push(_scalar(sub, k, w)) }
            continue
        }
        let v = _scalar(inp, k, wire)
        if fd.repeated { let _a = m.add(fd.name, v) } else { m.fields[fd.name] = v }
    }
}

#: Decode `data` as message type `type`.
pub fn decode(type_name: str, data: bytes) -> GzMsg {
    let m = GzMsg(type_name)
    _decode_into(m, _In(data, 0, data.len()))
    return m
}

fn _isnan(v: float) -> bool { return v != v }

fn _isinf(v: float) -> bool { return v == INF or v == -INF }

fn _dtoa(v: float) -> str {
    if _isnan(v) { return "nan" }
    if _isinf(v) { return if v > 0.0 { "inf" } else { "-inf" } }
    let s = f"{v:.15g}"
    if (s.to_float() ?? 0.0) == v { return s }
    return f"{v:.17g}"
}

fn _ftoa(v: float) -> str {
    if _isnan(v) { return "nan" }
    if _isinf(v) { return if v > 0.0 { "inf" } else { "-inf" } }
    let s = f"{v:.6g}"
    if __prim__.f32_round(s.to_float() ?? 0.0) == __prim__.f32_round(v) { return s }
    return f"{v:.9g}"
}

fn _escape_byte(b: int) -> str {
    if b == 10 { return "\\n" }
    if b == 13 { return "\\r" }
    if b == 9 { return "\\t" }
    if b == 34 { return "\\\"" }
    if b == 39 { return "\\'" }
    if b == 92 { return "\\\\" }
    if b < 32 or b >= 127 { return "\\" + str(b // 64) + str(b // 8 % 8) + str(b % 8) }
    return chr(b)
}

fn _escape(raw: bytes) -> str {
    var out = ""
    for b in raw { out += _escape_byte(b) }
    return out
}

fn _escape_str(s: str) -> str {
    var out = ""
    for ch in s.chars() {
        let c = ord(ch)
        out += if c < 128 { _escape_byte(c) } else { ch }
    }
    return out
}

fn _u64_text(v: int) -> str {
    if v >= 0 { return str(v) }
    let q = __prim__.i64_ushr(v, 1) // 5
    let r = v -% q *% 10
    return str(q) + str(r)
}

fn _value_text(fd: FieldDef, v: any) -> str {
    let k = fd.kind
    if k == T_DOUBLE { return _dtoa(v) }
    if k == T_FLOAT { return _ftoa(v) }
    if k == T_BOOL { return if v { "true" } else { "false" } }
    if k == T_STRING { return "\"" + _escape_str(v) + "\"" }
    if k == T_BYTES { return "\"" + _escape(v) + "\"" }
    if k == T_ENUM {
        let e = enum_def(fd.type_name)
        if e is not null {
            let n = (e ?? EnumDef("")).names.get(v)
            if n is not null { return n ?? "" }
        }
        return str(v)
    }
    if k == T_UINT64 or k == T_FIXED64 { return _u64_text(v) }
    return str(v)
}

fn _text_into(m: GzMsg, indent: str, out: list[str]) -> void {
    for fd in m.def().sorted {
        let v0 = m.fields.get(fd.name)
        if v0 is null { continue }
        let v: any = v0
        let items: list[any] = if fd.repeated { v } else { [v] }
        if not fd.repeated and not fd.has_presence() and _is_default(fd, v) { continue }
        for x in items {
            if fd.kind == T_MESSAGE {
                out.push(indent + fd.name + " {")
                _text_into(x, indent + "  ", out)
                out.push(indent + "}")
            } else {
                out.push(indent + fd.name + ": " + _value_text(fd, x))
            }
        }
    }
}

#: Protobuf text format of `m` (C++ `DebugString`), one field per line, fields in number order.
pub fn to_text(m: GzMsg) -> str {
    let out: list[str] = []
    _text_into(m, "", out)
    if out.len() == 0 { return "" }
    return "\n".join(out) + "\n"
}
