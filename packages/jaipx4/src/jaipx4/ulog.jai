#: PX4 ULog writer (file format version 1): header, flag bits, info, formats, parameters, subscriptions,
#: data, logged strings and sync messages, buffered, laid out byte for byte as PX4's logger writes them.
from std.io import open, File
from .ulog_formats import FORMATS

let _pack = __prim__.bytes_pack
let _join = __prim__.bytes_join

#: Logged string levels (Linux kernel severities), for `ULogWriter.log`.
pub const EMERG = 0
pub const ALERT = 1
pub const CRIT = 2
pub const ERR = 3
pub const WARNING = 4
pub const NOTICE = 5
pub const INFO = 6
pub const DEBUG = 7

let _CODES: dict[str, str] = {
    "int8_t": "b",
    "uint8_t": "B",
    "int16_t": "h",
    "uint16_t": "H",
    "int32_t": "i",
    "uint32_t": "I",
    "int64_t": "q",
    "uint64_t": "Q",
    "float": "f",
    "double": "d",
    "bool": "?",
    "char": "B",
}

let _SIZES: dict[str, int] = {
    "int8_t": 1,
    "uint8_t": 1,
    "int16_t": 2,
    "uint16_t": 2,
    "int32_t": 4,
    "uint32_t": 4,
    "int64_t": 8,
    "uint64_t": 8,
    "float": 4,
    "double": 8,
    "bool": 1,
    "char": 1,
}

let _FLUSH_BYTES = 65536
let _SYNC_US = 500000
let _SYNC: bytes = _pack(0, "HB8B", [8, 83, [0x2F, 0x73, 0x13, 0x20, 0x25, 0x0C, 0xBB, 0x12]])

#: One field of a format: its type, array length (0 for a scalar) and name.
pub class Field {
    pub let type_name: str
    pub let count: int
    pub let name: str
    pub let padding: bool
    pub let basic: bool
    #: How `write_fields` converts a value: 0 as given, 1 to int, 2 to bool.
    pub let coerce: int

    pub fn init(self, text: str) {
        let parts = text.split(" ")
        if parts.len() != 2 { throw ValueError(f"ULog field '{text}' is not `type name`") }
        let t = parts[0]
        let open_at = t.find("[")
        if open_at >= 0 {
            self.type_name = t[0:open_at]
            self.count = t[open_at + 1:t.len() - 1].to_int() ?? 0
            if self.count <= 0 { throw ValueError(f"ULog field '{text}' has a bad array length") }
        } else {
            self.type_name = t
            self.count = 0
        }
        self.name = parts[1]
        self.padding = self.name.starts_with("_padding")
        self.basic = _CODES.has(self.type_name)
        let tn = self.type_name
        self.coerce = if not self.basic or tn == "char" or tn == "float" or tn == "double" {
            0
        } elif tn == "bool" {
            2
        } else {
            1
        }
    }

    #: The field as written in an 'F' message.
    pub fn to_str(self) -> str {
        if self.count > 0 { return f"{self.type_name}[{self.count}] {self.name}" }
        return f"{self.type_name} {self.name}"
    }
}

#: A compiled format: its fields, sizes and the `bytes_pack` layout of its logged data.
pub class Format {
    pub let name: str
    pub let fields: list[Field]
    #: Names of the fields a caller supplies (padding left out), in logged order.
    pub let names: list[str]
    #: The fields behind `names`, and each name's position in it.
    pub let named: list[Field]
    pub let index: dict[str, int]
    #: Size in bytes with every padding field, as nested inside another format.
    pub var size: int
    #: Size of a 'D' payload: the top-level trailing padding is not logged, as in PX4.
    pub var logged_size: int
    #: Packing layout of the logged payload, nested formats inlined and padding as zero bytes.
    pub var layout: str
    #: Packing layout with any trailing padding kept, for use inside another format.
    pub var inner_layout: str
    #: True when `write` can pack the caller's values as given (no nested formats, no chars).
    pub var flat: bool
    #: Zero value of each named field, for `write_fields`.
    pub var zeros: list[any]
    #: Whether the sizes and layouts above are computed.
    pub var compiled: bool

    pub fn init(self, name: str, fields: list[str]) {
        if fields.len() == 0 { throw ValueError(f"ULog format {name} has no fields") }
        self.name = name
        self.fields = fields.map(|f| Field(f))
        self.names = []
        self.named = []
        self.index = {}
        for f in self.fields {
            if not f.padding {
                self.index[f.name] = self.names.len()
                self.names.push(f.name)
                self.named.push(f)
            }
        }
        self.size = 0
        self.logged_size = 0
        self.layout = ""
        self.inner_layout = ""
        self.flat = true
        self.zeros = []
        self.compiled = false
    }

    #: The body of this format's 'F' message.
    pub fn text(self) -> str {
        return self.name + ":" + ";".join(self.fields.map(|f| f.to_str())) + ";"
    }
}

fn _compile(formats: dict[str, Format], name: str, depth: int) -> Format {
    if not formats.has(name) { throw KeyError(f"no ULog format {name}") }
    let fmt = formats[name]
    if fmt.compiled { return fmt }
    if depth > 16 { throw ValueError(f"ULog format {name} nests itself") }
    var size = 0
    var layout = ""
    var flat = true
    var last_pad = 0
    let zeros: list[any] = []
    for f in fmt.fields {
        let n = if f.count > 0 { f.count } else { 1 }
        var part = ""
        var width = 0
        if f.basic {
            width = _SIZES[f.type_name] * n
            if f.padding {
                part = f"{width}x"
            } else {
                let code = _CODES[f.type_name]
                part = if f.count > 0 { f"{f.count}{code}" } else { code }
                if f.type_name == "char" { flat = false }
            }
        } else {
            let sub = _compile(formats, f.type_name, depth + 1)
            flat = false
            width = sub.size * n
            for _k in 0..n { part = part + sub.inner_layout }
        }
        if not f.padding { zeros.push(_zero(formats, f)) }
        last_pad = if f.padding { width } else { 0 }
        size += width
        layout = layout + part
    }
    fmt.size = size
    fmt.inner_layout = layout
    fmt.logged_size = size - last_pad
    fmt.layout = layout
    if last_pad > 0 {
        let tail = f"{last_pad}x"
        fmt.layout = layout[0:layout.len() - tail.len()]
    }
    fmt.flat = flat
    fmt.zeros = zeros
    fmt.compiled = true
    return fmt
}

fn _zero(formats: dict[str, Format], f: Field) -> any {
    var z: any = 0
    if not f.basic {
        z = formats[f.type_name].zeros
    } elif f.type_name == "char" {
        return if f.count > 0 { "" } else { 0 }
    } elif f.type_name == "float" or f.type_name == "double" {
        z = 0.0
    } elif f.type_name == "bool" {
        z = false
    }
    if f.count == 0 { return z }
    let out: list[any] = []
    for _k in 0..f.count { out.push(z) }
    return out
}

fn _chars(text: str, n: int) -> bytes {
    let raw = bytes(text)
    if raw.len() >= n { return raw.slice(0, n) }
    return raw.concat(bytes([0] * (n - raw.len())))
}

fn _flatten(formats: dict[str, Format], fmt: Format, values: list[any], out: list[any]) -> void {
    if values.len() != fmt.names.len() {
        throw ValueError(f"{fmt.name} takes {fmt.names.len()} values, got {values.len()}")
    }
    var j = 0
    for f in fmt.fields {
        if f.padding { continue }
        let v = values[j]
        j += 1
        if not f.basic {
            let sub = formats[f.type_name]
            if f.count == 0 {
                _flatten(formats, sub, v, out)
            } else {
                for e in v { _flatten(formats, sub, e, out) }
            }
        } elif f.type_name == "char" and f.count > 0 {
            out.push(_chars(v, f.count))
        } else {
            out.push(v)
        }
    }
}

fn _coerce(v: any, kind: int) -> any {
    if kind == 1 and v is float { return v.to_int() }
    if kind == 2 and not v is bool { return v != 0 }
    return v
}

fn _from_dict(formats: dict[str, Format], fmt: Format, values: dict[str, any]) -> list[any] {
    let out = fmt.zeros.copy()
    for (name, v) in values.items() {
        if not fmt.index.has(name) { throw KeyError(f"{fmt.name} has no field {name}") }
        let j = fmt.index[name]
        let f = fmt.named[j]
        if f.basic {
            if f.coerce == 0 {
                out[j] = v
            } elif f.count == 0 {
                out[j] = _coerce(v, f.coerce)
            } else {
                out[j] = v.map(|e| _coerce(e, f.coerce))
            }
        } elif f.count == 0 {
            out[j] = _from_dict(formats, formats[f.type_name], v)
        } else {
            let items: list[any] = []
            for e in v { items.push(_from_dict(formats, formats[f.type_name], e)) }
            out[j] = items
        }
    }
    return out
}

fn _message(kind: int, body: bytes) -> bytes {
    if body.len() > 65535 { throw ValueError(f"ULog message of {body.len()} bytes is too long") }
    return _pack(0, "HB", [body.len(), kind]).concat(body)
}

fn _keyed(key: str, value: bytes) -> bytes {
    let k = bytes(key)
    if k.len() > 255 { throw ValueError(f"ULog key '{key}' is too long") }
    return _pack(0, "B", [k.len()]).concat(k).concat(value)
}

fn _typed(key: str, value: any, type_name: str) -> (str, bytes) {
    if type_name == "" or type_name == "char" {
        let raw = bytes(f"{value}")
        return (f"char[{raw.len()}] {key}", raw)
    }
    if not _CODES.has(type_name) { throw ValueError(f"'{type_name}' is not a ULog basic type") }
    return (f"{type_name} {key}", _pack(0, _CODES[type_name], [value]))
}

#: Writes one `.ulg` file that pyulog, PX4's Flight Review and PX4's own tools read.
#:
#: Definitions (info, parameters, formats) are held until the data section starts, at the first
#: `subscribe` or `log`; after that `define` is refused, while `info` and `param` are written as
#: data-section messages. Every format in `jaipx4.ulog_formats.FORMATS` is predefined.
#:
#: ```
#: let w = ULogWriter("/tmp/flight.ulg", 0)
#: w.info("sys_name", "JaiPX4")
#: w.param("MPC_THR_HOVER", 0.6, false)
#: let id = w.subscribe("vehicle_land_detected", 0)
#: w.write_fields(id, {"timestamp": 1000, "landed": true})
#: w.close()
#: ```
pub class ULogWriter {
    pub let path: str
    pub let start_us: int
    pub let formats: dict[str, Format]
    var order: list[str]
    var file: File
    var parts: list[bytes]
    var pending: int
    var defs_info: list[bytes]
    var defs_param: list[bytes]
    var defs_default: list[bytes]
    var started: bool
    var closed: bool
    var next_sync: int
    var heads: list[bytes]
    var subs: list[Format]
    var flat: list[bool]
    var stamped: list[bool]
    var topics: list[str]
    #: Bytes handed to the file so far.
    pub var written: int

    #: Create `path`; `start_us` is the header timestamp (microseconds since boot).
    pub fn init(self, path: str, start_us: int) {
        self.path = path
        self.start_us = start_us
        self.formats = {}
        self.order = []
        for name in FORMATS.keys() {
            self.formats[name] = Format(name, FORMATS[name])
            self.order.push(name)
        }
        self.file = open(path, "w")
        self.parts = []
        self.pending = 0
        self.defs_info = []
        self.defs_param = []
        self.defs_default = []
        self.started = false
        self.closed = false
        self.next_sync = 0
        self.heads = []
        self.subs = []
        self.flat = []
        self.stamped = []
        self.topics = []
        self.written = 0
    }

    #: Add or replace format `name` with `fields` (`type name` or `type[n] name`, ULog types or
    #: other format names). Only before the data section starts.
    pub fn define(self, name: str, fields: list[str]) -> void {
        if self.started { throw ValueError(f"define({name}) after the data section started") }
        if not self.formats.has(name) { self.order.push(name) }
        self.formats[name] = Format(name, fields)
        for n in self.order { self.formats[n].compiled = false }
    }

    #: An 'I' message: strings are `char[n]`, otherwise `type_name` (default `int32_t` for ints,
    #: `float` for floats), e.g. `info("ver_sw_release", 0x01120000, "uint32_t")`.
    pub fn info(self, key: str, value: any, type_name: str = "") -> void {
        var t = type_name
        if t == "" and not value is str { t = if value is float { "float" } else { "int32_t" } }
        let (k, raw) = _typed(key, value, t)
        let m = _message(73, _keyed(k, raw))
        if self.started { self._put(m) } else { self.defs_info.push(m) }
    }

    #: An 'M' message (a string; `continued` marks a continuation of the previous one with this key).
    pub fn info_multi(self, key: str, value: str, continued: bool = false) -> void {
        let (k, raw) = _typed(key, value, "char")
        let flag = if continued { 1 } else { 0 }
        let m = _message(77, _pack(0, "B", [flag]).concat(_keyed(k, raw)))
        if self.started { self._put(m) } else { self.defs_info.push(m) }
    }

    #: A 'P' message: `int32_t` when `integer`, else `float`. After the data section starts it
    #: records a parameter change.
    pub fn param(self, name: str, value: any, integer: bool) -> void {
        let (k, raw) = _typed(name, if integer {
            value.to_int()
        } else {
            value
        }, if integer {
            "int32_t"
        } else {
            "float"
        })
        let m = _message(80, _keyed(k, raw))
        if self.started { self._put(m) } else { self.defs_param.push(m) }
    }

    #: A 'Q' message: the default of a parameter; `types` bit 0 is the system default, bit 1 the
    #: airframe default.
    pub fn param_default(self, name: str, value: any, integer: bool, types: int = 1) -> void {
        let (k, raw) = _typed(name, if integer {
            value.to_int()
        } else {
            value
        }, if integer {
            "int32_t"
        } else {
            "float"
        })
        let m = _message(81, _pack(0, "B", [types]).concat(_keyed(k, raw)))
        if self.started { self._put(m) } else { self.defs_default.push(m) }
    }

    #: Subscribe topic (format) `topic` as instance `multi_id` and return its msg_id for `write`.
    pub fn subscribe(self, topic: str, multi_id: int = 0) -> int {
        self._start()
        let fmt = _compile(self.formats, topic, 0)
        let id = self.subs.len()
        if id > 65535 { throw ValueError("more than 65536 ULog subscriptions") }
        self._put(_message(65, _pack(0, "BH", [multi_id, id]).concat(bytes(topic))))
        self.heads.push(_pack(0, "HBH", [fmt.logged_size + 2, 68, id]))
        self.subs.push(fmt)
        self.flat.push(fmt.flat)
        self.stamped.push(
            fmt.fields[0].name == "timestamp" and fmt.fields[0].type_name == "uint64_t"
        )
        self.topics.push(topic)
        return id
    }

    #: Names of the values `write` takes for `msg_id`, in order (padding left out).
    pub fn fields(self, msg_id: int) -> list[str] { return self.subs[msg_id].names }

    #: Log one sample of `msg_id`: a value per named field in format order, arrays as lists,
    #: nested formats as lists of their own values, `char[n]` as a string. Bool fields take bools,
    #: integer fields ints; float fields take either. Padding is written as zero bytes.
    pub fn write(self, msg_id: int, values: list[any]) -> void {
        if self.stamped[msg_id] {
            let t: int = values[0]
            if t >= self.next_sync { self._sync(t) }
        }
        var payload: bytes
        if self.flat[msg_id] {
            payload = _pack(0, self.subs[msg_id].layout, values)
        } else {
            let out: list[any] = []
            _flatten(self.formats, self.subs[msg_id], values, out)
            payload = _pack(0, self.subs[msg_id].layout, out)
        }
        self.parts.push(self.heads[msg_id])
        self.parts.push(payload)
        self.pending += payload.len() + 5
        if self.pending >= _FLUSH_BYTES { self._drain() }
    }

    #: Log one sample of `msg_id` from field name to value; missing fields are zero. Nested
    #: formats take dicts (arrays of them, lists of dicts).
    pub fn write_fields(self, msg_id: int, values: dict[str, any]) -> void {
        self.write(msg_id, _from_dict(self.formats, self.subs[msg_id], values))
    }

    #: An 'L' message: `level` 0 (EMERG) to 7 (DEBUG), written as its ASCII digit like PX4.
    pub fn log(self, level: int, text: str, timestamp_us: int) -> void {
        self._start()
        let lv = if level < 10 { level + 48 } else { level }
        self._put(_message(76, _pack(0, "BQ", [lv, timestamp_us]).concat(bytes(text))))
    }

    #: An 'S' sync message now.
    pub fn sync(self) -> void {
        self._start()
        self._put(_SYNC)
    }

    #: Write everything buffered to the file.
    pub fn flush(self) -> void {
        self._start()
        self._drain()
        self.file.flush()
    }

    #: Flush and close the file. Closing twice does nothing.
    pub fn close(self) -> void {
        if self.closed { return }
        self._start()
        self._drain()
        self.file.close()
        self.closed = true
    }

    fn _sync(self, t: int) -> void {
        self.parts.push(_SYNC)
        self.pending += 11
        self.next_sync = t + _SYNC_US
    }

    fn _put(self, data: bytes) -> void {
        self.parts.push(data)
        self.pending += data.len()
        if self.pending >= _FLUSH_BYTES { self._drain() }
    }

    fn _drain(self) -> void {
        if self.parts.len() == 0 { return }
        let data = if self.parts.len() == 1 { self.parts[0] } else { _join(self.parts) }
        let _n = self.file.write_bytes(data)
        self.written += data.len()
        self.parts = []
        self.pending = 0
    }

    fn _start(self) -> void {
        if self.closed { throw ValueError(f"{self.path} is closed") }
        if self.started { return }
        self.started = true
        let magic: list[any] = [0x55, 0x4C, 0x6F, 0x67, 0x01, 0x12, 0x35]
        self._put(_pack(0, "7BBQ", [magic, 1, self.start_us]))
        let compat: list[any] = [if self.defs_default.len() > 0 {
            1
        } else {
            0
        }, 0, 0, 0, 0, 0, 0, 0]
        let zeros8: list[any] = [0, 0, 0, 0, 0, 0, 0, 0]
        let offsets: list[any] = [0, 0, 0]
        self._put(_pack(0, "HB8B8B3Q", [40, 66, compat, zeros8, offsets]))
        for m in self.defs_info { self._put(m) }
        for name in self.order {
            let _f = _compile(self.formats, name, 0)
            self._put(_message(70, bytes(self.formats[name].text())))
        }
        for m in self.defs_param { self._put(m) }
        for m in self.defs_default { self._put(m) }
        self.defs_info = []
        self.defs_param = []
        self.defs_default = []
    }
}

#: Names of the values `ULogWriter.write` takes for PX4 topic `topic`, in order (padding left out).
pub fn field_names(topic: str) -> list[str] { return Format(topic, FORMATS[topic]).names }
