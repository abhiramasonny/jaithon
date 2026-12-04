#: Regenerate `gz/gzmsgs_schema.jai` from gz-msgs' descriptor set:
#: `jaithon run packages/jaizebo/tools/gen_gzmsgs.jai -- <gz-msgs10.gz_desc> <out.jai>`.
from std.io import read_bytes, write_file
from std.os import argv

class _F {
    pub var number: int
    pub var wire: int
    pub var int_value: int
    pub var raw: bytes

    pub fn init(self, number: int, wire: int, int_value: int, raw: bytes) {
        self.number = number
        self.wire = wire
        self.int_value = int_value
        self.raw = raw
    }
}

fn _fields(data: bytes) -> list[_F] {
    let out: list[_F] = []
    var pos = 0
    let n = data.len()
    while pos < n {
        var tag = 0
        var shift = 0
        while true {
            let b = data[pos]
            pos += 1
            tag = tag | (b & 127) << shift
            if b < 128 { break }
            shift += 7
        }
        let number = tag >> 3
        let wire = tag & 7
        if wire == 0 {
            var v = 0
            var s = 0
            while true {
                let b = data[pos]
                pos += 1
                v = v | (b & 127) << s
                if b < 128 { break }
                s += 7
            }
            out.push(_F(number, wire, v, bytes([])))
        } elif wire == 2 {
            var len = 0
            var s = 0
            while true {
                let b = data[pos]
                pos += 1
                len = len | (b & 127) << s
                if b < 128 { break }
                s += 7
            }
            out.push(_F(number, wire, 0, data.slice(pos, pos + len)))
            pos += len
        } elif wire == 1 {
            out.push(_F(number, wire, 0, data.slice(pos, pos + 8)))
            pos += 8
        } elif wire == 5 {
            out.push(_F(number, wire, 0, data.slice(pos, pos + 4)))
            pos += 4
        } else {
            throw ValueError(f"wire type {wire}")
        }
    }
    return out
}

fn _str(fs: list[_F], number: int) -> str {
    for f in fs {
        if f.number == number { return f.raw.decode() }
    }
    return ""
}

fn _int(fs: list[_F], number: int, fallback: int) -> int {
    for f in fs {
        if f.number == number { return f.int_value }
    }
    return fallback
}

fn _all(fs: list[_F], number: int) -> list[bytes] {
    let out: list[bytes] = []
    for f in fs {
        if f.number == number { out.push(f.raw) }
    }
    return out
}

let _PACKABLE = [1, 2, 3, 4, 5, 6, 7, 8, 13, 14, 15, 16, 17, 18]

fn _enum(prefix: str, raw: bytes, enums: list[str]) -> void {
    let fs = _fields(raw)
    var line = prefix + _str(fs, 1)
    for v in _all(fs, 2) {
        let vf = _fields(v)
        line += "|" + _str(vf, 1) + "," + str(_int(vf, 2, 0))
    }
    enums.push(line)
}

fn _message(prefix: str, raw: bytes, proto3: bool, msgs: list[str], enums: list[str]) -> void {
    let fs = _fields(raw)
    let name = prefix + _str(fs, 1)
    var line = name
    for fr in _all(fs, 2) {
        let f = _fields(fr)
        let kind = _int(f, 5, 0)
        let label = _int(f, 4, 1)
        var tname = _str(f, 6)
        if tname.starts_with(".") { tname = tname.slice(1, tname.len()) }
        var packed = proto3 and label == 3 and _PACKABLE.contains(kind)
        for o in _all(f, 8) {
            let of = _fields(o)
            for x in of {
                if x.number == 2 { packed = x.int_value != 0 }
            }
        }
        let oneof = _int(f, 9, -1)
        let opt = _int(f, 17, 0)
        let real_oneof = if opt != 0 { -1 } else { oneof }
        line += "|" + _str(f, 1) + "," + str(_int(f, 3, 0)) + "," + str(kind) + "," + str(label) + "," + tname + "," + (if packed {
            "1"
        } else {
            "0"
        }) + "," + str(real_oneof) + "," + (if opt != 0 {
            "1"
        } else {
            "0"
        })
    }
    msgs.push(line)
    for n in _all(fs, 3) { _message(name + ".", n, proto3, msgs, enums) }
    for e in _all(fs, 4) { _enum(name + ".", e, enums) }
}

fn _quote(s: str) -> str { return "\"" + s.replace("\\", "\\\\").replace("\"", "\\\"") + "\"" }

let a = argv()
var k = 0
while k < a.len() and not a[k].ends_with(".gz_desc") { k += 1 }
if k + 1 >= a.len() { throw ValueError("usage: gen_gzmsgs.jai -- <gz-msgs10.gz_desc> <out.jai>") }
let set = _fields(read_bytes(a[k]))
let msgs: list[str] = []
let enums: list[str] = []
for file in _all(set, 1) {
    let ff = _fields(file)
    let pkg = _str(ff, 2)
    let proto3 = _str(ff, 12) == "proto3"
    let prefix = if pkg == "" { "" } else { pkg + "." }
    for m in _all(ff, 4) { _message(prefix, m, proto3, msgs, enums) }
    for e in _all(ff, 5) { _enum(prefix, e, enums) }
}
msgs.sort()
enums.sort()
var text = "#: gz-msgs 10 schema, generated from gz-msgs10.gz_desc by tools/gen_gzmsgs.jai: one string per type, fields as\n"
text += "#: name,number,type,label,type_name,packed,oneof,proto3_optional.\n"
text += "pub let MESSAGES: list[str] = [\n"
for m in msgs { text += "    " + _quote(m) + ",\n" }
text += "]\n\npub let ENUMS: list[str] = [\n"
for e in enums { text += "    " + _quote(e) + ",\n" }
text += "]\n"
write_file(a[k + 1], text)
print(f"{msgs.len()} messages, {enums.len()} enums")
