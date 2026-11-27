from std.math import is_inf, is_nan
from std.str import StringBuilder, repeat
from std.json.reader import MAX_DEPTH, _hex4

let _SHORT_ESCAPES: dict[str, str] = {
    "\"": "\\\"",
    "\\": "\\\\",
    "\x08": "\\b",
    "\t": "\\t",
    "\n": "\\n",
    "\x0C": "\\f",
    "\r": "\\r",
}

#: Convert a value of your own type into something `stringify` can write.
#:
#: ```
#: class Money: JsonSerializable {
#:     let cents: int
#:     pub fn init(self, cents: int) { self.cents = cents }
#:     pub fn to_json(self) -> any { return self.cents }
#: }
#: stringify([Money(250)])    # "[250]"
#: ```
pub trait JsonSerializable {
    #: Return a value built only from the types `stringify` already knows.
    fn to_json(self) -> any
}

#: Render `value` as JSON.
#:
#: `indent` at 0 is compact; a positive value puts every element on its own
#: line, indented that many spaces per level. `sort_keys` orders members by
#: name — the only way two renderings of equal data come out byte-identical,
#: since insertion order is stable per dict but not across two dicts built
#: differently. `ascii_only` escapes non-ASCII as `\u`, using a surrogate pair
#: above U+FFFF.
#:
#: Raises `ValueError` for a NaN, an infinity, or a self-referential
#: structure. Raises `TypeError` for an unsupported type or a non-str member
#: name.
#:
#: ```
#: stringify({"b": 1, "a": 2}, sort_keys: true)   # "{\"a\":2,\"b\":1}"
#: stringify([1, 2], indent: 2)                   # "[\n  1,\n  2\n]"
#: stringify("é", ascii_only: true)               # "\"\\u00e9\""
#: ```
pub fn stringify(
    value: any,
    indent: int = 0,
    sort_keys: bool = false,
    ascii_only: bool = false
) -> str {
    if indent < 0 { throw ValueError(f"indent must be non-negative, got {indent}") }
    let out = StringBuilder()
    _write(out, value, indent, 0, sort_keys, ascii_only, [])
    return out.build()
}

fn _write(
    out: StringBuilder,
    value: any,
    indent: int,
    depth: int,
    sort_keys: bool,
    ascii_only: bool,
    active: list[int]
) -> void {
    if value is null {
        out.push("null")
        return
    }
    if isinstance(value, bool) {
        out.push(value ? "true" : "false")
        return
    }
    if isinstance(value, int) {
        out.push(str(value))
        return
    }
    if isinstance(value, float) {
        if is_nan(value) { throw ValueError("JSON has no representation for NaN") }
        if is_inf(value) { throw ValueError(f"JSON has no representation for {value}") }
        out.push(str(value))
        return
    }
    if isinstance(value, str) {
        out.push(_quote(value, ascii_only))
        return
    }
    for seen in active {
        if seen == id(value) {
            throw ValueError("cannot serialize a structure that contains itself")
        }
    }
    if depth >= MAX_DEPTH {
        throw ValueError(f"nested deeper than the {MAX_DEPTH} level limit")
    }
    active.push(id(value))
    defer { active.pop() }
    if isinstance(value, JsonSerializable) {
        _write(out, value.to_json(), indent, depth, sort_keys, ascii_only, active)
        return
    }
    let is_dict = isinstance(value, dict)
    if not (is_dict or isinstance(value, list) or isinstance(value, tuple)) {
        throw TypeError(f"cannot serialize a value of type {type_of(value)} to JSON")
    }
    let open_pad = indent > 0 ? "\n" + repeat(" ", (depth + 1) * indent) : ""
    let close_pad = indent > 0 ? "\n" + repeat(" ", depth * indent) : ""
    if is_dict {
        var keys = value.keys()
        for key in keys {
            if not isinstance(key, str) {
                throw TypeError(f"a JSON member name must be a str, got {type_of(key)}")
            }
        }
        if keys.len() == 0 {
            out.push("{}")
            return
        }
        if sort_keys { keys = sorted(keys) }
        out.push("{")
        var position = 0
        for key in keys {
            if position > 0 { out.push(",") }
            out.push(open_pad)
            out.push(_quote(key, ascii_only))
            out.push(indent > 0 ? ": " : ":")
            _write(out, value[key], indent, depth + 1, sort_keys, ascii_only, active)
            position += 1
        }
        out.push(close_pad)
        out.push("}")
        return
    }
    if len(value) == 0 {
        out.push("[]")
        return
    }
    out.push("[")
    var count = 0
    for item in value {
        if count > 0 { out.push(",") }
        out.push(open_pad)
        _write(out, item, indent, depth + 1, sort_keys, ascii_only, active)
        count += 1
    }
    out.push(close_pad)
    out.push("]")
}

#: JAITHON_JSON_PLAIN=0 sends every string through the escaping loop; read once.
let _PLAIN_SHORTCUT: bool = (__prim__.os_env("JAITHON_JSON_PLAIN") ?? "1") != "0"

fn _quote(text: str, ascii_only: bool) -> str {
    #: Most text needs no escape at all, and a scan that only reads compiles
    #: where the loop below, which builds, runs interpreted: doc's search
    #: index spent 84% of its interpreted work here, ~15x what the scan costs.
    if _PLAIN_SHORTCUT and _is_plain(text, ascii_only) { return "\"" + text + "\"" }
    let out = StringBuilder()
    out.push("\"")
    for ch in text {
        let short = _SHORT_ESCAPES.get(ch, "")
        if short.len() > 0 {
            out.push(short)
            continue
        }
        let code = ord(ch)
        if code < 0x20 {
            out.push("\\u" + _hex4(code))
        } elif code < 0x7F or not ascii_only {
            out.push(ch)
        } elif code > 0xFFFF {
            let offset = code - 0x10000
            out.push("\\u" + _hex4(0xD800 + (offset >> 10)))
            out.push("\\u" + _hex4(0xDC00 + (offset & 0x3FF)))
        } else {
            out.push("\\u" + _hex4(code))
        }
    }
    out.push("\"")
    return out.build()
}

#: Whether `text` can go between quotes as it stands: no quote, backslash or
#: control character, and with `ascii_only` nothing from DEL up.
fn _is_plain(text: str, ascii_only: bool) -> bool {
    for ch in text {
        let code = ord(ch)
        if code < 0x20 or code == 0x22 or code == 0x5C { return false }
        if code >= 0x7F and ascii_only { return false }
    }
    return true
}
