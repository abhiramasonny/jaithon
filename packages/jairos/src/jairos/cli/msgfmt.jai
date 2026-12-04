#: Messages on the command line: type names to classes, messages to the YAML and CSV that `ros2`
#: prints, and YAML values (`{a: 1, b: now}`) to messages.
from jairos.registry import lookup
from jairos.typedesc import parse_fields, DescField, FIELD_NESTED, ARRAY_OFFSET
from jairos.yaml import yaml_scalar, parse_yaml
from jairos.idl.gen import py_name
from std.io import Path

var _packages: list[str]? = null

let _TYPE_NAMES: dict[int, str] = {
    2: "int8",
    3: "uint8",
    4: "int16",
    5: "uint16",
    6: "int32",
    7: "uint32",
    8: "int64",
    9: "uint64",
    10: "float32",
    11: "float64",
    13: "char",
    15: "boolean",
    16: "octet",
    17: "string",
    18: "wstring",
    21: "string",
    22: "wstring",
}

#: Raised for a type name jaiROS cannot resolve or a value that does not fit a message.
pub class MessageError extends ValueError {
    pub fn init(self, message: str) { ValueError.init(self, message) }
}

#: Every interface package jaiROS generates: the modules under `jairos/msg` on the module path.
pub fn packages() -> list[str] {
    let have = _packages
    if have != null { return have }
    var found: list[str] = []
    for entry in __prim__.module_path() {
        let dir = Path(entry).join("jairos", "msg")
        if not dir.is_dir() { continue }
        for f in dir.list() {
            let name = f.name()
            if name.ends_with(".jai") and name != "mod.jai" {
                found.push(name.slice(0, name.len() - 4))
            }
        }
        break
    }
    let out = sorted(found)
    _packages = out
    return out
}

#: `pkg/msg/Name` for `pkg/Name` or `pkg/msg/Name` (`kinds` lists which of msg, srv and action to try).
pub fn full_name(name: str, kinds: list[str] = ["msg", "srv", "action"]) -> str {
    let parts = name.split("/")
    if parts.len() == 3 { return name }
    if parts.len() != 2 { throw MessageError(f"The passed message type '{name}' is invalid") }
    _load(parts[0])
    for k in kinds {
        let candidate = f"{parts[0]}/{k}/{parts[1]}"
        try {
            lookup(candidate)
            return candidate
        } catch _e: KeyError {
        }
    }
    return f"{parts[0]}/{kinds[0]}/{parts[1]}"
}

fn _load(package: str) -> void {
    if not packages().contains(package) {
        throw MessageError(f"The passed message type is invalid: unknown package '{package}'")
    }
    __prim__.import_module("jairos.msg." + package)
}

#: The registered class (or service or action descriptor) for `name`.
pub fn resolve(name: str, kinds: list[str] = ["msg", "srv", "action"]) -> any {
    let full = full_name(name, kinds)
    let parts = full.split("/")
    _load(parts[0])
    let derived = kinds.contains("msg") and
        (parts[1] == "srv" or parts[1] == "action") and
        parts[2].contains("_")
    if not kinds.contains(parts[1]) and not derived {
        throw MessageError(f"The passed type '{name}' is invalid")
    }
    try {
        return lookup(full)
    } catch _e: KeyError {
        throw MessageError(f"The passed type '{name}' is invalid")
    }
}

#: The fields of the message type `type_name` (`pkg/msg/Name`).
pub fn fields_of(type_name: str) -> list[DescField] {
    return parse_fields(type_name, lookup(type_name).FIELDS).fields
}

fn _shape(f: DescField) -> int { return f.type_id // ARRAY_OFFSET }

fn _base(f: DescField) -> int { return f.type_id - _shape(f) * ARRAY_OFFSET }

#: How `ros2 topic echo` abbreviates: strings and arrays longer than `truncate` (0 for never), or
#: whole arrays (`no_arr`) and strings (`no_str`).
pub class Abbrev {
    pub let truncate: int
    pub let no_arr: bool
    pub let no_str: bool

    pub fn init(self, truncate: int = 128, no_arr: bool = false, no_str: bool = false) {
        self.truncate = truncate
        self.no_arr = no_arr
        self.no_str = no_str
    }
}

#: The message as nested dicts (in field order), lists and scalars, as rosidl's
#: `message_to_ordereddict` builds them.
pub fn to_tree(msg: any, type_name: str, abbrev: Abbrev) -> dict[str, any] {
    var out: dict[str, any] = {}
    for f in fields_of(type_name) {
        out[f.name] = _field_tree(__prim__.obj_get_field(msg, py_name(f.name)), f, abbrev)
    }
    return out
}

fn _scalar_tree(v: any, f: DescField, abbrev: Abbrev) -> any {
    if _base(f) == FIELD_NESTED { return to_tree(v, f.nested, abbrev) }
    if v is str {
        if abbrev.no_str { return f"<string length: <{v.len()}>>" }
        if abbrev.truncate > 0 and v.len() > abbrev.truncate {
            return v.slice(0, abbrev.truncate) + "..."
        }
    }
    return v
}

fn _element_name(f: DescField) -> str {
    if _base(f) == FIELD_NESTED { return f.nested }
    return _TYPE_NAMES.get(_base(f)) ?? "octet"
}

fn _field_tree(v: any, f: DescField, abbrev: Abbrev) -> any {
    if _shape(f) == 0 { return _scalar_tree(v, f, abbrev) }
    let items: list[any] = if v is bytes { list(v) } else { v }
    if abbrev.no_arr {
        if _shape(f) == 1 { return f"<array type: {_element_name(f)}[{items.len()}]>" }
        return f"<sequence type: {_element_name(f)}, length: {items.len()}>"
    }
    var out: list[any] = []
    var n = items.len()
    if abbrev.truncate > 0 and n > abbrev.truncate { n = abbrev.truncate }
    for i in 0..n { out.push(_scalar_tree(items[i], f, abbrev)) }
    if n < items.len() { out.push("...") }
    return out
}

fn _float_text(x: float) -> str {
    if x != x { return ".nan" }
    if x == float("inf") { return ".inf" }
    if x == -float("inf") { return "-.inf" }
    let t = str(x).lower()
    if not t.contains(".") and t.contains("e") { return t.replace("e", ".0e") }
    if not t.contains(".") and not t.contains("e") { return t + ".0" }
    return t
}

fn _needs_quotes(s: str) -> bool {
    if s.is_empty() { return true }
    let plain = yaml_scalar(s)
    if not plain is str or plain != s { return true }
    let lower = s.lower()
    if ["yes", "no", "on", "off", "y", "n", "true", "false", "null", "~"].contains(lower) {
        return true
    }
    if "-?:,[]{}#&*!|>'\"%@`".contains(s.slice(0, 1)) and
        not (s.len() > 1 and (s.starts_with("-") or s.starts_with("?") or s.starts_with(":")) and s.slice(1, 2) != " ") {
        return true
    }
    if s.starts_with("---") or
        s.starts_with("...") or
        s.starts_with(" ") or
        s.ends_with(" ") or
        s.contains(": ") or
        s.contains(" #") or
        s.ends_with(":") {
        return true
    }
    if s.contains("\n") or s.contains("\t") { return true }
    return false
}

#: A scalar as PyYAML writes it.
pub fn scalar_text(v: any) -> str {
    if v == null { return "null" }
    if v is bool { return if v { "true" } else { "false" } }
    if v is int { return str(v) }
    if v is float { return _float_text(v) }
    let s: str = str(v)
    if not _needs_quotes(s) { return s }
    if s.contains("\n") or s.contains("\t") {
        return "\"" +
            s.replace("\\", "\\\\").replace("\"", "\\\"").replace("\n", "\\n").replace("\t", "\\t") +
            "\""
    }
    return "'" + s.replace("'", "''") + "'"
}

fn _block(value: any, indent: int) -> list[str] {
    let pad = " " * indent
    var lines: list[str] = []
    if value is dict {
        for (k, v) in value.items() {
            if v is dict and v.len() > 0 {
                lines.push(f"{pad}{k}:")
                lines = lines + _block(v, indent + 2)
            } elif v is list and v.len() > 0 {
                lines.push(f"{pad}{k}:")
                lines = lines + _block(v, indent)
            } else {
                lines.push(f"{pad}{k}: {_flow(v)}")
            }
        }
        return lines
    }
    if value is list {
        for item in value {
            if item is dict and item.len() > 0 {
                let inner = _block(item, indent + 2)
                lines.push(pad + "- " + inner[0].slice(indent + 2, inner[0].len()))
                lines = lines + inner.slice(1, inner.len())
            } elif item is list and item.len() > 0 {
                let inner = _block(item, indent + 2)
                lines.push(pad + "- " + inner[0].slice(indent + 2, inner[0].len()))
                lines = lines + inner.slice(1, inner.len())
            } else {
                lines.push(f"{pad}- {_flow(item)}")
            }
        }
        return lines
    }
    return [pad + _flow(value)]
}

fn _flow(value: any) -> str {
    if value is dict {
        var parts: list[str] = []
        for (k, v) in value.items() { parts.push(f"{k}: {_flow(v)}") }
        return "{" + ", ".join(parts) + "}"
    }
    if value is list { return "[" + ", ".join(value.map(|x| _flow(x))) + "]" }
    return scalar_text(value)
}

#: The tree (or scalar) as PyYAML's `dump` writes it, ending in a newline.
pub fn tree_yaml(tree: any, flow: bool = false) -> str {
    if flow or not (tree is dict or tree is list) or tree.len() == 0 { return _flow(tree) + "\n" }
    return "\n".join(_block(tree, 0)) + "\n"
}

#: `message_to_yaml`: the message as block YAML (flow with `flow`).
pub fn message_yaml(msg: any, type_name: str, abbrev: Abbrev, flow: bool = false) -> str {
    return tree_yaml(to_tree(msg, type_name, abbrev), flow)
}

fn _csv_values(value: any, out: list[str]) -> void {
    if value is dict {
        for v in value.values() { _csv_values(v, out) }
    } elif value is list {
        for v in value { _csv_values(v, out) }
    } elif value is bool {
        out.push(if value { "True" } else { "False" })
    } elif value is float {
        out.push(str(value))
    } else {
        out.push(str(value))
    }
}

#: `message_to_csv`: every leaf value in field order, comma separated.
pub fn message_csv(msg: any, type_name: str, abbrev: Abbrev) -> str {
    var out: list[str] = []
    _csv_values(if type_name.is_empty() { msg } else { to_tree(msg, type_name, abbrev) }, out)
    return ",".join(out)
}

#: The value at `path` (`a.b.c`) inside `msg` of type `type_name`, with the value's message type
#: ("" for a primitive or an array) and its field (null for an empty path).
pub fn field_at(msg: any, type_name: str, path: str) -> (any, str, DescField?) {
    var v = msg
    var t = type_name
    var last: DescField? = null
    for part in path.split(".") {
        if part.is_empty() { continue }
        if t.is_empty() { throw MessageError(f"Invalid field '{path}': '{part}' is not a member") }
        var found: DescField? = null
        for f in fields_of(t) { if f.name == part { found = f } }
        if found == null {
            throw MessageError(f"Invalid field '{path}': '{part}' is not a member of {t}")
        }
        let ff: DescField = found ?? DescField("", 0)
        v = __prim__.obj_get_field(v, py_name(part))
        t = if _shape(ff) == 0 and _base(ff) == FIELD_NESTED { ff.nested } else { "" }
        last = ff
    }
    return (v, t, last)
}

#: A field value that is not a message, as `to_tree` would show it.
pub fn value_tree(v: any, f: DescField, abbrev: Abbrev) -> any { return _field_tree(v, f, abbrev) }

#: Parse a command-line YAML value; an empty text is `{}`.
pub fn parse_values(text: str) -> dict[str, any] {
    if text.strip().is_empty() { return {} }
    let v = parse_yaml(text, "<values>")
    if v == null { return {} }
    if not v is dict {
        throw MessageError("The passed value needs to be a dictionary in YAML format")
    }
    return v
}

fn _now_ns() -> int { return __prim__.time_wall() }

fn _time_now(cls: any) -> any {
    let ns = _now_ns()
    return cls(ns // 1_000_000_000, ns % 1_000_000_000)
}

#: Build a `cls` message from `values` (a dict from `parse_values`). `now` fills a
#: builtin_interfaces/Time field with the current time and `auto` fills a std_msgs/Header with it.
pub fn build(cls: any, values: dict[str, any]) -> any {
    let msg = cls()
    fill(msg, cls.TYPE_NAME, values)
    return msg
}

#: Set the fields of `msg` (of type `type_name`) named in `values`.
pub fn fill(msg: any, type_name: str, values: dict[str, any]) -> void {
    var by_name: dict[str, DescField] = {}
    for f in fields_of(type_name) { by_name[f.name] = f }
    for (k, v) in values.items() {
        let f = by_name.get(str(k))
        if f == null {
            throw MessageError(
                f"Failed to populate field: '{type_name.split("/")[2]}' object has no attribute '{k}'"
            )
        }
        __prim__.obj_set_field(msg, py_name(f.name), _value_for(msg, f, v))
    }
}

fn _nested_value(f: DescField, v: any) -> any {
    let cls = lookup(f.nested)
    if v is str and v == "now" and f.nested == "builtin_interfaces/msg/Time" {
        return _time_now(cls)
    }
    if v is str and v == "auto" and f.nested == "std_msgs/msg/Header" {
        let h = cls()
        h.stamp = _time_now(lookup("builtin_interfaces/msg/Time"))
        return h
    }
    if v == null { return cls() }
    if not v is dict {
        throw MessageError(
            f"Failed to populate field '{f.name}': expected a mapping for {f.nested}, got {repr(v)}"
        )
    }
    return build(cls, v)
}

fn _primitive_value(f: DescField, v: any) -> any {
    let base = _base(f)
    if base == 10 or base == 11 {
        if v is int { return float(v) }
        if v is str {
            let parsed = v.to_float()
            if parsed != null { return parsed }
        }
        if not v is float {
            throw MessageError(f"Failed to populate field '{f.name}': {repr(v)} is not a number")
        }
        return v
    }
    if base == 15 {
        if not v is bool {
            throw MessageError(f"Failed to populate field '{f.name}': {repr(v)} is not a boolean")
        }
        return v
    }
    if base == 17 or base == 18 or base == 21 or base == 22 {
        if v == null { return "" }
        if v is bool { return if v { "true" } else { "false" } }
        return str(v)
    }
    if v is bool { return if v { 1 } else { 0 } }
    if not v is int {
        throw MessageError(f"Failed to populate field '{f.name}': {repr(v)} is not an integer")
    }
    return v
}

fn _value_for(msg: any, f: DescField, v: any) -> any {
    let shape = _shape(f)
    if shape == 0 {
        if _base(f) == FIELD_NESTED { return _nested_value(f, v) }
        return _primitive_value(f, v)
    }
    let items: list[any] = if v == null { [] } elif v is list { v } else { [v] }
    if shape == 1 and items.len() != f.capacity {
        throw MessageError(
            f"Failed to populate field '{f.name}': expected {f.capacity} values, got {items.len()}"
        )
    }
    let base = _base(f)
    if base == FIELD_NESTED { return items.map(|x| _nested_value(f, x)) }
    let current = __prim__.obj_get_field(msg, py_name(f.name))
    if current is bytes { return __prim__.bytes_new(items.map(|x| _primitive_value(f, x))) }
    return items.map(|x| _primitive_value(f, x))
}

let _ARRAY_CODES: dict[int, str] = {
    2: "b",
    3: "B",
    4: "h",
    5: "H",
    6: "i",
    7: "I",
    8: "q",
    9: "Q",
    10: "f",
    11: "d",
}

fn _py_scalar(v: any, f: DescField) -> str {
    if _base(f) == FIELD_NESTED { return py_repr(v, f.nested) }
    if v is bool { return if v { "True" } else { "False" } }
    if v is str { return "'" + v.replace("\\", "\\\\").replace("'", "\\'") + "'" }
    return str(v)
}

#: The message as rclpy's repr prints it: `std_msgs.msg.String(data='hi')`.
pub fn py_repr(msg: any, type_name: str) -> str {
    var parts: list[str] = []
    for f in fields_of(type_name) {
        if f.name == "structure_needs_at_least_one_member" { continue }
        let v = __prim__.obj_get_field(msg, py_name(f.name))
        var text = ""
        if _shape(f) == 0 {
            text = _py_scalar(v, f)
        } else {
            let items: list[any] = if v is bytes { list(v) } else { v }
            let inner = ", ".join(items.map(|x| _py_scalar(x, f)))
            let code = _ARRAY_CODES.get(_base(f))
            text = if code != null and _shape(f) != 1 {
                f"array('{code}', [{inner}])"
            } else {
                f"[{inner}]"
            }
        }
        parts.push(f"{py_name(f.name)}={text}")
    }
    return type_name.replace("/", ".") + "(" + ", ".join(parts) + ")"
}
