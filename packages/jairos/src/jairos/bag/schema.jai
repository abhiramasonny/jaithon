#: Schema text for recorded topics: concatenated `.msg` definitions as rosbag2 writes them (`ros2msg`) and generated `.idl`
#: (`ros2idl`), from the vendored interface files when found and otherwise from the registered type's fields.
from std.io import Path
from std.os import env
from std.algo.sort import sort_by_key
from jairos.registry import lookup
from jairos.typedesc import parse_fields, FIELD_NESTED, ARRAY_OFFSET
import jairos.msg as _msg

let _SEPARATOR = "=".repeat(80)
let _PRIMITIVE_NAMES: dict[int, str] = {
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
    15: "bool",
    16: "byte",
    17: "string",
    18: "wstring",
    21: "string",
    22: "wstring",
}
let _IDL_NAMES: dict[int, str] = {
    2: "int8",
    3: "uint8",
    4: "int16",
    5: "uint16",
    6: "int32",
    7: "uint32",
    8: "int64",
    9: "uint64",
    10: "float",
    11: "double",
    13: "char",
    15: "boolean",
    16: "octet",
    17: "string",
    18: "wstring",
    21: "string",
    22: "wstring",
}

var _directory: str? = null
var _searched = false

#: Point schema generation at a directory laid out as `<package>/msg/<Name>.msg`.
pub fn set_interfaces_dir(path: str?) -> void {
    _directory = path
    _searched = true
}

#: The directory of vendored `.msg` files: `JAIROS_INTERFACES`, else the `interfaces` folder beside a `jairos` source root on
#: the module path, else null.
pub fn interfaces_dir() -> str? {
    if _searched { return _directory }
    _searched = true
    let given = env("JAIROS_INTERFACES")
    if given is not null and Path(given).is_dir() {
        _directory = given
        return _directory
    }
    for entry in __prim__.module_path() {
        let source = Path(entry)
        if source.name() == "src" and source.parent().name() == "jairos" {
            let candidate = source.parent().join("interfaces")
            if candidate.is_dir() {
                _directory = candidate.to_str()
                return _directory
            }
        }
    }
    return null
}

fn _parts(type_name: str) -> list[str] {
    let parts = type_name.split("/")
    if parts.len() != 3 { throw ValueError(f"{type_name} is not a package/kind/Name type name") }
    return parts
}

fn _short(type_name: str) -> str {
    let parts = _parts(type_name)
    return f"{parts[0]}/{parts[2]}"
}

fn _field_type_text(f: any) -> str {
    let shape = f.type_id // ARRAY_OFFSET
    let base = f.type_id - shape * ARRAY_OFFSET
    var name = if base == FIELD_NESTED {
        _short(f.nested)
    } else {
        _PRIMITIVE_NAMES.get(base) ?? "byte"
    }
    if f.string_capacity > 0 and (base == 17 or base == 18 or base == 21 or base == 22) {
        name = f"{name}<={f.string_capacity}"
    }
    if shape == 1 { return f"{name}[{f.capacity}]" }
    if shape == 2 { return f"{name}[<={f.capacity}]" }
    if shape == 3 { return f"{name}[]" }
    return name
}

fn _generated_msg(type_name: str) -> str {
    let entry = lookup(type_name)
    var lines: list[str] = []
    for f in parse_fields(type_name, entry.FIELDS).fields {
        lines.push(f"{_field_type_text(f)} {f.name}")
    }
    return "\n".join(lines) + "\n"
}

fn _msg_text(type_name: str) -> str {
    let dir = interfaces_dir()
    if dir is not null {
        let parts = _parts(type_name)
        let file = Path(dir).join(parts[0], parts[1], parts[2] + ".msg")
        if file.is_file() { return file.read_text() }
    }
    return _generated_msg(type_name)
}

fn _nested_of(type_name: str) -> list[str] {
    var names: list[str] = []
    for f in parse_fields(type_name, lookup(type_name).FIELDS).fields {
        if not f.nested.is_empty() and not names.contains(f.nested) { names.push(f.nested) }
    }
    return sort_by_key(names, |n| _short(n))
}

fn _dependencies(type_name: str) -> list[str] {
    var order: list[str] = []
    var seen: dict[str, bool] = {type_name: true}
    fn visit(name: str) -> void {
        for child in _nested_of(name) {
            if seen.has(child) { continue }
            seen[child] = true
            order.push(child)
            visit(child)
        }
    }
    visit(type_name)
    return order
}

#: The `ros2msg` schema text of `type_name` (`package/msg/Name`): its `.msg` text, then each referenced type behind an
#: 80 character `=` line and `MSG: package/Name`, as rosbag2 writes it.
pub fn ros2msg(type_name: str) -> str {
    var text = _msg_text(type_name)
    for dep in _dependencies(type_name) {
        text += "\n" + _SEPARATOR + "\nMSG: " + _short(dep) + "\n" + _msg_text(dep)
    }
    return text
}

fn _idl_type(f: any) -> str {
    let shape = f.type_id // ARRAY_OFFSET
    let base = f.type_id - shape * ARRAY_OFFSET
    var name = if base == FIELD_NESTED {
        f.nested.replace("/", "::")
    } else {
        _IDL_NAMES.get(base) ?? "octet"
    }
    if f.string_capacity > 0 and (base == 17 or base == 18 or base == 21 or base == 22) {
        name = f"{name}<{f.string_capacity}>"
    }
    if shape == 2 { return f"sequence<{name}, {f.capacity}>" }
    if shape == 3 { return f"sequence<{name}>" }
    return name
}

fn _idl_text(type_name: str) -> str {
    let parts = _parts(type_name)
    let entry = lookup(type_name)
    var body: list[str] = []
    var includes: list[str] = []
    for f in parse_fields(type_name, entry.FIELDS).fields {
        let shape = f.type_id // ARRAY_OFFSET
        let suffix = if shape == 1 { f"[{f.capacity}]" } else { "" }
        body.push(f"      {_idl_type(f)} {f.name}{suffix};")
        if not f.nested.is_empty() and not includes.contains(f.nested) { includes.push(f.nested) }
    }
    var out = ""
    for inc in includes { out += f"#include \"{inc}.idl\"\n" }
    if includes.len() > 0 { out += "\n" }
    out += f"module {parts[0]} {{\n  module {parts[1]} {{\n    struct {parts[2]} {{\n"
    out += "\n".join(body)
    if body.len() > 0 { out += "\n" }
    out += "    };\n  };\n};\n"
    return out
}

#: The `ros2idl` schema text of `type_name`: every `.idl` file behind an 80 character `=` line and `IDL: package/kind/Name`.
pub fn ros2idl(type_name: str) -> str {
    var text = _SEPARATOR + "\nIDL: " + type_name + "\n" + _idl_text(type_name)
    for dep in _dependencies(type_name) {
        text += _SEPARATOR + "\nIDL: " + dep + "\n" + _idl_text(dep)
    }
    return text
}

#: The schema text of `type_name` in `encoding` (`"ros2msg"` or `"ros2idl"`).
pub fn schema_text(type_name: str, encoding: str = "ros2msg") -> str {
    if encoding == "ros2msg" { return ros2msg(type_name) }
    if encoding == "ros2idl" { return ros2idl(type_name) }
    throw ValueError(f"unknown schema encoding {repr(encoding)}; use \"ros2msg\" or \"ros2idl\"")
}
