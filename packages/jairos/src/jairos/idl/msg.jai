#: Parser for ROS 2 `.msg`, `.srv` and `.action` files, following rosidl_adapter's rules:
#: `#` starts a comment, `---` splits services and actions, `TYPE NAME [default]` is a field and
#: `TYPE NAME=value` a constant.
from std.io import read_file, Path
from .model import IdlError, FieldType, Field, Constant, MessageDef, ServiceDef, ActionDef, InterfaceSet
from .model import PRIMITIVES, ARRAY_NONE, ARRAY_FIXED, ARRAY_BOUNDED, ARRAY_UNBOUNDED

let _INT_BITS = {
    "int8": 8,
    "uint8": 8,
    "int16": 16,
    "uint16": 16,
    "int32": 32,
    "uint32": 32,
    "int64": 64,
    "uint64": 64,
}

fn _all_in(text: str, allowed: str) -> bool {
    for c in text.chars() {
        if not allowed.contains(c) { return false }
    }
    return true
}

#: Whether `name` is a valid package or field name: lower case, digits and single underscores.
pub fn valid_name(name: str) -> bool {
    if name.is_empty() or name.contains("__") or name.ends_with("_") { return false }
    if not _all_in(name.slice(0, 1), "abcdefghijklmnopqrstuvwxyz") { return false }
    return _all_in(name, "abcdefghijklmnopqrstuvwxyz0123456789_")
}

#: Whether `name` is a valid message name: CamelCase.
pub fn valid_message_name(name: str) -> bool {
    if name.is_empty() { return false }
    if not _all_in(name.slice(0, 1), "ABCDEFGHIJKLMNOPQRSTUVWXYZ") { return false }
    return _all_in(name, "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789")
}

#: Whether `name` is a valid constant name: upper case with single underscores.
pub fn valid_constant_name(name: str) -> bool {
    if name.is_empty() or name.contains("__") or name.ends_with("_") { return false }
    if not _all_in(name.slice(0, 1), "ABCDEFGHIJKLMNOPQRSTUVWXYZ") { return false }
    return _all_in(name, "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_")
}

#: Parse a decimal, `0x`, `0o` or `0b` integer, or null.
pub fn parse_int_text(text: str) -> int? {
    var body = text.strip()
    var negative = false
    if body.starts_with("-") {
        negative = true
        body = body.slice(1)
    } elif body.starts_with("+") {
        body = body.slice(1)
    }
    var base = 10
    if body.len() > 2 and body.slice(0, 2).lower() == "0x" {
        base = 16
        body = body.slice(2)
    } elif body.len() > 2 and body.slice(0, 2).lower() == "0o" {
        base = 8
        body = body.slice(2)
    } elif body.len() > 2 and body.slice(0, 2).lower() == "0b" {
        base = 2
        body = body.slice(2)
    }
    if body.is_empty() { return null }
    var value = 0
    for c in body.chars() {
        let digit = "0123456789abcdef".find(c.lower())
        if digit < 0 or digit >= base { return null }
        if value > (9223372036854775807 - digit) // base { return null }
        value = value * base + digit
    }
    if negative { return -value }
    return value
}

fn _bad_value(type_text: str, value: str, why: str, file: str, line: int) -> IdlError {
    return IdlError(f"invalid value '{value}' for type {type_text}: {why}", file, line)
}

fn _strip_quotes(text: str, file: str, line: int) -> str {
    for quote in ["\"", "'"] {
        if text.len() >= 2 and text.starts_with(quote) and text.ends_with(quote) {
            let inner = text.slice(1, text.len() - 1)
            var i = 0
            while i < inner.len() {
                let c = inner.slice(i, i + 1)
                if c == "\\" {
                    i += 2
                    continue
                }
                if c == quote {
                    throw _bad_value(
                        "string",
                        inner,
                        "inner quotes not properly escaped",
                        file,
                        line
                    )
                }
                i += 1
            }
            return inner.replace("\\" + quote, quote)
        }
    }
    return text
}

#: Parse `text` as a value of primitive type `base` (with `string_bound` for bounded strings).
pub fn parse_primitive(base: str, string_bound: int, text: str, file: str, line: int) -> any {
    if base == "bool" {
        let lowered = text.lower()
        if lowered == "true" or lowered == "1" { return true }
        if lowered == "false" or lowered == "0" { return false }
        throw _bad_value(base, text, "must be either 'true' / '1' or 'false' / '0'", file, line)
    }
    if base == "byte" or base == "char" {
        let value = parse_int_text(text)
        if value == null or (value ?? 0) < 0 or (value ?? 0) > 255 {
            throw _bad_value(
                base,
                text,
                "must be a valid integer value >= 0 and <= 255",
                file,
                line
            )
        }
        return value
    }
    if base == "float32" or base == "float64" {
        let value = text.strip().to_float()
        if value == null {
            throw _bad_value(
                base,
                text,
                "must be a floating point number using '.' as the separator",
                file,
                line
            )
        }
        return value
    }
    if _INT_BITS.has(base) {
        let bits = _INT_BITS[base]
        let unsigned = base.starts_with("u")
        let value = parse_int_text(text)
        var low = 0
        var high = 9223372036854775807
        if not unsigned {
            low = if bits == 64 { -9223372036854775807 - 1 } else { -(1 << bits - 1) }
        }
        if bits < 64 {
            if unsigned { high = (1 << bits) - 1 } else { high = (1 << bits - 1) - 1 }
        }
        if value == null or (value ?? 0) < low or (value ?? 0) > high {
            throw _bad_value(
                base,
                text,
                f"must be a valid integer value >= {low} and <= {high}",
                file,
                line
            )
        }
        return value
    }
    let value = _strip_quotes(text, file, line)
    if string_bound > 0 and value.len() > string_bound {
        throw _bad_value(
            base,
            value,
            f"string must not exceed the maximum length of {string_bound} characters",
            file,
            line
        )
    }
    return value
}

#: Split the inside of a string array default into its elements, honoring quotes.
pub fn split_string_array(text: str, file: str, line: int) -> list[str] {
    var out: list[str] = []
    var rest = text
    while rest.len() > 0 {
        rest = rest.lstrip(" ")
        if rest.is_empty() { break }
        if rest.starts_with(",") {
            throw IdlError(f"unexpected ',' at beginning of [{rest}]", file, line)
        }
        var quoted = false
        for quote in ["\"", "'"] {
            if rest.starts_with(quote) {
                quoted = true
                var i = 1
                var close = -1
                while i < rest.len() {
                    let c = rest.slice(i, i + 1)
                    if c == "\\" {
                        i += 2
                        continue
                    }
                    if c == quote {
                        close = i
                        break
                    }
                    i += 1
                }
                if close < 0 { throw IdlError(f"string [{rest}] incorrectly quoted", file, line) }
                out.push(rest.slice(1, close).replace("\\" + quote, quote))
                rest = rest.slice(close + 1)
                break
            }
        }
        if not quoted {
            let comma = rest.find(",")
            if comma < 0 {
                out.push(rest)
                rest = ""
            } else {
                out.push(rest.slice(0, comma))
                rest = rest.slice(comma)
            }
        }
        rest = rest.lstrip(" ")
        if rest.starts_with(",") { rest = rest.slice(1) }
    }
    return out
}

fn _parse_value(ft: FieldType, text: str, file: str, line: int) -> any {
    if ft.is_nested() {
        throw IdlError(f"default values for {ft} fields are not supported", file, line)
    }
    if ft.array == ARRAY_NONE {
        return parse_primitive(ft.base, ft.string_bound, text, file, line)
    }
    if not text.starts_with("[") or not text.ends_with("]") {
        throw _bad_value(
            str(ft),
            text,
            "array value must start with '[' and end with ']'",
            file,
            line
        )
    }
    let inner = text.slice(1, text.len() - 1)
    var pieces: list[str] = []
    if ft.is_string() {
        pieces = split_string_array(inner, file, line)
    } elif not inner.is_empty() {
        pieces = inner.split(",")
    }
    if ft.array == ARRAY_FIXED and pieces.len() != ft.size {
        throw _bad_value(
            str(ft),
            text,
            f"array must have exactly {ft.size} elements, not {pieces.len()}",
            file,
            line
        )
    }
    if ft.array == ARRAY_BOUNDED and pieces.len() > ft.size {
        throw _bad_value(
            str(ft),
            text,
            f"array must have not more than {ft.size} elements, not {pieces.len()}",
            file,
            line
        )
    }
    var values: list[any] = []
    for piece in pieces {
        values.push(parse_primitive(ft.base, ft.string_bound, piece.strip(), file, line))
    }
    return values
}

fn _parse_type(text: str, package: str, file: str, line: int) -> FieldType {
    var element = text
    var array = ARRAY_NONE
    var size = 0
    if text.ends_with("]") {
        let open = text.rfind("[")
        if open < 0 {
            throw IdlError(f"the type {text} ends with ']' but does not contain a '['", file, line)
        }
        var size_text = text.slice(open + 1, text.len() - 1)
        element = text.slice(0, open)
        if size_text.is_empty() {
            array = ARRAY_UNBOUNDED
        } else {
            array = ARRAY_FIXED
            if size_text.starts_with("<=") {
                array = ARRAY_BOUNDED
                size_text = size_text.slice(2)
            }
            let parsed = parse_int_text(size_text)
            if parsed == null or (parsed ?? 0) <= 0 {
                throw IdlError(
                    f"the size of array type '{text}' must be a valid integer value > 0, optionally prefixed with '<=' if it is only an upper bound",
                    file,
                    line
                )
            }
            size = parsed ?? 0
        }
    }
    if element.starts_with("string<=") or element.starts_with("wstring<=") {
        let cut = element.find("<=")
        let bound = parse_int_text(element.slice(cut + 2))
        if bound == null or (bound ?? 0) <= 0 {
            throw IdlError(
                f"the upper bound of the string type '{element}' must be a valid integer value > 0",
                file,
                line
            )
        }
        return FieldType(
            base: element.slice(0, cut),
            string_bound: bound ?? 0,
            array: array,
            size: size
        )
    }
    if PRIMITIVES.contains(element) {
        return FieldType(base: element, array: array, size: size)
    }
    if element == "time" {
        return FieldType(package: "builtin_interfaces", name: "Time", array: array, size: size)
    }
    if element == "duration" {
        return FieldType(package: "builtin_interfaces", name: "Duration", array: array, size: size)
    }
    let parts = element.split("/")
    var pkg = package
    var name = element
    if parts.len() == 2 {
        pkg = parts[0]
        name = parts[1]
    } elif parts.len() == 3 and parts[1] == "msg" {
        pkg = parts[0]
        name = parts[2]
    } elif parts.len() != 1 {
        throw IdlError(f"'{element}' is not a valid type name", file, line)
    }
    if parts.len() == 1 and name == "Header" { pkg = "std_msgs" }
    if not valid_name(pkg) {
        throw IdlError(
            f"'{pkg}' is an invalid package name. It should have the pattern '^(?!.*__)(?!.*_$)[a-z][a-z0-9_]*$'",
            file,
            line
        )
    }
    if not valid_message_name(name) {
        throw IdlError(
            f"'{name}' is an invalid message name. It should have the pattern '^[A-Z][A-Za-z0-9]*$'",
            file,
            line
        )
    }
    return FieldType(package: pkg, name: name, array: array, size: size)
}

#: Parse the text of a `.msg` file for `package/msg/name`. `file` names it in errors and
#: `first_line` is the line number of its first line.
pub fn parse_msg(
    text: str,
    package: str,
    name: str,
    file: str = "<string>",
    kind: str = "msg",
    first_line: int = 1
) -> MessageDef {
    var fields: list[Field] = []
    var constants: list[Constant] = []
    var seen: dict[str, bool] = {}
    var number = first_line - 1
    for raw in text.replace("\t", " ").split("\n") {
        number += 1
        var line = raw.rstrip()
        if line.is_empty() { continue }
        let hash = line.find("#")
        if hash >= 0 { line = line.slice(0, hash).rstrip() }
        line = line.lstrip()
        if line.is_empty() { continue }
        let space = line.find(" ")
        if space < 0 {
            throw IdlError(f"'{line}' needs a type and a name", file, number)
        }
        let type_text = line.slice(0, space)
        let rest = line.slice(space).lstrip()
        let equals = rest.find("=")
        if equals < 0 {
            let split = rest.find(" ")
            var field_name = rest
            var default_text = ""
            if split >= 0 {
                field_name = rest.slice(0, split)
                default_text = rest.slice(split).lstrip()
            }
            if not valid_name(field_name) {
                throw IdlError(
                    f"'{field_name}' is an invalid field name. It should have the pattern '^(?!.*__)(?!.*_$)[a-z][a-z0-9_]*$'",
                    file,
                    number
                )
            }
            if seen.has(field_name) {
                throw IdlError(f"duplicate field name '{field_name}'", file, number)
            }
            seen[field_name] = true
            let ft = _parse_type(type_text, package, file, number)
            var default: any = null
            if not default_text.is_empty() {
                default = _parse_value(ft, default_text, file, number)
            }
            fields.push(Field(field_name, ft, default, number))
        } else {
            let constant_name = rest.slice(0, equals).rstrip()
            let value_text = rest.slice(equals + 1).lstrip()
            if not PRIMITIVES.contains(type_text) {
                throw IdlError(
                    f"the constant type '{type_text}' must be a primitive type",
                    file,
                    number
                )
            }
            if not valid_constant_name(constant_name) {
                throw IdlError(
                    f"'{constant_name}' is an invalid constant name. It should be upper case with single underscores",
                    file,
                    number
                )
            }
            if seen.has(constant_name) {
                throw IdlError(f"duplicate constant name '{constant_name}'", file, number)
            }
            seen[constant_name] = true
            let value = parse_primitive(type_text, 0, value_text, file, number)
            constants.push(Constant(type_text, constant_name, value, number))
        }
    }
    return MessageDef(package, kind, name, fields, constants, file)
}

fn _split_sections(text: str, count: int, what: str, file: str) -> list[any] {
    let lines = text.split("\n")
    var texts: list[str] = []
    var cuts: list[int] = []
    for i in 0..lines.len() {
        if lines[i].rstrip() == "---" { cuts.push(i) }
    }
    if cuts.len() != count - 1 {
        throw IdlError(
            f"expected {count - 1} '---' separator(s) in a {what}, found {cuts.len()}",
            file,
            1
        )
    }
    var start = 0
    var firsts: list[int] = []
    for cut in cuts {
        texts.push("\n".join(lines.slice(start, cut)))
        firsts.push(start + 1)
        start = cut + 1
    }
    texts.push("\n".join(lines.slice(start)))
    firsts.push(start + 1)
    return [texts, firsts]
}

#: Parse the text of a `.srv` file.
pub fn parse_srv(text: str, package: str, name: str, file: str = "<string>") -> ServiceDef {
    let parts = _split_sections(text, 2, "service", file)
    let texts: list[str] = parts[0]
    let firsts: list[int] = parts[1]
    let request = parse_msg(texts[0], package, f"{name}_Request", file, "srv", firsts[0])
    let response = parse_msg(texts[1], package, f"{name}_Response", file, "srv", firsts[1])
    return ServiceDef(package, name, request, response)
}

#: Parse the text of an `.action` file.
pub fn parse_action(text: str, package: str, name: str, file: str = "<string>") -> ActionDef {
    let parts = _split_sections(text, 3, "action", file)
    let texts: list[str] = parts[0]
    let firsts: list[int] = parts[1]
    let goal = parse_msg(texts[0], package, f"{name}_Goal", file, "action", firsts[0])
    let result = parse_msg(texts[1], package, f"{name}_Result", file, "action", firsts[1])
    let feedback = parse_msg(texts[2], package, f"{name}_Feedback", file, "action", firsts[2])
    return ActionDef(package, name, goal, result, feedback)
}

#: Add every `.msg`, `.srv` and `.action` under `directory` (a package folder holding `msg/`, `srv/`
#: and `action/`) to `into`, for package `package`.
pub fn load_package(directory: str, package: str, into: InterfaceSet) -> void {
    let root = Path(directory)
    for kind in ["msg", "srv", "action"] {
        let folder = root.join(kind)
        if not folder.is_dir() { continue }
        for entry in folder.glob(f"*.{kind}") {
            let text = read_file(entry.to_str())
            let name = entry.stem()
            if kind == "msg" {
                into.add_message(parse_msg(text, package, name, entry.to_str()))
            } elif kind == "srv" {
                into.add_service(parse_srv(text, package, name, entry.to_str()))
            } else {
                into.add_action(parse_action(text, package, name, entry.to_str()))
            }
        }
    }
}

#: Check that every nested type used anywhere in `set` is defined in it. Raises `IdlError` at
#: the offending field.
pub fn check_references(set: InterfaceSet) -> void {
    for name in set.messages.keys() {
        let message = set.messages[name]
        for field in message.fields {
            if field.ftype.is_nested() and not set.messages.has(field.ftype.nested_name()) {
                throw IdlError(
                    f"{message.full_name()} refers to unknown message type {field.ftype.nested_name()}",
                    message.file,
                    field.line
                )
            }
        }
    }
}

#: Parse every package folder under `root` (each holding `msg/`, `srv/` and `action/`) into one
#: checked `InterfaceSet`.
pub fn load_interfaces(root: str) -> InterfaceSet {
    let set = InterfaceSet()
    for entry in sorted(Path(root).list().map(|p| p.to_str())) {
        let folder = Path(entry)
        if folder.is_dir() { load_package(entry, folder.name(), set) }
    }
    check_references(set)
    return set
}
