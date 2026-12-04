#: The jairos code generator: reads interface definitions and writes one Jaithon module per ROS 2
#: package, a class per message with typed fields, constants, a keyword constructor, `==`, a readable
#: repr, and CDR and native encode and decode methods.
#:
#: ```
#: ./jaithon run packages/jairos/src/jairos/idl/gen.jai -- [--out DIR] [INTERFACE_ROOT ...]
#: ```
#:
#: Each `INTERFACE_ROOT` holds package folders (`std_msgs/msg/*.msg`, ...). The defaults are
#: `packages/jairos/interfaces` and `packages/jairos/src/jairos/msg`.
#:
#: Encoding is generated as format strings for `__prim__.bytes_pack` and `bytes_unpack`: fixed-size
#: nested messages are flattened into the run of the message that holds them, so a plain message
#: such as `Twist` packs and unpacks with one native call.
from std.os import argv
from std.io import write_file, Path
from jairos.typedesc import DescType
from .model import IdlError, FieldType, Field, Constant, MessageDef, ServiceDef, ActionDef, InterfaceSet
from .model import ARRAY_NONE, ARRAY_FIXED, ARRAY_BOUNDED, ARRAY_UNBOUNDED
from .msg import load_interfaces
from .desc import describe_message, describe_service, describe_action, individual_descriptions, full_description

let _KEYWORDS = [
    "and",
    "as",
    "assert",
    "break",
    "case",
    "catch",
    "class",
    "const",
    "continue",
    "defer",
    "elif",
    "else",
    "enum",
    "export",
    "extends",
    "false",
    "finally",
    "for",
    "fn",
    "from",
    "if",
    "impl",
    "import",
    "in",
    "is",
    "let",
    "loop",
    "match",
    "module",
    "mut",
    "not",
    "null",
    "or",
    "prot",
    "pub",
    "return",
    "self",
    "static",
    "super",
    "throw",
    "trait",
    "true",
    "try",
    "type",
    "var",
    "while",
    "yield",
]

let _RESERVED_CONSTANTS = ["TYPE_NAME", "TYPE_HASH", "FIELDS", "PLAIN", "NATIVE_SIZE"]

let _CHARS = {
    "bool": "?",
    "byte": "B",
    "char": "B",
    "int8": "b",
    "uint8": "B",
    "int16": "h",
    "uint16": "H",
    "int32": "i",
    "uint32": "I",
    "int64": "q",
    "uint64": "Q",
    "float32": "f",
    "float64": "d",
    "string": "S",
    "wstring": "W",
}

let _SIZES = {
    "bool": 1,
    "byte": 1,
    "char": 1,
    "int8": 1,
    "uint8": 1,
    "int16": 2,
    "uint16": 2,
    "int32": 4,
    "uint32": 4,
    "int64": 8,
    "uint64": 8,
    "float32": 4,
    "float64": 8,
}

let _I1 = "    "
let _I2 = "        "
let _I3 = "            "

class Ctx {
    pub let set: InterfaceSet
    pub let hashes: dict[str, str]
    pub let descs: dict[str, DescType]
    pub var plain_cache: dict[str, bool]
    pub var flat_cache: dict[str, bool]
    pub var size_cache: dict[str, int]

    fn init(self, set: InterfaceSet) {
        self.set = set
        self.descs = individual_descriptions(set)
        self.hashes = {}
        for name in sorted(self.descs.keys()) {
            self.hashes[name] = full_description(self.descs, name).hash()
        }
        self.plain_cache = {}
        self.flat_cache = {}
        self.size_cache = {}
    }
}

fn _quote(text: str) -> str {
    var out = "\""
    for c in text.chars() {
        if c == "\\" {
            out += "\\\\"
        } elif c == "\"" {
            out += "\\\""
        } elif c == "\n" {
            out += "\\n"
        } elif c == "\t" {
            out += "\\t"
        } elif c == "\r" {
            out += "\\r"
        } elif c == "{" {
            out += "{"
        } else {
            out += c
        }
    }
    return out + "\""
}

fn _float_text(value: float) -> str {
    if value != value or value == value * 2.0 and value != 0.0 {
        throw IdlError("non-finite float defaults and constants are not supported", "", 0)
    }
    let text = str(value)
    if text.contains(".") or text.contains("e") { return text }
    return text + ".0"
}

fn _literal(base: str, value: any) -> str {
    if base == "bool" { return if value { "true" } else { "false" } }
    if base == "string" or base == "wstring" { return _quote(value) }
    if base == "float32" or base == "float64" { return _float_text(value) }
    return str(value)
}

fn _zero(base: str) -> str {
    if base == "bool" { return "false" }
    if base == "string" or base == "wstring" { return "\"\"" }
    if base == "float32" or base == "float64" { return "0.0" }
    return "0"
}

fn _scalar_py(base: str) -> str {
    if base == "bool" { return "bool" }
    if base == "string" or base == "wstring" { return "str" }
    if base == "float32" or base == "float64" { return "float" }
    return "int"
}

#: The Jaithon spelling of the ROS field name `name`: keywords get a trailing underscore.
pub fn py_name(name: str) -> str {
    if _KEYWORDS.contains(name) { return name + "_" }
    return name
}

fn _is_bytes(ft: FieldType) -> bool {
    return ft.array != ARRAY_NONE and (ft.base == "byte" or ft.base == "char" or ft.base == "uint8")
}

fn _lookup(ctx: Ctx, ft: FieldType) -> MessageDef { return ctx.set.lookup(ft.nested_name()) }

fn _plain(ctx: Ctx, message: MessageDef) -> bool {
    let key = message.full_name()
    if ctx.plain_cache.has(key) { return ctx.plain_cache[key] }
    var ok = true
    for f in message.fields {
        let ft = f.ftype
        if ft.array == ARRAY_BOUNDED or ft.array == ARRAY_UNBOUNDED or ft.is_string() {
            ok = false
        } elif ft.is_nested() and not _plain(ctx, _lookup(ctx, ft)) {
            ok = false
        }
    }
    ctx.plain_cache[key] = ok
    return ok
}

fn _flat(ctx: Ctx, message: MessageDef) -> bool {
    let key = message.full_name()
    if ctx.flat_cache.has(key) { return ctx.flat_cache[key] }
    var ok = true
    for f in message.fields {
        if f.ftype.is_nested() and
            (f.ftype.array != ARRAY_NONE or not _flat(ctx, _lookup(ctx, f.ftype))) {
            ok = false
        }
    }
    ctx.flat_cache[key] = ok
    return ok
}

fn _native_size(ctx: Ctx, message: MessageDef) -> int {
    var total = 0
    for f in message.fields {
        let ft = f.ftype
        var each = 0
        if ft.is_nested() {
            each = _native_size(ctx, _lookup(ctx, ft))
        } else {
            each = _SIZES[ft.base]
        }
        if ft.array == ARRAY_FIXED { each = each * ft.size }
        total += each
    }
    if message.fields.is_empty() { return 1 }
    return total
}

class Run {
    pub var fmt: str
    pub var vals: list[str]
    pub var n: int

    fn init(self) {
        self.fmt = ""
        self.vals = []
        self.n = 0
    }
}

fn _flush_put(run: Run, lines: list[str]) -> void {
    if run.fmt.is_empty() { return }
    run.n += 1
    lines.push(_I2 + f"let v{run.n}: list[any] = [" + ", ".join(run.vals) + "]")
    lines.push(_I2 + "_wpack(" + _quote(run.fmt) + f", v{run.n})")
    run.fmt = ""
    run.vals = []
}

fn _token(ft: FieldType) -> str {
    let c = _CHARS[ft.base]
    if ft.array == ARRAY_FIXED { return f"{ft.size}{c}" }
    if ft.array == ARRAY_NONE { return c }
    return "*" + c
}

fn _put_message(
    ctx: Ctx,
    message: MessageDef,
    prefix: str,
    names: dict[str, str],
    run: Run,
    lines: list[str]
) -> void {
    if message.fields.is_empty() {
        run.fmt += "B"
        run.vals.push("0")
        return
    }
    for f in message.fields {
        let ft = f.ftype
        let expr = prefix + "." + py_name(f.name)
        let where = f"{message.full_name()}.{f.name}"
        if ft.is_nested() {
            let child = _lookup(ctx, ft)
            if ft.array == ARRAY_NONE and _flat(ctx, child) {
                _put_message(ctx, child, expr, names, run, lines)
            } elif ft.array == ARRAY_NONE {
                _flush_put(run, lines)
                lines.push(_I2 + expr + ".wire_put()")
            } else {
                _flush_put(run, lines)
                if ft.array == ARRAY_FIXED {
                    lines.push(_I2 + f"if {expr}.len() != {ft.size} " + "{")
                    lines.push(
                        _I3 +
                            "throw ValueError(" +
                            _quote(where + f" needs exactly {ft.size} elements") +
                            ")"
                    )
                    lines.push(_I2 + "}")
                } else {
                    if ft.array == ARRAY_BOUNDED {
                        lines.push(_I2 + f"if {expr}.len() > {ft.size} " + "{")
                        lines.push(
                            _I3 +
                                "throw ValueError(" +
                                _quote(where + f" exceeds its bound of {ft.size} elements") +
                                ")"
                        )
                        lines.push(_I2 + "}")
                    }
                    lines.push(_I2 + "_wpack(\"I\", [" + expr + ".len()])")
                }
                lines.push(_I2 + f"for item in {expr} " + "{")
                lines.push(_I3 + "item.wire_put()")
                lines.push(_I2 + "}")
            }
            continue
        }
        if ft.array == ARRAY_BOUNDED {
            lines.push(_I2 + f"if {expr}.len() > {ft.size} " + "{")
            lines.push(
                _I3 +
                    "throw ValueError(" +
                    _quote(where + f" exceeds its bound of {ft.size} elements") +
                    ")"
            )
            lines.push(_I2 + "}")
        }
        if ft.string_bound > 0 {
            if ft.array == ARRAY_NONE {
                lines.push(_I2 + f"if {expr}.len() > {ft.string_bound} " + "{")
            } else {
                lines.push(_I2 + f"for item in {expr} " + "{")
                lines.push(_I3 + f"if item.len() > {ft.string_bound} " + "{")
            }
            let indent = if ft.array == ARRAY_NONE { _I3 } else { "                " }
            lines.push(
                indent +
                    "throw ValueError(" +
                    _quote(where + f" exceeds its bound of {ft.string_bound} characters") +
                    ")"
            )
            lines.push(_I2 + "}")
            if ft.array != ARRAY_NONE { lines.push(_I2 + "}") }
        }
        run.fmt += _token(ft)
        run.vals.push(expr)
    }
}

class Dec {
    pub var fmt: str
    pub var count: int
    pub var run: int
    pub var uid: int
    pub var lines: list[str]
    pub var loops: bool

    fn init(self) {
        self.fmt = ""
        self.count = 0
        self.run = 0
        self.uid = 0
        self.lines = []
        self.loops = false
    }
}

fn _flush_get(dec: Dec) -> void {
    if dec.fmt.is_empty() { return }
    if dec.fmt == "x" {
        dec.lines.push(_I2 + "pos += 1")
        dec.fmt = ""
        return
    }
    dec.lines.push(_I2 + f"let r{dec.run} = _unpack(" + _quote(dec.fmt) + ", b, pos, m)")
    dec.lines.push(_I2 + f"pos = r{dec.run}[{dec.count}]")
    dec.run += 1
    dec.fmt = ""
    dec.count = 0
}

fn _get_message(ctx: Ctx, message: MessageDef, names: dict[str, str], dec: Dec) -> str {
    if message.fields.is_empty() {
        dec.fmt += "x"
        return names[message.full_name()] + "()"
    }
    var args: list[str] = []
    for f in message.fields {
        let ft = f.ftype
        if ft.is_nested() {
            let child = _lookup(ctx, ft)
            let cls = names[child.full_name()]
            if ft.array == ARRAY_NONE and _flat(ctx, child) {
                args.push(_get_message(ctx, child, names, dec))
            } elif ft.array == ARRAY_NONE {
                _flush_get(dec)
                dec.uid += 1
                let id = dec.uid
                dec.lines.push(_I2 + f"let t{id} = {cls}.wire_get(b, pos, m)")
                dec.lines.push(_I2 + f"pos = t{id}[1]")
                args.push(f"t{id}[0]")
            } else {
                _flush_get(dec)
                dec.uid += 1
                let id = dec.uid
                dec.loops = true
                var limit = f"{ft.size}"
                if ft.array != ARRAY_FIXED {
                    dec.lines.push(_I2 + f"let c{id} = _unpack(\"I\", b, pos, m)")
                    dec.lines.push(_I2 + f"pos = c{id}[1]")
                    limit = f"c{id}[0]"
                }
                dec.lines.push(_I2 + f"var a{id}: list[{cls}] = []")
                dec.lines.push(_I2 + f"for _ in 0..{limit} " + "{")
                dec.lines.push(_I3 + f"let t{id} = {cls}.wire_get(b, pos, m)")
                dec.lines.push(_I3 + f"a{id}.push(t{id}[0])")
                dec.lines.push(_I3 + f"pos = t{id}[1]")
                dec.lines.push(_I2 + "}")
                args.push(f"a{id}")
            }
            continue
        }
        dec.fmt += _token(ft)
        args.push(f"r{dec.run}[{dec.count}]")
        dec.count += 1
    }
    return names[message.full_name()] + "(" + ", ".join(args) + ")"
}

class FieldGen {
    pub let name: str
    pub let ann: str
    pub let param: str
    pub let assign: str

    fn init(self, name: str, ann: str, param: str, assign: str) {
        self.name = name
        self.ann = ann
        self.param = param
        self.assign = assign
    }
}

fn _list_literal(ft: FieldType, values: list[any]) -> str {
    var parts: list[str] = []
    for v in values { parts.push(_literal(ft.base, v)) }
    if _is_bytes(ft) { return "__prim__.bytes_new([" + ", ".join(parts) + "])" }
    return "[" + ", ".join(parts) + "]"
}

fn _field_gen(
    ctx: Ctx,
    message: MessageDef,
    f: Field,
    names: dict[str, str],
    usage: dict[str, bool]
) -> FieldGen {
    let ft = f.ftype
    let name = py_name(f.name)
    if ft.array == ARRAY_NONE and not ft.is_nested() {
        let ann = _scalar_py(ft.base)
        let value = if f.default == null { _zero(ft.base) } else { _literal(ft.base, f.default) }
        return FieldGen(name, ann, f"{name}: {ann} = {value}", f"self.{name} = {name}")
    }
    if ft.array == ARRAY_NONE {
        let cls = names[ft.nested_name()]
        return FieldGen(name, cls, f"{name}: {cls}? = null", f"self.{name} = {name} ?? {cls}()")
    }
    var ann = ""
    var fresh = ""
    if _is_bytes(ft) {
        ann = "bytes"
        if f.default != null {
            fresh = _list_literal(ft, f.default)
        } elif ft.array == ARRAY_FIXED {
            fresh = f"__prim__.bytes_new([0] * {ft.size})"
        } else {
            fresh = "_EMPTY"
            usage["empty"] = true
        }
    } else {
        var elem = ""
        if ft.is_nested() { elem = names[ft.nested_name()] } else { elem = _scalar_py(ft.base) }
        ann = f"list[{elem}]"
        if f.default != null {
            fresh = _list_literal(ft, f.default)
        } elif ft.array == ARRAY_FIXED and ft.is_nested() {
            fresh = f"[{elem}() for _ in 0..{ft.size}]"
        } elif ft.array == ARRAY_FIXED {
            fresh = f"[{_zero(ft.base)}] * {ft.size}"
        } else {
            fresh = "[]"
        }
    }
    return FieldGen(name, ann, f"{name}: {ann}? = null", f"self.{name} = {name} ?? {fresh}")
}

fn _repr_piece(f: Field) -> str {
    let name = py_name(f.name)
    if _is_bytes(f.ftype) {
        return f"{name}=" + "{bytes_text(self." + name + ")}"
    }
    return f"{name}=" + "{repr(self." + name + ")}"
}

fn _emit_message(
    ctx: Ctx,
    message: MessageDef,
    names: dict[str, str],
    lines: list[str],
    usage: dict[str, bool]
) -> void {
    let full = message.full_name()
    let cls = message.name
    let plain = _plain(ctx, message)
    lines.push("")
    lines.push(f"pub class {cls} " + "{")
    lines.push(_I1 + f"pub static let TYPE_NAME: str = {_quote(full)}")
    lines.push(_I1 + f"pub static let TYPE_HASH: str = {_quote(ctx.hashes[full])}")
    lines.push(_I1 + f"pub static let FIELDS: str = {_quote(ctx.descs[full].encode_fields())}")
    let plain_text = if plain { "true" } else { "false" }
    lines.push(_I1 + f"pub static let PLAIN: bool = {plain_text}")
    if plain { lines.push(_I1 + f"pub static let NATIVE_SIZE: int = {_native_size(ctx, message)}") }
    for c in message.constants {
        if _RESERVED_CONSTANTS.contains(c.name) {
            throw IdlError(
                f"constant {c.name} clashes with a generated member name",
                message.file,
                c.line
            )
        }
        lines.push(
            _I1 + f"pub static let {c.name}: {_scalar_py(c.ctype)} = {_literal(c.ctype, c.value)}"
        )
    }
    var gens: list[FieldGen] = []
    for f in message.fields {
        let g = _field_gen(ctx, message, f, names, usage)
        gens.push(g)
        lines.push(_I1 + f"pub var {g.name}: {g.ann}")
    }
    if gens.is_empty() {
        lines.push(_I1 + "fn init(self) {}")
    } else {
        lines.push(_I1 + "fn init(")
        lines.push(_I2 + "self,")
        for g in gens { lines.push(_I2 + g.param + ",") }
        lines.push(_I1 + ") {")
        for g in gens { lines.push(_I2 + g.assign) }
        lines.push(_I1 + "}")
    }
    lines.push("")
    lines.push(_I1 + "fn __eq__(self, other: any) -> bool {")
    lines.push(_I2 + f"if not (other is {cls}) " + "{ return false }")
    if gens.is_empty() {
        lines.push(_I2 + "return true")
    } else {
        lines.push(_I2 + "return " + " and ".join(gens.map(|g| f"self.{g.name} == other.{g.name}")))
    }
    lines.push(_I1 + "}")
    lines.push("")
    lines.push(_I1 + "fn __repr__(self) -> str {")
    let dotted = full.replace("/", ".")
    var pieces: list[str] = []
    for f in message.fields {
        if _is_bytes(f.ftype) { usage["bytes_text"] = true }
        pieces.push(_repr_piece(f))
    }
    lines.push(_I2 + "return f" + _quote(dotted + "(" + ", ".join(pieces) + ")"))
    lines.push(_I1 + "}")
    let put = Run()
    var put_lines: list[str] = []
    _put_message(ctx, message, "self", names, put, put_lines)
    let fused = put_lines.is_empty() and not put.fmt.is_empty()
    let cdr_mode = if plain { "2" } else { "1" }
    lines.push("")
    lines.push(
        _I1 +
            "#: Serialize as XCDR1 little endian with the 4-byte encapsulation header, as rmw_cyclonedds and rmw_fastrtps do."
    )
    lines.push(_I1 + "pub fn to_cdr(self) -> bytes {")
    if fused {
        lines.push(_I2 + "let v: list[any] = [" + ", ".join(put.vals) + "]")
        lines.push(_I2 + "return _pack(" + cdr_mode + ", " + _quote(put.fmt) + ", v)")
    } else {
        lines.push(_I2 + "_wbegin(" + cdr_mode + ")")
        lines.push(_I2 + "self.wire_put()")
        lines.push(_I2 + "return _wend()")
    }
    lines.push(_I1 + "}")
    lines.push("")
    lines.push(
        _I1 +
            "#: Serialize in the compact native encoding: packed little endian, no header, no padding."
    )
    lines.push(_I1 + "pub fn to_native(self) -> bytes {")
    if fused {
        lines.push(_I2 + "let v: list[any] = [" + ", ".join(put.vals) + "]")
        lines.push(_I2 + "return _pack(0, " + _quote(put.fmt) + ", v)")
    } else {
        lines.push(_I2 + "_wbegin(0)")
        lines.push(_I2 + "self.wire_put()")
        lines.push(_I2 + "return _wend()")
    }
    lines.push(_I1 + "}")
    lines.push("")
    lines.push(_I1 + "#: Append this message to the native writer (`bytes_wbegin` first).")
    lines.push(_I1 + "pub fn wire_put(self) -> void {")
    for l in put_lines { lines.push(l) }
    _flush_put(put, lines)
    lines.push(_I1 + "}")
    let dec = Dec()
    let ctor = _get_message(ctx, message, names, dec)
    _flush_get(dec)
    let simple = dec.run == 1 and not dec.loops and dec.uid == 0
    lines.push("")
    lines.push(_I1 + "#: Read a message written by `to_cdr`.")
    lines.push(_I1 + f"pub static fn from_cdr(data: bytes) -> {cls} " + "{")
    if simple {
        for l in dec.lines {
            if not l.starts_with(_I2 + "pos = ") {
                lines.push(l.replace("b, pos, m)", "data, 4, 1)"))
            }
        }
        lines.push(_I2 + "return " + ctor)
    } else {
        lines.push(_I2 + f"return {cls}.wire_get(data, 4, 1)[0]")
    }
    lines.push(_I1 + "}")
    lines.push("")
    lines.push(_I1 + "#: Read a message written by `to_native`.")
    lines.push(_I1 + f"pub static fn from_native(data: bytes) -> {cls} " + "{")
    if simple {
        for l in dec.lines {
            if not l.starts_with(_I2 + "pos = ") {
                lines.push(l.replace("b, pos, m)", "data, 0, 0)"))
            }
        }
        lines.push(_I2 + "return " + ctor)
    } else {
        lines.push(_I2 + f"return {cls}.wire_get(data, 0, 0)[0]")
    }
    lines.push(_I1 + "}")
    lines.push("")
    lines.push(
        _I1 +
            "#: Read one message from `b` at `p` in mode `m` (1 CDR, 0 native); returns it and the next offset."
    )
    lines.push(_I1 + f"pub static fn wire_get(b: bytes, p: int, m: int) -> ({cls}, int) " + "{")
    lines.push(_I2 + "var pos = p")
    for l in dec.lines { lines.push(l) }
    lines.push(_I2 + f"return ({ctor}, pos)")
    lines.push(_I1 + "}")
    lines.push("}")
}

fn _order(ctx: Ctx, package: str, messages: list[MessageDef]) -> list[MessageDef] {
    var by_name: dict[str, MessageDef] = {}
    for m in messages { by_name[m.full_name()] = m }
    var done: dict[str, bool] = {}
    var out: list[MessageDef] = []
    fn visit(name: str) {
        if done.has(name) or not by_name.has(name) { return }
        done[name] = true
        for dep in by_name[name].dependencies() { visit(dep) }
        out.push(by_name[name])
    }
    for name in sorted(by_name.keys()) { visit(name) }
    return out
}

fn _local_names(
    ctx: Ctx,
    package: str,
    messages: list[MessageDef],
    bindings: list[str],
    imports: dict[str, list[str]]
) -> dict[str, str] {
    var names: dict[str, str] = {}
    var taken: dict[str, bool] = {}
    for m in messages {
        names[m.full_name()] = m.name
        taken[m.name] = true
    }
    for b in bindings { taken[b] = true }
    var needed: list[str] = []
    fn collect(m: MessageDef) {
        for f in m.fields {
            if not f.ftype.is_nested() { continue }
            let dep = f.ftype.nested_name()
            if not needed.contains(dep) { needed.push(dep) }
            let child = ctx.set.lookup(dep)
            if f.ftype.array == ARRAY_NONE and _flat(ctx, child) { collect(child) }
        }
    }
    for m in messages { collect(m) }
    for dep in needed {
        if names.has(dep) { continue }
        let target = ctx.set.lookup(dep)
        var local = target.name
        if taken.has(local) { local = f"{target.package}_{target.name}" }
        taken[local] = true
        names[dep] = local
        if not imports.has(target.package) { imports[target.package] = [] }
        imports[target.package].push(target.name + (if local != target.name {
            f" as {local}"
        } else {
            ""
        }))
    }
    return names
}

fn _binding(name: str, suffix: str, messages: list[MessageDef]) -> str {
    for m in messages {
        if m.name == name { return name + suffix }
    }
    return name
}

fn _emit_service(ctx: Ctx, service: ServiceDef, binding: str, lines: list[str]) -> void {
    let full = service.full_name()
    let n = service.name
    lines.push("")
    lines.push(f"pub let {binding}: ServiceType = ServiceType(")
    lines.push(_I1 + f"{_quote(full)},")
    lines.push(_I1 + f"{_quote(ctx.hashes[full])},")
    lines.push(_I1 + f"{_quote(ctx.descs[full].encode_fields())},")
    lines.push(_I1 + f"{service.request.name},")
    lines.push(_I1 + f"{service.response.name},")
    lines.push(_I1 + f"{n}_Event")
    lines.push(")")
}

fn _emit_action(ctx: Ctx, action: ActionDef, binding: str, lines: list[str]) -> void {
    let full = action.full_name()
    let n = action.name
    lines.push("")
    lines.push(f"pub let {binding}: ActionType = ActionType(")
    lines.push(_I1 + f"{_quote(full)},")
    lines.push(_I1 + f"{_quote(ctx.hashes[full])},")
    lines.push(_I1 + f"{_quote(ctx.descs[full].encode_fields())},")
    lines.push(_I1 + f"{action.goal.name},")
    lines.push(_I1 + f"{action.result.name},")
    lines.push(_I1 + f"{action.feedback.name},")
    lines.push(_I1 + f"{n}_SendGoal,")
    lines.push(_I1 + f"{n}_GetResult,")
    lines.push(_I1 + f"{n}_FeedbackMessage")
    lines.push(")")
}

#: The text of the generated module for `package`.
pub fn generate_module(set: InterfaceSet, package: str) -> str {
    let ctx = Ctx(set)
    return _generate(ctx, package)
}

fn _generate(ctx: Ctx, package: str) -> str {
    let set = ctx.set
    var messages: list[MessageDef] = []
    for name in sorted(set.messages.keys()) {
        if set.messages[name].package == package { messages.push(set.messages[name]) }
    }
    var services: list[ServiceDef] = []
    for name in sorted(set.services.keys()) {
        if set.services[name].package == package { services.push(set.services[name]) }
    }
    var actions: list[ActionDef] = []
    for name in sorted(set.actions.keys()) {
        if set.actions[name].package == package { actions.push(set.actions[name]) }
    }
    let ordered = _order(ctx, package, messages)
    var imports: dict[str, list[str]] = {}
    var bindings: dict[str, str] = {}
    for s in services { bindings[s.full_name()] = _binding(s.name, "Service", messages) }
    for a in actions { bindings[a.full_name()] = _binding(a.name, "Action", messages) }
    let names = _local_names(ctx, package, ordered, bindings.values(), imports)
    var usage: dict[str, bool] = {}
    var body: list[str] = []
    for m in ordered { _emit_message(ctx, m, names, body, usage) }
    for s in services { _emit_service(ctx, s, bindings[s.full_name()], body) }
    for a in actions { _emit_action(ctx, a, bindings[a.full_name()], body) }
    body.push("")
    for m in ordered { body.push(f"register({_quote(m.full_name())}, {m.name})") }
    for s in services { body.push(f"register({_quote(s.full_name())}, {bindings[s.full_name()]})") }
    for a in actions { body.push(f"register({_quote(a.full_name())}, {bindings[a.full_name()]})") }
    var lines: list[str] = [
        f"# Generated by jairos.idl.gen from the ROS 2 Jazzy {package} interfaces. Do not edit.",
    ]
    if not services.is_empty() or not actions.is_empty() {
        var kinds: list[str] = []
        if not services.is_empty() { kinds.push("ServiceType") }
        if not actions.is_empty() { kinds.push("ActionType") }
        lines.push("from jairos.typesupport import " + ", ".join(kinds))
    }
    lines.push("from jairos.registry import register")
    if usage.has("bytes_text") { lines.push("from jairos.wire import bytes_text") }
    for dep in sorted(imports.keys()) {
        var unique: list[str] = []
        for n in imports[dep] {
            if not unique.contains(n) { unique.push(n) }
        }
        lines.push(f"from jairos.msg.{dep} import " + ", ".join(sorted(unique)))
    }
    lines.push("")
    lines.push("let _wbegin = __prim__.bytes_wbegin")
    lines.push("let _wpack = __prim__.bytes_wpack")
    lines.push("let _wend = __prim__.bytes_wend")
    lines.push("let _pack = __prim__.bytes_pack")
    lines.push("let _unpack = __prim__.bytes_unpack")
    if usage.has("empty") { lines.push("let _EMPTY: bytes = __prim__.bytes_new([])") }
    for l in body { lines.push(l) }
    return "\n".join(lines) + "\n"
}

#: Write `<out>/<package>.jai` for every package in `set`, and return the package names.
pub fn generate_all(set: InterfaceSet, out: str) -> list[str] {
    let ctx = Ctx(set)
    var packages: list[str] = []
    for name in set.messages.keys() {
        let p = set.messages[name].package
        if not packages.contains(p) { packages.push(p) }
    }
    packages = sorted(packages)
    Path(out).mkdir(parents: true, exist_ok: true)
    for p in packages { write_file(f"{out}/{p}.jai", _generate(ctx, p)) }
    var facade = [
        "# Generated by jairos.idl.gen: importing this module loads every generated interface package.",
        "",
    ]
    for p in packages { facade.push(f"import jairos.msg.{p} as _{p}") }
    facade.push("")
    facade.push("#: The package names whose interfaces are generated, sorted.")
    facade.push("pub let PACKAGES: list[str] = [" + ", ".join(packages.map(|p| _quote(p))) + "]")
    write_file(f"{out}/mod.jai", "\n".join(facade) + "\n")
    return packages
}

fn main() {
    var out = "packages/jairos/src/jairos/msg"
    var roots: list[str] = []
    let args = argv()
    var i = 1
    while i < args.len() {
        if args[i] == "--out" {
            out = args[i + 1]
            i += 2
        } elif args[i].ends_with(".jai") or args[i] == "--" {
            i += 1
        } else {
            roots.push(args[i])
            i += 1
        }
    }
    if roots.is_empty() { roots = ["packages/jairos/interfaces"] }
    let set = InterfaceSet()
    for root in roots {
        let part = load_interfaces(root)
        for n in part.messages.keys() { set.add_message(part.messages[n]) }
        for n in part.services.keys() { set.services[n] = part.services[n] }
        for n in part.actions.keys() { set.actions[n] = part.actions[n] }
    }
    let packages = generate_all(set, out)
    print(f"generated {packages.len()} modules into {out}")
}
