#: `jros interface`: the vendored `.msg`, `.srv` and `.action` files (with their comments) under
#: `packages/jairos/interfaces`, shown, listed and turned into prototype YAML as `ros2 interface` does.
from std.io import Path
from std.os import env
from .args import Parser, dispatch, eprint

let _KINDS: list[(str, str, str)] = [
    ("msg", "msg", "Messages"),
    ("srv", "srv", "Services"),
    ("action", "action", "Actions"),
]
let _PRIMITIVES: list[str] = [
    "bool",
    "byte",
    "char",
    "float32",
    "float64",
    "int8",
    "uint8",
    "int16",
    "uint16",
    "int32",
    "uint32",
    "int64",
    "uint64",
    "string",
    "wstring",
]

#: The directory of vendored interface files: `JAIROS_INTERFACES`, else `interfaces` beside the
#: jairos source root on the module path.
pub fn interfaces_dir() -> str? {
    let given = env("JAIROS_INTERFACES")
    if given != null and Path(given).is_dir() { return given }
    for entry in __prim__.module_path() {
        let source = Path(entry)
        if source.name() == "src" and source.parent().name() == "jairos" {
            let candidate = source.parent().join("interfaces")
            if candidate.is_dir() { return candidate.to_str() }
        }
    }
    return null
}

fn _dir() -> Path {
    let d = interfaces_dir()
    if d == null {
        throw RuntimeError("cannot find the jairos interfaces directory; set JAIROS_INTERFACES")
    }
    return Path(d)
}

#: `(package, kind, Name)` of every vendored interface, sorted.
pub fn all_interfaces() -> list[(str, str, str)] {
    var out: list[(str, str, str)] = []
    let root = _dir()
    for pkg in root.list() {
        if not pkg.is_dir() { continue }
        for (kind, ext, _title) in _KINDS {
            let sub = pkg.join(kind)
            if not sub.is_dir() { continue }
            for f in sub.list() {
                let name = f.name()
                if name.ends_with("." + ext) {
                    out.push((pkg.name(), kind, name.slice(0, name.len() - ext.len() - 1)))
                }
            }
        }
    }
    return sorted(out, |t| f"{t[0]}/{t[1]}/{t[2]}")
}

fn _kind_filter(a: dict[str, any]) -> list[str] {
    var kinds: list[str] = []
    if a["msgs"] { kinds.push("msg") }
    if a["srvs"] { kinds.push("srv") }
    if a["actions"] { kinds.push("action") }
    if kinds.len() == 0 { return ["msg", "srv", "action"] }
    return kinds
}

fn _kind_flags(p: Parser) -> Parser {
    p.flag("-m --only-msgs", "msgs", help: "Print out only the messages")
    p.flag("-s --only-srvs", "srvs", help: "Print out only the services")
    p.flag("-a --only-actions", "actions", help: "Print out only the actions")
    return p
}

fn cmd_list(args: list[str]) -> int {
    let p = _kind_flags(Parser("jros interface list", "List all interface types available"))
    let a = p.parse(args)
    if a == null { return p.status }
    let kinds = _kind_filter(a)
    let all = all_interfaces()
    for (kind, _ext, title) in _KINDS {
        if not kinds.contains(kind) { continue }
        print(f"{title}:")
        for (pkg, k, name) in all {
            if k == kind { print(f"    {pkg}/{k}/{name}") }
        }
    }
    return 0
}

fn cmd_packages(args: list[str]) -> int {
    let p = _kind_flags(
        Parser(
            "jros interface packages",
            "Output a list of packages that provide interfaces"
        )
    )
    let a = p.parse(args)
    if a == null { return p.status }
    let kinds = _kind_filter(a)
    var seen: list[str] = []
    for (pkg, k, _name) in all_interfaces() {
        if kinds.contains(k) and not seen.contains(pkg) { seen.push(pkg) }
    }
    for pkg in sorted(seen) { print(pkg) }
    return 0
}

fn cmd_package(args: list[str]) -> int {
    let p = Parser(
        "jros interface package",
        "Output a list of available interface types within one package"
    )
    p.positional("package_name", help: "Name of the ROS package")
    let a = p.parse(args)
    if a == null { return p.status }
    let found = all_interfaces().filter(|t| t[0] == a["package_name"])
    if found.len() == 0 {
        eprint(f"Unknown package '{a["package_name"]}'")
        return 1
    }
    for (pkg, k, name) in found { print(f"{pkg}/{k}/{name}") }
    return 0
}

fn _split(type_name: str) -> (str, str, str)? {
    let parts = type_name.split("/")
    if parts.len() == 3 { return (parts[0], parts[1], parts[2]) }
    if parts.len() == 2 {
        for (kind, _ext, _title) in _KINDS {
            if _file(parts[0], kind, parts[1]).is_file() { return (parts[0], kind, parts[1]) }
        }
    }
    return null
}

fn _file(pkg: str, kind: str, name: str) -> Path { return _dir().join(pkg, kind, f"{name}.{kind}") }

fn _strip_comment(line: str) -> str {
    var quote = ""
    for (i, c) in line.chars().enumerate() {
        if quote != "" {
            if c == quote { quote = "" }
            continue
        }
        if c == "'" or c == "\"" {
            quote = c
            continue
        }
        if c == "#" { return line.slice(0, i).rstrip() }
    }
    return line.rstrip()
}

fn _nested(line: str, pkg: str) -> str? {
    let body = _strip_comment(line).strip()
    if body.is_empty() or body == "---" { return null }
    let words = body.split(" ").filter(|w| not w.is_empty())
    if words.len() < 2 { return null }
    if words[1].contains("=") or words.len() > 2 and words[2].starts_with("=") { return null }
    var t = words[0]
    let bracket = t.find("[")
    if bracket >= 0 { t = t.slice(0, bracket) }
    let le = t.find("<=")
    if le >= 0 { t = t.slice(0, le) }
    if _PRIMITIVES.contains(t) { return null }
    let parts = t.split("/")
    if parts.len() == 2 { return f"{parts[0]}/msg/{parts[1]}" }
    if parts.len() == 3 { return t }
    if t == "Header" { return "std_msgs/msg/Header" }
    return f"{pkg}/msg/{t}"
}

fn _show(
    pkg: str,
    kind: str,
    name: str,
    indent: int,
    comments: bool,
    all_comments: bool,
    out: list[str]
) -> void {
    let file = _file(pkg, kind, name)
    if not file.is_file() { throw RuntimeError(f"no interface file {file.to_str()}") }
    let pad = "\t" * indent
    var lines = file.read_text().split("\n")
    if lines.len() > 0 and lines[-1].is_empty() { lines = lines.slice(0, lines.len() - 1) }
    for raw in lines {
        var line = raw.rstrip()
        if not comments {
            let code = _strip_comment(raw)
            if code.strip().is_empty() { continue }
            let cut = raw.slice(code.len(), raw.len()).find("#")
            line = if cut >= 0 { raw.slice(0, code.len() + cut + 1) } else { code }
        }
        out.push(if line.is_empty() { "" } else { pad + line })
        let nested = _nested(raw, pkg)
        if nested != null {
            let parts = nested.split("/")
            _show(parts[0], parts[1], parts[2], indent + 1, all_comments, all_comments, out)
        }
    }
}

#: The `ros2 interface show` text of `type_name`.
pub fn show_text(type_name: str, all_comments: bool = false, no_comments: bool = false) -> str? {
    let parts = _split(type_name)
    if parts == null { return null }
    let (pkg, kind, name) = parts ?? ("", "", "")
    if not _file(pkg, kind, name).is_file() { return null }
    var out: list[str] = []
    _show(pkg, kind, name, 0, not no_comments, all_comments and not no_comments, out)
    return "\n".join(out)
}

fn cmd_show(args: list[str]) -> int {
    let p = Parser("jros interface show", "Output the interface definition")
    p.flag(
        "--all-comments",
        "all_comments",
        help: "Show all comments, including for nested interface definitions"
    )
    p.flag("--no-comments", "no_comments", help: "Show no comments or whitespace")
    p.positional(
        "type",
        help: "Show an interface definition (e.g. \"example_interfaces/msg/String\"). Passing \"-\" reads the argument from stdin (e.g. \"ros2 topic type /chatter | ros2 interface show -\")."
    )
    let a = p.parse(args)
    if a == null { return p.status }
    var type_name: str = a["type"]
    if type_name == "-" { type_name = __prim__.import_module("std.io").stdin.read().strip() }
    let text = show_text(type_name, a["all_comments"], a["no_comments"])
    if text == null {
        eprint(f"Unknown interface '{type_name}'")
        return 1
    }
    print(text)
    return 0
}

fn cmd_proto(args: list[str]) -> int {
    let p = Parser("jros interface proto", "Output an interface prototype")
    p.flag("--no-quotes", "no_quotes", help: "if true output has no outer quotes.")
    p.positional(
        "type",
        help: "Show an interface definition (e.g. \"example_interfaces/msg/String\")"
    )
    let a = p.parse(args)
    if a == null { return p.status }
    let mf = __prim__.import_module("jairos.cli.msgfmt")
    let entry = mf.resolve(a["type"])
    var cls: any = entry
    var type_name: str = entry.TYPE_NAME
    if type_name.contains("/srv/") {
        cls = entry.Request
        type_name = cls.TYPE_NAME
    } elif type_name.contains("/action/") {
        cls = entry.Goal
        type_name = cls.TYPE_NAME
    }
    let text = mf.message_yaml(cls(), type_name, mf.Abbrev(0))
    print(if a["no_quotes"] { text } else { f"\"{text}\"" })
    return 0
}

#: `jros interface <verb> ...`; returns the exit code.
pub fn main_interface(args: list[str]) -> int {
    let table: dict[str, any] = {
        "list": cmd_list,
        "package": cmd_package,
        "packages": cmd_packages,
        "proto": cmd_proto,
        "show": cmd_show,
    }
    let help: dict[str, str] = {
        "list": "List all interface types available",
        "package": "Output a list of available interface types within one package",
        "packages": "Output a list of packages that provide interfaces",
        "proto": "Output an interface prototype",
        "show": "Output the interface definition",
    }
    return dispatch("jros interface", args, table, help)
}
