#: ROS 2 names: validation of node names, namespaces and topic names with rcl's rules and messages,
#: expansion of relative, private and substituted names, remap rules, and `--ros-args` parsing.

#: A name that breaks ROS 2's naming rules. `index` is the offending character, or -1.
pub class InvalidNameError extends ValueError {
    pub var index: int

    pub fn init(self, message: str, index: int = -1) {
        super(message)
        self.index = index
    }
}

#: Malformed `--ros-args`.
pub class RosArgsError extends ValueError {
    pub fn init(self, message: str) { super(message) }
}

const NODE_NAME_MAX = 255
const NAMESPACE_MAX = 246
const TOPIC_NAME_MAX = 247

fn _alnum_(c: str) -> bool {
    return c == "_" or c >= "a" and c <= "z" or c >= "A" and c <= "Z" or c >= "0" and c <= "9"
}

fn _digit(c: str) -> bool { return c >= "0" and c <= "9" }

fn _fail(kind: str, name: str, why: str, index: int) -> void {
    let at = if index >= 0 { f" at index {index}" } else { "" }
    throw InvalidNameError(f"invalid {kind} '{name}': {why}{at}", index)
}

#: Check a node name: non-empty, only letters, digits and underscores, not starting with a digit,
#: at most 255 characters.
pub fn validate_node_name(name: str) -> void {
    if name.len() == 0 { _fail("node name", name, "must not be empty", -1) }
    if _digit(name[0]) { _fail("node name", name, "must not start with a number", 0) }
    for i in 0..name.len() {
        if not _alnum_(name[i]) {
            _fail("node name", name, "must only contain alphanumeric characters and underscores", i)
        }
    }
    if name.len() > NODE_NAME_MAX {
        _fail("node name", name, f"must not exceed {NODE_NAME_MAX} characters", NODE_NAME_MAX)
    }
}

fn _validate_absolute(kind: str, name: str, limit: int, allow_root: bool) -> void {
    if name.len() == 0 { _fail(kind, name, "must not be empty", -1) }
    if name[0] != "/" { _fail(kind, name, "must be absolute, starting with '/'", 0) }
    if name == "/" {
        if allow_root { return }
        _fail(kind, name, "must not end with '/'", 0)
    }
    if name[name.len() - 1] == "/" { _fail(kind, name, "must not end with '/'", name.len() - 1) }
    for i in 0..name.len() {
        let c = name[i]
        if c == "/" {
            if i > 0 and name[i - 1] == "/" {
                _fail(kind, name, "must not contain repeated '/'", i)
            }
        } elif not _alnum_(c) {
            _fail(kind, name, "must only contain alphanumeric characters, underscores and '/'", i)
        } elif _digit(c) and name[i - 1] == "/" {
            _fail(kind, name, "a token must not start with a number", i)
        }
    }
    if name.len() > limit { _fail(kind, name, f"must not exceed {limit} characters", limit) }
}

#: Check a namespace: absolute, `/` alone allowed, no trailing or repeated `/`, tokens not starting
#: with a digit, at most 246 characters.
pub fn validate_namespace(ns: str) -> void {
    _validate_absolute("namespace", ns, NAMESPACE_MAX, true)
}

#: Check a fully qualified topic or service name.
pub fn validate_full_topic_name(name: str) -> void {
    _validate_absolute("topic name", name, TOPIC_NAME_MAX, false)
}

#: Check a topic name before expansion: it may be relative, start with `~` (alone or as `~/`), and
#: hold `{node}`, `{ns}` or `{namespace}` substitutions.
pub fn validate_topic_name(name: str) -> void {
    if name.len() == 0 { _fail("topic name", name, "must not be empty", -1) }
    if name[name.len() - 1] == "/" {
        _fail("topic name", name, "must not end with '/'", name.len() - 1)
    }
    var in_sub = false
    var sub_start = 0
    for i in 0..name.len() {
        let c = name[i]
        if c == "~" {
            if i != 0 { _fail("topic name", name, "'~' is only allowed at the start", i) }
            if name.len() > 1 and name[1] != "/" {
                _fail("topic name", name, "'~' must be followed by '/'", 1)
            }
        } elif c == "{" {
            if in_sub { _fail("topic name", name, "substitutions cannot nest", i) }
            in_sub = true
            sub_start = i
        } elif c == "}" {
            if not in_sub { _fail("topic name", name, "unbalanced '}'", i) }
            if i == sub_start + 1 { _fail("topic name", name, "empty substitution", i) }
            in_sub = false
        } elif c == "/" {
            if i > 0 and name[i - 1] == "/" {
                _fail("topic name", name, "must not contain repeated '/'", i)
            }
            if in_sub { _fail("topic name", name, "'/' is not allowed in a substitution", i) }
        } elif not _alnum_(c) {
            _fail(
                "topic name",
                name,
                "must only contain alphanumeric characters, underscores, '/', '~' and '{}'",
                i
            )
        } elif _digit(c) and (i == 0 or name[i - 1] == "/") {
            _fail("topic name", name, "a token must not start with a number", i)
        }
    }
    if in_sub { _fail("topic name", name, "unbalanced '{'", sub_start) }
}

#: The fully qualified name of a node in `ns`.
pub fn node_fqn(name: str, ns: str) -> str {
    if ns == "/" { return "/" + name }
    return ns + "/" + name
}

#: Expand `name` for a node: `~` and `~/x` become private names, `{node}`, `{ns}` and `{namespace}`
#: are substituted, and relative names are put under the namespace. The result is validated.
pub fn expand_topic_name(name: str, node_name: str, ns: str) -> str {
    validate_topic_name(name)
    var out = name
    if out == "~" {
        out = node_fqn(node_name, ns)
    } elif out.starts_with("~/") {
        out = node_fqn(node_name, ns) + out.slice(1, out.len())
    }
    if out.contains("{") {
        out = out.replace("{node}", node_name).replace("{namespace}", ns).replace("{ns}", ns)
        if out.contains("{") {
            throw InvalidNameError(
                f"invalid topic name '{name}': unknown substitution; use {{node}}, {{ns}} or {{namespace}}"
            )
        }
        out = out.replace("//", "/")
    }
    if not out.starts_with("/") {
        out = if ns == "/" { "/" + out } else { ns + "/" + out }
    }
    validate_full_topic_name(out)
    return out
}

#: True for a hidden name: some token starts with an underscore.
pub fn is_hidden(name: str) -> bool {
    for token in name.split("/") { if token.starts_with("_") { return true } }
    return false
}

#: One `-r` rule: `[node:]from:=to`. `kind` is "topic", "node" (`__node`/`__name`) or "namespace"
#: (`__ns`).
pub class RemapRule {
    pub let node: str?
    pub let kind: str
    pub let source: str
    pub let target: str

    pub fn init(self, node: str?, kind: str, source: str, target: str) {
        self.node = node
        self.kind = kind
        self.source = source
        self.target = target
    }

    #: Parse `text` (`from:=to`, `node:from:=to`, `__node:=n`, `__ns:=/x`).
    pub static fn parse(text: str) -> RemapRule {
        let sep = text.find(":=")
        if sep <= 0 { throw RosArgsError(f"invalid remap rule '{text}': expected from:=to") }
        var lhs = text.slice(0, sep)
        let rhs = text.slice(sep + 2, text.len())
        if rhs.len() == 0 { throw RosArgsError(f"invalid remap rule '{text}': empty replacement") }
        var node: str? = null
        let colon = lhs.find(":")
        if colon >= 0 {
            let n = lhs.slice(0, colon)
            validate_node_name(n)
            node = n
            lhs = lhs.slice(colon + 1, lhs.len())
        }
        if lhs == "__node" or lhs == "__name" {
            validate_node_name(rhs)
            return RemapRule(node, "node", lhs, rhs)
        }
        if lhs == "__ns" {
            validate_namespace(rhs)
            return RemapRule(node, "namespace", lhs, rhs)
        }
        validate_topic_name(lhs)
        validate_topic_name(rhs)
        return RemapRule(node, "topic", lhs, rhs)
    }

    fn __repr__(self) -> str {
        let prefix = if self.node != null { f"{self.node}:" } else { "" }
        return f"RemapRule({prefix}{self.source}:={self.target})"
    }
}

#: Apply node-name and namespace rules (first match wins, local rules before global) to the
#: original `name` and `ns`.
pub fn remap_node(rules: list[RemapRule], name: str, ns: str) -> (str, str) {
    var new_name: str? = null
    var new_ns: str? = null
    for r in rules {
        if r.node != null and r.node != name { continue }
        if r.kind == "node" and new_name == null { new_name = r.target }
        if r.kind == "namespace" and new_ns == null { new_ns = r.target }
    }
    return (new_name ?? name, new_ns ?? ns)
}

#: Apply topic rules to the expanded name `fqn` of a node called `node_name` in `ns`. A rule's
#: sides are expanded for the same node before comparing; the first match wins.
pub fn remap_topic(rules: list[RemapRule], fqn: str, node_name: str, ns: str) -> str {
    for r in rules {
        if r.kind != "topic" { continue }
        if r.node != null and r.node != node_name { continue }
        if expand_topic_name(r.source, node_name, ns) == fqn {
            return expand_topic_name(r.target, node_name, ns)
        }
    }
    return fqn
}

#: Everything between `--ros-args` and `--` (or the end), parsed.
pub class RosArgs {
    pub var remaps: list[RemapRule]
    #: `-p` values: `(node or null, name, value)`.
    pub var params: list[(str?, str, any)]
    pub var params_files: list[str]
    #: `--log-level` values: `(logger name or "", severity name)`.
    pub var log_levels: list[(str, str)]
    pub var rosout_logs: bool
    pub var stdout_logs: bool
    pub var external_lib_logs: bool
    pub var enclave: str?
    pub var log_config_file: str?
    pub var log_file_name: str?
    #: Arguments outside `--ros-args`, in order.
    pub var unparsed: list[str]

    pub fn init(self) {
        self.remaps = []
        self.params = []
        self.params_files = []
        self.log_levels = []
        self.rosout_logs = true
        self.stdout_logs = true
        self.external_lib_logs = false
        self.enclave = null
        self.log_config_file = null
        self.log_file_name = null
        self.unparsed = []
    }

    #: The parameter overrides that apply to node `name` (later values win).
    pub fn params_for(self, name: str) -> dict[str, any] {
        var out: dict[str, any] = {}
        for p in self.params {
            if p[0] == null or p[0] == name { out[p[1]] = p[2] }
        }
        return out
    }
}

#: Read a `-p` value the way ROS reads YAML scalars: booleans, integers, floats, `[a, b]` lists,
#: otherwise a string (quotes stripped).
pub fn parse_param_value(text: str) -> any {
    let t = text.strip()
    let lower = t.lower()
    if lower == "true" or lower == "yes" or lower == "on" { return true }
    if lower == "false" or lower == "no" or lower == "off" { return false }
    if t.len() >= 2 and
        (t[0] == "'" and t[t.len() - 1] == "'" or t[0] == "\"" and t[t.len() - 1] == "\"") {
        return t.slice(1, t.len() - 1)
    }
    if t.starts_with("[") and t.ends_with("]") {
        let inner = t.slice(1, t.len() - 1).strip()
        if inner.len() == 0 { return [] }
        var items: list[any] = []
        for part in inner.split(",") { items.push(parse_param_value(part)) }
        return items
    }
    let i = t.to_int()
    if i != null { return i }
    let f = t.to_float()
    if f != null { return f }
    return t
}

fn _value_after(args: list[str], i: int, flag: str) -> str {
    if i + 1 >= args.len() or args[i + 1] == "--" or args[i + 1] == "--ros-args" {
        throw RosArgsError(f"{flag} needs a value")
    }
    return args[i + 1]
}

#: Parse a command line the way rcl does: every `--ros-args ... [--]` section; anything else is
#: kept in `unparsed`. Unknown flags inside a section raise `RosArgsError`.
pub fn parse_ros_args(args: list[str]) -> RosArgs {
    let out = RosArgs()
    var inside = false
    var i = 0
    while i < args.len() {
        let a = args[i]
        if not inside {
            if a == "--ros-args" { inside = true } else { out.unparsed.push(a) }
            i += 1
            continue
        }
        if a == "--" {
            inside = false
        } elif a == "--ros-args" {
            inside = true
        } elif a == "-r" or a == "--remap" {
            out.remaps.push(RemapRule.parse(_value_after(args, i, a)))
            i += 1
        } elif a == "-p" or a == "--param" {
            let text = _value_after(args, i, a)
            let sep = text.find(":=")
            if sep <= 0 { throw RosArgsError(f"invalid parameter '{text}': expected name:=value") }
            var name = text.slice(0, sep)
            var node: str? = null
            let colon = name.find(":")
            if colon >= 0 {
                node = name.slice(0, colon)
                name = name.slice(colon + 1, name.len())
            }
            out.params.push((node, name, parse_param_value(text.slice(sep + 2, text.len()))))
            i += 1
        } elif a == "--params-file" {
            out.params_files.push(_value_after(args, i, a))
            i += 1
        } elif a == "--log-level" {
            let text = _value_after(args, i, a)
            let sep = text.find(":=")
            if sep > 0 {
                out.log_levels.push((text.slice(0, sep), text.slice(sep + 2, text.len()).upper()))
            } else {
                out.log_levels.push(("", text.upper()))
            }
            i += 1
        } elif a == "--enable-rosout-logs" {
            out.rosout_logs = true
        } elif a == "--disable-rosout-logs" {
            out.rosout_logs = false
        } elif a == "--enable-stdout-logs" {
            out.stdout_logs = true
        } elif a == "--disable-stdout-logs" {
            out.stdout_logs = false
        } elif a == "--enable-external-lib-logs" {
            out.external_lib_logs = true
        } elif a == "--disable-external-lib-logs" {
            out.external_lib_logs = false
        } elif a == "-e" or a == "--enclave" {
            out.enclave = _value_after(args, i, a)
            i += 1
        } elif a == "--log-config-file" {
            out.log_config_file = _value_after(args, i, a)
            i += 1
        } elif a == "--log-file-name" {
            out.log_file_name = _value_after(args, i, a)
            i += 1
        } else {
            throw RosArgsError(f"unknown ROS argument '{a}'")
        }
        i += 1
    }
    return out
}
