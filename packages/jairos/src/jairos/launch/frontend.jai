#: The ROS 2 XML (`<launch>`) and YAML (`launch:`) launch formats: both read into one entity tree
#: (tag, attributes, children) and translated into launch actions with every standard tag.
from std.io import read_file
from std.xml import parse as parse_xml, Element, XmlError
from jaiyaml import safe_load, YAMLError
from .model import Action, Description, Sub, Cond, ParamValue, LaunchError
from .subst import parse_sub

#: One launch file entity: an XML element or a YAML mapping, with its tag, attributes, children
#: and line (0 when unknown).
pub class Entity {
    pub let tag: str
    pub let attrs: dict[str, any]
    pub let children: list[Entity]
    pub let line: int

    pub fn init(self, tag: str, attrs: dict[str, any], children: list[Entity], line: int) {
        self.tag = tag
        self.attrs = attrs
        self.children = children
        self.line = line
    }
}

fn _norm(tag: str) -> str { return tag.replace("-", "_") }

fn _from_xml(e: Element) -> Entity {
    var attrs: dict[str, any] = {}
    for (k, v) in e.attrs.items() { attrs[k] = v }
    var kids: list[Entity] = []
    for c in e.children {
        if c.name != "#comment" { kids.push(_from_xml(c)) }
    }
    return Entity(_norm(e.name), attrs, kids, e.line)
}

let _YAML_LISTS: list[str] = [
    "param",
    "remap",
    "env",
    "arg",
    "choice",
    "composable_node",
    "extra_arg",
]

fn _from_yaml(tag: str, body: any, path: str) -> Entity {
    var attrs: dict[str, any] = {}
    var kids: list[Entity] = []
    if body == null { return Entity(_norm(tag), attrs, kids, 0) }
    if not body is dict {
        throw LaunchError([f"{path}: '{tag}' must be a mapping of attributes, got {repr(body)}"])
    }
    for (k, v) in body.items() {
        if k == "children" {
            if not v is list { throw LaunchError([f"{path}: '{tag}.children' must be a list"]) }
            for item in v { kids.push(_yaml_entry(item, path)) }
        } elif _YAML_LISTS.contains(_norm(k)) and v is list {
            for item in v { kids.push(_from_yaml(k, item, path)) }
        } else {
            attrs[k] = v
        }
    }
    return Entity(_norm(tag), attrs, kids, 0)
}

fn _yaml_entry(item: any, path: str) -> Entity {
    if not item is dict or item.len() != 1 {
        throw LaunchError(
            [
                f"{path}: each launch entry must be a one-key mapping such as '- node: {{...}}', got {repr(item)}",
            ]
        )
    }
    let tag = item.keys()[0]
    return _from_yaml(tag, item[tag], path)
}

#: Read a ROS 2 XML launch file into a `Description`.
pub fn load_xml(path: str) -> Description {
    return load_xml_text(read_file(path), path)
}

#: Read XML launch text (from `path`) into a `Description`.
pub fn load_xml_text(text: str, path: str) -> Description {
    var root: Element? = null
    try {
        root = parse_xml(text)
    } catch e: XmlError {
        throw LaunchError([f"{path}: {e.message}"])
    }
    let r = root ?? (throw LaunchError([f"{path}: empty XML document"]))
    if _norm(r.name) != "launch" {
        throw LaunchError([f"{path}:{r.line}: the root element must be <launch>, got <{r.name}>"])
    }
    return translate(_from_xml(r).children, path)
}

#: Read a ROS 2 YAML launch file into a `Description`.
pub fn load_yaml(path: str) -> Description {
    return load_yaml_text(read_file(path), path)
}

#: Read YAML launch text (from `path`) into a `Description`.
pub fn load_yaml_text(text: str, path: str) -> Description {
    var tree: any = null
    try {
        tree = safe_load(text)
    } catch e: YAMLError {
        throw LaunchError([f"{path}: {e.message}"])
    }
    if not tree is dict or not tree.has("launch") {
        throw LaunchError([f"{path}: a YAML launch file is a mapping with one key, 'launch'"])
    }
    let items = tree["launch"] ?? []
    if not items is list { throw LaunchError([f"{path}: 'launch' must be a list of entries"]) }
    var ents: list[Entity] = []
    for item in items { ents.push(_yaml_entry(item, path)) }
    return translate(ents, path)
}

#: Translate launch file entities read from `path` into a `Description`; every problem is
#: collected into one `LaunchError`.
pub fn translate(ents: list[Entity], path: str) -> Description {
    let t = _Translator(path)
    let actions = t.all(ents)
    if t.errors.len() > 0 { throw LaunchError(t.errors) }
    return Description(actions, path)
}

let _KNOWN: dict[str, list[str]] = {
    "arg": ["name", "default", "description", "if", "unless"],
    "let": ["name", "value", "if", "unless"],
    "node": [
        "pkg",
        "exec",
        "name",
        "namespace",
        "ns",
        "exec_name",
        "output",
        "respawn",
        "respawn_delay",
        "args",
        "ros_args",
        "launch_prefix",
        "if",
        "unless",
        "emulate_tty",
        "sigterm_timeout",
        "sigkill_timeout",
        "autostart",
        "cwd",
    ],
    "executable": [
        "cmd",
        "cwd",
        "name",
        "shell",
        "output",
        "launch_prefix",
        "if",
        "unless",
        "respawn",
        "respawn_delay",
        "emulate_tty",
        "sigterm_timeout",
        "sigkill_timeout",
        "args",
    ],
    "include": ["file", "if", "unless"],
    "group": ["scoped", "forwarding", "if", "unless", "namespace", "ns"],
    "push_ros_namespace": ["namespace", "ns", "if", "unless"],
    "set_remap": ["from", "to", "if", "unless"],
    "set_parameter": ["name", "value", "if", "unless"],
    "set_parameters_from_file": ["filename", "file", "if", "unless"],
    "set_env": ["name", "value", "if", "unless"],
    "unset_env": ["name", "if", "unless"],
    "append_env": ["name", "value", "prepend", "separator", "if", "unless"],
    "timer": ["period", "if", "unless", "cancel_on_shutdown"],
    "log": ["message", "level", "if", "unless"],
    "shutdown": ["reason", "if", "unless"],
    "node_container": [
        "pkg",
        "exec",
        "name",
        "namespace",
        "ns",
        "output",
        "args",
        "ros_args",
        "launch_prefix",
        "if",
        "unless",
        "respawn",
        "respawn_delay",
    ],
    "load_composable_node": ["target", "if", "unless"],
    "set_use_sim_time": ["value", "if", "unless"],
}

class _Translator {
    pub let path: str
    pub var errors: list[str]

    pub fn init(self, path: str) {
        self.path = path
        self.errors = []
    }

    pub fn where(self, e: Entity) -> str {
        return if e.line > 0 { f"{self.path}:{e.line}" } else { f"{self.path} <{e.tag}>" }
    }

    pub fn fail(self, e: Entity, why: str) -> LaunchError {
        return LaunchError([f"{self.where(e)}: {why}"])
    }

    pub fn all(self, ents: list[Entity]) -> list[Action] {
        var out: list[Action] = []
        for e in ents {
            try {
                let a = self.one(e)
                if a != null { out.push(a) }
            } catch err: LaunchError {
                for m in err.errors { self.errors.push(m) }
            }
        }
        return out
    }

    pub fn text(self, e: Entity, key: str) -> str? {
        let v = e.attrs.get(key)
        if v == null { return null }
        if v is bool { return if v { "true" } else { "false" } }
        if v is str { return v }
        return str(v)
    }

    pub fn sub(self, e: Entity, key: str) -> Sub? {
        let t = self.text(e, key)
        return if t == null { null } else { parse_sub(t, self.where(e)) }
    }

    pub fn need(self, e: Entity, key: str) -> Sub {
        let s = self.sub(e, key)
        if s == null { throw self.fail(e, f"<{e.tag}> needs the attribute '{key}'") }
        return s
    }

    pub fn words(self, e: Entity, key: str) -> list[Sub] {
        let t = self.text(e, key)
        if t == null { return [] }
        var out: list[Sub] = []
        for w in _split_outside_subs(t) { out.push(parse_sub(w, self.where(e))) }
        return out
    }

    pub fn condition(self, e: Entity) -> Cond? {
        let i = self.sub(e, "if")
        let u = self.sub(e, "unless")
        if i != null and u != null { throw self.fail(e, "use either 'if' or 'unless', not both") }
        if i != null { return Cond("if", [i]) }
        if u != null { return Cond("unless", [u]) }
        return null
    }

    pub fn check_attrs(self, e: Entity) -> void {
        let known = _KNOWN.get(e.tag)
        if known == null { return }
        for k in e.attrs.keys() {
            let key = _norm(k)
            if not known.contains(key) {
                throw self.fail(
                    e,
                    f"<{e.tag}> has no attribute '{k}' (it takes: {', '.join(known)})"
                )
            }
        }
    }

    pub fn one(self, e: Entity) -> Action? {
        self.check_attrs(e)
        let o = self.where(e)
        let cond = self.condition(e)
        let t = e.tag
        var a: Action? = null
        if t == "arg" {
            let attrs: dict[str, any] = {
                "name": self.text(e, "name") ?? (throw self.fail(e, "<arg> needs a name")),
                "description": self.text(e, "description") ?? "",
            }
            let d = self.sub(e, "default")
            if d != null { attrs["default"] = d }
            var choices: list[Sub] = []
            for c in e.children {
                if c.tag != "choice" {
                    throw self.fail(c, "<arg> may only hold <choice value=...> children")
                }
                choices.push(self.need(c, "value"))
            }
            if choices.len() > 0 { attrs["choices"] = choices }
            a = Action("arg", attrs, origin: o)
        } elif t == "let" {
            a = Action(
                "let",
                {
                    "name": self.text(e, "name") ?? (throw self.fail(e, "<let> needs a name")),
                    "value": self.need(e, "value"),
                },
                origin: o
            )
        } elif t == "node" or t == "lifecycle_node" or t == "node_container" {
            a = self.node(e, o)
        } elif t == "executable" {
            a = self.executable(e, o)
        } elif t == "include" {
            var args: list[(str, Sub)] = []
            for c in e.children {
                if c.tag != "arg" {
                    throw self.fail(c, "<include> may only hold <arg name=... value=...> children")
                }
                args.push(
                    (
                        self.text(c, "name") ?? (throw self.fail(c, "<arg> needs a name")),
                        self.need(c, "value")
                    )
                )
            }
            a = Action("include", {"file": self.need(e, "file"), "arguments": args}, origin: o)
        } elif t == "group" {
            let attrs: dict[str, any] = {"scoped": true, "forwarding": true}
            if self.text(e, "scoped") != null {
                attrs["scoped"] = _bool_attr(self.text(e, "scoped") ?? "")
            }
            if self.text(e, "forwarding") != null {
                attrs["forwarding"] = _bool_attr(self.text(e, "forwarding") ?? "")
            }
            let ns = self.sub(e, "namespace") ?? self.sub(e, "ns")
            if ns != null { attrs["namespace"] = ns }
            a = Action("group", attrs, self.all(e.children), origin: o)
        } elif t == "push_ros_namespace" {
            a = Action(
                "push_ros_namespace",
                {"namespace": self.sub(e, "namespace") ?? self.need(e, "ns")},
                origin: o
            )
        } elif t == "set_remap" {
            a = Action(
                "set_remap",
                {"from": self.need(e, "from"), "to": self.need(e, "to")},
                origin: o
            )
        } elif t == "set_parameter" {
            a = Action(
                "set_parameter",
                {"name": self.need(e, "name"), "value": self.need(e, "value")},
                origin: o
            )
        } elif t == "set_parameters_from_file" {
            a = Action(
                "set_parameters_from_file",
                {"file": self.sub(e, "filename") ?? self.need(e, "file")},
                origin: o
            )
        } elif t == "set_env" {
            a = Action(
                "set_env",
                {"name": self.need(e, "name"), "value": self.need(e, "value")},
                origin: o
            )
        } elif t == "unset_env" {
            a = Action("unset_env", {"name": self.need(e, "name")}, origin: o)
        } elif t == "append_env" {
            let attrs: dict[str, any] = {
                "name": self.need(e, "name"),
                "value": self.need(e, "value"),
            }
            if self.sub(e, "prepend") != null { attrs["prepend"] = self.sub(e, "prepend") }
            if self.sub(e, "separator") != null { attrs["separator"] = self.sub(e, "separator") }
            a = Action("append_env", attrs, origin: o)
        } elif t == "timer" {
            a = Action(
                "timer",
                {"period": self.need(e, "period"), "cancel_on_shutdown": true},
                self.all(e.children),
                origin: o
            )
        } elif t == "log" {
            a = Action("log", {"message": self.need(e, "message")}, origin: o)
        } elif t == "shutdown" {
            let attrs: dict[str, any] = {}
            if self.sub(e, "reason") != null { attrs["reason"] = self.sub(e, "reason") }
            a = Action("shutdown", attrs, origin: o)
        } elif t == "load_composable_node" {
            a = Action(
                "load_composable",
                {
                    "target": self.need(e, "target"),
                    "composable": e.children.map(|c| self.composable(c)),
                },
                origin: o
            )
        } elif t == "set_use_sim_time" {
            a = Action(
                "set_use_sim_time",
                {"value": self.sub(e, "value") ?? Sub.text("true")},
                origin: o
            )
        } else {
            throw self.fail(e, f"unknown launch tag <{e.tag}>")
        }
        let act = a ?? (throw self.fail(e, "nothing to translate"))
        act.condition = cond
        return act
    }

    pub fn node(self, e: Entity, o: str) -> Action {
        let kind = if e.tag == "lifecycle_node" {
            "lifecycle_node"
        } elif e.tag == "node_container" {
            "container"
        } else {
            "node"
        }
        let attrs: dict[str, any] = {
            "package": self.need(e, "pkg"),
            "executable": self.need(e, "exec"),
        }
        for (key, attr) in [
            ("name", "name"),
            ("exec_name", "exec_name"),
            ("output", "output"),
            ("respawn", "respawn"),
            ("respawn_delay", "respawn_delay"),
            ("prefix", "launch-prefix"),
            ("prefix", "launch_prefix"),
            ("sigterm_timeout", "sigterm_timeout"),
            ("sigkill_timeout", "sigkill_timeout"),
            ("autostart", "autostart"),
            ("cwd", "cwd"),
        ] {
            let s = self.sub(e, attr)
            if s != null { attrs[key] = s }
        }
        let ns = self.sub(e, "namespace") ?? self.sub(e, "ns")
        if ns != null { attrs["namespace"] = ns }
        attrs["arguments"] = self.words(e, "args")
        attrs["ros_arguments"] = self.words(e, "ros_args")
        var params: list[any] = []
        var remaps: list[(Sub, Sub)] = []
        var env: dict[str, Sub] = {}
        var composable: list[Action] = []
        for c in e.children {
            if c.tag == "param" {
                params.push(self.param(c))
            } elif c.tag == "remap" {
                remaps.push((self.need(c, "from"), self.need(c, "to")))
            } elif c.tag == "env" {
                env[self.text(c, "name") ?? (throw self.fail(c, "<env> needs a name"))] = self.need(
                    c,
                    "value"
                )
            } elif c.tag == "composable_node" and kind == "container" {
                composable.push(self.composable(c))
            } else {
                throw self.fail(c, f"<{e.tag}> may hold <param>, <remap> and <env>, not <{c.tag}>")
            }
        }
        attrs["parameters"] = params
        attrs["remappings"] = remaps
        if env.len() > 0 { attrs["additional_env"] = env }
        if composable.len() > 0 or kind == "container" { attrs["composable"] = composable }
        return Action(kind, attrs, origin: o)
    }

    pub fn param(self, c: Entity) -> any {
        let from_ = self.sub(c, "from")
        if from_ != null { return from_ }
        let name = self.text(c, "name") ?? (throw self.fail(c, "<param> needs a name, or from=<file>"))
        if c.children.len() > 0 {
            var nested: dict[str, any] = {}
            for k in c.children {
                let inner = self.param(k)
                if not inner is dict {
                    throw self.fail(k, "a nested <param> needs a name and a value")
                }
                for (kk, vv) in inner.items() { nested[kk] = vv }
            }
            return {name: nested}
        }
        let raw = c.attrs.get("value")
        if raw == null { throw self.fail(c, f"<param name=\"{name}\"> needs a value") }
        let sep = self.text(c, "value_sep") ?? self.text(c, "value-sep")
        if sep != null and raw is str {
            let items: list[any] = raw.split(sep).map(|x| parse_sub(x.strip(), self.where(c)))
            return {name: items}
        }
        if raw is str { return {name: parse_sub(raw, self.where(c))} }
        if raw is list {
            return {name: raw.map(|x| if x is str { parse_sub(x, self.where(c)) } else { x })}
        }
        return {name: ParamValue(raw, "literal")}
    }

    pub fn composable(self, c: Entity) -> Action {
        if c.tag != "composable_node" {
            throw self.fail(c, f"expected <composable_node>, got <{c.tag}>")
        }
        let attrs: dict[str, any] = {
            "package": self.need(c, "pkg"),
            "plugin": self.need(c, "plugin"),
        }
        if self.sub(c, "name") != null { attrs["name"] = self.sub(c, "name") }
        let ns = self.sub(c, "namespace") ?? self.sub(c, "ns")
        if ns != null { attrs["namespace"] = ns }
        var params: list[any] = []
        var remaps: list[(Sub, Sub)] = []
        var extra: list[any] = []
        for k in c.children {
            if k.tag == "param" {
                params.push(self.param(k))
            } elif k.tag == "remap" {
                remaps.push((self.need(k, "from"), self.need(k, "to")))
            } elif k.tag == "extra_arg" {
                extra.push({self.text(k, "name") ?? "": self.need(k, "value")})
            } else {
                throw self.fail(
                    k,
                    f"<composable_node> may hold <param>, <remap> and <extra_arg>, not <{k.tag}>"
                )
            }
        }
        attrs["parameters"] = params
        attrs["remappings"] = remaps
        attrs["extra_arguments"] = extra
        return Action("composable", attrs, origin: self.where(c))
    }

    pub fn executable(self, e: Entity, o: str) -> Action {
        let cmd = self.text(e, "cmd") ?? (throw self.fail(e, "<executable> needs a cmd"))
        var words: list[Sub] = []
        for w in _split_outside_subs(cmd) { words.push(parse_sub(w, o)) }
        for w in self.words(e, "args") { words.push(w) }
        let attrs: dict[str, any] = {"cmd": words}
        for (key, attr) in [
            ("cwd", "cwd"),
            ("name", "name"),
            ("shell", "shell"),
            ("output", "output"),
            ("prefix", "launch-prefix"),
            ("prefix", "launch_prefix"),
            ("respawn", "respawn"),
            ("respawn_delay", "respawn_delay"),
            ("sigterm_timeout", "sigterm_timeout"),
            ("sigkill_timeout", "sigkill_timeout"),
        ] {
            let s = self.sub(e, attr)
            if s != null { attrs[key] = s }
        }
        var env: dict[str, Sub] = {}
        for c in e.children {
            if c.tag != "env" { throw self.fail(c, f"<executable> may hold <env>, not <{c.tag}>") }
            env[self.text(c, "name") ?? ""] = self.need(c, "value")
        }
        if env.len() > 0 { attrs["additional_env"] = env }
        return Action("executable", attrs, origin: o)
    }
}

fn _bool_attr(text: str) -> bool { return ["true", "1"].contains(text.lower()) }

fn _split_outside_subs(text: str) -> list[str] {
    var out: list[str] = []
    var cur = ""
    var have = false
    var depth = 0
    var quote = ""
    var outer = ""
    var i = 0
    while i < text.len() {
        let c = text[i]
        if quote != "" {
            cur = cur + c
            if c == quote { quote = "" }
        } elif c == "$" and i + 1 < text.len() and text[i + 1] == "(" {
            depth += 1
            cur = cur + "$("
            have = true
            i += 1
        } elif c == ")" and depth > 0 {
            depth -= 1
            cur = cur + c
        } elif (c == "'" or c == "\"") and depth > 0 {
            quote = c
            cur = cur + c
        } elif outer == "" and (c == "'" or c == "\"") {
            outer = c
            have = true
        } elif outer != "" and c == outer {
            outer = ""
        } elif (c == " " or c == "\t" or c == "\n") and depth == 0 and outer == "" {
            if have { out.push(cur) }
            cur = ""
            have = false
        } else {
            cur = cur + c
            have = true
        }
        i += 1
    }
    if have { out.push(cur) }
    return out
}
