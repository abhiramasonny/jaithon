#: The planner: resolves a launch description (arguments, scopes, substitutions, conditions,
#: includes, packages) into units to start and steps to run, reporting every error before any start.
import std.os as os
from std.io import read_file, write_file
from std.io.path import Path
from std.time import monotonic_ns
from std.isolate import Priority
from ..names import validate_node_name, validate_namespace, validate_topic_name, InvalidNameError
from ..params import load_params_file, ParameterFileError
from ..yaml import parse_yaml, dump_yaml, yaml_scalar, YamlError
from ..xacro.expr import evaluate, float_repr, XacroError
from .model import Action, Description, Sub, SubCall, Cond, ParamValue, LaunchError, as_sub
from .subst import truth
from .packages import package_index, PackageIndex, Executable, jairos_root

#: Options for planning: a package path map, where logs and generated parameter files go, the
#: Jaithon binary child processes use, and sealed mode.
pub class PlanOptions {
    pub var packages: dict[str, str]
    pub var log_dir: str
    pub var jaithon: str
    pub var sealed: bool
    #: Loads an included file into a `Description` (set by `jairos.launch.files`).
    pub var loader: any

    pub fn init(
        self,
        packages: dict[str, str] = {},
        log_dir: str = "",
        jaithon: str = "",
        sealed: bool = false,
        loader: any = null
    ) {
        self.packages = packages
        self.log_dir = log_dir
        self.jaithon = if jaithon == "" { os.exe_path() } else { jaithon }
        self.sealed = sealed
        self.loader = loader
    }
}

#: One composable node to load into a container: package, plugin, name, namespace, remaps,
#: parameters and extra arguments, resolved.
pub class ComposableSpec {
    pub let package: str
    pub let plugin: str
    pub let name: str
    pub let namespace: str
    pub let remaps: list[str]
    pub let parameters: dict[str, any]
    pub let extra: dict[str, any]
    pub let module_name: str

    pub fn init(
        self,
        package: str,
        plugin: str,
        name: str,
        namespace: str,
        remaps: list[str],
        parameters: dict[str, any],
        extra: dict[str, any],
        module_name: str
    ) {
        self.package = package
        self.plugin = plugin
        self.name = name
        self.namespace = namespace
        self.remaps = remaps
        self.parameters = parameters
        self.extra = extra
        self.module_name = module_name
    }
}

#: Something the runner starts and watches: an external process (`process`), or nodes built in
#: this process (`inproc`: a node class or a registered component in an isolate).
pub class Unit {
    pub var id: str
    pub var kind: str
    #: The process name in output (`talker-1`).
    pub var name: str
    pub var cmd: list[str]
    pub var cwd: str?
    pub var env: dict[str, str]
    pub var output: str
    pub var respawn: bool
    pub var respawn_delay: float
    pub var sigterm_timeout: float
    pub var sigkill_timeout: float
    #: The full name of the node this unit runs, when known.
    pub var node: str
    pub var lifecycle: bool
    pub var autostart: bool
    pub var after: list[str]
    pub var isolate: str
    pub var priority: Priority?
    pub var cls: any
    pub var module_name: str
    pub var cls_name: str
    pub var plugin: str
    pub var node_args: list[str]
    pub var overrides: dict[str, any]
    pub var composables: list[ComposableSpec]
    pub var on_exit: list[Step]
    pub var origin: str

    pub fn init(self, id: str, kind: str, name: str, origin: str) {
        self.id = id
        self.kind = kind
        self.name = name
        self.cmd = []
        self.cwd = null
        self.env = {}
        self.output = "log"
        self.respawn = false
        self.respawn_delay = 0.0
        self.sigterm_timeout = 5.0
        self.sigkill_timeout = 5.0
        self.node = ""
        self.lifecycle = false
        self.autostart = false
        self.after = []
        self.isolate = ""
        self.priority = null
        self.cls = null
        self.module_name = ""
        self.cls_name = ""
        self.plugin = ""
        self.node_args = []
        self.overrides = {}
        self.composables = []
        self.on_exit = []
        self.origin = origin
    }

    fn __repr__(self) -> str { return f"Unit({self.kind} {self.name} {self.node} {self.cmd})" }
}

#: One planned step: `start` a unit, `log` a message, `shutdown`, a `timer` with nested steps,
#: an event `handler` with nested steps, a lifecycle `change_state`, or `load` composable nodes
#: into a container.
pub class Step {
    pub let kind: str
    pub var unit: Unit?
    pub var text: str
    pub var period: float
    pub var steps: list[Step]
    pub var event: str
    pub var target: str
    pub var goal_state: str
    pub var start_state: str
    pub var composables: list[ComposableSpec]
    pub var origin: str

    pub fn init(self, kind: str, origin: str = "") {
        self.kind = kind
        self.unit = null
        self.text = ""
        self.period = 0.0
        self.steps = []
        self.event = ""
        self.target = ""
        self.goal_state = ""
        self.start_state = ""
        self.composables = []
        self.origin = origin
    }

    fn __repr__(self) -> str {
        return f"Step({self.kind} {self.text} {self.target} {self.steps.len()})"
    }
}

#: A resolved launch: the steps to run at start (nested timers and handlers inside), every unit,
#: and the resolved launch arguments.
pub class Plan {
    pub var steps: list[Step]
    pub var units: list[Unit]
    pub var arguments: dict[str, str]
    pub var declared: list[Action]
    pub var sealed: bool
    pub var log_dir: str
    pub var warnings: list[str]

    pub fn init(self) {
        self.steps = []
        self.units = []
        self.arguments = {}
        self.declared = []
        self.sealed = false
        self.log_dir = ""
        self.warnings = []
    }

    #: The unit with id or node name `key`, or null.
    pub fn find_unit(self, key: str) -> Unit? {
        for u in self.units {
            if u.id == key or u.node == key or u.name == key { return u }
        }
        let rel = if key.starts_with("/") { key } else { "/" + key }
        for u in self.units {
            if u.node == rel { return u }
        }
        return null
    }
}

class Scope {
    pub var configs: dict[str, str]
    pub var env: dict[str, str]
    pub var ns: str
    pub var remaps: list[(str, str)]
    pub var params: dict[str, any]
    pub var param_files: list[str]
    pub var file: str

    pub fn init(
        self,
        configs: dict[str, str],
        env: dict[str, str],
        ns: str,
        remaps: list[(str, str)],
        params: dict[str, any],
        param_files: list[str],
        file: str
    ) {
        self.configs = configs
        self.env = env
        self.ns = ns
        self.remaps = remaps
        self.params = params
        self.param_files = param_files
        self.file = file
    }

    pub fn copy(self) -> Scope {
        return Scope(
            self.configs.copy(),
            self.env.copy(),
            self.ns,
            self.remaps.copy(),
            self.params.copy(),
            self.param_files.copy(),
            self.file
        )
    }
}

fn _ros_log_dir() -> str {
    let explicit = os.env("ROS_LOG_DIR")
    if explicit != null and explicit != "" { return explicit }
    let home = os.env("ROS_HOME") ?? f"{os.home_dir()}/.ros"
    return f"{home}/log"
}

#: Split `text` into words the way a POSIX shell would (quotes and backslashes), with no
#: expansion.
pub fn split_words(text: str) -> list[str] {
    var out: list[str] = []
    var cur = ""
    var have = false
    var quote = ""
    var i = 0
    while i < text.len() {
        let c = text[i]
        if quote != "" {
            if c == quote {
                quote = ""
            } elif c == "\\" and quote == "\"" and i + 1 < text.len() {
                i += 1
                cur = cur + text[i]
            } else {
                cur = cur + c
            }
        } elif c == "'" or c == "\"" {
            quote = c
            have = true
        } elif c == "\\" and i + 1 < text.len() {
            i += 1
            cur = cur + text[i]
            have = true
        } elif c == " " or c == "\t" or c == "\n" {
            if have or cur != "" { out.push(cur) }
            cur = ""
            have = false
        } else {
            cur = cur + c
            have = true
        }
        i += 1
    }
    if quote != "" { throw LaunchError([f"unterminated {quote} in '{text}'"]) }
    if have or cur != "" { out.push(cur) }
    return out
}

fn _py_text(v: any) -> str {
    if v == null { return "None" }
    if v is bool { return if v { "True" } else { "False" } }
    if v is float { return float_repr(v) }
    if v is str { return v }
    if v is list { return "[" + ", ".join(v.map(|x| _py_repr(x))) + "]" }
    return str(v)
}

fn _py_repr(v: any) -> str {
    if v is str { return "'" + v + "'" }
    return _py_text(v)
}

fn _bool_text(b: bool) -> str { return if b { "true" } else { "false" } }

#: Resolves a launch description into a `Plan`.
pub class Planner {
    pub let options: PlanOptions
    pub let index: PackageIndex
    pub var plan: Plan
    pub var errors: list[str]
    pub var anon: dict[str, str]
    pub var counters: dict[str, int]
    pub var ids: int
    pub var declared_names: dict[str, bool]
    pub var global_args: dict[str, str]
    pub var include_depth: int
    pub var param_file_count: int

    pub fn init(self, options: PlanOptions) {
        self.options = options
        self.index = package_index(options.packages)
        self.plan = Plan()
        self.errors = []
        self.anon = {}
        self.counters = {}
        self.ids = 0
        self.declared_names = {}
        self.global_args = {}
        self.include_depth = 0
        self.param_file_count = 0
    }

    fn fail(self, origin: str, message: str) -> void {
        let at = if origin == "" { "" } else { origin + ": " }
        self.errors.push(at + message)
    }

    #: Resolve `desc` with the launch arguments `args` (`name` to value). Raises `LaunchError`
    #: with every problem found.
    pub fn run(self, desc: Description, args: dict[str, str]) -> Plan {
        let p = self.plan
        p.sealed = self.options.sealed
        p.log_dir = if self.options.log_dir == "" { _ros_log_dir() } else { self.options.log_dir }
        self.global_args = args
        let scope = Scope(args.copy(), os.environ(), "", [], {}, [], _abs(desc.source))
        p.steps = self.actions(desc.actions, scope, true)
        for (k, v) in args.items() {
            if not self.declared_names.has(k) {
                let known = sorted(self.declared_names.keys())
                self.errors.push(
                    f"launch argument '{k}' is not declared by {_display(desc.source)} or anything it includes (declared: {if known.len() == 0 { "none" } else { ", ".join(known) }})"
                )
            }
        }
        for (k, v) in scope.configs.items() {
            if self.declared_names.has(k) { p.arguments[k] = v }
        }
        self.check_units()
        if self.errors.len() > 0 { throw LaunchError(self.errors) }
        return p
    }

    fn check_units(self) -> void {
        var by_node: dict[str, Unit] = {}
        for u in self.plan.units {
            if u.node != "" {
                let other = by_node.get(u.node)
                if other != null {
                    let msg = f"two nodes are named {u.node} ({other.origin} and {u.origin}); give one a different name or namespace"
                    if self.plan.sealed {
                        self.fail(u.origin, msg)
                    } else {
                        self.plan.warnings.push(msg)
                    }
                }
                by_node[u.node] = u
            }
        }
        for u in self.plan.units {
            for dep in u.after {
                if self.plan.find_unit(dep) == null {
                    self.fail(
                        u.origin,
                        f"{u.name} starts after '{dep}', which is not a node or process in this launch"
                    )
                }
            }
        }
        var state: dict[str, int] = {}
        for u in self.plan.units { self.visit(u, state, []) }
        if self.plan.sealed {
            for u in self.plan.units {
                if u.kind == "process" {
                    self.fail(
                        u.origin,
                        f"sealed apps run their nodes in this process; {u.name} is an external process (drop sealed or make it a node class)"
                    )
                }
                if u.respawn {
                    self.fail(
                        u.origin,
                        f"sealed apps fix their graph at start; {u.name} asks for respawn"
                    )
                }
            }
        }
    }

    fn visit(self, u: Unit, state: dict[str, int], path: list[str]) -> void {
        let s = state.get(u.id) ?? 0
        if s == 2 { return }
        if s == 1 {
            self.fail(u.origin, f"start-order cycle: {' -> '.join(path + [u.name])}")
            return
        }
        state[u.id] = 1
        for dep in u.after {
            let d = self.plan.find_unit(dep)
            if d != null { self.visit(d, state, path + [u.name]) }
        }
        state[u.id] = 2
    }

    #: Plan `actions` in `scope`; returns the steps. `top` marks the steps run at launch start.
    pub fn actions(self, actions: list[Action], scope: Scope, top: bool) -> list[Step] {
        var steps: list[Step] = []
        for a in actions {
            try {
                let cond = a.condition
                if cond != null and not self.condition(cond, scope, a.origin) {
                    if a.kind == "arg" { self.declare_only(a, scope) }
                    continue
                }
                for s in self.action(a, scope) { steps.push(s) }
            } catch e: LaunchError {
                for m in e.errors {
                    if a.origin != "" and not m.starts_with(a.origin) {
                        self.errors.push(a.origin + ": " + m)
                    } else {
                        self.errors.push(m)
                    }
                }
            } catch e: InvalidNameError {
                self.fail(a.origin, e.message)
            }
        }
        return steps
    }

    fn declare_only(self, a: Action, scope: Scope) -> void {
        self.declared_names[a.get("name")] = true
    }

    #: Whether `cond` holds in `scope`.
    pub fn condition(self, cond: Cond, scope: Scope, origin: str) -> bool {
        if cond.kind == "if" { return truth(self.resolve(cond.args[0], scope), "if condition") }
        if cond.kind == "unless" {
            return not truth(self.resolve(cond.args[0], scope), "unless condition")
        }
        let a = self.resolve(cond.args[0], scope)
        let b = self.resolve(cond.args[1], scope)
        return if cond.kind == "equals" { a == b } else { a != b }
    }

    fn next_id(self, prefix: str) -> str {
        self.ids += 1
        return f"{prefix}{self.ids}"
    }

    fn action(self, a: Action, scope: Scope) -> list[Step] {
        let k = a.kind
        if k == "arg" { return self.arg(a, scope) }
        if k == "let" {
            scope.configs[a.get("name")] = self.resolve(a.get("value"), scope)
            return []
        }
        if k == "unset" {
            scope.configs.remove(a.get("name"))
            return []
        }
        if k == "node" or k == "lifecycle_node" { return [self.node(a, scope)] }
        if k == "executable" { return [self.process(a, scope)] }
        if k == "container" { return self.container(a, scope) }
        if k == "load_composable" {
            let s = Step("load", a.origin)
            s.target = self.resolve(a.get("target"), scope)
            s.composables = self.composables(a.get("composable") ?? [], scope)
            return [s]
        }
        if k == "include" { return self.include(a, scope) }
        if k == "group" { return self.group(a, scope) }
        if k == "push_ros_namespace" {
            scope.ns = _push_ns(scope.ns, self.resolve(a.get("namespace"), scope))
            return []
        }
        if k == "set_remap" {
            let from_ = self.resolve(a.get("from"), scope)
            let to = self.resolve(a.get("to"), scope)
            validate_topic_name(from_)
            validate_topic_name(to)
            scope.remaps.push((from_, to))
            return []
        }
        if k == "set_parameter" {
            scope.params[self.resolve(a.get("name"), scope)] = self.param_value(
                a.get("value"),
                scope
            )
            return []
        }
        if k == "set_use_sim_time" {
            scope.params["use_sim_time"] = truth(
                self.resolve(a.get("value") ?? as_sub(true), scope),
                "use_sim_time"
            )
            return []
        }
        if k == "set_parameters_from_file" {
            let path = self.resolve(a.get("file"), scope)
            self.check_param_file(path)
            scope.param_files.push(path)
            return []
        }
        if k == "set_env" {
            scope.env[self.resolve(a.get("name"), scope)] = self.resolve(a.get("value"), scope)
            return []
        }
        if k == "unset_env" {
            scope.env.remove(self.resolve(a.get("name"), scope))
            return []
        }
        if k == "reset_env" {
            scope.env = os.environ()
            return []
        }
        if k == "append_env" {
            let name = self.resolve(a.get("name"), scope)
            let value = self.resolve(a.get("value"), scope)
            let sep = if a.get("separator") == null {
                ":"
            } else {
                self.resolve(a.get("separator"), scope)
            }
            let old = scope.env.get(name) ?? ""
            let prepend = a.get("prepend") != null and
                truth(self.resolve(as_sub(a.get("prepend")), scope), "prepend")
            scope.env[name] = if old == "" {
                value
            } elif prepend {
                value + sep + old
            } else {
                old + sep + value
            }
            return []
        }
        if k == "timer" {
            let s = Step("timer", a.origin)
            let text = self.resolve(a.get("period"), scope)
            let period = text.to_float()
            if period == null or period < 0.0 {
                throw LaunchError([f"timer period '{text}' is not a number of seconds"])
            }
            s.period = period
            s.steps = self.actions(a.children, scope.copy(), false)
            return [s]
        }
        if k == "log" {
            let s = Step("log", a.origin)
            s.text = self.resolve(a.get("message"), scope)
            return [s]
        }
        if k == "shutdown" {
            let s = Step("shutdown", a.origin)
            s.text = if a.get("reason") == null { "" } else { self.resolve(a.get("reason"), scope) }
            return [s]
        }
        if k == "on_event" {
            let s = Step("handler", a.origin)
            s.event = a.get("event")
            s.target = a.get("target") ?? ""
            s.goal_state = a.get("goal_state") ?? ""
            s.start_state = a.get("start_state") ?? ""
            let events = [
                "process_start",
                "process_exit",
                "process_io",
                "shutdown",
                "state_transition",
                "execution_complete",
            ]
            if not events.contains(s.event) {
                throw LaunchError([f"unknown event '{s.event}'; use one of {', '.join(events)}"])
            }
            s.steps = self.actions(a.children, scope.copy(), false)
            return [s]
        }
        if k == "change_state" {
            let s = Step("change_state", a.origin)
            s.target = a.get("target")
            s.text = self.resolve(as_sub(a.get("transition")), scope)
            if not _TRANSITIONS.contains(s.text) {
                throw LaunchError(
                    [
                        f"unknown lifecycle transition '{s.text}'; use one of {', '.join(_TRANSITIONS)}",
                    ]
                )
            }
            return [s]
        }
        throw LaunchError([f"unknown launch action '{k}'"])
    }

    fn arg(self, a: Action, scope: Scope) -> list[Step] {
        let name: str = a.get("name")
        self.declared_names[name] = true
        self.plan.declared.push(a)
        if not scope.configs.has(name) {
            let d = a.get("default")
            if d == null {
                throw LaunchError(
                    [
                        f"launch argument '{name}' is required (it has no default); pass {name}:=<value>",
                    ]
                )
            }
            scope.configs[name] = self.resolve(d, scope)
        }
        let value = scope.configs[name]
        let choices = a.get("choices")
        if choices != null {
            let allowed: list[str] = choices.map(|c| self.resolve(c, scope))
            if not allowed.contains(value) {
                throw LaunchError(
                    [
                        f"launch argument '{name}' is '{value}', which is not one of: {', '.join(allowed)}",
                    ]
                )
            }
        }
        let t = a.get("type") ?? "str"
        if t == "int" and value.to_int() == null {
            throw LaunchError([f"launch argument '{name}' must be an int, got '{value}'"])
        }
        if t == "float" and value.to_float() == null {
            throw LaunchError([f"launch argument '{name}' must be a float, got '{value}'"])
        }
        if t == "bool" and not ["true", "false", "1", "0"].contains(value.lower()) {
            throw LaunchError(
                [
                    f"launch argument '{name}' must be a bool (true, false, 1, 0), got '{value}'",
                ]
            )
        }
        return []
    }

    fn group(self, a: Action, scope: Scope) -> list[Step] {
        let scoped = a.get("scoped") != false
        let inner = if scoped { scope.copy() } else { scope }
        if a.get("forwarding") == false { inner.configs = {} }
        let lc = a.get("launch_configurations")
        if lc != null {
            for (k, v) in lc.items() { inner.configs[k] = self.resolve(v, scope) }
        }
        if a.get("namespace") != null {
            inner.ns = _push_ns(inner.ns, self.resolve(a.get("namespace"), scope))
        }
        return self.actions(a.children, inner, false)
    }

    fn include(self, a: Action, scope: Scope) -> list[Step] {
        var desc: Description? = a.get("description")
        if desc == null {
            var path = self.resolve(a.get("file"), scope)
            if not path.starts_with("/") and scope.file != "" {
                path = Path(scope.file).parent().join(path).normalize().text
            }
            if not Path(path).exists() {
                throw LaunchError([f"included launch file {path} does not exist"])
            }
            if self.options.loader == null {
                throw LaunchError([f"cannot include {path}: no launch file loader"])
            }
            desc = self.options.loader(path)
        }
        if self.include_depth > 32 {
            throw LaunchError(["includes nest more than 32 deep; is a file including itself?"])
        }
        let inner = scope.copy()
        inner.file = _abs(desc.source)
        var passed: list[str] = []
        for (k, v) in a.get("arguments") ?? [] {
            inner.configs[k] = self.resolve(v, scope)
            passed.push(k)
        }
        let before = self.declared_names.copy()
        self.declared_names = {}
        self.include_depth += 1
        let steps = self.actions(desc.actions, inner, false)
        self.include_depth -= 1
        let inside = self.declared_names
        for k in passed {
            if not inside.has(k) {
                self.fail(
                    a.origin,
                    f"argument '{k}' is passed to {_display(desc.source)}, which does not declare it (declared: {if inside.len() == 0 { "none" } else { ", ".join(sorted(inside.keys())) }})"
                )
            }
        }
        self.declared_names = before
        for k in inside.keys() { self.declared_names[k] = true }
        return steps
    }

    fn unit_name(self, base: str) -> str {
        let n = (self.counters.get("") ?? 0) + 1
        self.counters[""] = n
        return f"{base}-{n}"
    }

    fn node(self, a: Action, scope: Scope) -> Step {
        let cls = a.get("cls")
        let lifecycle = a.kind == "lifecycle_node"
        var name = if a.get("name") == null { "" } else { self.resolve(a.get("name"), scope) }
        var ns_given = if a.get("namespace") == null {
            ""
        } else {
            self.resolve(a.get("namespace"), scope)
        }
        if name != "" { validate_node_name(name) }
        let ns = _node_ns(scope.ns, ns_given)
        if ns != "/" { validate_namespace(ns) }
        var remaps: list[(str, str)] = scope.remaps.copy()
        for (f, t) in a.get("remappings") ?? [] {
            let from_ = self.resolve(f, scope)
            let to = self.resolve(t, scope)
            validate_topic_name(from_)
            validate_topic_name(to)
            remaps.push((from_, to))
        }
        let params = self.node_params(a.get("parameters") ?? [], scope)
        var u: Unit? = null
        var exe: Executable? = null
        var base = ""
        if cls != null {
            u = Unit(a.get("id") ?? self.next_id("node"), "inproc", "", a.origin)
            u.cls = cls
            u.module_name = a.get("module") ?? ""
            u.cls_name = a.get("cls_name") ?? ""
            base = if name != "" { name } else { u.cls_name.lower() }
        } elif a.get("plugin") != null {
            u = Unit(a.get("id") ?? self.next_id("node"), "inproc", "", a.origin)
            u.module_name = self.resolve(a.get("package"), scope)
            u.plugin = self.resolve(a.get("plugin"), scope)
            base = if name != "" { name } else { u.plugin.split("::").last() }
        } else {
            let pkg = self.resolve(a.get("package"), scope)
            let exe_name = self.resolve(a.get("executable"), scope)
            exe = self.index.executable(pkg, exe_name)
            u = Unit(a.get("id") ?? self.next_id("node"), "process", "", a.origin)
            base = if a.get("exec_name") != null {
                self.resolve(a.get("exec_name"), scope)
            } else {
                exe_name
            }
        }
        let unit = u ?? (throw LaunchError(["no unit"]))
        unit.name = self.unit_name(base)
        unit.lifecycle = lifecycle
        unit.autostart = a.get("autostart") != null and
            truth(self.resolve(as_sub(a.get("autostart")), scope), "autostart")
        if name != "" { unit.node = if ns == "/" { "/" + name } else { ns + "/" + name } }
        var ros_args: list[str] = []
        if name != "" { ros_args = ros_args + ["-r", f"__node:={name}"] }
        if ns != "/" { ros_args = ros_args + ["-r", f"__ns:={ns}"] }
        for (f, t) in remaps { ros_args = ros_args + ["-r", f"{f}:={t}"] }
        for f in params[1] { ros_args = ros_args + ["--params-file", f] }
        for r in a.get("ros_arguments") ?? [] { ros_args.push(self.resolve(r, scope)) }
        let arguments: list[str] = (a.get("arguments") ?? []).map(|x| self.resolve(x, scope))
        unit.overrides = params[0]
        self.common(unit, a, scope)
        if a.get("isolate") != null { unit.isolate = a.get("isolate") }
        unit.priority = a.get("priority")
        if unit.kind == "inproc" {
            unit.node_args = ros_args
            if unit.priority != null and unit.isolate == "" {
                throw LaunchError(
                    [
                        f"{unit.name}: a priority needs an isolate of its own; add isolate: \"<name>\"",
                    ]
                )
            }
        } else {
            if params[0].len() > 0 {
                ros_args = ros_args + ["--params-file", self.write_params(unit.name, params[0])]
            }
            unit.cmd = self.command_for(exe, arguments, ros_args, scope, unit)
        }
        self.plan.units.push(unit)
        let s = Step("start", a.origin)
        s.unit = unit
        return s
    }

    fn common(self, unit: Unit, a: Action, scope: Scope) -> void {
        unit.env = scope.env.copy()
        for (k, v) in (a.get("env") ?? {}).items() { unit.env[k] = self.resolve(v, scope) }
        for (k, v) in (a.get("additional_env") ?? {}).items() {
            unit.env[k] = self.resolve(v, scope)
        }
        if a.get("output") != null {
            unit.output = self.resolve(a.get("output"), scope)
            if not ["screen", "log", "both", "own_log", "full"].contains(unit.output) {
                throw LaunchError(
                    [f"output '{unit.output}' is not one of screen, log, both, own_log, full"]
                )
            }
        }
        if a.get("respawn") != null {
            unit.respawn = truth(self.resolve(as_sub(a.get("respawn")), scope), "respawn")
        }
        if a.get("respawn_delay") != null {
            unit.respawn_delay = _seconds(
                self.resolve(as_sub(a.get("respawn_delay")), scope),
                "respawn_delay"
            )
        }
        if a.get("sigterm_timeout") != null {
            unit.sigterm_timeout = _seconds(
                self.resolve(as_sub(a.get("sigterm_timeout")), scope),
                "sigterm_timeout"
            )
        }
        if a.get("sigkill_timeout") != null {
            unit.sigkill_timeout = _seconds(
                self.resolve(as_sub(a.get("sigkill_timeout")), scope),
                "sigkill_timeout"
            )
        }
        if a.get("cwd") != null { unit.cwd = self.resolve(a.get("cwd"), scope) }
        for d in a.get("after") ?? [] { unit.after.push(d) }
        if a.get("on_exit") != null {
            unit.on_exit = self.actions(a.get("on_exit"), scope.copy(), false)
        }
    }

    fn command_for(
        self,
        exe: Executable?,
        arguments: list[str],
        ros_args: list[str],
        scope: Scope,
        unit: Unit
    ) -> list[str] {
        let e = exe ?? (throw LaunchError(["no executable"]))
        var cmd: list[str] = []
        if e.kind == "program" {
            cmd = [e.target]
        } elif e.kind == "script" {
            cmd = [self.options.jaithon, "run", e.target, "--"]
        } else {
            cmd = [
                self.options.jaithon,
                "run",
                f"{jairos_root()}/src/jairos/cli/main.jai",
                "--",
                "run",
                e.package,
                e.name,
            ]
        }
        cmd = cmd + arguments
        if ros_args.len() > 0 { cmd = cmd + ["--ros-args"] + ros_args }
        return cmd
    }

    fn write_params(self, name: str, params: dict[str, any]) -> str {
        self.param_file_count += 1
        let dir = f"{self.plan.log_dir}/launch_params_{os.pid()}"
        Path(dir).mkdir(parents: true, exist_ok: true)
        let path = f"{dir}/{name}_{self.param_file_count}.yaml"
        let tree: dict[str, any] = {"/**": {"ros__parameters": params}}
        write_file(path, dump_yaml(tree))
        return path
    }

    fn check_param_file(self, path: str) -> void {
        try {
            load_params_file(path)
        } catch e: ParameterFileError {
            throw LaunchError([e.message])
        }
    }

    fn node_params(self, entries: list[any], scope: Scope) -> (dict[str, any], list[str]) {
        var values: dict[str, any] = scope.params.copy()
        var files: list[str] = scope.param_files.copy()
        for entry in entries {
            if entry is dict {
                _flatten_into(values, "", self.param_tree(entry, scope))
            } else {
                let path = self.resolve(as_sub(entry), scope)
                if not Path(path).exists() {
                    throw LaunchError([f"parameter file {path} does not exist"])
                }
                self.check_param_file(path)
                files.push(path)
            }
        }
        return (values, files)
    }

    fn param_tree(self, d: dict[str, any], scope: Scope) -> dict[str, any] {
        var out: dict[str, any] = {}
        for (k, v) in d.items() {
            let key = self.resolve(as_sub(k), scope)
            if v is dict {
                out[key] = self.param_tree(v, scope)
            } else {
                out[key] = self.param_value(v, scope)
            }
        }
        return out
    }

    #: The typed value of a node parameter given in a launch description.
    pub fn param_value(self, v: any, scope: Scope) -> any {
        if v is ParamValue {
            let pv: ParamValue = v
            if pv.value_type == "literal" { return pv.value }
            let text = if pv.value is Sub or pv.value is str {
                self.resolve(as_sub(pv.value), scope)
            } else {
                str(pv.value)
            }
            if pv.value_type == "str" { return text }
            if pv.value_type == "int" {
                return text.to_int() ?? (throw LaunchError([f"parameter value '{text}' is not an int"]))
            }
            if pv.value_type == "float" {
                return text.to_float() ?? (throw LaunchError([f"parameter value '{text}' is not a float"]))
            }
            if pv.value_type == "bool" { return truth(text, "parameter value") }
            return _yaml_value(text)
        }
        if v is Sub {
            let sv: Sub = v
            if sv.is_literal() { return _yaml_value(sv.literal()) }
            return _yaml_value(self.resolve(sv, scope))
        }
        if v is list { return v.map(|x| self.param_value(x, scope)) }
        return v
    }

    fn process(self, a: Action, scope: Scope) -> Step {
        let words: list[str] = (a.get("cmd") ?? []).map(|c| self.resolve(c, scope))
        if words.len() == 0 { throw LaunchError(["executable needs a command (cmd)"]) }
        let shell = a.get("shell") != null and
            truth(self.resolve(as_sub(a.get("shell")), scope), "shell")
        var cmd: list[str] = []
        if shell {
            cmd = ["/bin/sh", "-c", " ".join(words)]
        } else {
            for w in words {
                if a.get("split") == true { cmd = cmd + split_words(w) } else { cmd.push(w) }
            }
            let prog = cmd[0]
            if not prog.contains("/") and os.which(prog) == null {
                throw LaunchError([f"executable '{prog}' is not on PATH"])
            }
        }
        let base = if a.get("name") != null {
            self.resolve(a.get("name"), scope)
        } else {
            Path(cmd[0]).name()
        }
        let u = Unit(a.get("id") ?? self.next_id("process"), "process", "", a.origin)
        u.name = if a.get("name") != null { base } else { self.unit_name(base) }
        if a.get("prefix") != null { cmd = split_words(self.resolve(a.get("prefix"), scope)) + cmd }
        u.cmd = cmd
        self.common(u, a, scope)
        self.plan.units.push(u)
        let s = Step("start", a.origin)
        s.unit = u
        return s
    }

    fn container(self, a: Action, scope: Scope) -> list[Step] {
        let n = Action("node", a.attrs.copy(), origin: a.origin)
        let start = self.node(n, scope)
        let u = start.unit ?? (throw LaunchError(["no unit"]))
        let s = Step("load", a.origin)
        s.target = u.node
        s.composables = self.composables(a.get("composable") ?? [], scope)
        if u.node == "" { throw LaunchError(["a component container needs a name"]) }
        return [start, s]
    }

    fn composables(self, entries: list[any], scope: Scope) -> list[ComposableSpec] {
        var out: list[ComposableSpec] = []
        for c in entries {
            let a: Action = c
            let pkg = self.resolve(a.get("package"), scope)
            let plugin = self.resolve(a.get("plugin"), scope)
            let name = if a.get("name") == null { "" } else { self.resolve(a.get("name"), scope) }
            if name != "" { validate_node_name(name) }
            let given = if a.get("namespace") == null {
                ""
            } else {
                self.resolve(a.get("namespace"), scope)
            }
            let ns = _node_ns(scope.ns, given)
            var remaps: list[str] = scope.remaps.map(|r| f"{r[0]}:={r[1]}")
            for (f, t) in a.get("remappings") ?? [] {
                remaps.push(f"{self.resolve(f, scope)}:={self.resolve(t, scope)}")
            }
            let params = self.node_params(a.get("parameters") ?? [], scope)
            var values: dict[str, any] = params[0]
            for f in params[1] { _merge_file(values, f) }
            var extra: dict[str, any] = {}
            for e in a.get("extra_arguments") ?? [] {
                for (k, v) in e.items() { extra[k] = self.param_value(v, scope) }
            }
            let pkg_entry = self.index.find(pkg)
            let module_name = if pkg_entry != null and pkg_entry.modules.len() > 0 {
                pkg_entry.modules[0]
            } else {
                pkg
            }
            out.push(ComposableSpec(pkg, plugin, name, if ns == "/" {
                ""
            } else {
                ns
            }, remaps, values, extra, module_name))
        }
        return out
    }

    #: Resolve the lazy string `s` in `scope`.
    pub fn resolve(self, s: Sub, scope: Scope) -> str {
        var out = ""
        for p in s.parts {
            if p is str { out = out + p } else { out = out + self.call(p, scope) }
        }
        return out
    }

    fn call(self, c: SubCall, scope: Scope) -> str {
        let n = c.name
        if n == "eval" {
            if c.args.len() != 1 {
                throw LaunchError(["$(eval) takes one argument, the expression"])
            }
            let expr = self.resolve(c.args[0], scope)
            try {
                return _py_text(evaluate(expr, _eval_lookup))
            } catch e: XacroError {
                throw LaunchError([f"$(eval '{expr}'): {e.message}"])
            }
        }
        let args: list[str] = c.args.map(|x| self.resolve(x, scope))
        if n == "var" or n == "arg" {
            _arity(n, args, 1, 2)
            let v = scope.configs.get(args[0])
            if v != null { return v }
            if args.len() == 2 { return args[1] }
            throw LaunchError(
                [
                    f"launch configuration '{args[0]}' is not set; declare it with an arg (and a default) or pass {args[0]}:=<value>",
                ]
            )
        }
        if n == "env" {
            _arity(n, args, 1, 2)
            let v = scope.env.get(args[0])
            if v != null { return v }
            if args.len() == 2 { return args[1] }
            throw LaunchError(
                [
                    f"environment variable '{args[0]}' is not set; give $(env {args[0]} <default>) a default or use $(optenv)",
                ]
            )
        }
        if n == "optenv" {
            _arity(n, args, 1, 2)
            return scope.env.get(args[0]) ?? (if args.len() == 2 { args[1] } else { "" })
        }
        if n == "find-pkg-share" {
            _arity(n, args, 1, 1)
            return self.index.get(args[0]).share
        }
        if n == "find-pkg-prefix" {
            _arity(n, args, 1, 1)
            return self.index.get(args[0]).prefix
        }
        if n == "find-exec" {
            _arity(n, args, 1, 1)
            return os.which(args[0]) ?? (throw LaunchError([f"executable '{args[0]}' is not on PATH"]))
        }
        if n == "exec-in-package" {
            _arity(n, args, 2, 2)
            let e = self.index.executable(args[1], args[0])
            return e.full_path(self.index.get(args[1]))
        }
        if n == "dirname" {
            _arity(n, args, 0, 0)
            if scope.file == "" {
                throw LaunchError(["$(dirname) needs a launch file; this description has none"])
            }
            return Path(scope.file).parent().text
        }
        if n == "filename" {
            _arity(n, args, 0, 0)
            return scope.file
        }
        if n == "command" {
            _arity(n, args, 1, 2)
            let words = split_words(args[0])
            if words.len() == 0 { throw LaunchError(["$(command) needs a command"]) }
            var done: any = null
            try {
                done = os.run(words, environment: scope.env)
            } catch e: Error {
                throw LaunchError([f"$(command '{args[0]}'): {e.message}"])
            }
            if done.exit_code != 0 {
                throw LaunchError(
                    [
                        f"$(command '{args[0]}') exited with {done.exit_code}: {done.stderr.strip()}",
                    ]
                )
            }
            let mode = if args.len() == 2 { args[1] } else { "fail" }
            if done.stderr.strip() != "" and mode == "fail" {
                throw LaunchError(
                    [f"$(command '{args[0]}') wrote to stderr: {done.stderr.strip()}"]
                )
            }
            return done.stdout
        }
        if n == "anon" {
            _arity(n, args, 1, 1)
            let known = self.anon.get(args[0])
            if known != null { return known }
            let made = f"{args[0]}_{os.pid()}_{__prim__.random_u64() & 0xFFFFFFFF}"
            self.anon[args[0]] = made
            return made
        }
        if n == "not" {
            _arity(n, args, 1, 1)
            return _bool_text(not truth(args[0], "$(not)"))
        }
        if n == "and" or n == "or" {
            _arity(n, args, 2, 2)
            let x = truth(args[0], f"$({n})")
            let y = truth(args[1], f"$({n})")
            return _bool_text(if n == "and" { x and y } else { x or y })
        }
        if n == "equals" or n == "not-equals" {
            _arity(n, args, 2, 2)
            let same = _loose_equal(args[0], args[1])
            return _bool_text(if n == "equals" { same } else { not same })
        }
        if n == "ros-log-dir" or n == "launch-log-dir" { return self.plan.log_dir }
        if n == "param" {
            _arity(n, args, 1, 2)
            let v = scope.params.get(args[0])
            if v == null and args.len() == 2 { return args[1] }
            if v == null {
                throw LaunchError([f"$(param {args[0]}): no global parameter of that name is set"])
            }
            return if v is bool { _bool_text(v) } else { str(v) }
        }
        if n == "path-join" { return _path_join(args) }
        if n == "concat" { return "".join(args) }
        throw LaunchError([f"unknown substitution $({n})"])
    }
}

let _TRANSITIONS: list[str] = [
    "configure",
    "cleanup",
    "activate",
    "deactivate",
    "shutdown",
    "unconfigured_shutdown",
    "inactive_shutdown",
    "active_shutdown",
    "destroy",
]

fn _arity(n: str, args: list[str], lo: int, hi: int) -> void {
    if args.len() < lo or args.len() > hi {
        let want = if lo == hi { f"{lo}" } else { f"{lo} to {hi}" }
        throw LaunchError([f"$({n}) takes {want} arguments, got {args.len()}"])
    }
}

fn _eval_lookup(name: str) -> any {
    if name == "True" { return true }
    if name == "False" { return false }
    if name == "None" { return null }
    throw XacroError(f"name '{name}' is not defined")
}

fn _loose_equal(a: str, b: str) -> bool {
    if a == b { return true }
    let x = a.lower()
    let y = b.lower()
    if ["true", "false"].contains(x) and ["true", "false"].contains(y) { return x == y }
    let fa = a.to_float()
    let fb = b.to_float()
    return fa != null and fb != null and fa == fb
}

fn _seconds(text: str, what: str) -> float {
    let v = text.to_float()
    if v == null or v < 0.0 { throw LaunchError([f"{what} '{text}' is not a number of seconds"]) }
    return v
}

fn _display(source: str) -> str {
    return if source == "" { "the launch description" } else { source }
}

fn _push_ns(base: str, ns: str) -> str {
    if ns == "" { return base }
    if ns.starts_with("/") { return ns.rstrip("/") }
    return (base.rstrip("/") + "/" + ns).rstrip("/")
}

fn _node_ns(pushed: str, given: str) -> str {
    var out = ""
    if given.starts_with("/") {
        out = given
    } elif given == "" {
        out = pushed
    } else {
        out = pushed.rstrip("/") + "/" + given
    }
    out = out.rstrip("/")
    if out == "" { return "/" }
    return if out.starts_with("/") { out } else { "/" + out }
}

fn _yaml_value(text: str) -> any {
    try {
        let v = parse_yaml(text)
        if v is dict { return text }
        return v ?? text
    } catch e: YamlError {
        return text
    }
}

fn _flatten_into(out: dict[str, any], prefix: str, tree: dict[str, any]) -> void {
    for (k, v) in tree.items() {
        let key = if prefix == "" { k } else { prefix + "." + k }
        if v is dict { _flatten_into(out, key, v) } else { out[key] = v }
    }
}

fn _merge_file(values: dict[str, any], path: str) -> void {
    for entry in load_params_file(path) {
        for (k, v) in entry.params.items() { values[k] = v }
    }
}

#: Resolve `desc` with launch arguments `args` into a `Plan` (raises `LaunchError` listing every
#: problem).
pub fn make_plan(
    desc: Description,
    args: dict[str, str] = {},
    options: PlanOptions? = null
) -> Plan {
    return Planner(options ?? PlanOptions()).run(desc, args)
}

fn _abs(path: str) -> str {
    let is_file = path.ends_with(".xml") or
        path.ends_with(".yaml") or
        path.ends_with(".yml") or
        path.ends_with(".py")
    if path == "" or path.starts_with("/") or not is_file { return path }
    return Path(os.cwd()).join(path).normalize().text
}

fn _path_join(parts: list[str]) -> str {
    var out = ""
    for p in parts {
        if p.starts_with("/") or out == "" {
            out = p
        } elif out.ends_with("/") {
            out = out + p
        } else {
            out = out + "/" + p
        }
    }
    return out
}
