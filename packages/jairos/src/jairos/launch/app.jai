#: `ros.App`: a jaiROS launch description written in Jaithon: nodes and components placed in
#: isolates, typed arguments, includes, groups, conditions, events, timers and start order.
import std.os as os
from std.io.path import Path
from std.isolate import is_main, Priority
from .model import Action, Description, Sub, Cond, ParamValue, LaunchError, as_sub
from .model import arg_action, include_action, group_action, timer_action, exec_action, on_event_action
from .subst import parse_sub
from .plan import Plan, PlanOptions, make_plan
from .runner import Launcher, RunOptions
from .files import load_launch_file

#: The value of launch argument (or configuration) `name`, for node parameters, remaps and
#: conditions: `params: {"rate": ros.config("rate")}`.
pub fn config(name: str) -> Sub { return Sub.call("var", [Sub.text(name)]) }

#: A launch file substitution string such as `"$(find-pkg-share demo)/config.yaml"`.
pub fn subst(text: str) -> Sub { return parse_sub(text) }

fn _class_name(cls: any) -> str {
    let text = str(cls)
    if text.starts_with("<class ") and text.ends_with(">") { return text[7:text.len() - 1] }
    return text
}

fn _class_module(cls: any) -> str {
    var path = ""
    try {
        path = __prim__.function_source(cls.init)[0]
    } catch e: Error {
        return ""
    }
    for root in __prim__.module_path() {
        let r = root.rstrip("/") + "/"
        if path.starts_with(r) and path.ends_with(".jai") {
            var dotted = path[r.len():path.len() - 4].replace("/", ".")
            if dotted.ends_with(".mod") { dotted = dotted[:dotted.len() - 4] }
            return dotted
        }
    }
    return ""
}

fn _cond(when: any, unless: any) -> Cond? {
    if when != null and unless != null {
        throw LaunchError(["give either when: or unless:, not both"])
    }
    if when != null { return Cond("if", [as_sub(when)]) }
    if unless != null { return Cond("unless", [as_sub(unless)]) }
    return null
}

fn _remaps(remap: dict[str, any]) -> list[(Sub, Sub)] {
    var out: list[(Sub, Sub)] = []
    for (k, v) in remap.items() { out.push((as_sub(k), as_sub(v))) }
    return out
}

fn _params(params: any) -> list[any] {
    if params == null { return [] }
    if params is dict { return [params] }
    if params is str or params is Sub { return [as_sub(params)] }
    if params is list {
        var out: list[any] = []
        for p in params { out = out + _params(p) }
        return out
    }
    throw LaunchError(
        [
            f"params must be a dict, a parameter file path or a list of them, got {repr(params)}",
        ]
    )
}

#: A list of actions being built: an app, a group, a timer or an event handler. Every method adds
#: one action and returns what it built (a handle for `after:` and event targets, or a nested
#: builder).
pub class Actions {
    pub var actions: list[Action]
    pub var where: str
    pub var used: dict[str, int]

    pub fn init(self, where: str, used: dict[str, int]) {
        self.actions = []
        self.where = where
        self.used = used
    }

    fn next_id(self, base: str) -> str {
        let n = (self.used.get(base) ?? 0) + 1
        self.used[base] = n
        return if n == 1 { base } else { f"{base}#{n}" }
    }

    fn origin(self, what: str) -> str { return f"{self.where}: {what}" }

    #: Declare launch argument `name` with a `default` (none makes it required), a `type`
    #: (`"str"`, `"int"`, `"float"`, `"bool"`), allowed `choices` and a description; checked before
    #: anything starts.
    pub fn arg(
        self,
        name: str,
        default: any = null,
        arg_type: str = "str",
        choices: list[any]? = null,
        description: str = ""
    ) -> Sub {
        if not ["str", "int", "float", "bool"].contains(arg_type) {
            throw LaunchError(
                [f"argument {name}: type must be str, int, float or bool, got {arg_type}"]
            )
        }
        self.actions.push(
            arg_action(name, default, description, choices, arg_type, self.origin(f"arg {name}"))
        )
        return config(name)
    }

    #: Set launch configuration `name` to `value` in this scope.
    pub fn let_(self, name: str, value: any) -> void {
        self.actions.push(
            Action(
                "let",
                {"name": name, "value": as_sub(value)},
                origin: self.origin(f"let {name}")
            )
        )
    }

    #: Run node class `cls` (built with no arguments) in isolate `isolate` ("" is the launching
    #: isolate) at `priority`, with `name`, `namespace`, `remap`, `params` (a dict, a YAML file or a
    #: list of both), ROS `args`, start order `after` (names of nodes or processes that must be up,
    #: lifecycle nodes active, first) and a condition (`when:`/`unless:`). Lifecycle nodes with
    #: `autostart: true` are configured and activated once up. Returns the node's handle (`id`,
    #: else `name`, else the class name), which `after:` and event targets use.
    pub fn node(
        self,
        cls: any,
        name: str = "",
        namespace: str = "",
        isolate: str = "",
        priority: Priority? = null,
        remap: dict[str, any] = {},
        params: any = null,
        args: list[str] = [],
        after: list[str] = [],
        autostart: bool = false,
        when: any = null,
        unless: any = null,
        id: str = ""
    ) -> str {
        let cls_name = _class_name(cls)
        let module_name = _class_module(cls)
        let o = self.origin(f"node {cls_name}")
        let attrs: dict[str, any] = {
            "cls": cls,
            "cls_name": cls_name,
            "module": module_name,
            "remappings": _remaps(remap),
            "parameters": _params(params),
            "ros_arguments": args.map(|a| as_sub(a)),
            "after": after,
        }
        if isolate != "" {
            if module_name == "" {
                throw LaunchError(
                    [
                        f"{o}: node class {cls_name} runs in isolate '{isolate}', so the isolate must import it, but its module is not on the module path; run the app with `jros launch app.jai` (which adds the app's directory), set JAITHON_PATH to that directory, or move the class into a package",
                    ]
                )
            }
            attrs["isolate"] = isolate
        }
        if name != "" { attrs["name"] = as_sub(name) }
        if namespace != "" { attrs["namespace"] = as_sub(namespace) }
        if priority != null { attrs["priority"] = priority }
        if autostart { attrs["autostart"] = true }
        let handle = if id != "" { id } elif name != "" { name } else { self.next_id(cls_name) }
        attrs["id"] = handle
        self.actions.push(Action("node", attrs, condition: _cond(when, unless), origin: o))
        return handle
    }

    #: Run registered component `plugin` from module `module_name` (rclcpp_components style) like
    #: `node`.
    pub fn component(
        self,
        module_name: str,
        plugin: str,
        name: str = "",
        namespace: str = "",
        isolate: str = "",
        priority: Priority? = null,
        remap: dict[str, any] = {},
        params: any = null,
        args: list[str] = [],
        after: list[str] = [],
        autostart: bool = false,
        when: any = null,
        unless: any = null,
        id: str = ""
    ) -> str {
        let o = self.origin(f"component {plugin}")
        let attrs: dict[str, any] = {
            "package": as_sub(module_name),
            "plugin": as_sub(plugin),
            "remappings": _remaps(remap),
            "parameters": _params(params),
            "ros_arguments": args.map(|a| as_sub(a)),
            "after": after,
        }
        if isolate != "" { attrs["isolate"] = isolate }
        if name != "" { attrs["name"] = as_sub(name) }
        if namespace != "" { attrs["namespace"] = as_sub(namespace) }
        if priority != null { attrs["priority"] = priority }
        if autostart { attrs["autostart"] = true }
        let handle = if id != "" { id } elif name != "" { name } else { self.next_id(plugin) }
        attrs["id"] = handle
        self.actions.push(Action("node", attrs, condition: _cond(when, unless), origin: o))
        return handle
    }

    #: Run executable `executable` of ROS package `package` as its own process (like a launch
    #: file `<node>`), with the same options as `node` plus `output` and `respawn`.
    pub fn package_node(
        self,
        package: str,
        executable: str,
        name: str = "",
        namespace: str = "",
        remap: dict[str, any] = {},
        params: any = null,
        args: list[str] = [],
        after: list[str] = [],
        output: str = "screen",
        respawn: bool = false,
        respawn_delay: float = 0.0,
        autostart: bool = false,
        lifecycle: bool = false,
        when: any = null,
        unless: any = null,
        id: str = ""
    ) -> str {
        let o = self.origin(f"package node {package} {executable}")
        let attrs: dict[str, any] = {
            "package": as_sub(package),
            "executable": as_sub(executable),
            "remappings": _remaps(remap),
            "parameters": _params(params),
            "arguments": args.map(|a| as_sub(a)),
            "after": after,
            "output": as_sub(output),
            "respawn": respawn,
            "respawn_delay": respawn_delay,
        }
        if name != "" { attrs["name"] = as_sub(name) }
        if namespace != "" { attrs["namespace"] = as_sub(namespace) }
        if autostart { attrs["autostart"] = true }
        let handle = if id != "" { id } elif name != "" { name } else { self.next_id(executable) }
        attrs["id"] = handle
        self.actions.push(Action(if lifecycle {
            "lifecycle_node"
        } else {
            "node"
        }, attrs, condition: _cond(when, unless), origin: o))
        return handle
    }

    #: Run an external program `cmd` (ExecuteProcess) with `name`, `cwd`, extra `env`, output
    #: mode, respawn with a delay, signal timeouts and start order. Returns its handle.
    pub fn execute(
        self,
        cmd: list[any],
        name: str = "",
        cwd: str = "",
        env: dict[str, any] = {},
        output: str = "screen",
        shell: bool = false,
        respawn: bool = false,
        respawn_delay: float = 0.0,
        sigterm_timeout: float = 5.0,
        sigkill_timeout: float = 5.0,
        after: list[str] = [],
        when: any = null,
        unless: any = null
    ) -> str {
        let a = exec_action(cmd, self.origin(f"execute {cmd}"))
        let handle = if name != "" { name } else { self.next_id("process") }
        a.attrs["id"] = handle
        if name != "" { a.attrs["name"] = as_sub(name) }
        if cwd != "" { a.attrs["cwd"] = as_sub(cwd) }
        var e: dict[str, Sub] = {}
        for (k, v) in env.items() { e[k] = as_sub(v) }
        a.attrs["additional_env"] = e
        a.attrs["output"] = as_sub(output)
        a.attrs["shell"] = shell
        a.attrs["respawn"] = respawn
        a.attrs["respawn_delay"] = respawn_delay
        a.attrs["sigterm_timeout"] = sigterm_timeout
        a.attrs["sigkill_timeout"] = sigkill_timeout
        a.attrs["after"] = after
        a.condition = _cond(when, unless)
        self.actions.push(a)
        return handle
    }

    #: Include a launch file (XML, YAML or Python) or another `App`, passing `args`.
    pub fn include(
        self,
        source: any,
        args: dict[str, any] = {},
        when: any = null,
        unless: any = null
    ) -> void {
        var pairs: list[(str, any)] = []
        for (k, v) in args.items() { pairs.push((k, v)) }
        if source is App {
            let other: App = source
            let a = include_action(
                Sub.text(other.name),
                pairs,
                self.origin(f"include app {other.name}")
            )
            a.attrs["description"] = other.description()
            a.condition = _cond(when, unless)
            self.actions.push(a)
            return
        }
        var path = source
        if path is str and not path.starts_with("/") and not path.contains("$(") {
            path = Path(os.cwd()).join(path).normalize().text
        }
        let a = include_action(if path is str {
            parse_sub(path)
        } else {
            path
        }, pairs, self.origin(f"include {source}"))
        a.condition = _cond(when, unless)
        self.actions.push(a)
    }

    #: A scoped group: actions added to the returned builder see `namespace` pushed, `remap` and
    #: `params` applied to every node in it, and launch configurations set inside stay inside.
    pub fn group(
        self,
        namespace: str = "",
        remap: dict[str, any] = {},
        params: dict[str, any] = {},
        env: dict[str, any] = {},
        when: any = null,
        unless: any = null
    ) -> Actions {
        let inner = Actions(self.where, self.used)
        for (k, v) in remap.items() {
            inner.actions.push(
                Action(
                    "set_remap",
                    {"from": as_sub(k), "to": as_sub(v)},
                    origin: self.origin("group remap")
                )
            )
        }
        for (k, v) in params.items() {
            inner.actions.push(Action("set_parameter", {"name": as_sub(k), "value": if v is Sub {
                v
            } else {
                ParamValue(v, "literal")
            }}, origin: self.origin("group param")))
        }
        for (k, v) in env.items() {
            inner.actions.push(
                Action(
                    "set_env",
                    {"name": as_sub(k), "value": as_sub(v)},
                    origin: self.origin("group env")
                )
            )
        }
        let g = group_action([], if namespace == "" {
            null
        } else {
            namespace
        }, true, self.origin("group"))
        g.condition = _cond(when, unless)
        self.actions.push(g)
        inner.attach(g)
        return inner
    }

    fn attach(self, holder: Action) -> void { holder.children = self.actions }

    #: Actions added to the returned builder run `seconds` after launch start.
    pub fn timer(self, seconds: float) -> Actions {
        let inner = Actions(self.where, self.used)
        let t = timer_action(seconds, [], self.origin(f"timer {seconds}"))
        self.actions.push(t)
        inner.attach(t)
        return inner
    }

    #: Actions added to the returned builder run when `target` (a handle) starts.
    pub fn on_start(self, target: str) -> Actions { return self.handler("process_start", target) }

    #: Actions added to the returned builder run when `target` (a handle) exits.
    pub fn on_exit(self, target: str) -> Actions { return self.handler("process_exit", target) }

    #: Actions added to the returned builder run when the launch shuts down.
    pub fn on_shutdown(self) -> Actions { return self.handler("shutdown", "") }

    #: Actions added to the returned builder run when lifecycle node `target` moves to `goal`
    #: (and from `start`, when given).
    pub fn on_transition(self, target: str, goal: str = "", start: str = "") -> Actions {
        let inner = self.handler("state_transition", target)
        let h = self.actions[self.actions.len() - 1]
        h.attrs["goal_state"] = goal
        h.attrs["start_state"] = start
        return inner
    }

    fn handler(self, event: str, target: str) -> Actions {
        let inner = Actions(self.where, self.used)
        let h = on_event_action(event, target, [], self.origin(f"on {event} {target}"))
        self.actions.push(h)
        inner.attach(h)
        return inner
    }

    #: Ask lifecycle node `target` to take `transition` (configure, activate, ...).
    pub fn change_state(self, target: str, transition: str) -> void {
        self.actions.push(
            Action(
                "change_state",
                {"target": target, "transition": transition},
                origin: self.origin(f"change_state {target}")
            )
        )
    }

    #: Set environment variable `name` for processes started after this.
    pub fn env(self, name: str, value: any) -> void {
        self.actions.push(
            Action(
                "set_env",
                {"name": as_sub(name), "value": as_sub(value)},
                origin: self.origin(f"env {name}")
            )
        )
    }

    #: Remap `from_` to `to` for every node started after this in the scope.
    pub fn remap(self, from_: str, to: str) -> void {
        self.actions.push(
            Action(
                "set_remap",
                {"from": as_sub(from_), "to": as_sub(to)},
                origin: self.origin(f"remap {from_}")
            )
        )
    }

    #: Set parameter `name` on every node started after this in the scope.
    pub fn param(self, name: str, value: any) -> void {
        self.actions.push(Action("set_parameter", {"name": as_sub(name), "value": if value is Sub {
            value
        } else {
            ParamValue(value, "literal")
        }}, origin: self.origin(f"param {name}")))
    }

    #: Print `message` when this action runs.
    pub fn log(self, message: any) -> void {
        self.actions.push(Action("log", {"message": as_sub(message)}, origin: self.origin("log")))
    }

    #: Shut the launch down when this action runs.
    pub fn shutdown(self, reason: str = "") -> void {
        self.actions.push(
            Action("shutdown", {"reason": as_sub(reason)}, origin: self.origin("shutdown"))
        )
    }
}

#: A jaiROS app: the Jaithon launch API. Build it with the `Actions` methods (`node`, `arg`,
#: `include`, `group`, ...), check it with `validate`, start it with `run`. With `sealed: true` the
#: whole graph is built and checked before anything spins (every subscription needs a publisher in
#: the app), executor order is fixed, and adding nodes or endpoints later raises `SealedError`.
pub class App extends Actions {
    pub let name: str
    pub let sealed: bool
    #: A package path map for `$(find-pkg-share)`: package name to directory.
    pub var packages: dict[str, str]

    pub fn init(self, name: str, sealed: bool = false, packages: dict[str, str] = {}) {
        super.init(f"app {name}", {})
        self.name = name
        self.sealed = sealed
        self.packages = packages
    }

    #: The launch description this app builds.
    pub fn description(self) -> Description { return Description(self.actions, f"app {self.name}") }

    #: Resolve and check everything (arguments, names, packages, files, start order, sealed
    #: rules) without starting anything; raises `LaunchError` listing every problem.
    pub fn validate(self, args: dict[str, any] = {}) -> Plan {
        var text: dict[str, str] = {}
        for (k, v) in args.items() { text[k] = as_sub(v).literal() }
        return make_plan(
            self.description(),
            text,
            PlanOptions(
                packages: self.packages,
                sealed: self.sealed,
                loader: load_launch_file
            )
        )
    }

    #: Validate, then run until every process exits, a shutdown action runs or `timeout` seconds
    #: pass. Launch arguments come from `args` and from `name:=value` words on the command line.
    #: Returns the exit code. In a spawned isolate (which re-runs the app module) it does nothing.
    pub fn run(self, args: dict[str, any] = {}, timeout: float = 0.0, quiet: bool = false) -> int {
        if not is_main() { return 0 }
        var all: dict[str, any] = {}
        for a in os.argv() {
            if a.contains(":=") and not a.starts_with("-") and not a.starts_with("__") {
                let at = a.find(":=")
                all[a[:at]] = a[at + 2:]
            }
        }
        for (k, v) in args.items() { all[k] = v }
        let plan = self.validate(all)
        return Launcher(plan, RunOptions(timeout: timeout, quiet: quiet)).run()
    }
}
