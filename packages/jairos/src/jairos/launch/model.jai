#: The launch description every front end produces (`ros.App`, XML, YAML, Python): actions with
#: lazy substitution strings, conditions and nested actions, resolved later by the planner.

#: A failure in a launch description, collected with every other one before anything starts.
pub class LaunchError extends ValueError {
    pub let errors: list[str]

    pub fn init(self, errors: list[str]) {
        ValueError.init(self, _join_errors(errors))
        self.errors = errors
    }
}

fn _join_errors(errors: list[str]) -> str {
    if errors.len() == 1 { return errors[0] }
    var lines: list[str] = [f"{errors.len()} problems in the launch description:"]
    for e in errors { lines.push(f"  - {e}") }
    return "\n".join(lines)
}

#: One substitution call such as `$(var name)`: its name and its arguments, each a `Sub`.
pub class SubCall {
    pub let name: str
    pub let args: list[Sub]

    pub fn init(self, name: str, args: list[Sub]) {
        self.name = name
        self.args = args
    }

    fn __repr__(self) -> str {
        var out = f"$({self.name}"
        for a in self.args { out = out + f" '{a.source()}'" }
        return out + ")"
    }
}

#: A lazy string: literal text and substitution calls, resolved at plan time.
pub class Sub {
    pub let parts: list[any]

    pub fn init(self, parts: list[any]) { self.parts = parts }

    #: A plain literal.
    pub static fn text(value: str) -> Sub { return Sub([value]) }

    #: One substitution call `$(name args...)`.
    pub static fn call(name: str, args: list[Sub]) -> Sub { return Sub([SubCall(name, args)]) }

    #: Whether this holds no substitution calls.
    pub fn is_literal(self) -> bool {
        for p in self.parts {
            if not p is str { return false }
        }
        return true
    }

    #: The literal text when `is_literal`.
    pub fn literal(self) -> str {
        var out = ""
        for p in self.parts {
            if p is str { out = out + p }
        }
        return out
    }

    #: This string followed by `other`.
    pub fn concat(self, other: Sub) -> Sub { return Sub(self.parts + other.parts) }

    #: The text in launch file syntax, for messages.
    pub fn source(self) -> str {
        var out = ""
        for p in self.parts {
            if p is str { out = out + p } else { out = out + repr(p) }
        }
        return out
    }

    fn __repr__(self) -> str { return f"Sub({repr(self.source())})" }
}

#: `value` as a `Sub` (strings become literals; a `Sub` stays as it is; numbers and bools become
#: their launch file text).
pub fn as_sub(value: any) -> Sub {
    if value is Sub { return value }
    if value is str { return Sub.text(value) }
    if value is bool { return Sub.text(if value { "true" } else { "false" }) }
    return Sub.text(str(value))
}

#: A condition on an action: `if` (true when the value is true or 1), `unless`, `equals` or
#: `not-equals` (two values compared as strings).
pub class Cond {
    pub let kind: str
    pub let args: list[Sub]

    pub fn init(self, kind: str, args: list[Sub]) {
        if not ["if", "unless", "equals", "not-equals"].contains(kind) {
            throw LaunchError(
                [f"unknown condition kind {kind}; use if, unless, equals or not-equals"]
            )
        }
        self.kind = kind
        self.args = args
    }
}

#: A parameter value given to a node: a literal (int, float, bool, str or list), a `Sub` read as
#: YAML once resolved, or a `ParamValue` forcing a type.
pub class ParamValue {
    pub let value: any
    #: `"str"`, `"int"`, `"float"`, `"bool"`, `"yaml"` (the default) or `"literal"`.
    pub let value_type: str

    pub fn init(self, value: any, value_type: str = "yaml") {
        self.value = value
        self.value_type = value_type
    }
}

#: One launch action: its kind, its attributes (see the builders below), nested actions, a
#: condition and where it came from.
pub class Action {
    pub let kind: str
    pub var attrs: dict[str, any]
    pub var children: list[Action]
    pub var condition: Cond?
    #: `file:line` or the API call that made it.
    pub var origin: str

    pub fn init(
        self,
        kind: str,
        attrs: dict[str, any] = {},
        children: list[Action] = [],
        condition: Cond? = null,
        origin: str = ""
    ) {
        self.kind = kind
        self.attrs = attrs
        self.children = children
        self.condition = condition
        self.origin = origin
    }

    #: Attribute `key`, or `fallback`.
    pub fn get(self, key: str, fallback: any = null) -> any {
        return self.attrs.get(key) ?? fallback
    }

    #: Set attribute `key` and return this action.
    pub fn with_attr(self, key: str, value: any) -> Action {
        self.attrs[key] = value
        return self
    }

    #: Set the condition and return this action.
    pub fn when(self, condition: Cond?) -> Action {
        self.condition = condition
        return self
    }

    fn __repr__(self) -> str {
        return f"Action({self.kind}, {self.attrs.keys()}, {self.children.len()} children)"
    }
}

#: A launch description: the actions of one file or app, in order, and the file it came from.
pub class Description {
    pub var actions: list[Action]
    pub let source: str

    pub fn init(self, actions: list[Action], source: str = "") {
        self.actions = actions
        self.source = source
    }

    #: Every `arg` declared at the top level, in order.
    pub fn arguments(self) -> list[Action] {
        var out: list[Action] = []
        _collect_args(self.actions, out)
        return out
    }
}

fn _collect_args(actions: list[Action], out: list[Action]) -> void {
    for a in actions {
        if a.kind == "arg" { out.push(a) }
        if a.kind == "group" and a.condition == null { _collect_args(a.children, out) }
    }
}

#: Kinds of action the planner knows, with the attributes each takes (all strings are `Sub`):
#: `arg` name, default, description, choices (list[Sub]), type (`str`, `int`, `float`, `bool`);
#: `let` name, value; `unset` name; `node` and `lifecycle_node` package, executable, name,
#: namespace, exec_name, parameters (a list whose entries are a `Sub` naming a parameter file or a
#: dict from name to a literal, `Sub`, `ParamValue` or nested dict), remappings
#: (list of (Sub, Sub)), arguments, ros_arguments (list[Sub]), output, respawn, respawn_delay,
#: env (dict[str, Sub]), prefix, sigterm_timeout, sigkill_timeout, on_exit (list[Action]),
#: autostart, isolate, priority, after (list[str]), cls (a node class, `ros.App` only), id;
#: `executable` cmd (list[Sub]), cwd, name, env, additional_env, shell, output, respawn,
#: respawn_delay, prefix, on_exit, sigterm_timeout, sigkill_timeout, after;
#: `include` file, arguments (list of (str, Sub)), description (a `Description`, `ros.App` only);
#: `group` namespace, scoped, forwarding, launch_configurations (dict[str, Sub]) with children;
#: `push_ros_namespace` namespace; `set_remap` from, to; `set_parameter` name, value;
#: `set_parameters_from_file` file; `set_env` name, value; `unset_env` name; `append_env` name,
#: value, prepend, separator; `timer` period, cancel_on_shutdown with children; `log` message,
#: level; `shutdown` reason; `on_event` event (`process_start`, `process_exit`, `process_io`,
#: `shutdown`, `state_transition`, `execution_complete`), target (an action id or node name),
#: goal_state, start_state with children; `container` name, namespace, package, executable,
#: composable (list of `composable` actions), output, isolated; `composable` package, plugin,
#: name, namespace, parameters, remappings, extra_arguments; `load_composable` target,
#: composable; `change_state` target, transition; `set_use_sim_time` value.
pub let KINDS: list[str] = [
    "arg",
    "let",
    "unset",
    "node",
    "lifecycle_node",
    "executable",
    "include",
    "group",
    "push_ros_namespace",
    "set_remap",
    "set_parameter",
    "set_parameters_from_file",
    "set_env",
    "unset_env",
    "append_env",
    "timer",
    "log",
    "shutdown",
    "on_event",
    "container",
    "composable",
    "load_composable",
    "change_state",
    "set_use_sim_time",
    "reset_env",
]

#: `<arg>`: declare launch argument `name`.
pub fn arg_action(
    name: str,
    default: any = null,
    description: str = "",
    choices: list[any]? = null,
    arg_type: str = "str",
    origin: str = ""
) -> Action {
    let attrs: dict[str, any] = {"name": name, "description": description, "type": arg_type}
    if default != null { attrs["default"] = as_sub(default) }
    if choices != null { attrs["choices"] = choices.map(|c| as_sub(c)) }
    return Action("arg", attrs, origin: origin)
}

#: `<let>`: set launch configuration `name` to `value`.
pub fn let_action(name: str, value: any, origin: str = "") -> Action {
    return Action("let", {"name": name, "value": as_sub(value)}, origin: origin)
}

#: `<node>`: run `executable` of `package` (both may be substitutions).
pub fn node_action(package: any, executable: any, origin: str = "") -> Action {
    return Action(
        "node",
        {"package": as_sub(package), "executable": as_sub(executable)},
        origin: origin
    )
}

#: `<executable>`: run the command `cmd`.
pub fn exec_action(cmd: list[any], origin: str = "") -> Action {
    return Action("executable", {"cmd": cmd.map(|c| as_sub(c))}, origin: origin)
}

#: `<include>`: include the launch file `file` with `arguments`.
pub fn include_action(file: any, arguments: list[(str, any)] = [], origin: str = "") -> Action {
    let args: list[(str, Sub)] = arguments.map(|p| (p[0], as_sub(p[1])))
    return Action("include", {"file": as_sub(file), "arguments": args}, origin: origin)
}

#: `<group>`: `children` in a scope.
pub fn group_action(
    children: list[Action],
    namespace: any = null,
    scoped: bool = true,
    origin: str = ""
) -> Action {
    let attrs: dict[str, any] = {"scoped": scoped, "forwarding": true}
    if namespace != null { attrs["namespace"] = as_sub(namespace) }
    return Action("group", attrs, children, origin: origin)
}

#: `<timer>`: run `children` after `period` seconds.
pub fn timer_action(period: any, children: list[Action], origin: str = "") -> Action {
    return Action(
        "timer",
        {"period": as_sub(period), "cancel_on_shutdown": true},
        children,
        origin: origin
    )
}

#: An event handler running `children` when `event` happens to `target`.
pub fn on_event_action(
    event: str,
    target: str,
    children: list[Action],
    origin: str = ""
) -> Action {
    return Action("on_event", {"event": event, "target": target}, children, origin: origin)
}
