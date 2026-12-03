#: The ROS node: names and remapping, publishers, subscriptions, timers, guard conditions, callback
#: groups, the minimal parameter API, graph queries, its logger and `/rosout`, and sim time.
from .names import validate_node_name, validate_namespace, node_fqn, expand_topic_name, remap_node, remap_topic
from .names import parse_ros_args, is_hidden, RemapRule
from .qos import QoS
from .time import Clock, ClockType, Duration, Time, Rate, to_ns
from .graph import endpoints_on, endpoint_info, make_gid, TopicEndpointInfo
from .runtime import Context, Runtime, default_context
from .log import Logger, Severity, level_number, set_rosout_hook
from .filter import ContentFilter
from .endpoint import Publisher, Subscription, PublisherEventCallbacks, SubscriptionEventCallbacks, TypeAdapter
from .entities import Timer, GuardCondition, CallbackGroup, CallbackGroupType
from .registry import lookup
from jairos.msg.rcl_interfaces import Log
from jairos.msg.rosgraph_msgs import Clock as ClockMsg

#: The type of a parameter value, numbered like `rcl_interfaces/ParameterType`.
pub enum ParameterType { NOT_SET, BOOL, INTEGER, DOUBLE, STRING, BYTE_ARRAY, BOOL_ARRAY, INTEGER_ARRAY, DOUBLE_ARRAY, STRING_ARRAY }

#: Raised when getting or setting a parameter that was never declared.
pub class ParameterNotDeclaredError extends KeyError {
    pub fn init(self, message: str) { super(message) }
}

#: Raised when declaring a parameter twice.
pub class ParameterAlreadyDeclaredError extends KeyError {
    pub fn init(self, message: str) { super(message) }
}

#: Raised when a value does not fit the parameter's type, range or read-only flag.
pub class InvalidParameterValueError extends ValueError {
    pub fn init(self, message: str) { super(message) }
}

#: The parameter type of a Jaithon value.
pub fn parameter_type_of(value: any) -> ParameterType {
    if value == null { return ParameterType.NOT_SET }
    if value is bool { return ParameterType.BOOL }
    if value is int { return ParameterType.INTEGER }
    if value is float { return ParameterType.DOUBLE }
    if value is str { return ParameterType.STRING }
    if value is bytes { return ParameterType.BYTE_ARRAY }
    if value is list {
        if value.len() == 0 { return ParameterType.STRING_ARRAY }
        let first = value[0]
        if first is bool { return ParameterType.BOOL_ARRAY }
        if first is int { return ParameterType.INTEGER_ARRAY }
        if first is float { return ParameterType.DOUBLE_ARRAY }
        if first is str { return ParameterType.STRING_ARRAY }
    }
    throw InvalidParameterValueError(f"{type_of(value)} is not a parameter type")
}

#: A named parameter value.
pub class Parameter {
    pub let name: str
    pub let value: any
    pub let type_: ParameterType

    pub fn init(self, name: str, value: any = null) {
        self.name = name
        self.value = value
        self.type_ = parameter_type_of(value)
    }

    fn __repr__(self) -> str { return f"Parameter({self.name}={repr(self.value)})" }
}

#: Describes a parameter: description, read-only, dynamic typing and a numeric `range` (lo, hi).
pub class ParameterDescriptor {
    pub let description: str
    pub let read_only: bool
    pub let dynamic_typing: bool
    pub let range: any

    pub fn init(self, description: str = "", read_only: bool = false, dynamic_typing: bool = false, range: any = null) {
        self.description = description
        self.read_only = read_only
        self.dynamic_typing = dynamic_typing
        self.range = range
    }
}

#: The outcome of setting one parameter.
pub class SetParametersResult {
    pub let successful: bool
    pub let reason: str

    pub fn init(self, successful: bool, reason: str = "") {
        self.successful = successful
        self.reason = reason
    }
}

fn _depth_or_qos(qos: any, fallback: QoS) -> QoS {
    if qos == null { return fallback }
    if qos is int { return QoS(qos) }
    return qos
}

fn _as_filter(content_filter: any) -> ContentFilter? {
    if content_filter == null { return null }
    if content_filter is ContentFilter { return content_filter }
    if content_filter is str { return ContentFilter(content_filter, []) }
    return ContentFilter(content_filter[0], content_filter[1])
}

let _LOG_LEVELS: list[int] = [0, 10, 20, 30, 40, 50]

#: A ROS node. Subclass it and call `super.init(name)`, or use it directly.
#:
#: ```
#: class Talker extends ros.Node {
#:     var pub: ros.Publisher[String]
#:     fn init(self) {
#:         super.init("talker")
#:         self.pub = self.publisher(String, "chatter", qos: ros.QoS.reliable(depth: 10))
#:         self.every(ros.hz(2), self.tick)
#:     }
#:     fn tick(self) { self.pub.publish(String(data: "hello")) }
#: }
#: ```
pub class Node {
    pub let rt: Runtime
    pub let context: Context
    pub let id: int
    #: The node's ROS clock (system time, or sim time once `use_sim_time` is set).
    pub let clock: Clock
    pub let default_group: CallbackGroup
    pub var groups: list[CallbackGroup]
    pub var executor: any
    var name: str
    var ns: str
    var rules: list[RemapRule]
    var logger: Logger
    var params: dict[str, any]
    var descriptors: dict[str, ParameterDescriptor]
    var overrides: dict[str, any]
    var allow_undeclared: bool
    var on_set: list[any]
    var publishers: list[any]
    var subscriptions: list[any]
    var timers: list[Timer]
    var guards: list[GuardCondition]
    pub var rosout: any
    var clock_sub: any
    pub var destroyed: bool

    #: Create a node named `name` in `namespace` (relative namespaces get a leading `/`).
    #: `cli_args` hold node-local `--ros-args`; global arguments of the context apply too unless
    #: `use_global_arguments` is false. `parameter_overrides` win over `-p` arguments.
    pub fn init(
        self,
        name: str,
        namespace: str = "",
        context: Context? = null,
        cli_args: list[str] = [],
        use_global_arguments: bool = true,
        enable_rosout: bool = true,
        parameter_overrides: dict[str, any] = {},
        allow_undeclared_parameters: bool = false,
        automatically_declare_parameters_from_overrides: bool = false,
        clock_type: ClockType = ClockType.ROS_TIME,
        start_parameter_services: bool = true,
        enable_logger_service: bool = false
    ) {
        let ctx = context ?? default_context()
        let rt = ctx.runtime()
        rt.check_ok()
        self.rt = rt
        self.context = ctx
        self.id = ctx.domain.next_id()
        validate_node_name(name)
        var ns = if namespace == "" { "/" } else { namespace }
        if not ns.starts_with("/") { ns = "/" + ns }
        validate_namespace(ns)
        let local = parse_ros_args(["--ros-args"] + cli_args.filter(|a| a != "--ros-args"))
        var rules: list[RemapRule] = local.remaps
        if use_global_arguments { rules = rules + ctx.args.remaps }
        let (new_name, new_ns) = remap_node(rules, name, ns)
        self.name = new_name
        self.ns = new_ns
        self.rules = rules
        let logger_name = if new_ns == "/" { new_name } else { new_ns.slice(1, new_ns.len()).replace("/", ".") + "." + new_name }
        self.logger = Logger(logger_name)
        self.clock = Clock(clock_type, ctx.domain.time)
        self.default_group = CallbackGroup()
        self.groups = [self.default_group]
        self.executor = null
        self.params = {}
        self.descriptors = {}
        self.allow_undeclared = allow_undeclared_parameters
        self.on_set = []
        self.publishers = []
        self.subscriptions = []
        self.timers = []
        self.guards = []
        self.rosout = null
        self.clock_sub = null
        self.destroyed = false
        var overrides: dict[str, any] = {}
        let fqn = node_fqn(new_name, new_ns)
        let sources = if use_global_arguments { [ctx.args, local] } else { [local] }
        for args in sources {
            for p in args.params {
                if p[0] == null or p[0] == name or p[0] == new_name or p[0] == fqn { overrides[p[1]] = p[2] }
            }
        }
        for (k, v) in parameter_overrides.items() { overrides[k] = v }
        self.overrides = overrides
        let g = ctx.domain.snapshot()
        for n in g["nodes"].values() {
            if n["name"] == new_name and n["ns"] == new_ns {
                self.logger.warn(f"a node named {fqn} already exists in this process; names should be unique")
            }
        }
        let me = self.id
        let isolate_rid = rt.rid
        let enclave = ctx.args.enclave ?? "/"
        ctx.domain.update(fn(gr: dict[str, any]) -> any {
            gr["nodes"][me] = {"name": new_name, "ns": new_ns, "rid": isolate_rid, "enclave": enclave}
            return null
        })
        rt.nodes.push(self)
        if enable_rosout and ctx.args.rosout_logs {
            self.rosout = Publisher[Log](self, Log, "/rosout", QoS.rosout(), PublisherEventCallbacks())
            set_rosout_hook(logger_name, fn(severity: Severity, lname: str, text: str, file: str, function: str, line: int, stamp: int) -> void {
                let r = self.rosout
                if r != null and not self.destroyed {
                    let t = Time(nanoseconds: stamp)
                    r.publish(Log(t.to_msg(), level_number(severity), lname, text, file, function, line))
                }
            })
        }
        if automatically_declare_parameters_from_overrides {
            for (k, v) in overrides.items() { self.declare_parameter(k, v) }
        }
        self.declare_parameter("use_sim_time", false)
    }

    #: The node name (after remapping).
    pub fn get_name(self) -> str { return self.name }

    #: The namespace (after remapping).
    pub fn get_namespace(self) -> str { return self.ns }

    #: `/namespace/name`.
    pub fn get_fully_qualified_name(self) -> str { return node_fqn(self.name, self.ns) }

    #: The node's logger, named after the node.
    pub fn get_logger(self) -> Logger { return self.logger }

    #: The node's ROS clock.
    pub fn get_clock(self) -> Clock { return self.clock }

    #: The current time on the node's clock.
    pub fn now(self) -> Time { return self.clock.now() }

    #: Expand and remap a topic name the way this node's endpoints do.
    pub fn resolve_topic_name(self, topic: str) -> str {
        let expanded = expand_topic_name(topic, self.name, self.ns)
        return remap_topic(self.rules, expanded, self.name, self.ns)
    }

    fn check_alive(self) -> void {
        if self.destroyed { throw RuntimeError(f"node {self.get_fully_qualified_name()} was destroyed") }
        self.rt.check_ok()
    }

    fn resolve_qos_name(self, topic: str, qos: QoS) -> str {
        if qos.avoid_ros_namespace_conventions { return topic }
        return self.resolve_topic_name(topic)
    }

    #: Create a publisher of `msg_type` on `topic`. `qos` is a `QoS` or a depth (default reliable,
    #: depth 10). Event callbacks take a status object. `adapter` publishes a custom type.
    pub fn publisher(
        self,
        msg_type: any,
        topic: str,
        qos: any = null,
        on_deadline_missed: any = null,
        on_liveliness_lost: any = null,
        on_incompatible_qos: any = null,
        on_matched: any = null,
        event_callbacks: PublisherEventCallbacks? = null,
        adapter: TypeAdapter? = null
    ) -> Publisher[any] {
        self.check_alive()
        let q = _depth_or_qos(qos, QoS(10))
        let cbs = event_callbacks ?? PublisherEventCallbacks(on_deadline_missed, on_liveliness_lost, on_incompatible_qos, on_matched)
        let p = Publisher[any](self, msg_type, self.resolve_qos_name(topic, q), q, cbs, adapter)
        self.publishers.push(p)
        self.rt.structure += 1
        self.default_group.add(p)
        return p
    }

    #: rclpy's `create_publisher(msg_type, topic, qos_profile)`.
    pub fn create_publisher(self, msg_type: any, topic: str, qos_profile: any = null, event_callbacks: PublisherEventCallbacks? = null) -> Publisher[any] {
        return self.publisher(msg_type, topic, qos_profile, event_callbacks: event_callbacks)
    }

    #: A publisher from a type name such as `"std_msgs/msg/String"` (the type's module must be imported).
    pub fn create_generic_publisher(self, type_name: str, topic: str, qos: any = null) -> Publisher[any] {
        return self.publisher(lookup(type_name), topic, qos)
    }

    #: Subscribe `callback` to `topic`. `qos` is a `QoS` or a depth. `with_info` passes a
    #: `MessageInfo` as the second argument; `raw` passes a `SerializedMessage`; `content_filter`
    #: is an expression or `(expression, parameters)`; `adapter` delivers a custom type.
    pub fn subscribe(
        self,
        msg_type: any,
        topic: str,
        callback: any,
        qos: any = null,
        with_info: bool = false,
        raw: bool = false,
        content_filter: any = null,
        ignore_local_publications: bool = false,
        adapter: TypeAdapter? = null,
        group: CallbackGroup? = null,
        on_deadline_missed: any = null,
        on_liveliness_changed: any = null,
        on_incompatible_qos: any = null,
        on_message_lost: any = null,
        on_matched: any = null,
        event_callbacks: SubscriptionEventCallbacks? = null
    ) -> Subscription[any] {
        self.check_alive()
        let q = _depth_or_qos(qos, QoS(10))
        let cbs = event_callbacks ?? SubscriptionEventCallbacks(on_deadline_missed, on_liveliness_changed, on_incompatible_qos, on_message_lost, on_matched)
        let g = group ?? self.default_group
        let s = Subscription[any](self, msg_type, self.resolve_qos_name(topic, q), callback, q, cbs, with_info, raw, _as_filter(content_filter), ignore_local_publications, adapter, g)
        self.subscriptions.push(s)
        self.rt.structure += 1
        g.add(s)
        return s
    }

    #: rclpy's `create_subscription(msg_type, topic, callback, qos_profile)`.
    pub fn create_subscription(
        self,
        msg_type: any,
        topic: str,
        callback: any,
        qos_profile: any = null,
        callback_group: CallbackGroup? = null,
        event_callbacks: SubscriptionEventCallbacks? = null,
        raw: bool = false,
        content_filter_options: any = null
    ) -> Subscription[any] {
        return self.subscribe(msg_type, topic, callback, qos_profile, raw: raw, content_filter: content_filter_options, group: callback_group, event_callbacks: event_callbacks)
    }

    #: A subscription from a type name that delivers `SerializedMessage`s.
    pub fn create_generic_subscription(self, type_name: str, topic: str, callback: any, qos: any = null) -> Subscription[any] {
        return self.subscribe(lookup(type_name), topic, callback, qos, raw: true)
    }

    #: Call `callback` every `period` (a Duration such as `ros.hz(200)`, or seconds) on the node's
    #: ROS clock, or on `clock`. With `info: true` the callback receives a `TimerInfo`.
    pub fn every(self, period: any, callback: any, clock: Clock? = null, group: CallbackGroup? = null, autostart: bool = true, info: bool = false) -> Timer {
        self.check_alive()
        let g = group ?? self.default_group
        let t = Timer(self.context.domain.next_id(), period, callback, clock ?? self.clock, autostart, info, g)
        self.timers.push(t)
        self.rt.structure += 1
        g.add(t)
        return t
    }

    #: rclpy's `create_timer(timer_period_sec, callback)`, on the node's ROS clock.
    pub fn create_timer(self, timer_period_sec: any, callback: any, callback_group: CallbackGroup? = null, clock: Clock? = null, autostart: bool = true) -> Timer {
        return self.every(timer_period_sec, callback, clock, callback_group, autostart)
    }

    #: rclcpp's `create_wall_timer`: a timer on the steady clock.
    pub fn create_wall_timer(self, period: any, callback: any, callback_group: CallbackGroup? = null) -> Timer {
        return self.every(period, callback, Clock(ClockType.STEADY_TIME, self.context.domain.time), callback_group)
    }

    #: A `Rate` on the node's clock.
    pub fn create_rate(self, frequency: float) -> Rate { return Rate(frequency, self.clock) }

    #: A guard condition whose trigger runs `callback` from the executor.
    pub fn create_guard_condition(self, callback: any = null, group: CallbackGroup? = null) -> GuardCondition {
        let g = group ?? self.default_group
        let gc = GuardCondition(self.rt, self.context.domain.next_id(), callback, g)
        self.guards.push(gc)
        self.rt.structure += 1
        g.add(gc)
        return gc
    }

    #: A new callback group of this node.
    pub fn create_callback_group(self, group_type: CallbackGroupType = CallbackGroupType.MUTUALLY_EXCLUSIVE, automatically_add_to_executor_with_node: bool = true) -> CallbackGroup {
        let g = CallbackGroup(group_type, automatically_add_to_executor_with_node)
        self.groups.push(g)
        self.rt.structure += 1
        return g
    }

    #: Every callback group of this node.
    pub fn callback_groups(self) -> list[CallbackGroup] { return self.groups }

    #: Remove a publisher.
    pub fn destroy_publisher(self, p: any) -> void {
        p.destroy()
        self.publishers = self.publishers.filter(|x| id(x) != id(p))
        self.default_group.remove(p)
        self.rt.structure += 1
    }

    #: Remove a subscription.
    pub fn destroy_subscription(self, s: any) -> void {
        s.destroy()
        self.subscriptions = self.subscriptions.filter(|x| id(x) != id(s))
        for g in self.groups { g.remove(s) }
        self.rt.structure += 1
    }

    #: Remove a timer.
    pub fn destroy_timer(self, t: Timer) -> void {
        t.cancel()
        self.timers = self.timers.filter(|x| id(x) != id(t))
        for g in self.groups { g.remove(t) }
        self.rt.structure += 1
    }

    #: Remove a guard condition.
    pub fn destroy_guard_condition(self, gc: GuardCondition) -> void {
        gc.destroy()
        self.guards = self.guards.filter(|x| id(x) != id(gc))
        for g in self.groups { g.remove(gc) }
        self.rt.structure += 1
    }

    #: Remove the node and everything it created from the graph.
    pub fn destroy_node(self) -> void {
        if self.destroyed { return }
        set_rosout_hook(self.logger.name, null)
        for p in self.publishers { p.destroy() }
        for s in self.subscriptions { s.destroy() }
        if self.rosout != null { self.rosout.destroy() }
        for t in self.timers { t.cancel() }
        for gc in self.guards { gc.destroy() }
        self.destroyed = true
        let me = self.id
        self.rt.nodes = self.rt.nodes.filter(|n| id(n) != id(self))
        self.context.domain.update(fn(g: dict[str, any]) -> any {
            g["nodes"].remove(me)
            return null
        })
        if self.executor != null { self.executor.remove_node(self) }
    }

    #: Has `destroy_node` run?
    pub fn is_destroyed(self) -> bool { return self.destroyed }

    #: Declare a parameter. An override from the command line or `parameter_overrides` wins over
    #: `default` unless `ignore_override`. Returns the parameter.
    pub fn declare_parameter(self, name: str, default: any = null, descriptor: ParameterDescriptor? = null, ignore_override: bool = false) -> Parameter {
        if self.params.has(name) { throw ParameterAlreadyDeclaredError(f"parameter '{name}' is already declared on {self.get_fully_qualified_name()}") }
        let d = descriptor ?? ParameterDescriptor()
        var value = default
        if not ignore_override and self.overrides.has(name) { value = self.overrides[name] }
        if default != null and value != null and not d.dynamic_typing { value = self.coerce(name, default, value) }
        self.check_range(name, d, value)
        self.params[name] = value
        self.descriptors[name] = d
        if name == "use_sim_time" { self.apply_sim_time(value == true) }
        return Parameter(name, value)
    }

    #: Declare several `(name, default)` pairs under `namespace.`.
    pub fn declare_parameters(self, namespace: str, parameters: list[any]) -> list[Parameter] {
        let prefix = if namespace == "" { "" } else { namespace + "." }
        return parameters.map(|p| self.declare_parameter(prefix + p[0], p[1]))
    }

    #: The value of parameter `name`, declaring it with `default` first if needed. `desc` and
    #: `range` (lo, hi) describe it.
    pub fn param(self, name: str, default: any, desc: str = "", range: any = null, read_only: bool = false) -> any {
        if not self.params.has(name) { self.declare_parameter(name, default, ParameterDescriptor(desc, read_only, false, range)) }
        return self.params[name]
    }

    fn coerce(self, name: str, default: any, value: any) -> any {
        let want = parameter_type_of(default)
        let got = parameter_type_of(value)
        if want == got { return value }
        if want == ParameterType.DOUBLE and got == ParameterType.INTEGER { return float(value) }
        throw InvalidParameterValueError(f"parameter '{name}' is {want} but got {got} ({repr(value)})")
    }

    fn check_range(self, name: str, d: ParameterDescriptor, value: any) -> void {
        let r = d.range
        if r == null or value == null { return }
        if value < r[0] or value > r[1] {
            throw InvalidParameterValueError(f"parameter '{name}' = {value} is outside its range [{r[0]}, {r[1]}]")
        }
    }

    #: Is `name` declared?
    pub fn has_parameter(self, name: str) -> bool { return self.params.has(name) }

    #: The parameter `name`; raises `ParameterNotDeclaredError` unless undeclared parameters are allowed.
    pub fn get_parameter(self, name: str) -> Parameter {
        if self.params.has(name) { return Parameter(name, self.params[name]) }
        if self.allow_undeclared { return Parameter(name, null) }
        throw ParameterNotDeclaredError(f"parameter '{name}' is not declared on {self.get_fully_qualified_name()}")
    }

    #: The parameter `name`, or `alternative` when it is not declared.
    pub fn get_parameter_or(self, name: str, alternative: Parameter) -> Parameter {
        if self.params.has(name) { return Parameter(name, self.params[name]) }
        return alternative
    }

    #: Several parameters by name.
    pub fn get_parameters(self, names: list[str]) -> list[Parameter] { return names.map(|n| self.get_parameter(n)) }

    #: Every declared name, sorted.
    pub fn list_parameters(self) -> list[str] { return sorted(self.params.keys()) }

    #: Remove a declared parameter.
    pub fn undeclare_parameter(self, name: str) -> void {
        if not self.params.has(name) { throw ParameterNotDeclaredError(f"parameter '{name}' is not declared") }
        if self.descriptors[name].read_only { throw InvalidParameterValueError(f"parameter '{name}' is read-only") }
        self.params.remove(name)
        self.descriptors.remove(name)
    }

    #: Validate each change with the type, range, read-only flag and `on_set` callbacks, then apply it.
    pub fn set_parameters(self, parameters: list[Parameter]) -> list[SetParametersResult] {
        var out: list[SetParametersResult] = []
        for p in parameters { out.push(self.set_one(p)) }
        return out
    }

    fn set_one(self, p: Parameter) -> SetParametersResult {
        if not self.params.has(p.name) {
            if not self.allow_undeclared { return SetParametersResult(false, f"parameter '{p.name}' is not declared") }
            self.descriptors[p.name] = ParameterDescriptor(dynamic_typing: true)
            self.params[p.name] = null
        }
        let d = self.descriptors[p.name]
        if d.read_only { return SetParametersResult(false, f"parameter '{p.name}' is read-only") }
        var value = p.value
        try {
            let old = self.params[p.name]
            if old != null and not d.dynamic_typing { value = self.coerce(p.name, old, value) }
            self.check_range(p.name, d, value)
        } catch e: InvalidParameterValueError {
            return SetParametersResult(false, e.message)
        }
        for cb in self.on_set {
            let r = cb([Parameter(p.name, value)])
            if not r.successful { return r }
        }
        self.params[p.name] = value
        if p.name == "use_sim_time" { self.apply_sim_time(value == true) }
        return SetParametersResult(true)
    }

    #: Register `callback(parameters) -> SetParametersResult` to validate changes.
    pub fn add_on_set_parameters_callback(self, callback: any) -> void { self.on_set.push(callback) }

    fn apply_sim_time(self, on: bool) -> void {
        if self.clock.clock_type != ClockType.ROS_TIME { return }
        if on and self.clock_sub == null {
            self.clock.set_ros_time_override(0)
            self.clock.set_ros_time_override_enabled(true)
            self.clock_sub = self.subscribe(ClockMsg, "/clock", |m| self.clock.set_ros_time_override(m.clock.sec * 1_000_000_000 + m.clock.nanosec), qos: QoS.clock())
        } elif not on and self.clock_sub != null {
            self.destroy_subscription(self.clock_sub)
            self.clock_sub = null
            self.clock.set_ros_time_override_enabled(false)
        }
    }

    #: Names of every node in the graph.
    pub fn get_node_names(self) -> list[str] { return self.get_node_names_and_namespaces().map(|p| p[0]) }

    #: `(name, namespace)` of every node, sorted.
    pub fn get_node_names_and_namespaces(self) -> list[(str, str)] {
        var out: list[(str, str)] = []
        for n in self.context.domain.snapshot()["nodes"].values() { out.push((n["name"], n["ns"])) }
        return sorted(out, |p| p[1] + "/" + p[0])
    }

    #: `(name, namespace, enclave)` of every node.
    pub fn get_node_names_and_namespaces_with_enclaves(self) -> list[(str, str, str)] {
        var out: list[(str, str, str)] = []
        for n in self.context.domain.snapshot()["nodes"].values() { out.push((n["name"], n["ns"], n["enclave"])) }
        return sorted(out, |p| p[1] + "/" + p[0])
    }

    fn names_and_types(self, filter: any, include_hidden: bool) -> list[(str, list[str])] {
        var by_topic: dict[str, list[str]] = {}
        for e in self.context.domain.snapshot()["endpoints"].values() {
            if not filter(e) { continue }
            if not include_hidden and is_hidden(e["topic"]) { continue }
            let types = by_topic.get(e["topic"]) ?? []
            if not types.contains(e["type"]) { types.push(e["type"]) }
            by_topic[e["topic"]] = types
        }
        var out: list[(str, list[str])] = []
        for t in sorted(by_topic.keys()) { out.push((t, sorted(by_topic[t]))) }
        return out
    }

    #: `(topic, [types])` for every topic, sorted; hidden topics only with `include_hidden_topics`.
    pub fn get_topic_names_and_types(self, include_hidden_topics: bool = false) -> list[(str, list[str])] {
        return self.names_and_types(|e| true, include_hidden_topics)
    }

    #: Topics the node `node_name` in `node_namespace` publishes.
    pub fn get_publisher_names_and_types_by_node(self, node_name: str, node_namespace: str, include_hidden: bool = false) -> list[(str, list[str])] {
        return self.names_and_types(|e| e["kind"] == "pub" and e["node_name"] == node_name and e["node_ns"] == node_namespace, include_hidden)
    }

    #: Topics the node `node_name` in `node_namespace` subscribes to.
    pub fn get_subscriber_names_and_types_by_node(self, node_name: str, node_namespace: str, include_hidden: bool = false) -> list[(str, list[str])] {
        return self.names_and_types(|e| e["kind"] == "sub" and e["node_name"] == node_name and e["node_ns"] == node_namespace, include_hidden)
    }

    #: Services arrive in phase 1e; until then the list is empty.
    pub fn get_service_names_and_types(self) -> list[(str, list[str])] { return [] }

    #: Services by node (empty until phase 1e).
    pub fn get_service_names_and_types_by_node(self, node_name: str, node_namespace: str) -> list[(str, list[str])] { return [] }

    #: Clients by node (empty until phase 1e).
    pub fn get_client_names_and_types_by_node(self, node_name: str, node_namespace: str) -> list[(str, list[str])] { return [] }

    #: How many publishers `topic` (expanded for this node) has.
    pub fn count_publishers(self, topic: str) -> int {
        return endpoints_on(self.context.domain.snapshot(), self.resolve_topic_name(topic), "pub").len()
    }

    #: How many subscriptions `topic` has.
    pub fn count_subscribers(self, topic: str) -> int {
        return endpoints_on(self.context.domain.snapshot(), self.resolve_topic_name(topic), "sub").len()
    }

    #: Endpoint info of every publisher on `topic`.
    pub fn get_publishers_info_by_topic(self, topic: str) -> list[TopicEndpointInfo] {
        return endpoints_on(self.context.domain.snapshot(), self.resolve_topic_name(topic), "pub").map(|e| endpoint_info(e))
    }

    #: Endpoint info of every subscription on `topic`.
    pub fn get_subscriptions_info_by_topic(self, topic: str) -> list[TopicEndpointInfo] {
        return endpoints_on(self.context.domain.snapshot(), self.resolve_topic_name(topic), "sub").map(|e| endpoint_info(e))
    }

    #: The graph version; pass it to `wait_for_graph_change`.
    pub fn get_graph_event(self) -> int { return self.context.domain.version.load() }

    #: Wait until the graph changes after `event` (default: now), up to `timeout` (Duration or
    #: seconds; null waits forever). Returns whether it changed. Blocks this isolate.
    pub fn wait_for_graph_change(self, event: int? = null, timeout: any = null) -> bool {
        let seen = event ?? self.context.domain.version.load()
        let t = if timeout == null { -1 } else { to_ns(timeout) }
        return self.context.domain.wait_for_change(seen, t)
    }

    fn __repr__(self) -> str { return f"Node({self.get_fully_qualified_name()})" }
}
