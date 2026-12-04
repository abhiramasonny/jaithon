#: The ROS node: names and remapping, publishers, subscriptions, timers, guard conditions, callback
#: groups, the minimal parameter API, graph queries, its logger and `/rosout`, and sim time.
from .names import validate_node_name, validate_namespace, node_fqn, expand_topic_name, remap_node, remap_topic
from .names import parse_ros_args, is_hidden, RemapRule, RosArgs
from .qos import QoS
from .time import Clock, ClockType, Duration, Time, Rate, to_ns
from .graph import endpoints_on, endpoint_info, make_gid, TopicEndpointInfo
from .runtime import Context, Runtime, default_context
from .log import Logger, Severity, level_number, set_rosout_hook
from .filter import ContentFilter
from .endpoint import Publisher, Subscription, PublisherEventCallbacks, SubscriptionEventCallbacks, TypeAdapter
from .entities import Timer, GuardCondition, CallbackGroup, CallbackGroupType
from .service import Service, Client, service_of_topic, service_type_of
from .params import Parameter, ParameterType, ParameterDescriptor, SetParametersResult, ParameterStore, ParameterCallbackHandle
from .params import load_params_file, overrides_for, dump_params
from .param_services import ParameterService, TypeDescriptionService, LoggerService
from .qos_overrides import QosOverridingOptions, declare_qos_overrides
from .registry import lookup
from .topic_stats import TopicStatisticsOptions, TopicStatisticsState, SubscriptionStatistics
from jairos.msg.rcl_interfaces import Log, ParameterEvent, ListParametersResult
from jairos.msg.rosgraph_msgs import Clock as ClockMsg

#: What component containers pass to a node class: extra command-line arguments, parameter
#: overrides and the context. `Node.init(name, options: opts)` applies them.
pub class NodeOptions {
    pub var cli_args: list[str]
    pub var parameter_overrides: dict[str, any]
    pub var context: Context?
    pub var use_global_arguments: bool
    pub var use_intra_process_comms: bool
    pub var start_parameter_services: bool
    pub var enable_rosout: bool
    #: Collect topic statistics on subscriptions that leave it to the node (rclcpp's default: off).
    pub var enable_topic_statistics: bool
    #: QoS of the `/clock` subscription under `use_sim_time` (default `QoS.clock()`).
    pub var clock_qos: QoS?
    #: Apply `/clock` while the node's own callbacks are not running (see `Node.init`).
    pub var use_clock_thread: bool

    pub fn init(
        self,
        cli_args: list[str] = [],
        parameter_overrides: dict[str, any] = {},
        context: Context? = null,
        use_global_arguments: bool = true,
        use_intra_process_comms: bool = true,
        start_parameter_services: bool = true,
        enable_rosout: bool = true,
        enable_topic_statistics: bool = false,
        clock_qos: QoS? = null,
        use_clock_thread: bool = true
    ) {
        self.clock_qos = clock_qos
        self.use_clock_thread = use_clock_thread
        self.cli_args = cli_args
        self.parameter_overrides = parameter_overrides
        self.context = context
        self.use_global_arguments = use_global_arguments
        self.use_intra_process_comms = use_intra_process_comms
        self.start_parameter_services = start_parameter_services
        self.enable_rosout = enable_rosout
        self.enable_topic_statistics = enable_topic_statistics
    }
}

var _scoped_options: NodeOptions? = null

fn _feed_clock(rt: any, sub: any, clock: Clock) -> void {
    rt.pump()
    loop {
        let m = sub.take()
        if m == null { return }
        clock.set_ros_time_override(m.clock.sec * 1_000_000_000 + m.clock.nanosec)
    }
}

#: Run `build()` so that the first node it constructs takes `options`, even when its class does not
#: pass options on. Component containers build components this way.
pub fn with_node_options(options: NodeOptions, build: any) -> any {
    let saved = _scoped_options
    _scoped_options = options
    try {
        return build()
    } finally {
        _scoped_options = saved
    }
}

fn _take_scoped_options() -> NodeOptions? {
    let o = _scoped_options
    _scoped_options = null
    return o
}

fn _file_overrides(args: RosArgs, fqn: str, into: dict[str, any]) -> void {
    for path in args.params_files {
        for (k, v) in overrides_for(load_params_file(path), fqn).items() { into[k] = v }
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
    #: The node's parameters; the parameter methods below delegate to it.
    pub var parameters: ParameterStore
    pub var parameter_events: any
    var publishers: list[any]
    var subscriptions: list[any]
    var timers: list[Timer]
    var guards: list[GuardCondition]
    pub var rosout: any
    var clock_sub: any
    #: QoS of the `/clock` subscription under `use_sim_time`.
    pub var clock_qos: QoS
    #: With sim time, `/clock` samples are applied whenever this node's clock is read or slept on,
    #: so a callback blocked in `clock.sleep_for` still sees time move (rclcpp's clock thread; the
    #: executor applies them too). Off: only the executor applies them.
    pub var use_clock_thread: bool
    pub var destroyed: bool
    #: Services, clients and other composite entities, destroyed with the node.
    pub var owned: list[any]
    #: Whether subscriptions collect topic statistics unless told otherwise.
    pub var enable_topic_statistics: bool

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
        enable_logger_service: bool = false,
        start_parameter_event_publisher: bool = true,
        start_type_description_service: bool = true,
        options: NodeOptions? = null,
        enable_topic_statistics: bool = false,
        clock_qos: QoS? = null,
        use_clock_thread: bool = true
    ) {
        var extra_args = cli_args
        var extra_overrides = parameter_overrides
        var use_global = use_global_arguments
        var with_rosout = enable_rosout
        var with_services = start_parameter_services
        var with_stats = enable_topic_statistics
        var clock_q = clock_qos
        var clock_thread = use_clock_thread
        var given_ctx = context
        let scoped = _take_scoped_options()
        let opts = options ?? scoped
        if opts != null {
            extra_args = opts.cli_args + cli_args
            var merged: dict[str, any] = {}
            for (k, v) in opts.parameter_overrides.items() { merged[k] = v }
            for (k, v) in parameter_overrides.items() { merged[k] = v }
            extra_overrides = merged
            use_global = use_global and opts.use_global_arguments
            with_rosout = enable_rosout and opts.enable_rosout
            with_services = start_parameter_services and opts.start_parameter_services
            with_stats = enable_topic_statistics or opts.enable_topic_statistics
            clock_q = clock_qos ?? opts.clock_qos
            clock_thread = use_clock_thread and opts.use_clock_thread
            given_ctx = context ?? opts.context
        }
        let ctx = given_ctx ?? default_context()
        let rt = ctx.runtime()
        rt.check_ok()
        self.rt = rt
        self.context = ctx
        self.id = ctx.domain.next_id()
        validate_node_name(name)
        var ns = if namespace == "" { "/" } else { namespace }
        if not ns.starts_with("/") { ns = "/" + ns }
        validate_namespace(ns)
        let local = parse_ros_args(["--ros-args"] + extra_args.filter(|a| a != "--ros-args"))
        var rules: list[RemapRule] = local.remaps
        if use_global { rules = rules + ctx.args.remaps }
        let (new_name, new_ns) = remap_node(rules, name, ns)
        self.name = new_name
        self.ns = new_ns
        self.rules = rules
        let logger_name = if new_ns == "/" {
            new_name
        } else {
            new_ns.slice(1, new_ns.len()).replace("/", ".") + "." + new_name
        }
        self.logger = Logger(logger_name)
        self.clock = Clock(clock_type, ctx.domain.time)
        self.default_group = CallbackGroup()
        self.groups = [self.default_group]
        self.executor = null
        self.parameter_events = null
        self.publishers = []
        self.subscriptions = []
        self.timers = []
        self.guards = []
        self.rosout = null
        self.clock_sub = null
        self.clock_qos = clock_q ?? QoS.clock()
        self.use_clock_thread = clock_thread
        self.destroyed = false
        self.owned = []
        self.enable_topic_statistics = with_stats
        var overrides: dict[str, any] = {}
        let fqn = node_fqn(new_name, new_ns)
        let sources = if use_global { [ctx.args, local] } else { [local] }
        for args in sources {
            _file_overrides(args, fqn, overrides)
            for p in args.params {
                if p[0] == null or p[0] == name or p[0] == new_name or p[0] == fqn {
                    overrides[p[1]] = p[2]
                }
            }
        }
        for (k, v) in extra_overrides.items() { overrides[k] = v }
        self.parameters = ParameterStore(fqn, overrides, allow_undeclared_parameters)
        let g = ctx.domain.snapshot()
        for n in g["nodes"].values() {
            if n["name"] == new_name and n["ns"] == new_ns and not (n.get("remote") ?? false) {
                self.logger.warn(
                    f"a node named {fqn} already exists in this process; names should be unique"
                )
            }
        }
        ctx.domain.check_open(f"node {fqn}")
        let me = self.id
        let isolate_rid = rt.rid
        let enclave = ctx.args.enclave ?? "/"
        ctx.domain.hold()
        try {
            self.build(
                ctx,
                rt,
                me,
                new_name,
                new_ns,
                isolate_rid,
                enclave,
                logger_name,
                with_rosout,
                start_parameter_event_publisher,
                with_services,
                start_type_description_service,
                enable_logger_service
            )
        } finally {
            ctx.domain.release()
        }
        self.parameters.listener = self.on_parameters_changed
        if automatically_declare_parameters_from_overrides {
            for (k, v) in overrides.items() { self.declare_parameter(k, v) }
        }
        if not self.parameters.has("use_sim_time") { self.declare_parameter("use_sim_time", false) }
        if not self.parameters.has("start_type_description_service") {
            self.declare_parameter(
                "start_type_description_service",
                start_type_description_service,
                ParameterDescriptor(read_only: true)
            )
        }
    }

    fn build(
        self,
        ctx: Context,
        rt: any,
        me: int,
        new_name: str,
        new_ns: str,
        isolate_rid: int,
        enclave: str,
        logger_name: str,
        with_rosout: bool,
        start_parameter_event_publisher: bool,
        with_services: bool,
        start_type_description_service: bool,
        enable_logger_service: bool
    ) -> void {
        ctx.domain.update(fn(gr: dict[str, any]) -> any {
            gr["nodes"][me] = {"name": new_name, "ns": new_ns, "rid": isolate_rid, "enclave": enclave}
            return null
        })
        rt.nodes.push(self)
        if with_rosout and ctx.args.rosout_logs {
            self.rosout = Publisher[Log](
                self,
                Log,
                "/rosout",
                QoS.rosout(),
                PublisherEventCallbacks()
            )
            set_rosout_hook(logger_name, fn(severity: Severity, lname: str, text: str, file: str, function: str, line: int, stamp: int) -> void {
                let r = self.rosout
                if r != null and not self.destroyed {
                    let t = Time(nanoseconds: stamp)
                    r.publish(Log(t.to_msg(), level_number(severity), lname, text, file, function, line))
                }
            })
        }
        if start_parameter_event_publisher {
            let pe_qos = declare_qos_overrides(
                self,
                "/parameter_events",
                "publisher",
                QoS.parameter_events(),
                QosOverridingOptions.with_default_policies()
            )
            self.parameter_events = Publisher[ParameterEvent](
                self,
                ParameterEvent,
                "/parameter_events",
                pe_qos,
                PublisherEventCallbacks()
            )
        }
        if with_services { self.own(ParameterService(self)) }
        let override = self.parameters.overrides.get("start_type_description_service")
        let describe = if override is bool { override } else { start_type_description_service }
        if describe { self.own(TypeDescriptionService(self)) }
        if enable_logger_service { self.own(LoggerService(self)) }
    }

    #: A node that runs its own loop (the controller manager's real-time loop) spins `executor` from it
    #: and returns true; `ros.App` isolates call this before falling back to `executor.spin()`.
    pub fn spin_driver(self, executor: any) -> bool { return false }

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
        if self.destroyed {
            throw RuntimeError(f"node {self.get_fully_qualified_name()} was destroyed")
        }
        self.rt.check_ok()
    }

    fn overridden(self, topic: str, kind: str, qos: QoS, options: QosOverridingOptions?) -> QoS {
        if options == null { return qos }
        return declare_qos_overrides(self, self.resolve_qos_name(topic, qos), kind, qos, options)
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
        adapter: TypeAdapter? = null,
        qos_overriding_options: QosOverridingOptions? = null,
        on_incompatible_type: any = null
    ) -> Publisher[any] {
        self.check_alive()
        let q = self.overridden(
            topic,
            "publisher",
            _depth_or_qos(qos, QoS(10)),
            qos_overriding_options
        )
        let cbs = event_callbacks ?? PublisherEventCallbacks(on_deadline_missed, on_liveliness_lost, on_incompatible_qos, on_matched, on_incompatible_type)
        let p = Publisher[any](self, msg_type, self.resolve_qos_name(topic, q), q, cbs, adapter)
        self.publishers.push(p)
        self.rt.structure += 1
        self.default_group.add(p)
        return p
    }

    #: rclpy's `create_publisher(msg_type, topic, qos_profile)`.
    pub fn create_publisher(
        self,
        msg_type: any,
        topic: str,
        qos_profile: any = null,
        event_callbacks: PublisherEventCallbacks? = null
    ) -> Publisher[any] {
        return self.publisher(msg_type, topic, qos_profile, event_callbacks: event_callbacks)
    }

    #: A publisher from a type name such as `"std_msgs/msg/String"` (the type's module must be imported).
    pub fn create_generic_publisher(
        self,
        type_name: str,
        topic: str,
        qos: any = null
    ) -> Publisher[any] {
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
        event_callbacks: SubscriptionEventCallbacks? = null,
        topic_statistics: TopicStatisticsOptions? = null,
        qos_overriding_options: QosOverridingOptions? = null,
        on_incompatible_type: any = null
    ) -> Subscription[any] {
        self.check_alive()
        let q = self.overridden(
            topic,
            "subscription",
            _depth_or_qos(qos, QoS(10)),
            qos_overriding_options
        )
        let cbs = event_callbacks ?? SubscriptionEventCallbacks(on_deadline_missed, on_liveliness_changed, on_incompatible_qos, on_message_lost, on_matched, on_incompatible_type)
        let g = group ?? self.default_group
        let s = Subscription[any](
            self,
            msg_type,
            self.resolve_qos_name(topic, q),
            callback,
            q,
            cbs,
            with_info,
            raw,
            _as_filter(content_filter),
            ignore_local_publications,
            adapter,
            g
        )
        self.subscriptions.push(s)
        self.rt.structure += 1
        g.add(s)
        let st = topic_statistics ?? TopicStatisticsOptions(TopicStatisticsState.NODE_DEFAULT)
        let on = if st.state == TopicStatisticsState.NODE_DEFAULT {
            self.enable_topic_statistics
        } else {
            st.state == TopicStatisticsState.ENABLE
        }
        if on { s.stats = SubscriptionStatistics(self, st) }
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
        return self.subscribe(
            msg_type,
            topic,
            callback,
            qos_profile,
            raw: raw,
            content_filter: content_filter_options,
            group: callback_group,
            event_callbacks: event_callbacks
        )
    }

    #: A subscription from a type name that delivers `SerializedMessage`s.
    pub fn create_generic_subscription(
        self,
        type_name: str,
        topic: str,
        callback: any,
        qos: any = null
    ) -> Subscription[any] {
        return self.subscribe(lookup(type_name), topic, callback, qos, raw: true)
    }

    #: Call `callback` every `period` (a Duration such as `ros.hz(200)`, or seconds) on the node's
    #: ROS clock, or on `clock`. With `info: true` the callback receives a `TimerInfo`.
    pub fn every(
        self,
        period: any,
        callback: any,
        clock: Clock? = null,
        group: CallbackGroup? = null,
        autostart: bool = true,
        info: bool = false
    ) -> Timer {
        self.check_alive()
        let g = group ?? self.default_group
        let t = Timer(
            self.context.domain.next_id(),
            period,
            callback,
            clock ?? self.clock,
            autostart,
            info,
            g
        )
        self.timers.push(t)
        self.rt.structure += 1
        g.add(t)
        return t
    }

    #: rclpy's `create_timer(timer_period_sec, callback)`, on the node's ROS clock.
    pub fn create_timer(
        self,
        timer_period_sec: any,
        callback: any,
        callback_group: CallbackGroup? = null,
        clock: Clock? = null,
        autostart: bool = true
    ) -> Timer {
        return self.every(timer_period_sec, callback, clock, callback_group, autostart)
    }

    #: rclcpp's `create_wall_timer`: a timer on the steady clock.
    pub fn create_wall_timer(
        self,
        period: any,
        callback: any,
        callback_group: CallbackGroup? = null
    ) -> Timer {
        return self.every(
            period,
            callback,
            Clock(ClockType.STEADY_TIME, self.context.domain.time),
            callback_group
        )
    }

    #: A `Rate` on the node's clock.
    pub fn create_rate(self, frequency: float) -> Rate { return Rate(frequency, self.clock) }

    #: A guard condition whose trigger runs `callback` from the executor.
    pub fn create_guard_condition(
        self,
        callback: any = null,
        group: CallbackGroup? = null
    ) -> GuardCondition {
        let g = group ?? self.default_group
        let gc = GuardCondition(self.rt, self.context.domain.next_id(), callback, g)
        self.guards.push(gc)
        self.rt.structure += 1
        g.add(gc)
        return gc
    }

    #: A new callback group of this node.
    pub fn create_callback_group(
        self,
        group_type: CallbackGroupType = CallbackGroupType.MUTUALLY_EXCLUSIVE,
        automatically_add_to_executor_with_node: bool = true
    ) -> CallbackGroup {
        let g = CallbackGroup(group_type, automatically_add_to_executor_with_node)
        self.groups.push(g)
        self.rt.structure += 1
        return g
    }

    #: Every callback group of this node.
    pub fn callback_groups(self) -> list[CallbackGroup] { return self.groups }

    #: Serve `srv_type` on `name` (expanded and remapped like a topic). `callback(request,
    #: response)` returns the response or a `Future` of it; see `Service` for `with_header` and
    #: `deferred`. `qos` defaults to the services profile.
    pub fn service(
        self,
        srv_type: any,
        name: str,
        callback: any,
        qos: any = null,
        group: CallbackGroup? = null,
        with_header: bool = false,
        deferred: bool = false
    ) -> Service {
        self.check_alive()
        let s = Service(
            self,
            srv_type,
            self.resolve_topic_name(name),
            callback,
            _depth_or_qos(qos, QoS.services()),
            group ?? self.default_group,
            with_header,
            deferred
        )
        self.owned.push(s)
        return s
    }

    #: rclpy's `create_service(srv_type, srv_name, callback, qos_profile, callback_group)`.
    pub fn create_service(
        self,
        srv_type: any,
        srv_name: str,
        callback: any,
        qos_profile: any = null,
        callback_group: CallbackGroup? = null
    ) -> Service {
        return self.service(srv_type, srv_name, callback, qos_profile, callback_group)
    }

    #: A client of service `name` of type `srv_type`.
    pub fn client(
        self,
        srv_type: any,
        name: str,
        qos: any = null,
        group: CallbackGroup? = null
    ) -> Client {
        self.check_alive()
        let c = Client(
            self,
            srv_type,
            self.resolve_topic_name(name),
            _depth_or_qos(qos, QoS.services()),
            group ?? self.default_group
        )
        self.owned.push(c)
        return c
    }

    #: rclpy's `create_client(srv_type, srv_name, qos_profile, callback_group)`.
    pub fn create_client(
        self,
        srv_type: any,
        srv_name: str,
        qos_profile: any = null,
        callback_group: CallbackGroup? = null
    ) -> Client {
        return self.client(srv_type, srv_name, qos_profile, callback_group)
    }

    #: rclcpp's `create_generic_client`: a client from a type name such as
    #: `"example_interfaces/srv/AddTwoInts"` (the type's module must be imported).
    pub fn create_generic_client(self, type_name: str, srv_name: str, qos: any = null) -> Client {
        return self.client(lookup(type_name), srv_name, qos)
    }

    #: A service from a type name, like `create_generic_client`.
    pub fn create_generic_service(
        self,
        type_name: str,
        srv_name: str,
        callback: any,
        qos: any = null
    ) -> Service {
        return self.service(lookup(type_name), srv_name, callback, qos)
    }

    #: Remove a service, client or other owned entity.
    pub fn destroy_owned(self, entity: any) -> void {
        entity.destroy()
        self.owned = self.owned.filter(|x| id(x) != id(entity))
    }

    #: Remove a service.
    pub fn destroy_service(self, s: Service) -> void { self.destroy_owned(s) }

    #: Remove a client.
    pub fn destroy_client(self, c: Client) -> void { self.destroy_owned(c) }

    #: Keep `entity` (anything with `destroy()`) alive with the node and destroy it with the node.
    pub fn own(self, entity: any) -> void { self.owned.push(entity) }

    #: Add a custom `Waitable` to `group` (default: the node's default group); executors run it
    #: after timers, subscriptions, guard conditions and QoS events.
    pub fn add_waitable(self, w: any, group: CallbackGroup? = null) -> void {
        w.attach(self.rt)
        let g = group ?? self.default_group
        g.add(w)
        self.rt.structure += 1
    }

    #: Remove a waitable added with `add_waitable`.
    pub fn remove_waitable(self, w: any) -> void {
        for g in self.groups { g.remove(w) }
        self.rt.structure += 1
    }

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
        if self.parameter_events != null { self.parameter_events.destroy() }
        for t in self.timers { t.cancel() }
        for gc in self.guards { gc.destroy() }
        for o in self.owned { o.destroy() }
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

    #: Declare a parameter. `value` is the default, a `ParameterType` (typed, no default) or null
    #: (dynamically typed). An override from a parameter file, `-p` or `parameter_overrides` wins
    #: unless `ignore_override`. `descriptor` is a `ParameterDescriptor` or an
    #: `rcl_interfaces/ParameterDescriptor`. Returns the parameter.
    pub fn declare_parameter(
        self,
        name: str,
        value: any = null,
        descriptor: any = null,
        ignore_override: bool = false
    ) -> Parameter {
        return self.parameters.declare(name, value, descriptor, ignore_override)
    }

    #: Declare several `(name, value)` or `(name, value, descriptor)` entries under `namespace.`.
    pub fn declare_parameters(
        self,
        namespace: str,
        parameters: list[any],
        ignore_override: bool = false
    ) -> list[Parameter] {
        let prefix = if namespace == "" { "" } else { namespace + "." }
        return parameters.map(|p| self.declare_parameter(prefix + p[0], p[1], if p.len() > 2 {
            p[2]
        } else {
            null
        }, ignore_override))
    }

    #: The value of parameter `name`, declaring it with `default` first if needed. `desc`, `range`
    #: (from, to), `step` and `read_only` describe it.
    pub fn param(
        self,
        name: str,
        default: any,
        desc: str = "",
        range: any = null,
        read_only: bool = false,
        step: any = null
    ) -> any {
        if not self.parameters.has(name) {
            self.declare_parameter(
                name,
                default,
                ParameterDescriptor(desc, read_only, false, range, step)
            )
        }
        return self.parameters.get(name).value
    }

    #: Is `name` declared?
    pub fn has_parameter(self, name: str) -> bool { return self.parameters.has(name) }

    #: The parameter `name`; raises `ParameterNotDeclaredError` unless undeclared parameters are allowed.
    pub fn get_parameter(self, name: str) -> Parameter { return self.parameters.get(name) }

    #: The parameter `name`, or `alternative` when it is not declared.
    pub fn get_parameter_or(self, name: str, alternative: Parameter) -> Parameter {
        if self.parameters.has(name) { return self.parameters.get(name) }
        return alternative
    }

    #: Several parameters by name.
    pub fn get_parameters(self, names: list[str]) -> list[Parameter] {
        return names.map(|n| self.parameters.get(n))
    }

    #: rclpy's `get_parameters_by_prefix`: parameters under `prefix.`, keyed by the rest of the name.
    pub fn get_parameters_by_prefix(self, prefix: str) -> dict[str, Parameter] {
        return self.parameters.by_prefix(prefix)
    }

    #: Names under `prefixes` at most `depth` levels down (0: any), as an
    #: `rcl_interfaces/ListParametersResult` with `names` and `prefixes`.
    pub fn list_parameters(self, prefixes: list[str] = [], depth: int = 0) -> ListParametersResult {
        let (names, found) = self.parameters.list(prefixes, depth)
        return ListParametersResult(names, found)
    }

    #: Remove a declared parameter (dynamically typed and not read-only).
    pub fn undeclare_parameter(self, name: str) -> void { self.parameters.undeclare(name) }

    #: Set each parameter on its own after the pre-set, on-set, type, range and read-only checks.
    #: Undeclared names raise `ParameterNotDeclaredError` unless undeclared parameters are allowed.
    pub fn set_parameters(self, parameters: list[Parameter]) -> list[SetParametersResult] {
        return self.parameters.set(parameters)
    }

    #: Set all of `parameters` or none of them.
    pub fn set_parameters_atomically(self, parameters: list[Parameter]) -> SetParametersResult {
        return self.parameters.set_atomically(parameters)
    }

    #: The descriptor of `name`.
    pub fn describe_parameter(self, name: str) -> ParameterDescriptor {
        return self.parameters.describe(name)
    }

    #: The descriptors of `names`.
    pub fn describe_parameters(self, names: list[str]) -> list[ParameterDescriptor] {
        return names.map(|n| self.parameters.describe(n))
    }

    #: The current types of `names`.
    pub fn get_parameter_types(self, names: list[str]) -> list[ParameterType] {
        return names.map(|n| self.parameters.type_of(n))
    }

    #: Register `callback(parameters) -> SetParametersResult` to validate changes; the most recently
    #: added runs first. Returns a handle for `remove_on_set_parameters_callback`.
    pub fn add_on_set_parameters_callback(self, callback: any) -> ParameterCallbackHandle {
        self.parameters.on_set = [callback] + self.parameters.on_set
        return ParameterCallbackHandle(callback)
    }

    #: Unregister an on-set callback.
    pub fn remove_on_set_parameters_callback(self, handle: ParameterCallbackHandle) -> void {
        self.parameters.on_set = self.parameters.on_set.filter(|c| id(c) != id(handle.callback))
    }

    #: Register `callback(parameters) -> parameters`, which may change the list before validation.
    pub fn add_pre_set_parameters_callback(self, callback: any) -> ParameterCallbackHandle {
        self.parameters.pre_set.push(callback)
        return ParameterCallbackHandle(callback)
    }

    #: Unregister a pre-set callback.
    pub fn remove_pre_set_parameters_callback(self, handle: ParameterCallbackHandle) -> void {
        self.parameters.pre_set = self.parameters.pre_set.filter(|c| id(c) != id(handle.callback))
    }

    #: Register `callback(parameters)`, run after a change is committed.
    pub fn add_post_set_parameters_callback(self, callback: any) -> ParameterCallbackHandle {
        self.parameters.post_set.push(callback)
        return ParameterCallbackHandle(callback)
    }

    #: Unregister a post-set callback.
    pub fn remove_post_set_parameters_callback(self, handle: ParameterCallbackHandle) -> void {
        self.parameters.post_set = self.parameters.post_set.filter(|c| id(c) != id(handle.callback))
    }

    #: The node's parameters as parameter file YAML (`ros2 param dump`).
    pub fn dump_parameters(self) -> str {
        return dump_params(self.get_fully_qualified_name(), self.parameters.as_tree())
    }

    #: Set the parameters a YAML parameter file gives this node (`ros2 param load`).
    pub fn load_parameters(self, path: str) -> list[SetParametersResult] {
        var params: list[Parameter] = []
        for (k, v) in overrides_for(load_params_file(path), self.get_fully_qualified_name()).items() {
            params.push(Parameter(k, v))
        }
        return self.set_parameters(params)
    }

    #: Publish `/parameter_events` and follow `use_sim_time` (the parameter store's listener).
    pub fn on_parameters_changed(
        self,
        new_: list[Parameter],
        changed: list[Parameter],
        deleted: list[Parameter]
    ) -> void {
        for p in new_ + changed {
            if p.name == "use_sim_time" { self.apply_sim_time(p.value == true) }
        }
        let pe = self.parameter_events
        if pe != null and not self.destroyed {
            pe.publish(
                ParameterEvent(
                    self.clock.now().to_msg(),
                    self.get_fully_qualified_name(),
                    new_.map(|p| p.to_parameter_msg()),
                    changed.map(|p| p.to_parameter_msg()),
                    deleted.map(|p| p.to_parameter_msg())
                )
            )
        }
    }

    fn apply_sim_time(self, on: bool) -> void {
        if self.clock.clock_type != ClockType.ROS_TIME { return }
        if on and self.clock_sub == null {
            self.clock.set_ros_time_override(0)
            self.clock.set_ros_time_override_enabled(true)
            let sub = self.subscribe(
                ClockMsg,
                "/clock",
                |m| self.clock.set_ros_time_override(m.clock.sec * 1_000_000_000 + m.clock.nanosec),
                qos: self.clock_qos
            )
            self.clock_sub = sub
            if self.use_clock_thread {
                self.clock.feeder = fn() -> void { _feed_clock(self.rt, sub, self.clock) }
            }
        } elif not on and self.clock_sub != null {
            self.clock.feeder = null
            self.destroy_subscription(self.clock_sub)
            self.clock_sub = null
            self.clock.set_ros_time_override_enabled(false)
        }
    }

    #: Names of every node in the graph.
    pub fn get_node_names(self) -> list[str] {
        return self.get_node_names_and_namespaces().map(|p| p[0])
    }

    #: `(name, namespace)` of every node, sorted.
    pub fn get_node_names_and_namespaces(self) -> list[(str, str)] {
        var out: list[(str, str)] = []
        for n in self.context.domain.snapshot()["nodes"].values() { out.push((n["name"], n["ns"])) }
        return sorted(out, |p| p[1] + "/" + p[0])
    }

    #: `(name, namespace, enclave)` of every node.
    pub fn get_node_names_and_namespaces_with_enclaves(self) -> list[(str, str, str)] {
        var out: list[(str, str, str)] = []
        for n in self.context.domain.snapshot()["nodes"].values() {
            out.push((n["name"], n["ns"], n["enclave"]))
        }
        return sorted(out, |p| p[1] + "/" + p[0])
    }

    fn names_and_types(self, filter: any, include_hidden: bool) -> list[(str, list[str])] {
        var by_topic: dict[str, list[str]] = {}
        for e in self.context.domain.snapshot()["endpoints"].values() {
            if not e["topic"].starts_with("/") or not filter(e) { continue }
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
    pub fn get_topic_names_and_types(
        self,
        include_hidden_topics: bool = false
    ) -> list[(str, list[str])] {
        return self.names_and_types(|e| true, include_hidden_topics)
    }

    #: Topics the node `node_name` in `node_namespace` publishes.
    pub fn get_publisher_names_and_types_by_node(
        self,
        node_name: str,
        node_namespace: str,
        include_hidden: bool = false
    ) -> list[(str, list[str])] {
        return self.names_and_types(
            |e| e["kind"] == "pub" and e["node_name"] == node_name and e["node_ns"] == node_namespace,
            include_hidden
        )
    }

    #: Topics the node `node_name` in `node_namespace` subscribes to.
    pub fn get_subscriber_names_and_types_by_node(
        self,
        node_name: str,
        node_namespace: str,
        include_hidden: bool = false
    ) -> list[(str, list[str])] {
        return self.names_and_types(
            |e| e["kind"] == "sub" and e["node_name"] == node_name and e["node_ns"] == node_namespace,
            include_hidden
        )
    }

    fn services_where(self, kind: str, filter: any) -> list[(str, list[str])] {
        var by_name: dict[str, list[str]] = {}
        for e in self.context.domain.snapshot()["endpoints"].values() {
            if e["kind"] != kind or not filter(e) { continue }
            let name = service_of_topic(e["topic"])
            if name == null { continue }
            let types = by_name.get(name) ?? []
            let t = service_type_of(e["type"])
            if not types.contains(t) { types.push(t) }
            by_name[name] = types
        }
        var out: list[(str, list[str])] = []
        for n in sorted(by_name.keys()) { out.push((n, sorted(by_name[n]))) }
        return out
    }

    #: `(service, [types])` for every service with a server, sorted.
    pub fn get_service_names_and_types(self) -> list[(str, list[str])] {
        return self.services_where("sub", |e| true)
    }

    #: Services the node `node_name` in `node_namespace` serves.
    pub fn get_service_names_and_types_by_node(
        self,
        node_name: str,
        node_namespace: str
    ) -> list[(str, list[str])] {
        return self.services_where(
            "sub",
            |e| e["node_name"] == node_name and e["node_ns"] == node_namespace
        )
    }

    #: Services the node `node_name` in `node_namespace` has clients for.
    pub fn get_client_names_and_types_by_node(
        self,
        node_name: str,
        node_namespace: str
    ) -> list[(str, list[str])] {
        return self.services_where(
            "pub",
            |e| e["node_name"] == node_name and e["node_ns"] == node_namespace
        )
    }

    #: How many servers `service` (expanded for this node) has.
    pub fn count_services(self, service: str) -> int {
        return endpoints_on(self.context.domain.snapshot(), "rq" + self.resolve_topic_name(service) + "Request", "sub").len()
    }

    #: How many clients `service` has.
    pub fn count_clients(self, service: str) -> int {
        return endpoints_on(self.context.domain.snapshot(), "rq" + self.resolve_topic_name(service) + "Request", "pub").len()
    }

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
        return endpoints_on(self.context.domain.snapshot(), self.resolve_topic_name(topic), "pub").map(
            |e| endpoint_info(e)
        )
    }

    #: Endpoint info of every subscription on `topic`.
    pub fn get_subscriptions_info_by_topic(self, topic: str) -> list[TopicEndpointInfo] {
        return endpoints_on(self.context.domain.snapshot(), self.resolve_topic_name(topic), "sub").map(
            |e| endpoint_info(e)
        )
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
