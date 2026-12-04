#: Parameters: descriptors, ranges with steps, typed errors, the callback stages, atomic sets,
#: listing, YAML files with wildcards, the parameter services, events, the event handler and the
#: parameter clients.
import jairos as ros
from jairos import Context, Node, TimeSource, SingleThreadedExecutor, MultiThreadedExecutor
from jairos import Parameter, ParameterType, ParameterDescriptor, SetParametersResult
from jairos import ParameterNotDeclaredError, ParameterAlreadyDeclaredError, InvalidParameterValueError, InvalidParameterTypeError
from jairos import ParameterImmutableError, ParameterUninitializedError, ParameterFileError, YamlError
from jairos import AsyncParametersClient, SyncParametersClient, ParameterEventHandler, SyncCallError
from jairos.msg.rcl_interfaces import ParameterEvent, FloatingPointRange, IntegerRange, GetParameters, SetLoggerLevels, LoggerLevel
from jairos.msg.type_description_interfaces import GetTypeDescription
from jairos.msg.std_msgs import String
from std.io import write_file
from std.os import pid
from std.time import monotonic_ns
from std.test import assert_eq, assert_true, assert_false, assert_throws

fn fresh(args: list[str] = []) -> Context {
    return Context(args: args, time: TimeSource.manual_at())
}

fn quiet(ctx: Context, name: str, namespace: str = "") -> Node {
    return Node(name, namespace: namespace, context: ctx, enable_rosout: false)
}

fn scratch(name: str, text: str) -> str {
    let path = f"/tmp/jairos_test_{pid()}_{name}"
    write_file(path, text)
    return path
}

fn test_declare_with_descriptors_and_types() -> void {
    let ctx = fresh()
    let n = quiet(ctx, "decl")
    let p = n.declare_parameter(
        "gain",
        0.5,
        ParameterDescriptor(description: "proportional gain", range: (0.0, 10.0), step: 0.5)
    )
    assert_eq(p.type_, ParameterType.DOUBLE)
    let d = n.describe_parameter("gain")
    assert_eq(d.description, "proportional gain")
    assert_eq(d.type_, ParameterType.DOUBLE)
    assert_eq(d.floating_point_range[0].to_value, 10.0)
    assert_eq(d.to_msg().floating_point_range[0].step, 0.5)
    assert_throws(ParameterAlreadyDeclaredError, || n.declare_parameter("gain", 1.0))
    n.declare_parameter("count", ParameterType.INTEGER)
    assert_throws(ParameterUninitializedError, || n.get_parameter("count"))
    assert_eq(
        n.get_parameter_types(["count", "gain"]),
        [ParameterType.NOT_SET, ParameterType.DOUBLE]
    )
    n.declare_parameter("anything")
    assert_true(n.describe_parameter("anything").dynamic_typing)
    assert_true(n.set_parameters([Parameter("anything", "text")])[0].successful)
    assert_true(n.set_parameters([Parameter("anything", 3)])[0].successful)
    assert_eq(n.get_parameter("anything").value, 3)
    n.declare_parameter("names", ["a", "b"])
    assert_eq(n.get_parameter("names").type_, ParameterType.STRING_ARRAY)
    n.declare_parameter("blob", bytes([1, 2]))
    assert_eq(n.get_parameter("blob").get_parameter_value().byte_array_value, bytes([1, 2]))
    assert_throws(InvalidParameterValueError, || n.declare_parameter("", 1))
    assert_throws(InvalidParameterTypeError, || n.declare_parameter("nested", [[1], [2]]))
    ctx.shutdown()
}

fn test_typed_errors_name_both_types() -> void {
    let ctx = fresh()
    let n = quiet(ctx, "typed")
    n.declare_parameter("rate", 10)
    n.declare_parameter("scale", 1.0)
    n.declare_parameter("label", "x")
    let r = n.set_parameters([Parameter("rate", 2.5)])[0]
    assert_false(r.successful)
    assert_true(r.reason.contains("is INTEGER but the new value is DOUBLE"))
    assert_true(r.reason.contains("without a fractional part"))
    assert_true(n.set_parameters([Parameter("scale", 3)])[0].successful)
    assert_eq(n.get_parameter("scale").value, 3.0)
    assert_eq(n.get_parameter("scale").type_, ParameterType.DOUBLE)
    let s = n.set_parameters([Parameter("label", 5)])[0]
    assert_true(s.reason.contains("quote it"))
    assert_throws(ParameterNotDeclaredError, || n.set_parameters([Parameter("nope", 1)]))
    assert_throws(InvalidParameterTypeError, || Parameter("x", "y", ParameterType.INTEGER))
    ctx.shutdown()
}

fn test_ranges_steps_and_read_only() -> void {
    let ctx = fresh()
    let n = quiet(ctx, "ranges")
    n.declare_parameter("ticks", 4, ParameterDescriptor(range: (0, 10), step: 2))
    assert_true(n.set_parameters([Parameter("ticks", 10)])[0].successful)
    assert_true(n.set_parameters([Parameter("ticks", 9)])[0].reason.contains("not on the step 2"))
    assert_true(
        n.set_parameters([Parameter("ticks", 12)])[0].reason.contains("outside its range [0, 10]")
    )
    n.declare_parameter(
        "speed",
        0.2,
        ParameterDescriptor(floating_point_range: [FloatingPointRange(0.0, 1.0, 0.1)])
    )
    assert_true(n.set_parameters([Parameter("speed", 0.3)])[0].successful)
    assert_false(n.set_parameters([Parameter("speed", 0.35)])[0].successful)
    assert_true(n.set_parameters([Parameter("speed", 1.0)])[0].successful)
    n.declare_parameter("frame", "map", ParameterDescriptor(read_only: true))
    assert_true(n.set_parameters([Parameter("frame", "odom")])[0].reason.contains("read-only"))
    assert_throws(ParameterImmutableError, || n.undeclare_parameter("frame"))
    assert_throws(InvalidParameterTypeError, || n.undeclare_parameter("ticks"))
    assert_throws(
        InvalidParameterValueError,
        || n.declare_parameter("bad", 11, ParameterDescriptor(range: (0, 10)))
    )
    assert_throws(
        InvalidParameterValueError,
        || n.declare_parameter("bad_range", "s", ParameterDescriptor(range: (0, 10)))
    )
    ctx.shutdown()
}

fn test_callback_stages_and_atomic_set() -> void {
    let ctx = fresh()
    let n = quiet(ctx, "stages")
    n.declare_parameter("a", 1)
    n.declare_parameter("b", 2)
    var order: list[str] = []
    let pre = n.add_pre_set_parameters_callback(fn(ps: list[Parameter]) -> list[Parameter] {
        order.push("pre")
        var out = ps
        for p in ps {
            if p.name == "a" {
                out = out + [Parameter("b", p.value * 10)]
            }
        }
        return out
    })
    let first = n.add_on_set_parameters_callback(fn(ps: list[Parameter]) -> SetParametersResult {
        order.push("on first")
        return SetParametersResult(true)
    })
    n.add_on_set_parameters_callback(fn(ps: list[Parameter]) -> SetParametersResult {
        order.push("on second")
        for p in ps {
            if p.value is int and p.value < 0 {
                return SetParametersResult(false, "no negatives")
            }
        }
        return SetParametersResult(true)
    })
    n.add_post_set_parameters_callback(fn(ps: list[Parameter]) -> void {
        order.push(f"post {ps.len()}")
    })
    assert_true(n.set_parameters_atomically([Parameter("a", 3)]).successful)
    assert_eq(order, ["pre", "on second", "on first", "post 2"])
    assert_eq(n.get_parameter("b").value, 30)
    let r = n.set_parameters_atomically([Parameter("a", -1)])
    assert_eq(r.reason, "no negatives")
    assert_eq(n.get_parameter("a").value, 3)
    assert_eq(n.get_parameter("b").value, 30)
    n.remove_pre_set_parameters_callback(pre)
    n.remove_on_set_parameters_callback(first)
    order = []
    assert_false(n.set_parameters_atomically([Parameter("a", 4), Parameter("b", "x")]).successful)
    assert_eq(n.get_parameter("a").value, 3)
    assert_eq(order, [])
    let results = n.set_parameters([Parameter("a", 5), Parameter("b", -2)])
    assert_eq(results.map(|x| x.successful), [true, false])
    assert_eq(n.get_parameter("a").value, 5)
    ctx.shutdown()
}

fn test_list_parameters_prefixes_and_depth() -> void {
    let ctx = fresh()
    let n = quiet(ctx, "lister")
    n.declare_parameters("arm", [("speed", 1.0), ("joints.count", 6), ("joints.names", ["a"])])
    n.declare_parameter("base", true)
    let all = n.list_parameters()
    assert_eq(
        all.names.filter(|x| not x.starts_with("qos_overrides.")),
        [
            "arm.joints.count",
            "arm.joints.names",
            "arm.speed",
            "base",
            "start_type_description_service",
            "use_sim_time",
        ]
    )
    assert_eq(all.prefixes.filter(|x| not x.starts_with("qos_overrides.")), ["arm.joints", "arm"])
    assert_eq(
        n.list_parameters(depth: 1).names,
        ["base", "start_type_description_service", "use_sim_time"]
    )
    assert_eq(n.list_parameters(["arm"], 1).names, ["arm.speed"])
    assert_eq(n.list_parameters(["arm"], 0).names.len(), 3)
    assert_eq(n.get_parameters_by_prefix("arm.joints")["count"].value, 6)
    ctx.shutdown()
}

fn test_undeclared_parameters_allowed() -> void {
    let ctx = fresh()
    let n = Node("loose", context: ctx, enable_rosout: false, allow_undeclared_parameters: true)
    assert_eq(n.get_parameter("free").type_, ParameterType.NOT_SET)
    assert_true(n.set_parameters([Parameter("free", 2)])[0].successful)
    assert_true(n.has_parameter("free"))
    assert_true(n.set_parameters([Parameter("free", "now a string")])[0].successful)
    assert_true(n.set_parameters([Parameter("free", null)])[0].successful)
    assert_false(n.has_parameter("free"))
    ctx.shutdown()
}

fn test_params_file_wildcards_and_precedence() -> void {
    let path = scratch(
        "p.yaml",
        "/**:\n  ros__parameters:\n    shared: 1\n    rate: 10\n/robot/*:\n  ros__parameters:\n    zone: \"west\"\nrobot:\n  driver:\n    ros__parameters:\n      rate: 50\n      gains:\n        kp: 2\n        kd: 0.1\n      topics: [a, b]\n      mixed: [1, 2.5]\n"
    )
    let ctx = fresh(["--ros-args", "--params-file", path, "-p", "driver:shared:=7"])
    let n = quiet(ctx, "driver", "/robot")
    assert_eq(n.param("rate", 1), 50)
    assert_eq(n.param("shared", 0), 7)
    assert_eq(n.param("zone", ""), "west")
    assert_eq(n.param("gains.kp", 0.0), 2.0)
    assert_eq(n.param("gains.kd", 0.0), 0.1)
    assert_eq(n.param("topics", ["x"]), ["a", "b"])
    assert_eq(n.param("mixed", [0.0]), [1.0, 2.5])
    let other = quiet(ctx, "other")
    assert_eq(other.param("rate", 1), 10)
    assert_eq(other.param("zone", "none"), "none")
    n.destroy_node()
    let local = Node(
        "driver",
        namespace: "/robot",
        context: ctx,
        enable_rosout: false,
        cli_args: ["-p", "rate:=99"],
        parameter_overrides: {"shared": 8}
    )
    assert_eq(local.param("rate", 1), 99)
    assert_eq(local.param("shared", 0), 8)
    let typed = scratch("typed.yaml", "/**:\n  ros__parameters:\n    rate: 10.5\n")
    let tctx = fresh(["--ros-args", "--params-file", typed])
    var message = ""
    try {
        quiet(tctx, "strict").declare_parameter("rate", 10)
    } catch e: InvalidParameterTypeError {
        message = e.message
    }
    assert_true(message.contains("is INTEGER but the override is DOUBLE (10.5)"))
    ctx.shutdown()
    tctx.shutdown()
}

fn test_bad_params_files_fail_with_location() -> void {
    let bad_yaml = scratch("bad.yaml", "/**:\n  ros__parameters:\n    a: [1, 2\n")
    var message = ""
    try { ros.load_params_file(bad_yaml) } catch e: ParameterFileError { message = e.message }
    assert_true(message.contains("bad.yaml:3"))
    let mixed = scratch("mixed.yaml", "/**:\n  ros__parameters:\n    a: [1, \"x\"]\n")
    try { ros.load_params_file(mixed) } catch e: ParameterFileError { message = e.message }
    assert_true(message.contains("must hold one type"))
    let no_params = scratch("flat.yaml", "talker:\n  rate: 5\n")
    try { ros.load_params_file(no_params) } catch e: ParameterFileError { message = e.message }
    assert_true(message.contains("ros__parameters"))
    assert_throws(ParameterFileError, || ros.load_params_file("/nonexistent/jairos.yaml"))
    assert_true(ros.node_pattern_matches("/**", "/a/b/c"))
    assert_true(ros.node_pattern_matches("/ns/**", "/ns/a/b"))
    assert_false(ros.node_pattern_matches("/ns/**", "/other/a"))
    assert_true(ros.node_pattern_matches("/*/talker", "/x/talker"))
    assert_false(ros.node_pattern_matches("/*/talker", "/talker"))
}

fn test_dump_and_load_round_trip() -> void {
    let ctx = fresh()
    let n = quiet(ctx, "dumper")
    n.declare_parameter("arm.speed", 1.5)
    n.declare_parameter("arm.name", "left: arm")
    n.declare_parameter("flags", [true, false])
    let text = n.dump_parameters()
    assert_true(text.starts_with("/dumper:\n  ros__parameters:\n"))
    let path = scratch("dump.yaml", text.replace("1.5", "2.5"))
    let results = n.load_parameters(path)
    assert_eq(results.filter(|r| not r.successful).len(), 5)
    assert_eq(n.get_parameter("arm.speed").value, 2.5)
    assert_eq(n.get_parameter("arm.name").value, "left: arm")
    ctx.shutdown()
}

fn test_parameter_events_and_handler() -> void {
    let ctx = fresh()
    let watcher = quiet(ctx, "watcher")
    var events: list[ParameterEvent] = []
    watcher.subscribe(
        ParameterEvent,
        "/parameter_events",
        |e| events.push(e),
        qos: ros.QoS.parameter_events()
    )
    let handler = ParameterEventHandler(watcher)
    var seen: list[any] = []
    let h = handler.add_parameter_callback("gain", |p| seen.push(p.value), node_name: "/tuned")
    var all_events = 0
    handler.add_parameter_event_callback(fn(e: ParameterEvent) -> void { all_events += 1 })
    let n = quiet(ctx, "tuned")
    n.declare_parameter("gain", 1.0)
    n.set_parameters([Parameter("gain", 2.0)])
    n.declare_parameter("tmp", null)
    n.set_parameters([Parameter("tmp", 1)])
    n.undeclare_parameter("tmp")
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(watcher)
    ex.spin_all()
    let mine = events.filter(|e| e.node == "/tuned")
    assert_eq(mine[0].new_parameters[0].name, "use_sim_time")
    assert_eq(mine[1].new_parameters[0].name, "start_type_description_service")
    assert_eq(mine[2].new_parameters[0].name, "gain")
    assert_eq(mine[3].changed_parameters[0].value.double_value, 2.0)
    assert_eq(mine[mine.len() - 1].deleted_parameters[0].name, "tmp")
    assert_eq(seen, [1.0, 2.0])
    assert_true(all_events >= mine.len())
    handler.remove_parameter_callback(h)
    n.set_parameters([Parameter("gain", 3.0)])
    ex.spin_all()
    assert_eq(seen, [1.0, 2.0])
    assert_eq(ros.get_parameters_from_event(mine[3])[0].value, 2.0)
    assert_throws(ValueError, || handler.remove_parameter_callback(h))
    ctx.shutdown()
}

fn test_parameter_services_and_async_client() -> void {
    let ctx = fresh()
    let target = quiet(ctx, "target", "/bot")
    target.declare_parameter("speed", 1.0, ParameterDescriptor(range: (0.0, 5.0)))
    target.declare_parameter("mode", "auto")
    target.declare_parameter("nested.depth", 3)
    let user = quiet(ctx, "user", "/bot")
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(target)
    ex.add_node(user)
    let c = AsyncParametersClient(user, "target")
    assert_eq(c.remote_node_name, "/bot/target")
    assert_true(c.wait_for_service(1.0))
    let got = c.get_parameters(["speed", "mode"])
    ex.spin_until_future_complete(got, 1.0)
    assert_eq(got.result().map(|p| p.value), [1.0, "auto"])
    let none = c.get_parameters(["speed", "missing"])
    ex.spin_until_future_complete(none, 1.0)
    assert_eq(none.result(), [])
    let set = c.set_parameters(
        [Parameter("speed", 2.0), Parameter("speed", 9.0), Parameter("missing", 1)]
    )
    ex.spin_until_future_complete(set, 1.0)
    assert_eq(set.result().map(|r| r.successful), [true, false, false])
    assert_true(set.result()[2].reason.contains("not declared"))
    let atomic = c.set_parameters_atomically([Parameter("speed", 3.0), Parameter("mode", 1)])
    ex.spin_until_future_complete(atomic, 1.0)
    assert_false(atomic.result().successful)
    assert_eq(target.get_parameter("speed").value, 2.0)
    let listed = c.list_parameters(["nested"], 0)
    ex.spin_until_future_complete(listed, 1.0)
    assert_eq(listed.result().names, ["nested.depth"])
    let described = c.describe_parameters(["speed"])
    ex.spin_until_future_complete(described, 1.0)
    assert_eq(described.result()[0].floating_point_range[0].to_value, 5.0)
    let types = c.get_parameter_types(["mode", "nope"])
    ex.spin_until_future_complete(types, 1.0)
    assert_eq(types.result(), [ParameterType.STRING, ParameterType.NOT_SET])
    ctx.shutdown()
}

fn test_sync_client_and_guard() -> void {
    let ctx = fresh()
    let target = quiet(ctx, "sync_target")
    target.declare_parameter("limit", 4)
    target.declare_parameter("dyn", 1, ParameterDescriptor(dynamic_typing: true))
    let user = quiet(ctx, "sync_user")
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(target)
    ex.add_node(user)
    let c = SyncParametersClient(user, "/sync_target", timeout_sec: 2.0)
    assert_true(c.wait_for_service(1.0))
    assert_eq(c.get_parameter("limit"), 4)
    assert_eq(c.get_parameter("ghost", "dflt"), "dflt")
    assert_true(c.has_parameter("limit"))
    assert_true(c.set_parameters([Parameter("limit", 6)])[0].successful)
    assert_eq(target.get_parameter("limit").value, 6)
    assert_true(c.delete_parameters(["dyn"])[0].successful)
    assert_false(target.has_parameter("dyn"))
    let path = scratch("load.yaml", "/sync_target:\n  ros__parameters:\n    limit: 8\n")
    assert_true(c.load_parameters(path)[0].successful)
    assert_eq(target.get_parameter("limit").value, 8)
    var message = ""
    user.every(ros.ms(1), fn() -> void {
        try {
            c.get_parameter("limit")
        } catch e: SyncCallError {
            message = e.message
        }
    })
    ctx.domain.time.advance(ros.ms(2))
    ex.spin_all()
    assert_true(message.contains("deadlock"))
    ctx.shutdown()
}

fn test_type_description_and_logger_services() -> void {
    let ctx = fresh()
    let n = Node("described", context: ctx, enable_rosout: false, enable_logger_service: true)
    n.publisher(String, "chat")
    let q = quiet(ctx, "asker")
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(n)
    ex.add_node(q)
    let td = q.client(GetTypeDescription, "/described/get_type_description")
    let r = td.call(
        GetTypeDescription.Request(
            type_name: "std_msgs/msg/String",
            type_hash: String.TYPE_HASH
        ),
        1.0
    )
    assert_true(r.successful)
    assert_eq(r.type_description.type_description.type_name, "std_msgs/msg/String")
    assert_eq(r.type_description.type_description.fields[0].name, "data")
    let missing = td.call(GetTypeDescription.Request(type_name: "geometry_msgs/msg/Twist"), 1.0)
    assert_false(missing.successful)
    assert_true(missing.failure_reason.contains("not used by /described"))
    let lv = q.client(SetLoggerLevels, "/described/set_logger_levels")
    let res = lv.call(
        SetLoggerLevels.Request(
            levels: [LoggerLevel("described", 40), LoggerLevel("x", 7)]
        ),
        1.0
    )
    assert_eq(res.results.map(|x| x.successful), [true, false])
    assert_eq(n.get_logger().get_effective_level(), ros.Severity.ERROR)
    ctx.shutdown()
}

fn test_parameter_services_can_be_disabled() -> void {
    let ctx = fresh()
    let n = Node(
        "bare",
        context: ctx,
        enable_rosout: false,
        start_parameter_services: false,
        start_parameter_event_publisher: false,
        start_type_description_service: false
    )
    assert_eq(n.get_service_names_and_types_by_node("bare", "/"), [])
    assert_eq(n.count_publishers("/parameter_events"), 0)
    ctx.shutdown()
}

fn param_isolate(ctx: Context) -> int {
    ros.init(context: ctx)
    let n = Node("remote_params", enable_rosout: false)
    n.declare_parameter("threshold", 0.25)
    ros.run(n)
    return 1
}

fn test_parameters_of_a_node_in_another_isolate() -> void {
    let ctx = Context(args: [])
    let ex = MultiThreadedExecutor(context: ctx)
    ex.add_isolate(param_isolate, name: "params")
    let n = quiet(ctx, "tuner")
    ex.add_node(n)
    let c = SyncParametersClient(n, "/remote_params", timeout_sec: 5.0)
    assert_true(c.wait_for_service(5.0))
    assert_eq(c.get_parameter("threshold"), 0.25)
    assert_true(c.set_parameters([Parameter("threshold", 0.5)])[0].successful)
    assert_eq(c.get_parameter("threshold"), 0.5)
    ctx.shutdown()
    assert_eq(ex.join(), [1])
}

fn test_descriptor_edge_cases_match_rclpy() -> void {
    let ctx = Context(args: [], time: TimeSource.manual_at())
    let n = Node("edges", context: ctx, enable_rosout: false, start_parameter_services: false)
    let ok = fn(name: str, v: any) -> bool {
        return n.set_parameters([Parameter(name, v)])[0].successful
    }
    n.declare_parameter("i", 0, ParameterDescriptor(integer_range: [IntegerRange(0, 10, 3)]))
    assert_eq([9, 10, 4, -3, 11].map(|v| ok("i", v)), [true, true, false, false, false])
    n.declare_parameter(
        "f",
        0.0,
        ParameterDescriptor(floating_point_range: [FloatingPointRange(0.0, 1.0, 0.3)])
    )
    assert_eq(
        [0.9, 1.0, 0.5, 0.6000000001, 1.1].map(|v| ok("f", v)),
        [true, true, false, true, false]
    )
    n.declare_parameter("s0", 5, ParameterDescriptor(integer_range: [IntegerRange(0, 10, 0)]))
    assert_true(ok("s0", 7))
    assert_throws(
        InvalidParameterValueError,
        || n.declare_parameter("oob", 50, ParameterDescriptor(integer_range: [IntegerRange(0, 10, 1)]))
    )
    assert_eq(
        n.declare_parameter("fri", 1, ParameterDescriptor(floating_point_range: [FloatingPointRange(0.0, 10.0, 0.0)])).value,
        1
    )
    assert_eq(
        n.declare_parameter("irf", 1.5, ParameterDescriptor(integer_range: [IntegerRange(0, 10, 1)])).value,
        1.5
    )
    assert_false(ok("i", null))
    n.declare_parameter("dyn", 1, ParameterDescriptor(dynamic_typing: true))
    assert_true(ok("dyn", "s"))
    assert_true(ok("dyn", null))
    assert_false(n.has_parameter("dyn"))
    ctx.shutdown()
}
