#: Graph queries and events, endpoint info, logging levels and variants, console format and /rosout.
import jairos as ros
from jairos import Context, Node, QoS, TimeSource, Severity, Logger, SingleThreadedExecutor, EndpointType, Durability
from jairos import ContentFilter
from jairos.msg.std_msgs import String, Int32
from jairos.msg.rcl_interfaces import Log
from jairos.msg.geometry_msgs import Twist, Vector3
import jairos.log as rlog
from std.test import assert_eq, assert_true, assert_false, assert_throws
from std.os import set_env, unset_env, temp_dir, pid
from std.io import Path, read_lines

fn fresh() -> Context { return Context(args: [], time: TimeSource.manual_at()) }

fn test_graph_queries() -> void {
    let ctx = fresh()
    let a = Node("talker", namespace: "/demo", context: ctx, enable_rosout: false)
    let b = Node("listener", context: ctx, enable_rosout: false)
    let p = a.publisher(String, "chatter", qos: QoS.latched(depth: 3))
    b.subscribe(String, "/demo/chatter", |m| null)
    a.publisher(Int32, "_hidden/x")
    assert_eq(b.get_node_names_and_namespaces(), [("listener", "/"), ("talker", "/demo")])
    assert_eq(
        b.get_topic_names_and_types(),
        [
            ("/demo/chatter", ["std_msgs/msg/String"]),
            ("/parameter_events", ["rcl_interfaces/msg/ParameterEvent"]),
        ]
    )
    assert_eq(b.get_topic_names_and_types(include_hidden_topics: true).len(), 3)
    assert_eq(
        b.get_publisher_names_and_types_by_node("talker", "/demo"),
        [
            ("/demo/chatter", ["std_msgs/msg/String"]),
            ("/parameter_events", ["rcl_interfaces/msg/ParameterEvent"]),
        ]
    )
    assert_eq(
        b.get_subscriber_names_and_types_by_node("listener", "/"),
        [("/demo/chatter", ["std_msgs/msg/String"])]
    )
    assert_eq(a.count_publishers("chatter"), 1)
    assert_eq(a.count_subscribers("chatter"), 1)
    let info = b.get_publishers_info_by_topic("/demo/chatter")[0]
    assert_eq(
        (info.node_name, info.node_namespace, info.topic_type),
        ("talker", "/demo", "std_msgs/msg/String")
    )
    assert_eq(info.topic_type_hash, String.TYPE_HASH)
    assert_eq(info.endpoint_type, EndpointType.PUBLISHER)
    assert_eq(info.endpoint_gid, p.gid)
    assert_eq(info.endpoint_gid.len(), 16)
    assert_eq(info.qos_profile.durability, Durability.TRANSIENT_LOCAL)
    assert_eq(
        b.get_subscriptions_info_by_topic("/demo/chatter")[0].endpoint_type,
        EndpointType.SUBSCRIPTION
    )
    assert_eq(a.get_service_names_and_types().len(), 14)
    a.destroy_node()
    assert_eq(b.get_node_names(), ["listener"])
    assert_eq(b.count_publishers("/demo/chatter"), 0)
    ctx.shutdown()
}

fn test_graph_change_events() -> void {
    let ctx = fresh()
    let a = Node("watcher", context: ctx, enable_rosout: false)
    let seen = a.get_graph_event()
    assert_false(a.wait_for_graph_change(seen, 0.01))
    Node("newcomer", context: ctx, enable_rosout: false)
    assert_true(a.wait_for_graph_change(seen, 0.01))
    ctx.shutdown()
}

fn test_levels_are_hierarchical() -> void {
    rlog.set_default_level(Severity.INFO)
    let parent = Logger("robot")
    let child = parent.get_child("arm")
    assert_eq(child.name, "robot.arm")
    assert_false(child.is_enabled_for(Severity.DEBUG))
    parent.set_level(Severity.DEBUG)
    assert_true(child.is_enabled_for(Severity.DEBUG))
    child.set_level(Severity.ERROR)
    assert_false(child.is_enabled_for(Severity.WARN))
    assert_true(parent.is_enabled_for(Severity.WARN))
    child.set_level(Severity.UNSET)
    parent.set_level(Severity.UNSET)
    assert_eq(rlog.parse_severity("warning"), Severity.WARN)
    assert_eq(rlog.parse_severity("40"), Severity.ERROR)
    assert_throws(ValueError, || rlog.parse_severity("loud"))
    assert_eq(rlog.level_number(Severity.FATAL), 50)
}

fn log_twice(logger: Logger, once: bool, skip_first: bool, throttle: float) -> list[bool] {
    var out: list[bool] = []
    for _i in 0..3 {
        out.push(
            logger.info("x", once: once, skip_first: skip_first, throttle_duration_sec: throttle)
        )
    }
    return out
}

fn test_once_skip_first_throttle_and_condition() -> void {
    var lines: list[str] = []
    rlog.set_sink(|sev, name, line| lines.push(line))
    let l = Logger("variants")
    assert_eq(log_twice(l, true, false, 0.0), [true, false, false])
    assert_eq(log_twice(l, false, true, 0.0), [false, true, true])
    assert_eq(log_twice(l, false, false, 60.0), [true, false, false])
    assert_false(l.warn("no", condition: false))
    assert_false(l.debug("hidden"))
    assert_true(l.error("shown"))
    assert_eq(lines.len(), 5)
    assert_true(lines[4].starts_with("[ERROR] ["))
    assert_true(lines[4].ends_with("] [variants]: shown"))
    rlog.set_sink(null)
}

fn test_console_format_tokens() -> void {
    let text = rlog.format_line(
        "{severity}|{name}|{message}|{time}|{time_as_nanoseconds}|{function_name}|{line_number}|{date_time_with_ms}",
        Severity.WARN,
        "n",
        "hi",
        3_000_000_005,
        "f.jai",
        "fn_a",
        12
    )
    assert_eq(text, "WARN|n|hi|3.000000005|3000000005|fn_a|12|00:00:03.000")
}

fn test_rosout_receives_node_logs() -> void {
    let ctx = fresh()
    let talker = Node("loud", context: ctx)
    let reader = Node("reader", context: ctx, enable_rosout: false)
    var records: list[Log] = []
    reader.subscribe(Log, "/rosout", |m| records.push(m), qos: QoS.rosout())
    rlog.set_sink(|sev, name, line| null)
    talker.get_logger().warn("battery low")
    talker.get_logger().get_child("sub").error("child record")
    talker.get_logger().debug("filtered out")
    rlog.set_sink(null)
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(reader)
    ex.spin_all()
    assert_eq(records.len(), 2)
    assert_eq((records[0].level, records[0].name, records[0].msg), (30, "loud", "battery low"))
    assert_eq(records[1].name, "loud.sub")
    assert_true(records[0].file.contains("test_graph_log.jai"))
    assert_eq(records[0].function, "test_rosout_receives_node_logs")
    assert_true(records[0].line > 0)
    ctx.shutdown()
}

fn test_content_filter_grammar() -> void {
    let t = Twist(Vector3(1.5, -2.0, 0.0), Vector3())
    assert_true(ContentFilter("linear.x > 1 AND linear.y < 0").matches(t))
    assert_true(ContentFilter("NOT (linear.x = 1.5) OR linear.z = 0").matches(t))
    assert_false(ContentFilter("linear.x NOT BETWEEN 1 AND 2").matches(t))
    assert_true(ContentFilter("linear.x >= %0", ["1.5"]).matches(t))
    let s = String(data: "hello world")
    assert_true(ContentFilter("data LIKE 'hello%'").matches(s))
    assert_true(ContentFilter("data LIKE '_ello world'").matches(s))
    assert_false(ContentFilter("data NOT LIKE %0", ["'%world'"]).matches(s))
    assert_true(ContentFilter("data = 'hello world'").matches(s))
    assert_throws(ros.FilterError, || ContentFilter("data = %1", ["x"]))
    assert_throws(ros.FilterError, || ContentFilter("data = "))
    assert_throws(ros.FilterError, || ContentFilter("(data = 'x'"))
}

fn test_content_filter_fast_dds_grammar() -> void {
    let s = String(data: "hello world")
    assert_true(ContentFilter("data LIKE 'hel*o w?rld'").matches(s))
    assert_true(ContentFilter("data MATCH 'h[a-z]+ w.*'").matches(s))
    assert_false(ContentFilter("data MATCH 'world'").matches(s))
    assert_true(ContentFilter("data MATCH %0", ["'.*o w.*'"]).matches(s))
    assert_true(ContentFilter("data = `hello world'").matches(s))
    let i = Int32(data: 26)
    assert_true(ContentFilter("data = 0x1A").matches(i))
    assert_true(ContentFilter("0x10 < data AND data < 0X1b").matches(i))
    assert_false(ContentFilter("data = -0x1A").matches(i))
    assert_true(ContentFilter("27 > data").matches(i))
}

fn test_init_writes_the_rcl_log_file() -> void {
    let dir = f"{temp_dir()}/jairos_log_{pid()}"
    set_env("ROS_LOG_DIR", dir)
    try {
        let ctx = ros.init(
            args: [
                "--ros-args",
                "--log-file-name",
                "probe",
                "--disable-stdout-logs",
                "--log-level",
                "probe_node:=debug",
            ]
        )
        let n = Node(
            "probe_node",
            context: ctx,
            enable_rosout: false,
            start_parameter_services: false
        )
        n.get_logger().debug("written to the file")
        n.get_logger().info("only to the file")
        ros.shutdown()
        rlog.set_log_file(null)
        rlog.set_console_enabled(true)
        rlog.set_logger_level("probe_node", Severity.UNSET)
        let files = Path(dir).glob("*.log").map(|p| p.name())
        assert_eq(files.len(), 1)
        assert_true(
            files[0].starts_with(f"probe_{pid()}_") and files[0].ends_with(".log"),
            files[0]
        )
        assert_true(
            files[0].slice(f"probe_{pid()}_".len(), files[0].len() - 4).to_int() != null,
            files[0]
        )
        let lines = read_lines(f"{dir}/{files[0]}")
        assert_true(
            lines.any(
                |l| l.starts_with("[DEBUG] [") and l.ends_with("] [probe_node]: written to the file")
            ),
            str(lines)
        )
        assert_true(lines.any(|l| l.ends_with("[probe_node]: only to the file")))
        assert_throws(
            ros.ContextError,
            || ros.init(args: ["--ros-args", "--log-config-file", "x.cfg"])
        )
        let off = ros.init(
            args: ["--ros-args", "--disable-external-lib-logs", "--log-file-name", "off"]
        )
        ros.shutdown()
        assert_eq(Path(dir).glob("*.log").len(), 1)
        assert_eq(off.log_file, null)
    } finally {
        unset_env("ROS_LOG_DIR")
        rlog.set_log_file(null)
        rlog.set_console_enabled(true)
    }
}
