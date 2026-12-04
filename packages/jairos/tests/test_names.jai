#: Names, namespaces and remapping: ROS 2's validation rules, expansion, `--ros-args` and node remaps.
import jairos as ros
from jairos import Context, Node, TimeSource, InvalidNameError, RosArgsError
from jairos.msg.std_msgs import String
from std.test import assert_eq, assert_true, assert_false, assert_throws

fn fresh(args: list[str] = []) -> Context {
    return Context(args: args, time: TimeSource.manual_at())
}

fn test_node_name_rules() -> void {
    ros.validate_node_name("talker_1")
    for bad in ["", "1talker", "my-node", "my node", "a/b", "~x"] {
        assert_throws(InvalidNameError, || ros.validate_node_name(bad))
    }
    assert_throws(InvalidNameError, || ros.validate_node_name("a" * 256))
}

fn test_namespace_rules() -> void {
    ros.validate_namespace("/")
    ros.validate_namespace("/robot1/arm")
    for bad in ["", "robot", "/robot/", "//robot", "/1robot", "/ro-bot"] {
        assert_throws(InvalidNameError, || ros.validate_namespace(bad))
    }
}

fn test_topic_name_rules() -> void {
    for good in ["chatter", "/chatter", "~/out", "~", "{node}/x", "/{ns}/y", "a/b_c"] {
        ros.validate_topic_name(good)
    }
    for bad in ["", "a//b", "a/", "1a", "a/1b", "a~", "~a", "{node", "a}", "{}", "a b", "a-b"] {
        assert_throws(InvalidNameError, || ros.validate_topic_name(bad))
    }
    ros.validate_full_topic_name("/a/b")
    assert_throws(InvalidNameError, || ros.validate_full_topic_name("a/b"))
}

fn test_expansion() -> void {
    assert_eq(ros.expand_topic_name("chatter", "talker", "/"), "/chatter")
    assert_eq(ros.expand_topic_name("chatter", "talker", "/demo"), "/demo/chatter")
    assert_eq(ros.expand_topic_name("/abs", "talker", "/demo"), "/abs")
    assert_eq(ros.expand_topic_name("~", "talker", "/demo"), "/demo/talker")
    assert_eq(ros.expand_topic_name("~/state", "talker", "/"), "/talker/state")
    assert_eq(ros.expand_topic_name("{node}/x", "talker", "/demo"), "/demo/talker/x")
    assert_eq(ros.expand_topic_name("/{ns}/y", "talker", "/demo"), "/demo/y")
    assert_throws(InvalidNameError, || ros.expand_topic_name("{bogus}/x", "talker", "/"))
    assert_true(ros.is_hidden("/_internal/x"))
    assert_false(ros.is_hidden("/visible/x"))
}

fn test_ros_args_parsing() -> void {
    let a = ros.parse_ros_args(
        [
            "prog",
            "--ros-args",
            "-r",
            "chatter:=talk",
            "-r",
            "talker:__node:=t2",
            "-p",
            "gain:=1.5",
            "-p",
            "talker:name:='x'",
            "--log-level",
            "talker:=debug",
            "--disable-rosout-logs",
            "-e",
            "/enc",
            "--",
            "--user",
        ]
    )
    assert_eq(a.unparsed, ["prog", "--user"])
    assert_eq(a.remaps.len(), 2)
    assert_eq(a.remaps[1].node, "talker")
    assert_eq(a.remaps[1].kind, "node")
    assert_eq(a.params_for("talker"), {"gain": 1.5, "name": "x"})
    assert_eq(a.params_for("other"), {"gain": 1.5})
    assert_eq(a.log_levels, [("talker", "DEBUG")])
    assert_false(a.rosout_logs)
    assert_eq(a.enclave, "/enc")
    assert_throws(RosArgsError, || ros.parse_ros_args(["--ros-args", "--bogus"]))
    assert_throws(RosArgsError, || ros.parse_ros_args(["--ros-args", "-r"]))
    assert_throws(RosArgsError, || ros.parse_ros_args(["--ros-args", "-r", "nope"]))
    assert_eq(ros.parse_ros_args(["--ros-args", "-p", "xs:=[1, 2]"]).params[0][2], [1, 2])
}

fn test_node_names_and_remaps() -> void {
    let ctx = fresh(
        [
            "--ros-args",
            "-r",
            "__ns:=/robot",
            "-r",
            "chatter:=talk",
            "-r",
            "listener:__node:=ear",
        ]
    )
    let a = Node("talker", context: ctx)
    assert_eq(a.get_fully_qualified_name(), "/robot/talker")
    assert_eq(a.resolve_topic_name("chatter"), "/robot/talk")
    assert_eq(a.resolve_topic_name("/chatter"), "/chatter")
    assert_eq(a.get_logger().name, "robot.talker")
    let b = Node("listener", namespace: "inner", context: ctx)
    assert_eq(b.get_name(), "ear")
    assert_eq(b.get_namespace(), "/robot")
    let c = Node(
        "solo",
        namespace: "local",
        context: ctx,
        use_global_arguments: false,
        cli_args: ["-r", "~/out:=/remapped"]
    )
    assert_eq(c.get_fully_qualified_name(), "/local/solo")
    assert_eq(c.resolve_topic_name("~/out"), "/remapped")
    let p = a.publisher(String, "chatter")
    assert_eq(p.topic, "/robot/talk")
    assert_throws(InvalidNameError, || Node("bad-name", context: ctx))
    ctx.shutdown()
}

fn test_parameter_overrides_from_args() -> void {
    let ctx = fresh(["--ros-args", "-p", "gain:=2", "-p", "other:gain:=9"])
    let n = Node("ctrl", context: ctx, parameter_overrides: {"limit": 3})
    assert_eq(n.param("gain", 0.5), 2.0)
    assert_eq(n.param("limit", 1), 3)
    assert_eq(n.param("unset", "d"), "d")
    assert_eq(n.get_parameter("use_sim_time").value, false)
    n.declare_parameter("speed", 0.5, ros.ParameterDescriptor(range: (0.0, 1.0)))
    assert_false(n.set_parameters([ros.Parameter("speed", 2.0)])[0].successful)
    assert_throws(
        ros.InvalidParameterValueError,
        || n.declare_parameter("slow", 5.0, ros.ParameterDescriptor(range: (0.0, 1.0)))
    )
    let r = n.set_parameters([ros.Parameter("gain", "fast")])
    assert_false(r[0].successful)
    assert_true(n.set_parameters([ros.Parameter("gain", 3)])[0].successful)
    assert_eq(n.get_parameter("gain").value, 3.0)
    assert_throws(ros.ParameterNotDeclaredError, || n.get_parameter("missing"))
    ctx.shutdown()
}
