#: The Python launch file translator on the ROS 2 Jazzy demo launch files and on fixtures covering
#: every supported construct, plus the errors for dynamic Python.
from std.test import assert_eq, assert_true, assert_false
from jairos.launch.python import load_python, load_python_text
from jairos.launch.model import Action, Description, LaunchError, ParamValue, Sub, SubCall

let _DIR = "packages/jairos/tests/fixtures/launch_py"

fn _load(name: str) -> Description { return load_python(f"{_DIR}/{name}") }

fn _s(v: any) -> str { return v.source() }

fn _subs(v: any) -> list[str] { return v.map(|x| x.source()) }

fn _at(name: str, line: int) -> str { return f"{_DIR}/{name}:{line}" }

fn _error(text: str) -> str {
    try {
        load_python_text(text, "bad.launch.py")
    } catch e: LaunchError {
        return e.errors[0]
    }
    return "no error"
}

fn _expect_error(text: str, start: str, part: str) -> void {
    let got = _error(text)
    assert_true(got.starts_with(start), f"{got} should start with {start}")
    assert_true(got.contains(part), f"{got} should mention {part}")
}

fn _node(a: Action, package: str, executable: str) -> void {
    assert_eq(_s(a.attrs["package"]), package)
    assert_eq(_s(a.attrs["executable"]), executable)
}

fn test_talker_listener() -> void {
    for pair in [
        ("talker_listener_launch.py", "listener"),
        ("talker_listener_best_effort_launch.py", "listener_best_effort"),
    ] {
        let d = _load(pair[0])
        assert_eq(d.source, f"{_DIR}/{pair[0]}")
        assert_eq(d.actions.len(), 2)
        assert_eq(d.actions.map(|a| a.kind), ["node", "node"])
        _node(d.actions[0], "demo_nodes_cpp", "talker")
        _node(d.actions[1], "demo_nodes_cpp", pair[1])
        assert_eq(_s(d.actions[0].attrs["output"]), "screen")
        assert_eq(d.actions[0].attrs.keys(), ["package", "executable", "output"])
        assert_eq(d.actions[0].origin, _at(pair[0], 23))
        assert_eq(d.actions[1].origin, _at(pair[0], 25))
        assert_eq(d.actions[0].condition, null)
    }
}

fn test_add_two_ints_shuts_down_with_the_client() -> void {
    for pair in [
        ("add_two_ints_launch.py", "add_two_ints_client"),
        ("add_two_ints_async_launch.py", "add_two_ints_client_async"),
    ] {
        let d = _load(pair[0])
        assert_eq(d.actions.map(|a| a.kind), ["node", "node", "on_event"])
        let server = d.actions[0]
        let client = d.actions[1]
        _node(server, "demo_nodes_cpp", "add_two_ints_server")
        _node(client, "demo_nodes_cpp", pair[1])
        assert_eq(server.get("id"), null)
        assert_eq(client.get("id"), "client")
        let handler = d.actions[2]
        assert_eq(handler.attrs["event"], "process_exit")
        assert_eq(handler.attrs["target"], "client")
        assert_eq(handler.origin, _at(pair[0], 31))
        assert_eq(handler.children.len(), 1)
        assert_eq(handler.children[0].kind, "shutdown")
        assert_eq(handler.children[0].attrs.len(), 0)
        assert_eq(handler.children[0].origin, _at(pair[0], 34))
        assert_eq(server.origin, _at(pair[0], 22))
        assert_eq(client.origin, _at(pair[0], 24))
    }
}

fn test_introspect_services() -> void {
    let d = _load("introspect_services_launch.py")
    assert_eq(d.actions.len(), 2)
    _node(d.actions[0], "demo_nodes_cpp", "introspection_service")
    _node(d.actions[1], "demo_nodes_cpp", "introspection_client")
    assert_eq(d.actions[1].get("id"), null)
}

fn test_composition_demo() -> void {
    let d = _load("composition_demo_launch.py")
    assert_eq(d.actions.len(), 1)
    let c = d.actions[0]
    assert_eq(c.kind, "container")
    assert_eq(c.origin, _at("composition_demo_launch.py", 24))
    assert_eq(_s(c.attrs["name"]), "my_container")
    assert_eq(_s(c.attrs["namespace"]), "")
    _node(c, "rclcpp_components", "component_container")
    assert_eq(_s(c.attrs["output"]), "screen")
    let nodes: list[Action] = c.attrs["composable"]
    assert_eq(nodes.map(|n| n.kind), ["composable", "composable"])
    assert_eq(
        nodes.map(|n| _s(n.attrs["plugin"])),
        ["composition::Talker", "composition::Listener"]
    )
    assert_eq(nodes.map(|n| _s(n.attrs["name"])), ["talker", "listener"])
    assert_eq(_s(nodes[0].attrs["package"]), "composition")
    assert_eq(nodes[1].origin, _at("composition_demo_launch.py", 34))
}

fn test_lifecycle_demo() -> void {
    let d = _load("lifecycle_demo_launch.py")
    assert_eq(d.actions.map(|a| a.kind), ["lifecycle_node", "node", "node"])
    let talker = d.actions[0]
    _node(talker, "lifecycle", "lifecycle_talker")
    assert_eq(_s(talker.attrs["name"]), "lc_talker")
    assert_eq(_s(talker.attrs["namespace"]), "")
    _node(d.actions[1], "lifecycle", "lifecycle_listener")
    let client = d.actions[2]
    _node(client, "lifecycle", "lifecycle_service_client")
    let on_exit: list[Action] = client.attrs["on_exit"]
    assert_eq(on_exit.len(), 1)
    assert_eq(on_exit[0].kind, "shutdown")
    assert_eq(on_exit[0].origin, _at("lifecycle_demo_launch.py", 27))
}

fn test_arguments_and_configurations() -> void {
    let d = _load("substitutions.launch.py")
    let args = d.arguments()
    assert_eq(args.map(|a| a.attrs["name"]), ["robot", "config", "bare"])
    assert_eq(args[0].attrs["description"], "Robot name")
    assert_eq(_s(args[0].attrs["default"]), "r2")
    assert_eq(_subs(args[0].attrs["choices"]), ["r1", "r2"])
    assert_eq(args[0].origin, _at("substitutions.launch.py", 44))
    assert_eq(
        _s(args[1].attrs["default"]),
        "$(path-join '$(find-pkg-share 'demo_bringup')' 'config' '')$(var 'robot').yaml"
    )
    assert_false(args[2].attrs.has("default"))
    assert_eq(args[2].attrs["description"], "")
    let set = d.actions[34]
    assert_eq(set.kind, "let")
    assert_eq(set.attrs["name"], "mode")
    assert_eq(_s(set.attrs["value"]), "fast-$(var 'robot')")
    assert_eq(d.actions[35].kind, "unset")
    assert_eq(d.actions[35].attrs["name"], "mode")
}

fn test_every_substitution() -> void {
    let d = _load("substitutions.launch.py")
    let logs = d.actions.filter(|a| a.kind == "log")
    let messages: list[str] = logs.map(|a| _s(a.attrs["message"]))
    let want = [
        "robot is $(var 'robot')",
        "$(path-join '$(find-pkg-share 'demo')' 'urdf' '$(var 'robot')')",
        "$(eval '1 + $(var 'n')')",
        "$(env 'HOME')",
        "$(env 'ROBOT' 'none')",
        "$(find-pkg-prefix 'demo')",
        "$(find-exec 'xacro')",
        "$(exec-in-package 'talker' 'demo_nodes_cpp')",
        "$(command 'xacro $(path-join '$(dirname)' 'r.xacro')')",
        "$(command 'ls -l')",
        "$(filename)",
        "$(anon 'talker')",
        "$(not '$(var 'use_sim' 'false')')",
        "$(and '$(var 'use_sim' 'false')' 'true')",
        "$(or '$(var 'use_sim' 'false')' 'false')",
        "$(equals '$(var 'robot')' 'r1')",
        "$(not-equals '$(var 'robot')' 'r1')",
        "$(launch-log-dir)",
        "$(param 'rate' '10')",
        "$(path-join '$(find-pkg-share 'demo_bringup')' 'maps' 'a.yaml')",
        "/opt/ros/x.yaml",
        "$(env 'HOME')",
        "$(env 'ROBOT_ID' '7')",
        "$(optenv 'ROBOT_MODE')",
        "42-1.5",
        "static-3",
        "$(dirname)",
        "sim",
        "real",
        "r1",
        "not r1",
    ]
    assert_eq(messages, want)
    assert_eq(_s(logs[0].attrs["level"]), "info")
    let tree: Sub = logs[1].attrs["message"]
    assert_eq(tree.parts.len(), 1)
    let call: SubCall = tree.parts[0]
    assert_eq(call.name, "path-join")
    assert_eq(call.args.len(), 3)
    let inner: SubCall = call.args[0].parts[0]
    assert_eq(inner.name, "find-pkg-share")
    assert_eq(inner.args[0].literal(), "demo")
    let robot: SubCall = call.args[2].parts[0]
    assert_eq(robot.name, "var")
    let first: Sub = logs[0].attrs["message"]
    assert_eq(first.parts.len(), 2)
    assert_eq(first.parts[0], "robot is ")
    assert_eq(logs[20].origin, _at("substitutions.launch.py", 85))
}

fn test_conditions() -> void {
    let d = _load("substitutions.launch.py")
    let logs = d.actions.filter(|a| a.condition != null)
    assert_eq(logs.map(|a| a.condition.kind), ["if", "unless", "equals", "not-equals"])
    assert_eq(_subs(logs[0].condition.args), ["$(var 'use_sim' 'false')"])
    assert_eq(_subs(logs[1].condition.args), ["$(var 'use_sim' 'false')"])
    assert_eq(_subs(logs[2].condition.args), ["$(var 'robot')", "r1"])
    assert_eq(_subs(logs[3].condition.args), ["$(var 'robot')", "r1"])
}

fn test_node_attributes() -> void {
    let d = _load("nodes.launch.py")
    assert_eq(
        d.actions.map(|a| a.kind),
        ["node", "lifecycle_node", "container", "load_composable", "load_composable", "executable"]
    )
    let n = d.actions[0]
    assert_eq(n.origin, _at("nodes.launch.py", 20))
    _node(n, "demo_nodes_cpp", "talker")
    for pair in [
        ("name", "talker"),
        ("namespace", "demo"),
        ("exec_name", "talker_proc"),
        ("output", "screen"),
        ("respawn", "true"),
        ("respawn_delay", "2.0"),
        ("prefix", "valgrind"),
        ("sigterm_timeout", "3"),
        ("sigkill_timeout", "7"),
    ] {
        assert_eq(_s(n.attrs[pair[0]]), pair[1], pair[0])
    }
    assert_false(n.attrs.has("emulate_tty"))
    let remaps: list[(Sub, Sub)] = n.attrs["remappings"]
    assert_eq(
        remaps.map(|r| [r[0].source(), r[1].source()]),
        [["chatter", "talk"], ["/tf", "$(var 'tf_topic')"]]
    )
    assert_eq(_subs(n.attrs["arguments"]), ["--verbose", "--rate=$(var 'rate')"])
    assert_eq(_subs(n.attrs["ros_arguments"]), ["--log-level", "debug"])
    let env: dict[str, Sub] = n.attrs["additional_env"]
    assert_eq(env.keys(), ["RCUTILS_COLORIZED_OUTPUT"])
    assert_eq(_s(env["RCUTILS_COLORIZED_OUTPUT"]), "1")
    let on_exit: list[Action] = n.attrs["on_exit"]
    assert_eq(on_exit.map(|a| a.kind), ["shutdown"])
    assert_eq(_s(on_exit[0].attrs["reason"]), "talker exited")
    assert_eq(n.get("id"), null)
}

fn test_node_parameters() -> void {
    let n = _load("nodes.launch.py").actions[0]
    let params: list[any] = n.attrs["parameters"]
    assert_eq(params.len(), 3)
    assert_eq(_s(params[0]), "$(var 'params_file')")
    assert_eq(_s(params[1]), "/etc/talker.yaml")
    let p: dict[str, any] = params[2]
    assert_eq(p["rate"], 20)
    assert_eq(p["gain"], 0.5)
    assert_eq(p["enabled"], true)
    assert_eq(p["frame"], "map")
    assert_eq(p["ids"], [1, 2, 3])
    assert_eq(_s(p["topic"]), "$(var 'topic')")
    let label: ParamValue = p["label"]
    assert_eq(label.value_type, "str")
    assert_eq(_s(label.value), "$(var 'label')")
    let count: ParamValue = p["count"]
    assert_eq(count.value_type, "int")
    assert_eq(count.value, "5")
    assert_eq(p["nested"]["inner"]["deep"], 1.0)
    assert_eq(_s(p["joined"]), "prefix_$(var 'suffix')")
}

fn test_load_into_a_namespaced_container() -> void {
    let text = "from launch import LaunchDescription\n" +
        "from launch_ros.actions import ComposableNodeContainer, LoadComposableNodes\n" +
        "from launch_ros.descriptions import ComposableNode\n" +
        "def generate_launch_description():\n" +
        "    c = ComposableNodeContainer(name='box', namespace='robot', package='rclcpp_components',\n" +
        "                                executable='component_container')\n" +
        "    load = LoadComposableNodes(target_container=c, composable_node_descriptions=[\n" +
        "        ComposableNode(package='composition', plugin='composition::Talker')])\n" +
        "    return LaunchDescription([c, load])\n"
    let d = load_python_text(text, "ns.launch.py")
    assert_eq(_s(d.actions[1].attrs["target"]), "robot/box")
    assert_eq(d.actions[0].attrs["composable"].len(), 0)
}

fn test_lifecycle_and_composition() -> void {
    let d = _load("nodes.launch.py")
    let lc = d.actions[1]
    assert_eq(_s(lc.attrs["autostart"]), "true")
    assert_eq(_s(lc.attrs["name"]), "lc_talker")
    assert_eq(lc.attrs["on_exit"].map(|a| a.kind), ["shutdown"])
    let c = d.actions[2]
    assert_eq(c.get("id"), null)
    assert_eq(_s(c.attrs["executable"]), "component_container_mt")
    assert_eq(_s(c.attrs["output"]), "both")
    let talker: Action = c.attrs["composable"][0]
    assert_eq(_s(talker.attrs["namespace"]), "ns")
    assert_eq(talker.attrs["parameters"][0]["rate"], 5)
    assert_eq(talker.attrs["remappings"][0][1].source(), "talk")
    assert_eq(talker.attrs["extra_arguments"][0]["use_intra_process_comms"], true)
    let load = d.actions[3]
    assert_eq(_s(load.attrs["target"]), "my_container")
    assert_eq(load.attrs["composable"].map(|a| _s(a.attrs["plugin"])), ["composition::Listener"])
    assert_eq(_s(d.actions[4].attrs["target"]), "/other_container")
}

fn test_execute_process() -> void {
    let e = _load("nodes.launch.py").actions[5]
    assert_eq(e.origin, _at("nodes.launch.py", 93))
    assert_eq(_subs(e.attrs["cmd"]), ["ros2", "bag", "record", "-o$(var 'bag')"])
    for pair in [
        ("cwd", "/tmp"),
        ("name", "recorder"),
        ("shell", "false"),
        ("output", "log"),
        ("respawn", "false"),
        ("respawn_delay", "1"),
        ("prefix", "nice"),
        ("sigterm_timeout", "4"),
        ("sigkill_timeout", "9"),
    ] {
        assert_eq(_s(e.attrs[pair[0]]), pair[1], pair[0])
    }
    assert_eq(_s(e.attrs["env"]["PATH"]), "/usr/bin")
    assert_eq(_s(e.attrs["additional_env"]["EXTRA"]), "yes")
    assert_eq(e.attrs["on_exit"].map(|a| a.kind), ["shutdown"])
}

fn test_groups_environment_and_timers() -> void {
    let d = _load("structure.launch.py")
    assert_eq(
        d.actions.map(|a| a.kind),
        [
            "set_env",
            "unset_env",
            "append_env",
            "append_env",
            "reset_env",
            "group",
            "group",
            "log",
            "log",
            "log",
            "timer",
            "timer",
            "include",
            "include",
            "include",
            "include",
        ]
    )
    assert_eq(_s(d.actions[0].attrs["name"]), "RCUTILS_LOGGING_BUFFERED_STREAM")
    assert_eq(_s(d.actions[0].attrs["value"]), "1")
    assert_eq(_s(d.actions[1].attrs["name"]), "DISPLAY")
    let append = d.actions[2]
    assert_eq(_s(append.attrs["prepend"]), "true")
    assert_eq(_s(append.attrs["separator"]), ":")
    assert_false(d.actions[3].attrs.has("prepend"))
    let g = d.actions[5]
    assert_eq(g.origin, _at("structure.launch.py", 63))
    assert_eq(g.attrs["scoped"], true)
    assert_eq(g.attrs["forwarding"], false)
    assert_eq(_s(g.attrs["launch_configurations"]["robot"]), "alpha")
    assert_eq(g.condition.kind, "if")
    assert_eq(
        g.children.map(|a| a.kind),
        [
            "push_ros_namespace",
            "set_remap",
            "set_parameter",
            "set_parameters_from_file",
            "set_use_sim_time",
            "node",
            "node",
        ]
    )
    assert_eq(_s(g.children[0].attrs["namespace"]), "robots")
    assert_eq(_s(g.children[1].attrs["from"]), "/cmd_vel")
    assert_eq(_s(g.children[1].attrs["to"]), "cmd_vel")
    assert_eq(_s(g.children[2].attrs["name"]), "use_sim_time")
    assert_eq(g.children[2].attrs["value"], true)
    assert_eq(_s(g.children[3].attrs["file"]), "/etc/common.yaml")
    assert_eq(_s(g.children[4].attrs["value"]), "true")
    let solo = d.actions[6]
    assert_eq(solo.attrs["forwarding"], true)
    assert_eq(_s(solo.children[0].attrs["namespace"]), "solo")
    assert_eq(d.actions[7].attrs["message"].source(), "step 0")
    assert_eq(d.actions[8].attrs["message"].source(), "step 1")
    assert_eq(d.actions[9].attrs["message"].source(), "no rviz")
    let t1 = d.actions[10]
    assert_eq(_s(t1.attrs["period"]), "2.5")
    assert_eq(t1.attrs["cancel_on_shutdown"], true)
    assert_eq(t1.children.map(|a| a.kind), ["log"])
    let t2 = d.actions[11]
    assert_eq(_s(t2.attrs["period"]), "$(var 'delay')")
    assert_eq(t2.attrs["cancel_on_shutdown"], false)
    assert_eq(_s(t2.children[0].attrs["reason"]), "done")
}

fn test_helper_functions_and_static_python() -> void {
    let g = _load("structure.launch.py").actions[5]
    let alpha = g.children[5]
    let beta = g.children[6]
    _node(alpha, "demo_nodes_cpp", "talker")
    assert_eq(_s(alpha.attrs["name"]), "alpha_0")
    assert_eq(_s(beta.attrs["name"]), "beta_1")
    assert_eq(_s(beta.attrs["output"]), "screen")
    assert_eq(alpha.attrs["parameters"][0]["rate"], 10)
    assert_eq(beta.attrs["parameters"][0]["rate"], 5)
    assert_eq(beta.attrs["parameters"][0]["tag"], "robot-beta")
    assert_eq(alpha.origin, _at("structure.launch.py", 45))
}

fn test_includes() -> void {
    let d = _load("structure.launch.py")
    let inc = d.actions[12]
    assert_eq(inc.origin, _at("structure.launch.py", 94))
    assert_eq(
        _s(inc.attrs["file"]),
        "$(find-pkg-share 'demo_nodes_cpp')/launch/topics/talker_listener_launch.py"
    )
    let args: list[(str, Sub)] = inc.attrs["arguments"]
    assert_eq(args.map(|p| p[0]), ["robot", "rate"])
    assert_eq(args.map(|p| p[1].source()), ["beta", "$(var 'rate')"])
    let xml = d.actions[13]
    assert_eq(_s(xml.attrs["file"]), "/opt/launch/a.launch.xml")
    assert_eq(xml.attrs["arguments"][0][0], "x")
    assert_eq(xml.condition.kind, "if")
    assert_eq(_s(d.actions[14].attrs["file"]), "$(path-join '$(dirname)' 'b.launch.yaml')")
    assert_eq(_s(d.actions[15].attrs["file"]), "/opt/launch/c.launch.py")
    assert_eq(d.actions[15].attrs["arguments"].len(), 0)
}

fn test_event_handlers_and_ids() -> void {
    let d = _load("events.launch.py")
    assert_eq(
        d.actions.map(|a| a.kind),
        [
            "node",
            "lifecycle_node",
            "on_event",
            "change_state",
            "on_event",
            "on_event",
            "on_event",
            "on_event",
            "on_event",
            "on_event",
            "log",
        ]
    )
    assert_eq(d.actions[0].get("id"), "server")
    assert_eq(d.actions[1].get("id"), "camera")
    let events = d.actions.filter(|a| a.kind == "on_event")
    assert_eq(
        events.map(|a| a.attrs["event"]),
        [
            "state_transition",
            "process_start",
            "process_exit",
            "process_io",
            "shutdown",
            "execution_complete",
            "process_exit",
        ]
    )
    assert_eq(
        events.map(|a| a.attrs["target"]),
        ["camera", "server", "server", "server", "", "action1", "action2"]
    )
    assert_eq(events.map(|a| a.children.len()), [2, 1, 1, 0, 1, 1, 1])
    assert_eq(events[2].children[0].attrs["message"].source(), "server gone")
    assert_eq(_s(events[6].children[0].attrs["reason"]), "true exited")
    assert_eq(events[1].origin, _at("events.launch.py", 57))
    assert_eq(d.actions[10].attrs["message"].source(), "static ternary")
}

fn test_lifecycle_transitions() -> void {
    let d = _load("events.launch.py")
    let on = d.actions[2]
    assert_eq(on.attrs["goal_state"], "inactive")
    assert_eq(on.attrs["start_state"], "configuring")
    assert_eq(on.children.map(|a| a.kind), ["log", "change_state"])
    assert_eq(on.children[1].attrs["target"], "camera")
    assert_eq(on.children[1].attrs["transition"], "activate")
    let configure = d.actions[3]
    assert_eq(configure.origin, _at("events.launch.py", 29))
    assert_eq(configure.attrs["target"], "camera")
    assert_eq(configure.attrs["transition"], "configure")
}

fn test_python_syntax_subset() -> void {
    let text = "'''Doc.'''\n" +
        "import launch_ros.actions as lra; import os\n" +
        "from launch import LaunchDescription\n" +
        "X = 1 + \\\n    2  # continued\n" +
        "NAME = ('tal'\n        'ker')\n" +
        "D = dict(a=1, **{'b': 2})\n" +
        "L = [x * 2 for x in range(3) if x != 1]\n" +
        "S = r'raw\\n' + \"\\tq\" + '''tri\nple'''\n" +
        "class Unused:\n    def f(self):\n        while True:\n            pass\n" +
        "if __name__ == '__main__':\n    raise SystemExit\n" +
        "def generate_launch_description():\n" +
        "    a, b = 'A', 'B'\n" +
        "    n = lra.Node(package='p', executable=NAME,\n" +
        "                 parameters=[{'x': X, 'd': D, 'l': L, 's': S, 'neg': -1.5, 'hex': 0x10,\n" +
        "                              'ab': a + b, 'nums': {k: v for k, v in D.items()}}])\n" +
        "    nodes = [n]\n" +
        "    nodes += []\n" +
        "    return LaunchDescription(nodes)\n"
    let d = load_python_text(text, "syntax.launch.py")
    assert_eq(d.actions.len(), 1)
    let n = d.actions[0]
    assert_eq(n.origin, "syntax.launch.py:20")
    assert_eq(_s(n.attrs["executable"]), "talker")
    let p: dict[str, any] = n.attrs["parameters"][0]
    assert_eq(p["x"], 3)
    assert_eq(p["d"], {"a": 1, "b": 2})
    assert_eq(p["l"], [0, 4])
    assert_eq(p["s"], "raw\\n\tqtri\nple")
    assert_eq(p["neg"], -1.5)
    assert_eq(p["hex"], 16)
    assert_eq(p["ab"], "AB")
    assert_eq(p["nums"], {"a": 1, "b": 2})
}

fn test_dynamic_python_is_rejected() -> void {
    let head = "from launch import LaunchDescription\n" +
        "from launch.actions import LogInfo\n" +
        "from launch.substitutions import LaunchConfiguration\n"
    let gen = "def generate_launch_description():\n"
    let fix = "jaiROS translates Python launch files statically"
    _expect_error(
        head +
            "from launch.actions import OpaqueFunction\n" +
            "def setup(context):\n    return []\n" +
            gen +
            "    return LaunchDescription([OpaqueFunction(function=setup)])\n",
        "bad.launch.py:8: OpaqueFunction cannot be translated: " + fix,
        "XML or YAML launch or as a ros.App"
    )
    _expect_error(
        head +
            gen +
            "    sim = LaunchConfiguration('sim')\n    if sim:\n        pass\n" +
            "    return LaunchDescription([])\n",
        "bad.launch.py:6: an `if` statement on the substitution '$(var 'sim')' cannot be translated",
        "IfCondition"
    )
    _expect_error(
        head + gen + "    for x in LaunchConfiguration('names'):\n        pass\n",
        "bad.launch.py:5: a `for` loop over the substitution '$(var 'names')' cannot be translated",
        fix
    )
    _expect_error(
        head +
            gen +
            "    return LaunchDescription([LogInfo(msg=x) for x in LaunchConfiguration('n')])\n",
        "bad.launch.py:5: a comprehension over the substitution",
        fix
    )
    _expect_error(
        head + "import yaml\n" + gen + "    cfg = yaml.safe_load('a: 1')\n",
        "bad.launch.py:6: a call to `yaml.safe_load` cannot be translated",
        "only launch, launch_ros, os, os.path and ament_index_python calls are understood"
    )
    _expect_error(
        head + gen + "    v = LaunchConfiguration('x').perform(context)\n",
        "bad.launch.py:5: .perform() cannot be translated",
        "resolved by the launch system"
    )
    _expect_error(
        head +
            "def helper():\n    return context.perform_substitution(LaunchConfiguration('x'))\n" +
            gen +
            "    helper()\n",
        "bad.launch.py:5: the launch context (context.perform_substitution) cannot be translated",
        fix
    )
    _expect_error(
        head + gen + "    f = lambda: 1\n",
        "bad.launch.py:5: a lambda cannot be translated",
        fix
    )
    _expect_error(
        head +
            "from launch.actions import TimerAction\n" +
            "def later():\n    return []\n" +
            gen +
            "    return LaunchDescription([TimerAction(period=1.0, actions=later)])\n",
        "bad.launch.py:8: a Python callback (function later()) given as actions cannot be translated",
        fix
    )
    _expect_error(
        head + "class Helper:\n    pass\n" + gen + "    Helper()\n",
        "bad.launch.py:7: calling a class definition (line 4) cannot be translated",
        fix
    )
    _expect_error(
        head + gen + "    while True:\n        pass\n",
        "bad.launch.py:5: a `while` block cannot be translated",
        fix
    )
    _expect_error(
        head + gen + "    with open('x') as f:\n        pass\n",
        "bad.launch.py:5: a `with` block (such as open() reading a file) cannot be translated",
        fix
    )
    _expect_error(
        head +
            "from launch.actions import ExecuteLocal\n" +
            gen +
            "    ExecuteLocal(process_description=None)\n",
        "bad.launch.py:6: ExecuteLocal cannot be translated",
        "use ExecuteProcess"
    )
    _expect_error(
        head +
            gen +
            "    r = LaunchConfiguration('r')\n    return LaunchDescription([LogInfo(msg=f'robot {r}')])\n",
        "bad.launch.py:6: an f-string that formats the substitution '$(var 'r')' cannot be translated",
        "['prefix_', LaunchConfiguration('x')]"
    )
    _expect_error(
        head + gen + "    return LaunchDescription([LogInfo(msg=str(LaunchConfiguration('r')))])\n",
        "bad.launch.py:5: str() of the substitution '$(var 'r')' cannot be translated",
        fix
    )
    _expect_error(
        head + gen + "    same = LaunchConfiguration('a') == 'b'\n",
        "bad.launch.py:5: comparing the substitution '$(var 'a')' with `==` cannot be translated",
        "EqualsSubstitution"
    )
    _expect_error(
        head + "from launch.substitutions import FileContent\n" + gen + "    FileContent('x')\n",
        "bad.launch.py:6: `launch.substitutions.FileContent` is not supported",
        "XML or YAML launch"
    )
    _expect_error(
        head + "X = 1\n",
        "bad.launch.py:1: a Python launch file must define generate_launch_description()",
        ""
    )
    _expect_error(
        head + gen + "    return [LogInfo(msg='x')]\n",
        "bad.launch.py:4: generate_launch_description() returned a list, not a LaunchDescription",
        ""
    )
    _expect_error(head + gen + "    x = (1,\n", "bad.launch.py:", "invalid Python launch file")
    _expect_error(
        head + gen + "    x = 1 +\n",
        "bad.launch.py:5: invalid Python launch file",
        "unexpected"
    )
}
