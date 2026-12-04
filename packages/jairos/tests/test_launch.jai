#: Launch: substitutions, conditions, the XML and YAML formats, static validation errors, the
#: vendored ROS 2 demo launch files, and running plans (events, respawn, signal escalation).
import std.os as os
from std.io import read_file
from std.io.path import Path
from std.test import assert_eq, assert_true, assert_false, assert_contains, fail
from jairos.testing import claim_test_domain
from jairos.launch.model import Description, Action, Sub, Cond, LaunchError, as_sub, arg_action, let_action, node_action, include_action, group_action, exec_action
from jairos.launch.subst import parse_sub, truth
from jairos.launch.plan import make_plan, PlanOptions, Plan, Unit, split_words
from jairos.launch.files import load_launch_file
from jairos.launch.frontend import load_xml_text, load_yaml_text
from jairos.launch.packages import package_index, jairos_root
from jairos.launch.runner import Launcher, RunOptions
from jairos.cli.launch_cmd import show_args

let DOMAIN: int = claim_test_domain()
let DOMAIN2: int = claim_test_domain()
let DOMAIN3: int = claim_test_domain()

fn here() -> str { return Path(__prim__.function_source(here)[0]).parent().text }

fn fixture(name: str) -> str { return f"{here()}/fixtures/launch/{name}" }

fn share(rel: str) -> str { return f"{jairos_root()}/share/{rel}" }

fn opts() -> PlanOptions {
    return PlanOptions(
        packages: {"fixture_pkg": f"{here()}/fixtures/launch"},
        log_dir: f"{os.temp_dir()}/jairos_launch_test_{os.pid()}",
        loader: load_launch_file
    )
}

fn plan_of(actions: list[Action], args: dict[str, str] = {}) -> Plan {
    return make_plan(Description(actions, fixture("inline.launch.xml")), args, opts())
}

fn errors_of(body: fn() -> any) -> list[str] {
    try {
        body()
    } catch e: LaunchError {
        return e.errors
    }
    fail("expected a LaunchError")
    return []
}

fn one_error(body: fn() -> any, needle: str) -> void {
    let errs = errors_of(body)
    for e in errs {
        if e.contains(needle) { return }
    }
    fail(f"no error mentions '{needle}': {errs}")
}

fn resolved(text: str, args: dict[str, str] = {}) -> str {
    let p = plan_of(
        [
            arg_action("x", "1"),
            arg_action("y", "two"),
            Action("log", {"message": parse_sub(text)}),
        ],
        args
    )
    return p.steps[0].text
}

fn test_substitution_parser() -> void {
    let s = parse_sub("a $(var x) $(eval '$(var y) + 1') $(env HOME /tmp) \\$(not)")
    assert_eq(s.parts.len(), 7)
    assert_eq(s.parts[6], " $(not)")
    one_error(|| parse_sub("$(nope x)"), "unknown substitution 'nope'")
    one_error(|| parse_sub("$(var x"), "missing its closing parenthesis")
    one_error(|| parse_sub("$(var 'x)"), "unterminated")
    assert_true(truth("True", "c"))
    assert_false(truth("0", "c"))
    one_error(|| truth("maybe", "c"), "'maybe' is not a boolean")
    assert_eq(split_words("a 'b c' \"d\\\"e\" f\\ g"), ["a", "b c", "d\"e", "f g"])
}

fn test_every_substitution() -> void {
    os.set_env("JAIROS_LAUNCH_ENV", "envval")
    assert_eq(resolved("$(var x)-$(arg y)"), "1-two")
    assert_eq(resolved("$(var x)", {"x": "9"}), "9")
    assert_eq(resolved("$(var missing fallback)"), "fallback")
    assert_eq(resolved("$(env JAIROS_LAUNCH_ENV)"), "envval")
    assert_eq(resolved("$(env JAIROS_LAUNCH_UNSET dflt)"), "dflt")
    assert_eq(resolved("[$(optenv JAIROS_LAUNCH_UNSET)]"), "[]")
    assert_eq(resolved("$(optenv JAIROS_LAUNCH_ENV other)"), "envval")
    assert_eq(resolved("$(find-pkg-share demo_nodes_cpp)"), share("demo_nodes_cpp"))
    assert_eq(resolved("$(find-pkg-share fixture_pkg)"), f"{here()}/fixtures/launch")
    assert_eq(resolved("$(find-pkg-prefix lifecycle)"), jairos_root())
    assert_eq(resolved("$(find-exec sh)"), os.which("sh") ?? "")
    assert_eq(
        resolved("$(exec-in-package talker demo_nodes_cpp)"),
        f"{jairos_root()}/lib/demo_nodes_cpp/talker"
    )
    assert_eq(resolved("$(dirname)"), f"{here()}/fixtures/launch")
    assert_eq(resolved("$(filename)"), fixture("inline.launch.xml"))
    assert_eq(resolved("$(command 'echo hi there')"), "hi there\n")
    assert_eq(resolved("$(eval '$(var x) + 2 * 3')"), "7")
    assert_eq(resolved("$(eval '\"$(var y)\" == \"two\"')"), "True")
    assert_eq(resolved("$(eval '1.5 * 2')"), "3.0")
    let a = resolved("$(anon node) $(anon node)")
    let parts = a.split(" ")
    assert_eq(parts[0], parts[1])
    assert_true(parts[0].starts_with("node_"))
    assert_eq(resolved("$(not true) $(not 0)"), "false true")
    assert_eq(resolved("$(and true 1) $(and true false)"), "true false")
    assert_eq(resolved("$(or false 0) $(or false true)"), "false true")
    assert_eq(resolved("$(equals 1 1.0) $(equals a b) $(equals True true)"), "true false true")
    assert_eq(resolved("$(not-equals a b)"), "true")
    assert_eq(resolved("$(ros-log-dir)"), opts().log_dir)
    assert_eq(resolved("$(path-join a b c)"), "a/b/c")
    let p = plan_of(
        [
            Action("set_parameter", {"name": Sub.text("gain"), "value": Sub.text("2.5")}),
            Action("log", {"message": parse_sub("$(param gain)")}),
        ]
    )
    assert_eq(p.steps[0].text, "2.5")
}

fn test_substitution_errors() -> void {
    one_error(|| resolved("$(var nope)"), "launch configuration 'nope' is not set")
    one_error(
        || resolved("$(env JAIROS_LAUNCH_UNSET)"),
        "environment variable 'JAIROS_LAUNCH_UNSET' is not set"
    )
    one_error(|| resolved("$(find-pkg-share no_such_pkg)"), "package 'no_such_pkg' not found")
    one_error(|| resolved("$(exec-in-package nope demo_nodes_cpp)"), "has no executable 'nope'")
    one_error(|| resolved("$(command 'sh -c \"exit 3\"')"), "exited with 3")
    one_error(|| resolved("$(eval '1 +')"), "$(eval '1 +')")
    one_error(|| resolved("$(find-exec no-such-program-xyz)"), "is not on PATH")
    one_error(|| resolved("$(var)"), "takes 1 to 2 arguments")
    one_error(|| resolved("$(param nothing)"), "no global parameter")
}

fn test_conditions() -> void {
    let shown = Action(
        "log",
        {"message": Sub.text("shown")},
        condition: Cond("if", [parse_sub("$(var x)")])
    )
    let hidden = Action(
        "log",
        {"message": Sub.text("hidden")},
        condition: Cond("unless", [parse_sub("$(var x)")])
    )
    let eq = Action(
        "log",
        {"message": Sub.text("eq")},
        condition: Cond("equals", [parse_sub("$(var y)"), Sub.text("two")])
    )
    let ne = Action(
        "log",
        {"message": Sub.text("ne")},
        condition: Cond("not-equals", [parse_sub("$(var y)"), Sub.text("two")])
    )
    let p = plan_of([arg_action("x", "true"), arg_action("y", "two"), shown, hidden, eq, ne])
    assert_eq(p.steps.map(|s| s.text), ["shown", "eq"])
    let q = plan_of([arg_action("x", "true"), arg_action("y", "two"), shown, hidden], {"x": "0"})
    assert_eq(q.steps.map(|s| s.text), ["hidden"])
    one_error(|| plan_of([arg_action("x", "yes please"), shown]), "is not a boolean")
}

fn test_xml_all_tags() -> void {
    os.set_env("JAIROS_TEST_B", "gone")
    os.set_env("JAIROS_TEST_PATH", "/base")
    let p = make_plan(load_launch_file(fixture("all_tags.launch.xml")), {}, opts())
    assert_eq(p.arguments["robot"], "r1")
    assert_eq(p.arguments["mode"], "sim")
    let names = p.units.map(|u| u.name)
    assert_eq(names, ["talker-1", "listener-2", "echoer", "listener-3", "component_container-4"])
    let talker = p.find_unit("/r1_ns/talker") ?? (throw LaunchError(["no talker"]))
    assert_eq(talker.output, "screen")
    assert_true(talker.respawn)
    assert_eq(talker.respawn_delay, 0.5)
    assert_eq(talker.env["JAIROS_TEST_A"], "a")
    assert_eq(talker.env["E"], "1")
    assert_false(talker.env.has("JAIROS_TEST_B"))
    assert_eq(talker.env["JAIROS_TEST_PATH"], "/base:/x")
    let cmd = talker.cmd
    let at = cmd.index("--ros-args")
    assert_eq(cmd[at - 2:at], ["--fast", "r1"])
    let ros_args = cmd[at + 1:]
    assert_contains(ros_args, "__node:=talker")
    assert_contains(ros_args, "__ns:=/r1_ns")
    assert_contains(ros_args, "chatter:=/global_chatter")
    assert_contains(ros_args, "a:=b")
    assert_contains(ros_args, fixture("params.yaml"))
    let generated = ros_args[ros_args.len() - 1]
    assert_true(generated.ends_with(".yaml"))
    let text = read_file(generated)
    assert_contains(text, "rate: 2.5")
    assert_contains(text, "use_sim_time: true")
    assert_contains(text, "nested.x: 1")
    assert_contains(text, "names: [a, b]")
    assert_eq(p.find_unit("/always")?.node, "/always")
    assert_eq(p.find_unit("echoer")?.cmd, ["echo", "r1"])
    let kid = p.find_unit("/kids/kid") ?? (throw LaunchError(["no kid"]))
    assert_eq(kid.overrides["depth"], 3)
    assert_eq(kid.overrides["label"], "only_here")
    let kinds = p.steps.map(|s| s.kind)
    assert_eq(kinds, ["start", "start", "start", "timer", "start", "timer", "start", "load"])
    assert_eq(p.steps[3].steps[0].text, "timer fired for r1")
    assert_eq(p.steps[3].period, 1.5)
    assert_eq(p.steps[5].steps[0].text, "child kid up")
    let load = p.steps[7]
    assert_eq(load.target, "/box")
    let spec = load.composables[0]
    assert_eq(spec.module_name, "jairos.demos.composition")
    assert_eq(spec.plugin, "composition::Talker")
    assert_eq(spec.name, "ctalker")
    assert_eq(spec.remaps, ["chatter:=c2"])
    assert_eq(spec.parameters["p"], 3)
    let extra = make_plan(
        load_launch_file(fixture("all_tags.launch.xml")),
        {"use_extra": "true", "robot": "r9"},
        opts()
    )
    assert_eq(
        extra.units.map(|u| u.name),
        ["talker-1", "listener-2", "echoer", "listener-3", "component_container-4"]
    )
    assert_eq(extra.find_unit("/r9_ns/talker")?.name, "talker-1")
    assert_eq(extra.units[1].node, "")
}

fn test_yaml_matches_xml_for_the_demo() -> void {
    let x = make_plan(
        load_launch_file(share("demo_nodes_cpp/launch/topics/talker_listener_launch.xml")),
        {},
        opts()
    )
    let y = make_plan(
        load_launch_file(share("demo_nodes_cpp/launch/topics/talker_listener_launch.yaml")),
        {},
        opts()
    )
    assert_eq(x.units.map(|u| u.cmd), y.units.map(|u| u.cmd))
    assert_eq(x.units.map(|u| u.output), ["screen", "screen"])
    let be = make_plan(
        load_launch_file(
            share("demo_nodes_cpp/launch/topics/talker_listener_best_effort_launch.yaml")
        ),
        {},
        opts()
    )
    assert_eq(be.units[1].cmd[be.units[1].cmd.len() - 1], "listener_best_effort")
    let srv = make_plan(
        load_launch_file(share("demo_nodes_cpp/launch/services/add_two_ints_launch.xml")),
        {},
        opts()
    )
    assert_eq(srv.units.map(|u| u.name), ["add_two_ints_server-1", "add_two_ints_client-2"])
}

fn test_format_errors() -> void {
    one_error(
        || load_xml_text("<launch><nodee pkg='a'/></launch>", "t.xml"),
        "unknown launch tag <nodee>"
    )
    one_error(
        || load_xml_text("<launch><node pkg='a' exec='b' colour='red'/></launch>", "t.xml"),
        "has no attribute 'colour'"
    )
    one_error(
        || load_xml_text("<launch><node exec='b'/></launch>", "t.xml"),
        "needs the attribute 'pkg'"
    )
    one_error(|| load_xml_text("<robot/>", "t.xml"), "root element must be <launch>")
    one_error(|| load_xml_text("<launch><log message='$(var'/></launch>", "t.xml"), "t.xml:1")
    one_error(
        || load_xml_text("<launch><node pkg='a' exec='b' if='x' unless='y'/></launch>", "t.xml"),
        "either 'if' or 'unless'"
    )
    one_error(|| load_yaml_text("launch:\n  - node: 3\n", "t.yaml"), "must be a mapping")
    one_error(|| load_yaml_text("nodes: []\n", "t.yaml"), "one key, 'launch'")
    let errs = errors_of(|| load_xml_text("<launch><a/><b/><c/></launch>", "t.xml"))
    assert_eq(errs.len(), 3)
}

fn test_validation_errors_are_collected_before_start() -> void {
    let errs = errors_of(
        || plan_of([arg_action("required"), arg_action("mode", "sim", choices: ["sim", "real"]), arg_action("count", "3", arg_type: "int"), node_action("no_such_package", "x"), node_action("demo_nodes_cpp", "no_such_exe"), node_action("demo_nodes_cpp", "talker").with_attr("name", Sub.text("bad name")), node_action("demo_nodes_cpp", "talker").with_attr("remappings", [(Sub.text("a b"), Sub.text("c"))]), include_action(fixture("missing.launch.xml")), exec_action(["no-such-program-xyz"])], {"mode": "fly", "count": "three", "unknown": "1"})
    )
    var joined = "\n".join(errs)
    for needle in [
        "launch argument 'required' is required",
        "'fly', which is not one of: sim, real",
        "'count' must be an int, got 'three'",
        "package 'no_such_package' not found",
        "has no executable 'no_such_exe'",
        "node name",
        "topic name",
        "missing.launch.xml does not exist",
        "executable 'no-such-program-xyz' is not on PATH",
        "launch argument 'unknown' is not declared",
    ] {
        if not joined.contains(needle) { fail(f"missing '{needle}' in:\n{joined}") }
    }
    assert_eq(errs.len(), 10)
}

fn test_include_arguments_and_scoping() -> void {
    one_error(
        || plan_of([include_action(fixture("child.launch.yaml"))]),
        "launch argument 'child_name' is required"
    )
    one_error(
        || plan_of([include_action(fixture("child.launch.yaml"), [("child_name", "k"), ("bogus", "1")])]),
        "argument 'bogus' is passed to"
    )
    let p = plan_of(
        [
            include_action(fixture("child.launch.yaml"), [("child_name", "k")]),
            Action("log", {"message": parse_sub("$(var inner fallback)")}),
        ]
    )
    assert_eq(p.steps[p.steps.len() - 1].text, "fallback")
    let g = plan_of(
        [
            group_action(
                [let_action("v", "in"), Action("log", {"message": parse_sub("$(var v)")})],
                "grp"
            ),
            Action("log", {"message": parse_sub("$(var v out)")}),
        ]
    )
    assert_eq(g.steps.map(|s| s.text), ["in", "out"])
}

fn test_start_order_validation() -> void {
    let a = node_action("demo_nodes_cpp", "talker").with_attr("id", "a").with_attr("after", ["b"])
    let b = node_action("demo_nodes_cpp", "listener").with_attr("id", "b").with_attr("after", ["a"])
    one_error(|| plan_of([a, b]), "start-order cycle")
    let c = node_action("demo_nodes_cpp", "talker").with_attr("after", ["ghost"])
    one_error(|| plan_of([c]), "starts after 'ghost'")
    let sealed = PlanOptions(log_dir: opts().log_dir, sealed: true, loader: load_launch_file)
    let errs = errors_of(
        || make_plan(Description([node_action("demo_nodes_cpp", "talker").with_attr("name", Sub.text("t")), node_action("demo_nodes_cpp", "listener").with_attr("name", Sub.text("t"))], ""), {}, sealed)
    )
    assert_true("\n".join(errs).contains("two nodes are named /t"))
    assert_true("\n".join(errs).contains("sealed apps run their nodes in this process"))
}

fn run_plan(p: Plan, timeout: float) -> list[str] {
    var lines: list[str] = []
    let l = Launcher(p, RunOptions(timeout: timeout, sink: fn(line: str) -> void {
        lines.push(line)
    }))
    l.run()
    return lines
}

fn has_line(lines: list[str], needle: str) -> bool {
    for l in lines {
        if l.contains(needle) { return true }
    }
    return false
}

fn test_run_events_respawn_and_signal_escalation() -> void {
    let marker = f"{os.temp_dir()}/jairos_launch_marker_{os.pid()}"
    if Path(marker).exists() { Path(marker).remove() }
    os.set_env("JAIROS_LAUNCH_MARKER", marker)
    let p = make_plan(load_launch_file(fixture("events.launch.xml")), {}, opts())
    let lines = run_plan(p, 20.0)
    let runs = read_file(marker).strip().split("\n").len()
    assert_true(runs >= 3, f"flaky ran {runs} times: {lines}")
    assert_true(has_line(lines, "[stubborn] stubborn up"), f"{lines}")
    assert_true(has_line(lines, "shutting down: enough"))
    assert_true(has_line(lines, "escalating to 'SIGTERM'"), f"{lines}")
    assert_true(has_line(lines, "[ERROR] [stubborn]: process has died"))
    Path(marker).remove()
}

fn test_run_handlers_and_timers() -> void {
    let first = exec_action(["sh", "-c", "echo first-out"]).with_attr("id", "first").with_attr("name", Sub.text("first")).with_attr(
        "output",
        Sub.text("screen")
    )
    let on_exit = Action(
        "on_event",
        {"event": "process_exit", "target": "first"},
        [
            Action("log", {"message": Sub.text("first is done")}),
            exec_action(["sh", "-c", "echo second-out"]).with_attr("name", Sub.text("second")).with_attr(
                "output",
                Sub.text("screen")
            ),
        ]
    )
    let on_start = Action(
        "on_event",
        {"event": "process_start", "target": "first"},
        [Action("log", {"message": Sub.text("first started")})]
    )
    let on_down = Action(
        "on_event",
        {"event": "shutdown", "target": ""},
        [Action("log", {"message": Sub.text("bye")})]
    )
    let p = plan_of([on_start, on_exit, on_down, first])
    let lines = run_plan(p, 20.0)
    for needle in [
        "first started",
        "[first] first-out",
        "first is done",
        "[second] second-out",
        "[INFO] [second]: process has finished cleanly",
    ] {
        assert_true(has_line(lines, needle), f"missing {needle}: {lines}")
    }
    assert_false(has_line(lines, "bye"))
}

fn test_run_vendored_demos_across_processes() -> void {
    os.set_env("ROS_DOMAIN_ID", f"{DOMAIN}")
    defer { __prim__.shm_unlink(f"/jairos.{DOMAIN}.registry") }
    let p = make_plan(
        load_launch_file(share("demo_nodes_cpp/launch/topics/talker_listener_launch.xml")),
        {},
        opts()
    )
    let lines = run_plan(p, 4.0)
    assert_true(has_line(lines, "[talker-1] [INFO]"), f"{lines}")
    assert_true(
        has_line(lines, "[listener-2] [INFO]") and has_line(lines, "I heard: [Hello World: 1]"),
        f"{lines}"
    )
    assert_true(has_line(lines, "[INFO] [listener-2]: process has finished cleanly"), f"{lines}")
    let s = make_plan(
        load_launch_file(share("demo_nodes_cpp/launch/services/add_two_ints_launch.xml")),
        {},
        opts()
    )
    let out = run_plan(s, 8.0)
    assert_true(has_line(out, "Result of add_two_ints: 5"), f"{out}")
    assert_true(
        has_line(out, "[INFO] [add_two_ints_client-2]: process has finished cleanly"),
        f"{out}"
    )
}

fn test_run_container_and_lifecycle_autostart() -> void {
    os.set_env("ROS_DOMAIN_ID", f"{DOMAIN2}")
    defer { __prim__.shm_unlink(f"/jairos.{DOMAIN2}.registry") }
    let p = make_plan(load_launch_file(fixture("composition.launch.xml")), {}, opts())
    let lines = run_plan(p, 15.0)
    for needle in [
        "Loaded node '/talker' in container '/my_container'",
        "Loaded node '/listener' in container '/my_container'",
        "[component_container-1] [INFO]",
        "I heard: [Hello World: 1]",
        "[INFO] [lifecycle_talker-2]: Transition from state activating to active",
        "Lifecycle publisher is active",
        "shutting down: composition done",
    ] {
        assert_true(has_line(lines, needle), f"missing {needle}: {lines}")
    }
}

fn test_show_args_matches_ros2() -> void {
    let golden = f"{here()}/golden/launch"
    for (file, name) in [
        (fixture("all_tags.launch.xml"), "all_tags"),
        (fixture("required_arg.launch.yaml"), "required_arg"),
        (share("demo_nodes_cpp/launch/topics/talker_listener_launch.xml"), "talker_listener"),
    ] {
        assert_eq(
            show_args(load_launch_file(file)) + "\n",
            read_file(f"{golden}/{name}.show_args.txt")
        )
    }
}

fn test_run_python_demo_launch_files() -> void {
    os.set_env("ROS_DOMAIN_ID", f"{DOMAIN3}")
    defer { __prim__.shm_unlink(f"/jairos.{DOMAIN3}.registry") }
    let s = make_plan(
        load_launch_file(share("demo_nodes_cpp/launch/services/add_two_ints_launch.py")),
        {},
        opts()
    )
    let out = run_plan(s, 20.0)
    assert_true(has_line(out, "Result of add_two_ints: 5"), f"{out}")
    assert_true(has_line(out, "shutting down: Shutdown action"), f"{out}")
    assert_true(
        has_line(out, "[INFO] [add_two_ints_server-1]: process has finished cleanly"),
        f"{out}"
    )
    let lc = make_plan(
        load_launch_file(share("lifecycle/launch/lifecycle_demo_launch.py")),
        {},
        opts()
    )
    let lines = run_plan(lc, 40.0)
    for needle in [
        "Transition from state activating to active",
        "data_callback: Lifecycle HelloWorld",
        "Node lc_talker has current state finalized.",
        "shutting down: Shutdown action",
    ] {
        assert_true(has_line(lines, needle), f"missing {needle}: {lines}")
    }
}
