#: `ros.App`: nodes in the launching isolate and in isolates, typed arguments, start order after a
#: lifecycle node is active, events and timers, includes, and sealed apps.
import std.os as os
from std.io.path import Path
from std.isolate import Priority
from std.test import assert_eq, assert_true, assert_false, fail
import jairos as ros
from jairos.testing import claim_test_domain
from jairos import Node, App, LaunchError, SealedError, Launcher, RunOptions
from jairos.msg.std_msgs import String

let DOMAIN: int = claim_test_domain()

class Counter extends Node {
    pub var seen: int

    pub fn init(self) {
        super.init("counter")
        self.seen = 0
        let gain = self.declare_parameter("gain", 1.0).value
        self.get_logger().info(f"gain is {gain}")
        self.subscribe(String, "chatter", fn(m: String) -> void { self.seen += 1 }, qos: 10)
    }
}

fn here() -> str { return Path(__prim__.function_source(here)[0]).parent().text }

fn setup_env() -> void {
    os.set_env("ROS_DOMAIN_ID", f"{DOMAIN}")
    os.set_env("ROS_LOG_DIR", f"{os.temp_dir()}/jairos_app_test_{os.pid()}")
}

fn cleanup() -> void { __prim__.shm_unlink(f"/jairos.{DOMAIN}.registry") }

fn errors_of(body: fn() -> any) -> list[str] {
    try {
        body()
    } catch e: LaunchError {
        return e.errors
    }
    fail("expected a LaunchError")
    return []
}

fn has(lines: list[str], needle: str) -> bool {
    for l in lines {
        if l.contains(needle) { return true }
    }
    return false
}

fn run_app(app: App, args: dict[str, any], timeout: float) -> list[str] {
    var lines: list[str] = []
    let plan = app.validate(args)
    Launcher(plan, RunOptions(timeout: timeout, sink: fn(line: str) -> void {
        lines.push(line)
    })).run()
    return lines
}

fn test_arguments_are_typed_and_checked() -> void {
    let app = App("typed")
    app.arg("rate", default: 10, arg_type: "int")
    app.arg("mode", default: "sim", choices: ["sim", "real"])
    app.arg("gain", arg_type: "float")
    let errs = errors_of(|| app.validate({"rate": "fast", "mode": "moon"}))
    let text = "\n".join(errs)
    assert_true(text.contains("'rate' must be an int, got 'fast'"), text)
    assert_true(text.contains("'moon', which is not one of: sim, real"), text)
    assert_true(text.contains("'gain' is required"), text)
    let plan = app.validate({"gain": 0.5})
    assert_eq(plan.arguments["rate"], "10")
    assert_eq(plan.arguments["gain"], "0.5")
}

fn test_static_errors_for_isolates_and_order() -> void {
    let app = App("bad")
    let errs = errors_of(|| app.node(Counter, isolate: "worker"))
    assert_true(errs[0].contains("its module is not on the module path"), errs[0])
    let app2 = App("bad2")
    app2.node(Counter, priority: Priority.HIGH)
    app2.component("jairos.demos.nodes", "demo_nodes_cpp::Talker", after: ["nobody"])
    let text = "\n".join(errors_of(|| app2.validate()))
    assert_true(text.contains("a priority needs an isolate of its own"), text)
    assert_true(text.contains("starts after 'nobody'"), text)
}

fn test_nodes_isolates_order_events_and_timers() -> void {
    setup_env()
    defer { cleanup() }
    let app = App("demo")
    let gain = app.arg("gain", default: 2.5, arg_type: "float")
    let talker_lc = app.component(
        "jairos.demos.nodes",
        "lifecycle::LifecycleTalker",
        autostart: true
    )
    let counter = app.node(Counter, params: {"gain": gain}, after: [talker_lc])
    let talker = app.component(
        "jairos.demos.nodes",
        "demo_nodes_cpp::Talker",
        isolate: "talk",
        priority: Priority.HIGH,
        after: [counter],
        remap: {"chatter": "/chatter"}
    )
    app.on_transition(talker_lc, goal: "active").log("lc talker is active")
    app.on_start(counter).log("counter is up")
    app.on_start(talker).timer(0.5).shutdown("test over")
    let lines = run_app(app, {"gain": 4.0}, 30.0)
    let order = [
        "Transition from state activating to active",
        "lc talker is active",
        "node /counter started in this process",
        "counter is up",
        "node /talker started in isolate 'talk'",
        "shutting down: test over",
    ]
    var at = 0
    for line in lines {
        if at < order.len() and line.contains(order[at]) { at += 1 }
    }
    assert_eq(at, order.len(), f"order broken at {at}: {lines}")
}

fn test_groups_and_includes() -> void {
    let app = App("grouped")
    let g = app.group(namespace: "robot1", remap: {"chatter": "/shared"}, params: {"gain": 3.0})
    g.component("jairos.demos.nodes", "demo_nodes_cpp::Listener", name: "ears")
    app.include(f"{here()}/fixtures/launch/child.launch.yaml", args: {"child_name": "kid"})
    let inner = App("inner")
    inner.arg("who", default: "x")
    inner.log(ros.config("who"))
    app.include(inner, args: {"who": "inner-app"})
    let plan = app.validate()
    let ears = plan.find_unit("ears") ?? (throw LaunchError(["no ears"]))
    assert_eq(ears.node, "/robot1/ears")
    assert_true(ears.node_args.contains("chatter:=/shared"), f"{ears.node_args}")
    assert_eq(ears.overrides["gain"], 3.0)
    assert_eq(plan.find_unit("/kids/kid")?.kind, "process")
    var logged: list[str] = []
    for s in plan.steps {
        if s.kind == "log" { logged.push(s.text) }
    }
    assert_eq(logged, ["inner-app"])
}

fn test_sealed_app_fixes_the_graph() -> void {
    setup_env()
    defer { cleanup() }
    let unmatched = App("sealed_bad", sealed: true)
    unmatched.component("jairos.demos.nodes", "demo_nodes_cpp::Listener", isolate: "ears")
    unmatched.timer(0.5).shutdown("done")
    let lines_bad = run_app_catching(unmatched)
    assert_true(
        has(lines_bad, "subscription to /chatter on /listener has no publisher in the app"),
        f"{lines_bad}"
    )
    assert_eq(lines_bad[lines_bad.len() - 1], "exit 1")
    let app = App("sealed", sealed: true)
    app.component("jairos.demos.nodes", "demo_nodes_cpp::Talker", isolate: "talk")
    app.component("jairos.demos.nodes", "demo_nodes_cpp::Listener", isolate: "ears")
    app.node(Counter)
    app.timer(1.5).shutdown("done")
    var lines: list[str] = []
    let plan = app.validate()
    let launcher = Launcher(plan, RunOptions(timeout: 10.0, sink: fn(line: str) -> void {
        lines.push(line)
    }))
    launcher.run()
    assert_true(has(lines, "node /talker started in isolate 'talk'"), f"{lines}")
    assert_true(has(lines, "shutting down: done"), f"{lines}")
    assert_false(has(lines, "[ERROR]"), f"{lines}")
}

fn run_app_catching(app: App) -> list[str] {
    var lines: list[str] = []
    let plan = app.validate()
    let code = Launcher(plan, RunOptions(timeout: 5.0, sink: fn(line: str) -> void {
        lines.push(line)
    })).run()
    lines.push(f"exit {code}")
    return lines
}

fn test_sealed_graph_refuses_new_endpoints() -> void {
    let ctx = ros.Context(args: [], host: false)
    let n = Node("sealer", context: ctx, enable_rosout: false)
    n.publisher(String, "a", qos: 1)
    ctx.domain.seal()
    var raised = false
    try {
        n.publisher(String, "b", qos: 1)
    } catch e: SealedError {
        raised = e.message.contains("cannot add publisher on /b")
    }
    assert_true(raised)
    var node_raised = false
    try {
        Node("late", context: ctx, enable_rosout: false)
    } catch e: SealedError {
        node_raised = true
    }
    assert_true(node_raised)
    ctx.shutdown()
}
