#: rqt tools: graph, plot, console and reconfigure on an in-process graph, rendered headless and checked
#: through their models and the PNG they write.
from std.os import temp_dir
from std.io import read_bytes
from jairos import Context, Node, QoS, TimeSource, SingleThreadedExecutor, ParameterDescriptor
from jairos.msg.std_msgs import String
from jairos.msg.sensor_msgs import JointState
from jairos.image import decode_png
from jairos.rqt import graph_from_node, render_graph, save_png, png_bytes, RqtPlot, split_spec, field_value
from jairos.rqt import RqtConsole, severity_name, fetch_node_params, set_node_param, render_reconfigure
from std.test import assert_eq, assert_true, assert_false, assert_throws, assert_near

fn fresh() -> Context { return Context(args: [], time: TimeSource.manual_at()) }

fn quiet(ctx: Context, name: str, rosout: bool = false) -> Node {
    return Node(name, context: ctx, enable_rosout: rosout)
}

fn _colours(png: bytes) -> dict[int, int] {
    let img = decode_png(png, "rgba8")
    var seen: dict[int, int] = {}
    var i = 0
    while i + 3 < img.data.len() {
        let key = img.data[i] << 16 | img.data[i + 1] << 8 | img.data[i + 2]
        seen[key] = seen.get(key, 0) + 1
        i += 4 * 7
    }
    return seen
}

fn test_rqt_graph_both_modes_and_png() -> void {
    let ctx = fresh()
    let talker = quiet(ctx, "talker")
    let relay = quiet(ctx, "relay")
    let listener = quiet(ctx, "listener")
    let viewer = quiet(ctx, "_rqt_graph")
    talker.publisher(String, "/chatter")
    relay.subscribe(String, "/chatter", |m| null)
    relay.publisher(String, "/echo")
    listener.subscribe(String, "/echo", |m| null)
    listener.subscribe(String, "/chatter", |m| null)
    talker.publisher(String, "/unheard")
    let g = graph_from_node(viewer)
    assert_eq(sorted(g.names("node")), ["/listener", "/relay", "/talker"])
    assert_eq(sorted(g.names("topic")), ["/chatter", "/echo", "/unheard"])
    assert_eq(g.edges.len(), 6)
    assert_false(graph_from_node(viewer, hide_dead_sinks: true).names("topic").contains("/unheard"))
    let only = graph_from_node(viewer, mode: "nodes")
    assert_eq(only.names("topic"), [])
    assert_eq(
        sorted(only.edges.map(|e| only.items[e[0]].name + ">" + only.items[e[1]].name + ":" + e[2])),
        ["/relay>/listener:/echo", "/talker>/listener:/chatter", "/talker>/relay:/chatter"]
    )
    let image = render_graph(g)
    let layer = |name| g.items[g.index[(if name.starts_with("/c") or name.starts_with("/e") or name.starts_with("/u") {
        "topic:"
    } else {
        "node:"
    }) + name]].layer
    assert_eq(
        (layer("/talker"), layer("/chatter"), layer("/relay"), layer("/echo"), layer("/listener")),
        (0, 1, 2, 3, 4)
    )
    assert_true(image.width() > 400 and image.height() > 60)
    let path = temp_dir() + "/rqt_graph_test.png"
    save_png(image, path)
    let png = read_bytes(path)
    let back = decode_png(png)
    assert_eq((back.width, back.height), (image.width(), image.height()))
    let colours = _colours(png)
    assert_true(colours.has(0xFAFAFA) and colours.has(0x1E1E1E))
    ctx.shutdown()
}

fn test_rqt_console_filters_and_table() -> void {
    let ctx = fresh()
    let viewer = quiet(ctx, "_rqt_console")
    let console = RqtConsole()
    console.attach(viewer)
    let worker = quiet(ctx, "worker", rosout: true)
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(viewer)
    ex.add_node(worker)
    worker.get_logger().info("starting up")
    worker.get_logger().warn("battery low")
    worker.get_logger().error("motor stalled")
    ex.spin_all()
    assert_eq(console.entries.map(|e| e.message), ["starting up", "battery low", "motor stalled"])
    assert_eq(console.visible()[0].message, "motor stalled")
    console.min_level = 30
    assert_eq(console.visible().map(|e| severity_name(e.level)), ["Error", "Warn"])
    console.exclude = ["motor"]
    assert_eq(console.visible().map(|e| e.message), ["battery low"])
    console.exclude = []
    console.nodes = ["nobody"]
    assert_eq(console.visible().len(), 0)
    console.nodes = []
    console.min_level = 0
    let colours = _colours(png_bytes(console.render()))
    assert_true(colours.has(0xC81E1E) and colours.has(0xC88200))
    ctx.shutdown()
}

fn test_rqt_plot_fields_over_time() -> void {
    let clock = TimeSource.manual_at()
    let ctx = Context(args: [], time: clock)
    let viewer = quiet(ctx, "_rqt_plot")
    let arm = quiet(ctx, "arm")
    let joints = arm.publisher(JointState, "/joint_states")
    assert_eq(
        split_spec("/joint_states/position[1]", ["/joint", "/joint_states"]),
        ("/joint_states", ["position", "#1"])
    )
    assert_throws(ValueError, || split_spec("/nothing/x", ["/joint_states"]))
    assert_eq(field_value(JointState(position: [0.5, 2.5]), ["position", "#1"]), 2.5)
    assert_eq(field_value(JointState(position: [0.5]), ["position", "#4"]), null)
    let plot = RqtPlot(viewer, window: 100.0)
    plot.add("/joint_states/position[0]")
    plot.add("/joint_states/velocity[0]")
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(viewer)
    ex.add_node(arm)
    for i in 0..20 {
        let t = float(i) * 0.1
        joints.publish(JointState(name: ["j"], position: [t * t], velocity: [2.0 * t]))
        clock.advance(0.1)
        ex.spin_all()
    }
    assert_eq(plot.series[0].values.len(), 20)
    assert_near(plot.series[0].values[19], 3.61)
    assert_near(plot.series[1].values[10], 2.0)
    let image = plot.render(640, 400)
    assert_eq((image.width(), image.height()), (640, 400))
    assert_true(_colours(png_bytes(image)).len() > 8)
    ctx.shutdown()
}

fn test_rqt_reconfigure_reads_and_sets() -> void {
    let ctx = fresh()
    let viewer = quiet(ctx, "_rqt_reconfigure")
    let target = quiet(ctx, "tuned")
    target.declare_parameter(
        "gain",
        0.5,
        ParameterDescriptor(description: "proportional gain", range: (0.0, 2.0))
    )
    target.declare_parameter("enabled", true)
    target.declare_parameter("frame", "base_link", ParameterDescriptor(read_only: true))
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(viewer)
    ex.add_node(target)
    let wait = |f| ex.spin_until_future_complete(f, 5.0)
    let params = fetch_node_params(viewer, "/tuned", wait)
    let gain = params.entries.filter(|e| e.name == "gain")[0]
    assert_eq(
        (gain.value, gain.low, gain.high, gain.description),
        (0.5, 2.0 * 0.0, 2.0, "proportional gain")
    )
    assert_true(params.entries.filter(|e| e.name == "frame")[0].read_only)
    assert_eq(set_node_param(viewer, "/tuned", "gain", 1.5, wait), (true, ""))
    assert_false(set_node_param(viewer, "/tuned", "gain", 9.0, wait)[0])
    assert_eq(target.get_parameter("gain").value, 1.5)
    let image = render_reconfigure([fetch_node_params(viewer, "/tuned", wait)])
    let colours = _colours(png_bytes(image))
    assert_true(colours.has(0x286EC8))
    ctx.shutdown()
}
