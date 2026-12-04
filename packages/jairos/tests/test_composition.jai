#: Composition: components registered by name, containers in one isolate and one isolate per
#: component, the composition services, remaps and parameters for loaded nodes, and node options.
import jairos as ros
from jairos import Context, Node, NodeOptions, TimeSource, SingleThreadedExecutor, ComponentContainer, ComponentError, LoadRequest
from jairos import Parameter, LifecycleNode
from jairos.msg.composition_interfaces import LoadNode, UnloadNode, ListNodes
from jairos.msg.rcl_interfaces import Parameter as ParameterMsg
from jairos.msg.std_msgs import String
from std.time import monotonic_ns
from std.test import assert_eq, assert_true, assert_false, assert_throws

fn fresh() -> Context { return Context(args: [], time: TimeSource.manual_at()) }

class Plain extends Node {
    pub fn init(self) {
        super.init("plain")
        self.declare_parameter("rate", 1)
    }
}

fn test_registry_and_node_options() -> void {
    ros.register_component("test::Plain", Plain)
    assert_true(ros.component_types().contains("test::Plain"))
    let ctx = fresh()
    let opts = NodeOptions(["-r", "__node:=renamed", "-r", "__ns:=/ns"], {"rate": 7}, ctx)
    let n: Node = ros.load_component("", "test::Plain", opts)
    assert_eq(n.get_fully_qualified_name(), "/ns/renamed")
    assert_eq(n.get_parameter("rate").value, 7)
    assert_true(id(n.context) == id(ctx))
    assert_throws(ComponentError, || ros.find_component("", "test::Missing"))
    assert_throws(ComponentError, || ros.find_component("jairos.no_such_module", "x::Y"))
    let dynamic = ros.find_component("jairos.demos.composition", "composition::Talker")
    assert_true(dynamic != null)
    assert_true(ros.component_types().contains("composition::Listener"))
    assert_throws(ComponentError, || LoadRequest("p", "q", extra: {"bogus": true}))
    assert_throws(ComponentError, || LoadRequest("p", "q", log_level: 15))
    ctx.shutdown()
}

fn test_container_services_load_list_unload() -> void {
    let ctx = fresh()
    let container = ComponentContainer(context: ctx)
    let user = Node("loader", context: ctx, enable_rosout: false)
    container.executor.add_node(user)
    let load = user.client(LoadNode, "/ComponentManager/_container/load_node")
    let unload = user.client(UnloadNode, "/ComponentManager/_container/unload_node")
    let list_ = user.client(ListNodes, "/ComponentManager/_container/list_nodes")
    let r1 = load.call(
        LoadNode.Request(
            package_name: "jairos.demos.composition",
            plugin_name: "composition::Talker"
        ),
        2.0
    )
    assert_true(r1.success)
    assert_eq(r1.full_node_name, "/talker")
    assert_eq(r1.unique_id, 1)
    let r2 = load.call(
        LoadNode.Request(
            package_name: "jairos.demos.composition",
            plugin_name: "composition::Listener",
            node_name: "ears",
            node_namespace: "/robot",
            remap_rules: ["chatter:=/chatter"],
            log_level: 40
        ),
        2.0
    )
    assert_true(r2.success)
    assert_eq(r2.full_node_name, "/robot/ears")
    let bad = load.call(
        LoadNode.Request(
            package_name: "jairos.demos.composition",
            plugin_name: "composition::Nope"
        ),
        2.0
    )
    assert_false(bad.success)
    assert_true(bad.error_message.contains("no component named composition::Nope"))
    let listed = list_.call(ListNodes.Request(), 2.0)
    assert_eq(listed.full_node_names, ["/talker", "/robot/ears"])
    assert_eq(listed.unique_ids, [1, 2])
    let ears: any = container.loaded[2]
    ctx.domain.time.advance(ros.sec(1.0))
    container.executor.spin_all()
    ctx.domain.time.advance(ros.sec(1.0))
    container.executor.spin_all()
    assert_eq(ears.heard, ["Hello World: 1", "Hello World: 2"])
    assert_eq(ears.get_logger().get_effective_level(), ros.Severity.ERROR)
    assert_true(unload.call(UnloadNode.Request(unique_id: 1), 2.0).success)
    let missing = unload.call(UnloadNode.Request(unique_id: 1), 2.0)
    assert_false(missing.success)
    assert_eq(missing.error_message, "No node found with unique_id: 1")
    assert_eq(list_.call(ListNodes.Request(), 2.0).full_node_names, ["/robot/ears"])
    assert_false(user.get_node_names().contains("talker"))
    ctx.shutdown()
}

fn test_parameters_and_extra_arguments_through_load_node() -> void {
    let ctx = fresh()
    let container = ComponentContainer("container", context: ctx)
    ros.register_component("test::Plain", Plain)
    let pv = Parameter("rate", 30).to_parameter_msg()
    let extra = Parameter("use_intra_process_comms", true).to_parameter_msg()
    let resp = container.on_load(
        LoadNode.Request(
            plugin_name: "test::Plain",
            parameters: [pv],
            extra_arguments: [extra]
        ),
        LoadNode.Response()
    )
    assert_true(resp.success)
    let n: any = container.loaded[resp.unique_id]
    assert_eq(n.get_parameter("rate").value, 30)
    let wrong = Parameter("use_intra_process_comms", 1).to_parameter_msg()
    let refused = container.on_load(
        LoadNode.Request(plugin_name: "test::Plain", extra_arguments: [wrong]),
        LoadNode.Response()
    )
    assert_false(refused.success)
    assert_true(refused.error_message.contains("must be a bool"))
    ctx.shutdown()
}

fn test_manual_composition() -> void {
    let ctx = fresh()
    let container = ComponentContainer(context: ctx)
    let talker = ros.with_node_options(
        NodeOptions(context: ctx),
        || __prim__.import_module("jairos.demos.composition").Talker()
    )
    let listener = ros.with_node_options(
        NodeOptions(context: ctx),
        || __prim__.import_module("jairos.demos.composition").Listener()
    )
    assert_eq(container.add_node(talker), 1)
    assert_eq(container.add_node(listener), 2)
    ctx.domain.time.advance(ros.sec(1.0))
    container.executor.spin_all()
    assert_eq(listener.heard, ["Hello World: 1"])
    container.destroy()
    assert_true(talker.is_destroyed())
    ctx.shutdown()
}

fn test_isolated_container_runs_each_component_in_its_own_isolate() -> void {
    let ctx = Context(args: [])
    let container = ComponentContainer(context: ctx, isolated: true)
    let probe = Node("probe", context: ctx, enable_rosout: false)
    container.executor.add_node(probe)
    var heard: list[str] = []
    probe.subscribe(String, "/chatter", |m| heard.push(m.data))
    let (sid, sname) = container.load(
        LoadRequest("jairos.demos.composition", "composition::Server")
    )
    let (tid, tname) = container.load(
        LoadRequest(
            "jairos.demos.composition",
            "composition::Talker",
            "fast_talker"
        )
    )
    assert_eq(sname, "/Server")
    assert_eq(tname, "/fast_talker")
    assert_throws(
        ComponentError,
        || container.load(LoadRequest("jairos.demos.composition", "composition::Nope"))
    )
    let add = probe.client(ros.lookup("example_interfaces/srv/AddTwoInts"), "add_two_ints")
    assert_true(add.wait_for_service(5.0))
    let t0 = monotonic_ns()
    while heard.len() == 0 and monotonic_ns() - t0 < 5_000_000_000 {
        container.executor.spin_once(0.05)
    }
    assert_true(heard.len() >= 1)
    assert_eq(container.list().map(|p| p[1]), ["/Server", "/fast_talker"])
    assert_true(container.unload(sid))
    let t1 = monotonic_ns()
    while add.service_is_ready() and monotonic_ns() - t1 < 5_000_000_000 {
        probe.wait_for_graph_change(timeout: 0.05)
    }
    assert_false(add.service_is_ready())
    assert_true(container.unload(tid))
    ctx.shutdown()
}

class ManagedComponent extends LifecycleNode {
    pub fn init(self) { super.init("managed_component") }
}

fn test_composable_lifecycle_node() -> void {
    ros.register_component("test::Managed", ManagedComponent)
    let ctx = fresh()
    let container = ComponentContainer(context: ctx)
    let (id, name) = container.load(LoadRequest("", "test::Managed", node_namespace: "/arm"))
    assert_eq(name, "/arm/managed_component")
    let user = Node("lc_user", context: ctx, enable_rosout: false)
    container.executor.add_node(user)
    let srv_type = ros.lookup("lifecycle_msgs/srv/ChangeState")
    let change = user.client(srv_type, "/arm/managed_component/change_state")
    let req = srv_type.Request()
    req.transition.id = 1
    assert_true(change.call(req, 2.0).success)
    let n: any = container.loaded[id]
    assert_eq(n.get_current_state().label, "inactive")
    container.unload(id)
    assert_eq(n.get_current_state().label, "finalized")
    ctx.shutdown()
}
