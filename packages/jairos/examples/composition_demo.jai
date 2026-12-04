#: The ROS 2 composition demo in three forms: manual composition (nodes built in main and added to
#: one container), dynamic composition (components loaded by name through the container's
#: `~/_container/load_node` service, like `ros2 component load`), and an isolated container that
#: runs each component in its own isolate.
#:     ./jaithon run packages/jairos/examples/composition_demo.jai
import jairos as ros
from jairos import Node, NodeOptions, ComponentContainer, LoadRequest
from jairos.demos.composition import Talker, Listener
from jairos.msg.composition_interfaces import LoadNode, ListNodes, UnloadNode
from std.isolate import is_main

fn spin_for(container: ComponentContainer, seconds: float) -> void {
    let time = container.node.context.domain.time
    let stop_at = time.steady_ns() + int(seconds * 1e9)
    while time.steady_ns() < stop_at { container.executor.spin_once(0.05) }
}

if is_main() {
    ros.init()
    let log = ros.get_logger("composition_demo")

    log.info("manual composition: Talker and Listener built here, sharing one executor")
    let manual = ComponentContainer("manual_composition")
    manual.add_node(Talker())
    manual.add_node(Listener())
    spin_for(manual, 2.2)
    manual.destroy()

    log.info("dynamic composition: components loaded by name through the container's services")
    let container = ComponentContainer()
    let cli = Node("component_cli")
    container.executor.add_node(cli)
    let load = cli.client(LoadNode, "/ComponentManager/_container/load_node")
    for plugin in ["composition::Talker", "composition::Listener", "composition::Server", "composition::Client"] {
        let r = load.call(
            LoadNode.Request(package_name: "jairos.demos.composition", plugin_name: plugin),
            5.0
        )
        log.info(
            f"Loaded component {r.unique_id} into '/ComponentManager' container node as '{r.full_node_name}'"
        )
    }
    spin_for(container, 2.2)
    let listed = cli.client(ListNodes, "/ComponentManager/_container/list_nodes").call(
        ListNodes.Request(),
        5.0
    )
    for i in 0..listed.unique_ids.len() {
        log.info(f"  {listed.unique_ids[i]}  {listed.full_node_names[i]}")
    }
    let unload = cli.client(UnloadNode, "/ComponentManager/_container/unload_node")
    for id in listed.unique_ids { unload.call(UnloadNode.Request(unique_id: id), 5.0) }
    container.destroy()

    log.info("isolated container: each component in its own isolate")
    let isolated = ComponentContainer("isolated_container", isolated: true)
    isolated.load(LoadRequest("jairos.demos.composition", "composition::Talker"))
    isolated.load(LoadRequest("jairos.demos.composition", "composition::Listener"))
    spin_for(isolated, 2.2)
    isolated.destroy()
    ros.shutdown()
}
