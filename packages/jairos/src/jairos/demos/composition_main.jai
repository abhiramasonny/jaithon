#: ROS 2's `composition` demo `manual_composition`: the four demo components built by hand and
#: spun in one executor, in the order the demo adds them.
import jairos as ros
from jairos import Node
from jairos import NodeOptions, with_node_options
from jairos.component import register_component, find_component, component_types
from jairos.demos.composition import Talker, Listener, Server, Client

#: The talker; the listener, server and client spin in the same executor after it.
pub class ManualComposition extends Talker {
    pub var others: list[any]

    pub fn init(self) {
        super.init()
        self.others = [Listener(), Server(), Client()]
    }

    #: Add the other three nodes behind this one.
    pub fn spin_driver(self, executor: any) -> bool {
        for n in self.others { executor.add_node(n) }
        return false
    }
}

#: `dlopen_composition <library> ...`: each argument is `module[:plugin]` (a jaiROS component
#: library is a module); every named component, or every component the module registers, is
#: instantiated and spun in one executor. The loader itself is a hidden node.
pub class DlopenComposition extends Node {
    pub var nodes: list[any]

    pub fn init(self) {
        super.init("_dlopen_composition", start_parameter_services: false)
        let log = ros.get_logger("dlopen_composition")
        self.nodes = []
        for arg in ros.default_context().args.unparsed {
            log.info(f"Load library {arg}")
            let at = arg.find(":")
            let lib = if at < 0 { arg } else { arg.slice(0, at) }
            let before = component_types()
            __prim__.import_module(lib)
            let plugins = if at >= 0 {
                [arg.slice(at + 1, arg.len())]
            } else {
                component_types().filter(|t| not before.contains(t))
            }
            for plugin in plugins {
                log.info(f"Instantiate class rclcpp_components::NodeFactoryTemplate<{plugin}>")
                let factory = find_component(lib, plugin)
                self.nodes.push(with_node_options(NodeOptions([], {}, self.context), factory))
            }
        }
    }

    #: The loaded components spin in this executor.
    pub fn spin_driver(self, executor: any) -> bool {
        for n in self.nodes { executor.add_node(n) }
        return false
    }
}

register_component("composition::ManualComposition", ManualComposition)
register_component("composition::DlopenComposition", DlopenComposition)
