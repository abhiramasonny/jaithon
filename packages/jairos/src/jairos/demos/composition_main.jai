#: ROS 2's `composition` demo `manual_composition`: the four demo components built by hand and
#: spun in one executor, in the order the demo adds them.
from jairos.component import register_component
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

register_component("composition::ManualComposition", ManualComposition)
