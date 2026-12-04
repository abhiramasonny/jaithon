#: Controller nodes as ros2_control Jazzy makes them: lifecycle nodes without lifecycle services, whose
#: transitions run the controller's callbacks, including FAILURE, ERROR with on_error, and exceptions.
from jairos import LifecycleState, TransitionCallbackReturn
from jairos.control import ControllerInterface, ControllerNode, register_controller, STRICT, UNCONFIGURED, FINALIZED
from jairos.control.testing import ControlRig, arm_urdf
from std.test import assert_eq, assert_true, assert_false

class Moody extends ControllerInterface {
    pub var mode: str

    pub fn init(self) {
        super.init()
        self.mode = ""
    }

    pub fn on_configure(self, previous: LifecycleState) -> TransitionCallbackReturn {
        if self.mode == "error" { return TransitionCallbackReturn.ERROR }
        if self.mode == "fail" { return TransitionCallbackReturn.FAILURE }
        return TransitionCallbackReturn.SUCCESS
    }

    pub fn on_activate(self, previous: LifecycleState) -> TransitionCallbackReturn {
        if self.mode == "throw" { throw RuntimeError("boom") }
        return TransitionCallbackReturn.SUCCESS
    }

    pub fn on_error(self, previous: LifecycleState) -> TransitionCallbackReturn {
        return if self.mode == "fatal" {
            TransitionCallbackReturn.FAILURE
        } else {
            TransitionCallbackReturn.SUCCESS
        }
    }
}

register_controller("test/Moody", Moody)

fn test_controller_nodes_are_lifecycle_nodes() -> void {
    let rig = ControlRig(arm_urdf(1))
    let cm = rig.cm
    let c: any = cm.load_controller("moody", "test/Moody")
    let node: any = c.get_node()
    assert_true(node is ControllerNode)
    assert_eq(node.get_current_state().label, "unconfigured")
    rig.settle()
    assert_false(rig.probe.get_service_names_and_types().any(|s| s[0] == "/moody/get_state"))
    c.mode = "fail"
    assert_false(cm.configure_controller("moody"))
    assert_eq(node.get_current_state().label, "unconfigured")
    c.mode = "error"
    assert_false(cm.configure_controller("moody"))
    assert_eq(c.lifecycle_id, UNCONFIGURED)
    c.mode = "throw"
    assert_true(cm.configure_controller("moody"))
    assert_eq(node.get_current_state().label, "inactive")
    assert_false(cm.switch_controller(["moody"], [], STRICT)[0])
    assert_eq(c.lifecycle_id, UNCONFIGURED)
    c.mode = ""
    assert_true(cm.configure_controller("moody"))
    assert_true(cm.switch_controller(["moody"], [], STRICT)[0])
    assert_eq(node.get_current_state().label, "active")
    assert_true(cm.switch_controller([], ["moody"], STRICT)[0])
    assert_true(cm.unload_controller("moody"))
    assert_eq(c.lifecycle_id, FINALIZED)
    rig.close()
}
