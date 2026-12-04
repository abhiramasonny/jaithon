#: Controllers (controller_interface): the lifecycle every controller goes through, the interfaces it
#: asks for, chainable controllers with reference interfaces, and the registry controller types resolve in.
from ..lifecycle import LifecycleNode, LifecycleState, TransitionCallbackReturn
from ..node import Node
from ..runtime import Context
from ..params import ParameterType, ParameterUninitializedError
from ..time import Time, Duration
from ..log import Logger
from .hardware import ReturnType, PluginError, state_label, UNKNOWN, UNCONFIGURED, INACTIVE, ACTIVE, FINALIZED
from .resources import LoanedCommandInterface, LoanedStateInterface

#: How a controller names the interfaces it needs.
pub enum InterfaceConfigurationType { ALL, INDIVIDUAL, NONE }

#: The interfaces a controller claims: every one (ALL), the listed `names` (INDIVIDUAL) or none.
pub class InterfaceConfiguration {
    pub let type_: InterfaceConfigurationType
    pub let names: list[str]

    pub fn init(self, type_: InterfaceConfigurationType, names: list[str] = []) {
        self.type_ = type_
        self.names = names
    }
}

#: The base of every controller. The controller manager builds it through the registry, gives it a node
#: named after the controller (`get_node()`), then drives `on_init`, the lifecycle callbacks and `update`.
#: Claimed interfaces are in `command_interfaces` and `state_interfaces`, in the order the configurations list them.
#:
#: Subclasses define `init(self)` calling `super.init()`, and override (with `pub`) what they need.
pub class ControllerInterface {
    pub var name: str
    pub var type_name: str
    pub var node: Node?
    pub var lifecycle_id: int
    pub var command_interfaces: list[LoanedCommandInterface]
    pub var state_interfaces: list[LoanedStateInterface]
    pub var update_rate: int
    pub var is_async: bool
    pub var update_count: int
    pub var chainable: bool
    pub var chained_mode: bool
    pub var reference_names: list[str]
    pub var reference_slots: list[int]
    pub var values: list[float]
    pub var robot_description: str

    pub fn init(self) { self.base_setup() }

    #: Set the base fields; a subclass that is itself extended calls this instead of `super.init()`.
    pub fn base_setup(self) -> void {
        self.name = ""
        self.type_name = ""
        self.node = null
        self.lifecycle_id = UNKNOWN
        self.command_interfaces = []
        self.state_interfaces = []
        self.update_rate = 0
        self.is_async = false
        self.update_count = 0
        self.chainable = false
        self.chained_mode = false
        self.reference_names = []
        self.reference_slots = []
        self.values = []
        self.robot_description = ""
    }

    #: Declare parameters here; FAILURE or ERROR keeps the controller from loading.
    pub fn on_init(self) -> TransitionCallbackReturn { return TransitionCallbackReturn.SUCCESS }

    #: The command interfaces to claim on activation.
    pub fn command_interface_configuration(self) -> InterfaceConfiguration {
        return InterfaceConfiguration(InterfaceConfigurationType.NONE)
    }

    #: The state interfaces to read on activation.
    pub fn state_interface_configuration(self) -> InterfaceConfiguration {
        return InterfaceConfiguration(InterfaceConfigurationType.NONE)
    }

    #: unconfigured to inactive: read parameters, create publishers and subscriptions.
    pub fn on_configure(self, previous: LifecycleState) -> TransitionCallbackReturn {
        return TransitionCallbackReturn.SUCCESS
    }

    #: inactive to active, after the interfaces are claimed.
    pub fn on_activate(self, previous: LifecycleState) -> TransitionCallbackReturn {
        return TransitionCallbackReturn.SUCCESS
    }

    #: active to inactive, before the interfaces are released.
    pub fn on_deactivate(self, previous: LifecycleState) -> TransitionCallbackReturn {
        return TransitionCallbackReturn.SUCCESS
    }

    #: inactive to unconfigured.
    pub fn on_cleanup(self, previous: LifecycleState) -> TransitionCallbackReturn {
        return TransitionCallbackReturn.SUCCESS
    }

    #: Any state to finalized.
    pub fn on_shutdown(self, previous: LifecycleState) -> TransitionCallbackReturn {
        return TransitionCallbackReturn.SUCCESS
    }

    #: After a failed callback; SUCCESS returns to unconfigured.
    pub fn on_error(self, previous: LifecycleState) -> TransitionCallbackReturn {
        return TransitionCallbackReturn.SUCCESS
    }

    #: One control step, called by the controller manager between `read` and `write`.
    pub fn update(self, time: Time, period: Duration) -> ReturnType { return ReturnType.OK }

    #: Reference interface names (without the controller prefix) a chainable controller exports.
    pub fn on_export_reference_interfaces(self) -> list[str] { return [] }

    #: Called when another controller starts or stops claiming this controller's references.
    pub fn on_set_chained_mode(self, chained: bool) -> bool { return true }

    #: Whether this controller exports reference interfaces.
    pub fn is_chainable(self) -> bool { return self.chainable }

    #: Whether another controller currently drives this one's references.
    pub fn is_in_chained_mode(self) -> bool { return self.chained_mode }

    #: The node the controller manager created for this controller.
    pub fn get_node(self) -> Node {
        return self.node ?? (throw RuntimeError(f"controller {self.name} has no node yet"))
    }

    #: The node's logger.
    pub fn get_logger(self) -> Logger { return self.get_node().get_logger() }

    #: The current lifecycle state.
    pub fn get_lifecycle_state(self) -> LifecycleState {
        return LifecycleState(self.lifecycle_id, state_label(self.lifecycle_id))
    }

    #: The controller's update rate in Hz (0 means the controller manager's rate).
    pub fn get_update_rate(self) -> int { return self.update_rate }

    #: Parameter `name` of the controller node, declared with `default` when not declared yet.
    pub fn param(self, name: str, default: any) -> any {
        let n = self.get_node()
        if not n.has_parameter(name) { n.declare_parameter(name, default) }
        return n.get_parameter(name).value
    }

    #: Parameter `name` as a list of strings (empty when unset).
    pub fn strings(self, name: str) -> list[str] { return string_list_param(self.get_node(), name) }

    #: Parameter `name` as a list of floats (empty when unset).
    pub fn floats(self, name: str) -> list[float] { return float_list_param(self.get_node(), name) }

    #: Reference value `i` (in `on_export_reference_interfaces` order).
    pub fn get_reference(self, i: int) -> float { return self.values[self.reference_slots[i]] }

    #: Set reference value `i`.
    pub fn set_reference(self, i: int, value: float) -> void {
        self.values[self.reference_slots[i]] = value
    }
}

#: A controller whose inputs can come from another controller (references) instead of its topics.
#: `update` runs `update_reference_from_subscribers` (unless chained) then `update_and_write_commands`.
pub class ChainableControllerInterface extends ControllerInterface {
    #: Copy the latest topic input into the reference interfaces.
    pub fn update_reference_from_subscribers(self, time: Time, period: Duration) -> ReturnType {
        return ReturnType.OK
    }

    #: Compute and write commands from the reference interfaces.
    pub fn update_and_write_commands(self, time: Time, period: Duration) -> ReturnType {
        return ReturnType.OK
    }

    pub fn update(self, time: Time, period: Duration) -> ReturnType {
        if not self.chained_mode {
            let r = self.update_reference_from_subscribers(time, period)
            if r != ReturnType.OK { return r }
        }
        return self.update_and_write_commands(time, period)
    }
}

#: Parameter `name` of `node` as a list of strings (declared as a string array; empty when unset).
pub fn string_list_param(node: Node, name: str) -> list[str] {
    if not node.has_parameter(name) { node.declare_parameter(name, ParameterType.STRING_ARRAY) }
    try {
        let v: any = node.get_parameter(name).value
        if v == null { return [] }
        return v.map(|s| str(s))
    } catch e: ParameterUninitializedError {
        return []
    }
    return []
}

#: Parameter `name` of `node` as a list of floats (declared as a double array; empty when unset).
pub fn float_list_param(node: Node, name: str) -> list[float] {
    if not node.has_parameter(name) { node.declare_parameter(name, ParameterType.DOUBLE_ARRAY) }
    try {
        let v: any = node.get_parameter(name).value
        if v == null { return [] }
        return v.map(|x| float(x))
    } catch e: ParameterUninitializedError {
        return []
    }
    return []
}

#: The lifecycle node of a controller, as ros2_control Jazzy makes it: named after the controller,
#: without lifecycle services or transition events, its transitions running the controller's callbacks.
pub class ControllerNode extends LifecycleNode {
    pub var controller: ControllerInterface

    pub fn init(
        self,
        controller: ControllerInterface,
        name: str,
        namespace: str = "",
        context: Context? = null,
        cli_args: list[str] = []
    ) {
        super.init(name, namespace, context, cli_args, enable_communication_interface: false)
        self.controller = controller
    }

    pub fn on_configure(self, state: LifecycleState) -> TransitionCallbackReturn {
        return self.controller.on_configure(state)
    }

    pub fn on_cleanup(self, state: LifecycleState) -> TransitionCallbackReturn {
        return self.controller.on_cleanup(state)
    }

    pub fn on_activate(self, state: LifecycleState) -> TransitionCallbackReturn {
        return self.controller.on_activate(state)
    }

    pub fn on_deactivate(self, state: LifecycleState) -> TransitionCallbackReturn {
        return self.controller.on_deactivate(state)
    }

    pub fn on_shutdown(self, state: LifecycleState) -> TransitionCallbackReturn {
        return self.controller.on_shutdown(state)
    }

    pub fn on_error(self, state: LifecycleState) -> TransitionCallbackReturn {
        return self.controller.on_error(state)
    }
}

var _controllers: dict[str, any] = {}

#: Register `factory` (a controller class whose `init` takes no arguments) as controller type `type_name`,
#: such as `"joint_trajectory_controller/JointTrajectoryController"`.
pub fn register_controller(type_name: str, factory: any) -> void {
    _controllers[type_name] = factory
}

#: Every registered controller type, sorted.
pub fn controller_types() -> list[str] { return sorted(_controllers.keys()) }

#: Build a controller of type `type_name`.
pub fn make_controller(type_name: str) -> ControllerInterface {
    let f = _controllers.get(type_name)
    if f == null {
        throw PluginError(
            f"controller type '{type_name}' is not registered; known: {', '.join(controller_types())}"
        )
    }
    let c: ControllerInterface = (f ?? (throw PluginError(type_name)))()
    c.type_name = type_name
    return c
}
