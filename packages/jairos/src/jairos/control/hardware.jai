#: Hardware components (hardware_interface): SystemInterface, ActuatorInterface and SensorInterface with
#: their lifecycle, interface access by name or slot, and the plugin registry `<plugin>` names resolve in.
from ..lifecycle import LifecycleState, TransitionCallbackReturn
from ..log import Logger, get_logger
from ..time import Time, Duration
from .description import HardwareInfo, InterfaceInfo

#: What `read`, `write`, `update` and mode switches return (`hardware_interface::return_type`).
pub enum ReturnType { OK, ERROR, DEACTIVATE }

#: The lifecycle_msgs ids hardware components and controllers move through.
pub const UNKNOWN: int = 0
pub const UNCONFIGURED: int = 1
pub const INACTIVE: int = 2
pub const ACTIVE: int = 3
pub const FINALIZED: int = 4

#: The label of lifecycle state `id`.
pub fn state_label(id: int) -> str {
    if id == UNCONFIGURED { return "unconfigured" }
    if id == INACTIVE { return "inactive" }
    if id == ACTIVE { return "active" }
    if id == FINALIZED { return "finalized" }
    return "unknown"
}

#: The id of a lifecycle state label, or -1.
pub fn state_id(label: str) -> int {
    let l = label.lower()
    if l == "unconfigured" { return UNCONFIGURED }
    if l == "inactive" { return INACTIVE }
    if l == "active" { return ACTIVE }
    if l == "finalized" { return FINALIZED }
    if l == "unknown" { return UNKNOWN }
    return -1
}

#: An interface a component exports beyond its description: `<prefix>/<info.name>`.
pub class InterfaceDescription {
    pub let prefix_name: str
    pub let info: InterfaceInfo

    pub fn init(self, prefix_name: str, info: InterfaceInfo) {
        self.prefix_name = prefix_name
        self.info = info
    }

    #: The full interface name.
    pub fn get_name(self) -> str { return self.prefix_name + "/" + self.info.name }
}

#: The base of every hardware component. Subclass `SystemInterface`, `ActuatorInterface` or
#: `SensorInterface`, override the callbacks you need, and register the class with `register_hardware`.
#:
#: Values live in the resource manager's flat `values` list; `state_slots` and `command_slots` map each
#: interface name of this component to its slot. `get_state`/`set_command` go through the name, the
#: `*_slot` lookups let `read`/`write` index `values` directly.
pub class HardwareComponent {
    pub var info: HardwareInfo
    pub var lifecycle_id: int
    pub var values: list[float]
    pub var state_slots: dict[str, int]
    pub var command_slots: dict[str, int]
    pub var logger: Logger
    pub var last_rw_ns: int
    pub var rw_due: bool
    pub var rw_period: Duration

    pub fn init(self) { self.base_setup() }

    #: Set the base fields; a subclass that is itself extended calls this instead of `super.init()`.
    pub fn base_setup(self) -> void {
        self.rw_due = true
        self.rw_period = Duration()
        self.info = HardwareInfo("", "system")
        self.lifecycle_id = UNKNOWN
        self.values = []
        self.state_slots = {}
        self.command_slots = {}
        self.logger = get_logger("resource_manager")
        self.last_rw_ns = -1
    }

    #: Called once with the parsed description; return FAILURE or ERROR to refuse it.
    pub fn on_init(self, info: HardwareInfo) -> TransitionCallbackReturn {
        return TransitionCallbackReturn.SUCCESS
    }

    #: unconfigured to inactive: connect to the hardware.
    pub fn on_configure(self, previous: LifecycleState) -> TransitionCallbackReturn {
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

    #: inactive to active: start accepting commands.
    pub fn on_activate(self, previous: LifecycleState) -> TransitionCallbackReturn {
        return TransitionCallbackReturn.SUCCESS
    }

    #: active to inactive.
    pub fn on_deactivate(self, previous: LifecycleState) -> TransitionCallbackReturn {
        return TransitionCallbackReturn.SUCCESS
    }

    #: After a callback, `read` or `write` failed; SUCCESS returns to unconfigured, anything else finalizes.
    pub fn on_error(self, previous: LifecycleState) -> TransitionCallbackReturn {
        return TransitionCallbackReturn.SUCCESS
    }

    #: State interfaces to export beyond the description.
    pub fn export_unlisted_state_interface_descriptions(self) -> list[InterfaceDescription] {
        return []
    }

    #: Command interfaces to export beyond the description.
    pub fn export_unlisted_command_interface_descriptions(self) -> list[InterfaceDescription] {
        return []
    }

    #: Check that the command interfaces about to be claimed (`start`) and released (`stop`) form a valid mode.
    pub fn prepare_command_mode_switch(self, start: list[str], stop: list[str]) -> ReturnType {
        return ReturnType.OK
    }

    #: Switch the hardware to the mode prepared by `prepare_command_mode_switch`.
    pub fn perform_command_mode_switch(self, start: list[str], stop: list[str]) -> ReturnType {
        return ReturnType.OK
    }

    #: Read the hardware into the state interfaces.
    pub fn read(self, time: Time, period: Duration) -> ReturnType { return ReturnType.OK }

    #: Write the command interfaces to the hardware.
    pub fn write(self, time: Time, period: Duration) -> ReturnType { return ReturnType.OK }

    #: The parsed `<ros2_control>` element.
    pub fn get_hardware_info(self) -> HardwareInfo { return self.info }

    #: The component name.
    pub fn get_name(self) -> str { return self.info.name }

    #: `system`, `actuator` or `sensor`.
    pub fn get_type(self) -> str { return self.info.type_ }

    #: The plugin this component was made from.
    pub fn get_plugin_name(self) -> str { return self.info.hardware_plugin_name }

    #: The current lifecycle state.
    pub fn get_lifecycle_state(self) -> LifecycleState {
        return LifecycleState(self.lifecycle_id, state_label(self.lifecycle_id))
    }

    #: The component's logger.
    pub fn get_logger(self) -> Logger { return self.logger }

    #: Whether state interface `name` belongs to this component.
    pub fn has_state(self, name: str) -> bool { return self.state_slots.has(name) }

    #: Whether command interface `name` belongs to this component.
    pub fn has_command(self, name: str) -> bool { return self.command_slots.has(name) }

    #: The value of state interface `name`.
    pub fn get_state(self, name: str) -> float { return self.values[self.state_slot(name)] }

    #: Set state interface `name`.
    pub fn set_state(self, name: str, value: float) -> void {
        self.values[self.state_slot(name)] = value
    }

    #: The value of command interface `name`.
    pub fn get_command(self, name: str) -> float { return self.values[self.command_slot(name)] }

    #: Set command interface `name`.
    pub fn set_command(self, name: str, value: float) -> void {
        self.values[self.command_slot(name)] = value
    }

    #: The slot of state interface `name` in `values`.
    pub fn state_slot(self, name: str) -> int {
        let s = self.state_slots.get(name)
        if s == null { throw KeyError(f"{self.info.name} has no state interface '{name}'") }
        return s ?? 0
    }

    #: The slot of command interface `name` in `values`.
    pub fn command_slot(self, name: str) -> int {
        let s = self.command_slots.get(name)
        if s == null { throw KeyError(f"{self.info.name} has no command interface '{name}'") }
        return s ?? 0
    }
}

#: A multi-joint component such as a robot arm (`type="system"`).
pub class SystemInterface extends HardwareComponent { }

#: A single-joint component (`type="actuator"`).
pub class ActuatorInterface extends HardwareComponent { }

#: A read-only component (`type="sensor"`): it has no command interfaces and `write` is never called.
pub class SensorInterface extends HardwareComponent { }

#: A plugin name that resolves to no registered hardware or controller.
pub class PluginError extends RuntimeError {
    pub fn init(self, message: str) { RuntimeError.init(self, message) }
}

var _hardware: dict[str, any] = {}

#: Register `factory` (a component class whose `init` takes no arguments) under `plugin`, the text of
#: `<hardware><plugin>` (pluginlib's `PLUGINLIB_EXPORT_CLASS`). Do it at the top level of the defining module.
pub fn register_hardware(plugin: str, factory: any) -> void { _hardware[plugin] = factory }

#: Every registered hardware plugin, sorted.
pub fn hardware_types() -> list[str] { return sorted(_hardware.keys()) }

#: Build hardware plugin `plugin`.
pub fn make_hardware(plugin: str) -> HardwareComponent {
    let f = _hardware.get(plugin)
    if f == null {
        throw PluginError(
            f"hardware plugin '{plugin}' is not registered; known: {', '.join(hardware_types())}"
        )
    }
    return (f ?? (throw PluginError(plugin)))()
}
