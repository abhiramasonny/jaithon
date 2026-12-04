#: forward_command_controller and the position/velocity/effort group controllers: copy the latest
#: `std_msgs/Float64MultiArray` on `~/commands` into the claimed command interfaces every update.
from ...lifecycle import LifecycleState, TransitionCallbackReturn
from ...time import Time, Duration
from ...msg.std_msgs import Float64MultiArray
from ..hardware import ReturnType
from ..controller import ControllerInterface, InterfaceConfiguration, InterfaceConfigurationType, register_controller

#: forward_command_controller/ForwardCommandController: parameters `joints` and `interface_name`.
#: Subclasses fix the interface (`fixed_interface`) or list several per joint (`interface_names`).
pub class ForwardCommandController extends ControllerInterface {
    pub var joints: list[str]
    pub var interface_names: list[str]
    pub var fixed_interface: str
    pub var multi: bool
    pub var commands: list[float]
    pub var has_command: bool
    pub var sub: any
    pub var warned_at: int

    pub fn init(self) {
        self.base_setup()
        self.joints = []
        self.interface_names = []
        self.fixed_interface = self.interface_kind()
        self.multi = self.is_multi()
        self.commands = []
        self.has_command = false
        self.sub = null
        self.warned_at = -1
    }

    #: The interface every joint is commanded through, or "" to read `interface_name`.
    pub fn interface_kind(self) -> str { return "" }

    #: Whether the controller drives one joint through several `interface_names`.
    pub fn is_multi(self) -> bool { return false }

    pub fn on_init(self) -> TransitionCallbackReturn {
        if self.multi {
            self.param("joint", "")
            self.strings("interface_names")
        } else {
            self.strings("joints")
            if self.fixed_interface == "" { self.param("interface_name", "") }
        }
        return TransitionCallbackReturn.SUCCESS
    }

    pub fn on_configure(self, previous: LifecycleState) -> TransitionCallbackReturn {
        if self.multi {
            let j: str = self.param("joint", "")
            if j == "" {
                self.get_logger().error("'joint' parameter is empty")
                return TransitionCallbackReturn.ERROR
            }
            self.joints = [j]
            self.interface_names = self.strings("interface_names")
            if self.interface_names.is_empty() {
                self.get_logger().error("'interface_names' parameter is empty")
                return TransitionCallbackReturn.ERROR
            }
        } else {
            self.joints = self.strings("joints")
            if self.joints.is_empty() {
                self.get_logger().error("'joints' parameter was empty")
                return TransitionCallbackReturn.ERROR
            }
            let iface: str = if self.fixed_interface != "" {
                self.fixed_interface
            } else {
                self.param("interface_name", "")
            }
            if iface == "" {
                self.get_logger().error("'interface_name' parameter was empty")
                return TransitionCallbackReturn.ERROR
            }
            self.interface_names = [iface]
        }
        if self.sub == null {
            self.sub = self.get_node().subscribe(Float64MultiArray, "~/commands", self.on_commands)
        }
        self.get_logger().info("configure successful")
        return TransitionCallbackReturn.SUCCESS
    }

    fn on_commands(self, msg: Float64MultiArray) -> void {
        self.commands = msg.data
        self.has_command = true
    }

    pub fn command_interface_configuration(self) -> InterfaceConfiguration {
        var names: list[str] = []
        for j in self.joints {
            for i in self.interface_names { names.push(j + "/" + i) }
        }
        return InterfaceConfiguration(InterfaceConfigurationType.INDIVIDUAL, names)
    }

    pub fn on_activate(self, previous: LifecycleState) -> TransitionCallbackReturn {
        let want = self.joints.len() * self.interface_names.len()
        if self.command_interfaces.len() != want {
            self.get_logger().error(
                f"Expected {want} command interfaces, got {self.command_interfaces.len()}"
            )
            return TransitionCallbackReturn.ERROR
        }
        self.has_command = false
        self.commands = []
        self.get_logger().info("activate successful")
        return TransitionCallbackReturn.SUCCESS
    }

    pub fn on_deactivate(self, previous: LifecycleState) -> TransitionCallbackReturn {
        self.has_command = false
        self.commands = []
        return TransitionCallbackReturn.SUCCESS
    }

    pub fn update(self, time: Time, period: Duration) -> ReturnType {
        if not self.has_command or self.commands.all(|v| v != v) { return ReturnType.OK }
        let n = self.command_interfaces.len()
        if self.commands.len() != n {
            if self.warned_at < 0 or time.nanoseconds - self.warned_at > 1_000_000_000 {
                self.get_logger().error(
                    f"command size ({self.commands.len()}) does not match number of interfaces ({n})"
                )
                self.warned_at = time.nanoseconds
            }
            return ReturnType.ERROR
        }
        for i in 0..n { self.values[self.command_interfaces[i].slot] = self.commands[i] }
        return ReturnType.OK
    }
}

#: position_controllers/JointGroupPositionController: `joints`, position commands.
pub class JointGroupPositionController extends ForwardCommandController {
    pub fn interface_kind(self) -> str { return "position" }
}

#: velocity_controllers/JointGroupVelocityController: `joints`, velocity commands.
pub class JointGroupVelocityController extends ForwardCommandController {
    pub fn interface_kind(self) -> str { return "velocity" }
}

#: effort_controllers/JointGroupEffortController: `joints`, effort commands.
pub class JointGroupEffortController extends ForwardCommandController {
    pub fn interface_kind(self) -> str { return "effort" }
}

#: forward_command_controller/MultiInterfaceForwardCommandController: one `joint`, several `interface_names`.
pub class MultiInterfaceForwardCommandController extends ForwardCommandController {
    pub fn is_multi(self) -> bool { return true }
}

register_controller("forward_command_controller/ForwardCommandController", ForwardCommandController)
register_controller(
    "forward_command_controller/MultiInterfaceForwardCommandController",
    MultiInterfaceForwardCommandController
)
register_controller(
    "position_controllers/JointGroupPositionController",
    JointGroupPositionController
)
register_controller(
    "velocity_controllers/JointGroupVelocityController",
    JointGroupVelocityController
)
register_controller("effort_controllers/JointGroupEffortController", JointGroupEffortController)
