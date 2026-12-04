#: nav2_util::LifecycleNode: a jaiROS LifecycleNode with Nav2's bond to the lifecycle manager, the
#: bond_heartbeat_period and autostart_node parameters, and cleanups on destruction.
from jairos import LifecycleNode, NodeOptions, Context, Parameter, ParameterType
from jairos.lifecycle import lifecycle_state
from .bond import Bond
from jainav2.msg.bond import Constants

pub let PRIMARY_STATE_UNCONFIGURED: int = 1
pub let PRIMARY_STATE_INACTIVE: int = 2
pub let PRIMARY_STATE_ACTIVE: int = 3
pub let PRIMARY_STATE_FINALIZED: int = 4

#: Declare `name` with `value` unless it is already declared (nav2_util::declare_parameter_if_not_declared).
pub fn declare_parameter_if_not_declared(
    node: any,
    name: str,
    value: any = null,
    descriptor: any = null
) -> void {
    if not node.has_parameter(name) { node.declare_parameter(name, value, descriptor) }
}

pub class Nav2LifecycleNode extends LifecycleNode {
    pub var bond: Bond?
    pub var bond_heartbeat_period: float
    var _autostart_timer: any

    pub fn init(
        self,
        name: str,
        namespace: str = "",
        context: Context? = null,
        parameter_overrides: dict[str, any] = {},
        options: NodeOptions? = null
    ) {
        super.init(
            name,
            namespace,
            context,
            parameter_overrides: parameter_overrides,
            options: options
        )
        self.bond = null
        self._autostart_timer = null
        let p = Constants.DISABLE_HEARTBEAT_TIMEOUT_PARAM
        if not self.has_parameter(p) { self.declare_parameter(p, true) }
        self.set_parameter_value(p, true)
        declare_parameter_if_not_declared(self, "bond_heartbeat_period", 0.1)
        self.bond_heartbeat_period = self.get_parameter("bond_heartbeat_period").value
        declare_parameter_if_not_declared(self, "autostart_node", false)
        if self.get_parameter("autostart_node").value { self.autostart() }
        self.get_logger().info(
            f"\n\t{self.get_name()} lifecycle node launched. \n\tWaiting on external lifecycle transitions to activate\n\tSee https://design.ros2.org/articles/node_lifecycle.html for more information."
        )
    }

    #: The value of parameter `name`, or `default` when it is declared without a value.
    pub fn param_or(self, name: str, default: any) -> any {
        try {
            return self.get_parameter(name).value
        } catch e: Error {
            return default
        }
    }

    #: Set an already declared parameter.
    pub fn set_parameter_value(self, name: str, value: any) -> void {
        self.set_parameters([Parameter(name, value)])
    }

    #: Configure then activate from a zero-period timer (nav2_util's autostart).
    pub fn autostart(self) -> void {
        self._autostart_timer = self.create_wall_timer(0.000001, || self.run_autostart())
    }

    pub fn run_autostart(self) -> void {
        self._autostart_timer.cancel()
        self.get_logger().info(f"Auto-starting node: {self.get_name()}")
        if self.configure().id != PRIMARY_STATE_INACTIVE {
            self.get_logger().error(f"Auto-starting node {self.get_name()} failed to configure!")
            return
        }
        if self.activate().id != PRIMARY_STATE_ACTIVE {
            self.get_logger().error(f"Auto-starting node {self.get_name()} failed to activate!")
        }
    }

    #: Start a bond named after this node on topic `bond` (when the heartbeat period is positive).
    pub fn create_bond(self) -> void {
        if self.bond_heartbeat_period > 0.0 {
            self.get_logger().info(f"Creating bond ({self.get_name()}) to lifecycle manager.")
            let b = Bond("bond", self.get_name(), self)
            b.set_heartbeat_period(self.bond_heartbeat_period)
            b.set_heartbeat_timeout(4.0)
            b.start()
            self.bond = b
        }
    }

    pub fn destroy_bond(self) -> void {
        if self.bond_heartbeat_period > 0.0 {
            self.get_logger().info(f"Destroying bond ({self.get_name()}) to lifecycle manager.")
            if self.bond is not null {
                self.bond?.destroy()
                self.bond = null
            }
        }
    }

    #: Deactivate and clean up whatever state the node is in (nav2_util's runCleanups).
    pub fn run_cleanups(self) -> void {
        if self.get_current_state().id == PRIMARY_STATE_ACTIVE { self.deactivate() }
        if self.get_current_state().id == PRIMARY_STATE_INACTIVE { self.cleanup() }
    }

    pub fn destroy_node(self) -> void {
        if self.destroyed { return }
        self.get_logger().info("Destroying")
        if self.context.ok() { self.run_cleanups() }
        self.destroy_bond()
        super.destroy_node()
    }
}

#: nav2_util::get_plugin_type_param: the `<name>.plugin` parameter of `node`, which must be set.
pub fn get_plugin_type_param(node: any, name: str) -> str {
    declare_parameter_if_not_declared(node, name + ".plugin", ParameterType.STRING)
    var v: any = null
    try {
        v = node.get_parameter(name + ".plugin").value
    } catch e: Error {
        v = null
    }
    if v is null {
        node.get_logger().fatal(f"Can not get 'plugin' param value for {name}")
        throw RuntimeError(f"No 'plugin' param for param ns {name}!")
    }
    return v
}
