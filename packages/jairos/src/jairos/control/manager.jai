#: The controller manager: a node that owns the resource manager and the controllers, serves the
#: controller_manager services, and runs read, update and write at `update_rate` (timer or real-time loop).
import std.gc as gc
from std.time import Rate as SteadyRate, monotonic_ns
from ..node import Node
from ..runtime import Context
from ..qos import QoS, Durability
from ..time import Time, Duration
from ..lifecycle import LifecycleState, TransitionCallbackReturn, InvalidTransitionError
from ..msg.std_msgs import String
from ..msg.lifecycle_msgs import State as LifecycleStateMsg
import jairos.msg.controller_manager_msgs as cmm
import jairos.control.standard as _standard
from .hardware import ReturnType, PluginError, state_label, state_id, UNKNOWN, UNCONFIGURED, INACTIVE, ACTIVE, FINALIZED
from .resources import ResourceManager, ResourceError
from .controller import ControllerInterface, ControllerNode, InterfaceConfigurationType, make_controller, controller_types, string_list_param
from ..diagnostics.updater import Updater, DiagnosticStatusWrapper, OK as DIAG_OK, WARN as DIAG_WARN

#: `SwitchController` strictness values.
pub const BEST_EFFORT: int = 1
pub const STRICT: int = 2

#: A controller manager operation that failed (unknown controller, wrong state, bad switch).
pub class ControllerManagerError extends RuntimeError {
    pub fn init(self, message: str) { RuntimeError.init(self, message) }
}

#: What the manager keeps per loaded controller.
pub class ControllerSpec {
    pub let name: str
    pub let type_name: str
    pub let controller: ControllerInterface
    pub var last_update_ns: int

    pub fn init(self, name: str, type_name: str, controller: ControllerInterface) {
        self.name = name
        self.type_name = type_name
        self.controller = controller
        self.last_update_ns = -1
    }
}

#: Timing of the real-time loop: cycles, ticks missed by a whole period, and the worst lateness.
pub class LoopStats {
    pub var cycles: int
    pub var missed: int
    pub var max_late_ns: int
    pub var max_cycle_ns: int

    pub fn init(self) {
        self.cycles = 0
        self.missed = 0
        self.max_late_ns = 0
        self.max_cycle_ns = 0
    }
}

fn _sorted_names(names: list[str]) -> list[str] { return sorted(names) }

#: The controller manager node (`controller_manager/ControllerManager`, what `ros2_control_node` runs).
#:
#: Parameters: `update_rate` (Hz, default 100), `robot_description` (URDF with `<ros2_control>` tags;
#: else it waits for `~/robot_description`), `<controller>.type`, `<controller>.params_file`,
#: `hardware_components_initial_state.unconfigured` / `.inactive` (components not to activate at start),
#: `plugin_modules` (modules imported at start so their controllers and hardware register), and
#: `gc_pause_budget_us` (incremental GC slice for the real-time loop, default 200), and
#: `enforce_command_limits` (limit commands to the URDF and interface limits before `write` and throw on an
#: out-of-bounds actual position, default false as Jazzy).
#:
#: ```
#: let cm = ControllerManager(robot_description: urdf, parameter_overrides: {"update_rate": 500})
#: cm.load_controller("joint_state_broadcaster", "joint_state_broadcaster/JointStateBroadcaster")
#: cm.configure_controller("joint_state_broadcaster")
#: cm.switch_controller(["joint_state_broadcaster"], [], STRICT)
#: ```
pub class ControllerManager extends Node {
    pub var resource_manager: ResourceManager
    pub var controllers: dict[str, ControllerSpec]
    pub var load_order: list[str]
    pub var active_order: list[ControllerSpec]
    pub var rate_hz: int
    pub var loop_timer: any
    pub var last_cycle_ns: int
    pub var stats: LoopStats
    pub var stopping: bool
    pub var enforce_limits: bool
    pub var activity_pub: any
    pub var description_sub: any
    pub var robot_description: str
    pub var diagnostics: Updater

    #: Create the manager. `robot_description` (or the parameter of that name) loads the hardware at once.
    #: `timer: false` leaves the loop to `step`, `run_realtime` or an executor driver (`spin_driver`).
    pub fn init(
        self,
        robot_description: str = "",
        name: str = "controller_manager",
        namespace: str = "",
        context: Context? = null,
        parameter_overrides: dict[str, any] = {},
        timer: bool = true
    ) {
        super.init(name, namespace, context, [], true, true, parameter_overrides)
        self.resource_manager = ResourceManager()
        self.controllers = {}
        self.load_order = []
        self.active_order = []
        self.stats = LoopStats()
        self.stopping = false
        self.last_cycle_ns = -1
        self.loop_timer = null
        self.description_sub = null
        self.robot_description = ""
        self.rate_hz = self.declare_parameter("update_rate", 100).value
        if self.rate_hz <= 0 {
            throw ControllerManagerError(f"update_rate must be positive, got {self.rate_hz}")
        }
        self.declare_parameter("robot_description", "")
        self.declare_parameter("gc_pause_budget_us", 200)
        self.enforce_limits = self.declare_parameter("enforce_command_limits", false).value
        self.resource_manager.limit_on_set = self.enforce_limits
        self.resource_manager.set_period = 1.0 / float(self.rate_hz)
        for m in string_list_param(self, "plugin_modules") { __prim__.import_module(m) }
        let latched = QoS(1, durability: Durability.TRANSIENT_LOCAL)
        self.activity_pub = self.publisher(
            cmm.ControllerManagerActivity,
            "~/activity",
            qos: latched
        )
        self.add_services()
        self.diagnostics = Updater(self)
        self.diagnostics.set_hardware_id("ros2_control")
        self.diagnostics.add("Controllers Activity", self.diagnose_controllers)
        self.diagnostics.add("Hardware Components Activity", self.diagnose_hardware)
        let desc = if robot_description != "" {
            robot_description
        } else {
            self.get_parameter("robot_description").value
        }
        if desc != "" {
            self.init_resource_manager(desc)
        } else {
            self.description_sub = self.subscribe(
                String,
                "~/robot_description",
                self.on_robot_description,
                qos: latched
            )
            self.get_logger().info(
                "Waiting for data on 'robot_description' topic to finish initialization"
            )
        }
        if timer {
            self.loop_timer = self.create_wall_timer(1.0 / float(self.rate_hz), self.on_timer)
        }
    }

    fn on_robot_description(self, msg: String) -> void {
        if self.resource_manager.is_urdf_already_loaded() {
            self.get_logger().warn(
                "ResourceManager has already loaded a urdf. Ignoring attempt to reload a robot description."
            )
            return
        }
        self.init_resource_manager(msg.data)
    }

    #: Load the hardware of `urdf` and bring each component to its initial state (active unless listed
    #: under `hardware_components_initial_state`).
    pub fn init_resource_manager(self, urdf: str) -> void {
        self.robot_description = urdf
        self.resource_manager.load_urdf(urdf)
        let unconfigured = string_list_param(self, "hardware_components_initial_state.unconfigured")
        let inactive = string_list_param(self, "hardware_components_initial_state.inactive")
        for hw in self.resource_manager.components {
            let n = hw.get_name()
            if hw.lifecycle_id != UNCONFIGURED or unconfigured.contains(n) { continue }
            let target = if inactive.contains(n) { INACTIVE } else { ACTIVE }
            if not self.resource_manager.set_component_state(n, target) {
                self.get_logger().error(
                    f"Failed to set the initial state of the component : {n} to {state_label(target)}"
                )
            }
        }
        self.publish_activity()
    }

    fn diagnose_controllers(self, stat: DiagnosticStatusWrapper) -> void {
        var active = 0
        for n in self.load_order {
            let c = self.controllers[n].controller
            stat.add(n, state_label(c.lifecycle_id))
            if c.lifecycle_id == ACTIVE { active += 1 }
        }
        if self.load_order.is_empty() {
            stat.summary(DIAG_OK, "No controllers are currently loaded")
        } else {
            stat.summary(DIAG_OK, f"{active} of {self.load_order.len()} controllers are active")
        }
    }

    fn diagnose_hardware(self, stat: DiagnosticStatusWrapper) -> void {
        var bad = 0
        for hw in self.resource_manager.components {
            stat.add(hw.get_name(), state_label(hw.lifecycle_id))
            if hw.lifecycle_id != ACTIVE { bad += 1 }
        }
        if self.resource_manager.components.is_empty() {
            stat.summary(DIAG_WARN, "No hardware components are loaded")
        } elif bad > 0 {
            stat.summary(DIAG_WARN, f"{bad} hardware components are not active")
        } else {
            stat.summary(DIAG_OK, "All hardware components are active")
        }
    }

    #: The manager's rate in Hz.
    pub fn get_update_rate(self) -> int { return self.rate_hz }

    #: The loaded controller `name`, or null.
    pub fn get_controller(self, name: str) -> ControllerInterface? {
        let s = self.controllers.get(name)
        if s == null { return null }
        return (s ?? (throw ControllerManagerError(name))).controller
    }

    #: Every loaded controller name in load order.
    pub fn controller_names(self) -> list[str] { return self.load_order }

    fn spec(self, name: str) -> ControllerSpec {
        return self.controllers.get(name) ?? (throw ControllerManagerError(f"Controller '{name}' is not loaded"))
    }

    #: Load controller `name` of `type_name` (default: parameter `<name>.type`). Its node is named `name`
    #: in the manager's namespace and reads `<name>.params_file` if that parameter is set.
    pub fn load_controller(self, name: str, type_name: str = "") -> ControllerInterface {
        if self.controllers.has(name) {
            throw ControllerManagerError(
                f"A controller named '{name}' was already loaded inside the controller manager"
            )
        }
        let type_key = name + ".type"
        if not self.has_parameter(type_key) { self.declare_parameter(type_key, type_name) }
        var t = type_name
        if t == "" { t = self.get_parameter(type_key).value }
        if t == "" {
            throw ControllerManagerError(f"The 'type' param was not defined for '{name}'.")
        }
        let files_key = name + ".params_file"
        if not self.has_parameter(files_key) { self.declare_parameter(files_key, "") }
        let files: any = self.get_parameter(files_key).value
        var args: list[str] = []
        if files is str {
            if files != "" { args = ["--ros-args", "--params-file", files] }
        } else {
            for f in files { args = args + ["--ros-args", "--params-file", str(f)] }
        }
        let c = make_controller(t)
        c.name = name
        c.values = self.resource_manager.values
        c.robot_description = self.robot_description
        let n = ControllerNode(c, name, self.get_namespace(), self.context, args)
        c.node = n
        if not n.has_parameter("update_rate") { n.declare_parameter("update_rate", self.rate_hz) }
        c.update_rate = n.get_parameter("update_rate").value
        if not n.has_parameter("is_async") { n.declare_parameter("is_async", false) }
        c.is_async = n.get_parameter("is_async").value
        var r = TransitionCallbackReturn.ERROR
        var why = ""
        try {
            r = c.on_init()
        } catch e: Error {
            why = e.message
        }
        if r != TransitionCallbackReturn.SUCCESS {
            n.destroy_node()
            throw ControllerManagerError(
                f"Could not initialize the controller named '{name}' {why}".strip()
            )
        }
        c.lifecycle_id = UNCONFIGURED
        if self.executor != null { self.executor.add_node(n) }
        self.controllers[name] = ControllerSpec(name, t, c)
        self.load_order.push(name)
        self.publish_activity()
        return c
    }

    fn callback(self, c: ControllerInterface, what: str) -> TransitionCallbackReturn {
        let node: any = c.get_node()
        let ids: dict[str, int] = {"configure": 1, "cleanup": 2, "activate": 3, "deactivate": 4}
        var id = ids.get(what) ?? -1
        if id < 0 {
            id = if node.current == UNCONFIGURED {
                5
            } elif node.current == INACTIVE {
                6
            } else {
                7
            }
        }
        var r = TransitionCallbackReturn.ERROR
        try {
            r = node.trigger_transition(id)
        } catch e: InvalidTransitionError {
            self.get_logger().error(f"Controller '{c.name}' cannot {what}: {e.message}")
            r = TransitionCallbackReturn.FAILURE
        }
        c.lifecycle_id = node.current
        return r
    }

    #: Configure controller `name` (an inactive controller is cleaned up first). Returns whether it is inactive.
    pub fn configure_controller(self, name: str) -> bool {
        let c = self.spec(name).controller
        if c.lifecycle_id == ACTIVE {
            self.get_logger().error(
                f"Controller '{name}' can not be configured from 'active' state."
            )
            return false
        }
        if c.lifecycle_id == INACTIVE {
            self.get_logger().debug(f"Controller '{name}' is cleaned-up before configuring")
            if not self.cleanup_controller(name) { return false }
        }
        if c.lifecycle_id != UNCONFIGURED { return false }
        let r = self.callback(c, "configure")
        if r != TransitionCallbackReturn.SUCCESS {
            self.get_logger().error(
                f"After configuring, controller '{name}' is in state '{state_label(c.lifecycle_id)}' , expected inactive."
            )
            return false
        }
        c.lifecycle_id = INACTIVE
        let n = c.get_node()
        c.update_rate = n.get_parameter("update_rate").value
        if c.update_rate > self.rate_hz {
            self.get_logger().warn(
                f"The controller : {name} update rate : {c.update_rate} Hz should be less than or equal to controller manager's update rate : {self.rate_hz} Hz!. Setting it to {self.rate_hz} Hz!"
            )
            c.update_rate = self.rate_hz
        }
        let refs = c.on_export_reference_interfaces()
        c.chainable = refs.len() > 0 or c.chainable
        if refs.len() > 0 {
            c.reference_names = refs.map(|r| name + "/" + r)
            self.resource_manager.add_reference_interfaces(name, c.reference_names)
            c.reference_slots = self.resource_manager.reference_slots(name)
        }
        self.publish_activity()
        return true
    }

    #: Clean up inactive controller `name` back to unconfigured.
    pub fn cleanup_controller(self, name: str) -> bool {
        let c = self.spec(name).controller
        if c.lifecycle_id == UNCONFIGURED { return true }
        if c.lifecycle_id != INACTIVE {
            self.get_logger().error(
                f"Controller '{name}' can not be cleaned-up from '{state_label(c.lifecycle_id)}' state."
            )
            return false
        }
        if self.callback(c, "cleanup") != TransitionCallbackReturn.SUCCESS { return false }
        c.lifecycle_id = UNCONFIGURED
        self.resource_manager.remove_reference_interfaces(name)
        c.reference_names = []
        c.reference_slots = []
        self.publish_activity()
        return true
    }

    #: Unload controller `name` (it must not be active): cleanup, shutdown, destroy its node.
    pub fn unload_controller(self, name: str) -> bool {
        let s = self.controllers.get(name)
        if s == null {
            self.get_logger().error(f"Could not find controller with name '{name}'")
            return false
        }
        let c = (s ?? (throw ControllerManagerError(name))).controller
        if c.lifecycle_id == ACTIVE {
            self.get_logger().error(
                f"Could not unload controller with name '{name}' because it is still active"
            )
            return false
        }
        if c.lifecycle_id == INACTIVE { self.cleanup_controller(name) }
        if c.lifecycle_id != FINALIZED {
            self.callback(c, "shutdown")
        }
        self.resource_manager.remove_reference_interfaces(name)
        let n = c.get_node()
        if self.executor != null { self.executor.remove_node(n) }
        if not n.is_destroyed() { n.destroy_node() }
        self.controllers.remove(name)
        self.load_order = self.load_order.filter(|x| x != name)
        self.publish_activity()
        return true
    }

    #: The command interfaces `c` claims on activation (ALL expands to every available command interface).
    pub fn required_command_interfaces(self, c: ControllerInterface) -> list[str] {
        let cfg = c.command_interface_configuration()
        if cfg.type_ == InterfaceConfigurationType.ALL {
            return self.resource_manager.available_command_interfaces().filter(
                |n| not n.starts_with(c.name + "/")
            )
        }
        if cfg.type_ == InterfaceConfigurationType.NONE { return [] }
        return cfg.names
    }

    #: The state interfaces `c` reads on activation (ALL expands to every available state interface).
    pub fn required_state_interfaces(self, c: ControllerInterface) -> list[str] {
        let cfg = c.state_interface_configuration()
        if cfg.type_ == InterfaceConfigurationType.ALL {
            return self.resource_manager.available_state_interfaces()
        }
        if cfg.type_ == InterfaceConfigurationType.NONE { return [] }
        return cfg.names
    }

    fn claimed_by(self, name: str) -> list[str] {
        var out: list[str] = []
        for (iface, owner) in self.resource_manager.claimed.items() {
            if owner == name { out.push(iface) }
        }
        return sorted(out)
    }

    #: Activate `activate` and deactivate `deactivate` in one step between control cycles. `strictness` is
    #: STRICT (any problem fails the whole switch, nothing changes) or BEST_EFFORT (problem controllers are
    #: skipped). Returns `(ok, message)`.
    pub fn switch_controller(
        self,
        activate: list[str],
        deactivate: list[str],
        strictness: int = STRICT,
        activate_asap: bool = false,
        timeout: float = 0.0
    ) -> (bool, str) {
        let strict = strictness != BEST_EFFORT
        let log = self.get_logger()
        var to_activate: list[str] = []
        var to_deactivate: list[str] = []
        var problems: list[str] = []
        for n in deactivate {
            let s = self.controllers.get(n)
            var why = ""
            if s == null {
                why = f"Deactivate request for controller '{n}' failed: the controller is not loaded"
            } else {
                let st = (s ?? (throw ControllerManagerError(n))).controller.lifecycle_id
                if st == INACTIVE or st == UNCONFIGURED {
                    if strict {
                        why = f"Controller '{n}' is not active, it cannot be deactivated"
                    } else {
                        continue
                    }
                } elif st != ACTIVE {
                    why = f"Controller '{n}' is in state '{state_label(st)}' and cannot be deactivated"
                }
            }
            if why != "" {
                problems.push(why)
                if strict { return self.refuse(problems) }
                log.warn(why)
                continue
            }
            if not to_deactivate.contains(n) { to_deactivate.push(n) }
        }
        for n in activate {
            let s = self.controllers.get(n)
            var why = ""
            if s == null {
                why = f"Activate request for controller '{n}' failed: the controller is not loaded"
            } else {
                let st = (s ?? (throw ControllerManagerError(n))).controller.lifecycle_id
                if st == ACTIVE and not to_deactivate.contains(n) {
                    if strict { why = f"Controller '{n}' is already active" } else { continue }
                } elif st == UNCONFIGURED {
                    why = f"Controller '{n}' is not configured, it cannot be activated"
                } elif st != INACTIVE and st != ACTIVE {
                    why = f"Controller '{n}' is in state '{state_label(st)}' and cannot be activated"
                }
            }
            if why != "" {
                problems.push(why)
                if strict { return self.refuse(problems) }
                log.warn(why)
                continue
            }
            if not to_activate.contains(n) { to_activate.push(n) }
        }
        let rm = self.resource_manager
        var will_be_active: list[str] = []
        for (n, s) in self.controllers.items() {
            if s.controller.lifecycle_id == ACTIVE and not to_deactivate.contains(n) {
                will_be_active.push(n)
            }
        }
        for n in to_activate { will_be_active.push(n) }
        var granted: dict[str, str] = {}
        for (iface, owner) in rm.claimed.items() {
            if not to_deactivate.contains(owner) { granted[iface] = owner }
        }
        var accepted: list[str] = []
        for n in self.chain_sorted(to_activate) {
            let c = self.controllers[n].controller
            var why = ""
            var mine: list[str] = []
            for iface in self.required_command_interfaces(c) {
                if not rm.command_interface_exists(iface) {
                    why = f"Command interface '{iface}' of controller '{n}' does not exist"
                    break
                }
                let ref_owner = rm.reference_owner.get(iface)
                if ref_owner != null {
                    let o = ref_owner ?? ""
                    if not will_be_active.contains(o) {
                        why = f"Controller '{n}' claims reference '{iface}' of controller '{o}', which is not and will not be active"
                        break
                    }
                } elif not rm.command_interface_is_available(iface) {
                    why = f"Command interface '{iface}' of controller '{n}' is not available"
                    break
                }
                let holder = granted.get(iface)
                if holder != null {
                    why = f"Resource conflict for controller '{n}'. Command interface '{iface}' is already claimed by '{holder ?? ""}'"
                    break
                }
                mine.push(iface)
            }
            if why == "" {
                for iface in self.required_state_interfaces(c) {
                    let ref_owner = rm.reference_owner.get(iface)
                    if ref_owner == null and not rm.state_interface_is_available(iface) {
                        why = f"State interface '{iface}' of controller '{n}' is not available"
                        break
                    }
                }
            }
            if why != "" {
                problems.push(why)
                if strict { return self.refuse(problems) }
                log.warn(why)
                will_be_active = will_be_active.filter(|x| x != n)
                continue
            }
            for iface in mine { granted[iface] = n }
            accepted.push(n)
        }
        to_activate = accepted
        for n in to_deactivate {
            for (iface, owner) in granted.items() {
                if rm.reference_owner.get(iface) == n and not to_deactivate.contains(owner) {
                    let why = f"Controller '{n}' cannot be deactivated: its reference '{iface}' is still claimed by active controller '{owner}'"
                    if strict { return self.refuse(problems + [why]) }
                    problems.push(why)
                    log.warn(why)
                }
            }
        }
        if to_activate.is_empty() and to_deactivate.is_empty() {
            if activate.is_empty() and deactivate.is_empty() { return (true, "") }
            if problems.is_empty() { return (true, "Nothing to switch") }
            return (false, "\n".join(problems))
        }
        var start_ifaces: list[str] = []
        var stop_ifaces: list[str] = []
        for n in to_activate {
            start_ifaces = start_ifaces +
                self.required_command_interfaces(self.controllers[n].controller).filter(|i| not rm.reference_owner.has(i))
        }
        for n in to_deactivate {
            stop_ifaces = stop_ifaces + self.claimed_by(n).filter(|i| not rm.reference_owner.has(i))
        }
        if not rm.prepare_command_mode_switch(start_ifaces, stop_ifaces) {
            return self.refuse(
                problems +
                    ["Could not switch controllers since prepare command mode switch was rejected."]
            )
        }
        for n in self.chain_sorted(to_deactivate) { self.deactivate_one(n) }
        rm.perform_command_mode_switch(start_ifaces, stop_ifaces)
        var failed: list[str] = []
        for n in self.chain_sorted(to_activate).reversed() {
            if not self.activate_one(n) { failed.push(n) }
        }
        self.refresh_chains()
        self.rebuild_order()
        self.publish_activity()
        if failed.len() > 0 {
            let why = f"Could not activate controllers: {', '.join(failed)}"
            return (false, "\n".join(problems + [why]))
        }
        return (true, "\n".join(problems))
    }

    fn refuse(self, problems: list[str]) -> (bool, str) {
        for p in problems { self.get_logger().error(p) }
        return (false, "\n".join(problems))
    }

    fn deactivate_one(self, name: str) -> void {
        let c = self.controllers[name].controller
        if c.lifecycle_id != ACTIVE { return }
        let r = self.callback(c, "deactivate")
        if r != TransitionCallbackReturn.SUCCESS {
            self.get_logger().error(
                f"After deactivating, controller '{name}' is in state '{state_label(c.lifecycle_id)}', expected Inactive"
            )
        }
        for iface in self.claimed_by(name) {
            self.resource_manager.release_command_interface(iface)
        }
        c.command_interfaces = []
        c.state_interfaces = []
        if c.reference_names.len() > 0 {
            self.resource_manager.set_reference_availability(name, false)
        }
    }

    fn activate_one(self, name: str) -> bool {
        let rm = self.resource_manager
        let c = self.controllers[name].controller
        if c.reference_names.len() > 0 { rm.set_reference_availability(name, true) }
        var cmds: list[any] = []
        var states: list[any] = []
        try {
            for iface in self.required_command_interfaces(c) {
                cmds.push(rm.claim_command_interface(iface, name))
            }
            for iface in self.required_state_interfaces(c) {
                states.push(rm.claim_state_interface(iface))
            }
        } catch e: ResourceError {
            self.get_logger().error(f"Can't activate controller '{name}': {e.message}")
            for l in cmds { rm.release_command_interface(l.name) }
            if c.reference_names.len() > 0 { rm.set_reference_availability(name, false) }
            return false
        }
        c.command_interfaces = cmds
        c.state_interfaces = states
        self.controllers[name].last_update_ns = -1
        let r = self.callback(c, "activate")
        if r != TransitionCallbackReturn.SUCCESS {
            self.get_logger().error(
                f"After activation, controller '{name}' is in state '{state_label(c.lifecycle_id)}', expected 'active'."
            )
            for l in cmds { rm.release_command_interface(l.name) }
            c.command_interfaces = []
            c.state_interfaces = []
            if c.reference_names.len() > 0 { rm.set_reference_availability(name, false) }
            return false
        }
        c.lifecycle_id = ACTIVE
        return true
    }

    fn half_tick(self) -> int { return 500_000_000 // self.rate_hz }

    fn chain_sorted(self, names: list[str]) -> list[str] {
        var feeds: dict[str, list[str]] = {}
        for n in names {
            var owners: list[str] = []
            for iface in self.required_command_interfaces(self.controllers[n].controller) {
                let o = self.resource_manager.reference_owner.get(iface)
                if o != null and names.contains(o ?? "") and not owners.contains(o ?? "") {
                    owners.push(o ?? "")
                }
            }
            feeds[n] = owners
        }
        var out: list[str] = []
        var left = names.slice(0, names.len())
        while left.len() > 0 {
            var pick = ""
            for n in left {
                if pick == "" and not left.any(|m| feeds[m].contains(n)) { pick = n }
            }
            if pick == "" { pick = left[0] }
            out.push(pick)
            left = left.filter(|m| m != pick)
        }
        return out
    }

    fn refresh_chains(self) -> void {
        let rm = self.resource_manager
        for (n, s) in self.controllers.items() {
            let c = s.controller
            if c.reference_names.len() == 0 { continue }
            var claimed = false
            for r in c.reference_names {
                if rm.claimed.has(r) { claimed = true }
            }
            if claimed != c.chained_mode {
                if c.on_set_chained_mode(claimed) { c.chained_mode = claimed }
            }
        }
    }

    #: Recompute the update order: a controller that writes another's references runs before it.
    pub fn rebuild_order(self) -> void {
        var active: list[str] = []
        for n in self.load_order {
            if self.controllers[n].controller.lifecycle_id == ACTIVE { active.push(n) }
        }
        self.active_order = self.chain_sorted(active).map(|n| self.controllers[n])
    }

    #: Read every hardware component; controllers that use a component whose read failed are deactivated.
    pub fn read(self, time: Time, period: Duration) -> void {
        let failed = self.resource_manager.read(time, period)
        if failed.len() > 0 { self.drop_controllers_of(failed) }
    }

    #: Write every active hardware component, clamping commands to the joint limits first with `enforce_command_limits`.
    pub fn write(self, time: Time, period: Duration) -> void {
        if self.enforce_limits { self.resource_manager.enforce_command_limits(period) }
        let failed = self.resource_manager.write(time, period)
        if failed.len() > 0 { self.drop_controllers_of(failed) }
    }

    fn drop_controllers_of(self, components: list[str]) -> void {
        let rm = self.resource_manager
        var victims: list[str] = []
        for (iface, owner) in rm.command_owner.items() {
            if components.contains(owner) {
                for spec in self.active_order {
                    if spec.controller.command_interfaces.any(|l| l.name == iface) and
                        not victims.contains(spec.name) {
                        victims.push(spec.name)
                    }
                }
            }
        }
        for n in victims {
            self.get_logger().error(f"Deactivating controller '{n}' because its hardware failed")
            self.deactivate_one(n)
        }
        self.refresh_chains()
        self.rebuild_order()
        self.publish_activity()
    }

    #: Update every active controller in chain order, honouring each controller's `update_rate`.
    pub fn update(self, time: Time, period: Duration) -> void {
        var dropped: list[str] = []
        let rm = self.resource_manager
        rm.set_this_cycle = {}
        for spec in self.active_order {
            let c = spec.controller
            var p = period
            if c.update_rate > 0 and c.update_rate < self.rate_hz {
                let need = 1_000_000_000 // c.update_rate
                if spec.last_update_ns >= 0 and
                    time.nanoseconds - spec.last_update_ns < need - self.half_tick() {
                    continue
                }
                if spec.last_update_ns >= 0 {
                    p = Duration(nanoseconds: time.nanoseconds - spec.last_update_ns)
                }
            }
            spec.last_update_ns = time.nanoseconds
            c.update_count += 1
            var r = ReturnType.ERROR
            let before = if rm.limit_on_set {
                c.command_interfaces.map(|ci| rm.values[ci.slot])
            } else {
                []
            }
            try {
                r = c.update(time, p)
                if rm.limit_on_set { self.limit_direct_writes(c, before) }
            } catch e: Error {
                self.get_logger().error(
                    f"Caught exception while updating controller '{spec.name}': {e.message}"
                )
            }
            if r != ReturnType.OK { dropped.push(spec.name) }
        }
        for n in dropped {
            self.get_logger().error(f"Deactivating controller '{n}': its update returned an error")
            self.deactivate_one(n)
        }
        if dropped.len() > 0 {
            self.refresh_chains()
            self.rebuild_order()
            self.publish_activity()
        }
    }

    fn limit_direct_writes(self, c: any, before: list[float]) -> void {
        let rm = self.resource_manager
        for (i, ci) in c.command_interfaces.enumerate() {
            if rm.set_this_cycle.has(ci.name) { continue }
            let v = rm.values[ci.slot]
            let was = before[i]
            if v == was or v != v and was != was { continue }
            rm.values[ci.slot] = rm.limited_value(ci.name, v)
        }
    }

    #: One control cycle at `time` (ROS time) after `period`: read, update, write.
    pub fn step(self, time: Time, period: Duration) -> void {
        self.read(time, period)
        self.update(time, period)
        self.write(time, period)
    }

    fn on_timer(self) -> void {
        let now = self.get_clock().now()
        let steady = monotonic_ns()
        let period = if self.last_cycle_ns < 0 {
            1_000_000_000 // self.rate_hz
        } else {
            steady - self.last_cycle_ns
        }
        self.last_cycle_ns = steady
        self.step(now, Duration(nanoseconds: period))
        self.stats.cycles += 1
    }

    #: Run the control loop in the calling isolate until the context shuts down, `stop()` is called or
    #: `executor` is cancelled: wait for the next tick on a std.time `Rate`, run `step`, then give the
    #: executor (services, topics, actions) the slack before the next tick. Sets `gc.pause_budget` so
    #: collection happens in slices while waiting. `cycles` > 0 stops after that many ticks; `record`
    #: receives each tick's lateness, `cycle_ns` its cost and `starts` its start time, in nanoseconds.
    pub fn run_realtime(
        self,
        executor: any,
        cycles: int = -1,
        record: list[int]? = null,
        cycle_ns: list[int]? = null,
        starts: list[int]? = null
    ) -> LoopStats {
        if self.loop_timer != null { self.loop_timer.cancel() }
        let budget: int = self.get_parameter("gc_pause_budget_us").value
        if budget > 0 { gc.pause_budget(budget) }
        let period = 1_000_000_000 // self.rate_hz
        let margin = min(period // 5, 100_000)
        let rate = SteadyRate(float(self.rate_hz))
        var last = monotonic_ns()
        self.stopping = false
        let ctx = self.context
        var n = 0
        while ctx.ok() and not self.stopping and not executor.is_canceled() {
            let late = rate.sleep()
            let start = monotonic_ns()
            self.step(self.get_clock().now(), Duration(nanoseconds: start - last))
            last = start
            let done = monotonic_ns()
            let cost = done - start
            self.stats.cycles += 1
            if late > period { self.stats.missed += 1 }
            if late > self.stats.max_late_ns { self.stats.max_late_ns = late }
            if cost > self.stats.max_cycle_ns { self.stats.max_cycle_ns = cost }
            if record != null { (record ?? []).push(late) }
            if cycle_ns != null { (cycle_ns ?? []).push(cost) }
            if starts != null { (starts ?? []).push(start) }
            n += 1
            if cycles > 0 and n >= cycles { break }
            let slack = start - late + period - margin - monotonic_ns()
            if slack > 0 { executor.spin_some(Duration(nanoseconds: slack)) }
        }
        if budget > 0 { gc.pause_budget(0) }
        return self.stats
    }

    #: Ask `run_realtime` to return after the current tick.
    pub fn stop(self) -> void { self.stopping = true }

    #: Executor hook used by `ros.App` isolates: the manager drives its executor from the real-time loop.
    pub fn spin_driver(self, executor: any) -> bool {
        self.run_realtime(executor)
        return true
    }

    fn named_states(self) -> (list[any], list[any]) {
        var cs: list[any] = []
        for n in self.load_order {
            let c = self.controllers[n].controller
            cs.push(
                cmm.NamedLifecycleState(
                    n,
                    LifecycleStateMsg(c.lifecycle_id, state_label(c.lifecycle_id))
                )
            )
        }
        var hs: list[any] = []
        for hw in self.resource_manager.components {
            hs.push(
                cmm.NamedLifecycleState(
                    hw.get_name(),
                    LifecycleStateMsg(hw.lifecycle_id, state_label(hw.lifecycle_id))
                )
            )
        }
        return (cs, hs)
    }

    #: Publish `~/activity` (controller and hardware states), as the manager does after every change.
    pub fn publish_activity(self) -> void {
        let (cs, hs) = self.named_states()
        let msg = cmm.ControllerManagerActivity()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.controllers = cs
        msg.hardware_components = hs
        self.activity_pub.publish(msg)
    }

    #: The `controller_manager_msgs/ControllerState` of every loaded controller, in load order.
    pub fn list_controllers(self) -> list[any] {
        var out: list[any] = []
        let rm = self.resource_manager
        for n in self.load_order {
            let s = self.controllers[n]
            let c = s.controller
            let st = cmm.ControllerState()
            st.name = n
            st.state = state_label(c.lifecycle_id)
            st.type_ = s.type_name
            st.is_async = c.is_async
            st.update_rate = c.update_rate
            st.claimed_interfaces = self.claimed_by(n)
            if c.lifecycle_id == INACTIVE or c.lifecycle_id == ACTIVE {
                st.required_command_interfaces = self.required_command_interfaces(c)
                st.required_state_interfaces = self.required_state_interfaces(c)
            }
            st.is_chainable = c.is_chainable()
            st.is_chained = c.is_in_chained_mode()
            st.reference_interfaces = c.reference_names
            var links: dict[str, list[str]] = {}
            for iface in st.required_command_interfaces {
                let o = rm.reference_owner.get(iface)
                if o != null {
                    let k = o ?? ""
                    if not links.has(k) { links[k] = [] }
                    links[k].push(iface)
                }
            }
            st.chain_connections = sorted(links.keys()).map(|k| cmm.ChainConnection(k, links[k]))
            out.push(st)
        }
        return out
    }

    fn iface_msgs(self, names: list[str], command: bool) -> list[any] {
        let rm = self.resource_manager
        var out: list[any] = []
        for n in sorted(names) {
            let avail = if command {
                rm.command_interface_is_available(n)
            } else {
                rm.state_interface_is_available(n)
            }
            let claimed = command and rm.command_interface_is_claimed(n)
            out.push(cmm.HardwareInterface(n, "double", avail, claimed))
        }
        return out
    }

    fn add_services(self) -> void {
        self.service(cmm.ListControllers, "~/list_controllers", self.srv_list_controllers)
        self.service(cmm.ListControllerTypes, "~/list_controller_types", self.srv_list_types)
        self.service(
            cmm.ListHardwareComponents,
            "~/list_hardware_components",
            self.srv_list_hardware
        )
        self.service(
            cmm.ListHardwareInterfaces,
            "~/list_hardware_interfaces",
            self.srv_list_interfaces
        )
        self.service(cmm.LoadController, "~/load_controller", self.srv_load)
        self.service(cmm.ConfigureController, "~/configure_controller", self.srv_configure)
        self.service(cmm.CleanupController, "~/cleanup_controller", self.srv_cleanup)
        self.service(cmm.SwitchController, "~/switch_controller", self.srv_switch)
        self.service(cmm.UnloadController, "~/unload_controller", self.srv_unload)
        self.service(
            cmm.ReloadControllerLibraries,
            "~/reload_controller_libraries",
            self.srv_reload
        )
        self.service(
            cmm.SetHardwareComponentState,
            "~/set_hardware_component_state",
            self.srv_set_hardware
        )
    }

    fn srv_list_controllers(self, req: any, resp: any) -> any {
        resp.controller = self.list_controllers()
        return resp
    }

    fn srv_list_types(self, req: any, resp: any) -> any {
        let types = controller_types()
        resp.types = types
        resp.base_classes = types.map(|t| "controller_interface::ControllerInterface")
        return resp
    }

    fn srv_list_hardware(self, req: any, resp: any) -> any {
        let rm = self.resource_manager
        var out: list[any] = []
        for hw in rm.components {
            let m = cmm.HardwareComponentState()
            m.name = hw.get_name()
            m.type_ = hw.get_type()
            m.is_async = hw.info.is_async
            m.rw_rate = if hw.info.rw_rate > 0 { hw.info.rw_rate } else { self.rate_hz }
            m.plugin_name = hw.get_plugin_name()
            m.state = LifecycleStateMsg(hw.lifecycle_id, state_label(hw.lifecycle_id))
            m.command_interfaces = self.iface_msgs(hw.command_slots.keys(), true)
            m.state_interfaces = self.iface_msgs(hw.state_slots.keys(), false)
            out.push(m)
        }
        resp.component = out
        return resp
    }

    fn srv_list_interfaces(self, req: any, resp: any) -> any {
        resp.command_interfaces = self.iface_msgs(
            self.resource_manager.command_interface_keys(),
            true
        )
        resp.state_interfaces = self.iface_msgs(self.resource_manager.state_interface_keys(), false)
        return resp
    }

    fn srv_load(self, req: any, resp: any) -> any {
        try {
            self.load_controller(req.name)
            resp.ok = true
        } catch e: Error {
            self.get_logger().error(e.message)
            resp.ok = false
        }
        return resp
    }

    fn srv_configure(self, req: any, resp: any) -> any {
        resp.ok = self.controllers.has(req.name) and self.configure_controller(req.name)
        return resp
    }

    fn srv_cleanup(self, req: any, resp: any) -> any {
        resp.ok = self.controllers.has(req.name) and self.cleanup_controller(req.name)
        return resp
    }

    fn srv_switch(self, req: any, resp: any) -> any {
        let timeout = float(req.timeout.sec) + float(req.timeout.nanosec) / 1e9
        let (ok, message) = self.switch_controller(
            req.activate_controllers,
            req.deactivate_controllers,
            req.strictness,
            req.activate_asap,
            timeout
        )
        resp.ok = ok
        resp.message = message
        return resp
    }

    fn srv_unload(self, req: any, resp: any) -> any {
        resp.ok = self.unload_controller(req.name)
        return resp
    }

    fn srv_reload(self, req: any, resp: any) -> any {
        var ok = true
        for n in self.load_order.slice(0, self.load_order.len()) {
            if self.controllers[n].controller.lifecycle_id == ACTIVE {
                if not req.force_kill {
                    self.get_logger().error(
                        "Controller manager: Cannot reload controller libraries because there are still active controllers"
                    )
                    resp.ok = false
                    return resp
                }
                self.switch_controller([], [n], BEST_EFFORT)
            }
        }
        for n in self.load_order.slice(0, self.load_order.len()) {
            ok = self.unload_controller(n) and ok
        }
        resp.ok = ok
        return resp
    }

    fn srv_set_hardware(self, req: any, resp: any) -> any {
        let hw = self.resource_manager.component(req.name)
        if hw == null {
            self.get_logger().warn(f"Hardware component '{req.name}' does not exist")
            resp.ok = false
            return resp
        }
        var target: int = req.target_state.id
        if target == 0 and req.target_state.label != "" {
            target = state_id(req.target_state.label)
        }
        if target == UNCONFIGURED or target == INACTIVE or target == FINALIZED {
            var users: list[str] = []
            for spec in self.active_order {
                for l in spec.controller.command_interfaces {
                    if self.resource_manager.command_owner.get(l.name) == req.name and
                        not users.contains(spec.name) {
                        users.push(spec.name)
                    }
                }
            }
            for u in users { self.deactivate_one(u) }
            self.refresh_chains()
            self.rebuild_order()
        }
        resp.ok = self.resource_manager.set_component_state(req.name, target)
        let h = hw ?? (throw ControllerManagerError(req.name))
        resp.state = LifecycleStateMsg(h.lifecycle_id, state_label(h.lifecycle_id))
        self.publish_activity()
        return resp
    }

    #: Load, configure and (unless `inactive`) activate `names` in one strict switch: the spawner's job.
    pub fn spawn(self, names: list[str], inactive: bool = false) -> bool {
        for n in names {
            if not self.controllers.has(n) { self.load_controller(n) }
            if self.controllers[n].controller.lifecycle_id == UNCONFIGURED and
                not self.configure_controller(n) {
                return false
            }
        }
        if inactive { return true }
        let (ok, message) = self.switch_controller(names, [], STRICT)
        if not ok { self.get_logger().error(message) }
        return ok
    }

    #: Deactivate every controller, destroy their nodes, then the manager.
    pub fn destroy_node(self) -> void {
        if self.destroyed { return }
        self.stopping = true
        for n in self.load_order.slice(0, self.load_order.len()).reversed() {
            let c = self.controllers[n].controller
            if c.lifecycle_id == ACTIVE { self.deactivate_one(n) }
        }
        for n in self.load_order.slice(0, self.load_order.len()) {
            let c = self.controllers[n].controller
            let node = c.get_node()
            if not node.is_destroyed() { node.destroy_node() }
        }
        super.destroy_node()
    }
}
