#: The resource manager: owns the hardware components, every state, command and reference interface as a
#: slot in one flat list of floats, their availability, and the claims controllers hold on command interfaces.
from ..lifecycle import LifecycleState, TransitionCallbackReturn
from ..log import Logger, get_logger
from ..time import Time, Duration
from .description import HardwareInfo, InterfaceInfo, parse_control_resources_from_urdf
from .hardware import HardwareComponent, InterfaceDescription, ReturnType, make_hardware, state_label
from .hardware import UNKNOWN, UNCONFIGURED, INACTIVE, ACTIVE, FINALIZED
from .joint_limits import JointSaturationLimiter, SoftJointLimits, limits_from_urdf, soft_limits_from_urdf, apply_interface_limits
from ..urdf.parser import parse as parse_urdf
from ..urdf.model import Robot

#: A claim that cannot be granted: the interface is unknown, unavailable or already claimed.
pub class ResourceError extends RuntimeError {
    pub fn init(self, message: str) { RuntimeError.init(self, message) }
}

#: Read access to a state interface (or a claimed command or reference interface read back as state).
pub class LoanedStateInterface {
    pub let name: str
    pub let prefix_name: str
    pub let interface_name: str
    pub let slot: int
    pub let values: list[float]

    pub fn init(self, name: str, slot: int, values: list[float]) {
        self.name = name
        let cut = name.rfind("/")
        self.prefix_name = if cut >= 0 { name.slice(0, cut) } else { "" }
        self.interface_name = if cut >= 0 { name.slice(cut + 1, name.len()) } else { name }
        self.slot = slot
        self.values = values
    }

    #: The current value.
    pub fn get_value(self) -> float { return self.values[self.slot] }

    #: `<prefix>/<interface>`.
    pub fn get_name(self) -> str { return self.name }

    #: The interface part of the name (`position`).
    pub fn get_interface_name(self) -> str { return self.interface_name }

    #: The prefix part of the name (the joint, sensor or controller).
    pub fn get_prefix_name(self) -> str { return self.prefix_name }
}

#: Exclusive write access to a command interface, held by one controller until it is released.
pub class LoanedCommandInterface {
    pub let name: str
    pub let prefix_name: str
    pub let interface_name: str
    pub let slot: int
    pub let values: list[float]
    pub let owner: any

    pub fn init(self, name: str, slot: int, values: list[float], owner: any = null) {
        self.name = name
        let cut = name.rfind("/")
        self.prefix_name = if cut >= 0 { name.slice(0, cut) } else { "" }
        self.interface_name = if cut >= 0 { name.slice(cut + 1, name.len()) } else { name }
        self.slot = slot
        self.values = values
        self.owner = owner
    }

    #: The current value.
    pub fn get_value(self) -> float { return self.values[self.slot] }

    #: Write the command, through the joint limiter when command limits are enforced (Jazzy's
    #: `set_limited_value`).
    pub fn set_value(self, value: float) -> bool {
        self.values[self.slot] = if self.owner != null {
            self.owner.limited_value(self.name, value)
        } else {
            value
        }
        return true
    }

    #: Whether the last `set_value` was changed by the limiter.
    pub fn is_limited(self) -> bool {
        return self.owner != null and self.owner.command_limited.get(self.name) == true
    }

    #: `<prefix>/<interface>`.
    pub fn get_name(self) -> str { return self.name }

    #: The interface part of the name (`position`).
    pub fn get_interface_name(self) -> str { return self.interface_name }

    #: The prefix part of the name (the joint or controller).
    pub fn get_prefix_name(self) -> str { return self.prefix_name }
}

#: Owns the hardware described by a URDF's `<ros2_control>` tags.
#:
#: ```
#: let rm = ResourceManager(urdf_text)
#: rm.set_component_state("ArmSystem", ACTIVE)
#: let cmd = rm.claim_command_interface("joint1/position", "my_controller")
#: ```
pub class ResourceManager {
    pub var values: list[float]
    pub var components: list[HardwareComponent]
    pub var by_name: dict[str, HardwareComponent]
    pub var state_slots: dict[str, int]
    pub var command_slots: dict[str, int]
    pub var state_owner: dict[str, str]
    pub var command_owner: dict[str, str]
    pub var state_order: list[str]
    pub var command_order: list[str]
    pub var available_state: dict[str, bool]
    pub var available_command: dict[str, bool]
    pub var claimed: dict[str, str]
    pub var reference_owner: dict[str, str]
    pub var logger: Logger
    pub var rw: list[HardwareComponent]
    pub var writers: list[HardwareComponent]
    pub var limiter: JointSaturationLimiter
    pub var limit_on_set: bool
    pub var set_period: float
    pub var set_this_cycle: dict[str, bool]
    pub var command_limited: dict[str, bool]

    #: Load and initialize every component of `urdf` (an empty string loads nothing; `load_urdf` later).
    pub fn init(self, urdf: str = "") {
        self.values = []
        self.components = []
        self.by_name = {}
        self.state_slots = {}
        self.command_slots = {}
        self.state_owner = {}
        self.command_owner = {}
        self.state_order = []
        self.command_order = []
        self.available_state = {}
        self.available_command = {}
        self.claimed = {}
        self.reference_owner = {}
        self.logger = get_logger("resource_manager")
        self.rw = []
        self.writers = []
        self.limiter = JointSaturationLimiter()
        self.limit_on_set = false
        self.set_period = 0.01
        self.set_this_cycle = {}
        self.command_limited = {}
        if urdf != "" { self.load_urdf(urdf) }
    }

    #: Whether any hardware is loaded.
    pub fn is_urdf_already_loaded(self) -> bool { return self.components.len() > 0 }

    #: Parse `urdf` and load, initialize and import each component it describes.
    pub fn load_urdf(self, urdf: str) -> void {
        let infos = parse_control_resources_from_urdf(urdf)
        for info in infos {
            let hw = make_hardware(info.hardware_plugin_name)
            self.import_component(hw, info)
        }
        self.build_limiter(parse_urdf(urdf), infos)
    }

    fn build_limiter(self, robot: Robot, infos: list[HardwareInfo]) -> void {
        for info in infos {
            for j in info.joints {
                let uj = robot.joint(j.name)
                if uj == null { continue }
                let joint = uj ?? (throw ResourceError(j.name))
                let limits = apply_interface_limits(j, limits_from_urdf(joint))
                let soft = soft_limits_from_urdf(joint)
                if soft != null and limits.has_position_limits {
                    let s = soft ?? SoftJointLimits()
                    s.min_position = max(s.min_position, limits.min_position)
                    s.max_position = min(s.max_position, limits.max_position)
                }
                let n = j.name
                let kinds = ["position", "velocity", "effort", "acceleration", "jerk"]
                let slots = kinds.map(|k| self.state_slots.get(n + "/" + k) ?? -1) +
                    kinds.map(|k| self.command_slots.get(n + "/" + k) ?? -1)
                self.limiter.add_joint(n, limits, soft, slots)
            }
        }
    }

    #: Limit every claimed joint command (URDF limits, command interface `min`/`max` and soft limits)
    #: for a cycle of `period`, as Jazzy's resource manager does after the controllers update; throws
    #: `JointLimitsError` when an actual position is out of bounds.
    pub fn enforce_command_limits(self, period: Duration) -> int {
        return self.limiter.enforce(self.values, float(period.nanoseconds) / 1e9, self.claimed)
    }

    #: `value` for command interface `name` as Jazzy's per-set limiter returns it: with `limit_on_set`, a
    #: position, velocity, effort or acceleration command of a limited joint goes through that joint's
    #: limiter (sharing its previous command) over one controller manager period; anything else is unchanged.
    pub fn limited_value(self, name: str, value: float) -> float {
        if not self.limit_on_set { return value }
        let cut = name.rfind("/")
        if cut < 0 { return value }
        let joint = self.limiter.index.get(name.slice(0, cut))
        let kinds: dict[str, int] = {"position": 0, "velocity": 1, "effort": 2, "acceleration": 3}
        let kind = kinds.get(name.slice(cut + 1, name.len()))
        if joint == null or kind == null { return value }
        let out = self.limiter.enforce_one(
            joint ?? 0,
            kind ?? 0,
            value,
            self.values,
            self.set_period
        )
        self.command_limited[name] = out != value and not (out != out and value != value)
        self.set_this_cycle[name] = true
        return out
    }

    fn add_state(self, owner: str, name: str, info: InterfaceInfo) -> void {
        if self.state_slots.has(name) {
            throw ResourceError(f"state interface '{name}' is exported twice")
        }
        self.state_slots[name] = self.values.len()
        self.values.push(info.initial())
        self.state_owner[name] = owner
        self.state_order.push(name)
    }

    fn add_command(self, owner: str, name: str, info: InterfaceInfo) -> void {
        if self.command_slots.has(name) {
            throw ResourceError(f"command interface '{name}' is exported twice")
        }
        self.command_slots[name] = self.values.len()
        self.values.push(info.initial())
        self.command_owner[name] = owner
        self.command_order.push(name)
    }

    #: Initialize `hw` with `info`, then export its interfaces into the slot list (unavailable until configured).
    pub fn import_component(self, hw: HardwareComponent, info: HardwareInfo) -> void {
        if self.by_name.has(info.name) {
            throw ResourceError(f"hardware component '{info.name}' is loaded twice")
        }
        hw.info = info
        hw.values = self.values
        hw.logger = get_logger(f"resource_manager.hardware_component.{info.type_}.{info.name}")
        var result = TransitionCallbackReturn.ERROR
        try {
            result = hw.on_init(info)
        } catch e: Error {
            self.logger.error(
                f"Exception occurred while initializing hardware '{info.name}': {e.message}"
            )
        }
        if result != TransitionCallbackReturn.SUCCESS {
            hw.lifecycle_id = FINALIZED
            self.components.push(hw)
            self.by_name[info.name] = hw
            throw ResourceError(f"Failed to initialize hardware '{info.name}'")
        }
        for c in info.components() {
            for s in c.state_interfaces { self.add_state(info.name, c.name + "/" + s.name, s) }
        }
        for d in hw.export_unlisted_state_interface_descriptions() {
            self.add_state(info.name, d.get_name(), d.info)
        }
        if info.type_ != "sensor" {
            for c in info.joints + info.gpios {
                for ci in c.command_interfaces {
                    self.add_command(info.name, c.name + "/" + ci.name, ci)
                }
            }
            for d in hw.export_unlisted_command_interface_descriptions() {
                self.add_command(info.name, d.get_name(), d.info)
            }
        }
        for (n, owner) in self.state_owner.items() {
            if owner == info.name { hw.state_slots[n] = self.state_slots[n] }
        }
        for (n, owner) in self.command_owner.items() {
            if owner == info.name { hw.command_slots[n] = self.command_slots[n] }
        }
        hw.lifecycle_id = UNCONFIGURED
        self.components.push(hw)
        self.by_name[info.name] = hw
        self.logger.info(f"Successful initialization of hardware '{info.name}'")
    }

    #: The component named `name`, or null.
    pub fn component(self, name: str) -> HardwareComponent? { return self.by_name.get(name) }

    #: Move component `name` to the lifecycle state `target` (an id), walking the intermediate
    #: transitions as the resource manager does. Returns whether it got there.
    pub fn set_component_state(self, name: str, target: int) -> bool {
        let hw = self.by_name.get(name) ?? (throw ResourceError(f"hardware component '{name}' does not exist"))
        var guard = 0
        while hw.lifecycle_id != target {
            guard += 1
            if guard > 6 { return false }
            let cur = hw.lifecycle_id
            var ok = false
            if target == FINALIZED {
                ok = self.transition(hw, "shutdown", FINALIZED)
            } elif cur == UNCONFIGURED and (target == INACTIVE or target == ACTIVE) {
                ok = self.transition(hw, "configure", INACTIVE)
            } elif cur == INACTIVE and target == ACTIVE {
                ok = self.transition(hw, "activate", ACTIVE)
            } elif cur == ACTIVE and (target == INACTIVE or target == UNCONFIGURED) {
                ok = self.transition(hw, "deactivate", INACTIVE)
            } elif cur == INACTIVE and target == UNCONFIGURED {
                ok = self.transition(hw, "cleanup", UNCONFIGURED)
            } else {
                return false
            }
            if not ok { return false }
        }
        return true
    }

    fn call(
        self,
        hw: HardwareComponent,
        what: str,
        previous: LifecycleState
    ) -> TransitionCallbackReturn {
        if what == "configure" { return hw.on_configure(previous) }
        if what == "activate" { return hw.on_activate(previous) }
        if what == "deactivate" { return hw.on_deactivate(previous) }
        if what == "cleanup" { return hw.on_cleanup(previous) }
        return hw.on_shutdown(previous)
    }

    fn transition(self, hw: HardwareComponent, what: str, goal: int) -> bool {
        let previous = hw.get_lifecycle_state()
        var result = TransitionCallbackReturn.ERROR
        try {
            result = self.call(hw, what, previous)
        } catch e: Error {
            self.logger.error(
                f"Exception occurred while {what} of hardware '{hw.get_name()}': {e.message}"
            )
        }
        if result == TransitionCallbackReturn.SUCCESS {
            hw.lifecycle_id = goal
            self.logger.info(f"'{what}' hardware '{hw.get_name()}' ")
            self.refresh_availability(hw)
            return true
        }
        if result == TransitionCallbackReturn.ERROR { self.handle_error(hw) }
        return false
    }

    #: Run `on_error` of `hw` (after a failed callback, `read` or `write`): back to unconfigured or finalized.
    pub fn handle_error(self, hw: HardwareComponent) -> void {
        var r = TransitionCallbackReturn.ERROR
        try {
            r = hw.on_error(hw.get_lifecycle_state())
        } catch e: Error {
            self.logger.error(f"Exception in on_error of hardware '{hw.get_name()}': {e.message}")
        }
        hw.lifecycle_id = if r == TransitionCallbackReturn.SUCCESS {
            UNCONFIGURED
        } else {
            FINALIZED
        }
        self.refresh_availability(hw)
    }

    fn refresh_availability(self, hw: HardwareComponent) -> void {
        let up = hw.lifecycle_id == INACTIVE or hw.lifecycle_id == ACTIVE
        for n in hw.state_slots.keys() { self.available_state[n] = up }
        for n in hw.command_slots.keys() {
            self.available_command[n] = up
            if not up { self.claimed.remove(n) }
        }
        self.rw = self.components.filter(|c| c.lifecycle_id == INACTIVE or c.lifecycle_id == ACTIVE)
        self.writers = self.components.filter(
            |c| c.lifecycle_id == ACTIVE and c.get_type() != "sensor"
        )
    }

    #: Read every inactive or active component. Returns the names of components whose `read` failed
    #: (each has been through `on_error`).
    pub fn read(self, time: Time, period: Duration) -> list[str] {
        var failed: list[str] = []
        for hw in self.rw {
            var p = period
            if hw.info.rw_rate > 0 {
                let need = 1_000_000_000 // hw.info.rw_rate
                hw.rw_due = hw.last_rw_ns < 0 or time.nanoseconds - hw.last_rw_ns >= need
                if not hw.rw_due { continue }
                if hw.last_rw_ns >= 0 {
                    p = Duration(nanoseconds: time.nanoseconds - hw.last_rw_ns)
                }
                hw.last_rw_ns = time.nanoseconds
                hw.rw_period = p
            }
            var r = ReturnType.ERROR
            try {
                r = hw.read(time, p)
            } catch e: Error {
                self.logger.error(f"Exception thrown during read of '{hw.get_name()}': {e.message}")
            }
            if r == ReturnType.ERROR { failed.push(hw.get_name()) }
        }
        for n in failed { self.handle_error(self.by_name[n]) }
        return failed
    }

    #: Write every active component. Returns the names of components whose `write` failed.
    pub fn write(self, time: Time, period: Duration) -> list[str] {
        var failed: list[str] = []
        for hw in self.writers {
            var p = period
            if hw.info.rw_rate > 0 {
                if not hw.rw_due { continue }
                p = hw.rw_period
            }
            var r = ReturnType.ERROR
            try {
                r = hw.write(time, p)
            } catch e: Error {
                self.logger.error(
                    f"Exception thrown during write of '{hw.get_name()}': {e.message}"
                )
            }
            if r == ReturnType.ERROR { failed.push(hw.get_name()) }
        }
        for n in failed { self.handle_error(self.by_name[n]) }
        return failed
    }

    #: Whether state interface `name` exists.
    pub fn state_interface_exists(self, name: str) -> bool { return self.state_slots.has(name) }

    #: Whether command (or reference) interface `name` exists.
    pub fn command_interface_exists(self, name: str) -> bool { return self.command_slots.has(name) }

    #: Whether state interface `name` can be read now.
    pub fn state_interface_is_available(self, name: str) -> bool {
        return self.available_state.get(name) ?? false
    }

    #: Whether command interface `name` can be claimed now (ignoring existing claims).
    pub fn command_interface_is_available(self, name: str) -> bool {
        return self.available_command.get(name) ?? false
    }

    #: Whether command interface `name` is claimed.
    pub fn command_interface_is_claimed(self, name: str) -> bool { return self.claimed.has(name) }

    #: Every state interface name in export order.
    pub fn state_interface_keys(self) -> list[str] { return self.state_order }

    #: Every command and reference interface name in export order.
    pub fn command_interface_keys(self) -> list[str] { return self.command_order }

    #: The state interfaces that are available now.
    pub fn available_state_interfaces(self) -> list[str] {
        return self.state_order.filter(|n| self.available_state.get(n) ?? false)
    }

    #: The command interfaces that are available now.
    pub fn available_command_interfaces(self) -> list[str] {
        return self.command_order.filter(|n| self.available_command.get(n) ?? false)
    }

    #: Read access to state interface `name`.
    pub fn claim_state_interface(self, name: str) -> LoanedStateInterface {
        if self.state_slots.has(name) {
            if not (self.available_state.get(name) ?? false) {
                throw ResourceError(f"state interface '{name}' is not available")
            }
            return LoanedStateInterface(name, self.state_slots[name], self.values)
        }
        if self.command_slots.has(name) and self.reference_owner.has(name) {
            return LoanedStateInterface(name, self.command_slots[name], self.values)
        }
        throw ResourceError(f"state interface '{name}' does not exist")
    }

    #: Claim command interface `name` for `owner`; raises `ResourceError` when it is unknown, unavailable or claimed.
    pub fn claim_command_interface(self, name: str, owner: str = "") -> LoanedCommandInterface {
        if not self.command_slots.has(name) {
            throw ResourceError(f"command interface '{name}' does not exist")
        }
        if not (self.available_command.get(name) ?? false) {
            throw ResourceError(f"command interface '{name}' is not available")
        }
        let holder = self.claimed.get(name)
        if holder != null {
            throw ResourceError(
                f"command interface '{name}' is already claimed by '{holder ?? ""}'"
            )
        }
        self.claimed[name] = owner
        return LoanedCommandInterface(name, self.command_slots[name], self.values, self)
    }

    #: Release a claim on command interface `name`.
    pub fn release_command_interface(self, name: str) -> void { self.claimed.remove(name) }

    #: Export reference interfaces `names` (full names) of controller `owner`, unavailable until made available.
    pub fn add_reference_interfaces(self, owner: str, names: list[str]) -> void {
        for n in names {
            if self.command_slots.has(n) {
                throw ResourceError(f"reference interface '{n}' already exists")
            }
            self.command_slots[n] = self.values.len()
            self.values.push(float("nan"))
            self.command_owner[n] = owner
            self.reference_owner[n] = owner
            self.command_order.push(n)
            self.available_command[n] = false
        }
    }

    #: Remove the reference interfaces of controller `owner` (unload).
    pub fn remove_reference_interfaces(self, owner: str) -> void {
        var keep: list[str] = []
        for n in self.command_order {
            if self.reference_owner.get(n) == owner {
                self.command_slots.remove(n)
                self.command_owner.remove(n)
                self.reference_owner.remove(n)
                self.available_command.remove(n)
                self.claimed.remove(n)
            } else {
                keep.push(n)
            }
        }
        self.command_order = keep
    }

    #: Make the reference interfaces of controller `owner` claimable (or not).
    pub fn set_reference_availability(self, owner: str, available: bool) -> void {
        for (n, o) in self.reference_owner.items() {
            if o == owner { self.available_command[n] = available }
        }
    }

    #: The slots of `owner`'s reference interfaces, in export order.
    pub fn reference_slots(self, owner: str) -> list[int] {
        var out: list[int] = []
        for n in self.command_order {
            if self.reference_owner.get(n) == owner { out.push(self.command_slots[n]) }
        }
        return out
    }

    fn by_component(self, names: list[str]) -> dict[str, list[str]] {
        var out: dict[str, list[str]] = {}
        for n in names {
            let owner = self.command_owner.get(n)
            if owner == null or self.reference_owner.has(n) { continue }
            let o = owner ?? ""
            if not out.has(o) { out[o] = [] }
            out[o].push(n)
        }
        return out
    }

    #: Ask each affected component whether claiming `start` and releasing `stop` is a valid mode switch.
    pub fn prepare_command_mode_switch(self, start: list[str], stop: list[str]) -> bool {
        let a = self.by_component(start)
        let b = self.by_component(stop)
        for hw in self.components {
            let s = a.get(hw.get_name()) ?? []
            let t = b.get(hw.get_name()) ?? []
            if s.is_empty() and t.is_empty() { continue }
            if hw.prepare_command_mode_switch(s, t) != ReturnType.OK {
                self.logger.error(
                    f"Component '{hw.get_name()}' did not accept command interfaces combination"
                )
                return false
            }
        }
        return true
    }

    #: Tell each affected component to switch modes.
    pub fn perform_command_mode_switch(self, start: list[str], stop: list[str]) -> bool {
        let a = self.by_component(start)
        let b = self.by_component(stop)
        var ok = true
        for hw in self.components {
            let s = a.get(hw.get_name()) ?? []
            let t = b.get(hw.get_name()) ?? []
            if s.is_empty() and t.is_empty() { continue }
            if hw.perform_command_mode_switch(s, t) != ReturnType.OK {
                self.logger.error(f"Component '{hw.get_name()}' could not perform switch")
                ok = false
            }
        }
        return ok
    }

    #: Every component's name, type, plugin and lifecycle state label.
    pub fn components_summary(self) -> list[(str, str, str, str)] {
        return self.components.map(
            |c| (c.get_name(), c.get_type(), c.get_plugin_name(), state_label(c.lifecycle_id))
        )
    }
}
