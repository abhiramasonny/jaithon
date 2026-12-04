#: mock_components/GenericSystem: hardware that mirrors each command to the state of the same name, or
#: integrates position, velocity and acceleration with `calculate_dynamics`, for tests and dry runs.
from ..lifecycle import LifecycleState, TransitionCallbackReturn
from ..time import Time, Duration
from .description import HardwareInfo, InterfaceInfo
from .hardware import SystemInterface, InterfaceDescription, ReturnType, register_hardware
from .kernels import mirror, mock_dynamics

let _STANDARD = ["position", "velocity", "acceleration", "effort"]

#: The mock system. Hardware parameters as in ros2_control: `calculate_dynamics`, `mock_sensor_commands`,
#: `mock_gpio_commands`, `disable_commands`, `position_state_following_offset` and
#: `custom_interface_with_following_offset`.
pub class GenericSystem extends SystemInterface {
    pub var calculate_dynamics: bool
    pub var mock_sensor_commands: bool
    pub var mock_gpio_commands: bool
    pub var disable_commands: bool
    pub var offset: float
    pub var offset_interface: str
    pub var mirror_cmd: list[int]
    pub var mirror_state: list[int]
    pub var offset_cmd: list[int]
    pub var offset_state: list[int]
    pub var mode: list[int]
    pub var sp: list[int]
    pub var sv: list[int]
    pub var sa: list[int]
    pub var cp: list[int]
    pub var cv: list[int]
    pub var ca: list[int]
    pub var other_cmd: list[int]
    pub var other_state: list[int]
    pub var warned: bool

    pub fn init(self) {
        super.init()
        self.calculate_dynamics = false
        self.mock_sensor_commands = false
        self.mock_gpio_commands = false
        self.disable_commands = false
        self.offset = 0.0
        self.offset_interface = ""
        self.mirror_cmd = []
        self.mirror_state = []
        self.offset_cmd = []
        self.offset_state = []
        self.mode = []
        self.sp = []
        self.sv = []
        self.sa = []
        self.cp = []
        self.cv = []
        self.ca = []
        self.other_cmd = []
        self.other_state = []
        self.warned = false
    }

    pub fn on_init(self, info: HardwareInfo) -> TransitionCallbackReturn {
        self.calculate_dynamics = info.bool_param("calculate_dynamics")
        self.mock_sensor_commands = info.bool_param("mock_sensor_commands")
        self.mock_gpio_commands = info.bool_param("mock_gpio_commands")
        self.disable_commands = info.bool_param("disable_commands")
        let off = info.hardware_parameters.get("position_state_following_offset")
        if off != null {
            self.offset = (off ?? "0").to_float() ?? 0.0
            self.offset_interface = info.hardware_parameters.get("custom_interface_with_following_offset") ?? ""
        }
        return TransitionCallbackReturn.SUCCESS
    }

    pub fn export_unlisted_command_interface_descriptions(self) -> list[InterfaceDescription] {
        var out: list[InterfaceDescription] = []
        if self.mock_sensor_commands {
            for s in self.info.sensors {
                for st in s.state_interfaces { out.push(InterfaceDescription(s.name, st)) }
            }
        }
        if self.mock_gpio_commands {
            for g in self.info.gpios {
                for st in g.state_interfaces {
                    if not g.command_interfaces.any(|c| c.name == st.name) {
                        out.push(InterfaceDescription(g.name, st))
                    }
                }
            }
        }
        return out
    }

    pub fn on_configure(self, previous: LifecycleState) -> TransitionCallbackReturn {
        self.build_maps()
        return TransitionCallbackReturn.SUCCESS
    }

    pub fn prepare_command_mode_switch(self, start: list[str], stop: list[str]) -> ReturnType {
        if not self.calculate_dynamics { return ReturnType.OK }
        var seen: dict[str, int] = {}
        for key in start {
            for j in self.info.joints {
                if key.starts_with(j.name + "/") {
                    let iface = key.slice(j.name.len() + 1, key.len())
                    if iface == "position" or iface == "velocity" or iface == "acceleration" {
                        seen[j.name] = (seen.get(j.name) ?? 0) + 1
                    }
                }
            }
        }
        for (name, n) in seen.items() {
            if n > 1 {
                self.logger.error(f"joint '{name}' got more than one command mode to start")
                return ReturnType.ERROR
            }
        }
        return ReturnType.OK
    }

    pub fn perform_command_mode_switch(self, start: list[str], stop: list[str]) -> ReturnType {
        if not self.calculate_dynamics { return ReturnType.OK }
        for (j, joint) in self.info.joints.enumerate() {
            for key in stop {
                if key.starts_with(joint.name + "/") { self.mode[j] = -1 }
            }
            for key in start {
                if key == joint.name + "/position" { self.mode[j] = 0 }
                if key == joint.name + "/velocity" { self.mode[j] = 1 }
                if key == joint.name + "/acceleration" { self.mode[j] = 2 }
            }
        }
        return ReturnType.OK
    }

    #: Precompute the slot lists `read` works on.
    pub fn build_maps(self) -> void {
        self.mirror_cmd = []
        self.mirror_state = []
        self.offset_cmd = []
        self.offset_state = []
        self.mode = []
        self.sp = []
        self.sv = []
        self.sa = []
        self.cp = []
        self.cv = []
        self.ca = []
        self.other_cmd = []
        self.other_state = []
        for j in self.info.joints {
            let n = j.name
            if self.calculate_dynamics {
                self.sp.push(self.state_slots.get(n + "/position") ?? -1)
                self.sv.push(self.state_slots.get(n + "/velocity") ?? -1)
                self.sa.push(self.state_slots.get(n + "/acceleration") ?? -1)
                self.cp.push(self.command_slots.get(n + "/position") ?? -1)
                self.cv.push(self.command_slots.get(n + "/velocity") ?? -1)
                self.ca.push(self.command_slots.get(n + "/acceleration") ?? -1)
                var m = -1
                if j.command_interfaces.len() == 1 {
                    let c = j.command_interfaces[0].name
                    m = if c == "position" {
                        0
                    } elif c == "velocity" {
                        1
                    } elif c == "acceleration" {
                        2
                    } else {
                        -1
                    }
                }
                self.mode.push(m)
                for c in j.command_interfaces {
                    if not _STANDARD.slice(0, 3).contains(c.name) { self.add_pair(n, c.name) }
                }
            } else {
                for c in j.command_interfaces { self.add_pair(n, c.name) }
            }
        }
        for s in self.info.sensors {
            for st in s.state_interfaces { self.add_pair(s.name, st.name) }
        }
        for g in self.info.gpios {
            for c in g.command_interfaces { self.add_pair(g.name, c.name) }
            for st in g.state_interfaces { self.add_pair(g.name, st.name) }
        }
    }

    fn add_pair(self, prefix: str, iface: str) -> void {
        let key = prefix + "/" + iface
        let c = self.command_slots.get(key)
        let s = self.state_slots.get(key)
        if c == null or s == null { return }
        let with_offset = if self.offset_interface != "" {
            iface == self.offset_interface
        } else {
            iface == "position"
        }
        if with_offset and self.offset != 0.0 {
            self.offset_cmd.push(c ?? 0)
            self.offset_state.push(s ?? 0)
        } else {
            self.mirror_cmd.push(c ?? 0)
            self.mirror_state.push(s ?? 0)
        }
    }

    pub fn read(self, time: Time, period: Duration) -> ReturnType {
        if self.disable_commands {
            if not self.warned {
                self.logger.warn("Command propagation is disabled - no values will be returned!")
                self.warned = true
            }
            return ReturnType.OK
        }
        if self.calculate_dynamics {
            let dt = float(period.nanoseconds) / 1e9
            if dt > 0.0 {
                let off = if self.offset_interface == "" { self.offset } else { 0.0 }
                mock_dynamics(
                    self.values,
                    self.mode,
                    self.sp,
                    self.sv,
                    self.sa,
                    self.cp,
                    self.cv,
                    self.ca,
                    dt,
                    off
                )
            }
        }
        var bad = mirror(self.values, self.mirror_cmd, self.mirror_state, 0.0)
        if self.offset_cmd.len() > 0 {
            bad += mirror(self.values, self.offset_cmd, self.offset_state, self.offset)
        }
        if bad > 0 { return ReturnType.ERROR }
        return ReturnType.OK
    }

    pub fn write(self, time: Time, period: Duration) -> ReturnType { return ReturnType.OK }
}

register_hardware("mock_components/GenericSystem", GenericSystem)
register_hardware("fake_components/GenericSystem", GenericSystem)
