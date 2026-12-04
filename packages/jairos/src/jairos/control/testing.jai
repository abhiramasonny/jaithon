#: Test assets for ros2_control code (ros2_control_test_assets): URDF builders for a mock arm and a mock
#: differential drive base, and `ControlRig`, a controller manager stepped on a manual clock.
from ..runtime import Context
from ..time import Time, Duration, TimeSource
from ..node import Node
from ..executor import SingleThreadedExecutor
from ..params import Parameter
from .manager import ControllerManager

fn _iface(tag: str, name: str, initial: float?) -> str {
    if initial == null { return f"      <{tag} name=\"{name}\"/>\n" }
    return f"      <{tag} name=\"{name}\"><param name=\"initial_value\">{initial ?? 0.0}</param></{tag}>\n"
}

fn _hardware(params: dict[str, str]) -> str {
    var out = "    <hardware>\n      <plugin>mock_components/GenericSystem</plugin>\n"
    for k in sorted(params.keys()) { out += f"      <param name=\"{k}\">{params[k]}</param>\n" }
    return out + "    </hardware>\n"
}

#: A URDF of a serial arm with `joints` revolute joints `joint1..N` on mock hardware (`ArmSystem`), each with
#: the given command and state interfaces (states start at `initial`). `extras` adds a force-torque sensor
#: `tcp_fts`, a GPIO `flange_io` and a prismatic `finger_joint` on a second, actuator-type component.
pub fn arm_urdf(
    joints: int = 2,
    command: list[str] = ["position", "velocity"],
    state: list[str] = ["position", "velocity"],
    hardware: dict[str, str] = {},
    initial: list[float] = [],
    extras: bool = false
) -> str {
    var out = "<?xml version=\"1.0\"?>\n<robot name=\"arm\">\n  <link name=\"base_link\"/>\n"
    var parent = "base_link"
    for i in 1..joints + 1 {
        out += f"  <link name=\"link{i}\"/>\n"
        let axis = if i % 2 == 1 { "0 0 1" } else { "0 1 0" }
        out += f"  <joint name=\"joint{i}\" type=\"revolute\"><parent link=\"{parent}\"/><child link=\"link{i}\"/><origin xyz=\"0 0 0.2\" rpy=\"0 0 0\"/><axis xyz=\"{axis}\"/><limit lower=\"-3.14\" upper=\"3.14\" effort=\"10\" velocity=\"2\"/></joint>\n"
        parent = f"link{i}"
    }
    if extras {
        out += f"  <link name=\"finger\"/>\n  <joint name=\"finger_joint\" type=\"prismatic\"><parent link=\"{parent}\"/><child link=\"finger\"/><axis xyz=\"1 0 0\"/><limit lower=\"0\" upper=\"0.08\" effort=\"20\" velocity=\"0.2\"/></joint>\n"
    }
    out += "  <ros2_control name=\"ArmSystem\" type=\"system\">\n" + _hardware(hardware)
    for i in 1..joints + 1 {
        out += f"    <joint name=\"joint{i}\">\n"
        for c in command { out += _iface("command_interface", c, null) }
        for s in state {
            let v = if s == "position" and initial.len() >= i { initial[i - 1] } else { 0.0 }
            out += _iface("state_interface", s, v)
        }
        out += "    </joint>\n"
    }
    if extras {
        out += "    <sensor name=\"tcp_fts\">\n"
        for k in ["force.x", "force.y", "force.z", "torque.x", "torque.y", "torque.z"] {
            out += _iface("state_interface", k, 0.0)
        }
        out += "      <param name=\"frame_id\">tool</param>\n    </sensor>\n"
        out += "    <gpio name=\"flange_io\">\n" +
            _iface("command_interface", "out1", null) +
            _iface("state_interface", "out1", 0.0) +
            "    </gpio>\n"
    }
    out += "  </ros2_control>\n"
    if extras {
        out += "  <ros2_control name=\"GripperActuator\" type=\"actuator\">\n" + _hardware({})
        out += "    <joint name=\"finger_joint\">\n" + _iface("command_interface", "position", null)
        out += _iface("state_interface", "position", 0.0) +
            _iface("state_interface", "velocity", 0.0) +
            "    </joint>\n  </ros2_control>\n"
    }
    return out + "</robot>\n"
}

#: A URDF of a differential drive base: wheels `left_wheel_joint` and `right_wheel_joint` with velocity
#: commands on mock hardware that integrates them (`calculate_dynamics`), plus an `imu` sensor.
pub fn diffbot_urdf() -> str {
    var out = "<?xml version=\"1.0\"?>\n<robot name=\"diffbot\">\n  <link name=\"base_link\"/>\n"
    for side in ["left", "right"] {
        let y = if side == "left" { "0.2" } else { "-0.2" }
        out += f"  <link name=\"{side}_wheel\"/>\n  <joint name=\"{side}_wheel_joint\" type=\"continuous\"><parent link=\"base_link\"/><child link=\"{side}_wheel\"/><origin xyz=\"0 {y} 0\" rpy=\"-1.5708 0 0\"/><axis xyz=\"0 0 1\"/></joint>\n"
    }
    out += "  <ros2_control name=\"DiffBotSystem\" type=\"system\">\n" +
        _hardware({"calculate_dynamics": "true"})
    for side in ["left", "right"] {
        out += f"    <joint name=\"{side}_wheel_joint\">\n" +
            _iface("command_interface", "velocity", null)
        out += _iface("state_interface", "position", 0.0) +
            _iface("state_interface", "velocity", 0.0) +
            "    </joint>\n"
    }
    out += "    <sensor name=\"imu\">\n"
    for k in [
        "orientation.x",
        "orientation.y",
        "orientation.z",
        "orientation.w",
        "angular_velocity.x",
        "angular_velocity.y",
        "angular_velocity.z",
        "linear_acceleration.x",
        "linear_acceleration.y",
        "linear_acceleration.z",
    ] {
        out += _iface("state_interface", k, 0.0)
    }
    return out + "    </sensor>\n  </ros2_control>\n</robot>\n"
}

#: A URDF of a wheeled base on mock hardware with dynamics: each name in `wheels` is a continuous joint with a
#: velocity command, each name in `steering` a revolute joint with a position command; all report position
#: and velocity.
pub fn wheeled_urdf(wheels: list[str], steering: list[str] = []) -> str {
    var out = "<?xml version=\"1.0\"?>\n<robot name=\"base\">\n  <link name=\"base_link\"/>\n"
    for j in wheels + steering {
        let kind = if steering.contains(j) { "revolute" } else { "continuous" }
        let lim = if kind == "revolute" {
            "<limit lower=\"-1.2\" upper=\"1.2\" effort=\"10\" velocity=\"10\"/>"
        } else {
            ""
        }
        out += f"  <link name=\"{j}_link\"/>\n  <joint name=\"{j}\" type=\"{kind}\"><parent link=\"base_link\"/><child link=\"{j}_link\"/><axis xyz=\"0 0 1\"/>{lim}</joint>\n"
    }
    out += "  <ros2_control name=\"BaseSystem\" type=\"system\">\n" +
        _hardware({"calculate_dynamics": "true"})
    for j in wheels + steering {
        let cmd = if steering.contains(j) { "position" } else { "velocity" }
        out += f"    <joint name=\"{j}\">\n" + _iface("command_interface", cmd, null)
        out += _iface("state_interface", "position", 0.0) +
            _iface("state_interface", "velocity", 0.0) +
            "    </joint>\n"
    }
    return out + "  </ros2_control>\n</robot>\n"
}

#: A URDF of a planar 2-link arm (joint1 about z at the base, joint2 about z 0.5 m out, tool 0.5 m further)
#: on mock hardware with position commands and a force-torque sensor `ft` at `tool`.
pub fn ft_arm_urdf() -> str {
    var out = "<?xml version=\"1.0\"?>\n<robot name=\"ftarm\">\n  <link name=\"base_link\"/><link name=\"l1\"/><link name=\"l2\"/><link name=\"tool\"/>\n"
    out += "  <joint name=\"joint1\" type=\"revolute\"><parent link=\"base_link\"/><child link=\"l1\"/><axis xyz=\"0 0 1\"/><limit lower=\"-3\" upper=\"3\" effort=\"10\" velocity=\"2\"/></joint>\n"
    out += "  <joint name=\"joint2\" type=\"revolute\"><parent link=\"l1\"/><child link=\"l2\"/><origin xyz=\"0.5 0 0\" rpy=\"0 0 0\"/><axis xyz=\"0 0 1\"/><limit lower=\"-3\" upper=\"3\" effort=\"10\" velocity=\"2\"/></joint>\n"
    out += "  <joint name=\"tool_joint\" type=\"fixed\"><parent link=\"l2\"/><child link=\"tool\"/><origin xyz=\"0.5 0 0\" rpy=\"0 0 0\"/></joint>\n"
    out += "  <ros2_control name=\"FtArm\" type=\"system\">\n" + _hardware({})
    for j in ["joint1", "joint2"] {
        out += f"    <joint name=\"{j}\">\n" +
            _iface("command_interface", "position", null) +
            _iface("state_interface", "position", 0.0) +
            _iface("state_interface", "velocity", 0.0) +
            "    </joint>\n"
    }
    out += "    <sensor name=\"ft\">\n"
    for k in ["force.x", "force.y", "force.z", "torque.x", "torque.y", "torque.z"] {
        out += _iface("state_interface", k, 0.0)
    }
    return out + "    </sensor>\n  </ros2_control>\n</robot>\n"
}

#: A controller manager, its executor and a `probe` node on one manual clock. `run(n)` advances the clock
#: one period per cycle, steps read, update and write, then lets the executor deliver messages.
pub class ControlRig {
    pub let ts: TimeSource
    pub let ctx: Context
    pub let cm: ControllerManager
    pub let ex: SingleThreadedExecutor
    pub let probe: Node
    pub var t: int
    pub let period: int

    pub fn init(self, urdf: str, params: dict[str, any] = {}, rate: int = 100) {
        self.t = 1_000_000_000
        self.ts = TimeSource.manual_at(self.t)
        self.ctx = Context(args: [], time: self.ts)
        var p: dict[str, any] = {"update_rate": rate}
        for (k, v) in params.items() { p[k] = v }
        self.cm = ControllerManager(urdf, context: self.ctx, parameter_overrides: p, timer: false)
        self.ex = SingleThreadedExecutor(self.ctx)
        self.ex.add_node(self.cm)
        self.probe = Node("probe", context: self.ctx, enable_rosout: false)
        self.ex.add_node(self.probe)
        self.period = 1_000_000_000 // rate
    }

    #: Load controller `name` of `type_name`, set `params` on its node, and configure it.
    pub fn load(
        self,
        name: str,
        type_name: str,
        params: dict[str, any] = {},
        configure: bool = true
    ) -> any {
        let c = self.cm.load_controller(name, type_name)
        let n = c.get_node()
        var ps: list[Parameter] = []
        for (k, v) in params.items() {
            if n.has_parameter(k) { ps.push(Parameter(k, v)) } else { n.declare_parameter(k, v) }
        }
        if ps.len() > 0 { n.set_parameters(ps) }
        if configure and not self.cm.configure_controller(name) {
            throw RuntimeError(f"configuring {name} failed")
        }
        return c
    }

    #: Spin until nothing is ready (at most `rounds` passes).
    pub fn settle(self, rounds: int = 20) -> void {
        for i in 0..rounds {
            if self.ex.spin_some() == 0 { return }
        }
    }

    #: Run `cycles` control cycles, spinning the executor after each.
    pub fn run(self, cycles: int) -> void {
        for i in 0..cycles {
            self.t += self.period
            self.ts.set(self.t)
            self.cm.step(Time(nanoseconds: self.t), Duration(nanoseconds: self.period))
            self.settle(4)
        }
    }

    #: The value of state interface `name`.
    pub fn state(self, name: str) -> float {
        let rm = self.cm.resource_manager
        return rm.values[rm.state_slots[name]]
    }

    #: The value of command interface `name`.
    pub fn command(self, name: str) -> float {
        let rm = self.cm.resource_manager
        return rm.values[rm.command_slots[name]]
    }

    #: Shut the context down.
    pub fn close(self) -> void { self.ctx.shutdown() }
}
