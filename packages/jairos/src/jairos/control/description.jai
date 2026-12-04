#: The `<ros2_control>` URDF tag as hardware_interface's component parser reads it: hardware, joints,
#: sensors, GPIOs, their command and state interfaces, parameters and transmissions.
from std.xml import Element, XmlError, parse as parse_xml, to_string
from ..urdf.parser import parse as parse_urdf
from ..urdf.model import UrdfError

#: A `<ros2_control>` description that cannot be used, with the line it came from.
pub class HardwareDescriptionError extends ValueError {
    pub var line: int

    pub fn init(self, message: str, line: int = 0) {
        ValueError.init(self, if line > 0 { f"line {line}: {message}" } else { message })
        self.line = line
    }
}

#: One `<command_interface>` or `<state_interface>`: its name, limits, initial value, data type, size and params.
pub class InterfaceInfo {
    pub var name: str
    pub var min: str
    pub var max: str
    pub var initial_value: str
    pub var data_type: str
    pub var size: int
    pub var enable_limits: bool
    pub var parameters: dict[str, str]

    pub fn init(self, name: str) {
        self.name = name
        self.min = ""
        self.max = ""
        self.initial_value = ""
        self.data_type = "double"
        self.size = 1
        self.enable_limits = true
        self.parameters = {}
    }

    #: The initial value as a float (NaN when none is given, as Jazzy's handles start).
    pub fn initial(self) -> float {
        if self.initial_value == "" { return float("nan") }
        return _to_float(self.initial_value, f"initial_value of interface {self.name}", 0)
    }
}

#: A `<joint>`, `<sensor>` or `<gpio>` of a hardware component.
pub class ComponentInfo {
    pub var name: str
    pub var type_: str
    pub var command_interfaces: list[InterfaceInfo]
    pub var state_interfaces: list[InterfaceInfo]
    pub var parameters: dict[str, str]
    pub var is_mimic: bool
    pub var enable_limits: bool

    pub fn init(self, name: str, type_: str) {
        self.name = name
        self.type_ = type_
        self.command_interfaces = []
        self.state_interfaces = []
        self.parameters = {}
        self.is_mimic = false
        self.enable_limits = true
    }
}

#: One joint or actuator of a transmission: name, role, mechanical reduction, offset and interfaces.
pub class TransmissionEndInfo {
    pub var name: str
    pub var role: str
    pub var mechanical_reduction: float
    pub var offset: float
    pub var interfaces: list[str]

    pub fn init(self, name: str) {
        self.name = name
        self.role = ""
        self.mechanical_reduction = 1.0
        self.offset = 0.0
        self.interfaces = []
    }
}

#: A `<transmission>` inside `<ros2_control>`: name, plugin type, joints, actuators and parameters.
pub class TransmissionInfo {
    pub var name: str
    pub var type_: str
    pub var joints: list[TransmissionEndInfo]
    pub var actuators: list[TransmissionEndInfo]
    pub var parameters: dict[str, str]

    pub fn init(self, name: str) {
        self.name = name
        self.type_ = ""
        self.joints = []
        self.actuators = []
        self.parameters = {}
    }
}

#: One `<ros2_control>` element: a hardware component and everything it exposes.
pub class HardwareInfo {
    pub var name: str
    pub var type_: str
    pub var group: str
    pub var rw_rate: int
    pub var is_async: bool
    pub var hardware_plugin_name: str
    pub var hardware_parameters: dict[str, str]
    pub var joints: list[ComponentInfo]
    pub var sensors: list[ComponentInfo]
    pub var gpios: list[ComponentInfo]
    pub var transmissions: list[TransmissionInfo]
    pub var original_xml: str

    pub fn init(self, name: str, type_: str) {
        self.name = name
        self.type_ = type_
        self.group = ""
        self.rw_rate = 0
        self.is_async = false
        self.hardware_plugin_name = ""
        self.hardware_parameters = {}
        self.joints = []
        self.sensors = []
        self.gpios = []
        self.transmissions = []
        self.original_xml = ""
    }

    #: Joints, sensors and GPIOs in that order.
    pub fn components(self) -> list[ComponentInfo] {
        return self.joints + self.sensors + self.gpios
    }

    #: Hardware parameter `name` as a bool (`true`/`True`/`1`), or `fallback`.
    pub fn bool_param(self, name: str, fallback: bool = false) -> bool {
        let v = self.hardware_parameters.get(name)
        if v == null { return fallback }
        return parse_bool(v ?? "")
    }
}

#: hardware_interface's `parse_bool`: `true` in any case is true, everything else false.
pub fn parse_bool(text: str) -> bool {
    return text.strip().lower() == "true" or text.strip() == "1"
}

fn _to_float(text: str, what: str, line: int) -> float {
    let t = text.strip()
    let lower = t.lower()
    if lower == "nan" { return float("nan") }
    if lower == "inf" or lower == ".inf" { return float("inf") }
    if lower == "-inf" or lower == "-.inf" { return -float("inf") }
    let v = t.to_float()
    if v == null { throw HardwareDescriptionError(f"{what} is not a number: '{text}'", line) }
    return v ?? 0.0
}

fn _params(el: Element) -> dict[str, str] {
    var out: dict[str, str] = {}
    for p in el.find_all("param") {
        let name = p.get("name") ?? (throw HardwareDescriptionError(f"<param> in <{el.name}> has no name", p.line))
        out[name] = p.text.strip()
    }
    return out
}

fn _interface(el: Element) -> InterfaceInfo {
    let name = el.get("name") ?? (throw HardwareDescriptionError(f"<{el.name}> has no name attribute", el.line))
    let info = InterfaceInfo(name)
    info.data_type = el.get("data_type") ?? "double"
    let size = el.get("size")
    if size != null {
        let n = (size ?? "").strip().to_int()
        if n == null or (n ?? 0) < 1 {
            throw HardwareDescriptionError(
                f"size of interface {name} must be a positive integer, got '{size}'",
                el.line
            )
        }
        info.size = n ?? 1
    }
    let params = _params(el)
    if params.has("min") { info.min = params["min"] }
    if params.has("max") { info.max = params["max"] }
    if params.has("initial_value") {
        info.initial_value = params["initial_value"]
        _to_float(info.initial_value, f"initial_value of interface {name}", el.line)
    }
    if params.has("enable_limits") { info.enable_limits = parse_bool(params["enable_limits"]) }
    let limits = el.find("limits")
    if limits != null { info.enable_limits = parse_bool((limits ?? el).get("enable") ?? "true") }
    for (k, v) in params.items() {
        if k != "min" and k != "max" and k != "initial_value" and k != "enable_limits" {
            info.parameters[k] = v
        }
    }
    return info
}

fn _component(el: Element, type_: str) -> ComponentInfo {
    let name = el.get("name") ?? (throw HardwareDescriptionError(f"<{el.name}> has no name attribute", el.line))
    let c = ComponentInfo(name, type_)
    c.is_mimic = parse_bool(el.get("mimic") ?? "false")
    let limits = el.find("limits")
    if limits != null { c.enable_limits = parse_bool((limits ?? el).get("enable") ?? "true") }
    for child in el.children {
        if child.name == "command_interface" {
            c.command_interfaces.push(_interface(child))
        } elif child.name == "state_interface" {
            c.state_interfaces.push(_interface(child))
        } elif child.name == "param" {
            let pname = child.get("name") ?? (throw HardwareDescriptionError(f"<param> in <{el.name}> has no name", child.line))
            c.parameters[pname] = child.text.strip()
        } elif child.name != "limits" {
            throw HardwareDescriptionError(
                f"unknown element <{child.name}> in <{el.name} name=\"{name}\">",
                child.line
            )
        }
    }
    for i in c.command_interfaces + c.state_interfaces {
        i.enable_limits = i.enable_limits and c.enable_limits
    }
    return c
}

fn _end(el: Element) -> TransmissionEndInfo {
    let e = TransmissionEndInfo(el.get("name") ?? "")
    e.role = el.get("role") ?? ""
    for c in el.children {
        if c.name == "mechanical_reduction" {
            e.mechanical_reduction = _to_float(c.text, f"mechanical_reduction of {e.name}", c.line)
        } elif c.name == "offset" {
            e.offset = _to_float(c.text, f"offset of {e.name}", c.line)
        } elif c.name == "state_interface" or c.name == "command_interface" or c.name == "interface" {
            let n = c.get("name") ?? c.text.strip()
            if not e.interfaces.contains(n) { e.interfaces.push(n) }
        }
    }
    return e
}

fn _transmission(el: Element) -> TransmissionInfo {
    let t = TransmissionInfo(el.get("name") ?? "")
    for child in el.children {
        if child.name == "plugin" {
            t.type_ = child.text.strip()
        } elif child.name == "joint" {
            t.joints.push(_end(child))
        } elif child.name == "actuator" {
            t.actuators.push(_end(child))
        } elif child.name == "param" {
            t.parameters[child.get("name") ?? ""] = child.text.strip()
        }
    }
    return t
}

#: Read one `<ros2_control>` element.
pub fn parse_hardware(el: Element) -> HardwareInfo {
    let name = el.get("name") ?? (throw HardwareDescriptionError("<ros2_control> has no name attribute", el.line))
    let type_ = el.get("type") ?? (throw HardwareDescriptionError(f"<ros2_control name=\"{name}\"> has no type attribute", el.line))
    if type_ != "system" and type_ != "actuator" and type_ != "sensor" {
        throw HardwareDescriptionError(
            f"<ros2_control name=\"{name}\"> has type '{type_}'; use system, actuator or sensor",
            el.line
        )
    }
    let info = HardwareInfo(name, type_)
    info.original_xml = to_string(el)
    info.is_async = parse_bool(el.get("is_async") ?? "false")
    let rate = el.get("rw_rate")
    if rate != null {
        let r = (rate ?? "").strip().to_int()
        if r == null or (r ?? 0) < 0 {
            throw HardwareDescriptionError(
                f"rw_rate of {name} must be a non-negative integer, got '{rate}'",
                el.line
            )
        }
        info.rw_rate = r ?? 0
    }
    var saw_hardware = false
    for child in el.children {
        if child.name == "hardware" {
            saw_hardware = true
            for h in child.children {
                if h.name == "plugin" {
                    info.hardware_plugin_name = h.text.strip()
                } elif h.name == "group" {
                    info.group = h.text.strip()
                } elif h.name == "param" {
                    let pname = h.get("name") ?? (throw HardwareDescriptionError("<param> in <hardware> has no name", h.line))
                    info.hardware_parameters[pname] = h.text.strip()
                } else {
                    throw HardwareDescriptionError(
                        f"unknown element <{h.name}> in <hardware>",
                        h.line
                    )
                }
            }
        } elif child.name == "joint" {
            info.joints.push(_component(child, "joint"))
        } elif child.name == "sensor" {
            info.sensors.push(_component(child, "sensor"))
        } elif child.name == "gpio" {
            info.gpios.push(_component(child, "gpio"))
        } elif child.name == "transmission" {
            info.transmissions.push(_transmission(child))
        } else {
            throw HardwareDescriptionError(
                f"unknown element <{child.name}> in <ros2_control name=\"{name}\">",
                child.line
            )
        }
    }
    if not saw_hardware {
        throw HardwareDescriptionError(
            f"<ros2_control name=\"{name}\"> has no <hardware> element",
            el.line
        )
    }
    if info.hardware_plugin_name == "" {
        throw HardwareDescriptionError(f"<hardware> of {name} has no <plugin>", el.line)
    }
    return info
}

#: Every `<ros2_control>` element of the URDF in `urdf`, checked against the robot: each joint of a
#: hardware component must be a joint of the URDF (raises `HardwareDescriptionError` otherwise).
#:
#: ```
#: let infos = parse_control_resources_from_urdf(read_file("arm.urdf"))
#: infos[0].hardware_plugin_name      # "mock_components/GenericSystem"
#: ```
pub fn parse_control_resources_from_urdf(urdf: str) -> list[HardwareInfo] {
    var root: Element? = null
    try {
        root = parse_xml(urdf)
    } catch e: XmlError {
        throw HardwareDescriptionError(f"robot description is not XML: {e.message}", e.line)
    }
    let el = root ?? (throw HardwareDescriptionError("empty robot description"))
    if el.name != "robot" {
        throw HardwareDescriptionError("the robot description has no <robot> root", el.line)
    }
    var joints: list[str] = []
    try {
        let robot = parse_urdf(urdf)
        for j in robot.joints { joints.push(j.name) }
    } catch e: UrdfError {
        throw HardwareDescriptionError(f"invalid URDF: {e.message}")
    }
    var out: list[HardwareInfo] = []
    for c in el.children {
        if c.name != "ros2_control" { continue }
        let info = parse_hardware(c)
        for j in info.joints {
            if not joints.contains(j.name) {
                throw HardwareDescriptionError(
                    f"joint '{j.name}' of hardware {info.name} is not a joint of the URDF",
                    c.line
                )
            }
        }
        out.push(info)
    }
    if out.is_empty() {
        throw HardwareDescriptionError("the robot description has no <ros2_control> tag")
    }
    return out
}
