#: Parse URDF text into a `Robot`, following urdfdom: fatal faults raise `UrdfError` with a line, tolerated ones become `Robot.issues`.
from std.io import read_file
from std.math import sqrt
from std.xml import Element, XmlError, parse as parse_xml
from .model import UrdfError, UrdfIssue, Origin, Inertial, Geometry, Material, Visual, Collision, Link
from .model import JointLimits, JointDynamics, JointMimic, SafetyController, JointCalibration, Joint
from .model import TransmissionJoint, TransmissionActuator, Transmission, GazeboExtension, Robot

let _JOINT_KINDS = ["revolute", "continuous", "prismatic", "fixed", "floating", "planar"]

class _Skip extends ValueError {
    pub var line: int

    fn init(self, message: str, line: int) {
        super(message)
        self.line = line
    }
}

fn _number(text: str) -> float? {
    let trimmed = text.strip()
    if trimmed == "" { return null }
    return trimmed.to_float()
}

fn _vector(text: str, count: int, line: int) -> list[float] {
    let parts = text.split()
    if parts.len() != count {
        throw _Skip(
            f"Parser found {parts.len()} elements but {count} expected while parsing vector [{text}]",
            line
        )
    }
    var out: list[float] = []
    for part in parts {
        let v = _number(part)
        if v is null {
            throw _Skip(
                f"Unable to parse component [{part}] to a double (while parsing a vector value)",
                line
            )
        }
        out.push(v)
    }
    return out
}

fn _attr_number(el: Element, key: str, fallback: float? = null) -> float {
    let text = el.get(key)
    if text is null {
        if fallback is null { throw _Skip(f"<{el.name}> is missing the {key} attribute", el.line) }
        return fallback
    }
    let v = _number(text)
    if v is null { throw _Skip(f"<{el.name}> attribute {key}=\"{text}\" is not a number", el.line) }
    return v
}

fn _origin(parent: Element) -> Origin {
    let o = parent.find("origin")
    let out = Origin()
    if o is null { return out }
    let el = o
    let xyz = el.get("xyz")
    let rpy = el.get("rpy")
    if xyz is not null { out.xyz = _vector(xyz, 3, el.line) }
    if rpy is not null { out.rpy = _vector(rpy, 3, el.line) }
    return out
}

fn _geometry(parent: Element) -> Geometry {
    let g = parent.find("geometry")
    if g is null { throw _Skip(f"<{parent.name}> has no geometry element", parent.line) }
    let geom = g
    if geom.children.len() == 0 {
        throw _Skip("Geometry tag contains no child element.", geom.line)
    }
    let shape = geom.children[0]
    if shape.name == "box" {
        let size = shape.get("size")
        if size is null { throw _Skip("Box shape has no size attribute", shape.line) }
        let out = Geometry("box")
        out.size = _vector(size, 3, shape.line)
        return out
    }
    if shape.name == "sphere" {
        if not shape.has("radius") {
            throw _Skip("Sphere shape must have a radius attribute", shape.line)
        }
        let out = Geometry("sphere")
        out.radius = _attr_number(shape, "radius")
        return out
    }
    if shape.name == "cylinder" {
        if not shape.has("length") or not shape.has("radius") {
            throw _Skip("Cylinder shape must have both length and radius attributes", shape.line)
        }
        let out = Geometry("cylinder")
        out.radius = _attr_number(shape, "radius")
        out.length = _attr_number(shape, "length")
        return out
    }
    if shape.name == "mesh" {
        let name = shape.get("filename")
        if name is null { throw _Skip("Mesh must contain a filename attribute", shape.line) }
        let out = Geometry("mesh")
        out.filename = name
        let scale = shape.get("scale")
        if scale is not null { out.scale = _vector(scale, 3, shape.line) }
        return out
    }
    throw _Skip(f"Unknown geometry type '{shape.name}'", shape.line)
}

fn _material(el: Element, only_name_ok: bool) -> Material {
    let name = el.get("name")
    if name is null { throw _Skip("Material must contain a name attribute", el.line) }
    let out = Material(name)
    out.line = el.line
    let color = el.find("color")
    if color is not null {
        let c = color
        let rgba = c.get("rgba")
        if rgba is null { throw _Skip(f"Material [{name}] color has no rgba", c.line) }
        out.rgba = _vector(rgba, 4, c.line)
        out.has_color = true
    }
    let texture = el.find("texture")
    if texture is not null {
        let t = texture
        let file = t.get("filename")
        if file is not null { out.texture = file }
    }
    if not out.has_color and out.texture == "" and not only_name_ok {
        throw _Skip(f"Material [{name}] color has no rgba", el.line)
    }
    return out
}

class _Parser {
    let strict: bool
    let robot: Robot

    fn init(self, robot: Robot, strict: bool) {
        self.robot = robot
        self.strict = strict
    }

    fn issue(self, message: str, line: int) -> void {
        if self.strict { throw UrdfError(message, line) }
        self.robot.issues.push(UrdfIssue(message, line))
    }

    pub fn global_material(self, el: Element) -> void {
        try {
            let m = _material(el, false)
            if self.robot.materials.has(m.name) {
                throw UrdfError(f"material '{m.name}' is not unique", el.line)
            }
            self.robot.materials[m.name] = m
        } catch e: _Skip {
            self.issue(e.message, e.line)
            self.issue(f"Material [{el.get("name") ?? ""}] not defined in file", el.line)
        }
    }

    fn visual_material(self, el: Element, owner: str) -> Material? {
        let m = _material(el, true)
        if m.has_color or m.texture != "" {
            if not self.robot.materials.has(m.name) { self.robot.materials[m.name] = m }
            return m
        }
        let known = self.robot.materials.get(m.name)
        if known is null {
            self.issue(f"Link [{owner}] material [{m.name}] is not defined", el.line)
            return m
        }
        return known
    }

    fn inertial(self, el: Element) -> Inertial {
        let out = Inertial()
        out.line = el.line
        out.origin = _origin(el)
        let mass = el.find("mass")
        if mass is null { throw _Skip("Inertial element must have a mass element", el.line) }
        let m = mass
        if not m.has("value") {
            throw _Skip("Inertial: mass element must have value attribute", m.line)
        }
        out.mass = _attr_number(m, "value")
        let inertia = el.find("inertia")
        if inertia is null { throw _Skip("Inertial element must have inertia element", el.line) }
        let i = inertia
        for key in ["ixx", "ixy", "ixz", "iyy", "iyz", "izz"] {
            if not i.has(key) {
                throw _Skip(f"Inertial: inertia element missing {key} attribute", i.line)
            }
        }
        out.ixx = _attr_number(i, "ixx")
        out.ixy = _attr_number(i, "ixy")
        out.ixz = _attr_number(i, "ixz")
        out.iyy = _attr_number(i, "iyy")
        out.iyz = _attr_number(i, "iyz")
        out.izz = _attr_number(i, "izz")
        return out
    }

    pub fn link(self, el: Element) -> void {
        let name = el.get("name")
        if name is null { self.issue("No name given for the link.", el.line) }
        let link = Link(name ?? "")
        link.line = el.line
        for child in el.children {
            if child.name == "inertial" {
                try {
                    link.inertial = self.inertial(child)
                } catch e: _Skip {
                    self.issue(e.message, e.line)
                    self.issue(
                        f"Could not parse inertial element for Link [{link.name}]",
                        child.line
                    )
                }
            } elif child.name == "visual" {
                try {
                    let visual = Visual(_geometry(child))
                    visual.line = child.line
                    visual.name = child.get("name") ?? ""
                    visual.origin = _origin(child)
                    let material = child.find("material")
                    if material is not null {
                        visual.material = self.visual_material(material, link.name)
                    }
                    link.visuals.push(visual)
                } catch e: _Skip {
                    self.issue(e.message, e.line)
                    self.issue(f"Could not parse visual element for Link [{link.name}]", child.line)
                }
            } elif child.name == "collision" {
                try {
                    let collision = Collision(_geometry(child))
                    collision.line = child.line
                    collision.name = child.get("name") ?? ""
                    collision.origin = _origin(child)
                    link.collisions.push(collision)
                } catch e: _Skip {
                    self.issue(e.message, e.line)
                    self.issue(
                        f"Could not parse collision element for Link [{link.name}]",
                        child.line
                    )
                }
            } else {
                link.extensions.push(child)
            }
        }
        if self.robot.link(link.name) is not null {
            throw UrdfError(f"link '{link.name}' is not unique", el.line)
        }
        self.robot.add_link(link)
    }

    pub fn joint(self, el: Element) -> void {
        let name = el.get("name")
        if name is null { throw UrdfError("unnamed joint found", el.line) }
        let joint_name = name
        let kind = el.get("type")
        if kind is null {
            throw UrdfError(
                f"Joint [{joint_name}] has no type, check to see if it's a reserved keyword",
                el.line
            )
        }
        if not _JOINT_KINDS.contains(kind) {
            throw UrdfError(f"Joint [{joint_name}] has an unknown type [{kind}]", el.line)
        }
        let parent = el.find("parent")
        let child = el.find("child")
        if parent is null or
            child is null or
            parent.get("link") is null or
            child.get("link") is null {
            throw UrdfError(
                f"Joint [{joint_name}] is missing a parent or child link element",
                el.line
            )
        }
        let joint = Joint(joint_name, kind, parent.get("link") ?? "", child.get("link") ?? "")
        joint.line = el.line
        try {
            joint.origin = _origin(el)
            for child_el in el.children {
                self.joint_child(joint, child_el)
            }
        } catch e: _Skip {
            throw UrdfError(f"Joint [{joint_name}]: {e.message}", e.line)
        }
        if (joint.kind == "revolute" or joint.kind == "prismatic") and joint.limit is null {
            throw UrdfError(
                f"Joint [{joint_name}] is of type {joint.kind.upper()} but it does not specify limits",
                el.line
            )
        }
        if self.robot.joint(joint_name) is not null {
            throw UrdfError(f"joint '{joint_name}' is not unique", el.line)
        }
        self.robot.add_joint(joint)
    }

    fn joint_child(self, joint: Joint, c: Element) -> void {
        if c.name == "axis" {
            let xyz = c.get("xyz")
            if xyz is not null {
                let v = _vector(xyz, 3, c.line)
                let n = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
                if n == 0.0 {
                    self.issue(f"Joint [{joint.name}] has a zero axis", c.line)
                    joint.axis = v
                } else {
                    joint.axis = [v[0] / n, v[1] / n, v[2] / n]
                }
            }
        } elif c.name == "limit" {
            let limit = JointLimits()
            limit.lower = _attr_number(c, "lower", 0.0)
            limit.upper = _attr_number(c, "upper", 0.0)
            limit.effort = _attr_number(c, "effort")
            limit.velocity = _attr_number(c, "velocity")
            joint.limit = limit
        } elif c.name == "dynamics" {
            if not c.has("damping") and not c.has("friction") {
                throw _Skip(
                    "joint dynamics element specified with no damping and no friction",
                    c.line
                )
            }
            let dynamics = JointDynamics()
            dynamics.damping = _attr_number(c, "damping", 0.0)
            dynamics.friction = _attr_number(c, "friction", 0.0)
            joint.dynamics = dynamics
        } elif c.name == "mimic" {
            let target = c.get("joint")
            if target is null {
                throw _Skip("joint mimic element specified with no joint attribute", c.line)
            }
            let mimic = JointMimic(target)
            mimic.multiplier = _attr_number(c, "multiplier", 1.0)
            mimic.offset = _attr_number(c, "offset", 0.0)
            joint.mimic = mimic
        } elif c.name == "safety_controller" {
            let safety = SafetyController()
            safety.soft_lower_limit = _attr_number(c, "soft_lower_limit", 0.0)
            safety.soft_upper_limit = _attr_number(c, "soft_upper_limit", 0.0)
            safety.k_position = _attr_number(c, "k_position", 0.0)
            safety.k_velocity = _attr_number(c, "k_velocity")
            joint.safety = safety
        } elif c.name == "calibration" {
            let calibration = JointCalibration()
            if c.has("rising") { calibration.rising = _attr_number(c, "rising") }
            if c.has("falling") { calibration.falling = _attr_number(c, "falling") }
            if c.has("reference_position") {
                calibration.reference_position = _attr_number(c, "reference_position")
            }
            joint.calibration = calibration
        } elif c.name != "origin" and c.name != "parent" and c.name != "child" {
            joint.extensions.push(c)
        }
    }

    pub fn transmission(self, el: Element) -> void {
        let t = Transmission(el.get("name") ?? "")
        t.line = el.line
        for c in el.children {
            if c.name == "type" {
                t.kind = c.text.strip()
            } elif c.name == "joint" {
                let tj = TransmissionJoint(c.get("name") ?? "")
                for h in c.find_all("hardwareInterface") {
                    tj.hardware_interfaces.push(h.text.strip())
                }
                t.joints.push(tj)
            } elif c.name == "actuator" {
                let ta = TransmissionActuator(c.get("name") ?? "")
                for h in c.find_all("hardwareInterface") {
                    ta.hardware_interfaces.push(h.text.strip())
                }
                let reduction = c.find("mechanicalReduction")
                if reduction is not null {
                    let v = _number(reduction.text)
                    if v is null {
                        self.issue(
                            f"Transmission [{t.name}] has a malformed mechanicalReduction",
                            c.line
                        )
                    } else {
                        ta.mechanical_reduction = v
                    }
                }
                t.actuators.push(ta)
            }
        }
        self.robot.transmissions.push(t)
    }
}

#: Parse the URDF in `text`. With `strict`, a tolerated problem (urdfdom's logged errors) raises instead of landing in `issues`.
#:
#: ```
#: let robot = parse("<robot name='r'><link name='a'/><link name='b'/><joint name='j' type='fixed'><parent link='a'/><child link='b'/></joint></robot>")
#: robot.root                      # "a"
#: ```
pub fn parse(text: str, strict: bool = false) -> Robot {
    var root: Element? = null
    try {
        root = parse_xml(text)
    } catch e: XmlError {
        throw UrdfError(e.message, e.line)
    }
    let el = root ?? (throw UrdfError("no root element", 0))
    if el.name != "robot" {
        throw UrdfError("Could not find the 'robot' element in the xml file", el.line)
    }
    let name = el.get("name")
    if name is null { throw UrdfError("No name given for the robot.", el.line) }
    let robot = Robot(name ?? "")
    let p = _Parser(robot, strict)
    for c in el.children {
        if c.name == "material" { p.global_material(c) }
    }
    for c in el.children {
        if c.name == "link" { p.link(c) }
    }
    for c in el.children {
        if c.name == "joint" { p.joint(c) }
    }
    for c in el.children {
        if c.name == "transmission" {
            p.transmission(c)
        } elif c.name == "gazebo" {
            robot.gazebo.push(GazeboExtension(c.get("reference") ?? "", c))
        } elif c.name != "material" and c.name != "link" and c.name != "joint" {
            robot.extensions.push(c)
        }
    }
    robot.build_tree()
    return robot
}

#: Read the file at `path` and parse it.
pub fn parse_file(path: str, strict: bool = false) -> Robot {
    return parse(read_file(path), strict)
}
