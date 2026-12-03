#: The URDF data model: robot, links, joints, geometry, materials, transmissions and gazebo extensions.
#: Field names and defaults follow urdfdom; every parsed node keeps the line it came from.
from std.xml import Element, to_string

#: A malformed robot description, with the 1-based `line` of the fault (0 when it belongs to no single line).
pub class UrdfError extends ValueError {
    pub var line: int

    fn init(self, message: str, line: int = 0) {
        super(message)
        self.line = line
    }
}

#: A problem urdfdom tolerates: the offending element is dropped and parsing goes on.
pub class UrdfIssue {
    pub var message: str
    pub var line: int

    pub fn init(self, message: str, line: int) {
        self.message = message
        self.line = line
    }

    pub fn __repr__(self) -> str { return f"line {self.line}: {self.message}" }
}

#: A position and orientation: `xyz` metres and `rpy` radians (fixed-axis roll, pitch, yaw).
pub class Origin {
    pub var xyz: list[float]
    pub var rpy: list[float]

    pub fn init(self, xyz: list[float]? = null, rpy: list[float]? = null) {
        self.xyz = xyz ?? [0.0, 0.0, 0.0]
        self.rpy = rpy ?? [0.0, 0.0, 0.0]
    }

    pub fn __eq__(self, o: any) -> bool {
        if not o is Origin { return false }
        return self.xyz == o.xyz and self.rpy == o.rpy
    }

    pub fn __repr__(self) -> str { return f"Origin(xyz={self.xyz}, rpy={self.rpy})" }
}

#: Mass properties of a link, about its center of mass at `origin`.
pub class Inertial {
    pub var origin: Origin
    pub var mass: float
    pub var ixx: float
    pub var ixy: float
    pub var ixz: float
    pub var iyy: float
    pub var iyz: float
    pub var izz: float
    pub var line: int

    pub fn init(self) {
        self.origin = Origin()
        self.mass = 0.0
        self.ixx = 0.0
        self.ixy = 0.0
        self.ixz = 0.0
        self.iyy = 0.0
        self.iyz = 0.0
        self.izz = 0.0
        self.line = 0
    }
}

#: A shape: `kind` is "box" (`size`), "cylinder" (`radius`, `length`), "sphere" (`radius`) or "mesh" (`filename`, `scale`).
pub class Geometry {
    pub var kind: str
    pub var size: list[float]
    pub var radius: float
    pub var length: float
    pub var filename: str
    pub var scale: list[float]

    pub fn init(self, kind: str) {
        self.kind = kind
        self.size = [0.0, 0.0, 0.0]
        self.radius = 0.0
        self.length = 0.0
        self.filename = ""
        self.scale = [1.0, 1.0, 1.0]
    }
}

#: A named color (`rgba`) and/or `texture` file; `has_color` tells whether `rgba` was given.
pub class Material {
    pub var name: str
    pub var rgba: list[float]
    pub var has_color: bool
    pub var texture: str
    pub var line: int

    pub fn init(self, name: str) {
        self.name = name
        self.rgba = [0.0, 0.0, 0.0, 1.0]
        self.has_color = false
        self.texture = ""
        self.line = 0
    }
}

#: A `<visual>`: `name` may be empty, `material` null when none was given.
pub class Visual {
    pub var name: str
    pub var origin: Origin
    pub var geometry: Geometry
    pub var material: Material?
    pub var line: int

    pub fn init(self, geometry: Geometry) {
        self.name = ""
        self.origin = Origin()
        self.geometry = geometry
        self.material = null
        self.line = 0
    }
}

#: A `<collision>` shape.
pub class Collision {
    pub var name: str
    pub var origin: Origin
    pub var geometry: Geometry
    pub var line: int

    pub fn init(self, geometry: Geometry) {
        self.name = ""
        self.origin = Origin()
        self.geometry = geometry
        self.line = 0
    }
}

#: A rigid link with its optional inertial, visuals, collisions and any unknown child elements.
pub class Link {
    pub var name: str
    pub var inertial: Inertial?
    pub var visuals: list[Visual]
    pub var collisions: list[Collision]
    pub var extensions: list[Element]
    pub var line: int

    pub fn init(self, name: str) {
        self.name = name
        self.inertial = null
        self.visuals = []
        self.collisions = []
        self.extensions = []
        self.line = 0
    }
}

#: `<limit>`: bounds in radians or metres, `effort` in N or Nm and `velocity` in rad/s or m/s.
pub class JointLimits {
    pub var lower: float
    pub var upper: float
    pub var effort: float
    pub var velocity: float

    pub fn init(self) {
        self.lower = 0.0
        self.upper = 0.0
        self.effort = 0.0
        self.velocity = 0.0
    }
}

#: `<dynamics>`.
pub class JointDynamics {
    pub var damping: float
    pub var friction: float

    pub fn init(self) {
        self.damping = 0.0
        self.friction = 0.0
    }
}

#: `<mimic>`: this joint follows `joint` as `multiplier * position + offset`.
pub class JointMimic {
    pub var joint: str
    pub var multiplier: float
    pub var offset: float

    pub fn init(self, joint: str) {
        self.joint = joint
        self.multiplier = 1.0
        self.offset = 0.0
    }
}

#: `<safety_controller>`.
pub class SafetyController {
    pub var soft_lower_limit: float
    pub var soft_upper_limit: float
    pub var k_position: float
    pub var k_velocity: float

    pub fn init(self) {
        self.soft_lower_limit = 0.0
        self.soft_upper_limit = 0.0
        self.k_position = 0.0
        self.k_velocity = 0.0
    }
}

#: `<calibration>`; a field is null when the attribute was absent.
pub class JointCalibration {
    pub var rising: float?
    pub var falling: float?
    pub var reference_position: float?

    pub fn init(self) {
        self.rising = null
        self.falling = null
        self.reference_position = null
    }
}

#: A joint between `parent` and `child` links; `type` is revolute, continuous, prismatic, fixed, floating or planar.
pub class Joint {
    pub var name: str
    pub var kind: str
    pub var parent: str
    pub var child: str
    pub var origin: Origin
    pub var axis: list[float]
    pub var limit: JointLimits?
    pub var dynamics: JointDynamics?
    pub var mimic: JointMimic?
    pub var safety: SafetyController?
    pub var calibration: JointCalibration?
    pub var extensions: list[Element]
    pub var line: int

    pub fn init(self, name: str, kind: str, parent: str, child: str) {
        self.name = name
        self.kind = kind
        self.parent = parent
        self.child = child
        self.origin = Origin()
        self.axis = [1.0, 0.0, 0.0]
        self.limit = null
        self.dynamics = null
        self.mimic = null
        self.safety = null
        self.calibration = null
        self.extensions = []
        self.line = 0
    }

    #: Whether the joint has one scalar position (revolute, continuous or prismatic).
    pub fn is_movable(self) -> bool {
        return self.kind == "revolute" or self.kind == "continuous" or self.kind == "prismatic"
    }
}

#: A `<joint>` reference inside a transmission, with its hardware interfaces.
pub class TransmissionJoint {
    pub var name: str
    pub var hardware_interfaces: list[str]

    pub fn init(self, name: str) {
        self.name = name
        self.hardware_interfaces = []
    }
}

#: An `<actuator>` inside a transmission.
pub class TransmissionActuator {
    pub var name: str
    pub var mechanical_reduction: float
    pub var hardware_interfaces: list[str]

    pub fn init(self, name: str) {
        self.name = name
        self.mechanical_reduction = 1.0
        self.hardware_interfaces = []
    }
}

#: A `<transmission>`.
pub class Transmission {
    pub var name: str
    pub var kind: str
    pub var joints: list[TransmissionJoint]
    pub var actuators: list[TransmissionActuator]
    pub var line: int

    pub fn init(self, name: str) {
        self.name = name
        self.kind = ""
        self.joints = []
        self.actuators = []
        self.line = 0
    }
}

#: A `<gazebo>` extension, kept raw: its `reference` link or joint (empty for the robot) and the element itself.
pub class GazeboExtension {
    pub var reference: str
    pub var element: Element

    pub fn init(self, reference: str, element: Element) {
        self.reference = reference
        self.element = element
    }

    #: The extension serialized back to XML text.
    pub fn xml(self) -> str {
        return to_string(self.element)
    }
}

#: A parsed robot description.
#:
#: `links` and `joints` are in document order; `root` is the one link that is no joint's child. `issues` lists
#: what urdfdom would log and tolerate. `extensions` holds unknown top-level elements such as `ros2_control`, kept raw.
pub class Robot {
    pub var name: str
    pub var links: list[Link]
    pub var joints: list[Joint]
    pub var materials: dict[str, Material]
    pub var transmissions: list[Transmission]
    pub var gazebo: list[GazeboExtension]
    pub var extensions: list[Element]
    pub var issues: list[UrdfIssue]
    pub var root: str
    var link_index: dict[str, Link]
    var joint_index: dict[str, Joint]
    var child_joint: dict[str, Joint]
    var children: dict[str, list[Joint]]

    pub fn init(self, name: str) {
        self.name = name
        self.links = []
        self.joints = []
        self.materials = {}
        self.transmissions = []
        self.gazebo = []
        self.extensions = []
        self.issues = []
        self.root = ""
        self.link_index = {}
        self.joint_index = {}
        self.child_joint = {}
        self.children = {}
    }

    #: The link named `name`, or null.
    pub fn link(self, name: str) -> Link? { return self.link_index.get(name) }

    #: The joint named `name`, or null.
    pub fn joint(self, name: str) -> Joint? { return self.joint_index.get(name) }

    #: The joint whose child is `link`, or null for the root.
    pub fn parent_joint(self, link: str) -> Joint? { return self.child_joint.get(link) }

    #: The joints that have `link` as their parent.
    pub fn child_joints(self, link: str) -> list[Joint] { return self.children.get(link) ?? [] }

    #: The joints with one scalar position, in document order.
    pub fn movable_joints(self) -> list[Joint] { return self.joints.filter(|j| j.is_movable()) }

    #: Register a link (used by the parser).
    pub fn add_link(self, link: Link) -> void {
        self.links.push(link)
        self.link_index[link.name] = link
    }

    #: Register a joint (used by the parser).
    pub fn add_joint(self, joint: Joint) -> void {
        self.joints.push(joint)
        self.joint_index[joint.name] = joint
    }

    #: Index the tree: set `root` and the parent and child lookups. Raises `UrdfError` like urdfdom for dangling links, two parents, loops and multiple roots.
    pub fn build_tree(self) -> void {
        self.child_joint = {}
        self.children = {}
        for j in self.joints {
            if not self.link_index.has(j.parent) {
                throw UrdfError(
                    f"parent link [{j.parent}] of joint [{j.name}] not found. This is not valid according to the URDF spec. Every link you refer to from a joint needs to be explicitly defined in the robot description.",
                    j.line
                )
            }
            if not self.link_index.has(j.child) {
                throw UrdfError(
                    f"Failed to build tree: child link [{j.child}] of joint [{j.name}] not found",
                    j.line
                )
            }
            if self.child_joint.has(j.child) {
                throw UrdfError(
                    f"Failed to build tree: link [{j.child}] already has a parent joint [{self.child_joint[j.child].name}], second joint [{j.name}]",
                    j.line
                )
            }
            if j.parent == j.child {
                throw UrdfError(
                    f"Failed to build tree: joint [{j.name}] connects link [{j.child}] to itself",
                    j.line
                )
            }
            self.child_joint[j.child] = j
            if not self.children.has(j.parent) { self.children[j.parent] = [] }
            self.children[j.parent].push(j)
        }
        var roots: list[str] = []
        for l in self.links {
            if not self.child_joint.has(l.name) { roots.push(l.name) }
        }
        if self.links.len() == 0 {
            throw UrdfError("No link elements found in the robot description", 0)
        }
        if roots.len() == 0 {
            throw UrdfError(
                "Failed to find root link: no link without a parent joint, the robot is not a valid tree",
                0
            )
        }
        if roots.len() > 1 {
            throw UrdfError(
                f"Failed to find root link: two root links found: [{roots[0]}] and [{roots[1]}]",
                self.link_index[roots[1]].line
            )
        }
        self.root = roots[0]
        var seen: set[str] = set()
        var stack: list[str] = [self.root]
        while stack.len() > 0 {
            let name = stack.pop()
            seen.add(name)
            for j in self.child_joints(name) { stack.push(j.child) }
        }
        if seen.len() != self.links.len() {
            throw UrdfError(
                "Failed to build tree: the joints form a loop, the robot is not a valid tree",
                0
            )
        }
    }

    #: Every link below `link` (and `link` itself) in depth-first order, children in joint order.
    pub fn subtree(self, link: str) -> list[str] {
        var out: list[str] = []
        var stack: list[str] = [link]
        while stack.len() > 0 {
            let name = stack.pop()
            out.push(name)
            let kids = self.child_joints(name)
            var i = kids.len() - 1
            while i >= 0 {
                stack.push(kids[i].child)
                i -= 1
            }
        }
        return out
    }

    #: The text `check_urdf` prints for the tree: root and indented children.
    pub fn tree_text(self) -> str {
        var lines: list[str] = [
            f"robot name is: {self.name}",
            "---------- Successfully Parsed XML ---------------",
        ]
        let kids = self.child_joints(self.root)
        lines.push(f"root Link: {self.root} has {kids.len()} child(ren)")
        self._tree_lines(self.root, 1, lines)
        return "\n".join(lines) + "\n"
    }

    fn _tree_lines(self, link: str, depth: int, lines: list[str]) -> void {
        var names = self.child_joints(link).map(|j| j.name)
        names.sort()
        var n = 0
        for joint_name in names {
            n += 1
            let child = self.joint_index[joint_name].child
            lines.push("    ".repeat(depth) + f"child({n}):  {child}")
            self._tree_lines(child, depth + 1, lines)
        }
    }
}
