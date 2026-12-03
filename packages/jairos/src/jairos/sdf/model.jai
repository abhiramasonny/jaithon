#: The SDFormat data model: worlds, models, links, joints, frames, shapes, sensors, plugins and poses with `relative_to` resolution.
#: Every object keeps its source `element` so any tag the model does not name stays readable.
from std.xml import Element
from jairos.tf2.math import Vector3, Quaternion, Transform

#: A malformed or unresolvable SDF, with the file and 1-based line when known.
pub class SdfError extends ValueError {
    pub var file: str
    pub var line: int

    fn init(self, message: str, file: str = "", line: int = 0) {
        super(message)
        self.file = file
        self.line = line
    }
}

#: A pose: `translation` and `rotation`, `relative_to` the named frame ("" for the default frame of the owner).
pub class Pose {
    pub var translation: Vector3
    pub var rotation: Quaternion
    pub var relative_to: str

    pub fn init(
        self,
        translation: Vector3? = null,
        rotation: Quaternion? = null,
        relative_to: str = ""
    ) {
        self.translation = translation ?? Vector3()
        self.rotation = rotation ?? Quaternion()
        self.relative_to = relative_to
    }

    #: The pose as a rigid transform.
    pub fn transform(self) -> Transform { return Transform(self.translation, self.rotation) }

    #: `[x, y, z, roll, pitch, yaw]` with radians.
    pub fn xyzrpy(self) -> list[float] {
        let (roll, pitch, yaw) = self.rotation.to_rpy()
        return [self.translation.x, self.translation.y, self.translation.z, roll, pitch, yaw]
    }
}

#: A shape: `kind` is box (`size`), sphere, cylinder, capsule (`radius`, `length`), ellipsoid (`size` as radii), plane (`normal`, `size2` of two floats), mesh (`uri`, `scale`), cone, heightmap or polyline (kept raw).
pub class Geometry {
    pub var kind: str
    pub var size: list[float]
    pub var radius: float
    pub var length: float
    pub var normal: list[float]
    pub var size2: list[float]
    pub var uri: str
    pub var scale: list[float]
    pub var element: Element

    pub fn init(self, kind: str, element: Element) {
        self.kind = kind
        self.size = [1.0, 1.0, 1.0]
        self.radius = 1.0
        self.length = 1.0
        self.normal = [0.0, 0.0, 1.0]
        self.size2 = [1.0, 1.0]
        self.uri = ""
        self.scale = [1.0, 1.0, 1.0]
        self.element = element
    }
}

#: A visual's material colors (rgba lists, null when absent); PBR maps stay in `element`.
pub class Material {
    pub var ambient: list[float]?
    pub var diffuse: list[float]?
    pub var specular: list[float]?
    pub var emissive: list[float]?
    pub var element: Element

    pub fn init(self, element: Element) {
        self.ambient = null
        self.diffuse = null
        self.specular = null
        self.emissive = null
        self.element = element
    }
}

#: A `<visual>`.
pub class Visual {
    pub var name: str
    pub var pose: Pose
    pub var geometry: Geometry?
    pub var material: Material?
    pub var cast_shadows: bool
    pub var element: Element

    pub fn init(self, name: str, element: Element) {
        self.name = name
        self.pose = Pose()
        self.geometry = null
        self.material = null
        self.cast_shadows = true
        self.element = element
    }
}

#: A `<collision>`; `surface` friction and contact tags stay in `element`.
pub class Collision {
    pub var name: str
    pub var pose: Pose
    pub var geometry: Geometry?
    pub var element: Element

    pub fn init(self, name: str, element: Element) {
        self.name = name
        self.pose = Pose()
        self.geometry = null
        self.element = element
    }
}

#: A link's `<inertial>`: mass in kg, the inertia tensor and the center of mass pose.
pub class Inertial {
    pub var pose: Pose
    pub var mass: float
    pub var ixx: float
    pub var ixy: float
    pub var ixz: float
    pub var iyy: float
    pub var iyz: float
    pub var izz: float

    pub fn init(self) {
        self.pose = Pose()
        self.mass = 1.0
        self.ixx = 1.0
        self.ixy = 0.0
        self.ixz = 0.0
        self.iyy = 1.0
        self.iyz = 0.0
        self.izz = 1.0
    }
}

#: A `<plugin>`: its `name`, `filename` and raw children (`param` reads one child's text).
pub class Plugin {
    pub var name: str
    pub var filename: str
    pub var element: Element

    pub fn init(self, name: str, filename: str, element: Element) {
        self.name = name
        self.filename = filename
        self.element = element
    }

    #: The text of the child element `tag`, or null.
    pub fn param(self, tag: str) -> str? {
        let child = self.element.find(tag)
        if child is null { return null }
        return child.text.strip()
    }
}

#: A `<sensor>`; its type-specific settings (noise, camera, imu) stay in `element`.
pub class Sensor {
    pub var name: str
    pub var kind: str
    pub var pose: Pose
    pub var update_rate: float
    pub var topic: str
    pub var always_on: bool
    pub var frame_id: str
    pub var element: Element

    pub fn init(self, name: str, kind: str, element: Element) {
        self.name = name
        self.kind = kind
        self.pose = Pose()
        self.update_rate = 0.0
        self.topic = ""
        self.always_on = false
        self.frame_id = ""
        self.element = element
    }
}

#: A `<light>`.
pub class Light {
    pub var name: str
    pub var kind: str
    pub var pose: Pose
    pub var cast_shadows: bool
    pub var diffuse: list[float]
    pub var specular: list[float]
    pub var direction: list[float]
    pub var element: Element

    pub fn init(self, name: str, kind: str, element: Element) {
        self.name = name
        self.kind = kind
        self.pose = Pose()
        self.cast_shadows = false
        self.diffuse = [1.0, 1.0, 1.0, 1.0]
        self.specular = [0.1, 0.1, 0.1, 1.0]
        self.direction = [0.0, 0.0, -1.0]
        self.element = element
    }
}

#: A `<link>`.
pub class Link {
    pub var name: str
    pub var pose: Pose
    pub var inertial: Inertial?
    pub var visuals: list[Visual]
    pub var collisions: list[Collision]
    pub var sensors: list[Sensor]
    pub var gravity: bool
    pub var self_collide: bool
    pub var kinematic: bool
    pub var element: Element

    pub fn init(self, name: str, element: Element) {
        self.name = name
        self.pose = Pose()
        self.inertial = null
        self.visuals = []
        self.collisions = []
        self.sensors = []
        self.gravity = true
        self.self_collide = false
        self.kinematic = false
        self.element = element
    }
}

#: A joint `<axis>` or `<axis2>`.
pub class JointAxis {
    pub var xyz: list[float]
    pub var lower: float
    pub var upper: float
    pub var effort: float
    pub var velocity: float
    pub var damping: float
    pub var friction: float
    pub var expressed_in: str
    pub var element: Element

    pub fn init(self, element: Element) {
        self.xyz = [0.0, 0.0, 1.0]
        self.lower = -1e16
        self.upper = 1e16
        self.effort = -1.0
        self.velocity = -1.0
        self.damping = 0.0
        self.friction = 0.0
        self.expressed_in = ""
        self.element = element
    }
}

#: A `<joint>`; `parent` and `child` name links (or `world`).
pub class Joint {
    pub var name: str
    pub var kind: str
    pub var parent: str
    pub var child: str
    pub var pose: Pose
    pub var axis: JointAxis?
    pub var axis2: JointAxis?
    pub var element: Element

    pub fn init(self, name: str, kind: str, parent: str, child: str, element: Element) {
        self.name = name
        self.kind = kind
        self.parent = parent
        self.child = child
        self.pose = Pose()
        self.axis = null
        self.axis2 = null
        self.element = element
    }
}

#: An explicit `<frame>` attached to `attached_to`, with `pose`.
pub class Frame {
    pub var name: str
    pub var attached_to: str
    pub var pose: Pose

    pub fn init(self, name: str, attached_to: str) {
        self.name = name
        self.attached_to = attached_to
        self.pose = Pose()
    }
}

fn _identity() -> Transform { return Transform() }

#: A `<model>`: links, joints, frames, nested models and plugins. A merge-included model's content is merged in and
#: gets a frame `_merged__<name>__model__` that its entities are placed relative to, as sdformat does.
pub class Model {
    pub var name: str
    pub var pose: Pose
    pub var is_static: bool
    pub var self_collide: bool
    pub var canonical_link: str
    pub var links: list[Link]
    pub var joints: list[Joint]
    pub var frames: list[Frame]
    pub var models: list[Model]
    pub var plugins: list[Plugin]
    pub var uri: str
    pub var element: Element

    pub fn init(self, name: str, element: Element) {
        self.name = name
        self.pose = Pose()
        self.is_static = false
        self.self_collide = false
        self.canonical_link = ""
        self.links = []
        self.joints = []
        self.frames = []
        self.models = []
        self.plugins = []
        self.uri = ""
        self.element = element
    }

    #: The link named `name`, or null.
    pub fn link(self, name: str) -> Link? {
        for l in self.links {
            if l.name == name { return l }
        }
        return null
    }

    #: The joint named `name`, or null.
    pub fn joint(self, name: str) -> Joint? {
        for j in self.joints {
            if j.name == name { return j }
        }
        return null
    }

    #: The nested model named `name`, or null.
    pub fn model(self, name: str) -> Model? {
        for m in self.models {
            if m.name == name { return m }
        }
        return null
    }

    #: The frame named `name`, or null.
    pub fn frame(self, name: str) -> Frame? {
        for f in self.frames {
            if f.name == name { return f }
        }
        return null
    }

    fn defined(self, name: str) -> tuple[bool, str, Pose?] {
        for l in self.links {
            if l.name == name {
                return (true, if l.pose.relative_to == "" {
                    "__model__"
                } else {
                    l.pose.relative_to
                }, l.pose)
            }
        }
        for j in self.joints {
            if j.name == name {
                return (true, if j.pose.relative_to == "" {
                    j.child
                } else {
                    j.pose.relative_to
                }, j.pose)
            }
        }
        for f in self.frames {
            if f.name == name {
                let base = if f.pose.relative_to != "" { f.pose.relative_to } else { f.attached_to }
                return (true, base, f.pose)
            }
        }
        for m in self.models {
            if m.name == name {
                return (true, if m.pose.relative_to == "" {
                    "__model__"
                } else {
                    m.pose.relative_to
                }, m.pose)
            }
        }
        return (false, "", null)
    }

    #: The pose of the frame `name` expressed in the model frame (`__model__`), following every `relative_to` link.
    pub fn pose_in_model(self, name: str) -> Transform {
        var chain: list[str] = []
        var current = name
        var result = _identity()
        while current != "__model__" and current != "" {
            if chain.len() > 1000 or chain.contains(current) {
                throw SdfError(
                    f"relative_to cycle through frame [{current}] in model [{self.name}]"
                )
            }
            chain.push(current)
            let (found, base, pose) = self.defined(current)
            if not found {
                throw SdfError(
                    f"frame [{current}] is not a link, joint, frame or nested model of model [{self.name}]"
                )
            }
            let here = (pose ?? Pose()).transform()
            result = here * result
            current = base
        }
        return result
    }

    #: The pose of the frame `name` expressed in the frame `relative_to`.
    pub fn resolve_pose(self, name: str, relative_to: str = "__model__") -> Transform {
        let inner = self.pose_in_model(name)
        if relative_to == "__model__" { return inner }
        return self.pose_in_model(relative_to).inverse() * inner
    }

    #: `[x, y, z, roll, pitch, yaw]` of `name` in the model frame.
    pub fn xyzrpy(self, name: str) -> list[float] {
        let t = self.pose_in_model(name)
        let (roll, pitch, yaw) = t.rotation.to_rpy()
        return [t.origin.x, t.origin.y, t.origin.z, roll, pitch, yaw]
    }

    #: The unit axis of joint `name` expressed in the joint frame, resolving the axis' `expressed_in` frame.
    pub fn joint_axis(self, name: str) -> list[float] {
        let j = self.joint(name) ?? (throw SdfError(f"joint [{name}] not found in model [{self.name}]"))
        let axis = j.axis ?? (throw SdfError(f"joint [{name}] has no axis"))
        var v = Vector3(axis.xyz[0], axis.xyz[1], axis.xyz[2])
        let n = v.length()
        if n > 0.0 { v = v * (1.0 / n) }
        if axis.expressed_in != "" and axis.expressed_in != name {
            v = self.resolve_pose(axis.expressed_in, name).rotation.rotate(v)
        }
        return [v.x, v.y, v.z]
    }

    #: A visual, collision or sensor pose given in its link, expressed in the model frame.
    pub fn pose_of_in_link(self, link: str, local: Pose) -> Transform {
        return self.pose_in_model(link) * local.transform()
    }
}

#: A `<physics>` block.
pub class Physics {
    pub var name: str
    pub var kind: str
    pub var max_step_size: float
    pub var real_time_factor: float
    pub var real_time_update_rate: float
    pub var element: Element

    pub fn init(self, element: Element) {
        self.name = ""
        self.kind = "ode"
        self.max_step_size = 0.001
        self.real_time_factor = 1.0
        self.real_time_update_rate = 1000.0
        self.element = element
    }
}

#: A `<world>`.
pub class World {
    pub var name: str
    pub var gravity: list[float]
    pub var magnetic_field: list[float]
    pub var atmosphere: str
    pub var physics: list[Physics]
    pub var lights: list[Light]
    pub var models: list[Model]
    pub var plugins: list[Plugin]
    pub var spherical_coordinates: dict[str, any]
    pub var scene: Element?
    pub var element: Element

    pub fn init(self, name: str, element: Element) {
        self.name = name
        self.gravity = [0.0, 0.0, -9.8066]
        self.magnetic_field = [5.5645e-06, 2.28758e-05, -4.23884e-05]
        self.atmosphere = ""
        self.physics = []
        self.lights = []
        self.models = []
        self.plugins = []
        self.spherical_coordinates = {}
        self.scene = null
        self.element = element
    }

    #: The model named `name`, or null.
    pub fn model(self, name: str) -> Model? {
        for m in self.models {
            if m.name == name { return m }
        }
        return null
    }

    #: The model `name`'s pose in the world, following `relative_to` through other models.
    pub fn model_pose(self, name: str) -> Transform {
        var current = name
        var result = _identity()
        var seen: list[str] = []
        while current != "world" and current != "" {
            if seen.contains(current) {
                throw SdfError(f"relative_to cycle through model [{current}]")
            }
            seen.push(current)
            let m = self.model(current) ?? (throw SdfError(f"model [{current}] not found in world [{self.name}]"))
            result = m.pose.transform() * result
            current = m.pose.relative_to
        }
        return result
    }
}

#: A parsed SDF file: its `version`, models and worlds.
pub class Sdf {
    pub var version: str
    pub var models: list[Model]
    pub var worlds: list[World]
    pub var element: Element

    pub fn init(self, version: str, element: Element) {
        self.version = version
        self.models = []
        self.worlds = []
        self.element = element
    }

    #: The first (usually only) model, or null.
    pub fn model(self) -> Model? {
        return if self.models.len() > 0 { self.models[0] } else { null }
    }

    #: The first (usually only) world, or null.
    pub fn world(self) -> World? {
        return if self.worlds.len() > 0 { self.worlds[0] } else { null }
    }
}
