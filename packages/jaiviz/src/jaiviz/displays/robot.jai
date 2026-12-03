#: RobotModel: a URDF from the `/robot_description` topic (latched), a file, or a node's parameter, drawn
#: link by link (boxes, cylinders, spheres and meshes through std.render's loaders) at each link's tf pose.
from jairos import SyncParametersClient
from jairos.msg.std_msgs import String
from jairos.tf2 import TransformException
from jairos.urdf import Geometry, Robot, UrdfError, Visual, parse, parse_file
from std.io import Path, read_file
from std.render import Material, Mesh, Node
import std.math
from jaiviz.context import Pickable
from jaiviz.display import Display, ERROR, OK, WARN, lit_color
from jaiviz.geom import apply, mul, pose_matrix
from jaiviz.resources import model_for

fn _origin_matrix(xyz: list[float], rpy: list[float]) -> list[float] {
    let cr = math.cos(rpy[0] / 2.0)
    let sr = math.sin(rpy[0] / 2.0)
    let cp = math.cos(rpy[1] / 2.0)
    let sp = math.sin(rpy[1] / 2.0)
    let cy = math.cos(rpy[2] / 2.0)
    let sy = math.sin(rpy[2] / 2.0)
    let qx = sr * cp * cy - cr * sp * sy
    let qy = cr * sp * cy + sr * cp * sy
    let qz = cr * cp * sy - sr * sp * cy
    let qw = cr * cp * cy + sr * sp * sy
    return pose_matrix(xyz[0], xyz[1], xyz[2], qx, qy, qz, qw)
}

#: One drawn piece of a link: a scene node and its matrix in the link frame.
pub class LinkPart {
    pub let link: str
    pub let node: Node
    pub let local: list[float]

    #: `node` of `link` at `local`.
    pub fn init(self, link: str, node: Node, local: list[float]) {
        self.link = link
        self.node = node
        self.local = local
    }
}

#: RViz's RobotModel.
pub class RobotModelDisplay extends Display {
    pub var robot: Robot?
    pub var parts: list[LinkPart]
    pub var missing: list[str]
    var _pending: str?
    var _loaded_file: str

    #: A robot model display.
    pub fn init(self, name: str = "RobotModel", props: dict[str, any] = {}) {
        self.robot = null
        self.parts = []
        self.missing = []
        self._pending = null
        self._loaded_file = ""
        super.init("RobotModel", name, props)
    }

    #: RobotModel defaults.
    pub fn defaults(self) -> dict[str, any] {
        return {
            "description_source": "Topic",
            "description_topic": "/robot_description",
            "description_file": "",
            "description_node": "robot_state_publisher",
            "tf_prefix": "",
            "alpha": 1.0,
            "visual_enabled": true,
            "collision_enabled": false,
            "depth": 1,
            "reliability": "reliable",
            "durability": "transient_local",
        }
    }

    #: Subscribe to the description topic, or read the file or parameter.
    pub fn subscribe(self) -> void {
        let source = str(self.props["description_source"]).lower()
        if source == "file" {
            let path = str(self.props["description_file"])
            try {
                self._pending = read_file(path)
                self._loaded_file = path
            } catch e: Error {
                self.set_status("URDF", ERROR, f"cannot read {path}: {e.message}")
            }
            self.set_status("Topic", OK, "description from a file")
            return
        }
        if source == "parameter" {
            self.set_status("Topic", OK, "description from a parameter")
            try {
                let client = SyncParametersClient(
                    self.context().node,
                    str(self.props["description_node"]),
                    1.0
                )
                let v = client.get_parameter("robot_description", null)
                if v is not null { self._pending = str(v) }
            } catch e: Error {
                self.set_status("URDF", ERROR, f"parameter robot_description: {e.message}")
            }
            return
        }
        self.sub(String, str(self.props["description_topic"]), self.on_description)
    }

    #: A new robot description.
    pub fn on_description(self, msg: String) -> void {
        self.received()
        self._pending = msg.data
    }

    #: Load a URDF given as text now (what the topic callback does on the next frame).
    pub fn load_urdf(self, text: str) -> void { self._pending = text }

    fn _clear(self) -> void {
        for p in self.parts { p.node.remove() }
        self.parts = []
    }

    fn _material(self, robot: Robot, v: Visual) -> Material {
        var rgba = [0.8, 0.8, 0.8, 1.0]
        let m = v.material
        if m is not null {
            if m.has_color {
                rgba = m.rgba
            } else {
                let named = robot.materials.get(m.name)
                if named is not null and named.has_color { rgba = named.rgba }
            }
        }
        let a = rgba[3] * self.fprop("alpha")
        return Material(
            lit_color([rgba[0], rgba[1], rgba[2], a]),
            roughness: 0.6,
            cast_shadows: false
        )
    }

    fn _add_geometry(self, link: str, g: Geometry, origin: list[float], mat: Material) -> str {
        let c = self.context()
        let s = c.shapes
        if g.kind == "box" {
            self.parts.push(
                LinkPart(
                    link,
                    c.scene.add(s.box, mat),
                    mul(
                        origin,
                        pose_matrix(
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            1.0,
                            g.size[0],
                            g.size[1],
                            g.size[2]
                        )
                    )
                )
            )
        } elif g.kind == "cylinder" {
            let d = g.radius * 2.0
            self.parts.push(
                LinkPart(
                    link,
                    c.scene.add(s.cylinder, mat),
                    mul(origin, pose_matrix(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, d, d, g.length))
                )
            )
        } elif g.kind == "sphere" {
            let d = g.radius * 2.0
            self.parts.push(
                LinkPart(
                    link,
                    c.scene.add(s.sphere, mat),
                    mul(origin, pose_matrix(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, d, d, d))
                )
            )
        } elif g.kind == "mesh" {
            let base = if self._loaded_file.len() > 0 {
                Path(self._loaded_file).parent().text
            } else {
                ""
            }
            try {
                let model = model_for(g.filename, base)
                let scale = pose_matrix(
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                    g.scale[0],
                    g.scale[1],
                    g.scale[2]
                )
                for (k, mesh) in model.meshes.enumerate() {
                    let own = model.materials[k]
                    let use = if own.texture is not null or own.base_color != [0.8, 0.8, 0.8, 1.0] {
                        own
                    } else {
                        mat
                    }
                    self.parts.push(
                        LinkPart(
                            link,
                            c.scene.add(mesh, use),
                            mul(origin, mul(scale, model.matrices[k]))
                        )
                    )
                }
            } catch e: Error {
                return f"{link}: mesh {g.filename}: {e.message}"
            }
        }
        return ""
    }

    fn _build(self, text: str) -> void {
        self._clear()
        var robot: Robot? = null
        try {
            robot = parse(text)
        } catch e: UrdfError {
            self.set_status("URDF", ERROR, f"URDF failed to parse: {e.message}")
            self.robot = null
            return
        }
        let r = robot ?? (throw RuntimeError("no robot"))
        self.robot = r
        var errors: list[str] = []
        for link in r.links {
            if self.props["visual_enabled"] {
                for v in link.visuals {
                    let err = self._add_geometry(
                        link.name,
                        v.geometry,
                        _origin_matrix(v.origin.xyz, v.origin.rpy),
                        self._material(r, v)
                    )
                    if err.len() > 0 { errors.push(err) }
                }
            }
            if self.props["collision_enabled"] {
                let mat = Material(
                    lit_color([0.6, 0.3, 0.3, 0.6]),
                    roughness: 0.8,
                    cast_shadows: false
                )
                for col in link.collisions {
                    let err = self._add_geometry(
                        link.name,
                        col.geometry,
                        _origin_matrix(col.origin.xyz, col.origin.rpy),
                        mat
                    )
                    if err.len() > 0 { errors.push(err) }
                }
            }
        }
        if errors.len() > 0 {
            self.set_status("URDF", WARN, f"{errors.len()} problems: {errors[0]}")
        } else {
            self.set_status(
                "URDF",
                OK,
                f"{r.name}: {r.links.len()} links, {self.parts.len()} shapes"
            )
        }
    }

    #: Build a newly received model and place every link at its tf pose.
    pub fn update(self) -> void {
        let pending = self._pending
        if pending is not null {
            self._pending = null
            self._build(pending)
        }
        let r = self.robot
        if r is null {
            if not self.status.has("URDF") {
                self.set_status("URDF", WARN, "no robot description received")
            }
            return
        }
        let c = self.context()
        let prefix = str(self.props["tf_prefix"])
        var poses: dict[str, list[float]?] = {}
        var missing: list[str] = []
        for link in r.links {
            try {
                poses[link.name] = c.frame_matrix(prefix + link.name)
            } catch e: TransformException {
                poses[link.name] = null
                missing.push(link.name)
            }
        }
        for p in self.parts {
            let m = poses[p.link]
            if m is null {
                p.node.set_visible(false)
            } else {
                p.node.set_matrix(mul(m, p.local))
                p.node.set_visible(self.enabled)
            }
        }
        for link in r.links {
            let m = poses[link.name]
            if m is not null {
                let o = apply(m, 0.0, 0.0, 0.0)
                c.pickable(
                    Pickable(
                        self.name,
                        link.name,
                        o,
                        0.15,
                        {
                            "link": link.name,
                            "position": f"{o[0]:.3f}, {o[1]:.3f}, {o[2]:.3f}",
                            "visuals": str(link.visuals.len()),
                        }
                    )
                )
            }
        }
        self.missing = missing
        if missing.len() > 0 {
            self.set_status(
                "Transforms",
                WARN,
                f"no transform from [{missing[0]}] to [{c.fixed_frame}] ({missing.len()} links)"
            )
        } else {
            self.clear_status("Transforms")
        }
    }

    #: Reload with new properties.
    pub fn reconfigure(self) -> void { super.reconfigure() }

    #: Forget the model.
    pub fn reset(self) -> void {
        self._clear()
        self.robot = null
    }

    #: Show or hide.
    pub fn show(self, visible: bool) -> void {
        for p in self.parts { p.node.set_visible(visible) }
    }

    #: Remove every link node.
    pub fn free(self) -> void { self._clear() }
}
