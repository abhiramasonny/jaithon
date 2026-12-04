#: URDF loader: a robot read by `jairos.urdf` into a `Builder` with the root link fixed to the world, joints mapped to
#: MuJoCo types, shapes to geoms (visuals as non-colliding group 2 geoms), and transmissions and mimics in `plugins`.
import std.math as math
from std.io import Path
from jairos.urdf import parse_file, Robot, Link, Joint, Geometry, Origin
from .multibody import Builder, GeomSpec, normalize
from .multibody import JNT_FREE, JNT_SLIDE, JNT_HINGE
from .multibody import GEOM_SPHERE, GEOM_CYLINDER, GEOM_BOX, GEOM_MESH, GEOM_TRIMESH
from .appearance import MaterialSpec
from .mjcf import load_mesh_file

fn _rpy_quat(rpy: list[float]) -> list[float] {
    let (cr, sr) = (math.cos(rpy[0] / 2.0), math.sin(rpy[0] / 2.0))
    let (cp, sp) = (math.cos(rpy[1] / 2.0), math.sin(rpy[1] / 2.0))
    let (cy, sy) = (math.cos(rpy[2] / 2.0), math.sin(rpy[2] / 2.0))
    return [
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ]
}

fn _cross(a: list[float], b: list[float]) -> list[float] {
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

#: Reads URDF files; `issues` holds urdfdom's tolerated faults and what the physics does not model.
pub class UrdfImporter {
    #: Warnings, in the order found.
    pub var issues: list[str]
    var b: Builder
    var robot: Robot
    var dir: str
    var moving: list[bool]

    pub fn init(self) {
        self.issues = []
        self.b = Builder()
        self.robot = Robot("")
        self.dir = "."
        self.moving = [false]
    }

    #: Load the URDF at `path`.
    pub fn load(self, path: str) -> Builder {
        self.issues = []
        self.b = Builder()
        self.moving = [false]
        self.dir = Path(path).parent().to_str()
        self.b.mesh_materials = true
        self.robot = parse_file(path)
        let r = self.robot
        self.b.name = r.name
        for i in r.issues { self.issues.push(f"line {i.line}: {i.message}") }
        let root = r.link(r.root)
        if root is null { throw ValueError(f"URDF: no root link in {path}") }
        self._link(root, 0, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], null)
        for t in r.transmissions {
            self.b.plugins.push(
                {
                    "kind": "transmission",
                    "name": t.name,
                    "type": t.kind,
                    "joints": t.joints.map(|j| j.name),
                    "actuators": t.actuators.map(|a| a.name),
                    "reduction": t.actuators.map(|a| a.mechanical_reduction),
                }
            )
        }
        for g in r.gazebo {
            self.b.plugins.push({"kind": "gazebo", "reference": g.reference, "element": g.element})
        }
        for msg in self.issues { self.b.plugins.push({"kind": "issue", "message": msg}) }
        return self.b
    }

    fn _issue(self, msg: str) -> void {
        if not self.issues.contains(msg) { self.issues.push(msg) }
    }

    fn _link(self, l: Link, parent: int, pos: list[float], quat: list[float], j: Joint?) -> void {
        let b = self.b
        let id = b.add_body(l.name, parent, pos, quat)
        var moving = self.moving[parent]
        if j is not null {
            if self._joint(j, id, parent) { moving = true }
        }
        self.moving.push(moving)
        let bs = b.bodies[id]
        let inertial = l.inertial
        if inertial is null {
            bs.set_inertial(0.0, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
            if bs.joints.len() > 0 {
                self._issue(f"link {l.name} moves but has no inertial (zero mass)")
            }
        } else {
            bs.set_inertia_tensor(
                inertial.mass,
                inertial.origin.xyz,
                _rpy_quat(inertial.origin.rpy),
                [inertial.ixx, inertial.iyy, inertial.izz, inertial.ixy, inertial.ixz, inertial.iyz]
            )
        }
        for c in l.collisions {
            let g = self._shape(id, c.name, c.geometry, c.origin, moving)
            if g is null { continue }
        }
        for v in l.visuals {
            let g = self._shape(id, v.name, v.geometry, v.origin, moving)
            if g is null { continue }
            g.contype = 0
            g.conaffinity = 0
            g.group = 2
            g.density = 0.0
            g.mass = 0.0
            let mat = v.material
            if mat is not null {
                if mat.has_color {
                    g.rgba = mat.rgba[:]
                } else {
                    let named = self.robot.materials.get(mat.name)
                    if named is not null and named.has_color { g.rgba = named.rgba[:] }
                }
                if g.rgba != [0.5, 0.5, 0.5, 1.0] {
                    g.material = g.name
                    self.b.materials[g.name] = MaterialSpec(g.name, g.rgba[:])
                }
            }
        }
        for cj in self.robot.child_joints(l.name) {
            let child = self.robot.link(cj.child)
            if child is null { continue }
            self._link(child, id, cj.origin.xyz, _rpy_quat(cj.origin.rpy), cj)
        }
    }

    fn _joint(self, j: Joint, body: int, parent: int) -> bool {
        let b = self.b
        let axis = normalize(j.axis)
        let lim = j.limit
        let kinds: list[(int, list[float], str)] = []
        if j.kind == "revolute" or j.kind == "continuous" {
            kinds.push((JNT_HINGE, axis, j.name))
        } elif j.kind == "prismatic" {
            kinds.push((JNT_SLIDE, axis, j.name))
        } elif j.kind == "floating" {
            kinds.push((JNT_FREE, [0.0, 0.0, 1.0], j.name))
            if parent != 0 {
                self._issue(
                    f"joint {j.name}: a floating joint below another link is outside MuJoCo's model"
                )
            }
        } elif j.kind == "planar" {
            let e: list[float] = if math.fabs(axis[0]) < 0.9 {
                [1.0, 0.0, 0.0]
            } else {
                [0.0, 1.0, 0.0]
            }
            let u = normalize(_cross(axis, e))
            let v = _cross(axis, u)
            kinds.extend(
                [
                    (JNT_SLIDE, u, j.name + "::x"),
                    (JNT_SLIDE, v, j.name + "::y"),
                    (JNT_HINGE, axis, j.name),
                ]
            )
        } elif j.kind != "fixed" {
            self._issue(f"joint {j.name}: type {j.kind} is not supported; welded")
        }
        for (kind, ax, name) in kinds {
            let js = b.add_joint(name, body, kind)
            js.axis = ax
            if j.dynamics is not null {
                let d = j.dynamics ?? (throw ValueError("unreachable"))
                js.damping = d.damping
                js.frictionloss = d.friction
            }
            if lim is not null and j.kind in ["revolute", "prismatic"] and lim.lower < lim.upper {
                js.limited = true
                js.range = [lim.lower, lim.upper]
            }
        }
        if lim is not null and kinds.len() > 0 {
            b.plugins.push(
                {
                    "kind": "joint_limits",
                    "joint": j.name,
                    "effort": lim.effort,
                    "velocity": lim.velocity,
                }
            )
        }
        let mimic = j.mimic
        if mimic is not null {
            b.plugins.push(
                {
                    "kind": "mimic",
                    "joint": j.name,
                    "leader": mimic.joint,
                    "multiplier": mimic.multiplier,
                    "offset": mimic.offset,
                }
            )
            self._issue(f"joint {j.name}: mimic of {mimic.joint} is recorded but not enforced")
        }
        return kinds.len() > 0
    }

    fn _mesh_path(self, name: str) -> str? {
        var rel = name
        if name.starts_with("file://") { rel = name.slice(7, name.len()) }
        if name.starts_with("package://") {
            let rest = name.slice(10, name.len())
            let at = rest.find("/")
            let pkg = if at < 0 { rest } else { rest.slice(0, at) }
            let inner = if at < 0 { "" } else { rest.slice(at + 1, rest.len()) }
            var dir = Path(self.dir)
            for _i in 0..8 {
                if dir.name() == pkg and dir.join(inner).exists() {
                    return dir.join(inner).to_str()
                }
                let sub = dir.join(pkg).join(inner)
                if sub.exists() { return sub.to_str() }
                dir = dir.parent()
            }
            rel = inner
        }
        let p = if Path(rel).is_absolute() { Path(rel) } else { Path(self.dir).join(rel) }
        return if p.exists() { p.to_str() } else { null }
    }

    fn _shape(
        self,
        body: int,
        name: str,
        geo: Geometry,
        origin: Origin,
        moving: bool
    ) -> GeomSpec? {
        var kind = GEOM_SPHERE
        var size: list[float] = []
        var mesh = -1
        if geo.kind == "box" {
            kind = GEOM_BOX
            size = geo.size.map(|x| x / 2.0)
        } elif geo.kind == "sphere" {
            size = [geo.radius]
        } elif geo.kind == "cylinder" {
            kind = GEOM_CYLINDER
            size = [geo.radius, geo.length / 2.0]
        } elif geo.kind == "mesh" {
            let path = self._mesh_path(geo.filename)
            if path is null {
                self._issue(f"mesh {geo.filename} not found; geom skipped")
                return null
            }
            let (v, f) = load_mesh_file(path)
            let vert: list[float] = [0.0] * v.len()
            for i in 0..v.len() { vert[i] = v[i] * geo.scale[i % 3] }
            mesh = self.b.add_mesh(Path(path).stem(), vert, f[:], path, geo.scale[:])
            kind = if moving { GEOM_MESH } else { GEOM_TRIMESH }
        } else {
            self._issue(f"geometry {geo.kind} is not supported; geom skipped")
            return null
        }
        let g = self.b.add_geom(name, body, kind, size)
        g.pos = origin.xyz[:]
        g.quat = _rpy_quat(origin.rpy)
        g.mesh = mesh
        return g
    }
}

#: Load a URDF file into a `Builder`; the root link is fixed to the world and `package://` meshes are looked up
#: in the directories above the file.
pub fn load_urdf(path: str) -> Builder { return UrdfImporter().load(path) }
