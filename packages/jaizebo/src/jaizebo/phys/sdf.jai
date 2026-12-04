#: SDFormat loader: worlds and models read by `jairos.sdf` into a `Builder`, joints mapped to MuJoCo types, shapes to
#: geoms (visuals as non-colliding group 2 geoms), and sensors, lights and plugins recorded in `plugins`.
from std.io import Path
from std.os import home_dir
from std.xml import Element
from jairos.sdf import SdfLoader, World, Link, Joint, JointAxis, Pose, Geometry
from jairos.tf2 import Transform
from .multibody import Builder, GeomSpec, normalize
from .multibody import JNT_FREE, JNT_BALL, JNT_SLIDE, JNT_HINGE
from .multibody import GEOM_PLANE, GEOM_SPHERE, GEOM_CAPSULE, GEOM_ELLIPSOID, GEOM_CYLINDER, GEOM_BOX, GEOM_MESH
from .multibody import GEOM_TRIMESH
from .appearance import MaterialSpec
from .mjcf import load_mesh_file, pose_mul, pose_inv, rotate_vec, z_to_quat

fn _tf(t: Transform) -> (list[float], list[float]) {
    return (
        [t.origin.x, t.origin.y, t.origin.z],
        [t.rotation.w, t.rotation.x, t.rotation.y, t.rotation.z]
    )
}

fn _child_text(el: Element?, path: list[str]) -> str? {
    var cur = el
    for name in path {
        if cur is null { return null }
        cur = cur.find(name)
    }
    if cur is null { return null }
    return cur.text.strip()
}

fn _rgba4(c: list[float]) -> list[float] {
    if c.len() >= 4 { return c[:4] }
    if c.len() == 3 { return [c[0], c[1], c[2], 1.0] }
    return [1.0, 1.0, 1.0, 1.0]
}

let _SCRIPT_COLORS: dict[str, list[float]] = {
    "Gazebo/Black": [0.0, 0.0, 0.0, 1.0],
    "Gazebo/DarkGrey": [0.175, 0.175, 0.175, 1.0],
    "Gazebo/Grey": [0.7, 0.7, 0.7, 1.0],
    "Gazebo/Gray": [0.7, 0.7, 0.7, 1.0],
    "Gazebo/White": [1.0, 1.0, 1.0, 1.0],
    "Gazebo/Red": [1.0, 0.0, 0.0, 1.0],
    "Gazebo/Green": [0.0, 1.0, 0.0, 1.0],
    "Gazebo/Blue": [0.0, 0.0, 1.0, 1.0],
    "Gazebo/Yellow": [1.0, 1.0, 0.0, 1.0],
    "Gazebo/Orange": [1.0, 0.5088, 0.0468, 1.0],
    "Gazebo/Purple": [1.0, 0.0, 1.0, 1.0],
    "Gazebo/Turquoise": [0.0, 1.0, 1.0, 1.0],
    "Gazebo/Wood": [0.6, 0.4, 0.2, 1.0],
    "Gazebo/WoodFloor": [0.6, 0.45, 0.3, 1.0],
}

#: The diffuse color of a stock `gazebo.material` script such as `Gazebo/DarkGrey`, or null.
pub fn gazebo_script_color(name: str) -> list[float]? { return _SCRIPT_COLORS.get(name) }

class _LinkRec {
    pub var name: str
    pub var link: Link
    pub var pos: list[float]
    pub var quat: list[float]
    pub var dir: str

    pub fn init(self, name: str, link: Link, pos: list[float], quat: list[float], dir: str) {
        self.name = name
        self.link = link
        self.pos = pos
        self.quat = quat
        self.dir = dir
    }
}

class _JointRec {
    pub var name: str
    pub var joint: Joint
    pub var parent: str
    pub var child: str
    pub var pos: list[float]
    pub var quat: list[float]
    pub var axes: list[list[float]]

    pub fn init(self, name: str, joint: Joint, parent: str, child: str) {
        self.name = name
        self.joint = joint
        self.parent = parent
        self.child = child
        self.pos = [0.0, 0.0, 0.0]
        self.quat = [1.0, 0.0, 0.0, 0.0]
        self.axes = []
    }
}

#: The model directories searched for `model://` URIs: `extra`, the PX4 Gazebo models when that checkout exists,
#: and a `models` directory next to the file's own directory (PX4's worlds layout).
pub fn default_model_paths(path: str, extra: list[str] = []) -> list[str] {
    let out = extra[:]
    let px4 = home_dir() + "/Developer/forks/PX4-Autopilot/Tools/simulation/gz/models"
    let sibling = Path(path).parent().parent().join("models").to_str()
    for p in [px4, sibling] {
        if Path(p).is_dir() and not out.contains(p) { out.push(p) }
    }
    return out
}

#: Reads SDF worlds and models; `issues` lists what the physics does not model. `loader` replaces the default
#: `SdfLoader(model_paths)` (for example one with a Fuel `uri_resolver`).
pub class SdfImporter {
    #: Warnings for unsupported joints, shapes and settings.
    pub var issues: list[str]
    var b: Builder
    var loader: SdfLoader
    var top_dir: str
    var wpos: list[list[float]]
    var wquat: list[list[float]]
    var moving: list[bool]

    pub fn init(self, model_paths: list[str] = [], loader: SdfLoader? = null) {
        self.issues = []
        self.b = Builder()
        self.loader = loader ?? SdfLoader(model_paths)
        self.top_dir = "."
        self.wpos = [[0.0, 0.0, 0.0]]
        self.wquat = [[1.0, 0.0, 0.0, 0.0]]
        self.moving = [false]
    }

    #: Load an SDF file holding a world or models; with a world, model bodies are named `model::link`.
    pub fn load(self, path: str) -> Builder {
        self.issues = []
        self.b = Builder()
        self.wpos = [[0.0, 0.0, 0.0]]
        self.wquat = [[1.0, 0.0, 0.0, 0.0]]
        self.moving = [false]
        self.top_dir = Path(path).parent().to_str()
        self.b.mesh_materials = true
        let sdf = self.loader.load(path)
        let w = sdf.world()
        if w is not null {
            self._world(w)
        } else {
            let models: list[any] = sdf.models
            for m in models {
                self.b.name = m.name
                let (p, q) = _tf(m.pose.transform())
                self._model(m, p, q, "", m.is_static, self.top_dir)
            }
        }
        for msg in self.issues { self.b.plugins.push({"kind": "issue", "message": msg}) }
        return self.b
    }

    fn _issue(self, msg: str) -> void {
        if not self.issues.contains(msg) { self.issues.push(msg) }
    }

    fn _world(self, w: World) -> void {
        let b = self.b
        b.name = w.name
        b.gravity = w.gravity[:]
        if w.physics.len() > 0 { b.timestep = w.physics[0].max_step_size }
        b.plugins.push(
            {
                "kind": "world",
                "name": w.name,
                "magnetic_field": w.magnetic_field,
                "atmosphere": w.atmosphere,
                "spherical_coordinates": w.spherical_coordinates,
            }
        )
        for l in w.lights {
            let (p, q) = _tf(l.pose.transform())
            b.plugins.push(
                {
                    "kind": "light",
                    "name": l.name,
                    "type": l.kind,
                    "body": 0,
                    "pos": p,
                    "quat": q,
                    "direction": l.direction,
                    "diffuse": l.diffuse,
                    "specular": l.specular,
                    "element": l.element,
                }
            )
        }
        for pl in w.plugins {
            b.plugins.push(
                {
                    "kind": "plugin",
                    "name": pl.name,
                    "filename": pl.filename,
                    "model": "",
                    "element": pl.element,
                }
            )
        }
        let models: list[any] = w.models
        for m in models {
            let (p, q) = _tf(w.model_pose(m.name))
            self._model(m, p, q, m.name + "::", m.is_static, self._model_dir(m))
        }
    }

    fn _model_dir(self, m: any) -> str {
        if m.uri == "" { return self.top_dir }
        let file = self.loader.resolve_uri(m.uri, self.top_dir)
        if file is null { return self.top_dir }
        return Path(file).parent().to_str()
    }

    fn _collect(
        self,
        m: any,
        scope: str,
        mp: list[float],
        mq: list[float],
        dir: str,
        links: list[_LinkRec],
        joints: list[_JointRec]
    ) -> void {
        for l in m.links {
            let (p, q) = _tf(m.pose_in_model(l.name))
            let (wp, wq) = pose_mul(mp, mq, p, q)
            links.push(_LinkRec(scope + l.name, l, wp, wq, dir))
        }
        for n in m.models {
            let (p, q) = _tf(m.pose_in_model(n.name))
            let (wp, wq) = pose_mul(mp, mq, p, q)
            let sub = if n.uri != "" { self._model_dir(n) } else { dir }
            self._collect(n, scope + n.name + "::", wp, wq, sub, links, joints)
            for pl in n.plugins {
                self.b.plugins.push(
                    {
                        "kind": "plugin",
                        "name": pl.name,
                        "filename": pl.filename,
                        "model": scope + n.name,
                        "element": pl.element,
                    }
                )
            }
        }
        for j in m.joints {
            let parent = if j.parent == "world" { "world" } else { scope + j.parent }
            let rec = _JointRec(scope + j.name, j, parent, scope + j.child)
            var jp = [0.0, 0.0, 0.0]
            var jq = [1.0, 0.0, 0.0, 0.0]
            let (lp, lq) = _tf(j.pose.transform())
            if j.pose.relative_to == "" {
                let child = links.filter(|r| r.name == rec.child)
                if child.len() == 0 {
                    throw ValueError(f"SDF: joint {rec.name} has unknown child {rec.child}")
                }
                let (cp, cq) = pose_mul(child[0].pos, child[0].quat, lp, lq)
                jp = cp
                jq = cq
            } else {
                let (fp, fq) = _tf(m.pose_in_model(j.pose.relative_to))
                let (ap, aq) = pose_mul(mp, mq, fp, fq)
                let (cp, cq) = pose_mul(ap, aq, lp, lq)
                jp = cp
                jq = cq
            }
            rec.pos = jp
            rec.quat = jq
            for ax in [j.axis, j.axis2] {
                if ax is null { continue }
                let a = ax ?? (throw ValueError("unreachable"))
                var v = normalize(a.xyz)
                if a.expressed_in != "" and a.expressed_in != j.name {
                    let (fp, fq) = if a.expressed_in == "__model__" {
                        ([0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0])
                    } else {
                        _tf(m.pose_in_model(a.expressed_in))
                    }
                    let (_ap, aq) = pose_mul(mp, mq, fp, fq)
                    let (_ip, iq) = pose_inv(jp, jq)
                    v = rotate_vec(iq, rotate_vec(aq, v))
                }
                rec.axes.push(v)
            }
            joints.push(rec)
        }
    }

    fn _model(
        self,
        m: any,
        mp: list[float],
        mq: list[float],
        scope: str,
        is_static: bool,
        dir: str
    ) -> void {
        let links: list[_LinkRec] = []
        let joints: list[_JointRec] = []
        self._collect(m, scope, mp, mq, dir, links, joints)
        for pl in m.plugins {
            self.b.plugins.push(
                {
                    "kind": "plugin",
                    "name": pl.name,
                    "filename": pl.filename,
                    "model": m.name,
                    "element": pl.element,
                }
            )
        }
        let parent_of: dict[str, _JointRec] = {}
        for j in joints {
            if parent_of.has(j.child) {
                self._issue(
                    f"joint {j.name}: link {j.child} already has a parent joint (kinematic loop); ignored"
                )
                continue
            }
            parent_of[j.child] = j
        }
        let placed: dict[str, int] = {}
        var progress = true
        while progress {
            progress = false
            for l in links {
                if placed.has(l.name) { continue }
                let j = parent_of.get(l.name)
                var parent_body = 0
                if j is not null {
                    let jr = j
                    if jr.parent != "world" {
                        if not placed.has(jr.parent) { continue }
                        parent_body = placed[jr.parent]
                    }
                }
                placed[l.name] = self._link(l, parent_body, j, is_static)
                progress = true
            }
        }
        for l in links {
            if not placed.has(l.name) {
                self._issue(f"link {l.name} is not connected to the tree; skipped")
            }
        }
    }

    fn _link(self, l: _LinkRec, parent: int, j: _JointRec?, is_static: bool) -> int {
        let b = self.b
        let (ip, iq) = pose_inv(self.wpos[parent], self.wquat[parent])
        let (rp, rq) = pose_mul(ip, iq, l.pos, l.quat)
        let id = b.add_body(l.name, parent, rp, rq)
        self.wpos.push(l.pos)
        self.wquat.push(l.quat)
        var moving = self.moving[parent]
        if j is null {
            if not is_static {
                b.add_joint(l.name + "::free", id, JNT_FREE)
                moving = true
            }
        } else {
            let jr = j
            if self._joint(jr, id, l) { moving = true }
        }
        self.moving.push(moving)
        self._inertial(l, id)
        self._shapes(l, id, moving)
        for s in l.link.sensors {
            let (sp, sq) = _tf(s.pose.transform())
            b.plugins.push(
                {
                    "kind": "sensor",
                    "type": s.kind,
                    "name": s.name,
                    "body": id,
                    "body_name": l.name,
                    "pos": sp,
                    "quat": sq,
                    "update_rate": s.update_rate,
                    "topic": s.topic,
                    "element": s.element,
                }
            )
        }
        if not l.link.gravity { b.plugins.push({"kind": "no_gravity", "body": id}) }
        return id
    }

    fn _joint(self, j: _JointRec, body: int, l: _LinkRec) -> bool {
        let kind = j.joint.kind
        let (ip, iq) = pose_inv(l.pos, l.quat)
        let (pos, quat) = pose_mul(ip, iq, j.pos, j.quat)
        let axes = j.axes.map(|a| rotate_vec(quat, a))
        while axes.len() < 2 { axes.push([0.0, 0.0, 1.0]) }
        let parts: list[(int, list[float], JointAxis?)] = match kind {
            "fixed" => [],
            "revolute" => [(JNT_HINGE, axes[0], j.joint.axis)],
            "continuous" => [(JNT_HINGE, axes[0], null)],
            "prismatic" => [(JNT_SLIDE, axes[0], j.joint.axis)],
            "ball" => [(JNT_BALL, [0.0, 0.0, 1.0], null)],
            "universal" => [(JNT_HINGE, axes[0], j.joint.axis), (JNT_HINGE, axes[1], j.joint.axis2)],
            "revolute2" => [(JNT_HINGE, axes[0], j.joint.axis), (JNT_HINGE, axes[1], j.joint.axis2)],
            "screw" => [(JNT_HINGE, axes[0], j.joint.axis)],
            _ => [],
        }
        if kind == "screw" {
            self._issue(f"joint {j.name}: screw is loaded as a plain hinge (no thread coupling)")
        }
        if kind not in
            ["fixed", "revolute", "continuous", "prismatic", "ball", "universal", "revolute2", "screw"] {
            self._issue(f"joint {j.name}: type {kind} is not supported; welded")
        }
        for (k, (jt, axis, ax)) in parts.enumerate() {
            let name = if k == 0 { j.name } else { j.name + "::axis2" }
            let js = self.b.add_joint(name, body, jt)
            js.pos = pos
            js.axis = axis
            if ax is not null {
                let a = ax ?? (throw ValueError("unreachable"))
                js.damping = a.damping
                js.frictionloss = a.friction
                js.stiffness = (_child_text(a.element, ["dynamics", "spring_stiffness"]) ?? "0").to_float() ?? 0.0
                js.springref = (_child_text(a.element, ["dynamics", "spring_reference"]) ?? "0").to_float() ?? 0.0
                if kind != "continuous" and a.lower > -1e15 and a.upper < 1e15 and a.lower < a.upper {
                    js.limited = true
                    js.range = [a.lower, a.upper]
                }
                if a.effort >= 0.0 or a.velocity >= 0.0 {
                    self.b.plugins.push(
                        {
                            "kind": "joint_limits",
                            "joint": name,
                            "effort": a.effort,
                            "velocity": a.velocity,
                        }
                    )
                }
            }
        }
        return parts.len() > 0
    }

    fn _inertial(self, l: _LinkRec, body: int) -> void {
        let bs = self.b.bodies[body]
        let i = l.link.inertial
        if i is null {
            bs.set_inertial(1.0, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
            return
        }
        let ii = i
        let (p, q) = _tf(ii.pose.transform())
        bs.set_inertia_tensor(ii.mass, p, q, [ii.ixx, ii.iyy, ii.izz, ii.ixy, ii.ixz, ii.iyz])
    }

    fn _local(self, l: _LinkRec, pose: Pose) -> (list[float], list[float]) {
        if pose.relative_to != "" and pose.relative_to != l.link.name {
            self._issue(
                f"link {l.name}: shape pose relative_to {pose.relative_to} is read as link-relative"
            )
        }
        return _tf(pose.transform())
    }

    fn _shape(
        self,
        l: _LinkRec,
        body: int,
        name: str,
        geo: Geometry,
        pos: list[float],
        quat: list[float],
        moving: bool
    ) -> GeomSpec? {
        let k = geo.kind
        var size: list[float] = []
        var kind = GEOM_SPHERE
        var mesh = -1
        var q = quat
        if k == "box" {
            kind = GEOM_BOX
            size = geo.size.map(|x| x / 2.0)
        } elif k == "sphere" {
            size = [geo.radius]
        } elif k == "cylinder" or k == "capsule" {
            kind = if k == "cylinder" { GEOM_CYLINDER } else { GEOM_CAPSULE }
            size = [geo.radius, geo.length / 2.0]
        } elif k == "ellipsoid" {
            kind = GEOM_ELLIPSOID
            size = geo.size[:]
        } elif k == "plane" {
            kind = GEOM_PLANE
            size = [geo.size2[0] / 2.0, geo.size2[1] / 2.0, 0.0]
            let (_p, nq) = pose_mul(
                [0.0, 0.0, 0.0],
                quat,
                [0.0, 0.0, 0.0],
                z_to_quat(normalize(geo.normal))
            )
            q = nq
        } elif k == "mesh" {
            let file = self.loader.resolve_uri(geo.uri, l.dir)
            if file is null {
                self._issue(f"{name}: mesh {geo.uri} not found; skipped")
                return null
            }
            let path = file
            let (v, f) = load_mesh_file(path)
            let sc = geo.scale
            let vert: list[float] = [0.0] * v.len()
            for i in 0..v.len() { vert[i] = v[i] * sc[i % 3] }
            mesh = self.b.add_mesh(name, vert, f[:], path, sc[:])
            kind = if moving { GEOM_MESH } else { GEOM_TRIMESH }
        } else {
            self._issue(f"{name}: geometry {k} is not supported; skipped")
            return null
        }
        let g = self.b.add_geom(name, body, kind, size)
        g.pos = pos
        g.quat = q
        g.mesh = mesh
        return g
    }

    fn _shapes(self, l: _LinkRec, body: int, moving: bool) -> void {
        for c in l.link.collisions {
            if c.geometry is null { continue }
            let (p, q) = self._local(l, c.pose)
            let name = l.name + "::" + c.name
            let g = self._shape(
                l,
                body,
                name,
                c.geometry ?? (throw ValueError("unreachable")),
                p,
                q,
                moving
            )
            if g is null { continue }
            let gs = g
            let mu = _child_text(c.element, ["surface", "friction", "ode", "mu"])
            if mu is not null { gs.friction = [mu.to_float() ?? 1.0, 0.005, 0.0001] }
            let bits = _child_text(c.element, ["surface", "contact", "collide_bitmask"])
            if bits is not null {
                self.b.plugins.push(
                    {"kind": "collide_bitmask", "geom": self.b.geoms.len() - 1, "bitmask": bits}
                )
            }
        }
        for v in l.link.visuals {
            if v.geometry is null { continue }
            let (p, q) = self._local(l, v.pose)
            let name = l.name + "::" + v.name
            let g = self._shape(
                l,
                body,
                name,
                v.geometry ?? (throw ValueError("unreachable")),
                p,
                q,
                moving
            )
            if g is null { continue }
            let gs = g
            gs.contype = 0
            gs.conaffinity = 0
            gs.group = 2
            gs.density = 0.0
            gs.mass = 0.0
            if v.material is not null {
                let mat = v.material ?? (throw ValueError("unreachable"))
                let rgba = mat.diffuse ?? mat.ambient
                if rgba is not null { gs.rgba = rgba ?? [] }
                let spec = MaterialSpec(name, _rgba4(gs.rgba))
                let explicit = rgba is not null
                let el = mat.element
                let script = _child_text(el, ["script", "name"])
                if script is not null {
                    spec.script = script ?? ""
                    let named = gazebo_script_color(spec.script)
                    if named is not null and not explicit {
                        gs.rgba = named ?? []
                        spec.rgba = _rgba4(gs.rgba)
                    }
                }
                let albedo = _child_text(el, ["pbr", "metal", "albedo_map"])
                if albedo is not null {
                    let file = self.loader.resolve_uri(albedo ?? "", l.dir)
                    if file is not null { spec.texture_file = file ?? "" }
                }
                let rough = _child_text(el, ["pbr", "metal", "roughness"])
                if rough is not null { spec.roughness = (rough ?? "").to_float() ?? -1.0 }
                let metal = _child_text(el, ["pbr", "metal", "metalness"])
                if metal is not null { spec.metallic = (metal ?? "").to_float() ?? -1.0 }
                let em = mat.emissive
                if em is not null {
                    let e = em ?? []
                    spec.emission = max(e[0], max(e[1], e[2]))
                }
                spec.cast_shadows = v.cast_shadows
                gs.material = name
                self.b.materials[name] = spec
            } elif not v.cast_shadows {
                let spec = MaterialSpec(name, _rgba4(gs.rgba))
                spec.cast_shadows = false
                gs.material = name
                self.b.materials[name] = spec
            }
        }
    }
}

#: Load an SDF world or model file into a `Builder`; `model://` URIs resolve through `model_paths`, the PX4 Gazebo
#: models and the `GZ_SIM_RESOURCE_PATH`-style environment variables.
pub fn load_sdf(path: str, model_paths: list[str] = []) -> Builder {
    return SdfImporter(default_model_paths(path, model_paths)).load(path)
}
