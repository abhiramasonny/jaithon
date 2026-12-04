#: MJCF loader: includes, compiler and option settings, default classes, bodies, frames, joints, geoms, meshes,
#: actuators, contact excludes and keyframes into a `Builder`; sites, cameras, lights, sensors and the rest go to `plugins`.
import std.math as math
from std.io import Path, read_file, read_bytes
from std.xml import Element, parse as parse_xml
from std.render.load import load_model
from .multibody import Builder, JointSpec, GeomSpec, ActuatorSpec, KeySpec, normalize, quat_to_mat, mat_to_quat
from .multibody import EqSpec, EQ_CONNECT, EQ_WELD, EQ_JOINT, EQ_TENDON, WRAP_SITE, WRAP_PULLEY, WRAP_SPHERE, WRAP_CYLINDER
from .multibody import JNT_FREE, JNT_BALL, JNT_SLIDE, JNT_HINGE
from .multibody import GEOM_PLANE, GEOM_SPHERE, GEOM_CAPSULE, GEOM_ELLIPSOID, GEOM_CYLINDER, GEOM_BOX, GEOM_MESH
from .multibody import GEOM_HFIELD
from .multibody import CONE_PYRAMIDAL, CONE_ELLIPTIC
from .appearance import MaterialSpec, TextureSpec
from .png import png_grey

let _ORIENT = ["quat", "axisangle", "euler", "xyaxes", "zaxis"]
let _ACTUATORS = [
    "general",
    "motor",
    "position",
    "velocity",
    "intvelocity",
    "damper",
    "cylinder",
    "muscle",
    "adhesion",
    "dcmotor",
    "pid",
]
let _GEOM_TYPES: dict[str, int] = {
    "plane": GEOM_PLANE,
    "hfield": GEOM_HFIELD,
    "sphere": GEOM_SPHERE,
    "capsule": GEOM_CAPSULE,
    "ellipsoid": GEOM_ELLIPSOID,
    "cylinder": GEOM_CYLINDER,
    "box": GEOM_BOX,
    "mesh": GEOM_MESH,
}
let _INTEGRATORS: dict[str, int] = {"Euler": 0, "RK4": 1, "implicit": 2, "implicitfast": 3}
let _IGNORED_SECTIONS = ["visual", "statistic", "size", "custom", "extension", "deformable"]
let _MESH_CACHE: dict[str, (list[float], list[int])] = {}

fn _qmul(a: list[float], b: list[float]) -> list[float] {
    return [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

fn _rotate(q: list[float], v: list[float]) -> list[float] {
    let m = quat_to_mat(q)
    return [
        m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
        m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
        m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
    ]
}

fn _cross(a: list[float], b: list[float]) -> list[float] {
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn _z2quat(vec: list[float]) -> list[float] {
    var axis = _cross([0.0, 0.0, 1.0], vec)
    let s = math.sqrt(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2])
    if s < 1e-10 {
        axis = [1.0, 0.0, 0.0]
    } else {
        axis = [axis[0] / s, axis[1] / s, axis[2] / s]
    }
    let half = math.atan2(s, vec[2]) / 2.0
    let sh = math.sin(half)
    return [math.cos(half), axis[0] * sh, axis[1] * sh, axis[2] * sh]
}

#: Compose poses: `a * b` with positions as 3 floats and quaternions as (w, x, y, z).
pub fn pose_mul(
    pa: list[float],
    qa: list[float],
    pb: list[float],
    qb: list[float]
) -> (list[float], list[float]) {
    let r = _rotate(qa, pb)
    return ([pa[0] + r[0], pa[1] + r[1], pa[2] + r[2]], normalize(_qmul(qa, qb)))
}

#: The inverse of the pose (`p`, `q`).
pub fn pose_inv(p: list[float], q: list[float]) -> (list[float], list[float]) {
    let qi: list[float] = [q[0], -q[1], -q[2], -q[3]]
    let r = _rotate(qi, p)
    return ([-r[0], -r[1], -r[2]], qi)
}

#: `v` rotated by the unit quaternion `q` (w, x, y, z).
pub fn rotate_vec(q: list[float], v: list[float]) -> list[float] { return _rotate(q, v) }

#: The smallest rotation taking +z to the unit vector `v`, as MuJoCo's `zaxis` does.
pub fn z_to_quat(v: list[float]) -> list[float] { return _z2quat(v) }

fn _is_number(word: str) -> bool { return word.to_float() is not null }

fn _overlay(base: str, top: str) -> str {
    let bt = base.split()
    let tt = top.split()
    if tt.len() == 0 or tt.len() >= bt.len() { return top }
    for w in tt + bt {
        if not _is_number(w) { return top }
    }
    return " ".join(tt + bt[tt.len():])
}

fn _merge(base: dict[str, str], top: dict[str, str]) -> dict[str, str] {
    let out = base.copy()
    for k in _ORIENT {
        if top.has(k) {
            for o in _ORIENT {
                if out.has(o) { out.remove(o) }
            }
            break
        }
    }
    for (k, v) in top.items() {
        let b = out.get(k)
        out[k] = if b is null { v } else { _overlay(b ?? "", v) }
    }
    return out
}

fn _floats(text: str) -> list[float] {
    let out: list[float] = []
    for w in text.split() {
        let v = w.to_float()
        if v is null { throw ValueError(f"MJCF: '{text}' is not a list of numbers") }
        out.push(v ?? 0.0)
    }
    return out
}

fn _vec(a: dict[str, str], key: str, fallback: list[float]) -> list[float] {
    let text = a.get(key)
    if text is null { return fallback[:] }
    let vals = _floats(text ?? "")
    let out = fallback[:]
    for (i, v) in vals.enumerate() {
        if i < out.len() { out[i] = v } else { out.push(v) }
    }
    return out
}

fn _num(a: dict[str, str], key: str, fallback: float) -> float {
    let text = a.get(key)
    if text is null { return fallback }
    return _floats(text ?? "")[0]
}

fn _int(a: dict[str, str], key: str, fallback: int) -> int {
    return int(_num(a, key, float(fallback)))
}

fn _bool(a: dict[str, str], key: str, fallback: bool) -> bool {
    let text = a.get(key)
    if text is null { return fallback }
    return text == "true"
}

fn _limited(a: dict[str, str], key: str, range: list[float], autolimits: bool) -> bool {
    let text = a.get(key) ?? "auto"
    if text == "true" { return true }
    if text == "false" { return false }
    return autolimits and not (range[0] == 0.0 and range[1] == 0.0)
}

class _Act {
    pub var kind: str
    pub var attrs: dict[str, str]
    pub var gain: list[float]
    pub var bias: list[float]
    pub var gaintype: str
    pub var biastype: str
    pub var dyntype: str
    pub var inheritrange: float

    pub fn init(self) {
        self.kind = "general"
        self.attrs = {}
        self.gain = [1.0] + [0.0] * 9
        self.bias = [0.0] * 10
        self.gaintype = "fixed"
        self.biastype = "none"
        self.dyntype = "none"
        self.inheritrange = 0.0
    }

    pub fn copy(self) -> _Act {
        let out = _Act()
        out.kind = self.kind
        out.attrs = self.attrs.copy()
        out.take_params(self)
        return out
    }

    pub fn take_params(self, other: _Act) -> void {
        self.gain = other.gain[:]
        self.bias = other.bias[:]
        self.gaintype = other.gaintype
        self.biastype = other.biastype
        self.dyntype = other.dyntype
        self.inheritrange = other.inheritrange
    }
}

class _Class {
    pub var name: str
    pub var parent: _Class?
    pub var tags: dict[str, dict[str, str]]
    pub var act: _Act

    pub fn init(self, name: str, parent: _Class?) {
        self.name = name
        self.parent = parent
        self.tags = {}
        self.act = _Act()
        if parent is not null {
            let p = parent ?? self
            for (k, v) in p.tags.items() { self.tags[k] = v.copy() }
            self.act = p.act.copy()
        }
    }

    pub fn attrs(self, tag: str) -> dict[str, str] { return self.tags.get(tag) ?? {} }
}

fn _apply_actuator(act: _Act, tag: str, a: dict[str, str]) -> void {
    for (k, v) in a.items() {
        if k in
            ["name", "class", "joint", "jointinparent", "tendon", "site", "body", "refsite", "slidersite", "cranksite"] {
            continue
        }
        if k in
            ["kp", "kv", "dampratio", "gainprm", "biasprm", "gaintype", "biastype", "dyntype", "dynprm", "inheritrange", "timeconst"] {
            continue
        }
        let b = act.attrs.get(k)
        act.attrs[k] = if b is null { v } else { _overlay(b ?? "", v) }
    }
    if tag == "general" {
        act.gain = _vec(a, "gainprm", act.gain)
        act.bias = _vec(a, "biasprm", act.bias)
        act.gaintype = a.get("gaintype") ?? act.gaintype
        act.biastype = a.get("biastype") ?? act.biastype
        act.dyntype = a.get("dyntype") ?? act.dyntype
    } elif tag == "motor" {
        act.gain = [1.0] + [0.0] * 9
        act.bias = [0.0] * 10
        act.gaintype = "fixed"
        act.biastype = "none"
        act.dyntype = "none"
    } elif tag == "position" {
        let kp = _num(a, "kp", act.gain[0])
        var b2 = act.bias[2]
        if a.has("kv") {
            b2 = -_num(a, "kv", 0.0)
        } elif a.has("dampratio") {
            b2 = _num(a, "dampratio", 0.0)
        }
        act.gain = [kp] + [0.0] * 9
        act.bias = [0.0, -kp, b2] + [0.0] * 7
        act.gaintype = "fixed"
        act.biastype = "affine"
        act.dyntype = if a.has("timeconst") and _num(a, "timeconst", 0.0) > 0.0 {
            "filterexact"
        } else {
            "none"
        }
        act.inheritrange = _num(a, "inheritrange", act.inheritrange)
    } elif tag == "velocity" {
        let kv = _num(a, "kv", act.gain[0])
        act.gain = [kv] + [0.0] * 9
        act.bias = [0.0, 0.0, -kv] + [0.0] * 7
        act.gaintype = "fixed"
        act.biastype = "affine"
        act.dyntype = "none"
    }
    act.kind = tag
}

#: Reads MJCF files; `issues` lists every element or attribute the physics does not model.
pub class MjcfLoader {
    #: Warnings for unsupported elements, in document order.
    pub var issues: list[str]
    var b: Builder
    var dir: str
    var degree: bool
    var autolimits: bool
    var eulerseq: str
    var meshdir: str
    var texturedir: str
    var inertiafromgeom: str
    var classes: dict[str, _Class]
    var materials: dict[str, list[float]]
    var mesh_ids: dict[str, int]
    var hfield_ids: dict[str, int]
    var nact: int
    var kept: list[int]

    pub fn init(self) {
        self.issues = []
        self.b = Builder()
        self.dir = "."
        self.degree = true
        self.autolimits = true
        self.eulerseq = "xyz"
        self.meshdir = ""
        self.texturedir = ""
        self.inertiafromgeom = "auto"
        self.classes = {}
        self.materials = {}
        self.mesh_ids = {}
        self.hfield_ids = {}
        self.nact = 0
        self.kept = []
    }

    #: Load the MJCF file at `path`.
    pub fn load(self, path: str) -> Builder {
        let p = Path(path)
        return self.load_string(read_file(path), p.parent().to_str())
    }

    #: Load MJCF text; relative includes and assets resolve against `dir`.
    pub fn load_string(self, text: str, dir: str = ".") -> Builder {
        self.issues = []
        self.b = Builder()
        self.dir = if dir == "" { "." } else { dir }
        self.classes = {"main": _Class("main", null)}
        self.materials = {}
        self.mesh_ids = {}
        self.hfield_ids = {}
        self.nact = 0
        self.kept = []
        let root = parse_xml(text)
        if root.name != "mujoco" {
            throw ValueError(f"MJCF: root element is <{root.name}>, not <mujoco>")
        }
        self._expand(root, self.dir, [])
        self.b.name = root.get("model") ?? "world"
        let sections = root.children
        for s in sections {
            if s.name == "compiler" { self._compiler(s) }
        }
        for s in sections {
            if s.name == "option" {
                self._option(s)
            } elif s.name == "default" {
                self._default(s, null)
            }
        }
        for s in sections {
            if s.name == "asset" { self._assets(s) }
        }
        let world: list[Element] = []
        for s in sections {
            if s.name == "worldbody" { world.extend(s.children) }
        }
        self._own_items(world, 0, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], "main")
        self._child_bodies(world, 0, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], "main")
        for s in sections {
            if s.name == "tendon" { self._tendons(s) }
        }
        for s in sections {
            if s.name == "contact" {
                self._contact(s)
            } elif s.name == "actuator" {
                self._actuators(s)
            } elif s.name == "equality" {
                self._equalities(s)
            } elif s.name == "sensor" {
                self._record_section(s)
            }
        }
        for s in sections {
            if s.name == "keyframe" { self._keyframes(s) }
        }
        for s in sections {
            let known = [
                "compiler",
                "option",
                "default",
                "asset",
                "worldbody",
                "contact",
                "actuator",
                "sensor",
                "tendon",
                "equality",
                "keyframe",
            ]
            if s.name not in known and s.name not in _IGNORED_SECTIONS {
                self._issue(f"<{s.name}> is not supported")
            }
        }
        for msg in self.issues { self.b.plugins.push({"kind": "issue", "message": msg}) }
        return self.b
    }

    fn _issue(self, msg: str) -> void {
        if not self.issues.contains(msg) { self.issues.push(msg) }
    }

    fn _expand(self, el: Element, dir: str, stack: list[str]) -> void {
        let out: list[Element] = []
        for c in el.children {
            if c.name == "include" {
                let file = c.get("file") ?? ""
                let path = if Path(file).is_absolute() {
                    file
                } else {
                    Path(dir).join(file).to_str()
                }
                if stack.contains(path) { throw ValueError(f"MJCF: include cycle through {path}") }
                let sub = parse_xml(read_file(path))
                self._expand(sub, Path(path).parent().to_str(), stack + [path])
                for g in sub.children { out.push(g) }
            } else {
                self._expand(c, dir, stack)
                out.push(c)
            }
        }
        el.children = out
    }

    fn _compiler(self, el: Element) -> void {
        let a = el.attrs
        if a.has("angle") { self.degree = (a.get("angle") ?? "degree") == "degree" }
        if a.has("autolimits") { self.autolimits = _bool(a, "autolimits", true) }
        if a.has("eulerseq") { self.eulerseq = a.get("eulerseq") ?? "xyz" }
        if a.has("assetdir") and self.meshdir == "" { self.meshdir = a.get("assetdir") ?? "" }
        if a.has("meshdir") { self.meshdir = a.get("meshdir") ?? "" }
        if a.has("assetdir") and self.texturedir == "" { self.texturedir = a.get("assetdir") ?? "" }
        if a.has("texturedir") { self.texturedir = a.get("texturedir") ?? "" }
        if a.has("inertiafromgeom") { self.inertiafromgeom = a.get("inertiafromgeom") ?? "auto" }
        for k in ["boundmass", "boundinertia", "balanceinertia", "fusestatic", "discardvisual", "alignfree"] {
            if a.has(k) { self._issue(f"compiler {k} is ignored") }
        }
    }

    fn _option(self, el: Element) -> void {
        let a = el.attrs
        let b = self.b
        b.timestep = _num(a, "timestep", b.timestep)
        b.gravity = _vec(a, "gravity", b.gravity)
        b.impratio = _num(a, "impratio", b.impratio)
        b.iterations = _int(a, "iterations", b.iterations)
        b.tolerance = _num(a, "tolerance", b.tolerance)
        if a.has("cone") {
            b.cone = if a.get("cone") == "elliptic" { CONE_ELLIPTIC } else { CONE_PYRAMIDAL }
        }
        if a.has("integrator") {
            let name = a.get("integrator") ?? "Euler"
            b.integrator = _INTEGRATORS.get(name) ?? 0
            if name not in ["Euler", "RK4", "implicitfast"] {
                self._issue(f"integrator {name} is recorded but not implemented")
            }
        }
        for flag in el.find_all("flag") {
            for (k, v) in flag.attrs.items() {
                if k == "eulerdamp" {
                    b.eulerdamp = v == "enable"
                } elif k == "filterparent" {
                    b.filterparent = v == "enable"
                } else {
                    self._issue(f"option flag {k}={v} is ignored")
                }
            }
        }
    }

    fn _default(self, el: Element, parent: _Class?) -> void {
        let name = el.get("class") ?? "main"
        var cls = self.classes.get(name)
        if cls is null or parent is not null {
            if self.classes.has(name) and name != "main" {
                throw ValueError(f"MJCF: default class {name} defined twice")
            }
            cls = _Class(name, parent)
            self.classes[name] = cls ?? _Class(name, null)
        }
        let c = cls ?? _Class(name, null)
        for child in el.children {
            if child.name == "default" { continue }
            if child.name in _ACTUATORS {
                _apply_actuator(c.act, child.name, child.attrs)
            } else {
                c.tags[child.name] = _merge(c.attrs(child.name), child.attrs)
            }
        }
        for child in el.children {
            if child.name == "default" { self._default(child, c) }
        }
    }

    fn _class(self, name: str) -> _Class {
        let c = self.classes.get(name)
        if c is null { throw ValueError(f"MJCF: unknown default class {name}") }
        return c ?? _Class(name, null)
    }

    fn _attrs(self, el: Element, cls: str) -> dict[str, str] {
        return _merge(self._class(el.get("class") ?? cls).attrs(el.name), el.attrs)
    }

    fn _angle(self, x: float) -> float { return if self.degree { x * math.PI / 180.0 } else { x } }

    fn _orient(self, a: dict[str, str]) -> list[float] {
        if a.has("quat") { return normalize(_vec(a, "quat", [1.0, 0.0, 0.0, 0.0])) }
        if a.has("axisangle") {
            let v = _vec(a, "axisangle", [0.0, 0.0, 1.0, 0.0])
            let ax = normalize([v[0], v[1], v[2]])
            let half = self._angle(v[3]) / 2.0
            let s = math.sin(half)
            return [math.cos(half), ax[0] * s, ax[1] * s, ax[2] * s]
        }
        if a.has("euler") {
            let e = _vec(a, "euler", [0.0, 0.0, 0.0])
            var q: list[float] = [1.0, 0.0, 0.0, 0.0]
            for i in 0..3 {
                let ch = self.eulerseq[i]
                let half = self._angle(e[i]) / 2.0
                let s = math.sin(half)
                let low = ch.lower()
                let r: list[float] = [math.cos(half), 0.0, 0.0, 0.0]
                r[["x", "y", "z"].index(low) + 1] = s
                q = if ch == low { _qmul(q, r) } else { _qmul(r, q) }
            }
            return normalize(q)
        }
        if a.has("xyaxes") {
            let v = _vec(a, "xyaxes", [1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
            let x = normalize([v[0], v[1], v[2]])
            let d = x[0] * v[3] + x[1] * v[4] + x[2] * v[5]
            let y = normalize([v[3] - d * x[0], v[4] - d * x[1], v[5] - d * x[2]])
            let z = normalize(_cross(x, y))
            return mat_to_quat([x[0], y[0], z[0], x[1], y[1], z[1], x[2], y[2], z[2]])
        }
        if a.has("zaxis") { return _z2quat(normalize(_vec(a, "zaxis", [0.0, 0.0, 1.0]))) }
        return [1.0, 0.0, 0.0, 0.0]
    }

    fn _pose(
        self,
        a: dict[str, str],
        fpos: list[float],
        fquat: list[float]
    ) -> (list[float], list[float]) {
        let pos = _vec(a, "pos", [0.0, 0.0, 0.0])
        let quat = self._orient(a)
        let rp = _rotate(fquat, pos)
        return ([fpos[0] + rp[0], fpos[1] + rp[1], fpos[2] + rp[2]], normalize(_qmul(fquat, quat)))
    }

    fn _assets(self, el: Element) -> void {
        for c in el.children {
            if c.name == "material" {
                let a = self._attrs(c, "main")
                self.materials[a.get("name") ?? ""] = _vec(a, "rgba", [1.0, 1.0, 1.0, 1.0])
                self._material(a)
            } elif c.name == "mesh" {
                self._mesh(self._attrs(c, "main"))
            } elif c.name == "hfield" {
                self._hfield(c.attrs)
            } elif c.name == "texture" {
                self._texture(self._attrs(c, "main"))
            } else {
                self._issue(f"asset <{c.name}> is not supported")
            }
        }
    }

    fn _material(self, a: dict[str, str]) -> void {
        let name = a.get("name") ?? ""
        let m = MaterialSpec(name, _vec(a, "rgba", [1.0, 1.0, 1.0, 1.0]))
        m.texture = a.get("texture") ?? ""
        m.texrepeat = _vec(a, "texrepeat", [1.0, 1.0])
        m.texuniform = _bool(a, "texuniform", false)
        m.specular = _num(a, "specular", 0.5)
        m.shininess = _num(a, "shininess", 0.5)
        m.reflectance = _num(a, "reflectance", 0.0)
        m.emission = _num(a, "emission", 0.0)
        m.metallic = _num(a, "metallic", -1.0)
        m.roughness = _num(a, "roughness", -1.0)
        self.b.materials[name] = m
    }

    fn _texture(self, a: dict[str, str]) -> void {
        let kind = a.get("type") ?? "cube"
        let file = a.get("file") ?? ""
        let name = a.get("name") ?? (if kind == "skybox" { "skybox" } else { Path(file).stem() })
        let t = TextureSpec(name, kind)
        t.builtin = a.get("builtin") ?? "none"
        if file != "" { t.file = self._asset_path(file, self.texturedir) }
        t.rgb1 = _vec(a, "rgb1", [0.8, 0.8, 0.8])
        t.rgb2 = _vec(a, "rgb2", [0.5, 0.5, 0.5])
        t.mark = a.get("mark") ?? "none"
        t.markrgb = _vec(a, "markrgb", [0.0, 0.0, 0.0])
        t.width = _int(a, "width", 0)
        t.height = _int(a, "height", 0)
        self.b.textures[name] = t
    }

    fn _asset_path(self, file: str, dir: str) -> str {
        if Path(file).is_absolute() { return file }
        var base = Path(self.dir)
        if dir != "" { base = if Path(dir).is_absolute() { Path(dir) } else { base.join(dir) } }
        return base.join(file).to_str()
    }

    fn _mesh_path(self, file: str) -> str {
        if Path(file).is_absolute() { return file }
        var base = Path(self.dir)
        if self.meshdir != "" {
            base = if Path(self.meshdir).is_absolute() {
                Path(self.meshdir)
            } else {
                base.join(self.meshdir)
            }
        }
        return base.join(file).to_str()
    }

    fn _mesh(self, a: dict[str, str]) -> void {
        let file = a.get("file") ?? ""
        let name = a.get("name") ?? Path(file).stem()
        var vert: list[float] = []
        var face: list[int] = []
        var path = ""
        if file != "" {
            path = self._mesh_path(file)
            let (v, f) = load_mesh_file(path)
            vert = v[:]
            face = f[:]
        } else {
            vert = _floats(a.get("vertex") ?? "")
            face = _floats(a.get("face") ?? "").map(|x| int(x))
        }
        let scale = _vec(a, "scale", [1.0, 1.0, 1.0])
        if scale != [1.0, 1.0, 1.0] {
            let out: list[float] = [0.0] * vert.len()
            for i in 0..vert.len() { out[i] = vert[i] * scale[i % 3] }
            vert = out
        }
        if a.has("refpos") or a.has("refquat") {
            self._issue(f"mesh {name}: refpos/refquat are ignored")
        }
        self.mesh_ids[name] = self.b.add_mesh(name, vert, face, path, scale)
    }

    fn _hfield(self, a: dict[str, str]) -> void {
        let name = a.get("name") ?? ""
        if a.has("file") {
            let file = a.get("file") ?? ""
            if not file.lower().ends_with(".png") {
                self._issue(f"hfield {name}: only PNG files are supported; hfield skipped")
                self.hfield_ids[name] = -1
                return
            }
            let (w, h, grey) = png_grey(read_bytes(self._mesh_path(file)))
            let flipped: list[float] = [0.0] * (w * h)
            for r in 0..h {
                for c in 0..w { flipped[(h - 1 - r) * w + c] = float(grey[r * w + c]) }
            }
            self.hfield_ids[name] = self.b.add_hfield(
                name,
                h,
                w,
                _vec(a, "size", [0.0] * 4),
                flipped
            )
            return
        }
        let nrow = _int(a, "nrow", 0)
        let ncol = _int(a, "ncol", 0)
        let given = _floats(a.get("elevation") ?? "")
        var elevation: list[float] = [0.0] * (nrow * ncol)
        if given.len() > 0 {
            if given.len() != nrow * ncol {
                throw ValueError(f"MJCF: hfield {name}: elevation data length must match nrow*ncol")
            }
            for r in 0..nrow {
                for c in 0..ncol { elevation[(nrow - 1 - r) * ncol + c] = given[r * ncol + c] }
            }
        }
        self.hfield_ids[name] = self.b.add_hfield(
            name,
            nrow,
            ncol,
            _vec(a, "size", [0.0] * 4),
            elevation
        )
    }

    fn _own_items(
        self,
        items: list[Element],
        body: int,
        fpos: list[float],
        fquat: list[float],
        cls: str
    ) -> void {
        for el in items {
            if el.name == "frame" {
                let a = el.attrs
                let (p, q) = self._pose(a, fpos, fquat)
                self._own_items(el.children, body, p, q, el.get("childclass") ?? cls)
            } elif el.name == "inertial" {
                self._inertial(el, body)
            } elif el.name == "joint" {
                self._joint(self._attrs(el, cls), body, fpos, fquat)
            } elif el.name == "freejoint" {
                self.b.add_joint(el.get("name") ?? "", body, JNT_FREE)
            } elif el.name == "geom" {
                self._geom(self._attrs(el, cls), body, fpos, fquat)
            } elif el.name in ["site", "camera", "light"] {
                self._record_item(el.name, self._attrs(el, cls), body, fpos, fquat)
            } elif el.name == "plugin" {
                self.b.plugins.push({"kind": "plugin", "body": body, "attrs": el.attrs})
                self._issue(f"body plugin {el.get("plugin") ?? ""} is recorded but not simulated")
            } elif el.name != "body" {
                self._issue(f"<{el.name}> in a body is not supported")
            }
        }
    }

    fn _child_bodies(
        self,
        items: list[Element],
        parent: int,
        fpos: list[float],
        fquat: list[float],
        cls: str
    ) -> void {
        for el in items {
            if el.name == "frame" {
                let (p, q) = self._pose(el.attrs, fpos, fquat)
                self._child_bodies(el.children, parent, p, q, el.get("childclass") ?? cls)
            } elif el.name == "body" {
                let (p, q) = self._pose(el.attrs, fpos, fquat)
                let id = self.b.add_body(el.get("name") ?? "", parent, p, q)
                let ccls = el.get("childclass") ?? cls
                if _bool(el.attrs, "mocap", false) {
                    self._issue(f"body {el.get("name") ?? ""}: mocap is not supported")
                }
                if el.has("gravcomp") {
                    self.b.plugins.push(
                        {
                            "kind": "gravcomp",
                            "body": id,
                            "gravcomp": _num(el.attrs, "gravcomp", 0.0),
                        }
                    )
                }
                self._own_items(el.children, id, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], ccls)
                if self.inertiafromgeom == "false" and not self.b.bodies[id].inertial {
                    self.b.bodies[id].set_inertial(
                        0.0,
                        [0.0, 0.0, 0.0],
                        [1.0, 0.0, 0.0, 0.0],
                        [0.0, 0.0, 0.0]
                    )
                }
                self._child_bodies(el.children, id, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], ccls)
            }
        }
    }

    fn _inertial(self, el: Element, body: int) -> void {
        if body == 0 or self.inertiafromgeom == "true" { return }
        let a = el.attrs
        let pos = _vec(a, "pos", [0.0, 0.0, 0.0])
        let mass = _num(a, "mass", 0.0)
        let bs = self.b.bodies[body]
        if a.has("fullinertia") {
            bs.set_inertia_tensor(
                mass,
                pos,
                [1.0, 0.0, 0.0, 0.0],
                _vec(a, "fullinertia", [0.0] * 6)
            )
        } else {
            bs.set_inertial(mass, pos, self._orient(a), _vec(a, "diaginertia", [0.0, 0.0, 0.0]))
        }
    }

    fn _joint(self, a: dict[str, str], body: int, fpos: list[float], fquat: list[float]) -> void {
        let tname = a.get("type") ?? "hinge"
        let kind = match tname {
            "free" => JNT_FREE,
            "ball" => JNT_BALL,
            "slide" => JNT_SLIDE,
            "hinge" => JNT_HINGE,
            _ => throw ValueError(f"MJCF: unknown joint type {tname}"),
        }
        let j = self.b.add_joint(a.get("name") ?? "", body, kind)
        let p = _vec(a, "pos", [0.0, 0.0, 0.0])
        let rp = _rotate(fquat, p)
        j.pos = [fpos[0] + rp[0], fpos[1] + rp[1], fpos[2] + rp[2]]
        j.axis = normalize(_rotate(fquat, _vec(a, "axis", [0.0, 0.0, 1.0])))
        if kind == JNT_FREE or kind == JNT_BALL { j.axis = [0.0, 0.0, 1.0] }
        let range = _vec(a, "range", [0.0, 0.0])
        j.limited = _limited(a, "limited", range, self.autolimits)
        let angular = kind == JNT_HINGE or kind == JNT_BALL
        j.range = if j.limited and angular {
            [self._angle(range[0]), self._angle(range[1])]
        } else {
            range
        }
        j.ref = _num(a, "ref", 0.0)
        j.springref = _num(a, "springref", 0.0)
        if kind == JNT_HINGE {
            j.ref = self._angle(j.ref)
            j.springref = self._angle(j.springref)
        }
        j.damping = _num(a, "damping", 0.0)
        j.stiffness = _num(a, "stiffness", 0.0)
        j.armature = _num(a, "armature", 0.0)
        j.frictionloss = _num(a, "frictionloss", 0.0)
        j.margin = _num(a, "margin", 0.0)
        j.solref_limit = _vec(a, "solreflimit", j.solref_limit)
        j.solimp_limit = _vec(a, "solimplimit", j.solimp_limit)
        j.solref_friction = _vec(a, "solreffriction", j.solref_friction)
        j.solimp_friction = _vec(a, "solimpfriction", j.solimp_friction)
        if a.has("actuatorfrcrange") {
            self.b.plugins.push(
                {
                    "kind": "actuatorfrcrange",
                    "joint": self.b.joints.len() - 1,
                    "range": _vec(a, "actuatorfrcrange", [0.0, 0.0]),
                }
            )
        }
    }

    fn _geom(self, a: dict[str, str], body: int, fpos: list[float], fquat: list[float]) -> void {
        let tname = a.get("type") ?? "sphere"
        let kind = _GEOM_TYPES.get(tname)
        if kind is null {
            self._issue(f"geom type {tname} is not supported; geom {a.get("name") ?? ""} skipped")
            return
        }
        let k = kind ?? GEOM_SPHERE
        var size = _vec(a, "size", [0.0, 0.0, 0.0])
        var pos: list[float] = [0.0, 0.0, 0.0]
        var quat: list[float] = [1.0, 0.0, 0.0, 0.0]
        if a.has("fromto") and k in [GEOM_CAPSULE, GEOM_CYLINDER, GEOM_BOX, GEOM_ELLIPSOID] {
            let ft = _vec(a, "fromto", [0.0] * 6)
            let d: list[float] = [ft[0] - ft[3], ft[1] - ft[4], ft[2] - ft[5]]
            let half = math.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) / 2.0
            let local = _z2quat(normalize(d))
            let mid: list[float] = [
                (ft[0] + ft[3]) / 2.0,
                (ft[1] + ft[4]) / 2.0,
                (ft[2] + ft[5]) / 2.0,
            ]
            let rp = _rotate(fquat, mid)
            pos = [fpos[0] + rp[0], fpos[1] + rp[1], fpos[2] + rp[2]]
            quat = normalize(_qmul(fquat, local))
            size = if k in [GEOM_CAPSULE, GEOM_CYLINDER] {
                [size[0], half, size[2]]
            } else {
                [size[0], size[0], half]
            }
        } else {
            let (p, q) = self._pose(a, fpos, fquat)
            pos = p
            quat = q
        }
        var hid = -1
        if k == GEOM_HFIELD {
            let hname = a.get("hfield") ?? ""
            hid = self.hfield_ids.get(hname) ?? -2
            if hid == -2 {
                throw ValueError(f"MJCF: geom {a.get("name") ?? ""} uses unknown hfield {hname}")
            }
            if hid < 0 {
                self._issue(f"geom {a.get("name") ?? ""} uses skipped hfield {hname}; geom skipped")
                return
            }
        }
        let g = self.b.add_geom(a.get("name") ?? "", body, k, size)
        if k == GEOM_HFIELD { g.mesh = hid }
        g.pos = pos
        g.quat = quat
        if k == GEOM_MESH {
            let mname = a.get("mesh") ?? ""
            let mid = self.mesh_ids.get(mname)
            if mid is null { throw ValueError(f"MJCF: geom {g.name} uses unknown mesh {mname}") }
            g.mesh = mid ?? -1
        }
        g.contype = _int(a, "contype", 1)
        g.conaffinity = _int(a, "conaffinity", 1)
        g.condim = _int(a, "condim", 3)
        g.priority = _int(a, "priority", 0)
        g.friction = _vec(a, "friction", [1.0, 0.005, 0.0001])
        g.margin = _num(a, "margin", 0.0)
        g.gap = _num(a, "gap", 0.0)
        g.solmix = _num(a, "solmix", 1.0)
        g.solref = _vec(a, "solref", [0.02, 1.0])
        g.solimp = _vec(a, "solimp", [0.9, 0.95, 0.001, 0.5, 2.0])
        g.mass = _num(a, "mass", -1.0)
        g.density = _num(a, "density", 1000.0)
        g.group = _int(a, "group", 0)
        g.material = a.get("material") ?? ""
        let mat = self.materials.get(g.material)
        g.rgba = if a.has("rgba") or mat is null {
            _vec(a, "rgba", [0.5, 0.5, 0.5, 1.0])
        } else {
            mat ?? []
        }
        if _bool(a, "shellinertia", false) {
            self._issue(f"geom {g.name}: shellinertia is ignored")
        }
    }

    fn _record_item(
        self,
        tag: str,
        a: dict[str, str],
        body: int,
        fpos: list[float],
        fquat: list[float]
    ) -> void {
        let (pos, quat) = self._pose(a, fpos, fquat)
        let out: dict[str, any] = {
            "kind": tag,
            "name": a.get("name") ?? "",
            "body": body,
            "body_name": self.b.bodies[body].name,
            "pos": pos,
            "quat": quat,
            "attrs": a,
        }
        if tag == "light" and a.has("dir") {
            out["dir"] = normalize(_rotate(fquat, _vec(a, "dir", [0.0, 0.0, -1.0])))
        }
        self.b.plugins.push(out)
    }

    fn _record_section(self, el: Element) -> void {
        for c in el.children {
            let a = self._attrs(c, "main")
            self.b.plugins.push(
                {
                    "kind": el.name,
                    "type": c.name,
                    "name": a.get("name") ?? "",
                    "attrs": a,
                    "children": c.children.map(|x| (x.name, x.attrs)),
                }
            )
            if el.name != "sensor" {
                self._issue(
                    f"{el.name} <{c.name}> {a.get("name") ?? ""} is recorded but not simulated"
                )
            }
        }
    }

    fn _site_index(self, name: str) -> int {
        var k = 0
        for p in self.b.plugins {
            if p.get("kind") != "site" { continue }
            if p.get("name") == name { return k }
            k += 1
        }
        return -1
    }

    fn _tendons(self, el: Element) -> void {
        for c in el.children {
            if c.name != "fixed" and c.name != "spatial" { continue }
            let base = self._class(c.get("class") ?? "main").attrs("tendon")
            let a = _merge(
                _merge(base, self._class(c.get("class") ?? "main").attrs(c.name)),
                c.attrs
            )
            let name = a.get("name") ?? ""
            let t = self.b.add_tendon(name)
            t.spatial = c.name == "spatial"
            for w in c.children {
                if not t.spatial {
                    if w.name != "joint" { continue }
                    let j = self.b.joint_id(w.get("joint") ?? "")
                    if j < 0 { throw ValueError(f"MJCF: tendon {name} names an unknown joint") }
                    t.joints.push(j)
                    t.coefs.push(_num(w.attrs, "coef", 1.0))
                } elif w.name == "site" {
                    let sid = self._site_index(w.get("site") ?? "")
                    if sid < 0 { throw ValueError(f"MJCF: tendon {name} names an unknown site") }
                    t.wraps.push((WRAP_SITE, sid, 0.0))
                } elif w.name == "pulley" {
                    t.wraps.push((WRAP_PULLEY, -1, _num(w.attrs, "divisor", 1.0)))
                } elif w.name == "geom" {
                    t.wraps.push((if true { WRAP_SPHERE } else { WRAP_CYLINDER }, -1, -1.0))
                    self._issue(
                        f"tendon {name}: wrapping around geoms is treated as a straight segment"
                    )
                }
            }
            t.range = _vec(a, "range", [0.0, 0.0])
            t.limited = _limited(a, "limited", t.range, self.autolimits)
            t.margin = _num(a, "margin", 0.0)
            t.stiffness = _num(a, "stiffness", 0.0)
            t.damping = _num(a, "damping", 0.0)
            t.frictionloss = _num(a, "frictionloss", 0.0)
            let sl = _vec(a, "springlength", [-1.0, -1.0])
            t.springlength = if sl.len() == 1 { [sl[0], sl[0]] } else { sl }
            t.solref_limit = _vec(a, "solreflimit", t.solref_limit)
            let sil = _vec(a, "solimplimit", t.solimp_limit)
            for k in 0..sil.len() { t.solimp_limit[k] = sil[k] }
            t.solref_friction = _vec(a, "solreffriction", t.solref_friction)
            let sif = _vec(a, "solimpfriction", t.solimp_friction)
            for k in 0..sif.len() { t.solimp_friction[k] = sif[k] }
        }
    }

    fn _equalities(self, el: Element) -> void {
        for c in el.children {
            let base = self._class(c.get("class") ?? "main").attrs("equality")
            let a = _merge(
                _merge(base, self._class(c.get("class") ?? "main").attrs(c.name)),
                c.attrs
            )
            let name = a.get("name") ?? ""
            if (c.name == "connect" or c.name == "weld") and a.has("site1") {
                let s1 = self._site_index(a.get("site1") ?? "")
                let s2 = self._site_index(a.get("site2") ?? "")
                if s1 < 0 or s2 < 0 {
                    throw ValueError(f"MJCF: equality {name} names an unknown site")
                }
                let spec = self.b.add_equality(name, if c.name == "connect" {
                    EQ_CONNECT
                } else {
                    EQ_WELD
                }, s1, s2)
                spec.sites = true
                spec.relpose_auto = false
                if c.name == "weld" { spec.data[10] = _num(a, "torquescale", 1.0) }
                spec.solref = _vec(a, "solref", spec.solref)
                let si = _vec(a, "solimp", spec.solimp)
                for k in 0..si.len() { spec.solimp[k] = si[k] }
                spec.active = _bool(a, "active", true)
                continue
            }
            var e: EqSpec? = null
            if c.name == "connect" or c.name == "weld" {
                let b1 = self.b.body_id(a.get("body1") ?? "")
                let b2 = if a.has("body2") { self.b.body_id(a.get("body2") ?? "") } else { 0 }
                if b1 < 0 or b2 < 0 {
                    throw ValueError(f"MJCF: equality {name} names an unknown body")
                }
                let spec = self.b.add_equality(name, if c.name == "connect" {
                    EQ_CONNECT
                } else {
                    EQ_WELD
                }, b1, b2)
                let anchor = _vec(a, "anchor", [0.0, 0.0, 0.0])
                for k in 0..3 { spec.data[k] = anchor[k] }
                if c.name == "weld" {
                    let rp = _vec(a, "relpose", [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
                    spec.relpose_auto = rp[3] == 0.0 and
                        rp[4] == 0.0 and
                        rp[5] == 0.0 and
                        rp[6] == 0.0
                    if not spec.relpose_auto {
                        let qn = math.sqrt(
                            rp[3] * rp[3] + rp[4] * rp[4] + rp[5] * rp[5] + rp[6] * rp[6]
                        )
                        for k in 0..3 { spec.data[3 + k] = rp[k] }
                        for k in 0..4 { spec.data[6 + k] = rp[3 + k] / qn }
                    }
                    spec.data[10] = _num(a, "torquescale", 1.0)
                }
                e = spec
            } elif c.name == "joint" or c.name == "tendon" {
                let joint = c.name == "joint"
                let n1 = a.get(if joint { "joint1" } else { "tendon1" }) ?? ""
                let n2 = a.get(if joint { "joint2" } else { "tendon2" })
                let o1 = if joint { self.b.joint_id(n1) } else { self.b.tendon_id(n1) }
                var o2 = -1
                if n2 is not null {
                    o2 = if joint { self.b.joint_id(n2 ?? "") } else { self.b.tendon_id(n2 ?? "") }
                    if o2 < 0 {
                        throw ValueError(f"MJCF: equality {name} names an unknown {c.name}")
                    }
                }
                if o1 < 0 { throw ValueError(f"MJCF: equality {name} names an unknown {c.name}") }
                let spec = self.b.add_equality(name, if joint {
                    EQ_JOINT
                } else {
                    EQ_TENDON
                }, o1, o2)
                let poly = _vec(a, "polycoef", [0.0, 1.0, 0.0, 0.0, 0.0])
                for k in 0..5 { spec.data[k] = if k < poly.len() { poly[k] } else { 0.0 } }
                e = spec
            } else {
                self.b.plugins.push({"kind": "equality", "type": c.name, "name": name, "attrs": a})
                self._issue(f"equality <{c.name}> {name} is recorded but not simulated")
                continue
            }
            let spec = e ?? (throw ValueError("unreachable"))
            spec.solref = _vec(a, "solref", spec.solref)
            let si = _vec(a, "solimp", spec.solimp)
            for k in 0..si.len() { spec.solimp[k] = si[k] }
            spec.active = _bool(a, "active", true)
        }
    }

    fn _contact(self, el: Element) -> void {
        for c in el.children {
            if c.name == "exclude" {
                let b1 = self.b.body_id(c.get("body1") ?? "")
                let b2 = self.b.body_id(c.get("body2") ?? "")
                if b1 < 0 or b2 < 0 {
                    throw ValueError("MJCF: contact exclude names an unknown body")
                }
                self.b.exclude(b1, b2)
            } else {
                self.b.plugins.push({"kind": "contact", "type": c.name, "attrs": c.attrs})
                self._issue(f"contact <{c.name}> is recorded but not simulated")
            }
        }
    }

    fn _actuators(self, el: Element) -> void {
        for c in el.children {
            let tag = c.name
            let label = c.get("name") ?? ""
            self.nact += 1
            if tag not in ["general", "motor", "position", "velocity"] {
                self._issue(f"actuator <{tag}> {label} is not supported; skipped")
                continue
            }
            let cls = self._class(c.get("class") ?? "main")
            let act = cls.act.copy()
            if tag != "general" and act.kind != tag and act.kind != "general" {
                var p = cls.parent
                var found = false
                while p is not null {
                    let pc = p ?? cls
                    if pc.act.kind == tag or pc.act.kind == "general" {
                        act.take_params(pc.act)
                        found = true
                        break
                    }
                    p = pc.parent
                }
                if not found { act.take_params(_Act()) }
            }
            _apply_actuator(act, tag, c.attrs)
            let jname = c.get("joint")
            let tname = c.get("tendon")
            if jname is null and tname is not null {
                let tid = self.b.tendon_id(tname ?? "")
                if tid < 0 {
                    throw ValueError(f"MJCF: actuator {label} names unknown tendon {tname ?? ""}")
                }
                let a = act.attrs
                let s = self.b.add_actuator(label, -1 - tid)
                self.kept.push(self.nact - 1)
                s.gear = _vec(a, "gear", [1.0])[0]
                s.ctrlrange = _vec(a, "ctrlrange", [0.0, 0.0])
                s.forcerange = _vec(a, "forcerange", [0.0, 0.0])
                s.ctrllimited = _limited(a, "ctrllimited", s.ctrlrange, self.autolimits)
                s.forcelimited = _limited(a, "forcelimited", s.forcerange, self.autolimits)
                s.gain = act.gain[0]
                s.bias = if act.biastype == "affine" { act.bias[:3] } else { [0.0, 0.0, 0.0] }
                continue
            }
            if jname is null {
                self.b.plugins.push(
                    {"kind": "actuator", "type": tag, "name": label, "attrs": c.attrs}
                )
                self._issue(f"actuator {label}: only joint transmission is supported; skipped")
                continue
            }
            let jid = self.b.joint_id(jname ?? "")
            if jid < 0 {
                throw ValueError(f"MJCF: actuator {label} names unknown joint {jname ?? ""}")
            }
            if act.gaintype != "fixed" or
                act.dyntype != "none" or
                act.biastype not in ["none", "affine"] {
                self._issue(
                    f"actuator {label}: gaintype {act.gaintype} dyntype {act.dyntype} biastype {act.biastype} are approximated as fixed/none/affine"
                )
            }
            let a = act.attrs
            let s = self.b.add_actuator(label, jid)
            self.kept.push(self.nact - 1)
            s.gear = _vec(a, "gear", [1.0])[0]
            s.ctrlrange = _vec(a, "ctrlrange", [0.0, 0.0])
            s.forcerange = _vec(a, "forcerange", [0.0, 0.0])
            if tag == "position" and act.inheritrange > 0.0 {
                let j = self.b.joints[jid]
                let mid = (j.range[0] + j.range[1]) / 2.0
                let half = (j.range[1] - j.range[0]) / 2.0 * act.inheritrange
                s.ctrlrange = [mid - half, mid + half]
            }
            s.ctrllimited = _limited(a, "ctrllimited", s.ctrlrange, self.autolimits)
            s.forcelimited = _limited(a, "forcelimited", s.forcerange, self.autolimits)
            s.gain = act.gain[0]
            s.bias = if act.biastype == "affine" { act.bias[:3] } else { [0.0, 0.0, 0.0] }
            if act.kind == "position" and s.bias[2] > 0.0 {
                self.b.plugins.push(
                    {
                        "kind": "dampratio",
                        "actuator": self.b.actuators.len() - 1,
                        "dampratio": s.bias[2],
                    }
                )
                s.bias = [s.bias[0], s.bias[1], 0.0]
            }
        }
    }

    fn _keyframes(self, el: Element) -> void {
        for c in el.find_all("key") {
            let a = c.attrs
            let qpos = if a.has("qpos") { _floats(a.get("qpos") ?? "") } else { [] }
            let qvel = if a.has("qvel") { _floats(a.get("qvel") ?? "") } else { [] }
            var ctrl = if a.has("ctrl") { _floats(a.get("ctrl") ?? "") } else { [] }
            if ctrl.len() == self.nact and self.kept.len() < self.nact {
                let all = ctrl
                ctrl = self.kept.map(|i| all[i])
            }
            self.b.keys.push(KeySpec(a.get("name") ?? "", qpos, qvel, ctrl))
        }
    }
}

#: Vertices and triangle indices of a mesh file (`.obj`, `.stl`, `.dae`, `.gltf`, `.glb`), parts merged and
#: Y-up files turned Z-up; cached by path, so callers must copy before changing the lists.
pub fn load_mesh_file(path: str) -> (list[float], list[int]) {
    let hit = _MESH_CACHE.get(path)
    if hit is not null { return hit ?? ([], []) }
    let data = load_model(path)
    let vert: list[float] = []
    let face: list[int] = []
    for part in data.parts {
        let base = vert.len() // 3
        let m = part.matrix
        let p = part.mesh.positions
        let ident = m ==
            [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        if ident {
            vert.extend(p)
        } else {
            for i in 0..p.len() // 3 {
                let (x, y, z) = (p[3 * i], p[3 * i + 1], p[3 * i + 2])
                vert.extend(
                    [
                        m[0] * x + m[1] * y + m[2] * z + m[3],
                        m[4] * x + m[5] * y + m[6] * z + m[7],
                        m[8] * x + m[9] * y + m[10] * z + m[11],
                    ]
                )
            }
        }
        for ix in part.mesh.indices { face.push(ix + base) }
    }
    if data.y_up {
        for i in 0..vert.len() // 3 {
            let y = vert[3 * i + 1]
            vert[3 * i + 1] = -vert[3 * i + 2]
            vert[3 * i + 2] = y
        }
    }
    let shared = _dedup(vert, face)
    _MESH_CACHE[path] = shared
    return shared
}

#: Merge exactly equal vertices (STL stores three per face) and renumber the faces, as MuJoCo's mesh compiler does;
#: convex collision scans every vertex, so this is what keeps a mesh's support cheap.
fn _dedup(vert: list[float], face: list[int]) -> (list[float], list[int]) {
    let index: dict[str, int] = {}
    let remap: list[int] = [0] * (vert.len() // 3)
    let out: list[float] = []
    for i in 0..vert.len() // 3 {
        let key = f"{vert[3 * i]},{vert[3 * i + 1]},{vert[3 * i + 2]}"
        let hit = index.get(key)
        if hit is not null {
            remap[i] = hit ?? 0
            continue
        }
        let id = out.len() // 3
        index[key] = id
        remap[i] = id
        out.extend([vert[3 * i], vert[3 * i + 1], vert[3 * i + 2]])
    }
    return (out, face.map(|f| remap[f]))
}

#: Load the MJCF file at `path` (MuJoCo XML) into a `Builder`.
pub fn load_mjcf(path: str) -> Builder { return MjcfLoader().load(path) }

#: Load MJCF text; relative includes and mesh files resolve against `dir`.
pub fn load_mjcf_string(text: str, dir: str = ".") -> Builder {
    return MjcfLoader().load_string(text, dir)
}
