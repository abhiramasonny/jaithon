#: The compiled robot model: bodies, joints, geoms, meshes and actuators in flat arrays the typed tier reads,
#: and `Builder`, which loaders fill in body order and which derives dof tables, inertia from geoms and defaults.
import std.math as math
from std.linalg import round32
from .appearance import MaterialSpec, TextureSpec

pub const JNT_FREE: int = 0
pub const JNT_BALL: int = 1
pub const JNT_SLIDE: int = 2
pub const JNT_HINGE: int = 3

pub const GEOM_PLANE: int = 0
pub const GEOM_HFIELD: int = 1
pub const GEOM_SPHERE: int = 2
pub const GEOM_CAPSULE: int = 3
pub const GEOM_ELLIPSOID: int = 4
pub const GEOM_CYLINDER: int = 5
pub const GEOM_BOX: int = 6
pub const GEOM_MESH: int = 7
pub const GEOM_TRIMESH: int = 8

pub const CONE_PYRAMIDAL: int = 0
pub const CONE_ELLIPTIC: int = 1

pub const INT_EULER: int = 0
pub const INT_RK4: int = 1
pub const INT_IMPLICITFAST: int = 3

pub const EQ_CONNECT: int = 0
pub const EQ_WELD: int = 1
pub const EQ_JOINT: int = 2
pub const EQ_TENDON: int = 3
#: Floats per equality in `Model.eq_float`: MuJoCo's 11 `eq_data` values, then solref (2) and solimp (5).
pub const EQ_FLOATS: int = 18

pub const BIAS_NONE: int = 0
pub const BIAS_AFFINE: int = 1

#: Joint type names as SDFormat, URDF and MJCF spell them, mapped to `JNT_*`.
pub fn joint_type(name: str) -> int {
    if name in ["free", "floating"] { return JNT_FREE }
    if name == "ball" { return JNT_BALL }
    if name in ["slide", "prismatic"] { return JNT_SLIDE }
    if name in ["hinge", "revolute", "continuous"] { return JNT_HINGE }
    throw ValueError(f"unknown joint type {name}")
}

#: The dof count of a joint type.
pub fn joint_dofs(kind: int) -> int {
    if kind == JNT_FREE { return 6 }
    if kind == JNT_BALL { return 3 }
    return 1
}

#: The qpos count of a joint type.
pub fn joint_nq(kind: int) -> int {
    if kind == JNT_FREE { return 7 }
    if kind == JNT_BALL { return 4 }
    return 1
}

fn _quat_mul(a: list[float], b: list[float]) -> list[float] {
    return [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

#: Rotation matrix (row-major, 9 floats) of a unit quaternion (w, x, y, z).
pub fn quat_to_mat(q: list[float]) -> list[float] {
    let (w, x, y, z) = (q[0], q[1], q[2], q[3])
    return [
        w * w + x * x - y * y - z * z,
        2.0 * (x * y - w * z),
        2.0 * (x * z + w * y),
        2.0 * (x * y + w * z),
        w * w - x * x + y * y - z * z,
        2.0 * (y * z - w * x),
        2.0 * (x * z - w * y),
        2.0 * (y * z + w * x),
        w * w - x * x - y * y + z * z,
    ]
}

#: Unit quaternion of a row-major rotation matrix.
pub fn mat_to_quat(m: list[float]) -> list[float] {
    let tr = m[0] + m[4] + m[8]
    var q: list[float] = [1.0, 0.0, 0.0, 0.0]
    if tr > 0.0 {
        let s = math.sqrt(tr + 1.0) * 2.0
        q = [0.25 * s, (m[7] - m[5]) / s, (m[2] - m[6]) / s, (m[3] - m[1]) / s]
    } elif m[0] > m[4] and m[0] > m[8] {
        let s = math.sqrt(1.0 + m[0] - m[4] - m[8]) * 2.0
        q = [(m[7] - m[5]) / s, 0.25 * s, (m[1] + m[3]) / s, (m[2] + m[6]) / s]
    } elif m[4] > m[8] {
        let s = math.sqrt(1.0 + m[4] - m[0] - m[8]) * 2.0
        q = [(m[2] - m[6]) / s, (m[1] + m[3]) / s, 0.25 * s, (m[5] + m[7]) / s]
    } else {
        let s = math.sqrt(1.0 + m[8] - m[0] - m[4]) * 2.0
        q = [(m[3] - m[1]) / s, (m[2] + m[6]) / s, (m[5] + m[7]) / s, 0.25 * s]
    }
    if q[0] < 0.0 { q = [-q[0], -q[1], -q[2], -q[3]] }
    return normalize(q)
}

#: `v` scaled to unit length (unchanged when zero).
pub fn normalize(v: list[float]) -> list[float] {
    var n = 0.0
    for x in v { n += x * x }
    if n <= 0.0 { return v }
    let s = 1.0 / math.sqrt(n)
    return v.map(|x| x * s)
}

fn _rot(q: list[float], v: list[float]) -> list[float] {
    let m = quat_to_mat(q)
    return [
        m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
        m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
        m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
    ]
}

#: Eigen decomposition of a symmetric 3x3 (row-major) by Jacobi rotations: (values, row-major vectors as columns).
pub fn eig3(a_in: list[float]) -> (list[float], list[float]) {
    var a = a_in[:]
    var v: list[float] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    for _sweep in 0..50 {
        let off = math.fabs(a[1]) + math.fabs(a[2]) + math.fabs(a[5])
        if off < 1e-15 * (math.fabs(a[0]) + math.fabs(a[4]) + math.fabs(a[8]) + 1e-300) { break }
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            let apq = a[3 * p + q]
            if math.fabs(apq) < 1e-300 { continue }
            let theta = (a[3 * q + q] - a[3 * p + p]) / (2.0 * apq)
            let t = (if theta >= 0.0 {
                1.0
            } else {
                -1.0
            }) / (math.fabs(theta) + math.sqrt(theta * theta + 1.0))
            let c = 1.0 / math.sqrt(t * t + 1.0)
            let s = t * c
            for k in 0..3 {
                let akp = a[3 * k + p]
                let akq = a[3 * k + q]
                a[3 * k + p] = c * akp - s * akq
                a[3 * k + q] = s * akp + c * akq
            }
            for k in 0..3 {
                let apk = a[3 * p + k]
                let aqk = a[3 * q + k]
                a[3 * p + k] = c * apk - s * aqk
                a[3 * q + k] = s * apk + c * aqk
            }
            for k in 0..3 {
                let vkp = v[3 * k + p]
                let vkq = v[3 * k + q]
                v[3 * k + p] = c * vkp - s * vkq
                v[3 * k + q] = s * vkp + c * vkq
            }
        }
    }
    var vals: list[float] = [a[0], a[4], a[8]]
    var order: list[int] = [0, 1, 2]
    order.sort(key: |i| -vals[i])
    let out: list[float] = [0.0] * 9
    for c in 0..3 {
        for r in 0..3 { out[3 * r + c] = v[3 * r + order[c]] }
    }
    let det = out[0] * (out[4] * out[8] - out[5] * out[7]) - out[1] * (out[3] * out[8] - out[5] * out[6]) +
        out[2] * (out[3] * out[7] - out[4] * out[6])
    if det < 0.0 {
        for r in 0..3 { out[3 * r + 2] = -out[3 * r + 2] }
    }
    return ([vals[order[0]], vals[order[1]], vals[order[2]]], out)
}

#: Volume, centroid and inertia about the centroid (row-major, unit density) of a closed triangle mesh.
pub fn mesh_mass_props(vert: list[float], face: list[int]) -> (float, list[float], list[float]) {
    var vol = 0.0
    var c: list[float] = [0.0, 0.0, 0.0]
    var p: list[float] = [0.0] * 6
    for f in 0..face.len() // 3 {
        let ia = 3 * face[3 * f]
        let ib = 3 * face[3 * f + 1]
        let ic = 3 * face[3 * f + 2]
        let a: list[float] = [vert[ia], vert[ia + 1], vert[ia + 2]]
        let b: list[float] = [vert[ib], vert[ib + 1], vert[ib + 2]]
        let d: list[float] = [vert[ic], vert[ic + 1], vert[ic + 2]]
        let v6 = a[0] * (b[1] * d[2] - b[2] * d[1]) - a[1] * (b[0] * d[2] - b[2] * d[0]) +
            a[2] * (b[0] * d[1] - b[1] * d[0])
        let v = v6 / 6.0
        vol += v
        for k in 0..3 { c[k] += v * (a[k] + b[k] + d[k]) / 4.0 }
        for (slot, (i, j)) in [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)].enumerate() {
            let s = 2.0 * (a[i] * a[j] + b[i] * b[j] + d[i] * d[j]) +
                a[i] * b[j] +
                a[j] * b[i] +
                a[i] * d[j] +
                a[j] * d[i] +
                b[i] * d[j] +
                b[j] * d[i]
            p[slot] += v * s / 20.0
        }
    }
    if math.fabs(vol) < 1e-300 { return (0.0, [0.0, 0.0, 0.0], [0.0] * 9) }
    c = [c[0] / vol, c[1] / vol, c[2] / vol]
    let xx = p[0] - vol * c[0] * c[0]
    let yy = p[1] - vol * c[1] * c[1]
    let zz = p[2] - vol * c[2] * c[2]
    let xy = p[3] - vol * c[0] * c[1]
    let xz = p[4] - vol * c[0] * c[2]
    let yz = p[5] - vol * c[1] * c[2]
    return (vol, c, [yy + zz, -xy, -xz, -xy, xx + zz, -yz, -xz, -yz, xx + yy])
}

#: Volume and principal inertia per unit mass (about the geom frame) of a primitive geom.
pub fn geom_unit_inertia(kind: int, size: list[float]) -> (float, list[float]) {
    let pi = math.PI
    if kind == GEOM_SPHERE {
        let r = size[0]
        let i = 0.4 * r * r
        return (4.0 / 3.0 * pi * r * r * r, [i, i, i])
    }
    if kind == GEOM_CAPSULE {
        let r = size[0]
        let h = 2.0 * size[1]
        let vol = pi * r * r * h + 4.0 / 3.0 * pi * r * r * r
        let sm = 4.0 * r / (4.0 * r + 3.0 * h)
        let cm = 1.0 - sm
        var ixx = cm * (3.0 * r * r + h * h) / 12.0
        var izz = cm * r * r / 2.0
        let si = 2.0 * sm * r * r / 5.0
        ixx += si + sm * h * (3.0 * r + 2.0 * h) / 8.0
        izz += si
        return (vol, [ixx, ixx, izz])
    }
    if kind == GEOM_CYLINDER {
        let r = size[0]
        let h = 2.0 * size[1]
        let ixx = (3.0 * r * r + h * h) / 12.0
        return (pi * r * r * h, [ixx, ixx, r * r / 2.0])
    }
    if kind == GEOM_ELLIPSOID {
        let (a, b, c) = (size[0], size[1], size[2])
        return (
            4.0 / 3.0 * pi * a * b * c,
            [(b * b + c * c) / 5.0, (a * a + c * c) / 5.0, (a * a + b * b) / 5.0]
        )
    }
    if kind == GEOM_BOX {
        let (a, b, c) = (size[0], size[1], size[2])
        return (
            8.0 * a * b * c,
            [(b * b + c * c) / 3.0, (a * a + c * c) / 3.0, (a * a + b * b) / 3.0]
        )
    }
    return (0.0, [0.0, 0.0, 0.0])
}

#: A body as loaders describe it. `inertial` false means: infer mass and inertia from the geoms.
pub class BodySpec {
    pub var name: str
    pub var parent: int
    pub var pos: list[float]
    pub var quat: list[float]
    pub var inertial: bool
    pub var mass: float
    pub var ipos: list[float]
    pub var iquat: list[float]
    pub var inertia: list[float]
    pub var joints: list[int]
    pub var geoms: list[int]

    pub fn init(self, name: str, parent: int, pos: list[float], quat: list[float]) {
        self.name = name
        self.parent = parent
        self.pos = pos
        self.quat = normalize(quat)
        self.inertial = false
        self.mass = 0.0
        self.ipos = [0.0, 0.0, 0.0]
        self.iquat = [1.0, 0.0, 0.0, 0.0]
        self.inertia = [0.0, 0.0, 0.0]
        self.joints = []
        self.geoms = []
    }

    #: Set explicit inertial properties: mass, centre of mass, principal frame and principal moments.
    pub fn set_inertial(
        self,
        mass: float,
        ipos: list[float],
        iquat: list[float],
        inertia: list[float]
    ) -> void {
        self.inertial = true
        self.mass = mass
        self.ipos = ipos
        self.iquat = normalize(iquat)
        self.inertia = inertia
    }

    #: Set explicit inertial properties from a full inertia tensor (xx, yy, zz, xy, xz, yz) in the frame `iquat`.
    pub fn set_inertia_tensor(
        self,
        mass: float,
        ipos: list[float],
        iquat: list[float],
        t: list[float]
    ) -> void {
        let (vals, vecs) = eig3([t[0], t[3], t[4], t[3], t[1], t[5], t[4], t[5], t[2]])
        self.set_inertial(mass, ipos, _quat_mul(normalize(iquat), mat_to_quat(vecs)), vals)
    }
}

#: A joint; `kind` is a `JNT_*`. Angles in radians.
pub class JointSpec {
    pub var name: str
    pub var body: int
    pub var kind: int
    pub var pos: list[float]
    pub var axis: list[float]
    pub var limited: bool
    pub var range: list[float]
    pub var damping: float
    pub var stiffness: float
    pub var springref: float
    pub var armature: float
    pub var frictionloss: float
    pub var ref: float
    pub var margin: float
    pub var solref_limit: list[float]
    pub var solimp_limit: list[float]
    pub var solref_friction: list[float]
    pub var solimp_friction: list[float]

    pub fn init(self, name: str, body: int, kind: int) {
        self.name = name
        self.body = body
        self.kind = kind
        self.pos = [0.0, 0.0, 0.0]
        self.axis = [0.0, 0.0, 1.0]
        self.limited = false
        self.range = [0.0, 0.0]
        self.damping = 0.0
        self.stiffness = 0.0
        self.springref = 0.0
        self.armature = 0.0
        self.frictionloss = 0.0
        self.ref = 0.0
        self.margin = 0.0
        self.solref_limit = [0.02, 1.0]
        self.solimp_limit = [0.9, 0.95, 0.001, 0.5, 2.0]
        self.solref_friction = [0.02, 1.0]
        self.solimp_friction = [0.9, 0.95, 0.001, 0.5, 2.0]
    }
}

#: A collision or visual geom; `kind` is a `GEOM_*`, sizes as MJCF (half sizes, radius and half length).
pub class GeomSpec {
    pub var name: str
    pub var body: int
    pub var kind: int
    pub var size: list[float]
    pub var pos: list[float]
    pub var quat: list[float]
    pub var contype: int
    pub var conaffinity: int
    pub var condim: int
    pub var priority: int
    pub var friction: list[float]
    pub var margin: float
    pub var gap: float
    pub var solmix: float
    pub var solref: list[float]
    pub var solimp: list[float]
    pub var mass: float
    pub var density: float
    pub var mesh: int
    pub var rgba: list[float]
    pub var group: int
    pub var material: str

    pub fn init(self, name: str, body: int, kind: int, size: list[float]) {
        self.name = name
        self.body = body
        self.kind = kind
        self.size = size
        self.pos = [0.0, 0.0, 0.0]
        self.quat = [1.0, 0.0, 0.0, 0.0]
        self.contype = 1
        self.conaffinity = 1
        self.condim = 3
        self.priority = 0
        self.friction = [1.0, 0.005, 0.0001]
        self.margin = 0.0
        self.gap = 0.0
        self.solmix = 1.0
        self.solref = [0.02, 1.0]
        self.solimp = [0.9, 0.95, 0.001, 0.5, 2.0]
        self.mass = -1.0
        self.density = 1000.0
        self.mesh = -1
        self.rgba = [0.5, 0.5, 0.5, 1.0]
        self.group = 0
        self.material = ""
    }
}

#: A triangle mesh. Collision uses its convex hull vertices (`GEOM_MESH`) or the triangles (`GEOM_TRIMESH`).
pub class MeshSpec {
    pub var name: str
    pub var vert: list[float]
    pub var face: list[int]
    pub var file: str
    pub var scale: list[float]

    pub fn init(
        self,
        name: str,
        vert: list[float],
        face: list[int],
        file: str = "",
        scale: list[float] = [1.0, 1.0, 1.0]
    ) {
        self.name = name
        self.vert = vert
        self.face = face
        self.file = file
        self.scale = scale
    }
}

#: A joint actuator: force = gain * ctrl + bias0 + bias1 * q + bias2 * qdot (times `gear`), MuJoCo's affine model.
pub class ActuatorSpec {
    pub var name: str
    pub var joint: int
    pub var gear: float
    pub var ctrllimited: bool
    pub var ctrlrange: list[float]
    pub var forcelimited: bool
    pub var forcerange: list[float]
    pub var gain: float
    pub var bias: list[float]

    pub fn init(self, name: str, joint: int) {
        self.name = name
        self.joint = joint
        self.gear = 1.0
        self.ctrllimited = false
        self.ctrlrange = [0.0, 0.0]
        self.forcelimited = false
        self.forcerange = [0.0, 0.0]
        self.gain = 1.0
        self.bias = [0.0, 0.0, 0.0]
    }
}

#: An equality constraint as MuJoCo's `eq_*` fields: `kind` is `EQ_*`; `obj1`/`obj2` are bodies (connect, weld; obj2 0
#: is the world), joints or tendons (-1 for none); `data` is MuJoCo's 11 `eq_data` values. For connect and weld between
#: bodies `World` fills the second anchor (and the weld's relative pose when `relpose_auto`) from `qpos0`, as MuJoCo's
#: compiler does.
pub class EqSpec {
    pub var name: str
    pub var kind: int
    pub var obj1: int
    pub var obj2: int
    pub var data: list[float]
    pub var solref: list[float]
    pub var solimp: list[float]
    pub var active: bool
    pub var relpose_auto: bool
    pub var sites: bool

    pub fn init(self, name: str, kind: int, obj1: int, obj2: int) {
        self.name = name
        self.kind = kind
        self.obj1 = obj1
        self.obj2 = obj2
        self.data = [0.0] * 11
        if kind == EQ_JOINT or kind == EQ_TENDON { self.data[1] = 1.0 }
        self.data[10] = 1.0
        self.solref = [0.02, 1.0]
        self.solimp = [0.9, 0.95, 0.001, 0.5, 2.0]
        self.active = true
        self.relpose_auto = true
        self.sites = false
    }
}

#: A tendon as MuJoCo's `tendon_*` fields. Fixed (`spatial` false): length `sum coef[i] * q[joints[i]]`. Spatial: a
#: path of wraps `(WRAP_*, object, parameter)` through sites, with pulleys dividing the following branch by their
#: parameter. `range` limits the length when `limited`; the spring pulls the length into `springlength` (lo, hi).
pub class TendonSpec {
    pub var name: str
    pub var spatial: bool
    pub var joints: list[int]
    pub var coefs: list[float]
    pub var wraps: list[(int, int, float)]
    pub var limited: bool
    pub var range: list[float]
    pub var margin: float
    pub var stiffness: float
    pub var damping: float
    pub var frictionloss: float
    pub var springlength: list[float]
    pub var solref_limit: list[float]
    pub var solimp_limit: list[float]
    pub var solref_friction: list[float]
    pub var solimp_friction: list[float]

    pub fn init(self, name: str) {
        self.name = name
        self.spatial = false
        self.joints = []
        self.coefs = []
        self.wraps = []
        self.limited = false
        self.range = [0.0, 0.0]
        self.margin = 0.0
        self.stiffness = 0.0
        self.damping = 0.0
        self.frictionloss = 0.0
        self.springlength = [-1.0, -1.0]
        self.solref_limit = [0.02, 1.0]
        self.solimp_limit = [0.9, 0.95, 0.001, 0.5, 2.0]
        self.solref_friction = [0.02, 1.0]
        self.solimp_friction = [0.9, 0.95, 0.001, 0.5, 2.0]
    }
}

pub const WRAP_JOINT: int = 0
pub const WRAP_SITE: int = 1
pub const WRAP_PULLEY: int = 2
pub const WRAP_SPHERE: int = 3
pub const WRAP_CYLINDER: int = 4
#: Floats per tendon at the start of `Model.ten_float` (see `Model.ten_float`).
pub const TEN_FLOATS: int = 25

#: A named state: qpos, qvel and ctrl (empty lists keep the defaults).
pub class KeySpec {
    pub var name: str
    pub var qpos: list[float]
    pub var qvel: list[float]
    pub var ctrl: list[float]

    pub fn init(self, name: str, qpos: list[float], qvel: list[float], ctrl: list[float]) {
        self.name = name
        self.qpos = qpos
        self.qvel = qvel
        self.ctrl = ctrl
    }
}

#: Collects bodies, joints, geoms, meshes and actuators, then lays them out as a `Model`.
pub class Builder {
    pub var name: str
    pub var bodies: list[BodySpec]
    pub var joints: list[JointSpec]
    pub var geoms: list[GeomSpec]
    pub var meshes: list[MeshSpec]
    pub var actuators: list[ActuatorSpec]
    pub var keys: list[KeySpec]
    pub var excludes: list[(int, int)]
    pub var timestep: float
    pub var gravity: list[float]
    pub var cone: int
    pub var impratio: float
    pub var integrator: int
    pub var iterations: int
    pub var tolerance: float
    pub var eulerdamp: bool
    pub var filterparent: bool
    pub var plugins: list[dict[str, any]]
    pub var equalities: list[EqSpec]
    pub var tendons: list[TendonSpec]
    pub var materials: dict[str, MaterialSpec]
    pub var textures: dict[str, TextureSpec]
    pub var mesh_materials: bool

    pub fn init(self, name: str = "world") {
        self.name = name
        self.bodies = [BodySpec("world", -1, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0])]
        self.bodies[0].set_inertial(0.0, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
        self.joints = []
        self.geoms = []
        self.meshes = []
        self.actuators = []
        self.keys = []
        self.excludes = []
        self.timestep = 0.002
        self.gravity = [0.0, 0.0, -9.81]
        self.cone = CONE_PYRAMIDAL
        self.impratio = 1.0
        self.integrator = INT_EULER
        self.iterations = 100
        self.tolerance = 1e-8
        self.eulerdamp = true
        self.filterparent = true
        self.plugins = []
        self.equalities = []
        self.tendons = []
        self.materials = {}
        self.textures = {}
        self.mesh_materials = false
    }

    #: Add a body under `parent` (which must already exist) with pose relative to it; returns its index.
    pub fn add_body(self, name: str, parent: int, pos: list[float], quat: list[float]) -> int {
        if parent < 0 or parent >= self.bodies.len() {
            throw ValueError(f"body {name}: bad parent {parent}")
        }
        self.bodies.push(BodySpec(name, parent, pos, quat))
        return self.bodies.len() - 1
    }

    #: Add a joint to `body`; joints of one body apply in the order added.
    pub fn add_joint(self, name: str, body: int, kind: int) -> JointSpec {
        let j = JointSpec(name, body, kind)
        self.joints.push(j)
        self.bodies[body].joints.push(self.joints.len() - 1)
        return j
    }

    #: Add a geom to `body`.
    pub fn add_geom(self, name: str, body: int, kind: int, size: list[float]) -> GeomSpec {
        let g = GeomSpec(name, body, kind, size)
        self.geoms.push(g)
        self.bodies[body].geoms.push(self.geoms.len() - 1)
        return g
    }

    #: Add a mesh (vertices already scaled by `scale` from `file`); returns its index for `GeomSpec.mesh`.
    pub fn add_mesh(
        self,
        name: str,
        vert: list[float],
        face: list[int],
        file: str = "",
        scale: list[float] = [1.0, 1.0, 1.0]
    ) -> int {
        self.meshes.push(MeshSpec(name, vert, face, file, scale))
        return self.meshes.len() - 1
    }

    #: Add a height field (`size` = x, y half extents, top, bottom; `elevation` row-major from -y), normalized to [0, 1]
    #: in float32 as MuJoCo does, as a faceless mesh of (nrow, ncol, size, elevation, pad); returns its mesh index.
    pub fn add_hfield(
        self,
        name: str,
        nrow: int,
        ncol: int,
        size: list[float],
        elevation: list[float]
    ) -> int {
        if nrow < 2 or ncol < 2 {
            throw ValueError(f"hfield {name}: dimensions must be at least 2")
        }
        if elevation.len() != nrow * ncol {
            throw ValueError(f"hfield {name}: elevation data length must match nrow*ncol")
        }
        if size.len() != 4 or size.any(|s| s <= 0.0) {
            throw ValueError(f"hfield {name}: size needs 4 positive values")
        }
        var lo = round32(1e10)
        var hi = round32(-1e10)
        let data = elevation.map(|x| round32(x))
        for x in data {
            lo = min(lo, x)
            hi = max(hi, x)
        }
        let span = round32(hi - lo)
        let vert: list[float] = [float(nrow), float(ncol), size[0], size[1], size[2], size[3]]
        for x in data {
            let e = round32(x - lo)
            vert.push(if span > 1e-14 { round32(e / span) } else { e })
        }
        while vert.len() % 3 != 0 { vert.push(0.0) }
        return self.add_mesh(name, vert, [])
    }

    #: Add an actuator on joint index `joint`.
    pub fn add_actuator(self, name: str, joint: int) -> ActuatorSpec {
        let a = ActuatorSpec(name, joint)
        self.actuators.push(a)
        return a
    }

    #: Move the bodies, joints, geoms, meshes, actuators, excludes, materials and textures of `other` into this
    #: builder with every name prefixed by `prefix`; its top-level bodies and world geoms are placed by `pos` and
    #: `quat`, its ground planes dropped unless `planes`. Keyframes and plugins of `other` are not carried over.
    pub fn merge(
        self,
        other: Builder,
        prefix: str,
        pos: list[float] = [0.0, 0.0, 0.0],
        quat: list[float] = [1.0, 0.0, 0.0, 0.0],
        planes: bool = false
    ) -> void {
        let r = quat_to_mat(normalize(quat))
        let q = normalize(quat)
        fn place(p: list[float], o: list[float]) -> (list[float], list[float]) {
            let at = [
                pos[0] + r[0] * p[0] + r[1] * p[1] + r[2] * p[2],
                pos[1] + r[3] * p[0] + r[4] * p[1] + r[5] * p[2],
                pos[2] + r[6] * p[0] + r[7] * p[1] + r[8] * p[2],
            ]
            let turned = [
                q[0] * o[0] - q[1] * o[1] - q[2] * o[2] - q[3] * o[3],
                q[0] * o[1] + q[1] * o[0] + q[2] * o[3] - q[3] * o[2],
                q[0] * o[2] - q[1] * o[3] + q[2] * o[0] + q[3] * o[1],
                q[0] * o[3] + q[1] * o[2] - q[2] * o[1] + q[3] * o[0],
            ]
            return (at, normalize(turned))
        }
        let nb = self.bodies.len() - 1
        let nj = self.joints.len()
        let nm = self.meshes.len()
        for m in other.meshes {
            m.name = prefix + m.name
            self.meshes.push(m)
        }
        for (name, t) in other.textures.items() {
            t.name = prefix + name
            self.textures[prefix + name] = t
        }
        for (name, mat) in other.materials.items() {
            mat.name = prefix + name
            if mat.texture != "" { mat.texture = prefix + mat.texture }
            self.materials[prefix + name] = mat
        }
        for (i, b) in other.bodies.enumerate() {
            if i == 0 { continue }
            b.name = prefix + b.name
            if b.parent == 0 {
                let (p, o) = place(b.pos, b.quat)
                b.pos = p
                b.quat = o
            } else {
                b.parent += nb
            }
            b.joints = []
            b.geoms = []
            self.bodies.push(b)
        }
        for j in other.joints {
            j.name = prefix + j.name
            j.body += nb
            self.joints.push(j)
            self.bodies[j.body].joints.push(self.joints.len() - 1)
        }
        for g in other.geoms {
            if g.body == 0 {
                if g.kind == GEOM_PLANE and not planes { continue }
                let (p, o) = place(g.pos, g.quat)
                g.pos = p
                g.quat = o
            } else {
                g.body += nb
            }
            g.name = prefix + g.name
            if g.mesh >= 0 { g.mesh += nm }
            if g.material != "" { g.material = prefix + g.material }
            self.geoms.push(g)
            self.bodies[g.body].geoms.push(self.geoms.len() - 1)
        }
        for a in other.actuators {
            a.name = prefix + a.name
            a.joint += nj
            self.actuators.push(a)
        }
        for (b1, b2) in other.excludes {
            self.excludes.push((if b1 == 0 {
                0
            } else {
                b1 + nb
            }, if b2 == 0 {
                0
            } else {
                b2 + nb
            }))
        }
        if other.mesh_materials { self.mesh_materials = true }
    }

    #: Exclude contacts between two bodies.
    pub fn exclude(self, b1: int, b2: int) -> void { self.excludes.push((b1, b2)) }

    #: Index of the body called `name`, or -1.
    pub fn body_id(self, name: str) -> int {
        for (i, b) in self.bodies.enumerate() {
            if b.name == name { return i }
        }
        return -1
    }

    #: Index of the joint called `name`, or -1.
    pub fn joint_id(self, name: str) -> int {
        for (i, j) in self.joints.enumerate() {
            if j.name == name { return i }
        }
        return -1
    }

    #: Add an equality constraint of kind `EQ_*` between `obj1` and `obj2`.
    pub fn add_equality(self, name: str, kind: int, obj1: int, obj2: int) -> EqSpec {
        let e = EqSpec(name, kind, obj1, obj2)
        self.equalities.push(e)
        return e
    }

    #: Add a fixed tendon; append joints and coefficients to it.
    pub fn add_tendon(self, name: str) -> TendonSpec {
        let t = TendonSpec(name)
        self.tendons.push(t)
        return t
    }

    #: Index of the tendon called `name`, or -1.
    pub fn tendon_id(self, name: str) -> int {
        for (i, t) in self.tendons.enumerate() {
            if t.name == name { return i }
        }
        return -1
    }

    fn _infer_inertia(self, b: BodySpec) -> void {
        var mass = 0.0
        var com: list[float] = [0.0, 0.0, 0.0]
        let parts: list[(float, list[float], list[float])] = []
        for gi in b.geoms {
            let g = self.geoms[gi]
            if g.kind == GEOM_PLANE or g.kind == GEOM_HFIELD or g.kind == GEOM_TRIMESH { continue }
            var vol = 0.0
            var unit: list[float] = [0.0] * 9
            var gpos = g.pos
            var gq = g.quat
            if g.kind == GEOM_MESH {
                let m = self.meshes[g.mesh]
                let (v, c, inert) = mesh_mass_props(m.vert, m.face)
                vol = math.fabs(v)
                let rc = _rot(g.quat, c)
                gpos = [g.pos[0] + rc[0], g.pos[1] + rc[1], g.pos[2] + rc[2]]
                if vol > 0.0 { unit = inert.map(|x| x / v) }
            } else {
                let (v, pr) = geom_unit_inertia(g.kind, g.size)
                vol = v
                unit = [pr[0], 0.0, 0.0, 0.0, pr[1], 0.0, 0.0, 0.0, pr[2]]
            }
            let gm = if g.mass >= 0.0 { g.mass } else { g.density * vol }
            if gm <= 0.0 { continue }
            let r = quat_to_mat(gq)
            let world: list[float] = [0.0] * 9
            for i in 0..3 {
                for j in 0..3 {
                    var s = 0.0
                    for k in 0..3 {
                        for l in 0..3 { s += r[3 * i + k] * unit[3 * k + l] * r[3 * j + l] }
                    }
                    world[3 * i + j] = s * gm
                }
            }
            parts.push((gm, gpos, world))
            mass += gm
            for k in 0..3 { com[k] += gm * gpos[k] }
        }
        if mass <= 0.0 {
            b.set_inertial(0.0, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
            return
        }
        com = [com[0] / mass, com[1] / mass, com[2] / mass]
        let t: list[float] = [0.0] * 9
        for (gm, gpos, world) in parts {
            let d: list[float] = [gpos[0] - com[0], gpos[1] - com[1], gpos[2] - com[2]]
            let dd = d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
            for i in 0..3 {
                for j in 0..3 {
                    t[3 * i + j] += world[3 * i + j] + gm * ((if i == j {
                        dd
                    } else {
                        0.0
                    }) - d[i] * d[j])
                }
            }
        }
        let (vals, vecs) = eig3(t)
        b.set_inertial(mass, com, mat_to_quat(vecs), vals)
    }

    #: Lay the description out as a `Model` (derived tables included; `invweight0` is filled by `World`).
    pub fn build(self) -> Model {
        for b in self.bodies[1:] {
            if not b.inertial { self._infer_inertia(b) }
        }
        return Model(self)
    }
}

#: Flat arrays of a built model, named after MuJoCo's fields; every list is unboxed so compiled code reads it in place.
pub class Model {
    pub var name: str
    pub var nbody: int
    pub var njnt: int
    pub var nq: int
    pub var nv: int
    pub var ngeom: int
    pub var nmesh: int
    pub var nu: int
    pub var body_names: list[str]
    pub var jnt_names: list[str]
    pub var geom_names: list[str]
    pub var actuator_names: list[str]
    pub var mesh_names: list[str]
    pub var mesh_files: list[str]
    pub var mesh_scales: list[list[float]]
    pub var materials: dict[str, MaterialSpec]
    pub var textures: dict[str, TextureSpec]
    pub var mesh_materials: bool
    pub var geom_materials: list[str]
    pub var body_parent: list[int]
    pub var body_rootid: list[int]
    pub var body_weldid: list[int]
    pub var body_jntadr: list[int]
    pub var body_jntnum: list[int]
    pub var body_dofadr: list[int]
    pub var body_dofnum: list[int]
    pub var body_lastdof: list[int]
    pub var body_pos: list[float]
    pub var body_quat: list[float]
    pub var body_ipos: list[float]
    pub var body_iquat: list[float]
    pub var body_mass: list[float]
    pub var body_subtreemass: list[float]
    pub var body_inertia: list[float]
    pub var body_invweight0: list[float]
    pub var jnt_type: list[int]
    pub var jnt_bodyid: list[int]
    pub var jnt_qposadr: list[int]
    pub var jnt_dofadr: list[int]
    pub var jnt_limited: list[int]
    pub var jnt_pos: list[float]
    pub var jnt_axis: list[float]
    pub var jnt_range: list[float]
    pub var jnt_stiffness: list[float]
    pub var jnt_springref: list[float]
    pub var jnt_margin: list[float]
    pub var jnt_solref: list[float]
    pub var jnt_solimp: list[float]
    pub var qpos0: list[float]
    pub var dof_bodyid: list[int]
    pub var dof_jntid: list[int]
    pub var dof_parentid: list[int]
    pub var dof_armature: list[float]
    pub var dof_damping: list[float]
    pub var dof_frictionloss: list[float]
    pub var dof_invweight0: list[float]
    pub var dof_solref: list[float]
    pub var dof_solimp: list[float]
    pub var geom_type: list[int]
    pub var geom_bodyid: list[int]
    pub var geom_contype: list[int]
    pub var geom_conaffinity: list[int]
    pub var geom_condim: list[int]
    pub var geom_priority: list[int]
    pub var geom_dataid: list[int]
    pub var geom_group: list[int]
    pub var geom_size: list[float]
    pub var geom_pos: list[float]
    pub var geom_quat: list[float]
    pub var geom_friction: list[float]
    pub var geom_margin: list[float]
    pub var geom_gap: list[float]
    pub var geom_solmix: list[float]
    pub var geom_solref: list[float]
    pub var geom_solimp: list[float]
    pub var geom_rbound: list[float]
    pub var geom_lbox: list[float]
    pub var geom_rgba: list[float]
    pub var col_geoms: list[int]
    pub var mesh_vertadr: list[int]
    pub var mesh_vertnum: list[int]
    pub var mesh_faceadr: list[int]
    pub var mesh_facenum: list[int]
    pub var mesh_vert: list[float]
    pub var mesh_face: list[int]
    pub var actuator_jnt: list[int]
    pub var actuator_ctrllimited: list[int]
    pub var actuator_forcelimited: list[int]
    pub var actuator_gear: list[float]
    pub var actuator_ctrlrange: list[float]
    pub var actuator_forcerange: list[float]
    pub var actuator_gain: list[float]
    pub var actuator_bias: list[float]
    pub var pair_exclude: list[int]
    pub var key_names: list[str]
    pub var neq: int
    pub var eq_names: list[str]
    #: Per equality: kind, obj1, obj2, active, 1 when obj1/obj2 are sites (5 ints).
    pub var eq_int: list[int]
    #: Per equality: `EQ_FLOATS` floats (eq_data, solref, solimp).
    pub var eq_float: list[float]
    pub var eq_relpose_auto: list[bool]
    pub var ntendon: int
    pub var tendon_names: list[str]
    #: `[ntendon]`, then per tendon its first wrap, wrap count and 1 when spatial (3 ints), then per wrap its `WRAP_*`
    #: type and object (joint or site; 2 ints).
    pub var ten_int: list[int]
    #: Per tendon `TEN_FLOATS` floats: length at qpos0, invweight0, limited, range lo and hi, margin, stiffness, damping,
    #: frictionloss, springlength lo and hi, solref and solimp of the limit, solref and solimp of the friction; then one
    #: parameter (coefficient or pulley divisor) per wrap.
    pub var ten_float: list[float]
    pub var nsite: int
    pub var site_names: list[str]
    pub var site_bodyid: list[int]
    pub var site_pos: list[float]
    pub var site_quat: list[float]
    pub var key_qpos: list[list[float]]
    pub var key_qvel: list[list[float]]
    pub var key_ctrl: list[list[float]]
    pub var opt: list[float]
    pub var cone: int
    pub var integrator: int
    pub var iterations: int
    pub var filterparent: bool
    pub var meaninertia: float
    pub var plugins: list[dict[str, any]]

    pub fn init(self, b: Builder) {
        self.name = b.name
        self.nbody = b.bodies.len()
        self.njnt = b.joints.len()
        self.ngeom = b.geoms.len()
        self.nmesh = b.meshes.len()
        self.nu = b.actuators.len()
        self.body_names = b.bodies.map(|x| x.name)
        self.jnt_names = b.joints.map(|x| x.name)
        self.geom_names = b.geoms.map(|x| x.name)
        self.actuator_names = b.actuators.map(|x| x.name)
        self.mesh_names = b.meshes.map(|x| x.name)
        self.mesh_files = b.meshes.map(|x| x.file)
        self.mesh_scales = b.meshes.map(|x| x.scale)
        self.geom_materials = b.geoms.map(|x| x.material)
        self.materials = b.materials
        self.textures = b.textures
        self.mesh_materials = b.mesh_materials
        self.plugins = b.plugins
        self._bodies(b)
        self._joints(b)
        self._geoms(b)
        self._actuators(b)
        self._equalities(b)
        self.key_names = b.keys.map(|k| k.name)
        self.key_qpos = b.keys.map(|k| if k.qpos.len() == self.nq { k.qpos } else { self.qpos0[:] })
        self.key_qvel = b.keys.map(|k| if k.qvel.len() == self.nv {
            k.qvel
        } else {
            [0.0] * self.nv
        })
        self.key_ctrl = b.keys.map(|k| if k.ctrl.len() == self.nu {
            k.ctrl
        } else {
            [0.0] * self.nu
        })
        self.opt = [b.timestep, b.gravity[0], b.gravity[1], b.gravity[2], b.impratio, b.tolerance, if b.eulerdamp {
            1.0
        } else {
            0.0
        }]
        self.cone = b.cone
        self.integrator = b.integrator
        self.iterations = b.iterations
        self.filterparent = b.filterparent
        self.meaninertia = 1.0
    }

    fn _bodies(self, b: Builder) -> void {
        let n = self.nbody
        self.body_parent = [0] * n
        self.body_rootid = [0] * n
        self.body_weldid = [0] * n
        self.body_jntadr = [0] * n
        self.body_jntnum = [0] * n
        self.body_dofadr = [0] * n
        self.body_dofnum = [0] * n
        self.body_lastdof = [-1] * n
        self.body_pos = [0.0] * (3 * n)
        self.body_quat = [0.0] * (4 * n)
        self.body_ipos = [0.0] * (3 * n)
        self.body_iquat = [0.0] * (4 * n)
        self.body_mass = [0.0] * n
        self.body_subtreemass = [0.0] * n
        self.body_inertia = [0.0] * (3 * n)
        self.body_invweight0 = [0.0] * (2 * n)
        for (i, s) in b.bodies.enumerate() {
            self.body_parent[i] = s.parent
            if i > 0 and s.parent >= i {
                throw ValueError(f"body {s.name} comes before its parent")
            }
            self.body_rootid[i] = if i == 0 or s.parent == 0 {
                i
            } else {
                self.body_rootid[s.parent]
            }
            self.body_weldid[i] = if s.joints.len() > 0 {
                i
            } elif i == 0 {
                0
            } else {
                self.body_weldid[s.parent]
            }
            for k in 0..3 {
                self.body_pos[3 * i + k] = s.pos[k]
                self.body_ipos[3 * i + k] = s.ipos[k]
                self.body_inertia[3 * i + k] = s.inertia[k]
            }
            for k in 0..4 {
                self.body_quat[4 * i + k] = s.quat[k]
                self.body_iquat[4 * i + k] = s.iquat[k]
            }
            self.body_mass[i] = s.mass
        }
        self.body_parent[0] = 0
        for i in (1..n).reversed() { self.body_subtreemass[i] += self.body_mass[i] }
        for i in (1..n).reversed() {
            if self.body_parent[i] > 0 {
                self.body_subtreemass[self.body_parent[i]] += self.body_subtreemass[i]
            }
        }
        for i in 1..n {
            self.body_subtreemass[0] += if self.body_parent[i] == 0 {
                self.body_subtreemass[i]
            } else {
                0.0
            }
        }
    }

    fn _joints(self, b: Builder) -> void {
        let nj = self.njnt
        self.jnt_type = [0] * nj
        self.jnt_bodyid = [0] * nj
        self.jnt_qposadr = [0] * nj
        self.jnt_dofadr = [0] * nj
        self.jnt_limited = [0] * nj
        self.jnt_pos = [0.0] * (3 * nj)
        self.jnt_axis = [0.0] * (3 * nj)
        self.jnt_range = [0.0] * (2 * nj)
        self.jnt_stiffness = [0.0] * nj
        self.jnt_springref = [0.0] * nj
        self.jnt_margin = [0.0] * nj
        self.jnt_solref = [0.0] * (2 * nj)
        self.jnt_solimp = [0.0] * (5 * nj)
        let order: list[int] = []
        for s in b.bodies {
            for j in s.joints { order.push(j) }
        }
        for (k, j) in order.enumerate() {
            if j != k { throw ValueError("joints must be added in body order") }
        }
        var nq = 0
        var nv = 0
        let qpos0: list[float] = []
        let dofs: list[(int, int, JointSpec)] = []
        for (i, s) in b.bodies.enumerate() {
            self.body_jntadr[i] = if s.joints.len() > 0 { s.joints[0] } else { -1 }
            self.body_jntnum[i] = s.joints.len()
            self.body_dofadr[i] = if s.joints.len() > 0 { nv } else { -1 }
            for j in s.joints {
                let js = b.joints[j]
                self.jnt_type[j] = js.kind
                self.jnt_bodyid[j] = i
                self.jnt_qposadr[j] = nq
                self.jnt_dofadr[j] = nv
                self.jnt_limited[j] = if js.limited { 1 } else { 0 }
                let ax = normalize(js.axis)
                for k in 0..3 {
                    self.jnt_pos[3 * j + k] = js.pos[k]
                    self.jnt_axis[3 * j + k] = ax[k]
                }
                self.jnt_range[2 * j] = js.range[0]
                self.jnt_range[2 * j + 1] = js.range[1]
                self.jnt_stiffness[j] = js.stiffness
                self.jnt_springref[j] = js.springref
                self.jnt_margin[j] = js.margin
                for k in 0..2 { self.jnt_solref[2 * j + k] = js.solref_limit[k] }
                for k in 0..5 { self.jnt_solimp[5 * j + k] = js.solimp_limit[k] }
                if js.kind == JNT_FREE {
                    for k in 0..3 { qpos0.push(s.pos[k]) }
                    for k in 0..4 { qpos0.push(s.quat[k]) }
                } elif js.kind == JNT_BALL {
                    qpos0.extend([1.0, 0.0, 0.0, 0.0])
                } else {
                    qpos0.push(js.ref)
                }
                for _d in 0..joint_dofs(js.kind) { dofs.push((i, j, js)) }
                nq += joint_nq(js.kind)
                nv += joint_dofs(js.kind)
            }
            self.body_dofnum[i] = nv - (if s.joints.len() > 0 { self.body_dofadr[i] } else { nv })
        }
        self.nq = nq
        self.nv = nv
        self.qpos0 = [0.0] * nq
        for k in 0..nq { self.qpos0[k] = qpos0[k] }
        self.dof_bodyid = [0] * nv
        self.dof_jntid = [0] * nv
        self.dof_parentid = [-1] * nv
        self.dof_armature = [0.0] * nv
        self.dof_damping = [0.0] * nv
        self.dof_frictionloss = [0.0] * nv
        self.dof_invweight0 = [0.0] * nv
        self.dof_solref = [0.0] * (2 * nv)
        self.dof_solimp = [0.0] * (5 * nv)
        for (d, (bi, j, js)) in dofs.enumerate() {
            self.dof_bodyid[d] = bi
            self.dof_jntid[d] = j
            self.dof_armature[d] = js.armature
            self.dof_damping[d] = js.damping
            self.dof_frictionloss[d] = js.frictionloss
            for k in 0..2 { self.dof_solref[2 * d + k] = js.solref_friction[k] }
            for k in 0..5 { self.dof_solimp[5 * d + k] = js.solimp_friction[k] }
        }
        for i in 1..self.nbody {
            let p = self.body_parent[i]
            let last_parent = if p > 0 { self.body_lastdof[p] } else { -1 }
            if self.body_dofnum[i] > 0 {
                let a = self.body_dofadr[i]
                self.dof_parentid[a] = last_parent
                for d in a + 1..a + self.body_dofnum[i] { self.dof_parentid[d] = d - 1 }
                self.body_lastdof[i] = a + self.body_dofnum[i] - 1
            } else {
                self.body_lastdof[i] = last_parent
            }
        }
    }

    fn _geoms(self, b: Builder) -> void {
        let n = self.ngeom
        self.geom_type = [0] * n
        self.geom_bodyid = [0] * n
        self.geom_contype = [0] * n
        self.geom_conaffinity = [0] * n
        self.geom_condim = [0] * n
        self.geom_priority = [0] * n
        self.geom_dataid = [0] * n
        self.geom_group = [0] * n
        self.geom_size = [0.0] * (3 * n)
        self.geom_pos = [0.0] * (3 * n)
        self.geom_quat = [0.0] * (4 * n)
        self.geom_friction = [0.0] * (3 * n)
        self.geom_margin = [0.0] * n
        self.geom_gap = [0.0] * n
        self.geom_solmix = [0.0] * n
        self.geom_solref = [0.0] * (2 * n)
        self.geom_solimp = [0.0] * (5 * n)
        self.geom_rbound = [0.0] * n
        self.geom_lbox = [0.0] * (6 * n)
        self.geom_rgba = [0.0] * (4 * n)
        self.mesh_vertadr = [0] * self.nmesh
        self.mesh_vertnum = [0] * self.nmesh
        self.mesh_faceadr = [0] * self.nmesh
        self.mesh_facenum = [0] * self.nmesh
        let verts: list[float] = []
        let faces: list[int] = []
        for (i, m) in b.meshes.enumerate() {
            self.mesh_vertadr[i] = verts.len() // 3
            self.mesh_vertnum[i] = m.vert.len() // 3
            self.mesh_faceadr[i] = faces.len() // 3
            self.mesh_facenum[i] = m.face.len() // 3
            verts.extend(m.vert)
            faces.extend(m.face)
        }
        self.mesh_vert = [0.0] * verts.len()
        for k in 0..verts.len() { self.mesh_vert[k] = verts[k] }
        self.mesh_face = [0] * faces.len()
        for k in 0..faces.len() { self.mesh_face[k] = faces[k] }
        for (i, g) in b.geoms.enumerate() {
            self.geom_type[i] = g.kind
            self.geom_bodyid[i] = g.body
            self.geom_contype[i] = g.contype
            self.geom_conaffinity[i] = g.conaffinity
            self.geom_condim[i] = g.condim
            self.geom_priority[i] = g.priority
            self.geom_dataid[i] = g.mesh
            self.geom_group[i] = g.group
            let q = normalize(g.quat)
            for k in 0..3 {
                self.geom_size[3 * i + k] = if k < g.size.len() { g.size[k] } else { 0.0 }
                self.geom_pos[3 * i + k] = g.pos[k]
                self.geom_friction[3 * i + k] = g.friction[k]
            }
            for k in 0..4 {
                self.geom_quat[4 * i + k] = q[k]
                self.geom_rgba[4 * i + k] = g.rgba[k]
            }
            self.geom_margin[i] = g.margin
            self.geom_gap[i] = g.gap
            self.geom_solmix[i] = g.solmix
            for k in 0..2 { self.geom_solref[2 * i + k] = g.solref[k] }
            for k in 0..5 { self.geom_solimp[5 * i + k] = g.solimp[k] }
            self.geom_rbound[i] = self._rbound(g, b)
            if g.kind == GEOM_HFIELD {
                let h = b.meshes[g.mesh].vert
                self.geom_size[3 * i] = h[2]
                self.geom_size[3 * i + 1] = h[3]
                self.geom_size[3 * i + 2] = 0.25 * h[4] + 0.5 * h[5]
                let box: list[float] = [
                    0.0,
                    0.0,
                    0.5 * (h[4] - h[5]),
                    h[2],
                    h[3],
                    0.5 * (h[4] + h[5]),
                ]
                for a in 0..6 { self.geom_lbox[6 * i + a] = box[a] }
            }
            if g.kind == GEOM_MESH {
                let mv = b.meshes[g.mesh].vert
                var lo: list[float] = [1e300, 1e300, 1e300]
                var hi: list[float] = [-1e300, -1e300, -1e300]
                for v in 0..mv.len() // 3 {
                    for a in 0..3 {
                        lo[a] = min(lo[a], mv[3 * v + a])
                        hi[a] = max(hi[a], mv[3 * v + a])
                    }
                }
                for a in 0..3 {
                    self.geom_lbox[6 * i + a] = 0.5 * (lo[a] + hi[a])
                    self.geom_lbox[6 * i + 3 + a] = 0.5 * (hi[a] - lo[a])
                }
            }
        }
        var ncol = 0
        for g in b.geoms {
            if g.contype != 0 or g.conaffinity != 0 { ncol += 1 }
        }
        self.col_geoms = [0] * ncol
        var kc = 0
        for (i, g) in b.geoms.enumerate() {
            if g.contype != 0 or g.conaffinity != 0 {
                self.col_geoms[kc] = i
                kc += 1
            }
        }
        let ex: list[int] = []
        for (b1, b2) in b.excludes { ex.extend([b1, b2]) }
        self.pair_exclude = [0] * ex.len()
        for k in 0..ex.len() { self.pair_exclude[k] = ex[k] }
    }

    fn _rbound(self, g: GeomSpec, b: Builder) -> float {
        let s = g.size
        if g.kind == GEOM_SPHERE { return s[0] }
        if g.kind == GEOM_CAPSULE { return s[0] + s[1] }
        if g.kind == GEOM_CYLINDER { return math.sqrt(s[0] * s[0] + s[1] * s[1]) }
        if g.kind == GEOM_ELLIPSOID { return max(s[0], max(s[1], s[2])) }
        if g.kind == GEOM_BOX { return math.sqrt(s[0] * s[0] + s[1] * s[1] + s[2] * s[2]) }
        if g.kind == GEOM_HFIELD {
            let h = b.meshes[g.mesh].vert
            let z = max(h[4], h[5])
            return math.sqrt(h[2] * h[2] + h[3] * h[3] + z * z)
        }
        if g.kind == GEOM_MESH or g.kind == GEOM_TRIMESH {
            let m = b.meshes[g.mesh]
            var r = 0.0
            for k in 0..m.vert.len() // 3 {
                let d = m.vert[3 * k] * m.vert[3 * k] +
                    m.vert[3 * k + 1] * m.vert[3 * k + 1] +
                    m.vert[3 * k + 2] * m.vert[3 * k + 2]
                if d > r { r = d }
            }
            return math.sqrt(r)
        }
        return 0.0
    }

    fn _equalities(self, b: Builder) -> void {
        self.neq = b.equalities.len()
        self.eq_names = b.equalities.map(|e| e.name)
        self.eq_int = [0] * (5 * self.neq)
        self.eq_float = [0.0] * (EQ_FLOATS * self.neq)
        self.eq_relpose_auto = b.equalities.map(|e| e.relpose_auto)
        for (i, e) in b.equalities.enumerate() {
            self.eq_int[5 * i] = e.kind
            self.eq_int[5 * i + 1] = e.obj1
            self.eq_int[5 * i + 2] = e.obj2
            self.eq_int[5 * i + 3] = if e.active { 1 } else { 0 }
            self.eq_int[5 * i + 4] = if e.sites { 1 } else { 0 }
            let o = EQ_FLOATS * i
            for k in 0..11 { self.eq_float[o + k] = e.data[k] }
            for k in 0..2 { self.eq_float[o + 11 + k] = e.solref[k] }
            for k in 0..5 { self.eq_float[o + 13 + k] = e.solimp[k] }
        }
        let site_plugins = b.plugins.filter(|q| q.get("kind") == "site")
        self.nsite = site_plugins.len()
        self.site_names = site_plugins.map(|q| q.get("name") ?? "")
        self.site_bodyid = [0] * self.nsite
        self.site_pos = [0.0] * (3 * self.nsite)
        self.site_quat = [0.0] * (4 * self.nsite)
        for (i, q) in site_plugins.enumerate() {
            self.site_bodyid[i] = q["body"]
            let pos: list[float] = q["pos"]
            let quat: list[float] = q["quat"]
            for k in 0..3 { self.site_pos[3 * i + k] = pos[k] }
            for k in 0..4 { self.site_quat[4 * i + k] = quat[k] }
        }
        self.ntendon = b.tendons.len()
        self.tendon_names = b.tendons.map(|t| t.name)
        let nt = self.ntendon
        var nwrap = 0
        for t in b.tendons { nwrap += if t.spatial { t.wraps.len() } else { t.joints.len() } }
        self.ten_int = [0] * (1 + 3 * nt + 2 * nwrap)
        self.ten_float = [0.0] * (TEN_FLOATS * nt + nwrap)
        self.ten_int[0] = nt
        var w = 0
        for (i, t) in b.tendons.enumerate() {
            let n = if t.spatial { t.wraps.len() } else { t.joints.len() }
            self.ten_int[1 + 3 * i] = w
            self.ten_int[2 + 3 * i] = n
            self.ten_int[3 + 3 * i] = if t.spatial { 1 } else { 0 }
            for k in 0..n {
                let wi = 1 + 3 * nt + 2 * (w + k)
                if t.spatial {
                    let (typ, obj, prm) = t.wraps[k]
                    self.ten_int[wi] = typ
                    self.ten_int[wi + 1] = obj
                    self.ten_float[TEN_FLOATS * nt + w + k] = prm
                } else {
                    self.ten_int[wi] = WRAP_JOINT
                    self.ten_int[wi + 1] = t.joints[k]
                    self.ten_float[TEN_FLOATS * nt + w + k] = t.coefs[k]
                }
            }
            w += n
            let o = TEN_FLOATS * i
            let vals: list[float] = [0.0, 0.0, if t.limited {
                1.0
            } else {
                0.0
            }, t.range[0], t.range[1], t.margin, t.stiffness, t.damping, t.frictionloss, t.springlength[0], t.springlength[1]]
            for k in 0..11 { self.ten_float[o + k] = vals[k] }
            for k in 0..2 { self.ten_float[o + 11 + k] = t.solref_limit[k] }
            for k in 0..5 { self.ten_float[o + 13 + k] = t.solimp_limit[k] }
            for k in 0..2 { self.ten_float[o + 18 + k] = t.solref_friction[k] }
            for k in 0..5 { self.ten_float[o + 20 + k] = t.solimp_friction[k] }
        }
    }

    #: Index of the site called `name`, or -1.
    pub fn site_id(self, name: str) -> int {
        return if self.site_names.contains(name) { self.site_names.index(name) } else { -1 }
    }

    fn _actuators(self, b: Builder) -> void {
        let n = self.nu
        self.actuator_jnt = [0] * n
        self.actuator_ctrllimited = [0] * n
        self.actuator_forcelimited = [0] * n
        self.actuator_gear = [0.0] * n
        self.actuator_ctrlrange = [0.0] * (2 * n)
        self.actuator_forcerange = [0.0] * (2 * n)
        self.actuator_gain = [0.0] * n
        self.actuator_bias = [0.0] * (3 * n)
        for (i, a) in b.actuators.enumerate() {
            self.actuator_jnt[i] = a.joint
            self.actuator_ctrllimited[i] = if a.ctrllimited { 1 } else { 0 }
            self.actuator_forcelimited[i] = if a.forcelimited { 1 } else { 0 }
            self.actuator_gear[i] = a.gear
            for k in 0..2 {
                self.actuator_ctrlrange[2 * i + k] = a.ctrlrange[k]
                self.actuator_forcerange[2 * i + k] = a.forcerange[k]
            }
            self.actuator_gain[i] = a.gain
            for k in 0..3 { self.actuator_bias[3 * i + k] = a.bias[k] }
        }
    }

    #: Index of the body called `name`, or -1.
    pub fn body_id(self, name: str) -> int {
        return if self.body_names.contains(name) { self.body_names.index(name) } else { -1 }
    }

    #: Index of the joint called `name`, or -1.
    pub fn joint_id(self, name: str) -> int {
        return if self.jnt_names.contains(name) { self.jnt_names.index(name) } else { -1 }
    }

    #: Index of the geom called `name`, or -1.
    pub fn geom_id(self, name: str) -> int {
        return if self.geom_names.contains(name) { self.geom_names.index(name) } else { -1 }
    }

    #: Index of the actuator called `name`, or -1.
    pub fn actuator_id(self, name: str) -> int {
        return if self.actuator_names.contains(name) { self.actuator_names.index(name) } else { -1 }
    }

    #: Index of the keyframe called `name`, or -1.
    pub fn key_id(self, name: str) -> int {
        return if self.key_names.contains(name) { self.key_names.index(name) } else { -1 }
    }
}
