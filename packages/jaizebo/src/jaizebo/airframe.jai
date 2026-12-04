#: PX4 gz aircraft (fixed-wing and VTOL) as one rigid body plus rotors, servo joints, lift-drag surfaces, wheels
#: and contact points, with every number read from the model's `model.sdf` and the airframe's `SIM_GZ_*` defaults.
#: The gz systems reproduced here (MulticopterMotorModel, JointPositionController, LiftDrag) are Apache-2.0,
#: Copyright Open Source Robotics Foundation (see packages/jaizebo/NOTICE-GZ).
import std.math as math
import std.os as os
from std.io import read_file
from jairos.sdf import SdfLoader
from jairos.sdf.model import Model, Plugin, Link
from jairos.tf2.math import Vector3, Quaternion, Transform
from std.xml import Element

pub const DT: float = 0.004
pub const GRAVITY: float = 9.8
pub const MAX_ROTORS: int = 8
pub const MAX_SERVOS: int = 8
pub const MAX_SURFACES: int = 8
pub const MAX_WHEELS: int = 4
pub const MAX_POINTS: int = 32

pub const P_MASS: int = 0
pub const P_INERTIA: int = 1
pub const P_G: int = 7
pub const P_DT: int = 8
pub const P_COM: int = 9
pub const P_NROT: int = 12
pub const P_NSRV: int = 13
pub const P_NSURF: int = 14
pub const P_NWHEEL: int = 15
pub const P_NPTS: int = 16
pub const P_MU: int = 17
pub const P_ERP: int = 18
pub const P_MAX_ERV: int = 19
pub const P_WIND: int = 20
pub const P_ITERS: int = 23
pub const P_IINV: int = 24
pub const P_ROTORS: int = 64
pub const ROTOR_STRIDE: int = 24
pub const R_POS: int = 0
pub const R_AXIS: int = 3
pub const R_DIR: int = 6
pub const R_KF: int = 7
pub const R_KM: int = 8
pub const R_CD: int = 9
pub const R_CR: int = 10
pub const R_AUP: int = 11
pub const R_ADN: int = 12
pub const R_WMAX: int = 13
pub const R_SLOW: int = 14
pub const R_IROT: int = 15
pub const R_TILT: int = 16
#: The rotor link's z axis: MulticopterMotorModel applies thrust and the yaw reaction along it, while drag, the
#: spin-up reaction and the gyroscopic momentum follow the joint axis (`R_AXIS`).
pub const R_ZAXIS: int = 17
pub const P_SERVOS: int = P_ROTORS + MAX_ROTORS * ROTOR_STRIDE
pub const SERVO_STRIDE: int = 16
pub const V_AXIS: int = 0
pub const V_LOWER: int = 3
pub const V_UPPER: int = 4
pub const V_DAMP: int = 5
pub const V_INERTIA: int = 6
pub const V_P: int = 7
pub const V_I: int = 8
pub const V_D: int = 9
pub const V_IMAX: int = 10
pub const V_IMIN: int = 11
pub const V_CMDMAX: int = 12
pub const V_CMDMIN: int = 13
pub const V_DRIVEN: int = 14
pub const P_SURFACES: int = P_SERVOS + MAX_SERVOS * SERVO_STRIDE
pub const SURFACE_STRIDE: int = 24
pub const F_CP: int = 0
pub const F_FORWARD: int = 3
pub const F_UPWARD: int = 6
pub const F_A0: int = 9
pub const F_CLA: int = 10
pub const F_CDA: int = 11
pub const F_CMA: int = 12
pub const F_ASTALL: int = 13
pub const F_CLA_STALL: int = 14
pub const F_CDA_STALL: int = 15
pub const F_CMA_STALL: int = 16
pub const F_CM_DELTA: int = 17
pub const F_RHO: int = 18
pub const F_AREA: int = 19
pub const F_SERVO: int = 20
pub const F_RAD_TO_CL: int = 21
pub const F_RADIAL: int = 22
pub const P_WHEELS: int = P_SURFACES + MAX_SURFACES * SURFACE_STRIDE
pub const WHEEL_STRIDE: int = 16
pub const W_CENTER: int = 0
pub const W_AXLE: int = 3
pub const W_RADIUS: int = 6
pub const W_ISPIN: int = 7
pub const W_FRICTION: int = 8
pub const W_MU1: int = 9
pub const W_MU2: int = 10
pub const W_FDIR: int = 11
pub const P_POINTS: int = P_WHEELS + MAX_WHEELS * WHEEL_STRIDE
pub const POINT_STRIDE: int = 4
#: One AdvancedLiftDrag block (gz-sim AdvancedLiftDrag.cc), absent when `P_ADV + A_ON` is 0.
pub const P_ADV: int = P_POINTS + MAX_POINTS * POINT_STRIDE
pub const A_ON: int = 0
pub const A_CP: int = 1
pub const A_FORWARD: int = 4
pub const A_UPWARD: int = 7
pub const A_RHO: int = 10
pub const A_AREA: int = 11
pub const A_AR: int = 12
pub const A_MAC: int = 13
pub const A_EFF: int = 14
pub const A_M: int = 15
pub const A_K1: int = 16
pub const A_K2: int = 17
pub const A_STALL: int = 18
#: CL0, CD0, Cem0, CLa, CYa, Cella, Cema, Cena, CLb, CYb, Cellb, Cemb, Cenb, Cema_stall in this order.
pub const A_COEF: int = 19
#: CDp, CYp, CLp, Cellp, Cemp, Cenp, then the q and r sets in the same order.
pub const A_RATE: int = 33
pub const A_NCTRL: int = 51
#: Per control surface: servo index, direction, CD, CY, CL, Cell, Cem, Cen (per degree).
pub const A_CTRL: int = 52
pub const A_CTRL_STRIDE: int = 8
pub const MAX_ADV_CTRL: int = 6
pub const P_SIZE: int = P_ADV + A_CTRL + MAX_ADV_CTRL * A_CTRL_STRIDE

#: The PX4-Autopilot checkout's gz models and airframes.
pub fn px4_root() -> str {
    return os.env("PX4_ROOT") ?? f"{os.home_dir()}/Developer/forks/PX4-Autopilot"
}

fn _num(p: Plugin, tag: str, fallback: float) -> float {
    let t = p.param(tag)
    if t is null { return fallback }
    return t.to_float() ?? fallback
}

fn _vec(p: Plugin, tag: str, fallback: list[float]) -> list[float] {
    let t = p.param(tag)
    if t is null { return fallback }
    let parts = t.split()
    return [parts[0].to_float() ?? 0.0, parts[1].to_float() ?? 0.0, parts[2].to_float() ?? 0.0]
}

fn _v(v: Vector3) -> list[float] { return [v.x, v.y, v.z] }

fn _unit(v: list[float]) -> list[float] {
    let n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if n == 0.0 { return v }
    return [v[0] / n, v[1] / n, v[2] / n]
}

fn _rot(t: Transform, v: list[float]) -> list[float] {
    return _v(t.rotation.rotate(Vector3(v[0], v[1], v[2])))
}

fn _child_text(e: Element?, path: list[str]) -> str? {
    var cur = e
    for name in path {
        if cur is null { return null }
        cur = cur.find(name)
    }
    if cur is null { return null }
    return cur.text.strip()
}

#: The `param set-default` values of a PX4 airframe script, by name.
pub fn airframe_defaults(autostart: int, name: str) -> dict[str, float] {
    let path = f"{px4_root()}/ROMFS/px4fmu_common/init.d-posix/airframes/{autostart}_gz_{name}"
    let out: dict[str, float] = {}
    for line in read_file(path).split("\n") {
        let words = line.split("#")[0].split()
        if words.len() >= 4 and words[0] == "param" and words[1] == "set-default" {
            let v = words[3].to_float()
            if v is not null { out[words[2]] = v ?? 0.0 }
        }
    }
    return out
}

#: One aircraft: the parameter block the compiled step reads, plus how PX4's HIL channels reach it.
pub class Airframe {
    pub var name: str
    pub var model: Model
    pub var params: list[float]
    #: Rotor index for each gz motor number (`motorNumber`), servo index for each `servo_k` topic.
    pub var rotor_of_motor: dict[int, int]
    pub var servo_of_topic: dict[int, int]
    pub var servo_names: list[str]
    #: Rotor speed range (`SIM_GZ_EC_MIN/MAX`, rad/s) per gz motor and servo angle range (`SIM_GZ_SV_MINA/MAXA`, rad) per servo topic.
    pub var ec_min: list[float]
    pub var ec_max: list[float]
    pub var sv_min: list[float]
    pub var sv_max: list[float]
    #: `base_link` origin in the model frame, and the spawn height of the model pose.
    pub var spawn_z: float
    pub var com: list[float]
    pub var imu_gyro: list[float]
    pub var imu_accel: list[float]
    pub var baro_sigma: float

    pub fn init(self, name: str, autostart: int) {
        self.name = name
        let path = f"{px4_root()}/Tools/simulation/gz/models/{name}/model.sdf"
        let loader = SdfLoader([f"{px4_root()}/Tools/simulation/gz/models"])
        self.model = loader.load(path).model() ?? (throw ValueError(f"{path} has no model"))
        self.params = [0.0] * P_SIZE
        self.rotor_of_motor = {}
        self.servo_of_topic = {}
        self.servo_names = []
        self.spawn_z = self.model.pose.translation.z +
            self.model.pose_in_model("base_link").origin.z
        self.com = [0.0, 0.0, 0.0]
        self.imu_gyro = [0.0, 0.0]
        self.imu_accel = [0.0, 0.0, 0.0, 0.0]
        self.baro_sigma = 0.0
        let d = airframe_defaults(autostart, name)
        self.ec_min = []
        self.ec_max = []
        self.sv_min = []
        self.sv_max = []
        for k in 1..9 {
            self.ec_min.push(d.get(f"SIM_GZ_EC_MIN{k}") ?? 0.0)
            self.ec_max.push(d.get(f"SIM_GZ_EC_MAX{k}") ?? 1000.0)
            self.sv_min.push(math.radians(d.get(f"SIM_GZ_SV_MINA{k}") ?? -45.0))
            self.sv_max.push(math.radians(d.get(f"SIM_GZ_SV_MAXA{k}") ?? 45.0))
        }
        self._build()
    }

    fn _base(self) -> Transform { return self.model.pose_in_model("base_link") }

    #: The pose of frame `name` relative to `base_link`.
    pub fn in_base(self, name: str) -> Transform {
        return self._base().inverse() * self.model.pose_in_model(name)
    }

    fn _driven_joints(self) -> dict[str, Plugin] {
        let out: dict[str, Plugin] = {}
        for p in self.model.plugins {
            if p.filename.contains("joint-position-controller") {
                out[p.param("joint_name") ?? ""] = p
            }
        }
        return out
    }

    fn _build(self) -> void {
        let m = self.model
        let p = self.params
        var mass = 0.0
        var cx = 0.0
        var cy = 0.0
        var cz = 0.0
        for l in m.links {
            let inert = l.inertial
            if inert is null { continue }
            let i = inert
            let t = self.in_base(l.name) * i.pose.transform()
            mass += i.mass
            cx += i.mass * t.origin.x
            cy += i.mass * t.origin.y
            cz += i.mass * t.origin.z
        }
        let c = [cx / mass, cy / mass, cz / mass]
        self.com = c
        var inertia: list[float] = [0.0] * 9
        for l in m.links {
            let inert = l.inertial
            if inert is null { continue }
            let i = inert
            let t = self.in_base(l.name) * i.pose.transform()
            let r = t.rotation.to_matrix()
            let local = [i.ixx, i.ixy, i.ixz, i.ixy, i.iyy, i.iyz, i.ixz, i.iyz, i.izz]
            let dx = t.origin.x - c[0]
            let dy = t.origin.y - c[1]
            let dz = t.origin.z - c[2]
            let dd = [dx, dy, dz]
            for a in 0..3 {
                for b in 0..3 {
                    var s = 0.0
                    for u in 0..3 {
                        for v in 0..3 { s += r[3 * a + u] * local[3 * u + v] * r[3 * b + v] }
                    }
                    let parallel = (if a == b {
                        dx * dx + dy * dy + dz * dz
                    } else {
                        0.0
                    }) - dd[a] * dd[b]
                    inertia[3 * a + b] += s + i.mass * parallel
                }
            }
        }
        p[P_MASS] = mass
        p[P_INERTIA] = inertia[0]
        p[P_INERTIA + 1] = inertia[4]
        p[P_INERTIA + 2] = inertia[8]
        p[P_INERTIA + 3] = inertia[1]
        p[P_INERTIA + 4] = inertia[2]
        p[P_INERTIA + 5] = inertia[5]
        let inv = _inverse3(inertia)
        for k in 0..9 { p[P_IINV + k] = inv[k] }
        p[P_G] = GRAVITY
        p[P_DT] = DT
        for k in 0..3 { p[P_COM + k] = c[k] }
        p[P_MU] = 1.0
        p[P_ERP] = 0.01
        p[P_MAX_ERV] = 0.001
        p[P_ITERS] = 24.0
        let driven = self._driven_joints()
        var servo_joints: list[str] = []
        for (name, _pl) in driven.items() { servo_joints.push(name) }
        for pl in m.plugins {
            if pl.filename.contains("advanced-lift-drag") {
                for cs in pl.element.find_all("control_surface") {
                    let j = _child_text(cs, ["name"]) ?? ""
                    if j != "" and not servo_joints.contains(j) { servo_joints.push(j) }
                }
            } elif pl.filename.contains("lift-drag") {
                let j = pl.param("control_joint_name") ?? ""
                if j != "" and not servo_joints.contains(j) { servo_joints.push(j) }
            }
        }
        servo_joints = servo_joints.sorted()
        for (k, jn) in servo_joints.enumerate() { self._servo(k, jn, driven.get(jn)) }
        p[P_NSRV] = float(servo_joints.len())
        self.servo_names = servo_joints
        var nrot = 0
        var nsurf = 0
        for pl in m.plugins {
            if pl.filename.contains("multicopter-motor-model") {
                self._rotor(nrot, pl, servo_joints)
                nrot += 1
            } elif pl.filename.contains("advanced-lift-drag") {
                self._advanced(pl, servo_joints)
            } elif pl.filename.contains("lift-drag") {
                self._surface(nsurf, pl, servo_joints)
                nsurf += 1
            }
        }
        p[P_NROT] = float(nrot)
        p[P_NSURF] = float(nsurf)
        var nwheel = 0
        var npts = 0
        let rotor_links: list[str] = []
        for pl in m.plugins {
            if pl.filename.contains("multicopter-motor-model") {
                rotor_links.push(pl.param("linkName") ?? "")
            }
        }
        for j in m.joints {
            if j.kind != "revolute" or servo_joints.contains(j.name) { continue }
            let child = m.link(j.child) ?? (throw ValueError(f"joint {j.name} has no child link"))
            if rotor_links.contains(child.name) { continue }
            for col in child.collisions {
                let g = col.geometry
                if g is not null and (g ?? (throw ValueError("unreachable"))).kind == "cylinder" {
                    self._wheel(
                        nwheel,
                        j.name,
                        child,
                        col.element,
                        (g ?? (throw ValueError("unreachable"))).radius
                    )
                    nwheel += 1
                }
            }
        }
        p[P_NWHEEL] = float(nwheel)
        let base = m.link("base_link") ?? (throw ValueError("no base_link"))
        for col in base.collisions {
            let g = col.geometry
            if g is null { continue }
            let geo = g ?? (throw ValueError("unreachable"))
            if geo.kind != "box" { continue }
            let t = self.in_base("base_link") * col.pose.transform()
            for corner in 0..8 {
                let h = [(if corner & 1 != 0 {
                    0.5
                } else {
                    -0.5
                }) * geo.size[0], (if corner & 2 != 0 {
                    0.5
                } else {
                    -0.5
                }) * geo.size[1], (if corner & 4 != 0 {
                    0.5
                } else {
                    -0.5
                }) * geo.size[2]]
                let q = _v(t.rotation.rotate(Vector3(h[0], h[1], h[2])))
                let o = P_POINTS + POINT_STRIDE * npts
                p[o] = t.origin.x + q[0] - c[0]
                p[o + 1] = t.origin.y + q[1] - c[1]
                p[o + 2] = t.origin.z + q[2] - c[2]
                p[o + 3] = _surface_mu(col.element, "mu")
                npts += 1
            }
        }
        p[P_NPTS] = float(npts)
        for s in base.sensors {
            if s.kind == "imu" {
                self.imu_gyro = _noise(s.element, ["imu", "angular_velocity", "x", "noise"])
                self.imu_accel = _noise(s.element, ["imu", "linear_acceleration", "x", "noise"]) +
                    _noise(s.element, ["imu", "linear_acceleration", "z", "noise"])
            } elif s.kind == "air_pressure" {
                self.baro_sigma = _noise(s.element, ["air_pressure", "pressure", "noise"])[0]
            }
        }
    }

    fn _servo(self, k: int, joint: str, pl: Plugin?) -> void {
        let m = self.model
        let p = self.params
        let o = P_SERVOS + SERVO_STRIDE * k
        let j = m.joint(joint) ?? (throw ValueError(f"no joint {joint}"))
        let jt = self.in_base(joint)
        let axis = _rot(jt, m.joint_axis(joint))
        for a in 0..3 { p[o + V_AXIS + a] = axis[a] }
        let ax = j.axis ?? (throw ValueError(f"joint {joint} has no axis"))
        p[o + V_LOWER] = ax.lower
        p[o + V_UPPER] = ax.upper
        p[o + V_DAMP] = ax.damping
        let child = m.link(j.child) ?? (throw ValueError(f"no link {j.child}"))
        p[o + V_INERTIA] = _axis_inertia(self, child, jt, axis)
        if pl is null {
            p[o + V_DRIVEN] = 0.0
            return
        }
        let c = pl
        p[o + V_DRIVEN] = 1.0
        p[o + V_P] = _num(c, "p_gain", 1.0)
        p[o + V_I] = _num(c, "i_gain", 0.1)
        p[o + V_D] = _num(c, "d_gain", 0.01)
        p[o + V_IMAX] = _num(c, "i_max", 1.0)
        p[o + V_IMIN] = _num(c, "i_min", -1.0)
        p[o + V_CMDMAX] = _num(c, "cmd_max", 1000.0)
        p[o + V_CMDMIN] = _num(c, "cmd_min", -1000.0)
        let topic = c.param("sub_topic") ?? ""
        if topic.starts_with("servo_") {
            self.servo_of_topic[topic[6:].to_int() ?? -1] = k
        }
    }

    fn _rotor(self, k: int, pl: Plugin, servos: list[str]) -> void {
        let m = self.model
        let p = self.params
        let o = P_ROTORS + ROTOR_STRIDE * k
        let joint = pl.param("jointName") ?? ""
        let link = pl.param("linkName") ?? ""
        let lt = self.in_base(link)
        let axis = _rot(self.in_base(joint), m.joint_axis(joint))
        p[o + R_POS] = lt.origin.x - self.com[0]
        p[o + R_POS + 1] = lt.origin.y - self.com[1]
        p[o + R_POS + 2] = lt.origin.z - self.com[2]
        for a in 0..3 { p[o + R_AXIS + a] = axis[a] }
        p[o + R_DIR] = if (pl.param("turningDirection") ?? "ccw") == "cw" { -1.0 } else { 1.0 }
        p[o + R_KF] = _num(pl, "motorConstant", 8.54858e-06)
        p[o + R_KM] = _num(pl, "momentConstant", 0.016)
        p[o + R_CD] = _num(pl, "rotorDragCoefficient", 1e-4)
        p[o + R_CR] = _num(pl, "rollingMomentCoefficient", 1e-6)
        p[o + R_AUP] = math.exp(-DT / _num(pl, "timeConstantUp", 1.0 / 80.0))
        p[o + R_ADN] = math.exp(-DT / _num(pl, "timeConstantDown", 1.0 / 40.0))
        p[o + R_WMAX] = _num(pl, "maxRotVelocity", 838.0)
        p[o + R_SLOW] = _num(pl, "rotorVelocitySlowdownSim", 10.0)
        let child = m.link(link) ?? (throw ValueError(f"no link {link}"))
        p[o + R_IROT] = _axis_inertia(self, child, lt, axis)
        p[o + R_TILT] = -1.0
        let z = _rot(lt, [0.0, 0.0, 1.0])
        for a in 0..3 { p[o + R_ZAXIS + a] = z[a] }
        self.rotor_of_motor[int(_num(pl, "motorNumber", float(k)))] = k
    }

    fn _surface(self, k: int, pl: Plugin, servos: list[str]) -> void {
        let p = self.params
        let o = P_SURFACES + SURFACE_STRIDE * k
        let link = pl.param("link_name") ?? "base_link"
        if link != "base_link" {
            throw ValueError(f"lift-drag on link {link} is not supported yet")
        }
        let cp = _vec(pl, "cp", [0.0, 0.0, 0.0])
        let fw = _vec(pl, "forward", [1.0, 0.0, 0.0])
        let up = _vec(pl, "upward", [0.0, 0.0, 1.0])
        for a in 0..3 {
            p[o + F_CP + a] = cp[a]
            p[o + F_FORWARD + a] = fw[a]
            p[o + F_UPWARD + a] = up[a]
        }
        p[o + F_A0] = _num(pl, "a0", 0.0)
        p[o + F_CLA] = _num(pl, "cla", 1.0)
        p[o + F_CDA] = _num(pl, "cda", 0.01)
        p[o + F_CMA] = _num(pl, "cma", 0.0)
        p[o + F_ASTALL] = _num(pl, "alpha_stall", math.PI / 2.0)
        p[o + F_CLA_STALL] = _num(pl, "cla_stall", 0.0)
        p[o + F_CDA_STALL] = _num(pl, "cda_stall", 1.0)
        p[o + F_CMA_STALL] = _num(pl, "cma_stall", 0.0)
        p[o + F_CM_DELTA] = _num(pl, "cm_delta", 0.0)
        p[o + F_RHO] = _num(pl, "air_density", 1.2041)
        p[o + F_AREA] = _num(pl, "area", 1.0)
        let j = pl.param("control_joint_name") ?? ""
        p[o + F_SERVO] = float(if servos.contains(j) { servos.index(j) } else { -1 })
        p[o + F_RAD_TO_CL] = _num(pl, "control_joint_rad_to_cl", 4.0)
        p[o + F_RADIAL] = if (pl.param("radial_symmetry") ?? "false") == "true" { 1.0 } else { 0.0 }
    }

    fn _advanced(self, pl: Plugin, servos: list[str]) -> void {
        let p = self.params
        let o = P_ADV
        let link = pl.param("link_name") ?? "base_link"
        if link != "base_link" {
            throw ValueError(f"advanced lift-drag on link {link} is not supported yet")
        }
        if p[o + A_ON] > 0.5 {
            throw ValueError("only one advanced lift-drag per model is supported")
        }
        p[o + A_ON] = 1.0
        let cp = _vec(pl, "cp", [0.0, 0.0, 0.0])
        let fw = _unit(_vec(pl, "forward", [1.0, 0.0, 0.0]))
        let up = _unit(_vec(pl, "upward", [0.0, 0.0, 1.0]))
        for a in 0..3 {
            p[o + A_CP + a] = cp[a]
            p[o + A_FORWARD + a] = fw[a]
            p[o + A_UPWARD + a] = up[a]
        }
        p[o + A_RHO] = _num(pl, "air_density", 1.2041)
        let area = _num(pl, "area", 1.0)
        let ar = _num(pl, "AR", 0.0)
        p[o + A_AREA] = area
        p[o + A_AR] = ar
        var mac = _num(pl, "mac", 0.0)
        if math.fabs(mac) <= 1e-9 { mac = area / math.sqrt(area * ar) }
        p[o + A_MAC] = mac
        p[o + A_EFF] = _num(pl, "eff", 0.0)
        p[o + A_M] = 15.0
        p[o + A_K1] = -0.224
        p[o + A_K2] = -0.115
        p[o + A_STALL] = _num(pl, "alpha_stall", math.PI / 2.0)
        let names = [
            "CL0",
            "CD0",
            "Cem0",
            "CLa",
            "CYa",
            "Cella",
            "Cema",
            "Cena",
            "CLb",
            "CYb",
            "Cellb",
            "Cemb",
            "Cenb",
            "Cema_stall",
        ]
        for (k, n) in names.enumerate() { p[o + A_COEF + k] = _num(pl, n, 0.0) }
        let rates = [
            "CDp",
            "CYp",
            "CLp",
            "Cellp",
            "Cemp",
            "Cenp",
            "CDq",
            "CYq",
            "CLq",
            "Cellq",
            "Cemq",
            "Cenq",
            "CDr",
            "CYr",
            "CLr",
            "Cellr",
            "Cemr",
            "Cenr",
        ]
        for (k, n) in rates.enumerate() { p[o + A_RATE + k] = _num(pl, n, 0.0) }
        let surfaces = pl.element.find_all("control_surface")
        if surfaces.len() > MAX_ADV_CTRL {
            throw ValueError("too many advanced lift-drag control surfaces")
        }
        p[o + A_NCTRL] = float(surfaces.len())
        for (k, cs) in surfaces.enumerate() {
            let c = o + A_CTRL + A_CTRL_STRIDE * k
            let j = _child_text(cs, ["name"]) ?? ""
            p[c] = float(if servos.contains(j) { servos.index(j) } else { -1 })
            let fields = [
                "direction",
                "CD_ctrl",
                "CY_ctrl",
                "CL_ctrl",
                "Cell_ctrl",
                "Cem_ctrl",
                "Cen_ctrl",
            ]
            for (f, n) in fields.enumerate() {
                p[c + 1 + f] = (_child_text(cs, [n]) ?? "0").to_float() ?? 0.0
            }
        }
    }

    fn _wheel(self, k: int, joint: str, child: Link, col: Element, radius: float) -> void {
        let m = self.model
        let p = self.params
        let o = P_WHEELS + WHEEL_STRIDE * k
        let lt = self.in_base(child.name)
        let axle = _rot(self.in_base(joint), m.joint_axis(joint))
        p[o + W_CENTER] = lt.origin.x - self.com[0]
        p[o + W_CENTER + 1] = lt.origin.y - self.com[1]
        p[o + W_CENTER + 2] = lt.origin.z - self.com[2]
        for a in 0..3 { p[o + W_AXLE + a] = axle[a] }
        p[o + W_RADIUS] = radius
        p[o + W_ISPIN] = _axis_inertia(self, child, lt, axle)
        let j = m.joint(joint) ?? (throw ValueError(f"no joint {joint}"))
        p[o + W_FRICTION] = (j.axis ?? (throw ValueError("no axis"))).friction
        p[o + W_MU1] = min(_surface_mu(col, "mu"), 1.0)
        p[o + W_MU2] = min(_surface_mu(col, "mu2"), 1.0)
        let fdir = _child_text(col, ["surface", "friction", "ode", "fdir1"])
        var along_axle = 0.0
        if fdir is not null {
            let parts = fdir.split()
            let local = [
                parts[0].to_float() ?? 0.0,
                parts[1].to_float() ?? 0.0,
                parts[2].to_float() ?? 0.0,
            ]
            let colpose = _collision_pose(child, col)
            let world = _rot(lt * colpose, local)
            along_axle = math.fabs(world[0] * axle[0] + world[1] * axle[1] + world[2] * axle[2])
        }
        p[o + W_FDIR] = along_axle
    }
}

fn _collision_pose(l: Link, e: Element) -> Transform {
    for c in l.collisions {
        if c.element == e { return c.pose.transform() }
    }
    return Transform()
}

fn _surface_mu(col: Element, which: str) -> float {
    let t = _child_text(col, ["surface", "friction", "ode", which])
    if t is null { return 1.0 }
    return t.to_float() ?? 1.0
}

fn _noise(e: Element, path: list[str]) -> list[float] {
    let sd = _child_text(e, path + ["stddev"])
    let bias = _child_text(e, path + ["dynamic_bias_stddev"])
    let tau = _child_text(e, path + ["dynamic_bias_correlation_time"])
    return [
        (sd ?? "0").to_float() ?? 0.0,
        (bias ?? "0").to_float() ?? 0.0,
        (tau ?? "0").to_float() ?? 0.0,
    ]
}

fn _axis_inertia(a: Airframe, l: Link, link_pose: Transform, axis: list[float]) -> float {
    let inert = l.inertial
    if inert is null { return 0.0 }
    let i = inert
    let t = link_pose * i.pose.transform()
    let r = t.rotation.to_matrix()
    let local = [i.ixx, i.ixy, i.ixz, i.ixy, i.iyy, i.iyz, i.ixz, i.iyz, i.izz]
    var s = 0.0
    for u in 0..3 {
        for v in 0..3 {
            var w = 0.0
            for x in 0..3 {
                for y in 0..3 { w += r[3 * u + x] * local[3 * x + y] * r[3 * v + y] }
            }
            s += axis[u] * w * axis[v]
        }
    }
    let d = [
        t.origin.x - link_pose.origin.x,
        t.origin.y - link_pose.origin.y,
        t.origin.z - link_pose.origin.z,
    ]
    let along = d[0] * axis[0] + d[1] * axis[1] + d[2] * axis[2]
    let perp2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2] - along * along
    return s + i.mass * perp2
}

fn _inverse3(m: list[float]) -> list[float] {
    let a = m[0]
    let b = m[1]
    let c = m[2]
    let d = m[3]
    let e = m[4]
    let f = m[5]
    let g = m[6]
    let h = m[7]
    let i = m[8]
    let det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    return [
        (e * i - f * h) / det,
        (c * h - b * i) / det,
        (b * f - c * e) / det,
        (f * g - d * i) / det,
        (a * i - c * g) / det,
        (c * d - a * f) / det,
        (d * h - e * g) / det,
        (b * g - a * h) / det,
        (a * e - b * d) / det,
    ]
}
