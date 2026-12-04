#: Robot sensors on a `World`, each fixed to a body at an offset pose and sampled at its own rate in sim time:
#: RGB/depth/segmentation cameras and GPU lidar (std.render), IMU, contact, force-torque, joint state and odometry.
from std.linalg import quat, transform, vec3
from std.random import Random
from std.render import BASIC, CameraSensor, Intrinsics, Lidar, has_raytracing, is_available
from std.xml import Element
import std.math as math
import .phys.kernels as k
from .phys.multibody import JNT_FREE, JNT_HINGE, JNT_SLIDE, mat_to_quat, quat_to_mat
from .phys.world import World
from .scene_sync import SceneSync

fn _qmul(a: list[float], b: list[float]) -> list[float] {
    return [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

fn _mv(m: list[float], v: list[float]) -> list[float] {
    return [
        m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
        m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
        m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
    ]
}

fn _mtv(m: list[float], v: list[float]) -> list[float] {
    return [
        m[0] * v[0] + m[3] * v[1] + m[6] * v[2],
        m[1] * v[0] + m[4] * v[1] + m[7] * v[2],
        m[2] * v[0] + m[5] * v[1] + m[8] * v[2],
    ]
}

fn _cross(a: list[float], b: list[float]) -> list[float] {
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

#: The rotation (w, x, y, z) taking an MJCF camera frame (looking along -Z, Y up) to std.render's (X forward, Z up).
pub let MJCF_CAMERA_TO_RENDER: list[float] = mat_to_quat(
    [0.0, -1.0, 0.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0]
)

#: The body index of `b`, given as an index or a body name.
pub fn body_index(w: World, b: any) -> int {
    if b is int { return b }
    let i = w.model.body_id(b)
    if i < 0 { throw ValueError(f"no body named {b}") }
    return i
}

#: Base of every sensor: the body it rides on, its pose in that body (`quat` is w, x, y, z), its rate in Hz of
#: sim time (0 samples on every `RobotSensors.update`), and the time and count of its last sample.
pub class Sensor {
    pub var kind: str
    pub var name: str
    pub var body: int
    pub var pos: list[float]
    pub var quat: list[float]
    pub var rate: float
    pub var topic: str
    pub var frame_id: str
    pub var stamp: float
    pub var count: int
    pub var gpu: bool
    pub var dynamics: bool
    var _next: float

    #: A sensor on `body` at `pos`/`quat` in it, sampled at `rate` Hz of sim time.
    pub fn init(
        self,
        kind: str,
        name: str,
        body: int,
        pos: list[float],
        quat: list[float],
        rate: float
    ) {
        self.kind = kind
        self.name = name
        self.body = body
        self.pos = pos
        self.quat = quat
        self.rate = rate
        self.topic = name
        self.frame_id = name
        self.stamp = 0.0
        self.count = 0
        self.gpu = false
        self.dynamics = false
        self._next = 0.0
    }

    #: Whether a sample is due at sim time `t` (time going backwards, after a reset, restarts the schedule).
    pub fn due(self, t: float) -> bool {
        if t < self.stamp { self.restart() }
        return self.rate <= 0.0 or t >= self._next - 1e-9
    }

    #: Record a sample taken at `t` and schedule the next one.
    pub fn mark(self, t: float) -> void {
        self.stamp = t
        self.count += 1
        if self.rate > 0.0 {
            self._next += 1.0 / self.rate
            if self._next <= t { self._next = t + 1.0 / self.rate }
        }
    }

    #: Forget the sample schedule (after a world reset).
    pub fn restart(self) -> void { self._next = 0.0 }

    #: The sensor frame in the world for the world's current body frames: position and row-major rotation.
    pub fn world_pose(self, w: World) -> (list[float], list[float]) {
        let b = self.body
        let r = w.xmat[9 * b:9 * b + 9]
        let off = _mv(r, self.pos)
        let p: list[float] = [
            w.xpos[3 * b] + off[0],
            w.xpos[3 * b + 1] + off[1],
            w.xpos[3 * b + 2] + off[2],
        ]
        return (p, quat_to_mat(self.world_quat(w)))
    }

    #: The sensor orientation in the world (w, x, y, z).
    pub fn world_quat(self, w: World) -> list[float] {
        let b = self.body
        return _qmul(w.xquat[4 * b:4 * b + 4], self.quat)
    }

    #: The sensor pose as a std.render `transform`.
    pub fn render_pose(self, w: World) -> transform {
        let (p, _r) = self.world_pose(w)
        let q = self.world_quat(w)
        return transform(quat(q[1], q[2], q[3], q[0]), vec3(p[0], p[1], p[2]))
    }

    #: Take a sample of `w` (frames synced, and contacts and `qacc` recomputed for the current state when `dynamics`);
    #: `scene` is posed for GPU sensors. Returns whether it produced one.
    pub fn sample(self, w: World, scene: SceneSync?) -> bool { return false }
}

#: A pinhole camera producing RGB (`rgb()`, packed RGBA8), depth along the optical axis in meters (`depth()`) and
#: segmentation (`instances()` holds body + 1 per pixel, `classes()` root body + 1), X forward and Z up.
pub class Camera extends Sensor {
    pub let intrinsics: Intrinsics
    pub let want_rgb: bool
    pub let want_depth: bool
    pub let want_segmentation: bool
    pub var sensor: CameraSensor?

    #: A sensor on `body` at `pos`/`quat` in it, sampled at `rate` Hz of sim time; `mode` `RASTER` or
    #: `PATHTRACE` makes the color image photoreal (`spp` frames or samples per image).
    pub fn init(
        self,
        name: str,
        body: int,
        pos: list[float],
        quat: list[float],
        intrinsics: Intrinsics,
        rgb: bool = true,
        depth: bool = false,
        segmentation: bool = false,
        rate: float = 30.0,
        near: float = 0.05,
        far: float = 100.0,
        mode: int = BASIC,
        spp: int = 8
    ) {
        super.init("camera", name, body, pos, quat, rate)
        self.gpu = true
        self.intrinsics = intrinsics
        self.want_rgb = rgb
        self.want_depth = depth
        self.want_segmentation = segmentation
        self.sensor = if is_available() {
            CameraSensor(
                intrinsics,
                rgb: rgb,
                depth: depth,
                segmentation: segmentation,
                near: near,
                far: far,
                mode: mode,
                spp: spp
            )
        } else {
            null
        }
    }

    #: Take one sample of `w`.
    pub fn sample(self, w: World, scene: SceneSync?) -> bool {
        let cam = self.sensor
        if cam is null or scene is null { return false }
        cam.render(scene.scene, self.render_pose(w))
        return true
    }

    #: The color image (packed RGBA8, row-major).
    pub fn rgb(self) -> any { return (self.sensor ?? (throw RuntimeError("no GPU"))).rgb() }

    #: The depth image in meters.
    pub fn depth(self) -> any { return (self.sensor ?? (throw RuntimeError("no GPU"))).depth() }

    #: Per-pixel body instance ids (body + 1, 0 for background).
    pub fn instances(self) -> any {
        return (self.sensor ?? (throw RuntimeError("no GPU"))).instances()
    }

    #: Per-pixel class ids (root body + 1).
    pub fn classes(self) -> any { return (self.sensor ?? (throw RuntimeError("no GPU"))).classes() }
}

#: A ray-traced lidar: one channel is a 2D scanner (LaserScan), more channels a 3D one (PointCloud2).
#: `lidar.ranges` holds `channels * samples` ranges and `lidar.points` x, y, z, intensity in the sensor frame.
pub class GpuLidar extends Sensor {
    pub var lidar: Lidar?
    pub let channels: int
    pub let samples: int

    #: A sensor on `body` at `pos`/`quat` in it, sampled at `rate` Hz of sim time.
    pub fn init(
        self,
        name: str,
        body: int,
        pos: list[float],
        quat: list[float],
        channels: int = 1,
        samples: int = 360,
        h_min: float = -math.PI,
        h_max: float = math.PI,
        v_min: float = 0.0,
        v_max: float = 0.0,
        range_min: float = 0.1,
        range_max: float = 30.0,
        noise: float = 0.0,
        seed: int = 1,
        rate: float = 10.0
    ) {
        super.init("lidar", name, body, pos, quat, rate)
        self.gpu = true
        self.channels = channels
        self.samples = samples
        self.lidar = if is_available() and has_raytracing() {
            Lidar(channels, samples, v_min, v_max, h_min, h_max, range_min, range_max, noise, seed, with_points: true)
        } else {
            null
        }
    }

    #: Take one sample of `w`.
    pub fn sample(self, w: World, scene: SceneSync?) -> bool {
        let l = self.lidar
        if l is null or scene is null { return false }
        l.scan(scene.scene, self.render_pose(w))
        return true
    }

    #: Whether this is a 2D (single channel) scanner.
    pub fn planar(self) -> bool { return self.channels == 1 }
}

#: An IMU: `orientation` (w, x, y, z) in the world, `angular_velocity` and `linear_acceleration` in the sensor frame.
#: Acceleration is the finite difference of the sensor point's world velocity between samples, minus gravity, so a
#: body at rest reads +9.81 along its up axis. Optional Gaussian noise (standard deviations) is seeded.
pub class Imu extends Sensor {
    pub var orientation: list[float]
    pub var angular_velocity: list[float]
    pub var linear_acceleration: list[float]
    pub var gyro_noise: float
    pub var accel_noise: float
    var _rng: Random
    var _v: list[float]?
    var _t: float
    var _a: list[float]

    #: A sensor on `body` at `pos`/`quat` in it, sampled at `rate` Hz of sim time.
    pub fn init(
        self,
        name: str,
        body: int,
        pos: list[float] = [0.0, 0.0, 0.0],
        quat: list[float] = [1.0, 0.0, 0.0, 0.0],
        rate: float = 100.0,
        gyro_noise: float = 0.0,
        accel_noise: float = 0.0,
        seed: int = 1
    ) {
        super.init("imu", name, body, pos, quat, rate)
        self.orientation = [1.0, 0.0, 0.0, 0.0]
        self.angular_velocity = [0.0, 0.0, 0.0]
        self.linear_acceleration = [0.0, 0.0, 0.0]
        self.gyro_noise = gyro_noise
        self.accel_noise = accel_noise
        self._rng = Random.with_seed(seed)
        self._v = null
        self._t = 0.0
        self._a = [0.0, 0.0, 0.0]
    }

    #: Forget the sample schedule and the velocity history.
    pub fn restart(self) -> void {
        super.restart()
        self._v = null
    }

    #: Take one sample of `w`.
    pub fn sample(self, w: World, scene: SceneSync?) -> bool {
        let (p, r) = self.world_pose(w)
        let vel = w.point_velocity(self.body, p)
        let lin: list[float] = [vel[3], vel[4], vel[5]]
        let prev = self._v
        if prev is not null and w.time > self._t {
            let dt = w.time - self._t
            self._a = [(lin[0] - prev[0]) / dt, (lin[1] - prev[1]) / dt, (lin[2] - prev[2]) / dt]
        }
        self._v = lin
        self._t = w.time
        let g = w.opt_gravity
        let f = _mtv(r, [self._a[0] - g[1], self._a[1] - g[2], self._a[2] - g[3]])
        let om = _mtv(r, [vel[0], vel[1], vel[2]])
        for i in 0..3 {
            if self.accel_noise > 0.0 { f[i] += self._rng.gauss(0.0, self.accel_noise) }
            if self.gyro_noise > 0.0 { om[i] += self._rng.gauss(0.0, self.gyro_noise) }
        }
        self.linear_acceleration = f
        self.angular_velocity = om
        self.orientation = self.world_quat(w)
        return true
    }
}

#: One contact touching a contact sensor's body: the other body and geom, the point, the normal pointing into the
#: sensor body, penetration depth, and the contact force on the sensor body in the world frame.
pub class ContactPoint {
    pub let geom: int
    pub let other_geom: int
    pub let other_body: int
    pub let pos: list[float]
    pub let normal: list[float]
    pub let depth: float
    pub let force: list[float]

    #: A contact as `RobotSensors` reports it.
    pub fn init(
        self,
        geom: int,
        other_geom: int,
        other_body: int,
        pos: list[float],
        normal: list[float],
        depth: float,
        force: list[float]
    ) {
        self.geom = geom
        self.other_geom = other_geom
        self.other_body = other_body
        self.pos = pos
        self.normal = normal
        self.depth = depth
        self.force = force
    }
}

#: Contacts touching a body with their forces (`World.contact_force`, for the current state), and their sum.
pub class ContactSensor extends Sensor {
    pub var contacts: list[ContactPoint]
    pub var total_force: list[float]

    #: A sensor on `body`, sampled at `rate` Hz of sim time.
    pub fn init(self, name: str, body: int, rate: float = 100.0) {
        super.init("contact", name, body, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], rate)
        self.dynamics = true
        self.contacts = []
        self.total_force = [0.0, 0.0, 0.0]
    }

    #: Take one sample of `w`.
    pub fn sample(self, w: World, scene: SceneSync?) -> bool {
        let m = w.model
        var out: list[ContactPoint] = []
        var total: list[float] = [0.0, 0.0, 0.0]
        for c in 0..w.ncon {
            let (g1, g2, dist, pos, frame) = w.contact(c)
            let b1 = m.geom_bodyid[g1]
            let b2 = m.geom_bodyid[g2]
            if b1 != self.body and b2 != self.body { continue }
            let mine = b2 == self.body
            let s = if mine { 1.0 } else { -1.0 }
            let fc = w.contact_force(c)
            var f: list[float] = [0.0, 0.0, 0.0]
            for i in 0..3 {
                f[i] = s * (fc[0] * frame[i] + fc[1] * frame[3 + i] + fc[2] * frame[6 + i])
            }
            let n: list[float] = [s * frame[0], s * frame[1], s * frame[2]]
            for i in 0..3 { total[i] += f[i] }
            out.push(ContactPoint(if mine {
                g2
            } else {
                g1
            }, if mine {
                g1
            } else {
                g2
            }, if mine {
                b1
            } else {
                b2
            }, pos, n, -dist, f))
        }
        self.contacts = out
        self.total_force = total
        return true
    }
}

#: The wrench a joint transmits from its parent to its child body, at the joint anchor in the child body frame.
#: Method: `World.forward` at the current state, then inverse dynamics of the child subtree (recursive Newton-Euler
#: with that `qacc`, gravity included) minus the contact wrenches on the subtree, as MuJoCo's `cfrc_int`. Actuation
#: on the joint is part of the transmitted wrench; `qfrc_applied` on the subtree is not subtracted.
pub class ForceTorque extends Sensor {
    pub let joint: int
    pub var force: list[float]
    pub var torque: list[float]
    var _cvel: list[float]
    var _cdof_dot: list[float]
    var _cacc: list[float]
    var _cfrc: list[float]
    var _out: list[float]

    #: A force-torque sensor at joint index `joint` of `w`.
    pub fn init(self, name: str, w: World, joint: int, rate: float = 100.0) {
        let m = w.model
        super.init(
            "force_torque",
            name,
            m.jnt_bodyid[joint],
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            rate
        )
        self.dynamics = true
        self.joint = joint
        self.force = [0.0, 0.0, 0.0]
        self.torque = [0.0, 0.0, 0.0]
        self._cvel = [0.0] * (6 * m.nbody)
        self._cdof_dot = [0.0] * (6 * max(1, m.nv))
        self._cacc = [0.0] * (6 * m.nbody)
        self._cfrc = [0.0] * (6 * m.nbody)
        self._out = [0.0] * max(1, m.nv)
    }

    fn _in_subtree(self, w: World, b: int) -> bool {
        var x = b
        while x > 0 {
            if x == self.body { return true }
            x = w.model.body_parent[x]
        }
        return false
    }

    #: Take one sample of `w`.
    pub fn sample(self, w: World, scene: SceneSync?) -> bool {
        let m = w.model
        let b = self.body
        k.com_vel(
            m.nbody,
            m.body_parent,
            m.body_jntadr,
            m.body_jntnum,
            m.jnt_type,
            m.jnt_dofadr,
            w.qvel,
            w.cdof,
            self._cvel,
            self._cdof_dot
        )
        k.rne(
            m.nbody,
            m.nv,
            m.body_parent,
            m.body_dofadr,
            m.body_dofnum,
            m.dof_bodyid,
            w.opt_gravity,
            w.qvel,
            w.qacc,
            true,
            w.cinert,
            w.cdof,
            self._cdof_dot,
            self._cvel,
            self._cacc,
            self._cfrc,
            self._out
        )
        let r = m.body_rootid[b]
        let c: list[float] = [
            w.subtree_com[3 * r],
            w.subtree_com[3 * r + 1],
            w.subtree_com[3 * r + 2],
        ]
        var tq: list[float] = [self._cfrc[6 * b], self._cfrc[6 * b + 1], self._cfrc[6 * b + 2]]
        var f: list[float] = [self._cfrc[6 * b + 3], self._cfrc[6 * b + 4], self._cfrc[6 * b + 5]]
        for ci in 0..w.ncon {
            let (g1, g2, _d, pos, frame) = w.contact(ci)
            let in1 = self._in_subtree(w, m.geom_bodyid[g1])
            let in2 = self._in_subtree(w, m.geom_bodyid[g2])
            if in1 == in2 { continue }
            let s = if in2 { 1.0 } else { -1.0 }
            let fc = w.contact_force(ci)
            var fe: list[float] = [0.0, 0.0, 0.0]
            for i in 0..3 {
                fe[i] = s * (fc[0] * frame[i] + fc[1] * frame[3 + i] + fc[2] * frame[6 + i])
            }
            let arm = _cross([pos[0] - c[0], pos[1] - c[1], pos[2] - c[2]], fe)
            for i in 0..3 {
                f[i] -= fe[i]
                tq[i] -= arm[i]
            }
        }
        let j = self.joint
        let a: list[float] = [
            w.xanchor[3 * j] - c[0],
            w.xanchor[3 * j + 1] - c[1],
            w.xanchor[3 * j + 2] - c[2],
        ]
        let shift = _cross(a, f)
        let rot = w.xmat[9 * b:9 * b + 9]
        self.force = _mtv(rot, f)
        self.torque = _mtv(rot, [tq[0] - shift[0], tq[1] - shift[1], tq[2] - shift[2]])
        return true
    }
}

#: Positions, velocities and efforts (`qfrc_actuator`) of the hinge and slide joints, in model order.
pub class JointStateSensor extends Sensor {
    pub var joints: list[int]
    pub var names: list[str]
    pub var position: list[float]
    pub var velocity: list[float]
    pub var effort: list[float]

    #: Joint state of every hinge and slide joint of `w`.
    pub fn init(self, w: World, name: str = "joint_states", rate: float = 50.0) {
        super.init("joint_state", name, 0, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], rate)
        let m = w.model
        self.joints = []
        self.names = []
        for j in 0..m.njnt {
            if m.jnt_type[j] == JNT_HINGE or m.jnt_type[j] == JNT_SLIDE {
                self.joints.push(j)
                self.names.push(if m.jnt_names[j] != "" { m.jnt_names[j] } else { f"joint_{j}" })
            }
        }
        self.position = []
        self.velocity = []
        self.effort = []
    }

    #: Take one sample of `w`.
    pub fn sample(self, w: World, scene: SceneSync?) -> bool {
        let m = w.model
        self.position = self.joints.map(|j| w.qpos[m.jnt_qposadr[j]])
        self.velocity = self.joints.map(|j| w.qvel[m.jnt_dofadr[j]])
        self.effort = self.joints.map(|j| w.qfrc_actuator[m.jnt_dofadr[j]])
        return true
    }
}

#: Pose of a body in the world and its twist in the body frame (ROS `nav_msgs/Odometry` conventions).
pub class Odometry extends Sensor {
    pub var position: list[float]
    pub var orientation: list[float]
    pub var linear: list[float]
    pub var angular: list[float]

    #: A sensor on `body`, sampled at `rate` Hz of sim time.
    pub fn init(self, name: str, body: int, rate: float = 50.0) {
        super.init("odometry", name, body, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], rate)
        self.position = [0.0, 0.0, 0.0]
        self.orientation = [1.0, 0.0, 0.0, 0.0]
        self.linear = [0.0, 0.0, 0.0]
        self.angular = [0.0, 0.0, 0.0]
    }

    #: Take one sample of `w`.
    pub fn sample(self, w: World, scene: SceneSync?) -> bool {
        let b = self.body
        self.position = w.xpos[3 * b:3 * b + 3]
        self.orientation = w.xquat[4 * b:4 * b + 4]
        let vel = w.point_velocity(b, self.position)
        let r = w.xmat[9 * b:9 * b + 9]
        self.angular = _mtv(r, [vel[0], vel[1], vel[2]])
        self.linear = _mtv(r, [vel[3], vel[4], vel[5]])
        return true
    }
}

fn _num(v: any, fallback: float) -> float {
    if v is null { return fallback }
    if v is float { return v }
    if v is int { return float(v) }
    let s: str = v
    return s.strip().to_float() ?? fallback
}

fn _xml(el: Element?, path: list[str]) -> str? {
    var at = el
    for p in path {
        if at is null { return null }
        at = at.find(p)
    }
    if at is null { return null }
    return at.text.strip()
}

#: A plugin entry's parameter: the flat key `key`, else the text at `path` under its SDF `element`.
fn _param(e: dict[str, any], key: str, path: list[str], fallback: float) -> float {
    if e.has(key) { return _num(e[key], fallback) }
    let el: Element? = e.get("element")
    return _num(_xml(el, path), fallback)
}

fn _gazebo_sensor(el: Element, link: str) -> dict[str, any] {
    let pose = (_xml(el, ["pose"]) ?? "").split(" ").filter(|x| x != "").map(
        |x| x.to_float() ?? 0.0
    )
    var pos: list[float] = [0.0, 0.0, 0.0]
    var q: list[float] = [1.0, 0.0, 0.0, 0.0]
    if pose.len() == 6 {
        pos = pose[0:3]
        let (cr, sr) = (math.cos(pose[3] / 2.0), math.sin(pose[3] / 2.0))
        let (cp, sp) = (math.cos(pose[4] / 2.0), math.sin(pose[4] / 2.0))
        let (cy, sy) = (math.cos(pose[5] / 2.0), math.sin(pose[5] / 2.0))
        q = [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ]
    }
    return {
        "kind": "sensor",
        "type": el.get("type") ?? "",
        "name": el.get("name") ?? "",
        "body_name": link,
        "pos": pos,
        "quat": q,
        "update_rate": _xml(el, ["update_rate"]),
        "topic": _xml(el, ["topic"]) ?? "",
        "element": el,
    }
}

#: Every sensor of one world, sampled together: `update()` after each step samples the sensors that are due.
#: Camera and lidar sensors share one `SceneSync`, created on first use when a Metal GPU exists.
pub class RobotSensors {
    pub let world: World
    pub var sensors: list[Sensor]
    pub var scene: SceneSync?

    #: No sensors yet; `scene` is shared with a viewer when given.
    pub fn init(self, world: World, scene: SceneSync? = null) {
        self.world = world
        self.sensors = []
        self.scene = scene
    }

    #: Add `s` and return it.
    pub fn add(self, s: Sensor) -> Sensor {
        if s.gpu and self.scene is null and is_available() { self.scene = SceneSync(self.world) }
        self.sensors.push(s)
        return s
    }

    #: The sensor called `name`, or null.
    pub fn get(self, name: str) -> Sensor? {
        for s in self.sensors {
            if s.name == name { return s }
        }
        return null
    }

    #: Add a camera on `body` (index or name); `pos`/`quat` place it in the body, looking along its X axis.
    pub fn camera(
        self,
        name: str,
        body: any,
        pos: list[float],
        quat: list[float],
        width: int = 640,
        height: int = 480,
        hfov: float = 1.047,
        rgb: bool = true,
        depth: bool = false,
        segmentation: bool = false,
        rate: float = 30.0,
        near: float = 0.05,
        far: float = 100.0
    ) -> Camera {
        let c = Camera(
            name,
            body_index(self.world, body),
            pos,
            quat,
            Intrinsics.from_fov(width, height, hfov),
            rgb,
            depth,
            segmentation,
            rate,
            near,
            far
        )
        self.add(c)
        return c
    }

    #: Add a lidar on `body`; one channel makes a 2D scanner.
    pub fn lidar(
        self,
        name: str,
        body: any,
        pos: list[float],
        quat: list[float] = [1.0, 0.0, 0.0, 0.0],
        channels: int = 1,
        samples: int = 360,
        h_min: float = -math.PI,
        h_max: float = math.PI,
        v_min: float = 0.0,
        v_max: float = 0.0,
        range_min: float = 0.1,
        range_max: float = 30.0,
        noise: float = 0.0,
        rate: float = 10.0
    ) -> GpuLidar {
        let l = GpuLidar(
            name,
            body_index(self.world, body),
            pos,
            quat,
            channels,
            samples,
            h_min,
            h_max,
            v_min,
            v_max,
            range_min,
            range_max,
            noise,
            1,
            rate
        )
        self.add(l)
        return l
    }

    #: Add an IMU on `body`.
    pub fn imu(
        self,
        name: str,
        body: any,
        pos: list[float] = [0.0, 0.0, 0.0],
        quat: list[float] = [1.0, 0.0, 0.0, 0.0],
        rate: float = 100.0,
        gyro_noise: float = 0.0,
        accel_noise: float = 0.0,
        seed: int = 1
    ) -> Imu {
        let s = Imu(
            name,
            body_index(self.world, body),
            pos,
            quat,
            rate,
            gyro_noise,
            accel_noise,
            seed
        )
        self.add(s)
        return s
    }

    #: Add a contact sensor on `body`.
    pub fn contact(self, name: str, body: any, rate: float = 100.0) -> ContactSensor {
        let s = ContactSensor(name, body_index(self.world, body), rate)
        self.add(s)
        return s
    }

    #: Add a force-torque sensor at `joint` (index or name).
    pub fn force_torque(self, name: str, joint: any, rate: float = 100.0) -> ForceTorque {
        var j = -1
        if joint is int { j = joint } else { j = self.world.model.joint_id(joint) }
        if j < 0 { throw ValueError(f"no joint named {joint}") }
        let s = ForceTorque(name, self.world, j, rate)
        self.add(s)
        return s
    }

    #: Add the joint state sensor.
    pub fn joint_state(self, name: str = "joint_states", rate: float = 50.0) -> JointStateSensor {
        let s = JointStateSensor(self.world, name, rate)
        self.add(s)
        return s
    }

    #: Add odometry of `body`.
    pub fn odometry(self, name: str, body: any, rate: float = 50.0) -> Odometry {
        let s = Odometry(name, body_index(self.world, body), rate)
        self.add(s)
        return s
    }

    fn _site(self, name: str) -> dict[str, any]? {
        for p in self.world.model.plugins {
            if p["kind"] == "site" and (p.get("name") ?? "") == name { return p }
        }
        return null
    }

    fn _entry_body(self, e: dict[str, any]) -> int {
        let b = e.get("body")
        if b is int { return b }
        for key in ["body_name", "link", "parent"] {
            let n = e.get(key)
            if n is str {
                let i = self.world.model.body_id(n)
                if i >= 0 { return i }
            }
        }
        return -1
    }

    #: Create sensors from `Model.plugins`: MJCF `camera` entries; MJCF `sensor` entries of type accelerometer or gyro
    #: (one IMU per site), touch (contact on the site's body) and force or torque (the site body's first joint); and
    #: SDF sensors, entries `{"kind": "sensor", "type": "camera" | "depth_camera" | "rgbd_camera" |
    #: "segmentation_camera" | "gpu_lidar" | "lidar" | "gpu_ray" | "ray" | "imu" | "contact" | "force_torque",
    #: "name", "body" (index) or "body_name"/"link", "pos", "quat" (w, x, y, z, in the body), "update_rate",
    #: "topic", "joint" (force_torque)}` whose settings come from flat keys or the SDF `<sensor>` in "element"; and
    #: the `<sensor>` elements of URDF `<gazebo reference="link">` entries. Returns the number of sensors created.
    pub fn from_plugins(self) -> int {
        let m = self.world.model
        var made = 0
        var imu_sites: list[str] = []
        var entries: list[dict[str, any]] = []
        for e in m.plugins {
            if e["kind"] == "gazebo" {
                let el: Element? = e.get("element")
                if el is not null {
                    for c in el.find_all("sensor") {
                        entries.push(_gazebo_sensor(c, e.get("reference") ?? ""))
                    }
                }
            } else {
                entries.push(e)
            }
        }
        for (i, e) in entries.enumerate() {
            let kind: str = e["kind"]
            if kind == "camera" {
                let a: dict[str, str] = e.get("attrs") ?? {}
                let res = (a.get("resolution") ?? "640 480").split(" ").filter(|x| x != "")
                let width = res[0].to_int() ?? 640
                let height = res[1].to_int() ?? 480
                let fovy = _num(a.get("fovy"), 45.0) * math.PI / 180.0
                let f = height / 2.0 / math.tan(fovy / 2.0)
                let name = if (e.get("name") ?? "") != "" { e["name"] } else { f"camera{i}" }
                let q = _qmul(e["quat"], MJCF_CAMERA_TO_RENDER)
                let c = Camera(
                    name,
                    e["body"],
                    e["pos"],
                    q,
                    Intrinsics(width, height, f, f, (width - 1) / 2.0, (height - 1) / 2.0),
                    true,
                    true,
                    false
                )
                self.add(c)
                made += 1
                continue
            }
            if kind != "sensor" { continue }
            let t: str = e.get("type") ?? ""
            let name: str = if (e.get("name") ?? "") != "" { e["name"] } else { f"{t}{i}" }
            let body = self._entry_body(e)
            if body < 0 {
                made += self._mjcf_sensor(e, t, name, imu_sites)
                continue
            }
            let pos: list[float] = e.get("pos") ?? [0.0, 0.0, 0.0]
            let quat: list[float] = e.get("quat") ?? [1.0, 0.0, 0.0, 0.0]
            let rate = _num(e.get("update_rate"), 0.0)
            var s: Sensor? = null
            if t in ["camera", "depth_camera", "rgbd_camera", "segmentation_camera"] {
                let width = int(_param(e, "width", ["camera", "image", "width"], 320.0))
                let height = int(_param(e, "height", ["camera", "image", "height"], 240.0))
                let hfov = _param(e, "horizontal_fov", ["camera", "horizontal_fov"], 1.047)
                s = Camera(name, body, pos, quat, Intrinsics.from_fov(width, height, hfov), t != "depth_camera" and t != "segmentation_camera", t == "depth_camera" or t == "rgbd_camera", t == "segmentation_camera", if rate > 0.0 {
                    rate
                } else {
                    30.0
                }, _param(e, "near", ["camera", "clip", "near"], 0.05), _param(e, "far", ["camera", "clip", "far"], 100.0))
            } elif t in ["gpu_lidar", "lidar", "gpu_ray", "ray"] {
                let tag = if _xml(e.get("element"), ["lidar"]) is not null {
                    "lidar"
                } else {
                    "ray"
                }
                s = GpuLidar(name, body, pos, quat, max(1, int(_param(e, "vertical_samples", [tag, "scan", "vertical", "samples"], 1.0))), max(1, int(_param(e, "samples", [tag, "scan", "horizontal", "samples"], 360.0))), _param(e, "min_angle", [tag, "scan", "horizontal", "min_angle"], -math.PI), _param(e, "max_angle", [tag, "scan", "horizontal", "max_angle"], math.PI), _param(e, "vertical_min_angle", [tag, "scan", "vertical", "min_angle"], 0.0), _param(e, "vertical_max_angle", [tag, "scan", "vertical", "max_angle"], 0.0), _param(e, "range_min", [tag, "range", "min"], 0.1), _param(e, "range_max", [tag, "range", "max"], 30.0), _param(e, "noise", [tag, "noise", "stddev"], 0.0), 1, if rate > 0.0 {
                    rate
                } else {
                    10.0
                })
            } elif t == "imu" {
                s = Imu(name, body, pos, quat, if rate > 0.0 {
                    rate
                } else {
                    100.0
                }, _param(e, "gyro_noise", ["imu", "angular_velocity", "x", "noise", "stddev"], 0.0), _param(e, "accel_noise", ["imu", "linear_acceleration", "x", "noise", "stddev"], 0.0))
            } elif t == "contact" {
                s = ContactSensor(name, body, if rate > 0.0 { rate } else { 100.0 })
            } elif t == "force_torque" {
                let jn = e.get("joint")
                var j = if jn is int { jn } elif jn is str { m.joint_id(jn) } else { -1 }
                if j < 0 and m.body_jntnum[body] > 0 { j = m.body_jntadr[body] }
                if j >= 0 {
                    s = ForceTorque(name, self.world, j, if rate > 0.0 { rate } else { 100.0 })
                }
            }
            if s is not null {
                let topic = e.get("topic")
                if topic is str and topic != "" { s.topic = topic }
                self.add(s)
                made += 1
            }
        }
        return made
    }

    fn _mjcf_sensor(self, e: dict[str, any], t: str, name: str, imu_sites: list[str]) -> int {
        let m = self.world.model
        let a: dict[str, str] = e.get("attrs") ?? {}
        let site_name = a.get("site") ?? ""
        let site = self._site(site_name)
        if site is null { return 0 }
        let body: int = site["body"]
        if t == "accelerometer" or t == "gyro" {
            if imu_sites.contains(site_name) { return 0 }
            imu_sites.push(site_name)
            self.add(Imu(site_name, body, site["pos"], site["quat"]))
            return 1
        }
        if t == "touch" {
            self.add(ContactSensor(name, body))
            return 1
        }
        if (t == "force" or t == "torque") and m.body_jntnum[body] > 0 {
            for s in self.sensors {
                if s.kind == "force_torque" and s.body == body { return 0 }
            }
            self.add(ForceTorque(name, self.world, m.body_jntadr[body]))
            return 1
        }
        return 0
    }

    #: Restart every sensor's schedule (after `World.reset`).
    pub fn restart(self) -> void {
        for s in self.sensors { s.restart() }
    }

    #: Sample every sensor due at the world's current time; returns the sensors that produced a sample.
    pub fn update(self) -> list[Sensor] {
        let w = self.world
        let t = w.time
        var due: list[Sensor] = []
        var gpu = false
        var dynamics = false
        for s in self.sensors {
            if s.due(t) {
                due.push(s)
                if s.gpu { gpu = true }
                if s.dynamics { dynamics = true }
            }
        }
        if due.len() == 0 { return [] }
        if dynamics { w.forward() } else { w.sync() }
        let sc = self.scene
        if gpu and sc is not null { sc.update() }
        var out: list[Sensor] = []
        for s in due {
            if s.sample(w, sc) {
                s.mark(t)
                out.push(s)
            }
        }
        return out
    }
}
