#: `RosBridge`: a `World` on jaiROS. Publishes /clock, /tf, /joint_states and sensor topics stamped in sim time, and
#: drives the world from cmd_vel (differential drive or planar body velocity), joint trajectories and joint commands.
from jairos import Node, QoS, SingleThreadedExecutor
from jairos.msg.builtin_interfaces import Time
from jairos.msg.geometry_msgs import Point, Pose, PoseWithCovariance, Quaternion, Transform, TransformStamped
from jairos.msg.geometry_msgs import Twist, TwistWithCovariance, Vector3, Wrench, WrenchStamped
from jairos.msg.nav_msgs import Odometry as OdometryMsg
from jairos.msg.rosgraph_msgs import Clock
from jairos.msg.sensor_msgs import Image, Imu as ImuMsg, JointState, LaserScan, PointCloud2, PointField
from jairos.msg.std_msgs import Float64MultiArray, Header
from jairos.msg.tf2_msgs import TFMessage
from jairos.msg.trajectory_msgs import JointTrajectory
from std.gpu import GPU, I32, array, kernel, launch, tid
from std.linalg import i32
import std.math as math
from .phys.multibody import JNT_FREE, JNT_HINGE, JNT_SLIDE
from .phys.world import World
from .robot_sensors import Camera, ForceTorque, GpuLidar, Imu, JointStateSensor, Odometry, RobotSensors, Sensor

@kernel
fn _pack_rgb(src: array[i32], dst: array[i32], n3: int) {
    let k = tid()
    var w = 0
    for b in 0..4 {
        let j = 4 * k + b
        if j < n3 {
            let c = src[j // 3] >> 8 * (j % 3) & 255
            w = w | c << 8 * b
        }
    }
    dst[k] = w
}

#: A ROS `builtin_interfaces/Time` for `t` seconds of sim time.
pub fn sim_stamp(t: float) -> Time {
    let ns = int(math.round(t * 1e9))
    return Time(ns // 1_000_000_000, ns % 1_000_000_000)
}

fn _topic(name: str) -> str {
    var out = ""
    for ch in name.chars() {
        out += if ch.is_alnum() or ch == "_" or ch == "/" or ch == "~" { ch } else { "_" }
    }
    if out == "" or "0123456789".contains(out[0]) { out = "s" + out }
    return out
}

fn _q(q: list[float]) -> Quaternion { return Quaternion(q[1], q[2], q[3], q[0]) }

fn _v(v: list[float]) -> Vector3 { return Vector3(v[0], v[1], v[2]) }

#: A trajectory being tracked: its start time, the actuator per joint, start positions and the points.
class _Track {
    pub var t0: float
    pub var actuators: list[int]
    pub var start: list[float]
    pub var times: list[float]
    pub var points: list[list[float]]

    #: Track `points` reached at `times` seconds after `t0`, from `start`, for `actuators`.
    pub fn init(
        self,
        t0: float,
        actuators: list[int],
        start: list[float],
        times: list[float],
        points: list[list[float]]
    ) {
        self.t0 = t0
        self.actuators = actuators
        self.start = start
        self.times = times
        self.points = points
    }

    #: The target of joint `i` at sim time `t`, linear between points and held after the last.
    pub fn target(self, i: int, t: float) -> float {
        let s = t - self.t0
        var prev_t = 0.0
        var prev = self.start[i]
        for (k, tk) in self.times.enumerate() {
            let pk = self.points[k][i]
            if s < tk {
                let span = tk - prev_t
                if span <= 0.0 { return pk }
                return prev + (pk - prev) * (s - prev_t) / span
            }
            prev_t = tk
            prev = pk
        }
        return prev
    }
}

#: The world's ROS face. `step()` runs ready callbacks, applies commands, steps physics, samples sensors and
#: publishes what is due. Frames are body names ("world" for the world body); topics are relative to the node.
#: Velocity commands are servos on `qfrc_applied` (gain `servo_gain`, capped for stability by the joint's inverse
#: inertia, torque limited to `max_torque`); effort commands add to `qfrc_applied`; trajectories set the targets of
#: the joints' position actuators (`bias[1] < 0`), interpolated linearly in sim time.
pub class RosBridge {
    pub let world: World
    pub let node: Node
    pub let sensors: RobotSensors
    pub let executor: any
    pub var servo_gain: float
    pub var max_torque: float
    pub var joints: list[int]
    pub var steps: int
    var _clock_pub: any
    var _tf_pub: any
    var _js_pub: any
    var _pubs: dict[str, any]
    var _tf_due: Sensor
    var _clock_due: Sensor
    var _js: JointStateSensor
    var _frames: list[str]
    var _effort: dict[int, float]
    var _servo: dict[int, float]
    var _track: _Track?
    var _wheels: list[int]
    var _wheel_geom: list[float]
    var _planar: int
    var _cmd: list[float]
    var _rgb_words: dict[str, any]
    var _cpu_pack: bool

    #: Bridge `world` through `node` (in its executor, or a new one). `sensors` are published; their topics are
    #: `<topic>` for IMU, odometry, 2D lidar (LaserScan) and force-torque, `<topic>/points` for 3D lidar, and
    #: `<topic>/image` (rgb8), `<topic>/depth_image` (32FC1) and `<topic>/labels_map` (32SC1 body + 1) for cameras.
    pub fn init(
        self,
        world: World,
        node: Node,
        sensors: RobotSensors? = null,
        prefix: str = "joint_commands",
        cmd_vel: str = "cmd_vel",
        tf_rate: float = 50.0,
        joint_state_rate: float = 50.0,
        clock_rate: float = 0.0,
        executor: any = null
    ) {
        self.world = world
        self.node = node
        self.sensors = sensors ?? RobotSensors(world)
        var ex = executor ?? node.executor
        if ex is null {
            ex = SingleThreadedExecutor(node.context)
            ex.add_node(node)
        }
        self.executor = ex
        self.servo_gain = 20.0
        self.max_torque = 100.0
        self.steps = 0
        self._clock_pub = node.publisher(Clock, "/clock", qos: QoS.clock())
        self._tf_pub = node.publisher(TFMessage, "/tf", qos: QoS(100))
        self._js_pub = node.publisher(JointState, "/joint_states", qos: QoS(10))
        self._pubs = {}
        self._tf_due = Sensor("tf", "tf", 0, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], tf_rate)
        self._clock_due = Sensor(
            "clock",
            "clock",
            0,
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            clock_rate
        )
        self._js = JointStateSensor(world, "joint_states", joint_state_rate)
        let m = world.model
        self._frames = []
        for b in 0..m.nbody {
            let n = m.body_names[b]
            self._frames.push(if b == 0 { "world" } elif n != "" { n } else { f"body_{b}" })
        }
        self._effort = {}
        self._servo = {}
        self._track = null
        self._wheels = []
        self._wheel_geom = []
        self._planar = -1
        for j in 0..m.njnt {
            if m.jnt_type[j] == JNT_FREE and self._planar < 0 { self._planar = j }
        }
        self._cmd = []
        self._rgb_words = {}
        self._cpu_pack = false
        self.joints = []
        for a in 0..m.nu {
            let j = m.actuator_jnt[a]
            if j >= 0 and
                (m.jnt_type[j] == JNT_HINGE or m.jnt_type[j] == JNT_SLIDE) and
                not self.joints.contains(j) {
                self.joints.push(j)
            }
        }
        if self.joints.len() == 0 { self.joints = self._js.joints[:] }
        node.subscribe(Twist, cmd_vel, |msg| self.on_cmd_vel(msg), qos: QoS(10))
        node.subscribe(
            JointTrajectory,
            f"{prefix}/joint_trajectory",
            |msg| self.on_trajectory(msg),
            qos: QoS(10)
        )
        node.subscribe(
            Float64MultiArray,
            f"{prefix}/effort",
            |msg| self.on_effort(msg),
            qos: QoS(10)
        )
        node.subscribe(
            Float64MultiArray,
            f"{prefix}/velocity",
            |msg| self.on_velocity(msg),
            qos: QoS(10)
        )
    }

    #: Map cmd_vel to a differential drive on joints `left` and `right` (wheel `radius`, wheel `separation`, meters).
    pub fn diff_drive(self, left: str, right: str, radius: float, separation: float) -> void {
        let m = self.world.model
        let l = m.joint_id(left)
        let r = m.joint_id(right)
        if l < 0 or r < 0 { throw ValueError(f"no wheel joints {left}, {right}") }
        self._wheels = [m.jnt_dofadr[l], m.jnt_dofadr[r]]
        self._wheel_geom = [radius, separation]
    }

    #: The joints `Float64MultiArray` commands address, by name, in order.
    pub fn command_joints(self, names: list[str]) -> void {
        var out: list[int] = []
        for n in names {
            let j = self.world.model.joint_id(n)
            if j < 0 { throw ValueError(f"no joint named {n}") }
            out.push(j)
        }
        self.joints = out
    }

    #: Handle a `geometry_msgs/Twist`.
    pub fn on_cmd_vel(self, msg: Twist) -> void {
        let v = msg.linear.x
        let wz = msg.angular.z
        if self._wheels.len() == 2 {
            let r = self._wheel_geom[0]
            let half = self._wheel_geom[1] / 2.0
            self._servo[self._wheels[0]] = (v - wz * half) / r
            self._servo[self._wheels[1]] = (v + wz * half) / r
        } else {
            self._cmd = [v, msg.linear.y, wz]
        }
    }

    fn _dofs(self) -> list[int] { return self.joints.map(|j| self.world.model.jnt_dofadr[j]) }

    #: Handle `<prefix>/effort`: one effort per commanded joint, held until the next command.
    pub fn on_effort(self, msg: Float64MultiArray) -> void {
        for (i, d) in self._dofs().enumerate() {
            if i < msg.data.len() {
                self._effort[d] = msg.data[i]
                self._servo.remove(d)
            }
        }
    }

    #: Handle `<prefix>/velocity`: one velocity target per commanded joint.
    pub fn on_velocity(self, msg: Float64MultiArray) -> void {
        for (i, d) in self._dofs().enumerate() {
            if i < msg.data.len() {
                self._servo[d] = msg.data[i]
                self._effort.remove(d)
            }
        }
    }

    #: Handle a `trajectory_msgs/JointTrajectory`; joints without a position actuator are ignored.
    pub fn on_trajectory(self, msg: JointTrajectory) -> void {
        let m = self.world.model
        var acts: list[int] = []
        var cols: list[int] = []
        for (i, n) in msg.joint_names.enumerate() {
            let j = m.joint_id(n)
            for a in 0..m.nu {
                if j >= 0 and m.actuator_jnt[a] == j and m.actuator_bias[3 * a + 1] < 0.0 {
                    acts.push(a)
                    cols.push(i)
                    break
                }
            }
        }
        if acts.len() == 0 or msg.points.len() == 0 { return }
        let start = acts.map(|a| self.world.qpos[m.jnt_qposadr[m.actuator_jnt[a]]])
        let times = msg.points.map(|p| p.time_from_start.sec + p.time_from_start.nanosec / 1e9)
        let points = msg.points.map(|p| cols.map(|c| p.positions[c]))
        self._track = _Track(self.world.time, acts, start, times, points)
    }

    #: Apply the current commands to the world for the next step.
    pub fn apply(self) -> void {
        let w = self.world
        let m = w.model
        let dt = m.opt[0]
        for d in self._effort.keys() { w.qfrc_applied[d] = self._effort[d] }
        for d in self._servo.keys() {
            let iw = m.dof_invweight0[d]
            let gain = if iw > 0.0 {
                min(self.servo_gain, 1.0 / (iw * dt))
            } else {
                self.servo_gain
            }
            let tau = gain * (self._servo[d] - w.qvel[d])
            w.qfrc_applied[d] = max(-self.max_torque, min(self.max_torque, tau))
        }
        let tr = self._track
        if tr is not null {
            for (i, a) in tr.actuators.enumerate() { w.ctrl[a] = tr.target(i, w.time) }
        }
        if self._cmd.len() == 3 and self._planar >= 0 {
            let j = self._planar
            let d = m.jnt_dofadr[j]
            let q = w.qpos[m.jnt_qposadr[j] + 3:m.jnt_qposadr[j] + 7]
            let yaw = math.atan2(
                2.0 * (q[0] * q[3] + q[1] * q[2]),
                1.0 - 2.0 * (q[2] * q[2] + q[3] * q[3])
            )
            let (c, s) = (math.cos(yaw), math.sin(yaw))
            w.qvel[d] = c * self._cmd[0] - s * self._cmd[1]
            w.qvel[d + 1] = s * self._cmd[0] + c * self._cmd[1]
            w.qvel[d + 3] = 0.0
            w.qvel[d + 4] = 0.0
            w.qvel[d + 5] = self._cmd[2]
        }
    }

    #: For loops that step the world themselves: publish what is due for the current state, run ready callbacks and
    #: apply commands; call it before every `World.step`.
    pub fn tick(self) -> void {
        self.publish(self.sensors.update())
        self.executor.spin_some()
        self.apply()
    }

    #: Run ready callbacks, then `n` times: apply commands, step, sample sensors and publish what is due.
    pub fn step(self, n: int = 1) -> void {
        self.executor.spin_some()
        for _i in 0..n {
            self.apply()
            self.world.step()
            self.steps += 1
            self.publish(self.sensors.update())
        }
    }

    fn _pub(self, cls: any, topic: str, qos: QoS) -> any {
        let key = f"{cls.TYPE_NAME}|{topic}"
        let have = self._pubs.get(key)
        if have is not null { return have }
        let p = self.node.publisher(cls, _topic(topic), qos: qos)
        self._pubs[key] = p
        return p
    }

    #: Publish the clock, tf and joint states when due, and the samples of `fresh` sensors.
    pub fn publish(self, fresh: list[Sensor] = []) -> void {
        let w = self.world
        let t = w.time
        let stamp = sim_stamp(t)
        if self._clock_due.due(t) {
            self._clock_pub.publish(Clock(sim_stamp(t)))
            self._clock_due.mark(t)
        }
        let tf = self._tf_due.due(t)
        let js = self._js.due(t)
        if tf or js { w.sync() }
        if tf {
            self._tf_pub.publish(self.transforms(stamp))
            self._tf_due.mark(t)
        }
        if js {
            self._js.sample(w, null)
            self._js.mark(t)
            let s = self._js
            self._js_pub.publish(
                JointState(Header(sim_stamp(t), ""), s.names[:], s.position, s.velocity, s.effort)
            )
        }
        for s in fresh { self._publish_sensor(s, sim_stamp(s.stamp)) }
    }

    #: Every body relative to its parent body (the root bodies relative to "world"), plus each sensor frame
    #: relative to its body, for the current body frames.
    pub fn transforms(self, stamp: Time) -> TFMessage {
        let w = self.world
        let m = w.model
        var out: list[TransformStamped] = []
        for b in 1..m.nbody {
            let p = m.body_parent[b]
            let d: list[float] = [
                w.xpos[3 * b] - w.xpos[3 * p],
                w.xpos[3 * b + 1] - w.xpos[3 * p + 1],
                w.xpos[3 * b + 2] - w.xpos[3 * p + 2],
            ]
            let r = w.xmat[9 * p:9 * p + 9]
            let rel: list[float] = [
                r[0] * d[0] + r[3] * d[1] + r[6] * d[2],
                r[1] * d[0] + r[4] * d[1] + r[7] * d[2],
                r[2] * d[0] + r[5] * d[1] + r[8] * d[2],
            ]
            let qp = w.xquat[4 * p:4 * p + 4]
            let qb = w.xquat[4 * b:4 * b + 4]
            let qc: list[float] = [qp[0], -qp[1], -qp[2], -qp[3]]
            let q: list[float] = [
                qc[0] * qb[0] - qc[1] * qb[1] - qc[2] * qb[2] - qc[3] * qb[3],
                qc[0] * qb[1] + qc[1] * qb[0] + qc[2] * qb[3] - qc[3] * qb[2],
                qc[0] * qb[2] - qc[1] * qb[3] + qc[2] * qb[0] + qc[3] * qb[1],
                qc[0] * qb[3] + qc[1] * qb[2] - qc[2] * qb[1] + qc[3] * qb[0],
            ]
            out.push(
                TransformStamped(
                    Header(stamp, self._frames[p]),
                    self._frames[b],
                    Transform(_v(rel), _q(q))
                )
            )
        }
        for s in self.sensors.sensors {
            if s.kind in ["camera", "lidar", "imu"] {
                out.push(
                    TransformStamped(
                        Header(stamp, self._frames[s.body]),
                        s.frame_id,
                        Transform(_v(s.pos), _q(s.quat))
                    )
                )
            }
        }
        return TFMessage(out)
    }

    fn _publish_sensor(self, s: Sensor, stamp: Time) -> void {
        let h = Header(stamp, s.frame_id)
        let a: any = s
        if s.kind == "imu" {
            self._publish_imu(a, h)
        } elif s.kind == "odometry" {
            self._publish_odometry(a, stamp)
        } elif s.kind == "force_torque" {
            self._publish_wrench(a, h)
        } elif s.kind == "lidar" {
            self._publish_lidar(a, h)
        } elif s.kind == "camera" {
            self._publish_camera(a, h, stamp)
        }
    }

    fn _publish_imu(self, s: Imu, h: Header) -> void {
        let msg = ImuMsg(
            h,
            _q(s.orientation),
            [0.0] * 9,
            _v(s.angular_velocity),
            [0.0] * 9,
            _v(s.linear_acceleration),
            [0.0] * 9
        )
        self._pub(ImuMsg, s.topic, QoS.sensor_data()).publish(msg)
    }

    fn _publish_odometry(self, s: Odometry, stamp: Time) -> void {
        let pose = PoseWithCovariance(
            Pose(Point(s.position[0], s.position[1], s.position[2]), _q(s.orientation)),
            [0.0] * 36
        )
        let twist = TwistWithCovariance(Twist(_v(s.linear), _v(s.angular)), [0.0] * 36)
        self._pub(OdometryMsg, s.topic, QoS(10)).publish(
            OdometryMsg(Header(stamp, "world"), self._frames[s.body], pose, twist)
        )
    }

    fn _publish_wrench(self, s: ForceTorque, h: Header) -> void {
        self._pub(WrenchStamped, s.topic, QoS.sensor_data()).publish(
            WrenchStamped(h, Wrench(_v(s.force), _v(s.torque)))
        )
    }

    fn _publish_lidar(self, s: GpuLidar, h: Header) -> void {
        let l = s.lidar
        if l is null { return }
        let n = s.channels * s.samples
        if s.planar() {
            let step = if s.samples > 1 { l.azimuth(1) - l.azimuth(0) } else { 0.0 }
            let msg = LaserScan(h, l.h_min, l.azimuth(s.samples - 1), step, 0.0, if s.rate > 0.0 {
                1.0 / s.rate
            } else {
                0.0
            }, l.range_min, l.range_max, l.ranges.to_list(), l.intensities.to_list())
            self._pub(LaserScan, s.topic, QoS.sensor_data()).publish(msg)
            return
        }
        let pts = l.points ?? (throw RuntimeError("lidar without points"))
        let data: bytes = __prim__.bytes_pack(0, f"{4 * n}f", [pts.raw()])
        let fields = [
            PointField("x", 0, PointField.FLOAT32, 1),
            PointField("y", 4, PointField.FLOAT32, 1),
            PointField("z", 8, PointField.FLOAT32, 1),
            PointField("intensity", 12, PointField.FLOAT32, 1),
        ]
        let msg = PointCloud2(
            h,
            s.channels,
            s.samples,
            fields,
            false,
            16,
            16 * s.samples,
            data,
            false
        )
        self._pub(PointCloud2, f"{s.topic}/points", QoS.sensor_data()).publish(msg)
    }

    fn _publish_camera(self, s: Camera, h: Header, stamp: Time) -> void {
        let cam = s.sensor
        if cam is null { return }
        let wd = s.intrinsics.width
        let ht = s.intrinsics.height
        let n = wd * ht
        if s.want_rgb {
            let words = (3 * n + 3) // 4
            var buf: any = self._rgb_words.get(s.name)
            if buf is null {
                buf = array(I32, words, device: GPU)
                self._rgb_words[s.name] = buf
            }
            var data: bytes = bytes([])
            if not self._cpu_pack {
                try {
                    launch(_pack_rgb, dim: words, inputs: [cam.rgb(), buf, 3 * n], device: GPU).wait()
                } catch e: AttributeError {
                    self._cpu_pack = true
                }
            }
            if self._cpu_pack {
                let rgba: bytes = __prim__.bytes_pack(0, f"{n}i", [cam.rgb().raw()])
                let out: list[int] = [0] * (3 * n)
                for p in 0..n {
                    out[3 * p] = rgba[4 * p]
                    out[3 * p + 1] = rgba[4 * p + 1]
                    out[3 * p + 2] = rgba[4 * p + 2]
                }
                data = bytes(out)
            } else {
                let packed: bytes = __prim__.bytes_pack(0, f"{words}i", [buf.raw()])
                data = packed.slice(0, 3 * n)
            }
            self._pub(Image, f"{s.topic}/image", QoS.sensor_data()).publish(
                Image(h, ht, wd, "rgb8", 0, 3 * wd, data)
            )
        }
        if s.want_depth {
            let data: bytes = __prim__.bytes_pack(0, f"{n}f", [cam.depth().raw()])
            let msg = Image(Header(stamp, s.frame_id), ht, wd, "32FC1", 0, 4 * wd, data)
            self._pub(Image, f"{s.topic}/depth_image", QoS.sensor_data()).publish(msg)
        }
        if s.want_segmentation {
            let data: bytes = __prim__.bytes_pack(0, f"{n}I", [cam.instances().raw()])
            let msg = Image(Header(stamp, s.frame_id), ht, wd, "32SC1", 0, 4 * wd, data)
            self._pub(Image, f"{s.topic}/labels_map", QoS.sensor_data()).publish(msg)
        }
    }
}
