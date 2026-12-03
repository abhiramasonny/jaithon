#: jaiZebo's ROS bridge received by a jaiROS listener node in the same process: clock, tf, joint states, sensor
#: topics, cmd_vel on a differential-drive robot, joint trajectories and effort and velocity commands.
from jairos import Context, Node, QoS, Reliability, SingleThreadedExecutor, TimeSource
from jairos.msg.builtin_interfaces import Duration
from jairos.msg.geometry_msgs import Twist, Vector3
from jairos.msg.nav_msgs import Odometry
from jairos.msg.rosgraph_msgs import Clock
from jairos.msg.sensor_msgs import Image, Imu, JointState, LaserScan, PointCloud2
from jairos.msg.std_msgs import Float64MultiArray
from jairos.msg.tf2_msgs import TFMessage
from jairos.msg.trajectory_msgs import JointTrajectory, JointTrajectoryPoint
from jaizebo.phys.multibody import Builder, GEOM_BOX, GEOM_CYLINDER, GEOM_PLANE, GEOM_SPHERE, JNT_FREE, JNT_HINGE
from jaizebo.phys.world import World
from jaizebo.robot_sensors import RobotSensors
from jaizebo.ros_bridge import RosBridge, sim_stamp
from std.render import has_raytracing, is_available
from std.test import assert_eq, assert_near, assert_true
import std.math as math

fn _rover() -> World {
    let b = Builder("rover")
    b.add_geom("floor", 0, GEOM_PLANE, [0.0, 0.0, 1.0])
    let chassis = b.add_body("chassis", 0, [0.0, 0.0, 0.1], [1.0, 0.0, 0.0, 0.0])
    b.add_joint("base", chassis, JNT_FREE)
    b.add_geom("hull", chassis, GEOM_BOX, [0.2, 0.15, 0.05]).mass = 4.0
    let caster = b.add_geom("caster", chassis, GEOM_SPHERE, [0.05])
    caster.pos = [-0.15, 0.0, -0.05]
    caster.friction = [0.0, 0.0, 0.0]
    caster.priority = 1
    caster.mass = 0.1
    let s = math.sqrt(0.5)
    for (side, y) in [("left", 0.2), ("right", -0.2)] {
        let w = b.add_body(f"{side}_wheel", chassis, [0.05, y, 0.0], [1.0, 0.0, 0.0, 0.0])
        let j = b.add_joint(f"{side}_wheel_joint", w, JNT_HINGE)
        j.axis = [0.0, 1.0, 0.0]
        let g = b.add_geom(f"{side}_tire", w, GEOM_CYLINDER, [0.1, 0.02])
        g.quat = [s, s, 0.0, 0.0]
        g.mass = 0.5
    }
    return World(b.build())
}

fn _arm() -> World {
    let b = Builder("arm")
    b.gravity = [0.0, 0.0, 0.0]
    let link = b.add_body("link", 0, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 0.0])
    let j = b.add_joint("shoulder", link, JNT_HINGE)
    j.axis = [0.0, 1.0, 0.0]
    j.damping = 0.1
    let g = b.add_geom("rod", link, GEOM_BOX, [0.3, 0.03, 0.03])
    g.pos = [0.3, 0.0, 0.0]
    g.mass = 1.0
    let a = b.add_actuator("shoulder_pos", 0)
    a.gain = 50.0
    a.bias = [0.0, -50.0, -5.0]
    let elbow = b.add_body("tip", link, [0.6, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0])
    let j2 = b.add_joint("elbow", elbow, JNT_HINGE)
    j2.axis = [0.0, 1.0, 0.0]
    b.add_geom("tip_rod", elbow, GEOM_BOX, [0.1, 0.02, 0.02]).pos = [0.1, 0.0, 0.0]
    return World(b.build())
}

class Listener {
    pub var clocks: list[float]
    pub var tf: list[TFMessage]
    pub var joints: list[JointState]
    pub var imu: list[Imu]
    pub var odom: list[Odometry]
    pub var scans: list[LaserScan]
    pub var clouds: list[PointCloud2]
    pub var images: list[Image]
    pub var depths: list[Image]
    pub var labels: list[Image]

    pub fn init(self, n: Node) {
        self.clocks = []
        self.tf = []
        self.joints = []
        self.imu = []
        self.odom = []
        self.scans = []
        self.clouds = []
        self.images = []
        self.depths = []
        self.labels = []
        n.subscribe(
            Clock,
            "/clock",
            |m| self.clocks.push(m.clock.sec + m.clock.nanosec / 1e9),
            qos: QoS(1000, reliability: Reliability.BEST_EFFORT)
        )
        n.subscribe(TFMessage, "/tf", |m| self.tf.push(m), qos: QoS(1000))
        n.subscribe(JointState, "/joint_states", |m| self.joints.push(m), qos: QoS(1000))
        n.subscribe(
            Imu,
            "imu",
            |m| self.imu.push(m),
            qos: QoS(1000, reliability: Reliability.BEST_EFFORT)
        )
        n.subscribe(Odometry, "odom", |m| self.odom.push(m), qos: QoS(1000))
        n.subscribe(
            LaserScan,
            "scan",
            |m| self.scans.push(m),
            qos: QoS(100, reliability: Reliability.BEST_EFFORT)
        )
        n.subscribe(
            PointCloud2,
            "cloud/points",
            |m| self.clouds.push(m),
            qos: QoS(100, reliability: Reliability.BEST_EFFORT)
        )
        n.subscribe(
            Image,
            "cam/image",
            |m| self.images.push(m),
            qos: QoS(100, reliability: Reliability.BEST_EFFORT)
        )
        n.subscribe(
            Image,
            "cam/depth_image",
            |m| self.depths.push(m),
            qos: QoS(100, reliability: Reliability.BEST_EFFORT)
        )
        n.subscribe(
            Image,
            "cam/labels_map",
            |m| self.labels.push(m),
            qos: QoS(100, reliability: Reliability.BEST_EFFORT)
        )
    }
}

fn _setup(w: World) -> (Context, SingleThreadedExecutor, Node, Node) {
    let ctx = Context(args: [], time: TimeSource.manual_at())
    let sim = Node("sim", context: ctx, enable_rosout: false)
    let client = Node("client", context: ctx, enable_rosout: false)
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(sim)
    ex.add_node(client)
    return (ctx, ex, sim, client)
}

fn test_sim_stamp() -> void {
    let t = sim_stamp(12.345678901)
    assert_eq((t.sec, t.nanosec), (12, 345678901))
}

fn test_clock_tf_and_joint_states() -> void {
    let w = _arm()
    let (ctx, ex, sim, client) = _setup(w)
    let got = Listener(client)
    let bridge = RosBridge(w, sim, executor: ex)
    w.qpos[0] = 0.3
    w.qvel[1] = 0.5
    for _i in 0..50 { bridge.step() }
    ex.spin_all()
    assert_eq(got.clocks.len(), 50, "a clock per step")
    assert_near(got.clocks[49], w.time, 1e-9)
    assert_eq(got.joints.len(), 6, "50 Hz joint states at 0.002 s and every 0.02 s to 0.1 s")
    let js = got.joints[got.joints.len() - 1]
    assert_eq(js.name, ["shoulder", "elbow"])
    assert_near(js.position[0], w.qpos[0], 1e-12)
    assert_near(js.velocity[1], w.qvel[1], 1e-12)
    assert_near(js.effort[0], w.qfrc_actuator[0], 1e-12)
    assert_near(js.header.stamp.sec + js.header.stamp.nanosec / 1e9, w.time, 1e-9)
    let tf = got.tf[got.tf.len() - 1].transforms
    assert_eq(
        tf.map(|t| (t.header.frame_id, t.child_frame_id)),
        [("world", "link"), ("link", "tip")]
    )
    assert_near(tf[1].transform.translation.x, 0.6, 1e-9, "the tip sits 0.6 m along the link")
    let q = tf[1].transform.rotation
    assert_near(2.0 * math.atan2(q.y, q.w), w.qpos[1], 1e-9, "the tip turns by the elbow angle")
    ctx.shutdown()
}

fn test_imu_and_odometry_topics() -> void {
    let w = _rover()
    let (ctx, ex, sim, client) = _setup(w)
    let got = Listener(client)
    let sensors = RobotSensors(w)
    sensors.imu("imu", "chassis", rate: 100.0)
    sensors.odometry("odom", "chassis", rate: 20.0)
    let bridge = RosBridge(w, sim, sensors, executor: ex)
    for _i in 0..100 { bridge.step() }
    ex.spin_all()
    assert_eq(got.imu.len(), 21, "100 Hz from the first step through 0.2 s")
    assert_eq(got.odom.len(), 5)
    let o = got.odom[got.odom.len() - 1]
    assert_eq((o.header.frame_id, o.child_frame_id), ("world", "chassis"))
    assert_eq(got.imu[0].header.frame_id, "imu")
    ctx.shutdown()
}

fn test_camera_and_lidar_topics() -> void {
    if not is_available() or not has_raytracing() { return }
    let b = Builder("wall")
    b.add_geom("floor", 0, GEOM_PLANE, [0.0, 0.0, 1.0])
    let wall = b.add_body("wall", 0, [2.0, 0.0, 0.5], [1.0, 0.0, 0.0, 0.0])
    b.add_geom("wall_box", wall, GEOM_BOX, [0.1, 2.0, 0.5])
    let _mast = b.add_body("mast", 0, [0.0, 0.0, 0.4], [1.0, 0.0, 0.0, 0.0])
    let w = World(b.build())
    let (ctx, ex, sim, client) = _setup(w)
    let got = Listener(client)
    let sensors = RobotSensors(w)
    sensors.camera(
        "cam",
        "mast",
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        32,
        24,
        1.0,
        true,
        true,
        true,
        rate: 10.0
    )
    sensors.lidar("scan", "mast", [0.0, 0.0, 0.0], samples: 180, rate: 10.0)
    sensors.lidar(
        "cloud",
        "mast",
        [0.0, 0.0, 0.0],
        channels: 8,
        samples: 64,
        v_min: -0.3,
        v_max: 0.3,
        rate: 10.0
    )
    let bridge = RosBridge(w, sim, sensors, executor: ex)
    for _i in 0..50 { bridge.step() }
    ex.spin_all()
    assert_eq(got.images.len(), 2)
    let img = got.images[0]
    assert_eq(
        (img.width, img.height, img.encoding, img.step, img.data.len()),
        (32, 24, "rgb8", 96, 32 * 24 * 3)
    )
    let cam: any = sensors.get("cam")
    let rgb = cam.rgb()
    for at in [0, 12 * 32 + 16, 32 * 24 - 1] {
        let p = rgb[at]
        assert_eq(
            img.data.slice(3 * at, 3 * at + 3).to_list(),
            [p & 255, p >> 8 & 255, p >> 16 & 255]
        )
    }
    let depth = got.depths[0]
    assert_eq(depth.encoding, "32FC1")
    let center: list[any] = __prim__.bytes_unpack("f", depth.data, 4 * (12 * 32 + 16), 0)
    assert_near(center[0], 1.9, 1e-3)
    let label: list[any] = __prim__.bytes_unpack("I", got.labels[0].data, 4 * (12 * 32 + 16), 0)
    assert_eq(label[0], w.model.body_id("wall") + 1)
    let scan = got.scans[0]
    assert_eq(scan.ranges.len(), 180)
    assert_near(scan.angle_min, -math.PI, 1e-6)
    let ahead = int((0.0 - scan.angle_min) / scan.angle_increment + 0.5)
    assert_near(scan.ranges[ahead], 1.9, 1e-3)
    let cloud = got.clouds[0]
    assert_eq(
        (cloud.height, cloud.width, cloud.point_step, cloud.data.len()),
        (8, 64, 16, 8 * 64 * 16)
    )
    assert_eq(cloud.fields.map(|f| f.name), ["x", "y", "z", "intensity"])
    ctx.shutdown()
}

fn test_cmd_vel_drives_a_differential_drive_robot_forward() -> void {
    let w = _rover()
    let (ctx, ex, sim, client) = _setup(w)
    let bridge = RosBridge(w, sim, executor: ex)
    bridge.diff_drive("left_wheel_joint", "right_wheel_joint", 0.1, 0.4)
    let cmd = client.publisher(Twist, "cmd_vel")
    for _i in 0..100 { bridge.step() }
    let x0 = w.qpos[0]
    cmd.publish(Twist(Vector3(0.5, 0.0, 0.0), Vector3()))
    for _i in 0..1000 { bridge.step() }
    let l = w.model.jnt_dofadr[w.model.joint_id("left_wheel_joint")]
    let r = w.model.jnt_dofadr[w.model.joint_id("right_wheel_joint")]
    assert_near(w.qvel[l], 5.0, 0.25, "the left wheel turns at v / r")
    assert_near(w.qvel[r], 5.0, 0.25, "the right wheel turns at v / r")
    assert_true(w.qpos[2] > 0.05, f"the rover stays on the floor (z = {w.qpos[2]})")
    assert_true(w.qpos[0] - x0 > 0.6, f"the rover drives forward (moved {w.qpos[0] - x0} m in 2 s)")
    assert_near(w.qpos[1], 0.0, 0.1, "and straight")
    ctx.shutdown()
}

fn test_cmd_vel_turns_a_differential_drive_robot() -> void {
    let w = _rover()
    let (ctx, ex, sim, client) = _setup(w)
    let bridge = RosBridge(w, sim, executor: ex)
    bridge.diff_drive("left_wheel_joint", "right_wheel_joint", 0.1, 0.4)
    client.publisher(Twist, "cmd_vel").publish(
        Twist(Vector3(0.0, 0.0, 0.0), Vector3(0.0, 0.0, 1.0))
    )
    for _i in 0..10 { bridge.step() }
    let l = w.model.jnt_dofadr[w.model.joint_id("left_wheel_joint")]
    let r = w.model.jnt_dofadr[w.model.joint_id("right_wheel_joint")]
    for _i in 0..300 { bridge.step() }
    assert_near(w.qvel[l], -2.0, 0.2)
    assert_near(w.qvel[r], 2.0, 0.2)
    ctx.shutdown()
}

fn test_cmd_vel_moves_a_free_body_without_wheels() -> void {
    let b = Builder("puck")
    b.gravity = [0.0, 0.0, 0.0]
    let p = b.add_body("puck", 0, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0])
    b.add_joint("puck_free", p, JNT_FREE)
    b.add_geom("disc", p, GEOM_CYLINDER, [0.2, 0.05])
    let w = World(b.build())
    let (ctx, ex, sim, client) = _setup(w)
    let bridge = RosBridge(w, sim, executor: ex)
    client.publisher(Twist, "cmd_vel").publish(
        Twist(Vector3(1.0, 0.0, 0.0), Vector3(0.0, 0.0, 0.5))
    )
    for _i in 0..500 { bridge.step() }
    assert_near(
        math.hypot(w.qpos[0], w.qpos[1]),
        2.0 * math.sin(0.25) / 0.5 * 1.0,
        0.02,
        "an arc of radius 2 m"
    )
    ctx.shutdown()
}

fn test_joint_trajectory_tracks_with_position_actuators() -> void {
    let w = _arm()
    let (ctx, ex, sim, client) = _setup(w)
    let bridge = RosBridge(w, sim, executor: ex)
    let pt = JointTrajectoryPoint([0.5], [], [], [], Duration(0, 500_000_000))
    client.publisher(JointTrajectory, "joint_commands/joint_trajectory").publish(
        JointTrajectory(joint_names: ["shoulder"], points: [pt])
    )
    for _i in 0..126 { bridge.step() }
    assert_near(w.ctrl[0], 0.25, 1e-9, "halfway through the segment the target is halfway")
    for _i in 0..1000 { bridge.step() }
    assert_near(w.ctrl[0], 0.5, 1e-12)
    assert_near(w.qpos[0], 0.5, 0.01)
    ctx.shutdown()
}

fn test_effort_and_velocity_commands() -> void {
    let w = _arm()
    let (ctx, ex, sim, client) = _setup(w)
    let bridge = RosBridge(w, sim, executor: ex)
    bridge.command_joints(["elbow"])
    let eff = client.publisher(Float64MultiArray, "joint_commands/effort")
    let vel = client.publisher(Float64MultiArray, "joint_commands/velocity")
    eff.publish(Float64MultiArray(data: [0.7]))
    bridge.step()
    assert_eq(w.qfrc_applied[1], 0.7)
    vel.publish(Float64MultiArray(data: [-1.5]))
    for _i in 0..500 { bridge.step() }
    assert_near(w.qvel[1], -1.5, 0.05)
    ctx.shutdown()
}
