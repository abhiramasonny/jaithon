#: jaiviz demo: a fake robot (moving tf, 2-DOF arm, ray-traced 3D lidar cloud and 2D scan, camera, odometry,
#: map, markers, an interactive marker) recorded headless to jaiviz_demo.mp4 plus a contact sheet.
#:     ./jaithon run packages/jaiviz/examples/demo.jai -- [--out DIR] [--seconds 12] [--size 1280x720]
import jairos as ros
from jairos import Context, Node, QoS, TimeSource
from jairos.msg.geometry_msgs import Point, Pose, PoseStamped, Quaternion, Transform, TransformStamped
from jairos.msg.geometry_msgs import Vector3
from jairos.msg.nav_msgs import MapMetaData, OccupancyGrid, Odometry, Path
from jairos.msg.sensor_msgs import CameraInfo, Image, LaserScan, PointCloud2, PointField
from jairos.msg.std_msgs import ColorRGBA, Header
from jairos.msg.visualization_msgs import GetInteractiveMarkers, GetInteractiveMarkers_Response
from jairos.msg.visualization_msgs import InteractiveMarker, InteractiveMarkerControl, InteractiveMarkerFeedback
from jairos.msg.visualization_msgs import InteractiveMarkerUpdate, Marker, MarkerArray
from jairos.tf2 import make_stamp
from jairos.tf2.ros import StaticTransformBroadcaster, TransformBroadcaster
from jairos.urdf.state_publisher import RobotStatePublisher
from std.gui import Event
from std.io import Path as FsPath
from std.linalg import quat, transform, vec3
from std.os import argv
from std.render import CameraSensor, Intrinsics, Lidar, Material, Scene, box, contact_sheet, cylinder, is_available
from std.render import has_raytracing, plane
import std.math as math
from jaiviz import VizApp

let ROBOT: str = """<?xml version="1.0"?>
<robot name="demo_bot">
  <material name="body"><color rgba="0.85 0.85 0.9 1"/></material>
  <material name="dark"><color rgba="0.15 0.15 0.18 1"/></material>
  <material name="orange"><color rgba="1.0 0.5 0.1 1"/></material>
  <material name="blue"><color rgba="0.2 0.45 1.0 1"/></material>
  <link name="base_link">
    <visual><origin xyz="0 0 0.15"/><geometry><box size="0.7 0.45 0.2"/></geometry><material name="body"/></visual>
  </link>
  <link name="left_wheel">
    <visual><origin rpy="1.5708 0 0"/><geometry><cylinder radius="0.1" length="0.06"/></geometry><material name="dark"/></visual>
  </link>
  <link name="right_wheel">
    <visual><origin rpy="1.5708 0 0"/><geometry><cylinder radius="0.1" length="0.06"/></geometry><material name="dark"/></visual>
  </link>
  <link name="laser">
    <visual><geometry><cylinder radius="0.05" length="0.07"/></geometry><material name="dark"/></visual>
  </link>
  <link name="camera_link">
    <visual><geometry><box size="0.04 0.12 0.04"/></geometry><material name="dark"/></visual>
  </link>
  <link name="camera_optical"/>
  <link name="arm_base">
    <visual><origin xyz="0 0 0.03"/><geometry><cylinder radius="0.07" length="0.06"/></geometry><material name="dark"/></visual>
  </link>
  <link name="upper_arm">
    <visual><origin xyz="0 0 0.25"/><geometry><cylinder radius="0.04" length="0.5"/></geometry><material name="orange"/></visual>
  </link>
  <link name="forearm">
    <visual><origin xyz="0.2 0 0" rpy="0 1.5708 0"/><geometry><cylinder radius="0.035" length="0.4"/></geometry><material name="blue"/></visual>
  </link>
  <link name="gripper">
    <visual><geometry><sphere radius="0.06"/></geometry><material name="orange"/></visual>
  </link>
  <joint name="left_wheel_joint" type="fixed"><parent link="base_link"/><child link="left_wheel"/><origin xyz="0 0.26 0.1"/></joint>
  <joint name="right_wheel_joint" type="fixed"><parent link="base_link"/><child link="right_wheel"/><origin xyz="0 -0.26 0.1"/></joint>
  <joint name="laser_joint" type="fixed"><parent link="base_link"/><child link="laser"/><origin xyz="0.25 0 0.3"/></joint>
  <joint name="camera_joint" type="fixed"><parent link="base_link"/><child link="camera_link"/><origin xyz="0.33 0 0.2"/></joint>
  <joint name="optical_joint" type="fixed"><parent link="camera_link"/><child link="camera_optical"/><origin rpy="-1.5708 0 -1.5708"/></joint>
  <joint name="arm_mount" type="fixed"><parent link="base_link"/><child link="arm_base"/><origin xyz="-0.15 0 0.25"/></joint>
  <joint name="shoulder" type="revolute"><parent link="arm_base"/><child link="upper_arm"/><origin xyz="0 0 0.06"/><axis xyz="0 0 1"/><limit lower="-3.1" upper="3.1" effort="5" velocity="2"/></joint>
  <joint name="elbow" type="revolute"><parent link="upper_arm"/><child link="forearm"/><origin xyz="0 0 0.5"/><axis xyz="0 1 0"/><limit lower="-2.0" upper="2.0" effort="5" velocity="2"/></joint>
  <joint name="gripper_joint" type="fixed"><parent link="forearm"/><child link="gripper"/><origin xyz="0.4 0 0"/></joint>
</robot>
"""

let PILLARS: list[list[float]] = [
    [3.0, 3.0, 0.35],
    [-3.5, 2.0, 0.5],
    [-2.0, -3.5, 0.3],
    [4.0, -2.5, 0.45],
    [0.0, 4.5, 0.25],
]
let CRATES: list[list[float]] = [[1.5, -4.0, 0.8], [-4.5, -1.0, 0.6], [4.5, 1.0, 0.7]]
const ROOM: float = 6.0

fn header(frame: str, ns: int) -> Header { return Header(make_stamp(ns), frame) }

fn tf(
    parent: str,
    child: str,
    x: float,
    y: float,
    z: float,
    yaw: float,
    ns: int
) -> TransformStamped {
    let t = TransformStamped(header(parent, ns), child)
    t.transform = Transform(
        Vector3(x, y, z),
        Quaternion(0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0))
    )
    return t
}

fn world_scene() -> Scene {
    let s = Scene()
    s.add_mesh(plane(2.0 * ROOM, 2.0 * ROOM), Material([0.5, 0.5, 0.5, 1.0]))
    let wall = Material([0.7, 0.7, 0.75, 1.0])
    s.add_mesh(box(2.0 * ROOM, 0.2, 1.5), wall, transform(quat(), vec3(0.0, ROOM, 0.75)))
    s.add_mesh(box(2.0 * ROOM, 0.2, 1.5), wall, transform(quat(), vec3(0.0, -ROOM, 0.75)))
    s.add_mesh(box(0.2, 2.0 * ROOM, 1.5), wall, transform(quat(), vec3(ROOM, 0.0, 0.75)))
    s.add_mesh(box(0.2, 2.0 * ROOM, 1.5), wall, transform(quat(), vec3(-ROOM, 0.0, 0.75)))
    for p in PILLARS {
        s.add_mesh(
            cylinder(p[2], 2.0, 32),
            Material([0.9, 0.3, 0.2, 1.0]),
            transform(quat(), vec3(p[0], p[1], 1.0))
        )
    }
    for c in CRATES {
        s.add_mesh(
            box(c[2], c[2], c[2]),
            Material([0.3, 0.6, 0.9, 1.0]),
            transform(quat(), vec3(c[0], c[1], c[2] / 2.0))
        )
    }
    return s
}

fn world_markers() -> MarkerArray {
    var out: list[Marker] = []
    var id = 0
    for p in PILLARS {
        let m = Marker(header("map", 0), "pillars", id, Marker.CYLINDER, Marker.ADD)
        m.pose = Pose(Point(p[0], p[1], 1.0), Quaternion())
        m.scale = Vector3(p[2] * 2.0, p[2] * 2.0, 2.0)
        m.color = ColorRGBA(0.9, 0.35, 0.25, 0.35)
        out.push(m)
        let label = Marker(header("map", 0), "labels", id, Marker.TEXT_VIEW_FACING, Marker.ADD)
        label.pose = Pose(Point(p[0], p[1], 2.3), Quaternion())
        label.scale = Vector3(0.0, 0.0, 0.3)
        label.color = ColorRGBA(1.0, 1.0, 1.0, 1.0)
        label.text = f"pillar {id}"
        out.push(label)
        id += 1
    }
    for c in CRATES {
        let m = Marker(header("map", 0), "crates", id, Marker.CUBE, Marker.ADD)
        m.pose = Pose(Point(c[0], c[1], c[2] / 2.0), Quaternion())
        m.scale = Vector3(c[2], c[2], c[2])
        m.color = ColorRGBA(0.3, 0.6, 0.95, 0.5)
        out.push(m)
        id += 1
    }
    var corners = Marker(header("map", 0), "room", 100, Marker.LINE_STRIP, Marker.ADD)
    corners.scale = Vector3(0.05, 0.0, 0.0)
    corners.color = ColorRGBA(1.0, 0.9, 0.2, 1.0)
    for k in [0, 1, 2, 3, 0] {
        let x = if k == 0 or k == 3 { -ROOM } else { ROOM }
        let y = if k < 2 { -ROOM } else { ROOM }
        corners.points.push(Point(x, y, 0.02))
    }
    out.push(corners)
    var goals = Marker(header("map", 0), "waypoints", 101, Marker.SPHERE_LIST, Marker.ADD)
    goals.scale = Vector3(0.2, 0.2, 0.2)
    for k in 0..8 {
        let a = k * math.PI / 4.0
        goals.points.push(Point(3.2 * math.cos(a), 3.2 * math.sin(a), 0.1))
        goals.colors.push(ColorRGBA(k / 8.0, 1.0 - k / 8.0, 1.0, 1.0))
    }
    out.push(goals)
    return MarkerArray(out)
}

fn occupancy(res: float) -> OccupancyGrid {
    let n = int(2.0 * ROOM / res)
    var cells: list[int] = []
    for r in 0..n {
        let y = -ROOM + (r + 0.5) * res
        for c in 0..n {
            let x = -ROOM + (c + 0.5) * res
            var v = 0
            if math.fabs(x) > ROOM - 0.15 or math.fabs(y) > ROOM - 0.15 { v = 100 }
            for p in PILLARS {
                if (x - p[0]) ** 2 + (y - p[1]) ** 2 < p[2] * p[2] { v = 100 }
            }
            for b in CRATES {
                if math.fabs(x - b[0]) < b[2] / 2.0 and math.fabs(y - b[1]) < b[2] / 2.0 { v = 100 }
            }
            if x > 2.0 and y > 4.0 and v == 0 { v = -1 }
            cells.push(v)
        }
    }
    let info = MapMetaData(make_stamp(0), res, n, n, Pose(Point(-ROOM, -ROOM, 0.0), Quaternion()))
    return OccupancyGrid(header("map", 0), info, cells)
}

#: The fake robot: drives a circle, moves its arm, scans and films the world, and serves one
#: interactive marker.
class FakeRobot {
    pub let ctx: Context
    pub let node: Node
    pub let rsp: RobotStatePublisher
    pub let world: Scene
    pub var feedback: int
    let _tf: TransformBroadcaster
    let _static: StaticTransformBroadcaster
    let _scan: any
    let _cloud: any
    let _odom: any
    let _image: any
    let _info: any
    let _markers: any
    let _path: any
    let _im: any
    let _lidar3d: Lidar
    let _lidar2d: Lidar
    let _camera: CameraSensor
    var _trail: list[Point]
    var _im_marker: InteractiveMarker

    pub fn init(self, ctx: Context) {
        self.ctx = ctx
        self.node = Node("fake_robot", "", ctx)
        self.rsp = RobotStatePublisher(ROBOT, "robot_state_publisher", ctx, "", false)
        self.world = world_scene()
        self.feedback = 0
        self._tf = TransformBroadcaster(self.node)
        self._static = StaticTransformBroadcaster(self.node)
        self._static.send_transform(tf("map", "odom", 0.0, 0.0, 0.0, 0.0, 0))
        self._scan = self.node.publisher(LaserScan, "/scan", qos: QoS.sensor_data())
        self._cloud = self.node.publisher(PointCloud2, "/points", qos: QoS.sensor_data())
        self._odom = self.node.publisher(Odometry, "/odom", qos: 10)
        self._image = self.node.publisher(Image, "/camera/image_raw", qos: QoS.sensor_data())
        self._info = self.node.publisher(CameraInfo, "/camera/camera_info", qos: QoS.sensor_data())
        self._markers = self.node.publisher(MarkerArray, "/visualization_marker_array", qos: 10)
        self._path = self.node.publisher(Path, "/plan", qos: 10)
        self._im = self.node.publisher(InteractiveMarkerUpdate, "/goal_marker/update", qos: 100)
        self.node.publisher(OccupancyGrid, "/map", qos: QoS.latched(1)).publish(occupancy(0.05))
        self.node.subscribe(
            InteractiveMarkerFeedback,
            "/goal_marker/feedback",
            self.on_feedback,
            qos: 100
        )
        self.node.service(
            GetInteractiveMarkers,
            "/goal_marker/get_interactive_markers",
            self.on_get
        )
        self._lidar3d = Lidar(
            32,
            1024,
            v_min: -0.35,
            v_max: 0.3,
            range_max: 20.0,
            noise: 0.01,
            with_points: true
        )
        self._lidar2d = Lidar(1, 720, v_min: 0.0, v_max: 0.0, range_max: 20.0)
        self._camera = CameraSensor(Intrinsics(320, 240, 220.0, 220.0, 159.5, 119.5))
        self._trail = []
        self._im_marker = self._goal_marker()
    }

    fn _goal_marker(self) -> InteractiveMarker {
        var im = InteractiveMarker(
            header("map", 0),
            Pose(Point(-3.0, 4.0, 0.3), Quaternion()),
            "goal",
            "drag the goal",
            0.8
        )
        var body = InteractiveMarkerControl("body", Quaternion(), 0, InteractiveMarkerControl.NONE)
        var m = Marker(header("", 0), "", 0, Marker.SPHERE, Marker.ADD)
        m.scale = Vector3(0.3, 0.3, 0.3)
        m.color = ColorRGBA(0.3, 1.0, 0.4, 1.0)
        body.markers = [m]
        body.always_visible = true
        let move_x = InteractiveMarkerControl(
            "move_x",
            Quaternion(),
            0,
            InteractiveMarkerControl.MOVE_AXIS
        )
        let move_y = InteractiveMarkerControl(
            "move_y",
            Quaternion(0.0, 0.0, 0.7071068, 0.7071068),
            0,
            InteractiveMarkerControl.MOVE_AXIS
        )
        let turn = InteractiveMarkerControl(
            "rotate_z",
            Quaternion(0.0, -0.7071068, 0.0, 0.7071068),
            0,
            InteractiveMarkerControl.ROTATE_AXIS
        )
        im.controls = [body, move_x, move_y, turn]
        return im
    }

    pub fn on_feedback(self, fb: InteractiveMarkerFeedback) -> void {
        self.feedback += 1
        if fb.event_type == InteractiveMarkerFeedback.POSE_UPDATE { self._im_marker.pose = fb.pose }
    }

    pub fn on_get(
        self,
        req: any,
        resp: GetInteractiveMarkers_Response
    ) -> GetInteractiveMarkers_Response {
        resp.sequence_number = 1
        resp.markers = [self._im_marker]
        return resp
    }

    #: The robot pose at `t` seconds: `[x, y, yaw]`.
    pub fn pose_at(self, t: float) -> list[float] {
        let w = 0.35
        return [2.4 * math.cos(w * t), 2.4 * math.sin(w * t), w * t + math.PI / 2.0]
    }

    fn _bytes(self, a: any, nbytes: int) -> bytes {
        return __prim__.bytes_from_typed(a.raw(), 0, nbytes)
    }

    #: Publish everything for time `t`; sensors run at 10 Hz (every third frame at 30 fps).
    pub fn step(self, t: float, frame: int) -> void {
        let ns = self.node.get_clock().now_ns()
        let p = self.pose_at(t)
        self._tf.send_transform(tf("odom", "base_link", p[0], p[1], 0.0, p[2], ns))
        self.rsp.publish_positions(
            {"shoulder": 1.2 * math.sin(0.8 * t), "elbow": 0.9 + 0.6 * math.sin(1.3 * t)},
            ns
        )
        if frame == 0 {
            self._markers.publish(world_markers())
            var plan = Path(header("map", ns))
            for k in 0..64 {
                let q = self.pose_at(t + k * 0.25)
                plan.poses.push(
                    PoseStamped(
                        header("map", ns),
                        Pose(
                            Point(q[0], q[1], 0.05),
                            Quaternion(0.0, 0.0, math.sin(q[2] / 2.0), math.cos(q[2] / 2.0))
                        )
                    )
                )
            }
            self._path.publish(plan)
        }
        if frame % 30 == 0 {
            self._im.publish(
                InteractiveMarkerUpdate(
                    "fake_robot",
                    frame + 1,
                    InteractiveMarkerUpdate.UPDATE,
                    [self._im_marker]
                )
            )
        }
        if frame % 3 != 0 { return }
        let yaw = p[2]
        let q = quat(0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0))
        let c = math.cos(yaw)
        let s = math.sin(yaw)
        let laser = transform(q, vec3(p[0] + 0.25 * c, p[1] + 0.25 * s, 0.3))
        if has_raytracing() {
            self._lidar3d.scan(self.world, laser)
            let n = 32 * 1024
            let fields = [
                PointField("x", 0, 7, 1),
                PointField("y", 4, 7, 1),
                PointField("z", 8, 7, 1),
                PointField("intensity", 12, 7, 1),
            ]
            self._cloud.publish(
                PointCloud2(
                    header("laser", ns),
                    1,
                    n,
                    fields,
                    false,
                    16,
                    16 * n,
                    self._bytes(self._lidar3d.points, 16 * n),
                    false
                )
            )
            self._lidar2d.scan(self.world, laser)
            var ranges: list[float] = []
            for r in self._lidar2d.ranges.raw()[0:720] {
                ranges.push(if r > 0.0 and r < 100.0 { r } else { float("inf") })
            }
            let inc = 2.0 * math.PI / 720.0
            self._scan.publish(
                LaserScan(
                    header("laser", ns),
                    -math.PI,
                    math.PI - inc,
                    inc,
                    0.0,
                    0.1,
                    0.1,
                    20.0,
                    ranges,
                    []
                )
            )
        }
        let cam = transform(q, vec3(p[0] + 0.33 * c, p[1] + 0.33 * s, 0.2))
        self._camera.render(self.world, cam)
        let k = self._camera.intrinsics
        self._image.publish(
            Image(
                header("camera_optical", ns),
                k.height,
                k.width,
                "rgba8",
                0,
                k.width * 4,
                self._bytes(self._camera.rgb(), k.width * k.height * 4)
            )
        )
        var info = CameraInfo(header("camera_optical", ns), k.height, k.width)
        info.k = [k.fx, 0.0, k.cx, 0.0, k.fy, k.cy, 0.0, 0.0, 1.0]
        self._info.publish(info)
        var odom = Odometry(header("odom", ns), "base_link")
        odom.pose.pose = Pose(
            Point(p[0], p[1], 0.0),
            Quaternion(0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0))
        )
        self._odom.publish(odom)
    }
}

fn _arg(args: list[str], flag: str, fallback: str) -> str {
    for i in 0..args.len() - 1 {
        if args[i] == flag { return args[i + 1] }
    }
    return fallback
}

fn main() -> void {
    if not is_available() {
        print("jaiviz_demo: no Metal GPU, nothing to record")
        return
    }
    let args = argv()
    let here = FsPath(__prim__.function_source(main)[0]).parent().parent().text
    let out = _arg(args, "--out", f"{here}/media")
    let seconds = float(_arg(args, "--seconds", "12"))
    let size = _arg(args, "--size", "1280x720").split("x")
    FsPath(out).mkdir(parents: true, exist_ok: true)
    let fps = 30.0
    let ctx = Context(args: [], time: TimeSource.manual_at(1_000_000_000))
    let app = VizApp(int(size[0]), int(size[1]), fixed_frame: "map", context: ctx)
    let robot = FakeRobot(ctx)
    app.executor.add_node(robot.node)
    app.executor.add_node(robot.rsp)
    app.add_display("Grid", props: {"cell_count": 14})
    app.add_display("Map", props: {"topic": "/map"})
    app.add_display("RobotModel")
    app.add_display("TF", props: {"marker_scale": 1.5, "show_names": false})
    app.add_display(
        "PointCloud2",
        props: {"topic": "/points", "color_transformer": "AxisColor", "point_size": 2.0}
    )
    app.add_display(
        "LaserScan",
        props: {
            "topic": "/scan",
            "color_transformer": "FlatColor",
            "color": [255, 40, 40],
            "point_size": 4.0,
        }
    )
    app.add_display("MarkerArray")
    app.add_display(
        "Odometry",
        props: {
            "keep": 40,
            "shaft_length": 0.4,
            "head_length": 0.15,
            "shaft_radius": 0.02,
            "head_radius": 0.05,
        }
    )
    app.add_display("Path", props: {"topic": "/plan", "color": [80, 200, 255]})
    app.add_display("InteractiveMarkers", props: {"topic_ns": "/goal_marker"})
    app.add_display(
        "Camera",
        props: {"topic": "/camera/image_raw", "max_width": 320, "max_height": 240}
    )
    app.add_display("Pose", props: {"topic": "/goal_pose", "color": [255, 60, 220]})
    app.view.distance = 15.0
    app.view.pitch = 0.75
    app.view.yaw = 0.6
    app.save(f"{out}/jaiviz_demo.jaiviz.yaml")
    var frame = 0
    let total = int(seconds * fps)
    fn step(t: float) -> void {
        ctx.domain.time.advance(1.0 / fps)
        robot.step(t, frame)
        app.view.yaw = 0.6 + 0.12 * t
        frame += 1
    }
    let goal_at = int(total * 0.45)
    let drag_at = int(total * 0.65)
    fn scripted(t: float) -> void {
        step(t)
        let f = frame - 1
        if f == goal_at {
            app.tools.select(app, "2D Goal Pose")
            let a = app.project(1.5, -1.5, 0.0) ?? [0.0, 0.0]
            let b = app.project(2.5, -1.0, 0.0) ?? [0.0, 0.0]
            app.handle(
                [
                    Event.MouseDown(0, int(a[0]), int(a[1])),
                    Event.MouseMove(int(b[0]), int(b[1])),
                    Event.MouseUp(0, int(b[0]), int(b[1])),
                ]
            )
        }
        if f == drag_at {
            app.tools.select(app, "Interact")
            let a = app.project(-3.0 + 0.8 * 0.675, 4.0, 0.3) ?? [0.0, 0.0]
            app.handle([Event.MouseDown(0, int(a[0]), int(a[1]))])
        }
        if f > drag_at and f < drag_at + 30 {
            let b = app.project(-3.0 + 0.8 * 0.675 + (f - drag_at) * 0.05, 4.0, 0.3) ?? [0.0, 0.0]
            app.handle([Event.MouseMove(int(b[0]), int(b[1]))])
        }
        if f == drag_at + 30 { app.handle([Event.MouseUp(0, 0, 0)]) }
    }
    let video = f"{out}/jaiviz_demo.mp4"
    let sheet = f"{out}/jaiviz_demo_sheet.png"
    let n = app.record(seconds, fps, video, f"{out}/jaiviz_demo_last.png", scripted, sheet)
    print(f"jaiviz_demo: {n} frames -> {video}")
    print(f"jaiviz_demo: contact sheet -> {sheet}")
    print(f"jaiviz_demo: interactive marker feedback received by the robot: {robot.feedback}")
    for d in app.displays {
        for line in d.status_lines() { print(f"  {d.name}: {line}") }
    }
    app.close()
}
