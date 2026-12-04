#: A small jaiROS system in one process: the turtlesim node, a patrol node that drives turtle1
#: around a star with a P controller and recolors its pen per leg through a service, a tf2
#: broadcaster for both turtles, and a chaser that spawns turtle2 and follows turtle1 by looking up
#: the transform between them. Writes the final canvas to turtle_patrol.png.
#:
#:     jaithon run examples/turtle_patrol/main.jai -- [--out turtle_patrol.png] [--laps 2]
#:
#: Every topic, service and parameter is the real ROS 2 one, so `jros topic echo /turtle1/pose`
#: or `ros2 topic echo` (through the bridge) work against it while it runs.
import jairos as ros
from jairos import Node, SingleThreadedExecutor
from jairos.demos.turtlesim import Turtlesim, topic_qos
from jairos.msg.geometry_msgs import TransformStamped, Twist
from jairos.msg.turtlesim import Pose, SetPen, Spawn
from jairos.tf2.buffer import BufferCore
from jairos.tf2.errors import TransformException
from jairos.tf2.ros import TransformBroadcaster, TransformListener
from std.io import write_bytes
from std.math import PI, TAU, atan2, cos, sin, sqrt
from std.os import argv

let PEN_COLORS = [[255, 90, 60], [255, 200, 40], [80, 220, 120], [60, 170, 255], [200, 100, 255]]

fn wrap(angle: float) -> float {
    var a = angle
    while a > PI { a -= TAU }
    while a < -PI { a += TAU }
    return a
}

class Patrol extends Node {
    pub var waypoints: list[list[float]]
    pub var leg: int
    pub var laps_done: int
    pub var laps: int
    var pose: Pose?
    var cmd: any
    var pen: any
    var gain_linear: float
    var gain_angular: float

    fn init(self, laps: int) {
        super.init("patrol")
        self.laps = laps
        self.gain_linear = self.declare_parameter("gain_linear", 1.6).value
        self.gain_angular = self.declare_parameter("gain_angular", 6.0).value
        let radius: float = self.declare_parameter("radius", 4.0).value
        self.waypoints = []
        for k in 0..5 {
            let a = PI / 2.0 + float(k * 2) * TAU / 5.0
            self.waypoints.push([5.544 + radius * cos(a), 5.544 + radius * sin(a)])
        }
        self.leg = 0
        self.laps_done = 0
        self.pose = null
        self.cmd = self.publisher(Twist, "turtle1/cmd_vel", qos: topic_qos())
        self.pen = self.client(SetPen, "turtle1/set_pen")
        self.subscribe(Pose, "turtle1/pose", self.on_pose, qos: topic_qos())
        self.create_wall_timer(ros.ms(16), self.on_timer)
    }

    fn on_pose(self, pose: Pose) -> void { self.pose = pose }

    pub fn set_pen(self, leg: int) -> void {
        let c = PEN_COLORS[leg % PEN_COLORS.len()]
        let _pending = self.pen.call_async(
            SetPen.Request(r: c[0], g: c[1], b: c[2], width: 4, off: 0)
        )
    }

    pub fn done(self) -> bool { return self.laps_done >= self.laps }

    fn on_timer(self) -> void {
        let p = self.pose
        if p == null or self.done() { return }
        let goal = self.waypoints[self.leg]
        let dx = goal[0] - p.x
        let dy = goal[1] - p.y
        let distance = sqrt(dx * dx + dy * dy)
        let heading = wrap(atan2(dy, dx) - p.theta)
        let t = Twist()
        if distance < 0.08 {
            self.leg = (self.leg + 1) % self.waypoints.len()
            if self.leg == 0 { self.laps_done += 1 }
            self.set_pen(self.leg)
            if not self.done() {
                self.get_logger().info(
                    f"corner reached; leg {self.leg + 1} of lap {self.laps_done + 1}"
                )
            }
        } else {
            t.angular.z = self.gain_angular * heading
            t.linear.x = if abs(heading) > 0.35 {
                0.0
            } else {
                min(2.5, self.gain_linear * distance)
            }
        }
        self.cmd.publish(t)
    }
}

class Broadcaster extends Node {
    var tf: TransformBroadcaster

    fn init(self) {
        super.init("turtle_tf2_broadcaster")
        self.tf = TransformBroadcaster(self)
        self.subscribe(Pose, "turtle1/pose", |m| self.send("turtle1", m), qos: 10)
        self.subscribe(Pose, "turtle2/pose", |m| self.send("turtle2", m), qos: 10)
    }

    fn send(self, frame: str, pose: Pose) -> void {
        let t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = "world"
        t.child_frame_id = frame
        t.transform.translation.x = pose.x
        t.transform.translation.y = pose.y
        t.transform.rotation.z = sin(pose.theta / 2.0)
        t.transform.rotation.w = cos(pose.theta / 2.0)
        self.tf.send_transform(t)
    }
}

class Chaser extends Node {
    var buffer: BufferCore
    var listener: TransformListener
    var cmd: any
    var spawned: bool
    pub var closest: float

    fn init(self) {
        super.init("chaser")
        self.buffer = BufferCore()
        self.listener = TransformListener(self.buffer, self)
        self.cmd = self.publisher(Twist, "turtle2/cmd_vel", qos: 1)
        self.spawned = false
        self.closest = 1e9
        let spawner = self.client(Spawn, "spawn")
        spawner.call_async(Spawn.Request(x: 1.0, y: 1.0, theta: 0.0, name: "turtle2")).then(
            self.on_spawned
        )
        self.create_wall_timer(ros.ms(50), self.on_timer)
    }

    fn on_spawned(self, result: any) -> void {
        self.spawned = result.name == "turtle2"
        self.get_logger().info(f"spawned {result.name}")
    }

    fn on_timer(self) -> void {
        if not self.spawned { return }
        var tf: TransformStamped? = null
        try {
            tf = self.buffer.lookup_transform("turtle2", "turtle1", 0)
        } catch _e: TransformException {
            return
        }
        let d = tf.transform.translation
        let distance = sqrt(d.x * d.x + d.y * d.y)
        self.closest = min(self.closest, distance)
        let t = Twist()
        t.angular.z = 4.0 * atan2(d.y, d.x)
        t.linear.x = min(1.6, 0.9 * distance)
        self.cmd.publish(t)
    }
}

fn main() -> int {
    let args = argv()
    var out = "turtle_patrol.png"
    var laps = 2
    for k in 0..args.len() - 1 {
        if args[k] == "--out" { out = args[k + 1] }
        if args[k] == "--laps" { laps = args[k + 1].to_int() ?? 2 }
    }
    ros.init()
    let sim = Turtlesim()
    let patrol = Patrol(laps)
    let chaser = Chaser()
    let ex = SingleThreadedExecutor()
    for node in [sim, patrol, Broadcaster(), chaser] { ex.add_node(node) }
    patrol.set_pen(0)
    while ros.ok() and not patrol.done() { ex.spin_once(0.1) }
    write_bytes(out, sim.render())
    print(f"{laps} laps of the star; the chaser came within {chaser.closest:.2f} m of turtle1")
    print(f"wrote {out}")
    ros.shutdown()
    return 0
}
