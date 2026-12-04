#: The turtle tf2 tutorial of ROS 2 (geometry_tutorials `turtle_tf2_cpp`) on the jaiROS turtlesim:
#: `turtle_tf2_broadcaster` publishes world -> <turtlename> from the turtle's pose, and
#: `turtle_tf2_listener` spawns turtle2 and steers it toward `target_frame`.
import jairos as ros
from std.math import sin, cos, atan2, sqrt
from jairos import Node
from jairos.component import register_component
from jairos.msg.geometry_msgs import TransformStamped, Twist
from jairos.msg.turtlesim import Pose, Spawn
from jairos.tf2.buffer import BufferCore
from jairos.tf2.ros import TransformBroadcaster, TransformListener
from jairos.tf2.errors import TransformException

#: `turtle_tf2_broadcaster`: world -> `turtlename` for every pose of `/<turtlename>/pose`.
pub class FramePublisher extends Node {
    pub var turtlename: str
    pub var broadcaster: TransformBroadcaster

    pub fn init(self) {
        super.init("turtle_tf2_frame_publisher")
        self.turtlename = self.declare_parameter("turtlename", "turtle").value
        self.broadcaster = TransformBroadcaster(self)
        self.subscribe(Pose, f"/{self.turtlename}/pose", self.on_pose, qos: 10)
    }

    #: One pose.
    pub fn on_pose(self, msg: Pose) -> void {
        let t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = "world"
        t.child_frame_id = self.turtlename
        t.transform.translation.x = msg.x
        t.transform.translation.y = msg.y
        t.transform.translation.z = 0.0
        t.transform.rotation.z = sin(msg.theta / 2.0)
        t.transform.rotation.w = cos(msg.theta / 2.0)
        self.broadcaster.send_transform(t)
    }
}

#: `turtle_tf2_listener`: spawns turtle2 at (4, 2) and once a second turns and drives it toward
#: `target_frame` (default turtle1).
pub class FrameListener extends Node {
    pub var target: str
    pub var buffer: BufferCore
    pub var listener: TransformListener
    pub var spawner: any
    pub var pub_: any
    pub var service_ready: bool
    pub var spawned: bool
    pub var requested: bool

    pub fn init(self) {
        super.init("turtle_tf2_frame_listener")
        self.target = self.declare_parameter("target_frame", "turtle1").value
        self.buffer = BufferCore()
        self.listener = TransformListener(self.buffer, self)
        self.spawner = self.client(Spawn, "spawn")
        self.pub_ = self.publisher(Twist, "turtle2/cmd_vel", qos: 1)
        self.service_ready = false
        self.spawned = false
        self.requested = false
        self.create_wall_timer(ros.sec(1.0), self.on_timer)
    }

    #: Spawn first, then steer.
    pub fn on_timer(self) -> void {
        if self.service_ready {
            if not self.spawned {
                self.get_logger().info("Successfully spawned")
                self.spawned = true
                return
            }
            var t: TransformStamped? = null
            try {
                t = self.buffer.lookup_transform("turtle2", self.target, 0)
            } catch ex: TransformException {
                self.get_logger().info(
                    f"Could not transform turtle2 to {self.target}: {ex.message}"
                )
                return
            }
            let tr = t.transform.translation
            let msg = Twist()
            msg.angular.z = 1.0 * atan2(tr.y, tr.x)
            msg.linear.x = 0.5 * sqrt(tr.x * tr.x + tr.y * tr.y)
            self.pub_.publish(msg)
        } elif self.spawner.service_is_ready() {
            if self.requested { return }
            self.requested = true
            self.spawner.call_async(Spawn.Request(x: 4.0, y: 2.0, theta: 0.0, name: "turtle2")).then(
                self.on_spawned
            )
        } else {
            self.get_logger().info("Service is not ready")
        }
    }

    #: The spawn answer.
    pub fn on_spawned(self, result: any) -> void {
        if result.name == "turtle2" {
            self.service_ready = true
        } else {
            self.get_logger().error("Service callback result mismatch")
        }
    }
}

register_component("turtle_tf2_cpp::FramePublisher", FramePublisher)
register_component("turtle_tf2_cpp::FrameListener", FrameListener)
