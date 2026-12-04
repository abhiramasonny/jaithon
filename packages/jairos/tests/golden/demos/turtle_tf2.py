"""rclpy twins of turtle_tf2_cpp's turtle_tf2_broadcaster and turtle_tf2_listener (turtle_tf2 is
not installed in the Jazzy env), used to record goldens: the broadcaster publishes world ->
<turtlename> from /<turtlename>/pose; the listener spawns turtle2 and steers it toward target_frame.
"""

import math
import sys

import rclpy
import rclpy.time
import rclpy.executors
from geometry_msgs.msg import TransformStamped, Twist
from rclpy.node import Node
from tf2_ros import Buffer, TransformBroadcaster, TransformException, TransformListener
from turtlesim.msg import Pose
from turtlesim.srv import Spawn


class FramePublisher(Node):
    def __init__(self):
        super().__init__("turtle_tf2_frame_publisher")
        self.turtlename = (
            self.declare_parameter("turtlename", "turtle")
            .get_parameter_value()
            .string_value
        )
        self.broadcaster = TransformBroadcaster(self)
        self.create_subscription(Pose, f"/{self.turtlename}/pose", self.on_pose, 1)

    def on_pose(self, msg):
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = "world"
        t.child_frame_id = self.turtlename
        t.transform.translation.x = msg.x
        t.transform.translation.y = msg.y
        t.transform.translation.z = 0.0
        t.transform.rotation.z = math.sin(msg.theta / 2)
        t.transform.rotation.w = math.cos(msg.theta / 2)
        self.broadcaster.sendTransform(t)


class FrameListener(Node):
    def __init__(self):
        super().__init__("turtle_tf2_frame_listener")
        self.target = self.declare_parameter("target_frame", "turtle1").get_parameter_value().string_value
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        self.spawner = self.create_client(Spawn, "spawn")
        self.service_ready = False
        self.spawned = False
        self.pub = self.create_publisher(Twist, "turtle2/cmd_vel", 1)
        self.create_timer(1.0, self.on_timer)

    def on_timer(self):
        if self.service_ready:
            if not self.spawned:
                self.get_logger().info("Successfully spawned")
                self.spawned = True
                return
            try:
                t = self.buffer.lookup_transform("turtle2", self.target, rclpy.time.Time())
            except TransformException as ex:
                self.get_logger().info(f"Could not transform turtle2 to {self.target}: {ex}")
                return
            msg = Twist()
            msg.angular.z = 1.0 * math.atan2(t.transform.translation.y, t.transform.translation.x)
            msg.linear.x = 0.5 * math.sqrt(t.transform.translation.x ** 2 + t.transform.translation.y ** 2)
            self.pub.publish(msg)
        elif self.spawner.service_is_ready():
            req = Spawn.Request(x=4.0, y=2.0, theta=0.0, name="turtle2")
            self.spawner.call_async(req).add_done_callback(self.on_spawned)
        else:
            self.get_logger().info("Service is not ready")

    def on_spawned(self, future):
        if future.result().name == "turtle2":
            self.service_ready = True
        else:
            self.get_logger().error("Service callback result mismatch")


def main():
    rclpy.init(args=sys.argv)
    node = FrameListener() if sys.argv[1] == "turtle_tf2_listener" else FramePublisher()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass


main()
