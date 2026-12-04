"""rclpy twins of geometry_tutorials' learning_tf2_cpp nodes (not installed in the Jazzy env), used
to record tf2 goldens: `static_turtle_tf2_broadcaster child x y z roll pitch yaw` and
`fixed_frame_tf2_broadcaster` (carrot1 2 m to the left of turtle1 at 10 Hz).
"""

import math
import sys

import rclpy
import rclpy.executors
from geometry_msgs.msg import TransformStamped
from rclpy.node import Node
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster


def quaternion_from_euler(ai, aj, ak):
    ci, si = math.cos(ai / 2), math.sin(ai / 2)
    cj, sj = math.cos(aj / 2), math.sin(aj / 2)
    ck, sk = math.cos(ak / 2), math.sin(ak / 2)
    cc, cs, sc, ss = ci * ck, ci * sk, si * ck, si * sk
    return [cj * sc - sj * cs, cj * ss + sj * cc, cj * cs - sj * sc, cj * cc + sj * ss]


class StaticFramePublisher(Node):
    def __init__(self, args):
        super().__init__("static_turtle_tf2_broadcaster")
        self.broadcaster = StaticTransformBroadcaster(self)
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = "world"
        t.child_frame_id = args[0]
        t.transform.translation.x = float(args[1])
        t.transform.translation.y = float(args[2])
        t.transform.translation.z = float(args[3])
        q = quaternion_from_euler(float(args[4]), float(args[5]), float(args[6]))
        t.transform.rotation.x, t.transform.rotation.y = q[0], q[1]
        t.transform.rotation.z, t.transform.rotation.w = q[2], q[3]
        self.broadcaster.sendTransform(t)


class FixedFrameBroadcaster(Node):
    def __init__(self):
        super().__init__("fixed_frame_tf2_broadcaster")
        self.broadcaster = TransformBroadcaster(self)
        self.timer = self.create_timer(0.1, self.on_timer)

    def on_timer(self):
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = "turtle1"
        t.child_frame_id = "carrot1"
        t.transform.translation.y = 2.0
        t.transform.rotation.w = 1.0
        self.broadcaster.sendTransform(t)


def main():
    rclpy.init()
    which, args = sys.argv[1], sys.argv[2:]
    if which == "static_turtle_tf2_broadcaster":
        if len(args) != 7:
            rclpy.logging.get_logger("rclcpp").info(
                "Invalid number of parameters\nusage: $ ros2 run learning_tf2_cpp "
                "static_turtle_tf2_broadcaster child_frame_name x y z roll pitch yaw"
            )
            return 1
        if args[0] == "world":
            rclpy.logging.get_logger("rclcpp").info(
                "Your static turtle name cannot be 'world'"
            )
            return 2
        node = StaticFramePublisher(args)
    else:
        node = FixedFrameBroadcaster()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    return 0


sys.exit(main())
