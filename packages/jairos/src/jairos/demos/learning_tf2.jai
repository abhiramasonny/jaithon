#: The tf2 tutorial broadcasters of ROS 2's `learning_tf2_cpp` that need no turtlesim:
#: `static_turtle_tf2_broadcaster child x y z roll pitch yaw` and `fixed_frame_tf2_broadcaster`.
import jairos as ros
from jairos import Node
from jairos.tf2.ros import TransformBroadcaster, StaticTransformBroadcaster
from jairos.component import register_component
from jairos.msg.geometry_msgs import TransformStamped
from jairos.tf2.math import quaternion_from_euler

#: Publishes `world` -> `child` once, latched.
pub class StaticFramePublisher extends Node {
    pub var broadcaster: StaticTransformBroadcaster?

    pub fn init(self) {
        let args = ros.default_context().args.unparsed
        super.init("static_turtle_tf2_broadcaster")
        self.broadcaster = null
        if args.len() != 7 {
            ros.get_logger("rclcpp").info(
                "Invalid number of parameters\nusage: $ ros2 run learning_tf2_cpp static_turtle_tf2_broadcaster child_frame_name x y z roll pitch yaw"
            )
            self.context.shutdown("bad arguments")
            return
        }
        if args[0] == "world" {
            ros.get_logger("rclcpp").info("Your static turtle name cannot be 'world'")
            self.context.shutdown("bad arguments")
            return
        }
        let t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = "world"
        t.child_frame_id = args[0]
        t.transform.translation.x = args[1].to_float() ?? 0.0
        t.transform.translation.y = args[2].to_float() ?? 0.0
        t.transform.translation.z = args[3].to_float() ?? 0.0
        let q = quaternion_from_euler(
            args[4].to_float() ?? 0.0,
            args[5].to_float() ?? 0.0,
            args[6].to_float() ?? 0.0
        )
        t.transform.rotation.x = q[0]
        t.transform.rotation.y = q[1]
        t.transform.rotation.z = q[2]
        t.transform.rotation.w = q[3]
        let b = StaticTransformBroadcaster(self)
        b.send_transform(t)
        self.broadcaster = b
    }
}

#: Broadcasts `carrot1` 2 m to the left of `turtle1` at 10 Hz.
pub class FixedFrameBroadcaster extends Node {
    pub var broadcaster: TransformBroadcaster

    pub fn init(self) {
        super.init("fixed_frame_tf2_broadcaster")
        self.broadcaster = TransformBroadcaster(self)
        self.create_wall_timer(ros.ms(100), self.on_timer)
    }

    #: Send the transform with the current stamp.
    pub fn on_timer(self) -> void {
        let t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = "turtle1"
        t.child_frame_id = "carrot1"
        t.transform.translation.y = 2.0
        t.transform.rotation.w = 1.0
        self.broadcaster.send_transform(t)
    }
}

register_component("learning_tf2_cpp::StaticFramePublisher", StaticFramePublisher)
register_component("learning_tf2_cpp::FixedFrameBroadcaster", FixedFrameBroadcaster)
