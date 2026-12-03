#: robot_state_publisher for jaiROS: publishes a URDF on `/robot_description` (latched), its fixed joints
#: on `/tf_static`, and the moving joints on `/tf` for every `sensor_msgs/JointState` it receives.
from jairos.msg.sensor_msgs import JointState
from jairos.msg.std_msgs import String
from jairos.node import Node
from jairos.qos import Durability, QoS
from jairos.tf2.buffer import stamp_ns
from jairos.tf2.ros import StaticTransformBroadcaster, TransformBroadcaster
from .kinematics import KinematicModel
from .parser import parse

#: The robot_state_publisher node: give it the URDF text, then joint states arrive on `joint_states`
#: (or call `publish_positions` directly).
#:
#: ```
#: let rsp = RobotStatePublisher(urdf_text)
#: rsp.publish_positions({"shoulder": 0.5}, rsp.get_clock().now_ns())
#: ```
pub class RobotStatePublisher extends Node {
    pub let model: KinematicModel
    pub let description: str
    pub var prefix: str
    pub var published: int
    var _tf: TransformBroadcaster
    var _static: StaticTransformBroadcaster
    var _desc: any

    #: A publisher for `urdf` (URDF XML) named `name` in context `ctx`, prefixing frames with `frame_prefix`.
    pub fn init(
        self,
        urdf: str,
        name: str = "robot_state_publisher",
        ctx: any = null,
        frame_prefix: str = "",
        subscribe_joint_states: bool = true
    ) {
        super.init(name, "", ctx)
        self.description = urdf
        self.model = KinematicModel(parse(urdf))
        self.prefix = frame_prefix
        self.published = 0
        self._tf = TransformBroadcaster(self)
        self._static = StaticTransformBroadcaster(self)
        self._desc = self.publisher(
            String,
            "robot_description",
            qos: QoS(1, durability: Durability.TRANSIENT_LOCAL)
        )
        self._desc.publish(String(data: urdf))
        let fixed = self.model.static_transforms(0, frame_prefix)
        if fixed.len() > 0 { self._static.send_transform(fixed) }
        if subscribe_joint_states {
            self.subscribe(JointState, "joint_states", self.on_joint_states, qos: 10)
        }
    }

    #: Callback for `joint_states`.
    pub fn on_joint_states(self, msg: JointState) -> void {
        var positions: dict[str, float] = {}
        for (i, n) in msg.name.enumerate() {
            if i < msg.position.len() { positions[n] = msg.position[i] }
        }
        let ns = stamp_ns(msg.header.stamp)
        self.publish_positions(positions, if ns > 0 { ns } else { self.get_clock().now_ns() })
    }

    #: Publish the moving joints at `positions`, stamped `stamp_ns`.
    pub fn publish_positions(self, positions: dict[str, float], stamp_ns: int) -> void {
        let moving = self.model.moving_transforms(positions, stamp_ns, self.prefix)
        if moving.len() > 0 { self._tf.send_transform(moving) }
        self.published += 1
    }
}
