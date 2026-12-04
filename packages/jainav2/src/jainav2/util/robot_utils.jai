#: nav2_util robot_utils: current robot pose and pose transforms through a tf2 buffer, plus tf2::getYaw.
from std.math import atan2
from jairos.msg.geometry_msgs import PoseStamped, Pose, Quaternion, TransformStamped
from jairos.tf2.convert import do_transform_pose
from jairos.log import get_logger

#: tf2::getYaw of a quaternion message.
pub fn yaw_of(q: any) -> float {
    let sqw = q.w * q.w
    let sqx = q.x * q.x
    let sqy = q.y * q.y
    let sqz = q.z * q.z
    let sarg = -2.0 * (q.x * q.z - q.w * q.y) / (sqx + sqy + sqz + sqw)
    if sarg <= -0.99999 { return -2.0 * atan2(q.y, q.x) }
    if sarg >= 0.99999 { return 2.0 * atan2(q.y, q.x) }
    return atan2(2.0 * (q.x * q.y + q.w * q.z), sqw + sqx - sqy - sqz)
}

fn _stamp_ns(t: any) -> int { return t.sec * 1000000000 + t.nanosec }

#: `input` expressed in `target_frame` (tf2_ros::Buffer::transform at the pose's stamp), or null on any tf error.
pub fn transform_pose_in_target_frame(
    input: PoseStamped,
    tf: any,
    target_frame: str,
    timeout: float
) -> PoseStamped? {
    try {
        let t: TransformStamped = tf.lookup_transform(
            target_frame,
            input.header.frame_id,
            _stamp_ns(input.header.stamp)
        )
        let out = PoseStamped()
        out.header.frame_id = target_frame
        out.header.stamp = t.header.stamp
        out.pose = do_transform_pose(input.pose, t)
        return out
    } catch e: Error {
        get_logger("transformPoseInTargetFrame").error(
            f"Failed to transform from {input.header.frame_id} to {target_frame}: {e.message}"
        )
        return null
    }
}

#: The identity pose of `robot_frame` in `global_frame` at time 0 (latest), or null.
pub fn get_current_pose(
    tf: any,
    global_frame: str,
    robot_frame: str,
    timeout: float
) -> PoseStamped? {
    let p = PoseStamped()
    p.header.frame_id = robot_frame
    p.pose.orientation.w = 1.0
    return transform_pose_in_target_frame(p, tf, global_frame, timeout)
}

#: The transform taking `source` to `target` at the latest time, or null (nav2_util::getTransform).
pub fn get_transform(source: str, target: str, tf: any) -> TransformStamped? {
    if source == target {
        let t = TransformStamped()
        t.transform.rotation.w = 1.0
        return t
    }
    try {
        return tf.lookup_transform(target, source, 0)
    } catch e: Error {
        get_logger("getTransform").error(
            f"Failed to get \"{source}\"->\"{target}\" frame transform: {e.message}"
        )
        return null
    }
}
