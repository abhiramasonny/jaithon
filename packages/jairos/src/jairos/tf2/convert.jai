#: Carry geometry_msgs values through a TransformStamped, as tf2_geometry_msgs does, and `transform` through a buffer.
from jairos.msg.geometry_msgs import Point, Vector3, Quaternion, Pose, Wrench, Twist, TransformStamped, PoseWithCovariance
from jairos.msg.geometry_msgs import PointStamped, Vector3Stamped, QuaternionStamped, PoseStamped, WrenchStamped, TwistStamped
from jairos.msg.std_msgs import Header
from .math import Vector3 as Vec, Quaternion as Quat, Transform
from .buffer import BufferCore, stamp_ns

fn _tf(t: TransformStamped) -> Transform { return Transform.from_msg(t.transform) }

fn _out_header(t: TransformStamped) -> Header { return Header(t.header.stamp, t.header.frame_id) }

#: `point` in the frame `transform` leads to: rotated, then translated.
pub fn do_transform_point(point: Point, transform: TransformStamped) -> Point {
    return _tf(transform).apply_point(Vec.from_msg(point)).to_point()
}

#: `vector` rotated into the frame `transform` leads to; a free vector is not translated.
pub fn do_transform_vector3(vector: Vector3, transform: TransformStamped) -> Vector3 {
    return _tf(transform).apply_vector(Vec.from_msg(vector)).to_msg()
}

#: `orientation` expressed in the frame `transform` leads to.
pub fn do_transform_quaternion(orientation: Quaternion, transform: TransformStamped) -> Quaternion {
    let t = Transform(Vec(), Quat.from_msg(orientation))
    return (Transform(Vec(), _tf(transform).rotation) * t).rotation.to_msg()
}

#: `pose` in the frame `transform` leads to.
pub fn do_transform_pose(pose: Pose, transform: TransformStamped) -> Pose {
    let moved = _tf(transform) *
        Transform(Vec.from_msg(pose.position), Quat.from_msg(pose.orientation))
    return Pose(moved.origin.to_point(), moved.rotation.to_msg())
}

#: A wrench with the force rotated and the torque rotated plus the moment of the rotated force about the new origin.
pub fn do_transform_wrench(wrench: Wrench, transform: TransformStamped) -> Wrench {
    let t = _tf(transform)
    let force = t.apply_vector(Vec.from_msg(wrench.force))
    let torque = t.apply_vector(Vec.from_msg(wrench.torque)) + t.origin.cross(force)
    return Wrench(force.to_msg(), torque.to_msg())
}

#: A twist with the angular part rotated and the linear part rotated plus the velocity the rotation gives at the new origin.
pub fn do_transform_twist(twist: Twist, transform: TransformStamped) -> Twist {
    let t = _tf(transform)
    let angular = t.apply_vector(Vec.from_msg(twist.angular))
    let linear = t.apply_vector(Vec.from_msg(twist.linear)) + t.origin.cross(angular)
    return Twist(linear.to_msg(), angular.to_msg())
}

#: A 6x6 row-major pose covariance rotated by the transform's rotation: `R cov R^T` with `R` repeated on the diagonal blocks.
pub fn transform_covariance(covariance: list[float], transform: TransformStamped) -> list[float] {
    let r = _tf(transform).rotation.to_matrix()
    var big: list[float] = [0.0] * 36
    for i in 0..3 {
        for j in 0..3 {
            big[i * 6 + j] = r[i * 3 + j]
            big[(i + 3) * 6 + j + 3] = r[i * 3 + j]
        }
    }
    var mid: list[float] = [0.0] * 36
    for i in 0..6 {
        for j in 0..6 {
            var sum = 0.0
            for k in 0..6 { sum += big[i * 6 + k] * covariance[k * 6 + j] }
            mid[i * 6 + j] = sum
        }
    }
    var out: list[float] = [0.0] * 36
    for i in 0..6 {
        for j in 0..6 {
            var sum = 0.0
            for k in 0..6 { sum += mid[i * 6 + k] * big[j * 6 + k] }
            out[i * 6 + j] = sum
        }
    }
    return out
}

#: A pose with covariance in the frame `transform` leads to.
pub fn do_transform_pose_with_covariance(
    pose: PoseWithCovariance,
    transform: TransformStamped
) -> PoseWithCovariance {
    return PoseWithCovariance(
        do_transform_pose(pose.pose, transform),
        transform_covariance(pose.covariance, transform)
    )
}

#: Transform any stamped geometry message (PointStamped, Vector3Stamped, QuaternionStamped, PoseStamped, WrenchStamped, TwistStamped);
#: the result carries the transform's frame and stamp.
pub fn do_transform(stamped: any, transform: TransformStamped) -> any {
    let name = str(type_of(stamped))
    let header = _out_header(transform)
    if name == "PointStamped" {
        return PointStamped(header, do_transform_point(stamped.point, transform))
    }
    if name == "Vector3Stamped" {
        return Vector3Stamped(header, do_transform_vector3(stamped.vector, transform))
    }
    if name == "QuaternionStamped" {
        return QuaternionStamped(header, do_transform_quaternion(stamped.quaternion, transform))
    }
    if name == "PoseStamped" {
        return PoseStamped(header, do_transform_pose(stamped.pose, transform))
    }
    if name == "WrenchStamped" {
        return WrenchStamped(header, do_transform_wrench(stamped.wrench, transform))
    }
    if name == "TwistStamped" {
        return TwistStamped(header, do_transform_twist(stamped.twist, transform))
    }
    throw TypeError(f"cannot transform a {name}")
}

#: `stamped` expressed in `target_frame`, using the buffer's transform from the message's frame at the message's stamp.
pub fn transform(buffer: BufferCore, stamped: any, target_frame: str) -> any {
    let t = buffer.lookup_transform(
        target_frame,
        stamped.header.frame_id,
        stamp_ns(stamped.header.stamp)
    )
    return do_transform(stamped, t)
}
