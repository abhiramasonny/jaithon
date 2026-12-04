#: nav2_util geometry_utils: yaw quaternions, distances between poses and points, path length.
from std.math import sin, cos, hypot
from jairos.msg.geometry_msgs import Quaternion, Pose, Point
from .fmath import fma

#: The quaternion of a yaw about +Z (tf2 setRPY(0, 0, yaw)).
pub fn orientation_around_z_axis(angle: float) -> Quaternion {
    let half = angle * 0.5
    return Quaternion(x: 0.0, y: 0.0, z: sin(half), w: cos(half))
}

#: Squared planar distance between two poses (dx * dx + dy * dy, fused as the arm64 build computes it).
pub fn squared_distance(a: Pose, b: Pose) -> float {
    let dx = a.position.x - b.position.x
    let dy = a.position.y - b.position.y
    return fma(dx, dx, dy * dy)
}

#: Euclidean planar distance between two points.
pub fn euclidean_distance(a: Point, b: Point) -> float { return hypot(a.x - b.x, a.y - b.y) }

#: Length of the path from `start_index` on (nav2_util::geometry_utils::calculate_path_length).
pub fn calculate_path_length(path: any, start_index: int = 0) -> float {
    var len = 0.0
    for i in start_index..path.poses.len() - 1 {
        len += euclidean_distance(path.poses[i].pose.position, path.poses[i + 1].pose.position)
    }
    return len
}
