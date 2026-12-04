#: nav2_util/validate_messages: reject messages with NaN/inf values, bad stamps, empty frames or malformed maps.
from std.math import is_nan, is_inf

pub fn valid_number(x: float) -> bool { return not (is_nan(x) or is_inf(x)) }

pub fn validate_time(t: any) -> bool { return t.nanosec < 1000000000 }

pub fn validate_header(h: any) -> bool { return validate_time(h.stamp) and h.frame_id != "" }

pub fn validate_point(p: any) -> bool {
    return valid_number(p.x) and valid_number(p.y) and valid_number(p.z)
}

pub fn validate_quaternion(q: any) -> bool {
    if not (valid_number(q.x) and valid_number(q.y) and valid_number(q.z) and valid_number(q.w)) {
        return false
    }
    return abs(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w - 1.0) < 1e-4
}

pub fn validate_pose(p: any) -> bool {
    return validate_point(p.position) and validate_quaternion(p.orientation)
}

pub fn validate_covariance(c: list[float]) -> bool {
    for v in c {
        if not valid_number(v) { return false }
    }
    return true
}

pub fn validate_pose_with_covariance_stamped(m: any) -> bool {
    return validate_header(m.header) and
        validate_pose(m.pose.pose) and
        validate_covariance(m.pose.covariance)
}

pub fn validate_map_meta_data(info: any) -> bool {
    if not validate_pose(info.origin) or not valid_number(info.resolution) { return false }
    if info.resolution <= 1e-6 { return false }
    return info.height != 0 and info.width != 0
}

pub fn validate_occupancy_grid(m: any) -> bool {
    if not validate_header(m.header) or not validate_map_meta_data(m.info) { return false }
    if m.data.len() != m.info.width * m.info.height { return false }
    if m.info.width > 32767 or m.info.height > 32767 { return false }
    return true
}
