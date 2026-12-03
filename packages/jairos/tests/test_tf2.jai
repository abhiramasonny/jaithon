#: tf2 buffer behaviour against hand-computed values, plus RPY and geometry conversions against PyKDL and tf2_geometry_msgs.
from std.io import read_file
from std.json import parse
from std.math import PI, sqrt, fabs, sin, acos
from std.test import assert_eq, assert_true, assert_false, assert_near, assert_throws
from jairos.msg.geometry_msgs import TransformStamped, Point, Pose, Wrench, PointStamped, PoseWithCovariance, Twist, Vector3 as Vector3Msg
from jairos.msg.std_msgs import Header
from jairos.msg.builtin_interfaces import Time
from jairos.tf2 import BufferCore, Quaternion, Vector3, Transform, make_stamp, stamp_ns, quaternion_from_euler, euler_from_quaternion
from jairos.tf2 import LookupException, ConnectivityException, ExtrapolationException, InvalidArgumentException, TransformException
from jairos.tf2 import do_transform_point, do_transform_vector3, do_transform_pose, do_transform_wrench, do_transform_twist, do_transform
from jairos.tf2 import do_transform_pose_with_covariance, transform
from jairos.tf2.kernels import k_sin, k_acos

let _SEC = 1000000000
let _MATH = "packages/jairos/tests/golden/tf2_math.json"

fn _tf(
    parent: str,
    child: str,
    t: int,
    x: float,
    y: float,
    z: float,
    yaw: float = 0.0
) -> TransformStamped {
    let q = Quaternion.from_rpy(0.0, 0.0, yaw)
    let m = TransformStamped(Header(make_stamp(t), parent), child)
    m.transform.translation.x = x
    m.transform.translation.y = y
    m.transform.translation.z = z
    m.transform.rotation.z = q.z
    m.transform.rotation.w = q.w
    return m
}

fn _vec(m: TransformStamped) -> list[float] {
    let t = m.transform.translation
    return [t.x, t.y, t.z]
}

fn test_translation_chain_and_inverse() -> void {
    let b = BufferCore()
    b.set_transform(_tf("map", "odom", _SEC, 1.0, 0.0, 0.0))
    b.set_transform(_tf("odom", "base", _SEC, 0.0, 2.0, 0.0))
    let there = b.lookup_transform("map", "base", _SEC)
    assert_eq(_vec(there), [1.0, 2.0, 0.0])
    assert_eq(there.header.frame_id, "map")
    assert_eq(there.child_frame_id, "base")
    assert_eq(stamp_ns(there.header.stamp), _SEC)
    assert_eq(_vec(b.lookup_transform("base", "map", _SEC)), [-1.0, -2.0, 0.0])
    assert_eq(_vec(b.lookup_transform("odom", "base", 0)), [0.0, 2.0, 0.0])
}

fn test_rotation_composes_and_rotates_translations() -> void {
    let b = BufferCore()
    b.set_transform(_tf("a", "b", _SEC, 1.0, 0.0, 0.0, PI / 2.0))
    b.set_transform(_tf("b", "c", _SEC, 1.0, 0.0, 0.0))
    let v = _vec(b.lookup_transform("a", "c", _SEC))
    assert_near(v[0], 1.0, 1e-12)
    assert_near(v[1], 1.0, 1e-12)
    let q = b.lookup_transform("a", "c", _SEC).transform.rotation
    assert_near(q.z, sqrt(0.5), 1e-12)
    assert_near(q.w, sqrt(0.5), 1e-12)
}

fn test_linear_and_slerp_interpolation() -> void {
    let b = BufferCore()
    b.set_transform(_tf("a", "b", 2 * _SEC, 0.0, 0.0, 0.0, 0.0))
    b.set_transform(_tf("a", "b", 4 * _SEC, 4.0, 2.0, -2.0, PI / 2.0))
    let m = b.lookup_transform("a", "b", 3 * _SEC)
    assert_eq(_vec(m), [2.0, 1.0, -1.0])
    assert_near(m.transform.rotation.z, sin(PI / 8.0), 1e-12)
    let quarter = b.lookup_transform("a", "b", 5 * _SEC // 2)
    assert_near(quarter.transform.translation.x, 1.0, 1e-12)
    assert_near(quarter.transform.rotation.z, sin(PI / 16.0), 1e-12)
    assert_eq(_vec(b.lookup_transform("a", "b", 4 * _SEC)), [4.0, 2.0, -2.0])
}

fn test_extrapolation_messages_name_the_time_range() -> void {
    let b = BufferCore()
    b.set_transform(_tf("a", "b", 2 * _SEC, 1.0, 0.0, 0.0))
    b.set_transform(_tf("a", "b", 4 * _SEC, 3.0, 0.0, 0.0))
    try {
        b.lookup_transform("a", "b", _SEC)
        assert_true(false)
    } catch e: ExtrapolationException {
        assert_eq(
            e.message,
            "Lookup would require extrapolation into the past.  Requested time 1.000000 but the earliest data is at time 2.000000, when looking up transform from frame [b] to frame [a]"
        )
    }
    try {
        b.lookup_transform("a", "b", 5 * _SEC)
        assert_true(false)
    } catch e: ExtrapolationException {
        assert_eq(
            e.message,
            "Lookup would require extrapolation into the future.  Requested time 5.000000 but the latest data is at time 4.000000, when looking up transform from frame [b] to frame [a]"
        )
    }
    let single = BufferCore()
    single.set_transform(_tf("a", "b", 2 * _SEC, 1.0, 0.0, 0.0))
    assert_throws(ExtrapolationException, || single.lookup_transform("a", "b", 3 * _SEC))
}

fn test_lookup_connectivity_and_argument_errors() -> void {
    let b = BufferCore()
    b.set_transform(_tf("a", "b", _SEC, 1.0, 0.0, 0.0))
    b.set_transform(_tf("p", "q", _SEC, 1.0, 0.0, 0.0))
    assert_throws(ConnectivityException, || b.lookup_transform("a", "q", 0))
    assert_throws(LookupException, || b.lookup_transform("a", "zz", _SEC))
    assert_throws(InvalidArgumentException, || b.lookup_transform("", "b", _SEC))
    assert_throws(InvalidArgumentException, || b.lookup_transform("/a", "b", _SEC))
    assert_throws(TransformException, || b.lookup_transform("zz", "a", _SEC))
    assert_eq(b.lookup_transform("zz", "zz", _SEC).transform.rotation.w, 1.0)
}

fn test_can_transform_gives_reasons() -> void {
    let b = BufferCore()
    b.set_transform(_tf("a", "b", _SEC, 1.0, 0.0, 0.0))
    assert_true(b.can_transform("a", "b", _SEC))
    let (ok, reason) = b.can_transform_reason("a", "zz", 0)
    assert_false(ok)
    assert_eq(
        reason,
        "Invalid frame ID \"zz\" passed to canTransform argument source_frame - frame does not exist"
    )
    let (ok2, reason2) = b.can_transform_reason("a", "b", 3 * _SEC)
    assert_false(ok2)
    assert_true(
        reason2.starts_with(
            "Lookup would require extrapolation at time 3.000000, but only time 1.000000"
        )
    )
    assert_eq(b.can_transform_reason("a", "b", _SEC), (true, ""))
}

fn test_advanced_lookup_uses_the_fixed_frame() -> void {
    let b = BufferCore()
    b.set_transform(_tf("world", "robot", _SEC, 0.0, 0.0, 0.0))
    b.set_transform(_tf("world", "robot", 3 * _SEC, 4.0, 0.0, 0.0))
    b.set_transform(_tf("robot", "cam", _SEC, 0.0, 1.0, 0.0))
    b.set_transform(_tf("robot", "cam", 3 * _SEC, 0.0, 1.0, 0.0))
    let m = b.lookup_transform_full("cam", _SEC, "cam", 3 * _SEC, "world")
    assert_near(m.transform.translation.x, 4.0, 1e-12)
    assert_near(m.transform.translation.y, 0.0, 1e-12)
    assert_eq(stamp_ns(m.header.stamp), _SEC)
    let back = b.lookup_transform_full("cam", 3 * _SEC, "cam", _SEC, "world")
    assert_near(back.transform.translation.x, -4.0, 1e-12)
    assert_true(b.can_transform_full("cam", _SEC, "cam", 3 * _SEC, "world"))
    assert_throws(LookupException, || b.lookup_transform_full("cam", _SEC, "cam", _SEC, "nowhere"))
}

fn test_static_transforms_hold_for_all_time() -> void {
    let b = BufferCore()
    b.set_transform(_tf("a", "lidar", 0, 0.0, 0.0, 0.5), "static", true)
    b.set_transform(_tf("lidar", "tip", 0, 0.0, 0.0, 0.25), "static", true)
    assert_eq(_vec(b.lookup_transform("a", "tip", 999 * _SEC)), [0.0, 0.0, 0.75])
    assert_eq(b.get_latest_common_time("a", "tip"), 0)
    b.set_transform(_tf("a", "moving", 5 * _SEC, 1.0, 0.0, 0.0))
    assert_eq(b.get_latest_common_time("lidar", "moving"), 5 * _SEC)
    assert_eq(stamp_ns(b.lookup_transform("lidar", "moving", 0).header.stamp), 5 * _SEC)
}

fn test_cache_duration_prunes_old_samples() -> void {
    let b = BufferCore(2 * _SEC)
    for t in [1, 2, 3, 4, 5] { b.set_transform(_tf("a", "b", t * _SEC, float(t), 0.0, 0.0)) }
    assert_throws(ExtrapolationException, || b.lookup_transform("a", "b", _SEC))
    assert_eq(_vec(b.lookup_transform("a", "b", 3 * _SEC)), [3.0, 0.0, 0.0])
    assert_false(b.set_transform(_tf("a", "b", _SEC, 9.0, 0.0, 0.0)))
    assert_true(b.last_rejection.starts_with("TF_OLD_DATA"))
    assert_eq(BufferCore().cache_ns(), 10 * _SEC)
}

fn test_insert_rejections() -> void {
    let b = BufferCore()
    assert_false(b.set_transform(_tf("a", "a", _SEC, 0.0, 0.0, 0.0)))
    assert_true(b.last_rejection.starts_with("TF_SELF_TRANSFORM"))
    assert_false(b.set_transform(_tf("a", "", _SEC, 0.0, 0.0, 0.0)))
    assert_false(b.set_transform(_tf("", "b", _SEC, 0.0, 0.0, 0.0)))
    let bad = _tf("a", "b", _SEC, 0.0, 0.0, 0.0)
    bad.transform.rotation.z = 0.0
    bad.transform.rotation.w = 0.0
    assert_false(b.set_transform(bad))
    assert_true(b.set_transform(_tf("/a", "/b", _SEC, 0.0, 0.0, 0.0)))
    assert_true(b.frame_exists("b"))
}

fn test_frame_listings() -> void {
    let b = BufferCore()
    b.set_transform(_tf("map", "odom", 2 * _SEC, 1.0, 0.0, 0.0), "slam")
    b.set_transform(_tf("map", "odom", 4 * _SEC, 1.0, 0.0, 0.0), "slam")
    b.set_transform(_tf("odom", "base", _SEC, 0.0, 0.0, 0.0), "ekf")
    assert_eq(
        b.all_frames_as_string(),
        "Frame odom exists with parent map.\nFrame base exists with parent odom.\n"
    )
    assert_eq(b.all_frames_as_yaml().split("\n")[0], "odom: ")
    assert_true(
        b.all_frames_as_yaml().contains(
            "  rate: 1.000\n  most_recent_transform: 4.000000\n  oldest_transform: 2.000000\n  buffer_length: 2.000\n"
        )
    )
    assert_true(
        b.all_frames_as_dot(5 * _SEC).contains("\"map\" -> \"odom\"[label=\"Broadcaster: slam")
    )
    assert_eq(b.ancestors("base"), ["base", "odom", "map"])
    assert_eq(b.chain_between("base", "odom"), ["base", "odom"])
    assert_eq(b.parent_of("odom"), "map")
    assert_eq(b.parent_of("map"), null)
    assert_eq(b.edges(), [("map", "odom"), ("odom", "base")])
}

fn test_chain_queries() -> void {
    let b = BufferCore()
    b.set_transform(_tf("world", "arm1", _SEC, 0.0, 0.0, 0.0))
    b.set_transform(_tf("arm1", "hand", _SEC, 0.0, 0.0, 0.0))
    b.set_transform(_tf("world", "cam", _SEC, 0.0, 0.0, 0.0))
    assert_eq(b.chain_between("hand", "cam"), ["hand", "arm1", "world", "cam"])
    assert_eq(b.chain("hand", _SEC, "cam", _SEC, "world"), ["hand", "arm1", "world", "cam"])
}

fn test_a_long_chain_stays_correct() -> void {
    let b = BufferCore()
    for i in 1..200 {
        b.set_transform(_tf(f"l{i - 1}", f"l{i}", _SEC, 1.0, 0.0, 0.0))
        b.set_transform(_tf(f"l{i - 1}", f"l{i}", 2 * _SEC, 1.0, 0.0, 0.0))
    }
    assert_near(
        b.lookup_transform("l0", "l199", _SEC + _SEC // 2).transform.translation.x,
        199.0,
        1e-9
    )
}

fn test_many_samples_slide_through_the_slab() -> void {
    let b = BufferCore(1 * _SEC)
    for i in 0..5000 { b.set_transform(_tf("a", "b", i * 10000000, float(i), 0.0, 0.0)) }
    assert_eq(_vec(b.lookup_transform("a", "b", 49990000000 - 500000000)), [4949.0, 0.0, 0.0])
    assert_throws(ExtrapolationException, || b.lookup_transform("a", "b", 100000000))
    for i in 3000..3010 { b.set_transform(_tf("a", "b", i * 10000000, -1.0, 0.0, 0.0)) }
    assert_eq(_vec(b.lookup_transform("a", "b", 49990000000)), [4999.0, 0.0, 0.0])
}

fn test_out_of_order_inserts_sort_by_stamp() -> void {
    let b = BufferCore()
    for t in [5, 1, 3, 2, 4] { b.set_transform(_tf("a", "b", t * _SEC, float(t), 0.0, 0.0)) }
    assert_eq(_vec(b.lookup_transform("a", "b", 2500000000)), [2.5, 0.0, 0.0])
    assert_eq(_vec(b.lookup_transform("a", "b", 0)), [5.0, 0.0, 0.0])
}

fn test_stamp_helpers_round_trip() -> void {
    assert_eq(stamp_ns(make_stamp(1234567890123)), 1234567890123)
    assert_eq(make_stamp(3500000000), Time(3, 500000000))
}

fn test_kernel_trig_matches_libm() -> void {
    for i in 0..400 {
        let x = -1.5707963267948966 + 3.141592653589793 * float(i) / 399.0
        assert_true(fabs(k_sin(x) - sin(x)) <= 4e-16)
    }
    for i in 0..400 {
        let x = float(i) / 400.0
        assert_true(fabs(k_acos(x) - acos(x)) <= 4e-16 * 2.0)
    }
    assert_true(fabs(k_acos(0.9999999999999999) - acos(0.9999999999999999)) <= 1e-12)
}

fn _near_list(a: list[float], b: any, tol: float) -> bool {
    for i in 0..a.len() {
        if fabs(a[i] - float(b[i])) > tol { return false }
    }
    return true
}

fn test_rpy_matches_pykdl() -> void {
    let doc = parse(read_file(_MATH))
    for r in doc["rpy"] {
        let q = quaternion_from_euler(r["rpy"][0], r["rpy"][1], r["rpy"][2])
        let want = r["q"]
        let sign = if q[0] * want[0] + q[1] * want[1] + q[2] * want[2] + q[3] * want[3] < 0.0 {
            -1.0
        } else {
            1.0
        }
        assert_true(_near_list([q[0] * sign, q[1] * sign, q[2] * sign, q[3] * sign], want, 1e-12))
    }
    for r in doc["from_quat"] {
        let rpy = euler_from_quaternion(r["q"].map(|v| float(v)))
        assert_true(_near_list(rpy, r["rpy"], 1e-12))
    }
    assert_true(doc["rpy"].len() >= 50 and doc["from_quat"].len() >= 50)
}

fn test_rpy_conventions_and_gimbal_lock() -> void {
    let q = Quaternion.from_rpy(0.0, 0.0, PI / 2.0)
    assert_near(q.z, sqrt(0.5), 1e-15)
    let (roll, pitch, yaw) = Quaternion.from_rpy(0.0, PI / 2.0, 0.0).to_rpy()
    assert_near(pitch, PI / 2.0, 1e-7)
    assert_eq(yaw, 0.0)
    let (r2, p2, y2) = Quaternion.from_rpy(0.3, 0.4, 0.5).to_rpy(2)
    assert_near(p2, PI - 0.4, 1e-12)
    let again = Quaternion.from_rpy(r2, p2, y2)
    let direct = Quaternion.from_rpy(0.3, 0.4, 0.5)
    assert_near(fabs(again.dot(direct)), 1.0, 1e-12)
    assert_eq(Quaternion().to_rpy(), (0.0, -0.0, 0.0))
    let spin = Quaternion.from_axis_angle(Vector3(0.0, 0.0, 1.0), PI / 2.0)
    assert_near(spin.rotate(Vector3(1.0, 0.0, 0.0)).y, 1.0, 1e-15)
    assert_near(spin.angle(), PI / 2.0, 1e-15)
    assert_near(Quaternion.from_matrix(spin.to_matrix()).z, spin.z, 1e-15)
    assert_eq(Transform().inverse().origin, Vector3())
}

fn _pose(t: dict[str, any]) -> TransformStamped {
    let m = TransformStamped(Header(Time(7, 9), "target"), "source")
    let p = t["p"]
    let q = t["q"]
    m.transform.translation.x = float(p[0])
    m.transform.translation.y = float(p[1])
    m.transform.translation.z = float(p[2])
    m.transform.rotation.x = float(q[0])
    m.transform.rotation.y = float(q[1])
    m.transform.rotation.z = float(q[2])
    m.transform.rotation.w = float(q[3])
    return m
}

fn test_geometry_transforms_match_tf2_geometry_msgs() -> void {
    let doc = parse(read_file(_MATH))
    for c in doc["points"] {
        let i = c["in"]
        let out = do_transform_point(Point(float(i[0]), float(i[1]), float(i[2])), _pose(c["tf"]))
        assert_true(_near_list([out.x, out.y, out.z], c["out"], 1e-12))
    }
    for c in doc["vectors"] {
        let i = c["in"]
        let out = do_transform_vector3(
            Vector3Msg(float(i[0]), float(i[1]), float(i[2])),
            _pose(c["tf"])
        )
        assert_true(_near_list([out.x, out.y, out.z], c["out"], 1e-12))
    }
    for c in doc["poses"] {
        let p = c["in"]["p"]
        let q = c["in"]["q"]
        let pose = Pose(Point(float(p[0]), float(p[1]), float(p[2])))
        pose.orientation.x = float(q[0])
        pose.orientation.y = float(q[1])
        pose.orientation.z = float(q[2])
        pose.orientation.w = float(q[3])
        let out = do_transform_pose(pose, _pose(c["tf"]))
        assert_true(
            _near_list([out.position.x, out.position.y, out.position.z], c["out"]["p"], 1e-12)
        )
        let o = out.orientation
        let want = c["out"]["q"]
        let sign = if o.x * want[0] + o.y * want[1] + o.z * want[2] + o.w * want[3] < 0.0 {
            -1.0
        } else {
            1.0
        }
        assert_true(_near_list([o.x * sign, o.y * sign, o.z * sign, o.w * sign], want, 1e-12))
    }
    for c in doc["covariances"] {
        let pc = PoseWithCovariance()
        pc.covariance = c["in"].map(|v| float(v))
        let out = do_transform_pose_with_covariance(pc, _pose(c["tf"]))
        assert_true(_near_list(out.covariance, c["out"], 1e-12))
    }
}

fn test_wrench_twist_and_stamped_dispatch() -> void {
    let t = _tf("target", "source", 0, 1.0, 0.0, 0.0, PI / 2.0)
    let w = do_transform_wrench(Wrench(Vector3Msg(1.0, 0.0, 0.0), Vector3Msg(0.0, 0.0, 1.0)), t)
    assert_near(w.force.y, 1.0, 1e-12)
    assert_near(w.torque.z, 2.0, 1e-12)
    assert_near(w.torque.x, 0.0, 1e-12)
    let moment = do_transform_wrench(
        Wrench(Vector3Msg(0.0, 1.0, 0.0), Vector3Msg(0.0, 0.0, 0.0)),
        t
    )
    assert_near(moment.force.x, -1.0, 1e-12)
    assert_near(moment.torque.z, 0.0, 1e-12)
    let w2 = do_transform_wrench(
        Wrench(Vector3Msg(1.0, 0.0, 0.0), Vector3Msg(0.0, 0.0, 0.0)),
        _tf("target", "source", 0, 0.0, 1.0, 0.0)
    )
    assert_near(w2.torque.z, -1.0, 1e-12)
    let tw = do_transform_twist(
        Twist(Vector3Msg(0.0, 0.0, 0.0), Vector3Msg(0.0, 0.0, 1.0)),
        _tf("target", "source", 0, 1.0, 0.0, 0.0)
    )
    assert_near(tw.linear.y, -1.0, 1e-12)
    let stamped = PointStamped(Header(Time(1, 0), "source"), Point(1.0, 0.0, 0.0))
    let moved = do_transform(stamped, t)
    assert_eq(moved.header.frame_id, "target")
    assert_near(moved.point.x, 1.0, 1e-12)
    assert_near(moved.point.y, 1.0, 1e-12)
    assert_throws(TypeError, || do_transform(Pose(), t))
}

fn test_transform_through_a_buffer() -> void {
    let b = BufferCore()
    b.set_transform(_tf("map", "robot", _SEC, 5.0, 0.0, 0.0, PI / 2.0))
    let laser = PointStamped(Header(make_stamp(_SEC), "robot"), Point(1.0, 0.0, 0.0))
    let in_map = transform(b, laser, "map")
    assert_eq(in_map.header.frame_id, "map")
    assert_near(in_map.point.x, 5.0, 1e-12)
    assert_near(in_map.point.y, 1.0, 1e-12)
    assert_throws(
        LookupException,
        || transform(b, PointStamped(Header(make_stamp(_SEC), "ghost"), Point()), "map")
    )
}
