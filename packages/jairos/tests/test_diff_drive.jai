#: diff_drive_controller: odometry integration against hand computations, driving a mock base straight
#: and on an arc, the cmd_vel timeout, velocity limits, odom and tf output, and the IMU broadcaster.
from std.math import sin, cos
from jairos.control import STRICT, WheelOdometry
from jairos.control.testing import ControlRig, diffbot_urdf
from jairos.msg.geometry_msgs import TwistStamped
from jairos.msg.nav_msgs import Odometry
from jairos.msg.tf2_msgs import TFMessage
from jairos.msg.sensor_msgs import Imu
from std.test import assert_eq, assert_true, assert_false, assert_near

fn test_odometry_matches_hand_computation() -> void {
    let o = WheelOdometry(10)
    o.set_wheel_params(0.4, 0.1, 0.1)
    o.start(0)
    assert_false(o.update(1.0, 1.0, 50_000))
    assert_true(o.update(10.0, 10.0, 1_000_000_000))
    assert_near(o.x(), 1.0)
    assert_near(o.y(), 0.0)
    assert_near(o.linear, 1.0)
    assert_true(o.update(11.0, 13.0, 2_000_000_000))
    assert_near(o.heading(), 0.5)
    assert_near(o.x(), 1.0 + 0.4 * 0.479425538604203)
    assert_near(o.y(), 0.4 * (1.0 - 0.8775825618903728))
    assert_near(o.linear, 0.6)
    assert_near(o.angular, 0.25)
    o.update_open_loop(1.0, 0.0, 3_000_000_000)
    assert_near(o.x(), 1.0 + 0.4 * 0.479425538604203 + 0.8775825618903728)
    assert_near(o.y(), 0.4 * (1.0 - 0.8775825618903728) + 0.479425538604203)
    o.update_open_loop(0.0, 1.0, 4_000_000_000)
    assert_near(o.heading(), 1.5)
    o.reset()
    assert_eq(o.x(), 0.0)
}

fn _base(extra: dict[str, any] = {}) -> ControlRig {
    let rig = ControlRig(diffbot_urdf())
    var p: dict[str, any] = {
        "left_wheel_names": ["left_wheel_joint"],
        "right_wheel_names": ["right_wheel_joint"],
        "wheel_separation": 0.4,
        "wheel_radius": 0.1,
        "publish_rate": 100.0,
        "pose_covariance_diagonal": [0.001, 0.001, 0.001, 0.001, 0.001, 0.01],
    }
    for (k, v) in extra.items() { p[k] = v }
    rig.load("base", "diff_drive_controller/DiffDriveController", p)
    assert_true(rig.cm.switch_controller(["base"], [], STRICT)[0])
    return rig
}

fn _cmd(rig: ControlRig, pub_: any, lin: float, ang: float) -> void {
    let m = TwistStamped()
    m.twist.linear.x = lin
    m.twist.angular.z = ang
    pub_.publish(m)
    rig.settle()
}

fn test_drives_straight_and_on_an_arc() -> void {
    let rig = _base()
    var odoms: list[Odometry] = []
    var tfs: list[TFMessage] = []
    rig.probe.subscribe(Odometry, "/base/odom", |m| odoms.push(m))
    rig.probe.subscribe(TFMessage, "/tf", |m| tfs.push(m))
    let cmd = rig.probe.publisher(TwistStamped, "/base/cmd_vel")
    for k in 0..5 {
        _cmd(rig, cmd, 0.2, 0.0)
        rig.run(20)
    }
    let o = rig.cm.get_controller("base").odom
    assert_near(rig.command("left_wheel_joint/velocity"), 2.0)
    assert_near(o.x(), 0.2 * 0.99, 1e-9)
    assert_near(o.y(), 0.0)
    assert_near(o.linear, 0.2, 1e-9)
    let last = odoms[odoms.len() - 1]
    assert_eq(last.header.frame_id, "odom")
    assert_eq(last.child_frame_id, "base_link")
    assert_near(last.pose.pose.position.x, o.x())
    assert_eq(last.pose.covariance[35], 0.01)
    assert_eq(tfs[tfs.len() - 1].transforms[0].child_frame_id, "base_link")
    let x0 = o.x()
    for k in 0..10 {
        _cmd(rig, cmd, 0.2, 0.5)
        rig.run(20)
    }
    assert_near(rig.command("left_wheel_joint/velocity"), 1.0)
    assert_near(rig.command("right_wheel_joint/velocity"), 3.0)
    let t = 2.0
    let h = 0.5 * t
    assert_near(o.heading(), h, 0.0051)
    let hh = o.heading()
    assert_near(o.x(), x0 + 0.2 * 0.01 + 0.4 * sin(hh), 1e-9)
    assert_near(o.y(), 0.4 * (1.0 - cos(hh)), 1e-9)
    rig.close()
}

fn test_cmd_vel_timeout_brakes_and_limits_apply() -> void {
    let rig = _base({"linear.x.max_velocity": 0.1, "linear.x.max_acceleration": 1.0})
    let cmd = rig.probe.publisher(TwistStamped, "/base/cmd_vel")
    _cmd(rig, cmd, 0.5, 0.0)
    rig.run(1)
    assert_near(rig.command("left_wheel_joint/velocity"), 0.1)
    rig.run(9)
    assert_near(rig.command("left_wheel_joint/velocity"), 1.0)
    rig.run(60)
    assert_near(rig.command("left_wheel_joint/velocity"), 0.0)
    assert_near(rig.command("right_wheel_joint/velocity"), 0.0)
    rig.close()
}

fn test_imu_broadcaster() -> void {
    let rig = ControlRig(diffbot_urdf())
    rig.load(
        "imu",
        "imu_sensor_broadcaster/IMUSensorBroadcaster",
        {"sensor_name": "imu", "frame_id": "imu_link"}
    )
    assert_true(rig.cm.switch_controller(["imu"], [], STRICT)[0])
    var got: list[Imu] = []
    rig.probe.subscribe(Imu, "/imu/imu", |m| got.push(m))
    let rm = rig.cm.resource_manager
    rm.values[rm.state_slots["imu/orientation.w"]] = 1.0
    rm.values[rm.state_slots["imu/linear_acceleration.z"]] = 9.81
    rig.run(2)
    assert_eq(got[0].header.frame_id, "imu_link")
    assert_eq(got[0].orientation.w, 1.0)
    assert_eq(got[0].linear_acceleration.z, 9.81)
    rig.close()
}
