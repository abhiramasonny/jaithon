#: Steering (ackermann, bicycle, tricycle), mecanum and admittance controllers: kinematics against hand
#: values, driving mock bases through their references, and an admittance arm yielding to a sensed force.
from std.math import atan, tan, atan2, sin, cos
from jairos.control import SteeringKinematics, BICYCLE_CONFIG, TRICYCLE_CONFIG, ACKERMANN_CONFIG, MecanumOdometry
from jairos.control import jacobian, damped_pseudo_inverse, STRICT
from jairos.control.testing import ControlRig, wheeled_urdf, ft_arm_urdf
from jairos.urdf import parse as parse_urdf, KinematicModel
from jairos.msg.geometry_msgs import TwistStamped
from jairos.msg.trajectory_msgs import JointTrajectoryPoint
from std.test import assert_eq, assert_true, assert_near

fn test_steering_kinematics_by_hand() -> void {
    let k = SteeringKinematics()
    k.set_wheel_params(0.5, 2.0, 1.0, 1.2)
    k.config = BICYCLE_CONFIG
    let (bt, bs) = k.get_commands(1.0, 0.25, true, false)
    assert_near(bt[0], 2.0)
    assert_near(bs[0], atan(0.5))
    k.config = TRICYCLE_CONFIG
    let (tt, ts) = k.get_commands(1.0, 0.25, true, false)
    let r = 2.0 / 0.5
    assert_near(tt[0], 2.0 * (r + 0.6) / r)
    assert_near(tt[1], 2.0 * (r - 0.6) / r)
    assert_eq(ts.len(), 1)
    k.config = ACKERMANN_CONFIG
    let (at, as_) = k.get_commands(1.0, 0.25, true, false)
    let phi = atan(0.5)
    assert_near(as_[0], atan2(4.0 * sin(phi), 4.0 * cos(phi) + sin(phi)))
    assert_near(as_[1], atan2(4.0 * sin(phi), 4.0 * cos(phi) - sin(phi)))
    assert_near(at[0], tt[0])
    let (zt, zs) = k.get_commands(1.0, 0.0, true, false)
    assert_eq(zs, [0.0, 0.0])
    assert_eq(zt, [2.0, 2.0])
    let o = SteeringKinematics()
    o.set_wheel_params(0.5, 2.0)
    o.update_from_velocity([2.0], [atan(0.5)], 1.0)
    assert_near(o.pose[2], 0.25)
    assert_near(o.pose[0], 4.0 * sin(0.25))
    assert_near(o.pose[1], 4.0 * (1.0 - cos(0.25)))
}

fn _ref(rig: ControlRig, topic: str, vx: float, vy: float, wz: float) -> void {
    let m = TwistStamped()
    m.twist.linear.x = vx
    m.twist.linear.y = vy
    m.twist.angular.z = wz
    rig.probe.publisher(TwistStamped, topic).publish(m)
    rig.settle()
}

fn test_ackermann_drives_a_mock_car() -> void {
    let rig = ControlRig(wheeled_urdf(["rear_right", "rear_left"], ["front_right", "front_left"]))
    let c: any = rig.load(
        "car",
        "ackermann_steering_controller/AckermannSteeringController",
        {
            "traction_joints_names": ["rear_right", "rear_left"],
            "steering_joints_names": ["front_right", "front_left"],
            "wheelbase": 2.0,
            "traction_track_width": 1.2,
            "steering_track_width": 1.0,
            "traction_wheels_radius": 0.5,
            "reference_timeout": 0.0,
        }
    )
    assert_true(rig.cm.switch_controller(["car"], [], STRICT)[0])
    assert_eq(
        rig.cm.resource_manager.command_interface_keys().filter(|n| n.starts_with("car/")),
        ["car/linear/velocity", "car/angular/velocity"]
    )
    for i in 0..10 {
        _ref(rig, "/car/reference", 1.0, 0.0, 0.0)
        rig.run(10)
    }
    assert_near(rig.command("rear_left/velocity"), 2.0)
    assert_near(rig.command("front_left/position"), 0.0)
    assert_near(c.odom.pose[0], 1.0, 0.03)
    assert_near(c.odom.pose[1], 0.0)
    for i in 0..10 {
        _ref(rig, "/car/reference", 1.0, 0.0, 0.25)
        rig.run(10)
    }
    assert_true(rig.state("front_left/position") > rig.state("front_right/position"))
    assert_true(c.odom.pose[2] > 0.2 and c.odom.pose[2] < 0.26, f"{c.odom.pose[2]}")
    rig.close()
}

fn test_bicycle_and_tricycle_configure_their_joints() -> void {
    let rig = ControlRig(wheeled_urdf(["rear", "rear_r", "rear_l"], ["front"]))
    rig.load(
        "bike",
        "bicycle_steering_controller/BicycleSteeringController",
        {
            "traction_joints_names": ["rear"],
            "steering_joints_names": ["front"],
            "wheelbase": 1.0,
            "traction_wheel_radius": 0.25,
        }
    )
    rig.load(
        "trike",
        "tricycle_steering_controller/TricycleSteeringController",
        {
            "traction_joints_names": ["rear_r", "rear_l"],
            "steering_joints_names": ["front"],
            "wheelbase": 1.0,
            "traction_track_width": 0.5,
            "traction_wheels_radius": 0.25,
        }
    )
    assert_true(rig.cm.switch_controller(["bike"], [], STRICT)[0])
    _ref(rig, "/bike/reference", 0.5, 0.0, 0.5)
    rig.run(1)
    assert_near(rig.command("rear/velocity"), 2.0)
    assert_near(rig.command("front/position"), atan(1.0))
    assert_true(rig.cm.switch_controller(["trike"], ["bike"], STRICT)[0])
    _ref(rig, "/trike/reference", 0.5, 0.0, 0.0)
    rig.run(1)
    assert_near(rig.command("rear_r/velocity"), 2.0)
    assert_near(rig.command("rear_l/velocity"), 2.0)
    rig.close()
}

fn test_mecanum_inverse_and_forward_kinematics() -> void {
    let rig = ControlRig(wheeled_urdf(["fl", "fr", "rr", "rl"]))
    let c: any = rig.load(
        "mec",
        "mecanum_drive_controller/MecanumDriveController",
        {
            "front_left_wheel_command_joint_name": "fl",
            "front_right_wheel_command_joint_name": "fr",
            "rear_right_wheel_command_joint_name": "rr",
            "rear_left_wheel_command_joint_name": "rl",
            "kinematics.wheels_radius": 0.1,
            "kinematics.sum_of_robot_center_projection_on_X_Y_axis": 0.5,
            "reference_timeout": 1.0,
        }
    )
    assert_true(rig.cm.switch_controller(["mec"], [], STRICT)[0])
    _ref(rig, "/mec/reference", 0.0, 0.5, 0.0)
    rig.run(1)
    assert_near(rig.command("fl/velocity"), -5.0)
    assert_near(rig.command("fr/velocity"), 5.0)
    assert_near(rig.command("rr/velocity"), -5.0)
    assert_near(rig.command("rl/velocity"), 5.0)
    rig.run(50)
    assert_near(c.odom.vy, 0.5)
    assert_near(c.odom.vx, 0.0)
    assert_near(c.odom.y, 0.25, 0.01)
    let o = MecanumOdometry(0.5, 0.1, [0.0, 0.0, 0.0])
    o.update(-1.0, -1.0, 1.0, 1.0, 1.0)
    assert_near(o.wz, 0.2)
    rig.close()
}

fn test_jacobian_and_admittance_yield_to_force() -> void {
    let model = KinematicModel(parse_urdf(ft_arm_urdf()))
    let j = jacobian(model, "base_link", "tool", ["joint1", "joint2"], [0.0, 0.0])
    assert_near(j[1][0], 1.0, 1e-5)
    assert_near(j[1][1], 0.5, 1e-5)
    assert_near(j[5][0], 1.0, 1e-5)
    let dq = damped_pseudo_inverse(j, [0.0, 0.01, 0.0, 0.0, 0.0, 0.0], 1e-9)
    assert_near(dq[0] * 1.0 + dq[1] * 0.5, 0.01, 1e-6)
    let rig = ControlRig(ft_arm_urdf())
    rig.load(
        "adm",
        "admittance_controller/AdmittanceController",
        {
            "joints": ["joint1", "joint2"],
            "command_interfaces": ["position"],
            "state_interfaces": ["position", "velocity"],
            "kinematics.base": "base_link",
            "kinematics.tip": "tool",
            "ft_sensor.name": "ft",
            "ft_sensor.filter_coefficient": 1.0,
            "admittance.mass": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            "admittance.damping_ratio": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            "admittance.stiffness": [100.0, 100.0, 100.0, 100.0, 100.0, 100.0],
            "admittance.selected_axes": [true, true, false, false, false, false],
        }
    )
    assert_true(rig.cm.switch_controller(["adm"], [], STRICT)[0])
    rig.run(5)
    assert_near(rig.command("joint1/position"), 0.0)
    let rm = rig.cm.resource_manager
    rm.values[rm.state_slots["ft/force.y"]] = 2.0
    rig.run(300)
    let y = 0.5 * sin(rig.state("joint1/position")) +
        0.5 * sin(rig.state("joint1/position") + rig.state("joint2/position"))
    assert_near(y, 0.02, 0.002)
    rm.values[rm.state_slots["ft/force.y"]] = 0.0
    rig.run(400)
    assert_near(rig.state("joint1/position"), 0.0, 0.002)
    rig.close()
}
