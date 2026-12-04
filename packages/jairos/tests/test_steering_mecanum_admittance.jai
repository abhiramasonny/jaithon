#: Steering (ackermann, bicycle, tricycle), mecanum and admittance controllers: kinematics against hand
#: values, driving mock bases through their references, and an admittance arm yielding to a sensed force.
from std.math import atan, tan, atan2, sin, cos
from jairos.control import SteeringKinematics, BICYCLE_CONFIG, TRICYCLE_CONFIG, ACKERMANN_CONFIG, MecanumOdometry
from jairos.control import jacobian, damped_pseudo_inverse, STRICT, RateLimiter, RateLimiterError, TractionLimiter, SteeringLimiter
from jairos.control import load_kinematics
from jairos import Node, Context, TimeSource
from jairos.tf2.math import Transform, Vector3
from jairos.control.testing import ControlRig, wheeled_urdf, ft_arm_urdf
from jairos.urdf import parse as parse_urdf, KinematicModel
from jairos.msg.geometry_msgs import TwistStamped
from jairos.msg.trajectory_msgs import JointTrajectoryPoint
from std.test import assert_eq, assert_true, assert_near, assert_throws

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
            "kinematics.plugin_name": "kinematics_interface_kdl/KinematicsInterfaceKDL",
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

fn test_rate_and_tricycle_limiters_by_hand() -> void {
    let r = RateLimiter(
        float("nan"),
        2.0,
        float("nan"),
        1.0,
        float("nan"),
        float("nan"),
        float("nan"),
        float("nan")
    )
    assert_near(r.limit(5.0, 0.0, 0.0, 0.1), 0.1)
    assert_near(r.limit(5.0, 1.95, 1.9, 0.1), 2.0)
    assert_near(r.limit(-5.0, 0.0, 0.0, 0.1), -0.1)
    let d = RateLimiter(
        float("nan"),
        float("nan"),
        -2.0,
        1.0,
        -4.0,
        3.0,
        float("nan"),
        float("nan")
    )
    assert_near(d.limit(0.0, 1.0, 1.0, 0.1), 0.6)
    assert_near(d.limit(5.0, 1.0, 1.0, 0.1), 1.1)
    let j = RateLimiter(
        float("nan"),
        float("nan"),
        float("nan"),
        float("nan"),
        float("nan"),
        float("nan"),
        float("nan"),
        10.0
    )
    assert_near(j.limit(1.0, 0.0, 0.0, 0.1), 0.1)
    assert_throws(RateLimiterError, || RateLimiter(1.0, 0.5))
    let t = TractionLimiter(max_velocity: 3.0, max_acceleration: 1.0, max_deceleration: 2.0)
    assert_near(t.limit(5.0, 0.0, 0.0, 0.1), 0.1)
    assert_near(t.limit(-5.0, -2.95, -2.9, 0.1), -3.0)
    assert_near(t.limit(0.0, 2.0, 2.0, 0.1), 1.8)
    assert_throws(ValueError, || TractionLimiter(min_velocity: -1.0))
    let s = SteeringLimiter(max_position: 0.5, max_velocity: 1.0)
    assert_near(s.limit(1.0, 0.0, 0.0, 0.1), 0.1)
    assert_near(s.limit(1.0, 0.45, 0.4, 0.1), 0.5)
    assert_near(s.limit(-1.0, -0.45, -0.4, 0.1), -0.5)
}

fn test_tricycle_controller_drives_a_mock_trike() -> void {
    let rig = ControlRig(wheeled_urdf(["traction"], ["steer"]))
    let c: any = rig.load(
        "trike",
        "tricycle_controller/TricycleController",
        {
            "traction_joint_name": "traction",
            "steering_joint_name": "steer",
            "wheelbase": 1.0,
            "wheel_radius": 0.5,
            "publish_ackermann_command": true,
            "cmd_vel_timeout": 10000,
        }
    )
    assert_true(rig.cm.switch_controller(["trike"], [], STRICT)[0])
    let spin = c.twist_to_ackermann(0.0, 1.0)
    assert_near(spin[0], 3.14159265358979 / 2.0)
    assert_near(spin[1], 2.0)
    let turn = c.twist_to_ackermann(1.0, 0.5)
    assert_near(turn[0], atan(0.5))
    assert_near(turn[1], 1.0 / (0.5 * cos(atan(0.5))))
    for i in 0..5 {
        _ref(rig, "/trike/cmd_vel", 1.0, 0.0, 0.0)
        rig.run(20)
    }
    assert_near(rig.command("traction/velocity"), 2.0)
    assert_near(rig.command("steer/position"), 0.0)
    assert_true(c.odom.pose[0] > 0.5)
    assert_near(c.odom.linear, 1.0, 1e-6)
    _ref(rig, "/trike/cmd_vel", 1.0, 0.0, 0.5)
    rig.run(5)
    assert_near(rig.command("steer/position"), atan(0.5))
    assert_near(rig.command("traction/velocity"), 1.0 / (0.5 * cos(atan(0.5))))
    rig.close()
}

fn test_mecanum_speed_limiter_ramps_the_reference() -> void {
    let rig = ControlRig(wheeled_urdf(["fl", "fr", "rr", "rl"]))
    rig.load(
        "mec",
        "mecanum_drive_controller/MecanumDriveController",
        {
            "front_left_wheel_command_joint_name": "fl",
            "front_right_wheel_command_joint_name": "fr",
            "rear_right_wheel_command_joint_name": "rr",
            "rear_left_wheel_command_joint_name": "rl",
            "kinematics.wheels_radius": 0.5,
            "kinematics.sum_of_robot_center_projection_on_X_Y_axis": 1.0,
            "reference_timeout": 10.0,
            "linear.x.max_velocity": 0.5,
            "linear.x.max_acceleration": 1.0,
        }
    )
    assert_true(rig.cm.switch_controller(["mec"], [], STRICT)[0])
    _ref(rig, "/mec/reference", 2.0, 0.0, 0.0)
    rig.run(1)
    let first = rig.command("fl/velocity")
    assert_true(first > 0.0 and first < 0.1, f"{first}")
    rig.run(100)
    assert_near(rig.command("fl/velocity"), 1.0)
    rig.close()
}

fn _adm_rig(extra: dict[str, any]) -> ControlRig {
    let rig = ControlRig(ft_arm_urdf())
    var params: dict[str, any] = {
        "joints": ["joint1", "joint2"],
        "command_interfaces": ["position"],
        "state_interfaces": ["position", "velocity"],
        "kinematics.plugin_name": "kinematics_interface_kdl/KinematicsInterfaceKDL",
        "kinematics.base": "base_link",
        "kinematics.tip": "tool",
        "ft_sensor.name": "ft",
        "ft_sensor.filter_coefficient": 1.0,
        "admittance.mass": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        "admittance.damping_ratio": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        "admittance.stiffness": [100.0, 100.0, 100.0, 100.0, 100.0, 100.0],
        "admittance.selected_axes": [true, true, false, false, false, false],
    }
    for (k, v) in extra.items() { params[k] = v }
    rig.load("adm", "admittance_controller/AdmittanceController", params)
    assert_true(rig.cm.switch_controller(["adm"], [], STRICT)[0])
    return rig
}

fn test_admittance_gravity_compensation_and_control_frame() -> void {
    let rig = _adm_rig(
        {
            "fixed_world_frame.frame.id": "base_link",
            "gravity_compensation.frame.id": "tool",
            "gravity_compensation.CoG.pos": [0.1, 0.0, 0.0],
            "gravity_compensation.CoG.force": 10.0,
        }
    )
    let c: any = rig.cm.controllers["adm"].controller
    let rm = rig.cm.resource_manager
    rm.values[rm.state_slots["ft/force.z"]] = -10.0
    rm.values[rm.state_slots["ft/torque.y"]] = 1.0
    rig.run(50)
    for i in 0..6 { assert_near(c.wrench_base[i], 0.0, 1e-9) }
    assert_near(rig.state("joint1/position"), 0.0, 1e-9)
    rig.close()
    let stiff = _adm_rig({"admittance.selected_axes": [true, false, false, false, false, false]})
    let srm = stiff.cm.resource_manager
    srm.values[srm.state_slots["ft/force.y"]] = 2.0
    stiff.run(100)
    assert_near(stiff.state("joint1/position"), 0.0, 1e-9)
    stiff.close()
}

fn _kdl(params: dict[str, any]) -> (any, Node) {
    let node = Node(
        "kin",
        context: Context(args: [], time: TimeSource.manual_at()),
        enable_rosout: false
    )
    for (k, v) in params.items() { node.declare_parameter(k, v) }
    return (load_kinematics("kinematics_interface_kdl/KinematicsInterfaceKDL"), node)
}

fn test_kinematics_plugin_fk_jacobian_and_ik() -> void {
    let urdf = ft_arm_urdf()
    let (kin, node) = _kdl(
        {
            "kinematics.base": "base_link",
            "kinematics.tip": "tool",
            "kinematics.alpha": 1e-9,
        }
    )
    assert_true(kin.initialize(urdf, node, "kinematics"))
    assert_eq(kin.movable.map(|j| j.name), ["joint1", "joint2"])
    let q = [0.4, -0.7]
    let pose: Transform = kin.calculate_link_transform(q, "tool") ?? (throw ValueError("fk"))
    let model = KinematicModel(parse_urdf(urdf))
    let want = model.link_poses({"joint1": 0.4, "joint2": -0.7})["tool"]
    assert_near(pose.origin.x, want.origin.x, 1e-12)
    assert_near(pose.origin.y, want.origin.y, 1e-12)
    let j: list[list[float]] = kin.calculate_jacobian(q, "tool") ?? []
    let numeric = jacobian(model, "base_link", "tool", ["joint1", "joint2"], q)
    for r in 0..6 {
        for c in 0..2 { assert_near(j[r][c], numeric[r][c], 1e-5) }
    }
    let l1: list[list[float]] = kin.calculate_jacobian(q, "l1") ?? []
    assert_eq((l1[0][1], l1[5][1]), (0.0, 0.0))
    let inv: list[list[float]] = kin.calculate_jacobian_inverse(q, "tool") ?? []
    assert_eq((inv.len(), inv[0].len()), (2, 6))
    let dx: list[float] = kin.convert_joint_deltas_to_cartesian_deltas(q, [0.01, -0.02], "tool") ?? []
    assert_near(dx[5], -0.01, 1e-12)
    let dq: list[float] = kin.convert_cartesian_deltas_to_joint_deltas(q, dx, "tool") ?? []
    assert_near(dq[0], 0.01, 1e-6)
    assert_near(dq[1], -0.02, 1e-6)
    let ik: list[float] = kin.solve_ik(pose, "tool", [0.0, 0.1]) ?? (throw ValueError("ik"))
    let back: Transform = kin.calculate_link_transform(ik, "tool") ?? Transform()
    assert_near(back.origin.x, pose.origin.x, 1e-6)
    assert_near(back.origin.y, pose.origin.y, 1e-6)
    assert_eq(kin.solve_ik(Transform(Vector3(5.0, 0.0, 0.0)), "tool", [0.0, 0.0]), null)
    assert_eq(kin.calculate_link_transform([0.0], "tool"), null)
    assert_eq(kin.calculate_jacobian(q, "nowhere"), null)
    assert_true(kin.calculate_link_transform(q, "base_link") != null)
    let (swapped, n2) = _kdl({"kinematics.base": "tool", "kinematics.tip": "base_link"})
    assert_true(swapped.initialize(urdf, n2, "kinematics"))
    assert_eq((swapped.root_name, swapped.tip_name), ("base_link", "tool"))
    let (bad, n3) = _kdl({"kinematics.base": "base_link"})
    assert_true(not bad.initialize(urdf, n3, "kinematics"))
}
