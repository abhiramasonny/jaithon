#: joint_limits and transmission_interface: limits from the URDF and interface params, the saturation
#: limiter by hand, enforcement in the controller manager, and the three transmissions both ways.
import jairos as ros
from jairos import Parameter, Node, Context, TimeSource, Duration
from jairos.urdf import parse as parse_urdf
from jairos.control import JointLimits, SoftJointLimits, JointSaturationLimiter, limits_from_urdf, soft_limits_from_urdf
from jairos.control import JointLimitsError, apply_interface_limits
from jairos.control import declare_joint_limits, SimpleTransmission, DifferentialTransmission, FourBarLinkageTransmission
from jairos.control import load_transmission, parse_control_resources_from_urdf, TransmissionError, STRICT
from jairos.control.testing import ControlRig, arm_urdf
from jairos.msg.std_msgs import Float64MultiArray
from std.test import assert_eq, assert_true, assert_near, assert_throws

let URDF = "<robot name='r'><link name='a'/><link name='b'/><link name='c'/>" +
    "<joint name='j1' type='revolute'><parent link='a'/><child link='b'/><limit lower='-1.0' upper='1.0' effort='5' velocity='2'/>" +
    "<safety_controller soft_lower_limit='-0.8' soft_upper_limit='0.8' k_position='10' k_velocity='3'/></joint>" +
    "<joint name='j2' type='continuous'><parent link='b'/><child link='c'/><limit effort='0' velocity='1.5'/></joint></robot>"

fn test_limits_from_urdf_and_parameters() -> void {
    let robot = parse_urdf(URDF)
    let l1 = limits_from_urdf(robot.joint("j1") ?? (throw ValueError("j1")))
    assert_eq((l1.has_position_limits, l1.min_position, l1.max_position), (true, -1.0, 1.0))
    assert_eq(
        (l1.has_velocity_limits, l1.max_velocity, l1.has_effort_limits, l1.max_effort),
        (true, 2.0, true, 5.0)
    )
    let l2 = limits_from_urdf(robot.joint("j2") ?? (throw ValueError("j2")))
    assert_eq(
        (l2.has_position_limits, l2.angle_wraparound, l2.has_effort_limits, l2.max_velocity),
        (false, true, false, 1.5)
    )
    let soft = soft_limits_from_urdf(robot.joint("j1") ?? (throw ValueError("j1"))) ?? (throw ValueError("soft"))
    assert_eq(
        (soft.min_position, soft.max_position, soft.k_position, soft.k_velocity),
        (-0.8, 0.8, 10.0, 3.0)
    )
    let ctx = Context(args: [], time: TimeSource.manual_at())
    let n = Node(
        "limits",
        context: ctx,
        enable_rosout: false,
        parameter_overrides: {
            "joint_limits.j1.max_velocity": 1.0,
            "joint_limits.j1.has_acceleration_limits": true,
            "joint_limits.j1.max_acceleration": 4.0,
            "joint_limits.j1.max_position": 3.0,
        }
    )
    let p = declare_joint_limits(n, "j1", l1)
    assert_eq(
        (p.max_velocity, p.has_acceleration_limits, p.max_acceleration, p.max_position),
        (1.0, true, 4.0, 1.0)
    )
    ctx.shutdown()
}

fn hard_limits() -> JointLimits {
    let lim = JointLimits()
    lim.restrict("position", -1.0, 1.0)
    lim.restrict("velocity", -2.0, 2.0)
    lim.restrict("effort", -5.0, 5.0)
    return lim
}

fn test_saturation_limiter_by_hand() -> void {
    let s = JointSaturationLimiter()
    s.add_joint("j", hard_limits(), null, [0, 1, -1, -1, -1, 2, 3, 4, -1, -1])
    var v: list[float] = [0.0, 0.0, 0.5, 0.0, 0.0]
    s.enforce(v, 0.01)
    assert_near(v[2], 0.02)
    v[2] = 0.03
    s.enforce(v, 0.01)
    assert_near(v[2], 0.03)
    v[2] = 5.0
    v[3] = 3.0
    v[4] = -7.0
    assert_eq(s.enforce(v, 0.01), 3)
    assert_near(v[2], 0.05)
    assert_near(v[3], 2.0)
    assert_near(v[4], -5.0)
    v[0] = 0.999
    v[3] = 1.0
    s.enforce(v, 0.01)
    assert_near(v[3], 0.1)
    v[0] = 1.2
    assert_throws(JointLimitsError, || s.enforce(v, 0.01))
    let vel = JointSaturationLimiter()
    vel.add_joint("j", hard_limits(), null, [0, 1, -1, -1, -1, -1, 2, 3, -1, -1])
    var w: list[float] = [1.2, 0.5, 1.0, 3.0]
    vel.enforce(w, 0.01)
    assert_eq((w[2], w[3]), (0.0, 0.0))
    w[0] = 1.001
    w[2] = -1.0
    vel.enforce(w, 0.01)
    assert_near(w[2], -1.0)
    w[2] = 1.0
    vel.enforce(w, 0.01)
    assert_eq(w[2], 0.0)
    let soft = JointSaturationLimiter()
    soft.add_joint(
        "j",
        hard_limits(),
        SoftJointLimits(-0.8, 0.8, 10.0, 3.0),
        [0, 1, -1, -1, -1, -1, 2, -1, -1, -1]
    )
    var x: list[float] = [0.79, 0.0, 2.0]
    soft.enforce(x, 0.01)
    assert_near(x[2], 0.1)
    x[0] = 0.85
    x[2] = 2.0
    soft.enforce(x, 0.01)
    assert_near(x[2], -3.14159265358979 / 180.0)
}

fn test_jerk_claims_and_interface_limits() -> void {
    let urdf = "<robot name='r'><link name='a'/><link name='b'/>" +
        "<joint name='j1' type='revolute'><parent link='a'/><child link='b'/><limit lower='-1.0' upper='1.0' effort='5' velocity='2'/></joint>" +
        "<ros2_control name='hw' type='system'><hardware><plugin>mock_components/GenericSystem</plugin></hardware>" +
        "<joint name='j1'><command_interface name='position'><param name='min'>-0.5</param><param name='max'>2.0</param></command_interface>" +
        "<command_interface name='velocity'><param name='min'>-1.5</param><param name='max'>3</param></command_interface>" +
        "<command_interface name='acceleration'><param name='min'>-4</param><param name='max'>6</param></command_interface>" +
        "<command_interface name='jerk'><param name='max'>-20</param></command_interface>" +
        "<command_interface name='effort'><limits enable='false'/><param name='max'>1</param></command_interface>" +
        "<state_interface name='position'/></joint></ros2_control></robot>"
    let info = parse_control_resources_from_urdf(urdf)[0].joints[0]
    let robot = parse_urdf(urdf)
    let l = apply_interface_limits(
        info,
        limits_from_urdf(robot.joint("j1") ?? (throw ValueError("j1")))
    )
    assert_eq((l.min_position, l.max_position, l.max_velocity), (-0.5, 1.0, 1.5))
    assert_eq(
        (
            l.has_acceleration_limits,
            l.max_acceleration,
            l.has_deceleration_limits,
            l.max_deceleration
        ),
        (true, 6.0, true, 4.0)
    )
    assert_eq((l.has_jerk_limits, l.max_jerk, l.has_effort_limits), (true, 20.0, false))
    let off = urdf.replace(
        "<joint name='j1'><command_interface",
        "<joint name='j1'><limits enable='false'/><command_interface"
    )
    let none = apply_interface_limits(
        parse_control_resources_from_urdf(off)[0].joints[0],
        limits_from_urdf(robot.joint("j1") ?? (throw ValueError("j1")))
    )
    assert_eq(
        (none.has_position_limits, none.has_velocity_limits, none.has_jerk_limits),
        (false, false, false)
    )
    let s = JointSaturationLimiter()
    s.add_joint("j1", l, null, [-1, -1, -1, -1, -1, -1, -1, -1, 0, 1])
    var v: list[float] = [9.0, -50.0]
    assert_eq(s.enforce(v, 0.01, {}), 0)
    assert_eq(v, [9.0, -50.0])
    assert_eq(s.enforce(v, 0.01, {"j1/acceleration": "c", "j1/jerk": "c"}), 2)
    assert_eq(v, [6.0, -20.0])
}

fn test_manager_enforces_command_limits() -> void {
    let urdf = arm_urdf(1, command: ["position"], state: ["position"]).replace(
        "lower=\"-3.14\" upper=\"3.14\" effort=\"10\" velocity=\"2\"",
        "lower=\"-0.5\" upper=\"0.5\" effort=\"10\" velocity=\"1\""
    )
    let rig = ControlRig(urdf, {"enforce_command_limits": true})
    rig.load(
        "fwd",
        "forward_command_controller/ForwardCommandController",
        {"joints": ["joint1"], "interface_name": "position"}
    )
    assert_true(rig.cm.switch_controller(["fwd"], [], STRICT)[0])
    rig.probe.publisher(Float64MultiArray, "/fwd/commands").publish(Float64MultiArray(data: [2.0]))
    rig.settle()
    rig.run(1)
    assert_near(rig.command("joint1/position"), 0.01)
    rig.run(100)
    assert_near(rig.state("joint1/position"), 0.5)
    assert_eq(rig.cm.resource_manager.limiter.names, ["joint1"])
    let rm = rig.cm.resource_manager
    rm.values[rm.state_slots["joint1/position"]] = 0.6
    assert_throws(JointLimitsError, || rm.enforce_command_limits(Duration(nanoseconds: 10000000)))
    rig.close()
}

fn test_set_value_is_limited_at_set_time() -> void {
    let urdf = arm_urdf(1, command: ["position"], state: ["position"]).replace(
        "lower=\"-3.14\" upper=\"3.14\" effort=\"10\" velocity=\"2\"",
        "lower=\"-0.5\" upper=\"0.5\" effort=\"10\" velocity=\"1\""
    )
    let rig = ControlRig(urdf, {"enforce_command_limits": true})
    let rm = rig.cm.resource_manager
    assert_true(rm.limit_on_set)
    assert_near(rm.set_period, 0.01)
    rm.values[rm.state_slots["joint1/position"]] = 0.0
    let cmd = rm.claim_command_interface("joint1/position", "probe")
    cmd.set_value(5.0)
    assert_near(cmd.get_value(), 0.01)
    assert_true(cmd.is_limited())
    cmd.set_value(5.0)
    assert_near(cmd.get_value(), 0.02)
    cmd.set_value(0.015)
    assert_near(cmd.get_value(), 0.015)
    assert_true(not cmd.is_limited())
    rm.values[rm.state_slots["joint1/position"]] = 0.6
    assert_throws(JointLimitsError, || cmd.set_value(0.1))
    rm.release_command_interface("joint1/position")
    rig.close()
    let free = ControlRig(urdf)
    let raw = free.cm.resource_manager.claim_command_interface("joint1/position", "probe")
    raw.set_value(5.0)
    assert_eq(raw.get_value(), 5.0)
    free.close()
}

fn test_transmissions_both_ways() -> void {
    let s = SimpleTransmission(10.0, 0.5)
    assert_eq(s.actuator_to_joint("position", [20.0]), [2.5])
    assert_eq(s.joint_to_actuator("position", [2.5]), [20.0])
    assert_eq(s.actuator_to_joint("velocity", [20.0]), [2.0])
    assert_eq(s.actuator_to_joint("effort", [2.0]), [20.0])
    assert_eq(s.joint_to_actuator("torque", [20.0]), [2.0])
    let d = DifferentialTransmission([10.0, 10.0], [2.0, 2.0], [0.0, 0.1])
    let j = d.actuator_to_joint("position", [40.0, 20.0])
    assert_near(j[0], 1.5)
    assert_near(j[1], 0.6)
    let a = d.joint_to_actuator("position", j)
    assert_near(a[0], 40.0)
    assert_near(a[1], 20.0)
    let e = d.joint_to_actuator("effort", d.actuator_to_joint("effort", [1.0, 3.0]))
    assert_near(e[0], 1.0)
    assert_near(e[1], 3.0)
    let f = FourBarLinkageTransmission([5.0, 4.0], [2.0, 3.0])
    let fj = f.actuator_to_joint("velocity", [10.0, 8.0])
    assert_near(fj[0], 1.0)
    assert_near(fj[1], (2.0 - 1.0) / 3.0)
    let fa = f.joint_to_actuator("velocity", fj)
    assert_near(fa[0], 10.0)
    assert_near(fa[1], 8.0)
    let fe = f.joint_to_actuator("effort", f.actuator_to_joint("effort", [1.5, -2.0]))
    assert_near(fe[0], 1.5)
    assert_near(fe[1], -2.0)
    var values: list[float] = [20.0, 0.0, 0.0, 0.0]
    s.bind(values, {"position": [1]}, {"position": [0]})
    s.read()
    assert_eq(values[1], 2.5)
    values[1] = 3.0
    s.write()
    assert_eq(values[0], 25.0)
    assert_throws(TransmissionError, || SimpleTransmission(0.0))
}

fn test_transmission_from_ros2_control_tag() -> void {
    let urdf = "<robot name='r'><link name='a'/><link name='b'/><link name='c'/>" +
        "<joint name='j1' type='continuous'><parent link='a'/><child link='b'/></joint>" +
        "<joint name='j2' type='continuous'><parent link='b'/><child link='c'/></joint>" +
        "<ros2_control name='hw' type='system'><hardware><plugin>mock_components/GenericSystem</plugin></hardware>" +
        "<joint name='j1'><command_interface name='position'/><state_interface name='position'/></joint>" +
        "<joint name='j2'><command_interface name='position'/><state_interface name='position'/></joint>" +
        "<transmission name='wrist'><plugin>transmission_interface/DifferentialTransmission</plugin>" +
        "<actuator name='m1' role='actuator1'><mechanical_reduction>50</mechanical_reduction></actuator>" +
        "<actuator name='m2' role='actuator2'><mechanical_reduction>-50</mechanical_reduction></actuator>" +
        "<joint name='j1' role='joint1'><offset>0.5</offset><mechanical_reduction>2.0</mechanical_reduction></joint>" +
        "<joint name='j2' role='joint2'><mechanical_reduction>-2.0</mechanical_reduction></joint>" +
        "</transmission></ros2_control></robot>"
    let info = parse_control_resources_from_urdf(urdf)[0].transmissions[0]
    assert_eq(
        (info.name, info.type_, info.actuators[1].role, info.joints[0].offset),
        ("wrist", "transmission_interface/DifferentialTransmission", "actuator2", 0.5)
    )
    let t: any = load_transmission(info)
    assert_true(t is DifferentialTransmission)
    assert_eq(t.ar, [50.0, -50.0])
    info.type_ = "transmission_interface/SimpleTransmission"
    assert_throws(TransmissionError, || load_transmission(info))
}
