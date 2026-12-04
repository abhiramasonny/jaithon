#: ros2_control: the `<ros2_control>` parser, the resource manager, the controller manager's lifecycle,
#: strict and best-effort switching, chaining, its services, hardware failures and the simple controllers.
import jairos as ros
from jairos import Time, Duration, LifecycleState, TransitionCallbackReturn, Parameter
from jairos.control import parse_control_resources_from_urdf, HardwareDescriptionError, ResourceManager, ResourceError
from jairos.control import SystemInterface, ReturnType, register_hardware, STRICT, BEST_EFFORT, ACTIVE, INACTIVE, UNCONFIGURED
from jairos.control.testing import ControlRig, arm_urdf
from jairos.msg.std_msgs import Float64MultiArray
from jairos.msg.sensor_msgs import JointState
from jairos.msg.geometry_msgs import WrenchStamped
from jairos.msg.control_msgs import DynamicJointState, GripperCommandAction
from jairos.msg.lifecycle_msgs import State as StateMsg
import jairos.msg.controller_manager_msgs as cmm
from std.test import assert_eq, assert_true, assert_false, assert_throws, assert_near

fn test_parse_ros2_control_tag() -> void {
    let infos = parse_control_resources_from_urdf(
        arm_urdf(
            2,
            extras: true,
            initial: [0.0, 0.5],
            hardware: {"calculate_dynamics": "false"}
        )
    )
    assert_eq(infos.len(), 2)
    let arm = infos[0]
    assert_eq(arm.name, "ArmSystem")
    assert_eq(arm.type_, "system")
    assert_eq(arm.hardware_plugin_name, "mock_components/GenericSystem")
    assert_eq(arm.hardware_parameters, {"calculate_dynamics": "false"})
    assert_eq(arm.joints.map(|j| j.name), ["joint1", "joint2"])
    assert_eq(arm.joints[1].command_interfaces.map(|c| c.name), ["position", "velocity"])
    assert_eq(arm.joints[1].state_interfaces[0].initial(), 0.5)
    assert_true(
        arm.joints[0].command_interfaces[0].initial() !=
            arm.joints[0].command_interfaces[0].initial()
    )
    assert_eq(arm.sensors[0].name, "tcp_fts")
    assert_eq(arm.sensors[0].parameters, {"frame_id": "tool"})
    assert_eq(arm.gpios[0].name, "flange_io")
    assert_eq(infos[1].type_, "actuator")
    let base = "<robot name='r'><link name='a'/><link name='b'/><joint name='j' type='continuous'><parent link='a'/><child link='b'/></joint>"
    assert_throws(
        HardwareDescriptionError,
        || parse_control_resources_from_urdf(base + "<ros2_control name='x' type='system'><joint name='j'/></ros2_control></robot>")
    )
    assert_throws(
        HardwareDescriptionError,
        || parse_control_resources_from_urdf(base + "<ros2_control name='x' type='robot'><hardware><plugin>p</plugin></hardware></ros2_control></robot>")
    )
    assert_throws(
        HardwareDescriptionError,
        || parse_control_resources_from_urdf(base + "<ros2_control name='x' type='system'><hardware><plugin>p</plugin></hardware><joint name='nope'/></ros2_control></robot>")
    )
    assert_throws(HardwareDescriptionError, || parse_control_resources_from_urdf(base + "</robot>"))
}

fn test_resource_manager_claims_and_hardware_lifecycle() -> void {
    let rm = ResourceManager(arm_urdf(2, extras: true))
    assert_eq(rm.components_summary().map(|c| c[3]), ["unconfigured", "unconfigured"])
    assert_eq(rm.available_command_interfaces(), [])
    assert_true(rm.set_component_state("ArmSystem", ACTIVE))
    assert_eq(
        rm.available_command_interfaces(),
        [
            "joint1/position",
            "joint1/velocity",
            "joint2/position",
            "joint2/velocity",
            "flange_io/out1",
        ]
    )
    assert_true(rm.state_interface_is_available("tcp_fts/force.z"))
    let c = rm.claim_command_interface("joint1/position", "a")
    c.set_value(0.25)
    assert_eq(rm.values[rm.command_slots["joint1/position"]], 0.25)
    assert_true(rm.command_interface_is_claimed("joint1/position"))
    assert_throws(ResourceError, || rm.claim_command_interface("joint1/position", "b"))
    assert_throws(ResourceError, || rm.claim_command_interface("finger_joint/position", "b"))
    assert_throws(ResourceError, || rm.claim_command_interface("nope/position", "b"))
    rm.read(Time(1, 0), Duration(0.01))
    assert_eq(rm.values[rm.state_slots["joint1/position"]], 0.25)
    rm.release_command_interface("joint1/position")
    assert_true(rm.set_component_state("ArmSystem", UNCONFIGURED))
    assert_false(rm.command_interface_is_available("joint1/position"))
    assert_false(rm.state_interface_is_available("joint1/position"))
    assert_true(rm.set_component_state("GripperActuator", INACTIVE))
    assert_true(rm.command_interface_is_available("finger_joint/position"))
}

class FlakySystem extends SystemInterface {
    pub var fail_read: bool

    pub fn init(self) {
        super.init()
        self.fail_read = false
    }

    pub fn read(self, time: Time, period: Duration) -> ReturnType {
        if self.fail_read { return ReturnType.ERROR }
        return ReturnType.OK
    }
}

register_hardware("test/FlakySystem", FlakySystem)

fn _fwd(rig: ControlRig, name: str, joints: list[str], iface: str = "position") -> any {
    return rig.load(
        name,
        "forward_command_controller/ForwardCommandController",
        {"joints": joints, "interface_name": iface}
    )
}

fn test_load_configure_switch_unload() -> void {
    let rig = ControlRig(arm_urdf(2, extras: true))
    let cm = rig.cm
    let jsb = rig.load("jsb", "joint_state_broadcaster/JointStateBroadcaster")
    let a = _fwd(rig, "pos_a", ["joint1", "joint2"])
    let b = _fwd(rig, "pos_b", ["joint2"])
    let v = _fwd(rig, "vel", ["joint1", "joint2"], "velocity")
    assert_eq(
        cm.list_controllers().map(|c| c.state),
        ["inactive", "inactive", "inactive", "inactive"]
    )
    assert_throws(
        Error,
        || cm.load_controller("jsb", "joint_state_broadcaster/JointStateBroadcaster")
    )
    assert_throws(Error, || cm.load_controller("x", "no_such/Controller"))
    let (ok1, msg1) = cm.switch_controller(["pos_a", "pos_b"], [], STRICT)
    assert_false(ok1)
    assert_true(msg1.contains("Resource conflict"), msg1)
    assert_eq(a.lifecycle_id, INACTIVE)
    assert_eq(b.lifecycle_id, INACTIVE)
    let (ok2, msg2) = cm.switch_controller(["jsb", "pos_a", "pos_b", "nope"], [], BEST_EFFORT)
    assert_true(ok2, msg2)
    assert_eq(jsb.lifecycle_id, ACTIVE)
    assert_eq(a.lifecycle_id, ACTIVE)
    assert_eq(b.lifecycle_id, INACTIVE)
    let listed = cm.list_controllers()
    assert_eq(listed[1].claimed_interfaces, ["joint1/position", "joint2/position"])
    assert_eq(listed[1].type_, "forward_command_controller/ForwardCommandController")
    assert_eq(listed[0].required_state_interfaces.len(), 13)
    let (ok3, msg3) = cm.switch_controller(["pos_b"], ["pos_a"], STRICT)
    assert_true(ok3, msg3)
    assert_eq(a.lifecycle_id, INACTIVE)
    assert_eq(cm.list_controllers()[2].claimed_interfaces, ["joint2/position"])
    assert_true(cm.switch_controller(["vel"], ["pos_b"], STRICT)[0])
    assert_false(cm.switch_controller(["vel"], [], STRICT)[0])
    assert_true(cm.switch_controller(["vel"], [], BEST_EFFORT)[0])
    assert_false(cm.unload_controller("vel"))
    assert_true(cm.unload_controller("pos_a"))
    assert_eq(cm.controller_names(), ["jsb", "pos_b", "vel"])
    assert_true(cm.cleanup_controller("pos_b"))
    assert_eq(b.lifecycle_id, UNCONFIGURED)
    assert_false(cm.switch_controller(["pos_b"], [], STRICT)[0])
    rig.close()
}

fn test_forward_commands_reach_hardware_and_joint_states() -> void {
    let rig = ControlRig(arm_urdf(2, extras: true, initial: [0.0, 0.5]))
    rig.load("jsb", "joint_state_broadcaster/JointStateBroadcaster")
    _fwd(rig, "fwd", ["joint1", "joint2"])
    assert_true(rig.cm.switch_controller(["jsb", "fwd"], [], STRICT)[0])
    var states: list[JointState] = []
    var dynamic: list[DynamicJointState] = []
    rig.probe.subscribe(JointState, "/joint_states", |m| states.push(m))
    rig.probe.subscribe(DynamicJointState, "/dynamic_joint_states", |m| dynamic.push(m))
    let p = rig.probe.publisher(Float64MultiArray, "/fwd/commands")
    rig.run(1)
    assert_eq(states[0].name, ["joint1", "joint2", "finger_joint"])
    assert_eq(states[0].position, [0.0, 0.5, 0.0])
    p.publish(Float64MultiArray(data: [0.3, -0.2]))
    rig.settle()
    rig.run(2)
    assert_eq(rig.command("joint1/position"), 0.3)
    assert_eq(rig.state("joint2/position"), -0.2)
    let last = states[states.len() - 1]
    assert_eq(last.position, [0.3, -0.2, 0.0])
    let dj = dynamic[dynamic.len() - 1]
    assert_eq(dj.joint_names, ["joint1", "joint2", "tcp_fts", "flange_io", "finger_joint"])
    assert_eq(dj.interface_values[0].interface_names, ["position", "velocity"])
    p.publish(Float64MultiArray(data: [1.0]))
    rig.settle()
    rig.run(1)
    assert_eq(rig.cm.get_controller("fwd").lifecycle_id, INACTIVE)
    rig.close()
}

fn test_chained_pid_under_forward_controller() -> void {
    let rig = ControlRig(
        arm_urdf(
            1,
            command: ["velocity"],
            state: ["position", "velocity"],
            hardware: {"calculate_dynamics": "true"}
        )
    )
    rig.load(
        "pid",
        "pid_controller/PidController",
        {
            "dof_names": ["joint1"],
            "command_interface": "velocity",
            "reference_and_state_interfaces": ["position"],
            "gains.joint1.p": 2.0,
        }
    )
    rig.load(
        "upstream",
        "forward_command_controller/ForwardCommandController",
        {"joints": ["pid/joint1"], "interface_name": "position"}
    )
    let cm = rig.cm
    assert_eq(
        cm.resource_manager.command_interface_keys().filter(|k| k.starts_with("pid/")),
        ["pid/joint1/position"]
    )
    let (bad, why) = cm.switch_controller(["upstream"], [], STRICT)
    assert_false(bad)
    assert_true(why.contains("not and will not be active"), why)
    assert_true(cm.switch_controller(["upstream", "pid"], [], STRICT)[0])
    assert_true(cm.get_controller("pid").is_in_chained_mode())
    assert_eq(cm.active_order.map(|s| s.name), ["upstream", "pid"])
    let listed = cm.list_controllers()
    assert_true(listed[0].is_chained)
    assert_eq(listed[1].chain_connections[0].name, "pid")
    rig.probe.publisher(Float64MultiArray, "/upstream/commands").publish(
        Float64MultiArray(data: [1.0])
    )
    rig.settle()
    rig.run(1)
    assert_near(rig.command("joint1/velocity"), 2.0, 1e-9)
    rig.run(500)
    assert_near(rig.state("joint1/position"), 1.0, 1e-3)
    assert_false(cm.switch_controller([], ["pid"], STRICT)[0])
    assert_true(cm.switch_controller([], ["upstream", "pid"], STRICT)[0])
    assert_false(cm.get_controller("pid").is_in_chained_mode())
    rig.close()
}

fn test_services_and_hardware_state() -> void {
    let rig = ControlRig(arm_urdf(2, extras: true))
    _fwd(rig, "fwd", ["joint1", "joint2"])
    let n = rig.probe
    fn call(srv: any, name: str, req: any) -> any {
        let f = n.client(srv, "/controller_manager/" + name).call_async(req)
        rig.settle(40)
        assert_true(f.done(), name)
        return f.result()
    }
    let sw = call(
        cmm.SwitchController,
        "switch_controller",
        cmm.SwitchController.Request(activate_controllers: ["fwd"], strictness: STRICT)
    )
    assert_true(sw.ok)
    let lc = call(cmm.ListControllers, "list_controllers", cmm.ListControllers.Request())
    assert_eq(lc.controller.map(|c| (c.name, c.state)), [("fwd", "active")])
    let hi = call(
        cmm.ListHardwareInterfaces,
        "list_hardware_interfaces",
        cmm.ListHardwareInterfaces.Request()
    )
    let claimed = hi.command_interfaces.filter(|i| i.is_claimed).map(|i| i.name)
    assert_eq(claimed, ["joint1/position", "joint2/position"])
    let hc = call(
        cmm.ListHardwareComponents,
        "list_hardware_components",
        cmm.ListHardwareComponents.Request()
    )
    assert_eq(
        hc.component.map(|c| (c.name, c.type_, c.state.label)),
        [("ArmSystem", "system", "active"), ("GripperActuator", "actuator", "active")]
    )
    let types = call(
        cmm.ListControllerTypes,
        "list_controller_types",
        cmm.ListControllerTypes.Request()
    )
    assert_true(types.types.contains("joint_trajectory_controller/JointTrajectoryController"))
    let ld = call(
        cmm.LoadController,
        "load_controller",
        cmm.LoadController.Request(name: "missing_type")
    )
    assert_false(ld.ok)
    let st = call(
        cmm.SetHardwareComponentState,
        "set_hardware_component_state",
        cmm.SetHardwareComponentState.Request(
            name: "ArmSystem",
            target_state: StateMsg(2, "inactive")
        )
    )
    assert_true(st.ok)
    assert_eq(st.state.label, "inactive")
    assert_eq(rig.cm.get_controller("fwd").lifecycle_id, INACTIVE)
    let un = call(
        cmm.UnloadController,
        "unload_controller",
        cmm.UnloadController.Request(name: "fwd")
    )
    assert_true(un.ok)
    rig.close()
}

fn test_failing_hardware_deactivates_its_controllers() -> void {
    let urdf = arm_urdf(1).replace("mock_components/GenericSystem", "test/FlakySystem")
    let rig = ControlRig(urdf)
    _fwd(rig, "fwd", ["joint1"])
    assert_true(rig.cm.switch_controller(["fwd"], [], STRICT)[0])
    let hw: FlakySystem = rig.cm.resource_manager.component("ArmSystem") ?? (throw RuntimeError("no hw"))
    hw.fail_read = true
    rig.run(1)
    assert_eq(hw.lifecycle_id, UNCONFIGURED)
    assert_eq(rig.cm.get_controller("fwd").lifecycle_id, INACTIVE)
    assert_false(rig.cm.resource_manager.command_interface_is_available("joint1/position"))
    rig.close()
}

fn test_gripper_and_sensor_broadcasters() -> void {
    let rig = ControlRig(arm_urdf(2, extras: true))
    rig.load(
        "gripper",
        "position_controllers/GripperActionController",
        {"joint": "finger_joint", "goal_tolerance": 0.001}
    )
    rig.load(
        "fts",
        "force_torque_sensor_broadcaster/ForceTorqueSensorBroadcaster",
        {"sensor_name": "tcp_fts", "frame_id": "tool"}
    )
    assert_true(rig.cm.switch_controller(["gripper", "fts"], [], STRICT)[0])
    var wrenches: list[WrenchStamped] = []
    rig.probe.subscribe(WrenchStamped, "/fts/wrench", |m| wrenches.push(m))
    let rm = rig.cm.resource_manager
    rm.values[rm.state_slots["tcp_fts/force.z"]] = -9.81
    let client = ros.ActionClient(rig.probe, GripperCommandAction, "/gripper/gripper_cmd")
    let goal = GripperCommandAction.Goal()
    goal.command.position = 0.04
    goal.command.max_effort = 5.0
    let sent = client.send_goal_async(goal)
    rig.settle(40)
    assert_true(sent.result().accepted)
    let result = sent.result().get_result_async()
    rig.run(3)
    rig.settle(40)
    assert_true(result.done())
    assert_eq(result.result().status, 4)
    assert_true(result.result().result.reached_goal)
    assert_near(result.result().result.position, 0.04, 1e-9)
    assert_eq(wrenches[0].wrench.force.z, -9.81)
    assert_eq(wrenches[0].header.frame_id, "tool")
    rig.close()
}

fn test_spawn_and_update_rate_division() -> void {
    let rig = ControlRig(
        arm_urdf(2),
        {"jsb.type": "joint_state_broadcaster/JointStateBroadcaster"},
        100
    )
    assert_true(rig.cm.spawn(["jsb"]))
    let jsb = rig.cm.get_controller("jsb")
    jsb.update_rate = 25
    rig.run(20)
    assert_eq(jsb.update_count, 5)
    rig.close()
}
