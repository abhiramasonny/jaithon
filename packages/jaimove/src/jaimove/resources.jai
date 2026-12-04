#: The robot descriptions shipped in jaimove's `share/` (the MoveIt resources Panda) and loading them.
from std.io import Path, read_file
from jairos.yaml import parse_yaml
from .model import RobotModel

fn _anchor() -> void { }

#: jaimove's `share/` directory.
pub fn share_dir() -> str {
    let file = Path(__prim__.function_source(_anchor)[0])
    return file.parent().parent().parent().join("share").to_str()
}

#: The Panda from `moveit_resources_panda_description` and `moveit_resources_panda_moveit_config` (arm and
#: hand groups, the SRDF's ACM, `joint_limits.yaml` applied), as MoveIt's tutorials load it.
pub fn panda_model() -> RobotModel {
    let share = Path(share_dir())
    let desc = share.join("moveit_resources_panda_description")
    let config = share.join("moveit_resources_panda_moveit_config")
    let model = RobotModel(
        read_file(desc.join("urdf", "panda.urdf").to_str()),
        read_file(config.join("config", "panda.srdf").to_str()),
        {
            "moveit_resources_panda_description": desc.to_str(),
            "moveit_resources_panda_moveit_config": config.to_str(),
        }
    )
    model.apply_joint_limits(
        parse_yaml(read_file(config.join("config", "joint_limits.yaml").to_str()))
    )
    return model
}

#: The Panda URDF with a `mock_components/GenericSystem` ros2_control block for the seven arm joints and the
#: finger joint, starting at the SRDF's `ready` pose (fingers open), for driving it with jaiROS controllers.
pub fn panda_mock_urdf() -> str {
    let share = Path(share_dir())
    let urdf = read_file(
        share.join("moveit_resources_panda_description", "urdf", "panda.urdf").to_str()
    )
    let ready = [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785]
    var block = "  <ros2_control name=\"PandaMock\" type=\"system\">\n    <hardware>\n      <plugin>mock_components/GenericSystem</plugin>\n      <param name=\"calculate_dynamics\">true</param>\n    </hardware>\n"
    for i in 0..8 {
        let name = if i < 7 { f"panda_joint{i + 1}" } else { "panda_finger_joint1" }
        let init = if i < 7 { ready[i] } else { 0.035 }
        block += f"    <joint name=\"{name}\">\n      <command_interface name=\"position\"/>\n      <state_interface name=\"position\">\n        <param name=\"initial_value\">{init}</param>\n      </state_interface>\n      <state_interface name=\"velocity\"/>\n    </joint>\n"
    }
    block += "  </ros2_control>\n"
    let end = urdf.rfind("</robot>")
    return urdf.slice(0, end) + block + "</robot>\n"
}

#: A config file of the Panda MoveIt config (`kinematics.yaml`, `ompl_planning.yaml`, ...) parsed.
pub fn panda_config(name: str) -> any {
    return parse_yaml(
        read_file(
            Path(share_dir()).join("moveit_resources_panda_moveit_config", "config", name).to_str()
        )
    )
}
