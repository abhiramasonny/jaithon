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

#: A config file of the Panda MoveIt config (`kinematics.yaml`, `ompl_planning.yaml`, ...) parsed.
pub fn panda_config(name: str) -> any {
    return parse_yaml(
        read_file(
            Path(share_dir()).join("moveit_resources_panda_moveit_config", "config", name).to_str()
        )
    )
}
