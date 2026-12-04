"""MoveItPy for the moveit_resources Panda with joint_limits.yaml and the ompl, chomp and stomp pipelines, bound
to localhost discovery. Shared by the golden and benchmark scripts."""

import os
import pathlib

os.environ.setdefault("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST")

from moveit.planning import MoveItPy
from moveit_configs_utils import MoveItConfigsBuilder

HERE = pathlib.Path(__file__).parent


def moveit_py(name="jaimove_golden"):
    config = (
        MoveItConfigsBuilder(
            robot_name="panda", package_name="moveit_resources_panda_moveit_config"
        )
        .robot_description(file_path="config/panda.urdf.xacro")
        .trajectory_execution(file_path="config/gripper_moveit_controllers.yaml")
        .planning_pipelines(pipelines=["ompl", "chomp", "stomp"])
        .moveit_cpp(file_path=str(HERE / "moveit_cpp.yaml"))
        .to_moveit_configs()
        .to_dict()
    )
    return MoveItPy(node_name=name, config_dict=config)
