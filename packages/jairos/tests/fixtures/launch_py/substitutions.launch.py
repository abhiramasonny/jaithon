# Arguments, every substitution and every condition.

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo
from launch.actions import SetLaunchConfiguration, UnsetLaunchConfiguration
from launch.conditions import IfCondition, UnlessCondition
from launch.conditions import LaunchConfigurationEquals, LaunchConfigurationNotEquals
import launch.substitutions as subs
from launch.substitutions import (
    AndSubstitution,
    AnonName,
    Command,
    EnvironmentVariable,
    EqualsSubstitution,
    FindExecutable,
    LaunchConfiguration,
    LaunchLogDir,
    NotEqualsSubstitution,
    NotSubstitution,
    OrSubstitution,
    PathJoinSubstitution,
    PythonExpression,
    TextSubstitution,
    ThisLaunchFile,
    ThisLaunchFileDir,
)
from launch_ros.substitutions import (
    ExecutableInPackage,
    FindPackagePrefix,
    FindPackageShare,
)
from launch_ros.substitutions import Parameter


def generate_launch_description():
    use_sim = LaunchConfiguration("use_sim", default="false")
    robot = LaunchConfiguration("robot")
    share = get_package_share_directory("demo_bringup")
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "robot",
                default_value="r2",
                description="Robot name",
                choices=["r1", "r2"],
            ),
            DeclareLaunchArgument(
                "config",
                default_value=[
                    TextSubstitution(text=os.path.join(share, "config", "")),
                    robot,
                    ".yaml",
                ],
            ),
            DeclareLaunchArgument("bare"),
            LogInfo(msg=["robot is ", robot]),
            LogInfo(
                msg=PathJoinSubstitution([FindPackageShare("demo"), "urdf", robot])
            ),
            LogInfo(msg=PythonExpression(["1 + ", LaunchConfiguration("n")])),
            LogInfo(msg=EnvironmentVariable("HOME")),
            LogInfo(msg=EnvironmentVariable(name="ROBOT", default_value="none")),
            LogInfo(msg=FindPackagePrefix("demo")),
            LogInfo(msg=FindExecutable(name="xacro")),
            LogInfo(msg=ExecutableInPackage("talker", "demo_nodes_cpp")),
            LogInfo(
                msg=Command(
                    ["xacro ", PathJoinSubstitution([ThisLaunchFileDir(), "r.xacro"])]
                )
            ),
            LogInfo(msg=subs.Command("ls -l")),
            LogInfo(msg=ThisLaunchFile()),
            LogInfo(msg=AnonName("talker")),
            LogInfo(msg=NotSubstitution(use_sim)),
            LogInfo(msg=AndSubstitution(use_sim, "true")),
            LogInfo(msg=OrSubstitution(use_sim, "false")),
            LogInfo(msg=EqualsSubstitution(robot, "r1")),
            LogInfo(msg=NotEqualsSubstitution(robot, "r1")),
            LogInfo(msg=LaunchLogDir()),
            LogInfo(msg=Parameter("rate", default="10")),
            LogInfo(msg=os.path.join(share, "maps", "a.yaml")),
            LogInfo(msg=os.path.join("/opt", "ros", "x.yaml")),
            LogInfo(msg=os.environ["HOME"]),
            LogInfo(msg=os.environ.get("ROBOT_ID", "7")),
            LogInfo(msg=os.getenv("ROBOT_MODE")),
            LogInfo(msg=str(42) + "-" + str(1.5)),
            LogInfo(msg=f"{'static'}-{3}"),
            LogInfo(msg=os.path.dirname(__file__)),
            LogInfo(msg="sim", condition=IfCondition(use_sim)),
            LogInfo(msg="real", condition=UnlessCondition(use_sim)),
            LogInfo(msg="r1", condition=LaunchConfigurationEquals("robot", "r1")),
            LogInfo(
                msg="not r1", condition=LaunchConfigurationNotEquals("robot", "r1")
            ),
            SetLaunchConfiguration("mode", ["fast-", robot]),
            UnsetLaunchConfiguration("mode"),
        ]
    )
