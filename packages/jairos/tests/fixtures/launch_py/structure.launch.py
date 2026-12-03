"""Groups, scoped actions, environment, timers, includes and static Python."""

import os

import launch
from launch import LaunchDescription
from launch.actions import (
    AppendEnvironmentVariable,
    GroupAction,
    IncludeLaunchDescription,
    LogInfo,
    ResetEnvironment,
    SetEnvironmentVariable,
    Shutdown,
    TimerAction,
    UnsetEnvironmentVariable,
)
from launch.conditions import IfCondition
from launch.launch_description_sources import (
    AnyLaunchDescriptionSource,
    FrontendLaunchDescriptionSource,
    PythonLaunchDescriptionSource,
)
from launch.substitutions import LaunchConfiguration, ThisLaunchFileDir
from launch_ros.actions import (
    Node,
    PushROSNamespace,
    PushRosNamespace,
    SetParameter,
    SetParametersFromFile,
    SetRemap,
    SetUseSimTime,
)
from launch_ros.substitutions import FindPackageShare

ROBOTS = ["alpha", "beta"]
USE_RVIZ = False
BASE = {"package": "demo_nodes_cpp", "output": "screen"}


def robot_node(name, index=0):
    """Return a talker for one robot."""
    label = "{0}_{1}".format(name, index)
    rate = 10 if name == "alpha" else 5
    return Node(
        executable="talker",
        name=label,
        parameters=[{"rate": rate, "tag": "robot-%s" % name}],
        **BASE,
    )


def generate_launch_description():
    ld = LaunchDescription()
    ld.add_action(SetEnvironmentVariable("RCUTILS_LOGGING_BUFFERED_STREAM", "1"))
    ld.add_action(UnsetEnvironmentVariable(name="DISPLAY"))
    ld.add_action(
        AppendEnvironmentVariable("PATH", "/opt/bin", prepend=True, separator=":")
    )
    ld.add_action(AppendEnvironmentVariable("LD_LIBRARY_PATH", "/opt/lib"))
    ld.add_action(ResetEnvironment())
    ld.add_action(
        GroupAction(
            [
                PushRosNamespace("robots"),
                SetRemap(src="/cmd_vel", dst="cmd_vel"),
                SetParameter(name="use_sim_time", value=True),
                SetParametersFromFile(os.path.join("/etc", "common.yaml")),
                SetUseSimTime(True),
            ]
            + [robot_node(n, i) for i, n in enumerate(ROBOTS)],
            scoped=True,
            forwarding=False,
            launch_configurations={"robot": "alpha"},
            condition=IfCondition(LaunchConfiguration("robots")),
        )
    )
    ld.add_action(GroupAction(actions=[PushROSNamespace(namespace="solo")]))
    for i in range(2):
        ld.add_action(LogInfo(msg=f"step {i}"))
    if USE_RVIZ:
        ld.add_action(Node(package="rviz2", executable="rviz2"))
    else:
        ld.add_action(LogInfo(msg="no rviz"))
    ld.add_action(TimerAction(period=2.5, actions=[LogInfo(msg="late")]))
    ld.add_action(
        launch.actions.TimerAction(
            period=LaunchConfiguration("delay"),
            actions=[Shutdown(reason="done")],
            cancel_on_shutdown=False,
        )
    )
    ld.add_action(
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                [
                    FindPackageShare("demo_nodes_cpp"),
                    "/launch/topics/talker_listener_launch.py",
                ]
            ),
            launch_arguments={
                "robot": "beta",
                "rate": LaunchConfiguration("rate"),
            }.items(),
        )
    )
    ld.add_action(
        IncludeLaunchDescription(
            FrontendLaunchDescriptionSource("/opt/launch/a.launch.xml"),
            launch_arguments=[("x", "1")],
            condition=IfCondition("true"),
        )
    )
    ld.add_action(
        IncludeLaunchDescription(
            AnyLaunchDescriptionSource(
                os.path.join(ThisLaunchFileDir(), "b.launch.yaml")
            )
        )
    )
    ld.add_action(IncludeLaunchDescription("/opt/launch/c.launch.py"))
    return ld
