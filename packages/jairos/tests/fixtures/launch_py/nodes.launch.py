"""Nodes, lifecycle nodes, containers and processes with every keyword."""

from launch import LaunchDescription
from launch.actions import ExecuteProcess, Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import (
    ComposableNodeContainer,
    LifecycleNode,
    LoadComposableNodes,
    Node,
)
from launch_ros.descriptions import ComposableNode
from launch_ros.parameter_descriptions import ParameterFile, ParameterValue

RATE = 20


def generate_launch_description():
    params_file = LaunchConfiguration("params_file")
    talker = Node(
        package="demo_nodes_cpp",
        executable="talker",
        name="talker",
        namespace="demo",
        exec_name="talker_proc",
        parameters=[
            params_file,
            ParameterFile("/etc/talker.yaml", allow_substs=True),
            {
                "rate": RATE,
                "gain": 0.5,
                "enabled": True,
                "frame": "map",
                "ids": [1, 2, 3],
                "topic": LaunchConfiguration("topic"),
                "label": ParameterValue(LaunchConfiguration("label"), value_type=str),
                "count": ParameterValue("5", value_type=int),
                "nested": {"inner": {"deep": 1.0}},
                "joined": ["prefix_", LaunchConfiguration("suffix")],
            },
        ],
        remappings=[("chatter", "talk"), ("/tf", LaunchConfiguration("tf_topic"))],
        arguments=["--verbose", ["--rate=", LaunchConfiguration("rate")]],
        ros_arguments=["--log-level", "debug"],
        output="screen",
        respawn=True,
        respawn_delay=2.0,
        additional_env={"RCUTILS_COLORIZED_OUTPUT": "1"},
        prefix="valgrind",
        emulate_tty=True,
        sigterm_timeout="3",
        sigkill_timeout="7",
        on_exit=Shutdown(reason="talker exited"),
    )
    lifecycle = LifecycleNode(
        package="lifecycle",
        executable="lifecycle_talker",
        name="lc_talker",
        namespace="",
        autostart=True,
        on_exit=[Shutdown()],
    )
    container = ComposableNodeContainer(
        name="my_container",
        namespace="",
        package="rclcpp_components",
        executable="component_container_mt",
        output="both",
        composable_node_descriptions=[
            ComposableNode(
                package="composition",
                plugin="composition::Talker",
                name="talker",
                namespace="ns",
                parameters=[{"rate": 5}],
                remappings=[("chatter", "talk")],
                extra_arguments=[{"use_intra_process_comms": True}],
            ),
        ],
    )
    load = LoadComposableNodes(
        target_container=container,
        composable_node_descriptions=[
            ComposableNode(package="composition", plugin="composition::Listener"),
        ],
    )
    load_by_name = LoadComposableNodes(
        target_container="/other_container",
        composable_node_descriptions=[
            ComposableNode(package="composition", plugin="composition::Server"),
        ],
    )
    process = ExecuteProcess(
        cmd=["ros2", "bag", "record", ["-o", LaunchConfiguration("bag")]],
        cwd="/tmp",
        name="recorder",
        env={"PATH": "/usr/bin"},
        additional_env={"EXTRA": "yes"},
        shell=False,
        output="log",
        respawn=False,
        respawn_delay=1,
        prefix="nice",
        sigterm_timeout="4",
        sigkill_timeout="9",
        on_exit=[Shutdown()],
    )
    return LaunchDescription(
        [talker, lifecycle, container, load, load_by_name, process]
    )
