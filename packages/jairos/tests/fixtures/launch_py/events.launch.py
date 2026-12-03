"""Event handlers, lifecycle transitions and the action ids they target."""

import launch
from launch import LaunchDescription
from launch.actions import EmitEvent, ExecuteProcess, LogInfo, RegisterEventHandler
from launch.event_handlers import (
    OnExecutionComplete,
    OnProcessExit,
    OnProcessIO,
    OnProcessStart,
    OnShutdown,
)
from launch.events import matches_action
import launch_ros.actions
import launch_ros.event_handlers
import launch_ros.events.lifecycle
from launch_ros.events.lifecycle import ChangeState
import lifecycle_msgs.msg
from lifecycle_msgs.msg import Transition


def generate_launch_description():
    server = launch_ros.actions.Node(
        package="demo_nodes_cpp", executable="add_two_ints_server"
    )
    camera = launch_ros.actions.LifecycleNode(
        package="lifecycle", executable="lifecycle_talker", name="camera", namespace=""
    )
    configure = EmitEvent(
        event=ChangeState(
            lifecycle_node_matcher=matches_action(camera),
            transition_id=Transition.TRANSITION_CONFIGURE,
        )
    )
    on_inactive = RegisterEventHandler(
        launch_ros.event_handlers.OnStateTransition(
            target_lifecycle_node=camera,
            start_state="configuring",
            goal_state="inactive",
            entities=[
                LogInfo(msg="camera configured"),
                EmitEvent(
                    event=launch_ros.events.lifecycle.ChangeState(
                        lifecycle_node_matcher=launch.events.matches_action(camera),
                        transition_id=lifecycle_msgs.msg.Transition.TRANSITION_ACTIVATE,
                    )
                ),
            ],
        )
    )
    return LaunchDescription(
        [
            server,
            camera,
            on_inactive,
            configure,
            RegisterEventHandler(
                OnProcessStart(
                    target_action=server, on_start=[LogInfo(msg="server up")]
                )
            ),
            RegisterEventHandler(
                OnProcessExit(target_action=server, on_exit=LogInfo(msg="server gone"))
            ),
            RegisterEventHandler(OnProcessIO(target_action=server)),
            RegisterEventHandler(OnShutdown(on_shutdown=[LogInfo(msg="bye")])),
            RegisterEventHandler(
                OnExecutionComplete(
                    target_action=LogInfo(msg="first"),
                    on_completion=[LogInfo(msg="second")],
                )
            ),
            RegisterEventHandler(
                OnProcessExit(
                    target_action=ExecuteProcess(cmd=["true"]),
                    on_exit=[
                        EmitEvent(event=launch.events.Shutdown(reason="true exited"))
                    ],
                )
            ),
            EmitEvent(
                event=ChangeState(
                    lifecycle_node_matcher=launch.events.process.matches_name("camera"),
                    transition_id=Transition.TRANSITION_CLEANUP,
                )
            )
            if False
            else LogInfo(msg="static ternary"),
        ]
    )
