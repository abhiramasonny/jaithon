#!/bin/sh
# Capture `ros2 launch -s` output for the launch fixtures from the ROS 2 Jazzy pixi env (run once by hand; the env is read only).
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
fixtures="$here/../../fixtures/launch"
cd "$HOME/Developer/envs/ros2"
export ROS_LOCALHOST_ONLY=1 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
pixi run ros2 launch "$fixtures/all_tags.launch.xml" -s > "$here/all_tags.show_args.txt"
pixi run ros2 launch "$fixtures/required_arg.launch.yaml" -s > "$here/required_arg.show_args.txt"
pixi run ros2 launch demo_nodes_cpp talker_listener_launch.xml -s > "$here/talker_listener.show_args.txt"
