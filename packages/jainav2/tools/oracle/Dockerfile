FROM --platform=linux/arm64 ros:jazzy-ros-base
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    ros-jazzy-navigation2 ros-jazzy-nav2-bringup ros-jazzy-nav2-minimal-tb3-sim ros-jazzy-nav2-minimal-tb4-sim \
    'ros-jazzy-turtlebot3*' ros-jazzy-rosbag2-storage-mcap python3-numpy python3-yaml \
    && rm -rf /var/lib/apt/lists/*
ENV ROS_LOCALHOST_ONLY=1 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST TURTLEBOT3_MODEL=waffle
