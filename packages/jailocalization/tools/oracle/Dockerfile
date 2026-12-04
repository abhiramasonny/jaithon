FROM ros:jazzy-ros-base
RUN apt-get update && apt-get install -y --no-install-recommends \
    ros-jazzy-robot-localization ros-jazzy-rosbag2-storage-mcap python3-numpy git \
    && rm -rf /var/lib/apt/lists/*
RUN git clone --depth 1 --branch 3.8.4 https://github.com/cra-ros-pkg/robot_localization.git /opt/rl_src
ENV RL_SRC=/opt/rl_src
COPY . /opt/rl_oracle/
RUN . /opt/ros/jazzy/setup.sh && cmake -S /opt/rl_oracle -B /opt/rl_oracle/build \
    && cmake --build /opt/rl_oracle/build -j8
