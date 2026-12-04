FROM ros:jazzy-ros-base
RUN apt-get update && apt-get install -y --no-install-recommends \
    ros-jazzy-robot-localization ros-jazzy-rosbag2-storage-mcap python3-numpy git \
    && rm -rf /var/lib/apt/lists/*
RUN git clone --depth 1 --branch 3.8.4 https://github.com/cra-ros-pkg/robot_localization.git /opt/rl_src
ENV RL_SRC=/opt/rl_src
RUN cp -r /opt/rl_src /opt/rl_trace_src && cd /opt/rl_trace_src/src \
    && sed -i '1i extern void rl_trace(int, const void *, const void *);' filter_base.cpp ros_filter.cpp \
    && sed -i 's|^    correct(measurement);|    rl_trace(1, this, \&measurement); correct(measurement); rl_trace(2, this, \&measurement);|' filter_base.cpp \
    && sed -i 's|^      predict(measurement.time_, delta);|      predict(measurement.time_, delta); rl_trace(3, this, \&measurement);|' filter_base.cpp \
    && sed -i 's|^    filter_.predict(current_time, last_update_delta);|    filter_.predict(current_time, last_update_delta); rl_trace(4, \&filter_, nullptr);|' ros_filter.cpp \
    && grep -c rl_trace filter_base.cpp ros_filter.cpp
ENV RL_TRACE_SRC=/opt/rl_trace_src
RUN git clone --depth 1 --branch 0.36.23 https://github.com/ros2/geometry2.git /opt/geometry2 \
    && mkdir -p /opt/tf2_exact && cd /opt/geometry2/tf2 \
    && inc=""; for d in /opt/ros/jazzy/include/*/; do inc="$inc -I$d"; done \
    && g++ -std=c++17 -O2 -fPIC -shared -ffp-contract=off -fno-builtin -Iinclude $inc \
       src/buffer_core.cpp src/cache.cpp src/static_cache.cpp src/time.cpp \
       -L/opt/ros/jazzy/lib -lrcutils -Wl,-soname,libtf2.so -o /opt/tf2_exact/libtf2.so
COPY . /opt/rl_oracle/
RUN . /opt/ros/jazzy/setup.sh && cmake -S /opt/rl_oracle -B /opt/rl_oracle/build \
    && cmake --build /opt/rl_oracle/build -j8
