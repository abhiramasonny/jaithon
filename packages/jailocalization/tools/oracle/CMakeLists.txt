cmake_minimum_required(VERSION 3.16)
project(rl_oracle C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_BUILD_TYPE RelWithDebInfo)

find_package(rclcpp REQUIRED)
find_package(rosbag2_cpp REQUIRED)
find_package(robot_localization REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(tf2_geometry_msgs REQUIRED)
find_package(diagnostic_updater REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(tf2_msgs REQUIRED)
find_package(angles REQUIRED)
find_package(Eigen3 REQUIRED)

set(DEPS rclcpp::rclcpp rosbag2_cpp::rosbag2_cpp tf2_ros::tf2_ros
  tf2_geometry_msgs::tf2_geometry_msgs diagnostic_updater::diagnostic_updater
  ${nav_msgs_TARGETS} ${sensor_msgs_TARGETS} ${geometry_msgs_TARGETS} ${std_srvs_TARGETS}
  ${tf2_msgs_TARGETS} ${robot_localization_TARGETS} angles::angles Eigen3::Eigen)

add_executable(rl_oracle rl_oracle.cpp)
target_link_libraries(rl_oracle ${DEPS} /opt/ros/jazzy/lib/librl_lib.so)

set(RL_SRC $ENV{RL_SRC})
add_executable(rl_oracle_exact rl_oracle.cpp
  ${RL_SRC}/src/filter_base.cpp ${RL_SRC}/src/filter_utilities.cpp ${RL_SRC}/src/ekf.cpp
  ${RL_SRC}/src/ukf.cpp ${RL_SRC}/src/ros_filter.cpp ${RL_SRC}/src/ros_filter_utilities.cpp)
target_include_directories(rl_oracle_exact BEFORE PRIVATE ${RL_SRC}/include)
file(GLOB MUSL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/musl/*.c)
add_library(musl_trig STATIC ${MUSL_SRC})
target_include_directories(musl_trig BEFORE PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/musl)
target_compile_options(musl_trig PRIVATE -O2 -ffp-contract=off -fno-builtin -fno-strict-aliasing)
target_compile_options(rl_oracle_exact PRIVATE -ffp-contract=off -fno-builtin -DEIGEN_DONT_VECTORIZE)
target_link_libraries(rl_oracle_exact -Wl,--whole-archive musl_trig -Wl,--no-whole-archive ${DEPS})

set(RL_TRACE_SRC $ENV{RL_TRACE_SRC})
add_executable(rl_oracle_trace rl_oracle.cpp
  ${RL_TRACE_SRC}/src/filter_base.cpp ${RL_TRACE_SRC}/src/filter_utilities.cpp ${RL_TRACE_SRC}/src/ekf.cpp
  ${RL_TRACE_SRC}/src/ukf.cpp ${RL_TRACE_SRC}/src/ros_filter.cpp ${RL_TRACE_SRC}/src/ros_filter_utilities.cpp)
target_include_directories(rl_oracle_trace BEFORE PRIVATE ${RL_TRACE_SRC}/include)
target_compile_options(rl_oracle_trace PRIVATE -ffp-contract=off -fno-builtin -DEIGEN_DONT_VECTORIZE -DRL_TRACE_ON)
target_link_libraries(rl_oracle_trace -Wl,--whole-archive musl_trig -Wl,--no-whole-archive ${DEPS})

add_executable(eigen_ref eigen_ref.cpp)
target_compile_options(eigen_ref PRIVATE -ffp-contract=off -fno-builtin -DEIGEN_DONT_VECTORIZE)
target_link_libraries(eigen_ref Eigen3::Eigen)

add_executable(musl_ref musl_ref.c)
target_link_libraries(musl_ref -Wl,--whole-archive musl_trig -Wl,--no-whole-archive m)
