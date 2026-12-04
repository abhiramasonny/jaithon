// Deterministic oracle for robot_localization's ekf/ukf nodes: replays an MCAP bag through the
// upstream RosFilter with a fixed schedule and writes one binary record per periodic update.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <queue>
#include <sstream>
#include <string>
#include <vector>

#include "Eigen/Dense"
#include "diagnostic_updater/diagnostic_updater.hpp"
#include "diagnostic_updater/publisher.hpp"
#include "geometry_msgs/msg/pose_with_covariance_stamped.hpp"
#include "geometry_msgs/msg/twist.hpp"
#include "geometry_msgs/msg/twist_stamped.hpp"
#include "geometry_msgs/msg/twist_with_covariance_stamped.hpp"
#include "nav_msgs/msg/odometry.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rclcpp/serialization.hpp"
#include "rosbag2_cpp/reader.hpp"
#include "sensor_msgs/msg/imu.hpp"
#include "std_srvs/srv/empty.hpp"
#include "tf2/LinearMath/Quaternion.h"
#include "tf2_msgs/msg/tf_message.hpp"
#include "tf2_ros/buffer.h"
#include "tf2_ros/transform_broadcaster.h"
#include "tf2_ros/transform_listener.h"

#define private public
#define protected public
#include "robot_localization/ros_filter_types.hpp"
#undef private
#undef protected

using robot_localization::RosEkf;
using robot_localization::RosUkf;

static void put_i64(std::FILE * f, int64_t v) {std::fwrite(&v, 8, 1, f);}
static void put_f64(std::FILE * f, double v) {std::fwrite(&v, 8, 1, f);}

static std::FILE * g_trace = nullptr;

// Called from the trace build's patched FilterBase: 1 before a correction, 2 after it, 3 after a
// measurement's predict, 4 after integrateMeasurements' own predict. One record of int64 kind,
// int64 measurement time, the measurement, update vector and covariance, then state and covariance.
void rl_trace(int kind, const void * filter, const void * measurement)
{
  if (g_trace == nullptr) {return;}
  auto * f = static_cast<const robot_localization::FilterBase *>(filter);
  auto * m = static_cast<const robot_localization::Measurement *>(measurement);
  put_i64(g_trace, kind);
  put_i64(g_trace, m ? m->time_.nanoseconds() : -1);
  for (int i = 0; i < 15; ++i) {put_f64(g_trace, m ? m->measurement_(i) : 0.0);}
  for (int i = 0; i < 15; ++i) {put_f64(g_trace, m && m->update_vector_[i] ? 1.0 : 0.0);}
  for (int i = 0; i < 225; ++i) {put_f64(g_trace, m ? m->covariance_(i / 15, i % 15) : 0.0);}
  auto & ff = const_cast<robot_localization::FilterBase &>(*f);
  const Eigen::VectorXd & x = ff.getState();
  const Eigen::MatrixXd & p = ff.getEstimateErrorCovariance();
  for (int i = 0; i < 15; ++i) {put_f64(g_trace, x(i));}
  for (int i = 0; i < 225; ++i) {put_f64(g_trace, p(i / 15, i % 15));}
  for (int i = 0; i < 225; ++i) {put_f64(g_trace, ff.transfer_function_jacobian_(i / 15, i % 15));}
}

struct Event
{
  int64_t t;
  std::string kind;
  std::vector<std::string> words;
  std::vector<double> values;
};

static std::vector<Event> read_events(const std::string & path)
{
  std::vector<Event> events;
  if (path.empty()) {return events;}
  std::ifstream in(path);
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') {continue;}
    std::istringstream ss(line);
    Event e;
    ss >> e.t >> e.kind;
    std::string w;
    while (ss >> w) {
      char * end = nullptr;
      double v = std::strtod(w.c_str(), &end);
      if (end && *end == '\0') {
        e.values.push_back(v);
      } else {
        e.words.push_back(w);
      }
    }
    events.push_back(e);
  }
  return events;
}

template<typename F>
static int run(
  std::shared_ptr<F> filter, const std::string & bag, const std::string & out_path,
  const std::vector<Event> & events, int64_t start_offset)
{
  std::FILE * out = std::fopen(out_path.c_str(), "wb");
  rosbag2_cpp::Reader reader;
  reader.open(bag);
  std::vector<std::shared_ptr<rosbag2_storage::SerializedBagMessage>> msgs;
  while (reader.has_next()) {msgs.push_back(reader.read_next());}
  std::stable_sort(
    msgs.begin(), msgs.end(), [](auto & a, auto & b) {return a->recv_timestamp < b->recv_timestamp;});
  if (msgs.empty()) {return 1;}

  rcl_clock_t * clock = filter->get_clock()->get_clock_handle();
  rcl_enable_ros_time_override(clock);
  int64_t t0 = msgs.front()->recv_timestamp + start_offset;
  rcl_set_ros_time_override(clock, t0);
  filter->initialize();
  filter->tf_listener_.reset();

  const std::chrono::duration<double> timespan{1.0 / filter->frequency_};
  const int64_t period = std::chrono::duration_cast<std::chrono::nanoseconds>(timespan).count();

  std::map<std::string, rclcpp::SubscriptionBase::SharedPtr> subs;
  for (auto & s : filter->topic_subs_) {subs[s->get_topic_name()] = s;}
  if (filter->control_sub_) {subs[filter->control_sub_->get_topic_name()] = filter->control_sub_;}
  if (filter->stamped_control_sub_) {
    subs[filter->stamped_control_sub_->get_topic_name()] = filter->stamped_control_sub_;
  }

  rclcpp::Serialization<nav_msgs::msg::Odometry> s_odom;
  rclcpp::Serialization<sensor_msgs::msg::Imu> s_imu;
  rclcpp::Serialization<geometry_msgs::msg::PoseWithCovarianceStamped> s_pose;
  rclcpp::Serialization<geometry_msgs::msg::TwistWithCovarianceStamped> s_twist;
  rclcpp::Serialization<geometry_msgs::msg::Twist> s_cmd;
  rclcpp::Serialization<geometry_msgs::msg::TwistStamped> s_cmd_stamped;
  rclcpp::Serialization<tf2_msgs::msg::TFMessage> s_tf;

  auto deliver = [&](const rosbag2_storage::SerializedBagMessage & m) {
      rclcpp::SerializedMessage sm(*m.serialized_data);
      const std::string & topic = m.topic_name;
      if (topic == "/tf" || topic == "/tf_static") {
        tf2_msgs::msg::TFMessage tf;
        s_tf.deserialize_message(&sm, &tf);
        for (auto & t : tf.transforms) {
          filter->tf_buffer_->setTransform(t, "bag", topic == "/tf_static");
        }
        return;
      }
      auto it = subs.find(topic);
      if (it == subs.end()) {return;}
      auto & sub = it->second;
      std::shared_ptr<void> msg;
      rclcpp::MessageInfo info;
      if (dynamic_cast<rclcpp::Subscription<nav_msgs::msg::Odometry> *>(sub.get())) {
        auto p = std::make_shared<nav_msgs::msg::Odometry>();
        s_odom.deserialize_message(&sm, p.get()); msg = p;
      } else if (dynamic_cast<rclcpp::Subscription<sensor_msgs::msg::Imu> *>(sub.get())) {
        auto p = std::make_shared<sensor_msgs::msg::Imu>();
        s_imu.deserialize_message(&sm, p.get()); msg = p;
      } else if (dynamic_cast<rclcpp::Subscription<geometry_msgs::msg::PoseWithCovarianceStamped> *>(sub.get())) {
        auto p = std::make_shared<geometry_msgs::msg::PoseWithCovarianceStamped>();
        s_pose.deserialize_message(&sm, p.get()); msg = p;
      } else if (dynamic_cast<rclcpp::Subscription<geometry_msgs::msg::TwistWithCovarianceStamped> *>(sub.get())) {
        auto p = std::make_shared<geometry_msgs::msg::TwistWithCovarianceStamped>();
        s_twist.deserialize_message(&sm, p.get()); msg = p;
      } else if (dynamic_cast<rclcpp::Subscription<geometry_msgs::msg::Twist> *>(sub.get())) {
        auto p = std::make_shared<geometry_msgs::msg::Twist>();
        s_cmd.deserialize_message(&sm, p.get()); msg = p;
      } else if (dynamic_cast<rclcpp::Subscription<geometry_msgs::msg::TwistStamped> *>(sub.get())) {
        auto p = std::make_shared<geometry_msgs::msg::TwistStamped>();
        s_cmd_stamped.deserialize_message(&sm, p.get()); msg = p;
      } else {
        return;
      }
      sub->handle_message(msg, info);
    };

  auto fire = [&](const Event & e) {
      auto req = std::make_shared<std_srvs::srv::Empty::Request>();
      auto res = std::make_shared<std_srvs::srv::Empty::Response>();
      if (e.kind == "static") {
        geometry_msgs::msg::TransformStamped ts;
        ts.header.frame_id = e.words[0];
        ts.child_frame_id = e.words[1];
        ts.transform.translation.x = e.values[0];
        ts.transform.translation.y = e.values[1];
        ts.transform.translation.z = e.values[2];
        tf2::Quaternion q;
        q.setRPY(e.values[3], e.values[4], e.values[5]);
        ts.transform.rotation.x = q.x();
        ts.transform.rotation.y = q.y();
        ts.transform.rotation.z = q.z();
        ts.transform.rotation.w = q.w();
        filter->tf_buffer_->setTransform(ts, "harness", true);
      } else if (e.kind == "set_pose") {
        auto p = std::make_shared<geometry_msgs::msg::PoseWithCovarianceStamped>();
        int64_t stamp = static_cast<int64_t>(e.values[0]);
        p->header.stamp.sec = static_cast<int32_t>(stamp / 1000000000LL);
        p->header.stamp.nanosec = static_cast<uint32_t>(stamp % 1000000000LL);
        p->header.frame_id = filter->world_frame_id_;
        p->pose.pose.position.x = e.values[1];
        p->pose.pose.position.y = e.values[2];
        p->pose.pose.position.z = e.values[3];
        tf2::Quaternion q;
        q.setRPY(e.values[4], e.values[5], e.values[6]);
        p->pose.pose.orientation.x = q.x();
        p->pose.pose.orientation.y = q.y();
        p->pose.pose.orientation.z = q.z();
        p->pose.pose.orientation.w = q.w();
        for (size_t i = 0; i < 36; ++i) {p->pose.covariance[i] = (i % 7 == 0) ? e.values[7] : 0.0;}
        filter->setPoseCallback(p);
      } else if (e.kind == "toggle") {
        auto treq = std::make_shared<robot_localization::srv::ToggleFilterProcessing::Request>();
        auto tres = std::make_shared<robot_localization::srv::ToggleFilterProcessing::Response>();
        treq->on = e.values[0] != 0.0;
        filter->toggleFilterProcessingCallback(nullptr, treq, tres);
      } else if (e.kind == "enable") {
        filter->enableFilterSrvCallback(nullptr, req, res);
      } else if (e.kind == "reset") {
        filter->resetSrvCallback(nullptr, req, res);
      }
    };

  size_t mi = 0;
  size_t ei = 0;
  int64_t tick = t0 + period;
  const int64_t end = msgs.back()->recv_timestamp + period;
  while (tick <= end) {
    while (true) {
      bool has_m = mi < msgs.size() && msgs[mi]->recv_timestamp <= tick;
      bool has_e = ei < events.size() && events[ei].t <= tick;
      if (!has_m && !has_e) {break;}
      if (has_e && (!has_m || events[ei].t <= msgs[mi]->recv_timestamp)) {
        rcl_set_ros_time_override(clock, std::max(events[ei].t, t0));
        fire(events[ei++]);
      } else {
        rcl_set_ros_time_override(clock, msgs[mi]->recv_timestamp);
        deliver(*msgs[mi++]);
      }
    }
    rcl_set_ros_time_override(clock, tick);
    rclcpp::Time prev_published = filter->last_published_stamp_;
    filter->periodicUpdate();
    nav_msgs::msg::Odometry odom;
    geometry_msgs::msg::AccelWithCovarianceStamped accel;
    bool init = filter->getFilteredOdometryMessage(&odom);
    filter->getFilteredAccelMessage(&accel);
    int64_t stamp = rclcpp::Time(odom.header.stamp).nanoseconds();
    bool corrected = !filter->permit_corrected_publication_ &&
      prev_published.nanoseconds() >= stamp;
    int64_t flags = (init ? 2 : 0) | ((init && !corrected && filter->enabled_) ? 1 : 0);
    put_i64(out, tick);
    put_i64(out, flags);
    put_i64(out, stamp);
    const Eigen::VectorXd & x = filter->getFilter().getState();
    const Eigen::MatrixXd & p = filter->getFilter().getEstimateErrorCovariance();
    for (int i = 0; i < 15; ++i) {put_f64(out, x(i));}
    for (int i = 0; i < 15; ++i) {
      for (int j = 0; j < 15; ++j) {put_f64(out, p(i, j));}
    }
    put_f64(out, odom.pose.pose.orientation.x);
    put_f64(out, odom.pose.pose.orientation.y);
    put_f64(out, odom.pose.pose.orientation.z);
    put_f64(out, odom.pose.pose.orientation.w);
    put_f64(out, filter->angular_acceleration_.x());
    put_f64(out, filter->angular_acceleration_.y());
    put_f64(out, filter->angular_acceleration_.z());
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {put_f64(out, filter->angular_acceleration_cov_(i, j));}
    }
    tick += period;
  }
  std::fclose(out);
  std::printf("%zu messages, %lld ticks\n", msgs.size(), static_cast<long long>((end - t0) / period));
  return 0;
}

int main(int argc, char ** argv)
{
  if (argc < 5) {
    std::fprintf(stderr, "usage: rl_oracle ekf|ukf params.yaml bag out.bin [events.txt]\n");
    return 2;
  }
  std::string kind = argv[1];
  std::string params = argv[2];
  std::string bag = argv[3];
  std::string out = argv[4];
  std::string events_path = argc > 5 ? argv[5] : "";
  if (const char * trace = std::getenv("RL_TRACE")) {g_trace = std::fopen(trace, "wb");}
  std::vector<const char *> args = {"rl_oracle"};
  rclcpp::init(static_cast<int>(args.size()), args.data());
  rclcpp::NodeOptions options;
  std::string node_name = kind == "ukf" ? "ukf_filter_node" : "ekf_filter_node";
  options.arguments({node_name, "--ros-args", "--params-file", params});
  options.clock_type(RCL_ROS_TIME);
  auto events = read_events(events_path);
  int rc;
  if (kind == "ukf") {
    auto filter = std::make_shared<RosUkf>(options);
    double alpha = filter->declare_parameter("alpha", 0.001);
    double kappa = filter->declare_parameter("kappa", 0.0);
    double beta = filter->declare_parameter("beta", 2.0);
    filter->getFilter().setConstants(alpha, kappa, beta);
    rc = run(filter, bag, out, events, 0);
  } else {
    auto filter = std::make_shared<RosEkf>(options);
    rc = run(filter, bag, out, events, 0);
  }
  rclcpp::shutdown();
  if (g_trace) {std::fclose(g_trace);}
  return rc;
}
