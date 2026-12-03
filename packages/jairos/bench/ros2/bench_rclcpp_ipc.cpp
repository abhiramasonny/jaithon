// rclcpp inter-process twin: ping publishes a stamped message on bench_ping, pong records one-way latency and acks on bench_pong.
// Usage: bench_rclcpp_ipc ping|pong twist|bytes|image <size> [samples] [warmup]
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "geometry_msgs/msg/twist.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rmw/rmw.h"
#include "sensor_msgs/msg/image.hpp"
#include "std_msgs/msg/u_int64.hpp"
#include "std_msgs/msg/u_int8_multi_array.hpp"

using Clock = std::chrono::steady_clock;
using Twist = geometry_msgs::msg::Twist;
using Bytes = std_msgs::msg::UInt8MultiArray;
using Image = sensor_msgs::msg::Image;
using Ack = std_msgs::msg::UInt64;

static int64_t now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
}

static rclcpp::QoS bench_qos() { return rclcpp::QoS(rclcpp::KeepLast(10)).reliable().durability_volatile(); }

static void make(Twist &, size_t) {}
static void make(Bytes &m, size_t size) { m.data.assign(size, 7); }
static void make(Image &m, size_t size) {
  m.height = 512;
  m.width = size / 2048;
  m.encoding = "rgba8";
  m.step = 2048;
  m.data.assign(size, 7);
}

static void stamp(Twist &m, int64_t t) { m.linear.x = (double)t; }
static void stamp(Bytes &m, int64_t t) { std::memcpy(m.data.data(), &t, 8); }
static void stamp(Image &m, int64_t t) {
  m.header.stamp.sec = (int32_t)(t / 1000000000);
  m.header.stamp.nanosec = (uint32_t)(t % 1000000000);
}

static int64_t read_stamp(const Twist &m) { return (int64_t)m.linear.x; }
static int64_t read_stamp(const Bytes &m) {
  int64_t t;
  std::memcpy(&t, m.data.data(), 8);
  return t;
}
static int64_t read_stamp(const Image &m) { return (int64_t)m.header.stamp.sec * 1000000000 + m.header.stamp.nanosec; }

template <typename T>
static int pong(const std::string &prefix, int n, int warmup) {
  auto node = std::make_shared<rclcpp::Node>("bench_pong");
  auto ack_pub = node->create_publisher<Ack>("bench_pong", bench_qos());
  std::vector<int64_t> lat;
  lat.reserve(n);
  int received = 0;
  Ack ack;
  auto sub = node->create_subscription<T>("bench_ping", bench_qos(), [&](const T &m) {
    int64_t dt = now_ns() - read_stamp(m);
    if (received >= warmup) lat.push_back(dt);
    received++;
    ack.data = received;
    ack_pub->publish(ack);
  });
  rclcpp::executors::SingleThreadedExecutor ex;
  ex.add_node(node);
  while (rclcpp::ok() && received < warmup + n) ex.spin_once(std::chrono::milliseconds(100));
  auto drain = Clock::now() + std::chrono::milliseconds(500);
  while (rclcpp::ok() && Clock::now() < drain) ex.spin_once(std::chrono::milliseconds(50));
  if (lat.empty()) return 1;
  std::sort(lat.begin(), lat.end());
  auto pct = [&](double p) { return lat[std::min(lat.size() - 1, (size_t)(lat.size() * p))] / 1000.0; };
  std::printf("%s p50=%.1f p99=%.1f p999=%.1f\n", prefix.c_str(), pct(0.5), pct(0.99), pct(0.999));
  std::fflush(stdout);
  return 0;
}

template <typename T>
static int ping(const std::string &prefix, size_t size, int n, int warmup) {
  auto node = std::make_shared<rclcpp::Node>("bench_ping");
  auto pub = node->create_publisher<T>("bench_ping", bench_qos());
  uint64_t acked = 0;
  auto sub = node->create_subscription<Ack>("bench_pong", bench_qos(), [&](const Ack &a) { acked = a.data; });
  rclcpp::executors::SingleThreadedExecutor ex;
  ex.add_node(node);
  auto deadline = Clock::now() + std::chrono::seconds(30);
  while (rclcpp::ok() && (pub->get_subscription_count() < 1 || sub->get_publisher_count() < 1)) {
    if (Clock::now() > deadline) {
      std::fprintf(stderr, "%s error=no_match\n", prefix.c_str());
      return 1;
    }
    ex.spin_once(std::chrono::milliseconds(50));
  }
  std::this_thread::sleep_for(std::chrono::seconds(1));
  T msg;
  make(msg, size);
  auto send_one = [&](uint64_t target) {
    stamp(msg, now_ns());
    pub->publish(msg);
    auto limit = Clock::now() + std::chrono::seconds(10);
    while (acked < target) {
      if (!rclcpp::ok() || Clock::now() > limit) return false;
      ex.spin_once(std::chrono::milliseconds(100));
    }
    return true;
  };
  uint64_t seq = 0;
  for (int i = 0; i < warmup; i++) {
    if (!send_one(++seq)) {
      std::fprintf(stderr, "%s error=ack_timeout_warmup seq=%llu\n", prefix.c_str(), (unsigned long long)seq);
      return 1;
    }
  }
  int64_t start = now_ns();
  for (int i = 0; i < n; i++) {
    if (!send_one(++seq)) {
      std::fprintf(stderr, "%s error=ack_timeout seq=%llu\n", prefix.c_str(), (unsigned long long)seq);
      return 1;
    }
  }
  double rate = n / ((now_ns() - start) / 1e9);
  std::printf("%s msgs_per_s=%.0f\n", prefix.c_str(), rate);
  std::fflush(stdout);
  return 0;
}

static int default_samples(size_t size) {
  if (size <= 1024) return 5000;
  if (size <= 65536) return 3000;
  if (size <= 1048576) return 1000;
  return 500;
}

int main(int argc, char **argv) {
  auto args = rclcpp::init_and_remove_ros_arguments(argc, argv);
  if (args.size() < 4) {
    std::fprintf(stderr, "usage: %s ping|pong twist|bytes|image <size> [samples] [warmup]\n", args[0].c_str());
    return 2;
  }
  std::string role = args[1], kind = args[2];
  size_t size = std::stoul(args[3]);
  int n = args.size() > 4 ? std::stoi(args[4]) : default_samples(size);
  int warmup = args.size() > 5 ? std::stoi(args[5]) : 200;
  std::string prefix = std::string("rmw=") + rmw_get_implementation_identifier() + " kind=" + kind + " size=" + std::to_string(size);
  int rc = 2;
  bool is_ping = role == "ping";
  if (kind == "twist") rc = is_ping ? ping<Twist>(prefix, size, n, warmup) : pong<Twist>(prefix, n, warmup);
  else if (kind == "bytes") rc = is_ping ? ping<Bytes>(prefix, size, n, warmup) : pong<Bytes>(prefix, n, warmup);
  else if (kind == "image") rc = is_ping ? ping<Image>(prefix, size, n, warmup) : pong<Image>(prefix, n, warmup);
  rclcpp::shutdown();
  return rc;
}
