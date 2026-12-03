// rclcpp twin of bench_pubsub.jai: one node with intra-process comms, unique_ptr publish, spin until the callback runs.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "geometry_msgs/msg/twist.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/image.hpp"
#include "std_msgs/msg/u_int8_multi_array.hpp"

using Clock = std::chrono::steady_clock;

static int64_t now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
}

template <typename T>
std::unique_ptr<T> make(size_t size);

template <>
std::unique_ptr<geometry_msgs::msg::Twist> make(size_t) {
  auto m = std::make_unique<geometry_msgs::msg::Twist>();
  m->linear.x = 1.0;
  return m;
}

template <>
std::unique_ptr<std_msgs::msg::UInt8MultiArray> make(size_t size) {
  auto m = std::make_unique<std_msgs::msg::UInt8MultiArray>();
  m->data.assign(size, 7);
  return m;
}

template <>
std::unique_ptr<sensor_msgs::msg::Image> make(size_t size) {
  auto m = std::make_unique<sensor_msgs::msg::Image>();
  m->height = 512;
  m->width = size / 2048;
  m->encoding = "rgba8";
  m->step = 2048;
  m->data.assign(size, 7);
  return m;
}

template <typename T>
void run(const char *label, size_t size, int n) {
  auto node = std::make_shared<rclcpp::Node>("bench_intra", rclcpp::NodeOptions().use_intra_process_comms(true));
  int64_t t0 = 0;
  int received = 0;
  std::vector<int64_t> lat;
  auto sub = node->create_subscription<T>("intra", 1000, [&](std::unique_ptr<T>) {
    lat.push_back(now_ns() - t0);
    received++;
  });
  auto pub = node->create_publisher<T>("intra", 1000);
  rclcpp::executors::SingleThreadedExecutor ex;
  ex.add_node(node);
  for (int i = 0; i < 50 + n; i++) {
    if (i == 50) lat.clear();
    int target = received + 1;
    auto msg = make<T>(size);
    t0 = now_ns();
    pub->publish(std::move(msg));
    while (received < target) ex.spin_once(std::chrono::seconds(1));
  }
  std::sort(lat.begin(), lat.end());
  auto pct = [&](double p) { return lat[std::min(lat.size() - 1, (size_t)(lat.size() * p))] / 1000.0; };
  int base = received;
  int64_t start = now_ns();
  for (int i = 0; i < n; i++) {
    int target = received + 1;
    auto msg = make<T>(size);
    pub->publish(std::move(msg));
    while (received < target) ex.spin_once(std::chrono::seconds(1));
  }
  double rate = (received - base) / ((now_ns() - start) / 1e9);
  std::printf("| rclcpp intra-process | %s | %.1f | %.1f | %.1f | %d |\n", label, pct(0.5), pct(0.99), pct(0.999), (int)rate);
}

int main(int argc, char **argv) {
  rclcpp::init(argc, argv);
  int scale = (argc > 1 && std::strcmp(argv[1], "--quick") == 0) ? 10 : 1;
  std::printf("| path | message | p50 us | p99 us | p99.9 us | msg/s |\n|---|---|---|---|---|---|\n");
  run<geometry_msgs::msg::Twist>("Twist 64 B", 48, 5000 / scale);
  run<std_msgs::msg::UInt8MultiArray>("bytes 1 KB", 1024, 5000 / scale);
  run<std_msgs::msg::UInt8MultiArray>("bytes 64 KB", 65536, 2000 / scale);
  run<std_msgs::msg::UInt8MultiArray>("bytes 1 MB", 1048576, 300 / scale);
  run<sensor_msgs::msg::Image>("Image 1 MB", 1048576, 300 / scale);
  rclcpp::shutdown();
  return 0;
}
