// rclcpp twin of bench_services.jai: AddTwoInts round trips with one call in flight, one executor, server thread and server process.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include "example_interfaces/srv/add_two_ints.hpp"
#include "rclcpp/rclcpp.hpp"

using AddTwoInts = example_interfaces::srv::AddTwoInts;
using Clock = std::chrono::steady_clock;

static int64_t now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
}

static double pct(const std::vector<int64_t> &s, double p) {
  size_t i = std::min(s.size() - 1, static_cast<size_t>(s.size() * p));
  return s[i] / 1000.0;
}

static void add(const std::shared_ptr<AddTwoInts::Request> req, std::shared_ptr<AddTwoInts::Response> resp) {
  resp->sum = req->a + req->b;
}

struct Result {
  double p50, p99, p999, rate;
};

static Result measure(rclcpp::Executor &ex, rclcpp::Client<AddTwoInts>::SharedPtr cli, int n) {
  auto req = std::make_shared<AddTwoInts::Request>();
  req->a = 1;
  req->b = 2;
  auto once = [&]() {
    auto f = cli->async_send_request(req);
    while (f.future.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
      ex.spin_once(std::chrono::seconds(1));
    }
    f.get();
  };
  int warm = 0;
  while (warm < 200) {
    auto f = cli->async_send_request(req);
    if (ex.spin_until_future_complete(f.future, std::chrono::milliseconds(500)) == rclcpp::FutureReturnCode::SUCCESS) {
      warm++;
    } else {
      cli->remove_pending_request(f.request_id);
    }
  }
  std::vector<int64_t> lat;
  lat.reserve(n);
  for (int i = 0; i < n; i++) {
    int64_t t0 = now_ns();
    once();
    lat.push_back(now_ns() - t0);
  }
  int64_t start = now_ns();
  for (int i = 0; i < n; i++) once();
  double rate = n / ((now_ns() - start) / 1e9);
  std::sort(lat.begin(), lat.end());
  return {pct(lat, 0.5), pct(lat, 0.99), pct(lat, 0.999), rate};
}

static int serve() {
  auto server = std::make_shared<rclcpp::Node>("bench_server_process");
  auto srv = server->create_service<AddTwoInts>("bench_add_process", &add);
  rclcpp::spin(server);
  rclcpp::shutdown();
  return 0;
}

int main(int argc, char **argv) {
  rclcpp::init(argc, argv);
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  int n = 5000;
  for (int i = 1; i < argc; i++) {
    if (std::strcmp(argv[i], "--quick") == 0) n = 500;
    if (std::strcmp(argv[i], "--server") == 0) return serve();
  }
  std::printf("| path | p50 us | p99 us | p99.9 us | calls/s |\n|---|---|---|---|---|\n");
  {
    auto server = std::make_shared<rclcpp::Node>("bench_server");
    auto srv = server->create_service<AddTwoInts>("bench_add", &add);
    auto client_node = std::make_shared<rclcpp::Node>("bench_client");
    auto cli = client_node->create_client<AddTwoInts>("bench_add");
    rclcpp::executors::SingleThreadedExecutor ex;
    ex.add_node(server);
    ex.add_node(client_node);
    cli->wait_for_service(std::chrono::seconds(10));
    Result r = measure(ex, cli, n);
    std::printf("| rclcpp one executor | %.1f | %.1f | %.1f | %d |\n", r.p50, r.p99, r.p999, static_cast<int>(r.rate));
  }
  {
    auto server = std::make_shared<rclcpp::Node>("bench_server_remote");
    auto srv = server->create_service<AddTwoInts>("bench_add_remote", &add);
    rclcpp::executors::SingleThreadedExecutor server_ex;
    server_ex.add_node(server);
    std::thread spinner([&]() { server_ex.spin(); });
    auto client_node = std::make_shared<rclcpp::Node>("bench_client_remote");
    auto cli = client_node->create_client<AddTwoInts>("bench_add_remote");
    rclcpp::executors::SingleThreadedExecutor ex;
    ex.add_node(client_node);
    cli->wait_for_service(std::chrono::seconds(10));
    Result r = measure(ex, cli, n);
    std::printf("| rclcpp server thread | %.1f | %.1f | %.1f | %d |\n", r.p50, r.p99, r.p999, static_cast<int>(r.rate));
    server_ex.cancel();
    spinner.join();
  }
  {
    pid_t child = fork();
    if (child == 0) {
      execl(argv[0], argv[0], "--server", static_cast<char *>(nullptr));
      _exit(127);
    }
    auto client_node = std::make_shared<rclcpp::Node>("bench_client_process");
    auto cli = client_node->create_client<AddTwoInts>("bench_add_process");
    rclcpp::executors::SingleThreadedExecutor ex;
    ex.add_node(client_node);
    cli->wait_for_service(std::chrono::seconds(30));
    Result r = measure(ex, cli, n);
    std::printf("| rclcpp server process | %.1f | %.1f | %.1f | %d |\n", r.p50, r.p99, r.p999, static_cast<int>(r.rate));
    kill(child, SIGINT);
    waitpid(child, nullptr, 0);
  }
  rclcpp::shutdown();
  return 0;
}
