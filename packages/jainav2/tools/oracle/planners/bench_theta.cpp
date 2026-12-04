// Theta* search time in Nav2 for the query bench/bench_theta.jai runs. Built against the jazzy sources of
// nav2_theta_star_planner (mounted at /nav2src), see run_bench.sh.
#include <chrono>
#include <cstdio>
#include "nav2_costmap_2d/costmap_2d.hpp"
#include "nav2_map_server/map_io.hpp"
#include "nav2_theta_star_planner/theta_star.hpp"
#include "rclcpp/rclcpp.hpp"

static double ms(std::chrono::steady_clock::time_point t)
{
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

int main(int argc, char ** argv)
{
  rclcpp::init(1, argv);
  nav_msgs::msg::OccupancyGrid map;
  nav2_map_server::loadMapFromYaml(argv[1], map);
  nav2_costmap_2d::Costmap2D c(map);
  theta_star::ThetaStar ts;
  ts.costmap_ = &c;
  ts.w_euc_cost_ = 1.0;
  ts.w_traversal_cost_ = 2.0;
  for (int r = 0; r < 12; r++) {
    ts.src_ = {280, 160};
    ts.dst_ = {80, 40};
    std::vector<coordsW> path;
    auto t = std::chrono::steady_clock::now();
    ts.generatePath(path, []() {return false;});
    printf("search %.3f ms, nodes %d, cells %zu\n", ms(t), ts.nodes_opened, path.size());
  }
  rclcpp::shutdown();
}
