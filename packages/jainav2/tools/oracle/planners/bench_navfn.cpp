// NavFn phase timings in Nav2 for the query bench/bench_navfn.jai runs (TB3 sandbox map as a raw Costmap2D).
#include <chrono>
#include <cstdio>
#include "nav2_costmap_2d/costmap_2d.hpp"
#include "nav2_map_server/map_io.hpp"
#include "nav2_navfn_planner/navfn.hpp"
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
  nav2_navfn_planner::NavFn nf(c.getSizeInCellsX(), c.getSizeInCellsY());
  for (int r = 0; r < 12; r++) {
    auto t = std::chrono::steady_clock::now();
    nf.setNavArr(c.getSizeInCellsX(), c.getSizeInCellsY());
    double a = ms(t);
    t = std::chrono::steady_clock::now();
    nf.setCostmap(c.getCharMap(), true, true);
    double b = ms(t);
    int s[2] = {120, 130}, g[2] = {250, 260};
    nf.setStart(s);
    nf.setGoal(g);
    t = std::chrono::steady_clock::now();
    nf.calcNavFnDijkstra([]() {return false;}, true);
    double d = ms(t);
    t = std::chrono::steady_clock::now();
    int n = nf.calcPath(c.getSizeInCellsX() * 4);
    double e = ms(t);
    printf("alloc %.3f ms, costmap %.3f ms, propagate %.3f ms, path %.3f ms (%d pts)\n", a, b, d, e, n);
  }
  rclcpp::shutdown();
}
