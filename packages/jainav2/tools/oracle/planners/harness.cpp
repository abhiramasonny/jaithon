// Planner oracle: a Costmap2DROS built from a scenario (map + update), then a nav2_core::GlobalPlanner plugin
// loaded through pluginlib on a separate "planner_server" node, planning every start/goal pair in order.
// Prints one JSON line per plan: status and every pose (x, y, qz, qw) at full precision, plus the time taken.
#include <chrono>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>
#include "rclcpp/rclcpp.hpp"
#include "nav2_util/lifecycle_node.hpp"
#include "rclcpp_lifecycle/lifecycle_node.hpp"
#include "tf2_ros/buffer.h"
#include "message_filters/subscriber.h"
#include "tf2_ros/message_filter.h"
#define protected public
#include "nav2_costmap_2d/costmap_2d_ros.hpp"
#include "nav2_costmap_2d/static_layer.hpp"
#undef protected
#include "nav2_core/global_planner.hpp"
#include "nav2_core/planner_exceptions.hpp"
#include "nav2_map_server/map_io.hpp"
#include "pluginlib/class_loader.hpp"
#include "tf2/LinearMath/Quaternion.h"
#include "yaml-cpp/yaml.h"

static rclcpp::Parameter to_param(const std::string & name, const YAML::Node & v)
{
  if (v.IsSequence()) {
    if (v.size() > 0 && (v[0].Tag() == "!" || isalpha(v[0].as<std::string>()[0]))) {
      return rclcpp::Parameter(name, v.as<std::vector<std::string>>());
    }
    return rclcpp::Parameter(name, v.as<std::vector<double>>());
  }
  std::string s = v.as<std::string>();
  if (v.Tag() == "!") {return rclcpp::Parameter(name, s);}
  if (s == "true" || s == "false") {return rclcpp::Parameter(name, s == "true");}
  char * end = nullptr;
  long iv = strtol(s.c_str(), &end, 10);
  if (end && *end == '\0' && !s.empty()) {return rclcpp::Parameter(name, static_cast<int64_t>(iv));}
  double dv = strtod(s.c_str(), &end);
  if (end && *end == '\0' && !s.empty()) {return rclcpp::Parameter(name, dv);}
  return rclcpp::Parameter(name, s);
}

static geometry_msgs::msg::PoseStamped pose(const YAML::Node & p, const std::string & frame)
{
  geometry_msgs::msg::PoseStamped ps;
  ps.header.frame_id = frame;
  ps.pose.position.x = p[0].as<double>();
  ps.pose.position.y = p[1].as<double>();
  tf2::Quaternion q;
  q.setRPY(0, 0, p[2].as<double>());
  ps.pose.orientation.z = q.z();
  ps.pose.orientation.w = q.w();
  return ps;
}

class Base : public nav2_util::LifecycleNode
{
public:
  explicit Base(const rclcpp::NodeOptions & o)
  : nav2_util::LifecycleNode("planner_server", "", o) {}
};

int main(int argc, char ** argv)
{
  rclcpp::init(1, argv);
  YAML::Node sc = YAML::LoadFile(argv[1]);
  std::vector<rclcpp::Parameter> cparams, pparams;
  for (auto kv : sc["costmap"]) {cparams.push_back(to_param(kv.first.as<std::string>(), kv.second));}
  for (auto kv : sc["planner"]) {pparams.push_back(to_param(kv.first.as<std::string>(), kv.second));}
  auto cm = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
    rclcpp::NodeOptions().parameter_overrides(cparams));
  cm->configure();
  auto lc = cm->getLayeredCostmap();
  nav_msgs::msg::OccupancyGrid map;
  nav2_map_server::loadMapFromYaml(sc["map"].as<std::string>(), map);
  map.header.frame_id = "map";
  auto ptr = std::make_shared<nav_msgs::msg::OccupancyGrid>(map);
  for (auto & layer : *lc->getPlugins()) {
    auto st = std::dynamic_pointer_cast<nav2_costmap_2d::StaticLayer>(layer);
    if (st) {
      geometry_msgs::msg::TransformStamped t;
      t.header.frame_id = "map";
      t.child_frame_id = "base_link";
      t.transform.rotation.w = 1.0;
      cm->getTfBuffer()->setTransform(t, "harness", true);
      st->incomingMap(ptr);
    }
  }
  auto r = sc["robot"];
  lc->updateMap(r[0].as<double>(), r[1].as<double>(), r[2].as<double>());
  auto node = std::make_shared<Base>(rclcpp::NodeOptions().parameter_overrides(pparams));
  pluginlib::ClassLoader<nav2_core::GlobalPlanner> loader("nav2_core", "nav2_core::GlobalPlanner");
  std::string name = sc["name"].as<std::string>();
  auto planner = loader.createSharedInstance(sc["type"].as<std::string>());
  planner->configure(node, name, cm->getTfBuffer(), cm);
  planner->activate();
  int k = 0;
  for (auto q : sc["queries"]) {
    auto s = pose(q[0], "map");
    auto g = pose(q[1], "map");
    std::string status = "ok";
    nav_msgs::msg::Path path;
    auto t0 = std::chrono::steady_clock::now();
    try {
      path = planner->createPlan(s, g, []() {return false;});
    } catch (const nav2_core::PlannerException & e) {
      status = e.what();
    }
    auto t1 = std::chrono::steady_clock::now();
    double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    std::string st;
    for (char c : status) {if (c != '"' && c != '\\') {st += c;}}
    printf("{\"query\": %d, \"status\": \"%s\", \"us\": %.1f, \"poses\": [", k, st.c_str(), us);
    for (size_t i = 0; i < path.poses.size(); i++) {
      auto & p = path.poses[i].pose;
      printf("%s[%.17g, %.17g, %.17g, %.17g]", i ? ", " : "", p.position.x, p.position.y,
        p.orientation.z, p.orientation.w);
    }
    printf("]}\n");
    fflush(stdout);
    k++;
  }
  planner->deactivate();
  planner->cleanup();
  rclcpp::shutdown();
  return 0;
}
