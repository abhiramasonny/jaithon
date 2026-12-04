// Costmap oracle: drive Nav2's Costmap2DROS and its layers deterministically from a YAML scenario
// (no threads, no timing: maps and scans are handed to the layers, updateMap is called explicitly)
// and print each requested dump as one JSON line with run-length encoded grids.
#include <sstream>
#include <memory>
#include <mutex>
#include <thread>
#include <functional>
#include "rclcpp/rclcpp.hpp"
#include "rclcpp_lifecycle/lifecycle_node.hpp"
#include "tf2_ros/buffer.h"
#include "pluginlib/class_loader.hpp"
#include "message_filters/subscriber.h"
#include "tf2_ros/message_filter.h"
#define private public
#define protected public
#include "nav2_costmap_2d/costmap_2d_ros.hpp"
#include "nav2_costmap_2d/static_layer.hpp"
#include "nav2_costmap_2d/obstacle_layer.hpp"
#include "nav2_costmap_2d/voxel_layer.hpp"
#include "nav2_costmap_2d/range_sensor_layer.hpp"
#include "nav2_costmap_2d/costmap_filters/costmap_filter.hpp"
#include "nav2_costmap_2d/costmap_filters/keepout_filter.hpp"
#undef private
#undef protected
#include <cstdio>
#include <string>
#include <vector>
#include "yaml-cpp/yaml.h"
#include "nav2_map_server/map_io.hpp"
#include "tf2/LinearMath/Quaternion.h"
#include "sensor_msgs/point_cloud2_iterator.hpp"

static std::string rle(const unsigned char * d, size_t n)
{
  std::string out;
  size_t i = 0;
  while (i < n) {
    size_t j = i;
    while (j < n && d[j] == d[i]) {j++;}
    out += std::to_string(d[i]) + "*" + std::to_string(j - i) + ",";
    i = j;
  }
  return out;
}

static rclcpp::Parameter to_param(const std::string & name, const YAML::Node & v)
{
  if (v.IsSequence()) {
    if (v.size() > 0 && (v[0].Tag() == "!" || isalpha(v[0].as<std::string>()[0])))
    {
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

static geometry_msgs::msg::TransformStamped make_tf(const YAML::Node & f, const rclcpp::Time & stamp)
{
  geometry_msgs::msg::TransformStamped t;
  t.header.frame_id = f["parent"].as<std::string>();
  t.child_frame_id = f["child"].as<std::string>();
  t.header.stamp = stamp;
  t.transform.translation.x = f["x"].as<double>(0.0);
  t.transform.translation.y = f["y"].as<double>(0.0);
  t.transform.translation.z = f["z"].as<double>(0.0);
  tf2::Quaternion q;
  q.setRPY(0, 0, f["yaw"].as<double>(0.0));
  t.transform.rotation.x = q.x();
  t.transform.rotation.y = q.y();
  t.transform.rotation.z = q.z();
  t.transform.rotation.w = q.w();
  return t;
}

int main(int argc, char ** argv)
{
  rclcpp::init(1, argv);
  YAML::Node sc = YAML::LoadFile(argv[1]);
  std::vector<rclcpp::Parameter> params;
  for (auto kv : sc["params"]) {
    params.push_back(to_param(kv.first.as<std::string>(), kv.second));
  }
  auto cm = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
    rclcpp::NodeOptions().parameter_overrides(params));
  cm->configure();
  auto lc = cm->layered_costmap_.get();
  auto tf = cm->tf_buffer_;
  rclcpp::Time t0(0, 0, RCL_ROS_TIME);
  for (auto f : sc["frames"]) {
    tf->setTransform(make_tf(f, t0), "harness", true);
  }
  for (auto & f : *lc->getFilters()) {f->activate();}
  int step = 0;
  for (auto s : sc["steps"]) {
    std::string op = s["op"].as<std::string>();
    if (op == "map") {
      nav_msgs::msg::OccupancyGrid map;
      nav2_map_server::loadMapFromYaml(s["yaml"].as<std::string>(), map);
      map.header.frame_id = s["frame"].as<std::string>("map");
      auto ptr = std::make_shared<nav_msgs::msg::OccupancyGrid>(map);
      for (auto & layer : *lc->getPlugins()) {
        auto st = std::dynamic_pointer_cast<nav2_costmap_2d::StaticLayer>(layer);
        if (st && (!s["layer"] || s["layer"].as<std::string>() == layer->getName())) {
          st->incomingMap(ptr);
        }
      }
    } else if (op == "tf") {
      tf->setTransform(make_tf(s, t0), "harness", true);
    } else if (op == "scan") {
      auto msg = std::make_shared<sensor_msgs::msg::LaserScan>();
      msg->header.frame_id = s["frame"].as<std::string>();
      msg->header.stamp = rclcpp::Time(static_cast<int64_t>(s["stamp"].as<double>(0.0) * 1e9), RCL_ROS_TIME);
      msg->angle_min = s["angle_min"].as<float>();
      msg->angle_max = s["angle_max"].as<float>();
      msg->angle_increment = s["angle_increment"].as<float>();
      msg->range_min = s["range_min"].as<float>();
      msg->range_max = s["range_max"].as<float>();
      for (auto r : s["ranges"]) {
        std::string rs = r.as<std::string>();
        msg->ranges.push_back(rs == "inf" ? INFINITY : (rs == "nan" ? NAN : r.as<float>()));
      }
      std::string lname = s["layer"].as<std::string>();
      int src = s["source"].as<int>(0);
      for (auto & layer : *lc->getPlugins()) {
        if (layer->getName() != lname) {continue;}
        auto ob = std::dynamic_pointer_cast<nav2_costmap_2d::ObstacleLayer>(layer);
        if (s["inf_is_valid"].as<bool>(false)) {
          ob->laserScanValidInfCallback(msg, ob->observation_buffers_[src]);
        } else {
          ob->laserScanCallback(msg, ob->observation_buffers_[src]);
        }
      }
    } else if (op == "cloud") {
      auto msg = std::make_shared<sensor_msgs::msg::PointCloud2>();
      msg->header.frame_id = s["frame"].as<std::string>();
      msg->header.stamp = rclcpp::Time(0, 0, RCL_ROS_TIME);
      std::vector<float> pts;
      for (auto v : s["points"]) {pts.push_back(v.as<float>());}
      sensor_msgs::PointCloud2Modifier mod(*msg);
      mod.setPointCloud2FieldsByString(1, "xyz");
      mod.resize(pts.size() / 3);
      sensor_msgs::PointCloud2Iterator<float> ix(*msg, "x"), iy(*msg, "y"), iz(*msg, "z");
      for (size_t k = 0; k + 2 < pts.size(); k += 3, ++ix, ++iy, ++iz) {
        *ix = pts[k]; *iy = pts[k + 1]; *iz = pts[k + 2];
      }
      std::string lname = s["layer"].as<std::string>();
      int src = s["source"].as<int>(0);
      for (auto & layer : *lc->getPlugins()) {
        if (layer->getName() != lname) {continue;}
        auto ob = std::dynamic_pointer_cast<nav2_costmap_2d::ObstacleLayer>(layer);
        ob->pointCloud2Callback(msg, ob->observation_buffers_[src]);
      }
    } else if (op == "range") {
      auto msg = std::make_shared<sensor_msgs::msg::Range>();
      msg->header.frame_id = s["frame"].as<std::string>();
      msg->header.stamp = rclcpp::Time(0, 0, RCL_ROS_TIME);
      msg->field_of_view = s["fov"].as<float>();
      msg->min_range = s["min_range"].as<float>();
      msg->max_range = s["max_range"].as<float>();
      std::string rs = s["range"].as<std::string>();
      msg->range = rs == "inf" ? INFINITY : (rs == "-inf" ? -INFINITY : s["range"].as<float>());
      for (auto & layer : *lc->getPlugins()) {
        if (layer->getName() != s["layer"].as<std::string>()) {continue;}
        auto rl = std::dynamic_pointer_cast<nav2_costmap_2d::RangeSensorLayer>(layer);
        rl->bufferIncomingRangeMsg(msg);
      }
    } else if (op == "mask") {
      nav_msgs::msg::OccupancyGrid map;
      nav2_map_server::loadMapFromYaml(s["yaml"].as<std::string>(), map);
      map.header.frame_id = s["frame"].as<std::string>("map");
      auto ptr = std::make_shared<nav_msgs::msg::OccupancyGrid>(map);
      for (auto & layer : *lc->getFilters()) {
        auto kf = std::dynamic_pointer_cast<nav2_costmap_2d::KeepoutFilter>(layer);
        if (kf && layer->getName() == s["layer"].as<std::string>()) {kf->maskCallback(ptr);}
      }
    } else if (op == "update") {
      lc->updateMap(s["x"].as<double>(), s["y"].as<double>(), s["yaw"].as<double>());
    } else if (op == "reset") {
      cm->resetLayers();
    } else if (op == "dump") {
      auto c = lc->getCostmap();
      unsigned int x0, xn, y0, yn;
      lc->getBounds(&x0, &xn, &y0, &yn);
      printf("{\"step\": %d, \"size\": [%u, %u], \"origin\": [%.17g, %.17g], \"bounds\": [%u, %u, %u, %u], ",
        step, c->getSizeInCellsX(), c->getSizeInCellsY(), c->getOriginX(), c->getOriginY(),
        x0, xn, y0, yn);
      printf("\"master\": \"%s\", \"layers\": {",
        rle(c->getCharMap(), c->getSizeInCellsX() * c->getSizeInCellsY()).c_str());
      bool first = true;
      for (auto & layer : *lc->getPlugins()) {
        auto cl = std::dynamic_pointer_cast<nav2_costmap_2d::CostmapLayer>(layer);
        if (!cl) {continue;}
        printf("%s\"%s\": \"%s\"", first ? "" : ", ", layer->getName().c_str(),
          rle(cl->getCharMap(), cl->getSizeInCellsX() * cl->getSizeInCellsY()).c_str());
        first = false;
      }
      printf("}}\n");
    }
    step++;
  }
  rclcpp::shutdown();
  return 0;
}
