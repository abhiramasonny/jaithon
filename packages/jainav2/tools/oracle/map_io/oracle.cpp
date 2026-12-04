// map_io oracle: load every YAML given on the command line with Nav2's map_io and print the
// OccupancyGrid as JSON; with --save DIR, also save each synthetic map in every mode.
#include <cstdio>
#include <string>
#include <vector>
#include "nav2_map_server/map_io.hpp"
#include "rclcpp/rclcpp.hpp"

using nav2_map_server::MapMode;

static void dump(const std::string & name, const nav_msgs::msg::OccupancyGrid & m, bool full)
{
  printf("{\"name\": \"%s\", \"width\": %u, \"height\": %u, \"resolution\": %.17g, ",
    name.c_str(), m.info.width, m.info.height, m.info.resolution);
  printf("\"origin\": [%.17g, %.17g, %.17g, %.17g, %.17g, %.17g, %.17g], ",
    m.info.origin.position.x, m.info.origin.position.y, m.info.origin.position.z,
    m.info.origin.orientation.x, m.info.origin.orientation.y, m.info.origin.orientation.z,
    m.info.origin.orientation.w);
  long hist[256] = {0};
  unsigned long long h = 1469598103934665603ull;
  for (auto v : m.data) {
    hist[static_cast<uint8_t>(v)]++;
    h = (h ^ static_cast<uint8_t>(v)) * 1099511628211ull;
  }
  printf("\"fnv1a\": \"%016llx\", \"hist\": {", h);
  bool first = true;
  for (int i = 0; i < 256; i++) {
    if (hist[i]) {
      printf("%s\"%d\": %ld", first ? "" : ", ", static_cast<int8_t>(i), hist[i]);
      first = false;
    }
  }
  printf("}");
  if (full) {
    printf(", \"data\": [");
    for (size_t i = 0; i < m.data.size(); i++) {printf("%s%d", i ? "," : "", m.data[i]);}
    printf("]");
  }
  printf("}\n");
}

int main(int argc, char ** argv)
{
  rclcpp::init(1, argv);
  std::string save_dir;
  std::vector<std::string> files;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    if (a == "--save") {save_dir = argv[++i];} else {files.push_back(a);}
  }
  for (auto & f : files) {
    nav_msgs::msg::OccupancyGrid map;
    auto status = nav2_map_server::loadMapFromYaml(f, map);
    std::string base = f.substr(f.find_last_of('/') + 1);
    base = base.substr(0, base.size() - 5);
    if (status != nav2_map_server::LOAD_MAP_SUCCESS) {
      printf("{\"name\": \"%s\", \"status\": %d}\n", base.c_str(), static_cast<int>(status));
      continue;
    }
    bool synthetic = map.data.size() < 5000;
    dump(base, map, synthetic);
    if (!save_dir.empty() && synthetic) {
      const char * modes[] = {"trinary", "scale", "raw"};
      const char * formats[] = {"pgm", "png"};
      for (auto mode : modes) {
        for (auto fmt : formats) {
          nav2_map_server::SaveParameters p;
          p.map_file_name = save_dir + "/" + base + "_" + mode + "_" + fmt;
          p.image_format = fmt;
          p.mode = nav2_map_server::map_mode_from_string(mode);
          p.free_thresh = 0.25;
          p.occupied_thresh = 0.65;
          nav2_map_server::saveMapToFile(map, p);
        }
      }
    }
  }
  rclcpp::shutdown();
  return 0;
}
