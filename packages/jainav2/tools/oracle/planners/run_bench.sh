#!/usr/bin/env bash
# Build and run a Nav2 timing harness in the oracle container: run_bench.sh bench_theta.cpp MAP.yaml EXTRA.cpp...
# EXTRA sources come from a jazzy checkout at $NAV2_SRC (git clone --depth 1 -b jazzy navigation2), mounted read-only.
set -euo pipefail
pkg="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
bench="$1"; map="$2"; shift 2
docker run --rm --network none -v "$pkg:/w" -v "${NAV2_SRC:?set NAV2_SRC}:/nav2src:ro" jainav2-oracle:jazzy bash -c '
set -e
source /opt/ros/jazzy/setup.bash
extra=""
for f in '"$*"'; do extra="$extra /nav2src/$f"; done
g++ -O2 -std=c++17 /w/tools/oracle/planners/'"$bench"' $extra -o /tmp/bench \
  -I/nav2src/nav2_theta_star_planner/include -I/opt/ros/jazzy/include $(for d in /opt/ros/jazzy/include/*/; do echo -I$d; done) -I/usr/include/eigen3 \
  -L/opt/ros/jazzy/lib -lnav2_costmap_2d_core -llayers -lmap_io -lrclcpp -lrclcpp_lifecycle -lrcutils \
  -ltf2 -ltf2_ros -lyaml-cpp -lnav2_util_core -lclass_loader -lrcpputils -lconsole_bridge -ltinyxml2 -lament_index_cpp -Wl,-rpath,/opt/ros/jazzy/lib
cd /w && /tmp/bench /w/share/nav2_bringup/maps/'"$map"'
'
