#!/usr/bin/env bash
# Regenerate tests/golden/costmap: scenarios, then Nav2's costmap on each, in the oracle container.
set -euo pipefail
pkg="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
docker run --rm --network none -v "$pkg:/w" jainav2-oracle:jazzy bash -c '
set -e
source /opt/ros/jazzy/setup.bash
g=/w/tests/golden/costmap
mkdir -p $g/scenarios
python3 /w/tools/oracle/costmap/gen_scenarios.py $g/scenarios /w/share/nav2_bringup/maps
g++ -O2 -std=c++17 /w/tools/oracle/costmap/harness.cpp -o /tmp/harness \
  -I/opt/ros/jazzy/include $(for d in /opt/ros/jazzy/include/*/; do echo -I$d; done) -I/usr/include/eigen3 \
  -L/opt/ros/jazzy/lib -lnav2_costmap_2d_core -lnav2_costmap_2d_client -llayers -lfilters -lmap_io \
  -lrclcpp -lrclcpp_lifecycle -lrcutils -ltf2 -ltf2_ros -lyaml-cpp -lnav2_util_core \
  -Wl,-rpath,/opt/ros/jazzy/lib
cd /w
for s in $g/scenarios/*.yaml; do
  n=$(basename $s .yaml)
  ( cd /w/share/nav2_bringup/maps && /tmp/harness $s ) > $g/$n.jsonl 2> /tmp/$n.log || { tail -20 /tmp/$n.log; exit 1; }
  python3 -c "import zlib,sys; d=open(sys.argv[1],\"rb\").read(); open(sys.argv[1]+\".z\",\"wb\").write(zlib.compress(d,9))" $g/$n.jsonl
  rm $g/$n.jsonl
  echo "$n done"
done
'
