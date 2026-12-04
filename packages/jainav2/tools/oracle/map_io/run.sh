#!/usr/bin/env bash
# Regenerate tests/golden/map_io with Nav2 Jazzy's map_io in the oracle container.
set -euo pipefail
pkg="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
docker run --rm --network none -v "$pkg:/w" jainav2-oracle:jazzy bash -c '
set -e
source /opt/ros/jazzy/setup.bash
g=/w/tests/golden/map_io
rm -rf $g && mkdir -p $g/inputs $g/saved
python3 /w/tools/oracle/map_io/gen_inputs.py $g/inputs
g++ -O2 -std=c++17 /w/tools/oracle/map_io/oracle.cpp -o /tmp/oracle \
  -I/opt/ros/jazzy/include $(for d in /opt/ros/jazzy/include/*/; do echo -I$d; done) -I/usr/include/eigen3 \
  -L/opt/ros/jazzy/lib -lmap_io -lrclcpp -lrcutils -Wl,-rpath,/opt/ros/jazzy/lib
cd $g/inputs
/tmp/oracle --save $g/saved $g/inputs/*.yaml /w/share/nav2_bringup/maps/*.yaml > $g/loaded.jsonl 2> /dev/null
wc -l $g/loaded.jsonl; ls $g/saved | wc -l
'
