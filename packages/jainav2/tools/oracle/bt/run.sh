#!/bin/bash
# Regenerates packages/jainav2/tests/golden/bt/*.json from the XML files next to them, using BT.CPP 4.11.0 in Docker.
set -euo pipefail
pkg="$(cd "$(dirname "$0")/../../.." && pwd)"
docker run --rm --network none -v "$pkg:/w" jainav2-oracle:jazzy bash -c '
source /opt/ros/jazzy/setup.bash
g++ -std=c++17 -O1 /w/tools/oracle/bt/trace.cpp -o /tmp/trace \
    -I/opt/ros/jazzy/include/behaviortree_cpp -I/opt/ros/jazzy/include \
    -L/opt/ros/jazzy/lib -lbehaviortree_cpp -ltinyxml2 -Wl,-rpath,/opt/ros/jazzy/lib
for f in /w/tests/golden/bt/*.xml; do
    timeout 20 /tmp/trace "$f" | grep "^{\"ticks\"" > "${f%.xml}.json" || echo "FAILED $f"
done
'
