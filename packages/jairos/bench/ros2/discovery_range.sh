#!/bin/bash
# Same-host discovery under each ROS_AUTOMATIC_DISCOVERY_RANGE and ROS_STATIC_PEERS case with the Jazzy demo talker/listener; run inside the ros2 pixi env.
D=$CONDA_PREFIX/lib/demo_nodes_cpp
export DYLD_INSERT_LIBRARIES=$CONDA_PREFIX/lib/libpython3.12.dylib
unset ROS_LOCALHOST_ONLY
run_case() {
  local label="$1" range="$2" peers="$3" rmw="$4"
  local dom=$((60 + RANDOM % 40))
  ( export ROS_DOMAIN_ID=$dom RMW_IMPLEMENTATION=$rmw
    if [ -n "$range" ]; then export ROS_AUTOMATIC_DISCOVERY_RANGE=$range; fi
    if [ -n "$peers" ]; then export ROS_STATIC_PEERS="$peers"; fi
    $D/talker > /tmp/w1f_t.$$ 2>&1 & T=$!
    $D/listener > /tmp/w1f_l.$$ 2>&1 & L=$!
    sleep 6
    kill $T $L 2>/dev/null; wait $T $L 2>/dev/null
    echo "$rmw | $label | heard $(grep -c 'I heard' /tmp/w1f_l.$$) | $(grep -i -m1 'warn\|error' /tmp/w1f_l.$$ /tmp/w1f_t.$$ | head -c 160)"
    rm -f /tmp/w1f_t.$$ /tmp/w1f_l.$$ )
}
for rmw in rmw_cyclonedds_cpp rmw_fastrtps_cpp; do
  run_case "unset" "" "" $rmw
  run_case "SYSTEM_DEFAULT" "SYSTEM_DEFAULT" "" $rmw
  run_case "SUBNET" "SUBNET" "" $rmw
  run_case "LOCALHOST" "LOCALHOST" "" $rmw
  run_case "OFF" "OFF" "" $rmw
  run_case "OFF + peer 127.0.0.1" "OFF" "127.0.0.1" $rmw
  run_case "LOCALHOST + peer 127.0.0.1" "LOCALHOST" "127.0.0.1" $rmw
done
