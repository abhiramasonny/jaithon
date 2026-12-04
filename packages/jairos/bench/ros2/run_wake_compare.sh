#!/bin/sh
# Interleaves bench_wake.jai (priorities and spin caps) with the rclcpp service twin's server-thread case
# (Fast DDS and Cyclone DDS), ROUNDS times. Usage: run_wake_compare.sh BUILD_DIR [ROUNDS]; run on a quiet machine.
set -u
here="$(cd "$(dirname "$0")" && pwd -P)"
root="$here/../../../.."
build="${1:?usage: run_wake_compare.sh BUILD_DIR [ROUNDS]}"
rounds="${2:-3}"
env_dir="$HOME/Developer/envs/ros2"
py="$env_dir/.pixi/envs/default/lib/libpython3.12.dylib"
if [ ! -x "$build/bench_srv_rclcpp" ]; then
    (cd "$env_dir" && pixi run cmake -S "$here" -B "$build" -DCMAKE_BUILD_TYPE=Release >/dev/null &&
        pixi run cmake --build "$build" --target bench_srv_rclcpp -j8 >/dev/null) || exit 1
fi
for round in $(seq 1 "$rounds"); do
    echo "== round $round, $(uptime | sed 's/.*load/load/')"
    for cfg in "normal 200000 20000" "high 200000 20000" "high 5000 2000" "realtime 5000 2000" "normal 1000 1000"; do
        set -- $cfg
        JAIROS_SPIN_MAX_NS=$2 JAIROS_SPIN_START_NS=$3 "$root/jaithon" run "$root/packages/jairos/bench/bench_wake.jai" -- "$1" 2>&1 | grep '^|'
    done
    for rmw in rmw_fastrtps_cpp rmw_cyclonedds_cpp; do
        (cd "$env_dir" && ROS_DOMAIN_ID=$((140 + round)) ROS_LOCALHOST_ONLY=1 \
            pixi run env RMW_IMPLEMENTATION=$rmw DYLD_INSERT_LIBRARIES="$py" "$build/bench_srv_rclcpp" 2>&1 |
            grep 'server thread' | sed "s/^/$rmw /")
    done
done
