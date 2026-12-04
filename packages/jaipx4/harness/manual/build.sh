#!/usr/bin/env bash
# Builds manualref (PX4's FlightTaskAuto, Descend and manual tasks with their Sticks, StickYaw, StickTiltXY,
# StickAccelerationXY and ManualVelocitySmoothingZ on autoref's stubbed uORB and parameters) from a read-only PX4
# checkout (PX4_ROOT) into OUT: strict (IEEE, no FMA), crlibm (strict with correctly rounded float libm: what JaiPX4
# matches), px4 (SITL flags).
set -euo pipefail

PX4_ROOT="${PX4_ROOT:-$HOME/Developer/forks/PX4-Autopilot}"
OUT="${1:?usage: build.sh <out-dir> [flavor...]}"
shift
FLAVORS=("$@")
[ ${#FLAVORS[@]} -eq 0 ] && FLAVORS=(strict crlibm px4)
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
S="$PX4_ROOT/src"
T="$S/modules/flight_mode_manager/tasks"
B="$PX4_ROOT/build/px4_sitl_default"
mkdir -p "$OUT"

INC=(
  -I"$PX4_ROOT/boards/px4/sitl/src" -I"$PX4_ROOT/platforms/posix/src/px4/common/include" -I"$B" -I"$B/src/lib"
  -I"$PX4_ROOT/platforms/posix/src/px4/generic/generic/include" -I"$PX4_ROOT/platforms/common"
  -I"$PX4_ROOT/platforms/common/include" -I"$S" -I"$S/include" -I"$S/lib" -I"$S/lib/matrix" -I"$S/modules"
  -I"$PX4_ROOT/platforms/posix/include" -I"$B/external/Install/include" -I"$S/lib/motion_planning"
  -I"$S/lib/slew_rate" -I"$S/lib/stick_yaw" -I"$S/lib/sticks" -I"$T/Auto" -I"$T/FlightTask" -I"$T/Utility"
  -I"$T/Descend" -I"$T/ManualAltitude" -I"$T/ManualAltitudeSmoothVel" -I"$T/ManualPosition"
  -I"$T/ManualAcceleration" -I"$S/modules/mc_pos_control/Takeoff"
)
DEFS=(-DCONFIG_ARCH_BOARD_PX4_SITL -D__PX4_DARWIN -D__PX4_POSIX -D__STDC_FORMAT_MACROS -DMODULE_NAME='"manualref"'
  -DNDEBUG -include visibility.h)
SRCS=(
  "$S/lib/motion_planning/VelocitySmoothing.cpp" "$S/lib/motion_planning/PositionSmoothing.cpp"
  "$S/lib/motion_planning/HeadingSmoothing.cpp" "$S/lib/motion_planning/ManualVelocitySmoothingZ.cpp"
  "$S/modules/mc_pos_control/Takeoff/Takeoff.cpp" "$S/lib/hysteresis/hysteresis.cpp" "$S/lib/geo/geo.cpp"
  "$T/FlightTask/FlightTask.cpp" "$T/Auto/FlightTaskAuto.cpp" "$T/Descend/FlightTaskDescend.cpp"
  "$T/ManualAltitude/FlightTaskManualAltitude.cpp" "$T/ManualAltitudeSmoothVel/FlightTaskManualAltitudeSmoothVel.cpp"
  "$T/ManualPosition/FlightTaskManualPosition.cpp" "$T/ManualAcceleration/FlightTaskManualAcceleration.cpp"
  "$T/Utility/StickAccelerationXY.cpp" "$T/Utility/StickTiltXY.cpp" "$S/lib/sticks/Sticks.cpp"
  "$S/lib/stick_yaw/StickYaw.cpp" "$S/lib/weather_vane/WeatherVane.cpp"
  "$S/lib/collision_prevention/CollisionPrevention.cpp" "$S/lib/collision_prevention/ObstacleMath.cpp"
  "$PX4_ROOT/platforms/common/module_params.cpp" "$HERE/manualref.cpp" "$HERE/../auto/stubs.cpp"
)

build() {
  local name="$1"; shift
  local obj="$OUT/obj_$name"
  mkdir -p "$obj"
  local objs=()
  for f in "${SRCS[@]}"; do
    local o="$obj/$(basename "$f").o"
    clang++ -std=gnu++17 "$@" "${INC[@]}" "${DEFS[@]}" -w -c "$f" -o "$o" &
    objs+=("$o")
  done
  wait
  local extra=()
  if [ "$name" = crlibm ]; then
    clang++ -std=gnu++17 -O2 -c "$HERE/../ekf/crlibm.cpp" -o "$obj/crlibm.o"
    extra+=("$obj/crlibm.o")
  fi
  clang++ "$@" "${objs[@]}" "${extra[@]}" "$B/msg/libuorb_msgs.a" -Wl,-dead_strip -o "$OUT/manualref_$name"
}

for f in "${FLAVORS[@]}"; do
  case "$f" in
    strict) build strict -O3 -ffp-contract=off ;;
    crlibm) build crlibm -O3 -ffp-contract=off -fno-builtin ;;
    px4) build px4 -O2 -fno-signed-zeros -fno-trapping-math -freciprocal-math -fno-math-errno ;;
    *) echo "unknown flavor $f" >&2; exit 2 ;;
  esac
done
