#!/usr/bin/env bash
# Builds stabref (mc_att_control's stabilized setpoint path and mc_rate_control's acro mapping on PX4's own StickYaw,
# filters, matrix and AttitudeControl, with ../auto's uORB and parameter stubs) into OUT, crlibm flavor (strict IEEE
# float with correctly rounded float libm: what JaiPX4 matches). Then `OUT/stabref OUT/stab.txt 4000` and
# `./jaithon run packages/jaipx4/harness/stabilized/compare.jai -- OUT/stab.txt`.
set -euo pipefail

PX4_ROOT="${PX4_ROOT:-$HOME/Developer/forks/PX4-Autopilot}"
OUT="${1:?usage: build.sh <out-dir>}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
S="$PX4_ROOT/src"
B="$PX4_ROOT/build/px4_sitl_default"
mkdir -p "$OUT/obj_stab"

INC=(
  -I"$PX4_ROOT/boards/px4/sitl/src" -I"$PX4_ROOT/platforms/posix/src/px4/common/include" -I"$B" -I"$B/src/lib"
  -I"$PX4_ROOT/platforms/posix/src/px4/generic/generic/include" -I"$PX4_ROOT/platforms/common"
  -I"$PX4_ROOT/platforms/common/include" -I"$S" -I"$S/include" -I"$S/lib" -I"$S/lib/matrix" -I"$S/modules"
  -I"$PX4_ROOT/platforms/posix/include" -I"$B/external/Install/include" -I"$S/lib/slew_rate"
  -I"$S/lib/stick_yaw" -I"$S/lib/sticks" -I"$S/modules/mc_att_control/AttitudeControl"
)
DEFS=(-DCONFIG_ARCH_BOARD_PX4_SITL -D__PX4_DARWIN -D__PX4_POSIX -D__STDC_FORMAT_MACROS -DMODULE_NAME='"stabref"'
  -DNDEBUG -include visibility.h)
SRCS=(
  "$S/lib/stick_yaw/StickYaw.cpp" "$S/lib/sticks/Sticks.cpp"
  "$S/modules/mc_att_control/AttitudeControl/AttitudeControl.cpp" "$PX4_ROOT/platforms/common/module_params.cpp"
  "$HERE/stabref.cpp" "$HERE/../auto/stubs.cpp"
)
FLAGS=(-O3 -ffp-contract=off -fno-builtin)
objs=()
for f in "${SRCS[@]}"; do
  o="$OUT/obj_stab/$(basename "$f").o"
  clang++ -std=gnu++17 "${FLAGS[@]}" "${INC[@]}" "${DEFS[@]}" -w -c "$f" -o "$o" &
  objs+=("$o")
done
wait
clang++ -std=gnu++17 -O2 -c "$HERE/../ekf/crlibm.cpp" -o "$OUT/obj_stab/crlibm.o"
clang++ "${FLAGS[@]}" "${objs[@]}" "$OUT/obj_stab/crlibm.o" "$B/msg/libuorb_msgs.a" -Wl,-dead_strip -o "$OUT/stabref"
