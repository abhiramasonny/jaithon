#!/usr/bin/env bash
# Builds px4ref from a read-only PX4 checkout (PX4_ROOT) into OUT in four float flavors: strict (IEEE,
# no FMA), crlibm (strict with correctly rounded libm: what JaiPX4 matches), px4 (SITL flags), bench (-O3).
set -euo pipefail

PX4_ROOT="${PX4_ROOT:-$HOME/Developer/forks/PX4-Autopilot}"
OUT="${1:?usage: build.sh <out-dir>}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
B="$PX4_ROOT/build/px4_sitl_default"
mkdir -p "$OUT"

INC=(
  -I"$PX4_ROOT/boards/px4/sitl/src" -I"$PX4_ROOT/platforms/posix/src/px4/common/include" -I"$B" -I"$B/src/lib"
  -I"$PX4_ROOT/platforms/posix/src/px4/generic/generic/include" -I"$PX4_ROOT/platforms/common"
  -I"$PX4_ROOT/platforms/common/include" -I"$PX4_ROOT/src" -I"$PX4_ROOT/src/include" -I"$PX4_ROOT/src/lib"
  -I"$PX4_ROOT/src/lib/matrix" -I"$PX4_ROOT/src/modules" -I"$PX4_ROOT/platforms/posix/include"
  -I"$B/external/Install/include" -I"$PX4_ROOT/src/modules/mc_att_control/AttitudeControl"
  -I"$PX4_ROOT/src/modules/mc_pos_control/PositionControl" -I"$PX4_ROOT/src/lib/control_allocation/control_allocation"
  -I"$PX4_ROOT/src/lib/control_allocation" -I"$PX4_ROOT/src/modules/control_allocator"
)
DEFS=(-DCONFIG_ARCH_BOARD_PX4_SITL -D__PX4_DARWIN -D__PX4_POSIX -D__STDC_FORMAT_MACROS -DMODULE_NAME='"px4ref"' -include visibility.h)
SRCS=(
  "$PX4_ROOT/src/lib/rate_control/rate_control.cpp"
  "$PX4_ROOT/src/modules/mc_att_control/AttitudeControl/AttitudeControl.cpp"
  "$PX4_ROOT/src/modules/mc_pos_control/PositionControl/PositionControl.cpp"
  "$PX4_ROOT/src/modules/mc_pos_control/PositionControl/ControlMath.cpp"
  "$PX4_ROOT/src/lib/control_allocation/control_allocation/ControlAllocation.cpp"
  "$PX4_ROOT/src/lib/control_allocation/control_allocation/ControlAllocationPseudoInverse.cpp"
  "$PX4_ROOT/src/lib/control_allocation/control_allocation/ControlAllocationSequentialDesaturation.cpp"
  "$PX4_ROOT/src/modules/control_allocator/VehicleActuatorEffectiveness/ActuatorEffectivenessRotors.cpp"
  "$PX4_ROOT/platforms/common/module_params.cpp"
  "$HERE/px4ref.cpp"
)

build() {
  local name="$1"; shift
  clang++ -std=gnu++17 "$@" "${INC[@]}" "${DEFS[@]}" -w "${SRCS[@]}" "$HERE/stubs.cpp" -Wl,-dead_strip -o "$OUT/$name"
}

build px4ref_strict -O3 -ffp-contract=off
build px4ref_crlibm -O3 -ffp-contract=off -fno-builtin -DPX4REF_CRLIBM
build px4ref_px4 -O2 -fno-signed-zeros -fno-trapping-math -freciprocal-math -fno-math-errno
build px4ref_bench -O3
