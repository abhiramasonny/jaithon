#!/usr/bin/env bash
# Builds ldref (PX4's land detector, hover thrust estimator module and EKF over the harness uORB in shim/) from a
# read-only PX4 checkout (PX4_ROOT) into OUT: strict (IEEE, no FMA: what JaiPX4 matches) and px4 (SITL float flags).
set -euo pipefail

PX4_ROOT="${PX4_ROOT:-$HOME/Developer/forks/PX4-Autopilot}"
OUT="${1:?usage: build.sh <out-dir>}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
B="$PX4_ROOT/build/px4_sitl_default"
mkdir -p "$OUT"

INC=(
  -I"$HERE/shim" -I"$PX4_ROOT/boards/px4/sitl/src" -I"$PX4_ROOT/platforms/posix/src/px4/common/include" -I"$B"
  -I"$B/src/lib" -I"$PX4_ROOT/platforms/posix/src/px4/generic/generic/include" -I"$PX4_ROOT/platforms/common"
  -I"$PX4_ROOT/platforms/common/include" -I"$PX4_ROOT/src" -I"$PX4_ROOT/src/include" -I"$PX4_ROOT/src/lib"
  -I"$PX4_ROOT/src/lib/matrix" -I"$PX4_ROOT/src/modules" -I"$PX4_ROOT/platforms/posix/include"
  -I"$B/external/Install/include"
)
DEFS=(-DCONFIG_ARCH_BOARD_PX4_SITL -D__PX4_DARWIN -D__PX4_POSIX -D__STDC_FORMAT_MACROS -DMODULE_NAME='"ldref"' -include visibility.h)
SRCS=(
  "$PX4_ROOT/src/modules/land_detector/LandDetector.cpp"
  "$PX4_ROOT/src/modules/land_detector/MulticopterLandDetector.cpp"
  "$PX4_ROOT/src/modules/mc_hover_thrust_estimator/MulticopterHoverThrustEstimator.cpp"
  "$PX4_ROOT/src/modules/mc_hover_thrust_estimator/zero_order_hover_thrust_ekf.cpp"
  "$PX4_ROOT/src/lib/hysteresis/hysteresis.cpp"
  "$PX4_ROOT/platforms/common/module_params.cpp"
  "$HERE/ldref.cpp"
)

build() {
  local name="$1"; shift
  clang++ -std=gnu++17 "$@" "${INC[@]}" "${DEFS[@]}" -w "${SRCS[@]}" -Wl,-dead_strip -o "$OUT/$name"
}

build ldref_strict -O2 -ffp-contract=off
build ldref_px4 -O2 -fno-signed-zeros -fno-trapping-math -freciprocal-math -fno-math-errno
