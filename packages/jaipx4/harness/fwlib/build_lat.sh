#!/usr/bin/env bash
# Builds fwlat (PX4 fw_lateral_longitudinal_control glue over its TECS, NPFG and PerformanceModel with stubbed parameters and time) from a read-only
# PX4 checkout (PX4_ROOT) into OUT: strict (IEEE, no FMA), crlibm (strict with correctly rounded float libm: what
# JaiPX4 matches), px4 (SITL float flags), bench (-O3), cov (crlibm with line coverage).
set -euo pipefail

PX4_ROOT="${PX4_ROOT:-$HOME/Developer/forks/PX4-Autopilot}"
OUT="${1:?usage: build.sh <out-dir> [flavor...]}"
shift
FLAVORS=("$@")
[ ${#FLAVORS[@]} -eq 0 ] && FLAVORS=(strict crlibm px4 bench)
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
S="$PX4_ROOT/src"
B="$PX4_ROOT/build/px4_sitl_default"
mkdir -p "$OUT"

INC=(
  -I"$PX4_ROOT/boards/px4/sitl/src" -I"$PX4_ROOT/platforms/posix/src/px4/common/include" -I"$B" -I"$B/src/lib"
  -I"$PX4_ROOT/platforms/posix/src/px4/generic/generic/include" -I"$PX4_ROOT/platforms/common"
  -I"$PX4_ROOT/platforms/common/include" -I"$S" -I"$S/include" -I"$S/lib" -I"$S/lib/matrix" -I"$S/modules"
  -I"$PX4_ROOT/platforms/posix/include" -I"$B/external/Install/include" -I"$S/lib/motion_planning"
)
DEFS=(-DCONFIG_ARCH_BOARD_PX4_SITL -D__PX4_DARWIN -D__PX4_POSIX -D__STDC_FORMAT_MACROS -DMODULE_NAME='"fwref"'
  -DNDEBUG -include visibility.h)
SRCS=(
  "$S/lib/tecs/TECS.cpp" "$S/lib/motion_planning/VelocitySmoothing.cpp"
  "$S/lib/motion_planning/ManualVelocitySmoothingZ.cpp" "$S/lib/npfg/DirectionalGuidance.cpp"
  "$S/lib/npfg/CourseToAirspeedRefMapper.cpp" "$S/lib/npfg/AirspeedDirectionController.cpp"
  "$S/lib/fw_performance_model/PerformanceModel.cpp" "$S/lib/atmosphere/atmosphere.cpp"
  "$PX4_ROOT/platforms/common/module_params.cpp" "$HERE/fwlat.cpp" "$HERE/stubs.cpp"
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
  if [ "$name" = crlibm ] || [ "$name" = cov ]; then
    clang++ -std=gnu++17 -O2 -c "$HERE/../ekf/crlibm.cpp" -o "$obj/crlibm.o"
    extra+=("$obj/crlibm.o")
  fi
  clang++ "$@" "${objs[@]}" "${extra[@]}" -Wl,-dead_strip -o "$OUT/fwlat_$name"
}

for f in "${FLAVORS[@]}"; do
  case "$f" in
    strict) build strict -O3 -ffp-contract=off ;;
    crlibm) build crlibm -O3 -ffp-contract=off -fno-builtin ;;
    px4) build px4 -O2 -fno-signed-zeros -fno-trapping-math -freciprocal-math -fno-math-errno ;;
    bench) build bench -O3 ;;
    cov) build cov -O1 -ffp-contract=off -fno-builtin -fprofile-instr-generate -fcoverage-mapping ;;
    *) echo "unknown flavor $f" >&2; exit 2 ;;
  esac
done
