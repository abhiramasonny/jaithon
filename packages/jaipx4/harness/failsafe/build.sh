#!/usr/bin/env bash
# Builds fsref (PX4's commander failsafe state machine with a tape driver) from a read-only PX4 checkout
# (PX4_ROOT, needs a px4_sitl_default build for the generated headers) into OUT. `cov` adds line coverage.
#   $OUT/fsref gen 1 500 120 > $OUT/r1.txt                     # random scenarios
#   $OUT/fsref run < packages/jaipx4/harness/failsafe/scripts.txt > $OUT/scripted.txt
#   ./jaithon run packages/jaipx4/harness/failsafe/compare.jai $OUT/r1.txt $OUT/scripted.txt
# The test fixture is scripted.txt followed by `fsref gen 11 40 60`.
set -euo pipefail

PX4_ROOT="${PX4_ROOT:-$HOME/Developer/forks/PX4-Autopilot}"
OUT="${1:?usage: build.sh <out-dir> [cov]}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
S="$PX4_ROOT/src"
F="$S/modules/commander/failsafe"
B="$PX4_ROOT/build/px4_sitl_default"
mkdir -p "$OUT"

INC=(
  -I"$PX4_ROOT/boards/px4/sitl/src" -I"$PX4_ROOT/platforms/posix/src/px4/common/include" -I"$B" -I"$B/src/lib"
  -I"$PX4_ROOT/platforms/posix/src/px4/generic/generic/include" -I"$PX4_ROOT/platforms/common"
  -I"$PX4_ROOT/platforms/common/include" -I"$S" -I"$S/include" -I"$S/lib" -I"$S/lib/matrix" -I"$S/modules"
  -I"$PX4_ROOT/platforms/posix/include" -I"$B/external/Install/include" -I"$F"
)
DEFS=(-DCONFIG_ARCH_BOARD_PX4_SITL -D__PX4_DARWIN -D__PX4_POSIX -D__STDC_FORMAT_MACROS -DMODULE_NAME='"fsref"' -include visibility.h)
SRCS=("$F/failsafe.cpp" "$F/framework.cpp" "$S/modules/commander/ModeUtil/mode_requirements.cpp" "$PX4_ROOT/platforms/common/module_params.cpp" "$HERE/fsref.cpp")

FLAGS=(-O1)
NAME=fsref
if [ "${2:-}" = cov ]; then
  FLAGS=(-O0 -fprofile-instr-generate -fcoverage-mapping)
  NAME=fsref_cov
fi
clang++ -std=gnu++17 "${FLAGS[@]}" "${INC[@]}" "${DEFS[@]}" -w "${SRCS[@]}" -Wl,-dead_strip -o "$OUT/$NAME"
