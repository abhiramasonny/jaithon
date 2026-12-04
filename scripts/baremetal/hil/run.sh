#!/usr/bin/env bash
# JaiPX4 HIL check: run.sh <work dir> [short|full]. Builds the STM32H743 flight-core firmware, flies
# in-process on the host and on Renode against jaiZebo, and requires both runs to agree step for step.
# short (default) stops after 2,600 steps (10.4 s of sim time; the vehicle is still on the ground, so it compares
# the EKF2 estimate the firmware reports in the spare actuator slots); full flies the whole scenario and also
# requires both runs to pass the scenario checks.
set -euo pipefail

root="$(cd "$(dirname "$0")/../../.." && pwd)"
jaithon="${JAITHON:-$root/jaithon}"
work="${1:-$root/build/hil}"
mkdir -p "$work"
work="$(cd "$work" && pwd)"
mode="${2:-short}"
export JAITHON_PATH="$root/lib"
case "$mode" in
    short) export FLY_MAX_STEPS="${FLY_MAX_STEPS:-2600}" ;;
    full) ;;
    *) echo "run.sh: unknown mode $mode (short or full)" >&2; exit 2 ;;
esac

"$jaithon" run "$root/scripts/baremetal/hil/gen.jai" "$work/fw.jai"
"$root/scripts/baremetal/build.sh" "$work/fw.jai" -b stm32h743 -o "$work/fw.elf" | tail -2

"$jaithon" run "$root/scripts/baremetal/hil/fly.jai" host "$work/host.csv" | tee "$work/host.txt"
"$jaithon" run "$root/scripts/baremetal/hil/fly.jai" hil "$work/hil.csv" "$work/fw.elf" "$work" | tee "$work/hil.txt"
grep '^cycles' "$work/console.txt" | tail -1 || true

if [[ "$mode" == full ]]; then
    grep -q '^result flew' "$work/host.txt" || { echo "host run did not fly the scenario"; exit 1; }
    grep -q '^result flew' "$work/hil.txt" || { echo "HIL run did not fly the scenario"; exit 1; }
fi
"$jaithon" run "$root/scripts/baremetal/hil/compare.jai" "$work/host.csv" "$work/hil.csv"
