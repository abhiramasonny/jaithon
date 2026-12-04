#!/usr/bin/env bash
# JaiPX4 HIL check: run.sh <work dir>. Builds the STM32H743 flight-core firmware, flies the scenario
# in-process on the host and on Renode against jaiZebo, and requires both runs to fly and to agree.
set -euo pipefail

root="$(cd "$(dirname "$0")/../../.." && pwd)"
jaithon="${JAITHON:-$root/jaithon}"
work="${1:-$root/build/hil}"
mkdir -p "$work"
work="$(cd "$work" && pwd)"
export JAITHON_PATH="$root/lib"

"$jaithon" run "$root/scripts/baremetal/hil/gen.jai" "$work/fw.jai"
"$root/scripts/baremetal/build.sh" "$work/fw.jai" -b stm32h743 -o "$work/fw.elf" | tail -2

"$jaithon" run "$root/scripts/baremetal/hil/fly.jai" host "$work/host.csv" | tee "$work/host.txt"
"$jaithon" run "$root/scripts/baremetal/hil/fly.jai" hil "$work/hil.csv" "$work/fw.elf" "$work" | tee "$work/hil.txt"
grep '^cycles' "$work/console.txt" | tail -1 || true

grep -q '^result flew' "$work/host.txt" || { echo "host run did not fly the scenario"; exit 1; }
grep -q '^result flew' "$work/hil.txt" || { echo "HIL run did not fly the scenario"; exit 1; }
"$jaithon" run "$root/scripts/baremetal/hil/compare.jai" "$work/host.csv" "$work/hil.csv"
