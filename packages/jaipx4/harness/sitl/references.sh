#!/bin/sh
# Flies every scenario with PX4 SITL on jaiZebo for seeds 1 and 2 into OUT/px4_<scenario>_<seed>.
# Usage: references.sh OUT [scenario ...]
set -u
OUT="${1:?usage: references.sh OUT [scenario ...]}"
shift
HERE="$(cd "$(dirname "$0")" && pwd)"
JAITHON="${JAITHON:-$HERE/../../../../jaithon}"
SCENARIOS="${*:-mission steps wind}"
mkdir -p "$OUT"
for s in $SCENARIOS; do
  for seed in 1 2; do
    "$JAITHON" run "$HERE/px4ref.jai" -- "$s" "$OUT/px4_${s}_${seed}" "$seed" > "$OUT/px4_${s}_${seed}.log" 2>&1
    echo "px4 $s seed $seed: exit $?"
  done
done
