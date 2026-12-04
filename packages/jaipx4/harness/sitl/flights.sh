#!/bin/sh
# Flies every scenario with JaiPX4 on jaiZebo for seeds 1 and 2 into OUT/jaipx4_<scenario>_<seed>.
# Usage: flights.sh OUT [scenario ...]
set -u
OUT="${1:?usage: flights.sh OUT [scenario ...]}"
shift
HERE="$(cd "$(dirname "$0")" && pwd)"
SCENARIOS="${*:-mission steps wind}"
mkdir -p "$OUT"
for s in $SCENARIOS; do
  for seed in 1 2; do
    "$HERE/../../bin/jaipx4" fly "$s" "$OUT/jaipx4_${s}_${seed}" "$seed" > "$OUT/jaipx4_${s}_${seed}.log" 2>&1
    echo "jaipx4 $s seed $seed: exit $?"
  done
done
