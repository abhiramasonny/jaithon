#!/bin/sh
# Plays QGroundControl against PX4 SITL on jaiZebo (instance 4, real time) and writes the transcript to OUT/qgc_px4.json.
set -u
OUT="${1:?usage: run_px4.sh OUT}"
HERE="$(cd "$(dirname "$0")" && pwd)"
JAITHON="${JAITHON:-$HERE/../../../../jaithon}"
mkdir -p "$OUT"
"$JAITHON" run "$HERE/px4_serve.jai" -- "$OUT/px4_qgc" 260 > "$OUT/px4_serve.log" 2>&1 &
SERVER=$!
MAVLINK20=1 uv run -q --with pymavlink python -I "$HERE/qgc_role.py" --listen 14544 --sysid 5 --fly --timeout 200 > "$OUT/qgc_px4.json" 2> "$OUT/qgc_px4.log"
echo "qgc role exit $?"
wait "$SERVER"
echo "server exit $?"
