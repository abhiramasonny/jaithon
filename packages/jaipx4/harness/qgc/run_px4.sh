#!/bin/sh
# Plays QGroundControl against PX4 SITL on jaiZebo (instance 4, real time) and writes the transcript to OUT/qgc_px4.json.
# Extra arguments go to qgc_role.py (e.g. --ftp).
set -u
OUT="${1:?usage: run_px4.sh OUT [qgc_role args]}"
shift
HERE="$(cd "$(dirname "$0")" && pwd)"
JAITHON="${JAITHON:-$HERE/../../../../jaithon}"
mkdir -p "$OUT"
"$JAITHON" run "$HERE/px4_serve.jai" -- "$OUT/px4_qgc" "${SERVE_SECONDS:-200}" > "$OUT/px4_serve.log" 2>&1 &
SERVER=$!
n=0
until grep -q "up; onboard link" "$OUT/px4_serve.log" 2>/dev/null || [ $n -ge 120 ]; do
  sleep 1
  n=$((n + 1))
done
MAVLINK20=1 uv run -q --with pymavlink python -I "$HERE/qgc_role.py" --listen 14544 --sysid 5 --fly --timeout 150 --dump "$OUT/px4_params.json" "$@" > "$OUT/qgc_px4.json" 2> "$OUT/qgc_px4.log"
echo "qgc role exit $?"
wait "$SERVER"
echo "server exit $?"
