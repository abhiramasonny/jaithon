#!/bin/sh
# Plays QGroundControl against JaiPX4 SITL on jaiZebo (real time, GCS link 127.0.0.1:18590 -> 14555, working directory
# OUT/jaipx4_qgc served over MAVLink FTP) and writes the transcript to OUT/qgc_jaipx4.json. Extra arguments go to
# qgc_role.py (e.g. --ftp).
set -u
OUT="${1:?usage: run_jaipx4.sh OUT [qgc_role args]}"
shift
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$OUT"
rm -rf "$OUT/jaipx4_qgc"
"$HERE/../../bin/jaipx4" serve --seconds "${SERVE_SECONDS:-200}" --gcs-local 18590 --gcs-port 14555 --onboard-local -1 --root "$OUT/jaipx4_qgc" > "$OUT/jaipx4_serve.log" 2>&1 &
SERVER=$!
MAVLINK20=1 uv run -q --with pymavlink python -I "$HERE/qgc_role.py" --listen 14555 --sysid 1 --fly --timeout 150 --dump "$OUT/jaipx4_params.json" "$@" > "$OUT/qgc_jaipx4.json" 2> "$OUT/qgc_jaipx4.log"
echo "qgc role exit $?"
wait "$SERVER"
echo "server exit $?"
