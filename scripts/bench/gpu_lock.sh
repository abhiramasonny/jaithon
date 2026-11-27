#!/bin/sh
# Runs a command under an exclusive GPU lock, so parallel benchmark runs do not skew each other.

set -e

lock="${TMPDIR:-/tmp}/jaithon-gpu.lock"
waited=0
limit="${GPU_LOCK_WAIT:-3600}"

while ! mkdir "$lock" 2>/dev/null; do
    held=$(cat "$lock/pid" 2>/dev/null || echo "")
    if [ -n "$held" ] && ! kill -0 "$held" 2>/dev/null; then
        echo "gpu_lock: reclaiming the lock from dead pid $held" >&2
        rm -rf "$lock"
        continue
    fi
    if [ "$waited" -ge "$limit" ]; then
        echo "gpu_lock: gave up after ${limit}s waiting for pid ${held:-unknown}" >&2
        exit 75
    fi
    if [ "$waited" -eq 0 ]; then
        echo "gpu_lock: waiting for pid ${held:-unknown} to finish measuring" >&2
    fi
    sleep 2
    waited=$((waited + 2))
done

echo $$ > "$lock/pid"
trap 'rm -rf "$lock"' EXIT INT TERM

"$@"
