#!/bin/sh
# Training step time, Jaithon against the torch MPS peer, on the same shape and data.
set -e
J="${JAITHON:-./jaithon}"
PY="${PYTHON:-$HOME/.venvs/scratch/bin/python}"
LOCK="${GPU_LOCK:-./scripts/bench/gpu_lock.sh}"
export GPU_LOCK_WAIT="${GPU_LOCK_WAIT:-86400}"
ROUNDS="${ROUNDS:-2}"
export WARM="${WARM:-3}" REPS="${REPS:-5}" BENCH_STEPS="${BENCH_STEPS:-5}"

jai() { echo "== jai"; MODE=bench "$J" run examples/story_chat/pretrain.jai | grep -v '^tokens:'; }
torch() { echo "== torch"; MODE=bench "$PY" examples/story_chat/story_chat.py; }

if [ "${1:-}" = quality ]; then
    steps="${STEPS:-400}"
    dir="${STORY_CACHE:-$HOME/.cache/jaithon/story_chat}/quality-$steps"
    rm -rf "$dir"
    echo "== jai, $steps steps"
    RUN_DIR="$dir" WARMUP=40 EVAL_EVERY=100 EVAL_WINDOWS=256 LOG_EVERY=100 \
        "$LOCK" "$J" run examples/story_chat/pretrain.jai -- --steps "$steps" | grep -E "held-out|ran steps"
    rm -f "$dir"/*.ckpt
    echo "== torch, $steps steps"
    MODE=train STEPS="$steps" WARMUP=40 EVAL_EVERY=100 EVAL_WINDOWS=256 \
        "$LOCK" "$PY" examples/story_chat/story_chat.py
    exit 0
fi

if [ "${INSIDE_LOCK:-0}" != 1 ]; then
    INSIDE_LOCK=1 exec "$LOCK" "$0" "$@"
fi
r=0
while [ "$r" -lt "$ROUNDS" ]; do
    if [ $((r % 2)) -eq 0 ]; then jai; torch; else torch; jai; fi
    r=$((r + 1))
done
