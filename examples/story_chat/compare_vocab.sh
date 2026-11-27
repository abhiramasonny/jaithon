#!/bin/sh
# Step time and held-out bits per byte for 4096 against 8192 ids, at the full model shape.
set -e
J="${JAITHON:-./jaithon}"
LOCK="${GPU_LOCK:-./scripts/bench/gpu_lock.sh}"
export GPU_LOCK_WAIT="${GPU_LOCK_WAIT:-86400}"
MINUTES="${MINUTES:-2}"
CACHE="${STORY_CACHE:-$HOME/.cache/jaithon/story_chat}"
VOCABS="${VOCABS:-4096 8192}"

if [ "${BENCH:-1}" = 1 ]; then
    cat > "$CACHE/compare_vocab_bench.sh" <<EOF
#!/bin/sh
for v in $VOCABS; do
    echo "== vocab \$v: step time"
    VOCAB=\$v MODE=bench WARM=3 REPS=5 BENCH_STEPS=5 "$J" run examples/story_chat/pretrain.jai | grep -v '^tokens:'
done
EOF
    "$LOCK" sh "$CACHE/compare_vocab_bench.sh"
fi
for v in $VOCABS; do
    dir="$CACHE/compare-vocab-$v-${MINUTES}m"
    rm -rf "$dir"
    echo "== vocab $v: $MINUTES minutes of training"
    VOCAB=$v RUN_DIR="$dir" EVAL_EVERY=100000 EVAL_WINDOWS=512 LOG_EVERY=1000 \
        "$LOCK" "$J" run examples/story_chat/pretrain.jai -- --budget "$MINUTES" \
        | grep -E "held-out|ran steps|model:"
done
