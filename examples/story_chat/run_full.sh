#!/bin/sh
# Runs the whole story_chat pipeline: tokenizer, pretraining, fine-tuning, then a final evaluation.
set -e

J="${JAITHON:-./jaithon}"
LOCK="${GPU_LOCK:-./scripts/bench/gpu_lock.sh}"
LOCK_YIELD="${LOCK_YIELD:-5}"
case "$0" in */*) EX="${0%/*}" ;; *) EX=. ;; esac
export GPU_LOCK_WAIT="${GPU_LOCK_WAIT:-86400}"
CACHE="${STORY_CACHE:-$HOME/.cache/jaithon/story_chat}"
PRETRAIN_MINUTES="${PRETRAIN_MINUTES:-120}"
CHUNK_MINUTES="${CHUNK_MINUTES:-5}"
FT_EPOCHS="${FT_EPOCHS:-3}"
RUN_DIR="${RUN_DIR:-$CACHE/run-${PRETRAIN_MINUTES}m}"
export STORY_CACHE="$CACHE" RUN_DIR

if [ ! -x "$J" ] || [ ! -f "$EX/pretrain.jai" ]; then
    echo "run_full.sh: run from the repository root, after make" >&2
    exit 2
fi
if [ "${FRESH:-0}" = 1 ]; then rm -rf "$RUN_DIR"; fi
mkdir -p "$RUN_DIR"
LOG="$RUN_DIR/run_full.log"
say() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG"; }
# Let the lock go round before asking for it again.
held=0
yield_gpu() {
    if [ "$held" = 1 ]; then sleep "$LOCK_YIELD"; fi
    held=1
}

say "run_full: ${PRETRAIN_MINUTES} min pretraining in ${CHUNK_MINUTES} min chunks, ${FT_EPOCHS} fine-tuning epochs, run dir $RUN_DIR"

say "prepare: tokenizer and corpus"
"$J" run "$EX/prepare.jai" 2>&1 | tee -a "$LOG"

chunk=0
while true; do
    chunk=$((chunk + 1))
    yield_gpu
    say "pretrain chunk $chunk (waiting for the GPU lock)"
    set +e
    "$LOCK" "$J" run "$EX/pretrain.jai" -- \
        --budget "$PRETRAIN_MINUTES" --minutes "$CHUNK_MINUTES" --resume 2>&1 | tee -a "$LOG"
    status=$(tail -1 "$LOG")
    set -e
    case "$status" in
        "schedule finished"*) break ;;
        *"run again with --resume"*) ;;
        *) say "pretrain chunk $chunk failed: $status"; exit 1 ;;
    esac
done
say "pretraining finished"

while true; do
    yield_gpu
    say "fine-tune epoch (waiting for the GPU lock)"
    set +e
    "$LOCK" "$J" run "$EX/finetune.jai" -- \
        --epochs "$FT_EPOCHS" --one-epoch --resume 2>&1 | tee -a "$LOG"
    status=$(tail -1 "$LOG")
    set -e
    case "$status" in
        "fine-tuning finished"*|"fine-tuning already finished"*) break ;;
        *"run again with --resume"*) ;;
        *) say "fine-tuning failed: $status"; exit 1 ;;
    esac
done
say "fine-tuning finished"

yield_gpu
say "final evaluation (waiting for the GPU lock)"
cat > "$RUN_DIR/final_eval.sh" <<EOF
#!/bin/sh
MODE=eval EVAL_WINDOWS=2048 "$J" run "$EX/pretrain.jai" -- --resume
"$J" run "$EX/finetune.jai" -- --eval
SAMPLES=3 NEW=200 "$J" run "$EX/generate.jai" -- "Once upon a time"
printf 'Hi! How are you today?\nWhat did you do this weekend?\nThat sounds fun. Do you like to read?\nWhat is your favourite book?\nThanks, bye!\n' \
    | CHAT_ECHO=1 "$J" run "$EX/chat.jai"
EOF
"$LOCK" sh "$RUN_DIR/final_eval.sh" 2>&1 | tee "$RUN_DIR/final_eval.txt" | tee -a "$LOG"

ln -sf "$RUN_DIR/pretrain.ckpt" "$CACHE/pretrain.ckpt"
ln -sf "$RUN_DIR/chat.ckpt" "$CACHE/chat.ckpt"
say "done: $CACHE/chat.ckpt -> $RUN_DIR/chat.ckpt"
say "talk to it: $J run $EX/chat.jai"
