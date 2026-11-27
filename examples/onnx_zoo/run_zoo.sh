#!/bin/sh
# Times every exported model under the GPU lock, in batches: jaicv first, then the peers.
# Writes zoo.tsv and peer.json under $ONNX_ZOO_DIR, then prints the README table.
set -e
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
Z=${ONNX_ZOO_DIR:-$HOME/.cache/jaithon/onnx_zoo}
cd "$ROOT"
if [ $# -eq 0 ]; then set -- $(cat "$Z/models.txt"); fi
BATCH=${BATCH:-12}

run_batch() {
  echo "=== $* $(date +%H:%M:%S) load $(uptime | sed 's/.*averages: //')"
  ./scripts/bench/gpu_lock.sh sh examples/onnx_zoo/zoo_batch.sh "$@"
  peers=""
  for m in "$@"; do
    if [ "${PEERS:-1}" = "0" ]; then continue; fi
    if [ "${PEERS:-1}" = "missing" ] && [ -f "$Z/peer.json" ] && grep -q "\"$m\":" "$Z/peer.json"; then
      continue
    fi
    peers="$peers $m"
  done
  if [ -n "$peers" ]; then
    ./scripts/bench/gpu_lock.sh env VIRTUAL_ENV="$HOME/.venvs/scratch" uv run --active --offline --no-project \
      --with onnx --with onnxruntime --with onnxscript --with torchvision \
      python examples/onnx_zoo/peer_time.py $peers 2>&1 | grep -v -i warn || true
  fi
}

batch=""
count=0
for m in "$@"; do
  batch="$batch $m"
  count=$((count + 1))
  if [ $count -ge "$BATCH" ]; then
    run_batch $batch
    batch=""
    count=0
  fi
done
if [ -n "$batch" ]; then run_batch $batch; fi
uv run --offline --no-project python examples/onnx_zoo/peer_time.py --table "$Z/zoo.tsv"
