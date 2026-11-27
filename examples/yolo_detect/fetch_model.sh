#!/usr/bin/env bash
# Exports a YOLO model to ONNX next to this script, in a throwaway uv environment.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
model="${1:-yolov8n}"
model="${model%.pt}"
out="$here/${model##*/}.onnx"

size=640
case "$model" in
    *6) size=1280 ;;
esac

if [[ -f "$out" ]]; then
    echo "already have $out"
    exit 0
fi

if ! command -v uv >/dev/null 2>&1; then
    echo "this needs uv (https://docs.astral.sh/uv/) to build a throwaway environment" >&2
    exit 1
fi

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
cd "$work"
echo "exporting $model at ${size}x${size}"
MODEL="$model" IMGSZ="$size" uv run --with ultralytics --with onnx --python 3.11 python - <<'PY'
import os
from ultralytics import YOLO
YOLO(os.environ["MODEL"] + ".pt").export(
    format="onnx", imgsz=int(os.environ["IMGSZ"]), opset=13, dynamic=False
)
PY
mv "$work/${model##*/}.onnx" "$out"
echo "wrote $out"
echo "run it with: YOLO_MODEL=$out jaithon run examples/yolo_detect/detect.jai photo.jpg out.png"
