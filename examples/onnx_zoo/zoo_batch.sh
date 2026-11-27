#!/bin/sh
# Times one batch of models for run_zoo.sh, each model in a process of its own.
Z=${ONNX_ZOO_DIR:-$HOME/.cache/jaithon/onnx_zoo}
# A process apiece: a model timed after fifteen others in one process reads up to twice as slow.
for m in "$@"; do
  ./jaithon run examples/onnx_zoo/zoo.jai -- --tsv "$Z/zoo.tsv" "$m" 2>&1 | grep -v "Incompatible element type"
done
