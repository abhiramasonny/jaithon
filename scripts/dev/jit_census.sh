#!/usr/bin/env bash
# Reports how much of a fixed program corpus still runs interpreted with the JIT on, and why the JIT refused.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT" || exit 1
export JAITHON_PATH="$ROOT/lib"
JAITHON="${JAITHON:-./jaithon}"
why="$(mktemp)"
trap 'rm -f "$why"' EXIT

corpus=("check lib/std" "check lib/jaithon" "fmt --check lib/std")
for f in tests/bench/*/*.jai; do
    case "$f" in */jaicv/*|*/jaiframe/*|*/jainum/*|*/jaitensor/*|*/shapes/*) continue ;; esac
    corpus+=("run $f")
done
for f in raytracer iris_classifier moons_classifier spiral_classifier sine_regression; do
    corpus+=("run examples/$f.jai")
done

count() { "$@" 2>&1 >/dev/null | awk '/^vm: / {print $2; exit}'; }

total_all=0
interp_all=0
printf '%-44s %14s %8s\n' program instructions interp
for entry in "${corpus[@]}"; do
    read -ra cmd <<<"$entry"
    total=$(JAITHON_NO_JIT=1 count "$JAITHON" --stats "${cmd[@]}")
    interp=$(count "$JAITHON" --stats "${cmd[@]}")
    JAI_JIT_WHY=1 "$JAITHON" "${cmd[@]}" 2>>"$why" >/dev/null
    [[ -z "$total" || -z "$interp" || "$total" -eq 0 ]] && continue
    total_all=$((total_all + total))
    interp_all=$((interp_all + interp))
    awk -v n="$entry" -v t="$total" -v i="$interp" \
        'BEGIN { printf "%-44s %14d %7.1f%%\n", substr(n, 1, 44), t, 100 * i / t }'
done
awk -v t="$total_all" -v i="$interp_all" \
    'BEGIN { printf "\ninterpreted with the jit on: %.1f%% of %d instructions\n", 100 * i / t, t }'
printf '\ntop refusal reasons\n'
grep -o 'stopped[^:]*: OP_[A-Z_0-9]*: .*' "$why" | sed 's/^stopped[^:]*: //; s/`[^`]*`/X/g; s/[0-9][0-9]*/N/g' |
    sort | uniq -c | sort -nr | head -20
