#!/usr/bin/env bash
# Measures which docs/probes programs compile, by comparing interpreted instruction counts with the JIT on and off.

set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT" || exit 1
JAITHON="${JAITHON:-./jaithon}"
probes="$ROOT/docs/probes"

if [ ! -d "$probes" ]; then
    echo "no probes at $probes (they are untracked; see docs/probes/README.md)"
    exit 1
fi

count() {
    out=$("$JAITHON" run --stats "$1" 2>&1)
    case "$out" in
        *error\[E*|*Traceback*) echo BROKEN; return;;
    esac
    echo "$out" | sed -nE 's/^vm: ([0-9]+) instructions.*/\1/p' | head -1
}

best_count() {
    a=$(count "$1")
    b=$(count "$1")
    [ "$a" = BROKEN ] || [ "$b" = BROKEN ] && { echo BROKEN; return; }
    [ -z "$a" ] || [ -z "$b" ] && { echo BROKEN; return; }
    if [ "$a" -le "$b" ]; then echo "$a"; else echo "$b"; fi
}

MIN_RATIO=150   # in hundredths, so 1.50x

interpreted=0
compiled=0
broken=0
printf '%-22s %14s %14s %8s  %s\n' probe jit-on no-jit ratio verdict
for p in "$probes"/p*.jai; do
    [ -f "$p" ] || continue
    name=$(basename "$p" .jai)
    on=$(best_count "$p")
    off=$(JAITHON_NO_JIT=1 count "$p")
    if [ "$on" = BROKEN ] || [ "$off" = BROKEN ] || [ -z "$on" ] || \
       [ -z "$off" ] || [ "$on" -eq 0 ]; then
        printf '%-22s %14s %14s %8s  %s\n' "$name" - - - "BROKEN -- the probe did not run"
        broken=$((broken + 1))
        continue
    fi
    ratio=$(( off * 100 / on ))
    if [ "$ratio" -lt "$MIN_RATIO" ]; then
        verdict="INTERPRETED"
        interpreted=$((interpreted + 1))
    else
        verdict="compiled"
        compiled=$((compiled + 1))
    fi
    printf '%-22s %14s %14s %6s.%02s  %s\n' "$name" "$on" "$off" \
        "$((ratio / 100))" "$(printf '%02d' $((ratio % 100)))" "$verdict"
done

printf '\n%s compiled, %s INTERPRETED, %s broken\n' \
    "$compiled" "$interpreted" "$broken"

[ "$broken" -eq 0 ]
