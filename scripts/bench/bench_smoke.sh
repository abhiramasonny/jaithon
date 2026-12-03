#!/usr/bin/env bash
# Runs every benchmark once at the easy level and fails on a crash, an invalid result or silent output.

set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export JAITHON_PATH="$ROOT/lib"
export BENCH_LEVEL="${BENCH_LEVEL:-easy}"
JAITHON="${JAITHON:-$ROOT/jaithon}"

failed=0
count=0
skipped=0
for program in "$ROOT"/tests/bench/*/*.jai; do
    name="${program#"$ROOT"/}"
    count=$((count + 1))
    if ! output="$("$JAITHON" run "$program" 2>&1)"; then
        if [[ "$(uname -s)" != Darwin ]] && printf '%s\n' "$output" | grep -qE 'needs a GPU|no GPU device is available'; then
            skipped=$((skipped + 1))
            continue
        fi
        printf 'FAILED   %s\n' "$name"
        printf '%s\n' "$output" | tail -12
        failed=$((failed + 1))
        continue
    fi
    if printf '%s\n' "$output" | grep -q 'invalid'; then
        printf 'INVALID  %s\n' "$name"
        printf '%s\n' "$output" | grep 'invalid' | head -4
        failed=$((failed + 1))
        continue
    fi
    if [[ -z "$output" ]]; then
        printf 'SILENT   %s\n' "$name"
        failed=$((failed + 1))
    fi
done

if [[ $failed -ne 0 ]]; then
    printf 'bench smoke FAILED: %d of %d programs\n' "$failed" "$count"
    exit 1
fi
printf 'bench smoke: %d programs ran and reported a valid result, %d skipped without a GPU\n' "$((count - skipped))" "$skipped"
