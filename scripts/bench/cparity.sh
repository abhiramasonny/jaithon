#!/usr/bin/env bash
# C-parity suite: builds each C bench, checks identical output, then times C and Jaithon in CPU cycles (scripts/dev/cycles.py, best and median of RUNS).
# The full suite takes about two and a half minutes at RUNS=3 (macOS only: cycles come from /usr/bin/time -l); name benches as arguments to run a subset.
set -euo pipefail

root="$(cd "$(dirname "$0")/../.." && pwd)"
jaithon="${JAITHON:-$root/jaithon}"
runs="${RUNS:-3}"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

if [[ "$(uname -s)" == "Darwin" ]]; then
    cflags=(-O3 -mcpu=native)
else
    cflags=(-O3 -march=armv8.2-a+crc+crypto+fp16+dotprod+rcpc -mtune=cortex-a78)
fi
# fused multiply-add contraction is off so C rounds exactly like Jaithon and checksums match bit for bit
cflags+=(-ffp-contract=off)

cycles() {
    python3 "$root/scripts/dev/cycles.py" -n "$runs" --warm 0 -- "$@" |
        perl -ne 'print "$1 $2 $3\n" if /median\s+([\d.]+)M\s+min\s+([\d.]+)M.*instr\s+([\d.]+)M/'
}

if (($#)); then
    dirs=()
    for name in "$@"; do dirs+=("$root/tests/bench/cparity/$name/"); done
else
    dirs=("$root"/tests/bench/cparity/*/)
fi

printf "%-18s %10s %10s %8s %8s %8s  %s\n" bench C_Mcyc jai_Mcyc best med instr output
for dir in "${dirs[@]}"; do
    name="$(basename "$dir")"
    clang "${cflags[@]}" -o "$tmp/$name" "$dir/$name.c" -lm
    "$tmp/$name" > "$tmp/$name.c.out" 2>&1 || echo "FAILED: $name (C)" >&2
    "$jaithon" run "$dir/$name.jai" > "$tmp/$name.j.out" 2>&1 || echo "FAILED: $name (jaithon)" >&2
    if cmp -s "$tmp/$name.c.out" "$tmp/$name.j.out"; then
        match=match
    else
        match=MISMATCH
        echo "--- $name C:" >&2; head -5 "$tmp/$name.c.out" >&2
        echo "--- $name jaithon:" >&2; head -5 "$tmp/$name.j.out" >&2
    fi
    read -r c_med c_min c_ins < <(cycles "$tmp/$name")
    read -r j_med j_min j_ins < <(cycles "$jaithon" run "$dir/$name.jai")
    perl -e 'printf "%-18s %10.1f %10.1f %8.2f %8.2f %8.2f  %s\n", $ARGV[0], $ARGV[2], $ARGV[5],
        $ARGV[5] / $ARGV[2], $ARGV[4] / $ARGV[1], $ARGV[6] / $ARGV[3], $ARGV[7]' \
        "$name" "$c_med" "$c_min" "$c_ins" "$j_med" "$j_min" "$j_ins" "$match"
done
