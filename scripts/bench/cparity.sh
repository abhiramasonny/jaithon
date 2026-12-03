#!/usr/bin/env bash
# C-parity suite: builds each C bench, runs C and Jaithon (best of 3), checks identical output, prints a ratio table.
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

best_time() {
    local out="$1"
    shift
    perl -MTime::HiRes=time -e '
        my ($runs, $out, @cmd) = @ARGV;
        my $best = 1e9;
        for (1 .. $runs) {
            my $t0 = time;
            system("@cmd > $out 2>&1") == 0 or print STDERR "FAILED: @cmd\n";
            my $dt = time - $t0;
            $best = $dt if $dt < $best;
        }
        printf "%.3f", $best;
    ' "$runs" "$out" "$@"
}

printf "%-18s %9s %9s %8s  %s\n" bench C_sec jai_sec jai/c output
for dir in "$root"/tests/bench/cparity/*/; do
    name="$(basename "$dir")"
    clang "${cflags[@]}" -o "$tmp/$name" "$dir/$name.c" -lm
    c_sec="$(best_time "$tmp/$name.c.out" "$tmp/$name")"
    j_sec="$(best_time "$tmp/$name.j.out" "$jaithon" run "$dir/$name.jai")"
    if cmp -s "$tmp/$name.c.out" "$tmp/$name.j.out"; then
        match=match
    else
        match=MISMATCH
        echo "--- $name C:" >&2; head -5 "$tmp/$name.c.out" >&2
        echo "--- $name jaithon:" >&2; head -5 "$tmp/$name.j.out" >&2
    fi
    ratio="$(perl -e 'printf "%.2f", $ARGV[1] / ($ARGV[0] || 1e-9)' "$c_sec" "$j_sec")"
    printf "%-18s %9s %9s %8s  %s\n" "$name" "$c_sec" "$j_sec" "$ratio" "$match"
done
