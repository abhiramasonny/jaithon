#!/usr/bin/env bash
# SME bench: f64/f32 matmul in Jaithon (`@fast_math`, SME path) against clang -O3 -mcpu=native (FMA on)
# and single-threaded Accelerate, in CPU cycles net of a zero-rep run (median of RUNS); then the
# `@fast_math` copies of the C-parity benches against their C compiled with FMA contraction.
set -euo pipefail

root="$(cd "$(dirname "$0")/../.." && pwd)"
jaithon="${JAITHON:-$root/jaithon}"
runs="${RUNS:-3}"
work="${WORK:-17179869184}"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
export VECLIB_MAXIMUM_THREADS=1

clang -O3 -mcpu=native -o "$tmp/gemm" "$root/tests/bench/sme/gemm.c" -framework Accelerate

cyc() {
    python3 "$root/scripts/dev/cycles.py" -n "$runs" --warm 1 -- "$@" |
        perl -ne 'print "$1\n" if /median\s+([\d.]+)M/'
}

printf "%-5s %5s %8s %11s %11s %11s %7s %8s  %s\n" type n reps C_Mcyc blas_Mcyc jai_Mcyc jai/C jai/blas output
for kind in ${KINDS:-f64 f32}; do
    for n in ${SIZES:-16 64 256 512 1024}; do
        reps=$((work / (n * n * n)))
        ((reps < 1)) && reps=1
        c_out="$("$tmp/gemm" naive "$kind" "$n" "$reps")"
        b_out="$("$tmp/gemm" blas "$kind" "$n" 1)"
        j_out="$("$jaithon" run "$root/tests/bench/sme/gemm.jai" "$kind" "$n" "$reps")"
        match=match
        [[ "$c_out" == "$j_out" ]] || match="MISMATCH($c_out | $j_out)"
        [[ "$b_out" == "$j_out" ]] || match="$match blas($b_out)"
        c=$(perl -e 'printf "%.1f", $ARGV[0] - $ARGV[1]' "$(cyc "$tmp/gemm" naive "$kind" "$n" "$reps")" "$(cyc "$tmp/gemm" naive "$kind" "$n" 0)")
        bl=$(perl -e 'printf "%.1f", $ARGV[0] - $ARGV[1]' "$(cyc "$tmp/gemm" blas "$kind" "$n" "$reps")" "$(cyc "$tmp/gemm" blas "$kind" "$n" 0)")
        j=$(perl -e 'printf "%.1f", $ARGV[0] - $ARGV[1]' "$(cyc "$jaithon" run "$root/tests/bench/sme/gemm.jai" "$kind" "$n" "$reps")" "$(cyc "$jaithon" run "$root/tests/bench/sme/gemm.jai" "$kind" "$n" 0)")
        perl -e 'printf "%-5s %5d %8d %11.1f %11.1f %11.1f %7.2f %8.2f  %s\n", @ARGV[0..5], $ARGV[5] / $ARGV[3], $ARGV[5] / $ARGV[4], $ARGV[6]' \
            "$kind" "$n" "$reps" "$c" "$bl" "$j" "$match"
    done
done

[[ -n "${SKIP_CPARITY:-}" ]] && exit 0
printf "\n%-18s %10s %10s %8s  %s\n" bench C_Mcyc jai_Mcyc jai/C output
for name in ${CPARITY:-matmul4 matmul64 kalman15}; do
    clang -O3 -mcpu=native -o "$tmp/$name" "$root/tests/bench/cparity/$name/$name.c" -lm
    c_out="$("$tmp/$name")"
    j_out="$("$jaithon" run "$root/tests/bench/sme/${name}_fast.jai")"
    match=match
    [[ "$c_out" == "$j_out" ]] || match="MISMATCH(C $c_out | jai $j_out)"
    c=$(cyc "$tmp/$name")
    j=$(cyc "$jaithon" run "$root/tests/bench/sme/${name}_fast.jai")
    perl -e 'printf "%-18s %10.1f %10.1f %8.2f  %s\n", $ARGV[0], $ARGV[1], $ARGV[2], $ARGV[2] / $ARGV[1], $ARGV[3]' "$name" "$c" "$j" "$match"
done
