#!/usr/bin/env bash
# Typed tier spike on matmul4: checksums and CPU cycles for C, the existing JIT, the tier, and the tier's C backend.
set -euo pipefail

root="$(cd "$(dirname "$0")/../.." && pwd)"
jaithon="${JAITHON:-$root/jaithon}"
runs="${RUNS:-3}"
dir="$root/tests/bench/cparity/matmul4"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
cflags=(-O3 -ffp-contract=off)
[[ "$(uname -s)" == "Darwin" ]] && cflags+=(-mcpu=native)

cat > "$tmp/emit.jai" <<'EOF'
from jaithon.tier import lower_fn, c_source
from jaithon.tier.cgen import emit_c
let path: str = __prim__.os_argv()[1]
print(c_source(path, "run") + emit_c(lower_fn(path, "mul4")))
EOF
"$jaithon" run "$tmp/emit.jai" "$dir/matmul4_tier.jai" > "$tmp/tier_gen.c"
clang "${cflags[@]}" -shared -o "$tmp/libtier.so" "$tmp/tier_gen.c"
clang "${cflags[@]}" -o "$tmp/harness" "$dir/tier_harness.c" "$tmp/libtier.so"
clang "${cflags[@]}" -o "$tmp/matmul4" "$dir/matmul4.c" -lm

cycles() {
    local label="$1"
    shift
    printf '%-26s %s  ' "$label" "$("$@" | tail -1)"
    python3 "$root/scripts/dev/cycles.py" -n "$runs" -- "$@" | sed 's/^ *run: //'
}

cycles "(a) C" "$tmp/matmul4"
cycles "(b) existing JIT" "$jaithon" run "$dir/matmul4.jai"
cycles "(c) tier mul4 per call" env TIER=call "$jaithon" run "$dir/matmul4_tier.jai"
cycles "(c') empty native per call" env TIER=stub "$jaithon" run "$dir/matmul4_tier.jai"
cycles "(d) tier driver loop" env TIER=loop "$jaithon" run "$dir/matmul4_tier.jai"
cycles "(d) fixed cost, ITERS=0" env TIER=loop ITERS=0 "$jaithon" run "$dir/matmul4_tier.jai"
cycles "tier IR via C, loop" "$tmp/harness" loop
cycles "tier IR via C, per call" "$tmp/harness" call
