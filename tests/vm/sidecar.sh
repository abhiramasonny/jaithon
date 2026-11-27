#!/usr/bin/env bash
# Checks the .jaid debug sidecar: release tracebacks keep their line numbers, and a missing or corrupt sidecar never breaks a run.
# A --release image carries no line tables, so spans come from the sidecar beside it.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export JAITHON_PATH="$ROOT/lib"
JAITHON="${JAITHON:-$ROOT/jaithon}"

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

cat > "$work/boom.jai" <<'EOF'
import std.io

fn inner(n: int) -> int {
    if n > 2 { throw ValueError("boom") }
    return n
}

fn outer() -> int { return inner(5) }

print(outer())
EOF

fail=0
note() { echo "$1 $2"; [ "$1" = "FAIL" ] && fail=1; return 0; }

"$JAITHON" run "$work/boom.jai" >/dev/null 2>&1
"$JAITHON" run "$work/boom.jai" >/dev/null 2>&1
debug_lines=$("$JAITHON" run "$work/boom.jai" 2>&1 | grep -o 'line [0-9]*' | tr '\n' ' ')
rm -rf "$work/__jaicache__"

"$JAITHON" --release run "$work/boom.jai" >/dev/null 2>&1
jaic="$work/__jaicache__/boom.jaic"
jaid="$work/__jaicache__/boom.jaid"
if [ -f "$jaid" ]; then note ok "release writes a .jaid"; else
    note FAIL "release wrote no .jaid"; exit 1
fi

release_lines=$("$JAITHON" --release run "$work/boom.jai" 2>&1 | grep -o 'line [0-9]*' | tr '\n' ' ')
if [ "$release_lines" = "$debug_lines" ]; then
    note ok "release spans match debug ($debug_lines)"
else
    note FAIL "release spans '$release_lines' != debug '$debug_lines'"
fi

rm -rf "$work/__jaicache__"
"$JAITHON" run "$work/boom.jai" >/dev/null 2>&1
if [ -f "$jaid" ]; then
    note FAIL "a debug build left a .jaid behind"
else
    note ok "debug build writes no .jaid"
fi

rm -rf "$work/__jaicache__"
"$JAITHON" --release run "$work/boom.jai" >/dev/null 2>&1
cp "$jaid" "$work/good.jaid"

check_survives() {
    local label="$1"
    local out; out=$("$JAITHON" --release run "$work/boom.jai" 2>&1 | tail -1)
    if [ "$out" = "ValueError: boom" ]; then
        note ok "$label"
    else
        note FAIL "$label: got '$out'"
    fi
}

rm -f "$jaid";                                     check_survives "missing sidecar"
cp "$work/good.jaid" "$jaid"; : > "$jaid";         check_survives "empty sidecar"
head -c 12 "$work/good.jaid" > "$jaid";            check_survives "truncated sidecar"
head -c 200 /dev/urandom > "$jaid";                check_survives "garbage sidecar"
cp "$work/good.jaid" "$jaid"
printf 'XXXX' | dd of="$jaid" bs=1 seek=0 conv=notrunc 2>/dev/null
check_survives "wrong magic"

exit $fail
