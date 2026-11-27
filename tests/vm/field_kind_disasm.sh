#!/usr/bin/env bash
# Checks that the disassembler names each field's declared kind in OP_FIELD_DEF.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export JAITHON_PATH="$ROOT/lib"
JAITHON="${JAITHON:-$ROOT/jaithon}"

out=$("$JAITHON" disasm "$ROOT/tests/golden/field_kind.jai" 2>&1)
fail=0

while read -r field kind; do
    [ -n "$field" ] || continue
    if ! printf '%s\n' "$out" | grep -q "OP_FIELD_DEF.*\"$field\".*$kind"; then
        echo "FAIL: no OP_FIELD_DEF line for \"$field\" naming kind $kind"
        printf '%s\n' "$out" | grep "OP_FIELD_DEF.*\"$field\"" | sed 's/^/      got: /'
        fail=1
    else
        echo "ok $field -> $kind"
    fi
done <<'PAIRS'
count int
ratio float
name str
flag bool
items list
table dict
maybe any
loose any
item any
many list
PAIRS

exit $fail
