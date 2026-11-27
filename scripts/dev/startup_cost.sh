#!/usr/bin/env bash
# Reports what a process costs before it does any work, cached and cold, against a bare process floor.

set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT" || exit 1
JAITHON="${JAITHON:-$ROOT/jaithon}"
N="${N:-20}"

if [ ! -x "$JAITHON" ]; then
    echo "error: $JAITHON not built. Run 'make' first." >&2
    exit 1
fi

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
hello="$work/hello.jai"
printf 'fn main() { print("hi") }\n' > "$hello"

timed() {
    local label="$1"; shift
    local secs
    secs=$( { /usr/bin/time -p sh -c "for i in \$(seq 1 $N); do $* >/dev/null 2>&1; done"; } 2>&1 \
            | awk '/^real/{print $2}' )
    [ -n "$secs" ] || { printf '%-34s %8s\n' "$label" "?"; return; }
    printf '%-34s %8.1f ms\n' "$label" "$(echo "$secs" | awk -v n="$N" '{print $1*1000/n}')"
}

timed_edit_run() {
    local secs
    secs=$( { /usr/bin/time -p sh -c \
        "for i in \$(seq 1 $N); do printf 'fn main() { print(\"hi %s\") }\n' \"\$i\" > '$hello'; '$JAITHON' run '$hello' >/dev/null 2>&1; done"; } 2>&1 \
        | awk '/^real/{print $2}' )
    [ -n "$secs" ] || { printf '%-34s %8s\n' "edit then run (cold, recompiles)" "?"; return; }
    printf '%-34s %8.1f ms\n' "edit then run (cold, recompiles)" \
        "$(echo "$secs" | awk -v n="$N" '{print $1*1000/n}')"
}

echo "startup cost, best-effort mean of $N runs each"
echo

timed "process floor (/usr/bin/true)" /usr/bin/true
"$JAITHON" run "$hello" >/dev/null 2>&1     # warm the cache for the next row
timed "run, fully cached (no compile)" "$JAITHON" run "$hello"
timed_edit_run
printf 'fn main() { print("hi") }\n' > "$hello"
timed "check (always runs the checker)" "$JAITHON" check "$hello"
timed "ast" "$JAITHON" ast "$hello"
timed "tokens" "$JAITHON" tokens "$hello"
timed "version (probes the GPU)" "$JAITHON" version

echo
echo "front end, when it is built:"
echo "  98 modules inflated, 857312 bytes, ~11.4MB of heap"
echo "  (measured 2026-09-07; see docs/research/PLAN-startup-snapshot.md)"
