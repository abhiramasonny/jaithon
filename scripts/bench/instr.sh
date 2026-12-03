#!/usr/bin/env bash
# Prints instructions retired per CPU benchmark (macOS `time -l`, Linux `perf stat`) as "name count" lines.
set -euo pipefail
bin=${1:-./jaithon}
for f in tests/bench/*/*.jai; do
    d=$(basename "$(dirname "$f")"); n=$(basename "$f" .jai)
    [ "$d" = "$n" ] || continue
    if [ "$(uname -s)" = Darwin ]; then
        c=$(/usr/bin/time -l "$bin" run "$f" 2>&1 >/dev/null | awk '/instructions retired/{print $1}')
    else
        c=$(perf stat -x, -e instructions:u "$bin" run "$f" 2>&1 >/dev/null | awk -F, '/instructions/{print $1}')
    fi
    echo "$n ${c:-ERR}"
done
