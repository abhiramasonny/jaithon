#!/usr/bin/env bash
# Runs attitude.jai on the Mac, in QEMU (Cortex-M7, mps2-an500) and in Renode (STM32H743) if installed,
# and checks the three outputs agree line for line (cycle counts excepted).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
out="$(mktemp -d)"
src="$here/attitude.jai"
strip() { grep -v -E '^(cycles per iteration|ticks) ' "$1"; }

echo "== Mac"
"$root/jaithon" run "$src" | tee "$out/host.txt"

echo "== QEMU, Cortex-M7"
command -v qemu-system-arm >/dev/null || { echo "qemu-system-arm not found (brew install qemu)"; exit 1; }
"$root/scripts/baremetal/build.sh" "$src" -o "$out/qemu.elf" >"$out/qemu.build.log"
perl -e "alarm 60; exec @ARGV" qemu-system-arm -M mps2-an500 -nographic -semihosting -icount shift=5,sleep=off -kernel "$out/qemu.elf" | tee "$out/qemu.txt"
diff <(strip "$out/host.txt") <(strip "$out/qemu.txt") && echo "QEMU output equals the Mac run"

renode="${RENODE:-$(command -v renode || true)}"
[[ -x "$renode" ]] || renode="$HOME/Developer/envs/renode/Renode.app/Contents/MacOS/renode"
if [[ -x "$renode" ]]; then
    echo "== Renode, STM32H743"
    "$root/scripts/baremetal/build.sh" "$src" -b stm32h743 -o "$out/h7.elf" >"$out/h7.build.log"
    printf '%s\n' 'using sysbus' 'mach create "h7"' 'machine LoadPlatformDescription @platforms/cpus/stm32h743.repl' \
        "usart3 CreateFileBackend @$out/h7.txt true" "sysbus LoadELF @$out/h7.elf" 'emulation RunFor "5"' 'quit' >"$out/h7.resc"
    (cd "$(dirname "$renode")" && ./renode --disable-xwt --console --plain "$out/h7.resc" >"$out/renode.log" 2>&1)
    cat "$out/h7.txt"
    diff <(strip "$out/host.txt") <(strip "$out/h7.txt") && echo "Renode output equals the Mac run"
else
    echo "Renode not installed; skipping the STM32H743 run"
fi
