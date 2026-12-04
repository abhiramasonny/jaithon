#!/usr/bin/env bash
# `make baremetal-test`: builds the Cortex-M7 demos, runs them in QEMU mps2-an500 and checks the output.
# Skips with exit 0 when arm-none-eabi-gcc or qemu-system-arm is missing.
set -uo pipefail

root="$(cd "$(dirname "$0")/../.." && pwd)"
jaithon="${JAITHON:-$root/jaithon}"
out="$root/build/baremetal"
failed=0

for tool in arm-none-eabi-gcc qemu-system-arm; do
    if ! command -v "$tool" >/dev/null; then
        echo "baremetal-test: skipped ($tool not found; brew install qemu, brew install --cask gcc-arm-embedded)"
        exit 0
    fi
done
mkdir -p "$out"

fail() { echo "FAIL: $*" >&2; failed=1; }

run_qemu() {
    perl -e 'alarm 60; exec @ARGV' qemu-system-arm -M mps2-an500 -nographic -semihosting \
        -icount shift=5,sleep=off -kernel "$1"
}

JAITHON_PATH="$root/lib" "$jaithon" run "$root/tests/baremetal/fmt_test.jai" >"$out/fmt_test.txt" 2>&1 \
    && echo "ok   Jaithon float formatter matches the host's {x:.Nf} ($(sed 's/^fmt_test: //' "$out/fmt_test.txt"))" \
    || { fail "float formatter"; cat "$out/fmt_test.txt" >&2; }

for demo in quat_integrate kalman15 attitude_loop; do
    src="$root/examples/baremetal/$demo.jai"
    if ! "$root/scripts/baremetal/build.sh" "$src" >"$out/$demo.build.log" 2>&1; then
        fail "$demo: build"; cat "$out/$demo.build.log" >&2; continue
    fi
    elf="$out/$demo-mps2-an500.elf"
    run_qemu "$elf" >"$out/$demo.emu.txt" 2>&1 || fail "$demo: emulator exit $?"
    JAITHON_PATH="$root/lib" "$jaithon" run "$src" >"$out/$demo.host.txt" 2>&1 || fail "$demo: host run"
    if diff <(grep -v -E '^(cycles per iteration|ticks) ' "$out/$demo.host.txt") \
            <(grep -v -E '^(cycles per iteration|ticks) ' "$out/$demo.emu.txt") >"$out/$demo.diff"; then
        echo "ok   $demo: emulator output equals the host run"
    else
        fail "$demo: output differs from the host run"; cat "$out/$demo.diff" >&2
    fi
done

if grep -q -E '^ticks [0-9]+ overruns 0$' "$out/attitude_loop.emu.txt" \
    && grep -q -E '^cycles per iteration [1-9][0-9]* worst [1-9][0-9]*$' "$out/attitude_loop.emu.txt"; then
    echo "ok   attitude_loop: SysTick paced, no overruns, cycle counts reported"
else
    fail "attitude_loop: timing lines"
fi

if "$root/scripts/baremetal/build.sh" "$root/tests/baremetal/panic_index.jai" >"$out/panic.build.log" 2>&1; then
    run_qemu "$out/panic_index-mps2-an500.elf" >"$out/panic.emu.txt" 2>&1
    status=$?
    if [[ $status -ne 0 ]] && grep -q '^panic: IndexError: list index 4 out of range for length 4$' "$out/panic.emu.txt" \
        && ! grep -q unreachable "$out/panic.emu.txt"; then
        echo "ok   panic: IndexError printed, exit code $status"
    else
        fail "panic: exit $status, output: $(cat "$out/panic.emu.txt")"
    fi
else
    fail "panic: build"; cat "$out/panic.build.log" >&2
fi

renode="${RENODE:-$(command -v renode || true)}"
[[ -x "$renode" ]] || renode="$HOME/Developer/envs/renode/Renode.app/Contents/MacOS/renode"
if [[ -x "$renode" ]]; then
    renode_dir="$(dirname "$renode")"
    run_renode() {
        local elf="$1" uart="$2"
        printf '%s\n' 'using sysbus' 'mach create "h7"' 'machine LoadPlatformDescription @platforms/cpus/stm32h743.repl' \
            "usart3 CreateFileBackend @$uart true" "sysbus LoadELF @$elf" 'emulation RunFor "5"' 'quit' >"$out/h7.resc"
        rm -f "$uart"
        (cd "$renode_dir" && perl -e 'alarm 120; exec @ARGV' ./renode --disable-xwt --console --plain "$out/h7.resc") >"$out/renode.log" 2>&1
    }
    for demo in quat_integrate kalman15 attitude_loop; do
        "$root/scripts/baremetal/build.sh" "$root/examples/baremetal/$demo.jai" -b stm32h743 >"$out/$demo.h7.build.log" 2>&1 \
            || { fail "$demo: stm32h743 build"; continue; }
        run_renode "$out/$demo-stm32h743.elf" "$out/$demo.h7.txt"
        if diff <(grep -v -E '^(cycles per iteration|ticks) ' "$out/$demo.host.txt") \
                <(grep -v -E '^(cycles per iteration|ticks) ' "$out/$demo.h7.txt") >"$out/$demo.h7.diff"; then
            echo "ok   $demo: Renode stm32h743 output equals the host run"
        else
            fail "$demo: Renode stm32h743 output differs"; cat "$out/$demo.h7.diff" >&2
        fi
    done
    grep -q -E '^ticks [0-9]+ overruns 0$' "$out/attitude_loop.h7.txt" || fail "attitude_loop: Renode timing lines"
    grep -E '^cycles per iteration' "$out/attitude_loop.h7.txt" | sed 's/^/renode stm32h743 (64 MHz HSI model): /'

    if "$root/scripts/baremetal/build.sh" "$root/tests/baremetal/stm32_drivers.jai" -b stm32h743 >"$out/drivers.build.log" 2>&1; then
        printf '%s\n' 'using sysbus' 'mach create "h7"' 'machine LoadPlatformDescription @platforms/cpus/stm32h743.repl' \
            "machine LoadPlatformDescription @$root/scripts/baremetal/renode/sensors.repl" \
            'emulation CreateUARTHub "hub"' 'connector Connect usart1 hub' 'connector Connect usart2 hub' \
            "usart3 CreateFileBackend @$out/drivers.h7.txt true" "sysbus LoadELF @$out/stm32_drivers-stm32h743.elf" \
            'emulation RunFor "2"' 'quit' >"$out/drivers.resc"
        rm -f "$out/drivers.h7.txt"
        (cd "$renode_dir" && perl -e 'alarm 120; exec @ARGV' ./renode --disable-xwt --console --plain "$out/drivers.resc") >"$out/drivers.renode.log" 2>&1
        if diff "$root/tests/baremetal/stm32_drivers.expected" "$out/drivers.h7.txt" >"$out/drivers.diff"; then
            echo "ok   stm32_drivers: PLL 480 MHz, NVIC/TIM6 interrupts, GPIO, DMA, USART interrupt receive, PWM, DShot, SPI, I2C on Renode"
        else
            fail "stm32_drivers: Renode output differs"; cat "$out/drivers.diff" >&2
        fi
    else
        fail "stm32_drivers: build"; cat "$out/drivers.build.log" >&2
    fi

    if "$root/scripts/baremetal/build.sh" "$root/tests/baremetal/stm32f7_drivers.jai" -b stm32f767 >"$out/f7drivers.build.log" 2>&1; then
        printf '%s\n' 'using sysbus' 'mach create "f7"' 'machine LoadPlatformDescription @platforms/boards/nucleo_f767zi.repl' \
            "machine LoadPlatformDescription @$root/scripts/baremetal/renode/f767_sensors.repl" \
            'emulation CreateUARTHub "hub"' 'connector Connect usart1 hub' 'connector Connect usart2 hub' \
            "usart3 CreateFileBackend @$out/f7drivers.txt true" "sysbus LoadELF @$out/stm32f7_drivers-stm32f767.elf" \
            'emulation RunFor "2"' 'quit' >"$out/f7drivers.resc"
        rm -f "$out/f7drivers.txt"
        (cd "$renode_dir" && perl -e 'alarm 120; exec @ARGV' ./renode --disable-xwt --console --plain "$out/f7drivers.resc") >"$out/f7drivers.renode.log" 2>&1
        if diff "$root/tests/baremetal/stm32f7_drivers.expected" "$out/f7drivers.txt" >"$out/f7drivers.diff"; then
            echo "ok   stm32f7_drivers: second target, Nucleo-F767ZI: PLL 216 MHz, TIM6 interrupts, GPIO, DMA2, USART interrupt receive, SPI ICM-20948, I2C BMP180 on Renode"
        else
            fail "stm32f7_drivers: Renode output differs"; cat "$out/f7drivers.diff" >&2
        fi
    else
        fail "stm32f7_drivers: build"; cat "$out/f7drivers.build.log" >&2
    fi

    hil_mode="${BAREMETAL_HIL:-short}"
    case "$hil_mode" in 0|short|full) ;; *) fail "BAREMETAL_HIL must be 0, short or full, not $hil_mode"; hil_mode=0 ;; esac
    if [[ "$hil_mode" != 0 ]] && command -v socat >/dev/null; then
        if "$root/scripts/baremetal/hil/run.sh" "$out/hil" "$hil_mode" >"$out/hil.log" 2>&1; then
            grep -E '^(ok|result|cycles|compare)' "$out/hil.log" | sed 's/^/hil: /'
            echo "ok   jaipx4 hil ($hil_mode): flight core on Renode stm32h743 matched the host run step for step"
        else
            fail "jaipx4 hil"; tail -20 "$out/hil.log" >&2
        fi
    else
        echo "skip jaipx4 hil (BAREMETAL_HIL=0 or socat missing; BAREMETAL_HIL=full flies the whole scenario)"
    fi
else
    echo "skip Renode stm32h743 runs (renode not found; set RENODE=/path/to/renode)"
fi

for src in "$root"/tests/baremetal/reject/*.jai; do
    expect="$(head -1 "$src" | sed 's/^#: expect: //')"
    message="$(JAITHON_PATH="$root/lib" "$jaithon" run "$root/scripts/baremetal/emit.jai" "$src" "$out/reject.c" 2>&1)"
    [[ "$message" == *"$expect"* ]] || fail "reject $(basename "$src"): expected '$expect', got '$message'"
done
[[ $failed -eq 0 ]] && echo "ok   $(ls "$root"/tests/baremetal/reject | wc -l | tr -d ' ') restriction errors"

for demo in quat_integrate kalman15 attitude_loop; do
    arm-none-eabi-size "$out/$demo-mps2-an500.elf" | awk -v n="$demo" 'NR == 2 { printf "size %-16s flash %6d B  ram %6d B\n", n, $1 + $2, $2 + $3 }'
done
grep -E '^cycles per iteration' "$out/attitude_loop.emu.txt" | sed 's/^/emulator: /'

if [[ $failed -ne 0 ]]; then
    echo "baremetal-test: FAILED"
    exit 1
fi
echo "baremetal-test: ok"
