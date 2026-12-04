#!/usr/bin/env bash
# Build a Jaithon program for Cortex-M7: build.sh <program.jai> [-b mps2-an500|stm32h743|stm32f767] [-o out.elf]
# Emits C through the typed tier, compiles it with arm-none-eabi-gcc and links the runtime.
set -euo pipefail

root="$(cd "$(dirname "$0")/../.." && pwd)"
rt="$root/scripts/baremetal/runtime"
jaithon="${JAITHON:-$root/jaithon}"
board=mps2-an500
out=""
src=""

while (($#)); do
    case "$1" in
        -b) board="$2"; shift 2 ;;
        -o) out="$2"; shift 2 ;;
        -*) echo "build.sh: unknown option $1" >&2; exit 2 ;;
        *) src="$1"; shift ;;
    esac
done
[[ -n "$src" ]] || { echo "usage: build.sh <program.jai> [-b mps2-an500|stm32h743|stm32f767] [-o out.elf]" >&2; exit 2; }
[[ -z "$out" ]] && out="$root/build/baremetal/$(basename "${src%.jai}")-$board.elf"
case "$board" in
    mps2-an500) board_c=board_mps2.c; script=link_mps2_an500.ld; board_id=2 ;;
    stm32h743) board_c=board_stm32h7.c; script=link_stm32h743.ld; board_id=1 ;;
    stm32f767) board_c=board_stm32f7.c; script=link_stm32f767.ld; board_id=3 ;;
    *) echo "build.sh: unknown board $board" >&2; exit 2 ;;
esac
command -v arm-none-eabi-gcc >/dev/null || { echo "build.sh: arm-none-eabi-gcc not found" >&2; exit 3; }

mkdir -p "$(dirname "$out")"
fw="${out%.elf}.c"
emit=("$root/scripts/baremetal/emit.jai")
deps="$(JAITHON_PATH="$root/lib" "$jaithon" run "${emit[@]}" -- --deps "$src")" || { echo "$deps" >&2; exit 1; }
key="$( { echo "$deps"; cat $deps "$root"/lib/jaithon/tier/*.jai "$root"/lib/std/baremetal.jai "$jaithon"; } | shasum | cut -c1-40)"
cache="$root/build/baremetal/cache/$key.c"
if [[ -f "$cache" ]]; then
    cp "$cache" "$fw"
else
    JAITHON_PATH="$root/lib" "$jaithon" run "${emit[@]}" "$src" "$fw"
    mkdir -p "$(dirname "$cache")" && cp "$fw" "$cache"
fi

flags=(-mcpu=cortex-m7 -mthumb -mfpu=fpv5-d16 -mfloat-abi=hard -O2 -ffp-contract=off -fno-math-errno
    -ffunction-sections -fdata-sections -Wall -Wno-unused-variable -Wno-unused-but-set-variable
    -Wno-unused-label -Wno-unused-function -Wno-maybe-uninitialized -DBM_BOARD=$board_id -I"$rt")
arm-none-eabi-gcc "${flags[@]}" "$rt/startup.c" "$rt/rt.c" "$rt/fmt.c" "$rt/$board_c" "$fw" \
    -nostartfiles -T "$rt/$script" -Wl,--gc-sections -Wl,-Map,"${out%.elf}.map" -lm -lc -lgcc -o "$out"
arm-none-eabi-size "$out"
