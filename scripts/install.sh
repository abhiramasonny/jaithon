#!/usr/bin/env bash
# Install Jaithon.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PREFIX="${PREFIX:-/usr/local}"
BIN_DIR="$PREFIX/bin"
LIB_DIR="$PREFIX/share/jaithon"

cd "$ROOT"

if [[ ! -x ./jaithon ]]; then
    echo "==> building"
    make -s
fi

python3 scripts/gate/check_packages.py

echo "==> installing to $PREFIX"

need_sudo=""
if [[ ! -w "$(dirname "$BIN_DIR")" ]]; then
    need_sudo="sudo"
    echo "    (elevating: $PREFIX is not writable)"
fi

$need_sudo install -d "$BIN_DIR" "$LIB_DIR"
$need_sudo install -m 755 ./jaithon "$BIN_DIR/jaithon"

images="$(strings -a ./jaithon | grep -E '^jaithon-native-[a-z]+-[0-9a-f]+\.dylib$' || true)"
if [[ -n "$images" ]]; then
    $need_sudo install -d "$PREFIX/lib/jaithon"
    for image in $images; do
        $need_sudo install -m 755 "./$image" "$PREFIX/lib/jaithon/$image"
    done
fi

$need_sudo rm -rf "$LIB_DIR/lib" "$LIB_DIR/packages"
$need_sudo cp -R ./lib "$LIB_DIR/lib"
$need_sudo cp -R ./packages "$LIB_DIR/packages"

for tool in ./packages/*/bin/*; do
    [[ -f "$tool" && -x "$tool" ]] || continue
    name="$(basename "$tool")"
    printf '#!/bin/sh\nexec "%s" "$@"\n' "$LIB_DIR/${tool#./}" | $need_sudo tee "$BIN_DIR/$name" >/dev/null
    $need_sudo chmod 755 "$BIN_DIR/$name"
    echo "    command: $BIN_DIR/$name"
done

echo "==> installed"
echo "    binary : $BIN_DIR/jaithon"
echo "    library: $LIB_DIR/lib"
echo "    packages: $LIB_DIR/packages"

if ! command -v jaithon >/dev/null 2>&1; then
    echo
    echo "note: $BIN_DIR is not on your PATH. Add this to your shell profile:"
    echo "      export PATH=\"$BIN_DIR:\$PATH\""
fi

echo
"$BIN_DIR/jaithon" --version
