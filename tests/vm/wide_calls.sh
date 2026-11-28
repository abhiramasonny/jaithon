#!/usr/bin/env bash
# Bodies the function tier used to refuse must compile and agree with the interpreter.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export JAITHON_PATH="$ROOT/lib"
JAITHON="${JAITHON:-$ROOT/jaithon}"

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

cat > "$work/wide.jai" <<'JAI'
class Box {
    pub var v: int
    pub fn init(self, v: int) { self.v = v }
}

fn wide(a: int, b: float, c: Box, d: int, e: int, f: bool, g: int, h: int,
        i: int, j: float, k: Box, l: bool, m: int) -> int {
    var s = a + c.v + d * 3 + e - g + h * 7 + i - k.v + m * 11
    if f { s = s + 1 }
    if l { s = s - 2 }
    if b > j { s = s + 5 }
    return s
}

fn wider(a: int, b: float, c: Box, d: int, e: int, f: bool, g: int, h: int,
         i: int, j: float, k: Box, l: bool, m: int) -> float {
    return b * j + float(a + c.v + d - g + h + i - k.v + m)
}

class Wide {
    pub var base: int
    pub fn init(self, base: int) { self.base = base }
    pub fn mix(self, a: int, b: int, c: int, d: int, e: int, f: int, g: int,
               h: int, i: int) -> int {
        return self.base + a - b + c * 2 - d + e * 3 - f + g - h * 5 + i
    }
}

fn run() -> int {
    let x = Box(3)
    let y = Box(5)
    let w = Wide(9)
    var bias = 4
    let spread = fn(a: int, b: int, c: int, d: int, e: int, f: int, g: int,
                    h: int, i: int, j: int) -> int {
        return a + b * 2 + c + d * 3 + e + f + g * 7 + h + i + j * 11 + bias
    }
    bias = 6
    var v = 0
    var t = 0
    var u = 0.0
    var q = 0
    while q < 200000 {
        t = t + wide(q, 1.5, x, q + 1, q + 2, q % 2 == 0, q + 3, q + 4,
                     q + 5, 2.0, y, q % 3 == 0, q + 6)
        u = u + wider(q, 0.5, y, q, 1, true, 2, 3, 4, 3.0, x, false, q % 7)
        v = v + w.mix(q, 1, 2, 3, 4, 5, 6, 7, q % 11)
        v = v + spread(q, 1, 2, 3, 4, 5, 6, 7, 8, q % 13)
        q = q + 1
    }
    print(t)
    print(u)
    print(v)
    return 0
}

fn main() -> int { return run() }
JAI

cat > "$work/refused.jai" <<'JAI'
var calls = 0

fn stubborn(x: int) -> any {
    calls = calls + 1
    let (a, b) = (x, 2)
    if a == 150000 { return null }
    return a * b
}

fn around(x: int) -> int {
    let r = stubborn(x)
    if r is null { return 1 }
    return r + 1
}

fn run() -> int {
    var s = 0
    var i = 0
    while i < 200000 {
        s = s + around(i)
        i = i + 1
    }
    print(s)
    print(calls)
    return 0
}

fn main() -> int { return run() }
JAI

cat > "$work/power.jai" <<'JAI'
fn gamma(c: int) -> float {
    let e = float(c) / 255.0
    if e <= 0.04 { return e / 12.92 }
    return ((e + 0.055) / 1.055) ** 2.4
}

fn main() -> int {
    var s = 0.0
    var i = 0
    while i < 300000 {
        s = s + gamma(i % 256)
        i = i + 1
    }
    print(s)
    return 0
}
JAI

cat > "$work/deadslot.jai" <<'JAI'
class Grad {
    pub var extras: list[Item]
    pub var inputs: list[Item]
    pub fn init(self, extras: list[Item], inputs: list[Item]) {
        self.extras = extras
        self.inputs = inputs
    }
}

class Item {
    pub var id: int
    pub var creator: Grad?
    pub var pad0: int = 0
    pub var pad1: int = 0
    pub var pad2: int = 0
    pub var pad3: int = 0
    pub fn init(self, id: int, creator: Grad?) {
        self.id = id
        self.creator = creator
    }
}

fn last_readers(order: list[Item]) -> dict[int, int] {
    var last: dict[int, int] = {}
    for (index, item) in order.enumerate() {
        let node = item.creator
        if node is null { continue }
        for extra in node.extras {
            let known = last.get(extra.id, -1)
            if known < 0 or index < known { last[extra.id] = index }
        }
    }
    if last.len() == 0 { return last }
    for item in order {
        let node = item.creator
        if node is null { continue }
        for input in node.inputs {
            if last.contains(input.id) { last[input.id] = -1 }
        }
    }
    return last
}

fn run() -> int {
    let a = Item(1, null)
    let b = Item(2, null)
    let g = Grad([a, b], [b])
    var order: list[Item] = []
    for i in 0..30 { order.push(Item(10 + i, i % 2 == 0 ? g : null)) }
    var s = 0
    for r in 0..4000 {
        let m = last_readers(order)
        s = s + m.get(1, 0) + m.get(2, 0) + m.len()
    }
    print(s)
    return 0
}

fn main() -> int { return run() }
JAI

cat > "$work/identity.jai" <<'JAI'
class Cell {
    pub var next: Cell?
    pub var hits: int
    pub fn init(self) {
        self.next = null
        self.hits = 0
    }
}

fn step(a: Cell, b: Cell, pick: Cell?, i: int) -> int {
    var holder: Cell? = null
    if a is b { return -1 }
    if pick is a or i % 5 == 0 {
        holder = a
    }
    if holder is not null {
        holder.hits = holder.hits + 1
        holder.next = null
    }
    if pick is not b { return 1 }
    return 2
}

fn choose(a: Cell, b: Cell, i: int) -> Cell? {
    if i % 3 == 0 { return a }
    if i % 3 == 1 { return b }
    return null
}

fn run() -> int {
    let a = Cell()
    let b = Cell()
    var s = 0
    for i in 0..200000 {
        s = s + step(a, b, choose(a, b, i), i)
    }
    print(s)
    print(a.hits)
    return 0
}

fn main() -> int { return run() }
JAI

cat > "$work/dynslot.jai" <<'JAI'
class Layer {
    pub var soft: bool
    pub fn init(self, soft: bool) { self.soft = soft }
    pub fn wants(self) -> bool { return self.soft }
}

fn weigh(count: int, soft: bool) -> int {
    if soft { return count * 3 }
    return count
}

fn pick(layers: list[Layer], mode: int, seen_by: dict[str, int]) -> int {
    if mode == 1 {
        let seen = seen_by.get("k", 0) + 1
        seen_by["k"] = seen
        if seen <= 2 { return 0 }
    }
    let last = layers[layers.len() - 1]
    let total = weigh(layers.len(), last.wants())
    if mode == 2 {
        var spare: list[int] = [total]
        spare.push(1)
        return spare.len() + total
    }
    if mode == 3 {
        let none = null
        if none is null { return total + 1 }
    }
    return total
}

class Conv {
    pub var filters: int
    pub var padding: int
    pub var channels: int
    pub var kind: int
    pub fn init(self, filters: int, size: int, padding: int = 0, channels: int = 1, kind: int = 0) {
        self.filters = filters + size
        self.padding = padding
        self.channels = channels
        self.kind = kind
    }
}

fn build(n: int, kinds: list[int]) -> int {
    var out: list[Conv] = []
    for index in 0..n {
        let padded = index % 3 == 0
        out.push(Conv(index + 4, 3, padding: if padded {
            1
        } else {
            0
        }, channels: if index == 0 {
            3
        } else {
            0
        }, kind: kinds[index % kinds.len()]))
    }
    var s = 0
    for c in out { s = s + c.filters + c.padding + c.channels + c.kind }
    return s
}

fn main() -> int {
    let layers = [Layer(false), Layer(true)]
    var seen_by: dict[str, int] = {}
    var s = 0
    for i in 0..400 {
        s = s + pick(layers, i % 4, seen_by)
        s = s + build(i % 7 + 1, [1, 2, 3])
    }
    print(s)
    return 0
}
JAI

fail=0
note() { echo "$1 $2"; [ "$1" = "FAIL" ] && fail=1; return 0; }

check() {
    local name="$1" limit="$2" what="$3" want="${4:-}"
    "$JAITHON" run "$work/$name.jai" >/dev/null 2>&1
    expected=$(JAITHON_NO_JIT=1 "$JAITHON" run "$work/$name.jai" 2>&1)
    answer=$("$JAITHON" run "$work/$name.jai" 2>&1)
    if [ "$answer" != "$expected" ]; then
        note FAIL "$what: inherited mode printed '$answer', expected '$expected'"
        return
    fi
    out=$(env -u JAITHON_NO_JIT -u JAITHON_JIT_DEOPT_STRESS \
          -u JAITHON_JIT_THRESHOLD "$JAITHON" run --stats "$work/$name.jai" 2>&1)
    answer=$(printf '%s\n' "$out" | grep -vE '^(vm|inline|jit|gc|  )' | grep -E '^-?[0-9.]+$')
    interp=$(printf '%s\n' "$out" | sed -n 's/^vm: \([0-9]*\) instructions.*/\1/p')
    if [ "$answer" != "$expected" ]; then
        note FAIL "$what: printed '$answer', expected '$expected'"
    elif [ -z "$interp" ] || [ "$interp" -gt "$limit" ]; then
        note FAIL "$what: still interpreted ($interp instructions)"
    elif [ -n "$want" ] && ! why_says "$name" "$want"; then
        note FAIL "$what: the tier's report did not match '$want'"
    else
        note ok "$what ($interp instructions)"
    fi
}

agree() {
    local name="$1" what="$2" expected mode answer
    expected=$(JAITHON_NO_JIT=1 "$JAITHON" run "$work/$name.jai" 2>&1)
    for mode in JAITHON_JIT_THRESHOLD=1 JAITHON_JIT_DEOPT_STRESS=1; do
        answer=$(env "$mode" "$JAITHON" run "$work/$name.jai" 2>&1)
        if [ "$answer" != "$expected" ]; then
            note FAIL "$what under $mode: printed '$answer', expected '$expected'"
            return
        fi
    done
    note ok "$what agrees with the interpreter under stress"
}

why_says() {
    local log
    log=$(JAI_JIT_WHY=1 "$JAITHON" run "$work/$1.jai" 2>&1 >/dev/null)
    case "$2" in
        +*) grep -qF -- "${2#+}" <<< "$log" ;;
        -*) ! grep -qF -- "${2#-}" <<< "$log" ;;
    esac
}

check wide 20000000 "a body with parameters past the argument registers" \
    "+compiled __main__.wider"
check refused 6000000 "a caller of a callee the tier refused" \
    "+compiled __main__.around"
check power 3000000 "a float raised to a non-square-root exponent"
check identity 3000000 "identity tests, nullable guards and nullable field stores" \
    "+compiled __main__.step"
check deadslot 3000000 "an OSR head whose dead slot changed class" \
    "-a slot pinned to a class now holds a different one"
agree dynslot "deopts that rebuild reused dynamic locals and classes held across joins"
exit $fail
