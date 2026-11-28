#: Comparisons with an instance on either side, compiled.
#:
#: `==` on an instance calls its class's `__eq__` when it has one, even when
#: both sides are the same object, and falls back to identity when it has
#: none; `<` and friends call `__lt__`, on the right operand too when the left
#: one says no, and throw when neither side defines it. A compiled compare may
#: only test pointers when no `__eq__` can run, so a class it cannot pin is
#: checked at run time, and a pinned class with `__eq__` or any ordering goes
#: through the interpreter's own comparison. Every method counts its calls.

class Counter {
    pub var n: int

    fn init(self) { self.n = 0 }
}

let calls = Counter()

class P {
    pub var v: int

    fn init(self, v: int) { self.v = v }

    fn __eq__(self, o: P?) -> bool {
        calls.n += 1
        return o != null and self.v == o.v
    }

    fn __lt__(self, o: P) -> bool {
        calls.n += 1
        return self.v < o.v
    }
}

class Plain {
    pub var v: int

    fn init(self, v: int) { self.v = v }
}

class Q extends Plain {
    fn init(self, v: int) { self.v = v }

    fn __eq__(self, o: Plain?) -> bool {
        calls.n += 1
        return o != null and self.v == o.v
    }
}

class Box {
    pub var p: P?
    pub var q: Plain?

    fn init(self, p: P?, q: Plain?) {
        self.p = p
        self.q = q
    }
}

fn same(b: Box, x: P) -> bool { return b.p == x }

fn differ(b: Box, x: P) -> int {
    if b.p != x { return 1 }
    return 0
}

fn self_eq(x: P) -> bool { return x == x }

fn plain_eq(a: Plain, b: Plain) -> bool { return a == b }

fn maybe_null(b: Box) -> int {
    if b.q == null { return 1 }
    return 0
}

fn field_eq(b: Box, o: Plain) -> bool { return b.q == o }

fn less(a: P, b: P) -> bool { return a < b }

fn order(a: P, b: P) -> int {
    var n = 0
    if a <= b { n += 1 }
    if a > b { n += 10 }
    if a >= b { n += 100 }
    return n
}

fn bad_order(a: Plain, b: Plain) -> bool { return a < b }

fn main(args: list[str]) -> int {
    let b = Box(P(3), Plain(3))
    var n = 0
    for i in 0..4000 {
        if same(b, P(i % 5)) { n += 1 }
        n += differ(b, P(3))
        if self_eq(P(i)) { n += 1 }
    }
    print(f"eq {n} calls {calls.n}")

    calls.n = 0
    n = 0
    let shared = Plain(1)
    for i in 0..4000 {
        let a = if i % 1000 == 999 { Q(1) } else { Plain(1) }
        if plain_eq(a, Plain(1)) { n += 1 }
        if plain_eq(shared, shared) { n += 1 }
        let box = if i % 3 == 0 { Box(null, null) } else { Box(null, a) }
        n += maybe_null(box)
        if field_eq(box, Plain(1)) { n += 1 }
    }
    print(f"plain {n} calls {calls.n}")

    calls.n = 0
    n = 0
    for i in 0..4000 {
        if less(P(i % 7), P(3)) { n += 1 }
        n += order(P(i % 3), P(1))
    }
    print(f"order {n} calls {calls.n}")

    var caught = 0
    for i in 0..3000 {
        try {
            if bad_order(Plain(i), Plain(1)) { caught += 1000 }
        } catch _e: TypeError {
            caught += 1
        }
    }
    print(f"bad order {caught}")
    return 0
}
#: variants: plain deopt-stress jit-first-call
