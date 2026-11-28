#: Arithmetic on an instance, compiled as a call of its class's operator method.
#:
#: The interpreter answers `a + b` on an instance by calling `a.__add__(b)`,
#: and when only the right operand defines the method, `b.__add__(a)`. The tier
#: lowers the first form to the same call it makes for `a.add(b)`: inlined,
#: direct into the compiled callee, or through a descriptor whose result is
#: guarded by the kind the callee was seen to return. A guard that fails after
#: the call has already run must resume after the operator with the result on
#: the stack, never at the operator, or the method runs twice. A fused
#: `let d = a - b` has no such instruction to resume at, so its guard hands the
#: result to the interpreter in the local instead. Every operator method below
#: counts its calls so a double or a missed call shows in the totals: `Flip`
#: returns null once a few thousand calls in, which fails the result guard of a
#: compiled caller in the middle of the operator, and `fields` sees a `W`, whose
#: `__add__` overrides `V`'s, every thousandth call.

class Counter {
    pub var n: int

    fn init(self) { self.n = 0 }
}

let calls = Counter()

class V {
    pub var x: float
    pub var y: float

    fn init(self, x: float, y: float) {
        self.x = x
        self.y = y
    }

    fn __add__(self, o: V) -> V {
        calls.n += 1
        return V(self.x + o.x, self.y + o.y)
    }

    fn __sub__(self, o: V) -> V {
        calls.n += 1
        return V(self.x - o.x, self.y - o.y)
    }

    fn __mul__(self, k: float) -> V {
        calls.n += 1
        return V(self.x * k, self.y * k)
    }

    fn __div__(self, k: float) -> V {
        calls.n += 1
        return V(self.x / k, self.y / k)
    }

    fn __mod__(self, k: float) -> float {
        calls.n += 1
        return self.x * k + self.y
    }

    fn __neg__(self) -> V {
        calls.n += 1
        return V(-self.x, -self.y)
    }
}

class W extends V {
    fn init(self, x: float, y: float) {
        self.x = x * 10.0
        self.y = y * 10.0
    }

    fn __add__(self, o: V) -> V {
        calls.n += 100
        return V(self.x * o.x, self.y * o.y)
    }
}

class Pure {
    pub var v: int

    fn init(self, v: int) { self.v = v }

    fn __add__(self, o: Pure) -> Pure { return Pure(self.v + o.v) }

    fn __sub__(self, o: Pure) -> Pure { return Pure(self.v - o.v) }
}

class Odd {
    pub var v: int

    fn init(self, v: int) { self.v = v }

    fn __add__(self, o: int) -> Odd? {
        calls.n += 1
        if self.v + o > 4990 { return null }
        return Odd(self.v + o)
    }

    fn __sub__(self, o: int) -> int {
        calls.n += 1
        if o == 77 { throw ValueError("seventy-seven") }
        return self.v - o
    }
}

class Flip {
    pub var v: int

    fn init(self, v: int) { self.v = v }

    fn __sub__(self, o: Flip) -> Flip? {
        calls.n += 1
        if self.v == 2900 { return null }
        return Flip(self.v - o.v)
    }

    fn __mul__(self, o: Flip) -> Flip? {
        calls.n += 1
        if self.v == 2900 { return null }
        return Flip(self.v * o.v)
    }

    fn __add__(self, o: Flip) -> Flip? {
        calls.n += 1
        if self.v == 2900 { return null }
        return Flip(self.v + o.v)
    }
}

class Holder {
    pub var a: V
    pub var b: V

    fn init(self, a: V, b: V) {
        self.a = a
        self.b = b
    }
}

fn plain(vs: list[V]) -> float {
    var acc = V(0.0, 0.0)
    for v in vs {
        acc = acc + v
        acc = acc - v * 0.5
        acc = -acc
        acc = acc / 2.0
    }
    return acc.x + acc.y
}

fn fused(a: V, b: V) -> float {
    let d = a - b
    let s = a + b
    let m = s * 3.0
    return d.x + s.y + m.x
}

fn fields(h: Holder) -> float {
    let d = h.a - h.b
    return (h.a + h.b).x + d.y
}

fn fused_pure(a: Pure, b: Pure) -> int {
    let d = a - b
    let s = a + b
    return d.v * 1000 + s.v
}

fn modded(v: V) -> float { return v % 2.0 }

fn chained(v: V) -> V { return v * 2.0 + v - v / 4.0 }

fn nullable(o: Odd, k: int) -> Odd? { return o + k }

fn throwing(o: Odd, k: int) -> int {
    try { return o - k } catch _e: ValueError { return -1 }
}

fn uncaught(o: Odd, k: int) -> int { return o - k }

fn bound_flip(a: Flip, b: Flip) -> int {
    let d = a - b
    if d == null { return -1 }
    return d.v
}

fn returned_flip(a: Flip, b: Flip) -> Flip? { return a + b }

fn pushed_flip(a: Flip, b: Flip) -> int {
    let p = a * b
    if p == null { return -2 }
    return p.v
}

fn main(args: list[str]) -> int {
    var vs: list[V] = []
    for i in 0..200 { vs.push(V(float(i), float(i % 7))) }
    var total = 0.0
    for _r in 0..30 { total = total + plain(vs) }
    print(f"plain {total} calls {calls.n}")

    calls.n = 0
    total = 0.0
    for i in 0..3000 {
        total = total + fused(V(float(i), 1.0), V(2.0, float(i % 5)))
    }
    print(f"fused {total} calls {calls.n}")

    calls.n = 0
    total = 0.0
    for i in 0..3000 {
        var h = Holder(V(float(i), 2.0), V(1.0, float(i % 3)))
        if i % 1000 == 999 { h = Holder(W(1.0, 1.0), V(0.5, 0.5)) }
        total = total + fields(h)
    }
    print(f"fields {total} calls {calls.n}")

    var pure = 0
    for i in 0..3000 { pure = pure + fused_pure(Pure(i), Pure(i % 9)) }
    print(f"pure {pure}")

    calls.n = 0
    total = 0.0
    for i in 0..3000 { total = total + modded(V(float(i), 0.25)) }
    print(f"mod {total} calls {calls.n}")

    calls.n = 0
    total = 0.0
    for i in 0..3000 { total = total + chained(V(float(i), 1.0)).x }
    print(f"chained {total} calls {calls.n}")

    calls.n = 0
    var nulls = 0
    var sum = 0
    for i in 0..5000 {
        let r = nullable(Odd(i), 3)
        if r == null { nulls += 1 } else { sum += r.v }
    }
    print(f"nullable {sum} nulls {nulls} calls {calls.n}")

    calls.n = 0
    var caught = 0
    for i in 0..3000 { caught = caught + throwing(Odd(i), i % 100) }
    print(f"throwing {caught} calls {calls.n}")

    calls.n = 0
    var partial = 0
    try {
        for i in 0..3000 { partial = partial + uncaught(Odd(i * 2), i % 80) }
    } catch e: ValueError {
        print(f"uncaught {e.message} after {partial} calls {calls.n}")
    }
    calls.n = 0
    var flips = 0
    for i in 0..3000 {
        flips = flips + bound_flip(Flip(i), Flip(3)) + pushed_flip(Flip(i), Flip(2))
        let r = returned_flip(Flip(i), Flip(1))
        if r == null { flips -= 5 } else { flips += r.v }
    }
    print(f"flip {flips} calls {calls.n}")
    return 0
}
#: variants: plain deopt-stress jit-first-call
