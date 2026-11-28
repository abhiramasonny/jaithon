#: A subclass that overrides a method, reaching a parameter typed as the base.
#:
#: `fused` is compiled for a `V` receiver after `plainn` has warmed `V.plus`.
#: The loop in `main` then passes `if i == 2500 { W(..) } else { V(..) }`. The
#: two arms reach the join with different classes on the operand stack, and
#: the compiled loop must not keep the `V` pin of the fall-through arm, or it
#: calls `fused` directly with a `W` and `V.plus` runs instead of `W.plus`.
#: Every method counts its calls so a wrong or missed dispatch shows.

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

    pub fn plus(self, o: V) -> V {
        calls.n += 1
        return V(self.x + o.x, self.y + o.y)
    }

    pub fn minus(self, o: V) -> V {
        calls.n += 1
        return V(self.x - o.x, self.y - o.y)
    }

    pub fn times(self, k: float) -> V {
        calls.n += 1
        return V(self.x * k, self.y * k)
    }

    pub fn over(self, k: float) -> V {
        calls.n += 1
        return V(self.x / k, self.y / k)
    }

    pub fn modv(self, k: float) -> float {
        calls.n += 1
        return self.x * k + self.y
    }

    pub fn neg(self) -> V {
        calls.n += 1
        return V(-self.x, -self.y)
    }
}

class W extends V {
    fn init(self, x: float, y: float) {
        self.x = x * 10.0
        self.y = y * 10.0
    }

    pub fn plus(self, o: V) -> V {
        calls.n += 100
        return V(self.x * o.x, self.y * o.y)
    }
}

class Pure {
    pub var v: int

    fn init(self, v: int) { self.v = v }

    pub fn plus(self, o: Pure) -> Pure { return Pure(self.v + o.v) }

    pub fn minus(self, o: Pure) -> Pure { return Pure(self.v - o.v) }
}

class Odd {
    pub var v: int

    fn init(self, v: int) { self.v = v }

    pub fn plus(self, o: int) -> Odd? {
        calls.n += 1
        if self.v + o > 4990 { return null }
        return Odd(self.v + o)
    }

    pub fn minus(self, o: int) -> int {
        calls.n += 1
        if o == 77 { throw ValueError("seventy-seven") }
        return self.v - o
    }
}

class Flip {
    pub var v: int

    fn init(self, v: int) { self.v = v }

    pub fn minus(self, o: Flip) -> Flip? {
        calls.n += 1
        if self.v == 2900 { return null }
        return Flip(self.v - o.v)
    }

    pub fn times(self, o: Flip) -> Flip? {
        calls.n += 1
        if self.v == 2900 { return null }
        return Flip(self.v * o.v)
    }

    pub fn plus(self, o: Flip) -> Flip? {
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

fn plainn(vs: list[V]) -> float {
    var acc = V(0.0, 0.0)
    for v in vs {
        acc = acc.plus(v)
        acc = acc.minus(v.times(0.5))
        acc = acc.neg()
        acc = acc.over(2.0)
    }
    return acc.x + acc.y
}

fn fused(a: V, b: V) -> float {
    let d = a.minus(b)
    let s = a.plus(b)
    let m = s.times(3.0)
    return d.x + s.y + m.x
}

fn main(args: list[str]) -> int {
    var vs: list[V] = []
    for i in 0..200 { vs.push(V(float(i), float(i % 7))) }
    var t0 = 0.0
    for _r in 0..30 { t0 = t0 + plainn(vs) }
    print(f"plain {t0} calls {calls.n}")
    calls.n = 0
    var total = 0.0
    for i in 0..3000 {
        let a = if i == 2500 { W(1.0, 2.0) } else { V(float(i), 1.0) }
        total = total + fused(a, V(2.0, float(i % 5)))
    }
    print(f"fused {total} calls {calls.n}")
    return 0
}
#: variants: plain deopt-stress jit-first-call
