#: Instances of different classes meeting where branches join, then dispatched.
#:
#: The compiled tier pins the class of each instance on its operand stack. When
#: an if, match or `??` hands one class down one arm and another class down the
#: other, the pin of one arm must not survive the join: a direct call, an
#: inlined method or a slot-indexed field read trusting it would run the base
#: method or read the wrong slot. Arms that push two different locals must not
#: leave the join believing the value is still one of them, or a list header
#: hoisted for that local is read for the other. The rest reach the calls via a
#: parameter, a field, a list element and a local that changes class mid-loop,
#: where a guard on the slot must catch the new class.

class V {
    pub var x: float

    fn init(self, x: float) { self.x = x }

    pub fn plus(self, o: V) -> V { return V(self.x + o.x) }

    pub fn tag(self) -> int { return 1 }

    pub fn base(self) -> int { return 7 }

    fn __add__(self, o: V) -> V { return V(self.x + o.x) }
}

class W extends V {
    pub fn plus(self, o: V) -> V { return V(self.x * 1000.0) }

    pub fn tag(self) -> int { return 100 }

    fn __add__(self, o: V) -> V { return V(self.x * 77.0) }
}

class Wide extends V {
    pub var pad: int
    pub var y: float

    fn init(self, x: float) {
        self.x = x
        self.pad = 5
        self.y = x * 3.0
    }

    pub fn tag(self) -> int { return 10000 }
}

class P {
    pub var a: int

    fn init(self, a: int) { self.a = a }
}

class Q {
    pub var b: float
    pub var a: int

    fn init(self, a: int) {
        self.b = 0.5
        self.a = a * 2
    }
}

class Box {
    pub var v: V

    fn init(self, v: V) { self.v = v }
}

fn plainn(vs: list[V]) -> float {
    var acc = V(0.0)
    for v in vs { acc = acc.plus(v) }
    return acc.x
}

fn fused(a: V, b: V) -> float {
    let s = a.plus(b)
    return s.x
}

fn added(a: V, b: V) -> float {
    let s = a + b
    return s.x
}

fn tagOf(a: V) -> int { return a.tag() + a.base() }

fn pick(a: V, b: V, c: bool) -> int {
    return (if c { a } else { b }).tag()
}

fn pickx(a: V, b: V, c: bool) -> float {
    return (if c { a } else { b }).x
}

fn pickAt(xs: list[int], ys: list[int], c: bool, i: int) -> int {
    return (if c { xs } else { ys })[i]
}

fn localIndex(xs: list[int], ys: list[int]) -> int {
    var t = 0
    for i in 0..5000 {
        let l = if i % 1000 == 999 { ys } else { xs }
        t = t + l[i % 2] + (if i % 1000 == 998 { ys } else { xs })[1]
    }
    return t
}

fn localRecv(a: V, b: V) -> int {
    var t = 0
    for i in 0..5000 {
        t = t + (if i % 1000 == 999 { b } else { a }).tag()
    }
    return t
}

fn make(i: int) -> V {
    if i == 2900 { return W(1.0) }
    return V(1.0)
}

fn main(args: list[str]) -> int {
    var vs: list[V] = []
    for i in 0..200 { vs.push(V(float(i))) }
    var t0 = 0.0
    for _r in 0..30 { t0 = t0 + plainn(vs) }
    print(f"plain {t0}")

    var t1 = 0.0
    for i in 0..3000 {
        let a = if i == 2500 { W(1.0) } else { V(1.0) }
        t1 = t1 + fused(a, V(2.0))
    }
    print(f"let-if {t1}")

    var t2 = 0.0
    for i in 0..3000 {
        t2 = t2 + fused(if i == 2600 { W(1.0) } else { V(1.0) }, V(2.0))
    }
    print(f"arg-if {t2}")

    var t3 = 0
    for i in 0..3000 {
        t3 = t3 + (if i % 1000 == 999 { W(1.0) } else { V(1.0) }).tag()
    }
    print(f"recv-if {t3}")

    var t4 = 0
    for i in 0..3000 {
        let a = match i % 1500 {
            1499 => W(1.0),
            1498 => Wide(1.0),
            _ => V(1.0),
        }
        t4 = t4 + tagOf(a)
    }
    print(f"match {t4}")

    var t5 = 0
    for i in 0..3000 {
        let a = if i < 2000 { V(1.0) } else { if i == 2999 { Wide(2.0) } else { V(3.0) } }
        t5 = t5 + a.tag()
    }
    print(f"nested {t5}")

    var t6 = 0
    for i in 0..3000 {
        let p = if i == 2700 { Q(i) } else { P(i) }
        t6 = t6 + p.a
    }
    print(f"layout {t6}")

    var t7 = 0
    for i in 0..3000 {
        let mv: V? = if i == 2800 { null } else { V(1.0) }
        let a = mv ?? W(1.0)
        t7 = t7 + a.tag()
    }
    print(f"coalesce {t7}")

    var t8 = 0
    var bx = Box(V(1.0))
    for i in 0..3000 {
        if i == 2900 { bx.v = W(1.0) }
        t8 = t8 + bx.v.tag()
    }
    print(f"field {t8}")

    var t9 = 0
    var mixed: list[V] = []
    for i in 0..3000 { mixed.push(if i >= 2950 { Wide(1.0) } else { V(1.0) }) }
    for m in mixed { t9 = t9 + m.tag() + tagOf(m) }
    print(f"list {t9}")

    var t10 = 0
    var cur: V = V(1.0)
    for i in 0..3000 {
        if i == 1500 { cur = W(1.0) }
        if i == 2500 { cur = Wide(1.0) }
        t10 = t10 + tagOf(cur)
    }
    print(f"switch {t10}")

    var t11 = 0.0
    for i in 0..3000 {
        let k = if i == 2950 { W } else { V }
        t11 = t11 + fused(k(1.0), V(2.0))
    }
    print(f"class-if {t11}")

    var t12 = 0.0
    for i in 0..3000 {
        t12 = t12 + fused(make(i), V(2.0))
    }
    print(f"returned {t12}")

    var t13 = 0.0
    for i in 0..3000 {
        let a = if i == 2400 { W(1.0) } else { V(1.0) }
        t13 = t13 + added(a, V(2.0))
    }
    print(f"operator {t13}")

    var t14 = 0
    for i in 0..3000 {
        let a = if i == 2200 { W(1.0) } else { V(1.0) }
        t14 = t14 + a.base()
    }
    print(f"inherited {t14}")

    let v = V(1.0)
    let w = W(2.0)
    let v5 = V(5.0)
    var t15 = 0
    for i in 0..5000 { t15 = t15 + pick(v, w, i % 1000 != 999) }
    for i in 0..5000 { t15 = t15 + pick(v, w, i % 1000 == 999) }
    print(f"pick {t15}")

    var t16 = 0.0
    for i in 0..5000 { t16 = t16 + pickx(v, v5, i % 1000 != 999) }
    for i in 0..5000 { t16 = t16 + pickx(v, v5, i % 1000 == 999) }
    print(f"pick-field {t16}")

    let xs = [1, 2, 3, 4, 5, 6, 7, 8]
    let ys = [10, 20]
    var t17 = 0
    for i in 0..5000 { t17 = t17 + pickAt(xs, ys, i % 1000 != 999, i % 2) }
    print(f"pick-index {t17}")

    print(f"local-index {localIndex(xs, ys)}")
    print(f"local-recv {localRecv(v, w)}")
    return 0
}
#: variants: plain deopt-stress jit-first-call
