#: variants: plain deopt-stress jit-first-call
#: Instances whose class the compiled tier lost at a join, re-pinned at the consumer.
#:
#: An if, match or `??` that hands different classes down its arms leaves the
#: stack entry with no class. A consumer that needs one (a type guard, a local
#: that held one class, a method call, a slot-indexed field read, an operator
#: method) checks the class at run time and takes the fast path for the class
#: it saw, and deoptimises for any other. Each loop below gives that check a
#: class it was not compiled for: once, from some iteration on for good, every
#: other iteration, or as the only class the first compile saw. A guard on a
#: base class or a trait must accept a subclass, and three classes through one
#: join must each reach their own method.

trait Tagged {
    fn tag(self) -> int
}

class V: Tagged {
    pub var x: float

    fn init(self, x: float) { self.x = x }

    pub fn tag(self) -> int { return 1 }

    pub fn grow(self, k: float) -> V { return V(self.x + k) }

    fn __add__(self, o: V) -> V { return V(self.x + o.x) }
}

class W extends V {
    pub fn tag(self) -> int { return 100 }

    pub fn grow(self, k: float) -> V { return V(self.x * k) }

    fn __add__(self, o: V) -> V { return V(self.x * 10.0 + o.x) }
}

class X extends V {
    pub var pad: int

    fn init(self, x: float) {
        self.pad = 3
        self.x = x * 2.0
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
        self.a = a * 3
    }
}

fn typed(a: V, b: V) -> float { return a.x + b.x }

fn untyped(a, b) -> float { return a.x - b.x }

fn viaTrait(t: Tagged) -> int { return t.tag() }

fn pick3(i: int) -> V {
    let r = i % 3
    if r == 0 { return V(1.0) }
    if r == 1 { return W(1.0) }
    return X(1.0)
}

fn caseOnce() -> float {
    var t1 = 0.0
    for i in 0..9000 {
        let a = if i == 7800 { W(2.0) } else { V(1.0) }
        t1 = t1 + typed(a, V(0.5))
    }
    return t1
}

fn caseForGood() -> float {
    var t2 = 0.0
    for i in 0..9000 {
        let a = if i >= 6000 { W(2.0) } else { V(1.0) }
        t2 = t2 + typed(a, V(0.5))
    }
    return t2
}

fn caseAlternate() -> int {
    var t3 = 0
    for i in 0..9000 {
        let a = if i % 2 == 0 { W(2.0) } else { V(1.0) }
        t3 = t3 + a.tag()
    }
    return t3
}

fn caseThree() -> float {
    var t4 = 0.0
    for i in 0..9000 {
        let a = if i % 3 == 0 { W(2.0) } else { if i % 3 == 1 { X(1.0) } else { V(1.0) } }
        t4 = t4 + typed(a, V(1.0)) + a.grow(1.0).x
    }
    return t4
}

fn caseTrait() -> int {
    var t5 = 0
    for i in 0..9000 {
        let a = if i == 5100 { X(1.0) } else { W(1.0) }
        t5 = t5 + viaTrait(a)
    }
    return t5
}

fn caseField() -> int {
    var t6 = 0
    for i in 0..9000 {
        let p = if i == 7500 { Q(i) } else { P(i) }
        t6 = t6 + p.a
    }
    return t6
}

fn caseOperator() -> float {
    var t7 = 0.0
    for i in 0..9000 {
        let a = if i == 7200 { W(1.0) } else { V(1.0) }
        let s = a + V(2.0)
        t7 = t7 + s.x
    }
    return t7
}

fn caseUntyped() -> float {
    var t8 = 0.0
    for i in 0..9000 {
        let a = if i == 6900 { W(3.0) } else { V(1.0) }
        t8 = t8 + untyped(a, V(0.25))
    }
    return t8
}

fn caseNullable() -> int {
    var t9 = 0
    for i in 0..9000 {
        let m: V? = if i % 500 == 0 { null } else { if i == 8700 { W(1.0) } else { V(1.0) } }
        let a = m ?? X(1.0)
        t9 = t9 + a.tag()
    }
    return t9
}

fn caseReturned() -> float {
    var t10 = 0.0
    for i in 0..9000 {
        t10 = t10 + typed(pick3(i), V(1.0)) + float(pick3(i + 1).tag())
    }
    return t10
}

fn caseRareFirst() -> float {
    var t11 = 0.0
    for i in 0..9000 {
        let a = if i < 5 { W(4.0) } else { V(1.0) }
        t11 = t11 + a.grow(2.0).x
    }
    return t11
}

fn main(args: list[str]) -> int {
    print(f"once {caseOnce()}")
    print(f"for-good {caseForGood()}")
    print(f"alternate {caseAlternate()}")
    print(f"three {caseThree()}")
    print(f"trait {caseTrait()}")
    print(f"field {caseField()}")
    print(f"operator {caseOperator()}")
    print(f"untyped {caseUntyped()}")
    print(f"nullable {caseNullable()}")
    print(f"returned {caseReturned()}")
    print(f"rare-first {caseRareFirst()}")
    return 0
}
