#: Values whose kind the compiled tier cannot name ride through it boxed:
#: mixed-kind results, generic field, index and operator paths, type guards
#: that refine them back to a kind, and objects held across collecting calls.
class Cell {
    pub var v: any
    fn init(self, v: any) {
        self.v = v
    }
    pub fn get(self) -> any {
        return self.v
    }
}

class Pair {
    pub var a: int
    pub var b: int
    fn init(self, a: int, b: int) {
        self.a = a
        self.b = b
    }
    pub fn sum(self) -> int {
        return self.a + self.b
    }
}

class Holder {
    pub var item: any
    pub var count: int
    fn init(self) {
        self.item = null
        self.count = 0
    }
}

class Leaf {
    pub var w: int
    fn init(self, w: int) {
        self.w = w
    }
}

fn pick(i: int) -> any {
    if i % 4 == 0 {
        return i
    }
    if i % 4 == 1 {
        return 2.5
    }
    if i % 4 == 2 {
        return "x"
    }
    return null
}

fn source(i: int) -> any {
    if i % 5 == 0 {
        return [i, i + 1, i + 2]
    }
    if i % 5 == 1 {
        return {"k": i}
    }
    if i % 5 == 2 {
        return Leaf(i)
    }
    if i % 5 == 3 {
        return f"str{i}"
    }
    return i
}

fn typed(c: Cell) -> int {
    let x: int = c.get()
    return x + 1
}

fn floaty(c: Cell) -> float {
    let x: float = c.get()
    return x * 2.0
}

fn builds(c: Cell, n: int) -> int {
    var t = 0
    var i = 0
    while i < n {
        let p = Pair(c.get(), i)
        t = t + p.sum()
        i = i + 1
    }
    return t
}

fn pressure(c: Cell, n: int) -> int {
    var i = 0
    var hits = 0
    while i < n {
        let held = c.get()
        var k = 0
        var trash = []
        while k < 40 {
            trash.push(f"{k}")
            k = k + 1
        }
        let again = c.get()
        if held == again {
            hits = hits + 1
        }
        if len(held) == 3 {
            hits = hits + 1
        }
        i = i + 1
    }
    return hits
}

fn sorter(c: Cell, n: int) -> int {
    var i = 0
    var lt = 0
    while i < n {
        let v = c.get()
        if v < i {
            lt = lt + 1
        }
        if not (v >= i) {
            lt = lt + 1
        }
        i = i + 1
    }
    return lt
}

fn mix(n: int) -> int {
    var i = 0
    var nulls = 0
    var ints = 0
    while i < n {
        let v = pick(i)
        if v == null {
            nulls = nulls + 1
        } else if v == i {
            ints = ints + 1
        }
        i = i + 1
    }
    return nulls * 1000 + ints
}

fn store(h: Holder, n: int) -> int {
    var i = 0
    while i < n {
        h.item = source(i)
        h.count = h.count + 1
        i = i + 1
    }
    return h.count
}

fn probe(n: int) -> int {
    var i = 0
    var acc = 0
    while i < n {
        let v = source(i)
        if i % 5 == 0 {
            acc = acc + v[1]
        }
        if i % 5 == 1 {
            if "k" in v {
                acc = acc + v["k"]
            }
        }
        if i % 5 == 2 {
            acc = acc + v.w
        }
        if i % 5 == 3 {
            if "str" in v {
                acc = acc + 1
            }
        }
        i = i + 1
    }
    return acc
}

fn latch(n: int) -> int {
    var last: any = null
    var i = 0
    var changes = 0
    while i < n {
        if last != null {
            changes = changes + 1
        }
        last = source(i)
        i = i + 1
    }
    return changes
}

fn lookup(d: any, k: any) -> any {
    return d[k]
}

fn halves(v: any) -> float {
    let k: int = v
    return k * 0.25
}

fn widen(n: int) -> float {
    var t = 0.0
    var i = 0
    while i < n {
        let f: float = pick(i * 4 + (i % 2))
        t = t + f
        i = i + 1
    }
    return t
}

let ci = Cell(7)
let cf = Cell(1.25)
let cs = Cell("abc")
let cl = Cell([1, 2, 3])
var t = 0
var j = 0
while j < 1500 {
    t = t + typed(ci)
    j = j + 1
}
print(t)
var ft = 0.0
j = 0
while j < 1500 {
    ft = ft + floaty(cf) + floaty(ci)
    j = j + 1
}
print(ft)
print(builds(ci, 2000))
print(pressure(cs, 1500))
print(pressure(cl, 1500))
print(sorter(ci, 2000))
print(sorter(cf, 2000))
print(mix(6000))
let h = Holder()
print(store(h, 3000))
print(h.item)
print(probe(3000))
print(latch(3000))
var s = 0
j = 0
let d = {"a": 1, "b": 2}
let l = [10, 20, 30]
while j < 2000 {
    s = s + lookup(d, "a") + lookup(l, 2)
    j = j + 1
}
print(s)
var z = 0.0
j = 0
while j < 2000 {
    z = z + halves(j)
    j = j + 1
}
print(z)
print(widen(3000))
try {
    print(typed(cs))
} catch e {
    print("not an int")
}
try {
    print(sorter(cs, 2000))
} catch e {
    print("not comparable")
}
try {
    print(lookup(d, "zz"))
} catch e {
    print("missing key")
}

fn shape(i: int) -> any {
    if i % 4 == 0 {
        return [i, f"n{i}"]
    }
    if i % 4 == 1 {
        return f"s{i}"
    }
    if i % 4 == 2 {
        return Leaf(i)
    }
    return i
}

fn work(i: int) -> any {
    let v = shape(i)
    var junk = [i, i]
    junk.push(f"{i}")
    junk.push([i])
    let w = Leaf(i)
    if v == i {
        return w
    }
    return v
}

fn measure(i: int) -> int {
    let r = work(i)
    if r == null {
        return 0
    }
    let other = shape(i + 1)
    var extra = []
    extra.push(f"{i}{i}")
    if other == r {
        return 1
    }
    return len(extra)
}

var wtotal = 0
var wtexts = 0
j = 0
while j < 4000 {
    let r = work(j)
    if j % 4 == 1 {
        wtexts = wtexts + len(r)
    }
    if j % 4 >= 2 {
        wtotal = wtotal + r.w
    }
    wtotal = wtotal + measure(j)
    j = j + 1
}
print(wtotal)
print(wtexts)

fn decs(n: int) -> int {
    var acc = 0
    var i = 0
    while i < n {
        let v = pick(i * 4)
        acc = acc + (v - 1) + (v * 3) + (v + 2)
        i = i + 1
    }
    return acc
}

print(decs(3000))
