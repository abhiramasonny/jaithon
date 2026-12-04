#: Compiled code over class instances, lists of instances and int-keyed dicts, against the
#: interpreter: subclasses, dispatch, nulls, wrong classes and ints in float fields (which rerun
#: the call interpreted), aliasing, and constants imported from another module.
from params import RC_P, OFF, GAIN as G, ON
import params as pm
import params

let SPAN = 0.0045
let STEPS: float = 4

class Stream {
    pub var next: int
    pub var rate: float
    pub var live: bool
    pub var peer: Stream?

    pub fn init(self) {
        self.next = 1
        self.rate = 0.5
        self.live = true
        self.peer = null
    }

    pub fn bump(self, by: int) -> int {
        self.next += by
        return self.next
    }
}

class Fast extends Stream {
    pub var boost: float

    pub fn init(self) {
        super.init()
        self.boost = 2.0
    }

    pub fn bump(self, by: int) -> int {
        self.next += by * 2
        return self.next
    }
}

class Other {
    pub var next: int

    pub fn init(self) { self.next = 5 }
}

@compile
fn in_order(s: Stream, seq: int) -> bool {
    if seq != s.next { return false }
    s.next = seq + 1
    return true
}

@compile
fn route(streams: dict[int, Stream], key: int, seq: int) -> bool {
    let s = streams.get(key)
    if s == null { return false }
    return in_order(s, seq)
}

@compile
fn has(streams: dict[int, Stream], key: int) -> bool {
    return key in streams
}

@compile
fn count_of(counts: dict[int, int], key: int) -> int {
    return counts.get(key, -1) * 2
}

@compile
fn total(xs: list[Stream], by: int) -> int {
    var t = 0
    for s in xs { t += s.bump(by) }
    return t
}

@compile
fn rates(xs: list[Stream]) -> float {
    var r = 0.0
    for k in 0..xs.len() {
        let s = xs[k]
        r += s.rate
        if s.live { r += 1.0 }
    }
    return r
}

@compile
fn peer_next(s: Stream) -> int {
    let p = s.peer
    if p == null { return -1 }
    return p.next
}

@compile
fn link(a: Stream, b: Stream?) {
    a.peer = b
    a.live = b != null
}

@compile
fn swap_next(a: Stream, b: Stream) -> int {
    let t = a.next
    a.next = b.next + 1
    b.next = t + 10
    return a.next * 100 + b.next
}

class Guarded {
    pub var n: int

    pub fn init(self) { self.n = 1 }

    get double() -> int { return self.n * 2 }
}

@compile
fn guarded(g: Guarded) -> int {
    return g.n + 1
}

@compile
fn consts(xs: list[float], k: int) -> float {
    var acc = 0.0
    if ON { acc += G }
    acc += xs[RC_P] * float(k + OFF) + float(pm.BASE) * pm.GAIN
    acc += SPAN * STEPS + float(params.RC_P)
    return acc
}

fn show(label: str, f: fn() -> any) -> void {
    try {
        print(f"{label}: {f()}")
    } catch e {
        print(f"{label}: {e}")
    }
}

fn main() {
    var d: dict[int, Stream] = {}
    d[3] = Stream()
    d[4] = Fast()
    show("route", || route(d, 3, 1))
    show("route", || route(d, 3, 1))
    show("route", || route(d, 3, 2))
    show("route", || route(d, 9, 1))
    show("route fast", || route(d, 4, 1))
    show("has", || has(d, 4))
    show("has", || has(d, 5))
    let bad: any = d
    bad[7] = Other()
    show("route other", || route(d, 7, 5))
    var counts: dict[int, int] = {1: 10, 2: 20}
    show("count", || count_of(counts, 2))
    show("count", || count_of(counts, 3))
    let xs: list[Stream] = [Stream(), Fast(), Stream()]
    show("total", || total(xs, 3))
    show("total", || total(xs, 1))
    show("rates", || rates(xs))
    let q: any = xs[1]
    q.rate = 4
    show("rates int", || rates(xs))
    show("peer", || peer_next(xs[0]))
    link(xs[0], xs[2])
    show("peer", || peer_next(xs[0]))
    link(xs[2], null)
    show("live", || xs[2].live)
    show("live", || xs[0].live)
    let one = Stream()
    show("alias", || swap_next(one, one))
    show("alias", || swap_next(xs[0], xs[2]))
    show("guarded", || guarded(Guarded()))
    show("consts", || consts([1.0, 2.0, 3.0, 4.0], 2))
    let st = __prim__.tier_stats()
    print(st[0] - st[1], st[1])
}
