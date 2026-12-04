#: A 1 kHz control loop in a REALTIME isolate with a 50 us GC pause budget while four isolates churn the heap.
#: Prints period jitter, per-tick work time and the loop's GC pauses; CONTROL_SECONDS overrides the length (30 s at the hard level).
from std.isolate import spawn_with, Priority, Atomic
from std.os import env_or
from std.time import Rate, monotonic_ns
import std.gc as gc

let LEVEL = env_or("BENCH_LEVEL", "hard")
let SECONDS = int(env_or("CONTROL_SECONDS", if LEVEL == "easy" {
    "1"
} elif LEVEL == "medium" {
    "5"
} else {
    "30"
}))
let BUDGET_US = int(env_or("CONTROL_BUDGET_US", "50"))
let CHURNERS = int(env_or("CONTROL_CHURNERS", "4"))
let WARMUP = 1000

class Tree {
    pub var left: Tree?
    pub var right: Tree?

    fn init(self, left: Tree?, right: Tree?) {
        self.left = left
        self.right = right
    }
}

fn grow(depth: int) -> Tree? {
    if depth == 0 { return null }
    return Tree(grow(depth - 1), grow(depth - 1))
}

fn size(t: Tree?) -> int {
    if t == null { return 0 }
    let n: Tree = t
    return 1 + size(n.left) + size(n.right)
}

fn churn(stop: Atomic) -> int {
    var built = 0
    var keep: list[Tree?] = []
    while stop.load() == 0 {
        let t = grow(14)
        built += size(t)
        keep.push(t)
        if keep.len() > 4 { keep.remove_at(0) }
    }
    return built
}

class Sample {
    pub let at: int
    pub let x: float
    pub let u: float

    fn init(self, at: int, x: float, u: float) {
        self.at = at
        self.x = x
        self.u = u
    }
}

class Joint {
    pub var angle: float
    pub var history: list[float]

    fn init(self, angle: float) {
        self.angle = angle
        self.history = [angle, angle, angle, angle]
    }
}

fn pct(sorted: list[int], p: float) -> float {
    let i = int(p * (sorted.len() - 1))
    return sorted[i] / 1000.0
}

fn control(seconds: int, budget_us: int) -> list[float] {
    gc.pause_budget(budget_us)
    var model: list[Joint] = []
    for i in 0..20000 { model.push(Joint(i * 0.001)) }
    var ring: list[any] = [null] * 512
    let ticks = seconds * 1000 + WARMUP
    var periods: list[int] = [0] * ticks
    var works: list[int] = [0] * ticks
    let rate = Rate(1000.0)
    var prev = monotonic_ns()
    var x = 0.0
    var v = 0.0
    var integral = 0.0
    for i in 0..ticks {
        rate.sleep()
        let now = monotonic_ns()
        periods[i] = now - prev
        prev = now
        let target = if i // 500 % 2 == 0 { 1.0 } else { -1.0 }
        let err = target - x
        integral += err * 0.001
        let u = 40.0 * err + 2.0 * integral - 6.0 * v
        v += (u - 3.0 * x) * 0.001
        x += v * 0.001
        let j = model[i % 20000]
        j.angle = x
        j.history = [x, v, u, err]
        for k in 0..32 { ring[(i * 32 + k) % 512] = Sample(now, x, u + k) }
        works[i] = monotonic_ns() - now
    }
    var jitter: list[int] = []
    for i in WARMUP..ticks {
        let d = periods[i] - 1000000
        jitter.push(if d < 0 { -d } else { d })
    }
    jitter.sort()
    var work: list[int] = works[WARMUP:]
    work.sort()
    let s = gc.stats()
    return [
        pct(jitter, 0.5),
        pct(jitter, 0.99),
        pct(jitter, 0.999),
        jitter[jitter.len() - 1] / 1000.0,
        s.max_pause_us,
        s.p99_pause_us,
        s.collections * 1.0,
        s.incremental * 1.0,
        s.pauses * 1.0,
        s.overruns * 1.0,
        rate.missed() * 1.0,
        x,
        pct(work, 0.5),
        pct(work, 0.99),
        pct(work, 0.999),
        work[work.len() - 1] / 1000.0,
        s.max_pause_cpu_us,
    ]
}

fn main() -> int {
    let stop = Atomic(0)
    var churners: list[any] = []
    for c in 0..CHURNERS { churners.push(spawn_with(churn, [stop], name: f"churn-{c}")) }
    let rt = spawn_with(control, [SECONDS, BUDGET_US], name: "control", priority: Priority.REALTIME)
    let r: list[float] = rt.join()
    stop.store(1)
    var built = 0
    for w in churners { built += w.join() }
    print(
        f"control loop: {SECONDS} s at 1 kHz, budget {BUDGET_US} us, {CHURNERS} churners ({built} nodes built)"
    )
    print(f"period jitter us: p50 {r[0]:.2f}  p99 {r[1]:.2f}  p99.9 {r[2]:.2f}  max {r[3]:.2f}")
    print(f"tick work us: p50 {r[12]:.2f}  p99 {r[13]:.2f}  p99.9 {r[14]:.2f}  max {r[15]:.2f}")
    print(
        f"gc pauses us: max {r[4]:.1f} (cpu {r[16]:.1f})  p99 {r[5]:.1f}  collections {int(r[6])}  incremental {int(r[7])}  pauses {int(r[8])}  overruns {int(r[9])}"
    )
    print(f"missed ticks {int(r[10])}")
    return 0
}
