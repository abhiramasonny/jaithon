#: Parallel scaling: the same float loop in 1, 2, 4, 8 and 12 isolates at once.
from std.isolate import spawn
from std.os import env_or

let LEVEL = env_or("BENCH_LEVEL", "hard")
let SCALE = if LEVEL == "easy" { 40 } elif LEVEL == "medium" { 4 } else { 1 }
let ITERS = 200_000_000 // SCALE

fn burn(iters: int) -> float {
    var x = 0.0
    var i = 0
    while i < iters {
        x = x * 0.999999 + 1.0
        i += 1
    }
    return x
}

fn run(count: int) -> float {
    let start = __prim__.time_mono()
    let workers = [spawn(burn, ITERS) for _ in 0..count]
    for w in workers { w.join() }
    return (__prim__.time_mono() - start) / 1e9
}

fn main() -> int {
    let single = run(1)
    print(f"isolates  seconds  speedup")
    for count in [1, 2, 4, 8, 12] {
        let t = if count == 1 { single } else { run(count) }
        let speedup = single * count / t
        print(f"{count}  {t:.3f}  {speedup:.2f}")
    }
    return 0
}
