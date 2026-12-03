#: Spawn latency: time from spawn() to the first instruction of the function, and a full spawn and join.
from std.isolate import spawn
from std.os import env_or

let LEVEL = env_or("BENCH_LEVEL", "hard")
let SCALE = if LEVEL == "easy" { 20 } elif LEVEL == "medium" { 4 } else { 1 }
let COUNT = 2_000 // SCALE

fn stamp() -> int { return __prim__.time_mono() }

fn main() -> int {
    var first: list[int] = []
    var whole: list[int] = []
    for _ in 0..COUNT {
        let start = __prim__.time_mono()
        let entered = spawn(stamp).join()
        whole.push(__prim__.time_mono() - start)
        first.push(entered - start)
    }
    first.sort()
    whole.sort()
    let n = first.len()
    print(
        f"spawn to first instruction us: p50 {first[n // 2] / 1000.0:.1f}  p99 {first[n * 99 // 100] / 1000.0:.1f}"
    )
    print(
        f"spawn and join us: p50 {whole[n // 2] / 1000.0:.1f}  p99 {whole[n * 99 // 100] / 1000.0:.1f}  ({n} spawns)"
    )
    return 0
}
