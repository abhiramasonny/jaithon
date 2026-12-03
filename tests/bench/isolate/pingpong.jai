#: Channel round trip between two isolates: mean, p50, p99 and p99.9 in microseconds.
from std.isolate import spawn, Channel
from std.os import env_or

let LEVEL = env_or("BENCH_LEVEL", "hard")
let SCALE = if LEVEL == "easy" { 100 } elif LEVEL == "medium" { 10 } else { 1 }
let ROUNDS = 100_000 // SCALE

fn pong(inbox: Channel[int], outbox: Channel[int]) -> int {
    var n = 0
    for v in inbox {
        outbox.send(v + 1)
        n += 1
    }
    return n
}

fn main() -> int {
    let inbox = Channel[int](capacity: 1)
    let outbox = Channel[int](capacity: 1)
    let worker = spawn(pong, inbox, outbox)
    for i in 0..1000 {
        inbox.send(i)
        outbox.recv()
    }
    var samples: list[int] = []
    let began = __prim__.time_mono()
    for i in 0..ROUNDS {
        let start = __prim__.time_mono()
        inbox.send(i)
        outbox.recv()
        samples.push(__prim__.time_mono() - start)
    }
    let mean = (__prim__.time_mono() - began) / 1000.0 / ROUNDS
    inbox.close()
    worker.join()
    samples.sort()
    let n = samples.len()
    let p50 = samples[n // 2] / 1000.0
    let p99 = samples[n * 99 // 100] / 1000.0
    let p999 = samples[n * 999 // 1000] / 1000.0
    print(
        f"round trip us: mean {mean:.2f}  p50 {p50:.2f}  p99 {p99:.2f}  p99.9 {p999:.2f}  ({n} rounds, 1 us clock)"
    )
    return 0
}
