#: Batched x500 throughput: world steps per second on the GPU for each world count, best of `reps` timed runs of
#: `launches` launches of `per` steps each. Run: ./jaithon run packages/jaizebo/tools/bench_batch.jai [reps]
import std.os as os
from std.gpu import GPU
from std.time.precise import monotonic_ns
from jaizebo.batch import X500Batch

let args = os.argv()
let reps = if args.len() > 1 { int(args[1]) } else { 5 }
for n in [1024, 4096, 16384, 65536] {
    let b = X500Batch(n, device: GPU)
    for w in 0..n {
        for i in 0..4 { b.cmd[4 * w + i] = 760.0 + 5.0 * float((w + i) % 7) }
    }
    b.step(10).wait()
    for (per, launches) in [(1, 200), (25, 20)] {
        var best = 1e30
        for _r in 0..reps {
            let t = monotonic_ns()
            for _k in 0..launches { b.step(per) }
            b.wait()
            best = min(best, float(monotonic_ns() - t) / 1e9)
        }
        let steps = float(n * per * launches)
        print(
            f"{n:6d} worlds, {per:2d} steps per launch: {steps / best / 1e6:8.2f} M world-steps/s, {best / float(launches) * 1e6:8.1f} us per launch"
        )
    }
}
