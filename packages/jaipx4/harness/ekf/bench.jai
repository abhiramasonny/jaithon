#: Time JaiPX4's EKF2 on recorded tapes: `jaithon run bench.jai -- <tape>... [-r reps]` prints the best
#: nanoseconds per IMU sample over `reps` fresh replays (prediction, fusion and output predictor).
from std.os import argv
from std.time.precise import monotonic_ns
from jaipx4.estimator import Estimator
from jaipx4.ekf_equiv import load_tape
import jaipx4.ekf as ekf

fn main() -> void {
    let args = argv()
    var reps = 5
    var tapes: list[str] = []
    var i = 1
    while i < args.len() {
        if args[i] == "-r" {
            reps = int(args[i + 1])
            i += 2
            continue
        }
        if not args[i].ends_with(".jai") { tapes.push(args[i]) }
        i += 1
    }
    for tape in tapes {
        var best = 1.0e30
        var imu = 0
        var ran = 0
        var check = 0.0
        for r in 0..reps {
            let e = Estimator()
            let (count, nimu) = load_tape(e, tape)
            imu = nimu
            let t0 = monotonic_ns()
            ran = ekf.ekf_run_tape(e.f, e.d, e.n, e.b, count)
            let t1 = monotonic_ns()
            best = min(best, float(t1 - t0))
            check = check + e.f[ekf.S_VEL] + e.f[ekf.F_P + 5 * 25]
        }
        print(
            f"{tape}: imu_samples {imu} updates {ran} best_ns_per_imu {best / float(imu):.1f} check {check:.9g}"
        )
    }
    print(f"tier {__prim__.tier_stats()}")
}
