#: Time JaiPX4's compiled TECS update and NPFG guidance on the rows `fwref gen` wrote, the way `fwref bench` times
#: PX4: `jaithon run bench.jai -- <dir> <iterations>`, best of seven runs, with the checksums the C++ prints.
from std.io import read_lines
from std.os import argv
from std.time import monotonic_ns
from std.linalg import zeros32
from jaipx4.fwlib_equiv import tecs_apply_settings
import jaipx4.tecs as te
import jaipx4.npfg as ng

fn _numbers(line: str) -> list[float] {
    var out: list[float] = []
    for t in line[2:].split(" ") {
        if t != "" { out.push(float(t)) }
    }
    return out
}

fn main() -> int {
    let args = argv()
    let dir = args[args.len() - 2]
    let iterations = int(args[args.len() - 1])
    var settings: list[float] = []
    var stamps: list[int] = []
    var tecs_rows: list[list[float]] = []
    for line in read_lines(f"{dir}/bench_tecs.txt") {
        if line.starts_with("C ") { settings = _numbers(line) }
        if line.starts_with("R ") {
            let v = _numbers(line)
            stamps.push(int(v[0]))
            tecs_rows.push(v)
        }
    }
    var tecs_in = zeros32(15 * tecs_rows.len())
    for r in 0..tecs_rows.len() {
        for k in 0..15 { tecs_in[r * 15 + k] = tecs_rows[r][1 + k] }
    }
    let span = stamps[stamps.len() - 1] - stamps[0] + 20000
    var best_tecs = 1.0e30
    var tecs_sum = 0.0
    for _run in 0..7 {
        let t = te.Tecs()
        tecs_apply_settings(t, settings)
        t.enable_airspeed(true)
        t.set_detect_underspeed_enabled(true)
        let t0 = monotonic_ns()
        tecs_sum = te.tecs_run(t.f, t.i, t.b, tecs_in, stamps, span, iterations)
        best_tecs = min(best_tecs, float(monotonic_ns() - t0) / float(iterations))
    }
    var npfg_values: list[float] = []
    for line in read_lines(f"{dir}/bench_npfg.txt") {
        if line.starts_with("R ") {
            for v in _numbers(line) { npfg_values.push(v) }
        }
    }
    var npfg_in = zeros32(npfg_values.len())
    for k in 0..npfg_values.len() { npfg_in[k] = npfg_values[k] }
    var best_npfg = 1.0e30
    var npfg_sum = 0.0
    for _run in 0..7 {
        var f = ng.npfg_buffer()
        ng.npfg_configure(f, 12.0, 0.7, 0.5, 0.32, 1.5)
        ng.npfg_set_heading_gain(f, 0.7, 12.0)
        let b = [true, true]
        let t0 = monotonic_ns()
        npfg_sum = ng.npfg_run(f, b, npfg_in, iterations)
        best_npfg = min(best_npfg, float(monotonic_ns() - t0) / float(iterations))
    }
    print(f"tecs_ns {best_tecs:.2f} sum {tecs_sum:.9g}")
    print(f"npfg_ns {best_npfg:.2f} sum {npfg_sum:.9g}")
    print(f"tier fallbacks {__prim__.tier_stats()[1]}")
    return 0
}
