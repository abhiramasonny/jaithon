#: Time JaiPX4's compiled inner and outer loops on the rows `px4ref gen` recorded, the way
#: `px4ref bench` times PX4: `jaithon run bench.jai <dir> <iterations>`, best of seven runs.
from std.io import read_lines
from std.os import argv
from std.time import monotonic_ns
from std.linalg import zeros32
from jaipx4.params import x500
import jaipx4.inner as inner
import jaipx4.outer as outer
import jaipx4.loops as loops

fn _first_segment(path: str, inputs: int) -> list[list[float]] {
    var rows: list[list[float]] = []
    for line in read_lines(path) {
        if line.starts_with("S ") and rows.len() > 0 { break }
        if not line.starts_with("R ") { continue }
        var row: list[float] = []
        for t in line[2:].split(" ") {
            if row.len() == inputs { break }
            if t != "" { row.push(float(t)) }
        }
        rows.push(row)
    }
    return rows
}

fn main() -> int {
    let args = argv()
    let dir = args[args.len() - 2]
    let iterations = int(args[args.len() - 1])
    let p = x500()

    var stamps: list[int] = []
    var in_values: list[float] = []
    for row in _first_segment(f"{dir}/inner.txt", 12) {
        stamps.push(int(row[0]))
        for j in 3..12 { in_values.push(row[j]) }
    }
    let gy = loops.gyro_buffer(p, 250.0)
    let rc = loops.rate_buffer(p)
    let (ca, iv, bv) = loops.allocator_state(p)
    var io = zeros32(inner.IO_SIZE)
    var best_inner = 1.0e30
    var inner_sum = 0.0
    for _run in 0..7 {
        let t0 = monotonic_ns()
        inner_sum = inner.inner_run(gy, rc, ca, iv, bv, io, in_values, stamps, iterations)
        best_inner = min(best_inner, float(monotonic_ns() - t0) / float(iterations))
    }

    var out_values: list[float] = []
    var rows = 0
    for row in _first_segment(f"{dir}/outer.txt", 27) {
        for v in row { out_values.push(v) }
        rows += 1
    }
    let pc = loops.position_buffer(p)
    let ac = loops.attitude_buffer(p)
    var ob: list[bool] = [false] * outer.OB_SIZE
    ob[outer.OB_DECOUPLE] = p.get_int("MPC_ACC_DECOUPLE") != 0
    var oo = zeros32(outer.OO_SIZE)
    var best_outer = 1.0e30
    var outer_sum = 0.0
    for _run in 0..7 {
        let t0 = monotonic_ns()
        outer_sum = outer.outer_run(pc, ac, ob, oo, out_values, rows, iterations)
        best_outer = min(best_outer, float(monotonic_ns() - t0) / float(iterations))
    }
    print(f"inner_ns {best_inner:.2f} sum {inner_sum:.9g}")
    print(f"outer_ns {best_outer:.2f} sum {outer_sum:.9g}")
    return 0
}
