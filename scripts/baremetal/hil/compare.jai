#: `jaithon run compare.jai <host.csv> <hil.csv>`: compare the host and HIL flights step by step (truth
#: trajectory and motor commands); exits 1 when they differ by more than the stated tolerance.
from std.io import read_file
from std.os import argv, exit
from std.math import fabs

const TOL_POS: float = 0.05

fn main() -> void {
    let args = argv()
    let a = read_file(args[1]).strip().split("\n")
    let b = read_file(args[2]).strip().split("\n")
    let n = min(a.len(), b.len())
    var identical = 0
    var max_pos = 0.0
    var max_motor = 0.0
    var first = -1
    for k in 1..n {
        if a[k] == b[k] {
            identical += 1
            continue
        }
        if first < 0 { first = k }
        let x = a[k].split(",")
        let y = b[k].split(",")
        for j in 1..4 { max_pos = max(max_pos, fabs(float(x[j]) - float(y[j]))) }
        for j in 7..11 { max_motor = max(max_motor, fabs(float(x[j]) - float(y[j]))) }
    }
    let steps = n - 1
    print(
        f"compare steps {steps} (host {a.len() - 1}, hil {b.len() - 1}) identical {identical} max position diff {max_pos:.6f} m max motor diff {max_motor:.6f}"
    )
    if first >= 0 {
        print(f"compare first difference at step {first}: host {a[first]} hil {b[first]}")
    }
    if a.len() != b.len() and max_pos <= TOL_POS {
        print("compare: runs have different lengths")
    }
    if max_pos > TOL_POS {
        print(f"compare: trajectories differ by more than {TOL_POS} m")
        exit(1)
    }
}
