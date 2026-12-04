#: Score JaiPX4's motion planning, takeoff, geo and auto task against PX4 recordings:
#: `jaithon run compare.jai <dir>` reads the files `autoref gen <dir>` wrote.
from std.os import argv
from jaipx4.equiv import Report
from jaipx4.auto_equiv import compare_file

fn main() -> int {
    let args = argv()
    let dir = args[args.len() - 1]
    let report = Report()
    for name in ["vs", "hs", "ps", "takeoff", "geo", "auto"] {
        compare_file(f"{dir}/{name}.txt", report)
    }
    print(report.text())
    print(f"max error {report.max_err():.3e}")
    return if report.max_err() == 0.0 { 0 } else { 1 }
}
