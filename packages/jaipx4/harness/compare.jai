#: Score JaiPX4 against PX4 recordings: `jaithon run compare.jai <dir>` reads the files
#: `px4ref gen <dir>` wrote and prints one line per module.
from std.os import argv
from jaipx4.equiv import Report, compare_file

fn main() -> int {
    let args = argv()
    let dir = args[args.len() - 1]
    let report = Report()
    for name in ["filters", "alloc", "inner", "attitude", "outer"] {
        compare_file(f"{dir}/{name}.txt", report)
    }
    print(report.text())
    print(f"max error {report.max_err():.3e}")
    return if report.max_err() < 1e-5 { 0 } else { 1 }
}
