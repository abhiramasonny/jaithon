#: Score JaiPX4's flight mode manager with the manual tasks against PX4 recordings:
#: `jaithon run compare.jai <dir>` reads the `manual.txt` that `manualref gen <dir> <scale>` wrote.
from std.os import argv
from jaipx4.equiv import Report
from jaipx4.auto_equiv import compare_file

fn main() -> int {
    let args = argv()
    let dir = args[args.len() - 1]
    let report = Report()
    compare_file(f"{dir}/manual.txt", report)
    print(report.text())
    print(f"max error {report.max_err():.3e}")
    return if report.max_err() == 0.0 { 0 } else { 1 }
}
