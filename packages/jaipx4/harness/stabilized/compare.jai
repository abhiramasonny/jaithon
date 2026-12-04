#: Score JaiPX4's stabilized setpoint path and acro mapping against a `stabref` recording:
#: `jaithon run compare.jai -- <file>`.
from std.os import argv
from jaipx4.equiv import Report
from jaipx4.stabilized_equiv import compare_file

fn main() -> int {
    let args = argv()
    let report = Report()
    compare_file(args[args.len() - 1], report)
    print(report.text())
    print(f"max error {report.max_err():.3e}")
    return if report.max_err() == 0.0 { 0 } else { 1 }
}
