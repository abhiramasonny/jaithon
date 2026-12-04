#: Score JaiPX4's fixed-wing library and controllers against PX4 recordings:
#: `jaithon run compare.jai -- [--by-scenario] <dir>` reads the files `fwref gen <dir>` (tecs, npfg, perf),
#: `fwctl gen <dir>` (frate, fatt) and `fwlat gen <dir>` (flat) wrote, whichever are there.
from std.os import argv
from std.io import Path
from jaipx4.equiv import Report
from jaipx4.fwlib_equiv import compare_file

fn main() -> int {
    let args = argv()
    let dir = args[args.len() - 1]
    let by_scenario = "--by-scenario" in args
    let report = Report()
    for name in ["tecs", "tecs_parts", "npfg", "perf", "frate", "fatt", "flat"] {
        if Path(f"{dir}/{name}.txt").exists() {
            compare_file(f"{dir}/{name}.txt", report, by_scenario)
        }
    }
    print(report.text())
    print(f"max error {report.max_err():.3e}")
    print(f"tier fallbacks {__prim__.tier_stats()[1]}")
    return if report.max_err() == 0.0 { 0 } else { 1 }
}
