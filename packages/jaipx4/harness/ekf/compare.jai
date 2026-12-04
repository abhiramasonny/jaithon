#: Score JaiPX4's EKF2 against PX4 recordings: `jaithon run compare.jai <dir> <name>... [-n updates]` replays
#: `<dir>/<name>.tape` and compares with `<dir>/<name>.out` (both written by `ekfref gen`).
from std.os import argv
from jaipx4.ekf_equiv import compare_tape

fn main() -> int {
    let args = argv()
    var limit = 0
    var names: list[str] = []
    var dir = ""
    var i = 1
    while i < args.len() {
        let a = args[i]
        if a == "-n" {
            limit = int(args[i + 1])
            i += 2
            continue
        }
        if a.ends_with(".jai") {
            i += 1
            continue
        }
        if dir == "" { dir = a } else { names.push(a) }
        i += 1
    }
    var failed = 0
    for name in names {
        let r = compare_tape(f"{dir}/{name}.tape", f"{dir}/{name}.out", limit)
        print(f"{name}: {r.text()}")
        if not r.exact() { failed += 1 }
    }
    print(f"tier {__prim__.tier_stats()}")
    return if failed == 0 { 0 } else { 1 }
}
