#: Scores event files from `ldref gen` / `ldref run` against JaiPX4: `jaithon run compare.jai -- <file>...`.
from std.os import argv
from jaipx4.landhte_equiv import replay_file, Score

fn _show(name: str, s: Score) -> void {
    if s.count == 0 { return }
    print(f"  {name}: {s.exact}/{s.count} exact, max error {s.max_err}")
    if s.first != "" { print(f"    first difference {s.first}") }
}

fn main() -> int {
    let args = argv()
    var bad = 0
    for i in 1..args.len() {
        let r = replay_file(args[i])
        print(f"{args[i]} ({r.lines} lines)")
        _show("land detector", r.land)
        _show("hover thrust estimator", r.hover)
        _show("hover thrust EKF", r.ekf)
        bad += r.land.count -
            r.land.exact + r.hover.count -
            r.hover.exact + r.ekf.count -
            r.ekf.exact
    }
    return if bad == 0 { 0 } else { 1 }
}
