#: Scores sensref event files against JaiPX4's sensor path: `jaithon run compare.jai -- <file>...`.
from std.os import argv
from jaipx4.sensors_equiv import replay_file, TAGS

fn main() -> int {
    let args = argv()
    var bad = 0
    var all_c = 0
    var all_e = 0
    for i in 1..args.len() {
        if args[i] == "--" or args[i].ends_with(".jai") { continue }
        let r = replay_file(args[i])
        let (c, e) = r.totals()
        all_c += c
        all_e += e
        print(f"{args[i]} ({r.inputs} inputs): {e}/{c} exact")
        for t in TAGS {
            let s = r.scores[t]
            if s.px4_lines == 0 and s.lines == 0 { continue }
            print(
                f"  {t}: {s.exact}/{s.count} exact, max error {s.max_err}, lines {s.lines} (PX4 {s.px4_lines})"
            )
            if s.first != "" { print(f"    first difference {s.first}") }
            if s.exact != s.count or s.lines != s.px4_lines { bad += 1 }
        }
    }
    print(f"total {all_e}/{all_c} exact")
    return if bad == 0 { 0 } else { 1 }
}
