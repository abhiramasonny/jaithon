#: Run one planner oracle scenario and print mismatches and timings: ./jaithon run packages/jainav2/tests/run_planner_scenario.jai -- NAME
from std.os import argv
from .planner_harness import run_scenario

fn main() -> void {
    let args = argv()
    let name = args[args.len() - 1]
    let r = run_scenario(name)
    for p in r.problems { print(p) }
    var ours = 0.0
    var theirs = 0.0
    for i in 0..r.ours_us.len() {
        ours += r.ours_us[i]
        theirs += r.nav2_us[i]
    }
    for i in 0..r.ours_us.len() {
        print(f"  q{i}: ours {r.ours_us[i]:.0f} us nav2 {r.nav2_us[i]:.0f} us")
    }
    print(
        f"{name}: {r.problems.len()} mismatches; total plan time ours {ours:.0f} us, nav2 {theirs:.0f} us"
    )
}
