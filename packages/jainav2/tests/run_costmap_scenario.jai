#: Run one costmap oracle scenario and print its mismatches: ./jaithon run packages/jainav2/tests/run_costmap_scenario.jai -- NAME
from std.os import argv
from .costmap_harness import run_scenario

fn main() -> void {
    let args = argv()
    let name = args[args.len() - 1]
    let problems = run_scenario(name)
    for p in problems { print(p) }
    print(f"{name}: {problems.len()} mismatches")
}
