#: Global planner paths pose for pose against Nav2 Jazzy's planner plugins on the oracle scenarios.
from .planner_harness import run_scenario
from std.test import assert_eq

fn _check(name: str) -> void {
    let r = run_scenario(name)
    for p in r.problems { print(p) }
    assert_eq(r.problems.len(), 0, f"{name}: {r.problems.len()} mismatches")
}

fn test_navfn_tb3_sandbox() -> void { _check("navfn_tb3_sandbox") }

fn test_navfn_depot() -> void { _check("navfn_depot") }

fn test_navfn_astar_tb3_sandbox() -> void { _check("navfn_astar_tb3_sandbox") }

fn test_navfn_astar_depot() -> void { _check("navfn_astar_depot") }

fn test_navfn_tb3_final_orientation() -> void { _check("navfn_tb3_final_orientation") }

fn test_theta_tb3_sandbox() -> void { _check("theta_tb3_sandbox") }

fn test_theta_depot() -> void { _check("theta_depot") }

fn test_theta_tb3_four_corners() -> void { _check("theta_tb3_four_corners") }

fn test_theta_tb3_final_orientation() -> void { _check("theta_tb3_final_orientation") }

fn test_smac2d_tb3_sandbox() -> void { _check("smac2d_tb3_sandbox") }

fn test_smac2d_depot() -> void { _check("smac2d_depot") }

fn test_smac2d_tb3_downsampled() -> void { _check("smac2d_tb3_downsampled") }

fn test_smac2d_tb3_no_smoothing() -> void { _check("smac2d_tb3_no_smoothing") }
