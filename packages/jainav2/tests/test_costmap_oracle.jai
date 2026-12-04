#: Costmaps cell for cell against Nav2 Jazzy's costmap_2d on the oracle scenarios (master grid, every layer, bounds).
from .costmap_harness import run_scenario
from std.test import assert_eq

fn _check(name: str) -> void {
    let problems = run_scenario(name)
    for p in problems { print(p) }
    assert_eq(problems.len(), 0, f"{name}: {problems.len()} mismatches")
}

fn test_global_static_inflation() -> void { _check("global_static_inflation") }

fn test_global_obstacle_tb3() -> void { _check("global_obstacle_tb3") }

fn test_local_rolling_obstacle() -> void { _check("local_rolling_obstacle") }

fn test_warehouse_static_max() -> void { _check("warehouse_static_max") }

fn test_depot_inf_valid() -> void { _check("depot_inf_valid") }

fn test_local_voxel() -> void { _check("local_voxel") }

fn test_local_range() -> void { _check("local_range") }

fn test_global_keepout() -> void { _check("global_keepout") }
