#: JaiPX4 against PX4's own C++ on recorded fixtures: every output of every module bit for bit.
#: Fixtures: `harness/build.sh <out>` then `<out>/px4ref_crlibm gen packages/jaipx4/tests/fixtures 40`.
from std.test import assert_eq, assert_gt
from jaipx4.equiv import Report, compare_file

let _DIR = "packages/jaipx4/tests/fixtures"

fn _bit_exact(name: str, modules: int) -> void {
    let report = Report()
    compare_file(f"{_DIR}/{name}.txt", report)
    assert_eq(report.order.len(), modules)
    for part in report.order {
        let s = report.stats[part]
        assert_gt(s.count, 0, part)
        assert_eq(s.exact, s.count, f"{part}: {s.worst}")
    }
}

fn test_filters_match_px4() -> void { _bit_exact("filters", 4) }

fn test_allocation_and_motor_outputs_match_px4() -> void { _bit_exact("alloc", 3) }

fn test_inner_loop_matches_px4() -> void { _bit_exact("inner", 3) }

fn test_attitude_controller_matches_px4() -> void { _bit_exact("attitude", 1) }

fn test_outer_loop_matches_px4() -> void { _bit_exact("outer", 3) }
