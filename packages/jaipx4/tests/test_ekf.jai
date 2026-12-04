#: JaiPX4's EKF2 against PX4's own C++ on a recorded tape (PX4's sensor simulator: ground alignment, GNSS start,
#: mag fusion, flight, GNSS loss and recovery): every compared output bit for bit.
from std.test import assert_eq, assert_gt, assert_true
from jaipx4.ekf_equiv import compare_tape
from jaipx4.estimator import Estimator
import jaipx4.ekf as ekf

let _DIR = "packages/jaipx4/tests/fixtures"

fn test_ekf_matches_px4_bit_for_bit() -> void {
    let r = compare_tape(f"{_DIR}/ekf_short.tape", f"{_DIR}/ekf_short.out", 0)
    assert_gt(r.updates, 1000)
    for g in r.groups {
        if g.name != "aid" { assert_gt(g.count, 0, g.name) }
        assert_eq(g.exact, g.count, f"{g.name}: {g.first}")
    }
    assert_eq(__prim__.tier_stats()[1], 0)
}

fn test_ekf_aligns_at_rest() -> void {
    let e = Estimator()
    e.set_in_air(false)
    var t = 0
    for i in 0..1500 {
        t += 5000
        e.set_imu(
            t,
            [0.0, 0.0, 0.0],
            [0.0, 0.0, -9.80665 * 0.005],
            0.005,
            0.005,
            [false, false, false]
        )
        if i % 3 == 0 { e.set_baro(t, 100.0, false) }
        if i % 3 == 1 { e.set_mag(t, [0.2, 0.0, 0.4], false) }
        if i == 2 { e.set_at_rest(true) }
        e.update()
    }
    assert_true(e.b[ekf.B_CS], "tilt aligned")
    assert_true(e.b[ekf.B_CS + 1], "yaw aligned")
    assert_true(e.b[ekf.B_CS + 9], "baro height")
}
