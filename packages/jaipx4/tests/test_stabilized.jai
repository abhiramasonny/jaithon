#: mc_att_control's stabilized setpoint path, the heading reset with adaptAttitudeSetpoint, and mc_rate_control's
#: acro mapping against PX4's C++ bit for bit (fixture: `harness/stabilized/build.sh <out>`, then
#: `<out>/stabref packages/jaipx4/tests/fixtures/stabilized/stab.txt 40`), all through compiled code.
from std.linalg import zeros32
from std.test import assert_eq, assert_gt, assert_near
from jaipx4.equiv import Report
from jaipx4.stabilized_equiv import compare_file
import jaipx4.stabilized as sb

fn test_stabilized_matches_px4() -> void {
    let before = __prim__.tier_stats()[1]
    let report = Report()
    compare_file("packages/jaipx4/tests/fixtures/stabilized/stab.txt", report)
    assert_eq(report.order, ["stabilized", "adapt setpoint", "acro"])
    for name in report.order {
        let s = report.stats[name]
        assert_gt(s.count, 0, name)
        assert_eq(s.exact, s.count, f"{name}: {s.worst}")
    }
    assert_eq(__prim__.tier_stats()[1], before)
}

#: Level sticks give the current heading and the hover thrust at mid throttle (once the slews settle), as
#: generate_attitude_setpoint and throttle_curve do with MPC_THR_CURVE 0.
fn test_centered_sticks_hold_heading_and_hover() -> void {
    let b = zeros32(sb.S_SIZE)
    b[sb.S_DEADZONE] = 0.1
    b[sb.S_THR_HOVER] = 0.6
    b[sb.S_THR_MAX] = 1.0
    b[sb.S_MANTHR_MIN] = 0.08
    sb.stab_init(b, 35.0, 150.0, 0.08, 220.0, 220.0, 200.0)
    b[sb.S_IN_Q] = 0.9238795
    b[sb.S_IN_Q + 3] = 0.3826834
    b[sb.S_IN_DT] = 0.004
    b[sb.S_IN_UNAIDED] = 0.0
    for _i in 0..1000 { sb.stab_slews(b, false, true) }
    sb.stab_generate(b)
    assert_near(b[sb.S_OUT_QD], 0.9238795, 1e-6)
    assert_near(b[sb.S_OUT_QD + 3], 0.3826834, 1e-6)
    assert_near(b[sb.S_OUT_THRUST], -0.6, 1e-6)
    b[sb.S_IN_MAN] = 1.0
    b[sb.S_IN_MAN + 3] = 1.0
    sb.acro_setpoint(b)
    assert_near(b[sb.S_OUT_RATES], 3.8397243, 1e-5)
    assert_near(b[sb.S_OUT_THRUST], -1.0, 1e-7)
}
