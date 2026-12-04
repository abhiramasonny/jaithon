#: JaiPX4's hover thrust estimator against PX4's: ZeroOrderHoverThrustEkf on random operation sequences (gating,
#: recovery, NaN, limits) and MulticopterHoverThrustEstimator coupled to the land detector in a recorded flight;
#: every float32 output bit for bit.
from std.test import assert_eq, assert_gt, assert_true, assert_false
from jaipx4.landhte_equiv import replay_file
from jaipx4.hover_thrust import MulticopterHoverThrustEstimator

let _DIR = "packages/jaipx4/tests/fixtures"

fn test_ekf_matches_px4_bit_for_bit() -> void {
    let r = replay_file(f"{_DIR}/hover_ekf.txt")
    assert_gt(r.ekf.count, 6000)
    assert_eq(r.ekf.exact, r.ekf.count, r.ekf.first)
    assert_eq(__prim__.tier_stats()[1], 0)
}

fn test_module_in_flight_matches_px4_bit_for_bit() -> void {
    let r = replay_file(f"{_DIR}/land_flight.txt")
    assert_gt(r.hover.count, 1000)
    assert_eq(r.hover.exact, r.hover.count, r.hover.first)
}

fn test_converges_to_true_hover_thrust() -> void {
    let e = MulticopterHoverThrustEstimator()
    e.vehicle_status(2)
    e.vehicle_land_detected(false)
    var t = 1000000
    for _ in 0..1500 {
        t += 10000
        e.vehicle_attitude(t, [1.0, 0.0, 0.0, 0.0])
        e.vehicle_thrust_setpoint(t, [0.0, 0.0, -0.45])
        e.control_allocator_status([0.0, 0.0, 0.0])
        e.vehicle_local_position(t, az: 0.0, dist_bottom: 5.0)
        e.update(t)
    }
    assert_true(e.valid)
    assert_true(e.hover_thrust > 0.449 and e.hover_thrust < 0.451)
    e.vehicle_status(1)
    t += 10000
    e.vehicle_local_position(t, dist_bottom: 5.0)
    assert_true(e.update(t))
    assert_false(e.valid)
}
