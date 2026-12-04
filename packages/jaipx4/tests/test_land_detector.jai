#: The land detector against PX4 (harness/landhte/ldref fixtures: flight with bounce, edge cases with NaN, stale
#: inputs, freefall, manual landing): every published vehicle_land_detected equal.
from std.test import assert_eq, assert_gt, assert_true, assert_false
from jaipx4.landhte_equiv import replay_file
from jaipx4.land_detector import MulticopterLandDetector
from jaipx4.hysteresis import Hysteresis

let _DIR = "packages/jaipx4/tests/fixtures"

fn _check(name: str) -> void {
    let r = replay_file(f"{_DIR}/{name}")
    assert_gt(r.land.count, 300)
    assert_eq(r.land.exact, r.land.count, r.land.first)
    assert_eq(r.hover.exact, r.hover.count, r.hover.first)
}

fn test_flight_matches_px4() -> void {
    _check("land_flight.txt")
    assert_eq(__prim__.tier_stats()[1], 0)
}

fn test_edge_cases_match_px4() -> void { _check("land_edge.txt") }

fn test_hysteresis_waits_from_false_only() -> void {
    let h = Hysteresis(false)
    h.set_hysteresis_time_from(false, 1000)
    h.set_state_and_update(true, 10)
    assert_false(h.state)
    h.set_state_and_update(true, 1010)
    assert_true(h.state)
    h.set_state_and_update(false, 1011)
    assert_false(h.state)
}

fn test_lands_after_low_thrust_at_rest() -> void {
    let ld = MulticopterLandDetector()
    ld.actuator_armed(true)
    ld.vehicle_control_mode(flag_control_climb_rate_enabled: true)
    ld.takeoff_status(5)
    ld.trajectory_setpoint([0.0, 0.0, 0.7])
    var t = 1000000
    for _ in 0..50 {
        t += 20000
        ld.vehicle_local_position(
            t,
            timestamp_sample: t,
            v_xy_valid: true,
            v_z_valid: true,
            z_valid: true
        )
        ld.vehicle_thrust_setpoint([0.0, 0.0, -0.12])
        ld.vehicle_acceleration(t, [0.0, 0.0, -9.81])
        ld.vehicle_angular_velocity(t, [0.0, 0.0, 0.0])
        ld.update(t)
    }
    assert_true(ld.landed)
    assert_true(ld.ground_contact)
    assert_false(ld.freefall)
}

fn test_flight_time_adds_on_disarm() -> void {
    let ld = MulticopterLandDetector({"LND_FLIGHT_T_HI": 1.0, "LND_FLIGHT_T_LO": 5.0})
    ld.update(1000000)
    assert_eq(ld.total_flight_time, 4294967301)
    ld.actuator_armed(true)
    ld.vehicle_thrust_setpoint([0.0, 0.0, -0.6])
    ld.update(1020000)
    assert_false(ld.landed)
    assert_eq(ld.takeoff_time, 1020000)
    ld.actuator_armed(false)
    ld.update(3520000)
    assert_eq(ld.takeoff_time, 0)
    assert_eq(ld.total_flight_time, 4294967301 + 2500000)
}
