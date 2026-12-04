#: Motion planning, takeoff, geo and the auto task against PX4's C++ bit for bit, plus class behaviour.
#: Fixtures: `harness/auto/build.sh <out> crlibm`, then `<out>/autoref_crlibm fixture packages/jaipx4/tests/fixtures/auto`.
import std.math as math
from std.linalg import zeros32
from std.test import assert_eq, assert_gt, assert_lt, assert_near, assert_true, assert_false
from jaipx4.equiv import Report
from jaipx4.auto_equiv import compare_file
import jaipx4.motion as mo
import jaipx4.geo as geo
import jaipx4.auto as auto
from jaipx4.takeoff import Takeoff, TAKEOFF_STATE_DISARMED, TAKEOFF_STATE_SPOOLUP, TAKEOFF_STATE_READY_FOR_TAKEOFF
from jaipx4.takeoff import TAKEOFF_STATE_RAMPUP, TAKEOFF_STATE_FLIGHT
from jaipx4.trajectory import AutoTrajectory, PositionSetpointTriplet, VehicleLocalPosition, HomePosition

let _DIR = "packages/jaipx4/tests/fixtures/auto"

fn _bit_exact(name: str, modules: list[str]) -> void {
    let report = Report()
    compare_file(f"{_DIR}/{name}.txt", report)
    assert_eq(report.order, modules)
    for part in report.order {
        let s = report.stats[part]
        assert_gt(s.count, 0, part)
        assert_eq(s.exact, s.count, f"{part}: {s.worst}")
    }
}

fn test_velocity_smoothing_matches_px4() -> void { _bit_exact("vs", ["velocity smoothing"]) }

fn test_heading_smoothing_matches_px4() -> void { _bit_exact("hs", ["heading smoothing"]) }

fn test_position_smoothing_matches_px4() -> void { _bit_exact("ps", ["position smoothing"]) }

fn test_takeoff_matches_px4() -> void { _bit_exact("takeoff", ["takeoff"]) }

fn test_geo_matches_px4() -> void { _bit_exact("geo", ["geo"]) }

fn test_auto_task_matches_px4_without_fallback() -> void {
    let before = __prim__.tier_stats()[1]
    _bit_exact("auto", ["auto task", "auto takeoff"])
    assert_eq(__prim__.tier_stats()[1], before)
}

fn test_velocity_smoothing_reaches_the_setpoint_within_limits() -> void {
    var b = zeros32(mo.VS_SIZE)
    b[mo.VS_MAX_JERK] = 4.0
    b[mo.VS_MAX_ACCEL] = 3.0
    b[mo.VS_MAX_VEL] = 5.0
    var top = 0.0
    for _k in 0..400 {
        mo.vs_update_durations(b, 0, 8.0)
        mo.vs_update_traj(b, 0, 0.02, 1.0)
        top = max(top, math.fabs(b[mo.VS_A]))
    }
    assert_near(b[mo.VS_V], 5.0, 1e-5)
    assert_lt(top, 3.0 + 1e-5)
}

fn test_takeoff_spools_up_ramps_and_flies() -> void {
    let tk = Takeoff(1.0, 3.0, 4.0)
    assert_eq(tk.state(), TAKEOFF_STATE_DISARMED)
    assert_near(tk.update_ramp(0.02, 1.5), -9.80665 / 4.0, 1e-5)
    tk.update_state(true, true, true, 1.5, false, 1000000)
    assert_eq(tk.state(), TAKEOFF_STATE_SPOOLUP)
    tk.update_state(true, true, true, 1.5, false, 2000000)
    assert_eq(tk.state(), TAKEOFF_STATE_RAMPUP)
    var t = 2000000
    var last = -10.0
    for _k in 0..200 {
        t += 20000
        tk.update_state(true, false, true, 1.5, false, t)
        let v = tk.update_ramp(0.02, 1.5)
        assert_true(v >= last)
        last = v
    }
    assert_eq(tk.state(), TAKEOFF_STATE_FLIGHT)
    assert_near(last, 1.5, 1e-6)
    tk.update_state(true, true, false, 1.5, false, t + 20000)
    assert_eq(tk.state(), TAKEOFF_STATE_READY_FOR_TAKEOFF)
    tk.update_state(false, true, false, 1.5, false, t + 40000)
    assert_eq(tk.state(), TAKEOFF_STATE_DISARMED)
}

fn test_projection_round_trips() -> void {
    var d: list[float] = [0.0] * geo.MP_SIZE
    geo.map_init(d, 0, 47.397742, 8.545594)
    var ll: list[float] = [0.0, 0.0]
    geo.map_reproject(d, 0, 10.0, -20.0, ll, 0)
    var xy = zeros32(2)
    geo.map_project(d, 0, ll[0], ll[1], xy, 0)
    assert_near(xy[0], 10.0, 1e-4)
    assert_near(xy[1], -20.0, 1e-4)
    assert_near(
        geo.distance_to_next_waypoint(47.397742, 8.545594, ll[0], ll[1]),
        math.sqrt(500.0),
        1e-2
    )
}

fn _hover_inputs(z: float) -> tuple[PositionSetpointTriplet, VehicleLocalPosition, HomePosition] {
    let lp = VehicleLocalPosition()
    lp.xy_valid = true
    lp.z_valid = true
    lp.v_xy_valid = true
    lp.v_z_valid = true
    lp.heading_good_for_control = true
    lp.xy_global = true
    lp.z_global = true
    lp.ref_timestamp = 1
    lp.ref_lat = 47.397742
    lp.ref_lon = 8.545594
    lp.ref_alt = 488.0
    lp.z = z
    let home = HomePosition()
    home.valid_alt = true
    home.valid_lpos = true
    let t = PositionSetpointTriplet()
    t.current.valid = true
    t.current.type_ = auto.SETPOINT_TYPE_POSITION
    t.current.lat = 47.397742
    t.current.lon = 8.545594
    t.current.alt = 498.0
    t.current.acceptance_radius = 1.0
    return (t, lp, home)
}

fn test_auto_trajectory_climbs_toward_the_waypoint() -> void {
    let traj = AutoTrajectory()
    let (t, lp, home) = _hover_inputs(-5.0)
    var now = 1000000
    var vz = 0.0
    for _k in 0..50 {
        now += 20000
        lp.timestamp = now
        let (sp, con) = traj.update(
            now,
            auto.NAVIGATION_STATE_AUTO_LOITER,
            t,
            lp,
            home,
            TAKEOFF_STATE_FLIGHT
        )
        vz = sp.velocity[2]
        assert_near(con.speed_up, 3.6, 1e-5)
        assert_near(con.speed_down, 1.8, 1e-5)
        assert_true(con.want_takeoff)
    }
    assert_eq(traj.task(), auto.TASK_AUTO)
    assert_lt(vz, -0.5)
    assert_eq(traj.landing_gear(), auto.GEAR_UP)
}

#: FlightModeManager::start_flight_task: Position mode without sticks fails both manual tasks and falls to Descend;
#: a nav state without a task (Stabilized) runs none.
fn test_manual_nav_state_without_sticks_descends() -> void {
    let traj = AutoTrajectory()
    let (t, lp, home) = _hover_inputs(-5.0)
    lp.timestamp = 1000000
    let (sp, _con) = traj.update(1000000, 15, t, lp, home, TAKEOFF_STATE_FLIGHT)
    assert_eq(traj.task(), auto.TASK_NONE)
    assert_true(math.is_nan(sp.position[0]))
    let (_sp1, _c1) = traj.update(1010000, 2, t, lp, home, TAKEOFF_STATE_FLIGHT)
    assert_eq(traj.task(), auto.TASK_DESCEND)
    lp.timestamp = 1020000
    let (sp2, _c2) = traj.update(
        1020000,
        auto.NAVIGATION_STATE_DESCEND,
        t,
        lp,
        home,
        TAKEOFF_STATE_FLIGHT
    )
    assert_eq(traj.task(), auto.TASK_DESCEND)
    assert_near(sp2.velocity[2], 0.7, 1e-6)
    assert_eq(sp2.acceleration[0], 0.0)
    assert_eq(traj.landing_gear(), auto.GEAR_DOWN)
}
