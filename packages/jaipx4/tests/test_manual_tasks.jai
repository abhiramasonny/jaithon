#: FlightModeManager with the manual tasks against PX4's C++ bit for bit, PX4's StickTiltXYTest and
#: ManualVelocitySmoothingZTest cases, and the Position mode task choice.
#: Fixture: `harness/manual/build.sh <out> crlibm`, then `<out>/manualref_crlibm fixture packages/jaipx4/tests/fixtures/manual`.
import std.math as math
from std.linalg import f32, zeros32
from std.test import assert_eq, assert_gt, assert_lt, assert_near, assert_true
from jaipx4.equiv import Report
from jaipx4.auto_equiv import compare_file
import jaipx4.auto as auto
import jaipx4.manual as manual
from jaipx4.trajectory import AutoTrajectory, PositionSetpointTriplet, VehicleLocalPosition, HomePosition

const ONE_G: float = 9.80665

#: PX4's own task classes (manualref_crlibm): stick flights in Position (MPC_POS_MODE 4 and 0) and Altitude mode,
#: and random mode changes, stick loss, estimator resets and distance sensor limits; every value bit-exact and
#: every manual task function compiled (no interpreted fallback).
fn test_manual_tasks_match_px4() -> void {
    let before = __prim__.tier_stats()[1]
    let report = Report()
    compare_file("packages/jaipx4/tests/fixtures/manual/manual.txt", report)
    assert_eq(report.order, ["manual tasks"])
    let s = report.stats["manual tasks"]
    assert_gt(s.count, 20000)
    assert_eq(s.exact, s.count, f"{s.worst}")
    assert_eq(__prim__.tier_stats()[1], before)
}

fn _tilt(max_deg: float) -> list[f32] {
    let f = zeros32(auto.F_SIZE)
    f[manual.P_MAN_TILT_MAX] = max_deg
    manual.man_init_params(f)
    return f
}

#: StickTiltXYTest.AllZeroCase.
fn test_stick_tilt_all_zero() -> void {
    let a = manual.stick_tilt_xy(_tilt(35.0), 0.0, 0.0, 0.0, 0.0, 0.0)
    assert_eq(a.x, 0.0)
    assert_eq(a.y, 0.0)
}

#: StickTiltXYTest.NormalRollPitchCases (MPC_MAN_TILT_MAX 45, dt 1, MC_MAN_TILT_TAU 0).
fn test_stick_tilt_roll_pitch() -> void {
    let f = _tilt(45.0)
    let cases: list[list[float]] = [
        [1.0, 0.0, ONE_G, 0.0],
        [0.5, 0.0, ONE_G / 2.0, 0.0],
        [-0.5, 0.0, -ONE_G / 2.0, 0.0],
        [-1.0, 0.0, -ONE_G, 0.0],
        [0.0, 1.0, 0.0, ONE_G],
        [0.0, 0.5, 0.0, ONE_G / 2.0],
        [0.0, -0.5, 0.0, -ONE_G / 2.0],
        [0.0, -1.0, 0.0, -ONE_G],
        [1.0, 1.0, ONE_G / math.sqrt(2.0), ONE_G / math.sqrt(2.0)],
        [1.0, -1.0, ONE_G / math.sqrt(2.0), -ONE_G / math.sqrt(2.0)],
        [-1.0, 1.0, -ONE_G / math.sqrt(2.0), ONE_G / math.sqrt(2.0)],
        [
            -1.0,
            -1.0,
            -ONE_G / math.sqrt(2.0),
            -ONE_G / math.sqrt(2.0),
        ],
    ]
    for c in cases {
        let a = manual.stick_tilt_xy(f, c[0], c[1], 1.0, 0.0, 0.0)
        assert_near(a.x, c[2], 1e-4)
        assert_near(a.y, c[3], 1e-4)
    }
}

#: StickTiltXYTest.90degreeCase: the tilt saturates at 3 g.
fn test_stick_tilt_90_degrees() -> void {
    let f = _tilt(90.0)
    let z = manual.stick_tilt_xy(f, 0.0, 0.0, 1.0, 0.0, 0.0)
    assert_eq(z.x, 0.0)
    let a = manual.stick_tilt_xy(f, 1.0, 0.0, 1.0, 0.0, 0.0)
    assert_near(a.x, 3.0 * ONE_G, 1e-4)
    assert_eq(a.y, 0.0)
}

#: ManualVelocitySmoothingZTest.positionLockAfterReset.
fn test_smoothing_z_locks_position_after_reset() -> void {
    let f = zeros32(auto.F_SIZE)
    let b: list[bool] = [false] * auto.B_SIZE
    manual.mvsz_reset(f, b, 0.0, 0.0, -10.0, 4.0, 3.0, 3.0, 3.0, 3.0)
    assert_eq(manual.mvsz_update(f, b, 0.02, 0.0), -10.0)
}

fn _hover(z: float) -> tuple[PositionSetpointTriplet, VehicleLocalPosition, HomePosition] {
    let lp = VehicleLocalPosition()
    lp.xy_valid = true
    lp.z_valid = true
    lp.v_xy_valid = true
    lp.v_z_valid = true
    lp.heading_good_for_control = true
    lp.z = z
    lp.unaided_heading = math.NAN
    lp.hagl_min = math.INF
    lp.hagl_max_z = math.INF
    lp.hagl_max_xy = math.INF
    lp.vxy_max = math.INF
    let home = HomePosition()
    home.valid_alt = true
    home.valid_lpos = true
    return (PositionSetpointTriplet(), lp, home)
}

#: FlightModeManager::start_flight_task with sticks: Position runs ManualAcceleration (MPC_POS_MODE 4) and holds
#: position with centred sticks; full throttle asks for takeoff and climbs; Altitude runs ManualAltitudeSmoothVel;
#: a new task sees the last stick sample even after the failsafe flag; MPC_POS_MODE 0 runs ManualPosition and
#: ManualAltitude, and an invalid stick sample drops to Descend.
fn test_task_choice_with_sticks() -> void {
    let traj = AutoTrajectory()
    let (t, lp, home) = _hover(-5.0)
    traj.set_takeoff_status(1, 0.7)
    var now = 1000000
    var gen = 0
    for k in 0..40 {
        now += 20000
        gen += 1
        lp.timestamp = now
        let thr = if k < 20 { 0.0 } else { 1.0 }
        traj.set_manual_control(now, 0.0, 0.0, 0.0, thr, true, gen)
        traj.set_lpos_setpoint(now - 20000, 0.0, 0.0, 0.0)
        let (sp, con) = traj.update(now, auto.NAVIGATION_STATE_POSCTL, t, lp, home, 5)
        assert_eq(traj.task(), auto.TASK_MANUAL_ACCELERATION)
        if k == 19 {
            assert_eq(sp.position[0], 0.0)
            assert_eq(sp.velocity[2], 0.0)
            assert_true(not con.want_takeoff)
        }
        if k == 39 {
            assert_lt(sp.velocity[2], -0.5)
            assert_true(con.want_takeoff)
        }
    }
    now += 20000
    lp.timestamp = now
    let (_s, _c) = traj.update(now, auto.NAVIGATION_STATE_ALTCTL, t, lp, home, 5)
    assert_eq(traj.task(), auto.TASK_MANUAL_ALTITUDE_SMOOTH_VEL)
    traj.set_failsafe_flags(1, true)
    now += 20000
    lp.timestamp = now
    let (_s2, _c2) = traj.update(now, auto.NAVIGATION_STATE_POSCTL, t, lp, home, 5)
    assert_eq(traj.task(), auto.TASK_MANUAL_ACCELERATION)
    let classic = AutoTrajectory({"MPC_POS_MODE": 0.0})
    classic.set_manual_control(now, 0.0, 0.0, 0.0, 0.0, true, 1)
    let (_s3, _c3) = classic.update(now, auto.NAVIGATION_STATE_POSCTL, t, lp, home, 5)
    assert_eq(classic.task(), auto.TASK_MANUAL_POSITION)
    let (_s4, _c4) = classic.update(now + 20000, auto.NAVIGATION_STATE_ALTCTL, t, lp, home, 5)
    assert_eq(classic.task(), auto.TASK_MANUAL_ALTITUDE)
    classic.set_manual_control(now, 0.0, 0.0, 0.0, 0.0, false, 2)
    let (_s5, _c5) = classic.update(now + 40000, auto.NAVIGATION_STATE_POSCTL, t, lp, home, 5)
    assert_eq(classic.task(), auto.TASK_DESCEND)
}
