#: Outer-loop behaviour: position hold, tilt limit, vertical priority, invalid setpoints, hover
#: thrust changes, and the attitude controller's error, yaw weight, limits and setpoint checks.
import std.math as math
from std.linalg import vec3, quat, round32
from std.test import assert_eq, assert_gt, assert_lt, assert_near, assert_true, assert_false
from jaipx4.params import x500
from jaipx4.loops import OuterLoop, position_buffer, attitude_buffer, radians32
import jaipx4.outer as outer

let NAN = math.NAN
let LEVEL = quat(0.0, 0.0, 0.0, 1.0)
let ZERO = vec3(0.0, 0.0, 0.0)
let NONE = vec3(NAN, NAN, NAN)

fn _tilt(q: quat) -> float {
    let z = 1.0 - 2.0 * (q.x * q.x + q.y * q.y)
    return math.acos(max(-1.0, min(1.0, z)))
}

fn test_holding_position_at_the_setpoint_hovers_level() -> void {
    let fc = OuterLoop(x500())
    let pos = vec3(1.0, 2.0, -3.0)
    let rate = fc.step(pos, ZERO, ZERO, 0.0, pos, NONE, NONE, 0.0, NAN, LEVEL, 0.02)
    assert_near(fc.thrust_z(), -0.6, 1e-6)
    assert_near(_tilt(fc.attitude_setpoint()), 0.0, 1e-6)
    assert_near(rate.x, 0.0, 1e-6)
    assert_near(rate.y, 0.0, 1e-6)
}

fn test_far_horizontal_target_tilts_up_to_the_limit() -> void {
    let fc = OuterLoop(x500())
    fc.step(ZERO, ZERO, ZERO, 0.0, vec3(500.0, 0.0, 0.0), NONE, NONE, 0.0, NAN, LEVEL, 0.02)
    let tilt = _tilt(fc.attitude_setpoint())
    assert_gt(tilt, 0.5)
    assert_lt(tilt, radians32(45.0) + 1e-5)
    assert_gt(fc.oo[outer.OO_THR_SP], 0.0)
}

fn test_vertical_thrust_has_priority_with_a_horizontal_margin() -> void {
    let fc = OuterLoop(x500())
    fc.step(ZERO, ZERO, ZERO, 0.0, vec3(500.0, 0.0, -500.0), NONE, NONE, 0.0, NAN, LEVEL, 0.02)
    let tx = fc.oo[outer.OO_THR_SP]
    let tz = fc.oo[outer.OO_THR_SP + 2]
    assert_near(math.sqrt(tx * tx + tz * tz), 1.0, 1e-5)
    assert_gt(math.fabs(tx), 0.29)
}

fn test_unpaired_or_missing_setpoints_are_invalid() -> void {
    let fc = OuterLoop(x500())
    fc.step(ZERO, ZERO, ZERO, 0.0, vec3(1.0, NAN, 0.0), NONE, NONE, 0.0, NAN, LEVEL, 0.02)
    assert_false(fc.ob[outer.OB_VALID])
    fc.step(ZERO, ZERO, ZERO, 0.0, NONE, NONE, NONE, 0.0, NAN, LEVEL, 0.02)
    assert_false(fc.ob[outer.OB_VALID])
    fc.step(ZERO, ZERO, ZERO, 0.0, NONE, vec3(1.0, 0.0, 0.0), NONE, 0.0, NAN, LEVEL, 0.02)
    assert_true(fc.ob[outer.OB_VALID])
}

fn test_velocity_integrator_winds_and_hover_change_keeps_thrust() -> void {
    let fc = OuterLoop(x500())
    for _k in 0..50 {
        fc.step(ZERO, ZERO, ZERO, 0.0, NONE, vec3(0.0, 0.0, -1.0), NONE, 0.0, NAN, LEVEL, 0.02)
    }
    assert_lt(fc.pc[outer.PC_VEL_INT + 2], 0.0)
    let before = fc.thrust_z()
    fc.oo[outer.OI_ACC_SP + 2] = 0.0
    outer.update_hover_thrust(fc.pc, fc.oo, 0.7)
    assert_near(fc.pc[outer.PC_HOVER], 0.7, 1e-6)
    outer.update_hover_thrust(fc.pc, fc.oo, 2.0)
    assert_near(fc.pc[outer.PC_HOVER], 0.9, 1e-6)
    assert_lt(before, -0.6)
}

fn _attitude() -> tuple[list[float], list[bool], list[float]] {
    let ac = attitude_buffer(x500())
    var ob: list[bool] = [false] * outer.OB_SIZE
    var oo: list[float] = [0.0] * outer.OO_SIZE
    return (ac, ob, oo)
}

fn _attitude_step(
    ac: list[float],
    ob: list[bool],
    oo: list[float],
    qd: quat,
    q: quat,
    yawspeed: float,
    dt: float
) -> bool {
    for (k, v) in [qd.w, qd.x, qd.y, qd.z].enumerate() { oo[outer.OO_QD + k] = v }
    for (k, v) in [q.w, q.x, q.y, q.z].enumerate() { oo[outer.OI_Q + k] = v }
    oo[outer.OO_YAWSPEED_SP] = yawspeed
    oo[outer.OI_SP_DT] = dt
    let ok = outer.attitude_set_setpoint(ac, ob, oo)
    outer.attitude_update(ac, oo)
    return ok
}

fn test_attitude_error_gives_proportional_rates() -> void {
    let (ac, ob, oo) = _attitude()
    let half = 0.05
    let qd = quat(math.sin(half), 0.0, 0.0, math.cos(half))
    assert_true(_attitude_step(ac, ob, oo, qd, LEVEL, NAN, -1.0))
    assert_near(oo[outer.OO_RATE_SP], 2.0 * math.sin(half) * 4.0, 1e-5)
    assert_near(oo[outer.OO_RATE_SP + 1], 0.0, 1e-6)
}

fn test_yaw_error_is_scaled_by_the_yaw_weight_and_rates_are_limited() -> void {
    let (ac, ob, oo) = _attitude()
    let half = 0.05
    _attitude_step(ac, ob, oo, quat(0.0, 0.0, math.sin(half), math.cos(half)), LEVEL, NAN, -1.0)
    let expected = 2.0 * math.sin(0.4 * half) * (2.8 / 0.4)
    assert_near(oo[outer.OO_RATE_SP + 2], expected, 1e-5)
    _attitude_step(ac, ob, oo, quat(1.0, 0.0, 0.0, 0.0), LEVEL, NAN, -1.0)
    assert_near(math.fabs(oo[outer.OO_RATE_SP]), radians32(220.0), 1e-6)
}

fn test_reference_model_moves_toward_a_new_setpoint() -> void {
    let (ac, ob, oo) = _attitude()
    _attitude_step(ac, ob, oo, LEVEL, LEVEL, NAN, -1.0)
    let target = quat(math.sin(0.3), 0.0, 0.0, math.cos(0.3))
    _attitude_step(ac, ob, oo, target, LEVEL, NAN, 0.004)
    let x1 = ac[outer.AC_QREF + 1]
    assert_gt(x1, 0.0)
    assert_lt(x1, math.sin(0.3))
    for _k in 0..200 { _attitude_step(ac, ob, oo, target, LEVEL, NAN, 0.004) }
    assert_near(ac[outer.AC_QREF + 1], round32(math.sin(0.3)), 1e-4)
}

fn test_zero_or_nan_attitude_setpoints_are_rejected() -> void {
    let (ac, ob, oo) = _attitude()
    assert_false(_attitude_step(ac, ob, oo, quat(0.0, 0.0, 0.0, 0.0), LEVEL, NAN, -1.0))
    assert_false(_attitude_step(ac, ob, oo, quat(NAN, 0.0, 0.0, 1.0), LEVEL, NAN, -1.0))
    assert_eq(ac[outer.AC_QREF], 1.0)
}

fn test_float32_math_is_correctly_rounded() -> void {
    for x in [0.1, 0.7853982, 1.5, -2.9, 12.75] {
        let r = round32(x)
        assert_eq(outer.sinf(r), round32(math.sin(r)))
        assert_eq(outer.cosf(r), round32(math.cos(r)))
        assert_eq(outer.expf(-r), round32(math.exp(-r)))
        assert_eq(outer.atan2f(r, 0.75), round32(math.atan2(r, 0.75)))
    }
    for x in [-1.0, -0.6, 0.0, 0.3, 0.999] {
        let r = round32(x)
        assert_eq(outer.asinf(r), round32(math.asin(r)))
        assert_eq(outer.acosf(r), round32(math.acos(r)))
    }
    assert_true(math.is_nan(outer.sinf(NAN)))
    assert_true(math.is_nan(outer.asinf(1.5)))
}
