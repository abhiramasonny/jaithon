#: Stick shaping and StickYaw: PX4's StickYawTest.cpp cases (lib/stick_yaw) and the mathlib expo/deadzone values.
import std.math as math
from std.linalg import f32, zeros32
from std.test import assert_eq, assert_gt, assert_near, assert_true
import jaipx4.sticks as st

fn _yaw() -> list[f32] {
    let b = zeros32(st.SY_SIZE)
    st.sy_init(b, 0, 150.0, 0.08)
    return b
}

fn _gen(b: list[f32], stick: float, yaw: float, unaided: float, yaw_sp: float) -> float {
    st.sy_generate(b, 0, stick, yaw, 0.01, unaided, yaw_sp)
    return b[st.SY_OUT_YAW]
}

#: lib/mathlib FunctionsTest-style values: expo, deadzone (including the sign of zero inside it), superexpo.
fn test_shaping_functions() -> void {
    assert_near(st.expo(0.5, 0.6), 0.4 * 0.5 + 0.6 * 0.125, 1e-7)
    assert_eq(st.expo(2.0, 0.0), 1.0)
    assert_eq(st.deadzone(0.05, 0.1), 0.0)
    assert_true(math.copysign(1.0, st.deadzone(0.05, 0.1)) < 0.0)
    assert_near(st.deadzone(0.55, 0.1), 0.5, 1e-7)
    assert_near(st.deadzone(-1.0, 0.1), -1.0, 1e-7)
    assert_eq(st.superexpo(1.0, 0.69, 0.7), 1.0)
    assert_eq(st.superexpo(0.0, 0.69, 0.7), 0.0)
}

#: StickYawTest.ResetClearsYawspeedFilter.
fn test_reset_clears_yawspeed_filter() -> void {
    let b = _yaw()
    var ysp = math.NAN
    for _i in 0..500 { ysp = _gen(b, 1.0, 0.0, math.NAN, ysp) }
    assert_gt(b[st.SY_OUT_YAWSPEED], 0.1)
    st.sy_reset(b, 0, 0.0, math.NAN)
    ysp = _gen(b, 0.0, 0.0, math.NAN, ysp)
    assert_eq(b[st.SY_OUT_YAWSPEED], 0.0)
}

#: StickYawTest.ResetYawspeedClearsChargeButKeepsHeadingLock.
fn test_reset_yawspeed_keeps_heading_lock() -> void {
    let b = _yaw()
    var ysp = math.NAN
    st.sy_reset(b, 0, 0.0, 0.0)
    for _i in 0..500 { ysp = _gen(b, 1.0, 0.0, 0.0, ysp) }
    assert_gt(b[st.SY_OUT_YAWSPEED], 0.1)
    for _i in 0..5 {
        st.sy_reset_yawspeed(b, 0)
        ysp = _gen(b, 0.0, 0.0, 0.0, ysp)
        assert_eq(b[st.SY_OUT_YAWSPEED], 0.0)
    }
    ysp = _gen(b, 0.0, 0.0, 0.0, ysp)
    assert_eq(b[st.SY_OUT_YAWSPEED], 0.0)
    assert_true(ysp == ysp)
}

#: StickYawTest.UnaidedYawNanTransitionNoYawJump.
fn test_unaided_yaw_nan_no_jump() -> void {
    let b = _yaw()
    var ysp = math.NAN
    st.sy_reset(b, 0, 0.0, 0.0)
    for _i in 0..10 { ysp = _gen(b, 0.0, 0.0, 0.0, ysp) }
    assert_near(ysp, 0.0, 0.01)
    for _i in 0..5 { ysp = _gen(b, 0.0, 0.3, 0.0, ysp) }
    let before = ysp
    assert_true(before == before)
    ysp = _gen(b, 0.0, 0.3, math.NAN, ysp)
    assert_near(ysp, before, 0.01)
}

#: StickYawTest.UnaidedYawNanToFiniteTransitionResetsYawLock.
fn test_unaided_yaw_recovery_resets_lock() -> void {
    let b = _yaw()
    var ysp = math.NAN
    st.sy_reset(b, 0, 0.0, 0.0)
    for _i in 0..10 { ysp = _gen(b, 0.0, 0.0, 0.0, ysp) }
    assert_near(ysp, 0.0, 0.01)
    for _i in 0..20 { ysp = _gen(b, 0.0, 0.3, 0.0, ysp) }
    assert_near(ysp, 0.3, 0.01)
    ysp = _gen(b, 0.0, 0.3, math.NAN, ysp)
    assert_near(ysp, 0.3, 0.01)
    ysp = _gen(b, 0.0, 0.3, 0.3, ysp)
    assert_near(ysp, 0.3, 0.01)
}
