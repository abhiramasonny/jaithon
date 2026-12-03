#: PX4 parameter names and defaults, the x500 airframe overrides and the buffers built from them.
from std.test import assert_eq, assert_throws, assert_near
from jaipx4.params import generic_quad, x500
from jaipx4.loops import rotor_rows, radians32
import jaipx4.loops as loops
import jaipx4.outer as outer

fn test_generic_defaults_follow_px4_main() -> void {
    let p = generic_quad()
    assert_eq(p.get("MC_ROLLRATE_P"), 0.15)
    assert_eq(p.get("MPC_THR_HOVER"), 0.5)
    assert_eq(p.get("CA_ROTOR3_CT"), 6.5)
    assert_eq(p.get("CA_ROTOR11_AZ"), -1.0)
    assert_eq(p.get("SIM_GZ_EC_MAX2"), 1000.0)
    assert_eq(p.get_int("CA_ROTOR_COUNT"), 0)
}

fn test_x500_overrides_geometry_hover_and_esc_range() -> void {
    let p = x500()
    assert_eq(p.get("MPC_THR_HOVER"), 0.6)
    assert_eq(p.get("CA_ROTOR2_KM"), -0.05)
    assert_eq(p.get("SIM_GZ_EC_MIN4"), 150.0)
    assert_eq(rotor_rows(p).len(), 32)
}

fn test_unknown_names_raise() -> void {
    let p = x500()
    assert_throws(KeyError, || p.get("MC_ROLLRATE_Q"))
    assert_throws(KeyError, || p.get("CA_ROTOR12_PX"))
    assert_throws(KeyError, || p.set("SIM_GZ_EC_MIN9", 1.0))
}

fn test_buffers_carry_px4_scalings() -> void {
    let p = x500()
    let ac = loops.attitude_buffer(p)
    assert_near(ac[outer.AC_GAIN + 2], 7.0, 1e-5)
    assert_eq(ac[outer.AC_RATE_LIM + 2], radians32(200.0))
    assert_eq(ac[outer.AC_KQ], 2500.0)
    let pc = loops.position_buffer(p)
    assert_eq(pc[outer.PC_TILT], radians32(45.0))
}
