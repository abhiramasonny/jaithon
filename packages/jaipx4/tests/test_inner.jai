#: Inner-loop behaviour: filter responses, rate controller steps and anti-windup, and control
#: allocation with saturation, airmode, slew limiting and the motor output mapping.
import std.math as math
from std.linalg import vec3, round32
from std.test import assert_eq, assert_gt, assert_lt, assert_near, assert_true, assert_false
from jaipx4.params import x500
from jaipx4.loops import InnerLoop, lpf_cutoff, notch_parameters, alpha_time_constant, allocator_state, rate_buffer
import jaipx4.inner as inner

fn _block(n: int) -> list[float] { return [0.0] * n }

fn test_lowpass_settles_on_a_step_and_resets_without_transient() -> void {
    var b = _block(inner.LP_SIZE)
    lpf_cutoff(b, 0, 250.0, 40.0)
    var y = 0.0
    for _k in 0..200 { y = inner.lpf_apply(b, 0, 1.0) }
    assert_near(y, 1.0, 1e-6)
    assert_near(inner.lpf_reset(b, 0, -2.0), -2.0, 1e-6)
    assert_near(inner.lpf_apply(b, 0, -2.0), -2.0, 1e-6)
}

fn test_lowpass_above_nyquist_is_disabled_and_passes_through() -> void {
    var b = _block(inner.LP_SIZE)
    lpf_cutoff(b, 0, 250.0, 130.0)
    assert_eq(inner.lpf_apply(b, 0, 0.75), 0.75)
}

fn test_notch_removes_its_frequency_and_keeps_dc() -> void {
    var b = _block(inner.NF_SIZE)
    notch_parameters(b, 0, 1000.0, 100.0, 20.0)
    var peak = 0.0
    for k in 0..2000 {
        let y = inner.notch_apply(
            b,
            0,
            round32(math.sin(2.0 * math.PI * 100.0 * float(k) / 1000.0))
        )
        if k > 1500 { peak = max(peak, math.fabs(y)) }
    }
    assert_lt(peak, 0.01)
    var c = _block(inner.NF_SIZE)
    notch_parameters(c, 0, 1000.0, 100.0, 20.0)
    var y = 0.0
    for _k in 0..500 { y = inner.notch_apply(c, 0, 1.0) }
    assert_near(y, 1.0, 1e-5)
}

fn test_alpha_filter_follows_its_time_constant() -> void {
    var b = _block(inner.AF_SIZE)
    alpha_time_constant(b, 0, 2.0)
    let tau = 1.0 / (2.0 * math.PI * 2.0)
    var y = 0.0
    for _k in 0..100 { y = inner.alpha_update_dt(b, 0, 1.0, round32(tau / 100.0)) }
    assert_near(y, 1.0 - math.exp(-1.0), 0.01)
}

fn _rate_state() -> tuple[list[float], list[float], list[int], list[bool], list[float]] {
    let p = x500()
    let rc = rate_buffer(p)
    let (ca, iv, bv) = allocator_state(p)
    var io: list[float] = [0.0] * inner.IO_SIZE
    return (rc, ca, iv, bv, io)
}

fn _rate_step(
    rc: list[float],
    iv: list[int],
    bv: list[bool],
    io: list[float],
    ts: int,
    rate: float,
    sp: float
) -> void {
    iv[inner.IV_TS] = ts
    io[inner.OUT_RATES] = rate
    io[inner.IN_RATE_SP] = sp
    inner.rate_update(rc, iv, bv, io)
}

fn test_rate_step_is_proportional_then_integrates_to_its_limit() -> void {
    let (rc, _ca, iv, bv, io) = _rate_state()
    _rate_step(rc, iv, bv, io, 1000000, 0.0, 1.0)
    assert_near(io[inner.OUT_TORQUE], 0.15, 1e-6)
    var ts = 1000000
    for _k in 0..2000 {
        ts += 4000
        _rate_step(rc, iv, bv, io, ts, 0.0, 1.0)
    }
    assert_near(rc[inner.RC_INT], 0.3, 1e-6)
    assert_near(io[inner.OUT_TORQUE], 0.45, 1e-6)
}

fn test_saturation_and_landing_stop_the_integrator() -> void {
    let (rc, _ca, iv, bv, io) = _rate_state()
    bv[inner.BV_SAT_POS] = true
    var ts = 1000000
    for _k in 0..50 {
        ts += 4000
        _rate_step(rc, iv, bv, io, ts, 0.0, 1.0)
    }
    assert_eq(rc[inner.RC_INT], 0.0)
    for _k in 0..50 {
        ts += 4000
        _rate_step(rc, iv, bv, io, ts, 0.0, -1.0)
    }
    assert_lt(rc[inner.RC_INT], 0.0)
    let held = rc[inner.RC_INT]
    bv[inner.BV_LANDED] = true
    _rate_step(rc, iv, bv, io, ts + 4000, 0.0, -1.0)
    assert_eq(rc[inner.RC_INT], held)
    bv[inner.BV_ARMED] = false
    _rate_step(rc, iv, bv, io, ts + 8000, 0.0, -1.0)
    assert_eq(rc[inner.RC_INT], 0.0)
}

fn test_nan_rate_setpoint_holds_the_measured_rate() -> void {
    let (rc, _ca, iv, bv, io) = _rate_state()
    _rate_step(rc, iv, bv, io, 1000000, 0.4, math.NAN)
    assert_eq(io[inner.OUT_TORQUE], 0.0)
}

fn _allocate(
    ca: list[float],
    iv: list[int],
    bv: list[bool],
    torque: vec3,
    thrust_z: float
) -> list[float] {
    var io: list[float] = [0.0] * inner.IO_SIZE
    io[inner.OUT_TORQUE] = torque.x
    io[inner.OUT_TORQUE + 1] = torque.y
    io[inner.OUT_TORQUE + 2] = torque.z
    io[inner.IN_THRUST_SP + 2] = thrust_z
    inner.allocator_update(ca, iv, bv, io)
    return io
}

fn test_x500_mix_is_the_normalized_quad_x() -> void {
    let (ca, _iv, _bv) = allocator_state(x500())
    let h = round32(math.sqrt(0.5))
    let roll = [-h, h, h, -h]
    let pitch = [h, -h, h, -h]
    let yaw = [
        round32(1.0 - 1.0 / 16777216.0),
        round32(1.0 - 1.0 / 16777216.0),
        -round32(1.0 - 1.0 / 16777216.0),
        -round32(1.0 - 1.0 / 16777216.0),
    ]
    for i in 0..4 {
        assert_eq(ca[inner.CA_MIX + i * 6], roll[i])
        assert_eq(ca[inner.CA_MIX + i * 6 + 1], pitch[i])
        assert_eq(ca[inner.CA_MIX + i * 6 + 2], yaw[i])
        assert_eq(ca[inner.CA_MIX + i * 6 + 5], round32(-1.0 + 1.0 / 16777216.0))
    }
}

fn test_hover_thrust_spreads_evenly_and_maps_to_esc_speed() -> void {
    let (ca, iv, bv) = allocator_state(x500())
    let io = _allocate(ca, iv, bv, vec3(0.0, 0.0, 0.0), -0.6)
    for i in 0..4 {
        assert_near(io[inner.OUT_MOTORS + i], 0.6, 1e-6)
        assert_near(io[inner.OUT_ESC + i], 150.0 + 850.0 * io[inner.OUT_MOTORS + i], 1e-3)
    }
    assert_true(bv[inner.BV_ACHIEVED])
}

fn test_airmode_off_only_lowers_thrust_and_reports_saturation() -> void {
    let (ca, iv, bv) = allocator_state(x500())
    let io = _allocate(ca, iv, bv, vec3(0.6, 0.0, 0.0), -0.05)
    var low = 1.0
    for i in 0..4 {
        assert_true(io[inner.OUT_MOTORS + i] >= 0.0 and io[inner.OUT_MOTORS + i] <= 1.0)
        low = min(low, io[inner.OUT_MOTORS + i])
    }
    assert_eq(low, 0.0)
    assert_false(bv[inner.BV_ACHIEVED])
    assert_true(bv[inner.BV_SAT_POS])
    assert_gt(io[inner.OUT_UNALLOC], 0.0)
}

fn test_airmode_rpy_raises_thrust_to_keep_full_torque() -> void {
    let p = x500()
    p.set("MC_AIRMODE", 2.0)
    let (ca, iv, bv) = allocator_state(p)
    let io = _allocate(ca, iv, bv, vec3(0.3, 0.0, 0.1), -0.05)
    var total = 0.0
    for i in 0..4 { total += io[inner.OUT_MOTORS + i] }
    assert_gt(total / 4.0, 0.05)
    assert_near(io[inner.OUT_UNALLOC], 0.0, 1e-5)
}

fn test_thrust_model_inverts_the_quadratic() -> void {
    let p = x500()
    p.set("THR_MDL_FAC", 1.0)
    let (ca, iv, bv) = allocator_state(p)
    let io = _allocate(ca, iv, bv, vec3(0.0, 0.0, 0.0), -0.25)
    assert_near(io[inner.OUT_ESC], 150.0 + 850.0 * 0.5, 1e-3)
}

fn test_slew_limit_moves_at_most_its_rate_and_treats_nan_as_stopped() -> void {
    let (ca, iv, _bv) = allocator_state(x500())
    ca[inner.CA_SLEW] = 0.5
    ca[inner.CA_PREV] = 0.2
    ca[inner.CA_SP] = 0.9
    inner.slew_limit(ca, iv, 0.01)
    assert_near(ca[inner.CA_SP], 0.22, 1e-6)
    ca[inner.CA_PREV] = 0.0
    ca[inner.CA_SP] = math.NAN
    inner.slew_limit(ca, iv, 0.01)
    assert_true(math.is_nan(ca[inner.CA_SP]))
}

fn test_inner_loop_class_runs_a_cycle() -> void {
    let fc = InnerLoop(x500(), 250.0)
    fc.step(1000000, vec3(0.0, 0.0, 0.0), vec3(0.5, 0.0, 0.0), vec3(0.0, 0.0, -0.6))
    assert_gt(fc.torque().x, 0.0)
    assert_eq(fc.motors().len(), 4)
    assert_gt(fc.motors()[1], fc.motors()[0])
}
