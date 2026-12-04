#: The rc_cessna airframe against PX4's SDF, gz's resting pose, LiftDrag's closed form and the servo lag.
import std.math as math
import jaizebo.airframe as af
import jaizebo.airframe_step as st
import jaizebo.vehicles as vehicles
from jaizebo.airframe_sim import AirframeSim
from std.test import assert_eq, assert_near, assert_true

fn _cessna() -> af.Airframe { return af.Airframe("rc_cessna", 4003) }

fn _pitch_down_deg(s: list[float]) -> float {
    return math.degrees(math.asin(2.0 * (s[6] * s[8] - s[9] * s[7])))
}

fn test_mass_properties_come_from_the_sdf() -> void {
    let a = _cessna()
    let p = a.params
    assert_near(p[af.P_MASS], 1.67000006, 1e-8)
    assert_near(a.com[2], -0.15 * 0.12 / 1.67000006, 1e-6)
    assert_eq(int(p[af.P_NROT]), 1)
    assert_eq(int(p[af.P_NSURF]), 6)
    assert_eq(int(p[af.P_NWHEEL]), 3)
    assert_eq(a.rotor_of_motor.get(0), 0)
    let r = af.P_ROTORS
    assert_near(p[r + af.R_AXIS], 1.0, 1e-9)
    assert_near(p[r + af.R_KF], 1.2e-05, 1e-15)
    assert_near(p[r + af.R_IROT], 0.000167604, 1e-12)
    assert_eq(p[r + af.R_DIR], -1.0)
}

fn test_rests_on_its_wheels_as_gz_does() -> void {
    let a = _cessna()
    let p = a.params
    let s = st.initial_state(p, 0.0, 0.0, a.spawn_z)
    let cmd: list[float] = [0.0] * st.C_SIZE
    let w: list[float] = [0.0] * 64
    st.run(s, p, cmd, w, 1500)
    assert_near(_pitch_down_deg(s), 1.6853, 0.005)
    let c = a.com
    assert_near(s[2] - c[2], 0.14893, 0.0005)
    assert_near(s[19], 9.8 * math.cos(math.radians(1.6853)), 0.01)
    assert_eq(s[st.S_CONTACTS], 3.0)
}

fn test_lift_drag_matches_the_closed_form_at_alpha0() -> void {
    let a = _cessna()
    let p = a.params
    let s = st.initial_state(p, 0.0, 0.0, 100.0)
    let u = 10.0
    s[3] = u
    let cmd: list[float] = [0.0] * st.C_SIZE
    let w: list[float] = [0.0] * 64
    st.step(s, p, cmd, w)
    let m = p[af.P_MASS]
    let fz = s[5] * m / af.DT + m * af.GRAVITY
    let fx = (s[3] - u) * m / af.DT
    var lift = 0.0
    var drag = 0.0
    for k in 0..6 {
        let o = af.P_SURFACES + af.SURFACE_STRIDE * k
        if p[o + af.F_UPWARD + 2] < 0.5 { continue }
        let q = 0.5 * p[o + af.F_RHO] * u * u * p[o + af.F_AREA]
        lift += p[o + af.F_CLA] * p[o + af.F_A0] * q
        drag += math.fabs(p[o + af.F_CDA] * p[o + af.F_A0]) * q
    }
    assert_near(fz, lift, 1e-9)
    assert_near(fx, -drag, 1e-9)
}

fn test_servo_follows_with_the_damping_over_p_time_constant() -> void {
    let a = _cessna()
    let p = a.params
    let s = st.initial_state(p, 0.0, 0.0, 100.0)
    let cmd: list[float] = [0.0] * st.C_SIZE
    let w: list[float] = [0.0] * 64
    let k = a.servo_of_topic.get(2) ?? -1
    cmd[st.C_SERVO + k] = 0.3
    var at_tau = 0.0
    var last = 0.0
    for n in 0..100 {
        st.step(s, p, cmd, w)
        let q = s[st.S_SERVO_Q + k]
        assert_true(q >= last - 1e-12)
        last = q
        if n == 24 { at_tau = q }
    }
    assert_near(at_tau / 0.3, 1.0 - math.exp(-1.0), 0.03)
    cmd[st.C_SERVO + k] = 0.785
    for _n in 0..250 { st.step(s, p, cmd, w) }
    assert_true(s[st.S_SERVO_Q + k] <= 0.78 + 0.01)
    assert_true(s[st.S_SERVO_Q + k] > 0.78)
}

fn test_hil_controls_map_through_the_gz_ranges() -> void {
    let sim = AirframeSim(vehicles.get("rc_cessna"), 1)
    let controls: list[float] = [0.5, -1.0, 1.0, 0.5, 0.0, 0.3, 0.3, 0.0]
    sim.set_controls(controls, true)
    assert_near(sim.cmd[0], 500.0, 1e-9)
    let a = sim.airframe
    assert_near(sim.cmd[st.C_SERVO + (a.servo_of_topic.get(0) ?? -1)], -math.radians(45.0), 1e-12)
    assert_near(sim.cmd[st.C_SERVO + (a.servo_of_topic.get(1) ?? -1)], math.radians(45.0), 1e-12)
    assert_near(sim.cmd[st.C_SERVO + (a.servo_of_topic.get(2) ?? -1)], math.radians(22.5), 1e-12)
    sim.set_controls(controls, false)
    assert_eq(sim.cmd[0], 0.0)
}

fn test_step_runs_compiled_with_the_block_offsets_it_hardcodes() -> void {
    assert_eq(af.P_IINV, 24)
    assert_eq(af.P_ROTORS, 64)
    assert_eq(af.P_SERVOS, 256)
    assert_eq(af.P_SURFACES, 384)
    assert_eq(af.P_WHEELS, 576)
    assert_eq(af.P_POINTS, 640)
    assert_eq(af.ROTOR_STRIDE, 24)
    assert_eq(af.SERVO_STRIDE, 16)
    assert_eq(af.SURFACE_STRIDE, 24)
    assert_eq(af.WHEEL_STRIDE, 16)
    assert_eq(af.POINT_STRIDE, 4)
    let a = _cessna()
    let s = st.initial_state(a.params, 0.0, 0.0, a.spawn_z)
    let cmd: list[float] = [0.0] * st.C_SIZE
    let w: list[float] = [0.0] * 64
    let before = __prim__.tier_stats()[0]
    st.step(s, a.params, cmd, w)
    assert_true(__prim__.tier_stats()[0] > before)
}

fn test_full_throttle_rolls_and_lifts_off() -> void {
    let a = _cessna()
    let p = a.params
    let s = st.initial_state(p, 0.0, 0.0, a.spawn_z)
    let cmd: list[float] = [0.0] * st.C_SIZE
    let w: list[float] = [0.0] * 64
    st.run(s, p, cmd, w, 500)
    cmd[0] = 1000.0
    st.run(s, p, cmd, w, 250)
    assert_true(s[3] > 3.0)
    assert_true(s[st.S_ROTOR] > 999.0)
    assert_true(s[st.S_SPIN] > 50.0)
}
