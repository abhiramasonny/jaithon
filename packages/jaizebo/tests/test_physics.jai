#: The x500 physics step against closed forms: free fall, hover equilibrium, the motor model's
#: first-order response and one-step thrust lag, and resting on the skids.
import std.math as math
import jaizebo.physics as ph
import jaizebo.x500 as x500
from std.test import assert_eq, assert_near, assert_true

fn _hover_speed(p: list[float]) -> float {
    return math.sqrt(p[x500.P_MASS] * x500.GRAVITY / (4.0 * p[x500.P_KF]))
}

fn test_composite_mass_properties_match_the_reference() -> void {
    let p = x500.params()
    assert_near(p[x500.P_MASS], 2.064307692, 1e-9)
    assert_near(p[x500.P_IXX], 0.023839, 1e-6)
    assert_near(p[x500.P_IYY], 0.023942, 1e-6)
    assert_near(p[x500.P_IZZ], 0.043999, 1e-6)
    assert_near(x500.com_height(), 0.001869, 1e-6)
}

fn test_free_fall_is_semi_implicit_euler() -> void {
    let p = x500.params()
    let s = ph.initial_state(0.0, 0.0, 100.0)
    let z0 = s[ph.S_POS + 2]
    let cmd: list[float] = [0.0, 0.0, 0.0, 0.0]
    let n = 250
    ph.run(s, p, cmd, n)
    let dt = x500.DT
    assert_near(s[ph.S_VEL + 2], -x500.GRAVITY * dt * float(n), 1e-9)
    assert_near(s[ph.S_POS + 2], z0 - x500.GRAVITY * dt * dt * float(n * (n + 1)) / 2.0, 1e-9)
    assert_near(s[ph.S_SPECIFIC + 2], 0.0, 1e-9)
    assert_eq(s[ph.S_QUAT], 1.0)
}

fn test_hover_speed_holds_the_vehicle_still() -> void {
    let p = x500.params()
    let w = _hover_speed(p)
    assert_near(w, 769.17, 0.01)
    assert_near(x500.motor_speed(0.7284, true), w, 0.2)
    let s = ph.initial_state(0.0, 0.0, 50.0)
    let z0 = s[ph.S_POS + 2]
    let cmd: list[float] = [w, w, w, w]
    for i in 0..4 { s[ph.S_ROTOR + i] = w }
    ph.run(s, p, cmd, 2500)
    assert_near(s[ph.S_POS + 2], z0, 1e-9)
    assert_near(s[ph.S_VEL + 2], 0.0, 1e-9)
    assert_near(s[ph.S_SPECIFIC + 2], x500.GRAVITY, 1e-9)
    assert_near(s[ph.S_OMEGA + 2], 0.0, 1e-12)
    assert_eq(s[ph.S_QUAT], 1.0)
}

fn test_motor_step_response_is_first_order_and_thrust_lags_one_step() -> void {
    let p = x500.params()
    let s = ph.initial_state(0.0, 0.0, 100.0)
    let target = 900.0
    let cmd: list[float] = [target, target, target, target]
    let up = math.exp(-x500.DT / x500.TIME_CONSTANT_UP)
    var prev = 0.0
    for n in 1..60 {
        let vz = s[ph.S_VEL + 2]
        ph.step(s, p, cmd)
        let thrust = 4.0 * x500.MOTOR_CONSTANT * prev * prev
        assert_near(s[ph.S_VEL + 2] - vz, x500.DT * (thrust / p[x500.P_MASS] - x500.GRAVITY), 1e-9)
        let w = target * (1.0 - up ** float(n))
        assert_near(s[ph.S_ROTOR], w, 1e-9)
        prev = s[ph.S_ROTOR]
    }
    let down = math.exp(-x500.DT / x500.TIME_CONSTANT_DOWN)
    let top = s[ph.S_ROTOR]
    for i in 0..4 { cmd[i] = 150.0 }
    for n in 1..30 {
        ph.step(s, p, cmd)
        assert_near(s[ph.S_ROTOR], 150.0 + (top - 150.0) * down ** float(n), 1e-9)
    }
}

fn test_speed_command_is_clamped_to_the_maximum() -> void {
    let p = x500.params()
    let s = ph.initial_state(0.0, 0.0, 100.0)
    let cmd: list[float] = [5000.0, 5000.0, 5000.0, 5000.0]
    ph.run(s, p, cmd, 400)
    assert_near(s[ph.S_ROTOR], x500.MAX_ROT_VELOCITY, 1e-6)
}

fn test_yaw_torque_follows_the_spin_directions() -> void {
    let p = x500.params()
    let s = ph.initial_state(0.0, 0.0, 100.0)
    let cmd: list[float] = [800.0, 800.0, 700.0, 700.0]
    for i in 0..4 { s[ph.S_ROTOR + i] = cmd[i] }
    ph.step(s, p, cmd)
    let tau = -(800.0 * 800.0 - 700.0 * 700.0) * 2.0 * x500.MOTOR_CONSTANT * x500.MOMENT_CONSTANT
    assert_near(s[ph.S_OMEGA + 2], x500.DT * tau / p[x500.P_IZZ], 1e-9)
    assert_true(s[ph.S_OMEGA + 2] < 0.0)
}

fn test_vehicle_settles_on_its_skids() -> void {
    let p = x500.params()
    let s = ph.initial_state()
    let cmd: list[float] = [0.0, 0.0, 0.0, 0.0]
    ph.run(s, p, cmd, 1000)
    assert_near(s[ph.S_POS + 2] - x500.com_height(), x500.SKID_DEPTH, 0.003)
    assert_near(s[ph.S_VEL + 2], 0.0, 1e-3)
    assert_near(s[ph.S_SPECIFIC + 2], x500.GRAVITY, 0.05)
    assert_eq(s[ph.S_CONTACTS], 4.0)
    assert_near(s[ph.S_POS], 0.0, 1e-3)
}

fn test_motor_mapping_follows_sim_gz_ec() -> void {
    assert_eq(x500.motor_speed(0.0, true), 150.0)
    assert_eq(x500.motor_speed(1.0, true), 1000.0)
    assert_eq(x500.motor_speed(0.5, false), 0.0)
    assert_eq(x500.motor_speed(1.5, true), 1000.0)
    assert_eq(x500.motor_speed(math.NAN, true), 150.0)
}

fn test_many_module_calls_into_compiled_code_survive_the_jit() -> void {
    let p = x500.params()
    let s = ph.initial_state(0.0, 0.0, 1000.0)
    let cmd: list[float] = [0.0, 0.0, 0.0, 0.0]
    for _k in 0..2000 { ph.step(s, p, cmd) }
    assert_near(s[ph.S_VEL + 2], -x500.GRAVITY * x500.DT * 2000.0, 1e-6)
}
