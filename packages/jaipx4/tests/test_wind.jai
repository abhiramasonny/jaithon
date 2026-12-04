#: The wind input JaiPX4's wind scenario uses in jaiZebo's x500 (gz's motor model sees rotor velocity relative
#: to the wind): zero wind is bit-identical to before, wind drags a hovering x500 downwind and only through the rotors.
import std.math as math
import jaizebo.physics as ph
import jaizebo.x500 as x500
from std.test import assert_eq, assert_true

fn _hover(p: list[float], steps: int) -> list[float] {
    let w = math.sqrt(p[x500.P_MASS] * x500.GRAVITY / (4.0 * p[x500.P_KF]))
    let s = ph.initial_state(0.0, 0.0, 50.0)
    let cmd: list[float] = [w, w, w, w]
    for k in 0..4 { s[ph.S_ROTOR + k] = w }
    ph.run(s, p, cmd, steps)
    return s
}

fn test_zero_wind_is_the_default_and_changes_nothing() -> void {
    let p = x500.params()
    assert_eq(p[x500.P_WIND], 0.0)
    assert_eq(p.len(), x500.P_SIZE)
    let a = _hover(p, 500)
    let q = x500.params()
    q[x500.P_WIND] = 0.0
    let b = _hover(q, 500)
    for i in 0..ph.S_SIZE { assert_eq(a[i], b[i]) }
}

fn test_wind_pushes_a_hovering_x500_downwind() -> void {
    let p = x500.params()
    p[x500.P_WIND] = 5.0
    p[x500.P_WIND + 1] = 2.0
    let s = _hover(p, 250)
    assert_true(s[ph.S_VEL] > 0.01)
    assert_true(s[ph.S_VEL + 1] > 0.004)
    assert_true(s[ph.S_VEL] > 2.0 * s[ph.S_VEL + 1])
}

fn test_wind_has_no_effect_with_rotors_stopped() -> void {
    let p = x500.params()
    p[x500.P_WIND] = 10.0
    let s = ph.initial_state(0.0, 0.0, 100.0)
    let cmd: list[float] = [0.0, 0.0, 0.0, 0.0]
    ph.run(s, p, cmd, 100)
    assert_eq(s[ph.S_VEL], 0.0)
}
