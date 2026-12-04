#: Hooks for gz-sim systems: per-body external wrenches and runtime equality switching against MuJoCo 4.0.1
#: (tools/make_gz_golden.py), and velocity servos solved together with contact friction.
import std.math as math
from std.io import read_file
from std.json import parse
from std.test import assert_eq, assert_true
from jaizebo.phys.mjcf import load_mjcf_string
from jaizebo.phys.world import World

let _DIR = "packages/jaizebo/tests/golden/dynamics/"

fn _replay(name: str, schedule: fn(World, int) -> void) -> float {
    let g = parse(read_file(f"{_DIR}{name}.json"))
    let w = World(load_mjcf_string(g["xml"]).build())
    let every = int(g["every"])
    var worst = 0.0
    var k = 0
    for f in g["frames"][1:] {
        for _s in 0..every {
            schedule(w, k)
            w.run(1)
            k += 1
        }
        for i in 0..w.model.nq { worst = max(worst, math.fabs(w.qpos[i] - float(f["qpos"][i]))) }
    }
    return worst
}

fn _xfrc(w: World, k: int) -> void {
    let t = 0.002 * k
    for i in 0..w.xfrc_applied.len() { w.xfrc_applied[i] = 0.0 }
    let a = [2.0 * math.sin(3.0 * t), 1.0, 3.0 + math.cos(2.0 * t), 0.1, -0.2, 0.05]
    let b = [0.0, 0.4, 1.0, 0.03 * math.sin(5.0 * t), 0.0, 0.01]
    for i in 0..6 {
        w.xfrc_applied[6 + i] = a[i]
        w.xfrc_applied[18 + i] = b[i]
    }
}

fn _eq(w: World, k: int) -> void {
    w.set_eq_active(0, not (k >= 250 and k < 500))
    w.set_eq_active(1, k < 400)
}

fn test_external_body_wrenches_match_mujoco() -> void {
    let e = _replay("xfrc", _xfrc)
    assert_true(e < 1e-9, f"xfrc: worst qpos error {e}")
}

fn test_switching_equalities_at_runtime_matches_mujoco() -> void {
    let e = _replay("eq_toggle", _eq)
    assert_true(e < 1e-9, f"eq_toggle: worst qpos error {e}")
}

fn test_reset_restores_equalities_and_clears_wrenches() -> void {
    let g = parse(read_file(f"{_DIR}eq_toggle.json"))
    let w = World(load_mjcf_string(g["xml"]).build())
    w.set_eq_active(0, false)
    w.xfrc_applied[6] = 5.0
    w.reset()
    assert_true(w.eq_active(0), "weld back on")
    assert_eq(w.xfrc_applied[6], 0.0)
}

let _SLED = """<mujoco><option timestep="0.002"/><worldbody><geom type="plane" size="5 5 0.1"/>
<body pos="0 0 0.05"><joint name="x" type="slide" axis="1 0 0"/><joint name="z" type="slide" axis="0 0 1"/>
<geom type="box" size="0.1 0.1 0.05" mass="2"/></body></worldbody></mujoco>"""

fn _sled(limit: float, stiff: bool = false) -> World {
    let w = World(load_mjcf_string(_SLED).build())
    if stiff {
        w.servo_solimp[0] = 0.99
        w.servo_solimp[1] = 0.999
    }
    w.servo_vel[0] = 0.5
    w.servo_force[0] = limit
    w.run(500)
    return w
}

fn _servo_rows(w: World) -> int { return [r for r in 0..w.nefc if w.efc_type[r] == 1].len() }

fn test_velocity_servo_is_solved_with_contact_friction() -> void {
    let strong = _sled(40.0)
    assert_true(
        math.fabs(strong.qvel[0] - 0.5) < 5e-3,
        f"servo reaches its speed against friction: {strong.qvel[0]}"
    )
    let stiff = _sled(40.0, true)
    assert_true(
        math.fabs(stiff.qvel[0] - 0.5) < 5e-4,
        f"a stiffer servo tracks closer: {stiff.qvel[0]}"
    )
    let weak = _sled(10.0)
    assert_true(
        math.fabs(weak.qvel[0]) < 1e-2,
        f"a servo weaker than friction (19.6 N) only creeps (soft contact): {weak.qvel[0]}"
    )
    let off = _sled(0.0)
    assert_eq(_servo_rows(strong), 1)
    assert_eq(_servo_rows(off), 0)
}
