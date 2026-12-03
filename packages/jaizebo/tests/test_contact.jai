#: Contact dynamics against MuJoCo (box sliding with friction, a 10-box stack, Go2 standing under PD with elliptic
#: and pyramidal cones), stack stability over 10 s, contact forces at rest and energy of a tumbling free body.
from std.os import home_dir
import std.math as math
from std.io import read_file, Path
from std.json import parse as parse_json
from std.test import assert_true, assert_near
from jaizebo.phys.mjcf import load_mjcf, load_mjcf_string
from jaizebo.phys.multibody import Builder, JNT_FREE, GEOM_BOX, CONE_PYRAMIDAL
from jaizebo.phys.world import World

let _DIR = "packages/jaizebo/tests/golden/dynamics/"
let _GO2 = home_dir() + "/Developer/forks/mujoco_menagerie/unitree_go2/scene.xml"

fn _g(name: str) -> any { return parse_json(read_file(f"{_DIR}{name}.json")) }

fn _follow(w: World, name: str, free_bodies: int, tol: float) -> void {
    let g = _g(name)
    let tr = g["traj"]
    let frames = tr["frames"]
    let every = int(tr["every"])
    for k in 0..w.model.nq { w.qpos[k] = float(frames[0]["qpos"][k]) }
    for k in 0..w.model.nv { w.qvel[k] = float(frames[0]["qvel"][k]) }
    let sched = g.get("schedule", {})
    var worst = 0.0
    var step = 0
    for f in frames[1:] {
        for _s in 0..every {
            if sched.contains(str(step)) {
                let c = sched[str(step)]
                for a in 0..w.model.nu { w.ctrl[a] = float(c[a]) }
            }
            w.step()
            step += 1
        }
        for k in 0..w.model.nq { worst = max(worst, math.fabs(w.qpos[k] - float(f["qpos"][k]))) }
    }
    assert_true(worst < tol, f"{name}: worst qpos error {worst}")
    let cap = int(tr.get("max_iters", 100))
    assert_true(
        w.max_solver_iters <= max(cap + 3, 10),
        f"{name}: {w.max_solver_iters} newton iterations, mujoco {cap}"
    )
}

fn _go2(cone: int) -> World {
    let b = load_mjcf(_GO2)
    b.cone = cone
    for a in b.actuators {
        a.gain = 60.0
        a.bias = [0.0, -60.0, -3.0]
    }
    let w = World(b.build())
    w.reset(0)
    for i in 0..w.model.nu { w.ctrl[i] = w.qpos[7 + i] }
    return w
}

fn test_box_sliding_with_friction_matches_mujoco() -> void {
    let w = World(load_mjcf_string(_g("box_slide")["xml"]).build())
    _follow(w, "box_slide", 1, 1e-9)
    assert_true(w.qpos[0] > 0.2, "the box slid")
    assert_near(w.qvel[0], 0.0, 1e-6)
}

fn test_ten_box_stack_matches_mujoco() -> void {
    _follow(World(load_mjcf_string(_g("stack10")["xml"]).build()), "stack10", 10, 1e-9)
}

fn test_ten_box_stack_stays_stable_for_ten_seconds() -> void {
    let w = World(load_mjcf_string(_g("stack10")["xml"]).build())
    w.run(5000)
    for i in 0..10 {
        let o = 7 * i
        assert_true(
            math.fabs(w.qpos[o]) < 1e-3 and math.fabs(w.qpos[o + 1]) < 1e-3,
            f"box {i} drifted"
        )
        let below = if i == 0 { 0.0 } else { w.qpos[o - 5] + 0.1 }
        let gap = w.qpos[o + 2] - 0.1 - below
        assert_true(gap < 1e-4 and gap > -1e-3, f"box {i} penetration {gap}")
        assert_near(w.qpos[o + 3], 1.0, 1e-6)
    }
    for k in 0..w.model.nv { assert_true(math.fabs(w.qvel[k]) < 1e-3, f"qvel[{k}] = {w.qvel[k]}") }
    assert_true(w.ncon == 40, f"contacts {w.ncon}")
}

fn test_resting_box_contact_forces_carry_its_weight() -> void {
    let b = Builder("rest")
    b.add_geom("floor", 0, 0, [0.0, 0.0, 1.0])
    let body = b.add_body("box", 0, [0.0, 0.0, 0.1], [1.0, 0.0, 0.0, 0.0])
    b.add_joint("free", body, JNT_FREE)
    b.add_geom("box", body, GEOM_BOX, [0.1, 0.1, 0.1]).mass = 2.0
    let w = World(b.build())
    w.run(1000)
    var fz = 0.0
    for c in 0..w.ncon { fz += w.contact_force(c)[0] }
    assert_near(fz, 2.0 * 9.81, 1e-3)
}

fn test_tumbling_free_body_keeps_its_energy() -> void {
    let b = Builder("tumble")
    b.gravity = [0.0, 0.0, 0.0]
    b.timestep = 0.0005
    let body = b.add_body("b", 0, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 0.0])
    b.bodies[body].set_inertial(1.0, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.1, 0.2, 0.3])
    b.add_joint("free", body, JNT_FREE)
    let w = World(b.build())
    w.qvel[3] = 0.1
    w.qvel[4] = 3.0
    w.qvel[5] = 0.1
    let e0 = w.energy()
    w.run(20000)
    assert_near(w.energy(), e0, 0.01 * e0)
}

fn test_go2_standing_matches_mujoco_with_elliptic_cones() -> void {
    if not Path(_GO2).exists() { return }
    _follow(_go2(1), "go2_elliptic", 1, 1e-5)
}

fn test_go2_standing_matches_mujoco_with_pyramidal_cones() -> void {
    if not Path(_GO2).exists() { return }
    _follow(_go2(CONE_PYRAMIDAL), "go2_pyramidal", 1, 1e-6)
}

fn test_go2_dropped_with_spin_matches_mujoco() -> void {
    if not Path(_GO2).exists() { return }
    let w = _go2(1)
    _follow(w, "go2_drop", 1, 1e-4)
    assert_true(w.max_solver_iters > 1, "contacts made and broke under several newton iterations")
}

fn test_two_finger_grasp_lifts_a_box_like_mujoco() -> void {
    let w = World(load_mjcf_string(_g("grasp")["xml"]).build())
    _follow(w, "grasp", 1, 1e-4)
    assert_true(w.qpos[5] > 0.15, f"box lifted to {w.qpos[5]}")
}

fn test_stepping_is_deterministic_across_resets_and_worlds() -> void {
    let xml: str = _g("stack10")["xml"]
    let a = World(load_mjcf_string(xml).build())
    let b = World(load_mjcf_string(xml).build())
    a.qvel[0] = 0.3
    b.qvel[0] = 0.3
    a.run(700)
    b.run(700)
    let first = a.qpos.map(|x| x)
    for k in 0..a.model.nq { assert_true(a.qpos[k] == b.qpos[k], f"worlds differ at qpos[{k}]") }
    a.reset()
    a.qvel[0] = 0.3
    a.run(700)
    for k in 0..a.model.nq { assert_true(a.qpos[k] == first[k], f"rerun differs at qpos[{k}]") }
}
