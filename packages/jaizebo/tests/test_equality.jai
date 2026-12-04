#: Equality constraints (connect, weld, joint and tendon couplings), fixed tendons and tendon actuators against
#: MuJoCo 4.0.1 (`tools/make_dynamics_golden.py` `equality`): compiled eq_data, the equality rows of `forward` (J,
#: Jdot v corrected aref, D) and qacc at random states, trajectories, and the menagerie Panda with its hand.
from std.io import read_file
from std.json import parse as parse_json
from std.os import home_dir
from std.test import assert_true
from jaizebo.phys.mjcf import load_mjcf, load_mjcf_string
from jaizebo.phys.world import World

fn _g(name: str) -> any {
    return parse_json(read_file(f"packages/jaizebo/tests/golden/dynamics/{name}.json"))
}

fn _check_eq_data(w: World, g: any, tol: float) -> void {
    let m = w.model
    let gd = g["eq_data"]
    let stride = gd.len() // max(1, m.neq)
    for e in 0..m.neq {
        for k in 0..11 {
            let err = abs(m.eq_float[18 * e + k] - float(gd[stride * e + k]))
            assert_true(err < tol, f"eq {e} data[{k}] off by {err}")
        }
    }
}

fn _check_states(w: World, g: any) -> void {
    let m = w.model
    for st in g["states"] {
        for k in 0..m.nq { w.qpos[k] = float(st["qpos"][k]) }
        for k in 0..m.nv {
            w.qvel[k] = float(st["qvel"][k])
            w.qacc_warm[k] = 0.0
        }
        for k in 0..m.nu { w.ctrl[k] = float(st["ctrl"][k]) }
        w.forward()
        let ne = int(st["ne"])
        for r in 0..ne {
            assert_true(w.efc_type[r] == 0, f"row {r} is not an equality row")
            let dense: list[float] = [0.0] * m.nv
            for k in 0..w.efc_nnz[r] { dense[w.efc_ind[r * m.nv + k]] = w.efc_J[r * m.nv + k] }
            for c in 0..m.nv {
                let err = abs(dense[c] - float(st["J"][r * m.nv + c]))
                assert_true(err < 1e-13, f"J[{r}][{c}] off by {err}")
            }
            let a = float(st["aref"][r])
            assert_true(
                abs(w.efc_aref[r] - a) < 1e-10 * (1.0 + abs(a)),
                f"aref[{r}] {w.efc_aref[r]} vs {a}"
            )
            let d = float(st["D"][r])
            assert_true(abs(w.efc_D[r] - d) < 1e-12 * abs(d), f"D[{r}] {w.efc_D[r]} vs {d}")
        }
        for k in 0..m.nv {
            let q = float(st["qacc"][k])
            assert_true(abs(w.qacc[k] - q) < 1e-9 * (1.0 + abs(q)), f"qacc[{k}] {w.qacc[k]} vs {q}")
        }
    }
}

fn _check_traj(w: World, g: any, ctrl: list[float], tol: float) -> void {
    let m = w.model
    let tr = g["traj"]
    let frames = tr["frames"]
    let every = int(tr["every"])
    w.reset()
    for k in 0..m.nq { w.qpos[k] = float(frames[0]["qpos"][k]) }
    for k in 0..m.nv { w.qvel[k] = float(frames[0]["qvel"][k]) }
    for k in 0..ctrl.len() { w.ctrl[k] = ctrl[k] }
    var worst = 0.0
    for f in frames[1:] {
        w.run(every)
        for k in 0..m.nq { worst = max(worst, abs(w.qpos[k] - float(f["qpos"][k]))) }
    }
    assert_true(worst < tol, f"trajectory qpos off by {worst}")
}

fn _scene(name: str, ctrl: list[float], tol: float) -> void {
    let g = _g(name)
    let w = World(load_mjcf_string(g["xml"]).build())
    assert_true(w.model.neq > 0, "no equality constraints loaded")
    _check_eq_data(w, g, 1e-12)
    _check_states(w, g)
    _check_traj(w, g, ctrl, tol)
}

fn test_connect_matches_mujoco() -> void { _scene("eq_connect", [], 1e-8) }

fn test_weld_with_computed_and_given_relpose_matches_mujoco() -> void {
    _scene("eq_weld", [], 1e-10)
}

fn test_joint_coupling_polynomial_matches_mujoco() -> void { _scene("eq_joint", [], 1e-12) }

#: From 0.55 s some steps take two Newton iterations; the line search is not MuJoCo's bracketing search, so the two stop
#: at different points within the line-search tolerance there (about 1e-5 m here); until then the match is 1e-17.
fn test_fixed_tendons_tendon_actuator_and_tendon_equality_match_mujoco() -> void {
    _scene("eq_tendon", [0.15, 0.3], 2e-5)
}

fn test_panda_with_hand_matches_mujoco() -> void {
    let path = home_dir() + "/Developer/forks/mujoco_menagerie/franka_emika_panda/scene.xml"
    if __prim__.io_stat(path) is null { return }
    let g = _g("panda_hand")
    let w = World(load_mjcf(path).build())
    let m = w.model
    assert_true(m.neq == 1 and m.ntendon == 1, f"neq {m.neq} ntendon {m.ntendon}")
    _check_eq_data(w, g, 1e-12)
    let frames = g["traj"]["frames"]
    let every = int(g["traj"]["every"])
    w.reset(0)
    var worst = 0.0
    var step = 0
    for f in frames[1:] {
        if step == 500 { w.ctrl[m.nu - 1] = 0.0 }
        w.run(every)
        step += every
        for k in 0..m.nq { worst = max(worst, abs(w.qpos[k] - float(f["qpos"][k]))) }
    }
    assert_true(worst < 1e-8, f"panda trajectory qpos off by {worst}")
}
