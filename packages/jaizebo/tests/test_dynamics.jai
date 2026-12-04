#: Smooth dynamics against MuJoCo: kinematics, mass matrix, bias forces, ABA and CRBA accelerations at random states,
#: model constants (invweight0, meaninertia) and Euler trajectories of hand-built chains with every joint type.
from std.os import home_dir
import std.math as math
from std.io import read_file, Path
from std.json import parse as parse_json
from std.test import assert_true, assert_near
from jaizebo.phys.multibody import Builder, JNT_FREE, JNT_BALL, JNT_SLIDE, JNT_HINGE, INT_EULER
from jaizebo.phys.mjcf import load_mjcf, load_mjcf_string
from jaizebo.phys.world import World
import jaizebo.phys.kernels as sm

let _DIR = "packages/jaizebo/tests/golden/dynamics/"

fn _g(name: str) -> any { return parse_json(read_file(f"{_DIR}{name}.json")) }

fn _fl(x: any) -> list[float] {
    let out: list[float] = [0.0] * x.len()
    for i in 0..x.len() { out[i] = float(x[i]) }
    return out
}

fn _close(got: list[float], want: any, tol: float, what: str) -> void {
    var worst = 0.0
    for i in 0..want.len() {
        let e = math.fabs(got[i] - float(want[i])) / (1.0 + math.fabs(float(want[i])))
        if e > worst { worst = e }
    }
    assert_true(worst < tol, f"{what}: worst relative error {worst}")
}

fn _body(
    b: Builder,
    name: str,
    parent: int,
    pos: list[float],
    quat: list[float],
    m: float,
    ipos: list[float],
    iquat: list[float],
    inert: list[float]
) -> int {
    let i = b.add_body(name, parent, pos, quat)
    b.bodies[i].set_inertial(m, ipos, iquat, inert)
    return i
}

fn _chain() -> World {
    let b = Builder("chain")
    let a = _body(
        b,
        "a",
        0,
        [0.1, 0.2, 1.0],
        [0.9, 0.1, 0.2, 0.3],
        1.3,
        [0.01, 0.02, -0.1],
        [0.8, 0.3, 0.1, 0.2],
        [0.03, 0.02, 0.01]
    )
    let j1 = b.add_joint("j1", a, JNT_HINGE)
    j1.axis = [0.0, 1.0, 0.0]
    j1.pos = [0.0, 0.0, 0.05]
    j1.damping = 0.3
    j1.armature = 0.02
    let bb = _body(
        b,
        "b",
        a,
        [0.0, 0.1, -0.3],
        [0.7, 0.7, 0.0, 0.0],
        0.7,
        [0.0, 0.0, -0.12],
        [1.0, 0.0, 0.0, 0.0],
        [0.01, 0.012, 0.004]
    )
    let j2 = b.add_joint("j2", bb, JNT_HINGE)
    j2.axis = [1.0, 0.3, 0.0]
    j2.pos = [0.02, 0.0, 0.0]
    let j3 = b.add_joint("j3", bb, JNT_SLIDE)
    j3.axis = [0.0, 0.0, 1.0]
    j3.stiffness = 20.0
    j3.springref = 0.05
    let c = _body(
        b,
        "c",
        bb,
        [0.0, 0.0, -0.25],
        [1.0, 0.0, 0.0, 0.0],
        0.4,
        [0.03, 0.0, -0.05],
        [1.0, 0.2, 0.0, 0.0],
        [0.004, 0.003, 0.002]
    )
    let j4 = b.add_joint("j4", c, JNT_BALL)
    j4.pos = [0.0, 0.0, 0.02]
    j4.damping = 0.1
    let f = _body(
        b,
        "f",
        0,
        [1.0, 0.0, 2.0],
        [1.0, 0.0, 0.0, 0.0],
        2.0,
        [0.05, 0.0, 0.0],
        [0.9, 0.0, 0.4, 0.1],
        [0.05, 0.04, 0.03]
    )
    b.add_joint("free", f, JNT_FREE)
    let g = _body(
        b,
        "g",
        f,
        [0.3, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        0.5,
        [0.0, 0.0, -0.1],
        [1.0, 0.0, 0.0, 0.0],
        [0.005, 0.005, 0.001]
    )
    let j5 = b.add_joint("j5", g, JNT_HINGE)
    j5.damping = 0.05
    return World(b.build())
}

fn _pendulum(double: bool) -> World {
    let b = Builder("pendulum")
    b.timestep = 0.001
    let p1 = _body(b, "p1", 0, [0.0, 0.0, if double {
        2.0
    } else {
        1.0
    }], [1.0, 0.0, 0.0, 0.0], 1.0, [0.0, 0.0, -0.5], [1.0, 0.0, 0.0, 0.0], if double {
        [0.02, 0.02, 0.001]
    } else {
        [0.01, 0.01, 0.001]
    })
    b.add_joint("h1", p1, JNT_HINGE).axis = [0.0, 1.0, 0.0]
    if double {
        let p2 = _body(
            b,
            "p2",
            p1,
            [0.0, 0.0, -1.0],
            [1.0, 0.0, 0.0, 0.0],
            1.0,
            [0.0, 0.0, -0.5],
            [1.0, 0.0, 0.0, 0.0],
            [0.02, 0.02, 0.001]
        )
        b.add_joint("h2", p2, JNT_HINGE).axis = [0.0, 1.0, 0.0]
    }
    return World(b.build())
}

fn _check_states(w: World, gold: any) -> void {
    let nv = w.model.nv
    for st in gold["states"] {
        let qp = _fl(st["qpos"])
        let qv = _fl(st["qvel"])
        for k in 0..w.model.nq { w.qpos[k] = qp[k] }
        for k in 0..nv { w.qvel[k] = qv[k] }
        w.forward()
        _close(w.xpos, st["xpos"], 1e-12, "xpos")
        _close(w.qfrc_bias, st["qfrc_bias"], 1e-11, "qfrc_bias")
        _close(w.qfrc_passive, st["qfrc_passive"], 1e-11, "qfrc_passive")
        _close(w.qacc_smooth, st["qacc_smooth"], 1e-9, "qacc_smooth (ABA)")
        w.compute_mass()
        _close(w.M, st["M"], 1e-12, "M")
        let x: list[float] = [0.0] * nv
        for k in 0..nv { x[k] = w.qfrc_smooth[k] }
        sm.solve(nv, w.model.dof_parentid, w.L, w.Dinv, x, 0)
        _close(x, st["qacc_smooth"], 1e-9, "qacc_smooth (CRBA+LDL)")
    }
}

fn _check_consts(w: World, gold: any) -> void {
    let c = gold["consts"]
    _close(w.model.dof_invweight0, c["dof_invweight0"], 1e-9, "dof_invweight0")
    let want = c["body_invweight0"]
    for b in 0..w.model.nbody {
        if w.model.body_mass[b] <= 0.0 { continue }
        _close(
            w.model.body_invweight0[2 * b:2 * b + 2],
            want[2 * b:2 * b + 2],
            1e-9,
            f"body_invweight0 of {b}"
        )
    }
    assert_near(
        w.model.meaninertia,
        float(c["meaninertia"]),
        1e-9 * (1.0 + float(c["meaninertia"]))
    )
}

fn _check_traj(w: World, gold: any, tol: float) -> void {
    let tr = gold["traj"]
    let frames = tr["frames"]
    let every = int(tr["every"])
    let q0 = _fl(frames[0]["qpos"])
    let v0 = _fl(frames[0]["qvel"])
    for k in 0..w.model.nq { w.qpos[k] = q0[k] }
    for k in 0..w.model.nv { w.qvel[k] = v0[k] }
    for f in frames[1:] {
        w.run(every)
        _close(w.qpos, f["qpos"], tol, f"qpos at t={f['t']}")
    }
}

fn test_chain_matches_mujoco_at_random_states() -> void {
    let w = _chain()
    let g = _g("chain")
    _check_consts(w, g)
    _check_states(w, g)
}

fn test_chain_trajectory_matches_mujoco() -> void {
    _check_traj(_chain(), _g("chain"), 1e-8)
}

fn test_pendulum_trajectory_matches_mujoco() -> void {
    let w = _pendulum(false)
    let g = _g("pendulum")
    _check_states(w, g)
    _check_traj(w, g, 1e-9)
}

fn test_panda_matches_mujoco_including_joint_limits() -> void {
    let path = home_dir() + "/Developer/forks/mujoco_menagerie/franka_emika_panda/panda_nohand.xml"
    if not Path(path).exists() { return }
    let b = load_mjcf(path)
    b.integrator = INT_EULER
    for a in b.actuators {
        a.gain = 0.0
        a.bias = [0.0, 0.0, 0.0]
    }
    let w = World(b.build())
    let g = _g("panda_nohand")
    _check_consts(w, g)
    _check_states(w, g)
    _check_traj(w, g, 1e-6)
}

fn test_step_runs_compiled_code_only() -> void {
    let w = _chain()
    w.run(5)
    let before = __prim__.tier_stats()
    w.run(20)
    let after = __prim__.tier_stats()
    assert_true(
        after[0] == before[0] + 1,
        f"run(20) made {after[0] - before[0]} compiled entries, want one"
    )
    assert_true(after[1] == before[1], f"fallbacks to the interpreter: {after[1] - before[1]}")
}

fn test_energy_is_conserved_without_damping() -> void {
    let w = _pendulum(true)
    w.qpos[0] = 1.2
    w.qpos[1] = -0.5
    let e0 = w.energy()
    w.run(10000)
    let e1 = w.energy()
    assert_true(
        math.fabs(e1 - e0) < 0.02 * math.fabs(e0) + 0.05,
        f"energy drift {e1 - e0} from {e0}"
    )
}

fn test_double_pendulum_trajectory_matches_mujoco() -> void {
    let w = _pendulum(true)
    let g = _g("double_pendulum")
    _check_states(w, g)
    _check_traj(w, g, 1e-6)
}

fn _rk4_matches(name: str, tol: float) -> void {
    let g = _g(f"{name}_rk4")
    let w = World(load_mjcf_string(g["xml"]).build())
    assert_true(w.model.integrator == 1, f"{name}: integrator {w.model.integrator}")
    _check_traj(w, g, tol)
}

fn test_rk4_chain_with_ball_and_free_joints_matches_mujoco() -> void { _rk4_matches("chain", 1e-9) }

fn test_rk4_double_pendulum_matches_mujoco() -> void { _rk4_matches("double_pendulum", 1e-7) }

fn test_rk4_tumbling_free_body_matches_mujoco() -> void { _rk4_matches("tumble", 1e-10) }

fn test_rk4_sliding_box_with_contact_matches_mujoco() -> void { _rk4_matches("box_slide", 1e-9) }
