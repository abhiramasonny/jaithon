#: Go2 trotting against MuJoCo 4.0.1: the same open-loop target table (tools/make_dynamics_golden.py `walk`) drives PD
#: joint servos for 6 s; the whole trajectory, the gait (distance, height, uprightness) and the per-step Newton
#: iteration counts must agree step for step in total, for elliptic and pyramidal cones. Skipped when the menagerie checkout is absent.
from std.io import read_file
from std.json import parse as parse_json
from std.os import home_dir
from std.test import assert_near, assert_true
from jaizebo.phys.mjcf import load_mjcf
from jaizebo.phys.multibody import CONE_PYRAMIDAL
from jaizebo.phys.world import World

let _SCENE = home_dir() + "/Developer/forks/mujoco_menagerie/unitree_go2/scene.xml"

fn _walk(cone: str, tol: float) -> void {
    if __prim__.io_stat(_SCENE) is null { return }
    let g = parse_json(read_file(f"packages/jaizebo/tests/golden/dynamics/go2_walk_{cone}.json"))
    let b = load_mjcf(_SCENE)
    if cone == "pyramidal" { b.cone = CONE_PYRAMIDAL }
    for a in b.actuators {
        a.gain = 60.0
        a.bias = [0.0, -60.0, -3.0]
    }
    let w = World(b.build())
    w.reset(0)
    let tab = g["table"]
    let hold = int(g["hold"])
    let frames = g["frames"]
    let hist: list[int] = [0] * 12
    var worst = 0.0
    var fi = 1
    var zsum = 0.0
    var zmin = 9.0
    for r in 0..tab.len() // 12 {
        for i in 0..12 { w.ctrl[i] = float(tab[12 * r + i]) }
        for _s in 0..hold {
            w.run(1)
            hist[min(11, w.solver_iters)] += 1
            zsum += w.qpos[2]
            zmin = min(zmin, w.qpos[2])
            if w.steps % 10 == 0 {
                let f = frames[fi]
                for k in 0..w.model.nq { worst = max(worst, abs(w.qpos[k] - float(f["qpos"][k]))) }
                fi += 1
            }
        }
    }
    assert_true(worst < tol, f"{cone}: max qpos error {worst} over 6 s")
    let s = g["stats"]
    assert_true(w.qpos[0] > 0.9, f"{cone}: walked {w.qpos[0]} m")
    assert_near(w.qpos[0], float(s["x"]), 1e-3)
    assert_near(w.qpos[1], float(s["y"]), 1e-3)
    assert_near(zsum / w.steps, float(s["z_mean"]), 1e-4)
    assert_near(zmin, float(s["z_min"]), 1e-4)
    let up = 1.0 - 2.0 * (w.qpos[4] * w.qpos[4] + w.qpos[5] * w.qpos[5])
    assert_near(up, float(s["up"]), 1e-4)
    var diff = 0
    for k in 0..12 { diff += abs(hist[k] - int(g["iters"][k])) }
    assert_true(diff == 0, f"{cone}: iteration histogram {hist} vs MuJoCo {g['iters']}")
}

fn test_go2_trot_matches_mujoco_with_elliptic_cones() -> void { _walk("elliptic", 1e-12) }

fn test_go2_trot_matches_mujoco_with_pyramidal_cones() -> void { _walk("pyramidal", 1e-12) }
