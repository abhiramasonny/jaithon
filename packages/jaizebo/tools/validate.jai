#: Compare jaiZebo trajectories with MuJoCo's (goldens from make_dynamics_golden.py) and print errors per model.
#: Run: `jaithon run packages/jaizebo/tools/validate.jai` from the repository root.
from std.os import home_dir
import std.math as math
from std.io import read_file, Path
from std.json import parse as parse_json
from jaizebo.phys.mjcf import load_mjcf, load_mjcf_string
from jaizebo.phys.multibody import Builder, INT_EULER, CONE_PYRAMIDAL
from jaizebo.phys.world import World

let _DIR = "packages/jaizebo/tests/golden/dynamics/"
let _MENAGERIE = home_dir() + "/Developer/forks/mujoco_menagerie/"

fn _go2(cone: int, kp: float, kd: float) -> World {
    let b = load_mjcf(_MENAGERIE + "unitree_go2/scene.xml")
    b.cone = cone
    for a in b.actuators {
        a.gain = kp
        a.bias = [0.0, -kp, -kd]
    }
    let w = World(b.build())
    w.reset(0)
    for i in 0..w.model.nu { w.ctrl[i] = w.qpos[7 + i] }
    return w
}

#: Step `w` along golden `name`, comparing qpos every frame; returns (max position error, max joint error, final base error).
pub fn compare(w: World, name: str, free_bodies: int) -> (float, float, float) {
    let g = parse_json(read_file(f"{_DIR}{name}.json"))
    let tr = g["traj"]
    let frames = tr["frames"]
    let every = int(tr["every"])
    for k in 0..w.model.nq { w.qpos[k] = float(frames[0]["qpos"][k]) }
    for k in 0..w.model.nv { w.qvel[k] = float(frames[0]["qvel"][k]) }
    let sched = g.get("schedule", {})
    var pmax = 0.0
    var jmax = 0.0
    var last = 0.0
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
        let q = f["qpos"]
        var pe = 0.0
        for b in 0..free_bodies {
            var e = 0.0
            for k in 0..3 {
                let d = w.qpos[7 * b + k] - float(q[7 * b + k])
                e += d * d
            }
            pe = max(pe, math.sqrt(e))
        }
        var je = 0.0
        for k in 7 * free_bodies..w.model.nq { je = max(je, math.fabs(w.qpos[k] - float(q[k]))) }
        pmax = max(pmax, pe)
        jmax = max(jmax, je)
        last = pe
    }
    return (pmax, jmax, last)
}

fn _report(label: str, r: (float, float, float)) -> void {
    let (p, j, l) = r
    print(
        f"{label:<28} max position error {p:.3e} m, max joint error {j:.3e}, final position error {l:.3e} m"
    )
}

fn main() -> void {
    for name in ["box_slide", "stack10"] {
        let g = parse_json(read_file(f"{_DIR}{name}.json"))
        let b = load_mjcf_string(g["xml"])
        let w = World(b.build())
        _report(name, compare(w, name, if name == "stack10" { 10 } else { 1 }))
    }
    _report(
        "grasp and lift",
        compare(
            World(load_mjcf_string(parse_json(read_file(f"{_DIR}grasp.json"))["xml"]).build()),
            "grasp",
            1
        )
    )
    if Path(_MENAGERIE).exists() {
        let d = _go2(1, 60.0, 3.0)
        _report("go2 dropped with spin", compare(d, "go2_drop", 1))
        print(
            f"  newton iterations: max {d.max_solver_iters} (mujoco {parse_json(read_file(f'{_DIR}go2_drop.json'))['traj']['max_iters']})"
        )
        _report("go2 elliptic (PD stand)", compare(_go2(1, 60.0, 3.0), "go2_elliptic", 1))
        _report(
            "go2 pyramidal (PD stand)",
            compare(_go2(CONE_PYRAMIDAL, 60.0, 3.0), "go2_pyramidal", 1)
        )
    }
}
