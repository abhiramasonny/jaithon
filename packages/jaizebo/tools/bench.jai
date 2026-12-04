#: jaiZebo's single-thread step time on the models `bench_mujoco.py` runs (same options, same PD stand for Go2).
#: Run: `jaithon run packages/jaizebo/tools/bench.jai [steps] [reps] [model]` from the repository root.
import std.os as os
from std.io import read_file
from std.json import parse as parse_json
from std.time import monotonic_ns
from jaizebo.phys.mjcf import load_mjcf, load_mjcf_string
from jaizebo.phys.multibody import Builder, CONE_PYRAMIDAL
from jaizebo.phys.world import World

let _MENAGERIE = os.home_dir() + "/Developer/forks/mujoco_menagerie/"
let _DIR = "packages/jaizebo/tests/golden/dynamics/"

fn _pd(b: Builder) -> Builder {
    for a in b.actuators {
        a.gain = 60.0
        a.bias = [0.0, -60.0, -3.0]
    }
    return b
}

var _only = ""

fn _bench(name: str, b: Builder, key: int, hold: bool, steps: int, reps: int) -> void {
    if _only != "" and name != _only { return }
    let w = World(b.build())
    var best = 1e9
    for _r in 0..reps {
        if key >= 0 { w.reset(key) } else { w.reset() }
        if hold {
            for i in 0..w.model.nu { w.ctrl[i] = w.model.key_qpos[0][7 + i] }
        }
        w.run(200)
        let t0 = monotonic_ns()
        w.run(steps)
        let dt = (monotonic_ns() - t0) / 1e9 / steps
        if dt < best { best = dt }
    }
    let h = w.model.opt[0]
    print(f"{name:<22} {best * 1e6:8.2f} us/step  rtf {h / best:8.1f}  ncon {w.ncon} nefc {w.nefc}")
}

fn main() -> void {
    let args = os.argv()
    var steps = 5000
    var reps = 5
    for (k, a) in args.enumerate() {
        if a.ends_with("bench.jai") and args.len() > k + 1 {
            steps = int(args[k + 1])
            if args.len() > k + 2 { reps = int(args[k + 2]) }
            if args.len() > k + 3 { _only = args[k + 3] }
        }
    }
    _bench("go2_stand", _pd(load_mjcf(_MENAGERIE + "unitree_go2/scene.xml")), 0, true, steps, reps)
    let gp = _pd(load_mjcf(_MENAGERIE + "unitree_go2/scene.xml"))
    gp.cone = CONE_PYRAMIDAL
    _bench("go2_stand_pyramidal", gp, 0, true, steps, reps)
    _bench(
        "stack10",
        load_mjcf_string(parse_json(read_file(_DIR + "stack10.json"))["xml"]),
        -1,
        false,
        steps,
        reps
    )
    _bench(
        "box_slide",
        load_mjcf_string(parse_json(read_file(_DIR + "box_slide.json"))["xml"]),
        0,
        false,
        steps,
        reps
    )
    let p = load_mjcf(_MENAGERIE + "franka_emika_panda/panda_nohand.xml")
    for a in p.actuators {
        a.gain = 0.0
        a.bias = [0.0, 0.0, 0.0]
    }
    _bench("panda_zero_torque", p, 0, false, steps, reps)
    _bench(
        "panda_scene",
        load_mjcf(_MENAGERIE + "franka_emika_panda/scene.xml"),
        0,
        false,
        steps,
        reps
    )
}
