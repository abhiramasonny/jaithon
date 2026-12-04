#: The trot controller on the Menagerie Go2: it finds four legs, holds its standing height and walks forward upright
#: (skipped when mujoco_menagerie is not checked out).
import std.os as os
from std.io import Path
from jaizebo.gait import Trot
from jaizebo.phys.mjcf import load_mjcf
from jaizebo.phys.world import World
from std.test import assert_eq, assert_true

fn _go2() -> World? {
    let root = os.env("MENAGERIE") ?? f"{os.home_dir()}/Developer/forks/mujoco_menagerie"
    let path = f"{root}/unitree_go2/scene.xml"
    if not Path(path).is_file() { return null }
    let w = World(load_mjcf(path).build())
    w.reset(w.model.key_id("home"))
    return w
}

fn test_go2_trots_forward_at_standing_height() {
    let maybe = _go2()
    if maybe is null { return }
    let w: World = maybe
    let trot = Trot(w, 0)
    assert_eq(trot.leg_count(), 4)
    trot.kp = 140.0
    trot.kd = 2.6
    trot.height = 0.29
    let dt = w.model.opt[0]
    var low = 1.0
    for _i in 0..int(5.0 / dt) {
        let t = w.time
        trot.gait = min(1.0, max(0.0, t - 1.0))
        trot.speed = 0.8 * min(1.0, max(0.0, (t - 1.5) / 1.5))
        trot.control(t)
        w.step()
        if t > 1.0 { low = min(low, w.qpos[2]) }
    }
    assert_true(w.qpos[0] > 0.8, f"walked {w.qpos[0]} m")
    assert_true(low > 0.24, f"lowest base height {low}")
    assert_true(w.qpos[3] > 0.97, "stays upright and on heading")
}
