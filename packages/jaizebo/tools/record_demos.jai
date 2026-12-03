#: Record the demo videos in packages/jaizebo/media/: a toppling box tower, a resting 10-box stack, a limp Franka Panda falling
#: and a Unitree Go2 standing under a PD hold of its home keyframe (the last two need mujoco_menagerie checked out).
from std.io import Path
from std.time import monotonic_ns
import std.os as os
from jaizebo.phys.mjcf import load_mjcf
from jaizebo.phys.multibody import Builder, GEOM_BOX, GEOM_PLANE, GEOM_SPHERE, JNT_FREE
from jaizebo.phys.world import World
from jaizebo.viewer import record
from std.linalg import vec3
from std.render import Camera, OrbitCamera

fn _tower() -> World {
    let b = Builder("tower")
    b.add_geom("floor", 0, GEOM_PLANE, [0.0, 0.0, 1.0])
    for i in 0..10 {
        let body = b.add_body(f"box{i}", 0, [0.025 * i, 0.0, 0.1 + 0.2 * i], [1.0, 0.0, 0.0, 0.0])
        b.add_joint(f"box{i}_free", body, JNT_FREE)
        let g = b.add_geom(f"box{i}_geom", body, GEOM_BOX, [0.1, 0.1, 0.1])
        g.rgba = [0.85, 0.35 + 0.04 * i, 0.2, 1.0]
    }
    let ball = b.add_body("ball", 0, [-1.2, 0.0, 0.25], [1.0, 0.0, 0.0, 0.0])
    b.add_joint("ball_free", ball, JNT_FREE)
    b.add_geom("ball_geom", ball, GEOM_SPHERE, [0.15]).rgba = [0.2, 0.4, 0.9, 1.0]
    let w = World(b.build())
    let d = w.model.jnt_dofadr[w.model.joint_id("ball_free")]
    w.qvel[d] = 3.0
    return w
}

fn _stack() -> World {
    let b = Builder("stack")
    b.add_geom("floor", 0, GEOM_PLANE, [0.0, 0.0, 1.0])
    for i in 0..10 {
        let body = b.add_body(f"box{i}", 0, [0.0, 0.0, 0.1 + 0.2 * i], [1.0, 0.0, 0.0, 0.0])
        b.add_joint(f"box{i}_free", body, JNT_FREE)
        b.add_geom(f"box{i}_geom", body, GEOM_BOX, [0.1, 0.1, 0.1]).rgba = [
            0.3 + 0.06 * i,
            0.5,
            0.85 - 0.05 * i,
            1.0,
        ]
    }
    return World(b.build())
}

fn _panda(path: str) -> World {
    let w = World(load_mjcf(path).build())
    let m = w.model
    w.reset(m.key_id("home"))
    for a in 0..m.nu {
        m.actuator_gain[a] = 0.0
        for k in 0..3 { m.actuator_bias[3 * a + k] = 0.0 }
    }
    return w
}

fn _go2(path: str, kp: float, kd: float) -> World {
    let w = World(load_mjcf(path).build())
    let m = w.model
    let key = m.key_id("home")
    w.reset(key)
    for a in 0..m.nu {
        m.actuator_gain[a] = kp
        m.actuator_bias[3 * a] = 0.0
        m.actuator_bias[3 * a + 1] = -kp
        m.actuator_bias[3 * a + 2] = -kd
        m.actuator_ctrllimited[a] = 0
        w.ctrl[a] = m.key_qpos[key][m.jnt_qposadr[m.actuator_jnt[a]]]
    }
    return w
}

fn _take(name: str, w: World, out: str, seconds: float, camera: Camera? = null) -> void {
    let t0 = monotonic_ns()
    let n = record(w, out, seconds, fps: 30, width: 960, height: 540, camera: camera)
    let wall = (monotonic_ns() - t0) / 1e9
    print(f"{name}: {n} frames, {w.time:.2f} s sim in {wall:.1f} s wall -> {out}")
}

let script = os.argv().filter(|a| a.ends_with("record_demos.jai"))[0]
let here = Path(script).parent().parent().to_str()
let media = f"{here}/media"
let _mk = os.run_checked(["mkdir", "-p", media])
let menagerie = os.env("MENAGERIE") ?? f"{os.home_dir()}/Developer/forks/mujoco_menagerie"
_take(
    "tower",
    _tower(),
    f"{media}/box_tower.mp4",
    4.0,
    OrbitCamera(vec3(0.8, 0.0, 0.6), 5.5, -0.9, 0.35).camera
)
_take(
    "stack",
    _stack(),
    f"{media}/box_stack.mp4",
    4.0,
    OrbitCamera(vec3(0.0, 0.0, 1.0), 5.0, -0.9, 0.25).camera
)
let panda = f"{menagerie}/franka_emika_panda/panda_nohand.xml"
if Path(panda).exists() {
    _take(
        "panda",
        _panda(panda),
        f"{media}/panda_fall.mp4",
        4.0,
        OrbitCamera(vec3(0.3, 0.0, 0.4), 2.4, -1.2, 0.3).camera
    )
}
let go2 = f"{menagerie}/unitree_go2/scene.xml"
if Path(go2).exists() { _take("go2", _go2(go2, 60.0, 3.0), f"{media}/go2_stand.mp4", 4.0) }
