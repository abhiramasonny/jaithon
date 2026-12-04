#: Go2, Spot and ANYmal trotting circles around a Panda and a UR5e, all merged into one physics world.
#: Run: `jaithon run packages/jaizebo/tools/record_lineup.jai -- <out.mp4> [--sim-only]` (simulates, then renders 1080p60).
import std.math as math
import std.os as os
from std.linalg import vec3
from std.render import Camera, look_at, RASTER, record_scene
from std.time import monotonic_ns
from jaizebo.cinema import ChaseCam, OrbitRig, blend, demo_settings
from jaizebo.environment import Environment
from jaizebo.phys.mjcf import load_mjcf
from jaizebo.phys.multibody import Builder, CONE_ELLIPTIC, GEOM_PLANE, INT_IMPLICITFAST
from jaizebo.gait import Trot
from jaizebo.phys.world import World
from jaizebo.scene_sync import SceneSync

let args = os.argv()
var k = 0
for (i, a) in args.enumerate() {
    if a.ends_with("record_lineup.jai") { k = i }
}
let out = args[k + 1]
let sim_only = args.contains("--sim-only")
let fps = 60.0
let seconds = 16.0
let root = os.env("MENAGERIE") ?? f"{os.home_dir()}/Developer/forks/mujoco_menagerie"

class Robot {
    pub var prefix: str
    pub var home: list[float]
    pub var pos: list[float]
    pub var yaw: float
    pub var qadr: int

    fn init(self, prefix: str, home: list[float], pos: list[float], yaw: float) {
        self.prefix = prefix
        self.home = home
        self.pos = pos
        self.yaw = yaw
        self.qadr = 0
    }
}

let b = Builder("lineup")
b.integrator = INT_IMPLICITFAST
b.cone = CONE_ELLIPTIC
b.impratio = 100.0
let floor = b.add_geom("floor", 0, GEOM_PLANE, [0.0, 0.0, 1.0])
floor.condim = 3
var robots: list[Robot] = []
let lanes: dict[str, list[float]] = {
    "go2/": [2.0, 0.3, 0.85, -2.2],
    "spot/": [3.3, 0.19, 1.2, 1.0],
    "anymal/": [4.6, 0.16, 0.9, -0.4],
}
let specs = [
    ("go2/", "unitree_go2/go2.xml", 0.0),
    ("spot/", "boston_dynamics_spot/spot.xml", 0.0),
    ("anymal/", "anybotics_anymal_c/anymal_c.xml", 0.0),
    ("panda/", "franka_emika_panda/panda_nohand.xml", 0.0),
    ("ur5e/", "universal_robots_ur5e/ur5e.xml", math.PI),
]
for (prefix, file, yaw) in specs {
    let sub = load_mjcf(f"{root}/{file}")
    var home: list[float] = []
    for key in sub.keys {
        if key.name == "home" { home = key.qpos[:] }
    }
    let lane = lanes.get(prefix)
    var pos = if prefix == "panda/" { [-0.45, 0.0, 0.0] } else { [0.45, 0.0, 0.0] }
    var heading = yaw
    if lane is not null {
        let l = lane ?? []
        pos = [l[0] * math.cos(l[3]), l[0] * math.sin(l[3]), 0.0]
        heading = l[3] + math.PI / 2.0
    }
    robots.push(Robot(prefix, home, pos, heading))
    b.merge(sub, prefix, pos, [math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)])
}
let w = World(b.build())
let m = w.model
var trots: list[Trot] = []
var arm_acts: list[int] = []
for r in robots {
    var first = -1
    for j in 0..m.njnt {
        if first < 0 and m.jnt_names[j].starts_with(r.prefix) { first = j }
    }
    r.qadr = m.jnt_qposadr[first]
    for (i, v) in r.home.enumerate() { w.qpos[r.qadr + i] = v }
    if lanes.has(r.prefix) {
        let turned = if r.prefix == "anymal/" { r.yaw + math.PI } else { r.yaw }
        w.qpos[r.qadr] = r.pos[0]
        w.qpos[r.qadr + 1] = r.pos[1]
        if r.prefix == "anymal/" { w.qpos[r.qadr + 2] = 0.62 }
        w.qpos[r.qadr + 3] = math.cos(turned / 2.0)
        w.qpos[r.qadr + 4] = 0.0
        w.qpos[r.qadr + 5] = 0.0
        w.qpos[r.qadr + 6] = math.sin(turned / 2.0)
    }
}
w.sync()
for r in robots {
    let lane = lanes.get(r.prefix)
    if lane is null { continue }
    var root_joint = -1
    for j in 0..m.njnt {
        if root_joint < 0 and m.jnt_names[j].starts_with(r.prefix) { root_joint = j }
    }
    let trot = Trot(w, root_joint, if r.prefix == "anymal/" { -1.0 } else { 1.0 })
    trot.kp = 140.0
    trot.kd = 2.6
    if r.prefix == "go2/" { trot.height = 0.29 }
    if r.prefix != "go2/" {
        trot.period = if r.prefix == "spot/" { 0.5 } else { 0.45 }
        trot.lift = if r.prefix == "spot/" { 0.1 } else { 0.08 }
        trot.height = 0.5
    }
    if r.prefix == "anymal/" { trot.stiffen(800.0, 20.0) }
    trots.push(trot)
}
for a in 0..m.nu {
    if m.actuator_names[a].starts_with("panda/") or m.actuator_names[a].starts_with("ur5e/") {
        arm_acts.push(a)
    }
}
let act_q = [m.jnt_qposadr[m.actuator_jnt[a]] for a in 0..m.nu]
let rest = w.qpos[:]
print(f"lineup: {m.nbody} bodies, {m.njnt} joints, {m.ngeom} geoms, {m.nu} actuators, nq {m.nq}")

fn _smooth(x: float) -> float {
    let s = min(1.0, max(0.0, x))
    return s * s * (3.0 - 2.0 * s)
}

let lane_list = [lanes["go2/"], lanes["spot/"], lanes["anymal/"]]

fn control(t: float) -> void {
    for (i, trot) in trots.enumerate() {
        let lane = lane_list[i]
        let start = 0.8 + 0.6 * i
        trot.gait = _smooth((t - start) / 0.6)
        trot.speed = lane[2] * _smooth((t - start - 0.4) / 2.0)
        trot.turn = lane[1] * _smooth((t - start - 0.8) / 2.0)
        trot.control(t)
    }
    for (k, a) in arm_acts.enumerate() {
        let i = if m.actuator_names[a].starts_with("panda/") { k } else { k - 7 }
        let phase = if m.actuator_names[a].starts_with("panda/") { 0.0 } else { 1.3 }
        let amp = [0.9, 0.35, 0.4, 0.45, 0.6, 0.7, 0.8]
        w.ctrl[a] = rest[act_q[a]] +
            amp[i % 7] * math.sin(2.0 * math.PI * 0.16 * t + phase + 0.7 * i) * _smooth(t - 0.5)
    }
}

let dt = m.opt[0]
let steps_per_frame = int(1.0 / (fps * dt) + 0.5)
let frames = int(seconds * fps)
var states: list[list[float]] = []
let t_sim = monotonic_ns()
for f in 0..frames {
    states.push(w.qpos[:])
    for _s in 0..steps_per_frame {
        control(w.time)
        w.step()
    }
    if sim_only and f % 120 == 0 {
        var line = f"t {w.time:.1f}"
        for r in robots {
            line += f"  {r.prefix} {w.qpos[r.qadr]:.1f},{w.qpos[r.qadr + 1]:.1f},{w.qpos[r.qadr + 2]:.2f}"
        }
        print(line)
    }
}
let sim_s = (monotonic_ns() - t_sim) / 1e9
print(
    f"lineup: {frames * steps_per_frame} steps simulated in {sim_s:.2f} s (RTF {seconds / sim_s:.1f}), ncon {w.ncon}"
)
if sim_only { os.exit(0) }

let sync = SceneSync(w, planes: false)
let env = Environment(sync.scene, "airfield", pad: false)
let look = demo_settings()
look.aperture = 0.014
let orbit = OrbitRig(vec3(0.3, 0.3, 0.3), 9.0, 2.6, 0.08, -1.6, 0.72)
let chase = ChaseCam(1.0, 0.4, 1.6, fov_y: 0.6, rate: 2.0)
chase.thirds = 1.0 / 3.0

class Clock {
    pub var last: float

    fn init(self) { self.last = 0.0 }
}

let clock = Clock()
let go2 = robots[0].qadr

fn camera_at(t: float) -> Camera {
    let f = min(frames - 1, int(t * fps + 0.5))
    let s = states[f]
    for i in 0..s.len() { w.qpos[i] = s[i] }
    w.sync()
    sync.update()
    let dtf = max(1e-3, t - clock.last)
    clock.last = t
    let pos = vec3(s[go2], s[go2 + 1], s[go2 + 2])
    let ahead = states[min(frames - 1, f + 6)]
    let vel = vec3((ahead[go2] - s[go2]) * 10.0, (ahead[go2 + 1] - s[go2 + 1]) * 10.0, 0.0)
    let yaw = 2.0 * math.atan2(s[go2 + 6], s[go2 + 3])
    let chase_cam = chase.update(pos, yaw, vel, dtf)
    let wide = orbit.at(t)
    let cam = blend(blend(wide, chase_cam, (t - 7.0) / 1.5), wide, (t - 12.5) / 1.5)
    env.update(cam.pose.p)
    look.focus_distance = (cam.pose.p - pos).length()
    return cam
}

let start = monotonic_ns()
record_scene(
    sync.scene,
    camera_at,
    out,
    frames,
    1920,
    1080,
    fps,
    codec: "h264",
    quality: 24000000.0,
    mode: RASTER,
    settings: look
)
print(f"lineup: {frames} frames rendered in {(monotonic_ns() - start) / 1e9:.1f} s -> {out}")
