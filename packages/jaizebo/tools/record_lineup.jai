#: Several MuJoCo Menagerie robots merged into one physics world (Go2 trotting, Spot and ANYmal C shifting their
#: weight, a Panda and a UR5e moving): one `World`, one step, shared ground and contacts. Simulates, then renders
#: 1080p60. Run: `jaithon run packages/jaizebo/tools/record_lineup.jai -- <out.mp4> [--sim-only]`.
import std.math as math
import std.os as os
from std.linalg import vec3
from std.render import Camera, look_at, record_scene
from std.time import monotonic_ns
from jaizebo.cinema import ChaseCam, OrbitRig
from jaizebo.environment import Environment
from jaizebo.phys.mjcf import load_mjcf
from jaizebo.phys.multibody import Builder, CONE_ELLIPTIC, GEOM_PLANE, INT_IMPLICITFAST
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
let specs = [
    ("go2/", "unitree_go2/go2.xml", [-2.6, -1.9, 0.0], 0.0),
    ("spot/", "boston_dynamics_spot/spot.xml", [-0.3, 1.2, 0.0], -0.35),
    ("anymal/", "anybotics_anymal_c/anymal_c.xml", [1.2, 1.1, 0.0], -2.6),
    ("panda/", "franka_emika_panda/panda_nohand.xml", [1.6, -1.2, 0.0], 2.4),
    ("ur5e/", "universal_robots_ur5e/ur5e.xml", [2.6, 0.0, 0.0], 3.14159),
]
for (prefix, file, pos, yaw) in specs {
    let sub = load_mjcf(f"{root}/{file}")
    var home: list[float] = []
    for key in sub.keys {
        if key.name == "home" { home = key.qpos[:] }
    }
    robots.push(Robot(prefix, home, pos, yaw))
    b.merge(sub, prefix, pos, [math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)])
}
let w = World(b.build())
let m = w.model
for r in robots {
    var first = -1
    for j in 0..m.njnt {
        if first < 0 and m.jnt_names[j].starts_with(r.prefix) { first = j }
    }
    r.qadr = m.jnt_qposadr[first]
    let floating = r.home.len() > 0 and
        r.home.len() >= 7 and
        r.prefix != "panda/" and
        r.prefix != "ur5e/"
    for (i, v) in r.home.enumerate() { w.qpos[r.qadr + i] = v }
    if floating or r.prefix == "anymal/" {
        let c = math.cos(r.yaw / 2.0)
        let s = math.sin(r.yaw / 2.0)
        w.qpos[r.qadr] = r.pos[0]
        w.qpos[r.qadr + 1] = r.pos[1]
        if r.prefix == "anymal/" { w.qpos[r.qadr + 2] = 0.62 }
        w.qpos[r.qadr + 3] = c
        w.qpos[r.qadr + 4] = 0.0
        w.qpos[r.qadr + 5] = 0.0
        w.qpos[r.qadr + 6] = s
    }
}
let motor: list[bool] = [m.actuator_gain[a] == 1.0 and m.actuator_bias[3 * a + 1] == 0.0 for a in 0..m.nu]
let act_q = [m.jnt_qposadr[m.actuator_jnt[a]] for a in 0..m.nu]
let act_d = [m.jnt_dofadr[m.actuator_jnt[a]] for a in 0..m.nu]
let rest = w.qpos[:]
print(f"lineup: {m.nbody} bodies, {m.njnt} joints, {m.ngeom} geoms, {m.nu} actuators, nq {m.nq}")

fn _owner(a: int) -> str {
    for r in robots {
        if m.actuator_names[a].starts_with(r.prefix) { return r.prefix }
    }
    return ""
}

let owners = [_owner(a) for a in 0..m.nu]

fn _smooth(x: float) -> float {
    let s = min(1.0, max(0.0, x))
    return s * s * (3.0 - 2.0 * s)
}

fn target(a: int, t: float) -> float {
    let base = rest[act_q[a]]
    let who = owners[a]
    let local = a
    var first = 0
    while first < m.nu and owners[first] != who { first += 1 }
    let i = local - first
    if who == "go2/" {
        let leg = i // 3
        let j = i % 3
        let gait = _smooth((t - 2.0) / 1.5)
        let pair = if leg == 0 or leg == 3 { 0.0 } else { math.PI }
        let psi = 2.0 * math.PI * 2.8 * max(0.0, t - 2.0) + pair
        let swing = max(0.0, math.sin(psi))
        if j == 1 { return base + 0.38 * gait * math.cos(psi) - 0.14 * gait * swing }
        if j == 2 { return base - 0.55 * gait * swing }
        return base
    }
    if who == "spot/" or who == "anymal/" {
        let sway = 0.12 * math.sin(2.0 * math.PI * 0.35 * t) * _smooth(t - 1.0)
        let bob = 0.18 * math.sin(2.0 * math.PI * 0.5 * t) * _smooth(t - 1.0)
        if i % 3 == 0 { return base + sway }
        if i % 3 == 1 { return base + bob * (if who == "spot/" { 1.0 } else { 0.5 }) }
        if i % 3 == 2 { return base - bob * (if who == "spot/" { 1.6 } else { 0.8 }) }
    }
    if who == "panda/" or who == "ur5e/" {
        let phase = if who == "panda/" { 0.0 } else { 1.3 }
        let amp = [0.9, 0.35, 0.4, 0.45, 0.6, 0.7, 0.8]
        return base +
            amp[i % 7] * math.sin(2.0 * math.PI * 0.18 * t + phase + 0.7 * i) * _smooth(t - 0.5)
    }
    return base
}

fn control(t: float) -> void {
    for a in 0..m.nu {
        let q = target(a, t)
        if motor[a] {
            let tau = 45.0 * (q - w.qpos[act_q[a]]) - 1.6 * w.qvel[act_d[a]]
            let lo = m.actuator_ctrlrange[2 * a]
            let hi = m.actuator_ctrlrange[2 * a + 1]
            w.ctrl[a] = min(hi, max(lo, tau))
        } else {
            w.ctrl[a] = q
        }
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
        for r in robots { line += f"  {r.prefix} z {w.qpos[r.qadr + 2]:.2f}" }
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
let orbit = OrbitRig(vec3(0.4, 0.0, 0.35), 4.6, 1.5, 0.11, -1.9, 0.62)
let chase = ChaseCam(1.0, 0.4, 1.6, fov_y: 0.6, rate: 2.0)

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
    if t > 9.0 and t < 13.0 { return chase_cam }
    return orbit.at(t)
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
    quality: 24000000.0
)
print(f"lineup: {frames} frames rendered in {(monotonic_ns() - start) / 1e9:.1f} s -> {out}")
