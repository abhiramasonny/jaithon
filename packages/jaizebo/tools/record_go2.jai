#: Unitree Go2 (Menagerie) standing up and trotting under `Trot`; simulates, then renders 1080p60.
#: Run: `jaithon run packages/jaizebo/tools/record_go2.jai -- <out.mp4> [--sim-only]`.
import std.math as math
import std.os as os
from std.linalg import vec3
from std.render import Camera, look_at, RASTER, record_scene
from std.time import monotonic_ns
from jaizebo.cinema import ChaseCam, OrbitRig, blend, demo_settings, screen_position
from jaizebo.environment import Environment
from jaizebo.phys.mjcf import load_mjcf
from jaizebo.gait import Trot
from jaizebo.phys.world import World
from jaizebo.scene_sync import SceneSync

let args = os.argv()
var k = 0
for (i, a) in args.enumerate() {
    if a.ends_with("record_go2.jai") { k = i }
}
let out = args[k + 1]
let sim_only = args.contains("--sim-only")
let fps = 60.0
let seconds = 17.0
let menagerie = os.env("MENAGERIE") ?? f"{os.home_dir()}/Developer/forks/mujoco_menagerie"
let w = World(load_mjcf(f"{menagerie}/unitree_go2/scene.xml").build())
let m = w.model
let key = m.key_id("home")
w.reset(key)
let trot = Trot(w, 0)
trot.kp = 140.0
trot.kd = 2.6
let crouch: list[float] = [0.0, 1.25, -2.65]
let qadr = [m.jnt_qposadr[m.actuator_jnt[a]] for a in 0..m.nu]
for d in 0..m.nu { w.qpos[qadr[d]] = crouch[d % 3] }
w.qpos[2] = 0.13
let dt = m.opt[0]

fn _smooth(x: float) -> float {
    let s = min(1.0, max(0.0, x))
    return s * s * (3.0 - 2.0 * s)
}

fn control(t: float) -> void {
    trot.height = 0.11 + (0.29 - 0.11) * _smooth((t - 0.8) / 1.6)
    trot.gait = _smooth((t - 3.2) / 0.6) * (1.0 - _smooth((t - 15.0) / 0.5))
    trot.speed = 0.85 * _smooth((t - 3.6) / 2.0) * (1.0 - _smooth((t - 14.0) / 1.0))
    trot.turn = 0.45 * _smooth((t - 8.0) / 1.0) * (1.0 - _smooth((t - 11.5) / 1.0))
    trot.control(t)
}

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
    if sim_only and f % 60 == 0 {
        print(
            f"t {w.time:.2f}  base {w.qpos[0]:.3f} {w.qpos[1]:.3f} {w.qpos[2]:.3f}  quat w {w.qpos[3]:.3f}"
        )
    }
}
let sim_s = (monotonic_ns() - t_sim) / 1e9
print(
    f"go2: {frames * steps_per_frame} steps ({seconds} s) simulated in {sim_s:.2f} s, real-time factor {seconds / sim_s:.1f}; base moved {w.qpos[0]:.2f} m"
)
if sim_only { os.exit(0) }

let sync = SceneSync(w, planes: false)
let env = Environment(sync.scene, "airfield", pad: false)
let look = demo_settings()
look.aperture = 0.02
let orbit = OrbitRig(vec3(0.0, 0.0, 0.25), 1.6, 0.45, 0.12, -2.0, 0.6)
let chase = ChaseCam(1.0, 0.55, 2.5, fov_y: 0.6, rate: 2.0, look_rate: 12.0)
chase.thirds = -0.1

class Clock {
    pub var last: float
    pub var worst: float
    pub var offsets: float
    pub var count: int

    fn init(self) {
        self.last = 0.0
        self.worst = 0.0
        self.offsets = 0.0
        self.count = 0
    }
}

let clock = Clock()

fn camera_at(t: float) -> Camera {
    let f = min(frames - 1, int(t * fps + 0.5))
    let s = states[f]
    for i in 0..s.len() { w.qpos[i] = s[i] }
    w.sync()
    sync.update()
    let dtf = t - clock.last
    clock.last = t
    let pos = vec3(s[0], s[1], s[2])
    let qw = s[3]
    let qz = s[6]
    let yaw = 2.0 * math.atan2(qz, qw)
    let ahead = states[min(frames - 1, f + 6)]
    let vel = vec3((ahead[0] - s[0]) * 10.0, (ahead[1] - s[1]) * 10.0, 0.0)
    let chase_cam = chase.update(pos, yaw, vel, max(1e-3, dtf))
    let cam = blend(orbit.at(t, pos + vec3(0.0, 0.0, -0.05)), chase_cam, (t - 4.0) / 2.0)
    let sp = screen_position(cam, pos)
    if sp is not null {
        let p = sp ?? [0.0, 0.0]
        clock.worst = max(clock.worst, max(abs(p[0]), abs(p[1])))
        clock.offsets += p[0]
        clock.count += 1
    }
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
print(
    f"go2 framing: body center within {clock.worst:.2f} of the frame half-size, mean x {clock.offsets / max(1, clock.count):.2f}"
)
print(f"go2: {frames} frames rendered in {(monotonic_ns() - start) / 1e9:.1f} s -> {out}")
