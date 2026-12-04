#: Unitree Go2 (MuJoCo Menagerie) standing up from a crouch and trotting under an open-loop gait with joint PD
#: (torques clipped to the motors' ranges). Simulates first, then renders the stored states at 1080p60.
#: Run: `jaithon run packages/jaizebo/tools/record_go2.jai <out.mp4> [--sim-only]`.
import std.math as math
import std.os as os
from std.linalg import vec3
from std.render import Camera, look_at, record_scene
from std.time import monotonic_ns
from jaizebo.cinema import ChaseCam, OrbitRig
from jaizebo.environment import Environment
from jaizebo.phys.mjcf import load_mjcf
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
let seconds = 16.0
let menagerie = os.env("MENAGERIE") ?? f"{os.home_dir()}/Developer/forks/mujoco_menagerie"
let w = World(load_mjcf(f"{menagerie}/unitree_go2/scene.xml").build())
let m = w.model
let key = m.key_id("home")
w.reset(key)
let stand: list[float] = [0.0, 0.9, -1.8]
let crouch: list[float] = [0.0, 1.25, -2.65]
let kp = 45.0
let kd = 1.6
let dt = m.opt[0]
let qadr = [m.jnt_qposadr[m.actuator_jnt[a]] for a in 0..m.nu]
let dadr = [m.jnt_dofadr[m.actuator_jnt[a]] for a in 0..m.nu]
for d in 0..m.nu { w.qpos[qadr[d]] = crouch[d % 3] }
w.qpos[2] = 0.13

fn _smooth(x: float) -> float {
    let s = min(1.0, max(0.0, x))
    return s * s * (3.0 - 2.0 * s)
}

fn targets(t: float) -> list[float] {
    let up = _smooth((t - 1.0) / 1.6)
    let gait = _smooth((t - 4.0) / 1.5) * (1.0 - _smooth((t - 14.0) / 0.8))
    let stride = 0.38 * gait
    let lift = 0.55 * gait
    let freq = 2.8
    let q: list[float] = [0.0] * 12
    for leg in 0..4 {
        let pair = if leg == 0 or leg == 3 { 0.0 } else { math.PI }
        let psi = 2.0 * math.PI * freq * max(0.0, t - 4.0) + pair
        let s = math.sin(psi)
        let swing = max(0.0, s)
        for j in 0..3 {
            q[3 * leg + j] = crouch[j] + (stand[j] - crouch[j]) * up
        }
        q[3 * leg + 1] += stride * math.cos(psi) - 0.25 * lift * swing
        q[3 * leg + 2] -= lift * swing
    }
    return q
}

fn control(t: float) -> void {
    let q = targets(t)
    for a in 0..m.nu {
        let tau = kp * (q[a] - w.qpos[qadr[a]]) - kd * w.qvel[dadr[a]]
        let lo = m.actuator_ctrlrange[2 * a]
        let hi = m.actuator_ctrlrange[2 * a + 1]
        w.ctrl[a] = min(hi, max(lo, tau))
    }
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
let orbit = OrbitRig(vec3(0.0, 0.0, 0.25), 1.6, 0.45, 0.12, -2.0, 0.6)
let chase = ChaseCam(0.9, 0.35, 1.7, fov_y: 0.6, rate: 2.0)

class Clock {
    pub var last: float

    fn init(self) { self.last = 0.0 }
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
    if t < 5.0 { return orbit.at(t, pos + vec3(0.0, 0.0, -0.05)) }
    return chase_cam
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
print(f"go2: {frames} frames rendered in {(monotonic_ns() - start) / 1e9:.1f} s -> {out}")
