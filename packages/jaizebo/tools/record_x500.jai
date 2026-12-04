#: Render a PX4 SITL x500 flight from a `jaizebo fly jaizebo` run's `states.csv` (sim truth every 4 ms step: pose and
#: rotor speeds) with PX4's own x500 meshes, spinning blurred props and cinematic cameras, as a 1080p60 MP4.
#: Run: `jaithon run packages/jaizebo/tools/record_x500.jai <run-dir> <out.mp4> [width height fps] [--world <gz world.sdf>] [--mode raster|pt] [--motion N] [--clip START --length S]`.
import std.math as math
import std.os as os
from std.io import read_file
from std.linalg import vec3
from std.render import Camera, PATHTRACE, RASTER, record_scene
from std.time import monotonic_ns
import jaizebo.x500 as x500
from jaizebo.cinema import ChaseCam, Tripod, blend, demo_settings
from jaizebo.environment import Environment
from jaizebo.phys.sdf import load_sdf
from jaizebo.phys.world import World
from jaizebo.rotors import RotorFx
from jaizebo.scene_sync import SceneSync, visual_model

let args = os.argv()
var k = 0
for (i, a) in args.enumerate() {
    if a.ends_with("record_x500.jai") { k = i }
}
let run_dir = args[k + 1]
let out = args[k + 2]

fn _flag(name: str, fallback: str) -> str {
    for (i, a) in args.enumerate() {
        if a == name and i + 1 < args.len() { return args[i + 1] }
    }
    return fallback
}
let mode = if _flag("--mode", "raster") == "pt" { PATHTRACE } else { RASTER }
let motion = int(_flag("--motion", "8"))
let clip_at = float(_flag("--clip", "-1"))
let clip_len = float(_flag("--length", "4"))
let settings = demo_settings()
settings.motion_blur = motion <= 1
settings.aperture = float(_flag("--aperture", "0.006"))
settings.samples_per_frame = 1
let sized = args.len() > k + 5 and not args[k + 3].starts_with("--")
let width = if sized { int(args[k + 3]) } else { 1920 }
let height = if sized { int(args[k + 4]) } else { 1080 }
let fps = if sized { float(args[k + 5]) } else { 60.0 }

let lines = read_file(f"{run_dir}/states.csv").split("\n")
var rows: list[list[float]] = []
for line in lines[1:] {
    if line.strip() == "" { continue }
    rows.push(line.split(",").map(|x| float(x)))
}
let events = read_file(f"{run_dir}/summary.json")

fn _event(name: str) -> float {
    let at = events.find(f"\"{name}\":")
    let rest = events.slice(at + name.len() + 3, events.len())
    var end = 0
    while end < rest.len() and (rest[end].is_digit() or rest[end] == ".") { end += 1 }
    return float(rest.slice(0, end)) / 1000.0
}
let t_arm = _event("armed")
let t_takeoff = _event("takeoff")
let t_land = _event("landed")
let t0 = t_arm - 3.0
let t1 = min(rows[rows.len() - 1][0], t_land + 3.5)

let model = f"{os.home_dir()}/Developer/forks/PX4-Autopilot/Tools/simulation/gz/models/x500/model.sdf"
var world_file = ""
for (i, a) in args.enumerate() {
    if a == "--world" and i + 1 < args.len() { world_file = args[i + 1] }
}
let b = if world_file != "" { load_sdf(world_file) } else { load_sdf(model) }
if world_file != "" { b.merge(load_sdf(model), "x500::") }
b.gravity = [0.0, 0.0, 0.0]
let w = World(b.build())
let m = w.model
let sync = SceneSync(w)
if world_file != "" {
    print(f"world {world_file}: {sync.apply_model_lights()} lights from the SDF")
}
let env: Environment? = if world_file == "" { Environment(sync.scene, "airfield") } else { null }
if env is not null and _flag("--fog", "") != "" {
    sync.scene.sky.fog = float(_flag("--fog", "0"))
    sync.scene.update_sky()
}
settings.exposure_compensation = float(_flag("--ev", "-0.3"))
settings.tonemap = int(_flag("--tonemap", "0"))
settings.rt_reflections = _flag("--reflections", "0") == "1"
settings.ao = _flag("--ao", "1") == "1"
if _flag("--sun", "") != "" {
    sync.scene.sky.sun_intensity = sync.scene.sky.sun_intensity * float(_flag("--sun", "1"))
    sync.scene.sky.intensity = float(_flag("--envi", "1"))
    sync.scene.update_sky()
}
let fx = RotorFx(sync, float(_flag("--shutter", "0.25")))
var blade_files: list[str] = []
for i in 0..4 {
    var joint = -1
    for (j, name) in m.jnt_names.enumerate() {
        if name.ends_with(f"rotor_{i}_joint") { joint = j }
    }
    for (g, name) in m.geom_names.enumerate() {
        if name.ends_with(f"rotor_{i}_visual") { blade_files.push(m.mesh_files[m.geom_dataid[g]]) }
    }
    fx.add(joint, x500.ROTOR_DIR[i])
}
let prop = visual_model(blade_files[0]) ?? (throw ValueError("no prop mesh"))
let (lo, hi) = prop.parts[0].mesh.bounds()
let radius = 0.5 * 0.8461538461538461 * max(hi[0] - lo[0], hi[1] - lo[1])
for i in 0..4 { fx.set_disc(i, radius, -0.016 + 0.8461538461538461 * (lo[2] + hi[2]) / 2.0) }
print(f"prop radius {radius:.3f} m, {sync.part_nodes.len()} model parts")

let c = x500.com_height()

class Clock {
    pub var cursor: int
    pub var last_t: float
    pub var last_frame: float
    pub var angles: list[float]

    fn init(self, t: float) {
        self.cursor = 0
        self.last_t = t
        self.last_frame = -1.0
        self.angles = [0.0, 0.0, 0.0, 0.0]
    }
}

let clock = Clock(rows[0][0])
let chase = ChaseCam(1.7, 0.55, 0.55, fov_y: 0.6, rate: 2.6)
chase.thirds = -0.18
let launch = Tripod(vec3(2.6, -2.1, 0.4), 1.6, rate: 6.0)
launch.thirds = -0.25
let landing = Tripod(vec3(-3.6, -3.4, 1.8), 2.2, rate: 5.0)
landing.thirds = 0.2

fn _row_at(t: float) -> list[float] {
    while clock.cursor + 1 < rows.len() and rows[clock.cursor + 1][0] <= t {
        clock.cursor += 1
        let r = rows[clock.cursor]
        let dt = r[0] - clock.last_t
        clock.last_t = r[0]
        for i in 0..4 {
            clock.angles[i] = (clock.angles[i] + x500.ROTOR_DIR[i] * r[14 + i] * dt) %
                (2.0 * math.PI)
        }
    }
    return rows[clock.cursor]
}

fn camera_at(tv: float) -> Camera {
    let t = t0 + tv
    let r = _row_at(t)
    let qw = r[7]
    let qx = r[8]
    let qy = r[9]
    let qz = r[10]
    let rz0 = 2.0 * (qx * qz + qw * qy)
    let rz1 = 2.0 * (qy * qz - qw * qx)
    let rz2 = 1.0 - 2.0 * (qx * qx + qy * qy)
    w.qpos[0] = r[1] - rz0 * c
    w.qpos[1] = r[2] - rz1 * c
    w.qpos[2] = r[3] - rz2 * c
    w.qpos[3] = qw
    w.qpos[4] = qx
    w.qpos[5] = qy
    w.qpos[6] = qz
    let ahead = t - r[0]
    fx.set_angles(w, [clock.angles[i] + x500.ROTOR_DIR[i] * r[14 + i] * ahead for i in 0..4])
    w.sync()
    sync.update()
    let speeds = [r[14], r[15], r[16], r[17]]
    fx.update(w, speeds, 1.0 / fps)
    let dt = if clock.last_frame < 0.0 { 1.0 / fps } else { tv - clock.last_frame }
    clock.last_frame = tv
    let pos = vec3(w.qpos[0], w.qpos[1], w.qpos[2])
    let yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    let vel = vec3(r[4], r[5], r[6])
    let chase_cam = chase.update(pos, yaw, vel, dt)
    let launch_cam = launch.update(pos + vec3(0.0, 0.0, 0.05), dt)
    let landing_cam = landing.update(pos, dt)
    let first = blend(launch_cam, chase_cam, (t - t_takeoff - 5.0) / 2.5)
    let cam = blend(first, landing_cam, (t - t_land + 8.0) / 2.5)
    settings.focus_distance = (cam.pose.p - pos).length()
    return cam
}

let frames = int((t1 - t0) * fps)
let start = monotonic_ns()
let clip_from = if clip_at >= 0 { clip_at } else { 0.0 }
let clip_frames = if clip_at >= 0 { int(clip_len * fps) } else { frames }

fn camera_clip(tv: float) -> Camera { return camera_at(clip_from + tv) }
if clip_at > 0.0 {
    var tv = 0.0
    while tv < clip_from {
        let _c = camera_at(tv)
        tv += 1.0 / fps
    }
}
record_scene(
    sync.scene,
    camera_clip,
    out,
    clip_frames,
    width,
    height,
    fps,
    codec: "h264",
    quality: 24000000.0,
    mode: mode,
    settings: settings,
    motion_samples: motion,
    shutter: float(_flag("--shutter", "0.25"))
)
let wall = (monotonic_ns() - start) / 1e9
print(f"x500: {frames} frames ({t1 - t0:.1f} s of flight) in {wall:.1f} s -> {out}")
