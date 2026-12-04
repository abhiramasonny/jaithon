#: A Unitree Go2 stands up from a crouch, trots forward, turns and stops, simulated by jaiZebo's
#: MuJoCo-convention physics (contacts and all, matching MuJoCo to 1e-15 on this model) under a
#: trot controller with foot placement and balance feedback, then rendered photoreal on an airfield.
#:
#:     jaithon run examples/quadruped/main.jai -- [--out go2.mp4] [--sim-only] [--size 1280x720]
#:
#: Needs the MuJoCo Menagerie models: `git clone https://github.com/google-deepmind/mujoco_menagerie`
#: into ~/Developer/forks, or point MENAGERIE at your clone.
import std.math as math
import std.os as os
from std.io import Path
from std.linalg import vec3
from std.render import Camera, RASTER, contact_sheet, record_scene
from std.time import Instant
from jaizebo.cinema import ChaseCam, OrbitRig, blend, demo_settings
from jaizebo.environment import Environment
from jaizebo.gait import Trot
from jaizebo.phys.mjcf import load_mjcf
from jaizebo.phys.world import World
from jaizebo.scene_sync import SceneSync

let SECONDS = 16.0
let FPS = 60.0

fn smooth(x: float) -> float {
    let s = min(1.0, max(0.0, x))
    return s * s * (3.0 - 2.0 * s)
}

#: The whole plan for the run, as a function of time: stand up, trot, turn, slow down, stop.
fn command(trot: Trot, t: float) -> void {
    trot.height = 0.11 + (0.29 - 0.11) * smooth((t - 0.8) / 1.6)
    trot.gait = smooth((t - 3.2) / 0.6) * (1.0 - smooth((t - 14.0) / 0.5))
    trot.speed = 0.85 * smooth((t - 3.6) / 2.0) * (1.0 - smooth((t - 13.0) / 1.0))
    trot.turn = 0.45 * smooth((t - 7.5) / 1.0) * (1.0 - smooth((t - 11.0) / 1.0))
}

fn arg(args: list[str], name: str, fallback: str) -> str {
    for k in 0..args.len() - 1 { if args[k] == name { return args[k + 1] } }
    return fallback
}

fn main() -> int {
    let args = os.argv()
    let out = arg(args, "--out", "go2.mp4")
    let size = arg(args, "--size", "1280x720").split("x")
    let width = size[0].to_int() ?? 1280
    let height = size[1].to_int() ?? 720
    let menagerie = os.env("MENAGERIE") ?? f"{os.home_dir()}/Developer/forks/mujoco_menagerie"
    let scene_xml = f"{menagerie}/unitree_go2/scene.xml"
    if not Path(scene_xml).exists() {
        print(f"missing {scene_xml}; clone mujoco_menagerie or set MENAGERIE")
        return 1
    }

    let world = World(load_mjcf(scene_xml).build())
    let model = world.model
    world.reset(model.key_id("home"))
    let trot = Trot(world, 0)
    trot.kp = 140.0
    trot.kd = 2.6
    let crouch = [0.0, 1.25, -2.65]
    for a in 0..model.nu { world.qpos[model.jnt_qposadr[model.actuator_jnt[a]]] = crouch[a % 3] }
    world.qpos[2] = 0.13

    let steps_per_frame = int(1.0 / (FPS * model.opt[0]) + 0.5)
    let frames = int(SECONDS * FPS)
    var states: list[list[float]] = []
    let clock = Instant.now()
    for _f in 0..frames {
        states.push(world.qpos[:])
        for _s in 0..steps_per_frame {
            command(trot, world.time)
            trot.control(world.time)
            world.step()
        }
    }
    let sim_s = clock.elapsed().to_seconds()
    print(
        f"{frames * steps_per_frame} physics steps ({SECONDS} s) in {sim_s:.2f} s: {SECONDS / sim_s:.0f}x real time"
    )
    print(
        f"walked to ({world.qpos[0]:.2f}, {world.qpos[1]:.2f}) m, body height {world.qpos[2]:.3f} m"
    )
    if args.contains("--sim-only") { return 0 }

    let sync = SceneSync(world, planes: false)
    let env = Environment(sync.scene, "airfield", pad: false)
    let look = demo_settings()
    look.aperture = 0.02
    let orbit = OrbitRig(vec3(0.0, 0.0, 0.25), 1.6, 0.45, 0.12, -2.0, 0.6)
    let chase = ChaseCam(1.0, 0.55, 2.5, fov_y: 0.6, rate: 2.0, look_rate: 12.0)
    chase.thirds = -0.1
    var last = [0.0]

    let camera_at = fn(t: float) -> Camera {
        let f = min(frames - 1, int(t * FPS + 0.5))
        let s = states[f]
        for i in 0..s.len() {
            world.qpos[i] = s[i]
        }
        world.sync()
        sync.update()
        let body = vec3(s[0], s[1], s[2])
        let yaw = 2.0 * math.atan2(s[6], s[3])
        let ahead = states[min(frames - 1, f + 6)]
        let velocity = vec3((ahead[0] - s[0]) * 10.0, (ahead[1] - s[1]) * 10.0, 0.0)
        let dt = max(1e-3, t - last[0])
        last[0] = t
        let cam = blend(orbit.at(t, body + vec3(0.0, 0.0, -0.05)), chase.update(body, yaw, velocity, dt), (t - 4.0) / 2.0)
        env.update(cam.pose.p)
        look.focus_distance = (cam.pose.p - body).length()
        return cam
    }

    let render_clock = Instant.now()
    record_scene(
        sync.scene,
        camera_at,
        out,
        frames,
        width,
        height,
        FPS,
        mode: RASTER,
        settings: look
    )
    print(f"rendered {frames} frames in {render_clock.elapsed().to_seconds():.1f} s: {out}")
    print(
        f"contact sheet: {contact_sheet(out, out.replace('.mp4', '_sheet.png'), count: 8, columns: 4)}"
    )
    return 0
}
