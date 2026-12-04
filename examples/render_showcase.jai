#: Photoreal std.render showcase: a PX4 x500 on a pad outdoors, Menagerie Go2 and Panda in a studio and a
#: material grid, as 1920x1080 raster and path-traced stills plus a 1080p60 turntable with spinning rotors.
#:     ./jaithon run examples/render_showcase.jai -- [--out DIR] [--size 1920x1080] [--spp 512] [--seconds 5]
#:         [--quick] [--stills] [--only drone|studio|materials]
from jaizebo.phys.mjcf import load_mjcf
from jaizebo.phys.world import World
from jaizebo.scene_sync import SceneSync
from std.io import Path
from std.linalg import quat, transform, vec3
from std.os import argv, cwd, env_or
from std.render import Camera, Material, Mesh, Node, PATHTRACE, RASTER, Renderer, Scene, Target, pose16
from std.render import VideoWriter, contact_sheet, encode_rgba, has_raytracing, is_available, load_model, look_at
from std.render import GrassField, GrassPreset, Terrain, box, outdoor, pad, rim, save_png, sphere, studio
from std.render import texture_set, warehouse
import std.math as math
import std.time.precise as precise

let PX4 = "~/Developer/forks/PX4-Autopilot/Tools/simulation/gz/models/x500_base"
let MENAGERIE = "~/Developer/forks/mujoco_menagerie"
let POLYHAVEN = "~/Developer/datasets/polyhaven"

fn _home(p: str) -> str { return p.replace("~", env_or("HOME", "")) }

fn _lin(c: float) -> float {
    return if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055) ** 2.4 }
}

fn _rgb(r: float, g: float, b: float) -> list[float] { return [_lin(r), _lin(g), _lin(b), 1.0] }

fn _arg(name: str, default: str) -> str {
    let a = argv()
    for i in 0..a.len() - 1 {
        if a[i] == name { return a[i + 1] }
    }
    return default
}

fn _flag(name: str) -> bool { return argv().contains(name) }

fn _yaw(a: float) -> quat { return quat(0.0, 0.0, math.sin(a / 2.0), math.cos(a / 2.0)) }

fn _place(n: Node, m: list[float], at: transform) -> void {
    n.set_matrix(_mul(pose16(at), m))
}

#: The x500 frame, motors, landing gear and four rotors from PX4's Gazebo model, with PBR materials.
class X500 {
    pub var parts: list[tuple[Node, list[float]]]
    pub var rotors: list[tuple[Node, list[float], vec3, float]]
    pub var pose: transform

    fn init(self, scene: Scene) {
        self.parts = []
        self.rotors = []
        self.pose = transform()
        let dir = _home(PX4) + "/meshes"
        let frame = load_model(dir + "/NXP-HGD-CF.dae")
        self._add(scene, frame, _m(vec3(0.0, 0.0, 0.025), math.PI))
        let base = load_model(dir + "/5010Base.dae")
        let bell = load_model(dir + "/5010Bell.dae")
        let ccw = load_model(dir + "/1345_prop_ccw.stl")
        let cw = load_model(dir + "/1345_prop_cw.stl")
        for (x, y) in [(0.174, 0.174), (-0.174, 0.174), (0.174, -0.174), (-0.174, -0.174)] {
            self._add(scene, base, _m(vec3(x, y, 0.032), -0.45))
        }
        let rotors = [
            (0.174, -0.174, 1.0),
            (-0.174, 0.174, 1.0),
            (0.174, 0.174, -1.0),
            (-0.174, -0.174, -1.0),
        ]
        let prop = Material(
            _rgb(0.08, 0.08, 0.09),
            0.0,
            0.32,
            clearcoat: 0.6,
            clearcoat_roughness: 0.15
        )
        for (x, y, spin) in rotors {
            let hub = vec3(x, y, 0.06)
            for part in bell.parts {
                let n = scene.add(_mesh(part.mesh), _motor(part.material.name))
                self.rotors.push((n, _mul(_m(vec3(0.0, 0.0, -0.032), 0.0), part.matrix), hub, spin))
            }
            let s = 0.8461538461538461
            let model = if spin > 0.0 { ccw } else { cw }
            for part in model.parts {
                let n = scene.add(_mesh(part.mesh), prop)
                let m = _mul(
                    _m(vec3(-0.022, -0.14638461538461536, -0.016), 0.0),
                    [
                        s,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        s,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        s,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        1.0,
                    ]
                )
                self.rotors.push((n, _mul(m, part.matrix), hub, spin))
            }
        }
    }

    fn _add(self, scene: Scene, model: any, m: list[float]) -> void {
        for part in model.parts {
            let n = scene.add(_mesh(part.mesh), _frame_material(part.material))
            self.parts.push((n, _mul(m, part.matrix)))
        }
    }

    #: Place the drone at `pose` with rotors turned to `angle` radians.
    pub fn update(self, pose: transform, angle: float) -> void {
        self.pose = pose
        for (n, m) in self.parts { _place(n, m, pose) }
        for (n, m, hub, spin) in self.rotors {
            _place(n, _mul(_m(hub, angle * spin), m), pose)
        }
    }
}

var _meshes: dict[int, any] = {}

fn _mesh(data: any) -> any {
    let key = id(data)
    let have = _meshes.get(key)
    if have is not null { return have }
    let m = Mesh(data)
    _meshes[key] = m
    return m
}

fn _m(t: vec3, yaw: float) -> list[float] {
    let c = math.cos(yaw)
    let s = math.sin(yaw)
    return [c, -s, 0.0, t.x, s, c, 0.0, t.y, 0.0, 0.0, 1.0, t.z, 0.0, 0.0, 0.0, 1.0]
}

fn _mul(a: list[float], b: list[float]) -> list[float] {
    var out: list[float] = []
    for r in 0..4 {
        for c in 0..4 {
            var s = 0.0
            for k in 0..4 { s += a[r * 4 + k] * b[k * 4 + c] }
            out.push(s)
        }
    }
    return out
}

fn _frame_material(d: any) -> Material {
    let name: str = d.name
    let c = d.base_color
    let base = _rgb(c[0], c[1], c[2])
    if d.base_color_texture is not null {
        let m = Material.from_data(d)
        m.roughness = 0.42
        m.clearcoat = 1.0
        m.clearcoat_roughness = 0.06
        return m
    }
    if name.contains("Metal") { return Material(_rgb(0.75, 0.76, 0.78), 1.0, 0.28) }
    if name.contains("Foam") { return Material(_rgb(0.12, 0.12, 0.12), 0.0, 0.92) }
    if name.contains("Rubber") { return Material(base, 0.0, 0.7) }
    if name.contains("FMUK66") { return Material(_rgb(0.85, 0.85, 0.86), 0.0, 0.35) }
    if name.contains("Antenna") { return Material(base, 0.0, 0.4, clearcoat: 0.4) }
    return Material(base, 0.0, 0.45)
}

fn _motor(name: str) -> Material {
    return Material(_rgb(0.05, 0.05, 0.055), 0.85, 0.32)
}

#: A Menagerie robot from its MJCF, posed at `qpos`, with materials chosen from each geom's color.
fn _robot(scene: Scene, xml: str, qpos: list[float]) -> SceneSync {
    let world = World(load_mjcf(xml).build())
    for (i, v) in qpos.enumerate() { world.qpos[i] = v }
    let sync = SceneSync(world, scene)
    let rgba = world.model.geom_rgba
    for (k, g) in sync.geoms.enumerate() {
        let n = sync.nodes[k]
        if n is null { continue }
        let r = rgba[4 * g]
        let gg = rgba[4 * g + 1]
        let b = rgba[4 * g + 2]
        let lum = (r + gg + b) / 3.0
        var m = Material(_rgb(r, gg, b), 0.0, 0.4)
        if r > 0.85 and gg > 0.9 and b > 0.9 and r < 0.95 {
            m = Material(_rgb(0.82, 0.84, 0.85), 1.0, 0.3)
        } elif lum > 0.85 {
            m = Material(
                _rgb(r * 0.92, gg * 0.92, b * 0.92),
                0.0,
                0.28,
                clearcoat: 0.5,
                clearcoat_roughness: 0.12
            )
        } elif lum < 0.05 {
            m = Material(_rgb(0.06, 0.06, 0.065), 0.0, 0.42)
        } elif lum < 0.3 {
            m = Material(_rgb(r, gg, b), 0.0, 0.38)
        } elif b > r + 0.05 and lum > 0.6 {
            m = Material(_rgb(r, gg, b), 0.35, 0.36)
        }
        n.set_material(m)
    }
    world.sync()
    sync.update()
    return sync
}

fn _ground_set(name: str, tile: float) -> Material? {
    let dir = _home(POLYHAVEN) + "/textures/" + name
    if not Path(dir).is_dir() { return null }
    return texture_set(dir, tile)
}

fn _hdr(name: str) -> str? {
    let p = _home(POLYHAVEN) + "/hdri/" + name + "_2k.hdr"
    return if Path(p).is_file() { p } else { null }
}

var _field: list[GrassField] = []

fn _drone_scene() -> tuple[Scene, X500] {
    let scene = Scene()
    let ground = _ground_set("aerial_grass_rock", 9.0)
    let terrain = Terrain()
    let land = outdoor(
        scene,
        hdr: _hdr("kloofendal_48d_partly_cloudy_puresky"),
        ground: ground,
        terrain: terrain
    )
    _field = [GrassField(scene, terrain, GrassPreset.airfield(), exclude: [0.0, 0.0, 1.62, 1.62])]
    _field[0].cover(land)
    rim(scene, terrain, vec3(0.0, 0.0, 0.0), 1.6, 1.6, 0.55)
    scene.sky.background = 1.0
    scene.update_sky()
    pad(scene, 3.2, ground: _ground_set("asphalt_02", 1.6))
    _markings(scene)
    let drone = X500(scene)
    drone.update(transform(quat(), vec3(0.0, 0.0, 0.24)), 0.3)
    return (scene, drone)
}

fn _markings(scene: Scene) -> void {
    let paint = Material(_rgb(0.72, 0.72, 0.7), 0.0, 0.7)
    let bar = Mesh(box(1.0, 1.0, 1.0))
    let z = 0.006
    let segs = 72
    for i in 0..segs {
        let a = 2.0 * math.PI * i / segs
        scene.add(
            bar,
            paint,
            transform(_yaw(a), vec3(1.3 * math.cos(a), 1.3 * math.sin(a), z)),
            vec3(0.07, 0.115, 0.004)
        )
    }
    for y in [-0.27, 0.27] {
        scene.add(bar, paint, transform(quat(), vec3(0.0, y, z)), vec3(0.8, 0.1, 0.004))
    }
    scene.add(bar, paint, transform(quat(), vec3(0.0, 0.0, z)), vec3(0.1, 0.54, 0.004))
}

fn _studio_scene() -> Scene {
    let scene = Scene()
    studio(scene, distance: 2.6, key_azimuth: 2.5)
    let _go2 = _robot(
        scene,
        _home(MENAGERIE) + "/unitree_go2/go2.xml",
        [
            0.15,
            0.55,
            0.27,
            0.9659,
            0.0,
            0.0,
            -0.2588,
            0.0,
            0.9,
            -1.8,
            0.0,
            0.9,
            -1.8,
            0.0,
            0.9,
            -1.8,
            0.0,
            0.9,
            -1.8,
        ]
    )
    let _panda = _robot(
        scene,
        _home(MENAGERIE) + "/franka_emika_panda/panda.xml",
        [0.2, -0.25, 0.0, -2.25, 0.0, 2.0, 1.0, 0.04, 0.04]
    )
    return scene
}

fn _grid_scene() -> Scene {
    let scene = Scene()
    warehouse(scene, ground: _ground_set("concrete_floor_worn_001", 2.5))
    let ball = Mesh(sphere(0.22, 96, 48))
    let colors = [
        _rgb(0.95, 0.64, 0.38),
        _rgb(0.75, 0.75, 0.77),
        _rgb(0.55, 0.06, 0.05),
        _rgb(0.05, 0.25, 0.6),
        _rgb(0.9, 0.9, 0.9),
    ]
    for row in 0..5 {
        for col in 0..6 {
            let rough = 0.05 + 0.19 * col
            let metal = if row < 2 { 1.0 } else { 0.0 }
            let m = Material(colors[row], metal, rough, clearcoat: if row == 3 { 1.0 } else { 0.0 })
            scene.add(ball, m, transform(quat(), vec3(row * 0.55 - 1.1, col * 0.55 - 1.375, 0.22)))
        }
    }
    return scene
}

fn _shot(renderer: Renderer, target: Target, path: str, w: int, h: int) -> void {
    save_png(path, encode_rgba(target.capture(), w, h))
    print(f"wrote {path}")
}

fn _time_raster(scene: Scene, cam: Camera, w: int, h: int) -> float {
    let target = Target.offscreen_target(w, h, 1)
    let r = Renderer(target, RASTER)
    for _i in 0..20 { r.render(scene, cam, wait: true) }
    var best = 1e9
    var sum = 0.0
    for _i in 0..60 {
        r.render(scene, cam, wait: true)
        sum += r.gpu_ms
        if r.gpu_ms < best { best = r.gpu_ms }
    }
    target.free()
    print(f"raster {w}x{h} all effects: gpu {sum / 60.0:.2f} ms mean, {best:.2f} ms best")
    return sum / 60.0
}

fn _time_pt(scene: Scene, cam: Camera, w: int, h: int) -> void {
    let target = Target.offscreen_target(w, h, 1)
    let r = Renderer(target, PATHTRACE)
    r.settings.samples_per_frame = 4
    r.render_still(scene, cam, 8)
    let t0 = precise.monotonic_ns()
    r.render_still(scene, cam, 64)
    let s = (precise.monotonic_ns() - t0) / 1e9
    target.free()
    print(
        f"path tracer {w}x{h}: {64.0 / s:.1f} samples per pixel per second ({64.0 * w * h / s / 1e6:.0f} M paths/s)"
    )
}

fn _turntable(scene: Scene, drone: X500, t: float) -> Camera {
    scene.set_time(t)
    let a = 0.35 * t + 2.5
    let lift = 0.55 * (0.5 - 0.5 * math.cos(math.PI * min(t / 2.0, 1.0)))
    let z = 0.24 + lift
    drone.update(transform(quat(), vec3(0.0, 0.0, z)), 2.0 * math.PI * 90.0 * t)
    return Camera(
        look_at(
            vec3(1.6 * math.cos(a), 1.6 * math.sin(a), 0.45 + 0.4 * lift),
            vec3(0.0, 0.0, z - 0.05)
        ),
        fov_y: 0.6
    )
}

fn main() -> void {
    if not is_available() or not has_raytracing() {
        print("render_showcase needs a Metal GPU with ray tracing")
        return
    }
    let size = _arg("--size", "1920x1080").split("x")
    let w = int(size[0])
    let h = int(size[1])
    let quick = _flag("--quick")
    let spp = int(_arg("--spp", if quick { "64" } else { "512" }))
    let seconds = float(_arg("--seconds", if quick { "1" } else { "5" }))
    let out = _arg("--out", Path(cwd()).join("media/showcase").to_str())
    Path(out).mkdir(parents: true, exist_ok: true)
    let target = Target.offscreen_target(w, h, 1)
    let raster = Renderer(target, RASTER)
    let pt = Renderer(target, PATHTRACE)
    pt.settings.samples_per_frame = 8
    let (drone_scene, drone) = _drone_scene()
    let drone_cam = Camera(look_at(vec3(-1.05, -0.8, 0.5), vec3(0.0, 0.0, 0.3)), fov_y: 0.6)
    let _built = _field[0].update(drone_cam.pose.p, wait: true)
    let studio_scene = _studio_scene()
    let studio_cam = Camera(look_at(vec3(-2.4, 0.25, 1.0), vec3(0.2, 0.08, 0.42)), fov_y: 0.52)
    let grid_scene = _grid_scene()
    let grid_cam = Camera(look_at(vec3(-3.4, -0.9, 2.6), vec3(-0.05, 0.0, 0.1)), fov_y: 0.6)
    let shots = [
        ("drone", drone_scene, drone_cam),
        ("studio", studio_scene, studio_cam),
        ("materials", grid_scene, grid_cam),
    ]
    let only = _arg("--only", "")
    for (name, scene, cam) in shots {
        if only != "" and only != name { continue }
        raster.render_still(scene, cam, if quick { 16 } else { 64 })
        _shot(raster, target, f"{out}/{name}_raster.png", w, h)
        pt.render_still(scene, cam, spp)
        _shot(pt, target, f"{out}/{name}_pathtraced.png", w, h)
    }
    if _flag("--stills") { return }
    let ms = _time_raster(drone_scene, drone_cam, 1920, 1080)
    _time_raster(studio_scene, studio_cam, 1920, 1080)
    _time_pt(drone_scene, drone_cam, 1920, 1080)
    let fps = 60.0
    let frames = int(seconds * fps)
    let video = VideoWriter(f"{out}/drone_turntable.mp4", w, h, fps, "hevc", 0.85)
    let at = |t| _turntable(drone_scene, drone, t)
    for i in 0..frames {
        raster.render_motion(drone_scene, at, i / fps, 0.5 / fps, if quick { 8 } else { 24 })
        video.write(target)
    }
    video.close()
    print(f"wrote {out}/drone_turntable.mp4")
    contact_sheet(f"{out}/drone_turntable.mp4", f"{out}/drone_turntable_sheet.png", 8, 4, 480)
    print(f"raster frame time at 1080p: {ms:.2f} ms")
    target.free()
}
