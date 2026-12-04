#: Franka Panda (MuJoCo Menagerie, with its hand) picking up cubes on a table and stacking them: damped
#: least-squares IK to joint waypoints, the arm's own position actuators, one position actuator per finger, all
#: contact by the physics. Simulates first, then renders 1080p60. Run: `jaithon run packages/jaizebo/tools/record_panda.jai -- <out.mp4>`.
import std.math as math
import std.os as os
from std.linalg import vec3
from std.render import Camera, RASTER, RenderSettings, record_scene
from std.time import monotonic_ns
from jaizebo.cinema import OrbitRig, Tripod, blend
from jaizebo.environment import Environment
from jaizebo.phys.appearance import MaterialSpec
from jaizebo.phys.mjcf import load_mjcf
from jaizebo.phys.multibody import Builder, GEOM_BOX, GEOM_CYLINDER, JNT_FREE
from jaizebo.phys.world import World
from jaizebo.scene_sync import SceneSync

let args = os.argv()
var k = 0
for (i, a) in args.enumerate() {
    if a.ends_with("record_panda.jai") { k = i }
}
let out = args[k + 1]
let sim_only = args.contains("--sim-only")
let fps = 60.0
let menagerie = os.env("MENAGERIE") ?? f"{os.home_dir()}/Developer/forks/mujoco_menagerie"
let table_z = 0.32
let cube = 0.025

fn _material(b: Builder, name: str, rgba: list[float], rough: float) -> str {
    let m = MaterialSpec(name, rgba)
    m.roughness = rough
    b.materials[name] = m
    return name
}

fn build() -> Builder {
    let b = load_mjcf(f"{menagerie}/franka_emika_panda/panda.xml")
    for (name, joint) in [("finger1", "finger_joint1"), ("finger2", "finger_joint2")] {
        let a = b.add_actuator(name, b.joint_id(joint))
        a.gain = 1500.0
        a.bias = [0.0, -1500.0, -80.0]
        a.forcelimited = true
        a.forcerange = [-40.0, 40.0]
    }
    let top = _material(b, "tabletop", [0.32, 0.22, 0.14, 1.0], 0.55)
    let steel = _material(b, "steel", [0.62, 0.64, 0.66, 1.0], 0.35)
    b.materials[steel].metallic = 1.0
    let t = b.add_geom("table", 0, GEOM_BOX, [0.32, 0.45, 0.02])
    t.pos = [0.55, 0.0, table_z - 0.02]
    t.material = top
    t.rgba = b.materials[top].rgba
    for (x, y) in [(0.27, 0.41), (0.83, 0.41), (0.27, -0.41), (0.83, -0.41)] {
        let leg = b.add_geom("leg", 0, GEOM_CYLINDER, [0.02, (table_z - 0.04) / 2.0])
        leg.pos = [x, y, (table_z - 0.04) / 2.0]
        leg.material = steel
        leg.rgba = b.materials[steel].rgba
    }
    let colors = [[0.75, 0.08, 0.06, 1.0], [0.06, 0.3, 0.75, 1.0], [0.9, 0.62, 0.05, 1.0]]
    for (i, xy) in [[0.5, -0.2], [0.62, -0.05], [0.45, 0.05]].enumerate() {
        let body = b.add_body(f"cube{i}", 0, [xy[0], xy[1], table_z + cube], [1.0, 0.0, 0.0, 0.0])
        b.add_joint(f"cube{i}_free", body, JNT_FREE)
        let g = b.add_geom(f"cube{i}_geom", body, GEOM_BOX, [cube, cube, cube])
        g.material = _material(b, f"cube{i}", colors[i], 0.4)
        g.rgba = colors[i]
        g.mass = 0.08
        g.friction = [1.2, 0.01, 0.0002]
        g.condim = 4
    }
    return b
}

let w = World(build().build())
let ik = World(build().build())
let m = w.model
let home: list[float] = [0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853]
for j in 0..7 { w.qpos[j] = home[j] }
w.qpos[7] = 0.04
w.qpos[8] = 0.04
let hand = m.body_id("hand")
let tcp = 0.1034

fn tcp_of(wd: World) -> list[float] {
    let r = wd.xmat
    let p = wd.xpos
    return [
        p[3 * hand] + r[9 * hand + 2] * tcp,
        p[3 * hand + 1] + r[9 * hand + 5] * tcp,
        p[3 * hand + 2] + r[9 * hand + 8] * tcp,
    ]
}

fn _err(wd: World, target: list[float], yaw: float) -> list[float] {
    let p = tcp_of(wd)
    let r = wd.xmat
    let c = math.cos(yaw)
    let s = math.sin(yaw)
    let want = [[c, s, 0.0], [s, -c, 0.0], [0.0, 0.0, -1.0]]
    var e = [target[0] - p[0], target[1] - p[1], target[2] - p[2], 0.0, 0.0, 0.0]
    for col in 0..3 {
        let have = [r[9 * hand + col], r[9 * hand + 3 + col], r[9 * hand + 6 + col]]
        let d = want[col]
        e[3] += 0.5 * (have[1] * d[2] - have[2] * d[1])
        e[4] += 0.5 * (have[2] * d[0] - have[0] * d[2])
        e[5] += 0.5 * (have[0] * d[1] - have[1] * d[0])
    }
    return e
}

fn solve(target: list[float], yaw: float, seed: list[float]) -> list[float] {
    var q = seed[:]
    for _it in 0..60 {
        for j in 0..7 { ik.qpos[j] = q[j] }
        ik.sync()
        let e = _err(ik, target, yaw)
        var norm = 0.0
        for v in e { norm += v * v }
        if norm < 1e-10 { break }
        var jac: list[list[float]] = []
        for j in 0..7 {
            ik.qpos[j] = q[j] + 1e-5
            ik.sync()
            let e2 = _err(ik, target, yaw)
            ik.qpos[j] = q[j]
            jac.push([(e[r] - e2[r]) / 1e-5 for r in 0..6])
        }
        var a: list[list[float]] = [[0.0] * 6 for _ in 0..6]
        for r in 0..6 {
            for c in 0..6 {
                var sum = if r == c { 1e-4 } else { 0.0 }
                for j in 0..7 { sum += jac[j][r] * jac[j][c] }
                a[r][c] = sum
            }
        }
        var x = e[:]
        for col in 0..6 {
            var piv = col
            for r in col + 1..6 {
                if abs(a[r][col]) > abs(a[piv][col]) { piv = r }
            }
            let tmp = a[col]
            a[col] = a[piv]
            a[piv] = tmp
            let tx = x[col]
            x[col] = x[piv]
            x[piv] = tx
            for r in col + 1..6 {
                let f = a[r][col] / a[col][col]
                for c in col..6 { a[r][c] -= f * a[col][c] }
                x[r] -= f * x[col]
            }
        }
        for r2 in 0..6 {
            let r = 5 - r2
            var sum = x[r]
            for c in r + 1..6 { sum -= a[r][c] * x[c] }
            x[r] = sum / a[r][r]
        }
        for j in 0..7 {
            var dq = 0.0
            for r in 0..6 { dq += jac[j][r] * x[r] }
            q[j] += dq
            let lo = m.jnt_range[2 * j]
            let hi = m.jnt_range[2 * j + 1]
            q[j] = min(hi - 0.01, max(lo + 0.01, q[j]))
        }
    }
    return q
}

class Key {
    pub var t: float
    pub var q: list[float]
    pub var grip: float

    fn init(self, t: float, q: list[float], grip: float) {
        self.t = t
        self.q = q
        self.grip = grip
    }
}

var keys: list[Key] = [Key(0.0, home, 0.04)]
var seed = home
var clock = 1.0
let above = 0.14
let open = 0.04
let shut = 0.0
let stack_xy = [0.58, 0.22]
for (i, src) in [[0.5, -0.2], [0.62, -0.05], [0.45, 0.05]].enumerate() {
    let pick_z = table_z + cube
    let place_z = table_z + cube + 2.0 * cube * i + 0.004
    let moves = [
        ([src[0], src[1], pick_z + above], open, 1.4),
        ([src[0], src[1], pick_z], open, 1.0),
        ([src[0], src[1], pick_z], shut, 0.6),
        ([src[0], src[1], pick_z + above + 0.05 * i], shut, 0.9),
        ([stack_xy[0], stack_xy[1], place_z + above], shut, 1.4),
        ([stack_xy[0], stack_xy[1], place_z], shut, 1.0),
        ([stack_xy[0], stack_xy[1], place_z], open, 0.6),
        ([stack_xy[0], stack_xy[1], place_z + above], open, 0.8),
    ]
    for (p, g, d) in moves {
        let q = solve(p, 0.0, seed)
        seed = q
        clock += d
        keys.push(Key(clock, q, g))
    }
}
clock += 0.8
keys.push(Key(clock, home, open))
let seconds = clock + 2.0
print(f"panda: {keys.len()} waypoints, {seconds:.1f} s")

fn _smooth(x: float) -> float {
    let s = min(1.0, max(0.0, x))
    return s * s * (3.0 - 2.0 * s)
}

fn command(t: float) -> void {
    var i = 0
    while i + 1 < keys.len() and keys[i + 1].t <= t { i += 1 }
    let a = keys[i]
    let b = if i + 1 < keys.len() { keys[i + 1] } else { a }
    let s = if b.t > a.t { _smooth((t - a.t) / (b.t - a.t)) } else { 1.0 }
    for j in 0..7 { w.ctrl[j] = a.q[j] + (b.q[j] - a.q[j]) * s }
    let g = if b.grip < a.grip { b.grip } else { a.grip + (b.grip - a.grip) * s }
    w.ctrl[7] = g
    w.ctrl[8] = g
}

let dt = m.opt[0]
let steps_per_frame = int(1.0 / (fps * dt) + 0.5)
let frames = int(seconds * fps)
var states: list[list[float]] = []
let t_sim = monotonic_ns()
for f in 0..frames {
    states.push(w.qpos[:])
    for _s in 0..steps_per_frame {
        command(w.time)
        w.step()
    }
}
let sim_s = (monotonic_ns() - t_sim) / 1e9
let cube_z = [w.qpos[9 + 7 * c + 2] for c in 0..3]
print(
    f"panda: {frames * steps_per_frame} steps simulated in {sim_s:.2f} s (RTF {seconds / sim_s:.1f}); cube heights {cube_z}"
)
if sim_only { os.exit(0) }

let sync = SceneSync(w, planes: false)
let env = Environment(sync.scene, "airfield", pad: false)
let orbit = OrbitRig(vec3(0.45, 0.0, 0.35), 1.45, 0.55, 0.07, -0.9, 0.62)
let close = Tripod(vec3(1.1, -0.6, 0.62), 0.65)
close.thirds = 1.0 / 3.0

class Clock {
    pub var last: float

    fn init(self) { self.last = 0.0 }
}

let cam_clock = Clock()

fn camera_at(t: float) -> Camera {
    let f = min(frames - 1, int(t * fps + 0.5))
    let s = states[f]
    for i in 0..s.len() { w.qpos[i] = s[i] }
    w.sync()
    sync.update()
    let dtf = max(1e-3, t - cam_clock.last)
    cam_clock.last = t
    let p = tcp_of(w)
    let close_cam = close.update(vec3(p[0], p[1], p[2] + 0.02), dtf)
    let wide = orbit.at(t, vec3(0.5, 0.0, 0.38))
    let mix = 0.5 - 0.5 * math.cos(2.0 * math.PI * t / 14.0)
    return blend(wide, close_cam, (mix - 0.35) / 0.3)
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
    settings: RenderSettings()
)
print(f"panda: {frames} frames rendered in {(monotonic_ns() - start) / 1e9:.1f} s -> {out}")
