#: `SimViewer`: a std.render window on a `World` with orbit camera, contact and body-frame overlays, pause, step
#: and reset keys; `record` renders the same view offscreen to PNG frames and an MP4 through ffmpeg.
from std.gpu.launch import GPU, array
from std.gui import Event, Window
from std.linalg import mat44, vec3
from std.render import Camera, Material, Mesh, Node, OrbitCamera, Renderer, Target, arrow, encode_rgba, save_png
from std.render import RASTER, SKY_PHYSICAL, sphere
from std.time import monotonic_ns
import std.os as os
from .scene_sync import SceneSync
from .phys.kernels import CON_STRIDE
from .phys.world import World

#: Key codes the viewer reads (`std.gui` platform codes). C: contact points and normals.
pub const KEY_CONTACTS: int = 6
#: F: body frames.
pub const KEY_FRAMES: int = 9
#: Space: pause.
pub const KEY_PAUSE: int = 44
#: N: one step while paused.
pub const KEY_STEP: int = 17
#: R: reset the world.
pub const KEY_RESET: int = 21
#: Escape: quit.
pub const KEY_QUIT: int = 41

#: The ffmpeg used to assemble videos.
pub const FFMPEG: str = "/opt/homebrew/bin/ffmpeg"

@compile
fn _contact_matrices(
    ncon: int,
    stride: int,
    con: list[float],
    radius: float,
    length: float,
    dots: list[float],
    arrows: list[float]
) -> void {
    for c in 0..ncon {
        let o = stride * c
        let px = con[o + 1]
        let py = con[o + 2]
        let pz = con[o + 3]
        let nx = con[o + 4]
        let ny = con[o + 5]
        let nz = con[o + 6]
        var ux = 0.0
        var uy = 0.0
        var uz = 1.0
        if nz > 0.9 or nz < -0.9 {
            ux = 1.0
            uz = 0.0
        }
        var ax = uy * nz - uz * ny
        var ay = uz * nx - ux * nz
        var az = ux * ny - uy * nx
        let al = (ax * ax + ay * ay + az * az) ** 0.5
        ax = ax / al
        ay = ay / al
        az = az / al
        let bx = ny * az - nz * ay
        let by = nz * ax - nx * az
        let bz = nx * ay - ny * ax
        let d = 16 * c
        for k in 0..16 { dots[d + k] = 0.0 }
        dots[d] = radius
        dots[d + 5] = radius
        dots[d + 10] = radius
        dots[d + 3] = px
        dots[d + 7] = py
        dots[d + 11] = pz
        dots[d + 15] = 1.0
        arrows[d] = nx * length
        arrows[d + 1] = ax * length
        arrows[d + 2] = bx * length
        arrows[d + 3] = px
        arrows[d + 4] = ny * length
        arrows[d + 5] = ay * length
        arrows[d + 6] = by * length
        arrows[d + 7] = py
        arrows[d + 8] = nz * length
        arrows[d + 9] = az * length
        arrows[d + 10] = bz * length
        arrows[d + 11] = pz
        arrows[d + 12] = 0.0
        arrows[d + 13] = 0.0
        arrows[d + 14] = 0.0
        arrows[d + 15] = 1.0
    }
}

@compile
fn _frame_matrices(
    nbody: int,
    axis: int,
    length: float,
    xpos: list[float],
    xmat: list[float],
    out: list[float]
) -> void {
    for b in 1..nbody {
        let o = 16 * (b - 1)
        let c1 = (axis + 1) % 3
        let c2 = (axis + 2) % 3
        for r in 0..3 {
            out[o + 4 * r] = xmat[9 * b + 3 * r + axis] * length
            out[o + 4 * r + 1] = xmat[9 * b + 3 * r + c1] * length
            out[o + 4 * r + 2] = xmat[9 * b + 3 * r + c2] * length
            out[o + 4 * r + 3] = xpos[3 * b + r]
        }
        out[o + 12] = 0.0
        out[o + 13] = 0.0
        out[o + 14] = 0.0
        out[o + 15] = 1.0
    }
}

#: Contact points (spheres), contact normals (arrows) and body frames (red, green, blue axes) over a `SceneSync`.
pub class Overlays {
    pub let sync: SceneSync
    pub var show_contacts: bool
    pub var show_frames: bool
    pub var contact_radius: float
    pub var normal_length: float
    pub var frame_length: float
    var _cap: int
    var _dots: any
    var _arrows: any
    var _dot_node: Node?
    var _arrow_node: Node?
    var _axes: list[any]
    var _axis_nodes: list[Node]

    #: Overlays for `sync`'s scene, hidden until switched on.
    pub fn init(self, sync: SceneSync, frame_length: float = 0.1) {
        self.sync = sync
        self.show_contacts = false
        self.show_frames = false
        self.contact_radius = 0.01
        self.normal_length = 0.1
        self.frame_length = frame_length
        self._cap = 0
        self._dots = null
        self._arrows = null
        self._dot_node = null
        self._arrow_node = null
        self._axes = []
        self._axis_nodes = []
        let nb = sync.world.model.nbody
        if nb > 1 {
            let shaft = arrow(1.0, 0.03, 0.08, 0.25, 12)
            let mesh = Mesh(shaft)
            for color in [[0.9, 0.1, 0.1, 1.0], [0.1, 0.8, 0.1, 1.0], [0.1, 0.2, 0.95, 1.0]] {
                let arr = array(mat44, nb - 1, device: GPU)
                let n = sync.scene.add_instances(
                    mesh,
                    arr,
                    Material(color, unlit: true, cast_shadows: false)
                )
                n.set_ids(0, 0)
                n.set_visible(false)
                self._axes.push(arr)
                self._axis_nodes.push(n)
            }
        }
        self._grow(64)
    }

    fn _grow(self, cap: int) -> void {
        let scene = self.sync.scene
        let dots = array(mat44, cap, device: GPU)
        let arrows = array(mat44, cap, device: GPU)
        let dn = self._dot_node
        let an = self._arrow_node
        if dn is not null { dn.remove() }
        if an is not null { an.remove() }
        let d = scene.add_instances(
            Mesh(sphere(1.0, 12, 8)),
            dots,
            Material([1.0, 0.2, 0.1, 1.0], unlit: true, cast_shadows: false)
        )
        let a = scene.add_instances(
            Mesh(arrow(1.0, 0.03, 0.08, 0.25, 12)),
            arrows,
            Material([1.0, 0.85, 0.1, 1.0], unlit: true, cast_shadows: false)
        )
        d.set_ids(0, 0)
        a.set_ids(0, 0)
        self._dots = dots
        self._arrows = arrows
        self._dot_node = d
        self._arrow_node = a
        self._cap = cap
    }

    #: Rebuild the overlay instances from the world's contacts and body frames.
    pub fn update(self) -> void {
        let w = self.sync.world
        let scene = self.sync.scene
        let n = if self.show_contacts { w.ncon } else { 0 }
        if n > self._cap { self._grow(2 * n) }
        let dn = self._dot_node ?? (throw ValueError("no contact node"))
        let an = self._arrow_node ?? (throw ValueError("no contact node"))
        let dots: array[any] = self._dots
        let arrows: array[any] = self._arrows
        if n > 0 {
            dots.sync()
            arrows.sync()
            _contact_matrices(
                n,
                CON_STRIDE,
                w.con,
                self.contact_radius,
                self.normal_length,
                dots._storage(),
                arrows._storage()
            )
        }
        scene.set_instance_count(dn, dots, n)
        scene.set_instance_count(an, arrows, n)
        dn.set_visible(n > 0)
        an.set_visible(n > 0)
        for (axis, node) in self._axis_nodes.enumerate() {
            node.set_visible(self.show_frames)
            if self.show_frames {
                let arr: array[any] = self._axes[axis]
                arr.sync()
                _frame_matrices(
                    w.model.nbody,
                    axis,
                    self.frame_length,
                    w.xpos,
                    w.xmat,
                    arr._storage()
                )
            }
        }
    }
}

#: The center and radius of the world's bodies (excluding the world body) at the current state.
pub fn body_bounds(w: World) -> (vec3, float) {
    let nb = w.model.nbody
    if nb <= 1 { return (vec3(), 1.0) }
    var lo: list[float] = [1e30, 1e30, 1e30]
    var hi: list[float] = [-1e30, -1e30, -1e30]
    for b in 1..nb {
        for k in 0..3 {
            lo[k] = min(lo[k], w.xpos[3 * b + k])
            hi[k] = max(hi[k], w.xpos[3 * b + k])
        }
    }
    let c = vec3((lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0, (lo[2] + hi[2]) / 2.0)
    let r = max(
        0.25,
        ((hi[0] - lo[0]) ** 2 + (hi[1] - lo[1]) ** 2 + (hi[2] - lo[2]) ** 2) ** 0.5 / 2.0
    )
    return (c, r)
}

#: An orbit camera framing every body of `w` from the south-east, 25 degrees up.
pub fn auto_orbit(w: World) -> OrbitCamera {
    w.sync()
    let (c, r) = body_bounds(w)
    return OrbitCamera(c, max(1.2, 4.0 * r), -0.7, 0.42)
}

#: A window on `world`: drag to orbit (left) or pan (right), scroll to zoom; C toggles contacts, F body frames,
#: space pauses, N steps once while paused, R resets, Escape quits. The simulation runs in real time.
pub class SimViewer {
    pub let world: World
    pub let sync: SceneSync
    pub let overlays: Overlays
    pub var orbit: OrbitCamera
    pub var paused: bool
    pub var quit: bool
    pub var on_step: any
    pub var steps_per_frame_cap: int

    #: A viewer on `world` (its scene is built now; the window opens in `run`).
    pub fn init(self, world: World, on_step: any = null) {
        self.world = world
        self.sync = SceneSync(world)
        let sky = self.sync.scene.sky
        sky.model = SKY_PHYSICAL
        sky.set_sun(0.7, 0.6)
        sky.sun_intensity = 3.5
        sky.sun_color = [1.0, 1.0, 1.0]
        sky.sun_radius = 0.01
        sky.fog = 0.0015
        self.sync.scene.update_sky()
        self.overlays = Overlays(self.sync)
        self.orbit = auto_orbit(world)
        self.paused = false
        self.quit = false
        self.on_step = on_step
        self.steps_per_frame_cap = 200
    }

    #: Apply key `code` (one of the `KEY_*` codes); returns whether it was one of them.
    pub fn key(self, code: int) -> bool {
        if code == KEY_CONTACTS {
            self.overlays.show_contacts = not self.overlays.show_contacts
        } elif code == KEY_FRAMES {
            self.overlays.show_frames = not self.overlays.show_frames
        } elif code == KEY_PAUSE {
            self.paused = not self.paused
        } elif code == KEY_STEP {
            if self.paused { self.step(1) }
        } elif code == KEY_RESET {
            self.world.reset()
        } elif code == KEY_QUIT {
            self.quit = true
        } else {
            return false
        }
        return true
    }

    #: Step the simulation `n` times, calling `on_step` before each step.
    pub fn step(self, n: int = 1) -> void {
        let cb = self.on_step
        for _i in 0..n {
            if cb is not null { cb(self.world) }
            self.world.step()
        }
    }

    #: Advance the simulation by `seconds` of sim time unless paused.
    pub fn advance(self, seconds: float) -> void {
        if self.paused { return }
        let dt = self.world.model.opt[0]
        let n = min(self.steps_per_frame_cap, int(seconds / dt + 0.5))
        if self.on_step is null {
            self.world.run(n)
        } else {
            self.step(n)
        }
    }

    #: Pose the scene and overlays for the current state.
    pub fn refresh(self) -> void {
        self.world.sync()
        self.sync.update()
        self.overlays.update()
    }

    #: Open a `width` by `height` window and run until it closes, Escape, or `seconds` of sim time pass.
    pub fn run(
        self,
        width: int = 1280,
        height: int = 720,
        title: str = "jaiZebo",
        seconds: float = -1.0
    ) -> void {
        let window = Window(width, height, title, 60)
        let renderer = Renderer(Target.for_window(window), RASTER)
        renderer.settings.exposure_compensation = -0.5
        var last = monotonic_ns()
        while not self.quit and window.poll() {
            for e in window.events() {
                match e {
                    Event.KeyDown(code, repeat) => { if not repeat { let _k = self.key(code) } }
                    Event.MouseDown(b, x, y) => self.orbit.feed("down", float(x), float(y), b),
                    Event.MouseUp(b, x, y) => self.orbit.feed("up", float(x), float(y), b),
                    Event.MouseMove(x, y) => self.orbit.feed("move", float(x), float(y)),
                    Event.Wheel(dx, dy) => self.orbit.feed("wheel", dx, dy),
                    _ => { }
                }
            }
            let now = monotonic_ns()
            self.advance((now - last) / 1e9)
            last = now
            self.refresh()
            renderer.render(self.sync.scene, self.orbit.camera)
            window.present()
            if seconds >= 0.0 and self.world.time >= seconds { break }
        }
        renderer.target.free()
        window.close()
    }
}

fn _even(n: int) -> int { return n - n % 2 }

#: Render `seconds` of `world` offscreen at `fps` into `<path without .mp4>_frames/frame_NNNN.png` and assemble
#: `path` (an .mp4) with ffmpeg; returns the frame count. `camera` defaults to an orbit framing the bodies,
#: `track` re-centers it on that body every frame, and `on_step(world)` runs before every physics step.
pub fn record(
    world: World,
    path: str,
    seconds: float,
    fps: int = 30,
    width: int = 1280,
    height: int = 720,
    camera: Camera? = null,
    track: int = -1,
    contacts: bool = false,
    frames: bool = false,
    on_step: any = null,
    keep_frames: bool = false
) -> int {
    let w = _even(width)
    let h = _even(height)
    let viewer = SimViewer(world, on_step)
    viewer.overlays.show_contacts = contacts
    viewer.overlays.show_frames = frames
    let orbit = viewer.orbit
    let target = Target.offscreen_target(w, h)
    let renderer = Renderer(target, RASTER)
    renderer.settings.exposure_compensation = -0.5
    let dir = if path.ends_with(".mp4") {
        path.slice(0, path.len() - 4) + "_frames"
    } else {
        path + "_frames"
    }
    let _rm = os.run(["rm", "-rf", dir])
    let _mk = os.run_checked(["mkdir", "-p", dir])
    let nframes = max(1, int(seconds * fps + 0.5))
    let dt = world.model.opt[0]
    let start = world.steps
    for f in 0..nframes {
        let want = int(f / (fps * dt) + 0.5)
        if want > world.steps - start { viewer.step(want - (world.steps - start)) }
        viewer.refresh()
        if track > 0 {
            orbit.target = vec3(
                world.xpos[3 * track],
                world.xpos[3 * track + 1],
                world.xpos[3 * track + 2]
            )
            orbit.feed("wheel", 0.0, 0.0)
        }
        let cam = camera ?? orbit.camera
        renderer.render(viewer.sync.scene, cam, wait: true)
        let shot = target.capture()
        save_png(f"{dir}/frame_{f:04d}.png", encode_rgba(shot, w, h))
    }
    target.free()
    let out = os.run(
        [
            FFMPEG,
            "-y",
            "-loglevel",
            "error",
            "-framerate",
            f"{fps}",
            "-i",
            f"{dir}/frame_%04d.png",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            path,
        ]
    )
    if out.exit_code != 0 { throw OSError(f"ffmpeg failed: {out.stderr}") }
    if not keep_frames { let _rm2 = os.run(["rm", "-rf", dir]) }
    viewer.sync.free()
    return nframes
}
