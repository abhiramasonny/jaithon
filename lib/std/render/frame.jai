#: Render targets (a `std.gui` window or an offscreen texture), a small frame graph of passes with
#: dependencies, the `Renderer` that runs it, and a ready-made orbit `Viewer` with an FPS overlay.
from std.gpu.launch import GPU, Launch, U32, adopt, array
from std.gui import Event, Window
from std.gui.canvas import Canvas
from std.gui.image import Image
from std.render.camera import Camera, OrbitCamera
from std.render.scene import Scene
from std.render.video import VideoWriter
import std.time.precise as precise

#: `Renderer` modes: the sensor-grade forward renderer (MSAA, gradient sky, ACES), the photoreal hybrid
#: raster pipeline, and the progressive path tracer.
pub const BASIC: int = 0
#: See `BASIC`.
pub const RASTER: int = 1
#: See `BASIC`.
pub const PATHTRACE: int = 2

#: Display transforms for `RenderSettings.tonemap`.
pub const TONEMAP_ACES: int = 0
#: See `TONEMAP_ACES`.
pub const TONEMAP_AGX: int = 1
#: See `TONEMAP_ACES`.
pub const TONEMAP_AGX_PUNCHY: int = 2

#: Quality switches of the photoreal modes. `accumulate` turns temporal AA and motion blur off and
#: averages every frame since `Renderer.reset` instead (offline stills and shutter-blurred video).
#: `noise_shot` (variance per unit of linear signal) and `noise_read` (standard deviation) add sensor
#: noise in linear light before the display transform, repeatable for a given `noise_seed` and frame.
pub class RenderSettings {
    pub var taa: bool
    pub var bloom: bool
    pub var bloom_strength: float
    pub var motion_blur: bool
    pub var motion_blur_scale: float
    pub var ao: bool
    pub var ao_radius: float
    pub var ao_strength: float
    pub var rt_shadows: bool
    pub var rt_reflections: bool
    pub var auto_exposure: bool
    pub var exposure_compensation: float
    pub var tonemap: int
    pub var vignette: float
    pub var grain: float
    pub var sharpen: float
    pub var accumulate: bool
    pub var denoise: bool
    pub var max_bounces: int
    pub var samples_per_frame: int
    pub var clamp_radiance: float
    pub var aperture: float
    pub var focus_distance: float
    pub var noise_shot: float
    pub var noise_read: float
    pub var noise_seed: int

    #: Every effect on: the real-time photoreal look.
    pub fn init(self) {
        self.taa = true
        self.bloom = true
        self.bloom_strength = 0.035
        self.motion_blur = true
        self.motion_blur_scale = 0.5
        self.ao = true
        self.ao_radius = 0.6
        self.ao_strength = 1.0
        self.rt_shadows = false
        self.rt_reflections = true
        self.auto_exposure = false
        self.exposure_compensation = 0.0
        self.tonemap = TONEMAP_AGX_PUNCHY
        self.vignette = 0.15
        self.grain = 0.0
        self.sharpen = 0.15
        self.accumulate = false
        self.denoise = true
        self.max_bounces = 6
        self.samples_per_frame = 1
        self.clamp_radiance = 20.0
        self.aperture = 0.0
        self.focus_distance = 5.0
        self.noise_shot = 0.0
        self.noise_read = 0.0
        self.noise_seed = 0
    }

    #: The 27 floats the render primitives take, for `mode`.
    pub fn record(self, mode: int) -> list[float] {
        let b = |x| if x { 1.0 } else { 0.0 }
        return [
            float(mode),
            b(self.taa),
            b(self.bloom),
            b(self.motion_blur),
            b(self.ao),
            b(self.rt_shadows),
            b(self.rt_reflections),
            b(self.auto_exposure),
            b(self.accumulate),
            b(self.denoise),
            float(self.max_bounces),
            float(self.samples_per_frame),
            float(self.tonemap),
            self.bloom_strength,
            self.motion_blur_scale,
            self.ao_radius,
            self.ao_strength,
            self.exposure_compensation,
            self.vignette,
            self.grain,
            self.clamp_radiance,
            self.aperture,
            self.focus_distance,
            self.sharpen,
            self.noise_shot,
            self.noise_read,
            float(self.noise_seed),
        ]
    }
}

#: Where frames go: a window's Metal layer or an offscreen sRGB texture.
pub class Target {
    pub let handle: int
    pub let offscreen: bool

    #: Wrap a native target handle.
    pub fn init(self, handle: int, offscreen: bool) {
        self.handle = handle
        self.offscreen = offscreen
    }

    #: A target drawing into `window` (the window's CPU back buffer is no longer shown).
    pub static fn for_window(window: Window) -> Target {
        return Target(__prim__.render_target_window(window.native_handle()), false)
    }

    #: An offscreen `width` by `height` target, multisampled 4x unless `samples` is 1.
    pub static fn offscreen_target(width: int, height: int, samples: int = 4) -> Target {
        return Target(__prim__.render_target_offscreen(width, height, samples), true)
    }

    #: The drawable size in pixels.
    pub fn size(self) -> tuple[int, int] { return __prim__.render_target_size(self.handle) }

    #: Copy the last finished frame of an offscreen target into `into` (a `U32` GPU array of packed
    #: RGBA8), or a new one; reading the array waits for the copy.
    pub fn capture(self, into: array[any]? = null) -> array[any] {
        let (w, h) = self.size()
        let out: array[any] = into ?? array(U32, w * h, device: GPU)
        adopt("capture", __prim__.render_capture(self.handle, out._storage()), [out])
        return out
    }

    #: Release the target.
    pub fn free(self) -> void { __prim__.render_target_free(self.handle) }
}

#: What a pass sees: the target, scene and camera of the frame being drawn.
pub class Frame {
    pub let target: Target
    pub let scene: Scene
    pub let camera: Camera
    pub let view: list[float]

    #: A frame of `scene` seen by `camera` on `target`.
    pub fn init(self, target: Target, scene: Scene, camera: Camera) {
        self.target = target
        self.scene = scene
        self.camera = camera
        let (w, h) = target.size()
        self.view = camera.record(w, h)
    }

    #: Render the sun's cascaded shadow maps.
    pub fn shadow_pass(self) -> void {
        __prim__.render_pass_shadow(self.target.handle, self.scene.handle, self.view)
    }

    #: Render sky and scene into the multisampled HDR buffer and resolve it.
    pub fn main_pass(self) -> void {
        __prim__.render_pass_main(self.target.handle, self.scene.handle, self.view)
    }

    #: Tonemap the HDR buffer into the target, gamma-encoded.
    pub fn post_pass(self) -> void {
        __prim__.render_pass_post(self.target.handle, self.camera.exposure)
    }

    #: Blend `image` over the target with its top-left corner at `(x, y)`.
    pub fn overlay_pass(self, image: Image, x: int = 0, y: int = 0) -> void {
        __prim__.render_pass_overlay(
            self.target.handle,
            image.pixels(),
            image.width(),
            image.height(),
            x,
            y
        )
    }
}

#: A named step of a frame and the passes it must run after.
pub class Pass {
    pub let name: str
    pub let after: list[str]
    pub let run: fn(Frame) -> void

    #: A pass called `name` running `run` once every pass in `after` has run.
    pub fn init(self, name: str, run: fn(Frame) -> void, after: list[str] = []) {
        self.name = name
        self.run = run
        self.after = after
    }
}

#: Passes with dependencies, run in a dependency order inside one command buffer per frame.
#:
#: ```
#: let g = FrameGraph()
#: g.add("b", |f| f.main_pass(), after: ["a"])
#: g.add("a", |f| f.shadow_pass())
#: g.order()    # ["a", "b"]
#: ```
pub class FrameGraph {
    pub var passes: list[Pass]

    #: An empty graph.
    pub fn init(self) { self.passes = [] }

    #: The usual frame: shadow, then main, then tonemapping.
    pub static fn standard() -> FrameGraph {
        let g = FrameGraph()
        g.add("shadow", |f| f.shadow_pass())
        g.add("main", |f| f.main_pass(), after: ["shadow"])
        g.add("post", |f| f.post_pass(), after: ["main"])
        return g
    }

    #: Add or replace pass `name`.
    pub fn add(self, name: str, run: fn(Frame) -> void, after: list[str] = []) -> void {
        self.remove(name)
        self.passes.push(Pass(name, run, after))
    }

    #: Drop pass `name` if present.
    pub fn remove(self, name: str) -> void {
        self.passes = [p for p in self.passes if p.name != name]
    }

    #: The pass names in an order that respects every dependency (insertion order breaks ties).
    pub fn order(self) -> list[str] {
        var done: list[str] = []
        var left = [p for p in self.passes]
        while left.len() > 0 {
            var next: list[Pass] = []
            var moved = false
            for p in left {
                var ready = true
                for d in p.after {
                    if not done.contains(d) and self._has(d) { ready = false }
                }
                if ready {
                    done.push(p.name)
                    moved = true
                } else {
                    next.push(p)
                }
            }
            if not moved {
                throw ValueError(f"frame graph has a cycle through {[p.name for p in left]}")
            }
            left = next
        }
        return done
    }

    fn _has(self, name: str) -> bool {
        for p in self.passes {
            if p.name == name { return true }
        }
        return false
    }

    #: Run every pass on `frame` in dependency order.
    pub fn execute(self, frame: Frame) -> void {
        for name in self.order() {
            for p in self.passes {
                if p.name == name {
                    let run = p.run
                    run(frame)
                }
            }
        }
    }
}

#: Draws scenes into a `Target` through a `FrameGraph`, in one of the modes `BASIC`, `RASTER` (photoreal
#: hybrid raster with ray-traced AO, shadows and reflections) or `PATHTRACE` (progressive path tracing:
#: each `render` adds `settings.samples_per_frame` samples until the camera or scene changes).
#:
#: ```
#: let r = Renderer(Target.offscreen_target(1920, 1080), mode: PATHTRACE)
#: r.render_still(scene, camera, 256)
#: ```
pub class Renderer {
    pub let target: Target
    pub var graph: FrameGraph
    pub var gpu_ms: float
    pub var mode: int
    pub var settings: RenderSettings

    #: A renderer for `target` with the standard graph.
    pub fn init(self, target: Target, mode: int = BASIC, settings: RenderSettings? = null) {
        self.target = target
        self.graph = FrameGraph.standard()
        self.gpu_ms = 0.0
        self.mode = mode
        self.settings = settings ?? RenderSettings()
    }

    #: Restart accumulation (path tracing, or raster with `settings.accumulate`).
    pub fn reset(self) -> void { __prim__.render_target_reset(self.target.handle) }

    #: Frames or samples accumulated since the last reset.
    pub fn samples(self) -> int { return __prim__.render_target_samples(self.target.handle) }

    #: Render a converged still of `scene`: `samples` path-traced samples per pixel, or in `RASTER` mode
    #: that many jittered frames averaged (supersampled anti-aliasing, soft shadow and AO noise averaged).
    pub fn render_still(self, scene: Scene, camera: Camera, samples: int = 64) -> void {
        let keep = self.settings.accumulate
        self.settings.accumulate = true
        try {
            self.reset()
            let per = max(1, self.settings.samples_per_frame)
            let frames = if self.mode == PATHTRACE {
                max(1, (samples + per - 1) // per)
            } else {
                max(1, samples)
            }
            for i in 0..frames { self.render(scene, camera, wait: i == frames - 1 or i % 8 == 7) }
        } finally {
            self.settings.accumulate = keep
        }
    }

    #: Render the frame at time `t` with a shutter open for `shutter` seconds: `samples` sub-frames, each
    #: posed by `camera_at(time)` (which may also move nodes), averaged into true motion blur.
    pub fn render_motion(
        self,
        scene: Scene,
        camera_at: fn(float) -> Camera,
        t: float,
        shutter: float,
        samples: int = 8
    ) -> void {
        let keep = self.settings.accumulate
        self.settings.accumulate = true
        try {
            self.reset()
            let n = max(1, samples)
            for k in 0..n {
                let tk = t + shutter * (k + 0.5) / n
                self.render(scene, camera_at(tk), wait: k == n - 1)
            }
        } finally {
            self.settings.accumulate = keep
        }
    }

    #: Draw one frame of `scene` from `camera`; `wait` blocks until the GPU finishes it. Returns
    #: false when the window had no drawable (minimized).
    pub fn render(self, scene: Scene, camera: Camera, wait: bool = false) -> bool {
        __prim__.render_target_settings(self.target.handle, self.settings.record(self.mode))
        if not __prim__.render_frame_begin(self.target.handle) { return false }
        try {
            self.graph.execute(Frame(self.target, scene, camera))
        } finally {
            self.gpu_ms = __prim__.render_frame_end(self.target.handle, wait)
        }
        return true
    }
}

#: Render `frames` frames of `scene` offscreen into a video at `path`. `camera_at(t)` gives the camera
#: for time `t` in seconds (it may also move nodes of `scene`). With `motion_samples` above 1 each frame
#: averages that many sub-frames over `shutter` of the frame interval (true motion blur; spinning rotors).
#: Returns the frame count.
#:
#: ```
#: record_scene(scene, |t| orbit_around(t), "demo.mp4", frames: 120, width: 1280, height: 720)
#: ```
pub fn record_scene(
    scene: Scene,
    camera_at: fn(float) -> Camera,
    path: str,
    frames: int,
    width: int = 1280,
    height: int = 720,
    fps: float = 30.0,
    codec: str = "hevc",
    quality: float = 0.7,
    samples: int = 4,
    mode: int = BASIC,
    settings: RenderSettings? = null,
    motion_samples: int = 1,
    shutter: float = 0.5
) -> int {
    let target = Target.offscreen_target(width, height, samples)
    defer { target.free() }
    let renderer = Renderer(target, mode, settings)
    let video = VideoWriter(path, width, height, fps, codec, quality)
    try {
        for i in 0..frames {
            let t = i / fps
            if motion_samples > 1 or mode == PATHTRACE {
                renderer.render_motion(scene, camera_at, t, shutter / fps, max(1, motion_samples))
            } else {
                renderer.render(scene, camera_at(t))
            }
            video.write(target)
        }
    } finally {
        video.close()
    }
    return frames
}

#: A window with an orbit camera and an FPS readout, for looking at a scene.
#:
#: ```
#: let viewer = Viewer(1280, 720, "scene")
#: while viewer.frame(scene) {}
#: ```
pub class Viewer {
    pub let window: Window
    pub let renderer: Renderer
    pub let orbit: OrbitCamera
    pub var show_fps: bool
    var _label: Image
    var _last: int
    var _fps: float

    #: Open a `width` by `height` window titled `title`.
    pub fn init(self, width: int, height: int, title: str, target_fps: int = 120) {
        self.window = Window(width, height, title, target_fps)
        self.renderer = Renderer(Target.for_window(self.window))
        self.orbit = OrbitCamera()
        self.show_fps = true
        self._label = Image(220, 22, 0x00000000)
        self._last = precise.monotonic_ns()
        self._fps = 0.0
        self.renderer.graph.add("overlay", |f| self.draw_overlay(f), after: ["post"])
    }

    #: The overlay pass: the FPS and GPU-time readout in the top-left corner.
    pub fn draw_overlay(self, f: Frame) -> void {
        if not self.show_fps { return }
        let canvas = Canvas(self._label)
        canvas.clear(0x80000000)
        canvas.text(6, 4, f"{self._fps:.0f} fps  gpu {self.renderer.gpu_ms:.2f} ms", 0xFFFFFFFF, 2)
        f.overlay_pass(self._label, 8, 8)
    }

    #: Handle input, draw `scene`, present; false once the window is closed.
    pub fn frame(self, scene: Scene) -> bool {
        if not self.window.poll() { return false }
        for e in self.window.events() {
            match e {
                Event.MouseDown(b, x, y) => self.orbit.feed("down", float(x), float(y), b),
                Event.MouseUp(b, x, y) => self.orbit.feed("up", float(x), float(y), b),
                Event.MouseMove(x, y) => self.orbit.feed("move", float(x), float(y)),
                Event.Wheel(dx, dy) => self.orbit.feed("wheel", dx, dy),
                _ => { }
            }
        }
        let now = precise.monotonic_ns()
        let dt = (now - self._last) / 1e9
        self._last = now
        if dt > 0.0 {
            self._fps = if self._fps == 0.0 { 1.0 / dt } else { self._fps * 0.9 + 0.1 / dt }
        }
        self.renderer.render(scene, self.orbit.camera)
        self.window.present()
        return true
    }

    #: Record `seconds` of `scene` from the orbit camera to a video at `path`, offscreen at the window's
    #: pixel size (without the FPS overlay). `step(t)` runs before each frame to animate the scene.
    pub fn record(
        self,
        path: str,
        scene: Scene,
        seconds: float = 5.0,
        fps: float = 30.0,
        step: (fn(float) -> void)? = null,
        codec: str = "hevc",
        quality: float = 0.7
    ) -> int {
        let (w, h) = self.renderer.target.size()
        let camera_at = |t| self.record_camera(t, step)
        return record_scene(scene, camera_at, path, int(seconds * fps), w, h, fps, codec, quality)
    }

    #: The orbit camera after running `step(t)`, the camera function `record` hands to `record_scene`.
    pub fn record_camera(self, t: float, step: (fn(float) -> void)? = null) -> Camera {
        if step is not null {
            let run = step
            run(t)
        }
        return self.orbit.camera
    }

    #: Close the window.
    pub fn close(self) -> void {
        self.renderer.target.free()
        self.window.close()
    }
}
