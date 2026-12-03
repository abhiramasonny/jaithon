#: The jaiviz application core: the ROS node and executor, the scene, displays, view, tools and panels,
#: drawn into any `std.render` Target. The window loop and headless recording are thin shells over `frame`.
from jairos import Context, Node, SingleThreadedExecutor
from std.gpu.launch import array
from std.gui import Event, Window
from std.gui.input import Key
from std.linalg import vec3
from std.render import Camera, Frame, FrameGraph, PointLight, Renderer, Scene, Target, VideoWriter
from std.render import contact_sheet, encode_rgba, save_png
import std.math
import std.time.precise as precise
from jaiviz.config import VizConfig, load_config, save_config
from jaiviz.context import Pickable, VizContext
from jaiviz.display import Display, unlit_color
from jaiviz.overlay import TextCache, blit
from jaiviz.panels import Panels
from jaiviz.registry import make_display
from jaiviz.tools import ToolManager
from jaiviz.views import ViewController

#: Per-frame timings in milliseconds.
pub class FrameStats {
    pub var update_ms: float
    pub var render_ms: float
    pub var gpu_ms: float
    pub var frame_ms: float

    #: Zeroed timings.
    pub fn init(self) {
        self.update_ms = 0.0
        self.render_ms = 0.0
        self.gpu_ms = 0.0
        self.frame_ms = 0.0
    }
}

#: jaiviz: displays drawn in a fixed frame, an RViz-style view, tools and panels.
#:
#: ```
#: let app = VizApp(1280, 720, fixed_frame: "map")
#: app.add_display("Grid")
#: app.add_display("TF")
#: app.frame([])
#: app.save_png("view.png")
#: ```
pub class VizApp {
    pub let node: Node
    pub let executor: SingleThreadedExecutor
    pub let scene: Scene
    pub let ctx: VizContext
    pub let view: ViewController
    pub let tools: ToolManager
    pub let panels: Panels
    pub var displays: list[Display]
    pub var target: Target
    pub var renderer: Renderer
    pub var width: int
    pub var height: int
    pub var background: list[int]
    pub var show_panels: bool
    pub var selection: Pickable?
    pub var stats: FrameStats
    pub var wall_start_ns: int
    pub var ros_start_ns: int
    pub var frames: int
    pub var mouse: list[int]
    pub var shift: bool
    var _text: TextCache
    var _light: int
    var _last_frame_ns: int
    var _fps: float

    #: A `width` by `height` view on `target` (an offscreen one by default) for a new node named
    #: `node_name` in `context`, or for `node` when given.
    pub fn init(
        self,
        width: int = 1280,
        height: int = 720,
        fixed_frame: str = "map",
        target: Target? = null,
        node: Node? = null,
        context: Context? = null,
        node_name: str = "jaiviz"
    ) {
        self.width = width
        self.height = height
        self.node = node ?? Node(node_name, context: context, start_parameter_event_publisher: false)
        self.executor = if context is not null {
            SingleThreadedExecutor(context)
        } else {
            SingleThreadedExecutor()
        }
        self.executor.add_node(self.node)
        self.scene = Scene()
        self.ctx = VizContext(self.node, self.scene, fixed_frame)
        self.view = ViewController()
        self.tools = ToolManager(self.node)
        self.panels = Panels()
        self.displays = []
        self.target = target ?? Target.offscreen_target(width, height)
        self.renderer = Renderer(self.target)
        self.background = [48, 48, 48]
        self.show_panels = true
        self.selection = null
        self.stats = FrameStats()
        self.wall_start_ns = precise.monotonic_ns()
        self.ros_start_ns = self.ctx.now_ns
        self.frames = 0
        self.mouse = [0, 0]
        self.shift = false
        self._text = TextCache()
        self._last_frame_ns = 0
        self._fps = 0.0
        self._light = self.scene.add_light(PointLight(vec3(0.0, 0.0, 10.0), intensity: 100.0))
        self.set_background(self.background)
        let g = FrameGraph()
        g.add("main", |f| f.main_pass())
        g.add("post", |f| f.post_pass(), after: ["main"])
        g.add("overlay", |f| self.draw_overlay(f), after: ["post"])
        self.renderer.graph = g
    }

    #: Set the background color from sRGB bytes; the sky becomes that flat color.
    pub fn set_background(self, rgb: list[int]) -> void {
        self.background = rgb
        let u = unlit_color([rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0, 1.0])
        let c = [u[0], u[1], u[2]]
        let sky = self.scene.sky
        sky.zenith = c
        sky.horizon = c
        sky.ground = c
        sky.ambient = 9.0
        sky.sun_direction = vec3(-0.3, -0.2, -0.93)
        sky.sun_intensity = 1.2
        sky.cascades = 0
        self.scene.update_sky()
    }

    #: The fixed frame.
    pub fn fixed_frame(self) -> str { return self.ctx.fixed_frame }

    #: Change the fixed frame.
    pub fn set_fixed_frame(self, frame: str) -> void { self.ctx.fixed_frame = frame }

    #: Add a display of `kind` ("Grid", "TF", "Marker", "PointCloud2", ...) named `name` (default: the
    #: kind) with `props`; returns it.
    pub fn add_display(
        self,
        kind: str,
        name: str = "",
        props: dict[str, any] = {},
        enabled: bool = true
    ) -> Display {
        var base = if name.len() > 0 { name } else { kind }
        var unique = base
        var k = 1
        while self.display(unique) is not null {
            k += 1
            unique = f"{base} {k}"
        }
        let d = make_display(kind, unique, props)
        d.enabled = enabled
        d.attach(self.ctx)
        self.displays.push(d)
        return d
    }

    #: Replace the displays, fixed frame, background, view and tool topics with `cfg`'s.
    pub fn apply_config(self, cfg: VizConfig) -> void {
        for d in self.displays { d.detach() }
        self.displays = []
        self.set_fixed_frame(cfg.fixed_frame)
        self.set_background(cfg.background)
        let v = cfg.view
        self.view.kind = str(v.get("kind", "Orbit"))
        if v.has("distance") { self.view.distance = float(v["distance"]) }
        if v.has("yaw") { self.view.yaw = float(v["yaw"]) }
        if v.has("pitch") { self.view.pitch = float(v["pitch"]) }
        if v.has("scale") { self.view.scale = float(v["scale"]) }
        if v.has("angle") { self.view.angle = float(v["angle"]) }
        if v.has("focal") { self.view.focal = [float(x) for x in v["focal"]] }
        for (name, topic) in cfg.tools.items() {
            if self.tools.topic_of(name) != topic { self.tools.set_topic(name, topic) }
        }
        for d in cfg.displays {
            var props: dict[str, any] = {}
            let given = d.get("props")
            if given is not null {
                for (k, x) in given.items() { props[k] = x }
            }
            for (k, x) in d.items() {
                if k != "kind" and k != "name" and k != "enabled" and k != "props" { props[k] = x }
            }
            self.add_display(
                str(d["kind"]),
                str(d.get("name", "")),
                props,
                bool(d.get("enabled", true))
            )
        }
    }

    #: The current state as a config.
    pub fn to_config(self) -> VizConfig {
        let cfg = VizConfig()
        cfg.fixed_frame = self.ctx.fixed_frame
        cfg.background = self.background
        cfg.view = {
            "kind": self.view.kind,
            "distance": self.view.distance,
            "yaw": self.view.yaw,
            "pitch": self.view.pitch,
            "scale": self.view.scale,
            "angle": self.view.angle,
            "focal": self.view.focal,
        }
        for name in ["2D Pose Estimate", "2D Goal Pose", "Publish Point"] {
            cfg.tools[name] = self.tools.topic_of(name)
        }
        for d in self.displays {
            cfg.displays.push(
                {"kind": d.kind, "name": d.name, "enabled": d.enabled, "props": d.props}
            )
        }
        return cfg
    }

    #: Load a `.jaiviz.yaml` or `.rviz` file; returns the RViz displays that were skipped.
    pub fn load(self, path: str) -> list[str] {
        let cfg = load_config(path)
        self.apply_config(cfg)
        return cfg.skipped
    }

    #: Save the current state as `.jaiviz.yaml`.
    pub fn save(self, path: str) -> void { save_config(self.to_config(), path) }

    #: The display named `name`, or null.
    pub fn display(self, name: str) -> Display? {
        for d in self.displays {
            if d.name == name { return d }
        }
        return null
    }

    #: Remove the display named `name`.
    pub fn remove_display(self, name: str) -> void {
        let d = self.display(name)
        if d is null { return }
        d.detach()
        self.displays = [x for x in self.displays if x.name != name]
    }

    #: Process every ROS callback that is ready, without blocking, for at most 10 ms.
    pub fn spin(self) -> void { self.executor.spin_all(0.01) }

    #: Update every enabled display for this frame.
    pub fn update(self) -> void {
        self.ctx.begin_frame()
        for d in self.displays {
            if d.enabled { d.update() }
        }
        self.tools.update(self)
    }

    #: The camera the view draws from.
    pub fn camera(self) -> Camera { return self.view.camera() }

    #: The pixel `[u, v]` a fixed-frame point lands on, or null.
    pub fn project(self, x: float, y: float, z: float) -> list[float]? {
        return self.view.project(x, y, z, self.width, self.height)
    }

    #: Handle window events: panels first, then the active tool, then the view.
    pub fn handle(self, events: list[Event]) -> void {
        for e in events {
            match e {
                Event.MouseDown(b, x, y) => self.mouse_event("down", x, y, b),
                Event.MouseUp(b, x, y) => self.mouse_event("up", x, y, b),
                Event.MouseMove(x, y) => self.mouse_event("move", x, y, -1),
                Event.Wheel(dx, dy) => self.wheel(dy),
                Event.KeyDown(code, repeat) => self.key(code, true),
                Event.KeyUp(code) => self.key(code, false),
                Event.Text(text) => self.panels.text(self, text),
                _ => { }
            }
        }
    }

    #: A key going down or up: shift state, panel editing and tool shortcuts.
    pub fn key(self, code: int, down: bool) -> void {
        let k = Key.from_code(code)
        if k == Key.LeftShift or k == Key.RightShift {
            self.shift = down
            return
        }
        if not down { return }
        if self.panels.key(self, k) { return }
        if k is not null { self.tools.shortcut(self, k) }
    }

    #: A mouse event at `(x, y)`: "down", "up" or "move" with `button` (0 left, 1 right, 2 middle).
    pub fn mouse_event(self, kind: str, x: int, y: int, button: int) -> void {
        self.mouse = [x, y]
        if self.show_panels and self.panels.mouse(self, kind, x, y, button) { return }
        if self.tools.mouse(self, kind, x, y, button) { return }
        self.view.feed(kind, float(x), float(y), max(button, 0), self.shift, self.height)
    }

    #: Scroll the wheel by `dy` lines.
    pub fn wheel(self, dy: float) -> void {
        if self.show_panels and self.panels.wheel(self, dy) { return }
        self.view.feed("wheel", 0.0, dy)
    }

    #: The pickable object under pixel `(u, v)` (the smallest one when several overlap, then the nearest),
    #: with the hit point, or null; `controls_only` keeps interactive marker controls only.
    pub fn pick(
        self,
        u: float,
        v: float,
        controls_only: bool = false
    ) -> tuple[Pickable, list[float]]? {
        let (o, d) = self.view.ray(u, v, self.width, self.height)
        var best: Pickable? = null
        var best_t = 1e30
        var best_r = 1e30
        var candidates = [p for p in self.ctx.pickables]
        for disp in self.displays {
            if disp.enabled { candidates.extend(disp.pick_objects()) }
        }
        for p in candidates {
            if controls_only and p.handle is null { continue }
            let cx = p.center[0] - o[0]
            let cy = p.center[1] - o[1]
            let cz = p.center[2] - o[2]
            let t = cx * d[0] + cy * d[1] + cz * d[2]
            if t <= 0.0 { continue }
            let ex = cx - d[0] * t
            let ey = cy - d[1] * t
            let ez = cz - d[2] * t
            let miss = ex * ex + ey * ey + ez * ez
            let r2 = p.radius * p.radius
            if miss > r2 { continue }
            let hit_t = t - math.sqrt(r2 - miss)
            if p.radius < best_r * 0.999 or p.radius <= best_r * 1.001 and hit_t < best_t {
                best_t = hit_t
                best_r = p.radius
                best = p
            }
        }
        let hit = best
        if hit is null { return null }
        return (hit, [o[0] + d[0] * best_t, o[1] + d[1] * best_t, o[2] + d[2] * best_t])
    }

    fn _place_light(self) -> void {
        let eye = self.view.eye()
        let dist = self.view.distance
        let reach = if self.view.ortho() { self.view.scale } else { dist }
        self.scene.set_light(
            self._light,
            PointLight(vec3(eye[0], eye[1], eye[2] + reach * 0.3), intensity: 2.5 * reach * reach)
        )
    }

    #: Draw labels, tool previews and panels over the tonemapped image (the overlay pass).
    pub fn draw_overlay(self, f: Frame) -> void {
        for l in self.ctx.labels {
            let p = self.project(l.x, l.y, l.z)
            if p is null { continue }
            var size = l.size
            if l.meters > 0.0 {
                let eye = self.view.eye()
                let dist = max(
                    ((l.x - eye[0]) ** 2 + (l.y - eye[1]) ** 2 + (l.z - eye[2]) ** 2) **
                        0.5,
                    0.01
                )
                let span = if self.view.ortho() {
                    self.view.scale
                } else {
                    2.0 * dist * math.tan(self.view.fov_y / 2.0)
                }
                size = min(max(int(l.meters * self.height / span / 7.0 + 0.5), 1), 8)
            } elif self.height >= 900 {
                size = l.size * 2
            }
            let img = self._text.get(l.text, l.color, size)
            let x = int(p[0]) - img.width() // 2
            let y = int(p[1]) - img.height() - 4
            if x < -img.width() or y < -img.height() or x > self.width or y > self.height {
                continue
            }
            blit(f, img, x, y)
        }
        self.ctx.width = self.width
        self.ctx.height = self.height
        self.ctx.panel_bottom = self.height - (if self.show_panels { 28 } else { 0 })
        for d in self.displays {
            if d.enabled { d.draw_2d(f, self.width, self.height) }
        }
        if self.show_panels { self.panels.draw(self, f) }
    }

    #: Render the current state; `wait` blocks until the GPU is done.
    pub fn render(self, wait: bool = false) -> void {
        self._place_light()
        let t0 = precise.monotonic_ns()
        self.renderer.render(self.scene, self.camera(), wait)
        self.stats.render_ms = (precise.monotonic_ns() - t0) / 1e6
        self.stats.gpu_ms = self.renderer.gpu_ms
    }

    #: One frame: handle `events`, spin ROS, update displays and render.
    pub fn frame(self, events: list[Event] = [], wait: bool = false) -> void {
        let t0 = precise.monotonic_ns()
        self.handle(events)
        self.spin()
        self.update()
        self.stats.update_ms = (precise.monotonic_ns() - t0) / 1e6
        self.render(wait)
        let now = precise.monotonic_ns()
        self.stats.frame_ms = (now - t0) / 1e6
        if self._last_frame_ns > 0 {
            let dt = (now - self._last_frame_ns) / 1e9
            if dt > 0.0 {
                self._fps = if self._fps == 0.0 { 1.0 / dt } else { self._fps * 0.9 + 0.1 / dt }
            }
        }
        self._last_frame_ns = now
        self.frames += 1
    }

    #: The monotonic wall clock in nanoseconds.
    pub fn wall_now_ns(self) -> int { return precise.monotonic_ns() }

    #: RViz's Reset: clear the tf buffer and every display's data, restart the elapsed clocks.
    pub fn reset(self) -> void {
        self.ctx.tf.clear()
        for d in self.displays { d.reset() }
        self.wall_start_ns = precise.monotonic_ns()
        self.ros_start_ns = self.ctx.now_ns
    }

    #: The frame rate, smoothed.
    pub fn fps(self) -> float { return self._fps }

    #: The last frame as packed RGBA8 (`U32` per pixel, red in the low byte).
    pub fn capture(self) -> array[any] { return self.target.capture() }

    #: Save the last frame as a PNG.
    pub fn save_png(self, path: str) -> void {
        save_png(path, encode_rgba(self.capture(), self.width, self.height))
    }

    #: Run headless for `seconds` at `fps`: before each frame `step(t)` runs (to publish data or
    #: advance a manual clock); frames go to the video at `video` and the last one to `png` when given.
    #: Returns the frame count.
    pub fn record(
        self,
        seconds: float,
        fps: float = 30.0,
        video: str = "",
        png: str = "",
        step: (fn(float) -> void)? = null,
        sheet: str = ""
    ) -> int {
        let n = max(int(seconds * fps + 0.5), 1)
        var writer: VideoWriter? = null
        if video.len() > 0 {
            writer = VideoWriter(video, self.width, self.height, fps, "h264", 0.8)
        }
        try {
            for i in 0..n {
                if step is not null {
                    let s = step
                    s(i / fps)
                }
                self.frame([], wait: false)
                let w = writer
                if w is not null { w.write(self.target) }
            }
        } finally {
            let w = writer
            if w is not null { w.close() }
        }
        if png.len() > 0 { self.save_png(png) }
        if sheet.len() > 0 and video.len() > 0 { contact_sheet(video, sheet, 12, 4, 480) }
        return n
    }

    #: Open a window and run until it is closed.
    pub fn run_window(self, title: str = "jaiviz") -> void {
        let window = Window(self.width, self.height, title, 0)
        self.target = Target.for_window(window)
        self.renderer.target.free()
        let graph = self.renderer.graph
        self.renderer = Renderer(self.target)
        self.renderer.graph = graph
        while window.poll() {
            self.frame(window.events())
            window.present()
        }
        window.close()
    }

    #: Unsubscribe every display and release the scene.
    pub fn close(self) -> void {
        for d in self.displays { d.detach() }
        self.displays = []
        self.renderer.target.free()
        self.scene.free()
    }
}
