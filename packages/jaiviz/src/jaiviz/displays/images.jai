#: Image-like displays: Map (an OccupancyGrid as a textured plane), Image (a 2D panel converted on the
#: GPU) and Camera (the 3D scene rendered from the camera's pose and blended over its image).
from jairos.msg.nav_msgs import OccupancyGrid
from jairos.msg.sensor_msgs import CameraInfo, Image as ImageMsg
from std.gpu.launch import F32, GPU, I32, U32, array
from std.linalg import quat, transform, vec3
from std.render import Camera, Frame, FrameGraph, Material, Mesh, MeshData, Node, Renderer, Target, Texture
from std.render import encode_rgba, quat_from_columns
import std.math
from jaiviz.context import Pickable
from jaiviz.display import Display, ERROR, OK, WARN, texture_bytes, texture_gain
from jaiviz.geom import msg_pose_matrix, mul, pose_matrix
from jaiviz.kernels import ENCODINGS, blend, convert_image
from jaiviz.overlay import blit_pixels

fn _quad(w: float, h: float) -> MeshData {
    let pos = [0.0, 0.0, 0.0, w, 0.0, 0.0, w, h, 0.0, 0.0, h, 0.0]
    let nrm = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0]
    let uv = [0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]
    return MeshData(pos, [0, 1, 2, 0, 2, 3], nrm, uv)
}

#: The sRGB `[r, g, b]` of an occupancy value in RViz's `scheme` ("map", "costmap" or "raw").
pub fn map_color(v: int, scheme: str) -> list[int] {
    if scheme == "raw" {
        let k = if v < 0 { 255 + v + 1 } else { v }
        return [k, k, k]
    }
    if v < 0 or v > 100 { return [112, 137, 134] }
    if scheme == "costmap" {
        if v == 0 { return [40, 40, 40] }
        if v == 100 { return [255, 0, 255] }
        if v == 99 { return [0, 255, 255] }
        let t = v / 98.0
        return [int(255.0 * t), 0, int(255.0 * (1.0 - t))]
    }
    let g = 255 - int(v * 255 / 100)
    let k = if v == 0 { 254 } else { g }
    return [k, k, k]
}

#: RViz's Map: a `nav_msgs/OccupancyGrid` drawn as a textured plane at its origin.
pub class MapDisplay extends Display {
    pub var width: int
    pub var height: int
    pub var resolution: float
    var _node: Node?
    var _latest: OccupancyGrid?
    var _header: any
    var _origin: list[float]

    #: A map display.
    pub fn init(self, name: str = "Map", props: dict[str, any] = {}) {
        self.width = 0
        self.height = 0
        self.resolution = 0.0
        self._node = null
        self._latest = null
        self._header = null
        self._origin = []
        super.init("Map", name, props)
    }

    #: Map defaults: a latched topic.
    pub fn defaults(self) -> dict[str, any] {
        return {
            "topic": "/map",
            "depth": 1,
            "reliability": "reliable",
            "durability": "transient_local",
            "color_scheme": "map",
            "alpha": 0.7,
        }
    }

    #: Subscribe.
    pub fn subscribe(self) -> void {
        self.sub(OccupancyGrid, str(self.props["topic"]), self.on_map)
    }

    #: Keep the newest map.
    pub fn on_map(self, msg: OccupancyGrid) -> void {
        self.received(msg.header)
        self._latest = msg
    }

    fn _build(self, msg: OccupancyGrid) -> void {
        let w = msg.info.width
        let h = msg.info.height
        if w <= 0 or h <= 0 or msg.data.len() != w * h {
            self.set_status("Map", ERROR, f"bad map: {w}x{h} with {msg.data.len()} cells")
            return
        }
        let scheme = str(self.props["color_scheme"])
        let lut = texture_bytes()
        let alpha = min(max(self.fprop("alpha"), 0.0), 1.0)
        var table: list[int] = []
        for v in -1..101 {
            let raw = map_color(v, scheme)
            let c = [
                int(raw[0] * alpha + 48.0 * (1.0 - alpha)),
                int(raw[1] * alpha + 48.0 * (1.0 - alpha)),
                int(raw[2] * alpha + 48.0 * (1.0 - alpha)),
            ]
            table.push(0xFF000000 | lut[c[2]] << 16 | lut[c[1]] << 8 | lut[c[0]])
        }
        let unknown = table[0]
        let pixels = array(U32, w * h, device: GPU)
        let raw = pixels.raw()
        let data = msg.data
        for r in 0..h {
            let src = r * w
            let dst = (h - 1 - r) * w
            for c in 0..w {
                let v = data[src + c]
                raw[dst + c] = if v >= -1 and v <= 100 { table[v + 1] } else { unknown }
            }
        }
        let tex = Texture(encode_rgba(pixels, w, h))
        self._drop_node()
        let res = msg.info.resolution
        let gain = texture_gain()
        let node = self.context().scene.add(
            Mesh(_quad(w * res, h * res)),
            Material(
                [gain, gain, gain, 1.0],
                texture: tex,
                unlit: true,
                cast_shadows: false
            )
        )
        self._node = node
        self.width = w
        self.height = h
        self.resolution = res
        self._origin = msg_pose_matrix(msg.info.origin)
        self._header = msg.header
        self.set_status("Map", OK, f"{w} x {h} at {res:.3f} m")
    }

    fn _drop_node(self) -> void {
        let n = self._node
        if n is not null { n.remove() }
        self._node = null
    }

    #: Build a new map's texture and place it.
    pub fn update(self) -> void {
        let msg = self._latest
        if msg is not null {
            self._latest = null
            self._build(msg)
        }
        let n = self._node
        if n is null or self._header is null { return }
        let f = self.frame_of(self._header)
        if f is null {
            n.set_visible(false)
            return
        }
        let m = mul(f, mul(self._origin, pose_matrix(0.0, 0.0, -0.005, 0.0, 0.0, 0.0, 1.0)))
        n.set_matrix(m)
        n.set_visible(self.enabled)
    }

    #: Rebuild with the new scheme on the next map.
    pub fn reconfigure(self) -> void { super.reconfigure() }

    #: Forget the map.
    pub fn reset(self) -> void {
        self._drop_node()
        self._header = null
    }

    #: Show or hide.
    pub fn show(self, visible: bool) -> void {
        let n = self._node
        if n is not null { n.set_visible(visible) }
    }

    #: Remove the plane.
    pub fn free(self) -> void { self._drop_node() }
}

#: A sensor image converted on the GPU into a panel of 0xAARRGGBB pixels.
pub class ImagePanel {
    pub var width: int
    pub var height: int
    pub var out: array[any]?
    var _words: array[any]
    var _floats: array[any]

    #: An empty panel.
    pub fn init(self) {
        self.width = 0
        self.height = 0
        self.out = null
        self._words = array(I32, 16, device: GPU)
        self._floats = array(F32, 16, device: GPU)
    }

    #: Convert `msg` to fit in `max_w` by `max_h`, mapping float depths in `[lo, hi]` to gray. Returns an
    #: error text or "".
    pub fn load(self, msg: ImageMsg, max_w: int, max_h: int, lo: float, hi: float) -> str {
        let enc = ENCODINGS.get(msg.encoding)
        if enc is null { return f"unsupported encoding {msg.encoding}" }
        if msg.width <= 0 or msg.height <= 0 or msg.data.len() < msg.step * msg.height {
            return f"bad image: {msg.width}x{msg.height} step {msg.step} with {msg.data.len()} bytes"
        }
        let scale = min(min(max_w / msg.width, max_h / msg.height), 1.0)
        let ow = max(int(msg.width * scale), 1)
        let oh = max(int(msg.height * scale), 1)
        let words = (msg.data.len() + 3) // 4
        if self._words.len() < words { self._words = array(I32, words, device: GPU) }
        let storage = self._words._storage()
        __prim__.bytes_copy_into(msg.data, 0, storage, 0, msg.data.len())
        if enc == 6 {
            if self._floats.len() < words { self._floats = array(F32, words, device: GPU) }
            __prim__.bytes_copy_into(msg.data, 0, self._floats._storage(), 0, words * 4)
        }
        var out = self.out
        if out is null or self.width != ow or self.height != oh {
            out = array(I32, ow * oh, device: GPU)
            self.out = out
        }
        let o = out ?? (throw RuntimeError("no output"))
        convert_image(
            self._words,
            self._floats,
            o,
            msg.width,
            msg.height,
            msg.step,
            ow,
            oh,
            enc,
            lo,
            hi
        )
        self.width = ow
        self.height = oh
        return ""
    }
}

#: RViz's Image: the newest image in a panel at the bottom right of the view.
pub class ImageDisplay extends Display {
    pub let panel: ImagePanel
    var _latest: ImageMsg?

    #: An image display.
    pub fn init(self, name: str = "Image", props: dict[str, any] = {}) {
        self.panel = ImagePanel()
        self._latest = null
        super.init("Image", name, props)
    }

    #: Image defaults.
    pub fn defaults(self) -> dict[str, any] {
        return {
            "topic": "/image",
            "depth": 1,
            "reliability": "best_effort",
            "durability": "volatile",
            "max_width": 320,
            "max_height": 240,
            "min_value": 0.0,
            "max_value": 5.0,
        }
    }

    #: Subscribe.
    pub fn subscribe(self) -> void { self.sub(ImageMsg, str(self.props["topic"]), self.on_image) }

    #: Keep the newest image.
    pub fn on_image(self, msg: ImageMsg) -> void {
        self.received(msg.header)
        self._latest = msg
    }

    #: Convert a new image.
    pub fn update(self) -> void {
        let msg = self._latest
        if msg is null { return }
        self._latest = null
        let err = self.panel.load(
            msg,
            int(self.props["max_width"]),
            int(self.props["max_height"]),
            self.fprop("min_value"),
            self.fprop("max_value")
        )
        if err.len() > 0 {
            self.set_status("Image", ERROR, err)
        } else {
            self.set_status("Image", OK, f"{msg.width} x {msg.height} {msg.encoding}")
        }
    }

    #: Draw the panel.
    pub fn draw_2d(self, f: Frame, width: int, height: int) -> void {
        let out = self.panel.out
        if out is null { return }
        let at = self.context().take_panel(self.panel.width, self.panel.height)
        blit_pixels(f, out.raw(), self.panel.width, self.panel.height, at[0], at[1])
    }

    #: Forget the image.
    pub fn reset(self) -> void { self.panel.out = null }
}

fn _sibling(topic: str, name: str) -> str {
    let k = topic.rfind("/")
    if k < 0 { return name }
    return topic.slice(0, k + 1) + name
}

#: RViz's Camera: the scene rendered from the camera's optical frame with its field of view, blended
#: over the camera image in a panel.
pub class CameraDisplay extends Display {
    pub let panel: ImagePanel
    pub var info: CameraInfo?
    var _latest: ImageMsg?
    var _target: Target?
    var _renderer: Renderer?
    var _blend: array[any]?
    var _shot: array[any]?
    var _header: any

    #: A camera display.
    pub fn init(self, name: str = "Camera", props: dict[str, any] = {}) {
        self.panel = ImagePanel()
        self.info = null
        self._latest = null
        self._target = null
        self._renderer = null
        self._blend = null
        self._shot = null
        self._header = null
        super.init("Camera", name, props)
    }

    #: Camera defaults; the camera info topic defaults to the image topic's sibling `camera_info`.
    pub fn defaults(self) -> dict[str, any] {
        return {
            "topic": "/camera/image_raw",
            "camera_info_topic": "",
            "depth": 1,
            "reliability": "best_effort",
            "durability": "volatile",
            "max_width": 480,
            "max_height": 360,
            "overlay_alpha": 0.5,
            "near_clip": 0.25,
        }
    }

    #: Subscribe to the image and its camera info.
    pub fn subscribe(self) -> void {
        let topic = str(self.props["topic"])
        let info_topic = str(self.props["camera_info_topic"])
        self.sub(ImageMsg, topic, self.on_image)
        self.sub(CameraInfo, if info_topic.len() > 0 {
            info_topic
        } else {
            _sibling(topic, "camera_info")
        }, self.on_info)
    }

    #: Keep the newest image.
    pub fn on_image(self, msg: ImageMsg) -> void {
        self.received(msg.header)
        self._latest = msg
    }

    #: Keep the camera info.
    pub fn on_info(self, msg: CameraInfo) -> void { self.info = msg }

    fn _camera(self, info: CameraInfo, f: list[float]) -> Camera {
        let body = mul(
            f,
            [
                0.0,
                -1.0,
                0.0,
                0.0,
                0.0,
                0.0,
                -1.0,
                0.0,
                1.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                1.0,
            ]
        )
        let c0 = vec3(body[0], body[4], body[8])
        let c1 = vec3(body[1], body[5], body[9])
        let c2 = vec3(body[2], body[6], body[10])
        let q = quat_from_columns(c0, c1, c2)
        let fy = if info.k.len() >= 5 and info.k[4] > 0.0 { info.k[4] } else { info.height }
        let fov = 2.0 * math.atan2(info.height / 2.0, fy)
        return Camera(
            transform(q, vec3(body[3], body[7], body[11])),
            fov_y: fov,
            near: self.fprop("near_clip"),
            far: 500.0
        )
    }

    #: Render the scene from the camera and blend it over the newest image.
    pub fn update(self) -> void {
        let msg = self._latest
        if msg is not null {
            self._latest = null
            let err = self.panel.load(
                msg,
                int(self.props["max_width"]),
                int(self.props["max_height"]),
                0.0,
                5.0
            )
            if err.len() > 0 {
                self.set_status("Image", ERROR, err)
                return
            }
            self._header = msg.header
            self.set_status("Image", OK, f"{msg.width} x {msg.height} {msg.encoding}")
        }
        let info = self.info
        if info is null {
            self.set_status("Camera Info", WARN, "no CameraInfo received")
            return
        }
        self.clear_status("Camera Info")
        let img = self.panel.out
        if img is null or self._header is null { return }
        let f = self.frame_of(self._header)
        if f is null { return }
        let w = self.panel.width
        let h = self.panel.height
        var t = self._target
        if t is null or t.size() != (w, h) {
            if t is not null { t.free() }
            let fresh = Target.offscreen_target(w, h)
            let r = Renderer(fresh)
            let g = FrameGraph()
            g.add("main", |fr| fr.main_pass())
            g.add("post", |fr| fr.post_pass(), after: ["main"])
            r.graph = g
            self._target = fresh
            self._renderer = r
            self._blend = array(I32, w * h, device: GPU)
            self._shot = array(U32, w * h, device: GPU)
            t = fresh
        }
        let r = self._renderer ?? (throw RuntimeError("no renderer"))
        let target = t ?? (throw RuntimeError("no target"))
        let c = self.context()
        r.render(c.scene, self._camera(info, f), wait: true)
        let shot = target.capture(self._shot)
        let out = self._blend ?? (throw RuntimeError("no blend buffer"))
        blend(shot, img, out, w * h, self.fprop("overlay_alpha"), 48)
    }

    #: Draw the blended panel.
    pub fn draw_2d(self, f: Frame, width: int, height: int) -> void {
        let out = self._blend
        if out is null or self.info is null { return }
        let at = self.context().take_panel(self.panel.width, self.panel.height)
        blit_pixels(f, out.raw(), self.panel.width, self.panel.height, at[0], at[1])
    }

    #: Forget the image.
    pub fn reset(self) -> void {
        self.panel.out = null
        self._header = null
    }

    #: Release the camera's render target.
    pub fn free(self) -> void {
        let t = self._target
        if t is not null { t.free() }
        self._target = null
    }
}
