#: Point displays: PointCloud2 (copied once into a GPU array and colored by a kernel, millions of points
#: per message), PointCloud and LaserScan, with RViz's color transformers and pixel point sizes.
from jairos.msg.sensor_msgs import LaserScan, PointCloud, PointCloud2, PointField
from std.gpu.launch import F32, GPU, I32, array
from std.linalg import vec4
from std.render import Material
import std.math
from jaiviz.context import Pickable
from jaiviz.display import Display, ERROR, OK, WARN, parse_color, unlit_color
from jaiviz.geom import PointSet, apply
from jaiviz.kernels import RAINBOW, RAINBOW_INVERTED, RAMP, color_points, color_points_rgb, display_lut

const _SAMPLE: int = 4096

#: The CPU twin of the rainbow kernel: RViz's rainbow color for `value` in 0..1.
pub fn rainbow(value: float) -> list[float] {
    let v = min(max(value, 0.0), 1.0)
    let h = v * 5.0 + 1.0
    let i = int(h)
    var f = h - i
    if i % 2 == 0 { f = 1.0 - f }
    let n = 1.0 - f
    if i <= 1 { return [n, 0.0, 1.0] }
    if i == 2 { return [0.0, n, 1.0] }
    if i == 3 { return [0.0, 1.0, n] }
    if i == 4 { return [n, 1.0, 0.0] }
    return [1.0, n, 0.0]
}

fn _cloud_defaults(topic: str) -> dict[str, any] {
    return {
        "topic": topic,
        "depth": 5,
        "reliability": "best_effort",
        "durability": "volatile",
        "point_size": 3.0,
        "color_transformer": "Intensity",
        "channel": "intensity",
        "use_rainbow": true,
        "invert_rainbow": false,
        "min_color": [0, 0, 0],
        "max_color": [255, 255, 255],
        "color": [255, 255, 255],
        "autocompute_intensity_bounds": true,
        "min_intensity": 0.0,
        "max_intensity": 4096.0,
        "axis": "Z",
        "autocompute_value_bounds": true,
        "min_value": -10.0,
        "max_value": 10.0,
        "alpha": 1.0,
    }
}

fn _style(d: Display, points: PointSet) -> void {
    let c = unlit_color(d.cprop("color"))
    points.set_style(d.fprop("point_size"), c)
}

#: RViz's PointCloud2: positions read in place from a GPU copy of the message bytes, colored by a
#: kernel from a field (Intensity), a coordinate (AxisColor), packed RGB (RGB8) or one color (FlatColor).
pub class PointCloud2Display extends Display {
    pub var points: PointSet?
    pub var count: int
    pub var bounds: list[float]
    var _latest: PointCloud2?
    var _words: list[array[any]]
    var _slot: int
    var _header: any

    #: A PointCloud2 display.
    pub fn init(self, name: str = "PointCloud2", props: dict[str, any] = {}) {
        self.points = null
        self.count = 0
        self.bounds = [0.0, 0.0]
        self._latest = null
        self._words = []
        self._slot = 0
        self._header = null
        super.init("PointCloud2", name, props)
    }

    #: PointCloud2 defaults.
    pub fn defaults(self) -> dict[str, any] { return _cloud_defaults("/points") }

    #: Create the point node.
    pub fn setup(self) -> void {
        let c = self.context()
        let p = PointSet(c.scene, Material([1.0, 1.0, 1.0, 1.0], unlit: true, point_size: 3.0), 4)
        self.points = p
        _style(self, p)
    }

    #: Subscribe.
    pub fn subscribe(self) -> void {
        self.sub(PointCloud2, str(self.props["topic"]), self.on_cloud)
    }

    #: Keep the newest cloud.
    pub fn on_cloud(self, msg: PointCloud2) -> void {
        self.received(msg.header)
        self._latest = msg
    }

    fn _field(self, msg: PointCloud2, name: str) -> PointField? {
        for f in msg.fields {
            if f.name == name { return f }
        }
        return null
    }

    #: Upload a new cloud if one arrived and place the points in the fixed frame.
    pub fn update(self) -> void {
        let p = self.points
        if p is null { return }
        let msg = self._latest
        if msg is not null {
            self._latest = null
            self._upload(p, msg)
        }
        if self.count > 0 {
            let m = self.frame_of(self._header)
            if m is not null {
                p.place(m)
                p.show(self.enabled)
            } else {
                p.show(false)
            }
        }
    }

    fn _upload(self, p: PointSet, msg: PointCloud2) -> void {
        let fx = self._field(msg, "x")
        let fy = self._field(msg, "y")
        let fz = self._field(msg, "z")
        if fx is null or fy is null or fz is null {
            self.set_status("Points", ERROR, "the cloud has no x, y and z fields")
            return
        }
        if fx.datatype != PointField.FLOAT32 or
            fy.datatype != PointField.FLOAT32 or
            fz.datatype != PointField.FLOAT32 {
            self.set_status("Points", ERROR, "x, y and z must be FLOAT32")
            return
        }
        if msg.point_step % 4 != 0 or
            fx.offset % 4 != 0 or
            fy.offset != fx.offset + 4 or
            fz.offset != fx.offset + 8 {
            self.set_status(
                "Points",
                ERROR,
                f"unsupported layout: point_step {msg.point_step}, x at {fx.offset}"
            )
            return
        }
        let n = msg.width * msg.height
        let stride = msg.point_step // 4
        if p.stride != stride { p.set_stride(stride) }
        let base = fx.offset // 4
        let shift = fx.offset
        let (pts, cols) = p.next_arrays(n + 1)
        let storage = pts._storage()
        let row = msg.width * msg.point_step
        if msg.row_step == row {
            __prim__.bytes_copy_into(msg.data, shift, storage, 0, n * msg.point_step - shift)
        } else {
            for r in 0..msg.height {
                __prim__.bytes_copy_into(
                    msg.data,
                    r * msg.row_step + shift,
                    storage,
                    r * row,
                    row - shift
                )
            }
        }
        self._header = msg.header
        self.count = n
        let colored = self._colorize(msg, pts, cols, n, stride, base)
        p.show_points(n, colored)
        self.set_status("Points", OK, f"{n} points")
    }

    fn _bounds(self, data: array[any], n: int, stride: int, offset: int) -> list[float] {
        let raw = data.raw()
        let step = max(n // _SAMPLE, 1)
        var lo = 1e30
        var hi = -1e30
        var i = 0
        while i < n {
            let v = raw[i * stride + offset]
            if v == v and v < 1e29 and v > -1e29 {
                lo = min(lo, v)
                hi = max(hi, v)
            }
            i += step
        }
        if lo > hi { return [0.0, 1.0] }
        return [lo, hi]
    }

    fn _colorize(
        self,
        msg: PointCloud2,
        pts: array[any],
        cols: array[any],
        n: int,
        stride: int,
        base: int
    ) -> bool {
        let mode = str(self.props["color_transformer"])
        if mode == "FlatColor" or n == 0 { return false }
        if mode == "RGB8" {
            let f = self._field(msg, "rgb") ?? self._field(msg, "rgba")
            if f is null {
                self.set_status("Color", ERROR, "no rgb field")
                return false
            }
            let words = self._word_view(msg, n)
            color_points_rgb(words, cols, n, stride, f.offset // 4)
            self.clear_status("Color")
            return true
        }
        var offset = 2
        var lo = 0.0
        var hi = 1.0
        if mode == "AxisColor" {
            let axis = str(self.props["axis"]).upper()
            offset = if axis == "X" { 0 } elif axis == "Y" { 1 } else { 2 }
            if self.props["autocompute_value_bounds"] {
                let b = self._bounds(pts, n, stride, offset)
                lo = b[0]
                hi = b[1]
            } else {
                lo = self.fprop("min_value")
                hi = self.fprop("max_value")
            }
        } else {
            let f = self._field(msg, str(self.props["channel"]))
            if f is null or f.datatype != PointField.FLOAT32 {
                self.set_status(
                    "Color",
                    WARN,
                    f"no FLOAT32 field '{self.props["channel"]}', drawing flat"
                )
                return false
            }
            offset = f.offset // 4 - base
            if offset < 0 {
                self.set_status("Color", WARN, "the color field comes before x, drawing flat")
                return false
            }
            if self.props["autocompute_intensity_bounds"] {
                let b = self._bounds(pts, n, stride, offset)
                lo = b[0]
                hi = b[1]
            } else {
                lo = self.fprop("min_intensity")
                hi = self.fprop("max_intensity")
            }
        }
        self.bounds = [lo, hi]
        let cm = if not self.props["use_rainbow"] {
            RAMP
        } elif self.props["invert_rainbow"] {
            RAINBOW_INVERTED
        } else {
            RAINBOW
        }
        let a = parse_color(self.props["min_color"])
        let b = parse_color(self.props["max_color"])
        color_points(
            pts,
            cols,
            n,
            stride,
            offset,
            lo,
            hi,
            cm,
            vec4(a[0], a[1], a[2], 1.0),
            vec4(b[0], b[1], b[2], 1.0)
        )
        self.clear_status("Color")
        return true
    }

    fn _word_view(self, msg: PointCloud2, n: int) -> array[any] {
        let words = msg.data.len() // 4
        if self._words.len() < 2 {
            self._words = [array(I32, 16, device: GPU), array(I32, 16, device: GPU)]
        }
        self._slot = 1 - self._slot
        if self._words[self._slot].len() < words {
            self._words[self._slot] = array(I32, words + 16, device: GPU)
        }
        let w = self._words[self._slot]
        __prim__.bytes_copy_into(msg.data, 0, w._storage(), 0, words * 4)
        return w
    }

    #: Apply style changes without dropping the cloud.
    pub fn reconfigure(self) -> void {
        let p = self.points
        if p is not null { _style(self, p) }
        super.reconfigure()
    }

    #: The cloud as one pickable object.
    pub fn pick_objects(self) -> list[Pickable] { return [] }

    #: Forget the cloud.
    pub fn reset(self) -> void {
        self.count = 0
        let p = self.points
        if p is not null { p.show_points(0, false) }
    }

    #: Show or hide.
    pub fn show(self, visible: bool) -> void {
        let p = self.points
        if p is not null { p.show(visible) }
    }

    #: Remove the node.
    pub fn free(self) -> void {
        let p = self.points
        if p is not null { p.free() }
        self.points = null
    }
}

fn _write_points(
    p: PointSet,
    xs: list[float],
    ys: list[float],
    zs: list[float],
    values: list[float]?,
    d: Display
) -> bool {
    let n = xs.len()
    let (pts, cols) = p.next_arrays(n + 1)
    let raw = pts._storage()
    for i in 0..n {
        raw[i * 4] = xs[i]
        raw[i * 4 + 1] = ys[i]
        raw[i * 4 + 2] = zs[i]
    }
    let vs = values
    let mode = str(d.props.get("color_transformer", "FlatColor"))
    if vs is null or mode == "FlatColor" or n == 0 {
        p.show_points(n, false)
        return false
    }
    var lo = 1e30
    var hi = -1e30
    if d.props.get("autocompute_intensity_bounds", true) {
        for v in vs {
            lo = min(lo, v)
            hi = max(hi, v)
        }
    } else {
        lo = d.fprop("min_intensity")
        hi = d.fprop("max_intensity")
    }
    let span = if hi > lo { hi - lo } else { 1.0 }
    let lut = display_lut().raw()
    let craw = cols._storage()
    let a = parse_color(d.props.get("min_color", [0, 0, 0]))
    let b = parse_color(d.props.get("max_color", [255, 255, 255]))
    let use_rainbow = d.props.get("use_rainbow", true)
    let invert = d.props.get("invert_rainbow", false)
    for i in 0..n {
        var t = (vs[i] - lo) / span
        if invert { t = 1.0 - t }
        let c = if use_rainbow {
            rainbow(t)
        } else {
            [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
        }
        craw[i * 4] = lut[int(min(max(c[0], 0.0), 1.0) * 255.0 + 0.5)]
        craw[i * 4 + 1] = lut[int(min(max(c[1], 0.0), 1.0) * 255.0 + 0.5)]
        craw[i * 4 + 2] = lut[int(min(max(c[2], 0.0), 1.0) * 255.0 + 0.5)]
        craw[i * 4 + 3] = 1.0
    }
    p.show_points(n, true)
    return true
}

#: RViz's LaserScan: ranges projected into points in the scan frame, colored by intensity.
pub class LaserScanDisplay extends Display {
    pub var points: PointSet?
    pub var count: int
    var _latest: LaserScan?
    var _header: any

    #: A LaserScan display.
    pub fn init(self, name: str = "LaserScan", props: dict[str, any] = {}) {
        self.points = null
        self.count = 0
        self._latest = null
        self._header = null
        super.init("LaserScan", name, props)
    }

    #: LaserScan defaults.
    pub fn defaults(self) -> dict[str, any] { return _cloud_defaults("/scan") }

    #: Create the point node.
    pub fn setup(self) -> void {
        let p = PointSet(
            self.context().scene,
            Material([1.0, 1.0, 1.0, 1.0], unlit: true, point_size: 3.0),
            4
        )
        self.points = p
        _style(self, p)
    }

    #: Subscribe.
    pub fn subscribe(self) -> void { self.sub(LaserScan, str(self.props["topic"]), self.on_scan) }

    #: Keep the newest scan.
    pub fn on_scan(self, msg: LaserScan) -> void {
        self.received(msg.header)
        self._latest = msg
    }

    #: Convert a new scan and place it.
    pub fn update(self) -> void {
        let p = self.points
        if p is null { return }
        let msg = self._latest
        if msg is not null {
            self._latest = null
            var xs: list[float] = []
            var ys: list[float] = []
            var zs: list[float] = []
            var vs: list[float] = []
            let has_i = msg.intensities.len() == msg.ranges.len()
            for (i, r) in msg.ranges.enumerate() {
                if not (r >= msg.range_min and r <= msg.range_max) { continue }
                let a = msg.angle_min + i * msg.angle_increment
                xs.push(r * math.cos(a))
                ys.push(r * math.sin(a))
                zs.push(0.0)
                vs.push(if has_i { msg.intensities[i] } else { r })
            }
            _write_points(p, xs, ys, zs, if has_i { vs } else { null }, self)
            self.count = xs.len()
            self._header = msg.header
            self.set_status("Points", OK, f"{xs.len()} points")
        }
        if self._header is not null {
            let m = self.frame_of(self._header)
            if m is not null {
                p.place(m)
                p.show(self.enabled and self.count > 0)
            } else {
                p.show(false)
            }
        }
    }

    #: Apply style changes.
    pub fn reconfigure(self) -> void {
        let p = self.points
        if p is not null { _style(self, p) }
        super.reconfigure()
    }

    #: Forget the scan.
    pub fn reset(self) -> void {
        self.count = 0
        self._header = null
        let p = self.points
        if p is not null { p.show_points(0, false) }
    }

    #: Show or hide.
    pub fn show(self, visible: bool) -> void {
        let p = self.points
        if p is not null { p.show(visible) }
    }

    #: Remove the node.
    pub fn free(self) -> void {
        let p = self.points
        if p is not null { p.free() }
        self.points = null
    }
}

#: RViz's PointCloud (the old `sensor_msgs/PointCloud`): points with an optional color channel.
pub class PointCloudDisplay extends Display {
    pub var points: PointSet?
    pub var count: int
    var _latest: PointCloud?
    var _header: any

    #: A PointCloud display.
    pub fn init(self, name: str = "PointCloud", props: dict[str, any] = {}) {
        self.points = null
        self.count = 0
        self._latest = null
        self._header = null
        super.init("PointCloud", name, props)
    }

    #: PointCloud defaults.
    pub fn defaults(self) -> dict[str, any] { return _cloud_defaults("/cloud") }

    #: Create the point node.
    pub fn setup(self) -> void {
        let p = PointSet(
            self.context().scene,
            Material([1.0, 1.0, 1.0, 1.0], unlit: true, point_size: 3.0),
            4
        )
        self.points = p
        _style(self, p)
    }

    #: Subscribe.
    pub fn subscribe(self) -> void { self.sub(PointCloud, str(self.props["topic"]), self.on_cloud) }

    #: Keep the newest cloud.
    pub fn on_cloud(self, msg: PointCloud) -> void {
        self.received(msg.header)
        self._latest = msg
    }

    #: Convert a new cloud and place it.
    pub fn update(self) -> void {
        let p = self.points
        if p is null { return }
        let msg = self._latest
        if msg is not null {
            self._latest = null
            var values: list[float]? = null
            for ch in msg.channels {
                if ch.name == str(self.props["channel"]) and ch.values.len() == msg.points.len() {
                    values = ch.values
                }
            }
            _write_points(
                p,
                [q.x for q in msg.points],
                [q.y for q in msg.points],
                [q.z for q in msg.points],
                values,
                self
            )
            self.count = msg.points.len()
            self._header = msg.header
            self.set_status("Points", OK, f"{self.count} points")
        }
        if self._header is not null {
            let m = self.frame_of(self._header)
            if m is not null {
                p.place(m)
                p.show(self.enabled and self.count > 0)
            } else {
                p.show(false)
            }
        }
    }

    #: Apply style changes.
    pub fn reconfigure(self) -> void {
        let p = self.points
        if p is not null { _style(self, p) }
        super.reconfigure()
    }

    #: Forget the cloud.
    pub fn reset(self) -> void {
        self.count = 0
        self._header = null
        let p = self.points
        if p is not null { p.show_points(0, false) }
    }

    #: Show or hide.
    pub fn show(self, visible: bool) -> void {
        let p = self.points
        if p is not null { p.show(visible) }
    }

    #: Remove the node.
    pub fn free(self) -> void {
        let p = self.points
        if p is not null { p.free() }
        self.points = null
    }
}
