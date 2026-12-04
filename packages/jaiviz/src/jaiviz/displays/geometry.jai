#: Displays of geometry messages, each turned into shapes in the fixed frame when it arrives: Odometry,
#: Path, Pose, PoseArray, PoseWithCovariance, PointStamped, Polygon, WrenchStamped, Range, GridCells,
#: and the scalar sensors (Illuminance, Temperature, RelativeHumidity, FluidPressure).
from jairos.msg.geometry_msgs import PointStamped, PolygonStamped, PoseArray, PoseStamped
from jairos.msg.geometry_msgs import PoseWithCovarianceStamped, WrenchStamped
from jairos.msg.nav_msgs import GridCells, Odometry, Path
from jairos.msg.sensor_msgs import FluidPressure, Illuminance, Range, RelativeHumidity, Temperature
import std.math
from jaiviz.context import Label, Pickable
from jaiviz.display import Display, ERROR, OK, WARN, parse_color
from jaiviz.displays.clouds import rainbow
from jaiviz.displays.markers import BOX, CONE, CYLINDER, SPHERE, ShapeBatches
from jaiviz.geom import along_matrix, apply, apply_dir, msg_pose_matrix, mul, pose_matrix, segment_matrix

#: What each geometry kind subscribes to, its default topic and its default properties.
pub let GEOMETRY_KINDS: dict[str, list[any]] = {
    "Odometry": [Odometry, "/odom"],
    "Path": [Path, "/plan"],
    "Pose": [PoseStamped, "/pose"],
    "PoseArray": [PoseArray, "/particlecloud"],
    "PoseWithCovariance": [PoseWithCovarianceStamped, "/amcl_pose"],
    "PointStamped": [PointStamped, "/clicked_point"],
    "Polygon": [PolygonStamped, "/polygon"],
    "WrenchStamped": [WrenchStamped, "/wrench"],
    "Range": [Range, "/range"],
    "GridCells": [GridCells, "/grid_cells"],
    "Illuminance": [Illuminance, "/illuminance"],
    "Temperature": [Temperature, "/temperature"],
    "RelativeHumidity": [RelativeHumidity, "/relative_humidity"],
    "FluidPressure": [FluidPressure, "/fluid_pressure"],
}

fn _defaults(kind: str) -> dict[str, any] {
    var d: dict[str, any] = {
        "topic": GEOMETRY_KINDS[kind][1],
        "depth": 10,
        "reliability": "reliable",
        "durability": "volatile",
        "alpha": 1.0,
    }
    if kind == "Odometry" or kind == "Pose" or kind == "PoseArray" or kind == "PoseWithCovariance" {
        d["shape"] = "Arrow"
        d["color"] = [255, 25, 0]
        d["shaft_length"] = if kind == "PoseArray" { 0.23 } else { 1.0 }
        d["shaft_radius"] = if kind == "PoseArray" { 0.01 } else { 0.05 }
        d["head_length"] = if kind == "PoseArray" { 0.07 } else { 0.3 }
        d["head_radius"] = if kind == "PoseArray" { 0.03 } else { 0.1 }
        d["axes_length"] = if kind == "PoseArray" { 0.3 } else { 1.0 }
        d["axes_radius"] = if kind == "PoseArray" { 0.01 } else { 0.1 }
    }
    if kind == "Odometry" {
        d["keep"] = 100
        d["position_tolerance"] = 0.1
        d["angle_tolerance"] = 0.1
    }
    if kind == "PoseWithCovariance" {
        d["covariance"] = true
        d["covariance_color"] = [204, 51, 204]
        d["covariance_scale"] = 1.0
    }
    if kind == "Path" or kind == "Polygon" or kind == "GridCells" {
        d["color"] = [25, 255, 0]
        d["line_width"] = 0.03
    }
    if kind == "PointStamped" {
        d["color"] = [204, 41, 204]
        d["radius"] = 0.2
        d["history"] = 1
    }
    if kind == "WrenchStamped" {
        d["force_color"] = [204, 51, 51]
        d["torque_color"] = [204, 204, 51]
        d["force_scale"] = 2.0
        d["torque_scale"] = 2.0
        d["width"] = 0.5
    }
    if kind == "Range" {
        d["color"] = [255, 255, 255]
        d["alpha"] = 0.5
        d["buffer"] = 1
    }
    if kind == "Illuminance" or
        kind == "Temperature" or
        kind == "RelativeHumidity" or
        kind == "FluidPressure" {
        d["min_value"] = if kind == "Temperature" {
            -10.0
        } elif kind == "FluidPressure" {
            98000.0
        } else {
            0.0
        }
        d["max_value"] = if kind == "Temperature" {
            40.0
        } elif kind == "FluidPressure" {
            105000.0
        } elif kind == "RelativeHumidity" {
            1.0
        } else {
            1000.0
        }
        d["size"] = 0.15
    }
    return d
}

#: One shape in the fixed frame.
pub class Prim {
    pub let shape: int
    pub let unlit: bool
    pub let m: list[float]
    pub let color: list[float]

    #: `shape` at matrix `m` with sRGB `color`, `unlit` or lit.
    pub fn init(self, shape: int, unlit: bool, m: list[float], color: list[float]) {
        self.shape = shape
        self.unlit = unlit
        self.m = m
        self.color = color
    }
}

fn _arrow(
    out: list[Prim],
    a: list[float],
    b: list[float],
    shaft_r: float,
    head_r: float,
    head_l: float,
    c: list[float]
) -> void {
    let dx = b[0] - a[0]
    let dy = b[1] - a[1]
    let dz = b[2] - a[2]
    let length = math.sqrt(dx * dx + dy * dy + dz * dz)
    if length < 1e-9 { return }
    let hl = min(head_l, length)
    let k = (length - hl) / length
    let sm = segment_matrix(
        a[0],
        a[1],
        a[2],
        a[0] + dx * k,
        a[1] + dy * k,
        a[2] + dz * k,
        shaft_r * 2.0
    )
    if sm is not null { out.push(Prim(CYLINDER, false, sm, c)) }
    out.push(
        Prim(
            CONE,
            false,
            along_matrix(
                a[0] + dx * k,
                a[1] + dy * k,
                a[2] + dz * k,
                dx / length * hl,
                dy / length * hl,
                dz / length * hl,
                head_r * 2.0,
                head_r * 2.0
            ),
            c
        )
    )
}

fn _pose_shape(out: list[Prim], d: Display, m: list[float]) -> void {
    let c = d.cprop("color")
    if str(d.props["shape"]) == "Axes" {
        let length = d.fprop("axes_length")
        let r = d.fprop("axes_radius")
        let o = apply(m, 0.0, 0.0, 0.0)
        let cols = [[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]]
        for k in 0..3 {
            let v = apply_dir(m, if k == 0 {
                length
            } else {
                0.0
            }, if k == 1 {
                length
            } else {
                0.0
            }, if k == 2 {
                length
            } else {
                0.0
            })
            out.push(
                Prim(
                    CYLINDER,
                    false,
                    along_matrix(
                        o[0] + v[0] / 2.0,
                        o[1] + v[1] / 2.0,
                        o[2] + v[2] / 2.0,
                        v[0],
                        v[1],
                        v[2],
                        r * 2.0,
                        r * 2.0
                    ),
                    cols[k]
                )
            )
        }
        return
    }
    let shaft = d.fprop("shaft_length")
    let head = d.fprop("head_length")
    let a = apply(m, 0.0, 0.0, 0.0)
    let b = apply(m, shaft + head, 0.0, 0.0)
    _arrow(out, a, b, d.fprop("shaft_radius"), d.fprop("head_radius"), head, c)
}

fn _lines(
    out: list[Prim],
    pts: list[list[float]],
    width: float,
    c: list[float],
    closed: bool
) -> void {
    let n = pts.len()
    let segs = if closed { n } else { n - 1 }
    for i in 0..max(segs, 0) {
        let a = pts[i]
        let b = pts[(i + 1) % n]
        let sm = segment_matrix(a[0], a[1], a[2], b[0], b[1], b[2], width)
        if sm is not null { out.push(Prim(BOX, true, sm, c)) }
    }
}

fn _yaw_of(m: list[float]) -> float { return math.atan2(m[4], m[0]) }

#: One display for every geometry kind in `GEOMETRY_KINDS`: each message becomes shapes in the fixed
#: frame (placed by tf at its stamp) that are drawn until replaced, or kept as history.
pub class GeometryDisplay extends Display {
    pub var prims: list[list[Prim]]
    pub var anchors: list[list[float]]
    var _queue: list[any]
    var _shapes: ShapeBatches?
    var _labels: list[Label]

    #: A display of `kind`.
    pub fn init(self, kind: str, name: str = "", props: dict[str, any] = {}) {
        self.prims = []
        self.anchors = []
        self._queue = []
        self._shapes = null
        self._labels = []
        super.init(kind, if name.len() > 0 { name } else { kind }, props)
    }

    #: Defaults for this kind.
    pub fn defaults(self) -> dict[str, any] { return _defaults(self.kind) }

    #: Create the batches.
    pub fn setup(self) -> void { self._shapes = ShapeBatches(self.context()) }

    #: Subscribe to the kind's message type.
    pub fn subscribe(self) -> void {
        self.sub(GEOMETRY_KINDS[self.kind][0], str(self.props["topic"]), self.on_msg)
    }

    #: Queue one message.
    pub fn on_msg(self, msg: any) -> void {
        self.received(msg.header)
        self._queue.push(msg)
        if self._queue.len() > 50 {
            self._queue = self._queue.slice(self._queue.len() - 50, self._queue.len())
        }
    }

    fn _keep(self) -> int {
        if self.kind == "Odometry" { return int(self.props["keep"]) }
        if self.kind == "PointStamped" { return int(self.props["history"]) }
        if self.kind == "Range" { return int(self.props["buffer"]) }
        return 1
    }

    fn _add(self, shapes: list[Prim], anchor: list[float]) -> void {
        if self.kind == "Odometry" and self.anchors.len() > 0 {
            let last = self.anchors[self.anchors.len() - 1]
            let moved = math.sqrt(
                (anchor[0] - last[0]) ** 2 +
                    (anchor[1] - last[1]) ** 2 +
                    (anchor[2] - last[2]) ** 2
            )
            let turned = math.fabs(anchor[3] - last[3])
            if moved < self.fprop("position_tolerance") and turned < self.fprop("angle_tolerance") {
                return
            }
        }
        self.prims.push(shapes)
        self.anchors.push(anchor)
        let keep = self._keep()
        if keep > 0 and self.prims.len() > keep {
            let drop = self.prims.len() - keep
            self.prims = self.prims.slice(drop, self.prims.len())
            self.anchors = self.anchors.slice(drop, self.anchors.len())
        }
    }

    fn _build(self, msg: any, f: list[float]) -> void {
        var out: list[Prim] = []
        let k = self.kind
        if k == "Odometry" {
            let m = mul(f, msg_pose_matrix(msg.pose.pose))
            _pose_shape(out, self, m)
            let o = apply(m, 0.0, 0.0, 0.0)
            self._add(out, [o[0], o[1], o[2], _yaw_of(m)])
            return
        }
        if k == "Pose" or k == "PoseWithCovariance" {
            let pose = if k == "Pose" { msg.pose } else { msg.pose.pose }
            let m = mul(f, msg_pose_matrix(pose))
            _pose_shape(out, self, m)
            if k == "PoseWithCovariance" and self.props["covariance"] {
                let cov = msg.pose.covariance
                let a = cov[0]
                let b = cov[1]
                let c = cov[7]
                let half = (a - c) / 2.0
                let root = math.sqrt(half * half + b * b)
                let l1 = max((a + c) / 2.0 + root, 0.0)
                let l2 = max((a + c) / 2.0 - root, 0.0)
                let theta = 0.5 * math.atan2(2.0 * b, a - c)
                let s = self.fprop("covariance_scale") * 2.0
                let o = apply(m, 0.0, 0.0, 0.0)
                let rot = pose_matrix(
                    o[0],
                    o[1],
                    o[2],
                    0.0,
                    0.0,
                    math.sin(theta / 2.0),
                    math.cos(theta / 2.0),
                    s * math.sqrt(l1) + 1e-3,
                    s * math.sqrt(l2) + 1e-3,
                    0.02
                )
                let cc = parse_color(self.props["covariance_color"], 0.5)
                out.push(Prim(CYLINDER, false, rot, cc))
            }
            let o = apply(m, 0.0, 0.0, 0.0)
            self._add(out, [o[0], o[1], o[2], _yaw_of(m)])
            return
        }
        if k == "PoseArray" {
            for p in msg.poses { _pose_shape(out, self, mul(f, msg_pose_matrix(p))) }
            self._add(out, apply(f, 0.0, 0.0, 0.0) + [0.0])
            return
        }
        if k == "Path" {
            var pts: list[list[float]] = []
            for ps in msg.poses {
                pts.push(apply(f, ps.pose.position.x, ps.pose.position.y, ps.pose.position.z))
            }
            _lines(out, pts, self.fprop("line_width"), self.cprop("color"), false)
            self._add(out, if pts.len() > 0 { pts[0] + [0.0] } else { [0.0, 0.0, 0.0, 0.0] })
            return
        }
        if k == "Polygon" {
            var pts: list[list[float]] = []
            for p in msg.polygon.points { pts.push(apply(f, p.x, p.y, p.z)) }
            _lines(out, pts, self.fprop("line_width"), self.cprop("color"), true)
            self._add(out, if pts.len() > 0 { pts[0] + [0.0] } else { [0.0, 0.0, 0.0, 0.0] })
            return
        }
        if k == "PointStamped" {
            let p = apply(f, msg.point.x, msg.point.y, msg.point.z)
            let r = self.fprop("radius")
            out.push(
                Prim(
                    SPHERE,
                    false,
                    pose_matrix(p[0], p[1], p[2], 0.0, 0.0, 0.0, 1.0, r, r, r),
                    self.cprop("color")
                )
            )
            self._add(out, p + [0.0])
            return
        }
        if k == "WrenchStamped" {
            let o = apply(f, 0.0, 0.0, 0.0)
            let w = self.fprop("width")
            let fs = self.fprop("force_scale")
            let ts = self.fprop("torque_scale")
            let fv = apply_dir(
                f,
                msg.wrench.force.x * fs,
                msg.wrench.force.y * fs,
                msg.wrench.force.z * fs
            )
            let tv = apply_dir(
                f,
                msg.wrench.torque.x * ts,
                msg.wrench.torque.y * ts,
                msg.wrench.torque.z * ts
            )
            let fc = parse_color(self.props["force_color"], self.fprop("alpha"))
            let tc = parse_color(self.props["torque_color"], self.fprop("alpha"))
            _arrow(
                out,
                o,
                [o[0] + fv[0], o[1] + fv[1], o[2] + fv[2]],
                0.05 * w,
                0.1 * w,
                0.2 * w,
                fc
            )
            let tl = math.sqrt(tv[0] * tv[0] + tv[1] * tv[1] + tv[2] * tv[2])
            if tl > 1e-9 {
                _arrow(
                    out,
                    o,
                    [o[0] + tv[0], o[1] + tv[1], o[2] + tv[2]],
                    0.05 * w,
                    0.1 * w,
                    0.2 * w,
                    tc
                )
                out.push(
                    Prim(
                        CYLINDER,
                        false,
                        along_matrix(
                            o[0],
                            o[1],
                            o[2],
                            tv[0] / tl * 0.02,
                            tv[1] / tl * 0.02,
                            tv[2] / tl * 0.02,
                            tl * 0.5,
                            tl * 0.5
                        ),
                        [tc[0], tc[1], tc[2], 0.5]
                    )
                )
            }
            self._add(out, o + [0.0])
            return
        }
        if k == "Range" {
            let o = apply(f, 0.0, 0.0, 0.0)
            let r = min(max(msg.range, msg.min_range), msg.max_range)
            let dir = apply_dir(f, r, 0.0, 0.0)
            let base = [o[0] + dir[0], o[1] + dir[1], o[2] + dir[2]]
            let width = 2.0 * r * math.tan(msg.field_of_view / 2.0)
            out.push(
                Prim(
                    CONE,
                    false,
                    along_matrix(base[0], base[1], base[2], -dir[0], -dir[1], -dir[2], width, width),
                    self.cprop("color")
                )
            )
            self._add(out, o + [0.0])
            return
        }
        if k == "GridCells" {
            let c = self.cprop("color")
            for p in msg.cells {
                let q = apply(f, p.x, p.y, p.z)
                out.push(
                    Prim(
                        BOX,
                        false,
                        mul(
                            f,
                            pose_matrix(
                                p.x,
                                p.y,
                                p.z,
                                0.0,
                                0.0,
                                0.0,
                                1.0,
                                msg.cell_width,
                                msg.cell_height,
                                0.01
                            )
                        ),
                        c
                    )
                )
            }
            self._add(out, apply(f, 0.0, 0.0, 0.0) + [0.0])
            return
        }
        let value = if k == "Illuminance" {
            msg.illuminance
        } elif k == "Temperature" {
            msg.temperature
        } elif k == "RelativeHumidity" {
            msg.relative_humidity
        } else {
            msg.fluid_pressure
        }
        let lo = self.fprop("min_value")
        let hi = self.fprop("max_value")
        let t = if hi > lo { (value - lo) / (hi - lo) } else { 0.0 }
        let rc = rainbow(t)
        let o = apply(f, 0.0, 0.0, 0.0)
        let s = self.fprop("size")
        out.push(
            Prim(
                SPHERE,
                true,
                pose_matrix(o[0], o[1], o[2], 0.0, 0.0, 0.0, 1.0, s, s, s),
                [rc[0], rc[1], rc[2], 1.0]
            )
        )
        self._add(out, o + [value])
    }

    #: Turn queued messages into shapes and draw everything kept.
    pub fn update(self) -> void {
        let sb = self._shapes
        if sb is null { return }
        var waiting: list[any] = []
        for msg in self._queue {
            let f = self.frame_of(msg.header)
            if f is null {
                waiting.push(msg)
                continue
            }
            self._build(msg, f)
        }
        self._queue = waiting.slice(max(waiting.len() - 10, 0), waiting.len())
        sb.clear()
        for group in self.prims {
            for p in group { sb.push(p.shape, p.unlit, p.m, p.color) }
        }
        sb.commit()
        let c = self.context()
        for (i, a) in self.anchors.enumerate() {
            c.pickable(
                Pickable(
                    self.name,
                    f"{self.kind} {i}",
                    [a[0], a[1], a[2]],
                    0.3,
                    {"position": f"{a[0]:.3f}, {a[1]:.3f}, {a[2]:.3f}", "value": f"{a[3]:.4g}"}
                )
            )
        }
    }

    #: Re-render history with new style on the next messages, and resubscribe.
    pub fn reconfigure(self) -> void { super.reconfigure() }

    #: Forget every message.
    pub fn reset(self) -> void {
        self.prims = []
        self.anchors = []
        self._queue = []
    }

    #: Show or hide.
    pub fn show(self, visible: bool) -> void {
        let sb = self._shapes
        if sb is not null { sb.show(visible) }
    }

    #: Remove the batches.
    pub fn free(self) -> void {
        let sb = self._shapes
        if sb is not null { sb.free() }
        self._shapes = null
    }
}
