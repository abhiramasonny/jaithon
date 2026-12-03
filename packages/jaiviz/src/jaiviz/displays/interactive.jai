#: InteractiveMarkers: the markers of an interactive marker server (initial state from its
#: `get_interactive_markers` service, then `update`), with draggable move-axis, move-plane and
#: rotate-axis controls and buttons that publish `InteractiveMarkerFeedback`.
from jairos import QoS
from jairos.msg.geometry_msgs import Point, Pose, Quaternion
from jairos.msg.std_msgs import Header
from jairos.msg.visualization_msgs import GetInteractiveMarkers, GetInteractiveMarkers_Request
from jairos.msg.visualization_msgs import InteractiveMarker, InteractiveMarkerControl, InteractiveMarkerFeedback
from jairos.msg.visualization_msgs import InteractiveMarkerUpdate, Marker
from jairos.tf2 import TransformException, make_stamp
import std.math
from jaiviz.context import Label, Pickable
from jaiviz.display import Display, ERROR, OK, WARN
from jaiviz.displays.markers import BOX, CONE, CYLINDER, SPHERE, MarkerEntry, ShapeBatches, build_marker
from jaiviz.geom import along_matrix, apply, apply_dir, invert_rigid, msg_pose_matrix, mul, pose_matrix

fn _qmul(a: list[float], b: list[float]) -> list[float] {
    return [
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ]
}

fn _qrot(q: list[float], v: list[float]) -> list[float] {
    let r = _qmul(_qmul(q, [v[0], v[1], v[2], 0.0]), [-q[0], -q[1], -q[2], q[3]])
    return [r[0], r[1], r[2]]
}

fn _axis_angle(a: list[float], angle: float) -> list[float] {
    let s = math.sin(angle / 2.0)
    return [a[0] * s, a[1] * s, a[2] * s, math.cos(angle / 2.0)]
}

fn _dot(a: list[float], b: list[float]) -> float { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }

fn _q(q: Quaternion) -> list[float] {
    let n = math.sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w)
    if n < 1e-9 { return [0.0, 0.0, 0.0, 1.0] }
    return [q.x / n, q.y / n, q.z / n, q.w / n]
}

fn _matrix_quat(m: list[float]) -> list[float] {
    let trace = m[0] + m[5] + m[10]
    if trace > 0.0 {
        let s = math.sqrt(trace + 1.0) * 2.0
        return [(m[9] - m[6]) / s, (m[2] - m[8]) / s, (m[4] - m[1]) / s, 0.25 * s]
    }
    if m[0] > m[5] and m[0] > m[10] {
        let s = math.sqrt(1.0 + m[0] - m[5] - m[10]) * 2.0
        return [0.25 * s, (m[1] + m[4]) / s, (m[2] + m[8]) / s, (m[9] - m[6]) / s]
    }
    if m[5] > m[10] {
        let s = math.sqrt(1.0 + m[5] - m[0] - m[10]) * 2.0
        return [(m[1] + m[4]) / s, 0.25 * s, (m[6] + m[9]) / s, (m[2] - m[8]) / s]
    }
    let s = math.sqrt(1.0 + m[10] - m[0] - m[5]) * 2.0
    return [(m[2] + m[8]) / s, (m[6] + m[9]) / s, 0.25 * s, (m[4] - m[1]) / s]
}

fn _axis_color(axis: list[float]) -> list[float] {
    let ax = math.fabs(axis[0])
    let ay = math.fabs(axis[1])
    let az = math.fabs(axis[2])
    if ax >= ay and ax >= az { return [0.9, 0.15, 0.15, 1.0] }
    if ay >= az { return [0.15, 0.85, 0.15, 1.0] }
    return [0.2, 0.3, 1.0, 1.0]
}

#: A grabbed control of one interactive marker: turns mouse drags into a new marker pose.
pub class ControlHandle {
    pub let display: InteractiveMarkersDisplay
    pub let marker: str
    pub let control: str
    pub let mode: int
    pub let axis_local: list[float]
    var _p0: list[float]
    var _q0: list[float]
    var _axis: list[float]
    var _s0: float
    var _a0: float
    var _hit0: list[float]

    #: The control `control` of marker `marker`, with `mode` and its axis in the marker frame.
    pub fn init(
        self,
        display: InteractiveMarkersDisplay,
        marker: str,
        control: str,
        mode: int,
        axis_local: list[float]
    ) {
        self.display = display
        self.marker = marker
        self.control = control
        self.mode = mode
        self.axis_local = axis_local
        self._p0 = [0.0, 0.0, 0.0]
        self._q0 = [0.0, 0.0, 0.0, 1.0]
        self._axis = [1.0, 0.0, 0.0]
        self._s0 = 0.0
        self._a0 = 0.0
        self._hit0 = [0.0, 0.0, 0.0]
    }

    #: Whether the Interact tool can grab it (always).
    pub fn is_control(self) -> bool { return true }

    fn _line_param(self, o: list[float], d: list[float]) -> float {
        let w = [self._p0[0] - o[0], self._p0[1] - o[1], self._p0[2] - o[2]]
        let b = _dot(self._axis, d)
        let c = _dot(self._axis, w)
        let e = _dot(d, w)
        let den = 1.0 - b * b
        if den < 1e-6 { return self._s0 }
        return (b * e - c) / den
    }

    fn _plane_hit(self, o: list[float], d: list[float]) -> list[float]? {
        let den = _dot(self._axis, d)
        if math.fabs(den) < 1e-9 { return null }
        let t = (_dot(self._axis, self._p0) - _dot(self._axis, o)) / den
        if t < 0.0 { return null }
        return [o[0] + d[0] * t, o[1] + d[1] * t, o[2] + d[2] * t]
    }

    fn _angle(self, h: list[float]) -> float {
        let v = [h[0] - self._p0[0], h[1] - self._p0[1], h[2] - self._p0[2]]
        var ux = [1.0, 0.0, 0.0]
        if math.fabs(self._axis[0]) > 0.9 { ux = [0.0, 1.0, 0.0] }
        let a = self._axis
        let u = [
            a[1] * ux[2] - a[2] * ux[1],
            a[2] * ux[0] - a[0] * ux[2],
            a[0] * ux[1] - a[1] * ux[0],
        ]
        let w = [a[1] * u[2] - a[2] * u[1], a[2] * u[0] - a[0] * u[2], a[0] * u[1] - a[1] * u[0]]
        return math.atan2(_dot(v, w), _dot(v, u))
    }

    #: Mouse down at pixel `(x, y)` hitting `point`.
    pub fn press(self, app: any, x: int, y: int, point: list[float]) -> void {
        let world = self.display.world_pose(self.marker)
        if world is null { return }
        let m = world ?? []
        self._p0 = [m[3], m[7], m[11]]
        self._q0 = _matrix_quat(m)
        self._axis = apply_dir(m, self.axis_local[0], self.axis_local[1], self.axis_local[2])
        let (o, d) = app.view.ray(float(x), float(y), app.width, app.height)
        self._s0 = self._line_param(o, d)
        let h = self._plane_hit(o, d)
        self._hit0 = h ?? point
        self._a0 = self._angle(self._hit0)
        if self.mode == InteractiveMarkerControl.BUTTON {
            self.display.feedback(
                self.marker,
                self.control,
                InteractiveMarkerFeedback.BUTTON_CLICK,
                point
            )
        }
        self.display.feedback(
            self.marker,
            self.control,
            InteractiveMarkerFeedback.MOUSE_DOWN,
            point
        )
    }

    #: Mouse moved to `(x, y)` while held.
    pub fn drag(self, app: any, x: int, y: int) -> void {
        let (o, d) = app.view.ray(float(x), float(y), app.width, app.height)
        var p = self._p0
        var q = self._q0
        if self.mode == InteractiveMarkerControl.MOVE_AXIS {
            let s = self._line_param(o, d) - self._s0
            p = [
                self._p0[0] + self._axis[0] * s,
                self._p0[1] + self._axis[1] * s,
                self._p0[2] + self._axis[2] * s,
            ]
        } elif self.mode == InteractiveMarkerControl.MOVE_PLANE or
            self.mode == InteractiveMarkerControl.MOVE_3D {
            let h = self._plane_hit(o, d)
            if h is null { return }
            let hh = h ?? []
            p = [
                self._p0[0] + hh[0] - self._hit0[0],
                self._p0[1] + hh[1] - self._hit0[1],
                self._p0[2] + hh[2] - self._hit0[2],
            ]
        } elif self.mode == InteractiveMarkerControl.ROTATE_AXIS or
            self.mode == InteractiveMarkerControl.ROTATE_3D {
            let h = self._plane_hit(o, d)
            if h is null { return }
            let delta = self._angle(h ?? []) - self._a0
            q = _qmul(_axis_angle(self._axis, delta), self._q0)
        } else {
            return
        }
        self.display.move_marker(self.marker, self.control, p, q)
    }

    #: Mouse released.
    pub fn release(self, app: any, x: int, y: int) -> void {
        self.display.feedback(
            self.marker,
            self.control,
            InteractiveMarkerFeedback.MOUSE_UP,
            self._p0
        )
    }
}

#: RViz's InteractiveMarkers display for the server under `topic_ns`.
pub class InteractiveMarkersDisplay extends Display {
    pub var markers: dict[str, InteractiveMarker]
    pub var feedback_sent: int
    var _shapes: ShapeBatches?
    var _feedback: any
    var _client: any
    var _future: any
    var _queue: list[InteractiveMarkerUpdate]
    var _client_id: str

    #: An interactive markers display.
    pub fn init(self, name: str = "InteractiveMarkers", props: dict[str, any] = {}) {
        self.markers = {}
        self.feedback_sent = 0
        self._shapes = null
        self._feedback = null
        self._client = null
        self._future = null
        self._queue = []
        self._client_id = "/jaiviz"
        super.init("InteractiveMarkers", name, props)
    }

    #: Defaults: the server namespace and description labels.
    pub fn defaults(self) -> dict[str, any] {
        return {
            "topic_ns": "/basic_controls",
            "show_descriptions": true,
            "depth": 100,
            "reliability": "reliable",
            "durability": "volatile",
        }
    }

    #: Create the batches.
    pub fn setup(self) -> void { self._shapes = ShapeBatches(self.context()) }

    #: Subscribe to updates, advertise feedback and ask the server for its markers.
    pub fn subscribe(self) -> void {
        let ns = str(self.props["topic_ns"])
        let c = self.context()
        self.sub(InteractiveMarkerUpdate, ns + "/update", self.on_update)
        self._feedback = c.node.publisher(
            InteractiveMarkerFeedback,
            ns + "/feedback",
            qos: QoS.reliable(100)
        )
        self._client_id = c.node.get_fully_qualified_name()
        try {
            let client = c.node.client(GetInteractiveMarkers, ns + "/get_interactive_markers")
            self._client = client
            self._future = client.call_async(GetInteractiveMarkers_Request())
        } catch e: Error {
            self.set_status("Server", WARN, f"no get_interactive_markers service: {e.message}")
        }
    }

    #: Queue one update.
    pub fn on_update(self, msg: InteractiveMarkerUpdate) -> void {
        self.received()
        self._queue.push(msg)
    }

    fn _apply(self, msg: InteractiveMarkerUpdate) -> void {
        for m in msg.markers { self.markers[m.name] = m }
        for p in msg.poses {
            let m = self.markers.get(p.name)
            if m is not null {
                m.pose = p.pose
                m.header = p.header
            }
        }
        for name in msg.erases {
            if self.markers.has(name) { self.markers.remove(name) }
        }
    }

    #: The pose of marker `name` in the fixed frame, or null.
    pub fn world_pose(self, name: str) -> list[float]? {
        let m = self.markers.get(name)
        if m is null { return null }
        let f = self.context().header_matrix(m.header)
        if f is null { return null }
        return mul(f, msg_pose_matrix(m.pose))
    }

    #: Move marker `name` to fixed-frame position `p` and orientation `q`, and publish POSE_UPDATE.
    pub fn move_marker(self, name: str, control: str, p: list[float], q: list[float]) -> void {
        let m = self.markers.get(name)
        if m is null { return }
        let f = self.context().header_matrix(m.header)
        if f is null { return }
        let local = mul(invert_rigid(f), pose_matrix(p[0], p[1], p[2], q[0], q[1], q[2], q[3]))
        let lq = _matrix_quat(local)
        m.pose = Pose(Point(local[3], local[7], local[11]), Quaternion(lq[0], lq[1], lq[2], lq[3]))
        self.feedback(name, control, InteractiveMarkerFeedback.POSE_UPDATE, p)
    }

    #: Publish feedback of `event` for `control` of marker `name`, with the mouse at `point`.
    pub fn feedback(self, name: str, control: str, event: int, point: list[float]) -> void {
        let pub_ = self._feedback
        let m = self.markers.get(name)
        if pub_ is null or m is null { return }
        let c = self.context()
        let fb = InteractiveMarkerFeedback(
            Header(make_stamp(c.now_ns), m.header.frame_id),
            self._client_id,
            name,
            control,
            event,
            m.pose
        )
        fb.mouse_point = Point(point[0], point[1], point[2])
        fb.mouse_point_valid = true
        pub_.publish(fb)
        self.feedback_sent += 1
    }

    fn _auto_controls(
        self,
        sb: ShapeBatches,
        m: InteractiveMarker,
        world: list[float],
        ctl: InteractiveMarkerControl
    ) -> void {
        let c = self.context()
        let q = _q(ctl.orientation)
        let axis = _qrot(q, [1.0, 0.0, 0.0])
        let s = if m.scale > 0.0 { m.scale } else { 1.0 }
        let wa = apply_dir(world, axis[0], axis[1], axis[2])
        let o = apply(world, 0.0, 0.0, 0.0)
        let color = _axis_color(axis)
        let handle = ControlHandle(self, m.name, ctl.name, ctl.interaction_mode, axis)
        let mode = ctl.interaction_mode
        if mode == InteractiveMarkerControl.MOVE_AXIS or
            mode == InteractiveMarkerControl.MOVE_ROTATE {
            for sign in [1.0, -1.0] {
                let base = [
                    o[0] + wa[0] * s * 0.55 * sign,
                    o[1] + wa[1] * s * 0.55 * sign,
                    o[2] + wa[2] * s * 0.55 * sign,
                ]
                let tip = [
                    wa[0] * s * 0.25 * sign,
                    wa[1] * s * 0.25 * sign,
                    wa[2] * s * 0.25 * sign,
                ]
                sb.push(
                    CONE,
                    false,
                    along_matrix(
                        base[0],
                        base[1],
                        base[2],
                        tip[0],
                        tip[1],
                        tip[2],
                        s * 0.18,
                        s * 0.18
                    ),
                    color
                )
                c.pickable(
                    Pickable(
                        self.name,
                        f"{m.name}/{ctl.name}",
                        [base[0] + tip[0] * 0.5, base[1] + tip[1] * 0.5, base[2] + tip[2] * 0.5],
                        s * 0.15,
                        {"marker": m.name, "control": ctl.name, "mode": "move axis"},
                        handle
                    )
                )
            }
        }
        if mode == InteractiveMarkerControl.ROTATE_AXIS or
            mode == InteractiveMarkerControl.MOVE_ROTATE {
            let ring = along_matrix(
                o[0],
                o[1],
                o[2],
                wa[0] * s,
                wa[1] * s,
                wa[2] * s,
                s * 1.1,
                s * 1.1
            )
            sb.push_ring(ring, [color[0], color[1], color[2], 0.8])
            var side = [wa[1], -wa[0], 0.0]
            if math.fabs(wa[2]) > 0.9 { side = [1.0, 0.0, 0.0] }
            let n = math.sqrt(_dot(side, side))
            for k in [1.0, -1.0] {
                let at = [
                    o[0] + side[0] / n * s * 0.55 * k,
                    o[1] + side[1] / n * s * 0.55 * k,
                    o[2] + side[2] / n * s * 0.55 * k,
                ]
                c.pickable(
                    Pickable(
                        self.name,
                        f"{m.name}/{ctl.name}",
                        at,
                        s * 0.12,
                        {"marker": m.name, "control": ctl.name, "mode": "rotate axis"},
                        handle
                    )
                )
            }
        }
        if mode == InteractiveMarkerControl.MOVE_PLANE {
            let disc = along_matrix(
                o[0],
                o[1],
                o[2],
                wa[0] * 0.01,
                wa[1] * 0.01,
                wa[2] * 0.01,
                s * 0.9,
                s * 0.9
            )
            sb.push(CYLINDER, false, disc, [color[0], color[1], color[2], 0.35])
            c.pickable(
                Pickable(
                    self.name,
                    f"{m.name}/{ctl.name}",
                    o,
                    s * 0.45,
                    {"marker": m.name, "control": ctl.name, "mode": "move plane"},
                    handle
                )
            )
        }
    }

    #: Apply updates and the initial state, then draw every marker and its controls.
    pub fn update(self) -> void {
        let sb = self._shapes
        if sb is null { return }
        let fut = self._future
        if fut is not null and fut.done() {
            self._future = null
            try {
                let resp = fut.result()
                for m in resp.markers { self.markers[m.name] = m }
                self.set_status("Server", OK, f"initial state: {resp.markers.len()} markers")
            } catch e: Error {
                self.set_status("Server", WARN, f"get_interactive_markers failed: {e.message}")
            }
        }
        for u in self._queue { self._apply(u) }
        self._queue = []
        let c = self.context()
        sb.clear()
        var errors = 0
        for m in self.markers.values() {
            let world = self.world_pose(m.name)
            if world is null {
                errors += 1
                continue
            }
            let w = world ?? []
            for ctl in m.controls {
                let handle = ControlHandle(
                    self,
                    m.name,
                    ctl.name,
                    ctl.interaction_mode,
                    _qrot(_q(ctl.orientation), [1.0, 0.0, 0.0])
                )
                if ctl.markers.len() == 0 {
                    self._auto_controls(sb, m, w, ctl)
                    continue
                }
                for mk in ctl.markers {
                    let e = MarkerEntry(mk, "")
                    build_marker(c, e, mk)
                    let base = if mk.header.frame_id.len() == 0 { w } else { world_of(c, mk) ?? w }
                    for i in 0..e.shapes.len() {
                        sb.push_shaded(e.shapes[i], e.unlit[i], mul(base, e.locals[i]), e.colors[i])
                    }
                    e.free()
                    let center = apply(base, e.center[0], e.center[1], e.center[2])
                    if ctl.interaction_mode != InteractiveMarkerControl.NONE {
                        c.pickable(
                            Pickable(
                                self.name,
                                f"{m.name}/{ctl.name}",
                                center,
                                max(e.radius, 0.1),
                                {"marker": m.name, "control": ctl.name},
                                handle
                            )
                        )
                    }
                }
            }
            if self.props["show_descriptions"] and m.description.len() > 0 {
                let s = if m.scale > 0.0 { m.scale } else { 1.0 }
                let top = apply(w, 0.0, 0.0, s * 0.7)
                c.label(Label(top[0], top[1], top[2], m.description, 0xFFFFFFFF, 1))
            }
        }
        sb.commit()
        if errors > 0 {
            self.set_status(
                "Transform",
                ERROR,
                f"{errors} markers have no transform to the fixed frame"
            )
        } else {
            self.clear_status("Transform")
        }
        self.set_status("Markers", OK, f"{self.markers.len()} interactive markers")
    }

    #: Forget every marker.
    pub fn reset(self) -> void {
        self.markers = {}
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

#: The fixed-frame pose of a marker that names its own frame, or null.
pub fn world_of(c: any, mk: Marker) -> list[float]? {
    try {
        return c.frame_matrix(mk.header.frame_id)
    } catch e: TransformException {
        return null
    }
}
