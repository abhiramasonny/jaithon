#: Marker and MarkerArray: every `visualization_msgs/Marker` type drawn through shared instanced batches,
#: with namespaces, ADD/MODIFY, DELETE, DELETEALL, lifetimes and frame-locked markers.
from jairos.msg.visualization_msgs import Marker, MarkerArray
from jairos.tf2 import TransformException, stamp_ns
from std.render import Material, Mesh, MeshData, Node
from jaiviz.context import Label, Pickable, VizContext
from jaiviz.display import Display, ERROR, OK, WARN, lit_color, unlit_color, unlit_color_fast
from jaiviz.geom import Batch, along_matrix, apply, identity, msg_pose_matrix, mul, pose_matrix, segment_matrix
from jaiviz.resources import model_for

#: Primitive shape: box.
pub const BOX: int = 0
#: Primitive shape: sphere.
pub const SPHERE: int = 1
#: Primitive shape: cylinder along Z.
pub const CYLINDER: int = 2
#: Primitive shape: cone along +Z from its base.
pub const CONE: int = 3
#: Primitive shape: a thin ring around Z of diameter 1.
pub const RING: int = 4

fn _color_int(c: list[float]) -> int {
    let r = int(min(max(c[0], 0.0), 1.0) * 255.0)
    let g = int(min(max(c[1], 0.0), 1.0) * 255.0)
    let b = int(min(max(c[2], 0.0), 1.0) * 255.0)
    return 0xFF000000 | r << 16 | g << 8 | b
}

#: The per-instance color the shaders need for sRGB color `c`: linear for lit shapes, pre-tonemapped for
#: unlit ones.
pub fn shade(unlit: bool, c: list[float]) -> list[float] {
    return if unlit { unlit_color_fast(c) } else { lit_color(c) }
}

fn _is_identity(m: list[float]) -> bool {
    return m[0] == 1.0 and
        m[5] == 1.0 and
        m[10] == 1.0 and
        m[3] == 0.0 and
        m[7] == 0.0 and
        m[11] == 0.0 and
        m[1] == 0.0 and
        m[2] == 0.0 and
        m[4] == 0.0 and
        m[6] == 0.0 and
        m[8] == 0.0 and
        m[9] == 0.0
}

#: Instanced batches by (shape, lit or unlit, opaque or translucent), shared by every marker of a
#: display and refilled when markers change.
pub class ShapeBatches {
    pub var batches: dict[str, Batch]
    let _ctx: VizContext

    #: Batches drawing into `ctx`'s scene.
    pub fn init(self, ctx: VizContext) {
        self._ctx = ctx
        self.batches = {}
    }

    #: The batch for `shape` drawn `unlit` or lit, `translucent` or opaque.
    pub fn get(self, shape: int, unlit: bool, translucent: bool) -> Batch {
        let key = f"{shape}:{unlit}:{translucent}"
        let hit = self.batches.get(key)
        if hit is not null { return hit }
        let s = self._ctx.shapes
        let mesh = if shape == BOX {
            s.box
        } elif shape == SPHERE {
            s.sphere
        } elif shape == CYLINDER {
            s.cylinder
        } elif shape == RING {
            s.ring
        } else {
            s.cone
        }
        let alpha = if translucent { 0.99 } else { 1.0 }
        let m = Material([1.0, 1.0, 1.0, alpha], roughness: 0.55, unlit: unlit, cast_shadows: false)
        let b = Batch(self._ctx.scene, mesh, m, 64)
        self.batches[key] = b
        return b
    }

    #: Empty every batch.
    pub fn clear(self) -> void {
        for b in self.batches.values() { b.clear() }
    }

    #: Push one instance of `shape` at world matrix `m` with sRGB color `c`.
    pub fn push(self, shape: int, unlit: bool, m: list[float], c: list[float]) -> void {
        self.push_shaded(shape, unlit, m, shade(unlit, c))
    }

    #: Push one instance whose color `k` was already converted by `shade`.
    pub fn push_shaded(self, shape: int, unlit: bool, m: list[float], k: list[float]) -> void {
        let translucent = k[3] < 0.999 and not unlit
        let b = self.get(shape, unlit, translucent)
        b.push(m, k[0], k[1], k[2], k[3])
    }

    #: Push a ring at world matrix `m` with sRGB color `c`.
    pub fn push_ring(self, m: list[float], c: list[float]) -> void { self.push(RING, false, m, c) }

    #: Upload every batch.
    pub fn commit(self) -> void {
        for b in self.batches.values() { b.commit() }
    }

    #: Show or hide every batch.
    pub fn show(self, visible: bool) -> void {
        for b in self.batches.values() { b.show(visible) }
    }

    #: Remove every batch.
    pub fn free(self) -> void {
        for b in self.batches.values() { b.free() }
        self.batches = {}
    }
}

#: One live marker: its message, its primitives in the marker's frame, and where that frame sits in
#: the fixed frame.
pub class MarkerEntry {
    pub let msg: Marker
    pub let key: str
    pub var shapes: list[int]
    pub var unlit: list[bool]
    pub var locals: list[list[float]]
    pub var colors: list[list[float]]
    pub var frame: list[float]?
    pub var expires_ns: int
    pub var nodes: list[Node]
    pub var node_locals: list[list[float]]
    pub var text: str
    pub var center: list[float]
    pub var radius: float

    #: An entry for `msg`, stored under `key`.
    pub fn init(self, msg: Marker, key: str) {
        self.msg = msg
        self.key = key
        self.shapes = []
        self.unlit = []
        self.locals = []
        self.colors = []
        self.frame = null
        self.expires_ns = 0
        self.nodes = []
        self.node_locals = []
        self.text = ""
        self.center = [0.0, 0.0, 0.0]
        self.radius = 0.1
    }

    #: Add a primitive with sRGB color `c` (stored converted by `shade`).
    pub fn add(self, shape: int, unlit: bool, m: list[float], c: list[float]) -> void {
        self.shapes.push(shape)
        self.unlit.push(unlit)
        self.locals.push(m)
        self.colors.push(shade(unlit, c))
    }

    #: Remove its own scene nodes (meshes and triangle lists).
    pub fn free(self) -> void {
        for n in self.nodes { n.remove() }
        self.nodes = []
    }
}

fn _rgba(c: any) -> list[float] { return [c.r, c.g, c.b, c.a] }

fn _point_color(m: Marker, i: int) -> list[float] {
    if m.colors.len() > i { return _rgba(m.colors[i]) }
    return _rgba(m.color)
}

fn _push_arrow(
    e: MarkerEntry,
    a: list[float],
    b: list[float],
    shaft_d: float,
    head_d: float,
    head_l: float,
    c: list[float]
) -> void {
    let dx = b[0] - a[0]
    let dy = b[1] - a[1]
    let dz = b[2] - a[2]
    let length = (dx * dx + dy * dy + dz * dz) ** 0.5
    if length < 1e-9 { return }
    let hl = min(head_l, length)
    let k = (length - hl) / length
    let sm = segment_matrix(a[0], a[1], a[2], a[0] + dx * k, a[1] + dy * k, a[2] + dz * k, shaft_d)
    if sm is not null { e.add(CYLINDER, false, sm, c) }
    e.add(
        CONE,
        false,
        along_matrix(
            a[0] + dx * k,
            a[1] + dy * k,
            a[2] + dz * k,
            dx / length * hl,
            dy / length * hl,
            dz / length * hl,
            head_d,
            head_d
        ),
        c
    )
}

#: Build the primitives of marker `m` into `e` (in the marker's header frame). Returns an error text
#: or "".
pub fn build_marker(ctx: VizContext, e: MarkerEntry, m: Marker) -> str {
    let s = m.scale
    let pose = msg_pose_matrix(m.pose)
    let c = _rgba(m.color)
    let t = m.type_
    let o = apply(pose, 0.0, 0.0, 0.0)
    e.center = o
    e.radius = max(max(s.x, s.y), max(s.z, 0.05))
    if t == Marker.CUBE or t == Marker.SPHERE or t == Marker.CYLINDER {
        let shape = if t == Marker.CUBE { BOX } elif t == Marker.SPHERE { SPHERE } else { CYLINDER }
        e.add(shape, false, msg_pose_matrix(m.pose, s.x, s.y, s.z), c)
        e.radius = max(max(s.x, s.y), s.z) / 2.0
    } elif t == Marker.ARROW {
        if m.points.len() >= 2 {
            let a = apply(pose, m.points[0].x, m.points[0].y, m.points[0].z)
            let b = apply(pose, m.points[1].x, m.points[1].y, m.points[1].z)
            let length = ((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2 + (b[2] - a[2]) ** 2) ** 0.5
            let hl = if s.z > 0.0 { s.z } else { length * 0.23 }
            _push_arrow(e, a, b, s.x, if s.y > 0.0 { s.y } else { s.x * 2.0 }, hl, c)
            e.center = [(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0, (a[2] + b[2]) / 2.0]
            e.radius = max(length / 2.0, 0.05)
        } else {
            let tip = apply(pose, s.x, 0.0, 0.0)
            _push_arrow(e, o, tip, s.y, s.z, s.x * 0.23, c)
            e.center = apply(pose, s.x / 2.0, 0.0, 0.0)
            e.radius = max(s.x / 2.0, 0.05)
        }
    } elif t == Marker.ARROW_STRIP {
        for i in 0..m.points.len() - 1 {
            let a = apply(pose, m.points[i].x, m.points[i].y, m.points[i].z)
            let b = apply(pose, m.points[i + 1].x, m.points[i + 1].y, m.points[i + 1].z)
            let length = ((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2 + (b[2] - a[2]) ** 2) ** 0.5
            _push_arrow(e, a, b, s.x, if s.y > 0.0 {
                s.y
            } else {
                s.x * 2.0
            }, if s.z > 0.0 {
                s.z
            } else {
                length * 0.23
            }, _point_color(m, i))
        }
    } elif t == Marker.LINE_STRIP or t == Marker.LINE_LIST {
        let step = if t == Marker.LINE_STRIP { 1 } else { 2 }
        let width = max(s.x, 1e-4)
        var i = 0
        while i + 1 < m.points.len() {
            let a = apply(pose, m.points[i].x, m.points[i].y, m.points[i].z)
            let b = apply(pose, m.points[i + 1].x, m.points[i + 1].y, m.points[i + 1].z)
            let sm = segment_matrix(a[0], a[1], a[2], b[0], b[1], b[2], width)
            if sm is not null { e.add(BOX, true, sm, _point_color(m, i)) }
            i += step
        }
        if t == Marker.LINE_STRIP {
            for k in 1..max(m.points.len() - 1, 1) {
                let p = apply(pose, m.points[k].x, m.points[k].y, m.points[k].z)
                e.add(
                    SPHERE,
                    true,
                    pose_matrix(p[0], p[1], p[2], 0.0, 0.0, 0.0, 1.0, width, width, width),
                    _point_color(m, k)
                )
            }
        }
        _bound_points(e, pose, m)
    } elif t == Marker.CUBE_LIST or t == Marker.SPHERE_LIST or t == Marker.POINTS {
        let shape = if t == Marker.SPHERE_LIST { SPHERE } else { BOX }
        let unlit = t == Marker.POINTS
        let sz = if t == Marker.POINTS { min(s.x, s.y) } else { s.z }
        for (i, p) in m.points.enumerate() {
            let local = mul(pose, pose_matrix(p.x, p.y, p.z, 0.0, 0.0, 0.0, 1.0, s.x, s.y, sz))
            e.add(shape, unlit, local, _point_color(m, i))
        }
        _bound_points(e, pose, m)
    } elif t == Marker.TEXT_VIEW_FACING {
        e.text = m.text
    } elif t == Marker.MESH_RESOURCE {
        let uri = if m.mesh_resource.len() > 0 { m.mesh_resource } else { m.mesh_file.filename }
        try {
            let model = model_for(uri)
            let scaled = msg_pose_matrix(m.pose, s.x, s.y, s.z)
            for (k, mesh) in model.meshes.enumerate() {
                let mat = if m.mesh_use_embedded_materials {
                    model.materials[k]
                } else {
                    Material(lit_color(c), roughness: 0.55, cast_shadows: false)
                }
                let n = ctx.scene.add(mesh, mat)
                e.nodes.push(n)
                e.node_locals.push(mul(scaled, model.matrices[k]))
            }
        } catch err: Error {
            return f"mesh {uri}: {err.message}"
        }
    } elif t == Marker.TRIANGLE_LIST {
        var groups: dict[str, list[float]] = {}
        var gcolor: dict[str, list[float]] = {}
        let n = m.points.len() // 3
        for i in 0..n {
            let col = _point_color(m, i * 3)
            let key = f"{col[0]:.3f},{col[1]:.3f},{col[2]:.3f},{col[3]:.3f}"
            if not groups.has(key) {
                groups[key] = []
                gcolor[key] = col
            }
            let g = groups[key]
            for k in 0..3 {
                let p = m.points[i * 3 + k]
                g.extend([p.x * s.x, p.y * s.y, p.z * s.z])
            }
        }
        for (key, positions) in groups.items() {
            let col = gcolor[key]
            let idx = [k for k in 0..positions.len() // 3]
            let mat = Material(lit_color(col), roughness: 0.6, cast_shadows: false)
            let node = ctx.scene.add(Mesh(MeshData(positions, idx)), mat)
            e.nodes.push(node)
            e.node_locals.push(pose)
        }
        _bound_points(e, pose, m)
    } else {
        return f"unknown marker type {t}"
    }
    return ""
}

fn _bound_points(e: MarkerEntry, pose: list[float], m: Marker) -> void {
    if m.points.len() == 0 { return }
    var lo = [1e30, 1e30, 1e30]
    var hi = [-1e30, -1e30, -1e30]
    for p in m.points {
        let w = apply(pose, p.x, p.y, p.z)
        for k in 0..3 {
            lo[k] = min(lo[k], w[k])
            hi[k] = max(hi[k], w[k])
        }
    }
    e.center = [(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0, (lo[2] + hi[2]) / 2.0]
    e.radius = max(
        ((hi[0] - lo[0]) ** 2 + (hi[1] - lo[1]) ** 2 + (hi[2] - lo[2]) ** 2) ** 0.5 / 2.0,
        0.05
    )
}

#: Live markers keyed by namespace and id, drawn through `ShapeBatches`.
pub class MarkerStore {
    pub var entries: dict[str, MarkerEntry]
    pub var namespaces: dict[str, bool]
    pub var errors: dict[str, str]
    var _batches: ShapeBatches?
    var _dirty: bool
    var _fixed: str
    var _visible: bool

    #: An empty store.
    pub fn init(self) {
        self.entries = {}
        self.namespaces = {}
        self.errors = {}
        self._batches = null
        self._dirty = true
        self._fixed = ""
        self._visible = true
    }

    fn _b(self, ctx: VizContext) -> ShapeBatches {
        var b = self._batches
        if b is null {
            b = ShapeBatches(ctx)
            self._batches = b
        }
        return b ?? (throw RuntimeError("no batches"))
    }

    #: Apply one marker message.
    pub fn apply(self, ctx: VizContext, m: Marker) -> void {
        let key = f"{m.ns}/{m.id}"
        if m.action == Marker.DELETEALL {
            for k in [k for k in self.entries.keys()] {
                let e = self.entries[k]
                if m.ns.len() == 0 or e.msg.ns == m.ns { self._drop(k) }
            }
            self._dirty = true
            return
        }
        if m.action == Marker.DELETE {
            self._drop(key)
            self._dirty = true
            return
        }
        if m.action != Marker.ADD {
            self.errors[key] = f"unknown action {m.action}"
            return
        }
        self._drop(key)
        if not self.namespaces.has(m.ns) { self.namespaces[m.ns] = true }
        let e = MarkerEntry(m, key)
        let err = build_marker(ctx, e, m)
        if err.len() > 0 {
            self.errors[key] = err
        } elif self.errors.has(key) {
            self.errors.remove(key)
        }
        let life = m.lifetime.sec * 1000000000 + m.lifetime.nanosec
        if life > 0 { e.expires_ns = ctx.now_ns + life }
        e.frame = self._locate(ctx, e)
        self.entries[key] = e
        self._dirty = true
    }

    fn _locate(self, ctx: VizContext, e: MarkerEntry) -> list[float]? {
        let stamp = if e.msg.frame_locked { 0 } else { stamp_ns(e.msg.header.stamp) }
        try {
            let m = ctx.frame_matrix(e.msg.header.frame_id, stamp)
            if self.errors.has(e.key + "#tf") { self.errors.remove(e.key + "#tf") }
            return m
        } catch err: TransformException {
            self.errors[e.key + "#tf"] = err.message
            return null
        }
    }

    fn _drop(self, key: str) -> void {
        let e = self.entries.get(key)
        if e is null { return }
        e.free()
        self.entries.remove(key)
        if self.errors.has(key) { self.errors.remove(key) }
        if self.errors.has(key + "#tf") { self.errors.remove(key + "#tf") }
    }

    #: Remove every marker.
    pub fn clear(self) -> void {
        for k in [k for k in self.entries.keys()] { self._drop(k) }
        self._dirty = true
    }

    #: Expire markers, re-place frame-locked or unplaced ones, refill the batches when anything changed,
    #: and add text labels. Returns the number of markers drawn.
    pub fn update(self, ctx: VizContext, display: str) -> int {
        if ctx.fixed_frame != self._fixed {
            self._fixed = ctx.fixed_frame
            for e in self.entries.values() { e.frame = self._locate(ctx, e) }
            self._dirty = true
        }
        var dead: list[str] = []
        for (k, e) in self.entries.items() {
            if e.expires_ns > 0 and ctx.now_ns >= e.expires_ns {
                dead.push(k)
            } elif e.msg.frame_locked or e.frame is null {
                e.frame = self._locate(ctx, e)
                self._dirty = true
            }
        }
        for k in dead { self._drop(k) }
        if dead.len() > 0 { self._dirty = true }
        let b = self._b(ctx)
        if self._dirty {
            b.clear()
            for e in self.entries.values() {
                let f = e.frame
                if f is null or not self.namespaces.get(e.msg.ns, true) { continue }
                if _is_identity(f) {
                    for i in 0..e.shapes.len() {
                        b.push_shaded(e.shapes[i], e.unlit[i], e.locals[i], e.colors[i])
                    }
                } else {
                    for i in 0..e.shapes.len() {
                        b.push_shaded(e.shapes[i], e.unlit[i], mul(f, e.locals[i]), e.colors[i])
                    }
                }
                for (k, n) in e.nodes.enumerate() {
                    n.set_matrix(mul(f, e.node_locals[k]))
                    n.set_visible(self._visible)
                }
            }
            b.commit()
            self._dirty = false
        }
        for e in self.entries.values() {
            let f = e.frame
            if f is null or e.text.len() == 0 { continue }
            let p = apply(f, e.center[0], e.center[1], e.center[2])
            ctx.label(
                Label(p[0], p[1], p[2], e.text, _color_int(_rgba(e.msg.color)), 1, e.msg.scale.z)
            )
        }
        return self.entries.len()
    }

    #: Pickable objects, one per marker, in the fixed frame.
    pub fn pickables(self, display: str) -> list[Pickable] {
        var out: list[Pickable] = []
        for e in self.entries.values() {
            let f = e.frame
            if f is null { continue }
            let c = apply(f, e.center[0], e.center[1], e.center[2])
            let m = e.msg
            let props = {
                "ns": m.ns,
                "id": str(m.id),
                "type": str(m.type_),
                "frame": m.header.frame_id,
                "position": f"{c[0]:.3f}, {c[1]:.3f}, {c[2]:.3f}",
                "scale": f"{m.scale.x:.3f}, {m.scale.y:.3f}, {m.scale.z:.3f}",
                "color": f"{m.color.r:.2f}, {m.color.g:.2f}, {m.color.b:.2f}, {m.color.a:.2f}",
            }
            out.push(Pickable(display, e.key, c, e.radius, props))
        }
        return out
    }

    #: Show or hide every marker.
    pub fn show(self, visible: bool) -> void {
        self._visible = visible
        let b = self._batches
        if b is not null { b.show(visible) }
        for e in self.entries.values() {
            for n in e.nodes { n.set_visible(visible) }
        }
    }

    #: Remove every marker and batch.
    pub fn free(self) -> void {
        self.clear()
        let b = self._batches
        if b is not null { b.free() }
        self._batches = null
    }
}

#: RViz's Marker display: `visualization_msgs/Marker` on `topic`.
pub class MarkerDisplay extends Display {
    pub let store: MarkerStore
    pub var pending: list[Marker]

    #: A marker display.
    pub fn init(self, name: str = "Marker", props: dict[str, any] = {}) {
        self.store = MarkerStore()
        self.pending = []
        super.init("Marker", name, props)
    }

    #: Marker defaults.
    pub fn defaults(self) -> dict[str, any] {
        return {
            "topic": "/visualization_marker",
            "depth": 100,
            "reliability": "reliable",
            "durability": "volatile",
        }
    }

    #: Subscribe.
    pub fn subscribe(self) -> void { self.sub(Marker, str(self.props["topic"]), self.on_marker) }

    #: Queue one marker.
    pub fn on_marker(self, m: Marker) -> void {
        self.received(m.header)
        self.pending.push(m)
    }

    #: Apply queued markers and draw.
    pub fn update(self) -> void { self.pending = apply_markers(self, self.store, self.pending) }

    #: Pickable markers.
    pub fn pick_objects(self) -> list[Pickable] { return self.store.pickables(self.name) }

    #: Drop every marker.
    pub fn reset(self) -> void {
        self.pending = []
        self.store.clear()
    }

    #: Show or hide.
    pub fn show(self, visible: bool) -> void { self.store.show(visible) }

    #: Remove everything.
    pub fn free(self) -> void { self.store.free() }
}

#: RViz's MarkerArray display: `visualization_msgs/MarkerArray` on `topic`.
pub class MarkerArrayDisplay extends Display {
    pub let store: MarkerStore
    pub var pending: list[Marker]

    #: A marker array display.
    pub fn init(self, name: str = "MarkerArray", props: dict[str, any] = {}) {
        self.store = MarkerStore()
        self.pending = []
        super.init("MarkerArray", name, props)
    }

    #: MarkerArray defaults.
    pub fn defaults(self) -> dict[str, any] {
        return {
            "topic": "/visualization_marker_array",
            "depth": 100,
            "reliability": "reliable",
            "durability": "volatile",
        }
    }

    #: Subscribe.
    pub fn subscribe(self) -> void {
        self.sub(MarkerArray, str(self.props["topic"]), self.on_array)
    }

    #: Queue every marker of the array.
    pub fn on_array(self, a: MarkerArray) -> void {
        self.received()
        for m in a.markers { self.pending.push(m) }
    }

    #: Apply queued markers and draw.
    pub fn update(self) -> void {
        self.pending = apply_markers(self, self.store, self.pending)
    }

    #: Pickable markers.
    pub fn pick_objects(self) -> list[Pickable] { return self.store.pickables(self.name) }

    #: Drop every marker.
    pub fn reset(self) -> void {
        self.pending = []
        self.store.clear()
    }

    #: Show or hide.
    pub fn show(self, visible: bool) -> void { self.store.show(visible) }

    #: Remove everything.
    pub fn free(self) -> void { self.store.free() }
}

#: Apply `pending` markers to `store` for display `d`, draw, set the status; returns an empty queue.
pub fn apply_markers(d: Display, store: MarkerStore, pending: list[Marker]) -> list[Marker] {
    let c = d.context()
    for m in pending { store.apply(c, m) }
    let n = store.update(c, d.name)
    d.set_status("Markers", OK, f"{n} markers")
    if store.errors.len() > 0 {
        let first = [v for v in store.errors.values()][0]
        d.set_status("Errors", ERROR, f"{store.errors.len()}: {first}")
    } else {
        d.clear_status("Errors")
    }
    return []
}
