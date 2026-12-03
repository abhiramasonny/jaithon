#: The frame-tree displays: Grid (lines on a plane of a reference frame), Axes (one frame's axes) and
#: TF (every frame's axes, names and parent arrows).
from jairos.tf2 import TransformException
from std.render import Material, Mesh, Node, grid
from jaiviz.display import Display, ERROR, OK, WARN, unlit_color
from jaiviz.geom import Batch, along_matrix, apply, apply_dir, msg_transform_matrix, mul, segment_matrix
from jaiviz.context import Label, Pickable

#: Push three axis cylinders (red X, green Y, blue Z) of `length` and `radius` at matrix `m` into `b`.
pub fn push_axes(
    b: Batch,
    m: list[float],
    length: float,
    radius: float,
    alpha: float = 1.0
) -> void {
    let o = apply(m, 0.0, 0.0, 0.0)
    let colors = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    for k in 0..3 {
        let d = apply_dir(m, if k == 0 {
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
        let at = along_matrix(
            o[0] + d[0] / 2.0,
            o[1] + d[1] / 2.0,
            o[2] + d[2] / 2.0,
            d[0],
            d[1],
            d[2],
            radius * 2.0,
            radius * 2.0
        )
        b.push(at, colors[k][0], colors[k][1], colors[k][2], alpha)
    }
}

#: The rotation from the XY plane to the plane `name` ("XY", "XZ" or "YZ").
fn _plane_matrix(name: str, ox: float, oy: float, oz: float) -> list[float] {
    if name == "XZ" {
        return [1.0, 0.0, 0.0, ox, 0.0, 0.0, -1.0, oy, 0.0, 1.0, 0.0, oz, 0.0, 0.0, 0.0, 1.0]
    }
    if name == "YZ" {
        return [0.0, 0.0, 1.0, ox, 1.0, 0.0, 0.0, oy, 0.0, 1.0, 0.0, oz, 0.0, 0.0, 0.0, 1.0]
    }
    return [1.0, 0.0, 0.0, ox, 0.0, 1.0, 0.0, oy, 0.0, 0.0, 1.0, oz, 0.0, 0.0, 0.0, 1.0]
}

#: RViz's Grid: `cell_count` cells of `cell_size` meters on `plane` of `reference_frame` (empty means
#: the fixed frame), moved by `offset`.
pub class GridDisplay extends Display {
    var _node: Node?

    #: A grid display.
    pub fn init(self, name: str = "Grid", props: dict[str, any] = {}) {
        self._node = null
        super.init("Grid", name, props)
    }

    #: Grid defaults.
    pub fn defaults(self) -> dict[str, any] {
        return {
            "reference_frame": "",
            "cell_count": 10,
            "cell_size": 1.0,
            "color": [160, 160, 164],
            "alpha": 0.5,
            "plane": "XY",
            "offset": [0.0, 0.0, 0.0],
        }
    }

    #: Build the line mesh.
    pub fn setup(self) -> void {
        let c = self.context()
        let n = int(self.props["cell_count"])
        let step = self.fprop("cell_size")
        let col = self.cprop("color")
        let a = col[3]
        let bg = 48.0 / 255.0
        let mixed = unlit_color(
            [
                col[0] * a + bg * (1.0 - a),
                col[1] * a + bg * (1.0 - a),
                col[2] * a + bg * (1.0 - a),
                1.0,
            ]
        )
        self._node = c.scene.add(
            Mesh(grid(n * step, step)),
            Material(mixed, unlit: true, cast_shadows: false)
        )
        self.set_status("Topic", OK, "no topic needed")
    }

    #: Place the grid each frame.
    pub fn update(self) -> void {
        let n = self._node
        if n is null { return }
        let c = self.context()
        let off = self.props["offset"]
        let local = _plane_matrix(
            str(self.props["plane"]),
            float(off[0]),
            float(off[1]),
            float(off[2])
        )
        try {
            n.set_matrix(mul(c.frame_matrix(str(self.props["reference_frame"])), local))
            self.clear_status("Transform")
            n.set_visible(true)
        } catch e: TransformException {
            self.set_status("Transform", ERROR, e.message)
            n.set_visible(false)
        }
    }

    #: Rebuild the mesh with new properties.
    pub fn reconfigure(self) -> void {
        self.free()
        self.setup()
        self.show(self.enabled)
    }

    #: Show or hide the grid.
    pub fn show(self, visible: bool) -> void {
        let n = self._node
        if n is not null { n.set_visible(visible) }
    }

    #: Remove the grid.
    pub fn free(self) -> void {
        let n = self._node
        if n is not null { n.remove() }
        self._node = null
    }
}

#: RViz's Axes: X, Y and Z cylinders of `length` and `radius` at `reference_frame`.
pub class AxesDisplay extends Display {
    var _batch: Batch?

    #: An axes display.
    pub fn init(self, name: str = "Axes", props: dict[str, any] = {}) {
        self._batch = null
        super.init("Axes", name, props)
    }

    #: Axes defaults.
    pub fn defaults(self) -> dict[str, any] {
        return {"reference_frame": "", "length": 1.0, "radius": 0.1, "alpha": 1.0}
    }

    #: Create the cylinder batch.
    pub fn setup(self) -> void {
        let c = self.context()
        self._batch = Batch(
            c.scene,
            c.shapes.cylinder,
            Material([1.0, 1.0, 1.0, 1.0], roughness: 0.6),
            3
        )
        self.set_status("Topic", OK, "no topic needed")
    }

    #: Place the axes at the reference frame.
    pub fn update(self) -> void {
        let b = self._batch
        if b is null { return }
        let c = self.context()
        b.clear()
        let frame = str(self.props["reference_frame"])
        try {
            let m = c.frame_matrix(frame)
            push_axes(b, m, self.fprop("length"), self.fprop("radius"))
            self.clear_status("Transform")
            let o = apply(m, 0.0, 0.0, 0.0)
            c.pickable(Pickable(self.name, if frame.len() > 0 {
                frame
            } else {
                c.fixed_frame
            }, o, self.fprop("length"), {"frame": if frame.len() > 0 {
                frame
            } else {
                c.fixed_frame
            }}))
        } catch e: TransformException {
            self.set_status("Transform", ERROR, e.message)
        }
        b.commit()
    }

    #: Show or hide the axes.
    pub fn show(self, visible: bool) -> void {
        let b = self._batch
        if b is not null { b.show(visible) }
    }

    #: Apply new properties.
    pub fn reconfigure(self) -> void { }

    #: Remove the axes.
    pub fn free(self) -> void {
        let b = self._batch
        if b is not null { b.free() }
        self._batch = null
    }
}

#: RViz's TF: every frame in the buffer as axes, its name, and an arrow to its parent.
pub class TFDisplay extends Display {
    var _axes: Batch?
    var _shafts: Batch?
    var _heads: Batch?
    pub var frames: list[str]

    #: A TF display.
    pub fn init(self, name: str = "TF", props: dict[str, any] = {}) {
        self._axes = null
        self._shafts = null
        self._heads = null
        self.frames = []
        super.init("TF", name, props)
    }

    #: TF defaults.
    pub fn defaults(self) -> dict[str, any] {
        return {
            "show_names": true,
            "show_axes": true,
            "show_arrows": true,
            "marker_scale": 1.0,
            "frame_timeout": 15.0,
        }
    }

    #: Create the batches.
    pub fn setup(self) -> void {
        let c = self.context()
        let lit = Material([1.0, 1.0, 1.0, 1.0], roughness: 0.6, cast_shadows: false)
        self._axes = Batch(c.scene, c.shapes.cylinder, lit, 32)
        self._shafts = Batch(c.scene, c.shapes.cylinder, lit, 16)
        self._heads = Batch(c.scene, c.shapes.cone, lit, 16)
    }

    #: Draw every frame.
    pub fn update(self) -> void {
        let axes = self._axes
        let shafts = self._shafts
        let heads = self._heads
        if axes is null or shafts is null or heads is null { return }
        let c = self.context()
        axes.clear()
        shafts.clear()
        heads.clear()
        let scale = self.fprop("marker_scale")
        let names = c.tf.frame_names()
        self.frames = names
        if names.len() == 0 {
            self.set_status("Frames", WARN, "no tf data received")
        } elif not c.tf.frame_exists(c.fixed_frame) {
            self.set_status("Frames", ERROR, f"Fixed frame [{c.fixed_frame}] does not exist")
        } else {
            self.set_status("Frames", OK, f"{names.len()} frames")
        }
        var poses: dict[str, list[float]] = {}
        for f in names {
            try {
                poses[f] = c.frame_matrix(f)
            } catch e: TransformException {
                continue
            }
        }
        for (f, m) in poses.items() {
            let o = apply(m, 0.0, 0.0, 0.0)
            if self.props["show_axes"] { push_axes(axes, m, 0.2 * scale, 0.01 * scale) }
            if self.props["show_names"] { c.label(Label(o[0], o[1], o[2], f, 0xFFFFFFFF, 1)) }
            c.pickable(
                Pickable(
                    self.name,
                    f,
                    o,
                    0.1 * scale,
                    {"frame": f, "position": f"{o[0]:.3f}, {o[1]:.3f}, {o[2]:.3f}"}
                )
            )
            if self.props["show_arrows"] {
                let parent = c.tf.parent_of(f)
                if parent is not null and poses.has(parent) {
                    let p = apply(poses[parent], 0.0, 0.0, 0.0)
                    _push_arrow(shafts, heads, o, p, 0.01 * scale, 0.04 * scale, 0.08 * scale)
                }
            }
        }
        axes.commit()
        shafts.commit()
        heads.commit()
    }

    #: Show or hide everything.
    pub fn show(self, visible: bool) -> void {
        for b in [self._axes, self._shafts, self._heads] {
            if b is not null { b.show(visible) }
        }
    }

    #: Apply new properties.
    pub fn reconfigure(self) -> void { }

    #: Remove the batches.
    pub fn free(self) -> void {
        for b in [self._axes, self._shafts, self._heads] {
            if b is not null { b.free() }
        }
        self._axes = null
        self._shafts = null
        self._heads = null
    }
}

fn _push_arrow(
    shafts: Batch,
    heads: Batch,
    a: list[float],
    b: list[float],
    radius: float,
    head_radius: float,
    head_length: float
) -> void {
    let dx = b[0] - a[0]
    let dy = b[1] - a[1]
    let dz = b[2] - a[2]
    let length = (dx * dx + dy * dy + dz * dz) ** 0.5
    if length < 1e-6 { return }
    let hl = min(head_length, length * 0.5)
    let k = (length - hl) / length
    let sm = segment_matrix(
        a[0],
        a[1],
        a[2],
        a[0] + dx * k,
        a[1] + dy * k,
        a[2] + dz * k,
        radius * 2.0
    )
    if sm is not null { shafts.push(sm, 1.0, 1.0, 0.0, 1.0) }
    let hx = dx / length * hl
    let hy = dy / length * hl
    let hz = dz / length * hl
    heads.push(
        along_matrix(
            a[0] + dx * k,
            a[1] + dy * k,
            a[2] + dz * k,
            hx,
            hy,
            hz,
            head_radius * 2.0,
            head_radius * 2.0
        ),
        1.0,
        0.0,
        1.0,
        1.0
    )
}
