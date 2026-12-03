#: Row-major 4x4 matrix helpers (16-float lists, f64) and the GPU batches jaiviz draws with: instanced
#: shapes with per-instance colors, and point sets read in place from `std.gpu` arrays.
from std.gpu.launch import F32, GPU, array
from std.linalg import mat44, vec4
from std.render import Material, Mesh, MeshData, Node, Scene, box, cone, cylinder, sphere
import std.math

#: The identity matrix.
pub fn identity() -> list[float] {
    return [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]
}

#: The matrix of a translation `(px, py, pz)`, a unit quaternion `(qx, qy, qz, qw)` and a per-axis scale.
pub fn pose_matrix(
    px: float,
    py: float,
    pz: float,
    qx: float,
    qy: float,
    qz: float,
    qw: float,
    sx: float = 1.0,
    sy: float = 1.0,
    sz: float = 1.0
) -> list[float] {
    var n = qx * qx + qy * qy + qz * qz + qw * qw
    var x = qx
    var y = qy
    var z = qz
    var w = qw
    if n < 1e-12 {
        x = 0.0
        y = 0.0
        z = 0.0
        w = 1.0
    } elif math.fabs(n - 1.0) > 1e-9 {
        let k = 1.0 / math.sqrt(n)
        x *= k
        y *= k
        z *= k
        w *= k
    }
    return [
        (1.0 - 2.0 * (y * y + z * z)) * sx,
        2.0 * (x * y - z * w) * sy,
        2.0 * (x * z + y * w) * sz,
        px,
        2.0 * (x * y + z * w) * sx,
        (1.0 - 2.0 * (x * x + z * z)) * sy,
        2.0 * (y * z - x * w) * sz,
        py,
        2.0 * (x * z - y * w) * sx,
        2.0 * (y * z + x * w) * sy,
        (1.0 - 2.0 * (x * x + y * y)) * sz,
        pz,
        0.0,
        0.0,
        0.0,
        1.0,
    ]
}

#: The matrix of a `geometry_msgs/Pose`, scaled per axis.
pub fn msg_pose_matrix(
    pose: any,
    sx: float = 1.0,
    sy: float = 1.0,
    sz: float = 1.0
) -> list[float] {
    let p = pose.position
    let q = pose.orientation
    return pose_matrix(p.x, p.y, p.z, q.x, q.y, q.z, q.w, sx, sy, sz)
}

#: The matrix of a `geometry_msgs/Transform`.
pub fn msg_transform_matrix(t: any) -> list[float] {
    let p = t.translation
    let q = t.rotation
    return pose_matrix(p.x, p.y, p.z, q.x, q.y, q.z, q.w)
}

#: The product `a * b`.
pub fn mul(a: list[float], b: list[float]) -> list[float] {
    var out: list[float] = [0.0] * 16
    for r in 0..4 {
        let a0 = a[r * 4]
        let a1 = a[r * 4 + 1]
        let a2 = a[r * 4 + 2]
        let a3 = a[r * 4 + 3]
        for c in 0..4 {
            out[r * 4 + c] = a0 * b[c] + a1 * b[4 + c] + a2 * b[8 + c] + a3 * b[12 + c]
        }
    }
    return out
}

#: `m` applied to the point `(x, y, z)`.
pub fn apply(m: list[float], x: float, y: float, z: float) -> list[float] {
    return [
        m[0] * x + m[1] * y + m[2] * z + m[3],
        m[4] * x + m[5] * y + m[6] * z + m[7],
        m[8] * x + m[9] * y + m[10] * z + m[11],
    ]
}

#: `m` applied to the direction `(x, y, z)` (no translation).
pub fn apply_dir(m: list[float], x: float, y: float, z: float) -> list[float] {
    return [
        m[0] * x + m[1] * y + m[2] * z,
        m[4] * x + m[5] * y + m[6] * z,
        m[8] * x + m[9] * y + m[10] * z,
    ]
}

#: The inverse of a rigid transform (rotation and translation only).
pub fn invert_rigid(m: list[float]) -> list[float] {
    let tx = m[3]
    let ty = m[7]
    let tz = m[11]
    return [
        m[0],
        m[4],
        m[8],
        -(m[0] * tx + m[4] * ty + m[8] * tz),
        m[1],
        m[5],
        m[9],
        -(m[1] * tx + m[5] * ty + m[9] * tz),
        m[2],
        m[6],
        m[10],
        -(m[2] * tx + m[6] * ty + m[10] * tz),
        0.0,
        0.0,
        0.0,
        1.0,
    ]
}

#: The matrix that maps a unit shape along Z (centered, length 1) onto the segment from `a` to `b`
#: with thickness `width`; null for a zero-length segment.
pub fn segment_matrix(
    ax: float,
    ay: float,
    az: float,
    bx: float,
    by: float,
    bz: float,
    width: float
) -> list[float]? {
    let dx = bx - ax
    let dy = by - ay
    let dz = bz - az
    let length = math.sqrt(dx * dx + dy * dy + dz * dz)
    if length < 1e-9 { return null }
    return along_matrix(ax + dx / 2.0, ay + dy / 2.0, az + dz / 2.0, dx, dy, dz, width, width)
}

#: The matrix placing a unit Z-axis shape at `(cx, cy, cz)` with its Z axis set to `(dx, dy, dz)` (length
#: included) and its X and Y axes perpendicular, scaled by `wx` and `wy`.
pub fn along_matrix(
    cx: float,
    cy: float,
    cz: float,
    dx: float,
    dy: float,
    dz: float,
    wx: float,
    wy: float
) -> list[float] {
    let length = math.sqrt(dx * dx + dy * dy + dz * dz)
    let zx = dx / length
    let zy = dy / length
    let zz = dz / length
    var hx = 0.0
    var hy = 0.0
    var hz = 1.0
    if math.fabs(zz) > 0.9 {
        hx = 1.0
        hz = 0.0
    }
    var ux = hy * zz - hz * zy
    var uy = hz * zx - hx * zz
    var uz = hx * zy - hy * zx
    let ul = math.sqrt(ux * ux + uy * uy + uz * uz)
    ux /= ul
    uy /= ul
    uz /= ul
    let vx = zy * uz - zz * uy
    let vy = zz * ux - zx * uz
    let vz = zx * uy - zy * ux
    return [
        ux * wx,
        vx * wy,
        dx,
        cx,
        uy * wx,
        vy * wy,
        dy,
        cy,
        uz * wx,
        vz * wy,
        dz,
        cz,
        0.0,
        0.0,
        0.0,
        1.0,
    ]
}

#: The rotation (as a unit quaternion `[x, y, z, w]`) about Z by `yaw` radians.
pub fn yaw_quat(yaw: float) -> list[float] {
    return [0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)]
}

#: The unit meshes every display shares: a box, a sphere and a cylinder of size 1 centered at the
#: origin (the cylinder along Z), a cone along +Z from its base at the origin, and a flat square.
pub class Shapes {
    pub let box: Mesh
    pub let sphere: Mesh
    pub let cylinder: Mesh
    pub let cone: Mesh
    pub let ring: Mesh

    #: Upload the unit meshes.
    pub fn init(self) {
        self.box = Mesh(box(1.0, 1.0, 1.0))
        self.sphere = Mesh(sphere(0.5, 20, 10))
        self.cylinder = Mesh(cylinder(0.5, 1.0, 20))
        self.cone = Mesh(cone(0.5, 1.0, 20))
        self.ring = Mesh(torus(0.5, 0.04, 48, 8))
    }
}

#: A torus around Z with major radius `radius` and tube radius `tube`.
pub fn torus(radius: float, tube: float, segments: int, sides: int) -> MeshData {
    var pos: list[float] = []
    var nrm: list[float] = []
    var idx: list[int] = []
    for i in 0..=segments {
        let a = 2.0 * math.PI * i / segments
        let ca = math.cos(a)
        let sa = math.sin(a)
        for k in 0..=sides {
            let b = 2.0 * math.PI * k / sides
            let cb = math.cos(b)
            let sb = math.sin(b)
            pos.extend([(radius + tube * cb) * ca, (radius + tube * cb) * sa, tube * sb])
            nrm.extend([cb * ca, cb * sa, sb])
        }
    }
    let row = sides + 1
    for i in 0..segments {
        for k in 0..sides {
            let a = i * row + k
            idx.extend([a, a + row, a + 1, a + 1, a + row, a + row + 1])
        }
    }
    return MeshData(pos, idx, nrm)
}

#: Instances of one mesh drawn in one call: a matrix and an RGBA color per instance, written straight
#: into the GPU arrays the vertex shader reads, under one node whose matrix places the whole batch.
#:
#: ```
#: let b = Batch(scene, Mesh(box()), Material())
#: b.push(identity(), 1.0, 0.0, 0.0, 1.0)
#: b.commit()
#: ```
pub class Batch {
    pub let scene: Scene
    pub let mesh: Mesh
    pub var node: Node
    pub var count: int
    pub var capacity: int
    pub var visible: bool
    var _mats: array[any]
    var _cols: array[any]
    var _m: list[any]
    var _c: list[any]
    var _shown: int
    var _arrays_changed: bool
    var _retired: list[array[any]]

    #: An empty batch of `mesh` in `scene`; `material`'s base color multiplies each instance color.
    pub fn init(self, scene: Scene, mesh: Mesh, material: Material, capacity: int = 16) {
        self.scene = scene
        self.mesh = mesh
        self.count = 0
        self.capacity = max(capacity, 1)
        self.visible = true
        self._mats = array(mat44, self.capacity, device: GPU)
        self._cols = array(vec4, self.capacity, device: GPU)
        self._m = self._mats._storage()
        self._c = self._cols._storage()
        self.node = scene.add_instances(mesh, self._mats, material, self._cols)
        self._shown = -1
        self._arrays_changed = false
        self._retired = []
        self.node.set_visible(false)
    }

    #: Forget every instance (the GPU keeps drawing the old ones until `commit`).
    pub fn clear(self) -> void { self.count = 0 }

    fn _grow(self) -> void {
        let cap = self.capacity * 2
        let mats = array(mat44, cap, device: GPU)
        let cols = array(vec4, cap, device: GPU)
        let nm = mats._storage()
        let nc = cols._storage()
        for i in 0..self.count * 16 { nm[i] = self._m[i] }
        for i in 0..self.count * 4 { nc[i] = self._c[i] }
        self._mats = mats
        self._cols = cols
        self._m = nm
        self._c = nc
        self.capacity = cap
        self._arrays_changed = true
        self._retired.push(mats)
        self._retired.push(cols)
    }

    #: Append an instance at matrix `m` (16 floats, row-major) with color `(r, g, b, a)`.
    pub fn push(self, m: list[float], r: float, g: float, b: float, a: float) -> void {
        if self.count >= self.capacity { self._grow() }
        let at = self.count * 16
        let mm = self._m
        for k in 0..16 { mm[at + k] = m[k] }
        let c = self.count * 4
        let cc = self._c
        cc[c] = r
        cc[c + 1] = g
        cc[c + 2] = b
        cc[c + 3] = a
        self.count += 1
    }

    #: Make the GPU draw the instances pushed since `clear`.
    pub fn commit(self) -> void {
        if self.count != self._shown or self._arrays_changed {
            self.scene.set_instance_count(self.node, self._mats, self.count, self._cols)
            self._shown = self.count
            self._arrays_changed = false
        }
        self.node.set_visible(self.visible and self.count > 0)
    }

    #: Place the whole batch by `m`.
    pub fn place(self, m: list[float]) -> void { self.node.set_matrix(m) }

    #: Show or hide the batch.
    pub fn show(self, visible: bool) -> void {
        self.visible = visible
        self.node.set_visible(visible and self.count > 0)
    }

    #: The matrix and color of instance `i`, as `(m, [r, g, b, a])`.
    pub fn instance(self, i: int) -> tuple[list[float], list[float]] {
        let m = [self._m[i * 16 + k] for k in 0..16]
        let c = [self._c[i * 4 + k] for k in 0..4]
        return (m, c)
    }

    #: Remove the batch from the scene.
    pub fn free(self) -> void { self.node.remove() }
}

#: A point cloud node drawn from a GPU array of `stride` floats per point, with an optional array
#: of RGBA colors; the arrays grow on demand and are swapped round-robin so the GPU never reads an
#: array the CPU is rewriting.
pub class PointSet {
    pub let scene: Scene
    pub var node: Node
    pub var count: int
    pub var stride: int
    pub var visible: bool
    var _ring: list[array[any]]
    var _colors: list[array[any]]
    var _slot: int
    var _material: Material

    #: An empty set in `scene` with `stride` floats per point and `material` (its `point_size` in pixels).
    pub fn init(self, scene: Scene, material: Material, stride: int = 4, ring: int = 4) {
        self.scene = scene
        self.stride = stride
        self.count = 0
        self.visible = true
        self._material = material
        self._ring = []
        self._colors = []
        for _k in 0..ring {
            self._ring.push(array(F32, 16 * stride, device: GPU))
            self._colors.push(array(vec4, 16, device: GPU))
        }
        self._slot = 0
        self.node = scene.add_points(self._ring[0], material, self._colors[0], stride: stride)
        self.node.set_visible(false)
    }

    #: The next free pair `(points, colors)` holding at least `n` points; fill it, then `show_points`.
    pub fn next_arrays(self, n: int) -> tuple[array[any], array[any]] {
        self._slot = (self._slot + 1) % self._ring.len()
        if self._ring[self._slot].len() < n * self.stride {
            let cap = max(n, 16)
            self._ring[self._slot] = array(F32, cap * self.stride, device: GPU)
            self._colors[self._slot] = array(vec4, cap, device: GPU)
        }
        return (self._ring[self._slot], self._colors[self._slot])
    }

    #: Change the floats per point (the arrays are reallocated on the next `next_arrays`).
    pub fn set_stride(self, stride: int) -> void {
        self.stride = stride
        for k in 0..self._ring.len() { self._ring[k] = array(F32, 16 * stride, device: GPU) }
    }

    #: Draw the first `n` points of the arrays `next_arrays` returned last.
    pub fn show_points(self, n: int, colored: bool = true) -> void {
        self.count = n
        let pts = self._ring[self._slot]
        let cols = self._colors[self._slot]
        let cs = if colored { cols._storage() } else { null }
        __prim__.render_node_points(self.scene.handle, self.node.index, pts._storage(), n, self.stride, cs, if colored {
            4
        } else {
            0
        })
        self.node.set_visible(self.visible and n > 0)
    }

    #: Place the points by `m`.
    pub fn place(self, m: list[float]) -> void { self.node.set_matrix(m) }

    #: Change the point size in pixels and the base color.
    pub fn set_style(self, size: float, color: list[float]) -> void {
        self._material = Material(color, unlit: true, point_size: size)
        self.node.set_material(self._material)
    }

    #: Show or hide the points.
    pub fn show(self, visible: bool) -> void {
        self.visible = visible
        self.node.set_visible(visible and self.count > 0)
    }

    #: Remove the node.
    pub fn free(self) -> void { self.node.remove() }
}
