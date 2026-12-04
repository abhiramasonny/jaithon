#: Mirror a `World`'s geoms into a std.render `Scene`: one node per visual geom (instanced batches for runs of
#: identical primitives on consecutive bodies), posed from `geom_xpos`/`geom_xmat`, segmented by body.
from std.gpu.launch import CPU, GPU, U32, array
from std.linalg import mat44
from std.render import Material, Mesh, Node, Scene, Texture, box, capsule, cylinder, encode_rgba, plane
from std.render import sphere
from std.render.data import MeshData
from .phys.multibody import GEOM_BOX, GEOM_CAPSULE, GEOM_CYLINDER, GEOM_ELLIPSOID, GEOM_HFIELD, GEOM_MESH
from .phys.multibody import GEOM_PLANE, GEOM_SPHERE, GEOM_TRIMESH, Model
from .phys.world import World

#: Smallest run of identical geoms drawn as one instanced node.
pub const INSTANCE_MIN: int = 8

#: Side of an infinite (size 0) plane, in meters.
pub const PLANE_EXTENT: float = 200.0

#: Whether geom `g` is visual only (no contacts), as MJCF's `contype=0 conaffinity=0` visual classes are.
pub fn is_visual(m: Model, g: int) -> bool {
    return m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0
}

#: The geoms to draw: a body's visual geoms when it has any, otherwise its collision geoms; planes always;
#: fully transparent geoms and height fields never.
pub fn render_geoms(m: Model) -> list[int] {
    let has_visual: list[bool] = [false] * m.nbody
    for g in 0..m.ngeom {
        if is_visual(m, g) { has_visual[m.geom_bodyid[g]] = true }
    }
    var out: list[int] = []
    for g in 0..m.ngeom {
        let t = m.geom_type[g]
        if t == GEOM_HFIELD or m.geom_rgba[4 * g + 3] <= 0.0 { continue }
        if t == GEOM_PLANE or is_visual(m, g) or not has_visual[m.geom_bodyid[g]] { out.push(g) }
    }
    return out
}

#: The segmentation instance id of body `b`: `b + 1`, so 0 stays the background.
pub fn body_instance_id(b: int) -> int { return b + 1 }

#: The body an instance id from a segmentation image belongs to, or -1 for the background.
pub fn instance_body(id: int) -> int { return id - 1 }

@compile
fn _unweld(
    vert: list[float],
    face: list[int],
    vadr: int,
    fadr: int,
    nf: int,
    nv: int,
    pos: list[float],
    nrm: list[float],
    idx: list[int]
) -> void {
    let fn_: list[float] = [0.0] * (3 * nf)
    let acc: list[float] = [0.0] * (3 * nv)
    for f in 0..nf {
        let ia = face[3 * (fadr + f)]
        let ib = face[3 * (fadr + f) + 1]
        let ic = face[3 * (fadr + f) + 2]
        let a = 3 * (vadr + ia)
        let b = 3 * (vadr + ib)
        let c = 3 * (vadr + ic)
        let ux = vert[b] - vert[a]
        let uy = vert[b + 1] - vert[a + 1]
        let uz = vert[b + 2] - vert[a + 2]
        let vx = vert[c] - vert[a]
        let vy = vert[c + 1] - vert[a + 1]
        let vz = vert[c + 2] - vert[a + 2]
        let nx = uy * vz - uz * vy
        let ny = uz * vx - ux * vz
        let nz = ux * vy - uy * vx
        for i in [ia, ib, ic] {
            acc[3 * i] += nx
            acc[3 * i + 1] += ny
            acc[3 * i + 2] += nz
        }
        let len = (nx * nx + ny * ny + nz * nz) ** 0.5
        if len > 0.0 {
            fn_[3 * f] = nx / len
            fn_[3 * f + 1] = ny / len
            fn_[3 * f + 2] = nz / len
        }
    }
    for f in 0..nf {
        let o = 9 * f
        for v in 0..3 {
            let i = face[3 * (fadr + f) + v]
            let p = 3 * (vadr + i)
            for k in 0..3 { pos[o + 3 * v + k] = vert[p + k] }
            let sx = acc[3 * i]
            let sy = acc[3 * i + 1]
            let sz = acc[3 * i + 2]
            let sl = (sx * sx + sy * sy + sz * sz) ** 0.5
            var nx = fn_[3 * f]
            var ny = fn_[3 * f + 1]
            var nz = fn_[3 * f + 2]
            if sl > 0.0 and (sx * nx + sy * ny + sz * nz) / sl > 0.8 {
                nx = sx / sl
                ny = sy / sl
                nz = sz / sl
            }
            nrm[o + 3 * v] = nx
            nrm[o + 3 * v + 1] = ny
            nrm[o + 3 * v + 2] = nz
            idx[3 * f + v] = 3 * f + v
        }
    }
}

@compile
fn _fill_matrices(
    geoms: list[int],
    first: int,
    count: int,
    sx: float,
    sy: float,
    sz: float,
    xpos: list[float],
    xmat: list[float],
    out: list[float]
) -> void {
    for i in 0..count {
        let g = geoms[first + i]
        let o = 16 * i
        for r in 0..3 {
            out[o + 4 * r] = xmat[9 * g + 3 * r] * sx
            out[o + 4 * r + 1] = xmat[9 * g + 3 * r + 1] * sy
            out[o + 4 * r + 2] = xmat[9 * g + 3 * r + 2] * sz
            out[o + 4 * r + 3] = xpos[3 * g + r]
        }
        out[o + 12] = 0.0
        out[o + 13] = 0.0
        out[o + 14] = 0.0
        out[o + 15] = 1.0
    }
}

fn _mesh_data(m: Model, id: int) -> MeshData {
    let nf = m.mesh_facenum[id]
    let pos: list[float] = [0.0] * (9 * nf)
    let nrm: list[float] = [0.0] * (9 * nf)
    let idx: list[int] = [0] * (3 * nf)
    _unweld(m.mesh_vert, m.mesh_face, m.mesh_vertadr[id], m.mesh_faceadr[id], nf, m.mesh_vertnum[id], pos, nrm, idx)
    return MeshData(pos, idx, nrm)
}

fn _checker(size: int, light: int, dark: int) -> Texture {
    let px = array(U32, size * size, device: CPU)
    let half = size // 2
    for v in 0..size {
        for u in 0..size {
            px[v * size + u] = if (u < half) == (v < half) { light } else { dark }
        }
    }
    return Texture(encode_rgba(px, size, size))
}

#: The render scene of one world: `nodes[i]` draws geom `geoms[i]` (null when it is part of an instanced batch).
pub class SceneSync {
    pub let world: World
    pub let scene: Scene
    pub var geoms: list[int]
    pub var nodes: list[Node?]
    pub var batches: list[Node]
    pub var batch_geoms: list[int]
    pub var batch_start: list[int]
    pub var batch_count: list[int]
    pub var batch_scale: list[float]
    var _batch_arrays: list[any]
    var _meshes: dict[str, Mesh]
    var _scales: list[float]
    var _m16: list[float]

    #: Upload every drawn geom of `world` into a new scene (or `scene`) and place it at the current state.
    pub fn init(self, world: World, scene: Scene? = null) {
        self.world = world
        self.scene = scene ?? Scene()
        self.geoms = []
        self.nodes = []
        self.batches = []
        self.batch_geoms = []
        self.batch_start = []
        self.batch_count = []
        self.batch_scale = []
        self._batch_arrays = []
        self._meshes = {}
        self._scales = []
        self._m16 = [0.0] * 16
        self._build()
        world.sync()
        self.update()
    }

    fn _key(self, g: int) -> str {
        let m = self.world.model
        let s = m.geom_size
        let c = m.geom_rgba
        return f"{m.geom_type[g]}|{s[3 * g]}|{s[3 * g + 1]}|{s[3 * g + 2]}|{m.geom_dataid[g]}|{c[4 * g]}|{c[4 * g + 1]}|{c[4 * g + 2]}|{c[4 * g + 3]}"
    }

    fn _mesh(self, key: str, make: fn() -> MeshData) -> Mesh {
        let have = self._meshes.get(key)
        if have is not null { return have }
        let m = Mesh(make())
        self._meshes[key] = m
        return m
    }

    fn _geom_mesh(self, g: int) -> (Mesh, list[float]) {
        let m = self.world.model
        let t = m.geom_type[g]
        let s0 = m.geom_size[3 * g]
        let s1 = m.geom_size[3 * g + 1]
        let s2 = m.geom_size[3 * g + 2]
        if t == GEOM_SPHERE { return (self._mesh("sphere", || sphere(1.0, 32, 16)), [s0, s0, s0]) }
        if t == GEOM_ELLIPSOID {
            return (self._mesh("sphere", || sphere(1.0, 32, 16)), [s0, s1, s2])
        }
        if t == GEOM_BOX { return (self._mesh("box", || box(2.0, 2.0, 2.0)), [s0, s1, s2]) }
        if t == GEOM_CYLINDER {
            return (self._mesh("cylinder", || cylinder(1.0, 2.0, 32)), [s0, s0, s1])
        }
        if t == GEOM_CAPSULE {
            return (self._mesh(f"capsule|{s0}|{s1}", || capsule(s0, 2.0 * s1)), [1.0, 1.0, 1.0])
        }
        if t == GEOM_PLANE {
            let sx = if s0 > 0.0 { 2.0 * s0 } else { PLANE_EXTENT }
            let sy = if s1 > 0.0 { 2.0 * s1 } else { PLANE_EXTENT }
            return (self._mesh(f"plane|{sx}|{sy}", || plane(sx, sy, 1.0)), [1.0, 1.0, 1.0])
        }
        let id = m.geom_dataid[g]
        return (self._mesh(f"mesh|{id}", || _mesh_data(m, id)), [1.0, 1.0, 1.0])
    }

    fn _material(self, g: int) -> Material {
        let c = self.world.model.geom_rgba
        let rgba: list[float] = [c[4 * g], c[4 * g + 1], c[4 * g + 2], c[4 * g + 3]]
        if self.world.model.geom_type[g] == GEOM_PLANE {
            let tex = _checker(64, 0xFFC8C8C8, 0xFF8C8C8C)
            return Material(rgba, 0.0, 0.9, texture: tex)
        }
        return Material(rgba, 0.0, 0.55)
    }

    fn _build(self) -> void {
        let m = self.world.model
        let drawn = render_geoms(m)
        var used: list[bool] = [false] * m.ngeom
        var k = 0
        while k < drawn.len() {
            let g = drawn[k]
            let t = m.geom_type[g]
            var run = 1
            if t == GEOM_SPHERE or t == GEOM_BOX or t == GEOM_CYLINDER or t == GEOM_ELLIPSOID {
                let key = self._key(g)
                while k + run < drawn.len() {
                    let h = drawn[k + run]
                    if self._key(h) != key or m.geom_bodyid[h] != m.geom_bodyid[g] + run { break }
                    run += 1
                }
            }
            if run >= INSTANCE_MIN {
                self._add_batch(drawn, k, run)
                for i in 0..run { used[drawn[k + i]] = true }
                k += run
                continue
            }
            k += 1
        }
        for g in drawn {
            self.geoms.push(g)
            if used[g] {
                self.nodes.push(null)
                for _r in 0..3 { self._scales.push(1.0) }
                continue
            }
            let (mesh, scale) = self._geom_mesh(g)
            let n = self.scene.add(mesh, self._material(g))
            let b = m.geom_bodyid[g]
            n.set_ids(body_instance_id(b), body_instance_id(m.body_rootid[b]))
            self.nodes.push(n)
            self._scales.extend(scale)
        }
    }

    fn _add_batch(self, drawn: list[int], first: int, count: int) -> void {
        let m = self.world.model
        let g = drawn[first]
        let (mesh, scale) = self._geom_mesh(g)
        let arr = array(mat44, count, device: GPU)
        let n = self.scene.add_instances(mesh, arr, self._material(g))
        n.set_ids(
            body_instance_id(m.geom_bodyid[g]),
            body_instance_id(m.body_rootid[m.geom_bodyid[g]]),
            per_instance: true
        )
        self.batches.push(n)
        self.batch_start.push(self.batch_geoms.len())
        self.batch_count.push(count)
        self.batch_scale.extend(scale)
        for i in 0..count { self.batch_geoms.push(drawn[first + i]) }
        self._batch_arrays.push(arr)
    }

    #: Move every node to the world's current geom frames (call `world.sync()` first after stepping).
    pub fn update(self) -> void {
        let w = self.world
        let gp = w.geom_xpos
        let gm = w.geom_xmat
        let m16 = self._m16
        for (i, maybe) in self.nodes.enumerate() {
            if maybe is null { continue }
            let n = maybe ?? (throw ValueError("unreachable"))
            let g = self.geoms[i]
            let sx = self._scales[3 * i]
            let sy = self._scales[3 * i + 1]
            let sz = self._scales[3 * i + 2]
            for r in 0..3 {
                m16[4 * r] = gm[9 * g + 3 * r] * sx
                m16[4 * r + 1] = gm[9 * g + 3 * r + 1] * sy
                m16[4 * r + 2] = gm[9 * g + 3 * r + 2] * sz
                m16[4 * r + 3] = gp[3 * g + r]
            }
            m16[15] = 1.0
            n.set_matrix(m16)
        }
        for (bi, arr) in self._batch_arrays.enumerate() {
            arr.sync()
            _fill_matrices(
                self.batch_geoms,
                self.batch_start[bi],
                self.batch_count[bi],
                self.batch_scale[3 * bi],
                self.batch_scale[3 * bi + 1],
                self.batch_scale[3 * bi + 2],
                gp,
                gm,
                arr._storage()
            )
        }
    }

    #: Release the scene.
    pub fn free(self) -> void { self.scene.free() }
}
