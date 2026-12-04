#: Mirror a `World`'s geoms into a std.render `Scene`: visual meshes loaded from their files (normals, uvs and
#: per-part materials kept), MJCF/SDF materials and textures as PBR materials, instanced runs of primitives,
#: all posed from `geom_xpos`/`geom_xmat` (optionally under a root offset), segmented by body.
from std.gpu.launch import CPU, GPU, U32, array
from std.linalg import mat44
from std.render import Material, Mesh, ModelData, Node, Scene, Texture, box, capsule, cylinder, encode_rgba
from std.render import PointLight, SpotLight, load_model, mul16, plane, sphere
from std.linalg import vec3
from std.render.data import MeshData
from .looks import TextureCache, linear_rgba, material_of
from .phys.appearance import MaterialSpec
from .hfield_mesh import hfield_mesh_data
from .phys.multibody import GEOM_BOX, GEOM_CAPSULE, GEOM_CYLINDER, GEOM_ELLIPSOID, GEOM_HFIELD, GEOM_MESH
from .phys.multibody import GEOM_PLANE, GEOM_SPHERE, GEOM_TRIMESH, Model
from .phys.world import World

#: Smallest run of identical geoms drawn as one instanced node.
pub const INSTANCE_MIN: int = 8

#: Side of an infinite (size 0) plane, in meters.
pub const PLANE_EXTENT: float = 200.0

#: Geom groups MuJoCo shows by default are below this one (menagerie puts collision geoms in group 3).
pub const HIDDEN_GROUP: int = 3

#: Whether geom `g` is visual only (no contacts), as MJCF's `contype=0 conaffinity=0` visual classes are.
pub fn is_visual(m: Model, g: int) -> bool {
    return m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0
}

#: The geoms to draw: a body's visual geoms when it has any, otherwise its collision geoms; geoms in groups 3 and
#: up only when their body has nothing else to show; planes and height fields always; fully transparent geoms never.
pub fn render_geoms(m: Model) -> list[int] {
    let has_visual: list[bool] = [false] * m.nbody
    let has_shown: list[bool] = [false] * m.nbody
    for g in 0..m.ngeom {
        if is_visual(m, g) { has_visual[m.geom_bodyid[g]] = true }
        if m.geom_group[g] < HIDDEN_GROUP { has_shown[m.geom_bodyid[g]] = true }
    }
    var out: list[int] = []
    for g in 0..m.ngeom {
        let t = m.geom_type[g]
        let b = m.geom_bodyid[g]
        if m.geom_rgba[4 * g + 3] <= 0.0 { continue }
        let ground = t == GEOM_PLANE or t == GEOM_HFIELD
        if not ground and m.geom_group[g] >= HIDDEN_GROUP and has_shown[b] { continue }
        if ground or is_visual(m, g) or not has_visual[b] { out.push(g) }
    }
    return out
}

#: The segmentation instance id of body `b`: `b + 1`, so 0 stays the background.
pub fn body_instance_id(b: int) -> int { return b + 1 }

#: The body an instance id from a segmentation image belongs to, or -1 for the background.
pub fn instance_body(id: int) -> int { return id - 1 }

fn _rotate(q: list[float], v: list[float]) -> list[float] {
    let w = q[0]
    let x = q[1]
    let y = q[2]
    let z = q[3]
    return [
        (1.0 - 2.0 * (y * y + z * z)) * v[0] +
            2.0 * (x * y - z * w) * v[1] +
            2.0 * (x * z + y * w) * v[2],
        2.0 * (x * y + z * w) * v[0] +
            (1.0 - 2.0 * (x * x + z * z)) * v[1] +
            2.0 * (y * z - x * w) * v[2],
        2.0 * (x * z - y * w) * v[0] +
            2.0 * (y * z + x * w) * v[1] +
            (1.0 - 2.0 * (x * x + y * y)) * v[2],
    ]
}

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
    root: list[float],
    out: list[float]
) -> void {
    for i in 0..count {
        let g = geoms[first + i]
        let o = 16 * i
        for r in 0..3 {
            let a0 = root[4 * r]
            let a1 = root[4 * r + 1]
            let a2 = root[4 * r + 2]
            out[o + 4 * r] = (a0 * xmat[9 * g] + a1 * xmat[9 * g + 3] + a2 * xmat[9 * g + 6]) * sx
            out[o + 4 * r + 1] = (a0 * xmat[9 * g + 1] + a1 * xmat[9 * g + 4] + a2 * xmat[9 * g + 7]) *
                sy
            out[o + 4 * r + 2] = (a0 * xmat[9 * g + 2] + a1 * xmat[9 * g + 5] + a2 * xmat[9 * g + 8]) *
                sz
            out[o + 4 * r + 3] = a0 * xpos[3 * g] +
                a1 * xpos[3 * g + 1] +
                a2 * xpos[3 * g + 2] +
                root[4 * r + 3]
        }
        out[o + 12] = 0.0
        out[o + 13] = 0.0
        out[o + 14] = 0.0
        out[o + 15] = 1.0
    }
}

@compile
fn _part_matrices(
    n: int,
    geoms: list[int],
    local: list[float],
    xpos: list[float],
    xmat: list[float],
    root: list[float],
    out: list[float]
) -> void {
    for i in 0..n {
        let g = geoms[i]
        let o = 16 * i
        for r in 0..3 {
            let a0 = root[4 * r]
            let a1 = root[4 * r + 1]
            let a2 = root[4 * r + 2]
            let w0 = a0 * xmat[9 * g] + a1 * xmat[9 * g + 3] + a2 * xmat[9 * g + 6]
            let w1 = a0 * xmat[9 * g + 1] + a1 * xmat[9 * g + 4] + a2 * xmat[9 * g + 7]
            let w2 = a0 * xmat[9 * g + 2] + a1 * xmat[9 * g + 5] + a2 * xmat[9 * g + 8]
            let w3 = a0 * xpos[3 * g] +
                a1 * xpos[3 * g + 1] +
                a2 * xpos[3 * g + 2] +
                root[4 * r + 3]
            for c in 0..4 {
                out[o + 4 * r + c] = w0 * local[o + c] +
                    w1 * local[o + 4 + c] +
                    w2 * local[o + 8 + c] +
                    w3 * local[o + 12 + c]
            }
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
    _unweld(
        m.mesh_vert,
        m.mesh_face,
        m.mesh_vertadr[id],
        m.mesh_faceadr[id],
        nf,
        m.mesh_vertnum[id],
        pos,
        nrm,
        idx
    )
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

fn _diag16(sx: float, sy: float, sz: float) -> list[float] {
    return [sx, 0.0, 0.0, 0.0, 0.0, sy, 0.0, 0.0, 0.0, 0.0, sz, 0.0, 0.0, 0.0, 0.0, 1.0]
}

fn _scaled_uvs(data: MeshData, su: float, sv: float) -> MeshData {
    data.ensure_uvs()
    let uv: list[float] = [0.0] * data.uvs.len()
    for i in 0..uv.len() // 2 {
        uv[2 * i] = data.uvs[2 * i] * su
        uv[2 * i + 1] = data.uvs[2 * i + 1] * sv
    }
    return MeshData(data.positions, data.indices, data.normals, uv, data.primitive)
}

let _MODEL_CACHE: dict[str, ModelData?] = {}

#: The model file at `path` with its parts, materials and uvs (cached), or null when it cannot be loaded.
pub fn visual_model(path: str) -> ModelData? {
    if _MODEL_CACHE.has(path) { return _MODEL_CACHE[path] }
    var out: ModelData? = null
    try {
        out = load_model(path)
    } catch e {
        out = null
    }
    _MODEL_CACHE[path] = out
    return out
}

#: The render scene of one world: `nodes[i]` draws geom `geoms[i]` (its first part for multi-part mesh files;
#: null when it is part of an instanced batch); `part_nodes[k]` draws geom `part_geoms[k]`.
pub class SceneSync {
    pub let world: World
    pub let scene: Scene
    pub var geoms: list[int]
    pub var nodes: list[Node?]
    pub var part_nodes: list[Node]
    pub var part_geoms: list[int]
    pub var part_meshes: list[Mesh]
    pub var batches: list[Node]
    pub var batch_geoms: list[int]
    pub var batch_start: list[int]
    pub var batch_count: list[int]
    pub var batch_scale: list[float]
    pub var root: list[float]
    pub var textures: TextureCache
    var _batch_arrays: list[any]
    var _meshes: dict[str, Mesh]
    var _local: list[float]
    var _out: list[float]

    #: Upload every drawn geom of `world` into a new scene (or `scene`), placed under the row-major 4x4 `root`
    #: (identity by default), and pose it at the current state; `planes` false leaves out ground planes (when a
    #: render-only environment provides the ground).
    pub fn init(
        self,
        world: World,
        scene: Scene? = null,
        root: list[float]? = null,
        planes: bool = true
    ) {
        self.world = world
        self.scene = scene ?? Scene()
        self.root = root ?? _diag16(1.0, 1.0, 1.0)
        self.geoms = []
        self.nodes = []
        self.part_nodes = []
        self.part_geoms = []
        self.part_meshes = []
        self.batches = []
        self.batch_geoms = []
        self.batch_start = []
        self.batch_count = []
        self.batch_scale = []
        self.textures = TextureCache()
        self._batch_arrays = []
        self._meshes = {}
        self._local = []
        self._out = []
        self._build(planes)
        world.sync()
        self.update()
    }

    fn _key(self, g: int) -> str {
        let m = self.world.model
        let s = m.geom_size
        let c = m.geom_rgba
        return f"{m.geom_type[g]}|{s[3 * g]}|{s[3 * g + 1]}|{s[3 * g + 2]}|{m.geom_dataid[g]}|{c[4 * g]}|{c[4 * g + 1]}|{c[4 * g + 2]}|{c[4 * g + 3]}|{m.geom_materials[g]}"
    }

    fn _mesh(self, key: str, make: fn() -> MeshData) -> Mesh {
        let have = self._meshes.get(key)
        if have is not null { return have }
        let m = Mesh(make())
        self._meshes[key] = m
        return m
    }

    fn _spec(self, g: int) -> MaterialSpec? {
        let m = self.world.model
        let name = m.geom_materials[g]
        if name == "" { return null }
        return m.materials.get(name)
    }

    fn _rgba(self, g: int) -> list[float] {
        let c = self.world.model.geom_rgba
        return [c[4 * g], c[4 * g + 1], c[4 * g + 2], c[4 * g + 3]]
    }

    fn _uv_repeat(self, g: int, sx: float, sy: float) -> list[float] {
        let spec = self._spec(g)
        if spec is null { return [1.0, 1.0] }
        let s = spec ?? MaterialSpec("")
        let r = s.texrepeat
        if s.texuniform { return [r[0] * sx, r[1] * sy] }
        return [r[0], r[1]]
    }

    fn _geom_mesh(self, g: int) -> (Mesh, list[float]) {
        let m = self.world.model
        let t = m.geom_type[g]
        let s0 = m.geom_size[3 * g]
        let s1 = m.geom_size[3 * g + 1]
        let s2 = m.geom_size[3 * g + 2]
        let textured = self._spec(g) is not null
        if t == GEOM_SPHERE { return (self._mesh("sphere", || sphere(1.0, 48, 24)), [s0, s0, s0]) }
        if t == GEOM_ELLIPSOID {
            return (self._mesh("sphere", || sphere(1.0, 48, 24)), [s0, s1, s2])
        }
        if t == GEOM_BOX {
            if textured {
                let rep = self._uv_repeat(g, 2.0 * s0, 2.0 * s1)
                return (
                    self._mesh(
                        f"box|{rep}",
                        || _scaled_uvs(box(2.0, 2.0, 2.0), rep[0], rep[1])
                    ),
                    [s0, s1, s2]
                )
            }
            return (self._mesh("box", || box(2.0, 2.0, 2.0)), [s0, s1, s2])
        }
        if t == GEOM_CYLINDER {
            return (self._mesh("cylinder", || cylinder(1.0, 2.0, 48)), [s0, s0, s1])
        }
        if t == GEOM_CAPSULE {
            return (self._mesh(f"capsule|{s0}|{s1}", || capsule(s0, 2.0 * s1)), [1.0, 1.0, 1.0])
        }
        if t == GEOM_PLANE {
            let sx = if s0 > 0.0 { 2.0 * s0 } else { PLANE_EXTENT }
            let sy = if s1 > 0.0 { 2.0 * s1 } else { PLANE_EXTENT }
            let spec = self._spec(g)
            var tile = 1.0
            if spec is not null {
                let sp = spec ?? MaterialSpec("")
                let r = max(1e-6, sp.texrepeat[0])
                tile = if sp.texuniform { 1.0 / r } else { sx / r }
            }
            return (self._mesh(f"plane|{sx}|{sy}|{tile}", || plane(sx, sy, tile)), [1.0, 1.0, 1.0])
        }
        let id = m.geom_dataid[g]
        if t == GEOM_HFIELD {
            return (self._mesh(f"hfield|{id}", || hfield_mesh_data(m, id)), [1.0, 1.0, 1.0])
        }
        return (self._mesh(f"mesh|{id}", || _mesh_data(m, id)), [1.0, 1.0, 1.0])
    }

    fn _material(self, g: int) -> Material {
        let m = self.world.model
        let spec = self._spec(g)
        if spec is not null {
            return material_of(spec ?? MaterialSpec(""), m.textures, self.textures, self._rgba(g))
        }
        let rgba = linear_rgba(self._rgba(g))
        if m.geom_type[g] == GEOM_PLANE {
            let tex = _checker(64, 0xFFC8C8C8, 0xFF8C8C8C)
            return Material(self._rgba(g), 0.0, 0.9, texture: tex)
        }
        return Material(rgba, 0.0, 0.5)
    }

    fn _file_parts(self, g: int) -> list[(Mesh, Material, list[float])]? {
        let m = self.world.model
        let t = m.geom_type[g]
        if t != GEOM_MESH and t != GEOM_TRIMESH { return null }
        let id = m.geom_dataid[g]
        let file = m.mesh_files[id]
        if file == "" { return null }
        let data = visual_model(file)
        if data is null { return null }
        let model = data ?? ModelData()
        let sc = m.mesh_scales[id]
        var root = _diag16(sc[0], sc[1], sc[2])
        if model.y_up {
            root = mul16(
                root,
                [
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    -1.0,
                    0.0,
                    0.0,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                ]
            )
        }
        let spec = self._spec(g)
        var out: list[(Mesh, Material, list[float])] = []
        for (k, part) in model.parts.enumerate() {
            let mesh = self._mesh(f"file|{file}|{k}", || part.mesh)
            var mat = self._material(g)
            let pm = part.material
            let has_file_look = pm.name != "" or pm.base_color_texture is not null
            if spec is null and m.mesh_materials and has_file_look { mat = Material.from_data(pm) }
            out.push((mesh, mat, mul16(root, part.matrix)))
        }
        return out
    }

    fn _add_part(self, g: int, mesh: Mesh, mat: Material, local: list[float]) -> Node {
        let m = self.world.model
        let n = self.scene.add(mesh, mat)
        let b = m.geom_bodyid[g]
        n.set_ids(body_instance_id(b), body_instance_id(m.body_rootid[b]))
        self.part_nodes.push(n)
        self.part_geoms.push(g)
        self.part_meshes.push(mesh)
        self._local.extend(local)
        return n
    }

    fn _build(self, planes: bool) -> void {
        let m = self.world.model
        let drawn = render_geoms(m).filter(|g| planes or m.geom_type[g] != GEOM_PLANE)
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
                continue
            }
            let parts = self._file_parts(g)
            if parts is not null and (parts ?? []).len() > 0 {
                var first: Node? = null
                for (mesh, mat, local) in parts ?? [] {
                    let n = self._add_part(g, mesh, mat, local)
                    if first is null { first = n }
                }
                self.nodes.push(first)
                continue
            }
            let (mesh, scale) = self._geom_mesh(g)
            self.nodes.push(
                self._add_part(g, mesh, self._material(g), _diag16(scale[0], scale[1], scale[2]))
            )
        }
        self._out = [0.0] * self._local.len()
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

    #: The nodes drawing body `b`'s geoms.
    pub fn body_nodes(self, b: int) -> list[Node] {
        let m = self.world.model
        var out: list[Node] = []
        for (k, g) in self.part_geoms.enumerate() {
            if m.geom_bodyid[g] == b { out.push(self.part_nodes[k]) }
        }
        return out
    }

    #: Light the scene as the model file does: its first directional light (SDF `<light type="directional">`, MJCF
    #: `<light directional="true">`) becomes the sun, point and spot lights become std.render lights. Returns
    #: how many lights were applied.
    pub fn apply_model_lights(self, sun_intensity: float = 3.2) -> int {
        var count = 0
        var have_sun = false
        let sky = self.scene.sky
        for p in self.world.model.plugins {
            if (p.get("kind") ?? "") != "light" { continue }
            let attrs: dict[str, str] = p.get("attrs") ?? {}
            let kind: str = p.get("type") ?? (if (attrs.get("directional") ?? "false") == "true" {
                "directional"
            } else {
                "spot"
            })
            let q: list[float] = p.get("quat") ?? [1.0, 0.0, 0.0, 0.0]
            let raw: list[float] = (p.get("direction") ?? p.get("dir")) ?? [0.0, 0.0, -1.0]
            let d = if p.has("direction") { _rotate(q, raw) } else { raw }
            let color: list[float] = p.get("diffuse") ?? [1.0, 1.0, 1.0]
            let pos: list[float] = p.get("pos") ?? [0.0, 0.0, 0.0]
            if kind == "directional" {
                if have_sun { continue }
                have_sun = true
                sky.sun_direction = vec3(d[0], d[1], d[2]).normalized()
                sky.sun_color = [color[0], color[1], color[2]]
                sky.sun_intensity = sun_intensity
                self.scene.update_sky()
            } elif kind == "point" {
                let _i = self.scene.add_light(
                    PointLight(
                        vec3(pos[0], pos[1], pos[2]),
                        [color[0], color[1], color[2]],
                        20.0
                    )
                )
            } else {
                let _i = self.scene.add_light(
                    SpotLight(
                        vec3(pos[0], pos[1], pos[2]),
                        vec3(d[0], d[1], d[2]),
                        [color[0], color[1], color[2]],
                        20.0
                    )
                )
            }
            count += 1
        }
        return count
    }

    #: The row-major world matrix part `k` was last placed at.
    pub fn part_matrix(self, k: int) -> list[float] { return self._out[16 * k:16 * k + 16] }

    #: Move every node to the world's current geom frames (call `world.sync()` first after stepping).
    pub fn update(self) -> void {
        let w = self.world
        let gp = w.geom_xpos
        let gm = w.geom_xmat
        let n = self.part_nodes.len()
        let out = self._out
        _part_matrices(n, self.part_geoms, self._local, gp, gm, self.root, out)
        for (k, node) in self.part_nodes.enumerate() {
            node.set_matrix(out[16 * k:16 * k + 16])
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
                self.root,
                arr._storage()
            )
        }
    }

    #: Release the scene.
    pub fn free(self) -> void { self.scene.free() }
}
