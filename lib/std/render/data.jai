#: Host-side geometry and material records that loaders and shape builders produce and
#: `std.render` uploads; pure Jaithon, usable without a GPU.

#: `MeshData.primitive` for triangle lists.
pub const TRIANGLES: int = 0
#: `MeshData.primitive` for line lists: two indices per segment.
pub const LINES: int = 1

#: Triangle geometry: three floats per position and normal, two per uv, three indices per triangle.
#:
#: ```
#: let m = MeshData([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], [0, 1, 2])
#: m.vertex_count()    # 3
#: ```
pub class MeshData {
    pub var positions: list[float]
    pub var normals: list[float]
    pub var uvs: list[float]
    pub var indices: list[int]
    pub var primitive: int

    #: Geometry from flat lists; empty `normals` are filled by `compute_normals`, empty `uvs` with zeros.
    pub fn init(
        self,
        positions: list[float],
        indices: list[int],
        normals: list[float] = [],
        uvs: list[float] = [],
        primitive: int = TRIANGLES
    ) {
        self.positions = positions
        self.indices = indices
        self.normals = normals
        self.uvs = uvs
        self.primitive = primitive
    }

    #: Number of vertices.
    pub fn vertex_count(self) -> int { return self.positions.len() // 3 }

    #: Number of triangles.
    pub fn triangle_count(self) -> int { return self.indices.len() // 3 }

    #: Fill `normals` with area-weighted vertex normals when they are missing.
    pub fn ensure_normals(self) -> void {
        if self.primitive != TRIANGLES { return }
        if self.normals.len() != self.positions.len() {
            self.normals = compute_normals(self.positions, self.indices)
        }
    }

    #: Fill `uvs` with zeros when they are missing.
    pub fn ensure_uvs(self) -> void {
        let want = self.vertex_count() * 2
        if self.uvs.len() != want { self.uvs = [0.0 for _ in 0..want] }
    }

    #: The axis-aligned bounds as `(min_xyz, max_xyz)`.
    pub fn bounds(self) -> tuple[list[float], list[float]] {
        var lo = [1e30, 1e30, 1e30]
        var hi = [-1e30, -1e30, -1e30]
        let p = self.positions
        var i = 0
        while i < p.len() {
            for k in 0..3 {
                let v = p[i + k]
                if v < lo[k] { lo[k] = v }
                if v > hi[k] { hi[k] = v }
            }
            i += 3
        }
        return (lo, hi)
    }
}

#: Metallic-roughness material parameters, as glTF 2.0 defines them. Textures are encoded image bytes
#: (PNG or JPEG): base color and emissive in sRGB, the normal, metallic-roughness (G, B) and occlusion (R)
#: maps linear. `alpha_mode` is "auto", "opaque", "mask" or "blend".
pub class MaterialData {
    pub var name: str
    pub var base_color: list[float]
    pub var metallic: float
    pub var roughness: float
    pub var emissive: list[float]
    pub var base_color_texture: bytes?
    pub var normal_texture: bytes?
    pub var metallic_roughness_texture: bytes?
    pub var occlusion_texture: bytes?
    pub var emissive_texture: bytes?
    pub var normal_scale: float
    pub var occlusion_strength: float
    pub var alpha_mode: str
    pub var alpha_cutoff: float
    pub var double_sided: bool
    pub var clearcoat: float
    pub var clearcoat_roughness: float
    pub var transmission: float
    pub var ior: float

    #: A material with `base_color` RGBA in linear space.
    pub fn init(
        self,
        name: str = "",
        base_color: list[float] = [0.8, 0.8, 0.8, 1.0],
        metallic: float = 0.0,
        roughness: float = 0.5,
        emissive: list[float] = [0.0, 0.0, 0.0]
    ) {
        self.name = name
        self.base_color = base_color
        self.metallic = metallic
        self.roughness = roughness
        self.emissive = emissive
        self.base_color_texture = null
        self.normal_texture = null
        self.metallic_roughness_texture = null
        self.occlusion_texture = null
        self.emissive_texture = null
        self.normal_scale = 1.0
        self.occlusion_strength = 1.0
        self.alpha_mode = "auto"
        self.alpha_cutoff = 0.5
        self.double_sided = true
        self.clearcoat = 0.0
        self.clearcoat_roughness = 0.05
        self.transmission = 0.0
        self.ior = 1.5
    }
}

#: One drawable piece of a model: geometry, its material and a row-major 4x4 placement.
pub class ModelPart {
    pub var mesh: MeshData
    pub var material: MaterialData
    pub var matrix: list[float]

    #: A part placed by `matrix` (16 floats, row-major); the default is the identity.
    pub fn init(
        self,
        mesh: MeshData,
        material: MaterialData = MaterialData(),
        matrix: list[float] = identity16()
    ) {
        self.mesh = mesh
        self.material = material
        self.matrix = matrix
    }
}

#: A loaded model file: its parts in the file's own axes and units converted to meters.
pub class ModelData {
    pub var parts: list[ModelPart]
    pub var y_up: bool

    #: `y_up` is true when the file's up axis is +Y (glTF, most Collada); `std.render` turns it to +Z.
    pub fn init(self, parts: list[ModelPart] = [], y_up: bool = false) {
        self.parts = parts
        self.y_up = y_up
    }

    #: Total triangles over every part.
    pub fn triangle_count(self) -> int {
        var n = 0
        for p in self.parts { n += p.mesh.triangle_count() }
        return n
    }
}

#: The 4x4 identity as 16 row-major floats.
pub fn identity16() -> list[float] {
    return [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]
}

#: The row-major product `a * b` of two 16-float matrices.
pub fn mul16(a: list[float], b: list[float]) -> list[float] {
    var out: list[float] = []
    for r in 0..4 {
        for c in 0..4 {
            out.push(
                a[r * 4] * b[c] +
                    a[r * 4 + 1] * b[4 + c] +
                    a[r * 4 + 2] * b[8 + c] +
                    a[r * 4 + 3] * b[12 + c]
            )
        }
    }
    return out
}

#: Area-weighted per-vertex normals for an indexed triangle list.
pub fn compute_normals(positions: list[float], indices: list[int]) -> list[float] {
    var n: list[float] = [0.0 for _ in 0..positions.len()]
    var t = 0
    while t + 2 < indices.len() {
        let a = indices[t] * 3
        let b = indices[t + 1] * 3
        let c = indices[t + 2] * 3
        let ux = positions[b] - positions[a]
        let uy = positions[b + 1] - positions[a + 1]
        let uz = positions[b + 2] - positions[a + 2]
        let vx = positions[c] - positions[a]
        let vy = positions[c + 1] - positions[a + 1]
        let vz = positions[c + 2] - positions[a + 2]
        let nx = uy * vz - uz * vy
        let ny = uz * vx - ux * vz
        let nz = ux * vy - uy * vx
        for k in [a, b, c] {
            n[k] += nx
            n[k + 1] += ny
            n[k + 2] += nz
        }
        t += 3
    }
    var i = 0
    while i < n.len() {
        let len = (n[i] * n[i] + n[i + 1] * n[i + 1] + n[i + 2] * n[i + 2]) ** 0.5
        if len > 0.0 {
            n[i] /= len
            n[i + 1] /= len
            n[i + 2] /= len
        } else {
            n[i + 2] = 1.0
        }
        i += 3
    }
    return n
}
