#: Instanced ground cover for render-only worlds: grass tufts made of real blades, irregular rocks and broadleaf
#: and conifer trees, scattered over the terrain with per-instance scale, rotation and color variation.
import std.math as math
from std.gpu.launch import GPU, array
from std.linalg import mat44, vec4
from std.render import Material, Mesh, ModelData, ModelPart, Node, Scene, cone, cylinder, merged, mul16, sphere, transformed
from std.render.data import MeshData, compute_normals
from std.render import Terrain
from .looks import terrain_height

@compile
fn _rand(i: int, salt: int) -> float {
    var h = i * 374761393 + salt * 668265263 + 1013904223 & 0xFFFFFFFF
    h = (h ^ h >> 13) * 1274126177 & 0xFFFFFFFF
    h = h ^ h >> 16
    return float(h & 0xFFFFFF) / 16777215.0
}

@compile
fn _place(
    n: int,
    salt: int,
    r_min: float,
    r_max: float,
    keep_x0: float,
    keep_x1: float,
    keep_y0: float,
    keep_y1: float,
    s_min: float,
    s_max: float,
    tilt: float,
    z_off: float,
    out: list[float]
) -> int {
    var placed = 0
    var i = 0
    while placed < n and i < n * 8 {
        let a = 6.283185307179586 * _rand(i, salt)
        let u = _rand(i, salt + 1)
        let r = (r_min * r_min + (r_max * r_max - r_min * r_min) * u) ** 0.5
        let x = r * math.cos(a)
        let y = r * math.sin(a)
        i += 1
        if x > keep_x0 and x < keep_x1 and y > keep_y0 and y < keep_y1 { continue }
        let s = s_min + (s_max - s_min) * _rand(i, salt + 2)
        let yaw = 6.283185307179586 * _rand(i, salt + 3)
        let tx = tilt * (_rand(i, salt + 4) - 0.5)
        let ty = tilt * (_rand(i, salt + 5) - 0.5)
        let cy = math.cos(yaw)
        let sy = math.sin(yaw)
        let z = z_off * s
        let o = 16 * placed
        out[o] = cy * s
        out[o + 1] = -sy * s
        out[o + 2] = tx * s
        out[o + 3] = x
        out[o + 4] = sy * s
        out[o + 5] = cy * s
        out[o + 6] = ty * s
        out[o + 7] = y
        out[o + 8] = -tx * s
        out[o + 9] = -ty * s
        out[o + 10] = s
        out[o + 11] = z
        out[o + 12] = 0.0
        out[o + 13] = 0.0
        out[o + 14] = 0.0
        out[o + 15] = 1.0
        placed += 1
    }
    return placed
}

@compile
fn _tint(n: int, salt: int, base: list[float], spread: float, out: list[float]) -> void {
    for i in 0..n {
        let k = 1.0 + spread * (_rand(i, salt) - 0.5) * 2.0
        let warm = spread * (_rand(i, salt + 7) - 0.5)
        out[4 * i] = base[0] * k * (1.0 + warm)
        out[4 * i + 1] = base[1] * k
        out[4 * i + 2] = base[2] * k * (1.0 - warm)
        out[4 * i + 3] = 1.0
    }
}

#: A grass tuft about 1 unit tall: `blades` curved, tapered blades leaning out from the center.
pub fn grass_tuft(blades: int = 9, seed: int = 3) -> MeshData {
    var pos: list[float] = []
    var idx: list[int] = []
    for b in 0..blades {
        let a = 6.283185307179586 * (b + 0.37 * ((b * 7 + seed) % 5)) / blades
        let lean = 0.25 + 0.35 * ((b * 13 + seed) % 7 / 7.0)
        let h = 0.6 + 0.4 * ((b * 5 + seed) % 9 / 9.0)
        let w = 0.035
        let ca = math.cos(a)
        let sa = math.sin(a)
        let base = pos.len() // 3
        let segs = 4
        for k in 0..segs + 1 {
            let t = k / segs
            let r = 0.05 + lean * t * t
            let width = w * (1.0 - t * 0.9)
            let cx = ca * r
            let cy = sa * r
            let z = h * t
            pos.extend([cx - sa * width, cy + ca * width, z, cx + sa * width, cy - ca * width, z])
        }
        for k in 0..segs {
            let v = base + 2 * k
            idx.extend([v, v + 1, v + 3, v, v + 3, v + 2])
        }
    }
    return MeshData(pos, idx, compute_normals(pos, idx))
}

fn _lumpy(
    radius: float,
    segments: int,
    rings: int,
    amount: float,
    seed: int,
    squash: float
) -> MeshData {
    let s = sphere(radius, segments, rings)
    let p = s.positions
    let out: list[float] = [0.0] * p.len()
    for i in 0..p.len() // 3 {
        let x = p[3 * i]
        let y = p[3 * i + 1]
        let z = p[3 * i + 2]
        let n = math.sin(x * 9.1 + seed) * math.cos(y * 7.3 - seed) * math.sin(z * 8.7 + 2.0 * seed)
        let m = math.sin(x * 23.0 + 3.0 * seed) * math.sin(y * 19.0) * math.cos(z * 21.0 - seed)
        let k = 1.0 + amount * (0.7 * n + 0.3 * m)
        out[3 * i] = x * k
        out[3 * i + 1] = y * k
        out[3 * i + 2] = z * k * squash
    }
    return MeshData(out, s.indices, compute_normals(out, s.indices))
}

#: An irregular rock about 1 unit across, flattened.
pub fn rock(seed: int = 1) -> MeshData { return _lumpy(0.5, 18, 10, 0.28, seed, 0.6) }

fn _jitter(mesh: MeshData, amount: float, seed: int) -> MeshData {
    let p = mesh.positions
    let out: list[float] = [0.0] * p.len()
    for i in 0..p.len() // 3 {
        let x = p[3 * i]
        let y = p[3 * i + 1]
        let z = p[3 * i + 2]
        let n = math.sin(x * 31.0 + seed) * math.cos(y * 27.0 - 2.0 * seed) +
            math.sin(z * 23.0 + seed)
        let k = 1.0 + amount * n
        out[3 * i] = x * k
        out[3 * i + 1] = y * k
        out[3 * i + 2] = z + amount * 0.3 * n
    }
    return MeshData(out, mesh.indices, compute_normals(out, mesh.indices))
}

#: A broadleaf canopy about 1 unit across: a cloud of leafy clumps in a flattened ellipsoid.
pub fn canopy(seed: int = 2) -> MeshData {
    var parts: list[MeshData] = []
    for k in 0..16 {
        let a = 2.399963 * k + seed
        let f = (k + 0.5) / 16.0
        let r = 0.34 * f ** 0.5
        let z = 0.18 * math.sin(6.0 * f + seed) + 0.1 * (1.0 - f)
        let size = 0.17 + 0.07 * math.sin(3.7 * k + seed)
        let m = [
            1.0,
            0.0,
            0.0,
            r * math.cos(a),
            0.0,
            1.0,
            0.0,
            r * math.sin(a),
            0.0,
            0.0,
            1.0,
            z,
            0.0,
            0.0,
            0.0,
            1.0,
        ]
        parts.push(transformed(_lumpy(size, 12, 8, 0.32, seed + k, 0.8), m))
    }
    return merged(parts)
}

#: A conifer crown about 1 unit tall: overlapping tiers of ragged foliage cones narrowing to the tip.
pub fn conifer(seed: int = 4) -> MeshData {
    var parts: list[MeshData] = []
    let tiers = 7
    for k in 0..tiers {
        let t = k / tiers
        let r = 0.3 * (1.0 - t) + 0.05
        let m = [
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.11 * k,
            0.0,
            0.0,
            0.0,
            1.0,
        ]
        parts.push(transformed(_jitter(cone(r, 0.3, 40), 0.16, seed + k), m))
    }
    return merged(parts)
}

@compile
fn _compose(n: int, parts: list[float], src: list[float], out: list[float]) -> void {
    for i in 0..n {
        let o = 16 * i
        for r in 0..4 {
            for c in 0..4 {
                out[o + 4 * r + c] = src[o + 4 * r] * parts[c] +
                    src[o + 4 * r + 1] * parts[4 + c] +
                    src[o + 4 * r + 2] * parts[8 + c] +
                    src[o + 4 * r + 3] * parts[12 + c]
            }
        }
    }
}

@compile
fn _cluster(
    pos: list[float],
    nv: int,
    cell: float,
    table: list[int],
    mask: int,
    remap: list[int],
    keep: list[int]
) -> int {
    var kept = 0
    for v in 0..nv {
        let ix = int(math.floor(pos[3 * v] / cell))
        let iy = int(math.floor(pos[3 * v + 1] / cell))
        let iz = int(math.floor(pos[3 * v + 2] / cell))
        var h = (ix * 73856093 ^ iy * 19349663 ^ iz * 83492791) & mask
        var found = -1
        while table[2 * h] >= 0 {
            let r = table[2 * h + 1]
            let rx = int(math.floor(pos[3 * r] / cell))
            let ry = int(math.floor(pos[3 * r + 1] / cell))
            let rz = int(math.floor(pos[3 * r + 2] / cell))
            if rx == ix and ry == iy and rz == iz {
                found = table[2 * h]
                break
            }
            h = h + 1 & mask
        }
        if found < 0 {
            table[2 * h] = kept
            table[2 * h + 1] = v
            keep[kept] = v
            found = kept
            kept += 1
        }
        remap[v] = found
    }
    return kept
}

@compile
fn _reindex(idx: list[int], remap: list[int], out: list[int]) -> int {
    var t = 0
    var i = 0
    while i + 2 < idx.len() {
        let a = remap[idx[i]]
        let b = remap[idx[i + 1]]
        let c = remap[idx[i + 2]]
        if a != b and b != c and a != c {
            out[t] = a
            out[t + 1] = b
            out[t + 2] = c
            t += 3
        }
        i += 3
    }
    return t
}

#: `mesh` simplified by vertex clustering on a grid of `cell` meters (one vertex per occupied cell, degenerate
#: triangles dropped); keeps the first vertex's normal and uv in each cell.
pub fn decimate(mesh: MeshData, cell: float) -> MeshData {
    mesh.ensure_normals()
    mesh.ensure_uvs()
    let nv = mesh.vertex_count()
    var size = 1
    while size < 2 * nv { size *= 2 }
    let table: list[int] = [-1] * (2 * size)
    let remap: list[int] = [0] * nv
    let keep: list[int] = [0] * nv
    let kept = _cluster(mesh.positions, nv, cell, table, size - 1, remap, keep)
    let idx: list[int] = [0] * mesh.indices.len()
    let nt = _reindex(mesh.indices, remap, idx)
    var pos: list[float] = []
    var nrm: list[float] = []
    var uv: list[float] = []
    for k in 0..kept {
        let v = keep[k]
        pos.extend(mesh.positions[3 * v:3 * v + 3])
        nrm.extend(mesh.normals[3 * v:3 * v + 3])
        uv.extend(mesh.uvs[2 * v:2 * v + 2])
    }
    return MeshData(pos, idx[:nt], nrm, uv)
}

#: A model with every part simplified by `decimate` at `cell` meters (in the file's units).
pub fn decimate_model(model: ModelData, cell: float) -> ModelData {
    var parts: list[ModelPart] = []
    for p in model.parts { parts.push(ModelPart(decimate(p.mesh, cell), p.material, p.matrix)) }
    return ModelData(parts, model.y_up)
}

#: A set of instanced ground-cover nodes added to a scene, kept clear of a rectangle (`keep`: x0, x1, y0, y1).
pub class Scatter {
    pub let scene: Scene
    pub var nodes: list[Node]
    pub var keep: list[float]
    pub var flat: float
    pub var rise: float
    pub var peak: float
    pub var haze: list[float]
    pub var ground: Terrain?
    var _arrays: list[any]

    #: Ground cover for `scene` over a terrain flat to `flat` meters, rising to hills of `peak` meters by `rise`.
    pub fn init(
        self,
        scene: Scene,
        keep: list[float],
        flat: float = 90.0,
        rise: float = 420.0,
        peak: float = 32.0
    ) {
        self.scene = scene
        self.nodes = []
        self.keep = keep
        self.flat = flat
        self.rise = rise
        self.peak = peak
        self.haze = [0.66, 0.74, 0.84]
        self.ground = null
        self._arrays = []
    }

    #: The ground height at `(x, y)`: the renderer `Terrain` in `ground` when set, else this module's hills.
    pub fn height_at(self, x: float, y: float) -> float {
        let g = self.ground
        if g is not null { return (g ?? Terrain()).height_at(x, y) }
        return terrain_height(x, y, self.flat, self.rise, self.peak)
    }

    #: Scatter `count` copies of a loaded model (every part instanced, Y-up files turned Z-up) between `r_min` and
    #: `r_max` meters, scaled `s_min` to `s_max`, faded a fraction `fog` toward `haze`; returns how many were placed.
    pub fn add_model(
        self,
        model: ModelData,
        count: int,
        r_min: float,
        r_max: float,
        s_min: float,
        s_max: float,
        salt: int = 1,
        fog: float = 0.0,
        shadows: bool = true
    ) -> int {
        let place = array(mat44, count, device: GPU)
        let k = self.keep
        let n = _place(
            count,
            salt,
            r_min,
            r_max,
            k[0],
            k[1],
            k[2],
            k[3],
            s_min,
            s_max,
            0.04,
            0.0,
            place._storage()
        )
        let st = place._storage()
        for i in 0..n {
            let o = 16 * i
            st[o + 11] += self.height_at(st[o + 3], st[o + 7]) - 0.05
        }
        let up = if model.y_up {
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        } else {
            [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        }
        for part in model.parts {
            let mats = array(mat44, count, device: GPU)
            _compose(n, mul16(up, part.matrix), st, mats._storage())
            let base = Material.from_data(part.material)
            let m = Material(
                [
                    base.base_color[0] * (1.0 - fog),
                    base.base_color[1] * (1.0 - fog),
                    base.base_color[2] * (1.0 - fog),
                    base.base_color[3],
                ],
                base.metallic,
                base.roughness,
                [self.haze[0] * fog, self.haze[1] * fog, self.haze[2] * fog],
                texture: base.texture,
                cast_shadows: shadows
            )
            let node = self.scene.add_instances(Mesh(part.mesh), mats, m)
            node.set_ids(0, 0)
            self.scene.set_instance_count(node, mats, n)
            self.nodes.push(node)
            self._arrays.push(mats)
        }
        self._arrays.push(place)
        return n
    }

    #: Scatter `count` instances of `mesh` between `r_min` and `r_max` meters from the origin, scaled `s_min` to
    #: `s_max`, tinted around `color` by `spread`, blended a fraction `fog` toward `haze` (aerial perspective);
    #: returns how many were placed.
    pub fn add(
        self,
        mesh: MeshData,
        count: int,
        r_min: float,
        r_max: float,
        s_min: float,
        s_max: float,
        color: list[float],
        roughness: float = 0.8,
        spread: float = 0.25,
        tilt: float = 0.15,
        z_off: float = 0.0,
        salt: int = 1,
        shadows: bool = true,
        fog: float = 0.0
    ) -> int {
        let mats = array(mat44, count, device: GPU)
        let k = self.keep
        let n = _place(
            count,
            salt,
            r_min,
            r_max,
            k[0],
            k[1],
            k[2],
            k[3],
            s_min,
            s_max,
            tilt,
            z_off,
            mats._storage()
        )
        let st = mats._storage()
        for i in 0..n {
            let o = 16 * i
            st[o + 11] += self.height_at(st[o + 3], st[o + 7])
        }
        let colors = array(vec4, count, device: GPU)
        _tint(count, salt + 11, [1.0, 1.0, 1.0], spread, colors._storage())
        let node = self.scene.add_instances(
            Mesh(mesh),
            mats,
            Material(
                [
                    color[0] * (1.0 - fog),
                    color[1] * (1.0 - fog),
                    color[2] * (1.0 - fog),
                    1.0,
                ],
                0.0,
                roughness,
                [self.haze[0] * fog, self.haze[1] * fog, self.haze[2] * fog],
                cast_shadows: shadows
            ),
            colors
        )
        node.set_ids(0, 0)
        self.scene.set_instance_count(node, mats, n, colors)
        self.nodes.push(node)
        self._arrays.push(mats)
        self._arrays.push(colors)
        return n
    }
}
