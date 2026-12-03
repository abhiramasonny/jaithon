#: Primitive geometry for std.render, built on the host in a Z-up frame: boxes, spheres, cylinders,
#: capsules, cones, planes, arrows, axes, grids and line sets.
from std.render.data import LINES, MaterialData, MeshData, ModelData, ModelPart, identity16
import std.math

#: A box centered at the origin with full side lengths `sx`, `sy`, `sz`.
#:
#: ```
#: box(1.0, 2.0, 3.0).triangle_count()    # 12
#: ```
pub fn box(sx: float = 1.0, sy: float = 1.0, sz: float = 1.0) -> MeshData {
    let hx = sx / 2.0
    let hy = sy / 2.0
    let hz = sz / 2.0
    let faces = [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ]
    var pos: list[float] = []
    var nrm: list[float] = []
    var uv: list[float] = []
    var idx: list[int] = []
    for f in faces {
        let n = f
        let u = if n[0] != 0.0 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] }
        let v = [n[1] * u[2] - n[2] * u[1], n[2] * u[0] - n[0] * u[2], n[0] * u[1] - n[1] * u[0]]
        let base = pos.len() // 3
        for (a, b) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            pos.push((n[0] + a * u[0] + b * v[0]) * hx)
            pos.push((n[1] + a * u[1] + b * v[1]) * hy)
            pos.push((n[2] + a * u[2] + b * v[2]) * hz)
            nrm.push(n[0])
            nrm.push(n[1])
            nrm.push(n[2])
            uv.push((a + 1.0) / 2.0)
            uv.push((1.0 - b) / 2.0)
        }
        for k in [0, 1, 2, 0, 2, 3] { idx.push(base + k) }
    }
    return MeshData(pos, idx, nrm, uv)
}

#: A UV sphere of `radius` with poles on the Z axis.
pub fn sphere(radius: float = 0.5, segments: int = 48, rings: int = 24) -> MeshData {
    var pos: list[float] = []
    var nrm: list[float] = []
    var uv: list[float] = []
    var idx: list[int] = []
    for r in 0..=rings {
        let theta = math.PI * r / rings
        let z = math.cos(theta)
        let s = math.sin(theta)
        for k in 0..=segments {
            let phi = 2.0 * math.PI * k / segments
            let x = s * math.cos(phi)
            let y = s * math.sin(phi)
            pos.push(x * radius)
            pos.push(y * radius)
            pos.push(z * radius)
            nrm.push(x)
            nrm.push(y)
            nrm.push(z)
            uv.push(float(k) / segments)
            uv.push(float(r) / rings)
        }
    }
    let row = segments + 1
    for r in 0..rings {
        for k in 0..segments {
            let a = r * row + k
            let b = a + row
            idx.push(a)
            idx.push(b)
            idx.push(a + 1)
            idx.push(a + 1)
            idx.push(b)
            idx.push(b + 1)
        }
    }
    return MeshData(pos, idx, nrm, uv)
}

fn _ring(
    pos: list[float],
    nrm: list[float],
    uv: list[float],
    radius: float,
    z: float,
    nz: float,
    segments: int,
    v: float
) -> void {
    for k in 0..=segments {
        let phi = 2.0 * math.PI * k / segments
        let c = math.cos(phi)
        let s = math.sin(phi)
        pos.push(radius * c)
        pos.push(radius * s)
        pos.push(z)
        let len = (1.0 + nz * nz) ** 0.5
        nrm.push(c / len)
        nrm.push(s / len)
        nrm.push(nz / len)
        uv.push(float(k) / segments)
        uv.push(v)
    }
}

fn _band(idx: list[int], a: int, b: int, segments: int) -> void {
    for k in 0..segments {
        idx.push(a + k)
        idx.push(a + k + 1)
        idx.push(b + k)
        idx.push(a + k + 1)
        idx.push(b + k + 1)
        idx.push(b + k)
    }
}

fn _cap(
    pos: list[float],
    nrm: list[float],
    uv: list[float],
    idx: list[int],
    radius: float,
    z: float,
    up: bool,
    segments: int
) -> void {
    let center = pos.len() // 3
    pos.push(0.0)
    pos.push(0.0)
    pos.push(z)
    let nz = if up { 1.0 } else { -1.0 }
    nrm.push(0.0)
    nrm.push(0.0)
    nrm.push(nz)
    uv.push(0.5)
    uv.push(0.5)
    let first = pos.len() // 3
    for k in 0..=segments {
        let phi = 2.0 * math.PI * k / segments
        pos.push(radius * math.cos(phi))
        pos.push(radius * math.sin(phi))
        pos.push(z)
        nrm.push(0.0)
        nrm.push(0.0)
        nrm.push(nz)
        uv.push(0.5 + 0.5 * math.cos(phi))
        uv.push(0.5 + 0.5 * math.sin(phi))
    }
    for k in 0..segments {
        idx.push(center)
        if up {
            idx.push(first + k)
            idx.push(first + k + 1)
        } else {
            idx.push(first + k + 1)
            idx.push(first + k)
        }
    }
}

#: A closed cylinder along Z, centered at the origin.
pub fn cylinder(radius: float = 0.5, length: float = 1.0, segments: int = 48) -> MeshData {
    var pos: list[float] = []
    var nrm: list[float] = []
    var uv: list[float] = []
    var idx: list[int] = []
    let h = length / 2.0
    _ring(pos, nrm, uv, radius, -h, 0.0, segments, 1.0)
    _ring(pos, nrm, uv, radius, h, 0.0, segments, 0.0)
    _band(idx, 0, segments + 1, segments)
    _cap(pos, nrm, uv, idx, radius, h, true, segments)
    _cap(pos, nrm, uv, idx, radius, -h, false, segments)
    return MeshData(pos, idx, nrm, uv)
}

#: A closed cone along +Z: base of `radius` at z = 0, tip at z = `length`.
pub fn cone(radius: float = 0.5, length: float = 1.0, segments: int = 48) -> MeshData {
    var pos: list[float] = []
    var nrm: list[float] = []
    var uv: list[float] = []
    var idx: list[int] = []
    let slope = radius / length
    _ring(pos, nrm, uv, radius, 0.0, slope, segments, 1.0)
    _ring(pos, nrm, uv, 0.0, length, slope, segments, 0.0)
    _band(idx, 0, segments + 1, segments)
    _cap(pos, nrm, uv, idx, radius, 0.0, false, segments)
    return MeshData(pos, idx, nrm, uv)
}

#: A capsule along Z: a cylinder of `length` between two hemispheres of `radius`.
pub fn capsule(
    radius: float = 0.25,
    length: float = 1.0,
    segments: int = 48,
    rings: int = 12
) -> MeshData {
    var pos: list[float] = []
    var nrm: list[float] = []
    var uv: list[float] = []
    var idx: list[int] = []
    let h = length / 2.0
    let total = 2 * rings + 1
    for r in 0..=total {
        var theta = 0.0
        var dz = 0.0
        if r <= rings {
            theta = math.PI / 2.0 * r / rings
            dz = h
        } else {
            theta = math.PI / 2.0 + math.PI / 2.0 * (r - rings - 1) / rings
            dz = -h
        }
        let z = math.cos(theta)
        let s = math.sin(theta)
        for k in 0..=segments {
            let phi = 2.0 * math.PI * k / segments
            let x = s * math.cos(phi)
            let y = s * math.sin(phi)
            pos.push(x * radius)
            pos.push(y * radius)
            pos.push(z * radius + dz)
            nrm.push(x)
            nrm.push(y)
            nrm.push(z)
            uv.push(float(k) / segments)
            uv.push(float(r) / total)
        }
    }
    let row = segments + 1
    for r in 0..total {
        _band(idx, (r + 1) * row, r * row, segments)
    }
    return MeshData(pos, idx, nrm, uv)
}

#: A flat rectangle in the XY plane facing +Z, with uvs repeating every `tile` meters.
pub fn plane(sx: float = 10.0, sy: float = 10.0, tile: float = 1.0) -> MeshData {
    let hx = sx / 2.0
    let hy = sy / 2.0
    let pos = [-hx, -hy, 0.0, hx, -hy, 0.0, hx, hy, 0.0, -hx, hy, 0.0]
    let nrm = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0]
    let uv = [0.0, sy / tile, sx / tile, sy / tile, sx / tile, 0.0, 0.0, 0.0]
    return MeshData(pos, [0, 1, 2, 0, 2, 3], nrm, uv)
}

#: `mesh` with every position moved by the row-major 4x4 `m` (normals by its rotation part).
pub fn transformed(mesh: MeshData, m: list[float]) -> MeshData {
    var pos: list[float] = []
    var nrm: list[float] = []
    let p = mesh.positions
    let n = mesh.normals
    var i = 0
    while i < p.len() {
        for r in 0..3 {
            pos.push(
                m[r * 4] * p[i] + m[r * 4 + 1] * p[i + 1] + m[r * 4 + 2] * p[i + 2] + m[r * 4 + 3]
            )
        }
        if n.len() == p.len() {
            var out = [0.0, 0.0, 0.0]
            for r in 0..3 {
                out[r] = m[r * 4] * n[i] + m[r * 4 + 1] * n[i + 1] + m[r * 4 + 2] * n[i + 2]
            }
            let len = (out[0] * out[0] + out[1] * out[1] + out[2] * out[2]) ** 0.5
            for r in 0..3 { nrm.push(if len > 0.0 { out[r] / len } else { out[r] }) }
        }
        i += 3
    }
    return MeshData(pos, [x for x in mesh.indices], nrm, [x for x in mesh.uvs], mesh.primitive)
}

#: One mesh holding every mesh in `parts` (all of the same primitive kind).
pub fn merged(parts: list[MeshData]) -> MeshData {
    var pos: list[float] = []
    var nrm: list[float] = []
    var uv: list[float] = []
    var idx: list[int] = []
    for m in parts {
        m.ensure_normals()
        m.ensure_uvs()
        let base = pos.len() // 3
        pos.extend(m.positions)
        nrm.extend(m.normals)
        uv.extend(m.uvs)
        for k in m.indices { idx.push(base + k) }
    }
    let kind = if parts.len() > 0 { parts[0].primitive } else { 0 }
    return MeshData(pos, idx, nrm, uv, kind)
}

#: The row-major 4x4 that rotates +Z onto `axis` (one of "x", "y", "z") and then translates by `t`.
pub fn axis_matrix(axis: str, t: list[float] = [0.0, 0.0, 0.0]) -> list[float] {
    if axis == "x" {
        return [0.0, 0.0, 1.0, t[0], 0.0, 1.0, 0.0, t[1], -1.0, 0.0, 0.0, t[2], 0.0, 0.0, 0.0, 1.0]
    }
    if axis == "y" {
        return [1.0, 0.0, 0.0, t[0], 0.0, 0.0, 1.0, t[1], 0.0, -1.0, 0.0, t[2], 0.0, 0.0, 0.0, 1.0]
    }
    return [1.0, 0.0, 0.0, t[0], 0.0, 1.0, 0.0, t[1], 0.0, 0.0, 1.0, t[2], 0.0, 0.0, 0.0, 1.0]
}

#: An arrow along +X from the origin: a shaft and a cone head, `length` long in total.
pub fn arrow(
    length: float = 1.0,
    shaft_radius: float = 0.02,
    head_radius: float = 0.05,
    head_length: float = 0.2,
    segments: int = 24
) -> MeshData {
    let shaft = length - head_length
    let body = transformed(
        cylinder(shaft_radius, shaft, segments),
        axis_matrix("x", [shaft / 2.0, 0.0, 0.0])
    )
    let head = transformed(
        cone(head_radius, head_length, segments),
        axis_matrix("x", [shaft, 0.0, 0.0])
    )
    return merged([body, head])
}

#: Three arrows along +X, +Y and +Z colored red, green and blue.
pub fn axes(length: float = 1.0, radius: float = 0.02) -> ModelData {
    let a = arrow(length, radius, radius * 2.5, length * 0.2)
    let to_y = [0.0, -1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    let to_z = [0.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    let red = MaterialData("x", [0.9, 0.1, 0.1, 1.0], 0.0, 0.6)
    let green = MaterialData("y", [0.1, 0.8, 0.1, 1.0], 0.0, 0.6)
    let blue = MaterialData("z", [0.1, 0.2, 0.9, 1.0], 0.0, 0.6)
    return ModelData(
        [
            ModelPart(a, red, identity16()),
            ModelPart(a, green, to_y),
            ModelPart(a, blue, to_z),
        ]
    )
}

#: A square grid of lines on z = 0, `size` meters across with a line every `step` meters.
pub fn grid(size: float = 20.0, step: float = 1.0) -> MeshData {
    let n = int(size / step + 0.5)
    let h = n * step / 2.0
    var pos: list[float] = []
    var idx: list[int] = []
    for k in 0..=n {
        let c = -h + k * step
        for p in [[c, -h], [c, h], [-h, c], [h, c]] {
            pos.push(p[0])
            pos.push(p[1])
            pos.push(0.0)
        }
        let base = k * 4
        for i in [0, 1, 2, 3] { idx.push(base + i) }
    }
    return MeshData(pos, idx, [], [], LINES)
}

#: Line geometry through `points` (3 floats each): consecutive pairs, or one polyline when `strip`.
pub fn lines(points: list[float], strip: bool = false) -> MeshData {
    let n = points.len() // 3
    var idx: list[int] = []
    if strip {
        for k in 0..n - 1 {
            idx.push(k)
            idx.push(k + 1)
        }
    } else {
        for k in 0..n // 2 {
            idx.push(2 * k)
            idx.push(2 * k + 1)
        }
    }
    return MeshData([x for x in points], idx, [], [], LINES)
}

#: The row-major 4x4 for a translation.
pub fn translation16(x: float, y: float, z: float) -> list[float] {
    return [1.0, 0.0, 0.0, x, 0.0, 1.0, 0.0, y, 0.0, 0.0, 1.0, z, 0.0, 0.0, 0.0, 1.0]
}
