#: Render geometry for height fields: the elevation surface with smooth normals, closed by side walls and a base at
#: the field's bottom, in the geom frame as MuJoCo draws it.
from std.render.data import MeshData
from .phys.multibody import Model

#: The mesh of height field `id` of `m` (a mesh index whose vertices hold nrow, ncol, size and the normalized data).
pub fn hfield_mesh_data(m: Model, id: int) -> MeshData {
    let h = 3 * m.mesh_vertadr[id]
    let v = m.mesh_vert
    let nrow = int(v[h])
    let ncol = int(v[h + 1])
    let sx = v[h + 2]
    let sy = v[h + 3]
    let sz = v[h + 4]
    let base = -v[h + 5]
    let dx = 2.0 * sx / float(ncol - 1)
    let dy = 2.0 * sy / float(nrow - 1)
    var pos: list[float] = []
    var nrm: list[float] = []
    var uv: list[float] = []
    var idx: list[int] = []
    for r in 0..nrow {
        for c in 0..ncol {
            let z = sz * v[h + 6 + r * ncol + c]
            let zl = sz * v[h + 6 + r * ncol + max(c - 1, 0)]
            let zr = sz * v[h + 6 + r * ncol + min(c + 1, ncol - 1)]
            let zd = sz * v[h + 6 + max(r - 1, 0) * ncol + c]
            let zu = sz * v[h + 6 + min(r + 1, nrow - 1) * ncol + c]
            let gx = (zr - zl) / (dx * float(min(c + 1, ncol - 1) - max(c - 1, 0)))
            let gy = (zu - zd) / (dy * float(min(r + 1, nrow - 1) - max(r - 1, 0)))
            let n = (gx * gx + gy * gy + 1.0) ** 0.5
            pos.extend([-sx + dx * float(c), -sy + dy * float(r), z])
            nrm.extend([-gx / n, -gy / n, 1.0 / n])
            uv.extend([float(c) / float(ncol - 1), float(r) / float(nrow - 1)])
        }
    }
    for r in 0..nrow - 1 {
        for c in 0..ncol - 1 {
            let a = r * ncol + c
            idx.extend([a, a + 1, a + ncol + 1, a, a + ncol + 1, a + ncol])
        }
    }
    let edges: list[(list[int], list[float])] = [
        ([c for c in 0..ncol], [0.0, -1.0, 0.0]),
        (
            [r * ncol + ncol - 1 for r in 0..nrow],
            [1.0, 0.0, 0.0]
        ),
        (
            [(nrow - 1) * ncol + ncol - 1 - c for c in 0..ncol],
            [0.0, 1.0, 0.0]
        ),
        (
            [(nrow - 1 - r) * ncol for r in 0..nrow],
            [-1.0, 0.0, 0.0]
        ),
    ]
    var rim: list[(float, float)] = []
    for (ring, out) in edges {
        let first = pos.len() // 3
        for k in ring {
            for z in [pos[3 * k + 2], base] {
                pos.extend([pos[3 * k], pos[3 * k + 1], z])
                nrm.extend(out)
                uv.extend([0.0, 0.0])
            }
        }
        for i in 0..ring.len() - 1 {
            let a = first + 2 * i
            idx.extend([a, a + 1, a + 3, a, a + 3, a + 2])
            rim.push((pos[3 * (a + 1)], pos[3 * (a + 1) + 1]))
        }
    }
    let centre = pos.len() // 3
    pos.extend([0.0, 0.0, base])
    for (x, y) in rim { pos.extend([x, y, base]) }
    for k in 0..rim.len() + 1 {
        nrm.extend([0.0, 0.0, -1.0])
        uv.extend([0.0, 0.0])
    }
    for i in 0..rim.len() { idx.extend([centre, centre + 1 + (i + 1) % rim.len(), centre + 1 + i]) }
    return MeshData(pos, idx, nrm, uv)
}
