#: STL loader: binary and ASCII stereolithography files as flat-shaded triangle soup.
from std.io import read_bytes
from std.render.data import MeshData, ModelData, ModelPart

#: Load an STL file, binary or ASCII, as one flat-shaded part.
pub fn load_stl(path: str) -> ModelData { return parse_stl(read_bytes(path)) }

#: Parse STL file contents, telling binary from ASCII by the size the header's triangle count implies.
pub fn parse_stl(data: bytes) -> ModelData {
    if _is_binary(data) { return _parse_binary(data) }
    return _parse_ascii(data.decode())
}

fn _is_binary(data: bytes) -> bool {
    let size = data.len()
    if size < 84 { return false }
    let count: int = __prim__.bytes_unpack("I", data, 80, 0)[0]
    if 84 + 50 * count == size { return true }
    if not data.starts_with(__prim__.str_encode("solid")) { return true }
    let probe = data.slice(0, if size < 1024 { size } else { 1024 })
    return not probe.contains(__prim__.str_encode("facet"))
}

fn _parse_binary(data: bytes) -> ModelData {
    let size = data.len()
    let declared: int = __prim__.bytes_unpack("I", data, 80, 0)[0]
    let fit = (size - 84) // 50
    let count = if declared < fit { declared } else { fit }
    let even: list[float] = if count > 0 {
        __prim__.bytes_f32_le(data, 84, (size - 84) // 4)
    } else {
        []
    }
    let odd: list[float] = if count > 1 {
        __prim__.bytes_f32_le(data, 86, (size - 86) // 4)
    } else {
        []
    }
    var positions: list[float] = []
    var normals: list[float] = []
    for i in 0..count {
        let src = if i % 2 == 0 { even } else { odd }
        let at = i // 2 * 25 + i % 2 * 12
        let tri = src[at + 3:at + 12]
        positions.extend(tri)
        _push_normal(normals, src[at], src[at + 1], src[at + 2], tri)
    }
    return _model(positions, normals)
}

fn _parse_ascii(text: str) -> ModelData {
    var positions: list[float] = []
    var normals: list[float] = []
    var normal = [0.0, 0.0, 0.0]
    var tri: list[float] = []
    for raw in text.splitlines() {
        let words = raw.split()
        if words.len() == 0 { continue }
        let head = words[0].lower()
        if head == "facet" and words.len() >= 5 {
            normal = [float(words[2]), float(words[3]), float(words[4])]
            tri = []
        } elif head == "vertex" and words.len() >= 4 {
            tri.push(float(words[1]))
            tri.push(float(words[2]))
            tri.push(float(words[3]))
        } elif head == "endfacet" {
            if tri.len() == 9 {
                positions.extend(tri)
                _push_normal(normals, normal[0], normal[1], normal[2], tri)
            }
            tri = []
        }
    }
    return _model(positions, normals)
}

fn _push_normal(normals: list[float], x: float, y: float, z: float, tri: list[float]) -> void {
    var nx = x
    var ny = y
    var nz = z
    if nx == 0.0 and ny == 0.0 and nz == 0.0 {
        let ux = tri[3] - tri[0]
        let uy = tri[4] - tri[1]
        let uz = tri[5] - tri[2]
        let vx = tri[6] - tri[0]
        let vy = tri[7] - tri[1]
        let vz = tri[8] - tri[2]
        nx = uy * vz - uz * vy
        ny = uz * vx - ux * vz
        nz = ux * vy - uy * vx
        let len = (nx * nx + ny * ny + nz * nz) ** 0.5
        if len > 0.0 {
            nx /= len
            ny /= len
            nz /= len
        } else {
            nz = 1.0
        }
    }
    normals.extend([nx, ny, nz, nx, ny, nz, nx, ny, nz])
}

fn _model(positions: list[float], normals: list[float]) -> ModelData {
    let indices = [i for i in 0..positions.len() // 3]
    return ModelData([ModelPart(MeshData(positions, indices, normals))], false)
}

#: Binary STL bytes for the triangles of `mesh`, with facet normals from the vertex order.
pub fn encode_stl(mesh: MeshData) -> bytes {
    let p = mesh.positions
    let idx = mesh.indices
    let count = idx.len() // 3
    var values: list[any] = [count]
    var fmt: list[str] = ["80xI"]
    for t in 0..count {
        let a = idx[3 * t] * 3
        let b = idx[3 * t + 1] * 3
        let c = idx[3 * t + 2] * 3
        var normals: list[float] = []
        _push_normal(
            normals,
            0.0,
            0.0,
            0.0,
            [p[a], p[a + 1], p[a + 2], p[b], p[b + 1], p[b + 2], p[c], p[c + 1], p[c + 2]]
        )
        var record = normals[0:3]
        for v in [a, b, c] { record.extend([p[v], p[v + 1], p[v + 2]]) }
        values.push(record)
        values.push(0)
        fmt.push("12fH")
    }
    return __prim__.bytes_pack(0, "".join(fmt), values)
}
