#: Collision shapes as the narrowphase kernels read them: primitives with their parameters, convex vertex sets,
#: and triangle meshes with a bounding-sphere BVH, built from URDF geometry, `shape_msgs` and mesh files.
from std.math import sqrt
from std.render.load import load_model
from jairos.urdf.model import Geometry
from .kernels import SPHERE, BOX, CYLINDER, CONE, CAPSULE, CONVEX, MESH, PLANE, local_bound

let _MESHES: dict[str, (list[float], list[int])] = {}

#: Vertices and triangles of a mesh file (STL, OBJ, DAE, glTF), parts merged, cached by path.
pub fn load_mesh(path: str) -> (list[float], list[int]) {
    let hit = _MESHES.get(path)
    if hit != null { return hit ?? ([], []) }
    let data = load_model(path)
    var verts: list[float] = []
    var tris: list[int] = []
    for part in data.parts {
        let base = verts.len() // 3
        let m = part.matrix
        let p = part.mesh.positions
        for i in 0..p.len() // 3 {
            let (x, y, z) = (p[3 * i], p[3 * i + 1], p[3 * i + 2])
            verts.push(m[0] * x + m[1] * y + m[2] * z + m[3])
            verts.push(m[4] * x + m[5] * y + m[6] * z + m[7])
            verts.push(m[8] * x + m[9] * y + m[10] * z + m[11])
        }
        for ix in part.mesh.indices { tris.push(ix + base) }
    }
    if data.y_up {
        for i in 0..verts.len() // 3 {
            let y = verts[3 * i + 1]
            verts[3 * i + 1] = -verts[3 * i + 2]
            verts[3 * i + 2] = y
        }
    }
    _MESHES[path] = (verts, tris)
    return (verts, tris)
}

#: One shape: `kind` (kernel constants), `params` for primitives and convex sets, the mesh arrays and BVH for
#: meshes, and the local bounding sphere (center and radius).
pub class Shape {
    pub let kind: int
    pub var params: list[float]
    pub var verts: list[float]
    pub var tris: list[int]
    pub var node_sphere: list[float]
    pub var node_child: list[int]
    pub var node_tri: list[int]
    pub var bound: list[float]

    pub fn init(self, kind: int, params: list[float] = []) {
        self.kind = kind
        self.params = params
        self.verts = []
        self.tris = []
        self.node_sphere = []
        self.node_child = []
        self.node_tri = []
        self.bound = [0.0, 0.0, 0.0, 0.0]
        if kind != MESH and kind != PLANE { local_bound(kind, params, 0, self.bound, 0) }
    }

    #: A triangle mesh from vertices (scaled by `scale`) and triangle indices. A closed mesh whose every vertex
    #: lies within `convex_tolerance` (relative to its size) below every face plane is a convex hull and
    #: becomes a CONVEX shape over its distinct vertices; anything else keeps its triangles and a BVH.
    pub static fn mesh(
        verts: list[float],
        tris: list[int],
        scale: list[float] = [1.0, 1.0, 1.0],
        convex_tolerance: float = 0.01
    ) -> Shape {
        var v: list[float] = []
        for i in 0..verts.len() // 3 {
            v.push(verts[3 * i] * scale[0])
            v.push(verts[3 * i + 1] * scale[1])
            v.push(verts[3 * i + 2] * scale[2])
        }
        let hull = convex_vertices(v, tris, convex_tolerance)
        if hull != null {
            let h = hull ?? []
            let c = Shape(CONVEX, [float(h.len() // 3)] + h)
            c.verts = v
            c.tris = tris
            return c
        }
        let s = Shape(MESH)
        s.verts = v
        s.tris = tris
        s.build_bvh()
        return s
    }

    fn build_bvh(self) -> void {
        let nt = self.tris.len() // 3
        var cent: list[float] = []
        for t in 0..nt {
            for k in 0..3 {
                cent.push(
                    (self.verts[3 * self.tris[3 * t] + k] + self.verts[3 * self.tris[3 * t + 1] + k] + self.verts[3 * self.tris[3 * t + 2] + k]) /
                        3.0
                )
            }
        }
        var ids: list[int] = []
        for t in 0..nt { ids.push(t) }
        self.node_sphere = []
        self.node_child = []
        self.node_tri = []
        if nt == 0 { return }
        self.build_node(ids, cent)
        self.bound = self.node_sphere.slice(0, 4)
    }

    fn build_node(self, ids: list[int], cent: list[float]) -> int {
        let me = self.node_tri.len()
        self.node_tri.push(-1)
        self.node_child.push(-1)
        self.node_child.push(-1)
        var lo = [1.0e300, 1.0e300, 1.0e300]
        var hi = [-1.0e300, -1.0e300, -1.0e300]
        for t in ids {
            for c in 0..3 {
                let v = self.tris[3 * t + c]
                for k in 0..3 {
                    lo[k] = min(lo[k], self.verts[3 * v + k])
                    hi[k] = max(hi[k], self.verts[3 * v + k])
                }
            }
        }
        let center = [0, 1, 2].map(|k| (lo[k] + hi[k]) / 2.0)
        var r2 = 0.0
        for t in ids {
            for c in 0..3 {
                let v = self.tris[3 * t + c]
                var d2 = 0.0
                for k in 0..3 {
                    let e = self.verts[3 * v + k] - center[k]
                    d2 += e * e
                }
                r2 = max(r2, d2)
            }
        }
        for k in 0..3 { self.node_sphere.push(center[k]) }
        self.node_sphere.push(sqrt(r2))
        if ids.len() == 1 {
            self.node_tri[me] = ids[0]
            return me
        }
        var axis = 0
        for k in 1..3 {
            if hi[k] - lo[k] > hi[axis] - lo[axis] { axis = k }
        }
        let ordered = ids.sort(key: |t| cent[3 * t + axis])
        let mid = ordered.len() // 2
        let left = self.build_node(ordered.slice(0, mid), cent)
        let right = self.build_node(ordered.slice(mid, ordered.len()), cent)
        self.node_child[2 * me] = left
        self.node_child[2 * me + 1] = right
        return me
    }
}

#: The distinct vertices of a mesh when it is a closed convex surface: every edge shared by two triangles and
#: every vertex at most `tolerance` times the mesh size
#: above every face plane (outward normals by winding); null otherwise.
pub fn convex_vertices(v: list[float], tris: list[int], tolerance: float) -> list[float]? {
    if tris.len() < 12 { return null }
    var lo = [1.0e300, 1.0e300, 1.0e300]
    var hi = [-1.0e300, -1.0e300, -1.0e300]
    for i in 0..v.len() // 3 {
        for k in 0..3 {
            lo[k] = min(lo[k], v[3 * i + k])
            hi[k] = max(hi[k], v[3 * i + k])
        }
    }
    let size = sqrt((hi[0] - lo[0]) ** 2 + (hi[1] - lo[1]) ** 2 + (hi[2] - lo[2]) ** 2)
    var seen: dict[str, int] = {}
    var unique: list[float] = []
    var weld: list[int] = []
    for i in 0..v.len() // 3 {
        let key = f"{v[3 * i]},{v[3 * i + 1]},{v[3 * i + 2]}"
        let at = seen.get(key)
        if at != null {
            weld.push(at ?? 0)
            continue
        }
        seen[key] = unique.len() // 3
        weld.push(unique.len() // 3)
        for k in 0..3 { unique.push(v[3 * i + k]) }
    }
    var edges: dict[int, int] = {}
    let nu = unique.len() // 3
    for t in 0..tris.len() // 3 {
        for e in 0..3 {
            let a = weld[tris[3 * t + e]]
            let b = weld[tris[3 * t + (e + 1) % 3]]
            let key = min(a, b) * nu + max(a, b)
            edges[key] = (edges.get(key) ?? 0) + 1
        }
    }
    for (key, count) in edges.items() {
        if count != 2 { return null }
    }
    for t in 0..tris.len() // 3 {
        let (a, b, c) = (tris[3 * t], tris[3 * t + 1], tris[3 * t + 2])
        let ux = v[3 * b] - v[3 * a]
        let uy = v[3 * b + 1] - v[3 * a + 1]
        let uz = v[3 * b + 2] - v[3 * a + 2]
        let wx = v[3 * c] - v[3 * a]
        let wy = v[3 * c + 1] - v[3 * a + 1]
        let wz = v[3 * c + 2] - v[3 * a + 2]
        let nx = uy * wz - uz * wy
        let ny = uz * wx - ux * wz
        let nz = ux * wy - uy * wx
        let n = sqrt(nx * nx + ny * ny + nz * nz)
        if n < 1e-15 { continue }
        for i in 0..unique.len() // 3 {
            let d = ((unique[3 * i] - v[3 * a]) * nx + (unique[3 * i + 1] - v[3 * a + 1]) * ny + (unique[3 * i + 2] - v[3 * a + 2]) * nz) /
                n
            if d > tolerance * size { return null }
        }
    }
    return unique
}

#: A shape from URDF `geometry`; `resolve` turns a mesh URI into a file path.
pub fn shape_from_urdf(g: Geometry, resolve: any) -> Shape? {
    if g.kind == "box" { return Shape(BOX, g.size.map(|v| v / 2.0)) }
    if g.kind == "sphere" { return Shape(SPHERE, [g.radius]) }
    if g.kind == "cylinder" { return Shape(CYLINDER, [g.radius, g.length / 2.0]) }
    if g.kind == "capsule" { return Shape(CAPSULE, [g.radius, g.length / 2.0]) }
    if g.kind == "mesh" {
        let (v, t) = load_mesh(resolve(g.filename))
        return Shape.mesh(v, t, if g.scale.len() == 3 { g.scale } else { [1.0, 1.0, 1.0] })
    }
    return null
}

#: A shape from a `shape_msgs/SolidPrimitive` type and dimensions (BOX 1 [x y z], SPHERE 2 [r], CYLINDER 3
#: [h r], CONE 4 [h r]).
pub fn shape_from_primitive(kind: int, dims: list[float]) -> Shape? {
    if kind == 1 and dims.len() >= 3 {
        return Shape(BOX, [dims[0] / 2.0, dims[1] / 2.0, dims[2] / 2.0])
    }
    if kind == 2 and dims.len() >= 1 { return Shape(SPHERE, [dims[0]]) }
    if kind == 3 and dims.len() >= 2 { return Shape(CYLINDER, [dims[1], dims[0] / 2.0]) }
    if kind == 4 and dims.len() >= 2 { return Shape(CONE, [dims[1], dims[0] / 2.0]) }
    return null
}
