#: Typed-tier narrowphase: GJK distance between convex shapes (sphere and capsule as point and segment
#: cores with a radius, box, cylinder, cone, convex vertex sets, triangles), and triangle-mesh BVH traversal
#: against a convex shape and against another mesh. Poses are 12-float transforms in flat lists.
from std.math import sqrt

pub const SPHERE: int = 1
pub const BOX: int = 2
pub const CYLINDER: int = 3
pub const CONE: int = 4
pub const CAPSULE: int = 5
pub const CONVEX: int = 6
pub const TRIANGLE: int = 7
pub const MESH: int = 8
pub const PLANE: int = 9

#: The support point of a shape's core in local direction (dx, dy, dz), into out[o..o+3]. `p` holds the shape
#: parameters at `po`: box half extents, cylinder and cone radius and half height (along z), capsule half
#: height, convex `n` followed by n vertices, triangle 9 floats. Spheres and capsules give their core (a point
#: or a segment); their radius is added outside GJK.
@compile
pub fn support(
    kind: int,
    p: list[float],
    po: int,
    dx: float,
    dy: float,
    dz: float,
    out: list[float],
    o: int
) -> void {
    out[o] = 0.0
    out[o + 1] = 0.0
    out[o + 2] = 0.0
    if kind == BOX {
        out[o] = if dx >= 0.0 { p[po] } else { -p[po] }
        out[o + 1] = if dy >= 0.0 { p[po + 1] } else { -p[po + 1] }
        out[o + 2] = if dz >= 0.0 { p[po + 2] } else { -p[po + 2] }
    } elif kind == CAPSULE {
        out[o + 2] = if dz >= 0.0 { p[po + 1] } else { -p[po + 1] }
    } elif kind == CYLINDER {
        let s: float = sqrt(dx * dx + dy * dy)
        if s > 1e-12 {
            out[o] = p[po] * dx / s
            out[o + 1] = p[po] * dy / s
        }
        out[o + 2] = if dz >= 0.0 { p[po + 1] } else { -p[po + 1] }
    } elif kind == CONE {
        let r: float = p[po]
        let hh: float = p[po + 1]
        let s: float = sqrt(dx * dx + dy * dy)
        let apex: float = dz * hh
        var rim: float = -dz * hh
        if s > 1e-12 { rim += r * s }
        if apex >= rim {
            out[o + 2] = hh
        } else {
            if s > 1e-12 {
                out[o] = r * dx / s
                out[o + 1] = r * dy / s
            }
            out[o + 2] = -hh
        }
    } elif kind == CONVEX or kind == TRIANGLE {
        let n: int = if kind == TRIANGLE { 3 } else { int(p[po]) }
        let base: int = if kind == TRIANGLE { po } else { po + 1 }
        var best: float = -1.0e300
        for i in 0..n {
            let x: float = p[base + 3 * i]
            let y: float = p[base + 3 * i + 1]
            let z: float = p[base + 3 * i + 2]
            let d: float = x * dx + y * dy + z * dz
            if d > best {
                best = d
                out[o] = x
                out[o + 1] = y
                out[o + 2] = z
            }
        }
    }
}

#: World support point of a posed shape (pose at t[to]) in world direction d, into out[o..].
@compile
pub fn world_support(
    kind: int,
    p: list[float],
    po: int,
    t: list[float],
    to: int,
    dx: float,
    dy: float,
    dz: float,
    out: list[float],
    o: int
) -> void {
    let lx: float = t[to] * dx + t[to + 4] * dy + t[to + 8] * dz
    let ly: float = t[to + 1] * dx + t[to + 5] * dy + t[to + 9] * dz
    let lz: float = t[to + 2] * dx + t[to + 6] * dy + t[to + 10] * dz
    support(kind, p, po, lx, ly, lz, out, o)
    let x: float = out[o]
    let y: float = out[o + 1]
    let z: float = out[o + 2]
    out[o] = t[to] * x + t[to + 1] * y + t[to + 2] * z + t[to + 3]
    out[o + 1] = t[to + 4] * x + t[to + 5] * y + t[to + 6] * z + t[to + 7]
    out[o + 2] = t[to + 8] * x + t[to + 9] * y + t[to + 10] * z + t[to + 11]
}

#: The radius added to a shape's core (sphere and capsule radius, else 0).
@compile
pub fn core_radius(kind: int, p: list[float], po: int) -> float {
    if kind == SPHERE or kind == CAPSULE { return p[po] }
    return 0.0
}

@compile
fn dot3(s: list[float], a: int, b: int) -> float {
    return s[a] * s[b] + s[a + 1] * s[b + 1] + s[a + 2] * s[b + 2]
}

#: Closest point to the origin on the simplex of `n` points in s[0..12] (with the A support points in
#: s[12..24]); keeps only the points that support it (reordering s), writes the point to s[24..27] and the
#: barycentric weights to s[28..32]; returns the new point count (0 when the origin is inside a tetrahedron).
@compile
pub fn closest_on_simplex(s: list[float], n: int) -> int {
    if n == 1 {
        s[24] = s[0]
        s[25] = s[1]
        s[26] = s[2]
        s[28] = 1.0
        return 1
    }
    if n == 2 {
        let abx: float = s[3] - s[0]
        let aby: float = s[4] - s[1]
        let abz: float = s[5] - s[2]
        let t0: float = -(s[0] * abx + s[1] * aby + s[2] * abz)
        let den: float = abx * abx + aby * aby + abz * abz
        if t0 <= 0.0 or den <= 1e-300 { return closest_on_simplex(s, 1) }
        if t0 >= den {
            move_point(s, 1, 0)
            return closest_on_simplex(s, 1)
        }
        let t: float = t0 / den
        s[24] = s[0] + abx * t
        s[25] = s[1] + aby * t
        s[26] = s[2] + abz * t
        s[28] = 1.0 - t
        s[29] = t
        return 2
    }
    if n == 3 { return closest_on_triangle(s) }
    return closest_on_tetra(s)
}

@compile
fn move_point(s: list[float], src: int, dst: int) -> void {
    for k in 0..3 {
        s[3 * dst + k] = s[3 * src + k]
        s[12 + 3 * dst + k] = s[12 + 3 * src + k]
    }
}

@compile
fn swap_points(s: list[float], a: int, b: int) -> void {
    for k in 0..3 {
        let t: float = s[3 * a + k]
        s[3 * a + k] = s[3 * b + k]
        s[3 * b + k] = t
        let u: float = s[12 + 3 * a + k]
        s[12 + 3 * a + k] = s[12 + 3 * b + k]
        s[12 + 3 * b + k] = u
    }
}

#: Ericson's closest point on triangle (points 0, 1, 2) to the origin, reducing to the supporting feature.
@compile
fn closest_on_triangle(s: list[float]) -> int {
    let ax: float = s[0]
    let ay: float = s[1]
    let az: float = s[2]
    let abx: float = s[3] - ax
    let aby: float = s[4] - ay
    let abz: float = s[5] - az
    let acx: float = s[6] - ax
    let acy: float = s[7] - ay
    let acz: float = s[8] - az
    let d1: float = -(abx * ax + aby * ay + abz * az)
    let d2: float = -(acx * ax + acy * ay + acz * az)
    if d1 <= 0.0 and d2 <= 0.0 { return closest_on_simplex(s, 1) }
    let bpx: float = -s[3]
    let bpy: float = -s[4]
    let bpz: float = -s[5]
    let d3: float = abx * bpx + aby * bpy + abz * bpz
    let d4: float = acx * bpx + acy * bpy + acz * bpz
    if d3 >= 0.0 and d4 <= d3 {
        move_point(s, 1, 0)
        return closest_on_simplex(s, 1)
    }
    let vc: float = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0 { return closest_on_simplex(s, 2) }
    let cpx: float = -s[6]
    let cpy: float = -s[7]
    let cpz: float = -s[8]
    let d5: float = abx * cpx + aby * cpy + abz * cpz
    let d6: float = acx * cpx + acy * cpy + acz * cpz
    if d6 >= 0.0 and d5 <= d6 {
        move_point(s, 2, 0)
        return closest_on_simplex(s, 1)
    }
    let vb: float = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0 {
        move_point(s, 2, 1)
        return closest_on_simplex(s, 2)
    }
    let va: float = d3 * d6 - d5 * d4
    if va <= 0.0 and d4 - d3 >= 0.0 and d5 - d6 >= 0.0 {
        move_point(s, 2, 0)
        return closest_on_simplex(s, 2)
    }
    let den: float = 1.0 / (va + vb + vc)
    let v: float = vb * den
    let w: float = vc * den
    s[24] = ax + abx * v + acx * w
    s[25] = ay + aby * v + acy * w
    s[26] = az + abz * v + acz * w
    s[28] = 1.0 - v - w
    s[29] = v
    s[30] = w
    return 3
}

@compile
fn tetra_side(s: list[float], a: int, b: int, c: int, d: int) -> bool {
    let abx: float = s[3 * b] - s[3 * a]
    let aby: float = s[3 * b + 1] - s[3 * a + 1]
    let abz: float = s[3 * b + 2] - s[3 * a + 2]
    let acx: float = s[3 * c] - s[3 * a]
    let acy: float = s[3 * c + 1] - s[3 * a + 1]
    let acz: float = s[3 * c + 2] - s[3 * a + 2]
    let nx: float = aby * acz - abz * acy
    let ny: float = abz * acx - abx * acz
    let nz: float = abx * acy - aby * acx
    let so: float = -(nx * s[3 * a] + ny * s[3 * a + 1] + nz * s[3 * a + 2])
    let sd: float = nx * (s[3 * d] - s[3 * a]) +
        ny * (s[3 * d + 1] - s[3 * a + 1]) +
        nz * (s[3 * d + 2] - s[3 * a + 2])
    return so * sd < 0.0
}

#: Closest point on tetrahedron 0..3 to the origin: 0 when inside, else the best face's result. Uses
#: s[96..152] as scratch.
@compile
fn closest_on_tetra(s: list[float]) -> int {
    for i in 0..24 { s[96 + i] = s[i] }
    var best: float = 1.0e300
    var best_n: int = -1
    var outside: bool = false
    let e1x: float = s[3] - s[0]
    let e1y: float = s[4] - s[1]
    let e1z: float = s[5] - s[2]
    let e2x: float = s[6] - s[0]
    let e2y: float = s[7] - s[1]
    let e2z: float = s[8] - s[2]
    let e3x: float = s[9] - s[0]
    let e3y: float = s[10] - s[1]
    let e3z: float = s[11] - s[2]
    var vol: float = e1x * (e2y * e3z - e2z * e3y) - e1y * (e2x * e3z - e2z * e3x) +
        e1z * (e2x * e3y - e2y * e3x)
    if vol < 0.0 { vol = -vol }
    let scale: float = e1x * e1x +
        e1y * e1y +
        e1z * e1z +
        (e2x * e2x + e2y * e2y + e2z * e2z) +
        (e3x * e3x + e3y * e3y + e3z * e3z)
    let flat: bool = vol <= 1e-12 * scale * sqrt(scale)
    for f in 0..4 {
        let a: int = if f == 3 { 1 } else { 0 }
        let b: int = if f == 0 or f == 1 { 1 } else { 2 }
        let c: int = if f == 0 { 2 } else { 3 }
        let d: int = if f == 0 { 3 } elif f == 1 { 2 } elif f == 2 { 1 } else { 0 }
        for i in 0..24 { s[i] = s[96 + i] }
        if flat or tetra_side(s, a, b, c, d) {
            outside = true
            for k in 0..3 {
                s[k] = s[96 + 3 * a + k]
                s[3 + k] = s[96 + 3 * b + k]
                s[6 + k] = s[96 + 3 * c + k]
                s[12 + k] = s[96 + 12 + 3 * a + k]
                s[15 + k] = s[96 + 12 + 3 * b + k]
                s[18 + k] = s[96 + 12 + 3 * c + k]
            }
            let m: int = closest_on_triangle(s)
            let dd: float = s[24] * s[24] + s[25] * s[25] + s[26] * s[26]
            if dd < best {
                best = dd
                best_n = m
                for i in 0..32 { s[120 + i] = s[i] }
            }
        }
    }
    if not outside {
        for i in 0..24 { s[i] = s[96 + i] }
        s[24] = 0.0
        s[25] = 0.0
        s[26] = 0.0
        return 0
    }
    for i in 0..32 { s[i] = s[120 + i] }
    return best_n
}

#: GJK distance between two posed convex shapes: the distance between their cores minus both radii, or -1
#: when the cores overlap; writes witness points to w[0..3] (on A) and w[3..6] (on B) when separated. `s` is
#: 160 floats of scratch.
@compile
pub fn gjk_distance(
    ka: int,
    pa: list[float],
    pao: int,
    ta: list[float],
    tao: int,
    kb: int,
    pb: list[float],
    pbo: int,
    tb: list[float],
    tbo: int,
    s: list[float],
    w: list[float]
) -> float {
    var dx: float = tb[tbo + 3] - ta[tao + 3]
    var dy: float = tb[tbo + 7] - ta[tao + 7]
    var dz: float = tb[tbo + 11] - ta[tao + 11]
    if dx * dx + dy * dy + dz * dz < 1e-24 { dx = 1.0 }
    world_support(ka, pa, pao, ta, tao, -dx, -dy, -dz, s, 12)
    world_support(kb, pb, pbo, tb, tbo, dx, dy, dz, s, 33)
    s[0] = s[12] - s[33]
    s[1] = s[13] - s[34]
    s[2] = s[14] - s[35]
    var n: int = 1
    var dist2: float = 1.0e300
    let ra: float = core_radius(ka, pa, pao)
    let rb: float = core_radius(kb, pb, pbo)
    for iter in 0..64 {
        n = closest_on_simplex(s, n)
        if n == 0 { return -1.0 }
        let vx: float = s[24]
        let vy: float = s[25]
        let vz: float = s[26]
        let vv: float = vx * vx + vy * vy + vz * vz
        if vv < 1e-20 { return -1.0 }
        world_support(ka, pa, pao, ta, tao, -vx, -vy, -vz, s, 36)
        world_support(kb, pb, pbo, tb, tbo, vx, vy, vz, s, 33)
        let wx: float = s[36] - s[33]
        let wy: float = s[37] - s[34]
        let wz: float = s[38] - s[35]
        let gap: float = vv - (vx * wx + vy * wy + vz * wz)
        var dup: bool = false
        for i in 0..n {
            if s[3 * i] == wx and s[3 * i + 1] == wy and s[3 * i + 2] == wz { dup = true }
        }
        if gap <= 1e-12 * vv + 1e-18 or dup or vv >= dist2 {
            var ax: float = 0.0
            var ay: float = 0.0
            var az: float = 0.0
            for i in 0..n {
                ax += s[28 + i] * s[12 + 3 * i]
                ay += s[28 + i] * s[12 + 3 * i + 1]
                az += s[28 + i] * s[12 + 3 * i + 2]
            }
            let d: float = sqrt(vv)
            w[0] = ax - vx / d * ra
            w[1] = ay - vy / d * ra
            w[2] = az - vz / d * ra
            w[3] = ax - vx + vx / d * rb
            w[4] = ay - vy + vy / d * rb
            w[5] = az - vz + vz / d * rb
            return d - ra - rb
        }
        dist2 = vv
        s[3 * n] = wx
        s[3 * n + 1] = wy
        s[3 * n + 2] = wz
        s[12 + 3 * n] = s[36]
        s[12 + 3 * n + 1] = s[37]
        s[12 + 3 * n + 2] = s[38]
        n += 1
    }
    return sqrt(dist2) - ra - rb
}

#: Bounding sphere of a shape in its own frame: center offset (x, y, z) and radius into out[o..o+4].
@compile
pub fn local_bound(kind: int, p: list[float], po: int, out: list[float], o: int) -> void {
    out[o] = 0.0
    out[o + 1] = 0.0
    out[o + 2] = 0.0
    if kind == SPHERE {
        out[o + 3] = p[po]
    } elif kind == BOX {
        out[o + 3] = sqrt(p[po] * p[po] + p[po + 1] * p[po + 1] + p[po + 2] * p[po + 2])
    } elif kind == CYLINDER or kind == CONE {
        out[o + 3] = sqrt(p[po] * p[po] + p[po + 1] * p[po + 1])
    } elif kind == CAPSULE {
        out[o + 3] = p[po] + p[po + 1]
    } else {
        let n: int = if kind == TRIANGLE { 3 } else { int(p[po]) }
        let base: int = if kind == TRIANGLE { po } else { po + 1 }
        var lo: list[float] = [1.0e300, 1.0e300, 1.0e300]
        var hi: list[float] = [-1.0e300, -1.0e300, -1.0e300]
        for i in 0..n {
            for k in 0..3 {
                let v: float = p[base + 3 * i + k]
                if v < lo[k] { lo[k] = v }
                if v > hi[k] { hi[k] = v }
            }
        }
        var r2: float = 0.0
        for k in 0..3 {
            out[o + k] = (lo[k] + hi[k]) * 0.5
        }
        for i in 0..n {
            var d2: float = 0.0
            for k in 0..3 {
                let e: float = p[base + 3 * i + k] - out[o + k]
                d2 += e * e
            }
            if d2 > r2 { r2 = d2 }
        }
        out[o + 3] = sqrt(r2)
    }
}

#: Whether a triangle mesh (local vertices `verts`, triangles `tris`, BVH spheres `node_sphere` (4 per node,
#: local), children `node_child` (2 per node, -1 for leaves) and leaf triangles `node_tri`), posed at tm[tmo],
#: comes within `margin` of the convex shape (kind, p, po) posed at tc[tco] whose world bounding sphere is
#: (bx, by, bz, br). `s` is 80 floats of scratch, `stack` at least 128 ints. Returns the minimum distance found
#: below `margin` (or a value >= margin when none is closer).
@compile
pub fn mesh_vs_convex(
    verts: list[float],
    tris: list[int],
    node_sphere: list[float],
    node_child: list[int],
    node_tri: list[int],
    tm: list[float],
    tmo: int,
    kind: int,
    p: list[float],
    po: int,
    tc: list[float],
    tco: int,
    bx: float,
    by: float,
    bz: float,
    br: float,
    margin: float,
    s: list[float],
    stack: list[int],
    identity: list[float]
) -> float {
    var best: float = margin
    var top: int = 1
    stack[0] = 0
    while top > 0 {
        top -= 1
        let nd: int = stack[top]
        let cx: float = node_sphere[4 * nd]
        let cy: float = node_sphere[4 * nd + 1]
        let cz: float = node_sphere[4 * nd + 2]
        let wx: float = tm[tmo] * cx + tm[tmo + 1] * cy + tm[tmo + 2] * cz + tm[tmo + 3] - bx
        let wy: float = tm[tmo + 4] * cx + tm[tmo + 5] * cy + tm[tmo + 6] * cz + tm[tmo + 7] - by
        let wz: float = tm[tmo + 8] * cx + tm[tmo + 9] * cy + tm[tmo + 10] * cz + tm[tmo + 11] - bz
        let reach: float = node_sphere[4 * nd + 3] + br + best
        if wx * wx + wy * wy + wz * wz > reach * reach { continue }
        if node_child[2 * nd] < 0 {
            let t: int = node_tri[nd]
            for k in 0..3 {
                let v: int = tris[3 * t + k]
                let x: float = verts[3 * v]
                let y: float = verts[3 * v + 1]
                let z: float = verts[3 * v + 2]
                s[40 + 3 * k] = tm[tmo] * x + tm[tmo + 1] * y + tm[tmo + 2] * z + tm[tmo + 3]
                s[41 + 3 * k] = tm[tmo + 4] * x + tm[tmo + 5] * y + tm[tmo + 6] * z + tm[tmo + 7]
                s[42 + 3 * k] = tm[tmo + 8] * x + tm[tmo + 9] * y + tm[tmo + 10] * z + tm[tmo + 11]
            }
            let d: float = gjk_distance(TRIANGLE, s, 40, identity, 0, kind, p, po, tc, tco, s, s)
            if d < best { best = d }
            if best < 0.0 { return best }
        } elif top + 2 <= stack.len() {
            stack[top] = node_child[2 * nd]
            stack[top + 1] = node_child[2 * nd + 1]
            top += 2
        }
    }
    return best
}

#: Whether two posed triangle meshes come within `margin`; same layout as `mesh_vs_convex` for each mesh.
#: `pairs` is a stack of at least 512 ints. Returns the minimum distance found below `margin`.
@compile
pub fn mesh_vs_mesh(
    va: list[float],
    ta: list[int],
    sa: list[float],
    ca: list[int],
    la: list[int],
    tma: list[float],
    tmao: int,
    vb: list[float],
    tb: list[int],
    sb: list[float],
    cb: list[int],
    lb: list[int],
    tmb: list[float],
    tmbo: int,
    margin: float,
    s: list[float],
    pairs: list[int],
    identity: list[float]
) -> float {
    var best: float = margin
    var top: int = 1
    pairs[0] = 0
    pairs[1] = 0
    while top > 0 {
        top -= 1
        let na: int = pairs[2 * top]
        let nb: int = pairs[2 * top + 1]
        let ax: float = sa[4 * na]
        let ay: float = sa[4 * na + 1]
        let az: float = sa[4 * na + 2]
        let bx: float = sb[4 * nb]
        let by: float = sb[4 * nb + 1]
        let bz: float = sb[4 * nb + 2]
        let wax: float = tma[tmao] * ax + tma[tmao + 1] * ay + tma[tmao + 2] * az + tma[tmao + 3]
        let way: float = tma[tmao + 4] * ax +
            tma[tmao + 5] * ay +
            tma[tmao + 6] * az +
            tma[tmao + 7]
        let waz: float = tma[tmao + 8] * ax +
            tma[tmao + 9] * ay +
            tma[tmao + 10] * az +
            tma[tmao + 11]
        let wbx: float = tmb[tmbo] * bx + tmb[tmbo + 1] * by + tmb[tmbo + 2] * bz + tmb[tmbo + 3]
        let wby: float = tmb[tmbo + 4] * bx +
            tmb[tmbo + 5] * by +
            tmb[tmbo + 6] * bz +
            tmb[tmbo + 7]
        let wbz: float = tmb[tmbo + 8] * bx +
            tmb[tmbo + 9] * by +
            tmb[tmbo + 10] * bz +
            tmb[tmbo + 11]
        let reach: float = sa[4 * na + 3] + sb[4 * nb + 3] + best
        let ddx: float = wax - wbx
        let ddy: float = way - wby
        let ddz: float = waz - wbz
        if ddx * ddx + ddy * ddy + ddz * ddz > reach * reach { continue }
        let leaf_a: bool = ca[2 * na] < 0
        let leaf_b: bool = cb[2 * nb] < 0
        if leaf_a and leaf_b {
            let t1: int = la[na]
            let t2: int = lb[nb]
            for k in 0..3 {
                let v1: int = ta[3 * t1 + k]
                let x1: float = va[3 * v1]
                let y1: float = va[3 * v1 + 1]
                let z1: float = va[3 * v1 + 2]
                s[40 + 3 * k] = tma[tmao] * x1 +
                    tma[tmao + 1] * y1 +
                    tma[tmao + 2] * z1 +
                    tma[tmao + 3]
                s[41 + 3 * k] = tma[tmao + 4] * x1 +
                    tma[tmao + 5] * y1 +
                    tma[tmao + 6] * z1 +
                    tma[tmao + 7]
                s[42 + 3 * k] = tma[tmao + 8] * x1 +
                    tma[tmao + 9] * y1 +
                    tma[tmao + 10] * z1 +
                    tma[tmao + 11]
                let v2: int = tb[3 * t2 + k]
                let x2: float = vb[3 * v2]
                let y2: float = vb[3 * v2 + 1]
                let z2: float = vb[3 * v2 + 2]
                s[50 + 3 * k] = tmb[tmbo] * x2 +
                    tmb[tmbo + 1] * y2 +
                    tmb[tmbo + 2] * z2 +
                    tmb[tmbo + 3]
                s[51 + 3 * k] = tmb[tmbo + 4] * x2 +
                    tmb[tmbo + 5] * y2 +
                    tmb[tmbo + 6] * z2 +
                    tmb[tmbo + 7]
                s[52 + 3 * k] = tmb[tmbo + 8] * x2 +
                    tmb[tmbo + 9] * y2 +
                    tmb[tmbo + 10] * z2 +
                    tmb[tmbo + 11]
            }
            let d: float = gjk_distance(
                TRIANGLE,
                s,
                40,
                identity,
                0,
                TRIANGLE,
                s,
                50,
                identity,
                0,
                s,
                s
            )
            if d < best { best = d }
            if best < 0.0 { return best }
        } elif top + 2 <= pairs.len() // 2 {
            if leaf_b or not leaf_a and sa[4 * na + 3] >= sb[4 * nb + 3] {
                pairs[2 * top] = ca[2 * na]
                pairs[2 * top + 1] = nb
                pairs[2 * top + 2] = ca[2 * na + 1]
                pairs[2 * top + 3] = nb
            } else {
                pairs[2 * top] = na
                pairs[2 * top + 1] = cb[2 * nb]
                pairs[2 * top + 2] = na
                pairs[2 * top + 3] = cb[2 * nb + 1]
            }
            top += 2
        }
    }
    return best
}
