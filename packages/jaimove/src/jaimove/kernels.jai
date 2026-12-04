#: Typed-tier kernels on rigid transforms stored as 12 floats (row-major 3x3 rotation, then translation in
#: each row: r00 r01 r02 tx r10 r11 r12 ty r20 r21 r22 tz) in flat lists, and forward kinematics of a tree.
from std.math import sin, cos, sqrt

pub const FIXED: int = 0
pub const REVOLUTE: int = 1
pub const CONTINUOUS: int = 2
pub const PRISMATIC: int = 3
pub const PLANAR: int = 4
pub const FLOATING: int = 5

#: out[o..o+12] = a[ai..] * b[bi..].
@compile
pub fn compose(a: list[float], ai: int, b: list[float], bi: int, out: list[float], o: int) -> void {
    for r in 0..3 {
        let a0: float = a[ai + 4 * r]
        let a1: float = a[ai + 4 * r + 1]
        let a2: float = a[ai + 4 * r + 2]
        let a3: float = a[ai + 4 * r + 3]
        out[o + 4 * r] = a0 * b[bi] + a1 * b[bi + 4] + a2 * b[bi + 8]
        out[o + 4 * r + 1] = a0 * b[bi + 1] + a1 * b[bi + 5] + a2 * b[bi + 9]
        out[o + 4 * r + 2] = a0 * b[bi + 2] + a1 * b[bi + 6] + a2 * b[bi + 10]
        out[o + 4 * r + 3] = a0 * b[bi + 3] + a1 * b[bi + 7] + a2 * b[bi + 11] + a3
    }
}

#: The motion of a joint: rotation by `q` about unit `axis` (revolute, continuous) or translation along it
#: (prismatic), as 12 floats into out[o..].
@compile
pub fn joint_motion(
    kind: int,
    ax: float,
    ay: float,
    az: float,
    q: float,
    out: list[float],
    o: int
) -> void {
    for i in 0..12 { out[o + i] = 0.0 }
    out[o] = 1.0
    out[o + 5] = 1.0
    out[o + 10] = 1.0
    if kind == PRISMATIC {
        out[o + 3] = ax * q
        out[o + 7] = ay * q
        out[o + 11] = az * q
    } elif kind == REVOLUTE or kind == CONTINUOUS {
        let c: float = cos(q)
        let s: float = sin(q)
        let t: float = 1.0 - c
        out[o] = t * ax * ax + c
        out[o + 1] = t * ax * ay - s * az
        out[o + 2] = t * ax * az + s * ay
        out[o + 4] = t * ax * ay + s * az
        out[o + 5] = t * ay * ay + c
        out[o + 6] = t * ay * az - s * ax
        out[o + 8] = t * ax * az - s * ay
        out[o + 9] = t * ay * az + s * ax
        out[o + 10] = t * az * az + c
    }
}

#: The motion of a planar (x, y, theta) or floating (x, y, z, qx, qy, qz, qw) joint from `vars` at `v`.
@compile
pub fn multi_motion(kind: int, vars: list[float], v: int, out: list[float], o: int) -> void {
    for i in 0..12 { out[o + i] = 0.0 }
    if kind == PLANAR {
        let c: float = cos(vars[v + 2])
        let s: float = sin(vars[v + 2])
        out[o] = c
        out[o + 1] = -s
        out[o + 3] = vars[v]
        out[o + 4] = s
        out[o + 5] = c
        out[o + 7] = vars[v + 1]
        out[o + 10] = 1.0
        return
    }
    var x: float = vars[v + 3]
    var y: float = vars[v + 4]
    var z: float = vars[v + 5]
    var w: float = vars[v + 6]
    let n: float = sqrt(x * x + y * y + z * z + w * w)
    if n > 0.0 {
        x = x / n
        y = y / n
        z = z / n
        w = w / n
    } else {
        w = 1.0
    }
    out[o] = 1.0 - 2.0 * (y * y + z * z)
    out[o + 1] = 2.0 * (x * y - z * w)
    out[o + 2] = 2.0 * (x * z + y * w)
    out[o + 3] = vars[v]
    out[o + 4] = 2.0 * (x * y + z * w)
    out[o + 5] = 1.0 - 2.0 * (x * x + z * z)
    out[o + 6] = 2.0 * (y * z - x * w)
    out[o + 7] = vars[v + 1]
    out[o + 8] = 2.0 * (x * z - y * w)
    out[o + 9] = 2.0 * (y * z + x * w)
    out[o + 10] = 1.0 - 2.0 * (x * x + y * y)
    out[o + 11] = vars[v + 2]
}

#: Global transforms of every link (12 floats each into `links`) from all variable positions `vars`. Joint j
#: (in tree order) has `kind[j]`, `parent[j]` (parent link index, -1 for the root), `child[j]`, its origin at
#: origin[12 j], unit axis at axis[3 j], first variable first[j] (-1 when fixed), and mimic: when mimic_of[j] >= 0
#: the position is mimic_mul[j] * vars[first[mimic_of[j]]] + mimic_off[j]. `scratch` holds 24 floats.
@compile
pub fn forward_kinematics(
    vars: list[float],
    kind: list[int],
    parent: list[int],
    child: list[int],
    origin: list[float],
    axis: list[float],
    first: list[int],
    mimic_of: list[int],
    mimic_mul: list[float],
    mimic_off: list[float],
    root: int,
    links: list[float],
    scratch: list[float]
) -> void {
    for i in 0..12 { links[12 * root + i] = 0.0 }
    links[12 * root] = 1.0
    links[12 * root + 5] = 1.0
    links[12 * root + 10] = 1.0
    for j in 0..kind.len() {
        let k: int = kind[j]
        if k == PLANAR or k == FLOATING {
            multi_motion(k, vars, first[j], scratch, 0)
        } else {
            var q: float = 0.0
            if k != FIXED {
                q = vars[first[j]]
                if mimic_of[j] >= 0 { q = mimic_mul[j] * vars[first[mimic_of[j]]] + mimic_off[j] }
            }
            joint_motion(k, axis[3 * j], axis[3 * j + 1], axis[3 * j + 2], q, scratch, 0)
        }
        compose(origin, 12 * j, scratch, 0, scratch, 12)
        if parent[j] < 0 {
            for i in 0..12 { links[12 * child[j] + i] = scratch[12 + i] }
        } else {
            compose(links, 12 * parent[j], scratch, 12, links, 12 * child[j])
        }
    }
}
