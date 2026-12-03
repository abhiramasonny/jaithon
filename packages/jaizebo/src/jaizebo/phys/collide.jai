#: Collision driver: broadphase candidates, MuJoCo's pair filters (contype/conaffinity, welds, parent-child,
#: excludes), narrowphase dispatch and contact parameter mixing into packed contacts (`constraint.CON_STRIDE` floats).
from std.math import sqrt
from .model import Model
import .narrow as nw
import .broad as br

@compile
fn _keep(
    g1: int,
    g2: int,
    filterparent: bool,
    geom_bodyid: list[int],
    geom_contype: list[int],
    geom_conaffinity: list[int],
    body_parent: list[int],
    body_weldid: list[int],
    pair_exclude: list[int],
    nexclude: int
) -> bool {
    if (geom_contype[g1] & geom_conaffinity[g2]) == 0 and (geom_contype[g2] & geom_conaffinity[g1]) == 0 { return false }
    let b1 = geom_bodyid[g1]
    let b2 = geom_bodyid[g2]
    let w1 = body_weldid[b1]
    let w2 = body_weldid[b2]
    if w1 == w2 { return false }
    if filterparent and w1 != 0 and w2 != 0 {
        if w1 == body_weldid[body_parent[w2]] or w2 == body_weldid[body_parent[w1]] { return false }
    }
    for k in 0..nexclude {
        let e1 = pair_exclude[2 * k]
        let e2 = pair_exclude[2 * k + 1]
        if (e1 == b1 and e2 == b2) or (e1 == b2 and e2 == b1) { return false }
    }
    return true
}

#: Narrowphase over candidate pairs and mixing of contact parameters; returns the contact count or -1 when `cap` is hit.
@compile
pub fn collide_pairs(
    npair: int,
    pairs: list[int],
    cap: int,
    filterparent: bool,
    nexclude: int,
    geom_type: list[int],
    geom_bodyid: list[int],
    geom_contype: list[int],
    geom_conaffinity: list[int],
    geom_condim: list[int],
    geom_priority: list[int],
    geom_dataid: list[int],
    geom_size: list[float],
    geom_friction: list[float],
    geom_margin: list[float],
    geom_gap: list[float],
    geom_solmix: list[float],
    geom_solref: list[float],
    geom_solimp: list[float],
    geom_rbound: list[float],
    body_parent: list[int],
    body_weldid: list[int],
    pair_exclude: list[int],
    mesh_vertadr: list[int],
    mesh_vertnum: list[int],
    mesh_vert: list[float],
    mesh_faceadr: list[int],
    mesh_facenum: list[int],
    mesh_face: list[int],
    geom_xpos: list[float],
    geom_xmat: list[float],
    nout: list[float],
    con: list[float],
    bvh_adr: list[int],
    bvh_box: list[float],
    bvh_node: list[int],
    scratch: list[float],
    iscratch: list[int]
) -> int {
    var n = 0
    for p in 0..npair {
        var g1 = pairs[2 * p]
        var g2 = pairs[2 * p + 1]
        if not _keep(g1, g2, filterparent, geom_bodyid, geom_contype, geom_conaffinity, body_parent, body_weldid, pair_exclude, nexclude) {
            continue
        }
        if geom_type[g1] > geom_type[g2] {
            let t = g1
            g1 = g2
            g2 = t
        }
        let margin = max(geom_margin[g1], geom_margin[g2])
        let gap = max(geom_gap[g1], geom_gap[g2])
        if geom_type[g1] != 0 and geom_type[g2] != 8 and geom_type[g1] != 8 {
            let dx = geom_xpos[3 * g1] - geom_xpos[3 * g2]
            let dy = geom_xpos[3 * g1 + 1] - geom_xpos[3 * g2 + 1]
            let dz = geom_xpos[3 * g1 + 2] - geom_xpos[3 * g2 + 2]
            let r = geom_rbound[g1] + geom_rbound[g2] + margin
            if dx * dx + dy * dy + dz * dz > r * r { continue }
        }
        let k = nw.narrowphase(
            g1,
            g2,
            geom_type,
            geom_size,
            geom_xpos,
            geom_xmat,
            geom_dataid,
            mesh_vertadr,
            mesh_vertnum,
            mesh_vert,
            mesh_faceadr,
            mesh_facenum,
            mesh_face,
            margin,
            nout,
            0,
            8,
            bvh_adr,
            bvh_box,
            bvh_node,
            scratch,
            iscratch
        )
        if k == 0 { continue }
        if n + k > cap { return -1 }
        let p1 = geom_priority[g1]
        let p2 = geom_priority[g2]
        var dim = max(geom_condim[g1], geom_condim[g2])
        var f0 = max(geom_friction[3 * g1], geom_friction[3 * g2])
        var f1 = max(geom_friction[3 * g1 + 1], geom_friction[3 * g2 + 1])
        var f2 = max(geom_friction[3 * g1 + 2], geom_friction[3 * g2 + 2])
        var mix = 0.5
        let s1 = geom_solmix[g1]
        let s2 = geom_solmix[g2]
        if s1 >= 1e-15 and s2 >= 1e-15 {
            mix = s1 / (s1 + s2)
        } elif s1 < 1e-15 and s2 >= 1e-15 {
            mix = 0.0
        } elif s1 >= 1e-15 and s2 < 1e-15 {
            mix = 1.0
        }
        if p1 != p2 {
            let g = if p1 > p2 { g1 } else { g2 }
            dim = geom_condim[g]
            f0 = geom_friction[3 * g]
            f1 = geom_friction[3 * g + 1]
            f2 = geom_friction[3 * g + 2]
            mix = if p1 > p2 { 1.0 } else { 0.0 }
        }
        var sr0 = mix * geom_solref[2 * g1] + (1.0 - mix) * geom_solref[2 * g2]
        var sr1 = mix * geom_solref[2 * g1 + 1] + (1.0 - mix) * geom_solref[2 * g2 + 1]
        if p1 == p2 and (geom_solref[2 * g1] <= 0.0 or geom_solref[2 * g2] <= 0.0) {
            sr0 = min(geom_solref[2 * g1], geom_solref[2 * g2])
            sr1 = min(geom_solref[2 * g1 + 1], geom_solref[2 * g2 + 1])
        }
        for c in 0..k {
            let o = 32 * (n + c)
            let i = 7 * c
            let nx = nout[i + 4]
            let ny = nout[i + 5]
            let nz = nout[i + 6]
            con[o] = nout[i]
            con[o + 1] = nout[i + 1]
            con[o + 2] = nout[i + 2]
            con[o + 3] = nout[i + 3]
            con[o + 4] = nx
            con[o + 5] = ny
            con[o + 6] = nz
            var tx = 0.0
            var ty = 0.0
            var tz = 0.0
            if ny < 0.5 and ny > -0.5 { ty = 1.0 } else { tz = 1.0 }
            let dd = tx * nx + ty * ny + tz * nz
            tx -= dd * nx
            ty -= dd * ny
            tz -= dd * nz
            let tn = sqrt(tx * tx + ty * ty + tz * tz)
            tx = tx / tn
            ty = ty / tn
            tz = tz / tn
            con[o + 7] = tx
            con[o + 8] = ty
            con[o + 9] = tz
            con[o + 10] = ny * tz - nz * ty
            con[o + 11] = nz * tx - nx * tz
            con[o + 12] = nx * ty - ny * tx
            con[o + 13] = f0
            con[o + 14] = f0
            con[o + 15] = f1
            con[o + 16] = f2
            con[o + 17] = f2
            con[o + 18] = sr0
            con[o + 19] = sr1
            for e in 0..5 { con[o + 20 + e] = mix * geom_solimp[5 * g1 + e] + (1.0 - mix) * geom_solimp[5 * g2 + e] }
            con[o + 25] = margin
            con[o + 26] = margin - gap
            con[o + 27] = float(dim)
            con[o + 28] = float(g1)
            con[o + 29] = float(g2)
            con[o + 30] = 0.0
            con[o + 31] = 0.0
        }
        n += k
    }
    return n
}

#: Per-world collision scratch: AABBs, the persistent sweep order and candidate pairs.
pub class Collider {
    pub var aabb: list[float]
    pub var order: list[int]
    pub var pairs: list[int]
    pub var pair_cap: int
    pub var nout: list[float]
    pub var npair: int
    pub var bvh_adr: list[int]
    pub var bvh_box: list[float]
    pub var bvh_node: list[int]
    pub var scratch: list[float]
    pub var iscratch: list[int]

    pub fn init(self, m: Model) {
        self.bvh_adr = [0] * max(1, m.nmesh)
        self.bvh_box = [0.0]
        self.bvh_node = [0]
        self.scratch = [0.0] * nw.SCRATCH_F
        self.iscratch = [0] * nw.SCRATCH_I
        let n = max(1, m.ngeom)
        self.aabb = [0.0] * (6 * n)
        self.order = [0] * n
        for i in 0..n { self.order[i] = i }
        self.pair_cap = max(64, 4 * n)
        self.pairs = [0] * (2 * self.pair_cap)
        self.nout = [0.0] * (7 * 8)
        self.npair = 0
    }

    #: Collide the world's current geom poses into `w.con`; returns the contact count or -1 if `w.con` is full.
    pub fn collide(self, w: any) -> int {
        let m: Model = w.model
        if m.ngeom < 2 { return 0 }
        br.geom_aabb(m.ngeom, m.geom_type, m.geom_size, m.geom_rbound, m.geom_margin, w.geom_xpos, w.geom_xmat, self.aabb)
        loop {
            self.npair = br.sweep_and_prune(m.ngeom, self.aabb, self.order, self.pairs, self.pair_cap)
            if self.npair >= 0 { break }
            self.pair_cap *= 2
            self.pairs = [0] * (2 * self.pair_cap)
        }
        return collide_pairs(
            self.npair,
            self.pairs,
            w.con_cap,
            m.filterparent,
            m.pair_exclude.len() / 2,
            m.geom_type,
            m.geom_bodyid,
            m.geom_contype,
            m.geom_conaffinity,
            m.geom_condim,
            m.geom_priority,
            m.geom_dataid,
            m.geom_size,
            m.geom_friction,
            m.geom_margin,
            m.geom_gap,
            m.geom_solmix,
            m.geom_solref,
            m.geom_solimp,
            m.geom_rbound,
            m.body_parent,
            m.body_weldid,
            m.pair_exclude,
            m.mesh_vertadr,
            m.mesh_vertnum,
            m.mesh_vert,
            m.mesh_faceadr,
            m.mesh_facenum,
            m.mesh_face,
            w.geom_xpos,
            w.geom_xmat,
            self.nout,
            w.con,
            self.bvh_adr,
            self.bvh_box,
            self.bvh_node,
            self.scratch,
            self.iscratch
        )
    }
}
