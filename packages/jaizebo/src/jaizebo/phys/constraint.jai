#: Constraint rows in MuJoCo's soft convex formulation: dof friction loss, joint limits and contacts (pyramidal or
#: elliptic cones), each with its Jacobian on the dofs it touches, reference acceleration `aref` and regularizer `D = 1/R`.

pub const EFC_EQUALITY: int = 0
pub const EFC_FRICTION: int = 1
pub const EFC_LIMIT: int = 2
pub const EFC_FRICTIONLESS: int = 3
pub const EFC_PYRAMIDAL: int = 4
pub const EFC_ELLIPTIC: int = 5

pub const CON_STRIDE: int = 32

@compile
fn _ipow(x: float, p: float) -> float {
    var r = 1.0
    var k = 0.0
    while k + 0.5 < p {
        r *= x
        k += 1.0
    }
    return r
}

#: Impedance-scaled regularizer and reference acceleration of one row: returns (D, aref).
@compile
pub fn row_params(
    timestep: float,
    pos_aref: float,
    pos_imp: float,
    vel: float,
    invweight: float,
    s0: float,
    s1: float,
    d0: float,
    d1: float,
    width_: float,
    mid_: float,
    power_: float
) -> (float, float) {
    let timeconst = if s0 > 0.0 { max(s0, 2.0 * timestep) } else { s0 }
    let dmin = min(max(d0, 0.0001), 0.9999)
    let dmax = min(max(d1, 0.0001), 0.9999)
    let width = max(1e-15, width_)
    let mid = min(max(mid_, 0.0001), 0.9999)
    let power = max(1.0, power_)
    var k = 1.0 / (dmax * dmax * timeconst * timeconst * s1 * s1)
    var b = 2.0 / (dmax * timeconst)
    if s0 <= 0.0 { k = -s0 / (dmax * dmax) }
    if s1 <= 0.0 { b = -s1 / dmax }
    let x = (if pos_imp < 0.0 { -pos_imp } else { pos_imp }) / width
    var imp = dmax
    if x <= 1.0 {
        var y = 0.0
        if x < mid {
            y = _ipow(x, power) / _ipow(mid, power - 1.0)
        } else {
            y = 1.0 - _ipow(1.0 - x, power) / _ipow(1.0 - mid, power - 1.0)
        }
        imp = min(max(dmin + y * (dmax - dmin), dmin), dmax)
    }
    let d = 1.0 / max(invweight * (1.0 - imp) / imp, 1e-15)
    return (d, -k * imp * pos_aref - b * vel)
}

#: Build all rows. Contacts come packed `CON_STRIDE` floats each in `con` (see `collide.jai`).
#: Returns the row count, or -1 when `cap` rows or `nv` nonzeros per row would be exceeded.
@compile
pub fn make_rows(
    nv: int,
    njnt: int,
    ncon: int,
    cap: int,
    cone: int,
    timestep: float,
    impratio: float,
    jnt_type: list[int],
    jnt_qposadr: list[int],
    jnt_dofadr: list[int],
    jnt_limited: list[int],
    jnt_range: list[float],
    jnt_margin: list[float],
    jnt_solref: list[float],
    jnt_solimp: list[float],
    dof_frictionloss: list[float],
    dof_invweight0: list[float],
    dof_solref: list[float],
    dof_solimp: list[float],
    dof_parentid: list[int],
    body_lastdof: list[int],
    body_rootid: list[int],
    body_invweight0: list[float],
    geom_bodyid: list[int],
    qpos: list[float],
    qvel: list[float],
    subtree_com: list[float],
    cdof: list[float],
    con: list[float],
    efc_type: list[int],
    efc_id: list[int],
    efc_nnz: list[int],
    efc_ind: list[int],
    efc_J: list[float],
    efc_D: list[float],
    efc_aref: list[float],
    efc_floss: list[float],
    efc_mu: list[float],
    con_efc: list[int],
    chain: list[int],
    jac: list[float]
) -> int {
    var n = 0
    for d in 0..nv {
        let fl = dof_frictionloss[d]
        if fl > 0.0 {
            if n >= cap { return -1 }
            efc_type[n] = 1
            efc_id[n] = d
            efc_nnz[n] = 1
            efc_ind[n * nv] = d
            efc_J[n * nv] = 1.0
            let (dd, ar) = row_params(
                timestep,
                0.0,
                0.0,
                qvel[d],
                dof_invweight0[d],
                dof_solref[2 * d],
                dof_solref[2 * d + 1],
                dof_solimp[5 * d],
                dof_solimp[5 * d + 1],
                dof_solimp[5 * d + 2],
                dof_solimp[5 * d + 3],
                dof_solimp[5 * d + 4]
            )
            efc_D[n] = dd
            efc_aref[n] = ar
            efc_floss[n] = fl
            efc_mu[n] = 0.0
            n += 1
        }
    }
    for j in 0..njnt {
        let t = jnt_type[j]
        if jnt_limited[j] == 0 or t < 2 { continue }
        let q = qpos[jnt_qposadr[j]]
        let dmin = q - jnt_range[2 * j]
        let dmaxv = jnt_range[2 * j + 1] - q
        let pos = min(dmin, dmaxv) - jnt_margin[j]
        if pos < 0.0 {
            if n >= cap { return -1 }
            let d = jnt_dofadr[j]
            let sgn = if dmin < dmaxv { 1.0 } else { -1.0 }
            efc_type[n] = 2
            efc_id[n] = j
            efc_nnz[n] = 1
            efc_ind[n * nv] = d
            efc_J[n * nv] = sgn
            let (dd, ar) = row_params(
                timestep,
                pos,
                pos,
                sgn * qvel[d],
                dof_invweight0[d],
                jnt_solref[2 * j],
                jnt_solref[2 * j + 1],
                jnt_solimp[5 * j],
                jnt_solimp[5 * j + 1],
                jnt_solimp[5 * j + 2],
                jnt_solimp[5 * j + 3],
                jnt_solimp[5 * j + 4]
            )
            efc_D[n] = dd
            efc_aref[n] = ar
            efc_floss[n] = 0.0
            efc_mu[n] = 0.0
            n += 1
        }
    }
    let impinv = 1.0 / impratio
    for c in 0..ncon {
        let o = c * 32
        let dist = con[o]
        let incl = con[o + 26]
        let pos = dist - incl
        con_efc[c] = -1
        if pos >= 0.0 { continue }
        let dim = int(con[o + 27])
        let g1 = int(con[o + 28])
        let g2 = int(con[o + 29])
        let b1 = geom_bodyid[g1]
        let b2 = geom_bodyid[g2]
        var nnz = 0
        var d1 = body_lastdof[b1]
        var d2 = body_lastdof[b2]
        while d1 >= 0 or d2 >= 0 {
            let da = max(d1, d2)
            if d1 == da and d2 == da {
                while d1 >= 0 {
                    chain[nnz] = d1
                    nnz += 1
                    d1 = dof_parentid[d1]
                }
                d2 = -1
            } else {
                chain[nnz] = da
                nnz += 1
                if d1 == da { d1 = dof_parentid[d1] }
                if d2 == da { d2 = dof_parentid[d2] }
            }
        }
        let px = con[o + 1]
        let py = con[o + 2]
        let pz = con[o + 3]
        let r1 = body_rootid[b1]
        let r2 = body_rootid[b2]
        for k in 0..nnz {
            let d = chain[k]
            let q = 6 * d
            let s1 = if _affects(d, body_lastdof[b1], dof_parentid) { 1.0 } else { 0.0 }
            let s2 = if _affects(d, body_lastdof[b2], dof_parentid) { 1.0 } else { 0.0 }
            let w0 = cdof[q]
            let w1 = cdof[q + 1]
            let w2 = cdof[q + 2]
            let ox1 = px - subtree_com[3 * r1]
            let oy1 = py - subtree_com[3 * r1 + 1]
            let oz1 = pz - subtree_com[3 * r1 + 2]
            let ox2 = px - subtree_com[3 * r2]
            let oy2 = py - subtree_com[3 * r2 + 1]
            let oz2 = pz - subtree_com[3 * r2 + 2]
            let j1x = cdof[q + 3] + w1 * oz1 - w2 * oy1
            let j1y = cdof[q + 4] + w2 * ox1 - w0 * oz1
            let j1z = cdof[q + 5] + w0 * oy1 - w1 * ox1
            let j2x = cdof[q + 3] + w1 * oz2 - w2 * oy2
            let j2y = cdof[q + 4] + w2 * ox2 - w0 * oz2
            let j2z = cdof[q + 5] + w0 * oy2 - w1 * ox2
            jac[6 * k] = s2 * j2x - s1 * j1x
            jac[6 * k + 1] = s2 * j2y - s1 * j1y
            jac[6 * k + 2] = s2 * j2z - s1 * j1z
            jac[6 * k + 3] = (s2 - s1) * w0
            jac[6 * k + 4] = (s2 - s1) * w1
            jac[6 * k + 5] = (s2 - s1) * w2
        }
        let nrow = if cone == 1 { dim } elif dim == 1 { 1 } else { 2 * (dim - 1) }
        if n + nrow > cap { return -1 }
        con_efc[c] = n
        let mu0 = con[o + 13]
        var invw = body_invweight0[2 * b1] + body_invweight0[2 * b2]
        let ctype = if dim == 1 { 3 } elif cone == 1 { 5 } else { 4 }
        if cone == 0 and dim > 1 { invw = (invw + mu0 * mu0 * invw) * 2.0 * mu0 * mu0 * impinv }
        for r in 0..nrow {
            let row = n + r
            efc_type[row] = ctype
            efc_id[row] = c
            efc_nnz[row] = nnz
            var vel = 0.0
            for k in 0..nnz {
                var v = 0.0
                if cone == 1 or dim == 1 {
                    let fr = if r < 3 { r } else { r - 3 }
                    let base = if r < 3 { 0 } else { 3 }
                    v = jac[6 * k + base] * con[o + 4 + 3 * fr] + jac[6 * k + base + 1] * con[o + 5 + 3 * fr] +
                        jac[6 * k + base + 2] * con[o + 6 + 3 * fr]
                } else {
                    let nrm = jac[6 * k] * con[o + 4] + jac[6 * k + 1] * con[o + 5] + jac[6 * k + 2] * con[o + 6]
                    let dd = r // 2 + 1
                    let fr = con[o + 12 + dd]
                    let sg = if r % 2 == 0 { fr } else { -fr }
                    let fi = if dd <= 2 { dd } else { dd - 3 }
                    let base = if dd <= 2 { 0 } else { 3 }
                    let t = jac[6 * k + base] * con[o + 4 + 3 * fi] + jac[6 * k + base + 1] * con[o + 5 + 3 * fi] +
                        jac[6 * k + base + 2] * con[o + 6 + 3 * fi]
                    v = nrm + sg * t
                }
                efc_ind[row * nv + k] = chain[k]
                efc_J[row * nv + k] = v
                vel += v * qvel[chain[k]]
            }
            var w = invw
            var pa = pos
            var sr0 = con[o + 18]
            var sr1 = con[o + 19]
            if cone == 1 and r > 0 {
                w = w * impinv
                if r > 1 {
                    let fi = con[o + 12 + r]
                    w = w * mu0 * mu0 / (fi * fi)
                }
                pa = 0.0
                if con[o + 30] != 0.0 or con[o + 31] != 0.0 {
                    sr0 = con[o + 30]
                    sr1 = con[o + 31]
                }
            }
            let (dd, ar) = row_params(
                timestep,
                pa,
                pos,
                vel,
                w,
                sr0,
                sr1,
                con[o + 20],
                con[o + 21],
                con[o + 22],
                con[o + 23],
                con[o + 24]
            )
            efc_D[row] = dd
            efc_aref[row] = ar
            efc_floss[row] = 0.0
            efc_mu[row] = mu0
        }
        n += nrow
    }
    return n
}

@compile
fn _affects(d: int, last: int, dof_parentid: list[int]) -> bool {
    var x = last
    while x >= 0 {
        if x == d { return true }
        if x < d { return false }
        x = dof_parentid[x]
    }
    return false
}
