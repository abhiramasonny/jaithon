#: Smooth multibody dynamics in reduced coordinates on flat arrays: forward kinematics, com-frame motion
#: subspaces, CRBA mass matrix, tree-sparse LDL, recursive Newton-Euler bias forces and Featherstone's ABA.
from std.math import sqrt
from .fmath import fsin, fcos

#: Forward kinematics: body, inertial and joint frames in the world from `qpos`.
@compile
pub fn kinematics(
    nbody: int,
    body_parent: list[int],
    body_jntadr: list[int],
    body_jntnum: list[int],
    body_pos: list[float],
    body_quat: list[float],
    body_ipos: list[float],
    body_iquat: list[float],
    jnt_type: list[int],
    jnt_qposadr: list[int],
    jnt_pos: list[float],
    jnt_axis: list[float],
    qpos0: list[float],
    qpos: list[float],
    xpos: list[float],
    xquat: list[float],
    xmat: list[float],
    xipos: list[float],
    ximat: list[float],
    xanchor: list[float],
    xaxis: list[float]
) -> void {
    xpos[0] = 0.0
    xpos[1] = 0.0
    xpos[2] = 0.0
    xquat[0] = 1.0
    xquat[1] = 0.0
    xquat[2] = 0.0
    xquat[3] = 0.0
    for b in 1..nbody {
        let ja = body_jntadr[b]
        let jn = body_jntnum[b]
        var px = 0.0
        var py = 0.0
        var pz = 0.0
        var qw = 1.0
        var qx = 0.0
        var qy = 0.0
        var qz = 0.0
        var free = false
        if jn == 1 {
            if jnt_type[ja] == 0 {
                let a = jnt_qposadr[ja]
                px = qpos[a]
                py = qpos[a + 1]
                pz = qpos[a + 2]
                qw = qpos[a + 3]
                qx = qpos[a + 4]
                qy = qpos[a + 5]
                qz = qpos[a + 6]
                let n = sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
                if n > 1e-15 {
                    qw = qw / n
                    qx = qx / n
                    qy = qy / n
                    qz = qz / n
                } else {
                    qw = 1.0
                    qx = 0.0
                    qy = 0.0
                    qz = 0.0
                }
                xanchor[3 * ja] = px
                xanchor[3 * ja + 1] = py
                xanchor[3 * ja + 2] = pz
                xaxis[3 * ja] = jnt_axis[3 * ja]
                xaxis[3 * ja + 1] = jnt_axis[3 * ja + 1]
                xaxis[3 * ja + 2] = jnt_axis[3 * ja + 2]
                free = true
            }
        }
        if not free {
            let p = body_parent[b]
            let lx = body_pos[3 * b]
            let ly = body_pos[3 * b + 1]
            let lz = body_pos[3 * b + 2]
            let bw = body_quat[4 * b]
            let bx = body_quat[4 * b + 1]
            let by = body_quat[4 * b + 2]
            let bz = body_quat[4 * b + 3]
            let pw = xquat[4 * p]
            let ppx = xquat[4 * p + 1]
            let ppy = xquat[4 * p + 2]
            let ppz = xquat[4 * p + 3]
            let (rx, ry, rz) = qrot(pw, ppx, ppy, ppz, lx, ly, lz)
            px = xpos[3 * p] + rx
            py = xpos[3 * p + 1] + ry
            pz = xpos[3 * p + 2] + rz
            qw = pw * bw - ppx * bx - ppy * by - ppz * bz
            qx = pw * bx + ppx * bw + ppy * bz - ppz * by
            qy = pw * by - ppx * bz + ppy * bw + ppz * bx
            qz = pw * bz + ppx * by - ppy * bx + ppz * bw
            for j in ja..ja + jn {
                let t = jnt_type[j]
                let a = jnt_qposadr[j]
                let jx = jnt_pos[3 * j]
                let jy = jnt_pos[3 * j + 1]
                let jz = jnt_pos[3 * j + 2]
                let ux = jnt_axis[3 * j]
                let uy = jnt_axis[3 * j + 1]
                let uz = jnt_axis[3 * j + 2]
                let (ax, ay, az) = qrot(qw, qx, qy, qz, jx, jy, jz)
                let ancx = ax + px
                let ancy = ay + py
                let ancz = az + pz
                let (wx, wy, wz) = qrot(qw, qx, qy, qz, ux, uy, uz)
                if t == 1 or t == 3 {
                    var lw = 1.0
                    var lqx = 0.0
                    var lqy = 0.0
                    var lqz = 0.0
                    if t == 1 {
                        lw = qpos[a]
                        lqx = qpos[a + 1]
                        lqy = qpos[a + 2]
                        lqz = qpos[a + 3]
                        let n = sqrt(lw * lw + lqx * lqx + lqy * lqy + lqz * lqz)
                        if n > 1e-15 {
                            lw = lw / n
                            lqx = lqx / n
                            lqy = lqy / n
                            lqz = lqz / n
                        } else {
                            lw = 1.0
                            lqx = 0.0
                            lqy = 0.0
                            lqz = 0.0
                        }
                    } else {
                        let half = 0.5 * (qpos[a] - qpos0[a])
                        let s = fsin(half)
                        lw = fcos(half)
                        lqx = ux * s
                        lqy = uy * s
                        lqz = uz * s
                    }
                    let nw = qw * lw - qx * lqx - qy * lqy - qz * lqz
                    let nx = qw * lqx + qx * lw + qy * lqz - qz * lqy
                    let ny = qw * lqy - qx * lqz + qy * lw + qz * lqx
                    let nz = qw * lqz + qx * lqy - qy * lqx + qz * lw
                    qw = nw
                    qx = nx
                    qy = ny
                    qz = nz
                    let (bx2, by2, bz2) = qrot(qw, qx, qy, qz, jx, jy, jz)
                    px = ancx - bx2
                    py = ancy - by2
                    pz = ancz - bz2
                } elif t == 2 {
                    let d = qpos[a] - qpos0[a]
                    px += wx * d
                    py += wy * d
                    pz += wz * d
                }
                xanchor[3 * j] = ancx
                xanchor[3 * j + 1] = ancy
                xanchor[3 * j + 2] = ancz
                xaxis[3 * j] = wx
                xaxis[3 * j + 1] = wy
                xaxis[3 * j + 2] = wz
            }
            let n = sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
            qw = qw / n
            qx = qx / n
            qy = qy / n
            qz = qz / n
        }
        xpos[3 * b] = px
        xpos[3 * b + 1] = py
        xpos[3 * b + 2] = pz
        xquat[4 * b] = qw
        xquat[4 * b + 1] = qx
        xquat[4 * b + 2] = qy
        xquat[4 * b + 3] = qz
    }
    for b in 0..nbody {
        let qw = xquat[4 * b]
        let qx = xquat[4 * b + 1]
        let qy = xquat[4 * b + 2]
        let qz = xquat[4 * b + 3]
        quat_mat(qw, qx, qy, qz, xmat, 9 * b)
        let (rx, ry, rz) = qrot(qw, qx, qy, qz, body_ipos[3 * b], body_ipos[3 * b + 1], body_ipos[3 * b + 2])
        xipos[3 * b] = xpos[3 * b] + rx
        xipos[3 * b + 1] = xpos[3 * b + 1] + ry
        xipos[3 * b + 2] = xpos[3 * b + 2] + rz
        let iw = body_iquat[4 * b]
        let ix = body_iquat[4 * b + 1]
        let iy = body_iquat[4 * b + 2]
        let iz = body_iquat[4 * b + 3]
        quat_mat(
            qw * iw - qx * ix - qy * iy - qz * iz,
            qw * ix + qx * iw + qy * iz - qz * iy,
            qw * iy - qx * iz + qy * iw + qz * ix,
            qw * iz + qx * iy - qy * ix + qz * iw,
            ximat,
            9 * b
        )
    }
}

#: Rotate (x, y, z) by the unit quaternion (w, a, b, c).
@compile
pub fn qrot(w: float, a: float, b: float, c: float, x: float, y: float, z: float) -> (float, float, float) {
    let tx = 2.0 * (b * z - c * y)
    let ty = 2.0 * (c * x - a * z)
    let tz = 2.0 * (a * y - b * x)
    return (x + w * tx + (b * tz - c * ty), y + w * ty + (c * tx - a * tz), z + w * tz + (a * ty - b * tx))
}

#: Write the row-major rotation matrix of quaternion (w, x, y, z) into `out[o:o+9]`.
@compile
pub fn quat_mat(w: float, x: float, y: float, z: float, out: list[float], o: int) -> void {
    let ww = w * w
    let xx = x * x
    let yy = y * y
    let zz = z * z
    out[o] = ww + xx - yy - zz
    out[o + 1] = 2.0 * (x * y - w * z)
    out[o + 2] = 2.0 * (x * z + w * y)
    out[o + 3] = 2.0 * (x * y + w * z)
    out[o + 4] = ww - xx + yy - zz
    out[o + 5] = 2.0 * (y * z - w * x)
    out[o + 6] = 2.0 * (x * z - w * y)
    out[o + 7] = 2.0 * (y * z + w * x)
    out[o + 8] = ww - xx - yy + zz
}

#: World poses of geoms from their bodies.
@compile
pub fn geom_frames(
    ngeom: int,
    geom_bodyid: list[int],
    geom_pos: list[float],
    geom_quat: list[float],
    xpos: list[float],
    xquat: list[float],
    geom_xpos: list[float],
    geom_xmat: list[float]
) -> void {
    for g in 0..ngeom {
        let b = geom_bodyid[g]
        let qw = xquat[4 * b]
        let qx = xquat[4 * b + 1]
        let qy = xquat[4 * b + 2]
        let qz = xquat[4 * b + 3]
        let (rx, ry, rz) = qrot(qw, qx, qy, qz, geom_pos[3 * g], geom_pos[3 * g + 1], geom_pos[3 * g + 2])
        geom_xpos[3 * g] = xpos[3 * b] + rx
        geom_xpos[3 * g + 1] = xpos[3 * b + 1] + ry
        geom_xpos[3 * g + 2] = xpos[3 * b + 2] + rz
        let gw = geom_quat[4 * g]
        let gx = geom_quat[4 * g + 1]
        let gy = geom_quat[4 * g + 2]
        let gz = geom_quat[4 * g + 3]
        quat_mat(
            qw * gw - qx * gx - qy * gy - qz * gz,
            qw * gx + qx * gw + qy * gz - qz * gy,
            qw * gy - qx * gz + qy * gw + qz * gx,
            qw * gz + qx * gy - qy * gx + qz * gw,
            geom_xmat,
            9 * g
        )
    }
}

#: Subtree centres of mass, com-frame body inertias `cinert` (10 per body) and dof motion subspaces `cdof` (6 per dof).
@compile
pub fn com_pos(
    nbody: int,
    njnt: int,
    body_parent: list[int],
    body_rootid: list[int],
    body_mass: list[float],
    body_subtreemass: list[float],
    body_inertia: list[float],
    jnt_type: list[int],
    jnt_bodyid: list[int],
    jnt_dofadr: list[int],
    xmat: list[float],
    xipos: list[float],
    ximat: list[float],
    xanchor: list[float],
    xaxis: list[float],
    subtree_com: list[float],
    cinert: list[float],
    cdof: list[float]
) -> void {
    for b in 0..nbody {
        let m = body_mass[b]
        subtree_com[3 * b] = xipos[3 * b] * m
        subtree_com[3 * b + 1] = xipos[3 * b + 1] * m
        subtree_com[3 * b + 2] = xipos[3 * b + 2] * m
    }
    for k in 1..nbody {
        let b = nbody - k
        let p = body_parent[b]
        if b > 0 {
            subtree_com[3 * p] += subtree_com[3 * b]
            subtree_com[3 * p + 1] += subtree_com[3 * b + 1]
            subtree_com[3 * p + 2] += subtree_com[3 * b + 2]
        }
    }
    for b in 0..nbody {
        let m = body_subtreemass[b]
        if m > 1e-15 {
            subtree_com[3 * b] = subtree_com[3 * b] / m
            subtree_com[3 * b + 1] = subtree_com[3 * b + 1] / m
            subtree_com[3 * b + 2] = subtree_com[3 * b + 2] / m
        } else {
            subtree_com[3 * b] = xipos[3 * b]
            subtree_com[3 * b + 1] = xipos[3 * b + 1]
            subtree_com[3 * b + 2] = xipos[3 * b + 2]
        }
    }
    for b in 0..nbody {
        let o = 9 * b
        let i0 = body_inertia[3 * b]
        let i1 = body_inertia[3 * b + 1]
        let i2 = body_inertia[3 * b + 2]
        let m = body_mass[b]
        let r = body_rootid[b]
        let dx = xipos[3 * b] - subtree_com[3 * r]
        let dy = xipos[3 * b + 1] - subtree_com[3 * r + 1]
        let dz = xipos[3 * b + 2] - subtree_com[3 * r + 2]
        let a00 = ximat[o]
        let a01 = ximat[o + 1]
        let a02 = ximat[o + 2]
        let a10 = ximat[o + 3]
        let a11 = ximat[o + 4]
        let a12 = ximat[o + 5]
        let a20 = ximat[o + 6]
        let a21 = ximat[o + 7]
        let a22 = ximat[o + 8]
        let c = 10 * b
        cinert[c] = a00 * a00 * i0 + a01 * a01 * i1 + a02 * a02 * i2 + m * (dy * dy + dz * dz)
        cinert[c + 1] = a10 * a10 * i0 + a11 * a11 * i1 + a12 * a12 * i2 + m * (dx * dx + dz * dz)
        cinert[c + 2] = a20 * a20 * i0 + a21 * a21 * i1 + a22 * a22 * i2 + m * (dx * dx + dy * dy)
        cinert[c + 3] = a00 * a10 * i0 + a01 * a11 * i1 + a02 * a12 * i2 - m * dx * dy
        cinert[c + 4] = a00 * a20 * i0 + a01 * a21 * i1 + a02 * a22 * i2 - m * dx * dz
        cinert[c + 5] = a10 * a20 * i0 + a11 * a21 * i1 + a12 * a22 * i2 - m * dy * dz
        cinert[c + 6] = m * dx
        cinert[c + 7] = m * dy
        cinert[c + 8] = m * dz
        cinert[c + 9] = m
    }
    for j in 0..njnt {
        let b = jnt_bodyid[j]
        let d = jnt_dofadr[j]
        let t = jnt_type[j]
        let r = body_rootid[b]
        let ox = subtree_com[3 * r] - xanchor[3 * j]
        let oy = subtree_com[3 * r + 1] - xanchor[3 * j + 1]
        let oz = subtree_com[3 * r + 2] - xanchor[3 * j + 2]
        if t == 0 or t == 1 {
            var rd = d
            if t == 0 {
                for k in 0..3 {
                    for e in 0..6 { cdof[6 * (d + k) + e] = 0.0 }
                    cdof[6 * (d + k) + 3 + k] = 1.0
                }
                rd = d + 3
            }
            for k in 0..3 {
                let ax = xmat[9 * b + k]
                let ay = xmat[9 * b + 3 + k]
                let az = xmat[9 * b + 6 + k]
                let q = 6 * (rd + k)
                cdof[q] = ax
                cdof[q + 1] = ay
                cdof[q + 2] = az
                cdof[q + 3] = ay * oz - az * oy
                cdof[q + 4] = az * ox - ax * oz
                cdof[q + 5] = ax * oy - ay * ox
            }
        } elif t == 2 {
            let q = 6 * d
            cdof[q] = 0.0
            cdof[q + 1] = 0.0
            cdof[q + 2] = 0.0
            cdof[q + 3] = xaxis[3 * j]
            cdof[q + 4] = xaxis[3 * j + 1]
            cdof[q + 5] = xaxis[3 * j + 2]
        } else {
            let ax = xaxis[3 * j]
            let ay = xaxis[3 * j + 1]
            let az = xaxis[3 * j + 2]
            let q = 6 * d
            cdof[q] = ax
            cdof[q + 1] = ay
            cdof[q + 2] = az
            cdof[q + 3] = ay * oz - az * oy
            cdof[q + 4] = az * ox - ax * oz
            cdof[q + 5] = ax * oy - ay * ox
        }
    }
}

#: Composite rigid body algorithm: the joint-space inertia `M` (dense nv x nv, both triangles) plus armature.
@compile
pub fn crb(
    nbody: int,
    nv: int,
    body_parent: list[int],
    dof_bodyid: list[int],
    dof_parentid: list[int],
    dof_armature: list[float],
    cinert: list[float],
    cdof: list[float],
    crb_: list[float],
    M: list[float]
) -> void {
    for k in 0..10 * nbody { crb_[k] = cinert[k] }
    for k in 1..nbody {
        let b = nbody - k
        let p = body_parent[b]
        if p > 0 {
            for e in 0..10 { crb_[10 * p + e] += crb_[10 * b + e] }
        }
    }
    for k in 0..nv * nv { M[k] = 0.0 }
    for i in 0..nv {
        let c = 10 * dof_bodyid[i]
        let q = 6 * i
        let v0 = cdof[q]
        let v1 = cdof[q + 1]
        let v2 = cdof[q + 2]
        let v3 = cdof[q + 3]
        let v4 = cdof[q + 4]
        let v5 = cdof[q + 5]
        let f0 = crb_[c] * v0 + crb_[c + 3] * v1 + crb_[c + 4] * v2 - crb_[c + 8] * v4 + crb_[c + 7] * v5
        let f1 = crb_[c + 3] * v0 + crb_[c + 1] * v1 + crb_[c + 5] * v2 + crb_[c + 8] * v3 - crb_[c + 6] * v5
        let f2 = crb_[c + 4] * v0 + crb_[c + 5] * v1 + crb_[c + 2] * v2 - crb_[c + 7] * v3 + crb_[c + 6] * v4
        let f3 = crb_[c + 8] * v1 - crb_[c + 7] * v2 + crb_[c + 9] * v3
        let f4 = crb_[c + 6] * v2 - crb_[c + 8] * v0 + crb_[c + 9] * v4
        let f5 = crb_[c + 7] * v0 - crb_[c + 6] * v1 + crb_[c + 9] * v5
        var j = i
        while j >= 0 {
            let r = 6 * j
            let x = cdof[r] * f0 + cdof[r + 1] * f1 + cdof[r + 2] * f2 + cdof[r + 3] * f3 + cdof[r + 4] * f4 +
                cdof[r + 5] * f5
            M[i * nv + j] = x
            M[j * nv + i] = x
            j = dof_parentid[j]
        }
        M[i * nv + i] += dof_armature[i]
    }
}

#: Tree-sparse LDL' factorization of `M + diag(extra)` into `L` (unit lower, row-major nv x nv) and `Dinv`.
@compile
pub fn factor(nv: int, dof_parentid: list[int], M: list[float], extra: list[float], L: list[float], Dinv: list[float]) -> void {
    for k in 0..nv * nv { L[k] = M[k] }
    for i in 0..nv { L[i * nv + i] += extra[i] }
    for t in 0..nv {
        let k = nv - 1 - t
        let dk = L[k * nv + k]
        let tmp = 1.0 / dk
        var i = dof_parentid[k]
        while i >= 0 {
            let a = L[k * nv + i] * tmp
            var j = i
            while j >= 0 {
                L[i * nv + j] -= a * L[k * nv + j]
                j = dof_parentid[j]
            }
            L[k * nv + i] = a
            i = dof_parentid[i]
        }
    }
    for i in 0..nv { Dinv[i] = 1.0 / L[i * nv + i] }
}

#: Solve `(L' D L) x = x` in place (MuJoCo's ordering: L is applied from the leaves).
@compile
pub fn solve(nv: int, dof_parentid: list[int], L: list[float], Dinv: list[float], x: list[float], o: int) -> void {
    for t in 0..nv {
        let i = nv - 1 - t
        let xi = x[o + i]
        if xi != 0.0 {
            var j = dof_parentid[i]
            while j >= 0 {
                x[o + j] -= L[i * nv + j] * xi
                j = dof_parentid[j]
            }
        }
    }
    for i in 0..nv { x[o + i] *= Dinv[i] }
    for i in 0..nv {
        var j = dof_parentid[i]
        var s = x[o + i]
        while j >= 0 {
            s -= L[i * nv + j] * x[o + j]
            j = dof_parentid[j]
        }
        x[o + i] = s
    }
}

#: Body com-frame velocities `cvel` and `cdof_dot` from `qvel`.
@compile
pub fn com_vel(
    nbody: int,
    body_parent: list[int],
    body_jntadr: list[int],
    body_jntnum: list[int],
    jnt_type: list[int],
    jnt_dofadr: list[int],
    qvel: list[float],
    cdof: list[float],
    cvel: list[float],
    cdof_dot: list[float]
) -> void {
    for e in 0..6 { cvel[e] = 0.0 }
    for b in 1..nbody {
        let p = body_parent[b]
        var w0 = cvel[6 * p]
        var w1 = cvel[6 * p + 1]
        var w2 = cvel[6 * p + 2]
        var l0 = cvel[6 * p + 3]
        var l1 = cvel[6 * p + 4]
        var l2 = cvel[6 * p + 5]
        let ja = body_jntadr[b]
        for j in ja..ja + body_jntnum[b] {
            let t = jnt_type[j]
            var d0 = jnt_dofadr[j]
            if t == 0 {
                for kk in 0..3 {
                    let qq = 6 * (d0 + kk)
                    for e in 0..6 { cdof_dot[qq + e] = 0.0 }
                    let v = qvel[d0 + kk]
                    l0 += cdof[qq + 3] * v
                    l1 += cdof[qq + 4] * v
                    l2 += cdof[qq + 5] * v
                }
                d0 = d0 + 3
            }
            let n = if t == 3 or t == 2 { 1 } else { 3 }
            for k in 0..n {
                let q = 6 * (d0 + k)
                let u0 = cdof[q]
                let u1 = cdof[q + 1]
                let u2 = cdof[q + 2]
                let u3 = cdof[q + 3]
                let u4 = cdof[q + 4]
                let u5 = cdof[q + 5]
                cdof_dot[q] = w1 * u2 - w2 * u1
                cdof_dot[q + 1] = w2 * u0 - w0 * u2
                cdof_dot[q + 2] = w0 * u1 - w1 * u0
                cdof_dot[q + 3] = l1 * u2 - l2 * u1 + w1 * u5 - w2 * u4
                cdof_dot[q + 4] = l2 * u0 - l0 * u2 + w2 * u3 - w0 * u5
                cdof_dot[q + 5] = l0 * u1 - l1 * u0 + w0 * u4 - w1 * u3
            }
            for k in 0..n {
                let q = 6 * (d0 + k)
                let v = qvel[d0 + k]
                w0 += cdof[q] * v
                w1 += cdof[q + 1] * v
                w2 += cdof[q + 2] * v
                l0 += cdof[q + 3] * v
                l1 += cdof[q + 4] * v
                l2 += cdof[q + 5] * v
            }
        }
        cvel[6 * b] = w0
        cvel[6 * b + 1] = w1
        cvel[6 * b + 2] = w2
        cvel[6 * b + 3] = l0
        cvel[6 * b + 4] = l1
        cvel[6 * b + 5] = l2
    }
}

#: Recursive Newton-Euler: `out` = M qacc + bias when `use_acc`, otherwise the bias (Coriolis, centrifugal, gravity).
@compile
pub fn rne(
    nbody: int,
    nv: int,
    body_parent: list[int],
    body_dofadr: list[int],
    body_dofnum: list[int],
    dof_bodyid: list[int],
    gravity: list[float],
    qvel: list[float],
    qacc: list[float],
    use_acc: bool,
    cinert: list[float],
    cdof: list[float],
    cdof_dot: list[float],
    cvel: list[float],
    cacc: list[float],
    cfrc: list[float],
    out: list[float]
) -> void {
    cacc[0] = 0.0
    cacc[1] = 0.0
    cacc[2] = 0.0
    cacc[3] = -gravity[1]
    cacc[4] = -gravity[2]
    cacc[5] = -gravity[3]
    for b in 1..nbody {
        let p = body_parent[b]
        for e in 0..6 { cacc[6 * b + e] = cacc[6 * p + e] }
        let da = body_dofadr[b]
        for d in da..da + body_dofnum[b] {
            let v = qvel[d]
            for e in 0..6 { cacc[6 * b + e] += cdof_dot[6 * d + e] * v }
            if use_acc {
                let a = qacc[d]
                for e in 0..6 { cacc[6 * b + e] += cdof[6 * d + e] * a }
            }
        }
    }
    for e in 0..6 { cfrc[e] = 0.0 }
    for b in 1..nbody {
        let c = 10 * b
        let q = 6 * b
        let v0 = cacc[q]
        let v1 = cacc[q + 1]
        let v2 = cacc[q + 2]
        let v3 = cacc[q + 3]
        let v4 = cacc[q + 4]
        let v5 = cacc[q + 5]
        let w0 = cvel[q]
        let w1 = cvel[q + 1]
        let w2 = cvel[q + 2]
        let w3 = cvel[q + 3]
        let w4 = cvel[q + 4]
        let w5 = cvel[q + 5]
        let i0 = cinert[c]
        let i1 = cinert[c + 1]
        let i2 = cinert[c + 2]
        let i3 = cinert[c + 3]
        let i4 = cinert[c + 4]
        let i5 = cinert[c + 5]
        let i6 = cinert[c + 6]
        let i7 = cinert[c + 7]
        let i8 = cinert[c + 8]
        let i9 = cinert[c + 9]
        let h0 = i0 * w0 + i3 * w1 + i4 * w2 - i8 * w4 + i7 * w5
        let h1 = i3 * w0 + i1 * w1 + i5 * w2 + i8 * w3 - i6 * w5
        let h2 = i4 * w0 + i5 * w1 + i2 * w2 - i7 * w3 + i6 * w4
        let h3 = i8 * w1 - i7 * w2 + i9 * w3
        let h4 = i6 * w2 - i8 * w0 + i9 * w4
        let h5 = i7 * w0 - i6 * w1 + i9 * w5
        cfrc[q] = i0 * v0 + i3 * v1 + i4 * v2 - i8 * v4 + i7 * v5 + (w1 * h2 - w2 * h1) + (w4 * h5 - w5 * h4)
        cfrc[q + 1] = i3 * v0 + i1 * v1 + i5 * v2 + i8 * v3 - i6 * v5 + (w2 * h0 - w0 * h2) + (w5 * h3 - w3 * h5)
        cfrc[q + 2] = i4 * v0 + i5 * v1 + i2 * v2 - i7 * v3 + i6 * v4 + (w0 * h1 - w1 * h0) + (w3 * h4 - w4 * h3)
        cfrc[q + 3] = i8 * v1 - i7 * v2 + i9 * v3 + (w1 * h5 - w2 * h4)
        cfrc[q + 4] = i6 * v2 - i8 * v0 + i9 * v4 + (w2 * h3 - w0 * h5)
        cfrc[q + 5] = i7 * v0 - i6 * v1 + i9 * v5 + (w0 * h4 - w1 * h3)
    }
    for k in 1..nbody {
        let b = nbody - k
        let p = body_parent[b]
        if p > 0 {
            for e in 0..6 { cfrc[6 * p + e] += cfrc[6 * b + e] }
        }
    }
    for d in 0..nv {
        let b = dof_bodyid[d]
        var s = 0.0
        for e in 0..6 { s += cdof[6 * d + e] * cfrc[6 * b + e] }
        out[d] = s
    }
}

#: Featherstone's articulated-body algorithm in the com frame: `qacc` = (M + diag(extra))^-1 `tau`, with
#: the velocity product terms already folded into `tau` (pass tau = f - bias); 21 floats per body of scratch in `ia`.
@compile
pub fn aba(
    nbody: int,
    nv: int,
    body_parent: list[int],
    body_dofadr: list[int],
    body_dofnum: list[int],
    dof_armature: list[float],
    extra: list[float],
    cinert: list[float],
    cdof: list[float],
    tau: list[float],
    ia: list[float],
    pa: list[float],
    u: list[float],
    dinv: list[float],
    acc: list[float],
    qacc: list[float]
) -> void {
    for b in 0..nbody {
        let c = 10 * b
        let o = 36 * b
        let i0 = cinert[c]
        let i1 = cinert[c + 1]
        let i2 = cinert[c + 2]
        let i3 = cinert[c + 3]
        let i4 = cinert[c + 4]
        let i5 = cinert[c + 5]
        let i6 = cinert[c + 6]
        let i7 = cinert[c + 7]
        let i8 = cinert[c + 8]
        let m = cinert[c + 9]
        ia[o] = i0
        ia[o + 1] = i3
        ia[o + 2] = i4
        ia[o + 3] = 0.0
        ia[o + 4] = -i8
        ia[o + 5] = i7
        ia[o + 6] = i3
        ia[o + 7] = i1
        ia[o + 8] = i5
        ia[o + 9] = i8
        ia[o + 10] = 0.0
        ia[o + 11] = -i6
        ia[o + 12] = i4
        ia[o + 13] = i5
        ia[o + 14] = i2
        ia[o + 15] = -i7
        ia[o + 16] = i6
        ia[o + 17] = 0.0
        ia[o + 18] = 0.0
        ia[o + 19] = i8
        ia[o + 20] = -i7
        ia[o + 21] = m
        ia[o + 22] = 0.0
        ia[o + 23] = 0.0
        ia[o + 24] = -i8
        ia[o + 25] = 0.0
        ia[o + 26] = i6
        ia[o + 27] = 0.0
        ia[o + 28] = m
        ia[o + 29] = 0.0
        ia[o + 30] = i7
        ia[o + 31] = -i6
        ia[o + 32] = 0.0
        ia[o + 33] = 0.0
        ia[o + 34] = 0.0
        ia[o + 35] = m
        for e in 0..6 { pa[6 * b + e] = 0.0 }
    }
    for k in 1..nbody {
        let b = nbody - k
        let o = 36 * b
        let da = body_dofadr[b]
        let dn = body_dofnum[b]
        for t in 0..dn {
            let d = da + dn - 1 - t
            let q = 6 * d
            for r in 0..6 {
                var s = 0.0
                for c in 0..6 { s += ia[o + 6 * r + c] * cdof[q + c] }
                u[q + r] = s
            }
            var dd = dof_armature[d] + extra[d]
            var f = tau[d]
            for r in 0..6 {
                dd += cdof[q + r] * u[q + r]
                f -= cdof[q + r] * pa[6 * b + r]
            }
            let di = 1.0 / dd
            dinv[d] = di
            acc[d] = f
            for r in 0..6 {
                let ur = u[q + r] * di
                for c in 0..6 { ia[o + 6 * r + c] -= ur * u[q + c] }
                pa[6 * b + r] += ur * f
            }
        }
        let p = body_parent[b]
        if p > 0 {
            let op = 36 * p
            for e in 0..36 { ia[op + e] += ia[o + e] }
            for e in 0..6 { pa[6 * p + e] += pa[6 * b + e] }
        }
    }
    for b in 1..nbody {
        let p = body_parent[b]
        let da = body_dofadr[b]
        let dn = body_dofnum[b]
        for e in 0..6 { ia[36 * b + e] = if p > 0 { ia[36 * p + e] } else { 0.0 } }
        for d in da..da + dn {
            let q = 6 * d
            var s = acc[d]
            for r in 0..6 { s -= u[q + r] * ia[36 * b + r] }
            let a = s * dinv[d]
            qacc[d] = a
            for r in 0..6 { ia[36 * b + r] += cdof[q + r] * a }
        }
    }
}
