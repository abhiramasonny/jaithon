#: Every compiled kernel of the physics step in one module, so the whole step is a single compiled call
#: (the typed tier only calls compiled code within a module): math, dynamics, constraints, solver, integrator, collision.
from std.math import sqrt, floor, fabs

@compile
fn _kcos(x: float) -> float {
    let z: float = x * x
    let r: float = z *
        (4.16666666666666019037e-02 + z * (-1.38888888888741095749e-03 + z * (2.48015872894767294178e-05 + z * (-2.75573143513906633035e-07 + z * (2.08757232129817482790e-09 + z * -1.13596475577881948265e-11)))))
    return 1.0 - (0.5 * z - z * r)
}

@compile
fn _ksin(x: float) -> float {
    let z: float = x * x
    let v: float = z * x
    let r: float = 8.33333333332248946124e-03 +
        z * (-1.98412698298579493134e-04 + z * (2.75573137070700676789e-06 + z * (-2.50507602534068634195e-08 + z * 1.58969099521155010221e-10)))
    return x + v * (-1.66666666666666324348e-01 + z * r)
}

#: sin(x) in float64.
@compile
pub fn fsin(x: float) -> float {
    let fn_: float = floor(x * 6.36619772367581382433e-01 + 0.5)
    let y: float = (x - fn_ * 1.57079632673412561417e+00) - fn_ * 6.07710050650619224932e-11
    let q: int = int(fn_) & 3
    if q == 0 { return _ksin(y) }
    if q == 1 { return _kcos(y) }
    if q == 2 { return -_ksin(y) }
    return -_kcos(y)
}

#: cos(x) in float64.
@compile
pub fn fcos(x: float) -> float {
    let fn_: float = floor(x * 6.36619772367581382433e-01 + 0.5)
    let y: float = (x - fn_ * 1.57079632673412561417e+00) - fn_ * 6.07710050650619224932e-11
    let q: int = int(fn_) & 3
    if q == 0 { return _kcos(y) }
    if q == 1 { return -_ksin(y) }
    if q == 2 { return -_kcos(y) }
    return _ksin(y)
}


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
            let tx1 = 2.0 * (ppy * lz - ppz * ly)
            let ty1 = 2.0 * (ppz * lx - ppx * lz)
            let tz1 = 2.0 * (ppx * ly - ppy * lx)
            let rx = lx + pw * tx1 + (ppy * tz1 - ppz * ty1)
            let ry = ly + pw * ty1 + (ppz * tx1 - ppx * tz1)
            let rz = lz + pw * tz1 + (ppx * ty1 - ppy * tx1)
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
                let tx2 = 2.0 * (qy * jz - qz * jy)
                let ty2 = 2.0 * (qz * jx - qx * jz)
                let tz2 = 2.0 * (qx * jy - qy * jx)
                let ax = jx + qw * tx2 + (qy * tz2 - qz * ty2)
                let ay = jy + qw * ty2 + (qz * tx2 - qx * tz2)
                let az = jz + qw * tz2 + (qx * ty2 - qy * tx2)
                let ancx = ax + px
                let ancy = ay + py
                let ancz = az + pz
                let tx3 = 2.0 * (qy * uz - qz * uy)
                let ty3 = 2.0 * (qz * ux - qx * uz)
                let tz3 = 2.0 * (qx * uy - qy * ux)
                let wx = ux + qw * tx3 + (qy * tz3 - qz * ty3)
                let wy = uy + qw * ty3 + (qz * tx3 - qx * tz3)
                let wz = uz + qw * tz3 + (qx * ty3 - qy * tx3)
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
                    let tx4 = 2.0 * (qy * jz - qz * jy)
                    let ty4 = 2.0 * (qz * jx - qx * jz)
                    let tz4 = 2.0 * (qx * jy - qy * jx)
                    let bx2 = jx + qw * tx4 + (qy * tz4 - qz * ty4)
                    let by2 = jy + qw * ty4 + (qz * tx4 - qx * tz4)
                    let bz2 = jz + qw * tz4 + (qx * ty4 - qy * tx4)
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
        let tx5 = 2.0 * (qy * body_ipos[3 * b + 2] - qz * body_ipos[3 * b + 1])
        let ty5 = 2.0 * (qz * body_ipos[3 * b] - qx * body_ipos[3 * b + 2])
        let tz5 = 2.0 * (qx * body_ipos[3 * b + 1] - qy * body_ipos[3 * b])
        let rx = body_ipos[3 * b] + qw * tx5 + (qy * tz5 - qz * ty5)
        let ry = body_ipos[3 * b + 1] + qw * ty5 + (qz * tx5 - qx * tz5)
        let rz = body_ipos[3 * b + 2] + qw * tz5 + (qx * ty5 - qy * tx5)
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
        let tx6 = 2.0 * (qy * geom_pos[3 * g + 2] - qz * geom_pos[3 * g + 1])
        let ty6 = 2.0 * (qz * geom_pos[3 * g] - qx * geom_pos[3 * g + 2])
        let tz6 = 2.0 * (qx * geom_pos[3 * g + 1] - qy * geom_pos[3 * g])
        let rx = geom_pos[3 * g] + qw * tx6 + (qy * tz6 - qz * ty6)
        let ry = geom_pos[3 * g + 1] + qw * ty6 + (qz * tx6 - qx * tz6)
        let rz = geom_pos[3 * g + 2] + qw * tz6 + (qx * ty6 - qy * tx6)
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

#: Impedance-scaled regularizer `out_D[row]` and reference acceleration `out_aref[row]` of one row.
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
    power_: float,
    out_D: list[float],
    out_aref: list[float],
    row: int
) -> void {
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
    out_D[row] = 1.0 / max(invweight * (1.0 - imp) / imp, 1e-15)
    out_aref[row] = -k * imp * pos_aref - b * vel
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
            row_params(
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
                dof_solimp[5 * d + 4],
                efc_D,
                efc_aref,
                n
            )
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
            row_params(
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
                jnt_solimp[5 * j + 4],
                efc_D,
                efc_aref,
                n
            )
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
            row_params(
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
                con[o + 24],
                efc_D,
                efc_aref,
                row
            )
            efc_floss[row] = 0.0
            efc_mu[row] = if cone == 1 and r > 0 { con[o + 12 + r] } else { mu0 }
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


pub const ST_SATISFIED: int = 0
pub const ST_QUADRATIC: int = 1
pub const ST_LINEARNEG: int = 2
pub const ST_LINEARPOS: int = 3

#: `out[r] = J_r . x` for every row.
@compile
pub fn jmul(nefc: int, nv: int, efc_nnz: list[int], efc_ind: list[int], efc_J: list[float], x: list[float], out: list[float]) -> void {
    for r in 0..nefc {
        var s = 0.0
        let b = r * nv
        for k in 0..efc_nnz[r] { s += efc_J[b + k] * x[efc_ind[b + k]] }
        out[r] = s
    }
}

#: `out = J' f`.
@compile
pub fn jtmul(nefc: int, nv: int, efc_nnz: list[int], efc_ind: list[int], efc_J: list[float], f: list[float], out: list[float]) -> void {
    for i in 0..nv { out[i] = 0.0 }
    for r in 0..nefc {
        let fr = f[r]
        if fr == 0.0 { continue }
        let b = r * nv
        for k in 0..efc_nnz[r] { out[efc_ind[b + k]] += efc_J[b + k] * fr }
    }
}

#: `out = M x` for the dense symmetric `M`.
@compile
pub fn mulm(nv: int, M: list[float], x: list[float], out: list[float]) -> void {
    for i in 0..nv {
        var s = 0.0
        let b = i * nv
        for j in 0..nv { s += M[b + j] * x[j] }
        out[i] = s
    }
}

#: Length of the elliptic contact block starting at row `r` (rows of one contact are consecutive).
@compile
fn _ell_dim(nefc: int, r: int, efc_type: list[int], efc_id: list[int]) -> int {
    var e = r + 1
    while e < nefc and efc_type[e] == 5 and efc_id[e] == efc_id[r] { e += 1 }
    return e - r
}

#: Zone of an elliptic contact at `x = jaref + alpha jv`: 0 top (no force), 1 bottom (all rows quadratic), 2 cone.
@compile
fn _ell_zone(r: int, dim: int, alpha: float, mu: float, efc_mu: list[float], jaref: list[float], jv: list[float]) -> int {
    let n = (jaref[r] + alpha * jv[r]) * mu
    var tt = 0.0
    for j in 1..dim {
        let u = (jaref[r + j] + alpha * jv[r + j]) * efc_mu[r + j]
        tt += u * u
    }
    let t = sqrt(tt)
    if n >= mu * t or (t <= 0.0 and n >= 0.0) { return 0 }
    if mu * n + t <= 0.0 or (t <= 0.0 and n < 0.0) { return 1 }
    return 2
}

#: Row forces, states and total row cost at the current `jaref`.
@compile
pub fn update_rows(
    nefc: int,
    impratio: float,
    efc_type: list[int],
    efc_id: list[int],
    efc_D: list[float],
    efc_floss: list[float],
    efc_mu: list[float],
    jaref: list[float],
    force: list[float],
    state: list[int]
) -> float {
    var cost = 0.0
    var r = 0
    while r < nefc {
        let t = efc_type[r]
        let d = efc_D[r]
        let x = jaref[r]
        if t == 5 {
            let dim = _ell_dim(nefc, r, efc_type, efc_id)
            let mu = efc_mu[r] / sqrt(impratio)
            let zone = _ell_zone(r, dim, 0.0, mu, efc_mu, jaref, jaref)
            if zone == 0 {
                for j in 0..dim {
                    force[r + j] = 0.0
                    state[r + j] = 0
                }
            } elif zone == 1 {
                for j in 0..dim {
                    let dj = efc_D[r + j]
                    let xj = jaref[r + j]
                    force[r + j] = -dj * xj
                    state[r + j] = 1
                    cost += 0.5 * dj * xj * xj
                }
            } else {
                let n = x * mu
                var tt = 0.0
                for j in 1..dim {
                    let u = jaref[r + j] * efc_mu[r + j]
                    tt += u * u
                }
                let tn = sqrt(tt)
                let dm = d / (mu * mu * (1.0 + mu * mu))
                let nmt = n - mu * tn
                let fn_ = -dm * nmt * mu
                force[r] = fn_
                state[r] = 4
                cost += 0.5 * dm * nmt * nmt
                for j in 1..dim {
                    force[r + j] = -(fn_ / tn) * jaref[r + j] * efc_mu[r + j] * efc_mu[r + j]
                    state[r + j] = 4
                }
            }
            r += dim
            continue
        }
        if t == 0 {
            force[r] = -d * x
            state[r] = 1
            cost += 0.5 * d * x * x
        } elif t == 1 {
            let f = efc_floss[r]
            let rf = f / d
            if x <= -rf {
                force[r] = f
                state[r] = 2
                cost += -f * (0.5 * rf + x)
            } elif x >= rf {
                force[r] = -f
                state[r] = 3
                cost += -f * (0.5 * rf - x)
            } else {
                force[r] = -d * x
                state[r] = 1
                cost += 0.5 * d * x * x
            }
        } elif x < 0.0 {
            force[r] = -d * x
            state[r] = 1
            cost += 0.5 * d * x * x
        } else {
            force[r] = 0.0
            state[r] = 0
        }
        r += 1
    }
    return cost
}

#: Cone Hessian of elliptic contact rows `r..r+dim` in jaref space into `hc` (dim x dim).
@compile
fn _cone_hess(r: int, dim: int, alpha: float, mu: float, efc_D: list[float], efc_mu: list[float], jaref: list[float], jv: list[float], hc: list[float]) -> void {
    let n = (jaref[r] + alpha * jv[r]) * mu
    var tt = 0.0
    for j in 1..dim {
        let u = (jaref[r + j] + alpha * jv[r + j]) * efc_mu[r + j]
        tt += u * u
    }
    let tn = sqrt(tt)
    let dm = efc_D[r] / (mu * mu * (1.0 + mu * mu))
    let nmt = n - mu * tn
    hc[0] = dm * mu * mu
    for j in 1..dim {
        let u = (jaref[r + j] + alpha * jv[r + j]) * efc_mu[r + j]
        let gj = -mu * u * efc_mu[r + j] / tn
        hc[j] = dm * mu * gj
        hc[j * dim] = dm * mu * gj
    }
    for j in 1..dim {
        let uj = (jaref[r + j] + alpha * jv[r + j]) * efc_mu[r + j]
        let gj = -mu * uj * efc_mu[r + j] / tn
        for q in 1..dim {
            let uq = (jaref[r + q] + alpha * jv[r + q]) * efc_mu[r + q]
            let gq = -mu * uq * efc_mu[r + q] / tn
            var ht = -efc_mu[r + j] * efc_mu[r + q] * uj * uq / (tn * tn * tn)
            if j == q { ht += efc_mu[r + j] * efc_mu[r + j] / tn }
            hc[j * dim + q] = dm * (gj * gq - nmt * mu * ht)
        }
    }
}

#: `H = M + J' D J` over quadratic rows plus the cone blocks, factored in place as lower Cholesky; false if not positive.
@compile
pub fn hessian(
    nv: int,
    nefc: int,
    impratio: float,
    M: list[float],
    efc_type: list[int],
    efc_id: list[int],
    efc_nnz: list[int],
    efc_ind: list[int],
    efc_J: list[float],
    efc_D: list[float],
    efc_mu: list[float],
    jaref: list[float],
    state: list[int],
    hc: list[float],
    H: list[float]
) -> bool {
    for k in 0..nv * nv { H[k] = M[k] }
    var r = 0
    while r < nefc {
        if state[r] == 4 {
            let dim = _ell_dim(nefc, r, efc_type, efc_id)
            let mu = efc_mu[r] / sqrt(impratio)
            _cone_hess(r, dim, 0.0, mu, efc_D, efc_mu, jaref, jaref, hc)
            let b0 = r * nv
            let n = efc_nnz[r]
            for a in 0..n {
                let ia = efc_ind[b0 + a]
                for c in 0..n {
                    let ic = efc_ind[b0 + c]
                    if ic > ia { continue }
                    var s = 0.0
                    for i in 0..dim {
                        let ji = efc_J[(r + i) * nv + a]
                        if ji == 0.0 { continue }
                        for j in 0..dim { s += ji * hc[i * dim + j] * efc_J[(r + j) * nv + c] }
                    }
                    H[ia * nv + ic] += s
                }
            }
            r += dim
            continue
        }
        if state[r] == 1 {
            let d = efc_D[r]
            let b = r * nv
            let n = efc_nnz[r]
            for a in 0..n {
                let ia = efc_ind[b + a]
                let va = d * efc_J[b + a]
                for c in 0..n {
                    let ic = efc_ind[b + c]
                    if ic <= ia { H[ia * nv + ic] += va * efc_J[b + c] }
                }
            }
        }
        r += 1
    }
    for j in 0..nv {
        var s = H[j * nv + j]
        for k in 0..j { s -= H[j * nv + k] * H[j * nv + k] }
        if s <= 1e-15 { return false }
        let ljj = sqrt(s)
        H[j * nv + j] = ljj
        let inv = 1.0 / ljj
        for i in j + 1..nv {
            var t = H[i * nv + j]
            for k in 0..j { t -= H[i * nv + k] * H[j * nv + k] }
            H[i * nv + j] = t * inv
        }
    }
    return true
}

#: Solve `L L' x = b` in place (`L` from `hessian`).
@compile
pub fn chol_solve(nv: int, H: list[float], x: list[float]) -> void {
    for i in 0..nv {
        var s = x[i]
        for k in 0..i { s -= H[i * nv + k] * x[k] }
        x[i] = s / H[i * nv + i]
    }
    for t in 0..nv {
        let i = nv - 1 - t
        var s = x[i]
        for k in i + 1..nv { s -= H[k * nv + i] * x[k] }
        x[i] = s / H[i * nv + i]
    }
}

@compile
fn _ls_grad(
    nefc: int,
    impratio: float,
    alpha: float,
    quad_a: float,
    quad_b: float,
    efc_type: list[int],
    efc_id: list[int],
    efc_D: list[float],
    efc_floss: list[float],
    efc_mu: list[float],
    jaref: list[float],
    jv: list[float]
) -> float {
    var g = quad_a * alpha + quad_b
    var r = 0
    while r < nefc {
        let t = efc_type[r]
        let d = efc_D[r]
        let v = jv[r]
        let x = jaref[r] + alpha * v
        if t == 5 {
            let dim = _ell_dim(nefc, r, efc_type, efc_id)
            let mu = efc_mu[r] / sqrt(impratio)
            let zone = _ell_zone(r, dim, alpha, mu, efc_mu, jaref, jv)
            if zone == 1 {
                for j in 0..dim { g += efc_D[r + j] * (jaref[r + j] + alpha * jv[r + j]) * jv[r + j] }
            } elif zone == 2 {
                let n = x * mu
                var tt = 0.0
                var dt = 0.0
                for j in 1..dim {
                    let fj = efc_mu[r + j]
                    let u = (jaref[r + j] + alpha * jv[r + j]) * fj
                    tt += u * u
                    dt += u * fj * jv[r + j]
                }
                let tn = sqrt(tt)
                let dm = d / (mu * mu * (1.0 + mu * mu))
                let nmt = n - mu * tn
                g += dm * nmt * (mu * v - mu * dt / tn)
            }
            r += dim
            continue
        }
        if t == 0 {
            g += d * x * v
        } elif t == 1 {
            let f = efc_floss[r]
            let rf = f / d
            if x <= -rf {
                g -= f * v
            } elif x >= rf {
                g += f * v
            } else {
                g += d * x * v
            }
        } elif x < 0.0 {
            g += d * x * v
        }
        r += 1
    }
    return g
}

@compile
fn _ls_hess(
    nefc: int,
    impratio: float,
    alpha: float,
    quad_a: float,
    efc_type: list[int],
    efc_id: list[int],
    efc_D: list[float],
    efc_floss: list[float],
    efc_mu: list[float],
    jaref: list[float],
    jv: list[float],
    hc: list[float]
) -> float {
    var h = quad_a
    var r = 0
    while r < nefc {
        let t = efc_type[r]
        let d = efc_D[r]
        let v = jv[r]
        let x = jaref[r] + alpha * v
        if t == 5 {
            let dim = _ell_dim(nefc, r, efc_type, efc_id)
            let mu = efc_mu[r] / sqrt(impratio)
            let zone = _ell_zone(r, dim, alpha, mu, efc_mu, jaref, jv)
            if zone == 1 {
                for j in 0..dim { h += efc_D[r + j] * jv[r + j] * jv[r + j] }
            } elif zone == 2 {
                _cone_hess(r, dim, alpha, mu, efc_D, efc_mu, jaref, jv, hc)
                for i in 0..dim {
                    for j in 0..dim { h += jv[r + i] * hc[i * dim + j] * jv[r + j] }
                }
            }
            r += dim
            continue
        }
        if t == 0 {
            h += d * v * v
        } elif t == 1 {
            let rf = efc_floss[r] / d
            if x > -rf and x < rf { h += d * v * v }
        } elif x < 0.0 {
            h += d * v * v
        }
        r += 1
    }
    return h
}

#: Exact minimizer along `search` of the convex cost: safeguarded Newton on its directional derivative.
@compile
pub fn linesearch(
    nefc: int,
    nv: int,
    impratio: float,
    efc_type: list[int],
    efc_id: list[int],
    efc_D: list[float],
    efc_floss: list[float],
    efc_mu: list[float],
    jaref: list[float],
    jv: list[float],
    search: list[float],
    mv: list[float],
    ma: list[float],
    qfrc_smooth: list[float],
    hc: list[float],
    scale: float,
    tol: float
) -> float {
    var qa = 0.0
    var qb = 0.0
    var snorm = 0.0
    for i in 0..nv {
        qa += search[i] * mv[i]
        qb += search[i] * (ma[i] - qfrc_smooth[i])
        snorm += search[i] * search[i]
    }
    if snorm < 1e-30 { return 0.0 }
    let gtol = tol * sqrt(snorm) / scale
    var lo = 0.0
    var hi = -1.0
    let g0 = _ls_grad(nefc, impratio, 0.0, qa, qb, efc_type, efc_id, efc_D, efc_floss, efc_mu, jaref, jv)
    if g0 >= 0.0 { return 0.0 }
    var a = 0.0
    var g = g0
    var h = _ls_hess(nefc, impratio, 0.0, qa, efc_type, efc_id, efc_D, efc_floss, efc_mu, jaref, jv, hc)
    for _it in 0..60 {
        var next = if h > 0.0 { a - g / h } else { a + 1.0 }
        if hi >= 0.0 and (next <= lo or next >= hi) { next = 0.5 * (lo + hi) }
        if next <= lo { next = lo + 0.5 * (if hi >= 0.0 { hi - lo } else { 1.0 }) }
        a = next
        g = _ls_grad(nefc, impratio, a, qa, qb, efc_type, efc_id, efc_D, efc_floss, efc_mu, jaref, jv)
        h = _ls_hess(nefc, impratio, a, qa, efc_type, efc_id, efc_D, efc_floss, efc_mu, jaref, jv, hc)
        if g < 0.0 { lo = a } else { hi = a }
        if (if g < 0.0 { -g } else { g }) < gtol { break }
        if hi >= 0.0 and hi - lo < 1e-14 * (1.0 + hi) { break }
    }
    return a
}

#: Newton iterations from `qacc` (warm start); leaves `qacc`, `force`, `state` and `qfrc_constraint` solved.
#: Returns the iteration count.
@compile
pub fn newton(
    nv: int,
    nefc: int,
    iterations: int,
    tolerance: float,
    scale: float,
    impratio: float,
    M: list[float],
    efc_type: list[int],
    efc_id: list[int],
    efc_nnz: list[int],
    efc_ind: list[int],
    efc_J: list[float],
    efc_D: list[float],
    efc_aref: list[float],
    efc_floss: list[float],
    efc_mu: list[float],
    qfrc_smooth: list[float],
    qacc_smooth: list[float],
    qacc: list[float],
    ma: list[float],
    jaref: list[float],
    jv: list[float],
    force: list[float],
    state: list[int],
    grad: list[float],
    search: list[float],
    mv: list[float],
    qfrc_constraint: list[float],
    hc: list[float],
    H: list[float]
) -> int {
    mulm(nv, M, qacc, ma)
    jmul(nefc, nv, efc_nnz, efc_ind, efc_J, qacc, jaref)
    for r in 0..nefc { jaref[r] -= efc_aref[r] }
    var cost = update_rows(nefc, impratio, efc_type, efc_id, efc_D, efc_floss, efc_mu, jaref, force, state)
    for i in 0..nv { cost += 0.5 * (ma[i] - qfrc_smooth[i]) * (qacc[i] - qacc_smooth[i]) }
    var it = 0
    while it < iterations {
        jtmul(nefc, nv, efc_nnz, efc_ind, efc_J, force, qfrc_constraint)
        var gn = 0.0
        for i in 0..nv {
            grad[i] = ma[i] - qfrc_smooth[i] - qfrc_constraint[i]
            gn += grad[i] * grad[i]
        }
        if scale * sqrt(gn) < tolerance { break }
        if not hessian(nv, nefc, impratio, M, efc_type, efc_id, efc_nnz, efc_ind, efc_J, efc_D, efc_mu, jaref, state, hc, H) { break }
        for i in 0..nv { search[i] = -grad[i] }
        chol_solve(nv, H, search)
        mulm(nv, M, search, mv)
        jmul(nefc, nv, efc_nnz, efc_ind, efc_J, search, jv)
        let alpha = linesearch(nefc, nv, impratio, efc_type, efc_id, efc_D, efc_floss, efc_mu, jaref, jv, search, mv, ma, qfrc_smooth, hc, scale, 0.01 * tolerance)
        it += 1
        if alpha == 0.0 { break }
        for i in 0..nv {
            qacc[i] += alpha * search[i]
            ma[i] += alpha * mv[i]
        }
        for r in 0..nefc { jaref[r] += alpha * jv[r] }
        let old = cost
        cost = update_rows(nefc, impratio, efc_type, efc_id, efc_D, efc_floss, efc_mu, jaref, force, state)
        for i in 0..nv { cost += 0.5 * (ma[i] - qfrc_smooth[i]) * (qacc[i] - qacc_smooth[i]) }
        if scale * (old - cost) < tolerance { break }
    }
    jtmul(nefc, nv, efc_nnz, efc_ind, efc_J, force, qfrc_constraint)
    return it
}

#: Start Newton from the previous step's `qacc_warm` or from `qacc_smooth`, whichever costs less (as MuJoCo does).
@compile
pub fn warmstart(
    nv: int,
    nefc: int,
    impratio: float,
    M: list[float],
    efc_type: list[int],
    efc_id: list[int],
    efc_nnz: list[int],
    efc_ind: list[int],
    efc_J: list[float],
    efc_D: list[float],
    efc_aref: list[float],
    efc_floss: list[float],
    efc_mu: list[float],
    qfrc_smooth: list[float],
    qacc_smooth: list[float],
    qacc_warm: list[float],
    qacc: list[float],
    ma: list[float],
    jaref: list[float],
    force: list[float],
    state: list[int]
) -> void {
    mulm(nv, M, qacc_warm, ma)
    jmul(nefc, nv, efc_nnz, efc_ind, efc_J, qacc_warm, jaref)
    for r in 0..nefc { jaref[r] -= efc_aref[r] }
    var cw = update_rows(nefc, impratio, efc_type, efc_id, efc_D, efc_floss, efc_mu, jaref, force, state)
    for i in 0..nv { cw += 0.5 * (ma[i] - qfrc_smooth[i]) * (qacc_warm[i] - qacc_smooth[i]) }
    jmul(nefc, nv, efc_nnz, efc_ind, efc_J, qacc_smooth, jaref)
    for r in 0..nefc { jaref[r] -= efc_aref[r] }
    let cs = update_rows(nefc, impratio, efc_type, efc_id, efc_D, efc_floss, efc_mu, jaref, force, state)
    for i in 0..nv { qacc[i] = if cw < cs { qacc_warm[i] } else { qacc_smooth[i] } }
}


@compile
pub fn smooth_forces(
    nv: int,
    njnt: int,
    nu: int,
    integrator: int,
    eulerdamp: bool,
    h: float,
    jnt_type: list[int],
    jnt_qposadr: list[int],
    jnt_dofadr: list[int],
    jnt_stiffness: list[float],
    jnt_springref: list[float],
    dof_damping: list[float],
    actuator_jnt: list[int],
    actuator_ctrllimited: list[int],
    actuator_forcelimited: list[int],
    actuator_gear: list[float],
    actuator_ctrlrange: list[float],
    actuator_forcerange: list[float],
    actuator_gain: list[float],
    actuator_bias: list[float],
    qpos: list[float],
    qvel: list[float],
    ctrl: list[float],
    qfrc_bias: list[float],
    qfrc_applied: list[float],
    qfrc_passive: list[float],
    qfrc_actuator: list[float],
    actuator_force: list[float],
    qfrc_smooth: list[float],
    extra: list[float]
) -> void {
    for d in 0..nv {
        qfrc_passive[d] = -dof_damping[d] * qvel[d]
        qfrc_actuator[d] = 0.0
        extra[d] = if integrator == 3 or eulerdamp { h * dof_damping[d] } else { 0.0 }
    }
    for j in 0..njnt {
        let t = jnt_type[j]
        let k = jnt_stiffness[j]
        if k != 0.0 and t >= 2 {
            let d = jnt_dofadr[j]
            qfrc_passive[d] -= k * (qpos[jnt_qposadr[j]] - jnt_springref[j])
        }
    }
    for a in 0..nu {
        let j = actuator_jnt[a]
        let d = jnt_dofadr[j]
        let gear = actuator_gear[a]
        var c = ctrl[a]
        if actuator_ctrllimited[a] != 0 {
            c = min(max(c, actuator_ctrlrange[2 * a]), actuator_ctrlrange[2 * a + 1])
        }
        let b2 = actuator_bias[3 * a + 2]
        var f = actuator_gain[a] * c + actuator_bias[3 * a] + actuator_bias[3 * a + 1] * gear * qpos[jnt_qposadr[j]] +
            b2 * gear * qvel[d]
        if actuator_forcelimited[a] != 0 {
            f = min(max(f, actuator_forcerange[2 * a]), actuator_forcerange[2 * a + 1])
        }
        actuator_force[a] = f
        qfrc_actuator[d] += gear * f
        if integrator == 3 { extra[d] -= h * gear * gear * b2 }
    }
    for d in 0..nv {
        qfrc_smooth[d] = qfrc_passive[d] + qfrc_actuator[d] + qfrc_applied[d] - qfrc_bias[d]
    }
}

#: `qvel += h qacc`, then integrate positions (quaternions by the exponential map in the local frame).
@compile
pub fn advance(
    nv: int,
    njnt: int,
    h: float,
    jnt_type: list[int],
    jnt_qposadr: list[int],
    jnt_dofadr: list[int],
    qacc: list[float],
    qvel: list[float],
    qpos: list[float]
) -> void {
    for d in 0..nv { qvel[d] += h * qacc[d] }
    for j in 0..njnt {
        let t = jnt_type[j]
        var a = jnt_qposadr[j]
        var d = jnt_dofadr[j]
        if t == 0 {
            qpos[a] += h * qvel[d]
            qpos[a + 1] += h * qvel[d + 1]
            qpos[a + 2] += h * qvel[d + 2]
            a += 3
            d += 3
        }
        if t <= 1 {
            let wx = qvel[d]
            let wy = qvel[d + 1]
            let wz = qvel[d + 2]
            let n = sqrt(wx * wx + wy * wy + wz * wz)
            var qw = qpos[a]
            var qx = qpos[a + 1]
            var qy = qpos[a + 2]
            var qz = qpos[a + 3]
            let qn = sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
            qw = qw / qn
            qx = qx / qn
            qy = qy / qn
            qz = qz / qn
            if n > 1e-15 {
                let half = 0.5 * h * n
                let s = fsin(half) / n
                let cw = fcos(half)
                let cx = wx * s
                let cy = wy * s
                let cz = wz * s
                let nw = qw * cw - qx * cx - qy * cy - qz * cz
                let nx = qw * cx + qx * cw + qy * cz - qz * cy
                let ny = qw * cy - qx * cz + qy * cw + qz * cx
                let nz = qw * cz + qx * cy - qy * cx + qz * cw
                let m = sqrt(nw * nw + nx * nx + ny * ny + nz * nz)
                qw = nw / m
                qx = nx / m
                qy = ny / m
                qz = nz / m
            }
            qpos[a] = qw
            qpos[a + 1] = qx
            qpos[a + 2] = qy
            qpos[a + 3] = qz
        } else {
            qpos[a] += h * qvel[d]
        }
    }
}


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
        let margin = geom_margin[g1] + geom_margin[g2]
        let gap = geom_gap[g1] + geom_gap[g2]
        if geom_type[g1] != 0 and geom_type[g2] != 8 and geom_type[g1] != 8 {
            let dx = geom_xpos[3 * g1] - geom_xpos[3 * g2]
            let dy = geom_xpos[3 * g1 + 1] - geom_xpos[3 * g2 + 1]
            let dz = geom_xpos[3 * g1 + 2] - geom_xpos[3 * g2 + 2]
            let r = geom_rbound[g1] + geom_rbound[g2] + margin + gap
            if dx * dx + dy * dy + dz * dz > r * r { continue }
        }
        let k = narrowphase(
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



@compile
pub fn step_fused(
    nbody: int,
    njnt: int,
    nv: int,
    nu: int,
    ngeom: int,
    integrator: int,
    iterations: int,
    cone: int,
    con_cap: int,
    efc_cap: int,
    pair_cap: int,
    nexclude: int,
    use_aba: bool,
    eulerdamp: bool,
    filterparent: bool,
    timestep: float,
    impratio: float,
    tolerance: float,
    scale: float,
    body_parent: list[int],
    body_rootid: list[int],
    body_weldid: list[int],
    body_jntadr: list[int],
    body_jntnum: list[int],
    body_dofadr: list[int],
    body_dofnum: list[int],
    body_lastdof: list[int],
    jnt_type: list[int],
    jnt_bodyid: list[int],
    jnt_qposadr: list[int],
    jnt_dofadr: list[int],
    jnt_limited: list[int],
    dof_bodyid: list[int],
    dof_parentid: list[int],
    geom_type: list[int],
    geom_bodyid: list[int],
    geom_contype: list[int],
    geom_conaffinity: list[int],
    geom_condim: list[int],
    geom_priority: list[int],
    geom_dataid: list[int],
    mesh_vertadr: list[int],
    mesh_vertnum: list[int],
    mesh_faceadr: list[int],
    mesh_facenum: list[int],
    mesh_face: list[int],
    actuator_jnt: list[int],
    actuator_ctrllimited: list[int],
    actuator_forcelimited: list[int],
    pair_exclude: list[int],
    body_pos: list[float],
    body_quat: list[float],
    body_ipos: list[float],
    body_iquat: list[float],
    body_mass: list[float],
    body_subtreemass: list[float],
    body_inertia: list[float],
    body_invweight0: list[float],
    jnt_pos: list[float],
    jnt_axis: list[float],
    jnt_range: list[float],
    jnt_stiffness: list[float],
    jnt_springref: list[float],
    jnt_margin: list[float],
    jnt_solref: list[float],
    jnt_solimp: list[float],
    qpos0: list[float],
    dof_armature: list[float],
    dof_damping: list[float],
    dof_frictionloss: list[float],
    dof_invweight0: list[float],
    dof_solref: list[float],
    dof_solimp: list[float],
    geom_size: list[float],
    geom_pos: list[float],
    geom_quat: list[float],
    geom_friction: list[float],
    geom_margin: list[float],
    geom_gap: list[float],
    geom_solmix: list[float],
    geom_solref: list[float],
    geom_solimp: list[float],
    geom_rbound: list[float],
    mesh_vert: list[float],
    actuator_gear: list[float],
    actuator_ctrlrange: list[float],
    actuator_forcerange: list[float],
    actuator_gain: list[float],
    actuator_bias: list[float],
    opt_gravity: list[float],
    qpos: list[float],
    qvel: list[float],
    qacc: list[float],
    qacc_warm: list[float],
    ctrl: list[float],
    qfrc_applied: list[float],
    xpos: list[float],
    xquat: list[float],
    xmat: list[float],
    xipos: list[float],
    ximat: list[float],
    xanchor: list[float],
    xaxis: list[float],
    geom_xpos: list[float],
    geom_xmat: list[float],
    subtree_com: list[float],
    cinert: list[float],
    cdof: list[float],
    cdof_dot: list[float],
    cvel: list[float],
    cacc: list[float],
    cfrc: list[float],
    crb_: list[float],
    M: list[float],
    L: list[float],
    Dinv: list[float],
    H: list[float],
    zero_nv: list[float],
    extra: list[float],
    qfrc_bias: list[float],
    qfrc_passive: list[float],
    qfrc_actuator: list[float],
    actuator_force: list[float],
    qfrc_smooth: list[float],
    qacc_smooth: list[float],
    qfrc_constraint: list[float],
    tmp_nv: list[float],
    aba_ia: list[float],
    aba_pa: list[float],
    aba_u: list[float],
    aba_d: list[float],
    aba_acc: list[float],
    con: list[float],
    efc_J: list[float],
    efc_D: list[float],
    efc_aref: list[float],
    efc_floss: list[float],
    efc_mu: list[float],
    efc_force: list[float],
    efc_jaref: list[float],
    efc_jv: list[float],
    jac: list[float],
    ma: list[float],
    grad: list[float],
    search: list[float],
    mv: list[float],
    hc: list[float],
    con_efc: list[int],
    efc_type: list[int],
    efc_id: list[int],
    efc_nnz: list[int],
    efc_ind: list[int],
    efc_state: list[int],
    chain: list[int],
    stats: list[int],
    aabb: list[float],
    nout: list[float],
    bvh_box: list[float],
    scratch: list[float],
    order: list[int],
    pairs: list[int],
    bvh_adr: list[int],
    bvh_node: list[int],
    iscratch: list[int]
,
    nsteps: int) -> int {
    stats[4] = 0
    var nefc_last = 0
    for _step in 0..nsteps {
        kinematics(nbody, body_parent, body_jntadr, body_jntnum, body_pos, body_quat, body_ipos, body_iquat, jnt_type, jnt_qposadr, jnt_pos, jnt_axis, qpos0, qpos, xpos, xquat, xmat, xipos, ximat, xanchor, xaxis)
        com_pos(nbody, njnt, body_parent, body_rootid, body_mass, body_subtreemass, body_inertia, jnt_type, jnt_bodyid, jnt_dofadr, xmat, xipos, ximat, xanchor, xaxis, subtree_com, cinert, cdof)
        geom_frames(ngeom, geom_bodyid, geom_pos, geom_quat, xpos, xquat, geom_xpos, geom_xmat)
        var ncon = 0
        var npair = 0
        if ngeom >= 2 {
            geom_aabb(ngeom, geom_type, geom_size, geom_rbound, geom_margin, geom_xpos, geom_xmat, aabb)
            npair = sweep_and_prune(ngeom, aabb, order, pairs, pair_cap)
            if npair < 0 { return -1 }
            ncon = collide_pairs(npair, pairs, con_cap, filterparent, nexclude, geom_type, geom_bodyid, geom_contype, geom_conaffinity, geom_condim, geom_priority, geom_dataid, geom_size, geom_friction, geom_margin, geom_gap, geom_solmix, geom_solref, geom_solimp, geom_rbound, body_parent, body_weldid, pair_exclude, mesh_vertadr, mesh_vertnum, mesh_vert, mesh_faceadr, mesh_facenum, mesh_face, geom_xpos, geom_xmat, nout, con, bvh_adr, bvh_box, bvh_node, scratch, iscratch)
            if ncon < 0 { return -2 }
        }
        let nefc = make_rows(nv, njnt, ncon, efc_cap, cone, timestep, impratio, jnt_type, jnt_qposadr, jnt_dofadr, jnt_limited, jnt_range, jnt_margin, jnt_solref, jnt_solimp, dof_frictionloss, dof_invweight0, dof_solref, dof_solimp, dof_parentid, body_lastdof, body_rootid, body_invweight0, geom_bodyid, qpos, qvel, subtree_com, cdof, con, efc_type, efc_id, efc_nnz, efc_ind, efc_J, efc_D, efc_aref, efc_floss, efc_mu, con_efc, chain, jac)
        if nefc < 0 { return -2 }
        com_vel(nbody, body_parent, body_jntadr, body_jntnum, jnt_type, jnt_dofadr, qvel, cdof, cvel, cdof_dot)
        rne(nbody, nv, body_parent, body_dofadr, body_dofnum, dof_bodyid, opt_gravity, qvel, qacc, false, cinert, cdof, cdof_dot, cvel, cacc, cfrc, qfrc_bias)
        smooth_forces(nv, njnt, nu, integrator, eulerdamp, timestep, jnt_type, jnt_qposadr, jnt_dofadr, jnt_stiffness, jnt_springref, dof_damping, actuator_jnt, actuator_ctrllimited, actuator_forcelimited, actuator_gear, actuator_ctrlrange, actuator_forcerange, actuator_gain, actuator_bias, qpos, qvel, ctrl, qfrc_bias, qfrc_applied, qfrc_passive, qfrc_actuator, actuator_force, qfrc_smooth, extra)
        var implicit = false
        for i in 0..nv {
            if extra[i] != 0.0 { implicit = true }
        }
        var iters = 0
        if nefc == 0 and use_aba {
            if implicit {
                aba(nbody, nv, body_parent, body_dofadr, body_dofnum, dof_armature, extra, cinert, cdof, qfrc_smooth, aba_ia, aba_pa, aba_u, aba_d, aba_acc, tmp_nv)
            } else {
                aba(nbody, nv, body_parent, body_dofadr, body_dofnum, dof_armature, zero_nv, cinert, cdof, qfrc_smooth, aba_ia, aba_pa, aba_u, aba_d, aba_acc, tmp_nv)
            }
            for i in 0..nv {
                qacc[i] = tmp_nv[i]
                qacc_smooth[i] = tmp_nv[i]
                qfrc_constraint[i] = 0.0
                qacc_warm[i] = tmp_nv[i]
            }
        } else {
            crb(nbody, nv, body_parent, dof_bodyid, dof_parentid, dof_armature, cinert, cdof, crb_, M)
            factor(nv, dof_parentid, M, zero_nv, L, Dinv)
            for i in 0..nv { qacc_smooth[i] = qfrc_smooth[i] }
            solve(nv, dof_parentid, L, Dinv, qacc_smooth, 0)
            if nefc == 0 {
                for i in 0..nv {
                    qacc[i] = qacc_smooth[i]
                    qfrc_constraint[i] = 0.0
                }
            } else {
                warmstart(nv, nefc, impratio, M, efc_type, efc_id, efc_nnz, efc_ind, efc_J, efc_D, efc_aref, efc_floss, efc_mu, qfrc_smooth, qacc_smooth, qacc_warm, qacc, ma, efc_jaref, efc_force, efc_state)
                iters = newton(nv, nefc, iterations, tolerance, scale, impratio, M, efc_type, efc_id, efc_nnz, efc_ind, efc_J, efc_D, efc_aref, efc_floss, efc_mu, qfrc_smooth, qacc_smooth, qacc, ma, efc_jaref, efc_jv, efc_force, efc_state, grad, search, mv, qfrc_constraint, hc, H)
            }
            for i in 0..nv { qacc_warm[i] = qacc[i] }
            if implicit {
                for i in 0..nv { tmp_nv[i] = qfrc_smooth[i] + qfrc_constraint[i] }
                factor(nv, dof_parentid, M, extra, L, Dinv)
                solve(nv, dof_parentid, L, Dinv, tmp_nv, 0)
            } else {
                for i in 0..nv { tmp_nv[i] = qacc[i] }
            }
        }
        advance(nv, njnt, timestep, jnt_type, jnt_qposadr, jnt_dofadr, tmp_nv, qvel, qpos)
        stats[0] = ncon
        stats[1] = nefc
        stats[2] = iters
        stats[3] = npair
        stats[4] = stats[4] + 1
        nefc_last = nefc
    }
    return nefc_last
}

@compile
pub fn geom_aabb(
    ngeom: int,
    geom_type: list[int],
    geom_size: list[float],
    geom_rbound: list[float],
    geom_margin: list[float],
    geom_xpos: list[float],
    geom_xmat: list[float],
    aabb: list[float]
) -> void {
    for g in 0..ngeom {
        let t = geom_type[g]
        let m = geom_margin[g]
        var hx = geom_rbound[g]
        var hy = hx
        var hz = hx
        if t == 0 {
            hx = 1e300
            hy = 1e300
            hz = 1e300
        } elif t == 6 {
            let sx = geom_size[3 * g]
            let sy = geom_size[3 * g + 1]
            let sz = geom_size[3 * g + 2]
            let r = 9 * g
            hx = fabs(geom_xmat[r]) * sx + fabs(geom_xmat[r + 1]) * sy + fabs(geom_xmat[r + 2]) * sz
            hy = fabs(geom_xmat[r + 3]) * sx + fabs(geom_xmat[r + 4]) * sy + fabs(geom_xmat[r + 5]) * sz
            hz = fabs(geom_xmat[r + 6]) * sx + fabs(geom_xmat[r + 7]) * sy + fabs(geom_xmat[r + 8]) * sz
        }
        aabb[6 * g] = geom_xpos[3 * g] - hx - m
        aabb[6 * g + 1] = geom_xpos[3 * g + 1] - hy - m
        aabb[6 * g + 2] = geom_xpos[3 * g + 2] - hz - m
        aabb[6 * g + 3] = geom_xpos[3 * g] + hx + m
        aabb[6 * g + 4] = geom_xpos[3 * g + 1] + hy + m
        aabb[6 * g + 5] = geom_xpos[3 * g + 2] + hz + m
    }
}

#: Candidate pairs (g1 < g2, 2 ints each) whose AABBs overlap. `order` is persistent scratch of ngeom ints
#: kept sorted by min x across calls (initialise it to 0..ngeom). Returns the count, or -1 past `cap` pairs.
@compile
pub fn sweep_and_prune(ngeom: int, aabb: list[float], order: list[int], pairs: list[int], cap: int) -> int {
    for i in 1..ngeom {
        let gi = order[i]
        let key = aabb[6 * gi]
        var j = i - 1
        while j >= 0 {
            if aabb[6 * order[j]] <= key { break }
            order[j + 1] = order[j]
            j -= 1
        }
        order[j + 1] = gi
    }
    var n = 0
    for i in 0..ngeom {
        let a = order[i]
        let axmax = aabb[6 * a + 3]
        var k = i + 1
        while k < ngeom {
            let b = order[k]
            if aabb[6 * b] > axmax { break }
            if aabb[6 * a + 1] <= aabb[6 * b + 4] and aabb[6 * b + 1] <= aabb[6 * a + 4] and aabb[6 * a + 2] <= aabb[6 * b + 5] and aabb[6 * b + 2] <= aabb[6 * a + 5] {
                if n >= cap { return -1 }
                if a < b {
                    pairs[2 * n] = a
                    pairs[2 * n + 1] = b
                } else {
                    pairs[2 * n] = b
                    pairs[2 * n + 1] = a
                }
                n += 1
            }
            k += 1
        }
    }
    return n
}

pub const SCRATCH_F: int = 4096
pub const SCRATCH_I: int = 4096

#: Contacts between geoms `g1` and `g2` (geom_type[g1] <= geom_type[g2]) with dist < margin, written to
#: out[o + 7k] as (dist, pos xyz, normal xyz from g1 to g2), at most `cap`; returns the count.
@compile
pub fn narrowphase(
    g1: int,
    g2: int,
    geom_type: list[int],
    geom_size: list[float],
    geom_xpos: list[float],
    geom_xmat: list[float],
    geom_dataid: list[int],
    mesh_vertadr: list[int],
    mesh_vertnum: list[int],
    mesh_vert: list[float],
    mesh_faceadr: list[int],
    mesh_facenum: list[int],
    mesh_face: list[int],
    margin: float,
    out: list[float],
    o: int,
    cap: int,
    bvh_adr: list[int],
    bvh_box: list[float],
    bvh_node: list[int],
    scratch: list[float],
    iscratch: list[int]
) -> int {
    return 0
}
