#: Every compiled kernel of the physics step in one module, so the whole step is a single compiled call
#: (the typed tier only calls compiled code within a module): math, dynamics, constraints, solver, integrator, collision.
from std.math import sqrt, floor, ceil, fabs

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
    let y: float = x - fn_ * 1.57079632673412561417e+00 - fn_ * 6.07710050650619224932e-11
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
    let y: float = x - fn_ * 1.57079632673412561417e+00 - fn_ * 6.07710050650619224932e-11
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

#: World poses of the geoms listed in `sel[0..n]` (the collidable ones during a step).
@compile
pub fn geom_frames_sel(
    n: int,
    sel: list[int],
    geom_bodyid: list[int],
    geom_pos: list[float],
    geom_quat: list[float],
    xpos: list[float],
    xquat: list[float],
    geom_xpos: list[float],
    geom_xmat: list[float]
) -> void {
    for kk in 0..n {
        let g = sel[kk]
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

#: Composite rigid body algorithm: the joint-space inertia `M` plus armature, written only between each dof and its
#: ancestors (both triangles of a dense nv x nv array; other entries stay zero from allocation).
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
    for i in 0..nv {
        let c = 10 * dof_bodyid[i]
        let q = 6 * i
        let v0 = cdof[q]
        let v1 = cdof[q + 1]
        let v2 = cdof[q + 2]
        let v3 = cdof[q + 3]
        let v4 = cdof[q + 4]
        let v5 = cdof[q + 5]
        let f0 = crb_[c] * v0 +
            crb_[c + 3] * v1 +
            crb_[c + 4] * v2 - crb_[c + 8] * v4 +
            crb_[c + 7] * v5
        let f1 = crb_[c + 3] * v0 + crb_[c + 1] * v1 + crb_[c + 5] * v2 + crb_[c + 8] * v3 -
            crb_[c + 6] * v5
        let f2 = crb_[c + 4] * v0 +
            crb_[c + 5] * v1 +
            crb_[c + 2] * v2 - crb_[c + 7] * v3 +
            crb_[c + 6] * v4
        let f3 = crb_[c + 8] * v1 - crb_[c + 7] * v2 + crb_[c + 9] * v3
        let f4 = crb_[c + 6] * v2 - crb_[c + 8] * v0 + crb_[c + 9] * v4
        let f5 = crb_[c + 7] * v0 - crb_[c + 6] * v1 + crb_[c + 9] * v5
        var j = i
        while j >= 0 {
            let r = 6 * j
            let x = cdof[r] * f0 +
                cdof[r + 1] * f1 +
                cdof[r + 2] * f2 +
                cdof[r + 3] * f3 +
                cdof[r + 4] * f4 +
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
pub fn factor(
    nv: int,
    dof_parentid: list[int],
    M: list[float],
    extra: list[float],
    L: list[float],
    Dinv: list[float]
) -> void {
    for i in 0..nv {
        var j = i
        while j >= 0 {
            L[i * nv + j] = M[i * nv + j]
            j = dof_parentid[j]
        }
        L[i * nv + i] += extra[i]
    }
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
pub fn solve(
    nv: int,
    dof_parentid: list[int],
    L: list[float],
    Dinv: list[float],
    x: list[float],
    o: int
) -> void {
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
        cfrc[q] = i0 * v0 +
            i3 * v1 +
            i4 * v2 - i8 * v4 +
            i7 * v5 +
            (w1 * h2 - w2 * h1) +
            (w4 * h5 - w5 * h4)
        cfrc[q + 1] = i3 * v0 +
            i1 * v1 +
            i5 * v2 +
            i8 * v3 - i6 * v5 +
            (w2 * h0 - w0 * h2) +
            (w5 * h3 - w3 * h5)
        cfrc[q + 2] = i4 * v0 +
            i5 * v1 +
            i2 * v2 - i7 * v3 +
            i6 * v4 +
            (w0 * h1 - w1 * h0) +
            (w3 * h4 - w4 * h3)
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

#: Impedance `d(r)` of a row at violation `pos` for solimp (d0, d1, width, mid, power).
@compile
fn _impedance(
    pos: float,
    d0: float,
    d1: float,
    width_: float,
    mid_: float,
    power_: float
) -> float {
    let dmin = min(max(d0, 0.0001), 0.9999)
    let dmax = min(max(d1, 0.0001), 0.9999)
    let width = max(1e-15, width_)
    let mid = min(max(mid_, 0.0001), 0.9999)
    let power = max(1.0, power_)
    let x = (if pos < 0.0 { -pos } else { pos }) / width
    if x > 1.0 { return dmax }
    var y = 0.0
    if x < mid {
        y = _ipow(x, power) / _ipow(mid, power - 1.0)
    } else {
        y = 1.0 - _ipow(1.0 - x, power) / _ipow(1.0 - mid, power - 1.0)
    }
    return min(max(dmin + y * (dmax - dmin), dmin), dmax)
}

#: Reference stiffness of solref (timeconst, dampratio), or direct (-stiffness, -damping) when negative.
@compile
fn _ref_k(timestep: float, s0: float, s1: float, dmax: float) -> float {
    if s0 <= 0.0 { return -s0 / (dmax * dmax) }
    let tc = max(s0, 2.0 * timestep)
    return 1.0 / (dmax * dmax * tc * tc * s1 * s1)
}

#: Reference damping of solref.
@compile
fn _ref_b(timestep: float, s0: float, s1: float, dmax: float) -> float {
    if s1 <= 0.0 { return -s1 / dmax }
    let tc = if s0 > 0.0 { max(s0, 2.0 * timestep) } else { s0 }
    return 2.0 / (dmax * tc)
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

#: Rows of equality `e` (connect 3, weld 6, joint or tendon 1) from row `n`, as MuJoCo 4.0.1's
#: mj_instantiateEquality builds them; `efc_aref` gets their Jdot v correction later (`eq_jdotv`). Returns the row
#: count, or -1 past `cap`. `chain` (nv ints) and `jac` (6 nv floats) are scratch.
@compile
fn _eq_rows(
    e: int,
    n: int,
    nv: int,
    cap: int,
    timestep: float,
    eq_int: list[int],
    eq_float: list[float],
    ten_int: list[int],
    ten_float: list[float],
    ten_state: list[float],
    site_bodyid: list[int],
    site_xpos: list[float],
    site_xquat: list[float],
    xpos: list[float],
    xmat: list[float],
    xquat: list[float],
    qpos: list[float],
    qpos0: list[float],
    qvel: list[float],
    jnt_qposadr: list[int],
    jnt_dofadr: list[int],
    dof_invweight0: list[float],
    dof_parentid: list[int],
    body_lastdof: list[int],
    body_rootid: list[int],
    body_invweight0: list[float],
    subtree_com: list[float],
    cdof: list[float],
    efc_type: list[int],
    efc_id: list[int],
    efc_nnz: list[int],
    efc_ind: list[int],
    efc_J: list[float],
    efc_D: list[float],
    efc_aref: list[float],
    efc_floss: list[float],
    efc_mu: list[float],
    chain: list[int],
    jac: list[float]
) -> int {
    let kind = eq_int[5 * e]
    let o1 = eq_int[5 * e + 1]
    let o2 = eq_int[5 * e + 2]
    let sites = eq_int[5 * e + 4] == 1 and kind <= 1
    let b1 = if sites { site_bodyid[o1] } else { o1 }
    let b2 = if sites { site_bodyid[o2] } else { o2 }
    let fo = 18 * e
    let s0 = eq_float[fo + 11]
    let s1 = eq_float[fo + 12]
    let i0 = eq_float[fo + 13]
    let i1 = eq_float[fo + 14]
    let i2 = eq_float[fo + 15]
    let i3 = eq_float[fo + 16]
    let i4 = eq_float[fo + 17]
    if kind <= 1 {
        let nrow = if kind == 0 { 3 } else { 6 }
        if n + nrow > cap { return -1 }
        let a1 = if kind == 0 { fo } else { fo + 3 }
        let a2 = if kind == 0 { fo + 3 } else { fo }
        var p1x = xmat[9 * b1] * eq_float[a1] +
            xmat[9 * b1 + 1] * eq_float[a1 + 1] +
            xmat[9 * b1 + 2] * eq_float[a1 + 2]
        var p1y = xmat[9 * b1 + 3] * eq_float[a1] +
            xmat[9 * b1 + 4] * eq_float[a1 + 1] +
            xmat[9 * b1 + 5] * eq_float[a1 + 2]
        var p1z = xmat[9 * b1 + 6] * eq_float[a1] +
            xmat[9 * b1 + 7] * eq_float[a1 + 1] +
            xmat[9 * b1 + 8] * eq_float[a1 + 2]
        p1x = p1x + xpos[3 * b1]
        p1y = p1y + xpos[3 * b1 + 1]
        p1z = p1z + xpos[3 * b1 + 2]
        var p2x = xmat[9 * b2] * eq_float[a2] +
            xmat[9 * b2 + 1] * eq_float[a2 + 1] +
            xmat[9 * b2 + 2] * eq_float[a2 + 2]
        var p2y = xmat[9 * b2 + 3] * eq_float[a2] +
            xmat[9 * b2 + 4] * eq_float[a2 + 1] +
            xmat[9 * b2 + 5] * eq_float[a2 + 2]
        var p2z = xmat[9 * b2 + 6] * eq_float[a2] +
            xmat[9 * b2 + 7] * eq_float[a2 + 1] +
            xmat[9 * b2 + 8] * eq_float[a2 + 2]
        p2x = p2x + xpos[3 * b2]
        p2y = p2y + xpos[3 * b2 + 1]
        p2z = p2z + xpos[3 * b2 + 2]
        if sites {
            p1x = site_xpos[3 * o1]
            p1y = site_xpos[3 * o1 + 1]
            p1z = site_xpos[3 * o1 + 2]
            p2x = site_xpos[3 * o2]
            p2y = site_xpos[3 * o2 + 1]
            p2z = site_xpos[3 * o2 + 2]
        }
        let cp0 = p1x - p2x
        let cp1 = p1y - p2y
        let cp2 = p1z - p2z
        var cp3 = 0.0
        var cp4 = 0.0
        var cp5 = 0.0
        let ts = eq_float[fo + 10]
        let q0 = 4 * b1
        let r0 = fo + 6
        var qw = xquat[q0] * eq_float[r0] - xquat[q0 + 1] * eq_float[r0 + 1] +
            (-xquat[q0 + 2] * eq_float[r0 + 2] - xquat[q0 + 3] * eq_float[r0 + 3])
        var qx = xquat[q0] * eq_float[r0 + 1] +
            xquat[q0 + 1] * eq_float[r0] +
            (xquat[q0 + 2] * eq_float[r0 + 3] - xquat[q0 + 3] * eq_float[r0 + 2])
        var qy = xquat[q0] * eq_float[r0 + 2] - xquat[q0 + 1] * eq_float[r0 + 3] +
            (xquat[q0 + 2] * eq_float[r0] + xquat[q0 + 3] * eq_float[r0 + 1])
        var qz = xquat[q0] * eq_float[r0 + 3] +
            xquat[q0 + 1] * eq_float[r0 + 2] +
            (-xquat[q0 + 2] * eq_float[r0 + 1] + xquat[q0 + 3] * eq_float[r0])
        var nw = xquat[4 * b2]
        var nx = -xquat[4 * b2 + 1]
        var ny = -xquat[4 * b2 + 2]
        var nz = -xquat[4 * b2 + 3]
        if sites {
            qw = site_xquat[4 * o1]
            qx = site_xquat[4 * o1 + 1]
            qy = site_xquat[4 * o1 + 2]
            qz = site_xquat[4 * o1 + 3]
            nw = site_xquat[4 * o2]
            nx = -site_xquat[4 * o2 + 1]
            ny = -site_xquat[4 * o2 + 2]
            nz = -site_xquat[4 * o2 + 3]
        }
        if kind == 1 {
            cp3 = (nw * qx + nx * qw + (ny * qz - nz * qy)) * ts
            cp4 = (nw * qy - nx * qz + (ny * qw + nz * qx)) * ts
            cp5 = (nw * qz + nx * qy + (-ny * qx + nz * qw)) * ts
        }
        var nnz = 0
        var d1 = body_lastdof[b1]
        var d2 = body_lastdof[b2]
        while d1 >= 0 or d2 >= 0 {
            let da = max(d1, d2)
            let in1 = d1 == da
            let in2 = d2 == da
            chain[nnz] = 4 * da + (if in1 { 1 } else { 0 }) + (if in2 { 2 } else { 0 })
            nnz += 1
            if in1 { d1 = dof_parentid[d1] }
            if in2 { d2 = dof_parentid[d2] }
        }
        let c1 = 3 * body_rootid[b1]
        let c2 = 3 * body_rootid[b2]
        let ox1 = p1x - subtree_com[c1]
        let oy1 = p1y - subtree_com[c1 + 1]
        let oz1 = p1z - subtree_com[c1 + 2]
        let ox2 = p2x - subtree_com[c2]
        let oy2 = p2y - subtree_com[c2 + 1]
        let oz2 = p2z - subtree_com[c2 + 2]
        for r in 0..nrow { efc_aref[n + r] = 0.0 }
        for k in 0..nnz {
            let code = chain[k]
            let d = code >> 2
            let q = 6 * d
            let w0 = cdof[q]
            let w1 = cdof[q + 1]
            let w2 = cdof[q + 2]
            var tx = 0.0
            var ty = 0.0
            var tz = 0.0
            var rx = 0.0
            var ry = 0.0
            var rz = 0.0
            if code & 1 == 1 {
                tx = cdof[q + 3] + w1 * oz1 - w2 * oy1
                ty = cdof[q + 4] + w2 * ox1 - w0 * oz1
                tz = cdof[q + 5] + w0 * oy1 - w1 * ox1
                rx = w0
                ry = w1
                rz = w2
            }
            if code & 2 == 2 {
                tx = tx - (cdof[q + 3] + w1 * oz2 - w2 * oy2)
                ty = ty - (cdof[q + 4] + w2 * ox2 - w0 * oz2)
                tz = tz - (cdof[q + 5] + w0 * oy2 - w1 * ox2)
                rx = rx - w0
                ry = ry - w1
                rz = rz - w2
            }
            let qv = qvel[d]
            var rb = n * nv + k
            jac[0] = tx
            jac[1] = ty
            jac[2] = tz
            if kind == 1 {
                let aw = -nx * rx - ny * ry - nz * rz
                let ax = nw * rx - nz * ry + ny * rz
                let ay = nz * rx + nw * ry - nx * rz
                let az = -ny * rx + nx * ry + nw * rz
                jac[3] = 0.5 * (aw * qx + ax * qw + (ay * qz - az * qy)) * ts
                jac[4] = 0.5 * (aw * qy - ax * qz + (ay * qw + az * qx)) * ts
                jac[5] = 0.5 * (aw * qz + ax * qy + (-ay * qx + az * qw)) * ts
            }
            for r in 0..nrow {
                let v = jac[r]
                efc_ind[rb] = d
                efc_J[rb] = v
                efc_aref[n + r] += v * qv
                rb += nv
            }
        }
        let norm = if kind == 0 {
            sqrt(cp0 * cp0 + cp1 * cp1 + cp2 * cp2)
        } else {
            sqrt(cp0 * cp0 + cp1 * cp1 + cp2 * cp2 + cp3 * cp3 + cp4 * cp4 + cp5 * cp5)
        }
        let wt = body_invweight0[2 * b1] + body_invweight0[2 * b2]
        let wr = body_invweight0[2 * b1 + 1] + body_invweight0[2 * b2 + 1]
        for r in 0..nrow {
            let row = n + r
            efc_type[row] = 0
            efc_id[row] = e
            efc_nnz[row] = nnz
            let pos = if r == 0 {
                cp0
            } elif r == 1 {
                cp1
            } elif r == 2 {
                cp2
            } elif r == 3 {
                cp3
            } elif r == 4 {
                cp4
            } else {
                cp5
            }
            row_params(timestep, pos, norm, efc_aref[row], if r < 3 {
                wt
            } else {
                wr
            }, s0, s1, i0, i1, i2, i3, i4, efc_D, efc_aref, row)
            efc_floss[row] = 0.0
            efc_mu[row] = 0.0
        }
        return nrow
    }
    if n + 1 > cap { return -1 }
    for d in 0..nv { jac[d] = 0.0 }
    var pos = 0.0
    var invw = 0.0
    var nnz = 0
    if kind == 2 {
        let qa = jnt_qposadr[o1]
        let da = jnt_dofadr[o1]
        jac[da] = 1.0
        chain[da] = 1
        invw = dof_invweight0[da]
        if o2 >= 0 {
            let qb = jnt_qposadr[o2]
            let db = jnt_dofadr[o2]
            let dif = qpos[qb] - qpos0[qb]
            pos = qpos[qa] -
                qpos0[qa] -
                eq_float[fo] -
                (eq_float[fo + 1] * dif + eq_float[fo + 2] * dif * dif + eq_float[fo + 3] * dif * dif * dif + eq_float[fo + 4] * dif * dif * dif * dif)
            let deriv = eq_float[fo + 1] +
                2.0 * eq_float[fo + 2] * dif +
                3.0 * eq_float[fo + 3] * dif * dif +
                4.0 * eq_float[fo + 4] * dif * dif * dif
            jac[db] = jac[db] + -deriv
            invw = invw + dof_invweight0[db]
        } else {
            pos = qpos[qa] - qpos0[qa] - eq_float[fo]
        }
    } else {
        let nt = ten_int[0]
        let r1 = 2 * nt + o1 * nv
        for d in 0..nv { jac[d] = ten_state[r1 + d] }
        invw = ten_float[25 * o1 + 1]
        if o2 >= 0 {
            let r2 = 2 * nt + o2 * nv
            let dif = ten_state[o2] - ten_float[25 * o2]
            pos = ten_state[o1] -
                ten_float[25 * o1] -
                eq_float[fo] -
                (eq_float[fo + 1] * dif + eq_float[fo + 2] * dif * dif + eq_float[fo + 3] * dif * dif * dif + eq_float[fo + 4] * dif * dif * dif * dif)
            let deriv = eq_float[fo + 1] +
                2.0 * eq_float[fo + 2] * dif +
                3.0 * eq_float[fo + 3] * dif * dif +
                4.0 * eq_float[fo + 4] * dif * dif * dif
            for d in 0..nv { jac[d] = jac[d] + ten_state[r2 + d] * -deriv }
            invw = invw + ten_float[25 * o2 + 1]
        } else {
            pos = ten_state[o1] - ten_float[25 * o1] - eq_float[fo]
        }
    }
    var vel = 0.0
    let rb = n * nv
    if kind == 2 {
        let da = jnt_dofadr[o1]
        let db = if o2 >= 0 { jnt_dofadr[o2] } else { da }
        let lo = min(da, db)
        let hi = max(da, db)
        efc_ind[rb] = hi
        efc_J[rb] = jac[hi]
        nnz = 1
        if hi != lo {
            efc_ind[rb + 1] = lo
            efc_J[rb + 1] = jac[lo]
            nnz = 2
        }
        vel = jac[lo] * qvel[lo]
        if hi != lo { vel += jac[hi] * qvel[hi] }
    } else {
        let nt = ten_int[0]
        for d in 0..nv {
            chain[d] = if ten_state[2 * nt + o1 * nv + d] != 0.0 { 1 } else { 0 }
            if o2 >= 0 and ten_state[2 * nt + o2 * nv + d] != 0.0 { chain[d] = 1 }
        }
        for d in 0..nv {
            if chain[d] != 0 { vel += jac[d] * qvel[d] }
        }
        for t in 0..nv {
            let d = nv - 1 - t
            if chain[d] == 0 { continue }
            efc_ind[rb + nnz] = d
            efc_J[rb + nnz] = jac[d]
            nnz += 1
        }
    }
    efc_type[n] = 0
    efc_id[n] = e
    efc_nnz[n] = nnz
    row_params(timestep, pos, pos, vel, invw, s0, s1, i0, i1, i2, i3, i4, efc_D, efc_aref, n)
    efc_floss[n] = 0.0
    efc_mu[n] = 0.0
    return 1
}

#: `out[oo:oo+4] = a * b` (MuJoCo's mju_mulQuat) for quaternions at `a[ao]`, `b[bo]`.
@compile
fn _qmul(a: list[float], ao: int, b: list[float], bo: int, out: list[float], oo: int) -> void {
    let a0 = a[ao]
    let a1 = a[ao + 1]
    let a2 = a[ao + 2]
    let a3 = a[ao + 3]
    let b0 = b[bo]
    let b1 = b[bo + 1]
    let b2 = b[bo + 2]
    let b3 = b[bo + 3]
    out[oo] = a0 * b0 - a1 * b1 + (-a2 * b2 - a3 * b3)
    out[oo + 1] = a0 * b1 + a1 * b0 + (a2 * b3 - a3 * b2)
    out[oo + 2] = a0 * b2 - a1 * b3 + (a2 * b0 + a3 * b1)
    out[oo + 3] = a0 * b3 + a1 * b2 + (-a2 * b1 + a3 * b0)
}

#: `out[oo:oo+4] = q * (0, v)` (MuJoCo's mju_mulQuatAxis).
@compile
fn _qmul_axis(
    q: list[float],
    qo: int,
    vx: float,
    vy: float,
    vz: float,
    out: list[float],
    oo: int
) -> void {
    let q0 = q[qo]
    let q1 = q[qo + 1]
    let q2 = q[qo + 2]
    let q3 = q[qo + 3]
    out[oo] = -q1 * vx - q2 * vy - q3 * vz
    out[oo + 1] = q0 * vx - q3 * vy + q2 * vz
    out[oo + 2] = q3 * vx + q0 * vy - q1 * vz
    out[oo + 3] = -q2 * vx + q1 * vy + q0 * vz
}

#: MuJoCo's mj_jacDot times `qvel` for world point `p` on `body`: translational into `out[oo:oo+3]`, rotational into
#: `out[oo+3:oo+6]`.
@compile
fn _jacdot_v(
    body: int,
    px: float,
    py: float,
    pz: float,
    body_rootid: list[int],
    body_lastdof: list[int],
    dof_parentid: list[int],
    dof_jntid: list[int],
    dof_bodyid: list[int],
    jnt_type: list[int],
    jnt_dofadr: list[int],
    subtree_com: list[float],
    cdof: list[float],
    cdof_dot: list[float],
    cvel: list[float],
    qvel: list[float],
    out: list[float],
    oo: int
) -> void {
    let r = body_rootid[body]
    let ox = px - subtree_com[3 * r]
    let oy = py - subtree_com[3 * r + 1]
    let oz = pz - subtree_com[3 * r + 2]
    let v = 6 * body
    let wx = cvel[v]
    let wy = cvel[v + 1]
    let wz = cvel[v + 2]
    let lx = cvel[v + 3] - (oy * wz - oz * wy)
    let ly = cvel[v + 4] - (oz * wx - ox * wz)
    let lz = cvel[v + 5] - (ox * wy - oy * wx)
    var tx = 0.0
    var ty = 0.0
    var tz = 0.0
    var rx = 0.0
    var ry = 0.0
    var rz = 0.0
    var i = body_lastdof[body]
    while i >= 0 {
        let q = 6 * i
        var d0 = cdof_dot[q]
        var d1 = cdof_dot[q + 1]
        var d2 = cdof_dot[q + 2]
        var d3 = cdof_dot[q + 3]
        var d4 = cdof_dot[q + 4]
        var d5 = cdof_dot[q + 5]
        let j = dof_jntid[i]
        let t = jnt_type[j]
        if t == 1 or t == 0 and i >= jnt_dofadr[j] + 3 {
            let b = 6 * dof_bodyid[i]
            let c0 = cdof[q]
            let c1 = cdof[q + 1]
            let c2 = cdof[q + 2]
            let c3 = cdof[q + 3]
            let c4 = cdof[q + 4]
            let c5 = cdof[q + 5]
            let v0 = cvel[b]
            let v1 = cvel[b + 1]
            let v2 = cvel[b + 2]
            let v3 = cvel[b + 3]
            let v4 = cvel[b + 4]
            let v5 = cvel[b + 5]
            d0 = -v2 * c1 + v1 * c2
            d1 = v2 * c0 - v0 * c2
            d2 = -v1 * c0 + v0 * c1
            d3 = -v2 * c4 + v1 * c5
            d4 = v2 * c3 - v0 * c5
            d5 = -v1 * c3 + v0 * c4
            d3 += -v5 * c1 + v4 * c2
            d4 += v5 * c0 - v3 * c2
            d5 += -v4 * c0 + v3 * c1
        }
        let qv = qvel[i]
        rx += d0 * qv
        ry += d1 * qv
        rz += d2 * qv
        let c0 = cdof[q]
        let c1 = cdof[q + 1]
        let c2 = cdof[q + 2]
        tx += (d3 + (d1 * oz - d2 * oy) + (c1 * lz - c2 * ly)) * qv
        ty += (d4 + (d2 * ox - d0 * oz) + (c2 * lx - c0 * lz)) * qv
        tz += (d5 + (d0 * oy - d1 * ox) + (c0 * ly - c1 * lx)) * qv
        i = dof_parentid[i]
    }
    out[oo] = tx
    out[oo + 1] = ty
    out[oo + 2] = tz
    out[oo + 3] = rx
    out[oo + 4] = ry
    out[oo + 5] = rz
}

#: World anchors of connect/weld equality `e` (MuJoCo's mj_equalityAnchors) into `out[0:6]`.
@compile
fn _eq_anchors(
    e: int,
    eq_int: list[int],
    eq_float: list[float],
    xpos: list[float],
    xmat: list[float],
    out: list[float]
) -> void {
    let kind = eq_int[5 * e]
    let b1 = eq_int[5 * e + 1]
    let b2 = eq_int[5 * e + 2]
    let fo = 18 * e
    let a1 = if kind == 0 { fo } else { fo + 3 }
    let a2 = if kind == 0 { fo + 3 } else { fo }
    for r in 0..3 {
        out[r] = xmat[9 * b1 + 3 * r] * eq_float[a1] +
            xmat[9 * b1 + 3 * r + 1] * eq_float[a1 + 1] +
            xmat[9 * b1 + 3 * r + 2] * eq_float[a1 + 2]
        out[r] = out[r] + xpos[3 * b1 + r]
        out[3 + r] = xmat[9 * b2 + 3 * r] * eq_float[a2] +
            xmat[9 * b2 + 3 * r + 1] * eq_float[a2 + 1] +
            xmat[9 * b2 + 3 * r + 2] * eq_float[a2 + 2]
        out[3 + r] = out[3 + r] + xpos[3 * b2 + r]
    }
}

#: MuJoCo 4.0.1's Jdot v correction of connect and weld rows: subtracted from their `efc_aref` (equality rows come
#: first, in equality order). `tmp` is scratch of at least 40 floats.
@compile
pub fn eq_jdotv(
    eq_int: list[int],
    eq_float: list[float],
    xpos: list[float],
    xmat: list[float],
    xquat: list[float],
    body_rootid: list[int],
    body_lastdof: list[int],
    dof_parentid: list[int],
    dof_jntid: list[int],
    dof_bodyid: list[int],
    jnt_type: list[int],
    jnt_dofadr: list[int],
    subtree_com: list[float],
    cdof: list[float],
    cdof_dot: list[float],
    cvel: list[float],
    qvel: list[float],
    efc_aref: list[float],
    tmp: list[float],
    site_bodyid: list[int],
    site_quat: list[float],
    site_xpos: list[float]
) -> void {
    var row = 0
    for e in 0..eq_int.len() // 5 {
        if eq_int[5 * e + 3] == 0 { continue }
        let kind = eq_int[5 * e]
        if kind > 1 {
            row += 1
            continue
        }
        let sites = eq_int[5 * e + 4] == 1
        let o1 = eq_int[5 * e + 1]
        let o2 = eq_int[5 * e + 2]
        let b1 = if sites { site_bodyid[o1] } else { o1 }
        let b2 = if sites { site_bodyid[o2] } else { o2 }
        if sites {
            for r in 0..3 {
                tmp[r] = site_xpos[3 * o1 + r]
                tmp[3 + r] = site_xpos[3 * o2 + r]
            }
        } else {
            _eq_anchors(e, eq_int, eq_float, xpos, xmat, tmp)
        }
        _jacdot_v(
            b1,
            tmp[0],
            tmp[1],
            tmp[2],
            body_rootid,
            body_lastdof,
            dof_parentid,
            dof_jntid,
            dof_bodyid,
            jnt_type,
            jnt_dofadr,
            subtree_com,
            cdof,
            cdof_dot,
            cvel,
            qvel,
            tmp,
            6
        )
        _jacdot_v(
            b2,
            tmp[3],
            tmp[4],
            tmp[5],
            body_rootid,
            body_lastdof,
            dof_parentid,
            dof_jntid,
            dof_bodyid,
            jnt_type,
            jnt_dofadr,
            subtree_com,
            cdof,
            cdof_dot,
            cvel,
            qvel,
            tmp,
            12
        )
        for r in 0..3 { efc_aref[row + r] -= tmp[6 + r] - tmp[12 + r] }
        row += 3
        if kind == 1 {
            let fo = 18 * e
            let ts = eq_float[fo + 10]
            if sites {
                _qmul(xquat, 4 * b1, site_quat, 4 * o1, tmp, 18)
                _qmul(xquat, 4 * b2, site_quat, 4 * o2, tmp, 22)
                tmp[23] = -tmp[23]
                tmp[24] = -tmp[24]
                tmp[25] = -tmp[25]
            } else {
                _qmul(xquat, 4 * b1, eq_float, fo + 6, tmp, 18)
                tmp[22] = xquat[4 * b2]
                tmp[23] = -xquat[4 * b2 + 1]
                tmp[24] = -xquat[4 * b2 + 2]
                tmp[25] = -xquat[4 * b2 + 3]
            }
            let w1x = cvel[6 * b1]
            let w1y = cvel[6 * b1 + 1]
            let w1z = cvel[6 * b1 + 2]
            let w2x = cvel[6 * b2]
            let w2y = cvel[6 * b2 + 1]
            let w2z = cvel[6 * b2 + 2]
            let dx = w1x - w2x
            let dy = w1y - w2y
            let dz = w1z - w2z
            let a = 4 * b1
            let qa0 = if sites { tmp[18] } else { xquat[a] }
            let qa1 = if sites { tmp[19] } else { xquat[a + 1] }
            let qa2 = if sites { tmp[20] } else { xquat[a + 2] }
            let qa3 = if sites { tmp[21] } else { xquat[a + 3] }
            tmp[26] = 0.5 * (-w1x * qa1 - w1y * qa2 - w1z * qa3)
            tmp[27] = 0.5 * (w1x * qa0 + w1y * qa3 - w1z * qa2)
            tmp[28] = 0.5 * (-w1x * qa3 + w1y * qa0 + w1z * qa1)
            tmp[29] = 0.5 * (w1x * qa2 - w1y * qa1 + w1z * qa0)
            if sites {
                for k in 0..4 { tmp[30 + k] = tmp[26 + k] }
            } else {
                _qmul(tmp, 26, eq_float, fo + 6, tmp, 30)
            }
            let c = 4 * b2
            let qb0 = if sites { tmp[22] } else { xquat[c] }
            let qb1 = if sites { -tmp[23] } else { xquat[c + 1] }
            let qb2 = if sites { -tmp[24] } else { xquat[c + 2] }
            let qb3 = if sites { -tmp[25] } else { xquat[c + 3] }
            tmp[34] = 0.5 * (-w2x * qb1 - w2y * qb2 - w2z * qb3)
            tmp[35] = -(0.5 * (w2x * qb0 + w2y * qb3 - w2z * qb2))
            tmp[36] = -(0.5 * (-w2x * qb3 + w2y * qb0 + w2z * qb1))
            tmp[37] = -(0.5 * (w2x * qb2 - w2y * qb1 + w2z * qb0))
            let jx = tmp[9] - tmp[15]
            let jy = tmp[10] - tmp[16]
            let jz = tmp[11] - tmp[17]
            _qmul_axis(tmp, 34, dx, dy, dz, tmp, 0)
            _qmul(tmp, 0, tmp, 18, tmp, 6)
            _qmul_axis(tmp, 22, jx, jy, jz, tmp, 0)
            _qmul(tmp, 0, tmp, 18, tmp, 10)
            _qmul_axis(tmp, 22, dx, dy, dz, tmp, 0)
            _qmul(tmp, 0, tmp, 30, tmp, 14)
            for r in 0..3 {
                efc_aref[row + r] -= 0.5 * (tmp[7 + r] + tmp[11 + r] + tmp[15 + r]) * ts
            }
            row += 3
        }
    }
}

#: Site frames from their bodies (MuJoCo's mj_local2Global): `site_xpos`, `site_xmat` (row-major) and `site_xquat`.
@compile
pub fn site_frames(
    nsite: int,
    site_bodyid: list[int],
    site_pos: list[float],
    site_quat: list[float],
    xpos: list[float],
    xmat: list[float],
    xquat: list[float],
    site_xpos: list[float],
    site_xmat: list[float],
    site_xquat: list[float]
) -> void {
    for s in 0..nsite {
        let b = site_bodyid[s]
        let m = 9 * b
        let px = site_pos[3 * s]
        let py = site_pos[3 * s + 1]
        let pz = site_pos[3 * s + 2]
        for r in 0..3 {
            site_xpos[3 * s + r] = xmat[m + 3 * r] * px +
                xmat[m + 3 * r + 1] * py +
                xmat[m + 3 * r + 2] * pz
            site_xpos[3 * s + r] = site_xpos[3 * s + r] + xpos[3 * b + r]
        }
        _qmul(xquat, 4 * b, site_quat, 4 * s, site_xquat, 4 * s)
        let qw = site_xquat[4 * s]
        let qx = site_xquat[4 * s + 1]
        let qy = site_xquat[4 * s + 2]
        let qz = site_xquat[4 * s + 3]
        let n = sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
        let w = qw / n
        let x = qx / n
        let y = qy / n
        let z = qz / n
        site_xquat[4 * s] = w
        site_xquat[4 * s + 1] = x
        site_xquat[4 * s + 2] = y
        site_xquat[4 * s + 3] = z
        let o = 9 * s
        site_xmat[o] = w * w + x * x - y * y - z * z
        site_xmat[o + 1] = 2.0 * (x * y - w * z)
        site_xmat[o + 2] = 2.0 * (x * z + w * y)
        site_xmat[o + 3] = 2.0 * (x * y + w * z)
        site_xmat[o + 4] = w * w - x * x + y * y - z * z
        site_xmat[o + 5] = 2.0 * (y * z - w * x)
        site_xmat[o + 6] = 2.0 * (x * z - w * y)
        site_xmat[o + 7] = 2.0 * (y * z + w * x)
        site_xmat[o + 8] = w * w - x * x - y * y + z * z
    }
}

#: Tendon lengths, velocities and Jacobians (MuJoCo's mj_tendon) into `ten_state`: `[length (nt), velocity (nt),
#: J (nt x nv, dense rows)]`. Spatial segments between sites on different bodies add `dif' (J_b - J_a) / divisor`.
@compile
pub fn tendon_kin(
    nv: int,
    ten_int: list[int],
    ten_float: list[float],
    jnt_qposadr: list[int],
    jnt_dofadr: list[int],
    site_bodyid: list[int],
    site_xpos: list[float],
    qpos: list[float],
    qvel: list[float],
    body_rootid: list[int],
    body_lastdof: list[int],
    dof_parentid: list[int],
    subtree_com: list[float],
    cdof: list[float],
    ten_state: list[float]
) -> void {
    let nt = ten_int[0]
    for k in 0..nt * (2 + nv) { ten_state[k] = 0.0 }
    let wbase = 1 + 3 * nt
    let pbase = 25 * nt
    for t in 0..nt {
        let adr = ten_int[1 + 3 * t]
        let num = ten_int[2 + 3 * t]
        let jr = 2 * nt + t * nv
        var length = 0.0
        if ten_int[3 + 3 * t] == 0 {
            for w in adr..adr + num {
                let j = ten_int[wbase + 2 * w + 1]
                let c = ten_float[pbase + w]
                length += c * qpos[jnt_qposadr[j]]
                let d = jnt_dofadr[j]
                ten_state[jr + d] = 1.0 * ten_state[jr + d] + c * 1.0
            }
        } else {
            var divisor = 1.0
            var j = 0
            while j < num - 1 {
                let t0 = ten_int[wbase + 2 * (adr + j)]
                let t1 = ten_int[wbase + 2 * (adr + j + 1)]
                if t0 == 2 or t1 == 2 {
                    if t0 == 2 { divisor = ten_float[pbase + adr + j] }
                    j += 1
                    continue
                }
                var step = 1
                var s1 = ten_int[wbase + 2 * (adr + j + 1) + 1]
                if t1 == 3 or t1 == 4 {
                    s1 = ten_int[wbase + 2 * (adr + j + 2) + 1]
                    step = 2
                }
                let s0 = ten_int[wbase + 2 * (adr + j) + 1]
                let ax = site_xpos[3 * s0]
                let ay = site_xpos[3 * s0 + 1]
                let az = site_xpos[3 * s0 + 2]
                let bx = site_xpos[3 * s1]
                let by = site_xpos[3 * s1 + 1]
                let bz = site_xpos[3 * s1 + 2]
                var dx = bx - ax
                var dy = by - ay
                var dz = bz - az
                let dist = sqrt(dx * dx + dy * dy + dz * dz)
                length += dist / divisor
                let b0 = site_bodyid[s0]
                let b1 = site_bodyid[s1]
                if b0 != b1 {
                    if dist >= 1e-15 {
                        dx = dx / dist
                        dy = dy / dist
                        dz = dz / dist
                    }
                    let c0 = 3 * body_rootid[b0]
                    let c1 = 3 * body_rootid[b1]
                    var d0 = body_lastdof[b0]
                    var d1 = body_lastdof[b1]
                    while d0 >= 0 or d1 >= 0 {
                        let da = max(d0, d1)
                        let q = 6 * da
                        let w0 = cdof[q]
                        let w1 = cdof[q + 1]
                        let w2 = cdof[q + 2]
                        var jx = 0.0
                        var jy = 0.0
                        var jz = 0.0
                        if d1 == da {
                            let ox = bx - subtree_com[c1]
                            let oy = by - subtree_com[c1 + 1]
                            let oz = bz - subtree_com[c1 + 2]
                            jx = cdof[q + 3] + w1 * oz - w2 * oy
                            jy = cdof[q + 4] + w2 * ox - w0 * oz
                            jz = cdof[q + 5] + w0 * oy - w1 * ox
                        }
                        if d0 == da {
                            let ox = ax - subtree_com[c0]
                            let oy = ay - subtree_com[c0 + 1]
                            let oz = az - subtree_com[c0 + 2]
                            jx = jx - (cdof[q + 3] + w1 * oz - w2 * oy)
                            jy = jy - (cdof[q + 4] + w2 * ox - w0 * oz)
                            jz = jz - (cdof[q + 5] + w0 * oy - w1 * ox)
                            d0 = dof_parentid[d0]
                        }
                        if d1 == da { d1 = dof_parentid[d1] }
                        let tmp = jx * dx + jy * dy + jz * dz
                        ten_state[jr + da] = 1.0 * ten_state[jr + da] + 1.0 / divisor * tmp
                    }
                }
                j += step
            }
        }
        ten_state[t] = length
        var v = 0.0
        for d in 0..nv { v += ten_state[jr + d] * qvel[d] }
        ten_state[nt + t] = v
    }
}

#: implicitfast's matrix when tendons damp: `A = M + diag(extra) - h sum (J' B J)` kept to the mass matrix's tree
#: sparsity (MuJoCo gathers qDeriv into M's pattern; terms between dofs on different branches are dropped), for
#: tendon dampers and the velocity bias of tendon actuators. `extra` already holds the diagonal.
@compile
pub fn implicit_tendon_matrix(
    nv: int,
    nu: int,
    h: float,
    M: list[float],
    extra: list[float],
    dof_parentid: list[int],
    actuator_jnt: list[int],
    actuator_gear: list[float],
    actuator_bias: list[float],
    ten_int: list[int],
    ten_float: list[float],
    ten_state: list[float],
    A: list[float]
) -> void {
    let nt = ten_int[0]
    for i in 0..nv {
        A[i * nv + i] = M[i * nv + i]
        var j = dof_parentid[i]
        while j >= 0 {
            A[i * nv + j] = M[i * nv + j]
            j = dof_parentid[j]
        }
    }
    for t in 0..nt {
        var b = -ten_float[25 * t + 7]
        for a in 0..nu {
            if actuator_jnt[a] == -1 - t {
                b += actuator_gear[a] * actuator_gear[a] * actuator_bias[3 * a + 2]
            }
        }
        if b == 0.0 { continue }
        let jr = 2 * nt + t * nv
        for i in 0..nv {
            let ji = ten_state[jr + i]
            if ji == 0.0 { continue }
            var j = dof_parentid[i]
            while j >= 0 {
                A[i * nv + j] -= h * ji * b * ten_state[jr + j]
                j = dof_parentid[j]
            }
        }
    }
    for i in 0..nv { A[i * nv + i] = A[i * nv + i] + extra[i] }
}

#: Row `n` = `sgn` times tendon `t`'s Jacobian (its nonzeros, in descending dof order); returns the count.
@compile
fn _ten_row(
    nv: int,
    nt: int,
    t: int,
    sgn: float,
    ten_state: list[float],
    efc_ind: list[int],
    efc_J: list[float],
    n: int
) -> int {
    let jr = 2 * nt + t * nv
    var k = 0
    for r in 0..nv {
        let d = nv - 1 - r
        let v = ten_state[jr + d]
        if v == 0.0 { continue }
        efc_ind[n * nv + k] = d
        efc_J[n * nv + k] = sgn * v
        k += 1
    }
    return k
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
    jac: list[float],
    xpos: list[float],
    xmat: list[float],
    xquat: list[float],
    qpos0: list[float],
    eq_int: list[int],
    eq_float: list[float],
    ten_int: list[int],
    ten_float: list[float],
    ten_state: list[float],
    site_bodyid: list[int],
    site_xpos: list[float],
    site_xquat: list[float],
    servo_force: list[float],
    servo_vel: list[float],
    servo_solref: list[float],
    servo_solimp: list[float]
) -> int {
    var n = 0
    let nt = ten_int[0]
    for e in 0..eq_int.len() // 5 {
        if eq_int[5 * e + 3] == 0 { continue }
        let made = _eq_rows(
            e,
            n,
            nv,
            cap,
            timestep,
            eq_int,
            eq_float,
            ten_int,
            ten_float,
            ten_state,
            site_bodyid,
            site_xpos,
            site_xquat,
            xpos,
            xmat,
            xquat,
            qpos,
            qpos0,
            qvel,
            jnt_qposadr,
            jnt_dofadr,
            dof_invweight0,
            dof_parentid,
            body_lastdof,
            body_rootid,
            body_invweight0,
            subtree_com,
            cdof,
            efc_type,
            efc_id,
            efc_nnz,
            efc_ind,
            efc_J,
            efc_D,
            efc_aref,
            efc_floss,
            efc_mu,
            chain,
            jac
        )
        if made < 0 { return -1 }
        n += made
    }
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
    for d in 0..nv {
        let fmax = servo_force[d]
        if fmax > 0.0 {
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
                qvel[d] - servo_vel[d],
                dof_invweight0[d],
                servo_solref[0],
                servo_solref[1],
                servo_solimp[0],
                servo_solimp[1],
                servo_solimp[2],
                servo_solimp[3],
                servo_solimp[4],
                efc_D,
                efc_aref,
                n
            )
            efc_floss[n] = fmax
            efc_mu[n] = 0.0
            n += 1
        }
    }
    for t in 0..nt {
        let o = 25 * t
        let fl = ten_float[o + 8]
        if fl <= 0.0 { continue }
        if n >= cap { return -1 }
        let nnz = _ten_row(nv, nt, t, 1.0, ten_state, efc_ind, efc_J, n)
        efc_type[n] = 1
        efc_id[n] = t
        efc_nnz[n] = nnz
        row_params(
            timestep,
            0.0,
            0.0,
            ten_state[nt + t],
            ten_float[o + 1],
            ten_float[o + 18],
            ten_float[o + 19],
            ten_float[o + 20],
            ten_float[o + 21],
            ten_float[o + 22],
            ten_float[o + 23],
            ten_float[o + 24],
            efc_D,
            efc_aref,
            n
        )
        efc_floss[n] = fl
        efc_mu[n] = 0.0
        n += 1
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
    for t in 0..nt {
        let o = 25 * t
        if ten_float[o + 2] == 0.0 { continue }
        let length = ten_state[t]
        let dmin = length - ten_float[o + 3]
        let dmaxv = ten_float[o + 4] - length
        let pos = min(dmin, dmaxv) - ten_float[o + 5]
        if pos >= 0.0 { continue }
        if n >= cap { return -1 }
        let sgn = if dmin < dmaxv { 1.0 } else { -1.0 }
        let nnz = _ten_row(nv, nt, t, sgn, ten_state, efc_ind, efc_J, n)
        efc_type[n] = 2
        efc_id[n] = t
        efc_nnz[n] = nnz
        row_params(
            timestep,
            pos,
            pos,
            sgn * ten_state[nt + t],
            ten_float[o + 1],
            ten_float[o + 11],
            ten_float[o + 12],
            ten_float[o + 13],
            ten_float[o + 14],
            ten_float[o + 15],
            ten_float[o + 16],
            ten_float[o + 17],
            efc_D,
            efc_aref,
            n
        )
        efc_floss[n] = 0.0
        efc_mu[n] = 0.0
        n += 1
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
            if d1 == da and d2 == da { break }
            chain[nnz] = if d2 == da { 2 * da + 1 } else { 2 * da }
            nnz += 1
            if d1 == da { d1 = dof_parentid[d1] }
            if d2 == da { d2 = dof_parentid[d2] }
        }
        let px = con[o + 1]
        let py = con[o + 2]
        let pz = con[o + 3]
        let ox1 = px - subtree_com[3 * body_rootid[b1]]
        let oy1 = py - subtree_com[3 * body_rootid[b1] + 1]
        let oz1 = pz - subtree_com[3 * body_rootid[b1] + 2]
        let ox2 = px - subtree_com[3 * body_rootid[b2]]
        let oy2 = py - subtree_com[3 * body_rootid[b2] + 1]
        let oz2 = pz - subtree_com[3 * body_rootid[b2] + 2]
        let nrow = if cone == 1 { dim } elif dim == 1 { 1 } else { 2 * (dim - 1) }
        if n + nrow > cap { return -1 }
        con_efc[c] = n
        let plain = cone == 1 or dim == 1
        let c4 = con[o + 4]
        let c5 = con[o + 5]
        let c6 = con[o + 6]
        let c7 = con[o + 7]
        let c8 = con[o + 8]
        let c9 = con[o + 9]
        let c10 = con[o + 10]
        let c11 = con[o + 11]
        let c12 = con[o + 12]
        let f1 = con[o + 13]
        let f2 = if dim > 2 { con[o + 14] } else { 0.0 }
        let f3 = if dim > 3 { con[o + 15] } else { 0.0 }
        let f4 = if dim > 4 { con[o + 16] } else { 0.0 }
        let f5 = if dim > 5 { con[o + 17] } else { 0.0 }
        for r in 0..nrow { efc_aref[n + r] = 0.0 }
        for k in 0..nnz {
            let code = chain[k]
            let d = code >> 1
            let q = 6 * d
            let second = code & 1 == 1
            let sg = if second { 1.0 } else { -1.0 }
            let ox = if second { ox2 } else { ox1 }
            let oy = if second { oy2 } else { oy1 }
            let oz = if second { oz2 } else { oz1 }
            let w0 = cdof[q]
            let w1 = cdof[q + 1]
            let w2 = cdof[q + 2]
            let jx = sg * (cdof[q + 3] + w1 * oz - w2 * oy)
            let jy = sg * (cdof[q + 4] + w2 * ox - w0 * oz)
            let jz = sg * (cdof[q + 5] + w0 * oy - w1 * ox)
            let ax = sg * w0
            let ay = sg * w1
            let az = sg * w2
            let p0 = jx * c4 + jy * c5 + jz * c6
            let p1 = jx * c7 + jy * c8 + jz * c9
            let p2 = jx * c10 + jy * c11 + jz * c12
            let p3 = ax * c4 + ay * c5 + az * c6
            let p4 = ax * c7 + ay * c8 + az * c9
            let p5 = ax * c10 + ay * c11 + az * c12
            let qv = qvel[d]
            var rb = n * nv + k
            for r in 0..nrow {
                let pick = if plain { r } else { (r >> 1) + 1 }
                let pp = if pick == 0 {
                    p0
                } elif pick == 1 {
                    p1
                } elif pick == 2 {
                    p2
                } elif pick == 3 {
                    p3
                } elif pick == 4 {
                    p4
                } else {
                    p5
                }
                var v = pp
                if not plain {
                    let fp = if pick == 1 {
                        f1
                    } elif pick == 2 {
                        f2
                    } elif pick == 3 {
                        f3
                    } elif pick == 4 {
                        f4
                    } else {
                        f5
                    }
                    v = p0 + (if r & 1 == 0 { fp } else { -fp }) * pp
                }
                efc_ind[rb] = d
                efc_J[rb] = v
                efc_aref[n + r] += v * qv
                rb += nv
            }
        }
        let mu0 = con[o + 13]
        var invw = body_invweight0[2 * b1] + body_invweight0[2 * b2]
        let ctype = if dim == 1 { 3 } elif cone == 1 { 5 } else { 4 }
        if cone == 0 and dim > 1 { invw = (invw + mu0 * mu0 * invw) * 2.0 * mu0 * mu0 * impinv }
        let dmax = min(max(con[o + 21], 0.0001), 0.9999)
        let imp = _impedance(pos, con[o + 20], con[o + 21], con[o + 22], con[o + 23], con[o + 24])
        let k0 = _ref_k(timestep, con[o + 18], con[o + 19], dmax)
        let b0 = _ref_b(timestep, con[o + 18], con[o + 19], dmax)
        let fr0 = if con[o + 30] != 0.0 or con[o + 31] != 0.0 { con[o + 30] } else { con[o + 18] }
        let fr1 = if con[o + 30] != 0.0 or con[o + 31] != 0.0 { con[o + 31] } else { con[o + 19] }
        let kf1 = _ref_k(timestep, fr0, fr1, dmax)
        let bf1 = _ref_b(timestep, fr0, fr1, dmax)
        for r in 0..nrow {
            let row = n + r
            efc_type[row] = ctype
            efc_id[row] = c
            efc_nnz[row] = nnz
            let vel = efc_aref[row]
            var w = invw
            var pa = pos
            var kk = k0
            var bb = b0
            if cone == 1 and r > 0 {
                w = w * impinv
                if r > 1 {
                    let fi = con[o + 12 + r]
                    w = w * mu0 * mu0 / (fi * fi)
                }
                pa = 0.0
                kk = kf1
                bb = bf1
            }
            efc_D[row] = 1.0 / max(w * (1.0 - imp) / imp, 1e-15)
            efc_aref[row] = -kk * imp * pa - bb * vel
            efc_floss[row] = 0.0
            efc_mu[row] = if cone == 1 and r > 0 { con[o + 12 + r] } else { mu0 }
        }
        n += nrow
    }
    return n
}

pub const ST_SATISFIED: int = 0
pub const ST_QUADRATIC: int = 1
pub const ST_LINEARNEG: int = 2
pub const ST_LINEARPOS: int = 3

#: `out[r] = J_r . x` for every row.
@compile
pub fn jmul(
    nefc: int,
    nv: int,
    efc_nnz: list[int],
    efc_ind: list[int],
    efc_J: list[float],
    x: list[float],
    out: list[float]
) -> void {
    for r in 0..nefc {
        var s = 0.0
        let b = r * nv
        for k in 0..efc_nnz[r] { s += efc_J[b + k] * x[efc_ind[b + k]] }
        out[r] = s
    }
}

#: `out = J' f`.
@compile
pub fn jtmul(
    nefc: int,
    nv: int,
    efc_nnz: list[int],
    efc_ind: list[int],
    efc_J: list[float],
    f: list[float],
    out: list[float]
) -> void {
    for i in 0..nv { out[i] = 0.0 }
    for r in 0..nefc {
        let fr = f[r]
        if fr == 0.0 { continue }
        let b = r * nv
        for k in 0..efc_nnz[r] { out[efc_ind[b + k]] += efc_J[b + k] * fr }
    }
}

#: `out = M x` using the tree sparsity of `M` (nonzero only between a dof and its ancestors).
@compile
pub fn mulm(
    nv: int,
    dof_parentid: list[int],
    M: list[float],
    x: list[float],
    out: list[float]
) -> void {
    for i in 0..nv { out[i] = M[i * nv + i] * x[i] }
    for i in 0..nv {
        var j = dof_parentid[i]
        while j >= 0 {
            let mij = M[i * nv + j]
            out[i] += mij * x[j]
            out[j] += mij * x[i]
            j = dof_parentid[j]
        }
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
fn _ell_zone(
    r: int,
    dim: int,
    alpha: float,
    mu: float,
    efc_mu: list[float],
    jaref: list[float],
    jv: list[float]
) -> int {
    let n = (jaref[r] + alpha * jv[r]) * mu
    var tt = 0.0
    for j in 1..dim {
        let u = (jaref[r + j] + alpha * jv[r + j]) * efc_mu[r + j]
        tt += u * u
    }
    let t = sqrt(tt)
    if n >= mu * t or t <= 0.0 and n >= 0.0 { return 0 }
    if mu * n + t <= 0.0 or t <= 0.0 and n < 0.0 { return 1 }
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
fn _cone_hess(
    r: int,
    dim: int,
    alpha: float,
    mu: float,
    efc_D: list[float],
    efc_mu: list[float],
    jaref: list[float],
    jv: list[float],
    hc: list[float]
) -> void {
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

#: `H = M + J' D J` over quadratic rows plus the cone blocks, factored in place as lower Cholesky within each row's
#: envelope (`hfirst[i]` is row i's first structural nonzero; fill-in stays inside it). The previous call's envelope is
#: cleared first, so `H` and `hfirst` must persist between calls. Returns false if not positive definite.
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
    H: list[float],
    hfirst: list[int],
    dof_parentid: list[int]
) -> bool {
    for i in 0..nv {
        for c in hfirst[i]..i + 1 { H[i * nv + c] = 0.0 }
    }
    for i in 0..nv {
        var j = i
        var lo = i
        while j >= 0 {
            H[i * nv + j] = M[i * nv + j]
            lo = j
            j = dof_parentid[j]
        }
        hfirst[i] = lo
    }
    var r = 0
    while r < nefc {
        let t = efc_type[r]
        var e = r + 1
        if t >= 3 {
            while e < nefc and efc_type[e] == t and efc_id[e] == efc_id[r] { e += 1 }
        }
        let k = e - r
        let n = efc_nnz[r]
        let b0 = r * nv
        let cone = t == 5 and state[r] == 4
        let wo = k * k
        var any = cone
        if cone {
            let mu = efc_mu[r] / sqrt(impratio)
            _cone_hess(r, k, 0.0, mu, efc_D, efc_mu, jaref, jaref, hc)
            for i in 0..k {
                for c in 0..n {
                    var s = 0.0
                    for j in 0..k { s += hc[i * k + j] * efc_J[(r + j) * nv + c] }
                    hc[wo + i * n + c] = s
                }
            }
        } else {
            for i in 0..k {
                if state[r + i] == 1 { any = true }
            }
        }
        if not any {
            r = e
            continue
        }
        if cone {
            for a in 0..n {
                let row = efc_ind[b0 + a] * nv
                let v0 = efc_J[b0 + a]
                if k == 1 {
                    for c in a..n { H[row + efc_ind[b0 + c]] += v0 * hc[wo + c] }
                    continue
                }
                let v1 = efc_J[b0 + 1 * nv + a]
                if k == 2 {
                    for c in a..n {
                        H[row + efc_ind[b0 + c]] += v0 * hc[wo + c] + v1 * hc[wo + 1 * n + c]
                    }
                    continue
                }
                let v2 = efc_J[b0 + 2 * nv + a]
                if k == 3 {
                    for c in a..n {
                        H[row + efc_ind[b0 + c]] += v0 * hc[wo + c] +
                            v1 * hc[wo + 1 * n + c] +
                            v2 * hc[wo + 2 * n + c]
                    }
                    continue
                }
                let v3 = efc_J[b0 + 3 * nv + a]
                if k == 4 {
                    for c in a..n {
                        H[row + efc_ind[b0 + c]] += v0 * hc[wo + c] +
                            v1 * hc[wo + 1 * n + c] +
                            v2 * hc[wo + 2 * n + c] +
                            v3 * hc[wo + 3 * n + c]
                    }
                    continue
                }
                if k == 6 {
                    let v4 = efc_J[b0 + 4 * nv + a]
                    let v5 = efc_J[b0 + 5 * nv + a]
                    for c in a..n {
                        H[row + efc_ind[b0 + c]] += v0 * hc[wo + c] +
                            v1 * hc[wo + 1 * n + c] +
                            v2 * hc[wo + 2 * n + c] +
                            v3 * hc[wo + 3 * n + c] +
                            v4 * hc[wo + 4 * n + c] +
                            v5 * hc[wo + 5 * n + c]
                    }
                    continue
                }
                for c in a..n {
                    var s = 0.0
                    for i in 0..k {
                        s += efc_J[b0 + i * nv + a] * hc[wo + i * n + c]
                    }
                    H[row + efc_ind[b0 + c]] += s
                }
            }
        } else {
            let w0 = if state[r] == 1 { efc_D[r] } else { 0.0 }
            let w1 = if k > 1 and state[r + 1] == 1 { efc_D[r + 1] } else { 0.0 }
            let w2 = if k > 2 and state[r + 2] == 1 { efc_D[r + 2] } else { 0.0 }
            let w3 = if k > 3 and state[r + 3] == 1 { efc_D[r + 3] } else { 0.0 }
            let w4 = if k > 4 and state[r + 4] == 1 { efc_D[r + 4] } else { 0.0 }
            let w5 = if k > 5 and state[r + 5] == 1 { efc_D[r + 5] } else { 0.0 }
            for a in 0..n {
                let row = efc_ind[b0 + a] * nv
                let v0 = w0 * efc_J[b0 + a]
                if k == 1 {
                    for c in a..n { H[row + efc_ind[b0 + c]] += v0 * efc_J[b0 + c] }
                    continue
                }
                let v1 = w1 * efc_J[b0 + 1 * nv + a]
                if k == 2 {
                    for c in a..n {
                        H[row + efc_ind[b0 + c]] += v0 * efc_J[b0 + c] + v1 * efc_J[b0 + 1 * nv + c]
                    }
                    continue
                }
                let v2 = w2 * efc_J[b0 + 2 * nv + a]
                if k == 3 {
                    for c in a..n {
                        H[row + efc_ind[b0 + c]] += v0 * efc_J[b0 + c] +
                            v1 * efc_J[b0 + 1 * nv + c] +
                            v2 * efc_J[b0 + 2 * nv + c]
                    }
                    continue
                }
                let v3 = w3 * efc_J[b0 + 3 * nv + a]
                if k == 4 {
                    for c in a..n {
                        H[row + efc_ind[b0 + c]] += v0 * efc_J[b0 + c] +
                            v1 * efc_J[b0 + 1 * nv + c] +
                            v2 * efc_J[b0 + 2 * nv + c] +
                            v3 * efc_J[b0 + 3 * nv + c]
                    }
                    continue
                }
                if k == 6 {
                    let v4 = w4 * efc_J[b0 + 4 * nv + a]
                    let v5 = w5 * efc_J[b0 + 5 * nv + a]
                    for c in a..n {
                        H[row + efc_ind[b0 + c]] += v0 * efc_J[b0 + c] +
                            v1 * efc_J[b0 + 1 * nv + c] +
                            v2 * efc_J[b0 + 2 * nv + c] +
                            v3 * efc_J[b0 + 3 * nv + c] +
                            v4 * efc_J[b0 + 4 * nv + c] +
                            v5 * efc_J[b0 + 5 * nv + c]
                    }
                    continue
                }
                for c in a..n {
                    var s = 0.0
                    for i in 0..k {
                        s += (if state[r + i] == 1 {
                            efc_D[r + i] * efc_J[b0 + i * nv + a]
                        } else {
                            0.0
                        }) * efc_J[b0 + i * nv + c]
                    }
                    H[row + efc_ind[b0 + c]] += s
                }
            }
        }
        r = e
    }
    for q in 0..nefc {
        if state[q] != 1 and state[q] != 4 { continue }
        let b = q * nv
        let n = efc_nnz[q]
        let lo = efc_ind[b + n - 1]
        for a in 0..n {
            let i = efc_ind[b + a]
            if lo < hfirst[i] { hfirst[i] = lo }
        }
    }
    for j in 0..nv {
        let fj = hfirst[j]
        var s = H[j * nv + j]
        for k in fj..j { s -= H[j * nv + k] * H[j * nv + k] }
        if s <= 1e-15 { return false }
        let ljj = sqrt(s)
        H[j * nv + j] = ljj
        let inv = 1.0 / ljj
        for i in j + 1..nv {
            let fi = hfirst[i]
            if fi > j { continue }
            var t = H[i * nv + j]
            for k in max(fi, fj)..j { t -= H[i * nv + k] * H[j * nv + k] }
            H[i * nv + j] = t * inv
        }
    }
    return true
}

#: Solve `L L' x = b` in place (`L` from `hessian`).
@compile
pub fn chol_solve(nv: int, H: list[float], hfirst: list[int], x: list[float]) -> void {
    for i in 0..nv {
        var s = x[i]
        for k in hfirst[i]..i { s -= H[i * nv + k] * x[k] }
        x[i] = s / H[i * nv + i]
    }
    for t in 0..nv {
        let i = nv - 1 - t
        let xi = x[i] / H[i * nv + i]
        x[i] = xi
        for k in hfirst[i]..i { x[k] -= H[i * nv + k] * xi }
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
                for j in 0..dim {
                    g += efc_D[r + j] * (jaref[r + j] + alpha * jv[r + j]) * jv[r + j]
                }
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

#: Minimizer along `search` of the convex cost: safeguarded Newton on its directional derivative, stopped when the
#: slope falls below `tol` times the initial slope (MuJoCo's ls_tolerance).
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
    var lo = 0.0
    var hi = -1.0
    let g0 = _ls_grad(
        nefc,
        impratio,
        0.0,
        qa,
        qb,
        efc_type,
        efc_id,
        efc_D,
        efc_floss,
        efc_mu,
        jaref,
        jv
    )
    if g0 >= 0.0 { return 0.0 }
    let gtol = -tol * g0
    var a = 0.0
    var g = g0
    var h = _ls_hess(
        nefc,
        impratio,
        0.0,
        qa,
        efc_type,
        efc_id,
        efc_D,
        efc_floss,
        efc_mu,
        jaref,
        jv,
        hc
    )
    for _it in 0..60 {
        var next = if h > 0.0 { a - g / h } else { a + 1.0 }
        if hi >= 0.0 and (next <= lo or next >= hi) { next = 0.5 * (lo + hi) }
        if next <= lo { next = lo + 0.5 * (if hi >= 0.0 { hi - lo } else { 1.0 }) }
        a = next
        g = _ls_grad(
            nefc,
            impratio,
            a,
            qa,
            qb,
            efc_type,
            efc_id,
            efc_D,
            efc_floss,
            efc_mu,
            jaref,
            jv
        )
        h = _ls_hess(
            nefc,
            impratio,
            a,
            qa,
            efc_type,
            efc_id,
            efc_D,
            efc_floss,
            efc_mu,
            jaref,
            jv,
            hc
        )
        if g < 0.0 { lo = a } else { hi = a }
        if (if g < 0.0 { -g } else { g }) < gtol { break }
        if hi >= 0.0 and hi - lo < 1e-14 * (1.0 + hi) { break }
    }
    return a
}

#: MuJoCo's PrimalPrepare: per-row quadratic coefficients of the cost along `jv` into `quad` (3 per row; an elliptic
#: block's first row also holds U0, V0, T0, Dm in the next four slots).
@compile
fn _ls_prepare(
    nefc: int,
    impratio: float,
    efc_type: list[int],
    efc_id: list[int],
    efc_D: list[float],
    efc_mu: list[float],
    jaref: list[float],
    jv: list[float],
    quad: list[float]
) -> void {
    var i = 0
    while i < nefc {
        let d0 = efc_D[i]
        let dj0 = d0 * jaref[i]
        var q0 = jaref[i] * dj0
        var q1 = jv[i] * dj0
        var q2 = jv[i] * d0 * jv[i]
        if efc_type[i] == 5 {
            let dim = _ell_dim(nefc, i, efc_type, efc_id)
            let mu = efc_mu[i] / sqrt(impratio)
            var uu = 0.0
            for j in 1..dim {
                let dj = efc_D[i + j] * jaref[i + j]
                q0 += jaref[i + j] * dj
                q1 += jv[i + j] * dj
                q2 += jv[i + j] * efc_D[i + j] * jv[i + j]
                let u = jaref[i + j] * efc_mu[i + j]
                uu += u * u
            }
            quad[3 * i + 3] = jaref[i] * mu
            quad[3 * i + 4] = jv[i] * mu
            quad[3 * i + 5] = sqrt(uu)
            quad[3 * i + 6] = d0 / (mu * mu * (1.0 + mu * mu))
            quad[3 * i] = q0 * 0.5
            quad[3 * i + 1] = q1
            quad[3 * i + 2] = q2 * 0.5
            i += dim
            continue
        }
        quad[3 * i] = q0 * 0.5
        quad[3 * i + 1] = q1
        quad[3 * i + 2] = q2 * 0.5
        i += 1
    }
}

@compile
fn _fric_cost(x: float, f: float, rf: float, d: float) -> float {
    if -rf < x and x < rf { return 0.5 * d * x * x }
    if x <= -rf { return f * (-0.5 * rf - x) }
    return f * (-0.5 * rf + x)
}

@compile
fn _ell_cost_dif(
    q: list[float],
    o: int,
    alpha: float,
    mu: float,
    n: float,
    t: float,
    tsqr_delta: float
) -> float {
    let u0 = q[o + 3]
    let v0 = q[o + 4]
    let t0 = q[o + 5]
    let dm = q[o + 6]
    var z0 = 0
    if t0 <= 0.0 {
        z0 = if u0 < 0.0 { 2 } else { 1 }
    } elif u0 >= mu * t0 {
        z0 = 1
    } elif mu * u0 + t0 <= 0.0 {
        z0 = 2
    } else {
        z0 = 3
    }
    var za = 0
    if t <= 0.0 {
        za = if n < 0.0 { 2 } else { 1 }
    } elif n >= mu * t {
        za = 1
    } elif mu * n + t <= 0.0 {
        za = 2
    } else {
        za = 3
    }
    if z0 == 1 and za == 1 { return 0.0 }
    if z0 == 2 and za == 2 { return alpha * alpha * q[o + 2] + alpha * q[o + 1] }
    if z0 == 3 and za == 3 {
        let t_delta = tsqr_delta / (t + t0)
        let r_delta = alpha * v0 - mu * t_delta
        let r0 = u0 - mu * t0
        return 0.5 * dm * r_delta * (2.0 * r0 + r_delta)
    }
    if z0 == 3 and za == 2 {
        let dq = alpha * (alpha * q[o + 2] + q[o + 1])
        let b0 = mu * u0 + t0
        return dq + 0.5 * dm * b0 * b0
    }
    if z0 == 2 and za == 3 {
        let dq = alpha * (alpha * q[o + 2] + q[o + 1])
        let b = mu * n + t
        return dq - 0.5 * dm * b * b
    }
    if z0 == 1 and za == 2 { return alpha * alpha * q[o + 2] + alpha * q[o + 1] + q[o] }
    if z0 == 1 and za == 3 {
        let r = n - mu * t
        return 0.5 * dm * r * r
    }
    if z0 == 3 and za == 1 {
        let r0 = u0 - mu * t0
        return -0.5 * dm * r0 * r0
    }
    if z0 == 2 and za == 1 { return -q[o] }
    return 0.0
}

#: MuJoCo's PrimalEval at step `alpha`: cost change from alpha 0 and its first two derivatives into `out[o:o+3]`.
@compile
fn _ls_eval(
    alpha: float,
    nefc: int,
    impratio: float,
    qg1: float,
    qg2: float,
    efc_type: list[int],
    efc_id: list[int],
    efc_D: list[float],
    efc_floss: list[float],
    efc_mu: list[float],
    jaref: list[float],
    jv: list[float],
    quad: list[float],
    out: list[float],
    o: int
) -> void {
    var cost = 0.0
    var g = 0.0
    var h = 0.0
    var t0 = 0.0
    var t1 = qg1
    var t2 = qg2
    var i = 0
    while i < nefc {
        let typ = efc_type[i]
        if typ == 0 {
            t1 += quad[3 * i + 1]
            t2 += quad[3 * i + 2]
            i += 1
            continue
        }
        if typ == 1 {
            let start = jaref[i]
            let dir = jv[i]
            let x = start + alpha * dir
            let f = efc_floss[i]
            let d = efc_D[i]
            let rf = f / d
            let s0 = if -rf < start and start < rf { 0 } elif start <= -rf { -1 } else { 1 }
            let sx = if -rf < x and x < rf { 0 } elif x <= -rf { -1 } else { 1 }
            if s0 == 0 and sx == 0 {
                cost += 0.5 * d * (x - start) * (x + start)
            } elif s0 == -1 and sx == -1 {
                cost += f * (start - x)
            } elif s0 == 1 and sx == 1 {
                cost += f * (x - start)
            } else {
                cost += _fric_cost(x, f, rf, d) - _fric_cost(start, f, rf, d)
            }
            if -rf < x and x < rf {
                g += d * x * dir
                h += d * dir * dir
            } elif x <= -rf {
                g += -f * dir
            } else {
                g += f * dir
            }
            i += 1
            continue
        }
        if typ == 5 {
            let dim = _ell_dim(nefc, i, efc_type, efc_id)
            let mu = efc_mu[i] / sqrt(impratio)
            let u0 = quad[3 * i + 3]
            let v0 = quad[3 * i + 4]
            let dm = quad[3 * i + 6]
            let n = u0 + alpha * v0
            var tsqr = 0.0
            var wv = 0.0
            var tsqr_delta = 0.0
            for j in 1..dim {
                let uj = jaref[i + j] * efc_mu[i + j]
                let vj = jv[i + j] * efc_mu[i + j]
                let wj = uj + alpha * vj
                tsqr += wj * wj
                wv += wj * vj
                tsqr_delta += alpha * vj * (uj + wj)
            }
            let t = sqrt(tsqr)
            cost += _ell_cost_dif(quad, 3 * i, alpha, mu, n, t, tsqr_delta)
            if tsqr <= 0.0 {
                if n < 0.0 {
                    g += 2.0 * alpha * quad[3 * i + 2] + quad[3 * i + 1]
                    h += 2.0 * quad[3 * i + 2]
                }
            } elif n >= mu * t {
                let _top = 0
            } elif mu * n + t <= 0.0 {
                g += 2.0 * alpha * quad[3 * i + 2] + quad[3 * i + 1]
                h += 2.0 * quad[3 * i + 2]
            } else {
                var det = 0.0
                for j in 1..dim {
                    let wj = (jaref[i + j] * efc_mu[i + j] + alpha * (jv[i + j] * efc_mu[i + j])) /
                        t
                    let vj = jv[i + j] * efc_mu[i + j]
                    for k in j + 1..dim {
                        let wk = (jaref[i + k] * efc_mu[i + k] + alpha * (jv[i + k] * efc_mu[i + k])) /
                            t
                        let vk = jv[i + k] * efc_mu[i + k]
                        let djk = wj * vk - wk * vj
                        det += djk * djk
                    }
                }
                let n1 = v0
                let tt1 = wv / t
                g += dm * (n - mu * t) * (n1 - mu * tt1)
                h += dm * ((n1 - mu * tt1) * (n1 - mu * tt1) + (n / t - mu) * (-mu * det))
            }
            i += dim
            continue
        }
        let start = jaref[i]
        let x = start + alpha * jv[i]
        let cost0 = if start < 0.0 { quad[3 * i] } else { 0.0 }
        if x < 0.0 {
            t0 += quad[3 * i] - cost0
            t1 += quad[3 * i + 1]
            t2 += quad[3 * i + 2]
        } else {
            cost -= cost0
        }
        i += 1
    }
    cost += alpha * alpha * t2 + alpha * t1 + t0
    g += 2.0 * alpha * t2 + t1
    h += 2.0 * t2
    if h <= 0.0 { h = 1e-15 }
    out[o] = alpha
    out[o + 1] = cost
    out[o + 2] = g
    out[o + 3] = h
}

#: Copy the point at `b` (alpha, cost, d1, d2) over the point at `a` in `pt`.
@compile
fn _pt_copy(pt: list[float], a: int, b: int) -> void {
    for k in 0..4 { pt[a + k] = pt[b + k] }
}

#: MuJoCo's updateBracket for bracket end `p` against the three candidates; refreshes `pnext` when it moves.
@compile
fn _ls_bracket(
    pt: list[float],
    p: int,
    pnext: int,
    nefc: int,
    impratio: float,
    qg1: float,
    qg2: float,
    efc_type: list[int],
    efc_id: list[int],
    efc_D: list[float],
    efc_floss: list[float],
    efc_mu: list[float],
    jaref: list[float],
    jv: list[float],
    quad: list[float]
) -> int {
    var flag = 0
    for c in 0..3 {
        let cand = 32 + 4 * c
        if pt[p + 2] < 0.0 and pt[cand + 2] < 0.0 and pt[p + 2] < pt[cand + 2] {
            _pt_copy(pt, p, cand)
            flag = 1
        } elif pt[p + 2] > 0.0 and pt[cand + 2] > 0.0 and pt[p + 2] > pt[cand + 2] {
            _pt_copy(pt, p, cand)
            flag = 2
        }
    }
    if flag != 0 {
        let a = pt[p] - pt[p + 2] / pt[p + 3]
        _ls_eval(
            a,
            nefc,
            impratio,
            qg1,
            qg2,
            efc_type,
            efc_id,
            efc_D,
            efc_floss,
            efc_mu,
            jaref,
            jv,
            quad,
            pt,
            pnext
        )
    }
    return flag
}

#: MuJoCo 4.0.1's PrimalSearch along `search` (whose `mv` = M search and `jv` = J search are computed): Newton steps
#: on the 1-D cost, then a bracketed search; stops when the slope is below `tolerance` (MuJoCo's tolerance times
#: ls_tolerance) scaled by |search| / scale, or after `iterations` evaluations. `pt` is scratch of 48 floats.
@compile
pub fn primal_search(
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
    quad: list[float],
    pt: list[float],
    scale: float,
    tolerance: float,
    iterations: int
) -> float {
    var sn = 0.0
    for i in 0..nv { sn += search[i] * search[i] }
    let snorm = sqrt(sn)
    if snorm < 1e-15 { return 0.0 }
    let gtol = tolerance * snorm / scale
    var a1 = 0.0
    var a2 = 0.0
    for i in 0..nv {
        a1 += search[i] * ma[i]
        a2 += qfrc_smooth[i] * search[i]
    }
    let qg1 = a1 - a2
    var a3 = 0.0
    for i in 0..nv { a3 += search[i] * mv[i] }
    let qg2 = 0.5 * a3
    _ls_prepare(nefc, impratio, efc_type, efc_id, efc_D, efc_mu, jaref, jv, quad)
    var evals = 0
    _ls_eval(
        0.0,
        nefc,
        impratio,
        qg1,
        qg2,
        efc_type,
        efc_id,
        efc_D,
        efc_floss,
        efc_mu,
        jaref,
        jv,
        quad,
        pt,
        0
    )
    evals += 1
    _ls_eval(
        pt[0] - pt[2] / pt[3],
        nefc,
        impratio,
        qg1,
        qg2,
        efc_type,
        efc_id,
        efc_D,
        efc_floss,
        efc_mu,
        jaref,
        jv,
        quad,
        pt,
        4
    )
    evals += 1
    if abs(pt[6]) < gtol and (pt[4] == 0.0 or pt[5] < 0.0) { return pt[4] }
    let dir = if pt[6] < 0.0 { 1.0 } else { -1.0 }
    _pt_copy(pt, 8, 0)
    while pt[6] * dir <= -gtol and evals < iterations {
        _pt_copy(pt, 8, 4)
        _ls_eval(
            pt[4] - pt[6] / pt[7],
            nefc,
            impratio,
            qg1,
            qg2,
            efc_type,
            efc_id,
            efc_D,
            efc_floss,
            efc_mu,
            jaref,
            jv,
            quad,
            pt,
            4
        )
        evals += 1
        if abs(pt[6]) < gtol and pt[5] < 0.0 { return pt[4] }
    }
    if evals >= iterations { return pt[4] }
    _pt_copy(pt, 20, 4)
    _ls_eval(
        pt[4] - pt[6] / pt[7],
        nefc,
        impratio,
        qg1,
        qg2,
        efc_type,
        efc_id,
        efc_D,
        efc_floss,
        efc_mu,
        jaref,
        jv,
        quad,
        pt,
        16
    )
    evals += 1
    while evals < iterations {
        _ls_eval(
            0.5 * (pt[4] + pt[8]),
            nefc,
            impratio,
            qg1,
            qg2,
            efc_type,
            efc_id,
            efc_D,
            efc_floss,
            efc_mu,
            jaref,
            jv,
            quad,
            pt,
            12
        )
        evals += 1
        _pt_copy(pt, 32, 16)
        _pt_copy(pt, 36, 20)
        _pt_copy(pt, 40, 12)
        var best = -1
        var bestcost = 0.0
        for c in 0..3 {
            let o = 32 + 4 * c
            if abs(pt[o + 2]) < gtol and (best == -1 or pt[o + 1] < bestcost) {
                bestcost = pt[o + 1]
                best = o
            }
        }
        if best >= 0 { return pt[best] }
        let b1 = _ls_bracket(
            pt,
            4,
            16,
            nefc,
            impratio,
            qg1,
            qg2,
            efc_type,
            efc_id,
            efc_D,
            efc_floss,
            efc_mu,
            jaref,
            jv,
            quad
        )
        if b1 != 0 { evals += 1 }
        let b2 = _ls_bracket(
            pt,
            8,
            20,
            nefc,
            impratio,
            qg1,
            qg2,
            efc_type,
            efc_id,
            efc_D,
            efc_floss,
            efc_mu,
            jaref,
            jv,
            quad
        )
        if b2 != 0 { evals += 1 }
        if b1 == 0 and b2 == 0 { return pt[12] }
    }
    if pt[5] <= pt[9] and pt[5] < 0.0 { return pt[4] }
    if pt[9] <= pt[5] and pt[9] < 0.0 { return pt[8] }
    return 0.0
}

#: Newton iterations from `qacc` (warm start), terminating as MuJoCo 4.0.1's primal solver does: with scale
#: 1/trace(M), no iteration when the warm start's duality-gap bound and gradient are both below `tolerance` (or, after
#: the Hessian, its Newton decrement and gradient are); in the loop, stop on small improvement, gradient or decrement.
#: `L`/`Dinv` factor `M`; `warm_cost` is `warmstart`'s result (state already evaluated at `qacc` when not negative). Leaves `qacc`, `force`, `state` and `qfrc_constraint` solved; returns the iteration count.
@compile
pub fn newton(
    nv: int,
    nefc: int,
    iterations: int,
    tolerance: float,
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
    H: list[float],
    hfirst: list[int],
    dof_parentid: list[int],
    L: list[float],
    Dinv: list[float],
    warm_cost: float,
    quad: list[float]
) -> int {
    var trace = 0.0
    for i in 0..nv { trace += M[i * nv + i] }
    let scale = 1.0 / max(1e-15, trace)
    var cost = warm_cost
    if warm_cost < 0.0 {
        mulm(nv, dof_parentid, M, qacc, ma)
        jmul(nefc, nv, efc_nnz, efc_ind, efc_J, qacc, jaref)
        for r in 0..nefc { jaref[r] -= efc_aref[r] }
        cost = update_rows(
            nefc,
            impratio,
            efc_type,
            efc_id,
            efc_D,
            efc_floss,
            efc_mu,
            jaref,
            force,
            state
        )
        for i in 0..nv { cost += 0.5 * (ma[i] - qfrc_smooth[i]) * (qacc[i] - qacc_smooth[i]) }
    }
    jtmul(nefc, nv, efc_nnz, efc_ind, efc_J, force, qfrc_constraint)
    var gn = 0.0
    for i in 0..nv {
        grad[i] = ma[i] - qfrc_smooth[i] - qfrc_constraint[i]
        gn += grad[i] * grad[i]
        search[i] = grad[i]
    }
    let small_gradient = scale * sqrt(gn) < tolerance
    solve(nv, dof_parentid, L, Dinv, search, 0)
    var gap = 0.0
    for i in 0..nv { gap += grad[i] * search[i] }
    if small_gradient and max(0.0, 0.5 * scale * gap) < tolerance { return 0 }
    if not hessian(nv, nefc, impratio, M, efc_type, efc_id, efc_nnz, efc_ind, efc_J, efc_D, efc_mu, jaref, state, hc, H, hfirst, dof_parentid) {
        return 0
    }
    for i in 0..nv { search[i] = grad[i] }
    chol_solve(nv, H, hfirst, search)
    var dec = 0.0
    for i in 0..nv { dec += grad[i] * search[i] }
    if small_gradient and max(0.0, 0.5 * scale * dec) < tolerance { return 0 }
    for i in 0..nv { search[i] = -search[i] }
    var it = 0
    while it < iterations {
        mulm(nv, dof_parentid, M, search, mv)
        jmul(nefc, nv, efc_nnz, efc_ind, efc_J, search, jv)
        let alpha = primal_search(
            nefc,
            nv,
            impratio,
            efc_type,
            efc_id,
            efc_D,
            efc_floss,
            efc_mu,
            jaref,
            jv,
            search,
            mv,
            ma,
            qfrc_smooth,
            quad,
            hc,
            scale,
            tolerance * 0.01,
            50
        )
        if alpha == 0.0 { break }
        for i in 0..nv {
            qacc[i] += alpha * search[i]
            ma[i] += alpha * mv[i]
        }
        for r in 0..nefc { jaref[r] += alpha * jv[r] }
        let old = cost
        cost = update_rows(
            nefc,
            impratio,
            efc_type,
            efc_id,
            efc_D,
            efc_floss,
            efc_mu,
            jaref,
            force,
            state
        )
        for i in 0..nv { cost += 0.5 * (ma[i] - qfrc_smooth[i]) * (qacc[i] - qacc_smooth[i]) }
        jtmul(nefc, nv, efc_nnz, efc_ind, efc_J, force, qfrc_constraint)
        gn = 0.0
        for i in 0..nv {
            grad[i] = ma[i] - qfrc_smooth[i] - qfrc_constraint[i]
            gn += grad[i] * grad[i]
        }
        it += 1
        let improvement = scale * (old - cost)
        if improvement > 0.0 and improvement < tolerance or
            scale * sqrt(gn) < tolerance or
            it >= iterations {
            break
        }
        if not hessian(nv, nefc, impratio, M, efc_type, efc_id, efc_nnz, efc_ind, efc_J, efc_D, efc_mu, jaref, state, hc, H, hfirst, dof_parentid) {
            break
        }
        for i in 0..nv { search[i] = grad[i] }
        chol_solve(nv, H, hfirst, search)
        dec = 0.0
        for i in 0..nv { dec += grad[i] * search[i] }
        if max(0.0, 0.5 * scale * dec) < tolerance { break }
        for i in 0..nv { search[i] = -search[i] }
    }
    return it
}

#: Start Newton from the previous step's `qacc_warm` or from `qacc_smooth`, whichever costs less (as MuJoCo does).
#: `qacc_smooth` is evaluated first, so when the warm start wins, `ma`, `jaref`, `force` and `state` already hold its
#: values; returns its cost then (Newton skips recomputing them), or -1 when `qacc_smooth` won.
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
    state: list[int],
    dof_parentid: list[int]
) -> float {
    jmul(nefc, nv, efc_nnz, efc_ind, efc_J, qacc_smooth, jaref)
    for r in 0..nefc { jaref[r] -= efc_aref[r] }
    let cs = update_rows(
        nefc,
        impratio,
        efc_type,
        efc_id,
        efc_D,
        efc_floss,
        efc_mu,
        jaref,
        force,
        state
    )
    mulm(nv, dof_parentid, M, qacc_warm, ma)
    jmul(nefc, nv, efc_nnz, efc_ind, efc_J, qacc_warm, jaref)
    for r in 0..nefc { jaref[r] -= efc_aref[r] }
    var cw = update_rows(
        nefc,
        impratio,
        efc_type,
        efc_id,
        efc_D,
        efc_floss,
        efc_mu,
        jaref,
        force,
        state
    )
    for i in 0..nv { cw += 0.5 * (ma[i] - qfrc_smooth[i]) * (qacc_warm[i] - qacc_smooth[i]) }
    if cw < cs {
        for i in 0..nv { qacc[i] = qacc_warm[i] }
        return cw
    }
    for i in 0..nv { qacc[i] = qacc_smooth[i] }
    return -1.0
}

@compile
pub fn xfrc_accumulate(
    nbody: int,
    body_lastdof: list[int],
    body_rootid: list[int],
    dof_parentid: list[int],
    xipos: list[float],
    subtree_com: list[float],
    cdof: list[float],
    xfrc: list[float],
    qfrc: list[float]
) -> void {
    #: Add each body's external wrench `xfrc` (force then torque, world frame, at the body's center of mass `xipos`) to
    #: `qfrc` through the body Jacobian, as MuJoCo's mj_xfrcAccumulate.
    for b in 1..nbody {
        let o = 6 * b
        if xfrc[o] == 0.0 and
            xfrc[o + 1] == 0.0 and
            xfrc[o + 2] == 0.0 and
            xfrc[o + 3] == 0.0 and
            xfrc[o + 4] == 0.0 and
            xfrc[o + 5] == 0.0 {
            continue
        }
        let c = 3 * body_rootid[b]
        let ox = xipos[3 * b] - subtree_com[c]
        let oy = xipos[3 * b + 1] - subtree_com[c + 1]
        let oz = xipos[3 * b + 2] - subtree_com[c + 2]
        var d = body_lastdof[b]
        while d >= 0 {
            let q = 6 * d
            let wx = cdof[q]
            let wy = cdof[q + 1]
            let wz = cdof[q + 2]
            let jx = cdof[q + 3] + (wy * oz - wz * oy)
            let jy = cdof[q + 4] + (wz * ox - wx * oz)
            let jz = cdof[q + 5] + (wx * oy - wy * ox)
            qfrc[d] += xfrc[o] * jx +
                xfrc[o + 1] * jy +
                xfrc[o + 2] * jz +
                (xfrc[o + 3] * wx + xfrc[o + 4] * wy + xfrc[o + 5] * wz)
            d = dof_parentid[d]
        }
    }
}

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
    ten_int: list[int],
    ten_float: list[float],
    ten_state: list[float],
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
        qfrc_passive[d] = 0.0
        qfrc_actuator[d] = -dof_damping[d] * qvel[d]
        extra[d] = if integrator == 3 or integrator == 0 and eulerdamp {
            h * dof_damping[d]
        } else {
            0.0
        }
    }
    for j in 0..njnt {
        let t = jnt_type[j]
        let k = jnt_stiffness[j]
        if k != 0.0 and t >= 2 {
            let d = jnt_dofadr[j]
            qfrc_passive[d] -= k * (qpos[jnt_qposadr[j]] - jnt_springref[j])
        }
    }
    let nt = ten_int[0]
    for t in 0..nt {
        let o = 25 * t
        let length = ten_state[t]
        var fs = 0.0
        if ten_float[o + 6] != 0.0 {
            let lo = ten_float[o + 9]
            let hi = ten_float[o + 10]
            let x = if length > hi { length - hi } elif length < lo { length - lo } else { 0.0 }
            fs = -x * ten_float[o + 6]
        }
        let fd = if ten_float[o + 7] != 0.0 { -ten_state[nt + t] * ten_float[o + 7] } else { 0.0 }
        if fs == 0.0 and fd == 0.0 and ten_float[o + 7] == 0.0 { continue }
        let jr = 2 * nt + t * nv
        for d in 0..nv {
            let jd = ten_state[jr + d]
            if jd == 0.0 { continue }
            qfrc_passive[d] += jd * fs
            qfrc_actuator[d] += jd * fd
            if integrator == 3 { extra[d] += h * ten_float[o + 7] * jd * jd }
        }
    }
    for d in 0..nv {
        qfrc_passive[d] = qfrc_passive[d] + qfrc_actuator[d]
        qfrc_actuator[d] = 0.0
    }
    for a in 0..nu {
        let j = actuator_jnt[a]
        let gear = actuator_gear[a]
        var c = ctrl[a]
        if actuator_ctrllimited[a] != 0 {
            c = min(max(c, actuator_ctrlrange[2 * a]), actuator_ctrlrange[2 * a + 1])
        }
        let b2 = actuator_bias[3 * a + 2]
        if j < 0 {
            let t = -1 - j
            let jr = 2 * nt + t * nv
            var velocity = 0.0
            for d in 0..nv { velocity += gear * ten_state[jr + d] * qvel[d] }
            var ft = actuator_gain[a] * c +
                actuator_bias[3 * a] +
                actuator_bias[3 * a + 1] * (gear * ten_state[t]) +
                b2 * velocity
            if actuator_forcelimited[a] != 0 {
                ft = min(max(ft, actuator_forcerange[2 * a]), actuator_forcerange[2 * a + 1])
            }
            actuator_force[a] = ft
            for d in 0..nv {
                let jd = ten_state[jr + d]
                if jd == 0.0 { continue }
                qfrc_actuator[d] += gear * jd * ft
                if integrator == 3 { extra[d] -= h * (gear * jd) * (gear * jd) * b2 }
            }
            continue
        }
        let d = jnt_dofadr[j]
        var f = actuator_gain[a] * c +
            actuator_bias[3 * a] +
            actuator_bias[3 * a + 1] * gear * qpos[jnt_qposadr[j]] +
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
    integrate_pos(njnt, h, jnt_type, jnt_qposadr, jnt_dofadr, qvel, qpos, 0)
}

#: `qpos` moved by velocity `vel` over `h` (MuJoCo's mj_integratePos): positions linearly, quaternions by the
#: exponential map.
@compile
pub fn integrate_pos(
    njnt: int,
    h: float,
    jnt_type: list[int],
    jnt_qposadr: list[int],
    jnt_dofadr: list[int],
    qvel: list[float],
    qpos: list[float],
    voff: int
) -> void {
    for j in 0..njnt {
        let t = jnt_type[j]
        var a = jnt_qposadr[j]
        var d = jnt_dofadr[j]
        if t == 0 {
            qpos[a] += h * qvel[voff + d]
            qpos[a + 1] += h * qvel[voff + d + 1]
            qpos[a + 2] += h * qvel[voff + d + 2]
            a += 3
            d += 3
        }
        if t <= 1 {
            let wx = qvel[voff + d]
            let wy = qvel[voff + d + 1]
            let wz = qvel[voff + d + 2]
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
            qpos[a] += h * qvel[voff + d]
        }
    }
}

#: MuJoCo's RKMK correction (rkCorrectVel): the rotational velocity of each ball and free joint in `vel` (at `off`)
#: becomes the rate of its rotation vector `rot = h dxv`: `vel + rot x vel / 2 + c(|rot|^2) rot x (rot x vel)`.
@compile
pub fn rk_correct(
    njnt: int,
    h: float,
    jnt_type: list[int],
    jnt_dofadr: list[int],
    dxv: list[float],
    vel: list[float],
    off: int,
    doff: int
) -> void {
    for j in 0..njnt {
        let t = jnt_type[j]
        if t > 1 { continue }
        let d = jnt_dofadr[j] + (if t == 0 { 3 } else { 0 })
        var rx = h * dxv[doff + d]
        var ry = h * dxv[doff + d + 1]
        var rz = h * dxv[doff + d + 2]
        var xx = rx * rx + ry * ry + rz * rz
        let pi = 3.141592653589793
        if xx > pi * pi {
            let x = sqrt(xx)
            let sc = (x - 2.0 * pi * floor(x / (2.0 * pi) + 0.5)) / x
            rx *= sc
            ry *= sc
            rz *= sc
            xx = rx * rx + ry * ry + rz * rz
        }
        var c = 0.0
        if xx < 1.75 * 1.75 {
            c = 1.230313397310169e-14
            c = 3.1615515500778219e-13 + xx * c
            c = 1.3455485951057888e-11 + xx * c
            c = 5.2828494303844588e-10 + xx * c
            c = 2.0876900642039142e-08 + xx * c
            c = 8.2671949071520734e-07 + xx * c
            c = 3.3068783094433201e-05 + xx * c
            c = 0.0013888888888859755 + xx * c
            c = 0.083333333333333384 + xx * c
        } else {
            let x = sqrt(xx)
            c = (1.0 - 0.5 * x * fcos(0.5 * x) / fsin(0.5 * x)) / xx
        }
        let vx = vel[off + d]
        let vy = vel[off + d + 1]
        let vz = vel[off + d + 2]
        let ax = ry * vz - rz * vy
        let ay = rz * vx - rx * vz
        let az = rx * vy - ry * vx
        let bx = ry * az - rz * ay
        let by = rz * ax - rx * az
        let bz = rx * ay - ry * ax
        vel[off + d] = vx + 0.5 * ax + c * bx
        vel[off + d + 1] = vy + 0.5 * ay + c * by
        vel[off + d + 2] = vz + 0.5 * az + c * bz
    }
}

#: Put back the state saved at the start of an RK4 step (`rk[0:nq]` positions, `rk[nq:nq+nv]` velocities).
@compile
pub fn rk_restore(nq: int, nv: int, rk: list[float], qpos: list[float], qvel: list[float]) -> void {
    for i in 0..nq { qpos[i] = rk[i] }
    for i in 0..nv { qvel[i] = rk[nq + i] }
}

#: Whether the oriented boxes of two box or mesh geoms (local bounds for meshes) are separated by more than `margin`
#: along one of the 15 separating axes, so the pair can skip the narrowphase.
@compile
fn _obb_apart(
    g1: int,
    g2: int,
    margin: float,
    geom_type: list[int],
    geom_size: list[float],
    geom_lbox: list[float],
    geom_xpos: list[float],
    geom_xmat: list[float],
    tmp: list[float]
) -> bool {
    for s in 0..2 {
        let g = if s == 0 { g1 } else { g2 }
        let o = 9 * g
        let mesh = geom_type[g] == 7
        let lx = if mesh { geom_lbox[6 * g] } else { 0.0 }
        let ly = if mesh { geom_lbox[6 * g + 1] } else { 0.0 }
        let lz = if mesh { geom_lbox[6 * g + 2] } else { 0.0 }
        tmp[6 * s] = geom_xpos[3 * g] +
            geom_xmat[o] * lx +
            geom_xmat[o + 1] * ly +
            geom_xmat[o + 2] * lz
        tmp[6 * s + 1] = geom_xpos[3 * g + 1] +
            geom_xmat[o + 3] * lx +
            geom_xmat[o + 4] * ly +
            geom_xmat[o + 5] * lz
        tmp[6 * s + 2] = geom_xpos[3 * g + 2] +
            geom_xmat[o + 6] * lx +
            geom_xmat[o + 7] * ly +
            geom_xmat[o + 8] * lz
        for a in 0..3 {
            tmp[6 * s + 3 + a] = if mesh { geom_lbox[6 * g + 3 + a] } else { geom_size[3 * g + a] }
        }
    }
    let tx = tmp[6] - tmp[0]
    let ty = tmp[7] - tmp[1]
    let tz = tmp[8] - tmp[2]
    let a = 9 * g1
    let b = 9 * g2
    for i in 0..3 {
        for j in 0..3 {
            var r = 0.0
            for k in 0..3 { r += geom_xmat[a + 3 * k + i] * geom_xmat[b + 3 * k + j] }
            tmp[12 + 3 * i + j] = r
            tmp[21 + 3 * i + j] = (if r < 0.0 { -r } else { r }) + 1e-12
        }
    }
    for i in 0..3 {
        let t = tx * geom_xmat[a + i] + ty * geom_xmat[a + 3 + i] + tz * geom_xmat[a + 6 + i]
        var rb = 0.0
        for j in 0..3 { rb += tmp[9 + j] * tmp[21 + 3 * i + j] }
        if (if t < 0.0 { -t } else { t }) > tmp[3 + i] + rb + margin { return true }
    }
    for j in 0..3 {
        let t = tx * geom_xmat[b + j] + ty * geom_xmat[b + 3 + j] + tz * geom_xmat[b + 6 + j]
        var ra = 0.0
        for i in 0..3 { ra += tmp[3 + i] * tmp[21 + 3 * i + j] }
        if (if t < 0.0 { -t } else { t }) > ra + tmp[9 + j] + margin { return true }
    }
    let ta0 = tx * geom_xmat[a] + ty * geom_xmat[a + 3] + tz * geom_xmat[a + 6]
    let ta1 = tx * geom_xmat[a + 1] + ty * geom_xmat[a + 4] + tz * geom_xmat[a + 7]
    let ta2 = tx * geom_xmat[a + 2] + ty * geom_xmat[a + 5] + tz * geom_xmat[a + 8]
    for i in 0..3 {
        let i1 = (i + 1) % 3
        let i2 = (i + 2) % 3
        let t1 = if i1 == 0 { ta0 } elif i1 == 1 { ta1 } else { ta2 }
        let t2 = if i2 == 0 { ta0 } elif i2 == 1 { ta1 } else { ta2 }
        for j in 0..3 {
            let j1 = (j + 1) % 3
            let j2 = (j + 2) % 3
            let ra = tmp[3 + i1] * tmp[21 + 3 * i2 + j] + tmp[3 + i2] * tmp[21 + 3 * i1 + j]
            let rb = tmp[9 + j1] * tmp[21 + 3 * i + j2] + tmp[9 + j2] * tmp[21 + 3 * i + j1]
            let t = t2 * tmp[12 + 3 * i1 + j] - t1 * tmp[12 + 3 * i2 + j]
            if (if t < 0.0 { -t } else { t }) > ra + rb + margin { return true }
        }
    }
    return false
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
    if geom_contype[g1] & geom_conaffinity[g2] == 0 and geom_contype[g2] & geom_conaffinity[g1] == 0 {
        return false
    }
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
        if e1 == b1 and e2 == b2 or e1 == b2 and e2 == b1 { return false }
    }
    return true
}

#: Narrowphase over candidate pairs and mixing of contact parameters; returns the contact count or -1 when `cap` is hit.
@compile
pub fn collide_pairs(
    npair: int,
    pairs: list[int],
    col_geoms: list[int],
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
    geom_lbox: list[float],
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
        var g1 = col_geoms[pairs[2 * p]]
        var g2 = col_geoms[pairs[2 * p + 1]]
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
        let t1 = geom_type[g1]
        let t2 = geom_type[g2]
        if (t1 == 6 or t1 == 7) and (t2 == 6 or t2 == 7) {
            if _obb_apart(
                g1,
                g2,
                margin + gap,
                geom_type,
                geom_size,
                geom_lbox,
                geom_xpos,
                geom_xmat,
                scratch
            ) {
                continue
            }
        }
        let ncap = if t1 == 1 { 50 } else { 8 }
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
            ncap,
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
            for e in 0..5 {
                con[o + 20 + e] = mix * geom_solimp[5 * g1 + e] +
                    (1.0 - mix) * geom_solimp[5 * g2 + e]
            }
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
    ncol: int,
    col_geoms: list[int],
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
    geom_lbox: list[float],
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
    hfirst: list[int],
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
    iscratch: list[int],
    dof_jntid: list[int],
    eq_int: list[int],
    eq_float: list[float],
    ten_int: list[int],
    ten_float: list[float],
    efc_quad: list[float],
    site_bodyid: list[int],
    site_pos: list[float],
    site_quat: list[float],
    site_xpos: list[float],
    site_xmat: list[float],
    site_xquat: list[float],
    ten_state: list[float],
    servo_force: list[float],
    servo_vel: list[float],
    servo_solref: list[float],
    servo_solimp: list[float],
    xfrc_applied: list[float],
    rk: list[float],
    nsteps: int
) -> int {
    stats[4] = 0
    stats[2] = 0
    var nefc_last = 0
    let rk4 = integrator == 1
    let nq = qpos.len()
    let x0v = nq
    let pv = nq + nv
    let pf = nq + 2 * nv
    let av = nq + 3 * nv
    let aa = nq + 4 * nv
    let dv = nq + 5 * nv
    for _step in 0..nsteps {
        let nstage = if rk4 { 4 } else { 1 }
        for stage in 0..nstage {
            if rk4 {
                if stage == 0 {
                    for i in 0..nq { rk[i] = qpos[i] }
                    for i in 0..nv {
                        rk[x0v + i] = qvel[i]
                        rk[pv + i] = qvel[i]
                        rk[av + i] = 0.0
                        rk[aa + i] = 0.0
                    }
                } else {
                    let a = if stage == 3 { 1.0 } else { 0.5 }
                    for i in 0..nq { qpos[i] = rk[i] }
                    for i in 0..nv {
                        rk[dv + i] = a * rk[pv + i]
                        qvel[i] = rk[x0v + i] + a * rk[pf + i] * timestep
                        rk[pv + i] = qvel[i]
                    }
                    integrate_pos(njnt, timestep, jnt_type, jnt_qposadr, jnt_dofadr, rk, qpos, dv)
                    rk_correct(njnt, timestep, jnt_type, jnt_dofadr, rk, rk, pv, dv)
                }
            }
            kinematics(
                nbody,
                body_parent,
                body_jntadr,
                body_jntnum,
                body_pos,
                body_quat,
                body_ipos,
                body_iquat,
                jnt_type,
                jnt_qposadr,
                jnt_pos,
                jnt_axis,
                qpos0,
                qpos,
                xpos,
                xquat,
                xmat,
                xipos,
                ximat,
                xanchor,
                xaxis
            )
            com_pos(
                nbody,
                njnt,
                body_parent,
                body_rootid,
                body_mass,
                body_subtreemass,
                body_inertia,
                jnt_type,
                jnt_bodyid,
                jnt_dofadr,
                xmat,
                xipos,
                ximat,
                xanchor,
                xaxis,
                subtree_com,
                cinert,
                cdof
            )
            site_frames(
                site_bodyid.len(),
                site_bodyid,
                site_pos,
                site_quat,
                xpos,
                xmat,
                xquat,
                site_xpos,
                site_xmat,
                site_xquat
            )
            if ten_int[0] > 0 {
                tendon_kin(
                    nv,
                    ten_int,
                    ten_float,
                    jnt_qposadr,
                    jnt_dofadr,
                    site_bodyid,
                    site_xpos,
                    qpos,
                    qvel,
                    body_rootid,
                    body_lastdof,
                    dof_parentid,
                    subtree_com,
                    cdof,
                    ten_state
                )
            }
            geom_frames_sel(
                ncol,
                col_geoms,
                geom_bodyid,
                geom_pos,
                geom_quat,
                xpos,
                xquat,
                geom_xpos,
                geom_xmat
            )
            var ncon = 0
            var npair = 0
            if ncol >= 2 {
                col_aabb(
                    ncol,
                    col_geoms,
                    geom_type,
                    geom_size,
                    geom_rbound,
                    geom_lbox,
                    geom_margin,
                    geom_xpos,
                    geom_xmat,
                    aabb
                )
                npair = sweep_and_prune(ncol, aabb, order, pairs, pair_cap)
                if npair < 0 {
                    if rk4 and stage > 0 { rk_restore(nq, nv, rk, qpos, qvel) }
                    return -1
                }
                ncon = collide_pairs(
                    npair,
                    pairs,
                    col_geoms,
                    con_cap,
                    filterparent,
                    nexclude,
                    geom_type,
                    geom_bodyid,
                    geom_contype,
                    geom_conaffinity,
                    geom_condim,
                    geom_priority,
                    geom_dataid,
                    geom_size,
                    geom_friction,
                    geom_margin,
                    geom_gap,
                    geom_solmix,
                    geom_solref,
                    geom_solimp,
                    geom_rbound,
                    geom_lbox,
                    body_parent,
                    body_weldid,
                    pair_exclude,
                    mesh_vertadr,
                    mesh_vertnum,
                    mesh_vert,
                    mesh_faceadr,
                    mesh_facenum,
                    mesh_face,
                    geom_xpos,
                    geom_xmat,
                    nout,
                    con,
                    bvh_adr,
                    bvh_box,
                    bvh_node,
                    scratch,
                    iscratch
                )
                if ncon < 0 {
                    if rk4 and stage > 0 { rk_restore(nq, nv, rk, qpos, qvel) }
                    return -2
                }
            }
            let nefc = make_rows(
                nv,
                njnt,
                ncon,
                efc_cap,
                cone,
                timestep,
                impratio,
                jnt_type,
                jnt_qposadr,
                jnt_dofadr,
                jnt_limited,
                jnt_range,
                jnt_margin,
                jnt_solref,
                jnt_solimp,
                dof_frictionloss,
                dof_invweight0,
                dof_solref,
                dof_solimp,
                dof_parentid,
                body_lastdof,
                body_rootid,
                body_invweight0,
                geom_bodyid,
                qpos,
                qvel,
                subtree_com,
                cdof,
                con,
                efc_type,
                efc_id,
                efc_nnz,
                efc_ind,
                efc_J,
                efc_D,
                efc_aref,
                efc_floss,
                efc_mu,
                con_efc,
                chain,
                jac,
                xpos,
                xmat,
                xquat,
                qpos0,
                eq_int,
                eq_float,
                ten_int,
                ten_float,
                ten_state,
                site_bodyid,
                site_xpos,
                site_xquat,
                servo_force,
                servo_vel,
                servo_solref,
                servo_solimp
            )
            if nefc < 0 {
                if rk4 and stage > 0 { rk_restore(nq, nv, rk, qpos, qvel) }
                return -2
            }
            com_vel(
                nbody,
                body_parent,
                body_jntadr,
                body_jntnum,
                jnt_type,
                jnt_dofadr,
                qvel,
                cdof,
                cvel,
                cdof_dot
            )
            if eq_int.len() > 0 {
                eq_jdotv(
                    eq_int,
                    eq_float,
                    xpos,
                    xmat,
                    xquat,
                    body_rootid,
                    body_lastdof,
                    dof_parentid,
                    dof_jntid,
                    dof_bodyid,
                    jnt_type,
                    jnt_dofadr,
                    subtree_com,
                    cdof,
                    cdof_dot,
                    cvel,
                    qvel,
                    efc_aref,
                    hc,
                    site_bodyid,
                    site_quat,
                    site_xpos
                )
            }
            rne(
                nbody,
                nv,
                body_parent,
                body_dofadr,
                body_dofnum,
                dof_bodyid,
                opt_gravity,
                qvel,
                qacc,
                false,
                cinert,
                cdof,
                cdof_dot,
                cvel,
                cacc,
                cfrc,
                qfrc_bias
            )
            smooth_forces(
                nv,
                njnt,
                nu,
                integrator,
                eulerdamp,
                timestep,
                jnt_type,
                jnt_qposadr,
                jnt_dofadr,
                jnt_stiffness,
                jnt_springref,
                dof_damping,
                actuator_jnt,
                actuator_ctrllimited,
                actuator_forcelimited,
                actuator_gear,
                actuator_ctrlrange,
                actuator_forcerange,
                actuator_gain,
                actuator_bias,
                ten_int,
                ten_float,
                ten_state,
                qpos,
                qvel,
                ctrl,
                qfrc_bias,
                qfrc_applied,
                qfrc_passive,
                qfrc_actuator,
                actuator_force,
                qfrc_smooth,
                extra
            )
            xfrc_accumulate(
                nbody,
                body_lastdof,
                body_rootid,
                dof_parentid,
                xipos,
                subtree_com,
                cdof,
                xfrc_applied,
                qfrc_smooth
            )
            var implicit = false
            for i in 0..nv {
                if extra[i] != 0.0 { implicit = true }
            }
            var iters = 0
            if nefc == 0 and use_aba {
                if implicit {
                    aba(
                        nbody,
                        nv,
                        body_parent,
                        body_dofadr,
                        body_dofnum,
                        dof_armature,
                        extra,
                        cinert,
                        cdof,
                        qfrc_smooth,
                        aba_ia,
                        aba_pa,
                        aba_u,
                        aba_d,
                        aba_acc,
                        tmp_nv
                    )
                } else {
                    aba(
                        nbody,
                        nv,
                        body_parent,
                        body_dofadr,
                        body_dofnum,
                        dof_armature,
                        zero_nv,
                        cinert,
                        cdof,
                        qfrc_smooth,
                        aba_ia,
                        aba_pa,
                        aba_u,
                        aba_d,
                        aba_acc,
                        tmp_nv
                    )
                }
                for i in 0..nv {
                    qacc[i] = tmp_nv[i]
                    qacc_smooth[i] = tmp_nv[i]
                    qfrc_constraint[i] = 0.0
                    if not rk4 { qacc_warm[i] = tmp_nv[i] }
                }
            } else {
                crb(
                    nbody,
                    nv,
                    body_parent,
                    dof_bodyid,
                    dof_parentid,
                    dof_armature,
                    cinert,
                    cdof,
                    crb_,
                    M
                )
                factor(nv, dof_parentid, M, zero_nv, L, Dinv)
                for i in 0..nv { qacc_smooth[i] = qfrc_smooth[i] }
                solve(nv, dof_parentid, L, Dinv, qacc_smooth, 0)
                if nefc == 0 {
                    for i in 0..nv {
                        qacc[i] = qacc_smooth[i]
                        qfrc_constraint[i] = 0.0
                    }
                } else {
                    let warm_cost = warmstart(
                        nv,
                        nefc,
                        impratio,
                        M,
                        efc_type,
                        efc_id,
                        efc_nnz,
                        efc_ind,
                        efc_J,
                        efc_D,
                        efc_aref,
                        efc_floss,
                        efc_mu,
                        qfrc_smooth,
                        qacc_smooth,
                        qacc_warm,
                        qacc,
                        ma,
                        efc_jaref,
                        efc_force,
                        efc_state,
                        dof_parentid
                    )
                    iters = newton(
                        nv,
                        nefc,
                        iterations,
                        tolerance,
                        impratio,
                        M,
                        efc_type,
                        efc_id,
                        efc_nnz,
                        efc_ind,
                        efc_J,
                        efc_D,
                        efc_aref,
                        efc_floss,
                        efc_mu,
                        qfrc_smooth,
                        qacc_smooth,
                        qacc,
                        ma,
                        efc_jaref,
                        efc_jv,
                        efc_force,
                        efc_state,
                        grad,
                        search,
                        mv,
                        qfrc_constraint,
                        hc,
                        H,
                        hfirst,
                        dof_parentid,
                        L,
                        Dinv,
                        warm_cost,
                        efc_quad
                    )
                }
                if not rk4 {
                    for i in 0..nv { qacc_warm[i] = qacc[i] }
                }
                if implicit {
                    for i in 0..nv { tmp_nv[i] = qfrc_smooth[i] + qfrc_constraint[i] }
                    if ten_int[0] > 0 and integrator == 3 {
                        implicit_tendon_matrix(
                            nv,
                            nu,
                            timestep,
                            M,
                            extra,
                            dof_parentid,
                            actuator_jnt,
                            actuator_gear,
                            actuator_bias,
                            ten_int,
                            ten_float,
                            ten_state,
                            hc
                        )
                        factor(nv, dof_parentid, hc, zero_nv, L, Dinv)
                    } else {
                        factor(nv, dof_parentid, M, extra, L, Dinv)
                    }
                    solve(nv, dof_parentid, L, Dinv, tmp_nv, 0)
                } else {
                    for i in 0..nv { tmp_nv[i] = qacc[i] }
                }
            }
            if rk4 {
                let bw = if stage == 0 or stage == 3 { 1.0 / 6.0 } else { 1.0 / 3.0 }
                for i in 0..nv {
                    rk[av + i] += rk[pv + i] * bw
                    rk[aa + i] += qacc[i] * bw
                    rk[pf + i] = qacc[i]
                }
            }
            stats[0] = ncon
            stats[1] = nefc
            stats[2] = max(stats[2], iters)
            stats[3] = npair
            stats[4] = stats[4] + 1
            nefc_last = nefc
        }
        if rk4 {
            for i in 0..nv { qacc_warm[i] = qacc[i] }
            rk_restore(nq, nv, rk, qpos, qvel)
            for i in 0..nv {
                qvel[i] += rk[aa + i] * timestep
                qacc[i] = rk[aa + i]
            }
            integrate_pos(njnt, timestep, jnt_type, jnt_qposadr, jnt_dofadr, rk, qpos, av)
        } else {
            advance(nv, njnt, timestep, jnt_type, jnt_qposadr, jnt_dofadr, tmp_nv, qvel, qpos)
        }
    }
    return nefc_last
}

@compile
fn _b_ellipse_extent(a: float, b: float, c: float) -> float {
    return sqrt(a * a + b * b + c * c)
}

#: World AABB of every geom into aabb[6g:6g+6] (min xyz, max xyz), inflated by its margin: exact for spheres,
#: capsules, cylinders, ellipsoids and boxes, the rbound sphere for meshes, trimeshes and hfields; planes are infinite.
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
        let r = 9 * g
        if t == 0 {
            hx = 1e300
            hy = 1e300
            hz = 1e300
        } elif t == 2 {
            hx = geom_size[3 * g]
            hy = hx
            hz = hx
        } elif t == 3 or t == 5 {
            let rad = geom_size[3 * g]
            let h = geom_size[3 * g + 1]
            let ax = geom_xmat[r + 2]
            let ay = geom_xmat[r + 5]
            let az = geom_xmat[r + 8]
            if t == 3 {
                hx = fabs(ax) * h + rad
                hy = fabs(ay) * h + rad
                hz = fabs(az) * h + rad
            } else {
                hx = fabs(ax) * h + rad * sqrt(max(0.0, 1.0 - ax * ax))
                hy = fabs(ay) * h + rad * sqrt(max(0.0, 1.0 - ay * ay))
                hz = fabs(az) * h + rad * sqrt(max(0.0, 1.0 - az * az))
            }
        } elif t == 4 or t == 6 {
            let sx = geom_size[3 * g]
            let sy = geom_size[3 * g + 1]
            let sz = geom_size[3 * g + 2]
            if t == 6 {
                hx = fabs(geom_xmat[r]) * sx +
                    fabs(geom_xmat[r + 1]) * sy +
                    fabs(geom_xmat[r + 2]) * sz
                hy = fabs(geom_xmat[r + 3]) * sx +
                    fabs(geom_xmat[r + 4]) * sy +
                    fabs(geom_xmat[r + 5]) * sz
                hz = fabs(geom_xmat[r + 6]) * sx +
                    fabs(geom_xmat[r + 7]) * sy +
                    fabs(geom_xmat[r + 8]) * sz
            } else {
                hx = _b_ellipse_extent(
                    geom_xmat[r] * sx,
                    geom_xmat[r + 1] * sy,
                    geom_xmat[r + 2] * sz
                )
                hy = _b_ellipse_extent(
                    geom_xmat[r + 3] * sx,
                    geom_xmat[r + 4] * sy,
                    geom_xmat[r + 5] * sz
                )
                hz = _b_ellipse_extent(
                    geom_xmat[r + 6] * sx,
                    geom_xmat[r + 7] * sy,
                    geom_xmat[r + 8] * sz
                )
            }
        }
        aabb[6 * g] = geom_xpos[3 * g] - hx - m
        aabb[6 * g + 1] = geom_xpos[3 * g + 1] - hy - m
        aabb[6 * g + 2] = geom_xpos[3 * g + 2] - hz - m
        aabb[6 * g + 3] = geom_xpos[3 * g] + hx + m
        aabb[6 * g + 4] = geom_xpos[3 * g + 1] + hy + m
        aabb[6 * g + 5] = geom_xpos[3 * g + 2] + hz + m
    }
}

#: Insertion-sort `order` by AABB min x; near-linear when it is already sorted from the previous step.
@compile
pub fn sort_by_min_x(ngeom: int, aabb: list[float], order: list[int]) -> void {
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
}

#: Candidate pairs (g1 < g2, 2 ints each) whose AABBs overlap. `order` is persistent scratch of ngeom ints
#: kept sorted by min x across calls (initialise it to 0..ngeom). Returns the count, or -1 past `cap` pairs.
@compile
pub fn sweep_and_prune(
    ngeom: int,
    aabb: list[float],
    order: list[int],
    pairs: list[int],
    cap: int
) -> int {
    sort_by_min_x(ngeom, aabb, order)
    var n = 0
    for i in 0..ngeom {
        let a = order[i]
        let axmax = aabb[6 * a + 3]
        var k = i + 1
        while k < ngeom {
            let b = order[k]
            if aabb[6 * b] > axmax { break }
            if aabb[6 * a + 1] <= aabb[6 * b + 4] and
                aabb[6 * b + 1] <= aabb[6 * a + 4] and
                aabb[6 * a + 2] <= aabb[6 * b + 5] and
                aabb[6 * b + 2] <= aabb[6 * a + 5] {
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

#: World AABBs of the collidable geoms `col_geoms[0..ncol]` into `aabb` (6 per entry in that order), as `geom_aabb`.
@compile
pub fn col_aabb(
    ncol: int,
    col_geoms: list[int],
    geom_type: list[int],
    geom_size: list[float],
    geom_rbound: list[float],
    geom_lbox: list[float],
    geom_margin: list[float],
    geom_xpos: list[float],
    geom_xmat: list[float],
    aabb: list[float]
) -> void {
    for k in 0..ncol {
        let g = col_geoms[k]
        let t = geom_type[g]
        let m = geom_margin[g]
        var hx = geom_rbound[g]
        var hy = hx
        var hz = hx
        let r = 9 * g
        if t == 0 {
            hx = 1e300
            hy = 1e300
            hz = 1e300
        } elif t == 2 {
            hx = geom_size[3 * g]
            hy = hx
            hz = hx
        } elif t == 3 or t == 5 {
            let rad = geom_size[3 * g]
            let h = geom_size[3 * g + 1]
            let ax = geom_xmat[r + 2]
            let ay = geom_xmat[r + 5]
            let az = geom_xmat[r + 8]
            if t == 3 {
                hx = fabs(ax) * h + rad
                hy = fabs(ay) * h + rad
                hz = fabs(az) * h + rad
            } else {
                hx = fabs(ax) * h + rad * sqrt(max(0.0, 1.0 - ax * ax))
                hy = fabs(ay) * h + rad * sqrt(max(0.0, 1.0 - ay * ay))
                hz = fabs(az) * h + rad * sqrt(max(0.0, 1.0 - az * az))
            }
        } elif t == 4 or t == 6 {
            let sx = geom_size[3 * g]
            let sy = geom_size[3 * g + 1]
            let sz = geom_size[3 * g + 2]
            if t == 6 {
                hx = fabs(geom_xmat[r]) * sx +
                    fabs(geom_xmat[r + 1]) * sy +
                    fabs(geom_xmat[r + 2]) * sz
                hy = fabs(geom_xmat[r + 3]) * sx +
                    fabs(geom_xmat[r + 4]) * sy +
                    fabs(geom_xmat[r + 5]) * sz
                hz = fabs(geom_xmat[r + 6]) * sx +
                    fabs(geom_xmat[r + 7]) * sy +
                    fabs(geom_xmat[r + 8]) * sz
            } else {
                hx = _b_ellipse_extent(
                    geom_xmat[r] * sx,
                    geom_xmat[r + 1] * sy,
                    geom_xmat[r + 2] * sz
                )
                hy = _b_ellipse_extent(
                    geom_xmat[r + 3] * sx,
                    geom_xmat[r + 4] * sy,
                    geom_xmat[r + 5] * sz
                )
                hz = _b_ellipse_extent(
                    geom_xmat[r + 6] * sx,
                    geom_xmat[r + 7] * sy,
                    geom_xmat[r + 8] * sz
                )
            }
        }
        var cx = geom_xpos[3 * g]
        var cy = geom_xpos[3 * g + 1]
        var cz = geom_xpos[3 * g + 2]
        if t == 7 or t == 1 {
            let lx = geom_lbox[6 * g]
            let ly = geom_lbox[6 * g + 1]
            let lz = geom_lbox[6 * g + 2]
            let sx = geom_lbox[6 * g + 3]
            let sy = geom_lbox[6 * g + 4]
            let sz = geom_lbox[6 * g + 5]
            cx += geom_xmat[r] * lx + geom_xmat[r + 1] * ly + geom_xmat[r + 2] * lz
            cy += geom_xmat[r + 3] * lx + geom_xmat[r + 4] * ly + geom_xmat[r + 5] * lz
            cz += geom_xmat[r + 6] * lx + geom_xmat[r + 7] * ly + geom_xmat[r + 8] * lz
            hx = fabs(geom_xmat[r]) * sx + fabs(geom_xmat[r + 1]) * sy + fabs(geom_xmat[r + 2]) * sz
            hy = fabs(geom_xmat[r + 3]) * sx +
                fabs(geom_xmat[r + 4]) * sy +
                fabs(geom_xmat[r + 5]) * sz
            hz = fabs(geom_xmat[r + 6]) * sx +
                fabs(geom_xmat[r + 7]) * sy +
                fabs(geom_xmat[r + 8]) * sz
        }
        aabb[6 * k] = cx - hx - m
        aabb[6 * k + 1] = cy - hy - m
        aabb[6 * k + 2] = cz - hz - m
        aabb[6 * k + 3] = cx + hx + m
        aabb[6 * k + 4] = cy + hy + m
        aabb[6 * k + 5] = cz + hz + m
    }
}

pub const SCRATCH_F: int = 4096
pub const SCRATCH_I: int = 4096

const _N_MINVAL: float = 1e-15
const _N_MAXVAL: float = 1e10

@compile
fn _n_put(
    out: list[float],
    o: int,
    n: int,
    cap: int,
    dist: float,
    px: float,
    py: float,
    pz: float,
    nx: float,
    ny: float,
    nz: float
) -> int {
    if n >= cap { return n }
    let b = o + 7 * n
    out[b] = dist
    out[b + 1] = px
    out[b + 2] = py
    out[b + 3] = pz
    out[b + 4] = nx
    out[b + 5] = ny
    out[b + 6] = nz
    return n + 1
}

@compile
fn _n_plane_sphere(
    out: list[float],
    o: int,
    n: int,
    cap: int,
    margin: float,
    nx: float,
    ny: float,
    nz: float,
    qx: float,
    qy: float,
    qz: float,
    cx: float,
    cy: float,
    cz: float,
    r: float,
    flip: float
) -> int {
    let cdist = (cx - qx) * nx + (cy - qy) * ny + (cz - qz) * nz
    if cdist > margin + r { return n }
    let dist = cdist - r
    let s = -dist / 2.0 - r
    return _n_put(
        out,
        o,
        n,
        cap,
        dist,
        cx + nx * s,
        cy + ny * s,
        cz + nz * s,
        flip * nx,
        flip * ny,
        flip * nz
    )
}

@compile
fn _n_sphere_sphere(
    out: list[float],
    o: int,
    n: int,
    cap: int,
    margin: float,
    x1: float,
    y1: float,
    z1: float,
    r1: float,
    x2: float,
    y2: float,
    z2: float,
    r2: float,
    a1x: float,
    a1y: float,
    a1z: float,
    a2x: float,
    a2y: float,
    a2z: float
) -> int {
    let dx = x1 - x2
    let dy = y1 - y2
    let dz = z1 - z2
    let cdist_sqr = dx * dx + dy * dy + dz * dz
    let min_dist = margin + r1 + r2
    if cdist_sqr > min_dist * min_dist { return n }
    let dist = sqrt(cdist_sqr) - r1 - r2
    var nx = x2 - x1
    var ny = y2 - y1
    var nz = z2 - z1
    let len = sqrt(nx * nx + ny * ny + nz * nz)
    if len < _N_MINVAL {
        nx = a1y * a2z - a1z * a2y
        ny = a1z * a2x - a1x * a2z
        nz = a1x * a2y - a1y * a2x
        let l2 = sqrt(nx * nx + ny * ny + nz * nz)
        if l2 < _N_MINVAL {
            nx = 1.0
            ny = 0.0
            nz = 0.0
        } else {
            let inv = 1.0 / l2
            nx *= inv
            ny *= inv
            nz *= inv
        }
    } else {
        let inv = 1.0 / len
        nx *= inv
        ny *= inv
        nz *= inv
    }
    let s = r1 + dist / 2.0
    return _n_put(out, o, n, cap, dist, nx * s + x1, ny * s + y1, nz * s + z1, nx, ny, nz)
}

@compile
fn _n_clip(x: float, lo: float, hi: float) -> float {
    if x < lo { return lo }
    if x > hi { return hi }
    return x
}

@compile
fn _n_seg_clamp(w: list[float], b: int, s: float, t: float, s0: float, s1: float) -> void {
    if t < 0.0 {
        w[b] = _n_clip(s0, 0.0, 1.0)
        w[b + 1] = 0.0
    } elif t > 1.0 {
        w[b] = _n_clip(s1, 0.0, 1.0)
        w[b + 1] = 1.0
    } else {
        w[b] = s
        w[b + 1] = t
    }
}

@compile
fn _n_seg_weights(
    w: list[float],
    b: int,
    ax: float,
    ay: float,
    az: float,
    bx: float,
    by: float,
    bz: float,
    cx: float,
    cy: float,
    cz: float,
    dx: float,
    dy: float,
    dz: float
) -> int {
    let abx = bx - ax
    let aby = by - ay
    let abz = bz - az
    let cdx = dx - cx
    let cdy = dy - cy
    let cdz = dz - cz
    let cax = ax - cx
    let cay = ay - cy
    let caz = az - cz
    let dot1 = abx * abx + aby * aby + abz * abz
    let dot2 = cdx * cdx + cdy * cdy + cdz * cdz
    let dot3 = cdx * cax + cdy * cay + cdz * caz
    let dot4 = abx * cax + aby * cay + abz * caz
    let dot5 = abx * cdx + aby * cdy + abz * cdz
    if dot1 <= _N_MINVAL and dot2 <= _N_MINVAL {
        w[b] = 0.0
        w[b + 1] = 0.0
        return 1
    }
    if dot1 <= _N_MINVAL {
        w[b] = 0.0
        w[b + 1] = _n_clip(dot3 / dot2, 0.0, 1.0)
        return 1
    }
    if dot2 <= _N_MINVAL {
        w[b] = _n_clip(-dot4 / dot1, 0.0, 1.0)
        w[b + 1] = 0.0
        return 1
    }
    let s0 = -dot4 / dot1
    let s1 = (dot5 - dot4) / dot1
    let crx = aby * cdz - abz * cdy
    let cry = abz * cdx - abx * cdz
    let crz = abx * cdy - aby * cdx
    let det = crx * crx + cry * cry + crz * crz
    if det > 1e-8 * dot1 * dot2 {
        let kx = cdy * caz - cdz * cay
        let ky = cdz * cax - cdx * caz
        let kz = cdx * cay - cdy * cax
        let s = _n_clip((crx * kx + cry * ky + crz * kz) / det, 0.0, 1.0)
        _n_seg_clamp(w, b, s, (dot5 * s + dot3) / dot2, s0, s1)
        return 1
    }
    _n_seg_clamp(w, b, 0.0, dot3 / dot2, s0, s1)
    _n_seg_clamp(w, b + 2, 1.0, (dot5 + dot3) / dot2, s0, s1)
    return 2
}

@compile
fn _n_plane_capsule(
    out: list[float],
    o: int,
    cap: int,
    margin: float,
    xp: list[float],
    xm: list[float],
    sz: list[float],
    g1: int,
    g2: int
) -> int {
    let nx = xm[9 * g1 + 2]
    let ny = xm[9 * g1 + 5]
    let nz = xm[9 * g1 + 8]
    let h = sz[3 * g2 + 1]
    let r = sz[3 * g2]
    let sx = xm[9 * g2 + 2] * h
    let sy = xm[9 * g2 + 5] * h
    let sz2 = xm[9 * g2 + 8] * h
    let px = xp[3 * g2]
    let py = xp[3 * g2 + 1]
    let pz = xp[3 * g2 + 2]
    let qx = xp[3 * g1]
    let qy = xp[3 * g1 + 1]
    let qz = xp[3 * g1 + 2]
    var n = 0
    var k = 0
    while k < 2 {
        let sg = if k == 0 { 1.0 } else { -1.0 }
        n = _n_plane_sphere(
            out,
            o,
            n,
            cap,
            margin,
            nx,
            ny,
            nz,
            qx,
            qy,
            qz,
            px + sg * sx,
            py + sg * sy,
            pz + sg * sz2,
            r,
            1.0
        )
        k += 1
    }
    return n
}

@compile
fn _n_plane_cylinder(
    out: list[float],
    o: int,
    cap: int,
    margin: float,
    xp: list[float],
    xm: list[float],
    sz: list[float],
    g1: int,
    g2: int
) -> int {
    let nx = xm[9 * g1 + 2]
    let ny = xm[9 * g1 + 5]
    let nz = xm[9 * g1 + 8]
    var ax = xm[9 * g2 + 2]
    var ay = xm[9 * g2 + 5]
    var az = xm[9 * g2 + 8]
    let r = sz[3 * g2]
    let h = sz[3 * g2 + 1]
    let px = xp[3 * g2]
    let py = xp[3 * g2 + 1]
    let pz = xp[3 * g2 + 2]
    var prjaxis = nx * ax + ny * ay + nz * az
    if prjaxis > 0.0 {
        ax = -ax
        ay = -ay
        az = -az
        prjaxis = -prjaxis
    }
    let dist0 = (px - xp[3 * g1]) * nx + (py - xp[3 * g1 + 1]) * ny + (pz - xp[3 * g1 + 2]) * nz
    var vx = ax * prjaxis - nx
    var vy = ay * prjaxis - ny
    var vz = az * prjaxis - nz
    let len_sqr = vx * vx + vy * vy + vz * vz
    if len_sqr >= _N_MINVAL * _N_MINVAL {
        let scl = r / sqrt(len_sqr)
        vx *= scl
        vy *= scl
        vz *= scl
    } else {
        vx = xm[9 * g2] * r
        vy = xm[9 * g2 + 3] * r
        vz = xm[9 * g2 + 6] * r
    }
    let prjvec = vx * nx + vy * ny + vz * nz
    ax *= h
    ay *= h
    az *= h
    prjaxis *= h
    var n = 0
    let d1 = dist0 + prjaxis + prjvec
    if d1 > margin { return 0 }
    n = _n_put(
        out,
        o,
        n,
        cap,
        d1,
        px + vx + ax - nx * d1 * 0.5,
        py + vy + ay - ny * d1 * 0.5,
        pz + vz + az - nz * d1 * 0.5,
        nx,
        ny,
        nz
    )
    let d2 = dist0 - prjaxis + prjvec
    if d2 <= margin {
        n = _n_put(
            out,
            o,
            n,
            cap,
            d2,
            px + vx - ax - nx * d2 * 0.5,
            py + vy - ay - ny * d2 * 0.5,
            pz + vz - az - nz * d2 * 0.5,
            nx,
            ny,
            nz
        )
    }
    let d3 = dist0 + prjaxis - prjvec * 0.5
    if d3 <= margin {
        var ux = vy * az - vz * ay
        var uy = vz * ax - vx * az
        var uz = vx * ay - vy * ax
        let ul = sqrt(ux * ux + uy * uy + uz * uz)
        if ul < _N_MINVAL {
            ux = 1.0
            uy = 0.0
            uz = 0.0
        } else {
            let inv = 1.0 / ul
            ux *= inv
            uy *= inv
            uz *= inv
        }
        let us = r * sqrt(3.0) / 2.0
        ux *= us
        uy *= us
        uz *= us
        let bx = px + ax - vx * 0.5 - nx * d3 * 0.5
        let by = py + ay - vy * 0.5 - ny * d3 * 0.5
        let bz = pz + az - vz * 0.5 - nz * d3 * 0.5
        n = _n_put(out, o, n, cap, d3, bx + ux, by + uy, bz + uz, nx, ny, nz)
        n = _n_put(out, o, n, cap, d3, bx - ux, by - uy, bz - uz, nx, ny, nz)
    }
    return n
}

@compile
fn _n_plane_box(
    out: list[float],
    o: int,
    cap: int,
    margin: float,
    xp: list[float],
    xm: list[float],
    sz: list[float],
    g1: int,
    g2: int
) -> int {
    let nx = xm[9 * g1 + 2]
    let ny = xm[9 * g1 + 5]
    let nz = xm[9 * g1 + 8]
    let px = xp[3 * g2]
    let py = xp[3 * g2 + 1]
    let pz = xp[3 * g2 + 2]
    let dist = (px - xp[3 * g1]) * nx + (py - xp[3 * g1 + 1]) * ny + (pz - xp[3 * g1 + 2]) * nz
    let m = 9 * g2
    var n = 0
    for i in 0..8 {
        let vx = if i & 1 != 0 { sz[3 * g2] } else { -sz[3 * g2] }
        let vy = if i & 2 != 0 { sz[3 * g2 + 1] } else { -sz[3 * g2 + 1] }
        let vz = if i & 4 != 0 { sz[3 * g2 + 2] } else { -sz[3 * g2 + 2] }
        let cx = xm[m] * vx + xm[m + 1] * vy + xm[m + 2] * vz
        let cy = xm[m + 3] * vx + xm[m + 4] * vy + xm[m + 5] * vz
        let cz = xm[m + 6] * vx + xm[m + 7] * vy + xm[m + 8] * vz
        let ldist = nx * cx + ny * cy + nz * cz
        if dist + ldist > margin or ldist > 0.0 { continue }
        let d = dist + ldist
        n = _n_put(
            out,
            o,
            n,
            cap,
            d,
            cx + px - nx * d / 2.0,
            cy + py - ny * d / 2.0,
            cz + pz - nz * d / 2.0,
            nx,
            ny,
            nz
        )
        if n >= 4 { return n }
    }
    return n
}

@compile
fn _n_sphere_cylinder(
    out: list[float],
    o: int,
    cap: int,
    margin: float,
    xp: list[float],
    xm: list[float],
    sz: list[float],
    g1: int,
    g2: int
) -> int {
    let r1 = sz[3 * g1]
    let radius = sz[3 * g2]
    let height = sz[3 * g2 + 1]
    let ax = xm[9 * g2 + 2]
    let ay = xm[9 * g2 + 5]
    let az = xm[9 * g2 + 8]
    let sx = xp[3 * g1]
    let sy = xp[3 * g1 + 1]
    let szz = xp[3 * g1 + 2]
    let cx = xp[3 * g2]
    let cy = xp[3 * g2 + 1]
    let cz = xp[3 * g2 + 2]
    let vx = sx - cx
    let vy = sy - cy
    let vz = szz - cz
    let x = ax * vx + ay * vy + az * vz
    let apx = ax * x
    let apy = ay * x
    let apz = az * x
    var ppx = vx - apx
    var ppy = vy - apy
    var ppz = vz - apz
    let pp_sqr = ppx * ppx + ppy * ppy + ppz * ppz
    var side = fabs(x) < height
    var capc = pp_sqr < radius * radius
    if side and capc {
        if height - fabs(x) < radius - sqrt(pp_sqr) {
            side = false
        } else {
            capc = false
        }
    }
    let a1x = xm[9 * g1 + 2]
    let a1y = xm[9 * g1 + 5]
    let a1z = xm[9 * g1 + 8]
    if side {
        return _n_sphere_sphere(
            out,
            o,
            0,
            cap,
            margin,
            sx,
            sy,
            szz,
            r1,
            apx + cx,
            apy + cy,
            apz + cz,
            radius,
            a1x,
            a1y,
            a1z,
            ax,
            ay,
            az
        )
    }
    if capc {
        if x > 0.0 {
            return _n_plane_sphere(
                out,
                o,
                0,
                cap,
                margin,
                ax,
                ay,
                az,
                cx + ax * height,
                cy + ay * height,
                cz + az * height,
                sx,
                sy,
                szz,
                r1,
                -1.0
            )
        }
        return _n_plane_sphere(
            out,
            o,
            0,
            cap,
            margin,
            -ax,
            -ay,
            -az,
            cx - ax * height,
            cy - ay * height,
            cz - az * height,
            sx,
            sy,
            szz,
            r1,
            -1.0
        )
    }
    let scl = radius / sqrt(pp_sqr)
    ppx *= scl
    ppy *= scl
    ppz *= scl
    let hh = if x > 0.0 { height } else { -height }
    return _n_sphere_sphere(
        out,
        o,
        0,
        cap,
        margin,
        sx,
        sy,
        szz,
        r1,
        ax * hh + ppx + cx,
        ay * hh + ppy + cy,
        az * hh + ppz + cz,
        0.0,
        a1x,
        a1y,
        a1z,
        ax,
        ay,
        az
    )
}

@compile
fn _n_capsule_capsule(
    out: list[float],
    o: int,
    cap: int,
    margin: float,
    xp: list[float],
    xm: list[float],
    sz: list[float],
    g1: int,
    g2: int,
    w: list[float]
) -> int {
    let h1 = sz[3 * g1 + 1]
    let h2 = sz[3 * g2 + 1]
    let a1x = xm[9 * g1 + 2]
    let a1y = xm[9 * g1 + 5]
    let a1z = xm[9 * g1 + 8]
    let a2x = xm[9 * g2 + 2]
    let a2y = xm[9 * g2 + 5]
    let a2z = xm[9 * g2 + 8]
    let p1x = xp[3 * g1] - a1x * h1
    let p1y = xp[3 * g1 + 1] - a1y * h1
    let p1z = xp[3 * g1 + 2] - a1z * h1
    let p2x = xp[3 * g1] + a1x * h1
    let p2y = xp[3 * g1 + 1] + a1y * h1
    let p2z = xp[3 * g1 + 2] + a1z * h1
    let q1x = xp[3 * g2] - a2x * h2
    let q1y = xp[3 * g2 + 1] - a2y * h2
    let q1z = xp[3 * g2 + 2] - a2z * h2
    let q2x = xp[3 * g2] + a2x * h2
    let q2y = xp[3 * g2 + 1] + a2y * h2
    let q2z = xp[3 * g2 + 2] + a2z * h2
    let k = _n_seg_weights(w, 0, p1x, p1y, p1z, p2x, p2y, p2z, q1x, q1y, q1z, q2x, q2y, q2z)
    var n = 0
    for i in 0..k {
        let s = w[2 * i]
        let t = w[2 * i + 1]
        n = _n_sphere_sphere(
            out,
            o,
            n,
            cap,
            margin,
            p1x + s * (p2x - p1x),
            p1y + s * (p2y - p1y),
            p1z + s * (p2z - p1z),
            sz[3 * g1],
            q1x + t * (q2x - q1x),
            q1y + t * (q2y - q1y),
            q1z + t * (q2z - q1z),
            sz[3 * g2],
            a1x,
            a1y,
            a1z,
            a2x,
            a2y,
            a2z
        )
    }
    return n
}

@compile
fn _n_sphere_box(
    out: list[float],
    o: int,
    n: int,
    cap: int,
    margin: float,
    sx: float,
    sy: float,
    szz: float,
    r: float,
    xp: list[float],
    xm: list[float],
    sz: list[float],
    gb: int,
    w: list[float],
    cb: int
) -> int {
    let m = 9 * gb
    let tx = sx - xp[3 * gb]
    let ty = sy - xp[3 * gb + 1]
    let tz = szz - xp[3 * gb + 2]
    for k in 0..3 { w[cb + k] = xm[m + k] * tx + xm[m + 3 + k] * ty + xm[m + 6 + k] * tz }
    var clx = w[cb]
    var cly = w[cb + 1]
    var clz = w[cb + 2]
    let bx = sz[3 * gb]
    let by = sz[3 * gb + 1]
    let bz = sz[3 * gb + 2]
    if bx > 0.0 { clx = _n_clip(clx, -bx, bx) }
    if by > 0.0 { cly = _n_clip(cly, -by, by) }
    if bz > 0.0 { clz = _n_clip(clz, -bz, bz) }
    var dx = clx - w[cb]
    var dy = cly - w[cb + 1]
    var dz = clz - w[cb + 2]
    var dist = sqrt(dx * dx + dy * dy + dz * dz)
    if dist < _N_MINVAL {
        dx = 1.0
        dy = 0.0
        dz = 0.0
    } else {
        let inv = 1.0 / dist
        dx *= inv
        dy *= inv
        dz *= inv
    }
    if dist - r > margin { return n }
    var px = 0.0
    var py = 0.0
    var pz = 0.0
    var nlx = dx
    var nly = dy
    var nlz = dz
    if dist <= _N_MINVAL {
        var closest = (bx + by + bz) * 2.0
        var kk = 0
        for i in 0..6 {
            let sgn = if i % 2 != 0 { 1.0 } else { -1.0 }
            let v = fabs(sgn * sz[3 * gb + i // 2] - w[cb + i // 2])
            if closest > v {
                closest = v
                kk = i
            }
        }
        let e = if kk % 2 != 0 { -1.0 } else { 1.0 }
        nlx = 0.0
        nly = 0.0
        nlz = 0.0
        if kk // 2 == 0 { nlx = e } elif kk // 2 == 1 { nly = e } else { nlz = e }
        let s = (r - closest) / 2.0
        px = w[cb] + nlx * s
        py = w[cb + 1] + nly * s
        pz = w[cb + 2] + nlz * s
        dist = -closest
    } else {
        px = clx * 0.5 + (w[cb] + dx * r) * 0.5
        py = cly * 0.5 + (w[cb + 1] + dy * r) * 0.5
        pz = clz * 0.5 + (w[cb + 2] + dz * r) * 0.5
    }
    let nx = xm[m] * nlx + xm[m + 1] * nly + xm[m + 2] * nlz
    let ny = xm[m + 3] * nlx + xm[m + 4] * nly + xm[m + 5] * nlz
    let nz = xm[m + 6] * nlx + xm[m + 7] * nly + xm[m + 8] * nlz
    let wx = xm[m] * px + xm[m + 1] * py + xm[m + 2] * pz + xp[3 * gb]
    let wy = xm[m + 3] * px + xm[m + 4] * py + xm[m + 5] * pz + xp[3 * gb + 1]
    let wz = xm[m + 6] * px + xm[m + 7] * py + xm[m + 8] * pz + xp[3 * gb + 2]
    return _n_put(out, o, n, cap, dist - r, wx, wy, wz, nx, ny, nz)
}

@compile
fn _n_capsule_box(
    out: list[float],
    o: int,
    cap: int,
    margin: float,
    xp: list[float],
    xm: list[float],
    sz: list[float],
    g1: int,
    g2: int,
    w: list[float]
) -> int {
    let P = 0
    let A = 3
    let H = 6
    let T1 = 9
    let T2 = 12
    let S = 15
    let m = 9 * g2
    let r1 = sz[3 * g1]
    let hl = sz[3 * g1 + 1]
    for k in 0..3 { w[S + k] = sz[3 * g2 + k] }
    let dx = xp[3 * g1] - xp[3 * g2]
    let dy = xp[3 * g1 + 1] - xp[3 * g2 + 1]
    let dz = xp[3 * g1 + 2] - xp[3 * g2 + 2]
    let cax = xm[9 * g1 + 2]
    let cay = xm[9 * g1 + 5]
    let caz = xm[9 * g1 + 8]
    for k in 0..3 {
        w[P + k] = xm[m + k] * dx + xm[m + 3 + k] * dy + xm[m + 6 + k] * dz
        w[A + k] = xm[m + k] * cax + xm[m + 3 + k] * cay + xm[m + 6 + k] * caz
        w[H + k] = w[A + k] * hl
    }
    var axisdir = 0
    if w[H] > 0.0 { axisdir += 1 }
    if w[H + 1] > 0.0 { axisdir += 2 }
    if w[H + 2] > 0.0 { axisdir += 4 }
    var bestdistmax = margin + 2.0 * (r1 + hl + w[S] + w[S + 1] + w[S + 2])
    bestdistmax *= bestdistmax
    var bestdist = bestdistmax
    var bestsegmentpos = 0.0
    var cltype = -4
    var clface = -1
    var clcorner = 0
    var cledge = 0
    var bestboxpos = 0.0
    var ii = -1
    while ii <= 1 {
        let fi = float(ii)
        for k in 0..3 {
            w[T1 + k] = w[P + k] + w[H + k] * fi
            w[T2 + k] = w[T1 + k]
        }
        var c1 = 0
        var c2 = -1
        for j in 0..3 {
            if w[T1 + j] < -w[S + j] {
                c1 += 1
                c2 = j
                w[T1 + j] = -w[S + j]
            } elif w[T1 + j] > w[S + j] {
                c1 += 1
                c2 = j
                w[T1 + j] = w[S + j]
            }
        }
        if c1 <= 1 {
            let ex = w[T1] - w[T2]
            let ey = w[T1 + 1] - w[T2 + 1]
            let ez = w[T1 + 2] - w[T2 + 2]
            let dist = ex * ex + ey * ey + ez * ez
            if dist < bestdist {
                bestdist = dist
                bestsegmentpos = fi
                cltype = -2 + ii
                clface = c2
            }
        }
        ii += 2
    }
    for j in 0..3 {
        for i in 0..8 {
            if i & 1 << j != 0 { continue }
            w[T1] = if i & 1 != 0 { w[S] } else { -w[S] }
            w[T1 + 1] = if i & 2 != 0 { w[S + 1] } else { -w[S + 1] }
            w[T1 + 2] = if i & 4 != 0 { w[S + 2] } else { -w[S + 2] }
            w[T1 + j] = 0.0
            for k in 0..3 { w[T2 + k] = w[T1 + k] - w[P + k] }
            let sj = w[S + j]
            let ma = sj * sj
            let mb = -sj * w[H + j]
            let mc = hl * hl
            let u = -sj * w[T2 + j]
            let v = w[H] * w[T2] + w[H + 1] * w[T2 + 1] + w[H + 2] * w[T2 + 2]
            let det = ma * mc - mb * mb
            if fabs(det) < _N_MINVAL { continue }
            let idet = 1.0 / det
            var x1 = (mc * u - mb * v) * idet
            var x2 = (ma * v - mb * u) * idet
            var s1 = 1
            var s2 = 1
            if x1 > 1.0 {
                x1 = 1.0
                s1 = 2
                x2 = (v - mb) * (1.0 / mc)
            } elif x1 < -1.0 {
                x1 = -1.0
                s1 = 0
                x2 = (v + mb) * (1.0 / mc)
            }
            if x2 > 1.0 {
                x2 = 1.0
                s2 = 2
                x1 = (u - mb) * (1.0 / ma)
                if x1 > 1.0 {
                    x1 = 1.0
                    s1 = 2
                } elif x1 < -1.0 {
                    x1 = -1.0
                    s1 = 0
                }
            } elif x2 < -1.0 {
                x2 = -1.0
                s2 = 0
                x1 = (u + mb) * (1.0 / ma)
                if x1 > 1.0 {
                    x1 = 1.0
                    s1 = 2
                } elif x1 < -1.0 {
                    x1 = -1.0
                    s1 = 0
                }
            }
            for k in 0..3 { w[T2 + k] = w[T1 + k] - w[P + k] - w[H + k] * x2 }
            w[T2 + j] += sj * x1
            let dd = w[T2] * w[T2] + w[T2 + 1] * w[T2 + 1] + w[T2 + 2] * w[T2 + 2]
            let c1 = s1 * 3 + s2
            if dd < bestdist - _N_MINVAL {
                bestdist = dd
                bestsegmentpos = x2
                bestboxpos = x1
                clcorner = i + (1 << j) * (c1 // 6)
                cledge = j
                cltype = c1
            }
        }
    }
    if cltype == -4 { return 0 }
    var secondpos = -4.0
    if cltype >= 0 and cltype // 3 != 1 {
        var c1 = axisdir ^ clcorner
        if c1 != 0 and c1 != 7 {
            var mul = 1.0
            var de = 1.0 - bestsegmentpos
            var dp = 1.0 + bestsegmentpos
            if c1 == 3 or c1 == 5 or c1 == 6 {
                mul = -1.0
                c1 = 7 - c1
                dp = 1.0 - bestsegmentpos
                de = 1.0 + bestsegmentpos
            }
            var ax = 0
            var ax1 = 1
            var ax2 = 2
            if c1 == 2 {
                ax = 1
                ax1 = 2
                ax2 = 0
            } elif c1 == 4 {
                ax = 2
                ax1 = 0
                ax2 = 1
            }
            if w[A + ax] * w[A + ax] > 0.5 {
                secondpos = de
                let hd = fabs(w[H + ax])
                if hd > 0.0 {
                    let e1 = 2.0 * w[S + ax] / hd
                    if e1 < secondpos { secondpos = e1 }
                }
                secondpos *= mul
            } else {
                secondpos = dp
                let hd1 = fabs(w[H + ax1])
                if hd1 > 0.0 {
                    let e1 = 2.0 * w[S + ax1] / hd1
                    if e1 < secondpos { secondpos = e1 }
                }
                let hd2 = fabs(w[H + ax2])
                if hd2 > 0.0 {
                    let e1 = 2.0 * w[S + ax2] / hd2
                    if e1 < secondpos { secondpos = e1 }
                }
                secondpos *= -mul
            }
        }
    } elif cltype >= 0 and cltype // 3 == 1 {
        var c1 = axisdir ^ clcorner
        c1 = c1 & 7 - (1 << cledge)
        if c1 == 1 or c1 == 2 or c1 == 4 {
            var ax1 = 1
            var ax2 = 2
            if cledge == 1 {
                ax1 = 2
                ax2 = 0
            } elif cledge == 2 {
                ax1 = 0
                ax2 = 1
            }
            let ax = cledge
            if fabs(w[A + ax1]) > fabs(w[A + ax2]) { ax1 = ax2 }
            ax2 = 3 - ax - ax1
            var mul = -1.0
            if c1 & 1 << ax2 != 0 {
                mul = 1.0
                secondpos = 1.0 - bestsegmentpos
            } else {
                secondpos = 1.0 + bestsegmentpos
            }
            let hd2 = fabs(w[H + ax2])
            if hd2 > 0.0 {
                let e1 = 2.0 * w[S + ax2] / hd2
                if e1 < secondpos { secondpos = e1 }
            }
            var e2 = 1.0 + bestboxpos
            if (axisdir & 1 << ax != 0) == (c1 & 1 << ax2 != 0) { e2 = 1.0 - bestboxpos }
            let hd = fabs(w[H + ax])
            if hd > 0.0 {
                let e1 = w[S + ax] * e2 / hd
                if e1 < secondpos { secondpos = e1 }
            }
            secondpos *= mul
        }
    } elif cltype < 0 {
        if clface != -1 {
            let mul = if cltype == -3 { 1.0 } else { -1.0 }
            secondpos = 2.0
            for k in 0..3 { w[T1 + k] = w[P + k] - w[H + k] * mul }
            for i in 0..3 {
                if i == clface or w[H + i] == 0.0 { continue }
                let e1 = (w[S + i] - w[T1 + i]) / w[H + i] * mul
                if e1 > 0.0 and e1 < secondpos { secondpos = e1 }
                let e3 = (-w[S + i] - w[T1 + i]) / w[H + i] * mul
                if e3 > 0.0 and e3 < secondpos { secondpos = e3 }
            }
            secondpos *= mul
        }
    }
    var n = 0
    var pass = 0
    while pass < 2 {
        var sp = bestsegmentpos
        if pass == 1 {
            if secondpos <= -3.0 { break }
            sp = secondpos + bestsegmentpos
        }
        let lx = w[P] + w[H] * sp
        let ly = w[P + 1] + w[H + 1] * sp
        let lz = w[P + 2] + w[H + 2] * sp
        let gx = xm[m] * lx + xm[m + 1] * ly + xm[m + 2] * lz + xp[3 * g2]
        let gy = xm[m + 3] * lx + xm[m + 4] * ly + xm[m + 5] * lz + xp[3 * g2 + 1]
        let gz = xm[m + 6] * lx + xm[m + 7] * ly + xm[m + 8] * lz + xp[3 * g2 + 2]
        n = _n_sphere_box(out, o, n, cap, margin, gx, gy, gz, r1, xp, xm, sz, g2, w, 20)
        pass += 1
    }
    return n
}

@compile
fn _n_clip_half(
    w: list[float],
    src: int,
    dst: int,
    dv: int,
    nin: int,
    coord: int,
    sign: float,
    limit: float
) -> int {
    var all_inside = true
    for k in 0..nin {
        w[dv + k] = sign * w[src + 3 * k + coord] - limit
        if w[dv + k] > 0.0 { all_inside = false }
    }
    if all_inside { return -1 }
    var nout = 0
    for k in 0..nin {
        let k1 = if k + 1 == nin { 0 } else { k + 1 }
        let dp = w[dv + k]
        let dq = w[dv + k1]
        if dp <= 0.0 and nout < 12 {
            for c in 0..3 { w[dst + 3 * nout + c] = w[src + 3 * k + c] }
            nout += 1
        }
        if (dp < 0.0 and dq > 0.0 or dp > 0.0 and dq < 0.0) and nout < 12 {
            let t = dp / (dp - dq)
            for c in 0..3 {
                w[dst + 3 * nout + c] = w[src + 3 * k + c] +
                    t * (w[src + 3 * k1 + c] - w[src + 3 * k + c])
            }
            nout += 1
        }
    }
    return nout
}

@compile
fn _n_box_box(
    out: list[float],
    o: int,
    cap: int,
    margin: float,
    xp: list[float],
    xm: list[float],
    sz: list[float],
    g1: int,
    g2: int,
    w: list[float]
) -> int {
    let ROT = 0
    let RABS = 9
    let P21 = 18
    let P12 = 21
    let S1 = 24
    let S2 = 27
    let AX = 30
    let A2 = 33
    let C1 = 36
    let CC = 39
    let C2 = 42
    let D2 = 45
    let W1 = 48
    let W2 = 51
    let PP1 = 54
    let RINC = 60
    let CX = 69
    let DU = 72
    let DV = 75
    let POLY0 = 78
    let POLY1 = 114
    let DVAL = 150
    let ACC = 162
    let POSC = 198
    let m1 = 9 * g1
    let m2 = 9 * g2
    for k in 0..3 {
        w[S1 + k] = sz[3 * g1 + k]
        w[S2 + k] = sz[3 * g2 + k]
    }
    let dx = xp[3 * g2] - xp[3 * g1]
    let dy = xp[3 * g2 + 1] - xp[3 * g1 + 1]
    let dz = xp[3 * g2 + 2] - xp[3 * g1 + 2]
    for k in 0..3 {
        w[P21 + k] = xm[m1 + k] * dx + xm[m1 + 3 + k] * dy + xm[m1 + 6 + k] * dz
        w[P12 + k] = -(xm[m2 + k] * dx + xm[m2 + 3 + k] * dy + xm[m2 + 6 + k] * dz)
    }
    for i in 0..3 {
        for j in 0..3 {
            let v = xm[m1 + i] * xm[m2 + j] +
                xm[m1 + 3 + i] * xm[m2 + 3 + j] +
                xm[m1 + 6 + i] * xm[m2 + 6 + j]
            w[ROT + 3 * i + j] = v
            w[RABS + 3 * i + j] = fabs(v)
        }
    }
    let septol = margin + 1e-13 * (w[S1] + w[S1 + 1] + w[S1 + 2] + w[S2] + w[S2 + 1] + w[S2 + 2])
    var sep_best = -_N_MAXVAL
    var code = -1
    for i in 0..3 {
        let radius2 = w[RABS + 3 * i] * w[S2] +
            w[RABS + 3 * i + 1] * w[S2 + 1] +
            w[RABS + 3 * i + 2] * w[S2 + 2]
        let sep = fabs(w[P21 + i]) - w[S1 + i] - radius2
        if sep > septol { return 0 }
        if sep > sep_best {
            sep_best = sep
            code = i
        }
    }
    for j in 0..3 {
        let radius1 = w[RABS + j] * w[S1] +
            w[RABS + 3 + j] * w[S1 + 1] +
            w[RABS + 6 + j] * w[S1 + 2]
        let sep = fabs(w[P12 + j]) - w[S2 + j] - radius1
        if sep > septol { return 0 }
        if sep > sep_best {
            sep_best = sep
            code = 3 + j
        }
    }
    let sep_face = sep_best
    let code_face = code
    for i in 0..3 {
        for j in 0..3 {
            let i1 = (i + 1) % 3
            let i2 = (i + 2) % 3
            var ax1 = -w[ROT + 3 * i2 + j]
            var ax2 = w[ROT + 3 * i1 + j]
            let norm2 = ax1 * ax1 + ax2 * ax2
            if norm2 < 1e-16 { continue }
            let inv = 1.0 / sqrt(norm2)
            ax1 *= inv
            ax2 *= inv
            let radius1 = w[S1 + i1] * fabs(ax1) + w[S1 + i2] * fabs(ax2)
            let j1 = (j + 1) % 3
            let j2 = (j + 2) % 3
            let a21 = ax1 * w[ROT + 3 * i1 + j1] + ax2 * w[ROT + 3 * i2 + j1]
            let a22 = ax1 * w[ROT + 3 * i1 + j2] + ax2 * w[ROT + 3 * i2 + j2]
            let radius2 = w[S2 + j1] * fabs(a21) + w[S2 + j2] * fabs(a22)
            let sep = fabs(ax1 * w[P21 + i1] + ax2 * w[P21 + i2]) - radius1 - radius2
            if sep > septol { return 0 }
            if sep - 1e-6 * fabs(sep) > sep_best and sep > sep_face {
                sep_best = sep
                code = 6 + 3 * i + j
            }
        }
    }
    if code < 0 { return 0 }
    if code >= 6 {
        let i = (code - 6) // 3
        let j = (code - 6) % 3
        let i1 = (i + 1) % 3
        let i2 = (i + 2) % 3
        w[AX + i] = 0.0
        w[AX + i1] = -w[ROT + 3 * i2 + j]
        w[AX + i2] = w[ROT + 3 * i1 + j]
        _n_normalize(w, AX)
        var face_dot = 0.0
        if code_face < 3 {
            face_dot = fabs(w[AX + code_face])
        } else {
            let f = code_face - 3
            face_dot = fabs(
                w[AX] * w[ROT + f] +
                    w[AX + 1] * w[ROT + 3 + f] +
                    w[AX + 2] * w[ROT + 6 + f]
            )
        }
        if face_dot > 0.99 and sep_best < sep_face + 0.05 * fabs(sep_face) + _N_MINVAL {
            code = code_face
            sep_best = sep_face
        }
    }
    if code >= 6 {
        let i = (code - 6) // 3
        let j = (code - 6) % 3
        let i1 = (i + 1) % 3
        let i2 = (i + 2) % 3
        let j1 = (j + 1) % 3
        let j2 = (j + 2) % 3
        w[AX + i] = 0.0
        w[AX + i1] = -w[ROT + 3 * i2 + j]
        w[AX + i2] = w[ROT + 3 * i1 + j]
        _n_normalize(w, AX)
        if w[AX] * w[P21] + w[AX + 1] * w[P21 + 1] + w[AX + 2] * w[P21 + 2] < 0.0 {
            for k in 0..3 { w[AX + k] = -w[AX + k] }
        }
        for c in 0..3 {
            w[A2 + c] = w[AX] * w[ROT + c] + w[AX + 1] * w[ROT + 3 + c] + w[AX + 2] * w[ROT + 6 + c]
        }
        var amb1 = -1
        var amb2 = -1
        if fabs(w[AX + i1]) < 1e-9 {
            amb1 = i1
        } elif fabs(w[AX + i2]) < 1e-9 {
            amb1 = i2
        }
        if fabs(w[A2 + j1]) < 1e-9 {
            amb2 = j1
        } elif fabs(w[A2 + j2]) < 1e-9 {
            amb2 = j2
        }
        for k in 0..3 { w[D2 + k] = w[ROT + 3 * k + j] }
        let b = w[D2 + i]
        let denom = 1.0 - b * b
        var best_d2 = _N_MAXVAL
        let nv1 = if amb1 >= 0 { 2 } else { 1 }
        let nv2 = if amb2 >= 0 { 2 } else { 1 }
        for v1 in 0..nv1 {
            for v2 in 0..nv2 {
                w[C1 + i] = 0.0
                w[C1 + i1] = if w[AX + i1] >= 0.0 { w[S1 + i1] } else { -w[S1 + i1] }
                w[C1 + i2] = if w[AX + i2] >= 0.0 { w[S1 + i2] } else { -w[S1 + i2] }
                if amb1 >= 0 and v1 == 1 { w[C1 + amb1] = -w[C1 + amb1] }
                w[CC + j] = 0.0
                w[CC + j1] = if w[A2 + j1] >= 0.0 { -w[S2 + j1] } else { w[S2 + j1] }
                w[CC + j2] = if w[A2 + j2] >= 0.0 { -w[S2 + j2] } else { w[S2 + j2] }
                if amb2 >= 0 and v2 == 1 { w[CC + amb2] = -w[CC + amb2] }
                for k in 0..3 {
                    w[C2 + k] = w[ROT + 3 * k] * w[CC] +
                        w[ROT + 3 * k + 1] * w[CC + 1] +
                        w[ROT + 3 * k + 2] * w[CC + 2] +
                        w[P21 + k]
                }
                let ex = w[C2] - w[C1]
                let ey = w[C2 + 1] - w[C1 + 1]
                let ez = w[C2 + 2] - w[C1 + 2]
                let d1e = if i == 0 { ex } elif i == 1 { ey } else { ez }
                let d2e = w[D2] * ex + w[D2 + 1] * ey + w[D2 + 2] * ez
                var s = 0.0
                if denom >= _N_MINVAL { s = (d1e - b * d2e) / denom }
                s = _n_clip(s, -w[S1 + i], w[S1 + i])
                let t = _n_clip(b * s - d2e, -w[S2 + j], w[S2 + j])
                s = _n_clip(d1e + b * t, -w[S1 + i], w[S1 + i])
                for k in 0..3 {
                    w[PP1 + k] = w[C1 + k]
                    w[PP1 + 3 + k] = w[C2 + k] + w[D2 + k] * t
                }
                w[PP1 + i] += s
                let gx = w[PP1 + 3] - w[PP1]
                let gy = w[PP1 + 4] - w[PP1 + 1]
                let gz = w[PP1 + 5] - w[PP1 + 2]
                let gap2 = gx * gx + gy * gy + gz * gz
                if gap2 < best_d2 {
                    best_d2 = gap2
                    for k in 0..3 {
                        w[W1 + k] = w[PP1 + k]
                        w[W2 + k] = w[PP1 + 3 + k]
                    }
                }
            }
        }
        let dist = (w[W2] - w[W1]) * w[AX] +
            (w[W2 + 1] - w[W1 + 1]) * w[AX + 1] +
            (w[W2 + 2] - w[W1 + 2]) * w[AX + 2]
        if dist > septol { return 0 }
        let mx = 0.5 * (w[W1] + w[W2])
        let my = 0.5 * (w[W1 + 1] + w[W2 + 1])
        let mz = 0.5 * (w[W1 + 2] + w[W2 + 2])
        return _n_put(
            out,
            o,
            0,
            cap,
            dist,
            xm[m1] * mx + xm[m1 + 1] * my + xm[m1 + 2] * mz + xp[3 * g1],
            xm[m1 + 3] * mx + xm[m1 + 4] * my + xm[m1 + 5] * mz + xp[3 * g1 + 1],
            xm[m1 + 6] * mx + xm[m1 + 7] * my + xm[m1 + 8] * mz + xp[3 * g1 + 2],
            xm[m1] * w[AX] + xm[m1 + 1] * w[AX + 1] + xm[m1 + 2] * w[AX + 2],
            xm[m1 + 3] * w[AX] + xm[m1 + 4] * w[AX + 1] + xm[m1 + 5] * w[AX + 2],
            xm[m1 + 6] * w[AX] + xm[m1 + 7] * w[AX + 1] + xm[m1 + 8] * w[AX + 2]
        )
    }
    let ref1 = code < 3
    let a = if ref1 { code } else { code - 3 }
    let sref = if ref1 { S1 } else { S2 }
    let sinc = if ref1 { S2 } else { S1 }
    let gref = if ref1 { g1 } else { g2 }
    let poi = if ref1 { P21 } else { P12 }
    for r in 0..3 {
        for c in 0..3 {
            w[RINC + 3 * r + c] = if ref1 { w[ROT + 3 * r + c] } else { w[ROT + 3 * c + r] }
        }
    }
    let sgn = if w[poi + a] >= 0.0 { 1.0 } else { -1.0 }
    var binc = 0
    for k in 1..3 {
        if fabs(w[RINC + 3 * a + k]) > fabs(w[RINC + 3 * a + binc]) { binc = k }
    }
    let tinc = if sgn * w[RINC + 3 * a + binc] > 0.0 { -1.0 } else { 1.0 }
    let ax = (a + 1) % 3
    let ay = (a + 2) % 3
    let bu = (binc + 1) % 3
    let bv = (binc + 2) % 3
    for r in 0..3 {
        let c = if r == 0 { ax } elif r == 1 { ay } else { a }
        w[CX + r] = w[poi + c] + tinc * w[sinc + binc] * w[RINC + 3 * c + binc]
        w[DU + r] = w[sinc + bu] * w[RINC + 3 * c + bu]
        w[DV + r] = w[sinc + bv] * w[RINC + 3 * c + bv]
    }
    w[CX + 2] = sgn * w[CX + 2] - w[sref + a]
    w[DU + 2] *= sgn
    w[DV + 2] *= sgn
    for k in 0..4 {
        let su = if k == 0 or k == 3 { 1.0 } else { -1.0 }
        let sv = if k < 2 { 1.0 } else { -1.0 }
        for c in 0..3 { w[POLY0 + 3 * k + c] = w[CX + c] + su * w[DU + c] + sv * w[DV + c] }
    }
    var nvert = 4
    var cur = POLY0
    var spare = POLY1
    for pass in 0..4 {
        let coord = if pass < 2 { 0 } else { 1 }
        let sign = if pass % 2 == 0 { 1.0 } else { -1.0 }
        let limit = if pass < 2 { w[sref + ax] } else { w[sref + ay] }
        let r = _n_clip_half(w, cur, spare, DVAL, nvert, coord, sign, limit)
        if r >= 0 {
            nvert = r
            let t = cur
            cur = spare
            spare = t
        }
    }
    var naccept = 0
    let dupe2 = 1e-14 * (w[sref + ax] * w[sref + ax] + w[sref + ay] * w[sref + ay])
    for k in 0..nvert {
        if w[cur + 3 * k + 2] > margin { continue }
        var dupe = false
        for q in 0..naccept {
            let ddx = w[ACC + 3 * q] - w[cur + 3 * k]
            let ddy = w[ACC + 3 * q + 1] - w[cur + 3 * k + 1]
            if ddx * ddx + ddy * ddy < dupe2 {
                dupe = true
                break
            }
        }
        if not dupe {
            for c in 0..3 { w[ACC + 3 * naccept + c] = w[cur + 3 * k + c] }
            naccept += 1
        }
    }
    if naccept == 0 { return 0 }
    let mr = 9 * gref
    let nsign = if ref1 { sgn } else { -sgn }
    let nx = nsign * xm[mr + a]
    let ny = nsign * xm[mr + 3 + a]
    let nz = nsign * xm[mr + 6 + a]
    var n = 0
    for k in 0..naccept {
        w[POSC + ax] = w[ACC + 3 * k]
        w[POSC + ay] = w[ACC + 3 * k + 1]
        w[POSC + a] = sgn * (w[sref + a] + 0.5 * w[ACC + 3 * k + 2])
        let px = xm[mr] * w[POSC] +
            xm[mr + 1] * w[POSC + 1] +
            xm[mr + 2] * w[POSC + 2] +
            xp[3 * gref]
        let py = xm[mr + 3] * w[POSC] +
            xm[mr + 4] * w[POSC + 1] +
            xm[mr + 5] * w[POSC + 2] +
            xp[3 * gref + 1]
        let pz = xm[mr + 6] * w[POSC] +
            xm[mr + 7] * w[POSC + 1] +
            xm[mr + 8] * w[POSC + 2] +
            xp[3 * gref + 2]
        n = _n_put(out, o, n, cap, w[ACC + 3 * k + 2], px, py, pz, nx, ny, nz)
    }
    return n
}

@compile
fn _n_normalize(w: list[float], b: int) -> float {
    let norm = sqrt(w[b] * w[b] + w[b + 1] * w[b + 1] + w[b + 2] * w[b + 2])
    if norm < _N_MINVAL {
        w[b] = 1.0
        w[b + 1] = 0.0
        w[b + 2] = 0.0
    } else {
        let inv = 1.0 / norm
        w[b] *= inv
        w[b + 1] *= inv
        w[b + 2] *= inv
    }
    return norm
}

@compile
fn _n_area4(
    vert: list[float],
    va: int,
    iw: list[int],
    b: int,
    a: int,
    bb: int,
    c: int,
    d: int
) -> float {
    let pa = 3 * (va + iw[b + a])
    let pb = 3 * (va + iw[b + bb])
    let pc = 3 * (va + iw[b + c])
    let pd = 3 * (va + iw[b + d])
    let cax = vert[pa] - vert[pc]
    let cay = vert[pa + 1] - vert[pc + 1]
    let caz = vert[pa + 2] - vert[pc + 2]
    let dbx = vert[pb] - vert[pd]
    let dby = vert[pb + 1] - vert[pd + 1]
    let dbz = vert[pb + 2] - vert[pd + 2]
    let x = cay * dbz - caz * dby
    let y = caz * dbx - cax * dbz
    let z = cax * dby - cay * dbx
    return 0.5 * sqrt(x * x + y * y + z * z)
}

@compile
fn _n_hull4(vert: list[float], va: int, iw: list[int], b: int, nh: int, a: int, res: int) -> int {
    var bb = (a + 1) % nh
    var c = (a + 2) % nh
    var d = (a + 3) % nh
    iw[res] = a
    iw[res + 1] = bb
    iw[res + 2] = c
    iw[res + 3] = d
    if nh <= 4 { return nh }
    var m = _n_area4(vert, va, iw, b, a, bb, c, d)
    while true {
        let d_next = (d + 1) % nh
        var m_next = _n_area4(vert, va, iw, b, a, bb, c, d_next)
        if m_next <= m { break }
        d = d_next
        m = m_next
        while true {
            let c_next = (c + 1) % nh
            m_next = _n_area4(vert, va, iw, b, a, bb, c_next, d)
            if m_next <= m { break }
            c = c_next
            m = m_next
        }
        while true {
            let b_next = (bb + 1) % nh
            m_next = _n_area4(vert, va, iw, b, a, b_next, c, d)
            if m_next <= m { break }
            bb = b_next
            m = m_next
        }
        iw[res] = a
        iw[res + 1] = bb
        iw[res + 2] = c
        iw[res + 3] = d
    }
    return 4
}

@compile
fn _n_tri_normal(
    vert: list[float],
    va: int,
    face: list[int],
    f: int,
    w: list[float],
    b: int
) -> void {
    let p0 = 3 * (va + face[3 * f])
    let p1 = 3 * (va + face[3 * f + 1])
    let p2 = 3 * (va + face[3 * f + 2])
    let ax = vert[p1] - vert[p0]
    let ay = vert[p1 + 1] - vert[p0 + 1]
    let az = vert[p1 + 2] - vert[p0 + 2]
    let bx = vert[p2] - vert[p0]
    let by = vert[p2 + 1] - vert[p0 + 1]
    let bz = vert[p2 + 2] - vert[p0 + 2]
    w[b] = ay * bz - az * by
    w[b + 1] = az * bx - ax * bz
    w[b + 2] = ax * by - ay * bx
    _n_normalize(w, b)
}

@compile
fn _n_in_poly(iw: list[int], b: int, np: int, v: int) -> bool {
    for q in 0..np {
        if iw[b + q] == v { return true }
    }
    return false
}

@compile
fn _n_plane_convex(
    out: list[float],
    o: int,
    cap: int,
    margin: float,
    xp: list[float],
    xm: list[float],
    sz: list[float],
    g1: int,
    g2: int,
    t2: int,
    dataid: list[int],
    mesh_vertadr: list[int],
    mesh_vertnum: list[int],
    vert: list[float],
    mesh_faceadr: list[int],
    mesh_facenum: list[int],
    face: list[int],
    w: list[float],
    iw: list[int]
) -> int {
    let nx = xm[9 * g1 + 2]
    let ny = xm[9 * g1 + 5]
    let nz = xm[9 * g1 + 8]
    let m = 9 * g2
    let lx = -(xm[m] * nx + xm[m + 3] * ny + xm[m + 6] * nz)
    let ly = -(xm[m + 1] * nx + xm[m + 4] * ny + xm[m + 7] * nz)
    let lz = -(xm[m + 2] * nx + xm[m + 5] * ny + xm[m + 8] * nz)
    var sx = 0.0
    var sy = 0.0
    var szz = 0.0
    var imax = -1
    let mid = dataid[g2]
    var va = 0
    if t2 == 4 {
        let e0 = sz[3 * g2]
        let e1 = sz[3 * g2 + 1]
        let e2 = sz[3 * g2 + 2]
        sx = lx * e0
        sy = ly * e1
        szz = lz * e2
        let norm2 = sx * sx + sy * sy + szz * szz
        if norm2 < _N_MINVAL * _N_MINVAL {
            sx = e0
            sy = 0.0
            szz = 0.0
        } else {
            let inv = 1.0 / sqrt(norm2)
            sx *= inv * e0
            sy *= inv * e1
            szz *= inv * e2
        }
    } else {
        if mid < 0 { return 0 }
        va = mesh_vertadr[mid]
        var best = -3.4028234663852886e38
        imax = 0
        for i in 0..mesh_vertnum[mid] {
            let p = 3 * (va + i)
            let d = lx * vert[p] + ly * vert[p + 1] + lz * vert[p + 2]
            if d > best {
                best = d
                imax = i
            }
        }
        sx = vert[3 * (va + imax)]
        sy = vert[3 * (va + imax) + 1]
        szz = vert[3 * (va + imax) + 2]
    }
    let vx = xm[m] * sx + xm[m + 1] * sy + xm[m + 2] * szz + xp[3 * g2]
    let vy = xm[m + 3] * sx + xm[m + 4] * sy + xm[m + 5] * szz + xp[3 * g2 + 1]
    let vz = xm[m + 6] * sx + xm[m + 7] * sy + xm[m + 8] * szz + xp[3 * g2 + 2]
    let dist = nx * (vx - xp[3 * g1]) + ny * (vy - xp[3 * g1 + 1]) + nz * (vz - xp[3 * g1 + 2])
    if dist > margin { return 0 }
    var n = _n_put(
        out,
        o,
        0,
        cap,
        dist,
        vx - 0.5 * dist * nx,
        vy - 0.5 * dist * ny,
        vz - 0.5 * dist * nz,
        nx,
        ny,
        nz
    )
    if t2 != 7 { return n }
    let fa = mesh_faceadr[mid]
    let nf = mesh_facenum[mid]
    var best_dot = 1.0
    var bf = -1
    for f in fa..fa + nf {
        if face[3 * f] != imax and face[3 * f + 1] != imax and face[3 * f + 2] != imax { continue }
        _n_tri_normal(vert, va, face, f, w, 0)
        let d = -(w[0] * lx + w[1] * ly + w[2] * lz)
        if d < best_dot {
            best_dot = d
            bf = f
        }
    }
    if bf < 0 { return n }
    _n_tri_normal(vert, va, face, bf, w, 3)
    let PV = 0
    var np = 0
    for k in 0..3 {
        iw[PV + np] = face[3 * bf + k]
        np += 1
    }
    var grown = true
    var passes = 0
    while grown and passes < 8 {
        grown = false
        passes += 1
        for f in fa..fa + nf {
            if f == bf { continue }
            var shared = false
            var missing = false
            for k in 0..3 {
                if _n_in_poly(iw, PV, np, face[3 * f + k]) { shared = true } else { missing = true }
            }
            if not shared or not missing { continue }
            _n_tri_normal(vert, va, face, f, w, 0)
            if w[0] * w[3] + w[1] * w[4] + w[2] * w[5] >= 1.0 - 5e-5 {
                for k in 0..3 {
                    if np < 60 and not _n_in_poly(iw, PV, np, face[3 * f + k]) {
                        iw[PV + np] = face[3 * f + k]
                        np += 1
                    }
                }
                grown = true
            }
        }
    }
    if np > 4 {
        var cx = 0.0
        var cy = 0.0
        var cz = 0.0
        for q in 0..np {
            let p = 3 * (va + iw[PV + q])
            cx += vert[p]
            cy += vert[p + 1]
            cz += vert[p + 2]
        }
        cx /= float(np)
        cy /= float(np)
        cz /= float(np)
        let p0 = 3 * (va + iw[PV])
        w[6] = vert[p0] - cx
        w[7] = vert[p0 + 1] - cy
        w[8] = vert[p0 + 2] - cz
        _n_normalize(w, 6)
        let ux = w[6]
        let uy = w[7]
        let uz = w[8]
        let wx = w[4] * uz - w[5] * uy
        let wy = w[5] * ux - w[3] * uz
        let wz = w[3] * uy - w[4] * ux
        let KEY = 16
        for q in 0..np {
            let p = 3 * (va + iw[PV + q])
            let ex = vert[p] - cx
            let ey = vert[p + 1] - cy
            let ez = vert[p + 2] - cz
            let x = ex * ux + ey * uy + ez * uz
            let y = ex * wx + ey * wy + ez * wz
            let den = fabs(x) + fabs(y)
            var r = 0.0
            if den > 0.0 { r = x / den }
            w[KEY + q] = if y >= 0.0 { 1.0 - r } else { 3.0 + r }
        }
        for q in 1..np {
            let kq = w[KEY + q]
            let vq = iw[PV + q]
            var j = q - 1
            while j >= 0 {
                if w[KEY + j] <= kq { break }
                w[KEY + j + 1] = w[KEY + j]
                iw[PV + j + 1] = iw[PV + j]
                j -= 1
            }
            w[KEY + j + 1] = kq
            iw[PV + j + 1] = vq
        }
    }
    var anchor = 0
    for q in 0..np {
        if iw[PV + q] == imax { anchor = q }
    }
    let RES = 64
    let nh = _n_hull4(vert, va, iw, PV, np, anchor, RES)
    for i in 1..nh {
        let p = 3 * (va + iw[PV + iw[RES + i]])
        let px = xm[m] * vert[p] + xm[m + 1] * vert[p + 1] + xm[m + 2] * vert[p + 2] + xp[3 * g2]
        let py = xm[m + 3] * vert[p] +
            xm[m + 4] * vert[p + 1] +
            xm[m + 5] * vert[p + 2] +
            xp[3 * g2 + 1]
        let pz = xm[m + 6] * vert[p] +
            xm[m + 7] * vert[p + 1] +
            xm[m + 8] * vert[p + 2] +
            xp[3 * g2 + 2]
        let vd = nx * (px - xp[3 * g1]) + ny * (py - xp[3 * g1 + 1]) + nz * (pz - xp[3 * g1 + 2])
        if vd > margin or
            nx * (px - xp[3 * g2]) + ny * (py - xp[3 * g2 + 1]) + nz * (pz - xp[3 * g2 + 2]) > 0.0 {
            continue
        }
        n = _n_put(
            out,
            o,
            n,
            cap,
            vd,
            px - 0.5 * vd * nx,
            py - 0.5 * vd * ny,
            pz - 0.5 * vd * nz,
            nx,
            ny,
            nz
        )
    }
    return n
}

@compile
fn _n_keep(
    out: list[float],
    o: int,
    n: int,
    cap: int,
    w: list[float],
    probe: int,
    dist: float,
    px: float,
    py: float,
    pz: float,
    nx: float,
    ny: float,
    nz: float
) -> int {
    let PR = 2048
    for k in 0..n {
        let b = o + 7 * k
        let dx = out[b + 1] - px
        let dy = out[b + 2] - py
        let dz = out[b + 3] - pz
        if probe >= 0 and w[PR + k] == float(probe) or dx * dx + dy * dy + dz * dz < 1e-18 {
            if dist < out[b] {
                _n_put(out, o, k, cap, dist, px, py, pz, nx, ny, nz)
                w[PR + k] = float(probe)
            }
            return n
        }
    }
    if n < cap {
        w[PR + n] = float(probe)
        return _n_put(out, o, n, cap, dist, px, py, pz, nx, ny, nz)
    }
    var worst = 0
    for k in 1..n {
        if out[o + 7 * k] > out[o + 7 * worst] { worst = k }
    }
    if dist < out[o + 7 * worst] {
        _n_put(out, o, worst, cap, dist, px, py, pz, nx, ny, nz)
        w[PR + worst] = float(probe)
    }
    return n
}

@compile
fn _n_tri_closest(w: list[float], t: int, px: float, py: float, pz: float, b: int) -> void {
    let ax = w[t]
    let ay = w[t + 1]
    let az = w[t + 2]
    let abx = w[t + 3] - ax
    let aby = w[t + 4] - ay
    let abz = w[t + 5] - az
    let acx = w[t + 6] - ax
    let acy = w[t + 7] - ay
    let acz = w[t + 8] - az
    let apx = px - ax
    let apy = py - ay
    let apz = pz - az
    let d1 = abx * apx + aby * apy + abz * apz
    let d2 = acx * apx + acy * apy + acz * apz
    var u = 0.0
    var v = 0.0
    var done = false
    if d1 <= 0.0 and d2 <= 0.0 { done = true }
    let bpx = px - w[t + 3]
    let bpy = py - w[t + 4]
    let bpz = pz - w[t + 5]
    let d3 = abx * bpx + aby * bpy + abz * bpz
    let d4 = acx * bpx + acy * bpy + acz * bpz
    if not done and d3 >= 0.0 and d4 <= d3 {
        u = 1.0
        done = true
    }
    let cpx = px - w[t + 6]
    let cpy = py - w[t + 7]
    let cpz = pz - w[t + 8]
    let d5 = abx * cpx + aby * cpy + abz * cpz
    let d6 = acx * cpx + acy * cpy + acz * cpz
    if not done and d6 >= 0.0 and d5 <= d6 {
        v = 1.0
        done = true
    }
    let va = d3 * d6 - d5 * d4
    let vb = d5 * d2 - d1 * d6
    let vc = d1 * d4 - d3 * d2
    if not done and vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0 {
        if d1 - d3 != 0.0 { u = d1 / (d1 - d3) }
        done = true
    }
    if not done and vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0 {
        if d2 - d6 != 0.0 { v = d2 / (d2 - d6) }
        done = true
    }
    if not done and va <= 0.0 and d4 - d3 >= 0.0 and d5 - d6 >= 0.0 {
        let den = d4 - d3 + (d5 - d6)
        let s = if den != 0.0 { (d4 - d3) / den } else { 0.0 }
        u = 1.0 - s
        v = s
        done = true
    }
    if not done {
        let den = va + vb + vc
        if den != 0.0 {
            u = vb / den
            v = vc / den
        }
    }
    w[b] = ax + abx * u + acx * v
    w[b + 1] = ay + aby * u + acy * v
    w[b + 2] = az + abz * u + acz * v
}

@compile
fn _n_tri_inside(w: list[float], t: int, px: float, py: float, pz: float) -> bool {
    let nx = w[t + 9]
    let ny = w[t + 10]
    let nz = w[t + 11]
    for e in 0..3 {
        let a = t + 3 * e
        let b = t + 3 * ((e + 1) % 3)
        let ex = w[b] - w[a]
        let ey = w[b + 1] - w[a + 1]
        let ez = w[b + 2] - w[a + 2]
        let qx = px - w[a]
        let qy = py - w[a + 1]
        let qz = pz - w[a + 2]
        let cx = ey * qz - ez * qy
        let cy = ez * qx - ex * qz
        let cz = ex * qy - ey * qx
        if cx * nx + cy * ny + cz * nz < 0.0 { return false }
    }
    return true
}

@compile
fn _n_sphere_tri(
    out: list[float],
    o: int,
    n: int,
    cap: int,
    margin: float,
    cx: float,
    cy: float,
    cz: float,
    r: float,
    lim: float,
    probe: int,
    w: list[float],
    t: int
) -> int {
    let fx = w[t + 9]
    let fy = w[t + 10]
    let fz = w[t + 11]
    let h = (cx - w[t]) * fx + (cy - w[t + 1]) * fy + (cz - w[t + 2]) * fz
    if h > r + margin { return n }
    if h < 0.0 {
        if h < -lim or not _n_tri_inside(w, t, cx, cy, cz) { return n }
        let dist = h - r
        let s = (r + h) / 2.0
        return _n_keep(
            out,
            o,
            n,
            cap,
            w,
            probe,
            dist,
            cx - fx * s,
            cy - fy * s,
            cz - fz * s,
            -fx,
            -fy,
            -fz
        )
    }
    _n_tri_closest(w, t, cx, cy, cz, t + 12)
    var vx = w[t + 12] - cx
    var vy = w[t + 13] - cy
    var vz = w[t + 14] - cz
    let d = sqrt(vx * vx + vy * vy + vz * vz)
    if d - r > margin { return n }
    if d < _N_MINVAL {
        vx = -fx
        vy = -fy
        vz = -fz
    } else {
        vx /= d
        vy /= d
        vz /= d
    }
    let dist = d - r
    let s = r + dist / 2.0
    return _n_keep(
        out,
        o,
        n,
        cap,
        w,
        probe,
        dist,
        cx + vx * s,
        cy + vy * s,
        cz + vz * s,
        vx,
        vy,
        vz
    )
}

@compile
fn _n_tri_dist2(w: list[float], t: int, px: float, py: float, pz: float) -> float {
    _n_tri_closest(w, t, px, py, pz, t + 12)
    let dx = w[t + 12] - px
    let dy = w[t + 13] - py
    let dz = w[t + 14] - pz
    return dx * dx + dy * dy + dz * dz
}

@compile
fn _n_capsule_tri(
    out: list[float],
    o: int,
    n0: int,
    cap: int,
    margin: float,
    ax: float,
    ay: float,
    az: float,
    bx: float,
    by: float,
    bz: float,
    r: float,
    w: list[float],
    t: int
) -> int {
    let SW = t + 16
    var best_t = 0.0
    var best = _n_tri_dist2(w, t, ax, ay, az)
    var k = 0
    while k < 5 {
        var tt = -1.0
        if k == 0 {
            tt = 1.0
        } elif k < 4 {
            let e0 = t + 3 * (k - 1)
            let e1 = t + 3 * (k % 3)
            let nseg = _n_seg_weights(
                w,
                SW,
                ax,
                ay,
                az,
                bx,
                by,
                bz,
                w[e0],
                w[e0 + 1],
                w[e0 + 2],
                w[e1],
                w[e1 + 1],
                w[e1 + 2]
            )
            tt = w[SW]
        } else {
            let ha = (ax - w[t]) * w[t + 9] +
                (ay - w[t + 1]) * w[t + 10] +
                (az - w[t + 2]) * w[t + 11]
            let hb = (bx - w[t]) * w[t + 9] +
                (by - w[t + 1]) * w[t + 10] +
                (bz - w[t + 2]) * w[t + 11]
            if ha > 0.0 and hb < 0.0 or ha < 0.0 and hb > 0.0 { tt = ha / (ha - hb) }
        }
        if tt >= 0.0 {
            let d = _n_tri_dist2(
                w,
                t,
                ax + (bx - ax) * tt,
                ay + (by - ay) * tt,
                az + (bz - az) * tt
            )
            if d < best {
                best = d
                best_t = tt
            }
        }
        k += 1
    }
    var n = n0
    var pass = 0
    while pass < 3 {
        var tt = best_t
        if pass == 1 { tt = 0.0 }
        if pass == 2 { tt = 1.0 }
        if pass == 0 or fabs(tt - best_t) > 1e-9 {
            n = _n_sphere_tri(out, o, n, cap, margin, ax + (bx - ax) * tt, ay + (by - ay) * tt, az + (bz - az) * tt, r, r, if pass == 0 {
                2
            } else {
                pass - 1
            }, w, t)
        }
        pass += 1
    }
    return n
}

@compile
fn _n_load_tri(
    w: list[float],
    t: int,
    vert: list[float],
    va: int,
    face: list[int],
    f: int,
    xp: list[float],
    xm: list[float],
    g: int
) -> void {
    let m = 9 * g
    for k in 0..3 {
        let p = 3 * (va + face[3 * f + k])
        let x = vert[p]
        let y = vert[p + 1]
        let z = vert[p + 2]
        w[t + 3 * k] = xm[m] * x + xm[m + 1] * y + xm[m + 2] * z + xp[3 * g]
        w[t + 3 * k + 1] = xm[m + 3] * x + xm[m + 4] * y + xm[m + 5] * z + xp[3 * g + 1]
        w[t + 3 * k + 2] = xm[m + 6] * x + xm[m + 7] * y + xm[m + 8] * z + xp[3 * g + 2]
    }
    let abx = w[t + 3] - w[t]
    let aby = w[t + 4] - w[t + 1]
    let abz = w[t + 5] - w[t + 2]
    let acx = w[t + 6] - w[t]
    let acy = w[t + 7] - w[t + 1]
    let acz = w[t + 8] - w[t + 2]
    w[t + 9] = aby * acz - abz * acy
    w[t + 10] = abz * acx - abx * acz
    w[t + 11] = abx * acy - aby * acx
    let l = _n_normalize(w, t + 9)
}

@compile
fn _n_point_in_box(
    out: list[float],
    o: int,
    n: int,
    cap: int,
    margin: float,
    px: float,
    py: float,
    pz: float,
    xp: list[float],
    xm: list[float],
    sz: list[float],
    g: int,
    w: list[float],
    b: int
) -> int {
    let m = 9 * g
    let dx = px - xp[3 * g]
    let dy = py - xp[3 * g + 1]
    let dz = pz - xp[3 * g + 2]
    var best = -1e300
    var axis = 0
    var sgn = 1.0
    for k in 0..3 {
        let l = xm[m + k] * dx + xm[m + 3 + k] * dy + xm[m + 6 + k] * dz
        let d = fabs(l) - sz[3 * g + k]
        if d > margin { return n }
        if d > best {
            best = d
            axis = k
            sgn = if l >= 0.0 { 1.0 } else { -1.0 }
        }
    }
    if best > 0.0 { return n }
    let nx = sgn * xm[m + axis]
    let ny = sgn * xm[m + 3 + axis]
    let nz = sgn * xm[m + 6 + axis]
    if nx * w[9] + ny * w[10] + nz * w[11] < -0.999 { return n }
    let probe = -1
    return _n_keep(
        out,
        o,
        n,
        cap,
        w,
        probe,
        best,
        px - nx * best / 2.0,
        py - ny * best / 2.0,
        pz - nz * best / 2.0,
        nx,
        ny,
        nz
    )
}

@compile
fn _n_point_in_hull(
    out: list[float],
    o: int,
    n: int,
    cap: int,
    margin: float,
    px: float,
    py: float,
    pz: float,
    xp: list[float],
    xm: list[float],
    g: int,
    vert: list[float],
    va: int,
    face: list[int],
    fa: int,
    nf: int,
    w: list[float],
    b: int
) -> int {
    let m = 9 * g
    let dx = px - xp[3 * g]
    let dy = py - xp[3 * g + 1]
    let dz = pz - xp[3 * g + 2]
    let lx = xm[m] * dx + xm[m + 3] * dy + xm[m + 6] * dz
    let ly = xm[m + 1] * dx + xm[m + 4] * dy + xm[m + 7] * dz
    let lz = xm[m + 2] * dx + xm[m + 5] * dy + xm[m + 8] * dz
    var best = -1e300
    for f in fa..fa + nf {
        _n_tri_normal(vert, va, face, f, w, b)
        let p0 = 3 * (va + face[3 * f])
        let d = (lx - vert[p0]) * w[b] +
            (ly - vert[p0 + 1]) * w[b + 1] +
            (lz - vert[p0 + 2]) * w[b + 2]
        if d > 0.0 { return n }
        if d > best {
            best = d
            w[b + 3] = w[b]
            w[b + 4] = w[b + 1]
            w[b + 5] = w[b + 2]
        }
    }
    if nf == 0 { return n }
    let nx = xm[m] * w[b + 3] + xm[m + 1] * w[b + 4] + xm[m + 2] * w[b + 5]
    let ny = xm[m + 3] * w[b + 3] + xm[m + 4] * w[b + 4] + xm[m + 5] * w[b + 5]
    let nz = xm[m + 6] * w[b + 3] + xm[m + 7] * w[b + 4] + xm[m + 8] * w[b + 5]
    if nx * w[9] + ny * w[10] + nz * w[11] < -0.999 { return n }
    let probe = -1
    return _n_keep(
        out,
        o,
        n,
        cap,
        w,
        probe,
        best,
        px - nx * best / 2.0,
        py - ny * best / 2.0,
        pz - nz * best / 2.0,
        nx,
        ny,
        nz
    )
}

@compile
fn _n_trimesh(
    out: list[float],
    o: int,
    cap: int,
    margin: float,
    xp: list[float],
    xm: list[float],
    sz: list[float],
    g1: int,
    g2: int,
    t1: int,
    dataid: list[int],
    mesh_vertadr: list[int],
    mesh_vertnum: list[int],
    vert: list[float],
    mesh_faceadr: list[int],
    mesh_facenum: list[int],
    face: list[int],
    bvh_adr: list[int],
    bvh_box: list[float],
    bvh_node: list[int],
    w: list[float],
    iw: list[int]
) -> int {
    let tm = dataid[g2]
    if tm < 0 { return 0 }
    let root = bvh_adr[tm]
    if root < 0 { return 0 }
    let tva = mesh_vertadr[tm]
    let tfa = mesh_faceadr[tm]
    let m1 = 9 * g1
    let m2 = 9 * g2
    var mva = 0
    var mfa = 0
    var mnf = 0
    var mnv = 0
    var rb = 0.0
    if t1 == 2 {
        rb = sz[3 * g1]
    } elif t1 == 3 {
        rb = sz[3 * g1] + sz[3 * g1 + 1]
    } elif t1 == 6 {
        rb = sqrt(
            sz[3 * g1] * sz[3 * g1] +
                sz[3 * g1 + 1] * sz[3 * g1 + 1] +
                sz[3 * g1 + 2] * sz[3 * g1 + 2]
        )
    } elif t1 == 7 {
        let mid = dataid[g1]
        if mid < 0 { return 0 }
        mva = mesh_vertadr[mid]
        mnv = mesh_vertnum[mid]
        mfa = mesh_faceadr[mid]
        mnf = mesh_facenum[mid]
        for i in 0..mnv {
            let p = 3 * (mva + i)
            rb = max(rb, vert[p] * vert[p] + vert[p + 1] * vert[p + 1] + vert[p + 2] * vert[p + 2])
        }
        rb = sqrt(rb)
    } else {
        return 0
    }
    rb += margin
    let dx = xp[3 * g1] - xp[3 * g2]
    let dy = xp[3 * g1 + 1] - xp[3 * g2 + 1]
    let dz = xp[3 * g1 + 2] - xp[3 * g2 + 2]
    let cx = xm[m2] * dx + xm[m2 + 3] * dy + xm[m2 + 6] * dz
    let cy = xm[m2 + 1] * dx + xm[m2 + 4] * dy + xm[m2 + 7] * dz
    let cz = xm[m2 + 2] * dx + xm[m2 + 5] * dy + xm[m2 + 8] * dz
    let T = 0
    let STACK = 128
    let SMAX = 4000
    var sp = 0
    iw[STACK] = root
    sp = 1
    var n = 0
    while sp > 0 {
        sp -= 1
        let node = iw[STACK + sp]
        let bb = 6 * node
        if cx + rb < bvh_box[bb] or cx - rb > bvh_box[bb + 3] { continue }
        if cy + rb < bvh_box[bb + 1] or cy - rb > bvh_box[bb + 4] { continue }
        if cz + rb < bvh_box[bb + 2] or cz - rb > bvh_box[bb + 5] { continue }
        let tri = bvh_node[3 * node + 2]
        if tri < 0 {
            if STACK + sp + 2 < SMAX {
                iw[STACK + sp] = bvh_node[3 * node]
                iw[STACK + sp + 1] = bvh_node[3 * node + 1]
                sp += 2
            }
            continue
        }
        _n_load_tri(w, T, vert, tva, face, tfa + tri, xp, xm, g2)
        if t1 == 2 {
            n = _n_sphere_tri(
                out,
                o,
                n,
                cap,
                margin,
                xp[3 * g1],
                xp[3 * g1 + 1],
                xp[3 * g1 + 2],
                sz[3 * g1],
                sz[3 * g1],
                0,
                w,
                T
            )
        } elif t1 == 3 {
            let h = sz[3 * g1 + 1]
            let ax = xm[m1 + 2] * h
            let ay = xm[m1 + 5] * h
            let az = xm[m1 + 8] * h
            n = _n_capsule_tri(
                out,
                o,
                n,
                cap,
                margin,
                xp[3 * g1] - ax,
                xp[3 * g1 + 1] - ay,
                xp[3 * g1 + 2] - az,
                xp[3 * g1] + ax,
                xp[3 * g1 + 1] + ay,
                xp[3 * g1 + 2] + az,
                sz[3 * g1],
                w,
                T
            )
        } else {
            let nc = if t1 == 6 { 8 } else { mnv }
            for i in 0..nc {
                var lx = 0.0
                var ly = 0.0
                var lz = 0.0
                if t1 == 6 {
                    lx = if i & 1 != 0 { sz[3 * g1] } else { -sz[3 * g1] }
                    ly = if i & 2 != 0 { sz[3 * g1 + 1] } else { -sz[3 * g1 + 1] }
                    lz = if i & 4 != 0 { sz[3 * g1 + 2] } else { -sz[3 * g1 + 2] }
                } else {
                    lx = vert[3 * (mva + i)]
                    ly = vert[3 * (mva + i) + 1]
                    lz = vert[3 * (mva + i) + 2]
                }
                let px = xm[m1] * lx + xm[m1 + 1] * ly + xm[m1 + 2] * lz + xp[3 * g1]
                let py = xm[m1 + 3] * lx + xm[m1 + 4] * ly + xm[m1 + 5] * lz + xp[3 * g1 + 1]
                let pz = xm[m1 + 6] * lx + xm[m1 + 7] * ly + xm[m1 + 8] * lz + xp[3 * g1 + 2]
                n = _n_sphere_tri(out, o, n, cap, margin, px, py, pz, 0.0, rb, i, w, T)
            }
            for k in 0..3 {
                let px = w[T + 3 * k]
                let py = w[T + 3 * k + 1]
                let pz = w[T + 3 * k + 2]
                if t1 == 6 {
                    n = _n_point_in_box(out, o, n, cap, margin, px, py, pz, xp, xm, sz, g1, w, 40)
                } else {
                    n = _n_point_in_hull(
                        out,
                        o,
                        n,
                        cap,
                        margin,
                        px,
                        py,
                        pz,
                        xp,
                        xm,
                        g1,
                        vert,
                        mva,
                        face,
                        mfa,
                        mnf,
                        w,
                        40
                    )
                }
            }
        }
    }
    return n
}

const _NG_MAX: float = 1.7976931348623157e308
const _NG_MINVAL2: float = 1e-30
const _NG_EPATOL: float = 1e-15
const _NG_EPATOL2: float = 1e-30
const _NG_TOL: float = 1e-6
const _NG_ITER: int = 35
const _NG_GO3: int = -100
const _NG_GO2: int = -200

const _NG_SIMP: int = 560
const _NG_SIMP1: int = 572
const _NG_SIMP2: int = 584
const _NG_LAM: int = 596
const _NG_XK: int = 600
const _NG_X1: int = 603
const _NG_X2: int = 606
const _NG_V: int = 610
const _NG_DIR: int = 620
const _NG_DIRN: int = 623
const _NG_XNEXT: int = 626
const _NG_VERTS: int = 700
const _NG_FACEW: int = 1100
const _NG_CENTER: int = 1950
const _NG_T: int = 1960

const _NG_IDX1: int = 150
const _NG_IDX2: int = 154
const _NG_NSUPP: int = 144
const _NG_NVERTS: int = 160
const _NG_NFACES: int = 161
const _NG_NMAP: int = 162
const _NG_VIDX: int = 200
const _NG_FACEI: int = 300
const _NG_MAP: int = 1800
const _NG_HZNI: int = 2020
const _NG_HZNE: int = 2050
const _NG_SPEC: int = 2080
const _NG_IDX5: int = 2120
const _NG_STACK: int = 2200

@compile
fn _n_gsub(w: list[float], d: int, a: int, b: int) -> void {
    w[d] = w[a] - w[b]
    w[d + 1] = w[a + 1] - w[b + 1]
    w[d + 2] = w[a + 2] - w[b + 2]
}

@compile
fn _n_gdot(w: list[float], a: int, b: int) -> float {
    return w[a] * w[b] + w[a + 1] * w[b + 1] + w[a + 2] * w[b + 2]
}

@compile
fn _n_gcross(w: list[float], d: int, a: int, b: int) -> void {
    let x = w[a + 1] * w[b + 2] - w[a + 2] * w[b + 1]
    let y = w[a + 2] * w[b] - w[a] * w[b + 2]
    let z = w[a] * w[b + 1] - w[a + 1] * w[b]
    w[d] = x
    w[d + 1] = y
    w[d + 2] = z
}

@compile
fn _n_gcopy(w: list[float], d: int, a: int) -> void {
    w[d] = w[a]
    w[d + 1] = w[a + 1]
    w[d + 2] = w[a + 2]
}

@compile
fn _n_gdet3(w: list[float], a: int, b: int, c: int) -> float {
    return w[a] * (w[b + 1] * w[c + 2] - w[b + 2] * w[c + 1]) +
        w[a + 1] * (w[b + 2] * w[c] - w[b] * w[c + 2]) +
        w[a + 2] * (w[b] * w[c + 1] - w[b + 1] * w[c])
}

@compile
fn _n_gsame(a: float, b: float) -> int {
    if a > 0.0 and b > 0.0 { return 1 }
    if a < 0.0 and b < 0.0 { return -1 }
    return 0
}

@compile
fn _n_gplane(w: list[float], res: int, a: int, b: int, c: int) -> int {
    let d21x = w[b] - w[a]
    let d21y = w[b + 1] - w[a + 1]
    let d21z = w[b + 2] - w[a + 2]
    let d31x = w[c] - w[a]
    let d31y = w[c + 1] - w[a + 1]
    let d31z = w[c + 2] - w[a + 2]
    let d32x = w[c] - w[b]
    let d32y = w[c + 1] - w[b + 1]
    let d32z = w[c + 2] - w[b + 2]
    for pass in 0..3 {
        var nx = 0.0
        var ny = 0.0
        var nz = 0.0
        var p = b
        if pass == 0 {
            nx = d32y * d21z - d32z * d21y
            ny = d32z * d21x - d32x * d21z
            nz = d32x * d21y - d32y * d21x
        } elif pass == 1 {
            nx = d21y * d31z - d21z * d31y
            ny = d21z * d31x - d21x * d31z
            nz = d21x * d31y - d21y * d31x
            p = a
        } else {
            nx = d31y * d32z - d31z * d32y
            ny = d31z * d32x - d31x * d32z
            nz = d31x * d32y - d31y * d32x
            p = c
        }
        let nv = nx * w[p] + ny * w[p + 1] + nz * w[p + 2]
        let nn = nx * nx + ny * ny + nz * nz
        if nn == 0.0 { return 1 }
        if pass == 2 or nv != 0.0 and nn > _N_MINVAL {
            let s = nv / nn
            w[res] = nx * s
            w[res + 1] = ny * s
            w[res + 2] = nz * s
            return 0
        }
    }
    return 0
}

@compile
fn _n_gline(w: list[float], res: int, a: int, b: int) -> int {
    let dx = w[b] - w[a]
    let dy = w[b + 1] - w[a + 1]
    let dz = w[b + 2] - w[a + 2]
    let dd = dx * dx + dy * dy + dz * dz
    if dd < _NG_MINVAL2 { return 1 }
    let scl = -((w[b] * dx + w[b + 1] * dy + w[b + 2] * dz) / dd)
    w[res] = w[b] + scl * dx
    w[res + 1] = w[b + 1] + scl * dy
    w[res + 2] = w[b + 2] + scl * dz
    return 0
}

@compile
fn _n_gs1d(w: list[float], lam: int, a: int, b: int) -> void {
    let po = 640
    if _n_gline(w, po, a, b) != 0 {
        w[lam] = 0.0
        w[lam + 1] = 1.0
        return
    }
    var mu_max = w[a] - w[b]
    var index = 0
    var mu = w[a + 1] - w[b + 1]
    if fabs(mu) >= fabs(mu_max) {
        mu_max = mu
        index = 1
    }
    mu = w[a + 2] - w[b + 2]
    if fabs(mu) >= fabs(mu_max) {
        mu_max = mu
        index = 2
    }
    let c1 = w[po + index] - w[b + index]
    let c2 = w[a + index] - w[po + index]
    let comp1 = _n_gsame(mu_max, c1)
    let comp2 = _n_gsame(mu_max, c2)
    if comp1 != 0 and comp2 != 0 {
        w[lam] = c1 / mu_max
        w[lam + 1] = c2 / mu_max
    } elif comp1 != 0 {
        w[lam] = 1.0
        w[lam + 1] = 0.0
    } else {
        w[lam] = 0.0
        w[lam + 1] = 1.0
    }
}

@compile
fn _n_gs2d(w: list[float], lam: int, a: int, b: int, c: int) -> void {
    let po = 645
    let l1 = 650
    var comp1 = 0
    var comp2 = 0
    var comp3 = 0
    if _n_gplane(w, po, a, b, c) == 0 {
        let d21x = w[b] - w[a]
        let d21y = w[b + 1] - w[a + 1]
        let d21z = w[b + 2] - w[a + 2]
        let d31x = w[c] - w[a]
        let d31y = w[c + 1] - w[a + 1]
        let d31z = w[c + 2] - w[a + 2]
        let m14 = d21y * d31z - d21z * d31y
        let m24 = d21x * d31z - d21z * d31x
        let m34 = d21x * d31y - d21y * d31x
        var m_max = m34
        var ix = 0
        var iy = 1
        let mu1 = fabs(m14)
        let mu2 = fabs(m24)
        let mu3 = fabs(m34)
        if mu1 >= mu2 and mu1 >= mu3 {
            m_max = m14
            ix = 1
            iy = 2
        } elif mu2 >= mu3 {
            m_max = m24
            ix = 0
            iy = 2
        }
        let d1x = w[a + ix] - w[po + ix]
        let d1y = w[a + iy] - w[po + iy]
        let d2x = w[b + ix] - w[po + ix]
        let d2y = w[b + iy] - w[po + iy]
        let d3x = w[c + ix] - w[po + ix]
        let d3y = w[c + iy] - w[po + iy]
        let c31 = d2x * d3y - d3x * d2y
        let c32 = d3x * d1y - d1x * d3y
        let c33 = d1x * d2y - d2x * d1y
        comp1 = _n_gsame(m_max, c31)
        comp2 = _n_gsame(m_max, c32)
        comp3 = _n_gsame(m_max, c33)
        if comp1 != 0 and comp2 != 0 and comp3 != 0 {
            let m_det = c31 + c32 + c33
            w[lam] = c31 / m_det
            w[lam + 1] = c32 / m_det
            w[lam + 2] = c33 / m_det
            return
        }
    }
    var dmin = _NG_MAX
    var first = true
    for e in 0..3 {
        let comp = if e == 0 { comp1 } elif e == 1 { comp2 } else { comp3 }
        if comp != 0 { continue }
        let p = if e == 0 { b } else { a }
        let q = if e == 2 { b } else { c }
        _n_gs1d(w, l1, p, q)
        let xx = w[l1] * w[p] + w[l1 + 1] * w[q]
        let xy = w[l1] * w[p + 1] + w[l1 + 1] * w[q + 1]
        let xz = w[l1] * w[p + 2] + w[l1 + 1] * w[q + 2]
        let d = xx * xx + xy * xy + xz * xz
        if first or d < dmin {
            first = false
            dmin = d
            if e == 0 {
                w[lam] = 0.0
                w[lam + 1] = w[l1]
                w[lam + 2] = w[l1 + 1]
            } elif e == 1 {
                w[lam] = w[l1]
                w[lam + 1] = 0.0
                w[lam + 2] = w[l1 + 1]
            } else {
                w[lam] = w[l1]
                w[lam + 1] = w[l1 + 1]
                w[lam + 2] = 0.0
            }
        }
    }
}

@compile
fn _n_gs3d(w: list[float], lam: int, s1: int, s2: int, s3: int, s4: int) -> void {
    let l2 = 656
    let c41 = -_n_gdet3(w, s2, s3, s4)
    let c42 = _n_gdet3(w, s1, s3, s4)
    let c43 = -_n_gdet3(w, s1, s2, s4)
    let c44 = _n_gdet3(w, s1, s2, s3)
    let m_det = c41 + c42 + c43 + c44
    let comp1 = _n_gsame(m_det, c41)
    let comp2 = _n_gsame(m_det, c42)
    let comp3 = _n_gsame(m_det, c43)
    let comp4 = _n_gsame(m_det, c44)
    if comp1 != 0 and comp2 != 0 and comp3 != 0 and comp4 != 0 {
        w[lam] = c41 / m_det
        w[lam + 1] = c42 / m_det
        w[lam + 2] = c43 / m_det
        w[lam + 3] = c44 / m_det
        return
    }
    var dmin = _NG_MAX
    var first = true
    for j in 0..4 {
        let comp = if j == 0 { comp1 } elif j == 1 { comp2 } elif j == 2 { comp3 } else { comp4 }
        if comp != 0 { continue }
        let p = if j == 0 { s2 } else { s1 }
        let q = if j <= 1 { s3 } else { s2 }
        let r = if j == 3 { s3 } else { s4 }
        _n_gs2d(w, l2, p, q, r)
        let xx = w[l2] * w[p] + w[l2 + 1] * w[q] + w[l2 + 2] * w[r]
        let xy = w[l2] * w[p + 1] + w[l2 + 1] * w[q + 1] + w[l2 + 2] * w[r + 1]
        let xz = w[l2] * w[p + 2] + w[l2 + 1] * w[q + 2] + w[l2 + 2] * w[r + 2]
        let d = xx * xx + xy * xy + xz * xz
        if first or d < dmin {
            first = false
            dmin = d
            var k = 0
            for i in 0..4 {
                if i == j {
                    w[lam + i] = 0.0
                } else {
                    w[lam + i] = w[l2 + k]
                    k += 1
                }
            }
        }
    }
}

@compile
fn _n_gsup1(w: list[float], iw: list[int], vert: list[float], k: int, d: int, res: int) -> void {
    let ob = 512 + 16 * k
    let ib = 128 + 8 * k
    let t = iw[ib]
    let mode = iw[ib + 1]
    let m = ob + 3
    if t == 1 {
        let p = if w[d + 2] < 0.0 { _NH_PRISM } else { _NH_PRISM + 9 }
        var bi = p
        var best = w[p] * w[d] + w[p + 1] * w[d + 1] + w[p + 2] * w[d + 2]
        for j in 1..3 {
            let q = p + 3 * j
            let dt = w[q] * w[d] + w[q + 1] * w[d + 1] + w[q + 2] * w[d + 2]
            if dt > best {
                best = dt
                bi = q
            }
        }
        _n_gcopy(w, res, bi)
        return
    }
    if mode == 1 {
        _n_gcopy(w, res, ob)
        return
    }
    if mode == 2 {
        let dt = w[m + 2] * w[d] + w[m + 5] * w[d + 1] + w[m + 8] * w[d + 2]
        let scl = if dt >= 0.0 { w[ob + 13] } else { -w[ob + 13] }
        w[res] = w[m + 2] * scl + w[ob]
        w[res + 1] = w[m + 5] * scl + w[ob + 1]
        w[res + 2] = w[m + 8] * scl + w[ob + 2]
        return
    }
    if t == 2 {
        let r = w[ob + 12]
        w[res] = r * w[d] + w[ob]
        w[res + 1] = r * w[d + 1] + w[ob + 1]
        w[res + 2] = r * w[d + 2] + w[ob + 2]
        return
    }
    let l0 = w[m] * w[d] + w[m + 3] * w[d + 1] + w[m + 6] * w[d + 2]
    let l1 = w[m + 1] * w[d] + w[m + 4] * w[d + 1] + w[m + 7] * w[d + 2]
    let l2 = w[m + 2] * w[d] + w[m + 5] * w[d + 1] + w[m + 8] * w[d + 2]
    let s0 = w[ob + 12]
    let s1 = w[ob + 13]
    let s2 = w[ob + 14]
    var x = 0.0
    var y = 0.0
    var z = 0.0
    if t == 3 {
        x = l0 * s0
        y = l1 * s0
        z = l2 * s0
        z += if l2 >= 0.0 { s1 } else { -s1 }
    } elif t == 4 {
        x = l0 * s0
        y = l1 * s1
        z = l2 * s2
        let norm2 = x * x + y * y + z * z
        if norm2 < _NG_MINVAL2 {
            w[res] = w[m] * s0 + w[ob]
            w[res + 1] = w[m + 3] * s0 + w[ob + 1]
            w[res + 2] = w[m + 6] * s0 + w[ob + 2]
            return
        }
        let inv = 1.0 / sqrt(norm2)
        x *= inv * s0
        y *= inv * s1
        z *= inv * s2
    } elif t == 5 {
        let n2 = l0 * l0 + l1 * l1
        var scl = 0.0
        if n2 >= _NG_MINVAL2 { scl = s0 / sqrt(n2) }
        x = scl * l0
        y = scl * l1
        z = if l2 >= 0.0 { s1 } else { -s1 }
        iw[ib + 2] = if l2 >= 0.0 { 0 } else { 1 }
    } elif t == 6 {
        x = if l0 >= 0.0 { s0 } else { -s0 }
        y = if l1 >= 0.0 { s1 } else { -s1 }
        z = if l2 >= 0.0 { s2 } else { -s2 }
        var vi = 0
        if x > 0.0 { vi = vi | 1 }
        if y > 0.0 { vi = vi | 2 }
        if z > 0.0 { vi = vi | 4 }
        iw[ib + 2] = vi
    } else {
        let va = iw[ib + 3]
        let nv = iw[ib + 4]
        var best = -3.4028234663852886e38
        var imax = 0
        if iw[ib + 2] >= 0 {
            imax = iw[ib + 2]
            let p = 3 * (va + imax)
            best = l0 * vert[p] + l1 * vert[p + 1] + l2 * vert[p + 2]
        }
        for i in 0..nv {
            let p = 3 * (va + i)
            let dt = l0 * vert[p] + l1 * vert[p + 1] + l2 * vert[p + 2]
            if dt > best {
                best = dt
                imax = i
            }
        }
        iw[ib + 2] = imax
        x = vert[3 * (va + imax)]
        y = vert[3 * (va + imax) + 1]
        z = vert[3 * (va + imax) + 2]
    }
    w[res] = w[m] * x + w[m + 1] * y + w[m + 2] * z + w[ob]
    w[res + 1] = w[m + 3] * x + w[m + 4] * y + w[m + 5] * z + w[ob + 1]
    w[res + 2] = w[m + 6] * x + w[m + 7] * y + w[m + 8] * z + w[ob + 2]
}

@compile
fn _n_gsupport(
    w: list[float],
    iw: list[int],
    vert: list[float],
    dir: int,
    dirn: int,
    vb: int,
    ib: int
) -> void {
    for k in 0..2 {
        let d = if k == 0 { dir } else { dirn }
        let res = vb + 3 + 3 * k
        _n_gsup1(w, iw, vert, k, d, res)
        let mg = w[512 + 16 * k + 15]
        if mg > 0.0 {
            let h = 0.5 * mg
            w[res] += w[d] * h
            w[res + 1] += w[d + 1] * h
            w[res + 2] += w[d + 2] * h
        }
    }
    _n_gsub(w, vb, vb + 3, vb + 6)
    iw[ib] = iw[128 + 2]
    iw[ib + 1] = iw[136 + 2]
}

@compile
fn _n_gdiscrete(w: list[float], iw: list[int], k: int) -> bool {
    if w[512 + 16 * k + 15] != 0.0 { return false }
    let mode = iw[128 + 8 * k + 1]
    if mode != 0 { return true }
    let t = iw[128 + 8 * k]
    return t == 6 or t == 7 or t == 1
}

@compile
fn _n_glincomb(w: list[float], res: int, lam: int, n: int, s: int) -> void {
    for c in 0..3 {
        var v = 0.0
        if n >= 1 { v = w[lam] * w[s + c] }
        if n >= 2 { v = v + w[lam + 1] * w[s + 3 + c] }
        if n >= 3 { v = v + w[lam + 2] * w[s + 6 + c] }
        if n >= 4 { v = v + w[lam + 3] * w[s + 9 + c] }
        w[res + c] = v
    }
}

@compile
fn _n_ggjk(w: list[float], iw: list[int], vert: list[float], dist_cutoff: float) -> float {
    let get_dist = dist_cutoff > 0.0
    let tol2 = _NG_TOL * _NG_TOL
    var separated = 0
    iw[_NG_NSUPP] = 0
    let discrete = _n_gdiscrete(w, iw, 0) and _n_gdiscrete(w, iw, 1)
    let epsilon = if discrete { 0.0 } else { 0.5 * tol2 }
    let min_norm = if discrete or get_dist { _N_MINVAL } else { _NG_TOL }
    _n_gsub(w, _NG_XK, _NG_X1, _NG_X2)
    var x_norm = sqrt(_n_gdot(w, _NG_XK, _NG_XK))
    if x_norm < _N_MINVAL {
        w[_NG_XK] = 1.0
        w[_NG_XK + 1] = 0.0
        w[_NG_XK + 2] = 0.0
        x_norm = 1.0
    }
    var n = 0
    var k = 0
    while k < _NG_ITER {
        let inv = 1.0 / x_norm
        for c in 0..3 {
            w[_NG_DIRN + c] = w[_NG_XK + c] * inv
            w[_NG_DIR + c] = w[_NG_DIRN + c] * -1.0
        }
        _n_gsupport(w, iw, vert, _NG_DIR, _NG_DIRN, _NG_V, 146)
        let sk = _NG_SIMP + 3 * n
        _n_gcopy(w, sk, _NG_V)
        _n_gcopy(w, _NG_SIMP1 + 3 * n, _NG_V + 3)
        _n_gcopy(w, _NG_SIMP2 + 3 * n, _NG_V + 6)
        iw[_NG_IDX1 + n] = iw[146]
        iw[_NG_IDX2 + n] = iw[147]
        let lower = _n_gdot(w, _NG_XK, sk)
        if not get_dist {
            if lower > 0.0 { return _NG_MAX }
        } elif lower > 0.0 {
            separated = 1
            if dist_cutoff < _NG_MAX and lower >= dist_cutoff * x_norm { return _NG_MAX }
        }
        if k > 0 {
            let dd = w[_NG_XK] * (w[_NG_XK] - w[sk]) +
                w[_NG_XK + 1] * (w[_NG_XK + 1] - w[sk + 1]) +
                w[_NG_XK + 2] * (w[_NG_XK + 2] - w[sk + 2])
            if dd < epsilon { break }
        }
        let nn = n + 1
        for i in 0..4 { w[_NG_LAM + i] = 0.0 }
        if nn == 4 {
            _n_gs3d(w, _NG_LAM, _NG_SIMP, _NG_SIMP + 3, _NG_SIMP + 6, _NG_SIMP + 9)
        } elif nn == 3 {
            _n_gs2d(w, _NG_LAM, _NG_SIMP, _NG_SIMP + 3, _NG_SIMP + 6)
        } elif nn == 2 {
            _n_gs1d(w, _NG_LAM, _NG_SIMP, _NG_SIMP + 3)
        } else {
            w[_NG_LAM] = 1.0
        }
        n = 0
        for i in 0..4 {
            if w[_NG_LAM + i] == 0.0 { continue }
            if n != i {
                _n_gcopy(w, _NG_SIMP + 3 * n, _NG_SIMP + 3 * i)
                _n_gcopy(w, _NG_SIMP1 + 3 * n, _NG_SIMP1 + 3 * i)
                _n_gcopy(w, _NG_SIMP2 + 3 * n, _NG_SIMP2 + 3 * i)
                iw[_NG_IDX1 + n] = iw[_NG_IDX1 + i]
                iw[_NG_IDX2 + n] = iw[_NG_IDX2 + i]
            }
            w[_NG_LAM + n] = w[_NG_LAM + i]
            n += 1
        }
        if n < 1 { return _NG_MAX }
        if n == 4 {
            if separated == 0 { x_norm = 0.0 }
            break
        }
        var fallback = 1
        if n == 3 {
            fallback = _n_gplane(w, _NG_XNEXT, _NG_SIMP, _NG_SIMP + 3, _NG_SIMP + 6)
        } elif n == 2 {
            fallback = _n_gline(w, _NG_XNEXT, _NG_SIMP, _NG_SIMP + 3)
        }
        if fallback != 0 { _n_glincomb(w, _NG_XNEXT, _NG_LAM, n, _NG_SIMP) }
        let xnn = sqrt(_n_gdot(w, _NG_XNEXT, _NG_XNEXT))
        let tol = if n > 1 { min_norm } else { _N_MINVAL }
        if xnn < tol or k > 0 and fabs(xnn - x_norm) < _N_MINVAL {
            _n_gcopy(w, _NG_XK, _NG_XNEXT)
            x_norm = xnn
            break
        }
        _n_gcopy(w, _NG_XK, _NG_XNEXT)
        x_norm = xnn
        k += 1
    }
    if n > 0 {
        _n_glincomb(w, _NG_X1, _NG_LAM, n, _NG_SIMP1)
        _n_glincomb(w, _NG_X2, _NG_LAM, n, _NG_SIMP2)
    }
    if separated == 0 and n < 4 and x_norm >= _N_MINVAL {
        let inv = 1.0 / x_norm
        for c in 0..3 {
            w[_NG_DIRN + c] = w[_NG_XK + c] * inv
            w[_NG_DIR + c] = w[_NG_DIRN + c] * -1.0
        }
        _n_gsupport(w, iw, vert, _NG_DIR, _NG_DIRN, _NG_V, 146)
        if _n_gdot(w, _NG_XK, _NG_V) > 0.0 { separated = 1 }
    }
    iw[_NG_NSUPP] = n
    iw[148] = separated
    return x_norm
}

@compile
fn _n_gvert(i: int) -> int {
    return _NG_VERTS + 9 * i
}

@compile
fn _n_gepasup(w: list[float], iw: list[int], vert: list[float], d: int, dnorm: float) -> int {
    w[_NG_DIR] = 1.0
    w[_NG_DIR + 1] = 0.0
    w[_NG_DIR + 2] = 0.0
    w[_NG_DIRN] = -1.0
    w[_NG_DIRN + 1] = 0.0
    w[_NG_DIRN + 2] = 0.0
    if dnorm > _N_MINVAL {
        for c in 0..3 {
            w[_NG_DIR + c] = w[d + c] / dnorm
            w[_NG_DIRN + c] = w[_NG_DIR + c] * -1.0
        }
    }
    let n = iw[_NG_NVERTS]
    iw[_NG_NVERTS] = n + 1
    _n_gsupport(w, iw, vert, _NG_DIR, _NG_DIRN, _NG_VERTS + 9 * n, _NG_VIDX + 2 * n)
    return n
}

@compile
fn _n_ginsert(w: list[float], iw: list[int], i: int) -> int {
    let n = iw[_NG_NVERTS]
    iw[_NG_NVERTS] = n + 1
    let vb = _NG_VERTS + 9 * n
    _n_gcopy(w, vb + 3, _NG_SIMP1 + 3 * i)
    _n_gcopy(w, vb + 6, _NG_SIMP2 + 3 * i)
    _n_gsub(w, vb, vb + 3, vb + 6)
    iw[_NG_VIDX + 2 * n] = iw[_NG_IDX1 + i]
    iw[_NG_VIDX + 2 * n + 1] = iw[_NG_IDX2 + i]
    return n
}

@compile
fn _n_gattach(
    w: list[float],
    iw: list[int],
    v1: int,
    v2: int,
    v3: int,
    a1: int,
    a2: int,
    a3: int
) -> float {
    let f = iw[_NG_NFACES]
    iw[_NG_NFACES] = f + 1
    let fi = _NG_FACEI + 7 * f
    let fw = _NG_FACEW + 4 * f
    iw[fi] = v1
    iw[fi + 1] = v2
    iw[fi + 2] = v3
    iw[fi + 3] = a1
    iw[fi + 4] = a2
    iw[fi + 5] = a3
    if _n_gplane(w, fw, _n_gvert(v3), _n_gvert(v2), _n_gvert(v1)) != 0 { return 0.0 }
    let o = _n_gvert(v1)
    let ox = w[o] - w[_NG_CENTER]
    let oy = w[o + 1] - w[_NG_CENTER + 1]
    let oz = w[o + 2] - w[_NG_CENTER + 2]
    if w[fw] * ox + w[fw + 1] * oy + w[fw + 2] * oz < 0.0 {
        w[fw] = -w[fw]
        w[fw + 1] = -w[fw + 1]
        w[fw + 2] = -w[fw + 2]
    }
    w[fw + 3] = _n_gdot(w, fw, fw)
    iw[fi + 6] = -1
    return w[fw + 3]
}

@compile
fn _n_greplace(w: list[float], iw: list[int], cnt: int, a: int, b: int, c: int) -> void {
    iw[_NG_NSUPP] = cnt
    for i in 0..cnt {
        let v = if i == 0 { a } elif i == 1 { b } else { c }
        let vb = _n_gvert(v)
        _n_gcopy(w, _NG_T + 90 + 3 * i, vb + 3)
        _n_gcopy(w, _NG_T + 99 + 3 * i, vb + 6)
        iw[_NG_SPEC + 60 + i] = iw[_NG_VIDX + 2 * v]
        iw[_NG_SPEC + 63 + i] = iw[_NG_VIDX + 2 * v + 1]
    }
    for i in 0..cnt {
        _n_gcopy(w, _NG_SIMP1 + 3 * i, _NG_T + 90 + 3 * i)
        _n_gcopy(w, _NG_SIMP2 + 3 * i, _NG_T + 99 + 3 * i)
        iw[_NG_IDX1 + i] = iw[_NG_SPEC + 60 + i]
        iw[_NG_IDX2 + i] = iw[_NG_SPEC + 63 + i]
    }
    iw[_NG_NFACES] = 0
    iw[_NG_NVERTS] = 0
    iw[_NG_NMAP] = 0
}

@compile
fn _n_gbest3(w: list[float], iw: list[int], v1i: int, v2i: int, vai: int, vbi: int) -> void {
    let t = _NG_T + 60
    let v1 = _n_gvert(v1i)
    let v2 = _n_gvert(v2i)
    let va = _n_gvert(vai)
    let vb = _n_gvert(vbi)
    _n_gsub(w, t, va, v1)
    _n_gsub(w, t + 3, vb, v1)
    _n_gcross(w, t + 6, t, t + 3)
    let nn1 = _n_gdot(w, t + 6, t + 6)
    _n_gsub(w, t, vb, v2)
    _n_gsub(w, t + 3, va, v2)
    _n_gcross(w, t + 6, t, t + 3)
    let nn2 = _n_gdot(w, t + 6, t + 6)
    if nn1 < _N_MINVAL and nn2 >= _N_MINVAL {
        _n_greplace(w, iw, 3, v2i, vbi, vai)
        return
    }
    if nn2 < _N_MINVAL and nn1 >= _N_MINVAL {
        _n_greplace(w, iw, 3, v1i, vai, vbi)
        return
    }
    var d1 = 0.0
    var d2 = 0.0
    for pass in 0..2 {
        let p = if pass == 0 { v1 } else { v2 }
        let q = if pass == 0 { va } else { vb }
        let r = if pass == 0 { vb } else { va }
        _n_gs2d(w, t + 9, p, q, r)
        let xx = w[t + 9] * w[p] + w[t + 10] * w[q] + w[t + 11] * w[r]
        let xy = w[t + 9] * w[p + 1] + w[t + 10] * w[q + 1] + w[t + 11] * w[r + 1]
        let xz = w[t + 9] * w[p + 2] + w[t + 10] * w[q + 2] + w[t + 11] * w[r + 2]
        let d = xx * xx + xy * xy + xz * xz
        if pass == 0 { d1 = d } else { d2 = d }
    }
    if d2 < d1 {
        _n_greplace(w, iw, 3, v2i, vbi, vai)
    } else {
        _n_greplace(w, iw, 3, v1i, vai, vbi)
    }
}

@compile
fn _n_gsameside(w: list[float], p0: int, p1: int, p2: int, p3: int) -> bool {
    let ax = w[p1] - w[p0]
    let ay = w[p1 + 1] - w[p0 + 1]
    let az = w[p1 + 2] - w[p0 + 2]
    let bx = w[p2] - w[p0]
    let by = w[p2 + 1] - w[p0 + 1]
    let bz = w[p2 + 2] - w[p0 + 2]
    let nx = ay * bz - az * by
    let ny = az * bx - ax * bz
    let nz = ax * by - ay * bx
    let dot1 = nx * (w[p3] - w[p0]) + ny * (w[p3 + 1] - w[p0 + 1]) + nz * (w[p3 + 2] - w[p0 + 2])
    let dot2 = nx * -w[p0] + ny * -w[p0 + 1] + nz * -w[p0 + 2]
    if dot1 > 0.0 and dot2 > 0.0 { return true }
    if dot1 < 0.0 and dot2 < 0.0 { return true }
    return false
}

@compile
fn _n_gray(
    w: list[float],
    det: int,
    v1: int,
    v2: int,
    v3: int,
    v4: int,
    v5: int,
    tol: float
) -> int {
    let t = _NG_T + 110
    _n_gsub(w, t, v2, v1)
    _n_gsub(w, t + 3, v3, v1)
    _n_gsub(w, t + 6, v4, v1)
    _n_gsub(w, t + 9, v5, v1)
    w[det] = _n_gdet3(w, t + 3, t + 6, t)
    w[det + 1] = _n_gdet3(w, t + 6, t + 9, t)
    w[det + 2] = _n_gdet3(w, t + 9, t + 3, t)
    if w[det] >= tol and w[det + 1] >= tol and w[det + 2] >= tol { return 1 }
    if w[det] <= -tol and w[det + 1] <= -tol and w[det + 2] <= -tol { return -1 }
    return 0
}

@compile
fn _n_gaffine(w: list[float], lam: int, v1: int, v2: int, v3: int, p: int) -> bool {
    let d21x = w[v2] - w[v1]
    let d21y = w[v2 + 1] - w[v1 + 1]
    let d21z = w[v2 + 2] - w[v1 + 2]
    let d31x = w[v3] - w[v1]
    let d31y = w[v3 + 1] - w[v1 + 1]
    let d31z = w[v3 + 2] - w[v1 + 2]
    let mu1 = fabs(d21y * d31z - d21z * d31y)
    let mu2 = fabs(d21x * d31z - d21z * d31x)
    let mu3 = fabs(d21x * d31y - d21y * d31x)
    var x = 0
    var y = 1
    if mu1 >= mu2 and mu1 >= mu3 {
        x = 1
        y = 2
    } elif mu2 >= mu3 {
        x = 0
        y = 2
    }
    let d1x = w[v1 + x] - w[p + x]
    let d1y = w[v1 + y] - w[p + y]
    let d2x = w[v2 + x] - w[p + x]
    let d2y = w[v2 + y] - w[p + y]
    let d3x = w[v3 + x] - w[p + x]
    let d3y = w[v3 + y] - w[p + y]
    let c31 = d2x * d3y - d3x * d2y
    let c32 = d3x * d1y - d1x * d3y
    let c33 = d1x * d2y - d2x * d1y
    let m_det = c31 + c32 + c33
    if m_det == 0.0 { return false }
    w[lam] = c31 / m_det
    w[lam + 1] = c32 / m_det
    w[lam + 2] = c33 / m_det
    return true
}

@compile
fn _n_gtripoint(w: list[float], v1: int, v2: int, v3: int, p: int) -> bool {
    let lam = _NG_T + 125
    if not _n_gaffine(w, lam, v1, v2, v3, p) { return false }
    if w[lam] < 0.0 or w[lam + 1] < 0.0 or w[lam + 2] < 0.0 { return false }
    let dx = w[v1] * w[lam] + w[v2] * w[lam + 1] + w[v3] * w[lam + 2] - w[p]
    let dy = w[v1 + 1] * w[lam] + w[v2 + 1] * w[lam + 1] + w[v3 + 1] * w[lam + 2] - w[p + 1]
    let dz = w[v1 + 2] * w[lam] + w[v2 + 2] * w[lam + 1] + w[v3 + 2] * w[lam + 2] - w[p + 2]
    return sqrt(dx * dx + dy * dy + dz * dz) < _N_MINVAL
}

@compile
fn _n_gonedge(w: list[float], v1: int, v2: int) -> bool {
    let p = _NG_T + 130
    if _n_gdot(w, v1, v2) < 0.0 and _n_gline(w, p, v1, v2) == 0 {
        return _n_gdot(w, p, p) < _NG_EPATOL2
    }
    return false
}

@compile
fn _n_gmap_all(iw: list[int]) -> void {
    let nf = iw[_NG_NFACES]
    for i in 0..nf {
        iw[_NG_MAP + i] = i
        iw[_NG_FACEI + 7 * i + 6] = i
    }
    iw[_NG_NMAP] = nf
}

@compile
fn _n_gpoly2(w: list[float], iw: list[int], vert: list[float]) -> int {
    let t = _NG_T
    let v1i = _n_ginsert(w, iw, 0)
    let v2i = _n_ginsert(w, iw, 1)
    let v1 = _n_gvert(v1i)
    let v2 = _n_gvert(v2i)
    let diff = t
    _n_gsub(w, diff, v2, v1)
    var value = _NG_MAX
    var index = 0
    for i in 0..3 {
        if fabs(w[diff + i]) < value {
            value = fabs(w[diff + i])
            index = i
        }
    }
    let diff2 = _n_gdot(w, diff, diff)
    if diff2 <= 0.0 { return 2 }
    let e = t + 3
    w[e] = 0.0
    w[e + 1] = 0.0
    w[e + 2] = 0.0
    w[e + index] = 1.0
    let dd = t + 6
    _n_gcross(w, dd, e, diff)
    let nd = sqrt(diff2)
    let u1 = w[diff] / nd
    let u2 = w[diff + 1] / nd
    let u3 = w[diff + 2] / nd
    let sn = 0.86602540378
    let cs = -0.5
    let r = t + 20
    w[r] = cs + u1 * u1 * (1.0 - cs)
    w[r + 1] = u1 * u2 * (1.0 - cs) - u3 * sn
    w[r + 2] = u1 * u3 * (1.0 - cs) + u2 * sn
    w[r + 3] = u2 * u1 * (1.0 - cs) + u3 * sn
    w[r + 4] = cs + u2 * u2 * (1.0 - cs)
    w[r + 5] = u2 * u3 * (1.0 - cs) - u1 * sn
    w[r + 6] = u1 * u3 * (1.0 - cs) - u2 * sn
    w[r + 7] = u2 * u3 * (1.0 - cs) + u1 * sn
    w[r + 8] = cs + u3 * u3 * (1.0 - cs)
    for j in 1..3 {
        let src = dd + 3 * (j - 1)
        let dst = dd + 3 * j
        for c in 0..3 {
            w[dst + c] = w[r + 3 * c] * w[src] +
                w[r + 3 * c + 1] * w[src + 1] +
                w[r + 3 * c + 2] * w[src + 2]
        }
    }
    var vi3 = 0
    for j in 0..3 {
        let dj = dd + 3 * j
        let vi = _n_gepasup(w, iw, vert, dj, sqrt(_n_gdot(w, dj, dj)))
        if j == 0 { vi3 = vi }
    }
    let v3i = vi3
    let v4i = vi3 + 1
    let v5i = vi3 + 2
    let det = t + 30
    let tol = _N_MINVAL * diff2 * sqrt(diff2)
    if _n_gray(w, det, v1, v2, _n_gvert(v3i), _n_gvert(v4i), _n_gvert(v5i), tol) == 0 {
        var vai = v5i
        var vbi = v3i
        var vci = v4i
        if w[det] <= w[det + 1] and w[det] <= w[det + 2] {
            vai = v3i
            vbi = v4i
            vci = v5i
        } elif w[det + 1] <= w[det] and w[det + 1] <= w[det + 2] {
            vai = v4i
            vbi = v5i
            vci = v3i
        }
        let va = _n_gvert(vai)
        let vb = _n_gvert(vbi)
        let vc = _n_gvert(vci)
        let edge = t + 33
        let d1c = t + 36
        let d4 = t + 39
        _n_gsub(w, edge, vb, va)
        _n_gsub(w, d1c, vc, v1)
        _n_gcross(w, d4, edge, diff)
        let sign = if _n_gdot(w, d1c, diff) >= 0.5 * diff2 { 1e-3 } else { -1e-3 }
        let s = sign * sqrt(_n_gdot(w, edge, edge))
        for c in 0..3 { w[d4 + c] = w[d4 + c] + s * w[diff + c] }
        let v6i = _n_gepasup(w, iw, vert, d4, sqrt(_n_gdot(w, d4, d4)))
        iw[_NG_NVERTS] = iw[_NG_NVERTS] - 1
        let v6 = _n_gvert(v6i)
        var target = -1
        if _n_gray(w, det + 3, v1, v2, v6, vb, vc, tol) != 0 {
            target = vai
        } elif _n_gray(w, det + 3, v1, v2, va, v6, vc, tol) != 0 {
            target = vbi
        } elif _n_gray(w, det + 3, v1, v2, va, vb, v6, tol) != 0 {
            target = vci
        }
        if target >= 0 {
            let tb = _n_gvert(target)
            for c in 0..9 { w[tb + c] = w[v6 + c] }
            iw[_NG_VIDX + 2 * target] = iw[_NG_VIDX + 2 * v6i]
            iw[_NG_VIDX + 2 * target + 1] = iw[_NG_VIDX + 2 * v6i + 1]
        }
    }
    let v3 = _n_gvert(v3i)
    let v4 = _n_gvert(v4i)
    let v5 = _n_gvert(v5i)
    for c in 0..3 {
        w[_NG_CENTER + c] = 0.2 * (w[v1 + c] + w[v2 + c] + w[v3 + c] + w[v4 + c] + w[v5 + c])
    }
    let sp = _NG_SPEC
    for f in 0..6 {
        let a = if f < 3 { v1i } else { v2i }
        let b = if f == 0 {
            v3i
        } elif f == 1 {
            v5i
        } elif f == 2 {
            v4i
        } elif f == 3 {
            v4i
        } elif f == 4 {
            v3i
        } else {
            v5i
        }
        let c = if f == 0 {
            v4i
        } elif f == 1 {
            v3i
        } elif f == 2 {
            v5i
        } elif f == 3 {
            v3i
        } elif f == 4 {
            v5i
        } else {
            v4i
        }
        let a1 = if f == 0 {
            1
        } elif f == 1 {
            2
        } elif f == 2 {
            0
        } elif f == 3 {
            5
        } elif f == 4 {
            3
        } else {
            4
        }
        let a2 = if f == 0 {
            3
        } elif f == 1 {
            4
        } elif f == 2 {
            5
        } elif f == 3 {
            0
        } elif f == 4 {
            1
        } else {
            2
        }
        let a3 = if f == 0 {
            2
        } elif f == 1 {
            0
        } elif f == 2 {
            1
        } elif f == 3 {
            4
        } elif f == 4 {
            5
        } else {
            3
        }
        if _n_gattach(w, iw, a, b, c, a1, a2, a3) < _NG_MINVAL2 {
            let m = f % 3
            let pa = if m == 0 { v3i } elif m == 1 { v5i } else { v4i }
            let pb = if m == 0 { v4i } elif m == 1 { v3i } else { v5i }
            iw[sp] = pa
            iw[sp + 1] = pb
            _n_gbest3(w, iw, v1i, v2i, pa, pb)
            return _NG_GO3
        }
    }
    if _n_gray(w, det + 3, v1, v2, v3, v4, v5, 0.0) == 0 {
        for i in 0..6 {
            if w[_NG_FACEW + 4 * i + 3] < _NG_EPATOL2 {
                let pa = if i % 3 == 0 { v3i } elif i % 3 == 1 { v5i } else { v4i }
                let pb = if i % 3 == 0 { v4i } elif i % 3 == 1 { v3i } else { v5i }
                _n_gbest3(w, iw, v1i, v2i, pa, pb)
                return _NG_GO3
            }
        }
        return 2
    }
    _n_gmap_all(iw)
    return 0
}

@compile
fn _n_gpoly3(w: list[float], iw: list[int], vert: list[float], allow_p2: bool) -> int {
    let t = _NG_T
    let v1i = _n_ginsert(w, iw, 0)
    let v2i = _n_ginsert(w, iw, 1)
    let v3i = _n_ginsert(w, iw, 2)
    let n = t
    let nneg = t + 3
    _n_gsub(w, t + 6, _n_gvert(v2i), _n_gvert(v1i))
    _n_gsub(w, t + 9, _n_gvert(v3i), _n_gvert(v1i))
    _n_gcross(w, n, t + 6, t + 9)
    let n_norm = sqrt(_n_gdot(w, n, n))
    if n_norm < _N_MINVAL { return 3 }
    for c in 0..3 { w[nneg + c] = w[n + c] * -1.0 }
    var v5i = 0
    for j in 0..2 {
        let vi = _n_gepasup(w, iw, vert, if j == 0 { nneg } else { n }, n_norm)
        if j == 0 { v5i = vi }
    }
    let v4i = v5i + 1
    if _n_gtripoint(w, _n_gvert(v1i), _n_gvert(v2i), _n_gvert(v3i), _n_gvert(v4i)) { return 4 }
    if _n_gtripoint(w, _n_gvert(v1i), _n_gvert(v2i), _n_gvert(v3i), _n_gvert(v5i)) { return 5 }
    _n_gsub(w, t + 6, _n_gvert(v4i), _n_gvert(v1i))
    _n_gsub(w, t + 9, _n_gvert(v5i), _n_gvert(v1i))
    if _n_gdot(w, n, t + 6) < _NG_EPATOL * n_norm or _n_gdot(w, nneg, t + 9) < _NG_EPATOL * n_norm {
        return 6
    }
    let ix = _NG_IDX5
    iw[ix] = v1i
    iw[ix + 1] = v2i
    iw[ix + 2] = v3i
    iw[ix + 3] = v4i
    iw[ix + 4] = v5i
    var is_hexa = true
    let det = t + 30
    if _n_gray(w, det, _n_gvert(v4i), _n_gvert(v5i), _n_gvert(v1i), _n_gvert(v2i), _n_gvert(v3i), 0.0) ==
        0 {
        let i1 = v1i
        let i2 = v2i
        let i3 = v3i
        let i4 = v4i
        let i5 = v5i
        let d0 = w[det]
        let d1 = w[det + 1]
        let d2 = w[det + 2]
        if d0 > 0.0 and d1 < -_N_MINVAL and d2 < -_N_MINVAL {
            iw[ix] = i3
            iw[ix + 1] = i5
            iw[ix + 2] = i4
            iw[ix + 3] = i1
            iw[ix + 4] = i2
        } elif d1 > 0.0 and d2 < -_N_MINVAL and d0 < -_N_MINVAL {
            iw[ix] = i1
            iw[ix + 1] = i5
            iw[ix + 2] = i4
            iw[ix + 3] = i2
            iw[ix + 4] = i3
        } elif d2 > 0.0 and d0 < -_N_MINVAL and d1 < -_N_MINVAL {
            iw[ix] = i2
            iw[ix + 1] = i5
            iw[ix + 2] = i4
            iw[ix + 3] = i3
            iw[ix + 4] = i1
        } else {
            is_hexa = false
            if d0 <= d1 and d0 <= d2 {
                iw[ix] = i1
                iw[ix + 1] = i2
            } elif d1 <= d0 and d1 <= d2 {
                iw[ix] = i2
                iw[ix + 1] = i3
            } else {
                iw[ix] = i3
                iw[ix + 1] = i1
            }
        }
    }
    let q1 = _n_gvert(iw[ix])
    let q2 = _n_gvert(iw[ix + 1])
    let q3 = _n_gvert(iw[ix + 2])
    let q4 = _n_gvert(iw[ix + 3])
    let q5 = _n_gvert(iw[ix + 4])
    let dists = t + 40
    let nface = if is_hexa { 6 } else { 4 }
    if is_hexa {
        for c in 0..3 {
            w[_NG_CENTER + c] = 0.2 * (w[q1 + c] + w[q2 + c] + w[q3 + c] + w[q4 + c] + w[q5 + c])
        }
    } else {
        for c in 0..3 { w[_NG_CENTER + c] = (w[q1 + c] + w[q2 + c] + w[q4 + c] + w[q5 + c]) * 0.25 }
    }
    var bad = false
    for f in 0..nface {
        var a = 0
        var b = 0
        var c = 0
        var a1 = 0
        var a2 = 0
        var a3 = 0
        if is_hexa {
            a = if f < 3 { iw[ix + 3] } else { iw[ix + 4] }
            b = iw[ix + (if f == 0 {
                0
            } elif f == 1 {
                2
            } elif f == 2 {
                1
            } elif f == 3 {
                1
            } elif f == 4 {
                0
            } else {
                2
            })]
            c = iw[ix + (if f == 0 {
                1
            } elif f == 1 {
                0
            } elif f == 2 {
                2
            } elif f == 3 {
                0
            } elif f == 4 {
                2
            } else {
                1
            })]
            a1 = if f == 0 {
                1
            } elif f == 1 {
                2
            } elif f == 2 {
                0
            } elif f == 3 {
                5
            } elif f == 4 {
                3
            } else {
                4
            }
            a2 = if f == 0 {
                3
            } elif f == 1 {
                4
            } elif f == 2 {
                5
            } elif f == 3 {
                0
            } elif f == 4 {
                1
            } else {
                2
            }
            a3 = if f == 0 {
                2
            } elif f == 1 {
                0
            } elif f == 2 {
                1
            } elif f == 3 {
                4
            } elif f == 4 {
                5
            } else {
                3
            }
        } else {
            a = iw[ix + (if f < 3 { 0 } else { 4 })]
            b = iw[ix + (if f == 0 { 1 } elif f == 1 { 4 } elif f == 2 { 3 } else { 3 })]
            c = iw[ix + (if f == 0 { 3 } elif f == 1 { 1 } elif f == 2 { 4 } else { 1 })]
            a1 = if f == 0 { 1 } elif f == 1 { 2 } elif f == 2 { 0 } else { 2 }
            a2 = if f == 0 { 3 } elif f == 1 { 3 } elif f == 2 { 3 } else { 0 }
            a3 = if f == 0 { 2 } elif f == 1 { 0 } elif f == 2 { 1 } else { 1 }
        }
        let dd = _n_gattach(w, iw, a, b, c, a1, a2, a3)
        w[dists + f] = dd
        if dd < _NG_MINVAL2 { bad = true }
    }
    if bad {
        if allow_p2 {
            for e in 0..3 {
                let a = if e == 0 { v1i } elif e == 1 { v2i } else { v3i }
                let b = if e == 0 { v2i } elif e == 1 { v3i } else { v1i }
                if _n_gonedge(w, _n_gvert(a), _n_gvert(b)) {
                    _n_greplace(w, iw, 2, a, b, 0)
                    return _NG_GO2
                }
            }
        }
        return 6
    }
    let tol2 = _NG_TOL * _NG_TOL
    for f in 0..nface {
        var ok = true
        if is_hexa {
            let p0 = if f < 3 { q4 } else { q5 }
            let p1 = if f == 0 {
                q1
            } elif f == 1 {
                q3
            } elif f == 2 {
                q2
            } elif f == 3 {
                q2
            } elif f == 4 {
                q1
            } else {
                q3
            }
            let p2 = if f == 0 {
                q2
            } elif f == 1 {
                q1
            } elif f == 2 {
                q3
            } elif f == 3 {
                q1
            } elif f == 4 {
                q3
            } else {
                q2
            }
            let p3 = if f == 0 {
                q3
            } elif f == 1 {
                q2
            } elif f == 2 {
                q1
            } elif f == 3 {
                q3
            } elif f == 4 {
                q2
            } else {
                q1
            }
            ok = _n_gsameside(w, p0, p1, p2, p3)
        } else {
            let p0 = if f < 3 { q1 } else { q5 }
            let p1 = if f == 0 { q2 } elif f == 1 { q5 } elif f == 2 { q4 } else { q4 }
            let p2 = if f == 0 { q4 } elif f == 1 { q2 } elif f == 2 { q5 } else { q2 }
            let p3 = if f == 0 { q5 } elif f == 1 { q4 } elif f == 2 { q2 } else { q1 }
            ok = _n_gsameside(w, p0, p1, p2, p3)
        }
        if not ok and w[dists + f] >= tol2 { return 7 }
    }
    _n_gmap_all(iw)
    return 0
}

@compile
fn _n_gpoly4(w: list[float], iw: list[int]) -> int {
    let v1 = _n_ginsert(w, iw, 0)
    let v2 = _n_ginsert(w, iw, 1)
    let v3 = _n_ginsert(w, iw, 2)
    let v4 = _n_ginsert(w, iw, 3)
    for c in 0..3 {
        w[_NG_CENTER + c] = (w[_n_gvert(v1) + c] + w[_n_gvert(v2) + c] + w[_n_gvert(v3) + c] + w[_n_gvert(v4) + c]) *
            0.25
    }
    let dists = _NG_T + 40
    for f in 0..4 {
        let a = if f < 3 { v1 } else { v4 }
        let b = if f == 0 { v2 } elif f == 1 { v4 } elif f == 2 { v3 } else { v3 }
        let c = if f == 0 { v3 } elif f == 1 { v2 } elif f == 2 { v4 } else { v2 }
        let a1 = if f == 0 { 1 } elif f == 1 { 2 } elif f == 2 { 0 } else { 2 }
        let a2 = if f == 0 { 3 } elif f == 1 { 3 } elif f == 2 { 3 } else { 0 }
        let a3 = if f == 0 { 2 } elif f == 1 { 0 } elif f == 2 { 1 } else { 1 }
        let dd = _n_gattach(w, iw, a, b, c, a1, a2, a3)
        w[dists + f] = dd
        if dd < _NG_MINVAL2 {
            _n_greplace(w, iw, 3, a, b, c)
            return _NG_GO3
        }
    }
    var inside = true
    for r in 0..4 {
        let p0 = _n_gvert(if r == 0 { v1 } elif r == 1 { v2 } elif r == 2 { v3 } else { v4 })
        let p1 = _n_gvert(if r == 0 { v2 } elif r == 1 { v3 } elif r == 2 { v4 } else { v1 })
        let p2 = _n_gvert(if r == 0 { v3 } elif r == 1 { v4 } elif r == 2 { v1 } else { v2 })
        let p3 = _n_gvert(if r == 0 { v4 } elif r == 1 { v1 } elif r == 2 { v2 } else { v3 })
        if inside and not _n_gsameside(w, p0, p1, p2, p3) { inside = false }
    }
    if not inside {
        var dmin = w[dists]
        var t1 = v1
        var t2 = v2
        var t3 = v3
        if w[dists + 1] < dmin {
            dmin = w[dists + 1]
            t1 = v1
            t2 = v4
            t3 = v2
        }
        if w[dists + 2] < dmin {
            dmin = w[dists + 2]
            t1 = v1
            t2 = v3
            t3 = v4
        }
        if w[dists + 3] < dmin {
            dmin = w[dists + 3]
            t1 = v4
            t2 = v3
            t3 = v2
        }
        if dmin < _NG_EPATOL2 {
            _n_greplace(w, iw, 3, t1, t2, t3)
            return _NG_GO3
        }
        return 8
    }
    _n_gmap_all(iw)
    return 0
}

@compile
fn _n_gdelete(iw: list[int], f: int) -> void {
    let fi = _NG_FACEI + 7 * f
    let idx = iw[fi + 6]
    if idx >= 0 {
        let nm = iw[_NG_NMAP] - 1
        iw[_NG_NMAP] = nm
        let moved = iw[_NG_MAP + nm]
        iw[_NG_MAP + idx] = moved
        iw[_NG_FACEI + 7 * moved + 6] = idx
    }
    iw[fi + 6] = -2
}

@compile
fn _n_ghorizon(w: list[float], iw: list[int], f0: int, wv: int) -> int {
    let st = _NG_STACK
    _n_gdelete(iw, f0)
    var sp = 1
    iw[st] = f0
    iw[st + 1] = 0
    iw[st + 2] = 3
    iw[st + 3] = 0
    iw[st + 4] = 0
    while sp > 0 {
        let top = st + 5 * (sp - 1)
        if iw[top + 3] >= iw[top + 2] {
            let r = iw[top + 4]
            sp -= 1
            if sp == 0 { return r }
            if r < 0 { iw[st + 5 * (sp - 1) + 4] = -1 }
            continue
        }
        let i = (iw[top + 1] + iw[top + 3]) % 3
        iw[top + 3] = iw[top + 3] + 1
        let f = iw[top]
        let fi = _NG_FACEI + 7 * f
        let adj = iw[fi + 3 + i]
        let ai = _NG_FACEI + 7 * adj
        if iw[ai + 6] > -2 {
            let vtx = iw[fi + (i + 1) % 3]
            var edge = 2
            if iw[ai] == vtx {
                edge = 0
            } elif iw[ai + 1] == vtx {
                edge = 1
            }
            let aw = _NG_FACEW + 4 * adj
            let tol = _NG_EPATOL * sqrt(w[aw + 3])
            let vis_tol = if tol > _N_MINVAL { tol } else { _N_MINVAL }
            if _n_gdot(w, aw, wv) - w[aw + 3] > vis_tol {
                _n_gdelete(iw, adj)
                if sp >= 210 { return -1 }
                let nt = st + 5 * sp
                iw[nt] = adj
                iw[nt + 1] = edge + 1
                iw[nt + 2] = 2
                iw[nt + 3] = 0
                iw[nt + 4] = 1
                sp += 1
            } else {
                let ne = iw[149]
                iw[149] = ne + 1
                if ne < 24 {
                    iw[_NG_HZNE + ne] = edge
                    iw[_NG_HZNI + ne] = adj
                } else {
                    iw[top + 4] = -1
                }
            }
        }
    }
    return 0
}

@compile
fn _n_gepa(w: list[float], iw: list[int], vert: list[float]) -> int {
    var upper = _NG_MAX
    var upper2 = _NG_MAX
    var face = -1
    let discrete = _n_gdiscrete(w, iw, 0) and _n_gdiscrete(w, iw, 1)
    let tolerance = if discrete { _NG_EPATOL } else { _NG_TOL }
    iw[149] = 0
    var k = 0
    while k < _NG_ITER {
        let pface = face
        var lower2 = _NG_MAX
        let nm = iw[_NG_NMAP]
        for i in 0..nm {
            let f = iw[_NG_MAP + i]
            let d2 = w[_NG_FACEW + 4 * f + 3]
            if d2 < lower2 {
                face = f
                lower2 = d2
            }
        }
        if lower2 > upper2 or face < 0 {
            face = pface
            break
        }
        if lower2 <= 0.0 { break }
        let fw = _NG_FACEW + 4 * face
        let lower = sqrt(lower2)
        let wi = _n_gepasup(w, iw, vert, fw, lower)
        let wv = _n_gvert(wi)
        let upper_k = _n_gdot(w, fw, wv) / lower
        if upper_k < upper {
            upper = upper_k
            upper2 = upper * upper
        }
        if upper_k - lower < tolerance {
            if k == 0 and upper < lower - tolerance { face = -1 }
            break
        }
        if discrete {
            let nv = iw[_NG_NVERTS] - 1
            var dup = false
            for i in 0..nv {
                if iw[_NG_VIDX + 2 * wi] == iw[_NG_VIDX + 2 * i] and
                    iw[_NG_VIDX + 2 * wi + 1] == iw[_NG_VIDX + 2 * i + 1] {
                    dup = true
                    break
                }
            }
            if dup { break }
        }
        iw[149] = 0
        if _n_ghorizon(w, iw, face, wv) < 0 {
            face = -1
            break
        }
        let nedges = iw[149]
        if nedges < 3 {
            face = -1
            break
        }
        let nfaces = iw[_NG_NFACES]
        if nedges > 6 * _NG_ITER - nfaces { break }
        var stop = false
        for i in 0..nedges {
            let cur = nfaces + i
            let next = nfaces + (i + 1) % nedges
            let prev = if i == 0 { nfaces + nedges - 1 } else { cur - 1 }
            let hi = iw[_NG_HZNI + i]
            let he = iw[_NG_HZNE + i]
            let hf = _NG_FACEI + 7 * hi
            let v1 = iw[hf + he]
            let v2 = iw[hf + (he + 1) % 3]
            iw[hf + 3 + he] = cur
            let d2 = _n_gattach(w, iw, wi, v2, v1, prev, hi, next)
            if d2 == 0.0 {
                if i > 0 { iw[_NG_NMAP] = 0 }
                stop = true
                break
            }
            if d2 >= lower2 and d2 <= upper2 {
                let m = iw[_NG_NMAP]
                iw[_NG_NMAP] = m + 1
                iw[_NG_MAP + m] = cur
                iw[_NG_FACEI + 7 * cur + 6] = m
            }
        }
        if stop { break }
        iw[149] = 0
        if iw[_NG_NMAP] == 0 or face < 0 { break }
        k += 1
    }
    if face < 0 { return -1 }
    let fi = _NG_FACEI + 7 * face
    let fw = _NG_FACEW + 4 * face
    let a = _n_gvert(iw[fi])
    let b = _n_gvert(iw[fi + 1])
    let c = _n_gvert(iw[fi + 2])
    let lam = _NG_T + 140
    if not _n_gaffine(w, lam, a, b, c, fw) {
        w[lam] = 1.0 / 3.0
        w[lam + 1] = 1.0 / 3.0
        w[lam + 2] = 1.0 / 3.0
    }
    for q in 0..3 {
        w[_NG_X1 + q] = w[lam] * w[a + 3 + q] +
            w[lam + 1] * w[b + 3 + q] +
            w[lam + 2] * w[c + 3 + q]
        w[_NG_X2 + q] = w[lam] * w[a + 6 + q] +
            w[lam + 1] * w[b + 6 + q] +
            w[lam + 2] * w[c + 6 + q]
    }
    w[_NG_T + 150] = -sqrt(w[fw + 3])
    return face
}

@compile
fn _n_gccd(w: list[float], iw: list[int], vert: list[float], margin: float) -> float {
    let t1 = iw[128]
    let t2 = iw[136]
    var dist = 0.0
    var passes = 1
    var fm1 = 0.0
    var fm2 = 0.0
    if t1 == 2 or t2 == 2 or t1 == 3 or t2 == 3 or margin > 0.0 {
        passes = 2
        fm1 = 0.5 * margin
        fm2 = 0.5 * margin
        if t1 == 2 {
            fm1 += w[512 + 12]
            iw[129] = 1
        } elif t1 == 3 {
            fm1 += w[512 + 12]
            iw[129] = 2
        }
        if t2 == 2 {
            fm2 += w[528 + 12]
            iw[137] = 1
        } elif t2 == 3 {
            fm2 += w[528 + 12]
            iw[137] = 2
        }
        w[512 + 15] = 0.0
        w[528 + 15] = 0.0
    }
    for pass in 0..passes {
        let cutoff = if pass == 0 and passes == 2 { fm1 + fm2 } else { 0.0 }
        _n_gcopy(w, _NG_X1, 512)
        _n_gcopy(w, _NG_X2, 528)
        dist = _n_ggjk(w, iw, vert, cutoff)
        if pass == 0 and passes == 2 {
            w[512 + 15] = margin
            w[528 + 15] = margin
            iw[129] = 0
            iw[137] = 0
            if dist > _NG_TOL {
                if fm1 != 0.0 or fm2 != 0.0 {
                    let n = _NG_T + 160
                    _n_gsub(w, n, _NG_X2, _NG_X1)
                    _n_normalize(w, n)
                    for c in 0..3 {
                        if fm1 != 0.0 { w[_NG_X1 + c] = w[_NG_X1 + c] + w[n + c] * fm1 }
                        if fm2 != 0.0 { w[_NG_X2 + c] = w[_NG_X2 + c] + w[n + c] * -fm2 }
                    }
                    if dist < _NG_MAX { dist -= fm1 + fm2 }
                }
                if dist > 0.0 { return _NG_MAX }
                return dist
            }
        }
    }
    let nsupp = iw[_NG_NSUPP]
    if dist <= _NG_TOL and nsupp > 1 and iw[148] == 0 {
        iw[_NG_NFACES] = 0
        iw[_NG_NVERTS] = 0
        iw[_NG_NMAP] = 0
        var mode = if nsupp == 2 { 2 } elif nsupp == 3 { 3 } else { 4 }
        var allow = true
        var ret = 0
        var guard = 0
        while guard < 8 {
            guard += 1
            if mode == 4 {
                ret = _n_gpoly4(w, iw)
            } elif mode == 3 {
                ret = _n_gpoly3(w, iw, vert, allow)
            } else {
                ret = _n_gpoly2(w, iw, vert)
            }
            if ret == _NG_GO3 {
                allow = mode == 4
                mode = 3
            } elif ret == _NG_GO2 {
                mode = 2
            } else {
                break
            }
        }
        if ret != 0 { return 0.0 }
        if _n_gepa(w, iw, vert) < 0 { return 0.0 }
        return w[_NG_T + 150]
    }
    return dist
}

@compile
fn _n_gload(
    w: list[float],
    iw: list[int],
    k: int,
    g: int,
    t: int,
    xp: list[float],
    xm: list[float],
    sz: list[float],
    dataid: list[int],
    mesh_vertadr: list[int],
    mesh_vertnum: list[int],
    margin: float
) -> void {
    let ob = 512 + 16 * k
    let ib = 128 + 8 * k
    for c in 0..3 {
        w[ob + c] = xp[3 * g + c]
        w[ob + 12 + c] = sz[3 * g + c]
    }
    for c in 0..9 { w[ob + 3 + c] = xm[9 * g + c] }
    w[ob + 15] = margin
    iw[ib] = t
    iw[ib + 1] = 0
    iw[ib + 2] = -1
    iw[ib + 3] = 0
    iw[ib + 4] = 0
    if t == 7 {
        let mid = dataid[g]
        if mid >= 0 {
            iw[ib + 3] = mesh_vertadr[mid]
            iw[ib + 4] = mesh_vertnum[mid]
        }
    }
}

@compile
fn _n_convex(
    out: list[float],
    o: int,
    cap: int,
    margin: float,
    xp: list[float],
    xm: list[float],
    sz: list[float],
    g1: int,
    g2: int,
    t1: int,
    t2: int,
    dataid: list[int],
    mesh_vertadr: list[int],
    mesh_vertnum: list[int],
    vert: list[float],
    w: list[float],
    iw: list[int]
) -> int {
    if t1 == 7 and dataid[g1] < 0 { return 0 }
    if t2 == 7 and dataid[g2] < 0 { return 0 }
    for k in 0..2 {
        _n_gload(w, iw, k, if k == 0 {
            g1
        } else {
            g2
        }, if k == 0 {
            t1
        } else {
            t2
        }, xp, xm, sz, dataid, mesh_vertadr, mesh_vertnum, margin)
    }
    let d = _n_gccd(w, iw, vert, margin)
    if not d < 0.0 { return 0 }
    let n = _NG_T + 170
    _n_gsub(w, n, _NG_X1, _NG_X2)
    _n_normalize(w, n)
    return _n_put(
        out,
        o,
        0,
        cap,
        margin + d,
        (w[_NG_X1] + w[_NG_X2]) * 0.5,
        (w[_NG_X1 + 1] + w[_NG_X2 + 1]) * 0.5,
        (w[_NG_X1 + 2] + w[_NG_X2 + 2]) * 0.5,
        w[n],
        w[n + 1],
        w[n + 2]
    )
}

const _NH_PRISM: int = 3900
const _NH_DIR: int = 3920
const _NH_RES: int = 3923
const _NH_MAXCON: int = 50

@compile
fn _n_hprism(
    w: list[float],
    vert: list[float],
    h: int,
    r: int,
    c: int,
    i: int,
    dx: float,
    dy: float
) -> void {
    let p = _NH_PRISM
    for k in 0..3 {
        w[p + k] = w[p + 3 + k]
        w[p + 3 + k] = w[p + 6 + k]
        w[p + 9 + k] = w[p + 12 + k]
        w[p + 12 + k] = w[p + 15 + k]
    }
    let rr = r + 1 - i
    let x = dx * float(c) - vert[h + 2]
    let y = dy * float(rr) - vert[h + 3]
    w[p + 6] = x
    w[p + 15] = x
    w[p + 7] = y
    w[p + 16] = y
    w[p + 17] = vert[h + 6 + rr * int(vert[h + 1]) + c] * vert[h + 4]
}

@compile
fn _n_hsup(
    w: list[float],
    iw: list[int],
    vert: list[float],
    x: float,
    y: float,
    z: float,
    c: int
) -> float {
    w[_NH_DIR] = x
    w[_NH_DIR + 1] = y
    w[_NH_DIR + 2] = z
    _n_gsup1(w, iw, vert, 1, _NH_DIR, _NH_RES)
    return w[_NH_RES + c]
}

@compile
fn _n_hfield(
    out: list[float],
    o: int,
    cap: int,
    margin: float,
    xp: list[float],
    xm: list[float],
    sz: list[float],
    g1: int,
    g2: int,
    t2: int,
    dataid: list[int],
    mesh_vertadr: list[int],
    mesh_vertnum: list[int],
    vert: list[float],
    w: list[float],
    iw: list[int]
) -> int {
    let mid = dataid[g1]
    if mid < 0 or t2 == 7 and dataid[g2] < 0 { return 0 }
    let h = 3 * mesh_vertadr[mid]
    let nrow = int(vert[h])
    let ncol = int(vert[h + 1])
    let size0 = vert[h + 2]
    let size1 = vert[h + 3]
    let size2 = vert[h + 4]
    let size3 = vert[h + 5]
    let a = 9 * g1
    let b = 9 * g2
    let px = xp[3 * g2] - xp[3 * g1]
    let py = xp[3 * g2 + 1] - xp[3 * g1 + 1]
    let pz = xp[3 * g2 + 2] - xp[3 * g1 + 2]
    _n_gload(w, iw, 1, g2, t2, xp, xm, sz, dataid, mesh_vertadr, mesh_vertnum, 0.0)
    w[528] = xm[a] * px + xm[a + 3] * py + xm[a + 6] * pz
    w[529] = xm[a + 1] * px + xm[a + 4] * py + xm[a + 7] * pz
    w[530] = xm[a + 2] * px + xm[a + 5] * py + xm[a + 8] * pz
    for i in 0..3 {
        for j in 0..3 {
            w[531 + 3 * i + j] = xm[a + i] * xm[b + j] +
                xm[a + 3 + i] * xm[b + 3 + j] +
                xm[a + 6 + i] * xm[b + 6 + j]
        }
    }
    w[527] = margin
    iw[128] = 1
    iw[129] = 0
    iw[130] = -1
    iw[131] = 0
    iw[132] = 0
    let xmax = _n_hsup(w, iw, vert, 1.0, 0.0, 0.0, 0) + margin
    let xmin = _n_hsup(w, iw, vert, -1.0, 0.0, 0.0, 0) - margin
    let ymax = _n_hsup(w, iw, vert, 0.0, 1.0, 0.0, 1) + margin
    let ymin = _n_hsup(w, iw, vert, 0.0, -1.0, 0.0, 1) - margin
    let zmax = _n_hsup(w, iw, vert, 0.0, 0.0, 1.0, 2) + margin
    let zmin = _n_hsup(w, iw, vert, 0.0, 0.0, -1.0, 2) - margin
    if xmin > size0 or
        xmax < -size0 or
        ymin > size1 or
        ymax < -size1 or
        zmin > size2 or
        zmax < -size3 {
        return 0
    }
    let cmin = max(0, int(floor((xmin + size0) / (2.0 * size0) * float(ncol - 1))))
    let cmax = min(ncol - 1, int(ceil((xmax + size0) / (2.0 * size0) * float(ncol - 1))))
    let rmin = max(0, int(floor((ymin + size1) / (2.0 * size1) * float(nrow - 1))))
    let rmax = min(nrow - 1, int(ceil((ymax + size1) / (2.0 * size1) * float(nrow - 1))))
    w[543] = margin
    let dx = 2.0 * size0 / float(ncol - 1)
    let dy = 2.0 * size1 / float(nrow - 1)
    let p = _NH_PRISM
    w[p + 2] = -size3
    w[p + 5] = -size3
    w[p + 8] = -size3
    let lim = min(cap, _NH_MAXCON)
    let nrm = _NG_T + 170
    var n = 0
    for r in rmin..rmax {
        _n_hprism(w, vert, h, r, cmin, 0, dx, dy)
        _n_hprism(w, vert, h, r, cmin, 1, dx, dy)
        for c in cmin + 1..cmax + 1 {
            for i in 0..2 {
                _n_hprism(w, vert, h, r, c, i, dx, dy)
                if w[p + 11] < zmin and w[p + 14] < zmin and w[p + 17] < zmin { continue }
                for k in 0..3 {
                    var s = 0.0
                    for v in 0..6 { s += w[p + 3 * v + k] }
                    w[512 + k] = s * (1.0 / 6.0)
                }
                let d = _n_gccd(w, iw, vert, margin)
                if not d < 0.0 { continue }
                _n_gsub(w, nrm, _NG_X1, _NG_X2)
                _n_normalize(w, nrm)
                let lx = (w[_NG_X1] + w[_NG_X2]) * 0.5
                let ly = (w[_NG_X1 + 1] + w[_NG_X2 + 1]) * 0.5
                let lz = (w[_NG_X1 + 2] + w[_NG_X2 + 2]) * 0.5
                n = _n_put(
                    out,
                    o,
                    n,
                    cap,
                    margin + d,
                    xm[a] * lx + xm[a + 1] * ly + xm[a + 2] * lz + xp[3 * g1],
                    xm[a + 3] * lx + xm[a + 4] * ly + xm[a + 5] * lz + xp[3 * g1 + 1],
                    xm[a + 6] * lx + xm[a + 7] * ly + xm[a + 8] * lz + xp[3 * g1 + 2],
                    xm[a] * w[nrm] + xm[a + 1] * w[nrm + 1] + xm[a + 2] * w[nrm + 2],
                    xm[a + 3] * w[nrm] + xm[a + 4] * w[nrm + 1] + xm[a + 5] * w[nrm + 2],
                    xm[a + 6] * w[nrm] + xm[a + 7] * w[nrm + 1] + xm[a + 8] * w[nrm + 2]
                )
                if n >= lim { return n }
            }
        }
    }
    return n
}

#: Contacts between geoms `g1` and `g2` (geom_type[g1] <= geom_type[g2]) within `margin` (the pair margin,
#: geom_margin[g1] + geom_margin[g2] as MuJoCo sums them), written to out[o + 7k] as (dist, pos xyz, normal
#: xyz from g1 to g2), at most `cap`; returns the count. `scratch`/`iscratch` hold SCRATCH_F/SCRATCH_I
#: entries; `bvh_*` come from `trimesh_bvh`. GJK/EPA pairs return one contact (MuJoCo's multiccd manifold
#: is not reproduced); GEOM_MESH faces are assumed to be the outward-wound convex hull.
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
    if cap <= 0 { return 0 }
    let t1 = geom_type[g1]
    let t2 = geom_type[g2]
    let xp = geom_xpos
    let xm = geom_xmat
    let sz = geom_size
    if t1 == 1 {
        if t2 < 2 or t2 > 7 { return 0 }
        return _n_hfield(
            out,
            o,
            cap,
            margin,
            xp,
            xm,
            sz,
            g1,
            g2,
            t2,
            geom_dataid,
            mesh_vertadr,
            mesh_vertnum,
            mesh_vert,
            scratch,
            iscratch
        )
    }
    let analytic = t1 == 2 and (t2 == 5 or t2 == 6) or t1 == 3 and t2 == 6 or t1 == 6 and t2 == 6
    if t1 >= 2 and t2 >= 4 and t2 <= 7 and not analytic {
        return _n_convex(
            out,
            o,
            cap,
            margin,
            xp,
            xm,
            sz,
            g1,
            g2,
            t1,
            t2,
            geom_dataid,
            mesh_vertadr,
            mesh_vertnum,
            mesh_vert,
            scratch,
            iscratch
        )
    }
    if t2 == 8 {
        if t1 != 2 and t1 != 3 and t1 != 6 and t1 != 7 { return 0 }
        return _n_trimesh(
            out,
            o,
            cap,
            margin,
            xp,
            xm,
            sz,
            g1,
            g2,
            t1,
            geom_dataid,
            mesh_vertadr,
            mesh_vertnum,
            mesh_vert,
            mesh_faceadr,
            mesh_facenum,
            mesh_face,
            bvh_adr,
            bvh_box,
            bvh_node,
            scratch,
            iscratch
        )
    }
    if t1 == 0 {
        if t2 == 2 {
            let nx = xm[9 * g1 + 2]
            let ny = xm[9 * g1 + 5]
            let nz = xm[9 * g1 + 8]
            return _n_plane_sphere(
                out,
                o,
                0,
                cap,
                margin,
                nx,
                ny,
                nz,
                xp[3 * g1],
                xp[3 * g1 + 1],
                xp[3 * g1 + 2],
                xp[3 * g2],
                xp[3 * g2 + 1],
                xp[3 * g2 + 2],
                sz[3 * g2],
                1.0
            )
        }
        if t2 == 3 { return _n_plane_capsule(out, o, cap, margin, xp, xm, sz, g1, g2) }
        if t2 == 5 { return _n_plane_cylinder(out, o, cap, margin, xp, xm, sz, g1, g2) }
        if t2 == 6 { return _n_plane_box(out, o, cap, margin, xp, xm, sz, g1, g2) }
        if t2 == 4 or t2 == 7 {
            return _n_plane_convex(
                out,
                o,
                cap,
                margin,
                xp,
                xm,
                sz,
                g1,
                g2,
                t2,
                geom_dataid,
                mesh_vertadr,
                mesh_vertnum,
                mesh_vert,
                mesh_faceadr,
                mesh_facenum,
                mesh_face,
                scratch,
                iscratch
            )
        }
        return 0
    }
    if t1 == 2 {
        if t2 == 2 {
            return _n_sphere_sphere(
                out,
                o,
                0,
                cap,
                margin,
                xp[3 * g1],
                xp[3 * g1 + 1],
                xp[3 * g1 + 2],
                sz[3 * g1],
                xp[3 * g2],
                xp[3 * g2 + 1],
                xp[3 * g2 + 2],
                sz[3 * g2],
                xm[9 * g1 + 2],
                xm[9 * g1 + 5],
                xm[9 * g1 + 8],
                xm[9 * g2 + 2],
                xm[9 * g2 + 5],
                xm[9 * g2 + 8]
            )
        }
        if t2 == 3 {
            let ax = xm[9 * g2 + 2]
            let ay = xm[9 * g2 + 5]
            let az = xm[9 * g2 + 8]
            let h = sz[3 * g2 + 1]
            let x = _n_clip(
                ax * (xp[3 * g1] - xp[3 * g2]) +
                    ay * (xp[3 * g1 + 1] - xp[3 * g2 + 1]) +
                    az * (xp[3 * g1 + 2] - xp[3 * g2 + 2]),
                -h,
                h
            )
            return _n_sphere_sphere(
                out,
                o,
                0,
                cap,
                margin,
                xp[3 * g1],
                xp[3 * g1 + 1],
                xp[3 * g1 + 2],
                sz[3 * g1],
                ax * x + xp[3 * g2],
                ay * x + xp[3 * g2 + 1],
                az * x + xp[3 * g2 + 2],
                sz[3 * g2],
                xm[9 * g1 + 2],
                xm[9 * g1 + 5],
                xm[9 * g1 + 8],
                ax,
                ay,
                az
            )
        }
        if t2 == 5 { return _n_sphere_cylinder(out, o, cap, margin, xp, xm, sz, g1, g2) }
        if t2 == 6 {
            return _n_sphere_box(
                out,
                o,
                0,
                cap,
                margin,
                xp[3 * g1],
                xp[3 * g1 + 1],
                xp[3 * g1 + 2],
                sz[3 * g1],
                xp,
                xm,
                sz,
                g2,
                scratch,
                0
            )
        }
        return 0
    }
    if t1 == 3 {
        if t2 == 3 { return _n_capsule_capsule(out, o, cap, margin, xp, xm, sz, g1, g2, scratch) }
        if t2 == 6 { return _n_capsule_box(out, o, cap, margin, xp, xm, sz, g1, g2, scratch) }
        return 0
    }
    if t1 == 6 and t2 == 6 { return _n_box_box(out, o, cap, margin, xp, xm, sz, g1, g2, scratch) }
    return 0
}

fn _n_bvh_build(
    ids: list[int],
    lo: int,
    hi: int,
    cent: list[float],
    tbox: list[float],
    box: list[float],
    node: list[int]
) -> int {
    let me = node.len() // 3
    var b: list[float] = [1e300, 1e300, 1e300, -1e300, -1e300, -1e300]
    for i in lo..hi {
        let t = ids[i]
        for k in 0..3 {
            b[k] = min(b[k], tbox[6 * t + k])
            b[k + 3] = max(b[k + 3], tbox[6 * t + k + 3])
        }
    }
    for v in b { box.push(v) }
    node.push(-1)
    node.push(-1)
    node.push(-1)
    if hi - lo == 1 {
        node[3 * me + 2] = ids[lo]
        return me
    }
    var clo: list[float] = [1e300, 1e300, 1e300]
    var chi: list[float] = [-1e300, -1e300, -1e300]
    for i in lo..hi {
        for k in 0..3 {
            clo[k] = min(clo[k], cent[3 * ids[i] + k])
            chi[k] = max(chi[k], cent[3 * ids[i] + k])
        }
    }
    var axis = 0
    for k in 1..3 {
        if chi[k] - clo[k] > chi[axis] - clo[axis] { axis = k }
    }
    var part = ids[lo:hi]
    part.sort(|t| cent[3 * t + axis])
    for i in lo..hi { ids[i] = part[i - lo] }
    let mid = (lo + hi) // 2
    let left = _n_bvh_build(ids, lo, mid, cent, tbox, box, node)
    let right = _n_bvh_build(ids, mid, hi, cent, tbox, box, node)
    node[3 * me] = left
    node[3 * me + 1] = right
    return me
}

#: AABB trees over every mesh's triangles in its local frame, built once at model load for TRIMESH geoms:
#: (bvh_adr: root node per mesh or -1, bvh_box: 6 floats per node, bvh_node: left, right, triangle per node).
pub fn trimesh_bvh(
    mesh_vertadr: list[int],
    mesh_vertnum: list[int],
    mesh_vert: list[float],
    mesh_faceadr: list[int],
    mesh_facenum: list[int],
    mesh_face: list[int]
) -> (list[int], list[float], list[int]) {
    var adr: list[int] = [-1] * max(mesh_vertadr.len(), 1)
    var box: list[float] = []
    var node: list[int] = []
    for m in 0..mesh_vertadr.len() {
        let nf = mesh_facenum[m]
        if nf == 0 { continue }
        var cent: list[float] = [0.0] * (3 * nf)
        var tbox: list[float] = [0.0] * (6 * nf)
        for f in 0..nf {
            for k in 0..3 {
                tbox[6 * f + k] = 1e300
                tbox[6 * f + k + 3] = -1e300
            }
            for c in 0..3 {
                let p = 3 * (mesh_vertadr[m] + mesh_face[3 * (mesh_faceadr[m] + f) + c])
                for k in 0..3 {
                    let x = mesh_vert[p + k]
                    cent[3 * f + k] += x / 3.0
                    tbox[6 * f + k] = min(tbox[6 * f + k], x)
                    tbox[6 * f + k + 3] = max(tbox[6 * f + k + 3], x)
                }
            }
        }
        var ids: list[int] = []
        for f in 0..nf {
            let a = 3 * (mesh_vertadr[m] + mesh_face[3 * (mesh_faceadr[m] + f)])
            let b = 3 * (mesh_vertadr[m] + mesh_face[3 * (mesh_faceadr[m] + f) + 1])
            let c = 3 * (mesh_vertadr[m] + mesh_face[3 * (mesh_faceadr[m] + f) + 2])
            let ux = mesh_vert[b] - mesh_vert[a]
            let uy = mesh_vert[b + 1] - mesh_vert[a + 1]
            let uz = mesh_vert[b + 2] - mesh_vert[a + 2]
            let vx = mesh_vert[c] - mesh_vert[a]
            let vy = mesh_vert[c + 1] - mesh_vert[a + 1]
            let vz = mesh_vert[c + 2] - mesh_vert[a + 2]
            let cx = uy * vz - uz * vy
            let cy = uz * vx - ux * vz
            let cz = ux * vy - uy * vx
            if cx * cx + cy * cy + cz * cz > 1e-30 { ids.push(f) }
        }
        if ids.len() == 0 { continue }
        adr[m] = _n_bvh_build(ids, 0, ids.len(), cent, tbox, box, node)
    }
    var out_box: list[float] = [0.0] * max(box.len(), 1)
    for i in 0..box.len() { out_box[i] = box[i] }
    var out_node: list[int] = [0] * max(node.len(), 1)
    for i in 0..node.len() { out_node[i] = node[i] }
    return (adr, out_box, out_node)
}
