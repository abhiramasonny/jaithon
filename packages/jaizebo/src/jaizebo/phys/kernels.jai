#: Every compiled kernel of the physics step in one module, so the whole step is a single compiled call
#: (the typed tier only calls compiled code within a module): math, dynamics, constraints, solver, integrator, collision.
from std.math import sqrt, floor, fabs

@compile
@fast_math
fn _kcos(x: float) -> float {
    let z: float = x * x
    let r: float = z *
        (4.16666666666666019037e-02 + z * (-1.38888888888741095749e-03 + z * (2.48015872894767294178e-05 + z * (-2.75573143513906633035e-07 + z * (2.08757232129817482790e-09 + z * -1.13596475577881948265e-11)))))
    return 1.0 - (0.5 * z - z * r)
}

@compile
@fast_math
fn _ksin(x: float) -> float {
    let z: float = x * x
    let v: float = z * x
    let r: float = 8.33333333332248946124e-03 +
        z * (-1.98412698298579493134e-04 + z * (2.75573137070700676789e-06 + z * (-2.50507602534068634195e-08 + z * 1.58969099521155010221e-10)))
    return x + v * (-1.66666666666666324348e-01 + z * r)
}

#: sin(x) in float64.
@compile
@fast_math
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
@fast_math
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
@fast_math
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
@fast_math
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
@fast_math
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
@fast_math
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
@fast_math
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
@fast_math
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
@fast_math
pub fn factor(nv: int, dof_parentid: list[int], M: list[float], extra: list[float], L: list[float], Dinv: list[float]) -> void {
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
@fast_math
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
@fast_math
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
@fast_math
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
@fast_math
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
@fast_math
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
@fast_math
fn _impedance(pos: float, d0: float, d1: float, width_: float, mid_: float, power_: float) -> float {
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
@fast_math
fn _ref_k(timestep: float, s0: float, s1: float, dmax: float) -> float {
    if s0 <= 0.0 { return -s0 / (dmax * dmax) }
    let tc = max(s0, 2.0 * timestep)
    return 1.0 / (dmax * dmax * tc * tc * s1 * s1)
}

#: Reference damping of solref.
@compile
@fast_math
fn _ref_b(timestep: float, s0: float, s1: float, dmax: float) -> float {
    if s1 <= 0.0 { return -s1 / dmax }
    let tc = if s0 > 0.0 { max(s0, 2.0 * timestep) } else { s0 }
    return 2.0 / (dmax * tc)
}

#: Impedance-scaled regularizer `out_D[row]` and reference acceleration `out_aref[row]` of one row.
@compile
@fast_math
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
@fast_math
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
        for k in 0..nnz {
            let code = chain[k]
            let d = code // 2
            let q = 6 * d
            let sg = if code % 2 == 1 { 1.0 } else { -1.0 }
            let ox = if code % 2 == 1 { ox2 } else { ox1 }
            let oy = if code % 2 == 1 { oy2 } else { oy1 }
            let oz = if code % 2 == 1 { oz2 } else { oz1 }
            let w0 = cdof[q]
            let w1 = cdof[q + 1]
            let w2 = cdof[q + 2]
            let jx = sg * (cdof[q + 3] + w1 * oz - w2 * oy)
            let jy = sg * (cdof[q + 4] + w2 * ox - w0 * oz)
            let jz = sg * (cdof[q + 5] + w0 * oy - w1 * ox)
            let ax = sg * w0
            let ay = sg * w1
            let az = sg * w2
            jac[6 * k] = jx * con[o + 4] + jy * con[o + 5] + jz * con[o + 6]
            jac[6 * k + 1] = jx * con[o + 7] + jy * con[o + 8] + jz * con[o + 9]
            jac[6 * k + 2] = jx * con[o + 10] + jy * con[o + 11] + jz * con[o + 12]
            jac[6 * k + 3] = ax * con[o + 4] + ay * con[o + 5] + az * con[o + 6]
            jac[6 * k + 4] = ax * con[o + 7] + ay * con[o + 8] + az * con[o + 9]
            jac[6 * k + 5] = ax * con[o + 10] + ay * con[o + 11] + az * con[o + 12]
            chain[k] = d
        }
        let nrow = if cone == 1 { dim } elif dim == 1 { 1 } else { 2 * (dim - 1) }
        if n + nrow > cap { return -1 }
        con_efc[c] = n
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
            var vel = 0.0
            let pick = if cone == 1 or dim == 1 { r } else { r // 2 + 1 }
            let fsg = if cone == 1 or dim == 1 { 0.0 } elif r % 2 == 0 { con[o + 12 + pick] } else { -con[o + 12 + pick] }
            for k in 0..nnz {
                let v = if cone == 1 or dim == 1 { jac[6 * k + pick] } else { jac[6 * k] + fsg * jac[6 * k + pick] }
                efc_ind[row * nv + k] = chain[k]
                efc_J[row * nv + k] = v
                vel += v * qvel[chain[k]]
            }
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
@fast_math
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
@fast_math
pub fn jtmul(nefc: int, nv: int, efc_nnz: list[int], efc_ind: list[int], efc_J: list[float], f: list[float], out: list[float]) -> void {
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
@fast_math
pub fn mulm(nv: int, dof_parentid: list[int], M: list[float], x: list[float], out: list[float]) -> void {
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
@fast_math
fn _ell_dim(nefc: int, r: int, efc_type: list[int], efc_id: list[int]) -> int {
    var e = r + 1
    while e < nefc and efc_type[e] == 5 and efc_id[e] == efc_id[r] { e += 1 }
    return e - r
}

#: Zone of an elliptic contact at `x = jaref + alpha jv`: 0 top (no force), 1 bottom (all rows quadratic), 2 cone.
@compile
@fast_math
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
@fast_math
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
@fast_math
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

#: `H = M + J' D J` over quadratic rows plus the cone blocks, factored in place as lower Cholesky within each row's
#: envelope (`hfirst[i]` is row i's first structural nonzero; fill-in stays inside it). The previous call's envelope is
#: cleared first, so `H` and `hfirst` must persist between calls. Returns false if not positive definite.
@compile
@fast_math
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
        if state[r] == 4 {
            let dim = _ell_dim(nefc, r, efc_type, efc_id)
            let mu = efc_mu[r] / sqrt(impratio)
            _cone_hess(r, dim, 0.0, mu, efc_D, efc_mu, jaref, jaref, hc)
            let b0 = r * nv
            let n = efc_nnz[r]
            let wo = dim * dim
            for i in 0..dim {
                for c in 0..n {
                    var s = 0.0
                    for j in 0..dim { s += hc[i * dim + j] * efc_J[(r + j) * nv + c] }
                    hc[wo + i * n + c] = s
                }
            }
            for a in 0..n {
                let row = efc_ind[b0 + a] * nv
                for c in a..n {
                    var s = 0.0
                    for i in 0..dim { s += efc_J[(r + i) * nv + a] * hc[wo + i * n + c] }
                    H[row + efc_ind[b0 + c]] += s
                }
            }
            r += dim
            continue
        }
        let t = efc_type[r]
        if t == 3 or t == 4 {
            var e = r + 1
            while e < nefc and efc_type[e] == t and efc_id[e] == efc_id[r] { e += 1 }
            let n = efc_nnz[r]
            var any = false
            for q in r..e {
                if state[q] == 1 { any = true }
            }
            if any {
                for x in 0..n * n { hc[x] = 0.0 }
                for q in r..e {
                    if state[q] != 1 { continue }
                    let d = efc_D[q]
                    let b = q * nv
                    for a in 0..n {
                        let va = d * efc_J[b + a]
                        for c in a..n { hc[a * n + c] += va * efc_J[b + c] }
                    }
                }
                let b0 = r * nv
                for a in 0..n {
                    let row = efc_ind[b0 + a] * nv
                    for c in a..n { H[row + efc_ind[b0 + c]] += hc[a * n + c] }
                }
            }
            r = e
            continue
        }
        if state[r] == 1 {
            let d = efc_D[r]
            let b = r * nv
            let n = efc_nnz[r]
            for a in 0..n {
                let ia = efc_ind[b + a]
                let va = d * efc_J[b + a]
                for c in a..n { H[ia * nv + efc_ind[b + c]] += va * efc_J[b + c] }
            }
        }
        r += 1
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
@fast_math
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
@fast_math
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
@fast_math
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
@fast_math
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
    let g0 = _ls_grad(nefc, impratio, 0.0, qa, qb, efc_type, efc_id, efc_D, efc_floss, efc_mu, jaref, jv)
    if g0 >= 0.0 { return 0.0 }
    let gtol = -tol * g0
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
@fast_math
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
    H: list[float],
    hfirst: list[int],
    dof_parentid: list[int]
) -> int {
    mulm(nv, dof_parentid, M, qacc, ma)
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
        if not hessian(nv, nefc, impratio, M, efc_type, efc_id, efc_nnz, efc_ind, efc_J, efc_D, efc_mu, jaref, state, hc, H, hfirst, dof_parentid) { break }
        for i in 0..nv { search[i] = -grad[i] }
        chol_solve(nv, H, hfirst, search)
        mulm(nv, dof_parentid, M, search, mv)
        jmul(nefc, nv, efc_nnz, efc_ind, efc_J, search, jv)
        let alpha = linesearch(nefc, nv, impratio, efc_type, efc_id, efc_D, efc_floss, efc_mu, jaref, jv, search, mv, ma, qfrc_smooth, hc, scale, 0.01)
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
@fast_math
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
) -> void {
    mulm(nv, dof_parentid, M, qacc_warm, ma)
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
@fast_math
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
@fast_math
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


#: World AABBs of the collidable geoms `col_geoms[0..ncol]` into `aabb` (6 per entry, in that order).
@compile
@fast_math
pub fn col_aabb(
    ncol: int,
    col_geoms: list[int],
    geom_type: list[int],
    geom_size: list[float],
    geom_rbound: list[float],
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
        if t == 0 or t == 8 {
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
        aabb[6 * k] = geom_xpos[3 * g] - hx - m
        aabb[6 * k + 1] = geom_xpos[3 * g + 1] - hy - m
        aabb[6 * k + 2] = geom_xpos[3 * g + 2] - hz - m
        aabb[6 * k + 3] = geom_xpos[3 * g] + hx + m
        aabb[6 * k + 4] = geom_xpos[3 * g + 1] + hy + m
        aabb[6 * k + 5] = geom_xpos[3 * g + 2] + hz + m
    }
}

@compile
@fast_math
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
@fast_math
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
@fast_math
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
    iscratch: list[int]
,
    nsteps: int) -> int {
    stats[4] = 0
    var nefc_last = 0
    for _step in 0..nsteps {
        kinematics(nbody, body_parent, body_jntadr, body_jntnum, body_pos, body_quat, body_ipos, body_iquat, jnt_type, jnt_qposadr, jnt_pos, jnt_axis, qpos0, qpos, xpos, xquat, xmat, xipos, ximat, xanchor, xaxis)
        com_pos(nbody, njnt, body_parent, body_rootid, body_mass, body_subtreemass, body_inertia, jnt_type, jnt_bodyid, jnt_dofadr, xmat, xipos, ximat, xanchor, xaxis, subtree_com, cinert, cdof)
        geom_frames_sel(ncol, col_geoms, geom_bodyid, geom_pos, geom_quat, xpos, xquat, geom_xpos, geom_xmat)
        var ncon = 0
        var npair = 0
        if ncol >= 2 {
            col_aabb(ncol, col_geoms, geom_type, geom_size, geom_rbound, geom_margin, geom_xpos, geom_xmat, aabb)
            npair = sweep_and_prune(ncol, aabb, order, pairs, pair_cap)
            if npair < 0 { return -1 }
            ncon = collide_pairs(npair, pairs, col_geoms, con_cap, filterparent, nexclude, geom_type, geom_bodyid, geom_contype, geom_conaffinity, geom_condim, geom_priority, geom_dataid, geom_size, geom_friction, geom_margin, geom_gap, geom_solmix, geom_solref, geom_solimp, geom_rbound, body_parent, body_weldid, pair_exclude, mesh_vertadr, mesh_vertnum, mesh_vert, mesh_faceadr, mesh_facenum, mesh_face, geom_xpos, geom_xmat, nout, con, bvh_adr, bvh_box, bvh_node, scratch, iscratch)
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
                warmstart(nv, nefc, impratio, M, efc_type, efc_id, efc_nnz, efc_ind, efc_J, efc_D, efc_aref, efc_floss, efc_mu, qfrc_smooth, qacc_smooth, qacc_warm, qacc, ma, efc_jaref, efc_force, efc_state, dof_parentid)
                iters = newton(nv, nefc, iterations, tolerance, scale, impratio, M, efc_type, efc_id, efc_nnz, efc_ind, efc_J, efc_D, efc_aref, efc_floss, efc_mu, qfrc_smooth, qacc_smooth, qacc, ma, efc_jaref, efc_jv, efc_force, efc_state, grad, search, mv, qfrc_constraint, hc, H, hfirst, dof_parentid)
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
@fast_math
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
@fast_math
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

const _N_MINVAL: float = 1e-15
const _N_MAXVAL: float = 1e10

@compile
@fast_math
fn _n_put(out: list[float], o: int, n: int, cap: int, dist: float, px: float, py: float, pz: float, nx: float, ny: float, nz: float) -> int {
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
@fast_math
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
    return _n_put(out, o, n, cap, dist, cx + nx * s, cy + ny * s, cz + nz * s, flip * nx, flip * ny, flip * nz)
}

@compile
@fast_math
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
@fast_math
fn _n_clip(x: float, lo: float, hi: float) -> float {
    if x < lo { return lo }
    if x > hi { return hi }
    return x
}

@compile
@fast_math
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
@fast_math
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
@fast_math
fn _n_plane_capsule(out: list[float], o: int, cap: int, margin: float, xp: list[float], xm: list[float], sz: list[float], g1: int, g2: int) -> int {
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
        n = _n_plane_sphere(out, o, n, cap, margin, nx, ny, nz, qx, qy, qz, px + sg * sx, py + sg * sy, pz + sg * sz2, r, 1.0)
        k += 1
    }
    return n
}

@compile
@fast_math
fn _n_plane_cylinder(out: list[float], o: int, cap: int, margin: float, xp: list[float], xm: list[float], sz: list[float], g1: int, g2: int) -> int {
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
    n = _n_put(out, o, n, cap, d1, px + vx + ax - nx * d1 * 0.5, py + vy + ay - ny * d1 * 0.5, pz + vz + az - nz * d1 * 0.5, nx, ny, nz)
    let d2 = dist0 - prjaxis + prjvec
    if d2 <= margin {
        n = _n_put(out, o, n, cap, d2, px + vx - ax - nx * d2 * 0.5, py + vy - ay - ny * d2 * 0.5, pz + vz - az - nz * d2 * 0.5, nx, ny, nz)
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
@fast_math
fn _n_plane_box(out: list[float], o: int, cap: int, margin: float, xp: list[float], xm: list[float], sz: list[float], g1: int, g2: int) -> int {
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
        let vx = if (i & 1) != 0 { sz[3 * g2] } else { -sz[3 * g2] }
        let vy = if (i & 2) != 0 { sz[3 * g2 + 1] } else { -sz[3 * g2 + 1] }
        let vz = if (i & 4) != 0 { sz[3 * g2 + 2] } else { -sz[3 * g2 + 2] }
        let cx = xm[m] * vx + xm[m + 1] * vy + xm[m + 2] * vz
        let cy = xm[m + 3] * vx + xm[m + 4] * vy + xm[m + 5] * vz
        let cz = xm[m + 6] * vx + xm[m + 7] * vy + xm[m + 8] * vz
        let ldist = nx * cx + ny * cy + nz * cz
        if dist + ldist > margin or ldist > 0.0 { continue }
        let d = dist + ldist
        n = _n_put(out, o, n, cap, d, cx + px - nx * d / 2.0, cy + py - ny * d / 2.0, cz + pz - nz * d / 2.0, nx, ny, nz)
        if n >= 4 { return n }
    }
    return n
}

@compile
@fast_math
fn _n_sphere_cylinder(out: list[float], o: int, cap: int, margin: float, xp: list[float], xm: list[float], sz: list[float], g1: int, g2: int) -> int {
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
        return _n_sphere_sphere(out, o, 0, cap, margin, sx, sy, szz, r1, apx + cx, apy + cy, apz + cz, radius, a1x, a1y, a1z, ax, ay, az)
    }
    if capc {
        if x > 0.0 {
            return _n_plane_sphere(out, o, 0, cap, margin, ax, ay, az, cx + ax * height, cy + ay * height, cz + az * height, sx, sy, szz, r1, -1.0)
        }
        return _n_plane_sphere(out, o, 0, cap, margin, -ax, -ay, -az, cx - ax * height, cy - ay * height, cz - az * height, sx, sy, szz, r1, -1.0)
    }
    let scl = radius / sqrt(pp_sqr)
    ppx *= scl
    ppy *= scl
    ppz *= scl
    let hh = if x > 0.0 { height } else { -height }
    return _n_sphere_sphere(out, o, 0, cap, margin, sx, sy, szz, r1, ax * hh + ppx + cx, ay * hh + ppy + cy, az * hh + ppz + cz, 0.0, a1x, a1y, a1z, ax, ay, az)
}

@compile
@fast_math
fn _n_capsule_capsule(out: list[float], o: int, cap: int, margin: float, xp: list[float], xm: list[float], sz: list[float], g1: int, g2: int, w: list[float]) -> int {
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
@fast_math
fn _n_sphere_box(out: list[float], o: int, n: int, cap: int, margin: float, sx: float, sy: float, szz: float, r: float, xp: list[float], xm: list[float], sz: list[float], gb: int, w: list[float], cb: int) -> int {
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
            let sgn = if (i % 2) != 0 { 1.0 } else { -1.0 }
            let v = fabs(sgn * sz[3 * gb + i // 2] - w[cb + i // 2])
            if closest > v {
                closest = v
                kk = i
            }
        }
        let e = if (kk % 2) != 0 { -1.0 } else { 1.0 }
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
@fast_math
fn _n_capsule_box(out: list[float], o: int, cap: int, margin: float, xp: list[float], xm: list[float], sz: list[float], g1: int, g2: int, w: list[float]) -> int {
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
            if (i & (1 << j)) != 0 { continue }
            w[T1] = if (i & 1) != 0 { w[S] } else { -w[S] }
            w[T1 + 1] = if (i & 2) != 0 { w[S + 1] } else { -w[S + 1] }
            w[T1 + 2] = if (i & 4) != 0 { w[S + 2] } else { -w[S + 2] }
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
        c1 = c1 & (7 - (1 << cledge))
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
            if (c1 & (1 << ax2)) != 0 {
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
            if ((axisdir & (1 << ax)) != 0) == ((c1 & (1 << ax2)) != 0) { e2 = 1.0 - bestboxpos }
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
@fast_math
fn _n_clip_half(w: list[float], src: int, dst: int, dv: int, nin: int, coord: int, sign: float, limit: float) -> int {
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
        if ((dp < 0.0 and dq > 0.0) or (dp > 0.0 and dq < 0.0)) and nout < 12 {
            let t = dp / (dp - dq)
            for c in 0..3 { w[dst + 3 * nout + c] = w[src + 3 * k + c] + t * (w[src + 3 * k1 + c] - w[src + 3 * k + c]) }
            nout += 1
        }
    }
    return nout
}

@compile
@fast_math
fn _n_box_box(out: list[float], o: int, cap: int, margin: float, xp: list[float], xm: list[float], sz: list[float], g1: int, g2: int, w: list[float]) -> int {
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
            let v = xm[m1 + i] * xm[m2 + j] + xm[m1 + 3 + i] * xm[m2 + 3 + j] + xm[m1 + 6 + i] * xm[m2 + 6 + j]
            w[ROT + 3 * i + j] = v
            w[RABS + 3 * i + j] = fabs(v)
        }
    }
    let septol = margin + 1e-13 * (w[S1] + w[S1 + 1] + w[S1 + 2] + w[S2] + w[S2 + 1] + w[S2 + 2])
    var sep_best = -_N_MAXVAL
    var code = -1
    for i in 0..3 {
        let radius2 = w[RABS + 3 * i] * w[S2] + w[RABS + 3 * i + 1] * w[S2 + 1] + w[RABS + 3 * i + 2] * w[S2 + 2]
        let sep = fabs(w[P21 + i]) - w[S1 + i] - radius2
        if sep > septol { return 0 }
        if sep > sep_best {
            sep_best = sep
            code = i
        }
    }
    for j in 0..3 {
        let radius1 = w[RABS + j] * w[S1] + w[RABS + 3 + j] * w[S1 + 1] + w[RABS + 6 + j] * w[S1 + 2]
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
            face_dot = fabs(w[AX] * w[ROT + f] + w[AX + 1] * w[ROT + 3 + f] + w[AX + 2] * w[ROT + 6 + f])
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
        for c in 0..3 { w[A2 + c] = w[AX] * w[ROT + c] + w[AX + 1] * w[ROT + 3 + c] + w[AX + 2] * w[ROT + 6 + c] }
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
                for k in 0..3 { w[C2 + k] = w[ROT + 3 * k] * w[CC] + w[ROT + 3 * k + 1] * w[CC + 1] + w[ROT + 3 * k + 2] * w[CC + 2] + w[P21 + k] }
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
        let dist = (w[W2] - w[W1]) * w[AX] + (w[W2 + 1] - w[W1 + 1]) * w[AX + 1] + (w[W2 + 2] - w[W1 + 2]) * w[AX + 2]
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
        for c in 0..3 { w[RINC + 3 * r + c] = if ref1 { w[ROT + 3 * r + c] } else { w[ROT + 3 * c + r] } }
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
        let px = xm[mr] * w[POSC] + xm[mr + 1] * w[POSC + 1] + xm[mr + 2] * w[POSC + 2] + xp[3 * gref]
        let py = xm[mr + 3] * w[POSC] + xm[mr + 4] * w[POSC + 1] + xm[mr + 5] * w[POSC + 2] + xp[3 * gref + 1]
        let pz = xm[mr + 6] * w[POSC] + xm[mr + 7] * w[POSC + 1] + xm[mr + 8] * w[POSC + 2] + xp[3 * gref + 2]
        n = _n_put(out, o, n, cap, w[ACC + 3 * k + 2], px, py, pz, nx, ny, nz)
    }
    return n
}

@compile
@fast_math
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
@fast_math
fn _n_area4(vert: list[float], va: int, iw: list[int], b: int, a: int, bb: int, c: int, d: int) -> float {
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
@fast_math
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
@fast_math
fn _n_tri_normal(vert: list[float], va: int, face: list[int], f: int, w: list[float], b: int) -> void {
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
@fast_math
fn _n_in_poly(iw: list[int], b: int, np: int, v: int) -> bool {
    for q in 0..np {
        if iw[b + q] == v { return true }
    }
    return false
}

@compile
@fast_math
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
    var n = _n_put(out, o, 0, cap, dist, vx - 0.5 * dist * nx, vy - 0.5 * dist * ny, vz - 0.5 * dist * nz, nx, ny, nz)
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
            _n_tri_normal(vert, va, face, f, w, 0)
            if w[0] * w[3] + w[1] * w[4] + w[2] * w[5] < 1.0 - 5e-5 { continue }
            var shared = false
            var missing = false
            for k in 0..3 {
                if _n_in_poly(iw, PV, np, face[3 * f + k]) { shared = true } else { missing = true }
            }
            if shared and missing {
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
        let py = xm[m + 3] * vert[p] + xm[m + 4] * vert[p + 1] + xm[m + 5] * vert[p + 2] + xp[3 * g2 + 1]
        let pz = xm[m + 6] * vert[p] + xm[m + 7] * vert[p + 1] + xm[m + 8] * vert[p + 2] + xp[3 * g2 + 2]
        let vd = nx * (px - xp[3 * g1]) + ny * (py - xp[3 * g1 + 1]) + nz * (pz - xp[3 * g1 + 2])
        if vd > margin or nx * (px - xp[3 * g2]) + ny * (py - xp[3 * g2 + 1]) + nz * (pz - xp[3 * g2 + 2]) > 0.0 { continue }
        n = _n_put(out, o, n, cap, vd, px - 0.5 * vd * nx, py - 0.5 * vd * ny, pz - 0.5 * vd * nz, nx, ny, nz)
    }
    return n
}

#: Contacts between geoms `g1` and `g2` (geom_type[g1] <= geom_type[g2]) within `margin` (the pair margin,
#: geom_margin[g1] + geom_margin[g2] as MuJoCo sums them), written to out[o + 7k] as (dist, pos xyz, normal
#: xyz from g1 to g2), at most `cap`; returns the count. `scratch`/`iscratch` hold SCRATCH_F/SCRATCH_I
#: entries; `bvh_*` come from `trimesh_bvh`.
@compile
@fast_math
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
    if t1 == 0 {
        if t2 == 2 {
            let nx = xm[9 * g1 + 2]
            let ny = xm[9 * g1 + 5]
            let nz = xm[9 * g1 + 8]
            return _n_plane_sphere(out, o, 0, cap, margin, nx, ny, nz, xp[3 * g1], xp[3 * g1 + 1], xp[3 * g1 + 2], xp[3 * g2], xp[3 * g2 + 1], xp[3 * g2 + 2], sz[3 * g2], 1.0)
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
            let x = _n_clip(ax * (xp[3 * g1] - xp[3 * g2]) + ay * (xp[3 * g1 + 1] - xp[3 * g2 + 1]) + az * (xp[3 * g1 + 2] - xp[3 * g2 + 2]), -h, h)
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
            return _n_sphere_box(out, o, 0, cap, margin, xp[3 * g1], xp[3 * g1 + 1], xp[3 * g1 + 2], sz[3 * g1], xp, xm, sz, g2, scratch, 0)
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
