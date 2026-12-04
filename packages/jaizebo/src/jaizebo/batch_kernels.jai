#: `@kernel`s for batched x500 worlds, one thread per world: `physics.step` in float32 (the same code on the CPU and
#: the GPU gives the same bits), body poses written world-major, and seeded per-world resets.
import std.math as math
from std.gpu import array, kernel, tid
from std.linalg import float32, u32, vec3, quat, transform

#: Per-world randomized values in `wp`: mass scale and wind (ENU m/s).
pub const W_MASS: int = 0
pub const W_WIND: int = 1
pub const W_SIZE: int = 4

const TWO_PI: float = 6.283185307179586

fn _hash(x: int) -> int {
    var h = x & 4294967295
    h = (h ^ h >> 16) * 73244475 & 4294967295
    h = (h ^ h >> 16) * 73244475 & 4294967295
    return h ^ h >> 16
}

fn _uniform(seed: int, k: int) -> float {
    return float(_hash(seed * 4 + k + 1) & 16777215) / 16777216.0
}

#: Advance every world `nsteps` steps of `p[5]` seconds with rotor commands `cmd` (rad/s, 4 per world), then write
#: the base and rotor poses (env frame) into `poses` (5 per world) from the rotor locals `local` (pos, quat wxyz,
#: axis per rotor) and keep rotor spin angles in `angle`.
@kernel
pub fn x500_step(
    state: array[float32],
    cmd: array[float32],
    p: array[float32],
    wp: array[float32],
    angle: array[float32],
    local: array[float32],
    poses: array[transform],
    ns: int,
    nsteps: int,
    com: float
) {
    let w = tid()
    let o = ns * w
    let dt = p[5]
    let mass = p[0] * wp[W_SIZE * w + W_MASS]
    let ixx = p[1]
    let iyy = p[2]
    let izz = p[3]
    let g = p[4]
    let windx = wp[W_SIZE * w + W_WIND]
    let windy = wp[W_SIZE * w + W_WIND + 1]
    let windz = wp[W_SIZE * w + W_WIND + 2]
    for _k in 0..nsteps {
        let px = state[o]
        let py = state[o + 1]
        let pz = state[o + 2]
        let vx = state[o + 3]
        let vy = state[o + 4]
        let vz = state[o + 5]
        let qw = state[o + 6]
        let qx = state[o + 7]
        let qy = state[o + 8]
        let qz = state[o + 9]
        let wx = state[o + 10]
        let wy = state[o + 11]
        let wz = state[o + 12]
        let r00 = 1.0 - 2.0 * (qy * qy + qz * qz)
        let r01 = 2.0 * (qx * qy - qw * qz)
        let r02 = 2.0 * (qx * qz + qw * qy)
        let r10 = 2.0 * (qx * qy + qw * qz)
        let r11 = 1.0 - 2.0 * (qx * qx + qz * qz)
        let r12 = 2.0 * (qy * qz - qw * qx)
        let r20 = 2.0 * (qx * qz - qw * qy)
        let r21 = 2.0 * (qy * qz + qw * qx)
        let r22 = 1.0 - 2.0 * (qx * qx + qy * qy)
        let ax = vx - windx
        let ay = vy - windy
        let az = vz - windz
        var thrust_sum = 0.0
        var tbx = 0.0
        var tby = 0.0
        var tbz = 0.0
        var fwx = 0.0
        var fwy = 0.0
        var fwz = 0.0
        var twx = 0.0
        var twy = 0.0
        var twz = 0.0
        var h = 0.0
        for i in 0..4 {
            let po = 20 + 4 * i
            let rx = p[po]
            let ry = p[po + 1]
            let rz = p[po + 2]
            let dir = p[po + 3]
            let prev = state[o + 13 + i]
            let thrust = p[6] * prev * prev
            thrust_sum += thrust
            tbx += ry * thrust
            tby -= rx * thrust
            tbz -= dir * thrust * p[7]
            let cx = wy * rz - wz * ry
            let cy = wz * rx - wx * rz
            let cz = wx * ry - wy * rx
            let vrx = ax + r00 * cx + r01 * cy + r02 * cz
            let vry = ay + r10 * cx + r11 * cy + r12 * cz
            let vrz = az + r20 * cx + r21 * cy + r22 * cz
            let along = vrx * r02 + vry * r12 + vrz * r22
            let perpx = vrx - r02 * along
            let perpy = vry - r12 * along
            let perpz = vrz - r22 * along
            let kd = -prev * p[8]
            let kr = -prev * p[9]
            let dx = perpx * kd
            let dy = perpy * kd
            let dz = perpz * kd
            let wrx = r00 * rx + r01 * ry + r02 * rz
            let wry = r10 * rx + r11 * ry + r12 * rz
            let wrz = r20 * rx + r21 * ry + r22 * rz
            fwx += dx
            fwy += dy
            fwz += dz
            twx += wry * dz - wrz * dy + perpx * kr
            twy += wrz * dx - wrx * dz + perpy * kr
            twz += wrx * dy - wry * dx + perpz * kr
            let target = min(cmd[4 * w + i], p[12])
            let alpha = if target > prev { p[10] } else { p[11] }
            let next = alpha * prev + (1.0 - alpha) * target
            tbz -= dir * p[14] * (next - prev) / (p[13] * dt)
            h += dir * p[14] * next / p[13]
            state[o + 13 + i] = next
            var spin = angle[4 * w + i] + dir * next / p[13] * dt
            if spin >= TWO_PI {
                spin -= TWO_PI
            } elif spin < 0.0 {
                spin += TWO_PI
            }
            angle[4 * w + i] = spin
        }
        tbx += r00 * twx + r10 * twy + r20 * twz
        tby += r01 * twx + r11 * twy + r21 * twz
        tbz += r02 * twx + r12 * twy + r22 * twz
        let fx = r02 * thrust_sum + fwx
        let fy = r12 * thrust_sum + fwy
        let fz = r22 * thrust_sum + fwz - mass * g
        var nvx = vx + dt * fx / mass
        var nvy = vy + dt * fy / mass
        var nvz = vz + dt * fz / mass
        let lx = ixx * wx
        let ly = iyy * wy
        let lz = izz * wz + h
        var nwx = wx + dt * (tbx - (wy * lz - wz * ly)) / ixx
        var nwy = wy + dt * (tby - (wz * lx - wx * lz)) / iyy
        var nwz = wz + dt * (tbz - (wx * ly - wy * lx)) / izz
        var active = 0
        for j in 0..4 {
            let cx = p[40 + 3 * j]
            let cy = p[41 + 3 * j]
            let cz = p[42 + 3 * j]
            let depth = -(pz + r20 * cx + r21 * cy + r22 * cz)
            if depth <= 0.0 {
                state[o + 24 + j] = 0.0
                state[o + 28 + j] = 0.0
                state[o + 32 + j] = 0.0
            } else {
                active += 1
                let qx_w = state[o + 28 + j]
                let qy_w = state[o + 32 + j]
                let qz_w = state[o + 24 + j]
                let bx = r00 * qx_w + r10 * qy_w + r20 * qz_w
                let by = r01 * qx_w + r11 * qy_w + r21 * qz_w
                let bz = r02 * qx_w + r12 * qy_w + r22 * qz_w
                nvx += qx_w / mass
                nvy += qy_w / mass
                nvz += qz_w / mass
                nwx += (cy * bz - cz * by) / ixx
                nwy += (cz * bx - cx * bz) / iyy
                nwz += (cx * by - cy * bx) / izz
            }
        }
        for _it in 0..24 {
            for j in 0..4 {
                let cx = p[40 + 3 * j]
                let cy = p[41 + 3 * j]
                let cz = p[42 + 3 * j]
                let depth = -(pz + r20 * cx + r21 * cy + r22 * cz)
                let on = depth > 0.0
                let bvx = nwy * cz - nwz * cy
                let bvy = nwz * cx - nwx * cz
                let bvz = nwx * cy - nwy * cx
                let ux = nvx + r00 * bvx + r01 * bvy + r02 * bvz
                let uy = nvy + r10 * bvx + r11 * bvy + r12 * bvz
                let uz = nvz + r20 * bvx + r21 * bvy + r22 * bvz
                for axis in 0..3 {
                    let dbx = if axis == 0 { r00 } elif axis == 1 { r10 } else { r20 }
                    let dby = if axis == 0 { r01 } elif axis == 1 { r11 } else { r21 }
                    let dbz = if axis == 0 { r02 } elif axis == 1 { r12 } else { r22 }
                    let mx = cy * dbz - cz * dby
                    let my = cz * dbx - cx * dbz
                    let mz = cx * dby - cy * dbx
                    let k = 1.0 / mass + mx * mx / ixx + my * my / iyy + mz * mz / izz
                    var lam = 0.0
                    if axis == 2 {
                        let bias = min(p[17] * depth / dt, p[18])
                        let old = state[o + 24 + j]
                        let now = if on { max(old + (bias - uz) / k, 0.0) } else { old }
                        state[o + 24 + j] = now
                        lam = now - old
                    } else {
                        let limit = p[16] * state[o + 24 + j]
                        let u = if axis == 0 { ux } else { uy }
                        let slot = if axis == 0 { o + 28 + j } else { o + 32 + j }
                        let old = state[slot]
                        let now = if on { min(max(old - u / k, -limit), limit) } else { old }
                        state[slot] = now
                        lam = now - old
                    }
                    if axis == 0 {
                        nvx += lam / mass
                    } elif axis == 1 {
                        nvy += lam / mass
                    } else {
                        nvz += lam / mass
                    }
                    nwx += lam * mx / ixx
                    nwy += lam * my / iyy
                    nwz += lam * mz / izz
                }
            }
        }
        state[o] = px + dt * nvx
        state[o + 1] = py + dt * nvy
        state[o + 2] = pz + dt * nvz
        let hx = 0.5 * dt * nwx
        let hy = 0.5 * dt * nwy
        let hz = 0.5 * dt * nwz
        let half2 = hx * hx + hy * hy + hz * hz
        let c = 1.0 - half2 / 2.0 + half2 * half2 / 24.0
        let sn = 1.0 - half2 / 6.0 + half2 * half2 / 120.0
        let dx = hx * sn
        let dy = hy * sn
        let dz = hz * sn
        let nqw = qw * c - qx * dx - qy * dy - qz * dz
        let nqx = qw * dx + qx * c + qy * dz - qz * dy
        let nqy = qw * dy - qx * dz + qy * c + qz * dx
        let nqz = qw * dz + qx * dy - qy * dx + qz * c
        let inv = 1.0 / math.sqrt(nqw * nqw + nqx * nqx + nqy * nqy + nqz * nqz)
        state[o + 6] = nqw * inv
        state[o + 7] = nqx * inv
        state[o + 8] = nqy * inv
        state[o + 9] = nqz * inv
        state[o + 3] = nvx
        state[o + 4] = nvy
        state[o + 5] = nvz
        state[o + 10] = nwx
        state[o + 11] = nwy
        state[o + 12] = nwz
        state[o + 20] = (nvx - vx) / dt
        state[o + 21] = (nvy - vy) / dt
        state[o + 22] = (nvz - vz) / dt
        state[o + 23] = float(active)
        let e00 = 1.0 - 2.0 * (nqy * nqy + nqz * nqz) * inv * inv
        let e01 = 2.0 * (nqx * nqy - nqw * nqz) * inv * inv
        let e02 = 2.0 * (nqx * nqz + nqw * nqy) * inv * inv
        let e10 = 2.0 * (nqx * nqy + nqw * nqz) * inv * inv
        let e11 = 1.0 - 2.0 * (nqx * nqx + nqz * nqz) * inv * inv
        let e12 = 2.0 * (nqy * nqz - nqw * nqx) * inv * inv
        let e20 = 2.0 * (nqx * nqz - nqw * nqy) * inv * inv
        let e21 = 2.0 * (nqy * nqz + nqw * nqx) * inv * inv
        let e22 = 1.0 - 2.0 * (nqx * nqx + nqy * nqy) * inv * inv
        let awx = state[o + 20]
        let awy = state[o + 21]
        let awz = state[o + 22]
        let oz = p[15]
        let alx = (nwx - wx) / dt
        let aly = (nwy - wy) / dt
        state[o + 17] = e00 * awx + e10 * awy + e20 * awz + aly * oz + nwx * nwz * oz + e20 * g
        state[o + 18] = e01 * awx + e11 * awy + e21 * awz - alx * oz + nwy * nwz * oz + e21 * g
        state[o + 19] = e02 * awx + e12 * awy + e22 * awz - (nwx * nwx + nwy * nwy) * oz + e22 * g
    }
    let qw = state[o + 6]
    let qx = state[o + 7]
    let qy = state[o + 8]
    let qz = state[o + 9]
    let c = com
    let bx = state[o] - 2.0 * (qx * qz + qw * qy) * c
    let by = state[o + 1] - 2.0 * (qy * qz - qw * qx) * c
    let bz = state[o + 2] - (1.0 - 2.0 * (qx * qx + qy * qy)) * c
    poses[5 * w] = transform(quat(qx, qy, qz, qw), vec3(bx, by, bz))
    for i in 0..4 {
        let l = 10 * i
        let half = 0.5 * angle[4 * w + i]
        let s = math.sin(half)
        let jw = math.cos(half)
        let jx = local[l + 7] * s
        let jy = local[l + 8] * s
        let jz = local[l + 9] * s
        let lw = local[l + 3]
        let lx = local[l + 4]
        let ly = local[l + 5]
        let lz = local[l + 6]
        let mw = lw * jw - lx * jx - ly * jy - lz * jz
        let mx = lw * jx + lx * jw + ly * jz - lz * jy
        let my = lw * jy - lx * jz + ly * jw + lz * jx
        let mz = lw * jz + lx * jy - ly * jx + lz * jw
        let fw = qw * mw - qx * mx - qy * my - qz * mz
        let fx = qw * mx + qx * mw + qy * mz - qz * my
        let fy = qw * my - qx * mz + qy * mw + qz * mx
        let fz = qw * mz + qx * my - qy * mx + qz * mw
        let tx = local[l]
        let ty = local[l + 1]
        let tz = local[l + 2]
        let ox = (1.0 - 2.0 * (qy * qy + qz * qz)) * tx +
            2.0 * (qx * qy - qw * qz) * ty +
            2.0 * (qx * qz + qw * qy) * tz
        let oy = 2.0 * (qx * qy + qw * qz) * tx +
            (1.0 - 2.0 * (qx * qx + qz * qz)) * ty +
            2.0 * (qy * qz - qw * qx) * tz
        let oz = 2.0 * (qx * qz - qw * qy) * tx +
            2.0 * (qy * qz + qw * qx) * ty +
            (1.0 - 2.0 * (qx * qx + qy * qy)) * tz
        poses[5 * w + 1 + i] = transform(quat(fx, fy, fz, fw), vec3(bx + ox, by + oy, bz + oz))
    }
}

#: Reset every world whose `mask` entry is nonzero to rest on the ground, then clear the mask: yaw uniform within
#: `yaw_range`, position within `xy_range` of the env origin, mass scaled by `1 + mass_range * u` and a wind of up to
#: `wind_range` m/s, each `u` in [-1, 1) drawn from the world's `seeds` entry (the same seed gives the same world).
@kernel
pub fn x500_reset(
    state: array[float32],
    cmd: array[float32],
    wp: array[float32],
    angle: array[float32],
    mask: array[u32],
    seeds: array[u32],
    ns: int,
    z0: float,
    idle: float,
    yaw_range: float,
    xy_range: float,
    mass_range: float,
    wind_range: float
) {
    let w = tid()
    if mask[w] == 0 { return }
    let seed = int(seeds[w])
    let o = ns * w
    for k in 0..ns { state[o + k] = 0.0 }
    let yaw = yaw_range * (2.0 * _uniform(seed, 0) - 1.0)
    state[o] = xy_range * (2.0 * _uniform(seed, 1) - 1.0)
    state[o + 1] = xy_range * (2.0 * _uniform(seed, 2) - 1.0)
    state[o + 2] = z0
    state[o + 6] = math.cos(0.5 * yaw)
    state[o + 9] = math.sin(0.5 * yaw)
    state[o + 19] = 9.8
    wp[W_SIZE * w + W_MASS] = 1.0 + mass_range * (2.0 * _uniform(seed, 3) - 1.0)
    wp[W_SIZE * w + W_WIND] = wind_range * (2.0 * _uniform(seed, 4) - 1.0)
    wp[W_SIZE * w + W_WIND + 1] = wind_range * (2.0 * _uniform(seed, 5) - 1.0)
    wp[W_SIZE * w + W_WIND + 2] = 0.0
    for i in 0..4 {
        cmd[4 * w + i] = idle
        angle[4 * w + i] = 0.0
    }
    mask[w] = 0
}
