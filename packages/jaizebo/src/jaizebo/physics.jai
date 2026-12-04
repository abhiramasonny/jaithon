#: One 4 ms step of the x500: Gazebo's MulticopterMotorModel per rotor, rigid-body dynamics integrated
#: semi-implicitly as DART does, and ground contact by sequential impulses with Coulomb friction.
from std.linalg import vec3, mat33, cross, float32
import std.math as math
import .x500 as x500

pub const S_POS: int = 0
pub const S_VEL: int = 3
pub const S_QUAT: int = 6
pub const S_OMEGA: int = 10
pub const S_ROTOR: int = 13
pub const S_SPECIFIC: int = 17
pub const S_ACCEL: int = 20
pub const S_CONTACTS: int = 23
pub const S_IMPULSE: int = 24
pub const S_SIZE: int = 36

#: A state vector at rest, `base_link` origin at `(x, y, z)` (ENU), level, facing east.
pub fn initial_state(x: float = 0.0, y: float = 0.0, z: float = x500.SPAWN_Z) -> list[float] {
    let s: list[float] = [0.0] * S_SIZE
    s[S_POS] = x
    s[S_POS + 1] = y
    s[S_POS + 2] = z + x500.com_height()
    s[S_QUAT] = 1.0
    s[S_SPECIFIC + 2] = x500.GRAVITY
    return s
}

fn _rotor_wrench(
    rot: mat33,
    v: vec3,
    w: vec3,
    r: vec3,
    speed: float32,
    cd: float32,
    cr: float32
) -> mat33 {
    let vr = v + rot * cross(w, r)
    let axis = vec3(rot.r0.z, rot.r1.z, rot.r2.z)
    let perp = vr - axis * vr.dot(axis)
    let drag = perp * (-speed * cd)
    let rolling = perp * (-speed * cr)
    return mat33(drag, cross(rot * r, drag) + rolling, vec3())
}

#: Advance state `s` by one step of `p[P_DT]` with rotor speed commands `cmd` (rad/s). Rotor drag and rolling
#: moment see the rotor's velocity relative to the wind `p[P_WIND:P_WIND + 3]` (ENU), as gz's motor model does.
@compile
pub fn step(s: list[float], p: list[float], cmd: list[float]) -> void {
    let dt = p[5]
    let mass = p[0]
    let ixx = p[1]
    let iyy = p[2]
    let izz = p[3]
    let g = p[4]
    let px = s[0]
    let py = s[1]
    let pz = s[2]
    let vx = s[3]
    let vy = s[4]
    let vz = s[5]
    let qw = s[6]
    let qx = s[7]
    let qy = s[8]
    let qz = s[9]
    let wx = s[10]
    let wy = s[11]
    let wz = s[12]
    let r00 = 1.0 - 2.0 * (qy * qy + qz * qz)
    let r01 = 2.0 * (qx * qy - qw * qz)
    let r02 = 2.0 * (qx * qz + qw * qy)
    let r10 = 2.0 * (qx * qy + qw * qz)
    let r11 = 1.0 - 2.0 * (qx * qx + qz * qz)
    let r12 = 2.0 * (qy * qz - qw * qx)
    let r20 = 2.0 * (qx * qz - qw * qy)
    let r21 = 2.0 * (qy * qz + qw * qx)
    let r22 = 1.0 - 2.0 * (qx * qx + qy * qy)
    let rot = mat33(vec3(r00, r01, r02), vec3(r10, r11, r12), vec3(r20, r21, r22))
    let air = vec3(vx - p[52], vy - p[53], vz - p[54])
    let omega = vec3(wx, wy, wz)
    var thrust_sum = 0.0
    var tbx = 0.0
    var tby = 0.0
    var tbz = 0.0
    var fwx = 0.0
    var fwy = 0.0
    var twx = 0.0
    var twy = 0.0
    var twz = 0.0
    var fwz = 0.0
    var h = 0.0
    for i in 0..4 {
        let o = 20 + 4 * i
        let rx = p[o]
        let ry = p[o + 1]
        let dir = p[o + 3]
        let prev = s[13 + i]
        let thrust = p[6] * prev * prev
        thrust_sum += thrust
        tbx += ry * thrust
        tby -= rx * thrust
        tbz -= dir * thrust * p[7]
        let wrench = _rotor_wrench(rot, air, omega, vec3(rx, ry, p[o + 2]), prev, p[8], p[9])
        fwx += float(wrench.r0.x)
        fwy += float(wrench.r0.y)
        fwz += float(wrench.r0.z)
        twx += float(wrench.r1.x)
        twy += float(wrench.r1.y)
        twz += float(wrench.r1.z)
        let target = min(cmd[i], p[12])
        let alpha = if target > prev { p[10] } else { p[11] }
        let next = alpha * prev + (1.0 - alpha) * target
        tbz -= dir * p[14] * (next - prev) / (p[13] * dt)
        h += dir * p[14] * next / p[13]
        s[13 + i] = next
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
    let depth0 = -(pz + r20 * p[40] + r21 * p[41] + r22 * p[42])
    let depth1 = -(pz + r20 * p[43] + r21 * p[44] + r22 * p[45])
    let depth2 = -(pz + r20 * p[46] + r21 * p[47] + r22 * p[48])
    let depth3 = -(pz + r20 * p[49] + r21 * p[50] + r22 * p[51])
    if depth0 <= 0.0 and depth1 <= 0.0 and depth2 <= 0.0 and depth3 <= 0.0 {
        for j in 0..12 { s[24 + j] = 0.0 }
    } else {
        for j in 0..4 {
            let depth = if j == 0 {
                depth0
            } elif j == 1 {
                depth1
            } elif j == 2 {
                depth2
            } else {
                depth3
            }
            if depth <= 0.0 {
                s[24 + j] = 0.0
                s[28 + j] = 0.0
                s[32 + j] = 0.0
                continue
            }
            active += 1
            let qx_w = s[28 + j]
            let qy_w = s[32 + j]
            let qz_w = s[24 + j]
            let cx = p[40 + 3 * j]
            let cy = p[41 + 3 * j]
            let cz = p[42 + 3 * j]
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
        for _it in 0..24 {
            for j in 0..4 {
                let depth = if j == 0 {
                    depth0
                } elif j == 1 {
                    depth1
                } elif j == 2 {
                    depth2
                } else {
                    depth3
                }
                if depth <= 0.0 { continue }
                let cx = p[40 + 3 * j]
                let cy = p[41 + 3 * j]
                let cz = p[42 + 3 * j]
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
                    let ax = cy * dbz - cz * dby
                    let ay = cz * dbx - cx * dbz
                    let az = cx * dby - cy * dbx
                    let k = 1.0 / mass + ax * ax / ixx + ay * ay / iyy + az * az / izz
                    var lam = 0.0
                    if axis == 2 {
                        let bias = min(p[17] * depth / dt, p[18])
                        let old = s[24 + j]
                        s[24 + j] = max(old + (bias - uz) / k, 0.0)
                        lam = s[24 + j] - old
                    } else {
                        let limit = p[16] * s[24 + j]
                        let u = if axis == 0 { ux } else { uy }
                        let old = if axis == 0 { s[28 + j] } else { s[32 + j] }
                        let now = min(max(old - u / k, -limit), limit)
                        if axis == 0 { s[28 + j] = now } else { s[32 + j] = now }
                        lam = now - old
                    }
                    if axis == 0 {
                        nvx += lam / mass
                    } elif axis == 1 {
                        nvy += lam / mass
                    } else {
                        nvz += lam / mass
                    }
                    nwx += lam * ax / ixx
                    nwy += lam * ay / iyy
                    nwz += lam * az / izz
                }
            }
        }
    }
    s[0] = px + dt * nvx
    s[1] = py + dt * nvy
    s[2] = pz + dt * nvz
    let hx = 0.5 * dt * nwx
    let hy = 0.5 * dt * nwy
    let hz = 0.5 * dt * nwz
    let half2 = hx * hx + hy * hy + hz * hz
    let c = 1.0 - half2 / 2.0 + half2 * half2 / 24.0
    let sn = 1.0 - half2 / 6.0 + half2 * half2 / 120.0
    let dx = hx * sn
    let dy = hy * sn
    let dz = hz * sn
    var nqw = qw * c - qx * dx - qy * dy - qz * dz
    var nqx = qw * dx + qx * c + qy * dz - qz * dy
    var nqy = qw * dy - qx * dz + qy * c + qz * dx
    var nqz = qw * dz + qx * dy - qy * dx + qz * c
    let inv = 1.0 / math.sqrt(nqw * nqw + nqx * nqx + nqy * nqy + nqz * nqz)
    nqw *= inv
    nqx *= inv
    nqy *= inv
    nqz *= inv
    s[6] = nqw
    s[7] = nqx
    s[8] = nqy
    s[9] = nqz
    s[3] = nvx
    s[4] = nvy
    s[5] = nvz
    s[10] = nwx
    s[11] = nwy
    s[12] = nwz
    let awx = (nvx - vx) / dt
    let awy = (nvy - vy) / dt
    let awz = (nvz - vz) / dt
    s[20] = awx
    s[21] = awy
    s[22] = awz
    s[23] = float(active)
    let e00 = 1.0 - 2.0 * (nqy * nqy + nqz * nqz)
    let e01 = 2.0 * (nqx * nqy - nqw * nqz)
    let e02 = 2.0 * (nqx * nqz + nqw * nqy)
    let e10 = 2.0 * (nqx * nqy + nqw * nqz)
    let e11 = 1.0 - 2.0 * (nqx * nqx + nqz * nqz)
    let e12 = 2.0 * (nqy * nqz - nqw * nqx)
    let e20 = 2.0 * (nqx * nqz - nqw * nqy)
    let e21 = 2.0 * (nqy * nqz + nqw * nqx)
    let e22 = 1.0 - 2.0 * (nqx * nqx + nqy * nqy)
    let oz = p[15]
    let alx = (nwx - wx) / dt
    let aly = (nwy - wy) / dt
    s[17] = e00 * awx + e10 * awy + e20 * awz + aly * oz + nwx * nwz * oz + e20 * g
    s[18] = e01 * awx + e11 * awy + e21 * awz - alx * oz + nwy * nwz * oz + e21 * g
    s[19] = e02 * awx + e12 * awy + e22 * awz - (nwx * nwx + nwy * nwy) * oz + e22 * g
}

#: Run `n` steps with constant commands.
@compile
pub fn run(s: list[float], p: list[float], cmd: list[float], n: int) -> void {
    for _k in 0..n { step(s, p, cmd) }
}
