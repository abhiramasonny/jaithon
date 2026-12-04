#: One 4 ms step of a PX4 gz aircraft (`airframe.jai`): gz's MulticopterMotorModel per rotor, JointPositionController
#: servos against DART's implicit joint damping and limits, gz's LiftDrag per surface, then the rigid body integrated
#: semi-implicitly as DART does, with wheel and body contacts solved by warm-started sequential impulses.
#: gz-sim systems ported here are Apache-2.0, Copyright Open Source Robotics Foundation (see packages/jaizebo/NOTICE-GZ).
import std.math as math

pub const S_POS: int = 0
pub const S_VEL: int = 3
pub const S_QUAT: int = 6
pub const S_OMEGA: int = 10
pub const S_SPECIFIC: int = 17
pub const S_ACCEL: int = 20
pub const S_CONTACTS: int = 23
pub const S_ROTOR: int = 24
pub const S_SERVO_Q: int = 32
pub const S_SERVO_V: int = 40
pub const S_SERVO_I: int = 48
pub const S_SERVO_E: int = 56
pub const S_SPIN: int = 64
pub const S_WHEEL_IMP: int = 68
pub const S_POINT_IMP: int = 84
pub const S_SIZE: int = 180
#: `cmd[0:8]` rotor speed commands (rad/s), `cmd[8:16]` servo position targets (rad).
pub const C_SERVO: int = 8
pub const C_SIZE: int = 16

#: A state at rest with the `base_link` origin at `(x, y, z)` (ENU), level, facing east, for parameters `p`.
pub fn initial_state(p: list[float], x: float, y: float, z: float) -> list[float] {
    let s: list[float] = [0.0] * S_SIZE
    s[0] = x + p[9]
    s[1] = y + p[10]
    s[2] = z + p[11]
    s[6] = 1.0
    s[19] = p[7]
    return s
}

fn _clamp(x: float, lo: float, hi: float) -> float { return min(max(x, lo), hi) }

#: Advance state `s` by one step with parameters `p` and commands `cmd`; `w` is scratch of at least 64 floats.
@compile
pub fn step(s: list[float], p: list[float], cmd: list[float], w: list[float]) -> void {
    let dt = p[8]
    let mass = p[0]
    let g = p[7]
    let cx = p[9]
    let cy = p[10]
    let cz = p[11]
    let windx = p[20]
    let windy = p[21]
    let windz = p[22]
    let qw = s[6]
    let qx = s[7]
    let qy = s[8]
    let qz = s[9]
    let r00 = 1.0 - 2.0 * (qy * qy + qz * qz)
    let r01 = 2.0 * (qx * qy - qw * qz)
    let r02 = 2.0 * (qx * qz + qw * qy)
    let r10 = 2.0 * (qx * qy + qw * qz)
    let r11 = 1.0 - 2.0 * (qx * qx + qz * qz)
    let r12 = 2.0 * (qy * qz - qw * qx)
    let r20 = 2.0 * (qx * qz - qw * qy)
    let r21 = 2.0 * (qy * qz + qw * qx)
    let r22 = 1.0 - 2.0 * (qx * qx + qy * qy)
    let vx = s[3]
    let vy = s[4]
    let vz = s[5]
    let wbx = s[10]
    let wby = s[11]
    let wbz = s[12]
    let wwx = r00 * wbx + r01 * wby + r02 * wbz
    let wwy = r10 * wbx + r11 * wby + r12 * wbz
    let wwz = r20 * wbx + r21 * wby + r22 * wbz
    let rox = -(r00 * cx + r01 * cy + r02 * cz)
    let roy = -(r10 * cx + r11 * cy + r12 * cz)
    let roz = -(r20 * cx + r21 * cy + r22 * cz)
    var fx = 0.0
    var fy = 0.0
    var fz = -mass * g
    var twx = 0.0
    var twy = 0.0
    var twz = 0.0
    var tbx = 0.0
    var tby = 0.0
    var tbz = 0.0
    var hx = 0.0
    var hy = 0.0
    var hz = 0.0
    let nrot = int(p[12])
    for i in 0..nrot {
        let o = 64 + 24 * i
        let rbx = p[o]
        let rby = p[o + 1]
        let rbz = p[o + 2]
        let abx = p[o + 3]
        let aby = p[o + 4]
        let abz = p[o + 5]
        let dir = p[o + 6]
        let rwx = r00 * rbx + r01 * rby + r02 * rbz
        let rwy = r10 * rbx + r11 * rby + r12 * rbz
        let rwz = r20 * rbx + r21 * rby + r22 * rbz
        let awx = r00 * abx + r01 * aby + r02 * abz
        let awy = r10 * abx + r11 * aby + r12 * abz
        let awz = r20 * abx + r21 * aby + r22 * abz
        let zwx = r00 * p[o + 17] + r01 * p[o + 18] + r02 * p[o + 19]
        let zwy = r10 * p[o + 17] + r11 * p[o + 18] + r12 * p[o + 19]
        let zwz = r20 * p[o + 17] + r21 * p[o + 18] + r22 * p[o + 19]
        let prev = s[24 + i]
        let thrust = p[o + 7] * prev * prev
        let ex = vx + wwy * rwz - wwz * rwy - windx
        let ey = vy + wwz * rwx - wwx * rwz - windy
        let ez = vz + wwx * rwy - wwy * rwx - windz
        let along = ex * awx + ey * awy + ez * awz
        let px = ex - along * awx
        let py = ey - along * awy
        let pz = ez - along * awz
        let kd = -prev * p[o + 9]
        let kr = -prev * p[o + 10]
        let gx = thrust * zwx + kd * px
        let gy = thrust * zwy + kd * py
        let gz = thrust * zwz + kd * pz
        fx += gx
        fy += gy
        fz += gz
        let yaw = -dir * thrust * p[o + 8]
        twx += rwy * gz - rwz * gy + kr * px + yaw * zwx
        twy += rwz * gx - rwx * gz + kr * py + yaw * zwy
        twz += rwx * gy - rwy * gx + kr * pz + yaw * zwz
        let target = min(cmd[i], p[o + 13])
        let alpha = if target > prev { p[o + 11] } else { p[o + 12] }
        let next = alpha * prev + (1.0 - alpha) * target
        let spin = -dir * p[o + 15] * (next - prev) / (p[o + 14] * dt)
        tbx += spin * abx
        tby += spin * aby
        tbz += spin * abz
        let mom = dir * p[o + 15] * next / p[o + 14]
        hx += mom * abx
        hy += mom * aby
        hz += mom * abz
        s[24 + i] = next
    }
    let nsurf = int(p[14])
    for j in 0..nsurf {
        let o = 384 + 24 * j
        let cpx = r00 * p[o] + r01 * p[o + 1] + r02 * p[o + 2]
        let cpy = r10 * p[o] + r11 * p[o + 1] + r12 * p[o + 2]
        let cpz = r20 * p[o] + r21 * p[o + 1] + r22 * p[o + 2]
        let lx = rox + cpx
        let ly = roy + cpy
        let lz = roz + cpz
        let ux = vx + wwy * lz - wwz * ly - windx
        let uy = vy + wwz * lx - wwx * lz - windy
        let uz = vz + wwx * ly - wwy * lx - windz
        let speed = math.sqrt(ux * ux + uy * uy + uz * uz)
        if speed <= 0.01 { continue }
        let fwx = r00 * p[o + 3] + r01 * p[o + 4] + r02 * p[o + 5]
        let fwy = r10 * p[o + 3] + r11 * p[o + 4] + r12 * p[o + 5]
        let fwz = r20 * p[o + 3] + r21 * p[o + 4] + r22 * p[o + 5]
        if fwx * ux + fwy * uy + fwz * uz <= 0.0 { continue }
        let nx = ux / speed
        let ny = uy / speed
        let nz = uz / speed
        var upx = 0.0
        var upy = 0.0
        var upz = 0.0
        if p[o + 22] > 0.5 {
            let tx = fwy * nz - fwz * ny
            let ty = fwz * nx - fwx * nz
            let tz = fwx * ny - fwy * nx
            upx = fwy * tz - fwz * ty
            upy = fwz * tx - fwx * tz
            upz = fwx * ty - fwy * tx
            let ul = math.sqrt(upx * upx + upy * upy + upz * upz)
            if ul > 0.0 {
                upx = upx / ul
                upy = upy / ul
                upz = upz / ul
            }
        } else {
            upx = r00 * p[o + 6] + r01 * p[o + 7] + r02 * p[o + 8]
            upy = r10 * p[o + 6] + r11 * p[o + 7] + r12 * p[o + 8]
            upz = r20 * p[o + 6] + r21 * p[o + 7] + r22 * p[o + 8]
        }
        var spx = fwy * upz - fwz * upy
        var spy = fwz * upx - fwx * upz
        var spz = fwx * upy - fwy * upx
        let sl = math.sqrt(spx * spx + spy * spy + spz * spz)
        if sl > 0.0 {
            spx = spx / sl
            spy = spy / sl
            spz = spz / sl
        }
        let sin_sweep = _clamp(spx * nx + spy * ny + spz * nz, -1.0, 1.0)
        let cos2 = 1.0 - sin_sweep * sin_sweep
        let vs = ux * spx + uy * spy + uz * spz
        let ldx = ux - vs * spx
        let ldy = uy - vs * spy
        let ldz = uz - vs * spz
        let ldl = math.sqrt(ldx * ldx + ldy * ldy + ldz * ldz)
        var ddx = 0.0
        var ddy = 0.0
        var ddz = 0.0
        if ldl > 0.0 {
            ddx = -ldx / ldl
            ddy = -ldy / ldl
            ddz = -ldz / ldl
        }
        var lfx = spy * ldz - spz * ldy
        var lfy = spz * ldx - spx * ldz
        var lfz = spx * ldy - spy * ldx
        let lfl = math.sqrt(lfx * lfx + lfy * lfy + lfz * lfz)
        if lfl > 0.0 {
            lfx = lfx / lfl
            lfy = lfy / lfl
            lfz = lfz / lfl
        }
        let cos_alpha = _clamp(lfx * upx + lfy * upy + lfz * upz, -1.0, 1.0)
        let a0 = p[o + 9]
        var alpha = a0 - math.acos(cos_alpha)
        if lfx * fwx + lfy * fwy + lfz * fwz >= 0.0 { alpha = a0 + math.acos(cos_alpha) }
        let pi = 3.141592653589793
        let half_pi = 0.5 * pi
        while math.fabs(alpha) > half_pi {
            alpha = if alpha > 0.0 { alpha - pi } else { alpha + pi }
        }
        let q = 0.5 * p[o + 18] * ldl * ldl
        let stall = p[o + 13]
        var cl = 0.0
        if alpha > stall {
            cl = max(0.0, (p[o + 10] * stall + p[o + 14] * (alpha - stall)) * cos2)
        } elif alpha < -stall {
            cl = min(0.0, (-p[o + 10] * stall + p[o + 14] * (alpha + stall)) * cos2)
        } else {
            cl = p[o + 10] * alpha * cos2
        }
        let srv = int(p[o + 20])
        var deflection = 0.0
        if srv >= 0 { deflection = s[32 + srv] }
        if srv >= 0 { cl = cl + p[o + 21] * deflection }
        var cd = 0.0
        if alpha > stall {
            cd = (p[o + 11] * stall + p[o + 15] * (alpha - stall)) * cos2
        } elif alpha < -stall {
            cd = (-p[o + 11] * stall + p[o + 15] * (alpha + stall)) * cos2
        } else {
            cd = p[o + 11] * alpha * cos2
        }
        cd = math.fabs(cd)
        var cm = 0.0
        if alpha > stall {
            cm = max(0.0, (p[o + 12] * stall + p[o + 16] * (alpha - stall)) * cos2)
        } elif alpha < -stall {
            cm = min(0.0, (-p[o + 12] * stall + p[o + 16] * (alpha + stall)) * cos2)
        } else {
            cm = p[o + 12] * alpha * cos2
        }
        if srv >= 0 { cm = cm + p[o + 17] * deflection }
        let qa = q * p[o + 19]
        let gx = cl * qa * lfx + cd * qa * ddx
        let gy = cl * qa * lfy + cd * qa * ddy
        let gz = cl * qa * lfz + cd * qa * ddz
        fx += gx
        fy += gy
        fz += gz
        twx += cm * qa * spx + ly * gz - lz * gy
        twy += cm * qa * spy + lz * gx - lx * gz
        twz += cm * qa * spz + lx * gy - ly * gx
    }
    if p[768] > 0.5 {
        let o = 768
        let cpx = r00 * p[o + 1] + r01 * p[o + 2] + r02 * p[o + 3]
        let cpy = r10 * p[o + 1] + r11 * p[o + 2] + r12 * p[o + 3]
        let cpz = r20 * p[o + 1] + r21 * p[o + 2] + r22 * p[o + 3]
        let lx = rox + cpx
        let ly = roy + cpy
        let lz = roz + cpz
        let ux = vx + wwy * lz - wwz * ly - windx
        let uy = vy + wwz * lx - wwx * lz - windy
        let uz = vz + wwx * ly - wwy * lx - windz
        let bxx = r00 * p[o + 4] + r01 * p[o + 5] + r02 * p[o + 6]
        let bxy = r10 * p[o + 4] + r11 * p[o + 5] + r12 * p[o + 6]
        let bxz = r20 * p[o + 4] + r21 * p[o + 5] + r22 * p[o + 6]
        let bzx = -(r00 * p[o + 7] + r01 * p[o + 8] + r02 * p[o + 9])
        let bzy = -(r10 * p[o + 7] + r11 * p[o + 8] + r12 * p[o + 9])
        let bzz = -(r20 * p[o + 7] + r21 * p[o + 8] + r22 * p[o + 9])
        let byx = bzy * bxz - bzz * bxy
        let byy = bzz * bxx - bzx * bxz
        let byz = bzx * bxy - bzy * bxx
        let vby = ux * byx + uy * byy + uz * byz
        let ldx = ux - vby * byx
        let ldy = uy - vby * byy
        let ldz = uz - vby * byz
        let speed = math.sqrt(ldx * ldx + ldy * ldy + ldz * ldz)
        if speed > 1e-9 {
            let sxx = ldx / speed
            let sxy = ldy / speed
            let sxz = ldz / speed
            let szx = sxy * byz - sxz * byy
            let szy = sxz * byx - sxx * byz
            let szz = sxx * byy - sxy * byx
            let area = p[o + 11]
            let ar = p[o + 12]
            let span = math.sqrt(area * ar)
            let mac = p[o + 13]
            let rr = wbx
            let pr = -wby
            let yr = -wbz
            let alpha = math.atan2(
                sxx * bzx + sxy * bzy + sxz * bzz,
                sxx * bxx + sxy * bxy + sxz * bxz
            )
            let sa = math.sin(alpha)
            let ca = math.cos(alpha)
            let vsw = ux * byx + uy * byy + uz * byz
            let vfw = ux * bxx + uy * bxy + uz * bxz
            let beta = math.atan2(vsw, vfw)
            let rho = p[o + 10]
            let dyn = 0.5 * rho * speed * speed
            let hrv = 0.5 * rho * speed
            let mm = p[o + 15]
            let stall = p[o + 18]
            let e1 = math.exp(-1.0 * mm * (alpha - stall))
            let e2 = math.exp(mm * (alpha + stall))
            let sigma = (1.0 + e1 + e2) / ((1.0 + e1) * (1.0 + e2))
            let c = o + 19
            let q = o + 33
            var cl_ctrl = 0.0
            var cd_ctrl = 0.0
            var cy_ctrl = 0.0
            var cell_ctrl = 0.0
            var cem_ctrl = 0.0
            var cen_ctrl = 0.0
            for k in 0..int(p[o + 51]) {
                let cs = o + 52 + 8 * k
                let srv = int(p[cs])
                var angle = 0.0
                if srv >= 0 { angle = s[32 + srv] * 180.0 / 3.141592653589793 }
                let dir = p[cs + 1]
                cd_ctrl += angle * p[cs + 2] * dir
                cy_ctrl += angle * p[cs + 3] * dir
                cl_ctrl += angle * p[cs + 4] * dir
                cell_ctrl += angle * p[cs + 5] * dir
                cem_ctrl += angle * p[cs + 6] * dir
                cen_ctrl += angle * p[cs + 7] * dir
            }
            let rspan = rr * span / 2.0
            let pmac = pr * mac / 2.0
            let yspan = yr * span / 2.0
            var fx2 = 0.0
            var fy2 = 0.0
            var fz2 = 0.0
            let cy = p[c + 4] * alpha + p[c + 9] * beta + cy_ctrl
            let side = (cy * dyn + p[q + 1] * rspan * hrv + p[q + 7] * pmac * hrv + p[q + 13] * yspan * hrv) *
                area
            if alpha != 0.0 {
                let sgn = if alpha > 0.0 { 1.0 } else { -1.0 }
                var cl = (1.0 - sigma) * (p[c] + p[c + 3] * alpha) +
                    sigma * (2.0 * sgn * sa * sa * ca)
                cl = cl + p[c + 8] * beta
                cl = cl + cl_ctrl
                let lift = (cl * dyn + p[q + 2] * rspan * hrv + p[q + 8] * pmac * hrv + p[q + 14] * yspan * hrv) *
                    area
                let k1 = p[o + 16]
                let k2 = p[o + 17]
                let cd_fp = 2.0 / (1.0 + math.exp(k1 + k2 * max(ar, 1.0 / ar)))
                var cd = (1.0 - sigma) * (p[c + 1] + cl * cl / (3.141592653589793 * ar * p[o + 14])) +
                    sigma * math.fabs(cd_fp * (0.5 - 0.5 * math.cos(2.0 * alpha)))
                cd = cd + cd_ctrl
                let drag = (cd * dyn + p[q] * rspan * hrv + p[q + 6] * pmac * hrv + p[q + 12] * yspan * hrv) *
                    area
                fx2 = -lift * szx - drag * sxx + side * byx
                fy2 = -lift * szy - drag * sxy + side * byy
                fz2 = -lift * szz - drag * sxz + side * byz
            }
            let cem = p[c + 11] * beta + cem_ctrl
            let pm = (cem * dyn + p[q + 4] * rspan * hrv + p[q + 10] * pmac * hrv + p[q + 16] * yspan * hrv) *
                area *
                mac
            let cell = p[c + 5] * alpha + p[c + 10] * beta + cell_ctrl
            let rm = (cell * dyn + p[q + 3] * rspan * hrv + p[q + 9] * pmac * hrv + p[q + 15] * yspan * hrv) *
                area *
                span
            let cen = p[c + 7] * alpha + p[c + 12] * beta + cen_ctrl
            let ym = (cen * dyn + p[q + 5] * rspan * hrv + p[q + 11] * pmac * hrv + p[q + 17] * yspan * hrv) *
                area *
                span
            fx += fx2
            fy += fy2
            fz += fz2
            twx += pm * byx + rm * bxx + ym * bzx + ly * fz2 - lz * fy2
            twy += pm * byy + rm * bxy + ym * bzy + lz * fx2 - lx * fz2
            twz += pm * byz + rm * bxz + ym * bzz + lx * fy2 - ly * fx2
        }
    }
    let nsrv = int(p[13])
    for k in 0..nsrv {
        let o = 256 + 16 * k
        let qk = s[32 + k]
        var vk = s[40 + k]
        var tau = 0.0
        if p[o + 14] > 0.5 {
            let err = qk - cmd[8 + k]
            var ierr = s[48 + k] + p[o + 8] * dt * err
            if p[o + 10] >= p[o + 11] { ierr = _clamp(ierr, p[o + 11], p[o + 10]) }
            s[48 + k] = ierr
            let rate = (err - s[56 + k]) / dt
            s[56 + k] = err
            tau = -p[o + 7] * err - ierr - p[o + 9] * rate
            if p[o + 12] >= p[o + 13] { tau = _clamp(tau, p[o + 13], p[o + 12]) }
        }
        let inertia = p[o + 6]
        vk = (inertia * vk + dt * tau) / (inertia + dt * p[o + 5])
        if qk > p[o + 4] {
            vk = min(vk, 0.0)
        } elif qk < p[o + 3] {
            vk = max(vk, 0.0)
        }
        s[40 + k] = vk
        s[32 + k] = qk + dt * vk
    }
    let tx = r00 * twx + r10 * twy + r20 * twz + tbx
    let ty = r01 * twx + r11 * twy + r21 * twz + tby
    let tz = r02 * twx + r12 * twy + r22 * twz + tbz
    let ixx = p[1]
    let iyy = p[2]
    let izz = p[3]
    let ixy = p[4]
    let ixz = p[5]
    let iyz = p[6]
    let lx = ixx * wbx + ixy * wby + ixz * wbz + hx
    let ly = ixy * wbx + iyy * wby + iyz * wbz + hy
    let lz = ixz * wbx + iyz * wby + izz * wbz + hz
    let mx = tx - (wby * lz - wbz * ly)
    let my = ty - (wbz * lx - wbx * lz)
    let mz = tz - (wbx * ly - wby * lx)
    var nvx = vx + dt * fx / mass
    var nvy = vy + dt * fy / mass
    var nvz = vz + dt * fz / mass
    var nwx = wbx + dt * (p[24] * mx + p[25] * my + p[26] * mz)
    var nwy = wby + dt * (p[27] * mx + p[28] * my + p[29] * mz)
    var nwz = wbz + dt * (p[30] * mx + p[31] * my + p[32] * mz)
    let px0 = s[0]
    let py0 = s[1]
    let pz0 = s[2]
    let nwheel = int(p[15])
    let npts = int(p[16])
    let erp = p[18]
    let maxerv = p[19]
    var active = 0
    for k in 0..nwheel {
        let o = 576 + 16 * k
        let cbx = p[o]
        let cby = p[o + 1]
        let cbz = p[o + 2]
        let cwx = r00 * cbx + r01 * cby + r02 * cbz
        let cwy = r10 * cbx + r11 * cby + r12 * cbz
        let cwz = r20 * cbx + r21 * cby + r22 * cbz
        let ax = r00 * p[o + 3] + r01 * p[o + 4] + r02 * p[o + 5]
        let ay = r10 * p[o + 3] + r11 * p[o + 4] + r12 * p[o + 5]
        let az = r20 * p[o + 3] + r21 * p[o + 4] + r22 * p[o + 5]
        var dx = -(0.0 - az * ax)
        var dy = -(0.0 - az * ay)
        var dz = -(1.0 - az * az)
        let dl = math.sqrt(dx * dx + dy * dy + dz * dz)
        let base = k
        w[base] = -1.0
        if dl <= 1e-9 { continue }
        dx = dx / dl
        dy = dy / dl
        dz = dz / dl
        let rad = p[o + 6]
        let depth = -(pz0 + cwz + rad * dz)
        if depth <= 0.0 {
            s[68 + 4 * k] = 0.0
            s[69 + 4 * k] = 0.0
            s[70 + 4 * k] = 0.0
            continue
        }
        w[base] = depth
        active += 1
    }
    for k in 0..npts {
        let o = 640 + 4 * k
        let depth = -(pz0 + r20 * p[o] + r21 * p[o + 1] + r22 * p[o + 2])
        w[16 + k] = depth
        if depth <= 0.0 {
            s[84 + 3 * k] = 0.0
            s[85 + 3 * k] = 0.0
            s[86 + 3 * k] = 0.0
        } else {
            active += 1
        }
    }
    let iters = if active == 0 { 1 } else { int(p[23]) }
    for it in -1..iters {
        for k in 0..nwheel {
            let depth = w[k]
            let o = 576 + 16 * k
            let ax = r00 * p[o + 3] + r01 * p[o + 4] + r02 * p[o + 5]
            let ay = r10 * p[o + 3] + r11 * p[o + 4] + r12 * p[o + 5]
            let az = r20 * p[o + 3] + r21 * p[o + 4] + r22 * p[o + 5]
            let ispin = p[o + 7]
            if depth > 0.0 {
                let cbx = p[o]
                let cby = p[o + 1]
                let cbz = p[o + 2]
                var dx = az * ax
                var dy = az * ay
                var dz = -(1.0 - az * az)
                let dl = math.sqrt(dx * dx + dy * dy + dz * dz)
                dx = dx / dl
                dy = dy / dl
                dz = dz / dl
                let rad = p[o + 6]
                let rcx = rad * dx
                let rcy = rad * dy
                let rcz = rad * dz
                let rx = r00 * cbx + r01 * cby + r02 * cbz + rcx
                let ry = r10 * cbx + r11 * cby + r12 * cbz + rcy
                let rz = r20 * cbx + r21 * cby + r22 * cbz + rcz
                var t1x = ax
                var t1y = ay
                let t1l = math.sqrt(t1x * t1x + t1y * t1y)
                if t1l > 1e-9 {
                    t1x = t1x / t1l
                    t1y = t1y / t1l
                } else {
                    t1x = 1.0
                    t1y = 0.0
                }
                let mu1 = if p[o + 11] > 0.5 { p[o + 9] } else { p[o + 10] }
                let mu2 = if p[o + 11] > 0.5 { p[o + 10] } else { p[o + 9] }
                for axis in 0..3 {
                    var nx = 0.0
                    var ny = 0.0
                    var nz = 0.0
                    if axis == 0 {
                        nz = 1.0
                    } elif axis == 1 {
                        nx = t1x
                        ny = t1y
                    } else {
                        nx = -t1y
                        ny = t1x
                    }
                    let cwx = ry * nz - rz * ny
                    let cwy = rz * nx - rx * nz
                    let cwz = rx * ny - ry * nx
                    let bx = r00 * cwx + r10 * cwy + r20 * cwz
                    let by = r01 * cwx + r11 * cwy + r21 * cwz
                    let bz = r02 * cwx + r12 * cwy + r22 * cwz
                    let ibx = p[24] * bx + p[25] * by + p[26] * bz
                    let iby = p[27] * bx + p[28] * by + p[29] * bz
                    let ibz = p[30] * bx + p[31] * by + p[32] * bz
                    let js = (ay * rcz - az * rcy) * nx +
                        (az * rcx - ax * rcz) * ny +
                        (ax * rcy - ay * rcx) * nz
                    let kk = 1.0 / mass + bx * ibx + by * iby + bz * ibz + js * js / ispin
                    let u = nvx * nx +
                        nvy * ny +
                        nvz * nz +
                        nwx * bx +
                        nwy * by +
                        nwz * bz +
                        s[64 + k] * js
                    let slot = 68 + 4 * k + axis
                    let old = s[slot]
                    var now = 0.0
                    if it < 0 {
                        now = old
                    } elif axis == 0 {
                        now = max(old + (min(erp * depth / dt, maxerv) - u) / kk, 0.0)
                    } else {
                        let limit = (if axis == 1 { mu1 } else { mu2 }) * s[68 + 4 * k]
                        now = _clamp(old - u / kk, -limit, limit)
                    }
                    let lam = if it < 0 { old } else { now - old }
                    s[slot] = now
                    nvx += lam * nx / mass
                    nvy += lam * ny / mass
                    nvz += lam * nz / mass
                    nwx += lam * ibx
                    nwy += lam * iby
                    nwz += lam * ibz
                    s[64 + k] = s[64 + k] + lam * js / ispin
                }
            }
            if it >= 0 and w[4 + k] != 0.0 {
                let limit = p[o + 8] * dt
                let old = s[71 + 4 * k]
                let now = _clamp(old - s[64 + k] * ispin, -limit, limit)
                s[71 + 4 * k] = now
                s[64 + k] = s[64 + k] + (now - old) / ispin
            }
        }
        if it < 0 {
            for k in 0..nwheel {
                w[4 + k] = if s[64 + k] != 0.0 { 1.0 } else { 0.0 }
                s[71 + 4 * k] = 0.0
            }
        }
        for k in 0..npts {
            let depth = w[16 + k]
            if depth <= 0.0 { continue }
            let o = 640 + 4 * k
            let bpx = p[o]
            let bpy = p[o + 1]
            let bpz = p[o + 2]
            let rx = r00 * bpx + r01 * bpy + r02 * bpz
            let ry = r10 * bpx + r11 * bpy + r12 * bpz
            let rz = r20 * bpx + r21 * bpy + r22 * bpz
            for axis in 0..3 {
                let nx = if axis == 1 { 1.0 } else { 0.0 }
                let ny = if axis == 2 { 1.0 } else { 0.0 }
                let nz = if axis == 0 { 1.0 } else { 0.0 }
                let cwx = ry * nz - rz * ny
                let cwy = rz * nx - rx * nz
                let cwz = rx * ny - ry * nx
                let bx = r00 * cwx + r10 * cwy + r20 * cwz
                let by = r01 * cwx + r11 * cwy + r21 * cwz
                let bz = r02 * cwx + r12 * cwy + r22 * cwz
                let ibx = p[24] * bx + p[25] * by + p[26] * bz
                let iby = p[27] * bx + p[28] * by + p[29] * bz
                let ibz = p[30] * bx + p[31] * by + p[32] * bz
                let kk = 1.0 / mass + bx * ibx + by * iby + bz * ibz
                let u = nvx * nx + nvy * ny + nvz * nz + nwx * bx + nwy * by + nwz * bz
                let slot = 84 + 3 * k + axis
                let old = s[slot]
                var now = 0.0
                if it < 0 {
                    now = old
                } elif axis == 0 {
                    now = max(old + (min(erp * depth / dt, maxerv) - u) / kk, 0.0)
                } else {
                    let limit = p[o + 3] * s[84 + 3 * k]
                    now = _clamp(old - u / kk, -limit, limit)
                }
                let lam = if it < 0 { old } else { now - old }
                s[slot] = now
                nvx += lam * nx / mass
                nvy += lam * ny / mass
                nvz += lam * nz / mass
                nwx += lam * ibx
                nwy += lam * iby
                nwz += lam * ibz
            }
        }
    }
    s[0] = px0 + dt * nvx
    s[1] = py0 + dt * nvy
    s[2] = pz0 + dt * nvz
    let hx2 = 0.5 * dt * nwx
    let hy2 = 0.5 * dt * nwy
    let hz2 = 0.5 * dt * nwz
    let half2 = hx2 * hx2 + hy2 * hy2 + hz2 * hz2
    let c = 1.0 - half2 / 2.0 + half2 * half2 / 24.0
    let sn = 1.0 - half2 / 6.0 + half2 * half2 / 120.0
    let dx = hx2 * sn
    let dy = hy2 * sn
    let dz = hz2 * sn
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
    let alx = (nwx - wbx) / dt
    let aly = (nwy - wby) / dt
    let alz = (nwz - wbz) / dt
    let ox = -cx
    let oy = -cy
    let oz = -cz
    let wox = nwy * oz - nwz * oy
    let woy = nwz * ox - nwx * oz
    let woz = nwx * oy - nwy * ox
    s[17] = e00 * awx +
        e10 * awy +
        e20 * awz +
        (aly * oz - alz * oy) +
        (nwy * woz - nwz * woy) +
        e20 * g
    s[18] = e01 * awx +
        e11 * awy +
        e21 * awz +
        (alz * ox - alx * oz) +
        (nwz * wox - nwx * woz) +
        e21 * g
    s[19] = e02 * awx +
        e12 * awy +
        e22 * awz +
        (alx * oy - aly * ox) +
        (nwx * woy - nwy * wox) +
        e22 * g
}

#: Run `n` steps with constant commands.
@compile
pub fn run(s: list[float], p: list[float], cmd: list[float], w: list[float], n: int) -> void {
    for _k in 0..n { step(s, p, cmd, w) }
}
