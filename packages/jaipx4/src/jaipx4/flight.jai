#: The flight core as one allocation-free step for host and firmware alike: HIL sensor samples into
#: EKF2, the position, attitude and rate controllers, allocation, and a scenario sequencer standing in
#: for the commander and navigator (takeoff, hover, a square mission, land, disarm).
from std.linalg import f32
from std.math import sqrt, atan2, cos
from .ekf import ekf_set_imu, ekf_set_mag, ekf_set_baro, ekf_set_gps, ekf_set_in_air, ekf_set_at_rest
from .ekf import ekf_update, ekf_output
from .gnss_checks import gnss_checks_run, sacc_passes_strict
from .inner import inner_step
from .outer import outer_step
from .hil import feed, sensor, gps, actuators
from .fmath import nan as _nan

const ID_SENSOR: int = 107
const ID_GPS: int = 113

#: Compiled code sees only this module's constants, so the slots of the other modules it touches are
#: repeated here; `tests/test_flight.jai` checks them against their sources.
const F_IN: int = 2470
const D_IN: int = 80
const N_IN: int = 320
const B_IN: int = 390
const DEG2RAD: float = 0.017453292519943295
const EARTH_RADIUS: float = 6371000.0
const B_CS: int = 0
const CS_GNSS_POS: int = 2
const GF_IN_ALT: int = 21
const GF_IN_VEL: int = 22
const GF_IN_HACC: int = 25
const GF_IN_VACC: int = 26
const GF_IN_SACC: int = 27
const GF_IN_PDOP: int = 28
const GD_IN_LAT: int = 4
const GD_IN_LON: int = 5
const IV_TS: int = 0
const BV_ARMED: int = 0
const BV_LANDED: int = 1
const OUT_MOTORS: int = 18
const OI_POS: int = 0
const OI_VEL: int = 3
const OI_ACC: int = 6
const OI_YAW: int = 9
const OI_POS_SP: int = 10
const OI_VEL_SP: int = 13
const OI_ACC_SP: int = 16
const OI_YAW_SP: int = 19
const OI_YAWSPEED_SP: int = 20
const OI_Q: int = 21
const OI_DT: int = 25
const OI_SP_DT: int = 26
const OO_RATE_SP: int = 43
const OO_THRUST_Z: int = 40
const S_ACC: int = 0
const S_GYRO: int = 3
const S_MAG: int = 6
const S_ALT: int = 11
const G_LAT: int = 0
const G_LON: int = 1
const G_ALT: int = 2
const G_EPH: int = 3
const G_EPV: int = 4
const G_VEL: int = 5

#: Float state: local NED position (from EKF2's global output about the first GNSS-aided estimate),
#: velocity, attitude and yaw, setpoints, home, leg progress, motor outputs, the local reference.
pub const FS_POS: int = 0
pub const FS_VEL: int = 3
pub const FS_Q: int = 6
pub const FS_YAW: int = 10
pub const FS_POS_SP: int = 11
pub const FS_VEL_SP: int = 14
pub const FS_YAW_SP: int = 17
pub const FS_HOME: int = 18
pub const FS_LEG_S: int = 21
pub const FS_LEG_V: int = 22
pub const FS_MOTORS: int = 23
pub const FS_REF: int = 27
pub const FS_REF_COS: int = 30
pub const FS_ACC_SP: int = 31
#: The 16 HIL_ACTUATOR_CONTROLS values: four motors, then local position, velocity and attitude
#: quaternion as telemetry (jaiZebo reads only the motors).
pub const FS_CTL: int = 34
pub const FS_SIZE: int = 50
#: Int state: phase, last sample time, phase start, leg, landed-candidate start, steps, EKF updates,
#: GNSS samples used, sequence number.
pub const FI_PHASE: int = 0
pub const FI_LAST_US: int = 1
pub const FI_PHASE_US: int = 2
pub const FI_LEG: int = 3
pub const FI_LAND_US: int = 4
pub const FI_STEPS: int = 5
pub const FI_UPDATES: int = 6
pub const FI_GNSS: int = 7
pub const FI_SEQ: int = 8
pub const FI_DT_US: int = 9
pub const FI_REF: int = 10
pub const FI_SIZE: int = 11

pub const PREFLIGHT: int = 0
pub const TAKEOFF: int = 1
pub const HOVER: int = 2
pub const MISSION: int = 3
pub const LAND: int = 4
pub const LANDED: int = 5

#: Scenario of the Phase 2 runs: arm at 20 s, climb to 5 m at MPC_TKO_SPEED, hover 20 s, fly a
#: 10 m square at MPC_XY_CRUISE with MPC_ACC_HOR, descend at MPC_LAND_SPEED.
pub const ARM_US: int = 20000000
pub const ALT: float = 5.0
pub const HOVER_US: int = 20000000
pub const SIDE: float = 10.0
pub const TKO_SPEED: float = 1.5
pub const CRUISE: float = 5.0
pub const ACC_HOR: float = 3.0
pub const LAND_SPEED: float = 0.7
pub const ACCEPT: float = 1.0

@compile
fn _phase(fi: list[int], phase: int, t: int) -> void {
    fi[FI_PHASE] = phase
    fi[FI_PHASE_US] = t
}

#: Corner `k` (0 to 3) of the square, north and east of home: (side, 0), (side, side), (0, side), (0, 0).
@compile
fn _corner(k: int, axis: int) -> float {
    if axis == 0 { return if k == 0 or k == 1 { SIDE } else { 0.0 } }
    return if k == 1 or k == 2 { SIDE } else { 0.0 }
}

@compile
fn _sequence(fs: list[float], fi: list[int], t: int, dt: float) -> void {
    let phase = fi[FI_PHASE]
    let pz: float = fs[FS_POS + 2]
    let home_z: float = fs[FS_HOME + 2]
    let target_z = home_z - ALT
    let nan = _nan()
    if phase == PREFLIGHT {
        for k in 0..3 {
            fs[FS_POS_SP + k] = fs[FS_POS + k]
            fs[FS_VEL_SP + k] = 0.0
        }
        if t >= ARM_US and fi[FI_REF] == 1 {
            for k in 0..3 {
                fs[FS_HOME + k] = fs[FS_POS + k]
                fs[FS_POS_SP + k] = fs[FS_POS + k]
            }
            fs[FS_YAW_SP] = fs[FS_YAW]
            _phase(fi, TAKEOFF, t)
        }
        return
    }
    if phase == TAKEOFF {
        let z: float = fs[FS_POS_SP + 2]
        if z > target_z {
            fs[FS_POS_SP + 2] = max(z - TKO_SPEED * dt, target_z)
            fs[FS_VEL_SP + 2] = -TKO_SPEED
        } else {
            fs[FS_VEL_SP + 2] = 0.0
            if pz - target_z < 0.3 and target_z - pz < 0.3 { _phase(fi, HOVER, t) }
        }
        return
    }
    if phase == HOVER {
        if t - fi[FI_PHASE_US] >= HOVER_US {
            fi[FI_LEG] = 0
            fs[FS_LEG_S] = 0.0
            fs[FS_LEG_V] = 0.0
            _phase(fi, MISSION, t)
        }
        return
    }
    if phase == MISSION {
        let leg = fi[FI_LEG]
        let prev = (leg + 3) % 4
        let ax: float = fs[FS_HOME] + _corner(prev, 0)
        let ay: float = fs[FS_HOME + 1] + _corner(prev, 1)
        let bx: float = fs[FS_HOME] + _corner(leg, 0)
        let by: float = fs[FS_HOME + 1] + _corner(leg, 1)
        let dx = bx - ax
        let dy = by - ay
        let length = sqrt(dx * dx + dy * dy)
        var s: float = fs[FS_LEG_S]
        var v: float = fs[FS_LEG_V]
        let v0 = v
        let left = max(length - s, 0.0)
        let stop = sqrt(2.0 * ACC_HOR * left)
        let want = min(CRUISE, stop)
        if v < want {
            v = min(v + ACC_HOR * dt, want)
        } else {
            v = max(v - ACC_HOR * dt, want)
        }
        s = min(s + v * dt, length)
        if s >= length { v = 0.0 }
        fs[FS_LEG_S] = s
        fs[FS_LEG_V] = v
        let ux = if length > 0.0 { dx / length } else { 0.0 }
        let uy = if length > 0.0 { dy / length } else { 0.0 }
        fs[FS_POS_SP] = ax + ux * s
        fs[FS_POS_SP + 1] = ay + uy * s
        fs[FS_POS_SP + 2] = target_z
        fs[FS_VEL_SP] = ux * v
        fs[FS_VEL_SP + 1] = uy * v
        fs[FS_VEL_SP + 2] = 0.0
        let acc = (v - v0) / dt
        fs[FS_ACC_SP] = ux * acc
        fs[FS_ACC_SP + 1] = uy * acc
        fs[FS_ACC_SP + 2] = 0.0
        let ex: float = fs[FS_POS] - bx
        let ey: float = fs[FS_POS + 1] - by
        if s >= length and ex * ex + ey * ey < ACCEPT * ACCEPT {
            fs[FS_LEG_S] = 0.0
            fs[FS_LEG_V] = 0.0
            if leg == 3 {
                _phase(fi, LAND, t)
            } else {
                fi[FI_LEG] = leg + 1
            }
        }
        return
    }
    if phase == LAND {
        fs[FS_POS_SP + 2] = nan
        fs[FS_VEL_SP + 2] = LAND_SPEED
        let vz: float = fs[FS_VEL + 2]
        let near = pz > home_z - 0.3
        if near and vz < 0.1 and vz > -0.1 {
            if fi[FI_LAND_US] == 0 { fi[FI_LAND_US] = t }
            if t - fi[FI_LAND_US] >= 1500000 { _phase(fi, LANDED, t) }
        } else {
            fi[FI_LAND_US] = 0
        }
    }
}

#: Feed one HIL_GPS sample (decoded `g` floats and `gi` fix and satellites, received at `t`) through
#: PX4's GNSS checks into the EKF.
@compile
pub fn gps_sample(
    f: list[float],
    d: list[float],
    n: list[int],
    b: list[bool],
    gf: list[float],
    gd: list[float],
    gn: list[int],
    gb: list[bool],
    fi: list[int],
    g: list[float],
    gi: list[int],
    t: int
) -> void {
    let alt: f32 = g[G_ALT]
    let vn: f32 = g[G_VEL]
    let ve: f32 = g[G_VEL + 1]
    let vd: f32 = g[G_VEL + 2]
    let hacc: f32 = g[G_EPH]
    let vacc: f32 = g[G_EPV]
    let sacc: f32 = 0.25
    let pdop: f32 = sqrt(hacc * hacc + vacc * vacc)
    gd[GD_IN_LAT] = g[G_LAT]
    gd[GD_IN_LON] = g[G_LON]
    gf[GF_IN_ALT] = alt
    gf[GF_IN_VEL] = vn
    gf[GF_IN_VEL + 1] = ve
    gf[GF_IN_VEL + 2] = vd
    gf[GF_IN_HACC] = hacc
    gf[GF_IN_VACC] = vacc
    gf[GF_IN_SACC] = sacc
    gf[GF_IN_PDOP] = pdop
    let armed = fi[FI_PHASE] != PREFLIGHT and fi[FI_PHASE] != LANDED
    let usable = gnss_checks_run(
        gf,
        gd,
        gn,
        gb,
        t,
        gi[0],
        gi[1],
        true,
        false,
        false,
        armed,
        armed,
        not armed
    )
    if usable { fi[FI_GNSS] = fi[FI_GNSS] + 1 }
    n[N_IN + 6] = t
    d[D_IN] = g[G_LAT]
    d[D_IN + 1] = g[G_LON]
    f[F_IN] = alt
    f[F_IN + 1] = vn
    f[F_IN + 2] = ve
    f[F_IN + 3] = vd
    f[F_IN + 4] = hacc
    f[F_IN + 5] = vacc
    f[F_IN + 6] = sacc
    f[F_IN + 7] = pdop
    for k in 8..12 { f[F_IN + k] = 0.0 }
    n[N_IN] = gi[0]
    n[N_IN + 1] = gi[1]
    n[N_IN + 2] = 0
    b[B_IN] = false
    b[B_IN + 1] = false
    b[B_IN + 2] = usable
    b[B_IN + 3] = sacc_passes_strict(gn)
    ekf_set_gps(f, d, n, b)
}

#: The estimator half of a step on a HIL_SENSOR sample (`s` floats, `si` time and fields): EKF2 inputs,
#: update and output predictor, leaving position, velocity, attitude and yaw in `fs`.
@compile
pub fn estimate(
    f: list[float],
    d: list[float],
    n: list[int],
    b: list[bool],
    fs: list[float],
    fi: list[int],
    s: list[float],
    si: list[int]
) -> void {
    let t = si[0]
    let fields = si[1]
    var dt_us = t - fi[FI_LAST_US]
    if fi[FI_STEPS] == 0 or dt_us <= 0 or dt_us > 100000 { dt_us = 4000 }
    fi[FI_LAST_US] = t
    fi[FI_DT_US] = dt_us
    fi[FI_STEPS] = fi[FI_STEPS] + 1
    let dt: f32 = float(dt_us) * 1.0e-6
    for k in 0..3 {
        let w: f32 = s[S_GYRO + k]
        let a: f32 = s[S_ACC + k]
        f[F_IN + 16 + k] = w * dt
        f[F_IN + 19 + k] = a * dt
        b[B_IN + 4 + k] = false
    }
    f[F_IN + 22] = dt
    f[F_IN + 23] = dt
    n[N_IN + 6] = t
    ekf_set_imu(f, d, n, b)
    if fields & 0x1C0 != 0 {
        for k in 0..3 {
            let m: f32 = s[S_MAG + k]
            f[F_IN + 16 + k] = m
        }
        b[B_IN + 4] = false
        n[N_IN + 6] = t
        ekf_set_mag(f, d, n, b)
    }
    if fields & 0x1000 != 0 {
        let h: f32 = s[S_ALT]
        f[F_IN + 16] = h
        b[B_IN + 4] = false
        n[N_IN + 6] = t
        ekf_set_baro(f, d, n, b)
    }
    let phase = fi[FI_PHASE]
    let armed = phase != PREFLIGHT and phase != LANDED
    let climbing = phase == TAKEOFF and fs[FS_POS + 2] > fs[FS_HOME + 2] - 0.5
    ekf_set_in_air(f, d, n, b, armed and not climbing)
    ekf_set_at_rest(f, d, n, b, not armed)
    if ekf_update(f, d, n, b) { fi[FI_UPDATES] = fi[FI_UPDATES] + 1 }
    ekf_output(f, d, n, b)
    let qw: f32 = f[F_IN + 25]
    let qx: f32 = f[F_IN + 26]
    let qy: f32 = f[F_IN + 27]
    let qz: f32 = f[F_IN + 28]
    for k in 0..4 { fs[FS_Q + k] = f[F_IN + 25 + k] }
    for k in 0..3 { fs[FS_VEL + k] = f[F_IN + 29 + k] }
    let lat: float = d[D_IN + 4]
    let lon: float = d[D_IN + 5]
    let alt: float = f[F_IN + 24]
    if fi[FI_REF] == 0 and b[B_CS + CS_GNSS_POS] {
        fi[FI_REF] = 1
        fs[FS_REF] = lat
        fs[FS_REF + 1] = lon
        fs[FS_REF + 2] = alt
        fs[FS_REF_COS] = cos(lat * DEG2RAD)
    }
    if fi[FI_REF] == 1 {
        fs[FS_POS] = (lat - fs[FS_REF]) * DEG2RAD * EARTH_RADIUS
        fs[FS_POS + 1] = (lon - fs[FS_REF + 1]) * DEG2RAD * EARTH_RADIUS * fs[FS_REF_COS]
        fs[FS_POS + 2] = fs[FS_REF + 2] - alt
    }
    let two: f32 = 2.0
    let one: f32 = 1.0
    let siny: f32 = two * (qw * qz + qx * qy)
    let cosy: f32 = one - two * (qy * qy + qz * qz)
    fs[FS_YAW] = atan2(siny, cosy)
}

#: The controller half: the scenario sequencer, position and attitude control, rate control and
#: allocation on the gyro sample in `s`. Motor outputs land in `fs[FS_MOTORS:]`.
@compile
pub fn control(
    gy: list[f32],
    rc: list[f32],
    ca: list[f32],
    iv: list[int],
    bv: list[bool],
    io: list[f32],
    pc: list[f32],
    ac: list[f32],
    ob: list[bool],
    oo: list[f32],
    fs: list[float],
    fi: list[int],
    s: list[float],
    si: list[int]
) -> void {
    let t = si[0]
    let dt: f32 = float(fi[FI_DT_US]) * 1.0e-6
    _sequence(fs, fi, t, float(fi[FI_DT_US]) * 1.0e-6)
    let now = fi[FI_PHASE]
    let flying = now != PREFLIGHT and now != LANDED
    for k in 0..3 {
        oo[OI_POS + k] = fs[FS_POS + k]
        oo[OI_VEL + k] = fs[FS_VEL + k]
        oo[OI_ACC + k] = 0.0
        oo[OI_POS_SP + k] = fs[FS_POS_SP + k]
        oo[OI_VEL_SP + k] = fs[FS_VEL_SP + k]
        oo[OI_ACC_SP + k] = if now == MISSION { fs[FS_ACC_SP + k] } else { _nan() }
    }
    oo[OI_YAW] = fs[FS_YAW]
    oo[OI_YAW_SP] = fs[FS_YAW_SP]
    oo[OI_YAWSPEED_SP] = _nan()
    for k in 0..4 { oo[OI_Q + k] = fs[FS_Q + k] }
    oo[OI_DT] = dt
    oo[OI_SP_DT] = dt
    outer_step(pc, ac, ob, oo)
    iv[IV_TS] = t
    bv[BV_ARMED] = flying
    bv[BV_LANDED] = not flying or now == TAKEOFF and fs[FS_POS + 2] > fs[FS_HOME + 2] - 0.2
    for k in 0..3 {
        io[k] = s[S_GYRO + k]
        io[3 + k] = oo[OO_RATE_SP + k]
        io[6 + k] = 0.0
    }
    io[8] = oo[OO_THRUST_Z]
    inner_step(gy, rc, ca, iv, bv, io)
    for k in 0..4 { fs[FS_MOTORS + k] = if flying { io[OUT_MOTORS + k] } else { 0.0 } }
}

#: Encode this step's HIL_ACTUATOR_CONTROLS reply into `tx` (the sequencer phase in `flags`); returns its length.
@compile
pub fn reply(fs: list[float], fi: list[int], si: list[int], tx: list[int]) -> int {
    let seq = fi[FI_SEQ]
    fi[FI_SEQ] = seq + 1
    for k in 0..4 { fs[FS_CTL + k] = fs[FS_MOTORS + k] }
    for k in 0..3 {
        fs[FS_CTL + 4 + k] = fs[FS_POS + k]
        fs[FS_CTL + 7 + k] = fs[FS_VEL + k]
    }
    for k in 0..4 { fs[FS_CTL + 10 + k] = fs[FS_Q + k] }
    fs[FS_CTL + 14] = 0.0
    fs[FS_CTL + 15] = 0.0
    return actuators(tx, si[0], fs, FS_CTL, armed(fi), seq, fi[FI_PHASE])
}

#: One received byte through the whole flight core: GNSS samples go to the EKF, a sensor sample runs
#: a full step and leaves its actuator reply in `tx`. Returns the reply length, 0 when there is none.
@compile
pub fn on_byte(
    f: list[float],
    d: list[float],
    n: list[int],
    b: list[bool],
    gf: list[float],
    gd: list[float],
    gn: list[int],
    gb: list[bool],
    gy: list[f32],
    rc: list[f32],
    ca: list[f32],
    iv: list[int],
    bv: list[bool],
    io: list[f32],
    pc: list[f32],
    ac: list[f32],
    ob: list[bool],
    oo: list[f32],
    fs: list[float],
    fi: list[int],
    s: list[float],
    si: list[int],
    g: list[float],
    gi: list[int],
    pk: list[int],
    tx: list[int],
    byte: int
) -> int {
    let id = feed(pk, byte)
    if id == ID_GPS {
        gps(pk, g, gi)
        gps_sample(f, d, n, b, gf, gd, gn, gb, fi, g, gi, fi[FI_LAST_US])
        return 0
    }
    if id != ID_SENSOR { return 0 }
    sensor(pk, s, si)
    estimate(f, d, n, b, fs, fi, s, si)
    control(gy, rc, ca, iv, bv, io, pc, ac, ob, oo, fs, fi, s, si)
    return reply(fs, fi, si, tx)
}

#: `on_byte` over `rx[0:count]`; returns the length of the last reply (0 when none).
@compile
pub fn on_bytes(
    f: list[float],
    d: list[float],
    n: list[int],
    b: list[bool],
    gf: list[float],
    gd: list[float],
    gn: list[int],
    gb: list[bool],
    gy: list[f32],
    rc: list[f32],
    ca: list[f32],
    iv: list[int],
    bv: list[bool],
    io: list[f32],
    pc: list[f32],
    ac: list[f32],
    ob: list[bool],
    oo: list[f32],
    fs: list[float],
    fi: list[int],
    s: list[float],
    si: list[int],
    g: list[float],
    gi: list[int],
    pk: list[int],
    tx: list[int],
    rx: list[int],
    count: int
) -> int {
    var last = 0
    for k in 0..count {
        let r = on_byte(
            f,
            d,
            n,
            b,
            gf,
            gd,
            gn,
            gb,
            gy,
            rc,
            ca,
            iv,
            bv,
            io,
            pc,
            ac,
            ob,
            oo,
            fs,
            fi,
            s,
            si,
            g,
            gi,
            pk,
            tx,
            rx[k]
        )
        if r > 0 { last = r }
    }
    return last
}

#: True once the sequencer has landed and disarmed.
@compile
pub fn done(fi: list[int]) -> bool {
    return fi[FI_PHASE] == LANDED
}

#: Whether the motors are armed.
@compile
pub fn armed(fi: list[int]) -> bool {
    return fi[FI_PHASE] != PREFLIGHT and fi[FI_PHASE] != LANDED
}
