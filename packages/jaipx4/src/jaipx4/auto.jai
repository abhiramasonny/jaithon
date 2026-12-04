#: JaiPX4 auto flight task: PX4's FlightTaskAuto and FlightTaskDescend (with their FlightTask base) and
#: FlightModeManager's task choice for the auto nav states, over four typed buffers.
from std.linalg import f32, vec3
from std.math import fabs, sqrt
from jaipx4.fmath import finite as _finite, fmin as _min, fmax as _max, nan as _nan
from jaipx4.outer import acosf, wrap_pi
from jaipx4.motion import hs_reset, hs_update, ps_force, ps_generate, ps_reset, ps_state
from jaipx4.geo import map_init, map_project
from jaipx4.manual import man_reset, man_base_inputs, man_update_initialize, man_activate, man_update

const FLT_EPS: f32 = 1.1920928955078125e-07
const ONE_G: f32 = 9.80665
const TIMEOUT_US: int = 500000

#: `jaipx4.motion` block offsets (compiled code reads only its own module's constants).
const PI_DT: int = 15
const PI_FF: int = 12
const PI_POS: int = 0
const PI_WP: int = 3
const PO_ACC: int = 19
const PO_JERK: int = 16
const PO_POS: int = 25
const PO_UNSMOOTHED: int = 28
const PO_VEL: int = 22
const PS_ACC_RAD: int = 5
const PS_ALT_RAD: int = 2
const PS_CRUISE: int = 3
const PS_ERR_XY: int = 0
const PS_ERR_Z: int = 1
const PS_TRAJ: int = 7
const PS_TRAJ_P: int = 4
const VS_A: int = 5
const VS_MAX_ACCEL: int = 2
const VS_MAX_JERK: int = 1
const VS_MAX_VEL: int = 3
const VS_SIZE: int = 17
const VS_V: int = 6
const VS_X: int = 7

#: `position_setpoint` types.
pub const SETPOINT_TYPE_POSITION: int = 0
pub const SETPOINT_TYPE_VELOCITY: int = 1
pub const SETPOINT_TYPE_LOITER: int = 2
pub const SETPOINT_TYPE_TAKEOFF: int = 3
pub const SETPOINT_TYPE_LAND: int = 4
pub const SETPOINT_TYPE_IDLE: int = 5

#: `vehicle_status` nav states the manager maps to a task.
pub const NAVIGATION_STATE_AUTO_MISSION: int = 3
pub const NAVIGATION_STATE_AUTO_LOITER: int = 4
pub const NAVIGATION_STATE_AUTO_RTL: int = 5
pub const NAVIGATION_STATE_GUIDED_COURSE: int = 7
pub const NAVIGATION_STATE_DESCEND: int = 12
pub const NAVIGATION_STATE_AUTO_TAKEOFF: int = 17
pub const NAVIGATION_STATE_AUTO_LAND: int = 18
pub const NAVIGATION_STATE_AUTO_PRECLAND: int = 20
pub const NAVIGATION_STATE_AUTO_VTOL_TAKEOFF: int = 22

pub const NAVIGATION_STATE_ALTCTL: int = 1
pub const NAVIGATION_STATE_POSCTL: int = 2

#: Running task: none, FlightTaskAuto, FlightTaskDescend, ManualAltitude, ManualAltitudeSmoothVel, ManualPosition,
#: ManualAcceleration (FlightModeManager's `FlightTaskIndex`).
pub const TASK_NONE: int = -1
pub const TASK_AUTO: int = 0
pub const TASK_DESCEND: int = 1
pub const TASK_MANUAL_ALTITUDE: int = 2
pub const TASK_MANUAL_ALTITUDE_SMOOTH_VEL: int = 3
pub const TASK_MANUAL_POSITION: int = 4
pub const TASK_MANUAL_ACCELERATION: int = 5

#: `landing_gear` values.
pub const GEAR_UP: int = 1
pub const GEAR_DOWN: int = -1
pub const GEAR_KEEP: int = 0

#: Float32 slots. Inputs: `vehicle_local_position`, `home_position` and the triplet's float fields.
pub const F_X: int = 0
pub const F_VX: int = 3
pub const F_AX: int = 6
pub const F_HEADING: int = 9
pub const F_DELTA_XY: int = 10
pub const F_DELTA_Z: int = 12
pub const F_DELTA_VXY: int = 13
pub const F_DELTA_VZ: int = 15
pub const F_DELTA_HEADING: int = 16
pub const F_DELTA_DIST_BOTTOM: int = 17
pub const F_DIST_BOTTOM: int = 18
pub const F_REF_ALT: int = 19
pub const F_HOME: int = 20
#: Triplet floats: previous, current, next, each `alt`, `yaw`, `acceptance_radius`, `cruising_speed`.
pub const F_SP: int = 23
pub const SP_ALT: int = 0
pub const SP_YAW: int = 1
pub const SP_ACCEPT: int = 2
pub const SP_CRUISE: int = 3
pub const SP_F_SIZE: int = 4
#: Parameters.
pub const P_XY_CRUISE: int = 35
pub const P_NAV_MC_ALT_RAD: int = 36
pub const P_YAWRAUTO_ACC: int = 37
pub const P_YAWRAUTO_MAX: int = 38
pub const P_MIS_YAW_ERR: int = 39
pub const P_ACC_HOR: int = 40
pub const P_ACC_UP_MAX: int = 41
pub const P_ACC_DOWN_MAX: int = 42
pub const P_JERK_AUTO: int = 43
pub const P_XY_TRAJ_P: int = 44
pub const P_XY_ERR_MAX: int = 45
pub const P_Z_ERR_MAX: int = 46
pub const P_LAND_SPEED: int = 47
pub const P_LAND_CRWL: int = 48
pub const P_LAND_ALT1: int = 49
pub const P_LAND_ALT2: int = 50
pub const P_LAND_ALT3: int = 51
pub const P_Z_V_AUTO_UP: int = 52
pub const P_Z_V_AUTO_DN: int = 53
pub const P_TKO_SPEED: int = 54
pub const P_TKO_RAMP_T: int = 55
pub const P_XY_VEL_MAX: int = 56
pub const P_Z_VEL_MAX_DN: int = 57
pub const P_Z_VEL_MAX_UP: int = 58
#: Outputs: `trajectory_setpoint` and `vehicle_constraints` speeds.
pub const O_POSITION: int = 59
pub const O_VELOCITY: int = 62
pub const O_ACCELERATION: int = 65
pub const O_JERK: int = 68
pub const O_YAW: int = 71
pub const O_YAWSPEED: int = 72
pub const O_SPEED_UP: int = 73
pub const O_SPEED_DOWN: int = 74
#: The previous task's setpoint handed to `activate`.
const L_POS: int = 75
const L_VEL: int = 78
const L_ACC: int = 81
const L_YAW: int = 84
const L_YAWSPEED: int = 85
#: Task state (reset when a task is constructed).
const T_START: int = 86
const T_POS: int = 86
const T_VEL: int = 89
const T_ACC: int = 92
const T_YAW: int = 95
const T_DIST_BOTTOM: int = 96
const T_DIST_GROUND: int = 97
const T_DT: int = 98
const T_POS_SP: int = 99
const T_VEL_SP: int = 102
const T_ACC_SP: int = 105
const T_JERK_SP: int = 108
const T_YAW_SP: int = 111
const T_YAWSPEED_SP: int = 112
const T_CON_UP: int = 113
const T_CON_DN: int = 114
const T_CRUISE: int = 115
const T_ACC_RAD: int = 116
const T_YAW_SP_PREV: int = 117
const T_TRIPLET_YAW: int = 118
const T_UNSMOOTHED: int = 119
const T_LAND_POS: int = 122
const T_INIT_LAND: int = 125
const T_BRAKE_BEST: int = 128
const T_LOCK_XY: int = 129
const T_LIFTOFF: int = 131
const T_TRIP_PREV: int = 134
const T_TRIP_CUR: int = 137
const T_TRIP_NEXT: int = 140
const T_REF_ALT: int = 143
const T_PS: int = 144
const T_HS: int = 202
const T_PIO: int = 219
const T_END: int = 250
#: The manual tasks' slots follow (`jaipx4.manual`).
pub const F_SIZE: int = 346

#: Float64 slots: `ref_lat`, `ref_lon`, the triplet's latitudes and longitudes, the task's
#: projection reference and its MapProjection.
pub const D_REF_LAT: int = 0
pub const D_REF_LON: int = 1
pub const D_SP_LAT: int = 2
pub const D_SP_LON: int = 3
const D_REFERENCE_LAT: int = 8
const D_REFERENCE_LON: int = 9
const D_MP: int = 10
pub const D_SIZE: int = 14

#: Int slots: time, nav state, takeoff state, `vehicle_local_position` timestamps and reset
#: counters, the triplet's types and current timestamp, task index and landing gear out.
pub const I_NOW: int = 0
pub const I_NAV_STATE: int = 1
pub const I_TAKEOFF_STATE: int = 2
pub const I_TIMESTAMP: int = 3
pub const I_REF_TIMESTAMP: int = 4
pub const I_XY_RESET: int = 5
pub const I_VXY_RESET: int = 6
pub const I_Z_RESET: int = 7
pub const I_HAGL_RESET: int = 8
pub const I_VZ_RESET: int = 9
pub const I_HEADING_RESET: int = 10
pub const I_SP_TYPE: int = 11
pub const I_CUR_TIMESTAMP: int = 14
pub const I_TASK: int = 15
pub const I_GEAR_OUT: int = 16
const T_I_START: int = 18
const T_COUNTERS: int = 18
const T_TIME_LAST: int = 24
const T_TYPE: int = 25
const T_TYPE_PREV: int = 26
const T_AIRBORNE: int = 27
const T_BRAKE_TS: int = 28
const T_GEAR: int = 29
const T_CRUISE_TS: int = 30
pub const I_YAW_MODE: int = 31
pub const I_POS_MODE: int = 32
pub const I_ALT_MODE: int = 33
pub const I_SIZE: int = 43

#: Bool slots: `vehicle_local_position` and `home_position` flags, triplet `valid`, want_takeoff out.
pub const B_XY_VALID: int = 0
pub const B_Z_VALID: int = 1
pub const B_V_XY_VALID: int = 2
pub const B_V_Z_VALID: int = 3
pub const B_HEADING_GOOD: int = 4
pub const B_DIST_BOTTOM_VALID: int = 5
pub const B_XY_GLOBAL: int = 6
pub const B_Z_GLOBAL: int = 7
pub const B_HOME_VALID_ALT: int = 8
pub const B_HOME_VALID_LPOS: int = 9
pub const B_SP_VALID: int = 10
pub const B_WANT_TAKEOFF_OUT: int = 13
const T_B_START: int = 14
const T_YAW_GOOD: int = 14
const T_PREV_VALID: int = 15
const T_NEXT_VALID: int = 16
const T_YAW_ALIGNED: int = 17
const T_BRAKING: int = 18
const T_WANT: int = 19
const T_YAW_LOCK: int = 20
const T_CON_WANT: int = 21
const T_B_END: int = 22
pub const B_SIZE: int = 29

@ieee
fn _v(f: list[f32], o: int) -> vec3 {
    let x: f32 = f[o]
    let y: f32 = f[o + 1]
    let z: f32 = f[o + 2]
    return vec3(x, y, z)
}

@ieee
fn _put(f: list[f32], o: int, v: vec3) -> void {
    f[o] = v.x
    f[o + 1] = v.y
    f[o + 2] = v.z
}

@ieee
fn _nan3() -> vec3 {
    let n = _nan()
    return vec3(n, n, n)
}

@ieee
fn _all_finite(v: vec3) -> bool {
    return _finite(v.x) and _finite(v.y) and _finite(v.z)
}

@ieee
fn _sq2(x: f32, y: f32) -> f32 {
    let s: f32 = 0.0
    return s + x * x + y * y
}

@ieee
fn _longer2(x: f32, y: f32, t: f32) -> bool {
    return _sq2(x, y) > t * t
}

@ieee
fn _norm2(x: f32, y: f32) -> f32 {
    return sqrt(_sq2(x, y))
}

@ieee
fn _radians(deg: f32) -> f32 {
    let pi: f32 = 3.141592653589793
    let k: f32 = pi / 180.0
    return deg * k
}

@ieee
fn _sign(x: f32) -> f32 {
    if 0.0 < x { return 1.0 }
    if x < 0.0 { return -1.0 }
    return 0.0
}

@ieee
fn _reset_task(f: list[f32], d: list[float], iv: list[int], b: list[bool]) -> void {
    let n = _nan()
    for k in T_START..T_END { f[k] = 0.0 }
    for k in T_POS_SP..T_CON_DN + 1 { f[k] = n }
    f[T_CRUISE] = n
    f[T_YAW_SP_PREV] = n
    f[T_TRIPLET_YAW] = n
    f[T_REF_ALT] = n
    f[T_HS + VS_MAX_VEL] = 6.283185307179586
    d[D_REFERENCE_LAT] = n
    d[D_REFERENCE_LON] = n
    for k in D_MP..D_SIZE { d[k] = 0.0 }
    for k in T_I_START..I_YAW_MODE { iv[k] = 0 }
    iv[T_TYPE] = SETPOINT_TYPE_IDLE
    iv[T_TYPE_PREV] = SETPOINT_TYPE_IDLE
    for k in T_B_START..T_B_END { b[k] = false }
    man_reset(f, iv, b)
}

@ieee
fn _set_default_constraints(f: list[f32], b: list[bool]) -> void {
    f[T_CON_UP] = f[P_Z_VEL_MAX_UP]
    f[T_CON_DN] = f[P_Z_VEL_MAX_DN]
    b[T_CON_WANT] = false
}

@ieee
fn _evaluate_local_position(f: list[f32], iv: list[int], b: list[bool]) -> void {
    let n = _nan()
    _put(f, T_POS, _nan3())
    _put(f, T_VEL, _nan3())
    f[T_YAW] = n
    f[T_DIST_BOTTOM] = n
    let age = iv[I_NOW] - iv[I_TIMESTAMP]
    if age >= 0 and age < TIMEOUT_US {
        f[T_YAW] = f[F_HEADING]
        b[T_YAW_GOOD] = b[B_HEADING_GOOD]
        if b[B_XY_VALID] {
            f[T_POS] = f[F_X]
            f[T_POS + 1] = f[F_X + 1]
        }
        if b[B_Z_VALID] { f[T_POS + 2] = f[F_X + 2] }
        if b[B_V_XY_VALID] {
            f[T_VEL] = f[F_VX]
            f[T_VEL + 1] = f[F_VX + 1]
        }
        if b[B_V_Z_VALID] { f[T_VEL + 2] = f[F_VX + 2] }
        if b[B_V_XY_VALID] {
            f[T_ACC] = f[F_AX]
            f[T_ACC + 1] = f[F_AX + 1]
        }
        if b[B_V_Z_VALID] { f[T_ACC + 2] = f[F_AX + 2] }
        let db: f32 = f[F_DIST_BOTTOM]
        if b[B_DIST_BOTTOM_VALID] and _finite(db) { f[T_DIST_BOTTOM] = db }
    }
}

@ieee
fn _base_update_initialize(f: list[f32], iv: list[int], b: list[bool]) -> bool {
    let now = iv[I_NOW]
    var diff = now - iv[T_TIME_LAST]
    if diff < 0 or diff > TIMEOUT_US { diff = TIMEOUT_US }
    let df: f32 = diff
    let us: f32 = 1000000.0
    f[T_DT] = df / us
    iv[T_TIME_LAST] = now
    _evaluate_local_position(f, iv, b)
    man_base_inputs(f, iv)
    let db: f32 = f[T_DIST_BOTTOM]
    let z: f32 = f[T_POS + 2]
    if _finite(db) {
        f[T_DIST_GROUND] = db
    } elif b[B_HOME_VALID_ALT] {
        let hz: f32 = f[F_HOME + 2]
        f[T_DIST_GROUND] = -(z - hz)
    } else {
        f[T_DIST_GROUND] = -z
    }
    return true
}

@ieee
fn _base_activate(f: list[f32], iv: list[int], b: list[bool]) -> void {
    let n = _nan()
    for k in T_POS_SP..T_YAWSPEED_SP + 1 { f[k] = n }
    _set_default_constraints(f, b)
    for k in 0..6 { iv[T_COUNTERS + k] = iv[I_XY_RESET + k] }
    iv[T_GEAR] = GEAR_KEEP
}

@ieee
fn _update_traj_constraints(f: list[f32], iv: list[int], b: list[bool]) -> void {
    let ps = T_PS
    f[ps + PS_ERR_XY] = f[P_XY_ERR_MAX]
    f[ps + PS_ERR_Z] = f[P_Z_ERR_MAX]
    f[ps + PS_ALT_RAD] = f[P_NAV_MC_ALT_RAD]
    f[ps + PS_CRUISE] = f[T_CRUISE]
    f[ps + PS_TRAJ_P] = f[P_XY_TRAJ_P]
    f[ps + PS_ACC_RAD] = f[T_ACC_RAD]
    let ox = ps + PS_TRAJ
    let oy = ox + VS_SIZE
    let oz = oy + VS_SIZE
    f[ox + VS_MAX_ACCEL] = f[P_ACC_HOR]
    f[oy + VS_MAX_ACCEL] = f[P_ACC_HOR]
    f[ox + VS_MAX_VEL] = f[P_XY_VEL_MAX]
    f[oy + VS_MAX_VEL] = f[P_XY_VEL_MAX]
    f[ox + VS_MAX_JERK] = f[P_JERK_AUTO]
    f[oy + VS_MAX_JERK] = f[P_JERK_AUTO]
    f[oz + VS_MAX_JERK] = f[P_JERK_AUTO]
    let uz: f32 = f[T_UNSMOOTHED + 2]
    if b[T_BRAKING] {
        let g: f32 = ONE_G
        f[ox + VS_MAX_ACCEL] = g
        f[oy + VS_MAX_ACCEL] = g
        f[oz + VS_MAX_ACCEL] = g
        f[ox + VS_MAX_JERK] = g
        f[oy + VS_MAX_JERK] = g
        f[oz + VS_MAX_JERK] = g
    } elif uz < 0.0 {
        var z_acc: f32 = f[P_ACC_UP_MAX]
        var z_vel: f32 = f[P_Z_V_AUTO_UP]
        let dg: f32 = f[T_DIST_GROUND]
        let alt1: f32 = f[P_LAND_ALT1]
        if iv[T_TYPE] == SETPOINT_TYPE_TAKEOFF and dg < alt1 {
            let tko: f32 = f[P_TKO_SPEED]
            let ramp: f32 = f[P_TKO_RAMP_T]
            z_vel = tko
            z_acc = _min(z_acc, tko / ramp)
            let n = _nan()
            let pz: f32 = f[T_POS + 2]
            ps_force(f, ps, VS_X, vec3(n, n, pz))
        }
        f[oz + VS_MAX_VEL] = z_vel
        f[oz + VS_MAX_ACCEL] = z_acc
    } else {
        f[oz + VS_MAX_ACCEL] = f[P_ACC_DOWN_MAX]
        f[oz + VS_MAX_VEL] = f[P_Z_V_AUTO_DN]
    }
    let k: f32 = 1.2
    let dn: f32 = f[P_Z_V_AUTO_DN]
    let up: f32 = f[P_Z_V_AUTO_UP]
    let cdn: f32 = f[T_CON_DN]
    let cup: f32 = f[T_CON_UP]
    f[T_CON_DN] = _max(cdn, k * dn)
    f[T_CON_UP] = _max(cup, k * up)
}

@ieee
fn _auto_activate(f: list[f32], d: list[float], iv: list[int], b: list[bool]) -> void {
    _base_activate(f, iv, b)
    let pos = _v(f, T_POS)
    let vel = _v(f, T_VEL)
    let acc = _v(f, T_ACC)
    _put(f, T_POS_SP, pos)
    _put(f, T_VEL_SP, vel)
    f[T_YAW_SP] = f[T_YAW]
    f[T_YAWSPEED_SP] = 0.0
    f[T_TRIPLET_YAW] = _nan()
    var pp = _v(f, L_POS)
    var vp = _v(f, L_VEL)
    var ap = _v(f, L_ACC)
    if not _finite(pp.x) { pp = vec3(pos.x, pp.y, pp.z) }
    if not _finite(pp.y) { pp = vec3(pp.x, pos.y, pp.z) }
    if not _finite(pp.z) { pp = vec3(pp.x, pp.y, pos.z) }
    if not _finite(vp.x) { vp = vec3(vel.x, vp.y, vp.z) }
    if not _finite(vp.y) { vp = vec3(vp.x, vel.y, vp.z) }
    if not _finite(vp.z) { vp = vec3(vp.x, vp.y, vel.z) }
    if not _finite(ap.x) { ap = vec3(acc.x, ap.y, ap.z) }
    if not _finite(ap.y) { ap = vec3(ap.x, acc.y, ap.z) }
    if not _finite(ap.z) { ap = vec3(ap.x, ap.y, acc.z) }
    ps_reset(f, T_PS, ap, vp, pp)
    let ly: f32 = f[L_YAW]
    let lys: f32 = f[L_YAWSPEED]
    let yaw: f32 = f[T_YAW]
    f[T_YAW_SP_PREV] = ly
    hs_reset(f, T_HS, if _finite(ly) { ly } else { yaw }, if _finite(lys) { lys } else { 0.0 })
    _update_traj_constraints(f, iv, b)
    b[T_BRAKING] = false
    iv[T_CRUISE_TS] = 0
    let n = _nan()
    f[T_LOCK_XY] = n
    f[T_LOCK_XY + 1] = n
}

@ieee
fn _activate(f: list[f32], d: list[float], iv: list[int], b: list[bool]) -> void {
    if iv[I_TASK] == TASK_AUTO {
        _auto_activate(f, d, iv, b)
    } elif iv[I_TASK] == TASK_DESCEND {
        _base_activate(f, iv, b)
        iv[T_GEAR] = GEAR_DOWN
    } else {
        _base_activate(f, iv, b)
        man_activate(f, iv, b, iv[I_TASK])
    }
}

@ieee
fn _reactivate(f: list[f32], d: list[float], iv: list[int], b: list[bool]) -> void {
    let n = _nan()
    let vz: f32 = f[T_VEL_SP + 2]
    _put(f, L_POS, _nan3())
    _put(f, L_VEL, vec3(n, n, vz))
    _put(f, L_ACC, vec3(0.0, 0.0, 0.0))
    f[L_YAW] = n
    f[L_YAWSPEED] = n
    _activate(f, d, iv, b)
    if iv[I_TASK] == TASK_AUTO {
        let pos = _v(f, T_POS)
        ps_reset(f, T_PS, vec3(0.0, 0.0, 0.0), vec3(0.0, 0.0, 0.7), pos)
    }
}

@ieee
fn _evaluate_global_reference(f: list[f32], d: list[float], iv: list[int], b: list[bool]) -> bool {
    let ref_alt: f32 = f[T_REF_ALT]
    if iv[I_REF_TIMESTAMP] == 0 and _finite(ref_alt) { return true }
    var ref_lat: float = d[D_REF_LAT]
    var ref_lon: float = d[D_REF_LON]
    f[T_REF_ALT] = f[F_REF_ALT]
    if not b[B_Z_GLOBAL] { f[T_REF_ALT] = 0.0 }
    if not b[B_XY_GLOBAL] {
        ref_lat = 0.0
        ref_lon = 0.0
    }
    let rl: float = d[D_REFERENCE_LAT]
    let rn: float = d[D_REFERENCE_LON]
    let same = fabs(ref_lat - rl) <= 0.0 and fabs(ref_lon - rn) <= 0.0
    if not same {
        map_init(d, D_MP, ref_lat, ref_lon)
        d[D_REFERENCE_LAT] = ref_lat
        d[D_REFERENCE_LON] = ref_lon
    }
    let ra: f32 = f[T_REF_ALT]
    return _finite(ra) and ref_lat - ref_lat == 0.0 and ref_lon - ref_lon == 0.0
}

@ieee
fn _sp_finite(f: list[f32], d: list[float], k: int) -> bool {
    let lat: float = d[D_SP_LAT + 2 * k]
    let lon: float = d[D_SP_LON + 2 * k]
    let alt: f32 = f[F_SP + k * SP_F_SIZE + SP_ALT]
    return lat - lat == 0.0 and lon - lon == 0.0 and _finite(alt)
}

@ieee
fn _project_sp(f: list[f32], d: list[float], k: int, out: int) -> void {
    let lat: float = d[D_SP_LAT + 2 * k]
    let lon: float = d[D_SP_LON + 2 * k]
    map_project(d, D_MP, lat, lon, f, out)
    let alt: f32 = f[F_SP + k * SP_F_SIZE + SP_ALT]
    let ref_alt: f32 = f[T_REF_ALT]
    f[out + 2] = -(alt - ref_alt)
}

@ieee
fn _heading_from(f: list[f32], vx: f32, vy: f32) -> bool {
    let n2: f32 = _sq2(vx, vy)
    let lim: f32 = 1e-3
    if _finite(n2) and n2 > lim * lim {
        let k: f32 = 1.0 / sqrt(n2)
        let x: f32 = vx * k
        let y: f32 = vy * k
        f[T_YAW_SP] = _sign(y) * wrap_pi(acosf(x))
        return true
    }
    return false
}

@ieee
fn _set_heading_from_mode(f: list[f32], iv: list[int], b: list[bool]) -> void {
    let mode = iv[I_YAW_MODE]
    var vx: f32 = 0.0
    var vy: f32 = 0.0
    let px: f32 = f[T_POS]
    let py: f32 = f[T_POS + 1]
    if mode == 0 or mode == 4 {
        let cx: f32 = f[T_TRIP_CUR]
        let cy: f32 = f[T_TRIP_CUR + 1]
        vx = cx - px
        vy = cy - py
    } elif mode == 1 {
        if b[B_HOME_VALID_LPOS] {
            let hx: f32 = f[F_HOME]
            let hy: f32 = f[F_HOME + 1]
            vx = hx - px
            vy = hy - py
        }
    } elif mode == 2 {
        if b[B_HOME_VALID_LPOS] {
            let hx: f32 = f[F_HOME]
            let hy: f32 = f[F_HOME + 1]
            vx = px - hx
            vy = py - hy
        }
    } elif mode == 3 {
        vx = _nan()
        vy = _nan()
    }
    if _finite(vx) and _finite(vy) {
        let r: f32 = f[T_ACC_RAD]
        if _longer2(vx, vy, r) {
            if _heading_from(f, vx, vy) { b[T_YAW_LOCK] = true }
        }
        if not b[T_YAW_LOCK] {
            f[T_YAW_SP] = f[T_YAW]
            b[T_YAW_LOCK] = true
        }
    } else {
        b[T_YAW_LOCK] = false
        f[T_YAW_SP] = _nan()
    }
    f[T_YAWSPEED_SP] = _nan()
}

@ieee
fn _evaluate_triplet(f: list[f32], d: list[float], iv: list[int], b: list[bool]) -> bool {
    let cur = F_SP + SP_F_SIZE
    let cur_alt: f32 = f[cur + SP_ALT]
    if not b[B_SP_VALID + 1] or not _finite(cur_alt) {
        let pos = _v(f, T_POS)
        _put(f, T_TRIP_PREV, pos)
        _put(f, T_TRIP_CUR, pos)
        _put(f, T_TRIP_NEXT, pos)
        iv[T_TYPE] = SETPOINT_TYPE_LOITER
        f[T_YAW_SP] = f[T_YAW]
        f[T_YAWSPEED_SP] = _nan()
        f[T_ACC_RAD] = f[cur + SP_ACCEPT]
        return true
    }
    iv[T_TYPE] = iv[I_SP_TYPE + 1]
    let cruise_in: f32 = f[cur + SP_CRUISE]
    if _finite(cruise_in) and iv[I_CUR_TIMESTAMP] > iv[T_CRUISE_TS] { f[T_CRUISE] = cruise_in }
    let mc: f32 = f[T_CRUISE]
    if not _finite(mc) or mc < FLT_EPS { f[T_CRUISE] = f[P_XY_CRUISE] }
    let mc2: f32 = f[T_CRUISE]
    let vmax: f32 = f[P_XY_VEL_MAX]
    f[T_CRUISE] = _min(mc2, vmax)
    let lat: float = d[D_SP_LAT + 2]
    let lon: float = d[D_SP_LON + 2]
    var tx: f32 = 0.0
    var ty: f32 = 0.0
    if not lat - lat == 0.0 or not lon - lon == 0.0 {
        let lx: f32 = f[T_LOCK_XY]
        let ly: f32 = f[T_LOCK_XY + 1]
        if not (_finite(lx) and _finite(ly)) {
            let px: f32 = f[T_POS]
            let py: f32 = f[T_POS + 1]
            f[T_LOCK_XY] = px
            f[T_LOCK_XY + 1] = py
            tx = px
            ty = py
        } else {
            tx = lx
            ty = ly
        }
    } else {
        let n = _nan()
        f[T_LOCK_XY] = n
        f[T_LOCK_XY + 1] = n
        map_project(d, D_MP, lat, lon, f, T_PIO)
        tx = f[T_PIO]
        ty = f[T_PIO + 1]
    }
    let ref_alt: f32 = f[T_REF_ALT]
    let tz: f32 = -(cur_alt - ref_alt)
    let changed_validity = b[T_PREV_VALID] != b[B_SP_VALID] or b[T_NEXT_VALID] != b[B_SP_VALID + 2]
    let c = _v(f, T_TRIP_CUR)
    let eps: f32 = 0.001
    let same = _all_finite(c) and
        fabs(c.x - tx) < eps and
        fabs(c.y - ty) < eps and
        fabs(c.z - tz) < eps and
        not changed_validity
    if not same {
        _put(f, T_TRIP_CUR, vec3(tx, ty, tz))
        f[T_ACC_RAD] = f[cur + SP_ACCEPT]
        let pos = _v(f, T_POS)
        if not (_finite(tx) and _finite(ty)) {
            f[T_TRIP_CUR] = pos.x
            f[T_TRIP_CUR + 1] = pos.y
        }
        if not _finite(tz) { f[T_TRIP_CUR + 2] = pos.z }
        if _sp_finite(f, d, 0) and b[B_SP_VALID] {
            _project_sp(f, d, 0, T_TRIP_PREV)
        } else {
            for k in 0..3 { f[T_TRIP_PREV + k] = f[T_TRIP_CUR + k] }
        }
        b[T_PREV_VALID] = b[B_SP_VALID]
        if iv[T_TYPE] == SETPOINT_TYPE_LOITER {
            for k in 0..3 { f[T_TRIP_NEXT + k] = f[T_TRIP_CUR + k] }
        } elif _sp_finite(f, d, 2) and b[B_SP_VALID + 2] {
            _project_sp(f, d, 2, T_TRIP_NEXT)
        } else {
            for k in 0..3 { f[T_TRIP_NEXT + k] = f[T_TRIP_CUR + k] }
        }
        b[T_NEXT_VALID] = b[B_SP_VALID + 2]
    }
    if not b[T_YAW_GOOD] {
        b[T_YAW_LOCK] = false
        f[T_YAW_SP] = _nan()
        f[T_YAWSPEED_SP] = 0.0
        f[T_TRIPLET_YAW] = _nan()
    } else {
        let tyaw: f32 = f[cur + SP_YAW]
        if _finite(tyaw) {
            f[T_YAW_SP] = tyaw
            f[T_YAWSPEED_SP] = _nan()
        } elif iv[T_TYPE] != SETPOINT_TYPE_LAND or iv[T_TYPE_PREV] != SETPOINT_TYPE_LAND {
            _set_heading_from_mode(f, iv, b)
        }
        f[T_TRIPLET_YAW] = tyaw
    }
    return true
}

@ieee
fn _auto_update_initialize(f: list[f32], d: list[float], iv: list[int], b: list[bool]) -> bool {
    var ret = _base_update_initialize(f, iv, b)
    ret = ret and _evaluate_global_reference(f, d, iv, b) and _evaluate_triplet(f, d, iv, b)
    return ret and _all_finite(_v(f, T_POS)) and _all_finite(_v(f, T_VEL))
}

@ieee
fn _check_ekf_resets(f: list[f32], iv: list[int], is_auto: bool) -> void {
    let n = _nan()
    let ps = T_PS
    if iv[I_XY_RESET] != iv[T_COUNTERS] {
        if is_auto {
            let px: f32 = f[T_POS]
            let py: f32 = f[T_POS + 1]
            ps_force(f, ps, VS_X, vec3(px, py, n))
            let lx: f32 = f[T_LIFTOFF]
            let ly: f32 = f[T_LIFTOFF + 1]
            if _finite(lx) and _finite(ly) {
                let dx: f32 = f[F_DELTA_XY]
                let dy: f32 = f[F_DELTA_XY + 1]
                f[T_LIFTOFF] = lx + dx
                f[T_LIFTOFF + 1] = ly + dy
            }
        }
        iv[T_COUNTERS] = iv[I_XY_RESET]
    }
    if iv[I_VXY_RESET] != iv[T_COUNTERS + 1] {
        if is_auto {
            let vx: f32 = f[T_VEL]
            let vy: f32 = f[T_VEL + 1]
            ps_force(f, ps, VS_V, vec3(vx, vy, n))
        }
        iv[T_COUNTERS + 1] = iv[I_VXY_RESET]
    }
    if iv[I_Z_RESET] != iv[T_COUNTERS + 2] {
        if is_auto {
            let pz: f32 = f[T_POS + 2]
            ps_force(f, ps, VS_X, vec3(n, n, pz))
            let lz: f32 = f[T_LIFTOFF + 2]
            let dz: f32 = f[F_DELTA_Z]
            if _finite(lz) { f[T_LIFTOFF + 2] = lz + dz }
        }
        iv[T_COUNTERS + 2] = iv[I_Z_RESET]
    }
    if iv[I_HAGL_RESET] != iv[T_COUNTERS + 3] {
        iv[T_COUNTERS + 3] = iv[I_HAGL_RESET]
        f[T_DIST_BOTTOM] = n
    }
    if iv[I_VZ_RESET] != iv[T_COUNTERS + 4] {
        if is_auto {
            let vz: f32 = f[T_VEL + 2]
            ps_force(f, ps, VS_V, vec3(n, n, vz))
        }
        iv[T_COUNTERS + 4] = iv[I_VZ_RESET]
    }
    if iv[I_HEADING_RESET] != iv[T_COUNTERS + 5] {
        if is_auto {
            let dpsi: f32 = f[F_DELTA_HEADING]
            let prev: f32 = f[T_YAW_SP_PREV]
            f[T_YAW_SP_PREV] = wrap_pi(prev + dpsi)
            let h: f32 = f[T_HS + VS_V]
            hs_reset(f, T_HS, h + dpsi, n)
            let ysp: f32 = f[T_YAW_SP]
            if _finite(ysp) { f[T_YAW_SP] = wrap_pi(ysp + dpsi) }
        }
        iv[T_COUNTERS + 5] = iv[I_HEADING_RESET]
    }
}

@ieee
fn _interpolate(value: f32, x_low: f32, x_high: f32, y_low: f32, y_high: f32) -> f32 {
    if value <= x_low { return y_low }
    if value > x_high { return y_high }
    let a: f32 = (y_high - y_low) / (x_high - x_low)
    let c: f32 = y_low - a * x_low
    return a * value + c
}

@ieee
fn _prepare_land(f: list[f32], iv: list[int]) -> void {
    let n = _nan()
    _put(f, T_VEL_SP, _nan3())
    let dg: f32 = f[T_DIST_GROUND]
    var vs = _interpolate(dg, f[P_LAND_ALT2], f[P_LAND_ALT1], f[P_LAND_SPEED], f[P_Z_VEL_MAX_DN])
    let db: f32 = f[T_DIST_BOTTOM]
    let alt3: f32 = f[P_LAND_ALT3]
    if _finite(db) and db <= alt3 { vs = f[P_LAND_CRWL] }
    let cx: f32 = f[T_TRIP_CUR]
    let cy: f32 = f[T_TRIP_CUR + 1]
    if iv[T_TYPE_PREV] != SETPOINT_TYPE_LAND { _put(f, T_INIT_LAND, vec3(cx, cy, n)) }
    _put(f, T_LAND_POS, vec3(cx, cy, n))
    if not _finite(cx) {
        f[T_LAND_POS] = f[T_POS]
        f[T_LAND_POS + 1] = f[T_POS + 1]
    }
    for k in 0..3 { f[T_POS_SP + k] = f[T_LAND_POS + k] }
    f[T_VEL_SP + 2] = vs
    iv[T_GEAR] = GEAR_DOWN
}

@ieee
fn _check_emergency_braking(f: list[f32], iv: list[int], b: list[bool]) -> void {
    let vel = _v(f, T_VEL)
    let tv = ps_state(f, T_PS, VS_V)
    let now = iv[I_NOW]
    let vxy = _norm2(vel.x, vel.y)
    if not b[T_BRAKING] {
        let factor: f32 = 1.3
        let k: f32 = 1.2
        let speed_down = _max(vel.z, tv.z)
        let speed_up = -_min(vel.z, tv.z)
        let speed_h = _max(vxy, _norm2(tv.x, tv.y))
        let max_dn = _max(f[P_Z_VEL_MAX_DN], k * f[P_Z_V_AUTO_DN])
        let max_up: f32 = f[P_Z_VEL_MAX_UP]
        let max_h: f32 = f[P_XY_VEL_MAX]
        let vertical = speed_down > factor * max_dn or speed_up > factor * max_up
        let horizontal = speed_h > factor * max_h
        if vertical or horizontal {
            b[T_BRAKING] = true
            ps_force(f, T_PS, VS_V, vel)
            f[T_BRAKE_BEST] = _max(fabs(vel.z), vxy)
            iv[T_BRAKE_TS] = now
        }
    } else {
        let slow = -1.0 <= vel.z and vel.z <= 1.0 and not _longer2(vel.x, vel.y, 1.0)
        let speed = _max(fabs(vel.z), vxy)
        let best: f32 = f[T_BRAKE_BEST]
        let half: f32 = 0.5
        if speed < best - half {
            f[T_BRAKE_BEST] = speed
            iv[T_BRAKE_TS] = now
        }
        let stuck = now > iv[T_BRAKE_TS] + 3000000
        if slow or stuck {
            b[T_BRAKING] = false
            ps_force(f, T_PS, VS_A, vec3(0.0, 0.0, 0.0))
        }
    }
}

@ieee
fn _smooth_yaw(f: list[f32], b: list[bool]) -> void {
    let rate_max = _radians(f[P_YAWRAUTO_MAX])
    f[T_HS + VS_MAX_ACCEL] = rate_max
    f[T_HS + VS_MAX_JERK] = _radians(f[P_YAWRAUTO_ACC])
    b[T_YAW_ALIGNED] = true
    let ysp: f32 = f[T_YAW_SP]
    if _finite(ysp) {
        let dt: f32 = f[T_DT]
        hs_update(f, T_HS, ysp, dt)
        let h: f32 = f[T_HS + VS_V]
        f[T_YAW_SP] = h
        f[T_YAWSPEED_SP] = f[T_HS + VS_A]
        b[T_YAW_ALIGNED] = fabs(wrap_pi(ysp - h)) < _radians(f[P_MIS_YAW_ERR])
    } else {
        let yaw: f32 = f[T_YAW]
        hs_reset(f, T_HS, yaw, 0.0)
    }
    f[T_YAW_SP_PREV] = f[T_YAW_SP]
    let ys: f32 = f[T_YAWSPEED_SP]
    if _finite(ys) { b[T_YAW_ALIGNED] = b[T_YAW_ALIGNED] and fabs(ys) < rate_max }
}

@ieee
fn _auto_update(f: list[f32], d: list[float], iv: list[int], b: list[bool]) -> bool {
    _check_ekf_resets(f, iv, true)
    _set_default_constraints(f, b)
    let n = _nan()
    let t = iv[T_TYPE]
    if iv[T_TYPE_PREV] == SETPOINT_TYPE_IDLE { _put(f, T_ACC_SP, _nan3()) }
    let dg: f32 = f[T_DIST_GROUND]
    if dg > 2.0 { iv[T_GEAR] = GEAR_UP }
    let pos = _v(f, T_POS)
    let vel = _v(f, T_VEL)
    if t == SETPOINT_TYPE_IDLE {
        _put(f, T_POS_SP, _nan3())
        _put(f, T_VEL_SP, _nan3())
        _put(f, T_ACC_SP, vec3(0.0, 0.0, 100.0))
    } elif t == SETPOINT_TYPE_LAND {
        _prepare_land(f, iv)
    } elif t == SETPOINT_TYPE_VELOCITY {
        _put(f, T_POS_SP, vec3(n, n, pos.z))
        let m: f32 = _norm2(vel.x, vel.y)
        let eps: f32 = 1e-5
        var ux: f32 = 0.0
        var uy: f32 = 0.0
        if m > eps {
            let k: f32 = 1.0 / m
            ux = vel.x * k
            uy = vel.y * k
        }
        let cruise: f32 = f[T_CRUISE]
        _put(f, T_VEL_SP, vec3(ux * cruise, uy * cruise, n))
    } elif t == SETPOINT_TYPE_TAKEOFF {
        for k in 0..3 { f[T_POS_SP + k] = f[T_TRIP_CUR + k] }
        _put(f, T_VEL_SP, _nan3())
        if iv[T_TYPE_PREV] != SETPOINT_TYPE_TAKEOFF {
            _put(f, T_LIFTOFF, _nan3())
            iv[T_AIRBORNE] = 0
        }
        if iv[I_TAKEOFF_STATE] < 5 {
            _put(f, T_LIFTOFF, pos)
            ps_force(f, T_PS, VS_X, vec3(pos.x, pos.y, n))
            iv[T_AIRBORNE] = 0
        } elif iv[T_AIRBORNE] == 0 {
            iv[T_AIRBORNE] = iv[I_NOW]
        }
        let lift = _v(f, T_LIFTOFF)
        if _finite(lift.x) and _finite(lift.y) {
            f[T_POS_SP] = lift.x
            f[T_POS_SP + 1] = lift.y
        }
        if _finite(lift.z) and lift.z - pos.z < 1.0 {
            ps_force(f, T_PS, VS_V, vec3(vel.x, vel.y, n))
        }
    } else {
        for k in 0..3 { f[T_POS_SP + k] = f[T_TRIP_CUR + k] }
        _put(f, T_VEL_SP, _nan3())
    }
    _check_emergency_braking(f, iv, b)
    let cur = _v(f, T_TRIP_CUR)
    let prev = _v(f, T_TRIP_PREV)
    let pos_sp = _v(f, T_POS_SP)
    var w0 = prev
    var w2 = _v(f, T_TRIP_NEXT)
    if t == SETPOINT_TYPE_POSITION {
        let leg = cur - prev
        let s: f32 = 0.0
        let ln: f32 = sqrt(s + leg.x * leg.x + leg.y * leg.y + leg.z * leg.z)
        let eps: f32 = 1e-5
        var u = vec3(0.0, 0.0, 0.0)
        if ln > eps { u = leg * (1.0 / ln) }
        let r = cur - pos
        let along: f32 = s + u.x * r.x + u.y * r.y + u.z * r.z
        if along < 0.0 { w0 = pos }
    }
    let dm = cur - pos_sp
    let xy_mod = _longer2(dm.x, dm.y, FLT_EPS)
    let z_mod = _finite(pos_sp.z) and fabs(dm.z) > FLT_EPS
    if xy_mod or z_mod { w2 = pos_sp }
    let wait_yaw = iv[I_YAW_MODE] == 4 and not b[T_YAW_ALIGNED]
    let force_zero = wait_yaw or b[T_BRAKING]
    _update_traj_constraints(f, iv, b)
    if b[T_BRAKING] { ps_force(f, T_PS, VS_X, pos) }
    let io = T_PIO
    _put(f, io + PI_POS, pos)
    _put(f, io + PI_WP, w0)
    _put(f, io + PI_WP + 3, pos_sp)
    _put(f, io + PI_WP + 6, w2)
    for k in 0..3 { f[io + PI_FF + k] = f[T_VEL_SP + k] }
    f[io + PI_DT] = f[T_DT]
    ps_generate(f, T_PS, io, false, force_zero)
    for k in 0..3 {
        f[T_JERK_SP + k] = f[io + PO_JERK + k]
        f[T_ACC_SP + k] = f[io + PO_ACC + k]
        f[T_VEL_SP + k] = f[io + PO_VEL + k]
        f[T_POS_SP + k] = f[io + PO_POS + k]
        f[T_UNSMOOTHED + k] = f[io + PO_UNSMOOTHED + k]
    }
    let uz: f32 = f[T_UNSMOOTHED + 2]
    let lim: f32 = -0.3
    b[T_WANT] = uz < lim
    let ysp: f32 = f[T_YAW_SP]
    let ys: f32 = f[T_YAWSPEED_SP]
    if not _finite(ysp) and not _finite(ys) {
        let vx: f32 = f[T_VEL_SP]
        let vy: f32 = f[T_VEL_SP + 1]
        let tx: f32 = cur.x - pos.x
        let ty: f32 = cur.y - pos.y
        let along = _longer2(vx, vy, 0.1) and _longer2(tx, ty, 2.0)
        if along {
            _heading_from(f, vx, vy)
        } else {
            f[T_YAW_SP] = f[T_YAW_SP_PREV]
        }
    }
    iv[T_TYPE_PREV] = t
    _smooth_yaw(f, b)
    b[T_CON_WANT] = b[T_WANT]
    return true
}

@ieee
fn _descend_update(f: list[f32], iv: list[int]) -> bool {
    _check_ekf_resets(f, iv, false)
    let vz: f32 = f[T_VEL + 2]
    if _finite(vz) {
        f[T_VEL_SP + 2] = f[P_LAND_SPEED]
        f[T_ACC_SP + 2] = _nan()
    } else {
        f[T_VEL_SP + 2] = _nan()
        f[T_ACC_SP + 2] = 0.3
    }
    f[T_ACC_SP] = 0.0
    f[T_ACC_SP + 1] = 0.0
    f[T_YAWSPEED_SP] = _nan()
    let ysp: f32 = f[T_YAW_SP]
    if not _finite(ysp) { f[T_YAW_SP] = f[T_YAW] }
    return true
}

@ieee
fn _update_initialize(f: list[f32], d: list[float], iv: list[int], b: list[bool]) -> bool {
    let task = iv[I_TASK]
    if task == TASK_AUTO { return _auto_update_initialize(f, d, iv, b) }
    let ret = _base_update_initialize(f, iv, b)
    if task == TASK_DESCEND { return ret }
    return man_update_initialize(f, iv, b, task) and ret
}

@ieee
fn _switch_task(f: list[f32], d: list[float], iv: list[int], b: list[bool], idx: int) -> bool {
    if idx == iv[I_TASK] { return true }
    let n = _nan()
    if iv[I_TASK] == TASK_NONE {
        for k in L_POS..L_YAWSPEED + 1 { f[k] = n }
    } else {
        for k in 0..9 { f[L_POS + k] = f[T_POS_SP + k] }
        f[L_YAW] = f[T_YAW_SP]
        f[L_YAWSPEED] = f[T_YAWSPEED_SP]
    }
    iv[I_TASK] = TASK_NONE
    if idx == TASK_NONE { return true }
    _reset_task(f, d, iv, b)
    iv[I_TASK] = idx
    if not _update_initialize(f, d, iv, b) {
        iv[I_TASK] = TASK_NONE
        return false
    }
    _activate(f, d, iv, b)
    return true
}

#: One FlightModeManager cycle on the inputs in the buffers: choose the task for `I_NAV_STATE` as
#: `start_flight_task` does (FlightTaskAuto for the auto states; on POSCTL or a failure the MPC_POS_MODE
#: position task, then on ALTCTL or a failure the altitude task, then FlightTaskDescend), run it, write `trajectory_setpoint` and `vehicle_constraints` to the `O_*` slots, and
#: re-activate the task while the takeoff state is below ramp-up.
@compile
@ieee
pub fn manager_step(f: list[f32], d: list[float], iv: list[int], b: list[bool]) -> void {
    let nav = iv[I_NAV_STATE]
    let descend = nav == NAVIGATION_STATE_DESCEND
    let auto_on = nav == NAVIGATION_STATE_AUTO_MISSION or
        nav == NAVIGATION_STATE_AUTO_LOITER or
        nav == NAVIGATION_STATE_AUTO_RTL or
        nav == NAVIGATION_STATE_AUTO_TAKEOFF or
        nav == NAVIGATION_STATE_AUTO_LAND or
        nav == NAVIGATION_STATE_AUTO_PRECLAND or
        nav == NAVIGATION_STATE_GUIDED_COURSE or
        nav == NAVIGATION_STATE_AUTO_VTOL_TAKEOFF or
        descend
    var found = false
    var failure = false
    if auto_on and not descend {
        found = true
        failure = not _switch_task(f, d, iv, b, TASK_AUTO)
    }
    if nav == NAVIGATION_STATE_POSCTL or failure {
        found = true
        let idx = if iv[I_POS_MODE] == 0 { TASK_MANUAL_POSITION } else { TASK_MANUAL_ACCELERATION }
        failure = not _switch_task(f, d, iv, b, idx)
    }
    if nav == NAVIGATION_STATE_ALTCTL or failure {
        found = true
        let idx = if iv[I_POS_MODE] == 0 {
            TASK_MANUAL_ALTITUDE
        } else {
            TASK_MANUAL_ALTITUDE_SMOOTH_VEL
        }
        failure = not _switch_task(f, d, iv, b, idx)
    }
    if descend or failure {
        found = true
        failure = not _switch_task(f, d, iv, b, TASK_DESCEND)
    }
    if failure or not found { _switch_task(f, d, iv, b, TASK_NONE) }
    let n = _nan()
    for k in O_POSITION..O_SPEED_DOWN + 1 { f[k] = n }
    b[B_WANT_TAKEOFF_OUT] = false
    iv[I_GEAR_OUT] = GEAR_KEEP
    let task = iv[I_TASK]
    if task == TASK_NONE { return }
    var ok = _update_initialize(f, d, iv, b)
    if ok {
        if task == TASK_AUTO {
            ok = _auto_update(f, d, iv, b)
        } elif task == TASK_DESCEND {
            ok = _descend_update(f, iv)
        } else {
            ok = man_update(f, iv, b, task)
        }
    }
    if ok {
        for k in 0..14 { f[O_POSITION + k] = f[T_POS_SP + k] }
        f[O_SPEED_UP] = f[T_CON_UP]
        f[O_SPEED_DOWN] = f[T_CON_DN]
        b[B_WANT_TAKEOFF_OUT] = b[T_CON_WANT]
    }
    if iv[I_TAKEOFF_STATE] < 4 { _reactivate(f, d, iv, b) }
    iv[I_GEAR_OUT] = iv[T_GEAR]
}
