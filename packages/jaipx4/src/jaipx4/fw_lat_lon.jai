#: JaiPX4 fixed-wing lateral and longitudinal controller glue: PX4's fw_lateral_longitudinal_control module. It turns
#: the setpoints of the mode manager (altitude or height rate, airspeed, course or airspeed direction or lateral
#: acceleration) into an attitude and thrust setpoint through TECS (`jaipx4.tecs`), the NPFG heading controller
#: (`jaipx4.npfg`) and the performance model (`jaipx4.fw_perf`), with the module's own airspeed setpoint slew,
#: controller configuration, wind and guidance quality handling, flight phase estimate and roll limits.
#: Port of PX4 src/modules/fw_lateral_longitudinal_control, Copyright (c) PX4 Development Team, BSD-3-Clause (see packages/jaipx4/NOTICE-PX4).
#: Not ported: fuel tank compensation (needs the fuel_tank_status topic) and the roll command warning event.
from std.linalg import f32, zeros32, round32
from std.math import fabs, sqrt, tan, atan, atan2, asin, cos, sin
from jaipx4.fmath import finite as _finite, lt as _lt, gt as _gt, fmin as _min, fmax as _max, constrain as _constrain
from jaipx4.fmath import nan as _nan
import jaipx4.tecs as te
import jaipx4.npfg as ng
import jaipx4.fw_perf as pf
from jaipx4.tecs import tecs_update, tecs_ref_initialize, tecs_set_alt_time_constant, tecs_alt_time_constant
from jaipx4.fw_perf import perf_min_airspeed, perf_max_airspeed, perf_trim_airspeed, perf_stall_airspeed
from jaipx4.fw_perf import perf_trim_throttle, perf_max_climb_rate, perf_min_sink_rate
from jaipx4.npfg import npfg_course_to_heading, npfg_min_airspeed, npfg_control_heading

const FLT_EPS: f32 = 1.1920928955078125e-07
const ONE_G: f32 = 9.80665016174316406
const BIG: f32 = 3.0e38
const HALF_PI: f32 = 1.57079637050628662
const WIND_TIMEOUT_US: int = 10000000
const AIRSPEED_TIMEOUT_US: int = 1000000

#: `jaipx4.tecs` slots mirrored, because compiled code cannot read another module's constants.
pub const TP_MAX_SINK: int = 0
pub const TP_MIN_SINK: int = 1
pub const TP_MAX_CLIMB: int = 2
pub const TP_EAS_TRIM: int = 4
pub const TP_SPEED_WEIGHT: int = 20
pub const TP_LOAD: int = 27
pub const TR_MAX_CLIMB: int = 32
pub const TR_MAX_SINK: int = 33
pub const TW_EAS_MIN: int = 35
pub const TW_EAS_STALL: int = 36
pub const TW_EAS_MAX: int = 37
pub const TC_PITCH_SP: int = 90
pub const TC_THR_SP: int = 91
pub const TC_UNDERSPEED: int = 92
pub const TS_ALT_REF: int = 104
pub const TS_HR_REF: int = 105
pub const TI_ALT: int = 108
pub const TT_NOW: int = 2
pub const TB_AIRSPEED: int = 0
pub const TB_UNDERSPEED: int = 1

#: State slots (`f`).
pub const S_ALT_MSL: int = 0
pub const S_EAS: int = 1
pub const S_EAS2TAS: int = 2
pub const S_HRATE: int = 3
pub const S_YAW: int = 4
pub const S_LOAD: int = 5
pub const S_CAN_RUN: int = 6
pub const S_MIN_GUIDE: int = 7
pub const S_FLAPS: int = 8
pub const S_RHO: int = 9
pub const S_WIND: int = 10
pub const S_GS: int = 12
pub const S_ROLL_SLEW: int = 14
pub const S_ROLL_SLEW_RATE: int = 15
pub const S_ASP_SLEW: int = 16
pub const S_ASP_SLEW_RATE: int = 17
pub const S_TC_SLEW: int = 18
pub const S_TC_SLEW_RATE: int = 19
pub const S_LC_PITCH_MIN: int = 20
pub const S_LC_PITCH_MAX: int = 21
pub const S_LC_THR_MIN: int = 22
pub const S_LC_THR_MAX: int = 23
pub const S_LC_CLIMB: int = 24
pub const S_LC_SINK: int = 25
pub const S_LC_WEIGHT: int = 26
pub const S_LAT_ACCEL_MAX: int = 27
pub const S_LS: int = 28
pub const S_LAT: int = 33
pub const S_LP: int = 36
pub const S_SIZE: int = 44

#: Parameter slots (`f`, after the state).
pub const P_PSP_OFF: int = 44
pub const P_USE_AIRSPD: int = 45
pub const P_ALT_RAD: int = 46
pub const P_R_LIM: int = 47
pub const P_P_LIM_MAX: int = 48
pub const P_P_LIM_MIN: int = 49
pub const P_PN_R_SLEW: int = 50
pub const P_ALT_TC: int = 51
pub const P_THR_MAX: int = 52
pub const P_THR_MIN: int = 53
pub const P_LND_THRTC: int = 54
pub const P_THR_LOW_HGT: int = 55
pub const P_WIND_ARSP_SC: int = 56
pub const P_GND_SPD_MIN: int = 57
pub const P_CLMB_R_SP: int = 58
pub const P_SINK_R_SP: int = 59
pub const P_SPDWEIGHT: int = 60
pub const F_SIZE: int = 61

pub const I_LAST_RUN: int = 0
pub const I_Z_RESET: int = 1
pub const I_ASP_TS: int = 2
pub const I_WIND_TS: int = 3
pub const I_LC_TS: int = 4
pub const I_LAT_CFG_TS: int = 5
pub const I_SIZE: int = 6

pub const B_WIND_VALID: int = 0
pub const B_LANDED: int = 1
pub const B_LC_DISABLE_US: int = 2
pub const B_LC_ENFORCE: int = 3
pub const B_SIZE: int = 4

#: Input slots (`x`, floats) of one cycle; the flags and integers are in `xi`.
pub const X_Z: int = 0
pub const X_VX: int = 1
pub const X_VY: int = 2
pub const X_VZ: int = 3
pub const X_REF_ALT: int = 4
pub const X_EVH: int = 5
pub const X_DIST_BOTTOM: int = 6
pub const X_RHO: int = 7
pub const X_FLAPS: int = 8
pub const X_Q: int = 9
pub const X_CAS: int = 13
pub const X_TAS: int = 14
pub const X_WN: int = 15
pub const X_WE: int = 16
pub const X_LS_ALT: int = 17
pub const X_LS_HRATE: int = 18
pub const X_LS_EAS: int = 19
pub const X_LS_PITCH: int = 20
pub const X_LS_THR: int = 21
pub const X_LAT_COURSE: int = 22
pub const X_LAT_AIRSPEED_DIR: int = 23
pub const X_LAT_ACCEL: int = 24
pub const X_LCFG: int = 25
pub const X_LATCFG_ACCEL_MAX: int = 32
pub const X_SIZE: int = 33

pub const XI_NOW: int = 0
pub const XI_HRT_NOW: int = 1
pub const XI_Z_GLOBAL: int = 2
pub const XI_DIST_BOTTOM_VALID: int = 3
pub const XI_Z_RESET: int = 4
pub const XI_AIR_DATA_UPDATED: int = 5
pub const XI_LANDED_UPDATED: int = 6
pub const XI_LANDED: int = 7
pub const XI_VTYPE_FW: int = 8
pub const XI_IN_TRANSITION: int = 9
pub const XI_IS_VTOL: int = 10
pub const XI_TAILSITTER: int = 11
pub const XI_CM_POSITION: int = 12
pub const XI_CM_VELOCITY: int = 13
pub const XI_CM_ALTITUDE: int = 14
pub const XI_CM_CLIMB_RATE: int = 15
pub const XI_CM_MANUAL: int = 16
pub const XI_FLAPS_UPDATED: int = 17
pub const XI_ATT_UPDATED: int = 18
pub const XI_ASP_UPDATED: int = 19
pub const XI_ASP_SYNTH: int = 20
pub const XI_ASP_TS: int = 21
pub const XI_WIND_UPDATED: int = 22
pub const XI_LS_UPDATED: int = 23
pub const XI_LAT_UPDATED: int = 24
pub const XI_LCFG_UPDATED: int = 25
pub const XI_LCFG_EVER: int = 26
pub const XI_LCFG_ENFORCE: int = 27
pub const XI_LCFG_DISABLE_US: int = 28
pub const XI_LATCFG_UPDATED: int = 29
pub const XI_LATCFG_EVER: int = 30
pub const XI_PARAMS_UPDATED: int = 31
pub const XI_SIZE: int = 32

#: Output slots.
pub const O_Q: int = 0
pub const O_THRUST: int = 4
pub const O_LAT_ACCEL: int = 5
pub const O_CAN_RUN: int = 6
pub const O_PITCH_SP: int = 7
pub const O_THROTTLE_SP: int = 8
pub const O_AIRSPEED_SP: int = 9
pub const O_UNDERSPEED: int = 10
pub const O_ALT_TC: int = 11
pub const O_ROLL: int = 12
pub const O_PUBLISHED: int = 13
pub const O_PHASE: int = 14
pub const O_YAW: int = 15
pub const O_SIZE: int = 16

@ieee
fn _radians(deg: f32) -> f32 {
    let pi: f32 = 3.141592653589793
    let k: f32 = pi / 180.0
    return deg * k
}

@ieee
fn _le(a: f32, b: f32) -> bool {
    return a <= b
}

@ieee
fn _ge(a: f32, b: f32) -> bool {
    return a >= b
}

@ieee
fn _tanf(x: f32) -> f32 {
    return tan(x)
}

@ieee
fn _atanf(x: f32) -> f32 {
    return atan(x)
}

@ieee
fn _atan2f(y: f32, x: f32) -> f32 {
    if y != y or x != x { return _nan() }
    return atan2(y, x)
}

@ieee
fn _asinf(x: f32) -> f32 {
    if x != x or fabs(x) > 1.0 { return _nan() }
    return asin(x)
}

@ieee
fn _cosf(x: f32) -> f32 {
    if not _finite(x) { return _nan() }
    return cos(x)
}

@ieee
fn _sinf(x: f32) -> f32 {
    if not _finite(x) { return _nan() }
    return sin(x)
}

#: `SlewRate::update`: the state and the rate are in `f` at `o` and `o + 1`.
@ieee
fn _slew_update(f: list[f32], o: int, value: f32, dt: f32) -> f32 {
    let desired: f32 = value - f[o]
    let dmax: f32 = f[o + 1] * dt
    let step: f32 = _constrain(desired, -dmax, dmax)
    let next: f32 = f[o] + step
    f[o] = next
    return next
}

#: PX4's `PX4_ISFINITE` on a float32 read from a list.
@ieee
fn _fin(v: f32) -> bool {
    return _finite(v)
}

#: The uint64 difference `a - b` as PX4 computes it: false when it wrapped (b ahead of a).
fn _elapsed_below(a: int, b: int, limit: int) -> bool {
    let d = a - b
    return d >= 0 and d < limit
}

#: A fresh controller: the state buffers and the PX4 objects.
pub class FwLatLon {
    pub var f: list[f32]
    pub var ii: list[int]
    pub var bb: list[bool]
    pub var tecs: te.Tecs
    pub var perf: list[f32]
    pub var npfg: list[f32]
    pub var npfg_b: list[bool]
    pub var out: list[f32]
    pub var started: bool

    pub fn init(self) {
        self.f = zeros32(F_SIZE)
        self.ii = [0] * I_SIZE
        self.bb = [false] * B_SIZE
        self.tecs = te.Tecs()
        self.perf = pf.perf_buffer({})
        self.npfg = ng.npfg_buffer()
        self.npfg_b = [true, true]
        self.out = zeros32(O_SIZE)
        self.started = false
        self.f[S_EAS2TAS] = 1.0
        self.f[S_LOAD] = 1.0
        self.f[S_RHO] = 1.225
        self.f[S_ASP_SLEW] = _nan()
        self.f[S_ASP_SLEW_RATE] = 1.0
        self.f[S_TC_SLEW_RATE] = 1.0
        self.f[S_LS] = _nan()
        self.f[S_LS + 1] = _nan()
        self.f[S_LS + 2] = _nan()
        self.f[S_LS + 3] = _nan()
        self.f[S_LS + 4] = _nan()
        self.f[S_LAT] = _nan()
        self.f[S_LAT + 1] = _nan()
        self.f[S_LAT + 2] = _nan()
    }

    #: `parameters_update` for the parameter values in `p` (PX4 names).
    pub fn parameters_update(self, p: dict[str, float]) -> void {
        let f = self.f
        f[P_PSP_OFF] = round32(p["FW_PSP_OFF"])
        f[P_USE_AIRSPD] = round32(p["FW_USE_AIRSPD"])
        f[P_ALT_RAD] = round32(p["NAV_FW_ALT_RAD"])
        f[P_R_LIM] = round32(p["FW_R_LIM"])
        f[P_P_LIM_MAX] = round32(p["FW_P_LIM_MAX"])
        f[P_P_LIM_MIN] = round32(p["FW_P_LIM_MIN"])
        f[P_PN_R_SLEW] = round32(p["FW_PN_R_SLEW_MAX"])
        f[P_ALT_TC] = round32(p["FW_T_ALT_TC"])
        f[P_THR_MAX] = round32(p["FW_THR_MAX"])
        f[P_THR_MIN] = round32(p["FW_THR_MIN"])
        f[P_LND_THRTC] = round32(p["FW_LND_THRTC_SC"])
        f[P_THR_LOW_HGT] = round32(p["FW_T_THR_LOW_HGT"])
        f[P_WIND_ARSP_SC] = round32(p["FW_WIND_ARSP_SC"])
        f[P_GND_SPD_MIN] = round32(p["FW_GND_SPD_MIN"])
        f[P_CLMB_R_SP] = round32(p["FW_T_CLMB_R_SP"])
        f[P_SINK_R_SP] = round32(p["FW_T_SINK_R_SP"])
        f[P_SPDWEIGHT] = round32(p["FW_T_SPDWEIGHT"])
        pf.perf_set_params(self.perf, p)
        pf.perf_sanity_checks(self.perf)
        let rho = f[S_RHO]
        let t = self.tecs
        t.set_max_climb_rate(pf.perf_max_climb_rate(self.perf, rho))
        t.set_max_sink_rate(p["FW_T_SINK_MAX"])
        t.set_min_sink_rate(pf.perf_min_sink_rate(self.perf, rho))
        t.set_equivalent_airspeed_trim(pf.perf_trim_airspeed(self.perf))
        t.set_equivalent_airspeed_max(pf.perf_max_airspeed(self.perf))
        t.set_throttle_damp(p["FW_T_THR_DAMPING"])
        t.set_integrator_gain_throttle(p["FW_T_THR_INTEG"])
        t.set_integrator_gain_pitch(p["FW_T_I_GAIN_PIT"])
        t.set_throttle_slewrate(p["FW_THR_SLEW_MAX"])
        t.set_vertical_accel_limit(p["FW_T_VERT_ACC"])
        t.set_roll_throttle_compensation(p["FW_T_RLL2THR"])
        t.set_pitch_damping(p["FW_T_PTCH_DAMP"])
        t.set_altitude_error_time_constant(p["FW_T_ALT_TC"])
        t.set_fast_descend_altitude_error(p["FW_T_F_ALT_ERR"])
        t.set_altitude_rate_ff(p["FW_T_HRATE_FF"])
        t.set_airspeed_error_time_constant(p["FW_T_TAS_TC"])
        t.set_ste_rate_time_const(p["FW_T_STE_R_TC"])
        t.set_seb_rate_ff_gain(p["FW_T_SEB_R_FF"])
        t.set_level_flight_pitch(_radians(f[P_PSP_OFF]))
        f[S_ROLL_SLEW_RATE] = _radians(f[P_PN_R_SLEW])
        ng.npfg_set_heading_gain(self.npfg, round32(p["NPFG_DAMPING"]), round32(p["NPFG_PERIOD"]))
        if not self.started {
            self.started = true
            f[S_TC_SLEW] = round32(f[P_ALT_TC] * f[P_LND_THRTC])
        }
    }

    #: One controller cycle (`Run` for a local position update): `x`, `xi` are the cycle's inputs; the setpoints
    #: and diagnostics are in `out`.
    pub fn run(self, x: list[f32], xi: list[int]) -> void {
        cycle(
            self.f,
            self.ii,
            self.bb,
            self.out,
            self.tecs.f,
            self.tecs.i,
            self.tecs.b,
            self.perf,
            self.npfg,
            x,
            xi
        )
    }
}

@ieee
fn _guidance_quality(f: list[f32], x: list[f32], wind_valid: bool) -> f32 {
    if wind_valid { return 1.0 }
    let vx: f32 = x[X_VX]
    let vy: f32 = x[X_VY]
    let evh: f32 = x[X_EVH]
    let gs_sq: f32 = 0.0 + vx * vx + vy * vy
    let ground_speed: f32 = sqrt(gs_sq)
    let two: f32 = 2.0
    let three: f32 = 3.0
    let low: f32 = _constrain((ground_speed - two * evh) / ((three - two) * evh), 0.0, 1.0)
    let yaw: f32 = f[S_YAW]
    let c: f32 = _cosf(yaw)
    let s: f32 = _sinf(yaw)
    let hx: f32 = 0.0 + c * 1.0 + -s * 0.0
    let hy: f32 = 0.0 + s * 1.0 + c * 0.0
    let inv: f32 = 1.0 / sqrt(gs_sq)
    let nx: f32 = vx * inv
    let ny: f32 = vy * inv
    let dot: f32 = 0.0 + hx * nx + hy * ny
    let not_pushed: f32 = 0.09
    let pushed: f32 = 0.0
    let fwd: f32 = _constrain((dot - pushed) / (not_pushed - pushed), 0.0, 1.0)
    return fwd * low
}

#: `setDefaultLongitudinalControlConfiguration`.
@ieee
fn _default_long(f: list[f32], ii: list[int], bb: list[bool], now: int) -> void {
    ii[I_LC_TS] = now
    f[S_LC_PITCH_MIN] = _radians(f[P_P_LIM_MIN])
    f[S_LC_PITCH_MAX] = _radians(f[P_P_LIM_MAX])
    f[S_LC_THR_MIN] = f[P_THR_MIN]
    f[S_LC_THR_MAX] = f[P_THR_MAX]
    f[S_LC_CLIMB] = f[P_CLMB_R_SP]
    f[S_LC_SINK] = f[P_SINK_R_SP]
    bb[B_LC_DISABLE_US] = false
    bb[B_LC_ENFORCE] = false
}

#: `updateLongitudinalControlConfiguration`; a configuration that was never published reads as all zeros.
@ieee
fn _update_long(
    f: list[f32],
    ii: list[int],
    bb: list[bool],
    x: list[f32],
    xi: list[int],
    published: bool
) -> void {
    var pitch_min: f32 = 0.0
    var pitch_max: f32 = 0.0
    var thr_min: f32 = 0.0
    var thr_max: f32 = 0.0
    var climb: f32 = 0.0
    var sink: f32 = 0.0
    var weight: f32 = 0.0
    var enforce = false
    var disable_us = false
    if published {
        pitch_min = x[X_LCFG]
        pitch_max = x[X_LCFG + 1]
        thr_min = x[X_LCFG + 2]
        thr_max = x[X_LCFG + 3]
        climb = x[X_LCFG + 4]
        sink = x[X_LCFG + 5]
        weight = x[X_LCFG + 6]
        enforce = xi[XI_LCFG_ENFORCE] != 0
        disable_us = xi[XI_LCFG_DISABLE_US] != 0
    }
    let lo: f32 = _radians(f[P_P_LIM_MIN])
    let hi: f32 = _radians(f[P_P_LIM_MAX])
    if _finite(pitch_min) {
        f[S_LC_PITCH_MIN] = _constrain(pitch_min, lo, hi)
    } else {
        f[S_LC_PITCH_MIN] = lo
    }
    if _finite(pitch_max) {
        f[S_LC_PITCH_MAX] = _constrain(pitch_max, f[S_LC_PITCH_MIN], hi)
    } else {
        f[S_LC_PITCH_MAX] = hi
    }
    if _finite(thr_min) {
        f[S_LC_THR_MIN] = _constrain(thr_min, f[P_THR_MIN], f[P_THR_MAX])
    } else {
        f[S_LC_THR_MIN] = f[P_THR_MIN]
    }
    if _finite(thr_max) {
        f[S_LC_THR_MAX] = _constrain(thr_max, f[S_LC_THR_MIN], f[P_THR_MAX])
    } else {
        f[S_LC_THR_MAX] = f[P_THR_MAX]
    }
    if _finite(climb) {
        f[S_LC_CLIMB] = _max(0.0, climb)
    } else {
        f[S_LC_CLIMB] = f[P_CLMB_R_SP]
    }
    if _finite(sink) {
        f[S_LC_SINK] = _max(0.0, sink)
    } else {
        f[S_LC_SINK] = f[P_SINK_R_SP]
    }
    if _finite(weight) {
        f[S_LC_WEIGHT] = _constrain(weight, 0.0, 2.0)
    } else {
        f[S_LC_WEIGHT] = f[P_SPDWEIGHT]
    }
    bb[B_LC_ENFORCE] = enforce
    bb[B_LC_DISABLE_US] = disable_us
    ii[I_LC_TS] = if published { 1 } else { 0 }
}

@ieee
fn _update_config(
    f: list[f32],
    ii: list[int],
    bb: list[bool],
    x: list[f32],
    xi: list[int],
    now: int
) -> void {
    let accel_cap: f32 = _tanf(_radians(f[P_R_LIM])) * ONE_G
    if ii[I_LAT_CFG_TS] == 0 {
        ii[I_LAT_CFG_TS] = now
        f[S_LAT_ACCEL_MAX] = accel_cap
    }
    if ii[I_LC_TS] == 0 { _default_long(f, ii, bb, now) }
    if xi[XI_LCFG_UPDATED] != 0 or xi[XI_PARAMS_UPDATED] != 0 {
        _update_long(f, ii, bb, x, xi, xi[XI_LCFG_EVER] != 0)
    }
    if xi[XI_LATCFG_UPDATED] != 0 or xi[XI_PARAMS_UPDATED] != 0 {
        var accel_in: f32 = 0.0
        if xi[XI_LATCFG_EVER] != 0 { accel_in = x[X_LATCFG_ACCEL_MAX] }
        ii[I_LAT_CFG_TS] = if xi[XI_LATCFG_EVER] != 0 { 1 } else { 0 }
        if _finite(accel_in) and _ge(accel_in, 0.0) {
            f[S_LAT_ACCEL_MAX] = _min(accel_in, accel_cap)
        } else {
            f[S_LAT_ACCEL_MAX] = accel_cap
        }
    }
}

#: `adapt_airspeed_setpoint`.
@ieee
fn _adapt_airspeed(
    f: list[f32],
    bb: list[bool],
    perf: list[f32],
    dt: f32,
    cas_sp: f32,
    min_guidance: f32,
    wind_speed: f32
) -> f32 {
    let fly_trim = not _finite(cas_sp) or _le(cas_sp, FLT_EPS)
    let min_perf: f32 = perf_min_airspeed(perf, f[S_LOAD], f[S_FLAPS])
    let max_perf: f32 = perf_max_airspeed(perf)
    var wind_margin: f32 = 0.0
    if fly_trim and bb[B_WIND_VALID] and _gt(f[P_WIND_ARSP_SC], FLT_EPS) {
        wind_margin = f[P_WIND_ARSP_SC] * wind_speed
    }
    let max_airspeed: f32 = _max(max_perf, min_perf)
    let min_airspeed: f32 = _min(min_perf + wind_margin, max_airspeed)
    var base: f32 = cas_sp
    if fly_trim { base = perf_trim_airspeed(perf) }
    let unconstrained: f32 = _max(base, min_guidance)
    let sp: f32 = _constrain(unconstrained, min_airspeed, max_airspeed)
    var slewed: f32 = f[S_EAS]
    if _finite(f[S_ASP_SLEW]) { slewed = _slew_update(f, S_ASP_SLEW, sp, dt) }
    f[S_ASP_SLEW] = _constrain(slewed, min_airspeed, max_airspeed)
    return f[S_ASP_SLEW]
}

@ieee
fn _roll_from(q: list[f32], o: int, roll: f32, pitch: f32, yaw: f32) -> void {
    let two: f32 = 2.0
    let cr: f32 = _cosf(roll / two)
    let cp: f32 = _cosf(pitch / two)
    let cy: f32 = _cosf(yaw / two)
    let sr: f32 = _sinf(roll / two)
    let sp: f32 = _sinf(pitch / two)
    let sy: f32 = _sinf(yaw / two)
    let a0: f32 = cr * cp * cy
    let b0: f32 = sr * sp * sy
    q[o] = a0 + b0
    let a1: f32 = sr * cp * cy
    let b1: f32 = cr * sp * sy
    q[o + 1] = a1 - b1
    let a2: f32 = cr * sp * cy
    let b2: f32 = sr * cp * sy
    q[o + 2] = a2 + b2
    let a3: f32 = cr * cp * sy
    let b3: f32 = sr * sp * cy
    q[o + 3] = a3 - b3
}

#: `updateAttitude`: yaw and the bank angle load factor from the attitude quaternion.
@compile
@ieee
pub fn _update_attitude(
    f: list[f32],
    tf: list[f32],
    perf: list[f32],
    x: list[f32],
    tailsitter: bool
) -> void {
    let a: f32 = x[X_Q]
    let b: f32 = x[X_Q + 1]
    let c: f32 = x[X_Q + 2]
    let d: f32 = x[X_Q + 3]
    let ab: f32 = a * b
    let ac: f32 = a * c
    let ad: f32 = a * d
    let bb: f32 = b * b
    let bc: f32 = b * c
    let bd: f32 = b * d
    let cc: f32 = c * c
    let cd: f32 = c * d
    let dd: f32 = d * d
    let one: f32 = 1.0
    let two: f32 = 2.0
    var r00: f32 = one - two * (cc + dd)
    var r01: f32 = two * (bc - ad)
    var r02: f32 = two * (ac + bd)
    var r10: f32 = two * (bc + ad)
    var r11: f32 = one - two * (bb + dd)
    var r12: f32 = two * (cd - ab)
    var r20: f32 = two * (bd - ac)
    var r21: f32 = two * (ab + cd)
    var r22: f32 = one - two * (bb + cc)
    if tailsitter {
        let phi: f32 = 0.0
        let theta: f32 = HALF_PI
        let psi: f32 = 0.0
        let cos_phi: f32 = _cosf(phi)
        let sin_phi: f32 = _sinf(phi)
        let cos_the: f32 = _cosf(theta)
        let sin_the: f32 = _sinf(theta)
        let cos_psi: f32 = _cosf(psi)
        let sin_psi: f32 = _sinf(psi)
        let o00: f32 = cos_the * cos_psi
        let o01: f32 = -cos_phi * sin_psi + sin_phi * sin_the * cos_psi
        let o02: f32 = sin_phi * sin_psi + cos_phi * sin_the * cos_psi
        let o10: f32 = cos_the * sin_psi
        let o11: f32 = cos_phi * cos_psi + sin_phi * sin_the * sin_psi
        let o12: f32 = -sin_phi * cos_psi + cos_phi * sin_the * sin_psi
        let o20: f32 = -sin_the
        let o21: f32 = sin_phi * cos_the
        let o22: f32 = cos_phi * cos_the
        let n00: f32 = 0.0 + r00 * o00 + r01 * o10 + r02 * o20
        let n01: f32 = 0.0 + r00 * o01 + r01 * o11 + r02 * o21
        let n02: f32 = 0.0 + r00 * o02 + r01 * o12 + r02 * o22
        let n10: f32 = 0.0 + r10 * o00 + r11 * o10 + r12 * o20
        let n11: f32 = 0.0 + r10 * o01 + r11 * o11 + r12 * o21
        let n12: f32 = 0.0 + r10 * o02 + r11 * o12 + r12 * o22
        let n20: f32 = 0.0 + r20 * o00 + r21 * o10 + r22 * o20
        let n21: f32 = 0.0 + r20 * o01 + r21 * o11 + r22 * o21
        let n22: f32 = 0.0 + r20 * o02 + r21 * o12 + r22 * o22
        r00 = n00
        r01 = n01
        r02 = n02
        r10 = n10
        r11 = n11
        r12 = n12
        r20 = n20
        r21 = n21
        r22 = n22
    }
    let theta: f32 = _asinf(-r20)
    var phi: f32 = 0.0
    var psi: f32 = 0.0
    if _lt(fabs(theta - HALF_PI), 1.0e-3) {
        psi = _atan2f(r12, r02)
    } elif _lt(fabs(theta + HALF_PI), 1.0e-3) {
        psi = _atan2f(-r12, -r02)
    } else {
        phi = _atan2f(r21, r22)
        psi = _atan2f(r10, r00)
    }
    f[S_YAW] = psi
    let load: f32 = 1.0 / _max(_cosf(phi), FLT_EPS)
    f[S_LOAD] = load
    tf[TP_LOAD] = load
    tf[TW_EAS_MIN] = perf_min_airspeed(perf, load, f[S_FLAPS])
    tf[TW_EAS_STALL] = perf_stall_airspeed(perf, load, f[S_FLAPS])
}

#: `tecs_update_pitch_throttle`: returns the flight phase (0 unknown, 1 level, 2 climb, 3 descend).
@compile
@ieee
pub fn _tecs_step(
    f: list[f32],
    perf: list[f32],
    tf: list[f32],
    ti: list[int],
    tb: list[bool],
    xi: list[int],
    alt_sp: f32,
    airspeed_sp: f32,
    pitch_min: f32,
    pitch_max: f32,
    thr_min: f32,
    thr_max: f32,
    sink_rate: f32,
    climb_rate: f32,
    disable_us: bool,
    hgt_rate_sp: f32
) -> int {
    if xi[XI_IS_VTOL] != 0 and (xi[XI_VTYPE_FW] == 0 or xi[XI_IN_TRANSITION] != 0) {
        f[S_ASP_SLEW] = _nan()
        return 0
    }
    let thr_trim: f32 = perf_trim_throttle(perf, thr_min, thr_max, airspeed_sp, f[S_RHO])
    tb[TB_UNDERSPEED] = not disable_us
    let zero: f32 = 0.0
    tf[TI_ALT] = f[S_ALT_MSL]
    tf[TI_ALT + 1] = f[S_HRATE]
    tf[TI_ALT + 2] = alt_sp
    tf[TI_ALT + 3] = hgt_rate_sp
    tf[TI_ALT + 4] = f[S_EAS]
    tf[TI_ALT + 5] = zero
    tf[TI_ALT + 6] = airspeed_sp
    tf[TI_ALT + 7] = f[S_EAS2TAS]
    tf[TI_ALT + 8] = thr_min
    tf[TI_ALT + 9] = thr_max
    tf[TI_ALT + 10] = thr_trim
    tf[TI_ALT + 11] = pitch_min
    tf[TI_ALT + 12] = pitch_max
    tf[TI_ALT + 13] = climb_rate
    tf[TI_ALT + 14] = sink_rate
    ti[TT_NOW] = xi[XI_HRT_NOW]
    tecs_update(tf, ti, tb)
    if xi[XI_IN_TRANSITION] == 0 and xi[XI_VTYPE_FW] != 0 {
        let alt_ref: f32 = tf[TS_ALT_REF]
        let hr_ref: f32 = tf[TS_HR_REF]
        let rad: f32 = f[P_ALT_RAD]
        let alt: f32 = f[S_ALT_MSL]
        let thresh: f32 = 0.1
        if _lt(fabs(hr_ref), thresh) and _lt(fabs(alt - alt_ref), rad) {
            return 1
        } elif _ge(alt_ref - alt, rad) or _ge(hr_ref, thresh) {
            return 2
        } elif _ge(alt - alt_ref, rad) or _le(hr_ref, -thresh) {
            return 3
        }
    }
    return 0
}

@compile
@ieee
pub fn cycle(
    f: list[f32],
    ii: list[int],
    bb: list[bool],
    out: list[f32],
    tf: list[f32],
    ti: list[int],
    tb: list[bool],
    perf: list[f32],
    nf: list[f32],
    x: list[f32],
    xi: list[int]
) -> void {
    for k in 0..O_SIZE { out[k] = 0.0 }
    let now = xi[XI_NOW]
    var span: f32 = now - ii[I_LAST_RUN]
    if now < ii[I_LAST_RUN] { span = BIG }
    let control_interval: f32 = _constrain(span * 1e-6, 0.001, 0.1)
    ii[I_LAST_RUN] = now

    _update_config(f, ii, bb, x, xi, now)

    tf[TP_SPEED_WEIGHT] = f[S_LC_WEIGHT]
    var low_height = f[P_THR_LOW_HGT] >= 0.0 and
        xi[XI_DIST_BOTTOM_VALID] != 0 and
        x[X_DIST_BOTTOM] < f[P_THR_LOW_HGT]
    if bb[B_LC_ENFORCE] { low_height = true }
    var tc_target: f32 = f[P_ALT_TC]
    if low_height { tc_target = tc_target * f[P_LND_THRTC] }
    _slew_update(f, S_TC_SLEW, tc_target, control_interval)
    tecs_set_alt_time_constant(tf, f[S_TC_SLEW])

    if xi[XI_AIR_DATA_UPDATED] != 0 {
        if _finite(x[X_RHO]) { f[S_RHO] = x[X_RHO] }
        let climb: f32 = perf_max_climb_rate(perf, f[S_RHO])
        tf[TP_MAX_CLIMB] = climb
        tf[TR_MAX_CLIMB] = climb
        tf[TP_MIN_SINK] = perf_min_sink_rate(perf, f[S_RHO])
    }
    if xi[XI_LANDED_UPDATED] != 0 { bb[B_LANDED] = xi[XI_LANDED] != 0 }
    if xi[XI_FLAPS_UPDATED] != 0 { f[S_FLAPS] = x[X_FLAPS] }

    var ref_alt: f32 = 0.0
    if xi[XI_Z_GLOBAL] != 0 and _finite(x[X_REF_ALT]) { ref_alt = x[X_REF_ALT] }
    f[S_ALT_MSL] = -x[X_Z] + ref_alt
    f[S_HRATE] = -x[X_VZ]
    if f[P_USE_AIRSPD] != 0.0 and xi[XI_ASP_UPDATED] != 0 {
        if _finite(x[X_CAS]) and _finite(x[X_TAS]) and xi[XI_ASP_SYNTH] == 0 {
            ii[I_ASP_TS] = xi[XI_ASP_TS]
            f[S_EAS] = x[X_CAS]
            if _gt(fabs(x[X_CAS]), FLT_EPS) {
                f[S_EAS2TAS] = _constrain(x[X_TAS] / x[X_CAS], 0.9, 2.0)
            }
        }
    }
    let airspeed_valid = _elapsed_below(xi[XI_HRT_NOW], ii[I_ASP_TS], AIRSPEED_TIMEOUT_US)
    if not airspeed_valid { f[S_EAS2TAS] = 1.0 }
    tb[TB_AIRSPEED] = airspeed_valid
    if xi[XI_ATT_UPDATED] != 0 { _update_attitude(f, tf, perf, x, xi[XI_TAILSITTER] != 0) }
    if xi[XI_WIND_UPDATED] != 0 {
        bb[B_WIND_VALID] = _finite(x[X_WN]) and _finite(x[X_WE])
        ii[I_WIND_TS] = now
        f[S_WIND] = x[X_WN]
        f[S_WIND + 1] = x[X_WE]
    } else {
        bb[B_WIND_VALID] = bb[B_WIND_VALID] and _elapsed_below(now, ii[I_WIND_TS], WIND_TIMEOUT_US)
    }
    if not bb[B_WIND_VALID] {
        f[S_WIND] = 0.0
        f[S_WIND + 1] = 0.0
    }
    f[S_GS] = x[X_VX]
    f[S_GS + 1] = x[X_VY]

    if xi[XI_Z_RESET] != ii[I_Z_RESET] { tecs_ref_initialize(tf, tb, f[S_ALT_MSL], f[S_HRATE]) }

    let should_run = (xi[XI_CM_POSITION] != 0 or xi[XI_CM_VELOCITY] != 0 or xi[XI_CM_ALTITUDE] != 0 or xi[XI_CM_CLIMB_RATE] != 0) and
        (xi[XI_VTYPE_FW] != 0 or xi[XI_IN_TRANSITION] != 0)
    var phase = 0
    if should_run {
        if xi[XI_LS_UPDATED] != 0 {
            f[S_LS] = x[X_LS_ALT]
            f[S_LS + 1] = x[X_LS_HRATE]
            f[S_LS + 2] = x[X_LS_EAS]
            f[S_LS + 3] = x[X_LS_PITCH]
            f[S_LS + 4] = x[X_LS_THR]
        }
        let wn: f32 = f[S_WIND]
        let we: f32 = f[S_WIND + 1]
        let wind_len: f32 = sqrt(0.0 + wn * wn + we * we)
        let airspeed_sp: f32 = _adapt_airspeed(
            f,
            bb,
            perf,
            control_interval,
            f[S_LS + 2],
            f[S_MIN_GUIDE],
            wind_len
        )
        var altitude_sp: f32 = f[S_LS]
        if _finite(f[S_LS + 1]) { altitude_sp = _nan() }
        phase = _tecs_step(
            f,
            perf,
            tf,
            ti,
            tb,
            xi,
            altitude_sp,
            airspeed_sp,
            f[S_LC_PITCH_MIN],
            f[S_LC_PITCH_MAX],
            f[S_LC_THR_MIN],
            f[S_LC_THR_MAX],
            f[S_LC_SINK],
            f[S_LC_CLIMB],
            bb[B_LC_DISABLE_US],
            f[S_LS + 1]
        )
        var pitch_sp: f32 = tf[TC_PITCH_SP]
        if _finite(f[S_LS + 3]) { pitch_sp = f[S_LS + 3] }
        var throttle_sp: f32 = tf[TC_THR_SP]
        if _finite(f[S_LS + 4]) { throttle_sp = f[S_LS + 4] }
        out[O_PITCH_SP] = pitch_sp
        out[O_THROTTLE_SP] = throttle_sp
        out[O_AIRSPEED_SP] = airspeed_sp

        if xi[XI_LAT_UPDATED] != 0 {
            f[S_LAT] = x[X_LAT_COURSE]
            f[S_LAT + 1] = x[X_LAT_AIRSPEED_DIR]
            f[S_LAT + 2] = x[X_LAT_ACCEL]
        }
        var airspeed_direction_sp: f32 = _nan()
        var lateral_accel_sp: f32 = _nan()
        let avx: f32 = f[S_GS] - wn
        let avy: f32 = f[S_GS + 1] - we
        let course: f32 = f[S_LAT]
        let dir: f32 = f[S_LAT + 1]
        let eas2tas: f32 = f[S_EAS2TAS]
        if _finite(course) and not _finite(dir) {
            let tas_sp: f32 = airspeed_sp * eas2tas
            airspeed_direction_sp = npfg_course_to_heading(course, wn, we, tas_sp)
            let max_tas: f32 = perf_max_airspeed(perf) * eas2tas
            f[S_MIN_GUIDE] = npfg_min_airspeed(course, wn, we, max_tas, f[P_GND_SPD_MIN]) / eas2tas
        } elif _finite(dir) {
            airspeed_direction_sp = dir
            f[S_MIN_GUIDE] = 0.0
        } else {
            f[S_MIN_GUIDE] = 0.0
        }
        if _finite(airspeed_direction_sp) {
            let heading: f32 = _atan2f(avy, avx)
            let av_norm: f32 = sqrt(0.0 + avx * avx + avy * avy)
            lateral_accel_sp = npfg_control_heading(nf, airspeed_direction_sp, heading, av_norm)
        }
        let extra: f32 = f[S_LAT + 2]
        if _finite(extra) {
            if _finite(lateral_accel_sp) {
                lateral_accel_sp = lateral_accel_sp + extra
            } else {
                lateral_accel_sp = extra
            }
        }
        if not _finite(lateral_accel_sp) { lateral_accel_sp = 0.0 }
        let can_run: f32 = _constrain(_guidance_quality(f, x, bb[B_WIND_VALID]), 0.0, 1.0)
        f[S_CAN_RUN] = can_run
        lateral_accel_sp = can_run * lateral_accel_sp
        let accel_max: f32 = f[S_LAT_ACCEL_MAX]
        lateral_accel_sp = _constrain(lateral_accel_sp, -accel_max, accel_max)
        let roll_sp: f32 = _atanf(lateral_accel_sp / ONE_G)
        out[O_LAT_ACCEL] = lateral_accel_sp
        out[O_CAN_RUN] = can_run

        var roll_body: f32 = 0.0
        if _finite(roll_sp) { roll_body = roll_sp }
        var pitch_body: f32 = 0.0
        if _finite(pitch_sp) { pitch_body = pitch_sp }
        var thrust_body_x: f32 = 0.0
        if _finite(throttle_sp) { thrust_body_x = throttle_sp }
        let r_lim: f32 = _radians(f[P_R_LIM])
        if xi[XI_CM_MANUAL] != 0 {
            roll_body = _constrain(roll_body, -r_lim, r_lim)
            pitch_body = _constrain(pitch_body, _radians(f[P_P_LIM_MIN]), _radians(f[P_P_LIM_MAX]))
        }
        let underspeed: f32 = tf[TC_UNDERSPEED]
        out[O_UNDERSPEED] = underspeed
        if _gt(underspeed, FLT_EPS) {
            let normal: f32 = r_lim
            let reduced: f32 = _min(_radians(20.0), normal)
            let one: f32 = 1.0
            let roll_limit: f32 = (one - underspeed) * normal + underspeed * reduced
            roll_body = _constrain(roll_body, -roll_limit, roll_limit)
        }
        roll_body = _slew_update(f, S_ROLL_SLEW, roll_body, control_interval)
        out[O_ROLL] = roll_body
        _roll_from(out, O_Q, roll_body, pitch_body, f[S_YAW])
        out[O_THRUST] = thrust_body_x
        out[O_PUBLISHED] = 1.0
    } else {
        f[S_ASP_SLEW] = _nan()
    }
    out[O_PHASE] = phase
    out[O_YAW] = f[S_YAW]
    out[O_ALT_TC] = tecs_alt_time_constant(tf)
    ii[I_Z_RESET] = xi[XI_Z_RESET]
}
