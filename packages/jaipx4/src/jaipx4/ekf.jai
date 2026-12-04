#: JaiPX4 EKF2: PX4's 24-state error-state navigation filter in allocation-free typed Jaithon (float32).
#: State lives in four buffers: `f` (float32 values), `d` (float64 values), `n` (ints) and `b` (flags).
from std.linalg import f32, vec3, quat
from std.math import fabs, floor, sqrt, sin, cos, tan, exp, asin, acos, atan, atan2

const FLT_EPS: f32 = 1.1920928955078125e-07
const BIG: f32 = 3.0e38

fn _finite(x: f32) -> bool { return x - x == 0.0 }

fn _dfinite(x: float) -> bool { return x - x == 0.0 }

fn _lt(a: f32, b: f32) -> bool { return a == a and b == b and a < b }

fn _gt(a: f32, b: f32) -> bool { return a == a and b == b and a > b }

fn _le(a: f32, b: f32) -> bool { return a == a and b == b and a <= b }

fn _ge(a: f32, b: f32) -> bool { return a == a and b == b and a >= b }

fn _min(a: f32, b: f32) -> f32 { return if _lt(a, b) { a } else { b } }

fn _max(a: f32, b: f32) -> f32 { return if _gt(a, b) { a } else { b } }

fn _constrain(v: f32, lo: f32, hi: f32) -> f32 {
    if _lt(v, lo) { return lo }
    if _gt(v, hi) { return hi }
    return v
}

fn _fminf(a: f32, b: f32) -> f32 {
    if a != a { return b }
    if b != b { return a }
    return if a < b { a } else { b }
}

fn _fmaxf(a: f32, b: f32) -> f32 {
    if a != a { return b }
    if b != b { return a }
    return if a > b { a } else { b }
}

fn _nan() -> f32 {
    let inf: f32 = BIG * 10.0
    return inf - inf
}

fn _inf() -> f32 {
    let inf: f32 = BIG * 10.0
    return inf
}

fn _sq(x: f32) -> f32 { return x * x }

fn _sqrt(x: f32) -> f32 {
    if x == x and x >= 0.0 { return sqrt(x) }
    return _nan()
}

fn _div(a: f32, b: f32) -> f32 {
    if b == 0.0 {
        if a == 0.0 or a != a { return _nan() }
        return if a < 0.0 { -_inf() } else { _inf() }
    }
    return a / b
}

fn _sinf(x: f32) -> f32 {
    if not _finite(x) { return _nan() }
    let d: float = x
    let r: f32 = sin(d)
    return r
}

fn _cosf(x: f32) -> f32 {
    if not _finite(x) { return _nan() }
    let d: float = x
    let r: f32 = cos(d)
    return r
}

fn _atan2f(y: f32, x: f32) -> f32 {
    if y != y or x != x { return _nan() }
    let yd: float = y
    let xd: float = x
    let r: f32 = atan2(yd, xd)
    return r
}

fn _asinf(x: f32) -> f32 {
    if x != x or fabs(x) > 1.0 { return _nan() }
    let d: float = x
    let r: f32 = asin(d)
    return r
}

fn _fabsf(x: f32) -> f32 { return fabs(x) }

fn _sgn(x: f32) -> f32 {
    if _gt(x, 0.0) { return 1.0 }
    if _lt(x, 0.0) { return -1.0 }
    return 0.0
}

fn _rsqrtf(x: f32) -> f32 {
    if x != x or x < 0.0 { return _nan() }
    if x == 0.0 { return _inf() }
    let dx: float = x
    let one: float = 1.0
    let r: f32 = one / sqrt(dx)
    return r
}

const PI_F: f32 = 3.14159274101257324
const HALF_PI_F: f32 = 1.57079637050628662
const DEG2RAD_F: f32 = 0.0174532923847436905
const ONE_G: f32 = 9.80665016174316406
const EARTH_SPIN: f32 = 7.292115333257243e-05
const PI_D: float = 3.141592653589793
const DEG2RAD_D: float = 0.017453292519943295
const RAD2DEG_D: float = 57.29577951308232
const EARTH_RADIUS: float = 6371000.0
const WGS84_A: float = 6378137.0
const WGS84_E: float = 0.0818191908425
const WGS84_E2: float = 0.006694379990121436
const WGS84_RN_NUM: float = 6335439.327292947
const WGS84_G_EQ: float = 9.7803253359
const WGS84_SOMIG: float = 0.001931851353
const U64: float = 18446744073709551616.0

#: State vector offsets in `f` (PX4's StateSample order): quaternion (w first), velocity, position, gyro bias,
#: accel bias, earth field, body field, wind, terrain; then the 24x24 covariance, row-major.
pub const F_ST: int = 0
pub const S_Q: int = 0
pub const S_VEL: int = 4
pub const S_POS: int = 7
pub const S_GB: int = 10
pub const S_AB: int = 13
pub const S_MAGI: int = 16
pub const S_MAGB: int = 19
pub const S_WIND: int = 22
pub const S_TERR: int = 24
pub const F_P: int = 25
const NS: int = 24
const F_R: int = 601
const F_K: int = 610
const F_H: int = 634
const F_PH: int = 658
const F_PTH: int = 682
const F_SC: int = 706
const F_K2: int = 730
const F_SC2: int = 754
const F_KL: int = 778
const F_SYM: int = 850
const F_T9: int = 1150
const F_T9B: int = 1159
const F_DT_AVG: int = 1170
const F_GRAVITY: int = 1171
const F_EARTH_RATE: int = 1172
const F_ACC_MAG_FILT: int = 1175
const F_ANG_MAG_FILT: int = 1176
const F_ACC_LPF: int = 1177
const F_GYR_LPF: int = 1180
const F_ACC_LPF_A: int = 1183
const F_GYR_LPF_A: int = 1184
const F_BARO_LPF: int = 1185
const F_BARO_LPF_A: int = 1186
const F_MHI_LPF: int = 1187
const F_MHI_LPF_A: int = 1188
const F_MAG_LPF: int = 1189
const F_MAG_LPF_A: int = 1192
const F_MAG_LPF_TAU: int = 1193
const F_AHL: int = 1194
const F_AHL_A: int = 1196
const F_AHL_TAU: int = 1197
const F_HRL: int = 1198
const F_HRL_A: int = 1199
const F_HRL_TAU: int = 1200
const F_WMM_DECL: int = 1201
const F_WMM_INCL: int = 1202
const F_WMM_STR: int = 1203
const F_WMM_FIELD: int = 1204
const F_MAG_INCL: int = 1207
const F_MAG_STR: int = 1208
const F_MAG_BIAS_HDG: int = 1209
#: Global position altitude (float32 metres AMSL) and the local origin altitude (NaN until set).
pub const F_GPOS_ALT: int = 1211
pub const F_ORIGIN_ALT: int = 1210
const F_LK_ALT: int = 1212
const F_RS_VELNE: int = 1213
const F_RS_VELD: int = 1215
const F_RS_POSNE: int = 1216
const F_RS_POSD: int = 1218
const F_RS_QUAT: int = 1219
#: The quaternion change of the last attitude reset (`vehicle_attitude.delta_q_reset`).
pub const F_RESET_QUAT: int = 1219
const F_RS_HAGL: int = 1223
const F_ZGU_DA: int = 1224
const F_ZGU_DT: int = 1227
const F_LAST_GND_POSD: int = 1228
const F_DS: int = 1229
const F_DS_Q: int = 1237
const F_DS_TARGET: int = 1241
const F_DS_MIN: int = 1242
const F_DS_AVG: int = 1243
const F_BE_BARO: int = 1244
const F_BE_GPS: int = 1260
const BE_STATE: int = 0
const BE_DT: int = 1
const BE_GATE: int = 2
const BE_VAR: int = 3
const BE_PSD: int = 4
const BE_VARMAX: int = 5
const BE_LPF: int = 6
const BE_LPF_A: int = 7
const BE_LPF_TAU: int = 8
const BE_TNEG: int = 9
const BE_TPOS: int = 10
const BE_S_BIAS: int = 11
const BE_S_BVAR: int = 12
const BE_S_INNOV: int = 13
const BE_S_IVAR: int = 14
const BE_S_RATIO: int = 15

#: Float32 parameter slots in `f` (EKF2_* parameters).
pub const P_DELAY_MAX: int = 1280
pub const P_GYR_NOISE: int = 1281
pub const P_ACC_NOISE: int = 1282
pub const P_GYR_B_NOISE: int = 1283
pub const P_ACC_B_NOISE: int = 1284
pub const P_WIND_NSD: int = 1285
pub const P_GBIAS_INIT: int = 1286
pub const P_ABIAS_INIT: int = 1287
pub const P_ANGERR_INIT: int = 1288
pub const P_BARO_DELAY: int = 1289
pub const P_BARO_NOISE: int = 1290
pub const P_BARO_GATE: int = 1291
pub const P_GND_EFF_DZ: int = 1292
pub const P_GND_MAX_HGT: int = 1293
pub const P_GPS_V_NOISE: int = 1294
pub const P_GPS_P_NOISE: int = 1295
pub const P_GPS_P_GATE: int = 1296
pub const P_GPS_V_GATE: int = 1297
pub const P_GSF_TAS: int = 1298
pub const P_NOAID_NOISE: int = 1299
pub const P_HDG_GATE: int = 1300
pub const P_HEAD_NOISE: int = 1301
pub const P_MAG_DELAY: int = 1302
pub const P_MAG_E_NOISE: int = 1303
pub const P_MAG_B_NOISE: int = 1304
pub const P_MAG_NOISE: int = 1305
pub const P_MAG_DECL: int = 1306
pub const P_MAG_GATE: int = 1307
pub const P_MAG_ACCLIM: int = 1308
pub const P_MAG_CHK_STR: int = 1309
pub const P_MAG_CHK_INC: int = 1310
pub const P_ABL_LIM: int = 1311
pub const P_ABL_ACCLIM: int = 1312
pub const P_ABL_GYRLIM: int = 1313
pub const P_ABL_TAU: int = 1314
pub const P_GYR_B_LIM: int = 1315
pub const P_MIN_RNG: int = 1316
pub const P_TERR_NOISE: int = 1317
pub const P_TERR_GRAD: int = 1318
pub const P_VEL_LIM: int = 1319
pub const P_ARSP_THR: int = 1320
pub const P_GRAV_NOISE: int = 1321
pub const P_BARO_BIAS_NSD: int = 1322
pub const P_GPS_HGT_BIAS_NSD: int = 1323
pub const P_ASP_DELAY: int = 1324
pub const P_TAS_GATE: int = 1325
pub const P_EAS_NOISE: int = 1326
pub const P_BETA_GATE: int = 1327
pub const P_BETA_NOISE: int = 1328

const F_AID: int = 2520
const AF: int = 18
const AF_OBSV: int = 0
const AF_INNOV: int = 3
const AF_INNOVF: int = 6
const AF_IVAR: int = 9
const AF_TR: int = 12
const AF_TRF: int = 15
const A_BARO: int = 0
const A_GHGT: int = 1
const A_GPOS: int = 2
const A_GVEL: int = 3
const A_MAG: int = 4
const A_FPOS: int = 5
const A_FHGT: int = 6
const A_GRAV: int = 7
#: Aid source indices of airspeed and synthetic sideslip (`ekf_aid_report`).
pub const A_ASPD: int = 8
pub const A_BETA: int = 9

const F_OP: int = 1490
const OP_NEW: int = 0
const OP_VNEW: int = 10
const OP_RNOW: int = 13
const OP_VREL: int = 22
const OP_DVSUM: int = 25
const OP_DVDT: int = 28
const OP_DACE: int = 29
const OP_VEI: int = 32
const OP_PEI: int = 35
const OP_TRK: int = 38
const OP_IMUPOS: int = 41
const OP_DAS: int = 44
const OP_DASDT: int = 48
const OP_UYAW: int = 49
#: The output predictor's unaided yaw (`OutputPredictor::getUnaidedYaw`, `vehicle_local_position.unaided_heading`).
pub const F_UNAIDED_YAW: int = 1539
const OP_VTAU: int = 50
const OP_PTAU: int = 51
const OP_GRAV: int = 52
const OP_AB: int = 53
const OP_GB: int = 56
const OP_DTU: int = 59
const OP_DTC: int = 60
const OP_REFALT: int = 61
const OP_BUF: int = 64
const OP_VBUF: int = 264
const F_IMUB: int = 1820
const F_MAGB: int = 1980
const F_BAROB: int = 2040
const F_GPSB: int = 2060
const GS: int = 12
const G_ALT: int = 0
const G_VEL: int = 1
const G_HACC: int = 4
const G_VACC: int = 5
const G_SACC: int = 6
const G_PDOP: int = 7
const G_PB: int = 8
const F_GPSS: int = 2300
const F_MAGS: int = 2312
const F_BAROS: int = 2315
#: The EKF-GSF yaw estimator block in `f`.
pub const F_GSF: int = 2320
#: Input slots in `f` for `ekf_set_gps`: altitude, velocity NED, hacc, vacc, sacc, pdop, antenna position.
pub const F_IN: int = 2470
const F_ASPB: int = 2700
const F_ASPS: int = 2740
const F_WSCR: int = 2742
#: Size of the float32 buffer `f`.
pub const F_SIZE: int = 2760

#: Float64 buffer `d`: global position (lat, lon in radians), the local origin, buffers and the WMM tables.
pub const D_GPOS: int = 0
const D_LK: int = 2
pub const D_ORIGIN: int = 4
const D_ERLAT: int = 8
const D_OPREF: int = 9
const D_GPSB: int = 11
const D_GPSS: int = 51
const D_AID: int = 2220
#: Input slots in `d` for `ekf_set_gps`: latitude and longitude in degrees.
pub const D_IN: int = 80
#: The WMM tables (`wmm_tables()`) are copied to `d` here.
pub const D_WMM: int = 100
#: Size of the float64 buffer `d`.
pub const D_SIZE: int = 2250

#: Integer buffer `n`: times (microseconds), counters, integer parameters, buffer indices.
pub const N_TDELAYED: int = 0
pub const N_TLATEST: int = 1
const N_T_HOR_AID: int = 2
const N_T_VPOS_AID: int = 3
const N_T_VVEL_AID: int = 4
const N_T_HPOS_FUSE: int = 5
const N_T_HGT_FUSE: int = 6
const N_T_HVEL_FUSE: int = 7
const N_T_VVEL_FUSE: int = 8
const N_T_HDG_FUSE: int = 9
const N_T_TERR_FUSE: int = 10
const N_T_BAD_VACC: int = 11
const N_T_GOOD_VACC: int = 12
const N_CLIP: int = 13
const N_BARO_CNT: int = 16
const N_MAG_CNT: int = 17
#: State reset counters: horizontal velocity, vertical velocity, horizontal position, vertical position,
#: quaternion, terrain (each wraps at 256 like PX4's uint8_t).
pub const N_RC: int = 18
const N_RCP: int = 24
const N_HGT_REF: int = 30
const N_IMU_LEN: int = 31
const N_OBS_LEN: int = 32
const N_MIN_OBS: int = 33
const N_T_ON_GROUND: int = 34
const N_T_IN_AIR: int = 35
const N_T_GND_EFFECT: int = 36
const N_T_MAG_PUSH: int = 37
const N_T_BARO_PUSH: int = 38
const N_T_GPS_PUSH: int = 39
const N_WMM_CHECKED: int = 40
const N_T_MAG_CHK_FAIL: int = 41
const N_FLT_MAG_ALIGN: int = 42
const N_MAG_LPF_T: int = 43
const N_ORIGIN_T: int = 44
const N_T_GNSS_ACCEPT: int = 45
const N_T_GNSS_HGT_REJ: int = 46
const N_GPOS_SEL: int = 47
const N_GHGT_SEL: int = 48
const N_T_YAWEST: int = 49
const N_ZVU_T: int = 50
#: Integer parameter slots in `n`.
pub const PN_PREDICT_US: int = 60
pub const PN_IMU_CTRL: int = 61
pub const PN_HGT_REF: int = 62
pub const PN_BARO_CTRL: int = 63
pub const PN_GPS_CTRL: int = 64
pub const PN_GPS_MODE: int = 65
pub const PN_DECL_TYPE: int = 66
pub const PN_MAG_TYPE: int = 67
pub const PN_SYNT_MAG_Z: int = 68
pub const PN_MAG_CHECK: int = 69
pub const PN_NOAID_TOUT: int = 70
pub const PN_RNG_CTRL: int = 71
pub const PN_DRAG_CTRL: int = 72
pub const PN_GNSS_YAW_WAIT: int = 73
pub const PN_FUSE_BETA: int = 74
const N_AID: int = 80
const N_DS: int = 100
const N_IMUB: int = 104
const N_MAGB: int = 130
const N_BAROB: int = 155
const N_GPSB: int = 180
const N_GPSS: int = 265
const N_OPB: int = 270
const N_OPVB: int = 296
const N_OP_TU: int = 293
const N_OP_TNEW: int = 294
const N_OP_TC: int = 295
#: Input slots in `n` for `ekf_set_gps`: fix type, satellites, receiver selection count.
pub const N_IN: int = 320
const N_ASPB: int = 360
const N_ASPS: int = 383
#: Size of the integer buffer `n`.
pub const N_SIZE: int = 390

#: Flag buffer `b`: control status bits (PX4's filter_control_status_u bit numbers), their previous values,
#: fault status bits, information event bits, then internal flags.
pub const B_CS: int = 0
const B_CSP: int = 52
#: Fault status (fault_status_u bit numbers) and information events (information_event_status_u).
pub const B_FS: int = 104
pub const B_IE: int = 116
const B_INIT: int = 135
const B_FILT_INIT: int = 136
const B_IMU_UPDATED: int = 137
const B_FIRST_IMU: int = 138
const B_GPS_READY: int = 139
const B_GPS_INTERMIT: int = 140
const B_GNSS_USABLE: int = 141
const B_GNSS_CHK_REP: int = 142
const B_ORIGIN: int = 143
const B_TERR_VALID: int = 144
const B_HDR_EXC: int = 145
const B_VPOS_EXC: int = 146
const B_VVEL_EXC: int = 147
const B_ABI: int = 148
const B_GBI: int = 151
const B_MAG_BIAS_OBS: int = 154
#: Sensor fusion enable flags (EKF2_SENS_EN): GNSS, optical flow, vision, baro, range, mag, airspeed, beacon, aux pos.
pub const B_FC_EN: int = 155
const B_FC_AV: int = 164
const FC_GPS: int = 0
const FC_OF: int = 1
const FC_EV: int = 2
const FC_BARO: int = 3
const FC_RNG: int = 4
const FC_MAG: int = 5
const FC_ASPD: int = 6
const FC_RNGBCN: int = 7
const B_EXT_WIND: int = 173
const B_BUF_MAG: int = 174
const B_BUF_BARO: int = 175
const B_BUF_GPS: int = 176
const B_YE_WAS_ACTIVE: int = 177
const B_YE_RESTARTED: int = 178
const B_BE_BARO_ACT: int = 179
const B_BE_GPS_ACT: int = 180
const B_AID: int = 400
const B_DS_CLIP: int = 197
const B_IMUB: int = 200
const B_MAGB: int = 261
const B_BAROB: int = 282
const B_GPSB: int = 303
const B_GPSS: int = 384
const B_OPB_FW: int = 388
const B_OPVB_FW: int = 389
#: Input slots in `b` for `ekf_set_gps`: spoofed, jammed, usable, speed accuracy passes the strict check.
pub const B_IN: int = 390
const B_ASPB: int = 420
const B_BUF_ASPD: int = 441
#: Set when airspeed samples are synthetic (`ekf_set_synthetic_airspeed`).
pub const B_SYNTH_ASPD: int = 442
#: Size of the flag buffer `b`.
pub const B_SIZE: int = 450

const CS_TILT: int = 0
const CS_YAW: int = 1
const CS_GNSS_POS: int = 2
const CS_OPT_FLOW: int = 3
const CS_MAG_HDG: int = 4
const CS_MAG_3D: int = 5
const CS_MAG_DEC: int = 6
const CS_IN_AIR: int = 7
const CS_WIND: int = 8
const CS_BARO_HGT: int = 9
const CS_RNG_HGT: int = 10
const CS_GPS_HGT: int = 11
const CS_EV_POS: int = 12
const CS_EV_YAW: int = 13
const CS_EV_HGT: int = 14
const CS_FUSE_BETA: int = 15
const CS_MAG_DIST: int = 16
const CS_FIXED_WING: int = 17
const CS_MAG_FAULT: int = 18
const CS_FUSE_ASPD: int = 19
const CS_GND_EFFECT: int = 20
const CS_GNSS_YAW: int = 22
const CS_MAG_ALIGNED: int = 23
const CS_EV_VEL: int = 24
const CS_SYNT_MAG_Z: int = 25
const CS_AT_REST: int = 26
const CS_RNG_FAULT: int = 28
const CS_INERTIAL_DR: int = 29
const CS_WIND_DR: int = 30
const CS_FAKE_POS: int = 32
const CS_FAKE_HGT: int = 33
const CS_GRAVITY: int = 34
const CS_MAG: int = 35
const CS_MAG_HDG_CONS: int = 37
const CS_AUX_GPOS: int = 38
const CS_RNG_TERRAIN: int = 39
const CS_OF_TERRAIN: int = 40
const CS_VALID_FAKE_POS: int = 41
const CS_CONST_POS: int = 42
const CS_BARO_FAULT: int = 43
const CS_GNSS_VEL: int = 44
const CS_GNSS_FAULT: int = 45
const CS_YAW_MANUAL: int = 46
const CS_GNSS_HGT_FAULT: int = 47
const CS_HDG_OBS: int = 49
const CS_RNGBCN: int = 50
const CS_ARMED: int = 51
const CS_IN_TRANSITION: int = 48
const FS_BAD_MAG_X: int = 0
const FS_BAD_MAG_DECL: int = 4
const FS_BAD_ASPD: int = 5
const FS_BAD_BETA: int = 6
const FS_BAD_OF_X: int = 7
const FS_BAD_ACC_V: int = 10
const FS_BAD_ACC_CLIP: int = 11
const IE_GPS_CHECKS: int = 0
const IE_RESET_VEL_GPS: int = 1
const IE_RESET_VEL_ZERO: int = 4
const IE_RESET_POS_LK: int = 5
const IE_RESET_POS_GPS: int = 6
const IE_START_GPS: int = 8
const IE_YAW_IMU_GPS: int = 12
const IE_RESET_HGT_BARO: int = 13
const IE_RESET_HGT_GPS: int = 14

const HS_BARO: int = 0
const HS_GNSS: int = 1
const HS_RANGE: int = 2
const HS_EV: int = 3
const HS_UNKNOWN: int = 4

fn _f(f: list[float], i: int) -> f32 {
    let v: f32 = f[i]
    return v
}

fn _cs(b: list[bool], i: int) -> bool { return b[B_CS + i] }

fn _csp(b: list[bool], i: int) -> bool { return b[B_CSP + i] }

fn _u64f(x: int) -> f32 {
    var d: float = x
    if x < 0 { d = U64 + d }
    let r: f32 = d
    return r
}

fn _sgni(x: f32) -> f32 {
    if _lt(0.0, x) { return 1.0 }
    if _lt(x, 0.0) { return -1.0 }
    return 0.0
}

fn _roundf_pos(x: f32) -> int {
    let d: float = x
    return int(floor(d + 0.5))
}

fn _wrap_pi(x: f32) -> f32 {
    let lo: f32 = -PI_F
    let hi: f32 = PI_F
    if _le(lo, x) and _lt(x, hi) { return x }
    if x != x { return x }
    let range: f32 = hi - lo
    let inv: f32 = 1.0 / range
    let t: f32 = (x - lo) * inv
    let nw: f32 = floor(t)
    return x - range * nw
}

fn _wrap_pi_d(x: float) -> float {
    let lo: float = -PI_D
    let hi: float = PI_D
    if x == x and lo <= x and x < hi { return x }
    if x != x { return x }
    let range: float = hi - lo
    let inv: float = 1.0 / range
    return x - range * floor((x - lo) * inv)
}

fn _dnan() -> float {
    let big: float = 1.0e308
    let inf: float = big * 10.0
    return inf - inf
}

fn _v(x: f32, y: f32, z: f32) -> vec3 { return vec3(x, y, z) }

fn _ld3(f: list[float], o: int) -> vec3 {
    let x: f32 = f[o]
    let y: f32 = f[o + 1]
    let z: f32 = f[o + 2]
    return vec3(x, y, z)
}

fn _st3(f: list[float], o: int, v: vec3) -> void {
    f[o] = v.x
    f[o + 1] = v.y
    f[o + 2] = v.z
}

fn _vadd(a: vec3, c: vec3) -> vec3 {
    let x: f32 = a.x + c.x
    let y: f32 = a.y + c.y
    let z: f32 = a.z + c.z
    return vec3(x, y, z)
}

fn _vsub(a: vec3, c: vec3) -> vec3 {
    let x: f32 = a.x - c.x
    let y: f32 = a.y - c.y
    let z: f32 = a.z - c.z
    return vec3(x, y, z)
}

fn _vmul(a: vec3, s: f32) -> vec3 {
    let x: f32 = a.x * s
    let y: f32 = a.y * s
    let z: f32 = a.z * s
    return vec3(x, y, z)
}

fn _vdiv(a: vec3, s: f32) -> vec3 { return _vmul(a, _div(1.0, s)) }

fn _vdot(a: vec3, c: vec3) -> f32 {
    let s: f32 = 0.0
    return s + a.x * c.x + a.y * c.y + a.z * c.z
}

fn _vnorm(a: vec3) -> f32 { return _sqrt(_vdot(a, a)) }

fn _vcross(a: vec3, c: vec3) -> vec3 {
    let x: f32 = a.y * c.z - a.z * c.y
    let y: f32 = -a.x * c.z + a.z * c.x
    let z: f32 = a.x * c.y - a.y * c.x
    return vec3(x, y, z)
}

fn _vfinite(a: vec3) -> bool { return _finite(a.x) and _finite(a.y) and _finite(a.z) }

fn _vlonger(a: vec3, t: f32) -> bool { return _gt(_vdot(a, a), t * t) }

fn _q(w: f32, x: f32, y: f32, z: f32) -> quat { return quat(x, y, z, w) }

fn _ldq(f: list[float], o: int) -> quat {
    let w: f32 = f[o]
    let x: f32 = f[o + 1]
    let y: f32 = f[o + 2]
    let z: f32 = f[o + 3]
    return quat(x, y, z, w)
}

fn _stq(f: list[float], o: int, q: quat) -> void {
    f[o] = q.w
    f[o + 1] = q.x
    f[o + 2] = q.y
    f[o + 3] = q.z
}

fn _qmul(q: quat, p: quat) -> quat {
    let w: f32 = q.w * p.w - q.x * p.x - q.y * p.y - q.z * p.z
    let x: f32 = q.x * p.w + q.w * p.x - q.z * p.y + q.y * p.z
    let y: f32 = q.y * p.w + q.z * p.x + q.w * p.y - q.x * p.z
    let z: f32 = q.z * p.w - q.y * p.x + q.x * p.y + q.w * p.z
    return _q(w, x, y, z)
}

fn _qdot(q: quat) -> f32 {
    let s: f32 = 0.0
    return s + q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z
}

fn _qinv(q: quat) -> quat {
    let n: f32 = _qdot(q)
    return _q(_div(q.w, n), _div(-q.x, n), _div(-q.y, n), _div(-q.z, n))
}

fn _qscale(q: quat, k: f32) -> quat { return _q(q.w * k, q.x * k, q.y * k, q.z * k) }

fn _qnormalized(q: quat) -> quat { return _qscale(q, _div(1.0, _sqrt(_qdot(q)))) }

fn _qcanonical(q: quat) -> quat {
    if _gt(fabs(q.w), FLT_EPS) { return _qscale(q, _sgni(q.w)) }
    if _gt(fabs(q.x), FLT_EPS) { return _qscale(q, _sgni(q.x)) }
    if _gt(fabs(q.y), FLT_EPS) { return _qscale(q, _sgni(q.y)) }
    if _gt(fabs(q.z), FLT_EPS) { return _qscale(q, _sgni(q.z)) }
    return q
}

fn _qimag(q: quat) -> vec3 { return vec3(q.x, q.y, q.z) }

fn _qrot(q: quat, v: vec3) -> vec3 {
    let zero: f32 = 0.0
    let r = _qmul(_qmul(q, _q(zero, v.x, v.y, v.z)), _qinv(q))
    return vec3(r.x, r.y, r.z)
}

fn _qrot_inv(q: quat, v: vec3) -> vec3 {
    let zero: f32 = 0.0
    let r = _qmul(_qmul(_qinv(q), _q(zero, v.x, v.y, v.z)), q)
    return vec3(r.x, r.y, r.z)
}

fn _q_from_rotvec(v: vec3) -> quat {
    let angle: f32 = _vnorm(v)
    if _lt(angle, 1e-10) { return _q(1.0, 0.0, 0.0, 0.0) }
    let axis = _vdiv(v, angle)
    let half: f32 = angle / 2.0
    let mag: f32 = _sinf(half)
    return _q(_cosf(half), axis.x * mag, axis.y * mag, axis.z * mag)
}

fn _rotvec_from_q(q: quat) -> vec3 {
    let im = _qimag(q)
    let mag: f32 = _vnorm(im)
    if _ge(fabs(mag), 1e-10) {
        let two: f32 = 2.0
        let k: f32 = _div(two * _atan2f(mag, q.w), mag)
        return _vmul(im, k)
    }
    let two: f32 = 2.0
    return _vmul(im, two * _sgni(q.w))
}

fn _q_between(src: vec3, dst: vec3) -> quat {
    var cr = _vcross(src, dst)
    let dt: f32 = _vdot(src, dst)
    var w: f32 = 0.0
    if _lt(_vnorm(cr), 1e-5) and _lt(dt, 0.0) {
        let ax: f32 = fabs(src.x)
        let ay: f32 = fabs(src.y)
        let az: f32 = fabs(src.z)
        var pick = vec3(0.0, 0.0, 1.0)
        if _lt(ax, ay) {
            if _lt(ax, az) { pick = vec3(1.0, 0.0, 0.0) }
        } elif _lt(ay, az) {
            pick = vec3(0.0, 1.0, 0.0)
        }
        cr = _vcross(src, pick)
    } else {
        w = dt + _sqrt(_vdot(src, src) * _vdot(dst, dst))
    }
    return _qnormalized(_q(w, cr.x, cr.y, cr.z))
}

fn _dcm_store(f: list[float], o: int, q: quat) -> void {
    let a: f32 = q.w
    let bq: f32 = q.x
    let c: f32 = q.y
    let dq: f32 = q.z
    let ab: f32 = a * bq
    let ac: f32 = a * c
    let ad: f32 = a * dq
    let bb: f32 = bq * bq
    let bc: f32 = bq * c
    let bd: f32 = bq * dq
    let cc: f32 = c * c
    let cd: f32 = c * dq
    let dd: f32 = dq * dq
    let one: f32 = 1.0
    let two: f32 = 2.0
    f[o] = one - two * (cc + dd)
    f[o + 1] = two * (bc - ad)
    f[o + 2] = two * (ac + bd)
    f[o + 3] = two * (bc + ad)
    f[o + 4] = one - two * (bb + dd)
    f[o + 5] = two * (cd - ab)
    f[o + 6] = two * (bd - ac)
    f[o + 7] = two * (ab + cd)
    f[o + 8] = one - two * (bb + cc)
}

fn _inv_dcm_store(f: list[float], o: int, q: quat) -> void {
    let q00: f32 = q.w * q.w
    let q11: f32 = q.x * q.x
    let q22: f32 = q.y * q.y
    let q33: f32 = q.z * q.z
    let q01: f32 = q.w * q.x
    let q02: f32 = q.w * q.y
    let q03: f32 = q.w * q.z
    let q12: f32 = q.x * q.y
    let q13: f32 = q.x * q.z
    let q23: f32 = q.y * q.z
    let two: f32 = 2.0
    f[o] = q00 + q11 - q22 - q33
    f[o + 4] = q00 - q11 + q22 - q33
    f[o + 8] = q00 - q11 - q22 + q33
    f[o + 3] = two * (q12 - q03)
    f[o + 6] = two * (q13 + q02)
    f[o + 1] = two * (q12 + q03)
    f[o + 7] = two * (q23 - q01)
    f[o + 2] = two * (q13 - q02)
    f[o + 5] = two * (q23 + q01)
}

fn _q_from_dcm(f: list[float], o: int) -> quat {
    let r00: f32 = f[o]
    let r01: f32 = f[o + 1]
    let r02: f32 = f[o + 2]
    let r10: f32 = f[o + 3]
    let r11: f32 = f[o + 4]
    let r12: f32 = f[o + 5]
    let r20: f32 = f[o + 6]
    let r21: f32 = f[o + 7]
    let r22: f32 = f[o + 8]
    let zero: f32 = 0.0
    var t: f32 = zero + r00 + r11 + r22
    if _gt(t, 0.0) {
        t = _sqrt(1.0 + t)
        let w: f32 = 0.5 * t
        t = 0.5 / t
        return _q(w, (r21 - r12) * t, (r02 - r20) * t, (r10 - r01) * t)
    }
    if _gt(r00, r11) and _gt(r00, r22) {
        t = _sqrt(1.0 + r00 - r11 - r22)
        let x: f32 = 0.5 * t
        t = 0.5 / t
        return _q((r21 - r12) * t, x, (r10 + r01) * t, (r02 + r20) * t)
    }
    if _gt(r11, r22) {
        t = _sqrt(1.0 - r00 + r11 - r22)
        let y: f32 = 0.5 * t
        t = 0.5 / t
        return _q((r02 - r20) * t, (r10 + r01) * t, y, (r21 + r12) * t)
    }
    t = _sqrt(1.0 - r00 - r11 + r22)
    let z: f32 = 0.5 * t
    t = 0.5 / t
    return _q((r10 - r01) * t, (r02 + r20) * t, (r21 + r12) * t, z)
}

fn _mv(f: list[float], o: int, v: vec3) -> vec3 {
    let s: f32 = 0.0
    let x: f32 = s + _f(f, o) * v.x + _f(f, o + 1) * v.y + _f(f, o + 2) * v.z
    let y: f32 = s + _f(f, o + 3) * v.x + _f(f, o + 4) * v.y + _f(f, o + 5) * v.z
    let z: f32 = s + _f(f, o + 6) * v.x + _f(f, o + 7) * v.y + _f(f, o + 8) * v.z
    return vec3(x, y, z)
}

fn _mtv(f: list[float], o: int, v: vec3) -> vec3 {
    let s: f32 = 0.0
    let x: f32 = s + _f(f, o) * v.x + _f(f, o + 3) * v.y + _f(f, o + 6) * v.z
    let y: f32 = s + _f(f, o + 1) * v.x + _f(f, o + 4) * v.y + _f(f, o + 7) * v.z
    let z: f32 = s + _f(f, o + 2) * v.x + _f(f, o + 5) * v.y + _f(f, o + 8) * v.z
    return vec3(x, y, z)
}

fn _dcm_from_euler(f: list[float], o: int, phi: f32, theta: f32, psi: f32) -> void {
    let cphi: f32 = _cosf(phi)
    let sphi: f32 = _sinf(phi)
    let cthe: f32 = _cosf(theta)
    let sthe: f32 = _sinf(theta)
    let cpsi: f32 = _cosf(psi)
    let spsi: f32 = _sinf(psi)
    f[o] = cthe * cpsi
    f[o + 1] = -cphi * spsi + sphi * sthe * cpsi
    f[o + 2] = sphi * spsi + cphi * sthe * cpsi
    f[o + 3] = cthe * spsi
    f[o + 4] = cphi * cpsi + sphi * sthe * spsi
    f[o + 5] = -sphi * cpsi + cphi * sthe * spsi
    f[o + 6] = -sthe
    f[o + 7] = sphi * cthe
    f[o + 8] = cphi * cthe
}

fn _euler_theta(f: list[float], o: int) -> f32 { return _asinf(-_f(f, o + 6)) }

fn _euler_phi(f: list[float], o: int) -> f32 {
    let theta: f32 = _euler_theta(f, o)
    let hp: f32 = HALF_PI_F
    if _lt(fabs(theta - hp), 1.0e-3) or _lt(fabs(theta + hp), 1.0e-3) { return 0.0 }
    return _atan2f(_f(f, o + 7), _f(f, o + 8))
}

fn _euler_psi(f: list[float], o: int) -> f32 {
    let theta: f32 = _euler_theta(f, o)
    let hp: f32 = HALF_PI_F
    if _lt(fabs(theta - hp), 1.0e-3) { return _atan2f(_f(f, o + 5), _f(f, o + 2)) }
    if _lt(fabs(theta + hp), 1.0e-3) { return _atan2f(-_f(f, o + 5), -_f(f, o + 2)) }
    return _atan2f(_f(f, o + 3), _f(f, o))
}

fn _use321(f: list[float], o: int) -> bool { return _lt(fabs(_f(f, o + 6)), fabs(_f(f, o + 7))) }

fn _euler_yaw(f: list[float], o: int) -> f32 {
    if _use321(f, o) { return _atan2f(_f(f, o + 3), _f(f, o)) }
    return _atan2f(-_f(f, o + 1), _f(f, o + 4))
}

fn _euler_yaw_q(f: list[float], q: quat) -> f32 {
    _dcm_store(f, F_T9B, q)
    return _euler_yaw(f, F_T9B)
}

fn _update_yaw(f: list[float], o: int, yaw: f32, out: int) -> void {
    if _use321(f, o) {
        let theta: f32 = _euler_theta(f, o)
        let phi: f32 = _euler_phi(f, o)
        _dcm_from_euler(f, out, phi, theta, yaw)
        return
    }
    let r0: f32 = yaw
    let r1: f32 = _asinf(_f(f, o + 7))
    let r2: f32 = _atan2f(-_f(f, o + 6), _f(f, o + 8))
    let c2: f32 = _cosf(r2)
    let s2: f32 = _sinf(r2)
    let s1: f32 = _sinf(r1)
    let c1: f32 = _cosf(r1)
    let s0: f32 = _sinf(r0)
    let c0: f32 = _cosf(r0)
    f[out] = c0 * c2 - s0 * s1 * s2
    f[out + 4] = c0 * c1
    f[out + 8] = c2 * c1
    f[out + 1] = -c1 * s0
    f[out + 2] = s2 * c0 + c2 * s1 * s0
    f[out + 3] = c2 * s0 + s2 * s1 * c0
    f[out + 5] = s0 * s2 - s1 * c0 * c2
    f[out + 6] = -s2 * c1
    f[out + 7] = s1
}

const N_NZ: int = 330

fn _radii_n(lat: float) -> float {
    let s: float = WGS84_E * sin(lat)
    let tmp: float = 1.0 - s * s
    let st: float = sqrt(tmp)
    return WGS84_RN_NUM / (tmp * st)
}

fn _radii_e(lat: float) -> float {
    let s: float = WGS84_E * sin(lat)
    let tmp: float = 1.0 - s * s
    let st: float = sqrt(tmp)
    return WGS84_A / st
}

fn _wgs84_gravity(lat: float) -> f32 {
    let s: float = sin(lat)
    let s2: float = s * s
    let g: float = WGS84_G_EQ * (1.0 + WGS84_SOMIG * s2) / sqrt(1.0 - WGS84_E2 * s2)
    let r: f32 = g
    return r
}

fn _lla_add(d: list[float], f: list[float], dl: int, fa: int, dn: f32, de: f32, dd: f32) -> void {
    let lat: float = d[dl]
    let lon: float = d[dl + 1]
    let alt: f32 = f[fa]
    let altd: float = alt
    let dx: float = _radii_n(lat) + altd
    let dy: float = (_radii_e(lat) + altd) * cos(lat)
    let dnd: float = dn
    let ded: float = de
    d[dl] = _wrap_pi_d(lat + dnd / dx)
    d[dl + 1] = _wrap_pi_d(lon + ded / dy)
    let na: f32 = alt - dd
    f[fa] = na
}

fn _lla_add2(d: list[float], f: list[float], dl: int, fa: int, dn: f32, de: f32) -> void {
    let lat: float = d[dl]
    let lon: float = d[dl + 1]
    let alt: f32 = f[fa]
    let altd: float = alt
    let dx: float = _radii_n(lat) + altd
    let dy: float = (_radii_e(lat) + altd) * cos(lat)
    let dnd: float = dn
    let ded: float = de
    d[dl] = _wrap_pi_d(lat + dnd / dx)
    d[dl + 1] = _wrap_pi_d(lon + ded / dy)
}

fn _lla_sub_n(lat1: float, lon1: float, alt1: f32, lat2: float) -> f32 {
    let dlat: float = _wrap_pi_d(lat1 - lat2)
    let altd: float = alt1
    let r: f32 = dlat * (_radii_n(lat1) + altd)
    return r
}

fn _lla_sub_e(lat1: float, lon1: float, alt1: f32, lon2: float) -> f32 {
    let dlon: float = _wrap_pi_d(lon1 - lon2)
    let altd: float = alt1
    let r: f32 = dlon * ((_radii_e(lat1) + altd) * cos(lat1))
    return r
}

fn _ang_rate_nav(d: list[float], f: list[float], v: vec3) -> vec3 {
    let lat: float = d[D_GPOS]
    let alt: f32 = f[F_GPOS_ALT]
    let rn: f32 = _radii_n(lat)
    let re: f32 = _radii_e(lat)
    let latf: f32 = lat
    let latfd: float = latf
    let t: f32 = tan(latfd)
    let x: f32 = v.y / (re + alt)
    let y: f32 = -v.x / (rn + alt)
    let z: f32 = -v.y * t / (re + alt)
    return vec3(x, y, z)
}

fn _proj_x(rlat: float, rlon: float, rs: float, rc: float, lat: float, lon: float) -> f32 {
    let lat_rad: float = lat * DEG2RAD_D
    let lon_rad: float = lon * DEG2RAD_D
    let sin_lat: float = sin(lat_rad)
    let cos_lat: float = cos(lat_rad)
    let cos_d_lon: float = cos(lon_rad - rlon)
    var arg: float = rs * sin_lat + rc * cos_lat * cos_d_lon
    if arg < -1.0 { arg = -1.0 }
    if arg > 1.0 { arg = 1.0 }
    let c: float = acos(arg)
    var k: float = 1.0
    if fabs(c) > 0.0 { k = c / sin(c) }
    let x: f32 = k * (rc * sin_lat - rs * cos_lat * cos_d_lon) * EARTH_RADIUS
    return x
}

fn _proj_y(rlat: float, rlon: float, rs: float, rc: float, lat: float, lon: float) -> f32 {
    let lat_rad: float = lat * DEG2RAD_D
    let lon_rad: float = lon * DEG2RAD_D
    let sin_lat: float = sin(lat_rad)
    let cos_lat: float = cos(lat_rad)
    let cos_d_lon: float = cos(lon_rad - rlon)
    var arg: float = rs * sin_lat + rc * cos_lat * cos_d_lon
    if arg < -1.0 { arg = -1.0 }
    if arg > 1.0 { arg = 1.0 }
    let c: float = acos(arg)
    var k: float = 1.0
    if fabs(c) > 0.0 { k = c / sin(c) }
    let y: f32 = k * cos_lat * sin(lon_rad - rlon) * EARTH_RADIUS
    return y
}

fn _dasin(x: float) -> float {
    if x != x or x > 1.0 or x < -1.0 { return _dnan() }
    return asin(x)
}

fn _reproj(
    d: list[float],
    rlat: float,
    rlon: float,
    rs: float,
    rc: float,
    x: f32,
    y: f32,
    out: int
) -> void {
    let xd: float = x
    let yd: float = y
    let x_rad: float = xd / EARTH_RADIUS
    let y_rad: float = yd / EARTH_RADIUS
    let c: float = sqrt(x_rad * x_rad + y_rad * y_rad)
    if fabs(c) > 0.0 {
        let sin_c: float = sin(c)
        let cos_c: float = cos(c)
        let lat_rad: float = _dasin(cos_c * rs + x_rad * sin_c * rc / c)
        let lon_rad: float = rlon + atan2(y_rad * sin_c, c * rc * cos_c - x_rad * rs * sin_c)
        d[out] = lat_rad * RAD2DEG_D
        d[out + 1] = lon_rad * RAD2DEG_D
    } else {
        d[out] = rlat * RAD2DEG_D
        d[out + 1] = rlon * RAD2DEG_D
    }
}

fn _origin_init(
    d: list[float],
    n: list[int],
    b: list[bool],
    lat: float,
    lon: float,
    t: int
) -> void {
    n[N_ORIGIN_T] = t
    let rl: float = lat * DEG2RAD_D
    d[D_ORIGIN] = rl
    d[D_ORIGIN + 1] = lon * DEG2RAD_D
    d[D_ORIGIN + 2] = sin(rl)
    d[D_ORIGIN + 3] = cos(rl)
    b[B_ORIGIN] = true
}

fn _local_x(d: list[float], b: list[bool], lat: float, lon: float) -> f32 {
    if b[B_ORIGIN] {
        return _proj_x(d[D_ORIGIN], d[D_ORIGIN + 1], d[D_ORIGIN + 2], d[D_ORIGIN + 3], lat, lon)
    }
    return _proj_x(0.0, 0.0, 0.0, 1.0, lat, lon)
}

fn _local_y(d: list[float], b: list[bool], lat: float, lon: float) -> f32 {
    if b[B_ORIGIN] {
        return _proj_y(d[D_ORIGIN], d[D_ORIGIN + 1], d[D_ORIGIN + 2], d[D_ORIGIN + 3], lat, lon)
    }
    return _proj_y(0.0, 0.0, 0.0, 1.0, lat, lon)
}

fn _gpos_lat_deg(d: list[float]) -> float {
    let r: float = d[D_GPOS]
    return r * RAD2DEG_D
}

fn _gpos_lon_deg(d: list[float]) -> float {
    let r: float = d[D_GPOS + 1]
    return r * RAD2DEG_D
}

fn _rb_alloc(n: list[int], b: list[bool], nb: int, fw: int, size: int) -> void {
    n[nb] = 0
    n[nb + 1] = 0
    n[nb + 2] = size
    for i in 0..size { n[nb + 3 + i] = 0 }
    b[fw] = true
}

fn _rb_next(n: list[int], nb: int, i: int) -> int {
    let size = n[nb + 2]
    if size <= 0 { return 0 }
    return if i + 1 >= size { 0 } else { i + 1 }
}

fn _rb_push(n: list[int], b: list[bool], nb: int, fw: int, t: int) -> int {
    var head_new = n[nb]
    if not b[fw] { head_new = _rb_next(n, nb, n[nb]) }
    n[nb + 3 + head_new] = t
    n[nb] = head_new
    if n[nb] == n[nb + 1] and not b[fw] {
        n[nb + 1] = _rb_next(n, nb, n[nb + 1])
    } else {
        b[fw] = false
    }
    return head_new
}

fn _u64_ge(a: int, c: int) -> bool {
    if (a < 0) == (c < 0) { return a >= c }
    return a < 0
}

fn _rb_pop(n: list[int], b: list[bool], nb: int, fw: int, timestamp: int, tout: int) -> int {
    let size = n[nb + 2]
    let head = n[nb]
    for i in 0..size {
        var index = head - i
        if index < 0 { index = size + index }
        let t = n[nb + 3 + index]
        if _u64_ge(timestamp, t) and not _u64_ge(timestamp, t + 100000) {
            n[tout] = t
            if index == head {
                n[nb + 1] = head
                b[fw] = true
            } else {
                n[nb + 1] = _rb_next(n, nb, index)
            }
            n[nb + 3 + index] = 0
            return index
        }
        if index == n[nb + 1] { return -1 }
    }
    return -1
}

fn _pp(f: list[float], i: int, j: int) -> f32 {
    let v: f32 = f[F_P + NS * i + j]
    return v
}

fn _uncorr1(f: list[float], first: int, v: f32) -> void {
    for j in 0..NS { f[F_P + NS * first + j] = 0.0 }
    for i in 0..NS { f[F_P + NS * i + first] = 0.0 }
    f[F_P + NS * first + first] = v
}

fn _uncorr2(f: list[float], first: int, v0: f32, v1: f32) -> void {
    for r in first..first + 2 {
        for j in 0..NS { f[F_P + NS * r + j] = 0.0 }
    }
    for i in 0..NS {
        f[F_P + NS * i + first] = 0.0
        f[F_P + NS * i + first + 1] = 0.0
    }
    f[F_P + NS * first + first] = v0
    f[F_P + NS * (first + 1) + first + 1] = v1
}

fn _uncorr3(f: list[float], first: int, v0: f32, v1: f32, v2: f32) -> void {
    for r in first..first + 3 {
        for j in 0..NS { f[F_P + NS * r + j] = 0.0 }
    }
    for i in 0..NS {
        f[F_P + NS * i + first] = 0.0
        f[F_P + NS * i + first + 1] = 0.0
        f[F_P + NS * i + first + 2] = 0.0
    }
    f[F_P + NS * first + first] = v0
    f[F_P + NS * (first + 1) + first + 1] = v1
    f[F_P + NS * (first + 2) + first + 2] = v2
}

fn _is_timed_out(n: list[int], last: int, timeout: int) -> bool {
    return last == 0 or last + timeout < n[N_TDELAYED]
}

fn _is_recent(n: list[int], ts: int, interval: int) -> bool {
    return ts != 0 and ts + interval > n[N_TDELAYED]
}

fn _is_newest_recent(n: list[int], ts: int, interval: int) -> bool {
    return ts != 0 and ts + interval > n[N_TLATEST]
}

fn _n_hpos_sources(b: list[bool]) -> int {
    var c = 0
    if _cs(b, CS_GNSS_POS) { c += 1 }
    if _cs(b, CS_EV_POS) { c += 1 }
    if _cs(b, CS_AUX_GPOS) { c += 1 }
    if _cs(b, CS_RNGBCN) { c += 1 }
    return c
}

fn _n_hvel_sources(b: list[bool]) -> int {
    var c = 0
    if _cs(b, CS_GNSS_VEL) { c += 1 }
    if _cs(b, CS_OPT_FLOW) { c += 1 }
    if _cs(b, CS_EV_VEL) { c += 1 }
    if _cs(b, CS_FUSE_ASPD) and _cs(b, CS_FUSE_BETA) { c += 1 }
    return c
}

fn _n_vpos_sources(b: list[bool]) -> int {
    var c = 0
    if _cs(b, CS_GPS_HGT) { c += 1 }
    if _cs(b, CS_BARO_HGT) { c += 1 }
    if _cs(b, CS_RNG_HGT) { c += 1 }
    if _cs(b, CS_EV_HGT) { c += 1 }
    return c
}

fn _n_vvel_sources(b: list[bool]) -> int {
    var c = 0
    if _cs(b, CS_GNSS_VEL) { c += 1 }
    if _cs(b, CS_EV_VEL) { c += 1 }
    return c
}

fn _other_than(count: int, flag: bool) -> bool { return if flag { count > 1 } else { count > 0 } }

fn _horiz_aiding(b: list[bool]) -> bool { return _n_hpos_sources(b) + _n_hvel_sources(b) > 0 }

fn _vert_aiding(b: list[bool]) -> bool { return _n_vpos_sources(b) > 0 or _n_vvel_sources(b) > 0 }

fn _ne_aiding(b: list[bool]) -> bool {
    return _cs(b, CS_GNSS_POS) or _cs(b, CS_GNSS_VEL) or _cs(b, CS_AUX_GPOS)
}

fn _tilt_var(f: list[float]) -> f32 { return _pp(f, 0, 0) + _pp(f, 1, 1) }

fn _clear_inhibited(f: list[float], b: list[bool], k: int) -> void {
    if not _cs(b, CS_HDG_OBS) { f[k + 2] = 0.0 }
    for i in 0..3 {
        if b[B_GBI + i] { f[k + 9 + i] = 0.0 }
    }
    for i in 0..3 {
        if b[B_ABI + i] { f[k + 12 + i] = 0.0 }
    }
    if not _cs(b, CS_MAG) {
        for i in 15..21 { f[k + i] = 0.0 }
    }
}

fn _fuse(f: list[float], d: list[float], b: list[bool], k: int, innovation: f32) -> void {
    let m1: f32 = -1.0
    let s: f32 = m1 * innovation
    let dq = _q_from_rotvec(_vmul(_ld3(f, k), s))
    let q = _qnormalized(_qmul(dq, _ldq(f, S_Q)))
    _stq(f, S_Q, q)
    _dcm_store(f, F_R, q)
    let lo: f32 = -1.0e3
    let hi: f32 = 1.0e3
    let vel = _vsub(_ld3(f, S_VEL), _vmul(_ld3(f, k + 3), innovation))
    _st3(
        f,
        S_VEL,
        vec3(_constrain(vel.x, lo, hi), _constrain(vel.y, lo, hi), _constrain(vel.z, lo, hi))
    )
    let pc = _vmul(_ld3(f, k + 6), -innovation)
    _lla_add(d, f, D_GPOS, F_GPOS_ALT, pc.x, pc.y, pc.z)
    f[S_POS] = 0.0
    f[S_POS + 1] = 0.0
    f[S_POS + 2] = -_f(f, F_GPOS_ALT)
    let gl: f32 = f[P_GYR_B_LIM]
    let gb = _vsub(_ld3(f, S_GB), _vmul(_ld3(f, k + 9), innovation))
    _st3(
        f,
        S_GB,
        vec3(_constrain(gb.x, -gl, gl), _constrain(gb.y, -gl, gl), _constrain(gb.z, -gl, gl))
    )
    let al: f32 = f[P_ABL_LIM]
    let ab = _vsub(_ld3(f, S_AB), _vmul(_ld3(f, k + 12), innovation))
    _st3(
        f,
        S_AB,
        vec3(_constrain(ab.x, -al, al), _constrain(ab.y, -al, al), _constrain(ab.z, -al, al))
    )
    if _cs(b, CS_MAG) {
        let one: f32 = 1.0
        let mi = _vsub(_ld3(f, S_MAGI), _vmul(_ld3(f, k + 15), innovation))
        _st3(
            f,
            S_MAGI,
            vec3(
                _constrain(mi.x, -one, one),
                _constrain(mi.y, -one, one),
                _constrain(mi.z, -one, one)
            )
        )
        let ml: f32 = 0.5
        let mb = _vsub(_ld3(f, S_MAGB), _vmul(_ld3(f, k + 18), innovation))
        _st3(
            f,
            S_MAGB,
            vec3(_constrain(mb.x, -ml, ml), _constrain(mb.y, -ml, ml), _constrain(mb.z, -ml, ml))
        )
    }
    if _cs(b, CS_WIND) {
        let wl: f32 = 1.0e2
        let w0: f32 = _f(f, S_WIND) - _f(f, k + 21) * innovation
        let w1: f32 = _f(f, S_WIND + 1) - _f(f, k + 22) * innovation
        f[S_WIND] = _constrain(w0, -wl, wl)
        f[S_WIND + 1] = _constrain(w1, -wl, wl)
    }
    let tl: f32 = 1.0e4
    let terr: f32 = _f(f, S_TERR) - _f(f, k + 23) * innovation
    f[S_TERR] = _constrain(terr, -tl, tl)
}

fn _apply_correction(f: list[float], d: list[float], b: list[bool], sc: int) -> void {
    _fuse(f, d, b, sc, -1.0)
}

fn _zero24(f: list[float], o: int) -> void {
    for i in 0..NS { f[o + i] = 0.0 }
}

fn _accumulate_direct(
    f: list[float],
    d: list[float],
    n: list[int],
    b: list[bool],
    innov: f32,
    innov_var: f32,
    r: f32,
    si: int,
    k: int,
    sc: int,
    constrain: bool
) -> void {
    for row in 0..NS { f[k + row] = _div(_pp(f, row, si), innov_var) }
    _clear_inhibited(f, b, k)
    for i in 0..NS { f[F_PH + i] = f[F_P + NS * si + i] }
    let phs: f32 = f[F_PH + si]
    for i in 0..NS {
        let ki: f32 = f[k + i]
        f[F_PTH + i] = _pp(f, i, si) - ki * phs
    }
    for i in 0..NS {
        let ki: f32 = f[k + i]
        let pthi: f32 = f[F_PTH + i]
        for j in 0..i + 1 {
            let kj: f32 = f[k + j]
            let phj: f32 = f[F_PH + j]
            let pt: f32 = _pp(f, i, j) - ki * phj
            let v: f32 = pt - pthi * kj + ki * r * kj
            f[F_P + NS * i + j] = v
            f[F_P + NS * j + i] = v
        }
    }
    if constrain { _constrain_variances(f, d, n, b) }
    let scs: f32 = f[sc + si]
    let ic: f32 = innov + scs
    for i in 0..NS {
        let v: f32 = _f(f, sc + i) - _f(f, k + i) * ic
        f[sc + i] = v
    }
}

fn _fuse_direct(
    f: list[float],
    d: list[float],
    n: list[int],
    b: list[bool],
    innov: f32,
    innov_var: f32,
    r: f32,
    si: int,
    constrain: bool
) -> void {
    let k = if constrain { F_K } else { F_K2 }
    let sc = if constrain { F_SC } else { F_SC2 }
    _zero24(f, sc)
    _accumulate_direct(f, d, n, b, innov, innov_var, r, si, k, sc, constrain)
    _apply_correction(f, d, b, sc)
}

fn _nonzero(f: list[float], n: list[int], h: int) -> int {
    var c = 0
    for i in 0..NS {
        let v: f32 = f[h + i]
        if not _le(fabs(v), 0.0) {
            n[N_NZ + c] = i
            c += 1
        }
    }
    return c
}

fn _multiply_sparse(f: list[float], n: list[int], h: int, cnt: int, out: int) -> void {
    for i in 0..NS {
        var s: f32 = 0.0
        for k in 0..cnt {
            let j = n[N_NZ + k]
            s = s + _pp(f, i, j) * _f(f, h + j)
        }
        f[out + i] = s
    }
}

fn _kalman_gain(f: list[float], n: list[int], h: int, innov_var: f32, out: int) -> void {
    let cnt = _nonzero(f, n, h)
    _multiply_sparse(f, n, h, cnt, out)
    let inv: f32 = _div(1.0, innov_var)
    for i in 0..NS {
        let v: f32 = _f(f, out + i) * inv
        f[out + i] = v
    }
}

fn _accumulate_update(
    f: list[float],
    d: list[float],
    n: list[int],
    b: list[bool],
    k: int,
    h: int,
    r: f32,
    innovation: f32,
    sc: int
) -> void {
    _clear_inhibited(f, b, k)
    for i in 0..NS { f[F_KL + i] = f[k + i] }
    let cnt = _nonzero(f, n, h)
    _multiply_sparse(f, n, h, cnt, F_PH)
    for i in 0..NS {
        let ki: f32 = f[F_KL + i]
        var s: f32 = 0.0
        for kk in 0..cnt {
            let j = n[N_NZ + kk]
            let pt: f32 = _pp(f, i, j) - ki * _f(f, F_PH + j)
            s = s + pt * _f(f, h + j)
        }
        f[F_PTH + i] = s
    }
    for i in 0..NS {
        let ki: f32 = f[F_KL + i]
        let pthi: f32 = f[F_PTH + i]
        for j in 0..i + 1 {
            let kj: f32 = f[F_KL + j]
            let phj: f32 = f[F_PH + j]
            let pt: f32 = _pp(f, i, j) - ki * phj
            let v: f32 = pt - pthi * kj + ki * r * kj
            f[F_P + NS * i + j] = v
            f[F_P + NS * j + i] = v
        }
    }
    _constrain_variances(f, d, n, b)
    var dot: f32 = 0.0
    for i in 0..NS { dot = dot + _f(f, h + i) * _f(f, sc + i) }
    let ic: f32 = innovation + dot
    for i in 0..NS {
        let v: f32 = _f(f, sc + i) - _f(f, F_KL + i) * ic
        f[sc + i] = v
    }
}

fn _measurement_update(
    f: list[float],
    d: list[float],
    n: list[int],
    b: list[bool],
    k: int,
    h: int,
    r: f32,
    innovation: f32
) -> void {
    _zero24(f, F_SC)
    _accumulate_update(f, d, n, b, k, h, r, innovation, F_SC)
    _apply_correction(f, d, b, F_SC)
}

fn _constrain_var(
    f: list[float],
    d: list[float],
    n: list[int],
    b: list[bool],
    first: int,
    dof: int,
    lo: f32,
    hi: f32
) -> void {
    for i in first..first + dof {
        let p: f32 = _pp(f, i, i)
        if _lt(p, lo) {
            f[F_P + NS * i + i] = lo
        } elif _gt(p, hi) {
            let innov: f32 = 0.0
            let r: f32 = 10.0 * p
            let iv: f32 = p + r
            _fuse_direct(f, d, n, b, innov, iv, r, i, false)
        }
    }
}

fn _constrain_var_ratio(
    f: list[float],
    d: list[float],
    n: list[int],
    b: list[bool],
    first: int,
    dof: int,
    lo: f32,
    hi: f32,
    ratio: f32
) -> void {
    var vmax: f32 = 0.0
    for i in first..first + dof {
        let p: f32 = _pp(f, i, i)
        if _gt(p, vmax) { vmax = p }
    }
    let lmax: f32 = _constrain(vmax, lo, hi)
    let lmin: f32 = _constrain(_div(lmax, ratio), lo, hi)
    _constrain_var(f, d, n, b, first, dof, lmin, lmax)
}

fn _uncorr_heading(f: list[float]) -> void {
    let hv: f32 = _pp(f, 2, 2)
    let hn: f32 = f[P_HEAD_NOISE]
    _uncorr1(f, 2, _fminf(hv, hn * hn))
}

fn _constrain_variances(f: list[float], d: list[float], n: list[int], b: list[bool]) -> void {
    _constrain_var(f, d, n, b, 0, 3, 1e-9, 1.0)
    if not _cs(b, CS_HDG_OBS) { _uncorr_heading(f) }
    _constrain_var(f, d, n, b, 3, 3, 1e-6, 1e6)
    _constrain_var(f, d, n, b, 6, 3, 1e-6, 1e6)
    _constrain_var_ratio(f, d, n, b, 9, 3, 1e-9, 1.0, 1.0e6)
    _constrain_var_ratio(f, d, n, b, 12, 3, 1e-9, 1.0, 1.0e6)
    if _cs(b, CS_MAG) {
        _constrain_var_ratio(f, d, n, b, 15, 3, 1e-6, 1.0, 1.0e6)
        _constrain_var_ratio(f, d, n, b, 18, 3, 1e-6, 1.0, 1.0e6)
    }
    if _cs(b, CS_WIND) { _constrain_var_ratio(f, d, n, b, 21, 2, 1e-6, 1e6, 1.0e6) }
    _constrain_var_ratio(f, d, n, b, 23, 1, 0.0, 1e4, 1.0e6)
}

fn _ds_reset(f: list[float], n: list[int], b: list[bool]) -> void {
    for i in 0..8 { f[F_DS + i] = 0.0 }
    n[N_DS] = 0
    for i in 0..3 { b[B_DS_CLIP + i] = false }
    _stq(f, F_DS_Q, _q(1.0, 0.0, 0.0, 0.0))
    n[N_DS + 1] = 0
    var tus = n[PN_PREDICT_US]
    if tus < 1000 { tus = 1000 }
    if tus > 100000 { tus = 100000 }
    let tusd: float = tus
    let tusf: f32 = tusd
    let target: f32 = tusf * 1e-6
    let avg: f32 = f[F_DS_AVG]
    var req = _roundf_pos(target / avg)
    if req < 1 { req = 1 }
    n[N_DS + 2] = req
    let reqd: float = req
    let reqf: f32 = reqd
    f[F_DS_TARGET] = reqf * avg
    let a: f32 = avg * (reqf - 1.0)
    let c: f32 = avg * 0.5
    f[F_DS_MIN] = _max(a, c)
}

fn _ds_update(
    f: list[float],
    n: list[int],
    b: list[bool],
    t: int,
    da: vec3,
    dv: vec3,
    dadt: f32,
    dvdt: f32,
    c0: bool,
    c1: bool,
    c2: bool
) -> bool {
    let avg: f32 = 0.9 * _f(f, F_DS_AVG) + 0.1 * dadt
    f[F_DS_AVG] = avg
    n[N_DS] = t
    let sdadt: f32 = _f(f, F_DS + 6) + dadt
    f[F_DS + 6] = sdadt
    let sdvdt: f32 = _f(f, F_DS + 7) + dvdt
    f[F_DS + 7] = sdvdt
    b[B_DS_CLIP] = b[B_DS_CLIP] or c0
    b[B_DS_CLIP + 1] = b[B_DS_CLIP + 1] or c1
    b[B_DS_CLIP + 2] = b[B_DS_CLIP + 2] or c2
    let dq = _q_from_rotvec(da)
    let acc = _qnormalized(_qmul(_ldq(f, F_DS_Q), dq))
    _stq(f, F_DS_Q, acc)
    _dcm_store(f, F_T9, _qinv(dq))
    let rotated = _mv(f, F_T9, _ld3(f, F_DS + 3))
    let half: f32 = 0.5
    let inc = _vmul(_vadd(dv, _mv(f, F_T9, dv)), half)
    _st3(f, F_DS + 3, _vadd(rotated, inc))
    n[N_DS + 1] = n[N_DS + 1] + 1
    if n[N_DS + 1] >= n[N_DS + 2] and _gt(sdadt, _f(f, F_DS_MIN)) or _gt(sdadt, _f(f, F_DS_TARGET)) {
        _st3(f, F_DS, _rotvec_from_q(acc))
        return true
    }
    return false
}

fn _op_reset(f: list[float], n: list[int], b: list[bool]) -> void {
    let o = F_OP
    for i in 0..10 { f[o + OP_NEW + i] = 0.0 }
    f[o + OP_NEW] = 1.0
    for i in 0..3 { f[o + OP_VNEW + i] = 0.0 }
    for i in 0..3 {
        f[o + OP_AB + i] = 0.0
        f[o + OP_GB + i] = 0.0
    }
    n[N_OP_TU] = 0
    n[N_OP_TC] = 0
    for i in 0..9 { f[o + OP_RNOW + i] = 0.0 }
    f[o + OP_RNOW] = 1.0
    f[o + OP_RNOW + 4] = 1.0
    f[o + OP_RNOW + 8] = 1.0
    for i in 0..3 {
        f[o + OP_VREL + i] = 0.0
        f[o + OP_DVSUM + i] = 0.0
        f[o + OP_DACE + i] = 0.0
        f[o + OP_VEI + i] = 0.0
        f[o + OP_PEI + i] = 0.0
        f[o + OP_TRK + i] = 0.0
    }
    f[o + OP_DVDT] = 0.0
    _stq(f, o + OP_DAS, _q(1.0, 0.0, 0.0, 0.0))
    f[o + OP_DASDT] = 0.0
    let size = n[N_OPB + 2]
    for i in 0..size {
        n[N_OPB + 3 + i] = 0
        for k in 0..10 { f[o + OP_BUF + 10 * i + k] = 0.0 }
        f[o + OP_BUF + 10 * i] = 1.0
        n[N_OPVB + 3 + i] = 0
        for k in 0..3 { f[o + OP_VBUF + 3 * i + k] = 0.0 }
    }
}

fn _op_calc(
    f: list[float],
    d: list[float],
    n: list[int],
    t: int,
    da: vec3,
    dadt: f32,
    dv: vec3,
    dvdt: f32
) -> void {
    let o = F_OP
    if n[N_OP_TU] != 0 {
        let dtu: f32 = _u64f(t - n[N_OP_TU])
        let dt: f32 = _constrain(dtu * 1e-6, 0.0001, 0.03)
        let avg: f32 = 0.8 * _f(f, o + OP_DTU) + 0.2 * dt
        f[o + OP_DTU] = avg
    }
    n[N_OP_TU] = t
    let dab = _vmul(_ld3(f, o + OP_GB), dadt)
    let qn = _ldq(f, o + OP_NEW)
    let dacorr = _qrot_inv(qn, _ld3(f, o + OP_DACE))
    let dac = _vadd(_vsub(da, dab), dacorr)
    let dvb = _vmul(_ld3(f, o + OP_AB), dvdt)
    let dvc = _vsub(dv, dvb)
    n[N_OP_TNEW] = t
    let dq = _q_from_rotvec(dac)
    let q_before = qn
    let qnew = _qnormalized(_qmul(qn, dq))
    _stq(f, o + OP_NEW, qnew)
    _dcm_store(f, o + OP_RNOW, qnew)
    var dve = _mv(f, o + OP_RNOW, dvc)
    let gz: f32 = dve.z + _f(f, o + OP_GRAV) * dvdt
    dve = vec3(dve.x, dve.y, gz)
    _st3(f, o + OP_DVSUM, _vadd(_ld3(f, o + OP_DVSUM), dve))
    let sdt: f32 = _f(f, o + OP_DVDT) + dvdt
    f[o + OP_DVDT] = sdt
    let vlast = _ld3(f, o + OP_NEW + 4)
    let vnew = _vadd(vlast, dve)
    _st3(f, o + OP_NEW + 4, vnew)
    let vv: f32 = _f(f, o + OP_VNEW) + dve.z
    f[o + OP_VNEW] = vv
    let h: f32 = dvdt * 0.5
    let dpos = _vmul(_vadd(vnew, vlast), h)
    _st3(f, o + OP_NEW + 7, _vadd(_ld3(f, o + OP_NEW + 7), dpos))
    let vvi: f32 = _f(f, o + OP_VNEW + 1) + dpos.z
    f[o + OP_VNEW + 1] = vvi
    let vdt: f32 = _f(f, o + OP_VNEW + 2) + dvdt
    f[o + OP_VNEW + 2] = vdt
    if _gt(dadt, 0.001) {
        let rate = _vdiv(dac, dadt)
        let vrel = _vcross(rate, _ld3(f, o + OP_IMUPOS))
        _st3(f, o + OP_VREL, _mv(f, o + OP_RNOW, vrel))
    }
    let dqu = _q_from_rotvec(_vsub(da, dab))
    _dcm_store(f, F_T9, q_before)
    let yaw_state: f32 = _euler_psi(f, F_T9)
    let qu = _qmul(q_before, dqu)
    _dcm_store(f, F_T9, qu)
    let yaw_unaided: f32 = _euler_psi(f, F_T9)
    let dyaw: f32 = yaw_unaided - yaw_state
    f[o + OP_UYAW] = _wrap_pi(_f(f, o + OP_UYAW) + dyaw)
    let das = _qnormalized(_qmul(_ldq(f, o + OP_DAS), dqu))
    _stq(f, o + OP_DAS, das)
    let dasdt: f32 = _f(f, o + OP_DASDT) + dadt
    f[o + OP_DASDT] = dasdt
}

fn _op_push(f: list[float], n: list[int], b: list[bool]) -> void {
    let o = F_OP
    let i = _rb_push(n, b, N_OPB, B_OPB_FW, n[N_OP_TNEW])
    for k in 0..10 { f[o + OP_BUF + 10 * i + k] = f[o + OP_NEW + k] }
    let j = _rb_push(n, b, N_OPVB, B_OPVB_FW, n[N_OP_TNEW])
    for k in 0..3 { f[o + OP_VBUF + 3 * j + k] = f[o + OP_VNEW + k] }
}

fn _op_correct(f: list[float], d: list[float], n: list[int], b: list[bool], tdel: int) -> void {
    let o = F_OP
    if n[N_OP_TC] != 0 {
        let dtu: f32 = _u64f(tdel - n[N_OP_TC])
        let dt: f32 = _constrain(dtu * 1e-6, 0.0001, 0.03)
        let avg: f32 = 0.8 * _f(f, o + OP_DTC) + 0.2 * dt
        f[o + OP_DTC] = avg
    }
    n[N_OP_TC] = tdel
    for i in 0..3 {
        f[o + OP_GB + i] = f[S_GB + i]
        f[o + OP_AB + i] = f[S_AB + i]
    }
    _op_push(f, n, b)
    let ti = n[N_OPB + 1]
    let tv = n[N_OPVB + 1]
    let qd = _ldq(f, o + OP_BUF + 10 * ti)
    let qerr = _qnormalized(_qcanonical(_qmul(_ldq(f, S_Q), _qinv(qd))))
    let two: f32 = 2.0
    let dae = _vmul(_qimag(qerr), two)
    let tl = n[N_OP_TU]
    let tdu: f32 = _u64f(tl - tdel)
    let dtu: f32 = f[o + OP_DTU]
    let delay: f32 = _fmaxf(tdu * 1e-6, dtu)
    let att_gain: f32 = 0.5 * dtu / delay
    _st3(f, o + OP_DACE, _vmul(dae, att_gain))
    f[o + OP_TRK] = _vnorm(dae)
    let dtc: f32 = f[o + OP_DTC]
    let vg: f32 = dtc / _constrain(_f(f, o + OP_VTAU), dtc, 10.0)
    let pg: f32 = dtc / _constrain(_f(f, o + OP_PTAU), dtc, 10.0)
    let glat: float = d[D_GPOS]
    let glon: float = d[D_GPOS + 1]
    let galt: f32 = f[F_GPOS_ALT]
    let rlat: float = d[D_OPREF]
    let rlon: float = d[D_OPREF + 1]
    let ralt: f32 = f[o + OP_REFALT]
    let ps = vec3(
        _lla_sub_n(glat, glon, galt, rlat),
        _lla_sub_e(glat, glon, galt, rlon),
        -(galt - ralt)
    )
    let vvd: f32 = f[o + OP_VBUF + 3 * tv]
    let vvid: f32 = f[o + OP_VBUF + 3 * tv + 1]
    let vel_err_z: f32 = _f(f, S_VEL + 2) - vvd
    let vvi_err: f32 = ps.z - vvid
    let vcorr: f32 = vvi_err * pg + vel_err_z * vg * 1.1
    _op_vert_correct(f, n, vcorr, ps.z)
    let vel_err = _vsub(_ld3(f, S_VEL), _ld3(f, o + OP_BUF + 10 * ti + 4))
    let pos_err = _vsub(ps, _ld3(f, o + OP_BUF + 10 * ti + 7))
    f[o + OP_TRK + 1] = _vnorm(vel_err)
    f[o + OP_TRK + 2] = _vnorm(pos_err)
    _st3(f, o + OP_VEI, _vadd(_ld3(f, o + OP_VEI), vel_err))
    let k01: f32 = 0.1
    let vel_corr = _vadd(_vmul(vel_err, vg), _vmul(_vmul(_ld3(f, o + OP_VEI), vg * vg), k01))
    _st3(f, o + OP_PEI, _vadd(_ld3(f, o + OP_PEI), pos_err))
    let pos_corr = _vadd(_vmul(pos_err, pg), _vmul(_vmul(_ld3(f, o + OP_PEI), pg * pg), k01))
    let pcr = _vsub(pos_corr, ps)
    let size = n[N_OPB + 2]
    for i in 0..size {
        let base = o + OP_BUF + 10 * i
        _st3(f, base + 4, _vadd(_ld3(f, base + 4), vel_corr))
        _st3(f, base + 7, _vadd(_ld3(f, base + 7), pcr))
    }
    let nh = n[N_OPB]
    for k in 0..10 { f[o + OP_NEW + k] = f[o + OP_BUF + 10 * nh + k] }
    d[D_OPREF] = glat
    d[D_OPREF + 1] = glon
    f[o + OP_REFALT] = galt
}

fn _op_vert_correct(f: list[float], n: list[int], corr: f32, ref_change: f32) -> void {
    let o = F_OP
    var index = n[N_OPVB + 1]
    let size = n[N_OPVB + 2]
    for counter in 0..size - 1 {
        let nx = (index + 1) % size
        let cur = o + OP_VBUF + 3 * index
        let nxt = o + OP_VBUF + 3 * nx
        if counter == 0 {
            let v: f32 = _f(f, cur) + corr
            f[cur] = v
        }
        let vn: f32 = _f(f, nxt) + corr
        f[nxt] = vn
        let half: f32 = 0.5
        let vi: f32 = _f(f, cur + 1) + (_f(f, cur) + vn) * half * _f(f, nxt + 2) - ref_change
        f[nxt + 1] = vi
        index = (index + 1) % size
    }
    let nh = n[N_OPVB]
    for k in 0..3 { f[o + OP_VNEW + k] = f[o + OP_VBUF + 3 * nh + k] }
    f[o + OP_VNEW + 2] = 0.0
}

fn _op_align(f: list[float], d: list[float], n: list[int]) -> void {
    let o = F_OP
    let ti = n[N_OPB + 1]
    let qd = _ldq(f, o + OP_BUF + 10 * ti)
    let qdelta = _qnormalized(_qmul(_ldq(f, S_Q), _qinv(qd)))
    let vdelta = _vsub(_ld3(f, S_VEL), _ld3(f, o + OP_BUF + 10 * ti + 4))
    let pd = _ld3(f, o + OP_BUF + 10 * ti + 7)
    let pdelta = vec3(-pd.x, -pd.y, -pd.z)
    d[D_OPREF] = d[D_GPOS]
    d[D_OPREF + 1] = d[D_GPOS + 1]
    f[o + OP_REFALT] = f[F_GPOS_ALT]
    let size = n[N_OPB + 2]
    for i in 0..size {
        let base = o + OP_BUF + 10 * i
        _stq(f, base, _qnormalized(_qmul(qdelta, _ldq(f, base))))
        _st3(f, base + 4, _vadd(_ld3(f, base + 4), vdelta))
        _st3(f, base + 7, _vadd(_ld3(f, base + 7), pdelta))
    }
    _st3(f, o + OP_DACE, _qrot(qdelta, _ld3(f, o + OP_DACE)))
    let nh = n[N_OPB]
    for k in 0..10 { f[o + OP_NEW + k] = f[o + OP_BUF + 10 * nh + k] }
}

fn _op_reset_quat(f: list[float], n: list[int], qc: quat) -> void {
    let o = F_OP
    let size = n[N_OPB + 2]
    for i in 0..size {
        let base = o + OP_BUF + 10 * i
        _stq(f, base, _qmul(qc, _ldq(f, base)))
    }
    _stq(f, o + OP_NEW, _qmul(qc, _ldq(f, o + OP_NEW)))
    _st3(f, o + OP_DACE, _qrot(qc, _ld3(f, o + OP_DACE)))
}

fn _op_reset_hvel(f: list[float], n: list[int], dx: f32, dy: f32) -> void {
    let o = F_OP
    let size = n[N_OPB + 2]
    for i in 0..size {
        let base = o + OP_BUF + 10 * i
        let x: f32 = _f(f, base + 4) + dx
        let y: f32 = _f(f, base + 5) + dy
        f[base + 4] = x
        f[base + 5] = y
    }
    let x: f32 = _f(f, o + OP_NEW + 4) + dx
    let y: f32 = _f(f, o + OP_NEW + 5) + dy
    f[o + OP_NEW + 4] = x
    f[o + OP_NEW + 5] = y
}

fn _op_reset_vvel(f: list[float], n: list[int], dz: f32) -> void {
    let o = F_OP
    let size = n[N_OPB + 2]
    for i in 0..size {
        let base = o + OP_BUF + 10 * i
        let z: f32 = _f(f, base + 6) + dz
        f[base + 6] = z
        let vb = o + OP_VBUF + 3 * i
        let vz: f32 = _f(f, vb) + dz
        f[vb] = vz
    }
    let z: f32 = _f(f, o + OP_NEW + 6) + dz
    f[o + OP_NEW + 6] = z
    let vz: f32 = _f(f, o + OP_VNEW) + dz
    f[o + OP_VNEW] = vz
}

fn _op_reset_latlon(d: list[float], lat: float, lon: float) -> void {
    d[D_OPREF] = lat * DEG2RAD_D
    d[D_OPREF + 1] = lon * DEG2RAD_D
}

fn _aid_reset_zero(f: list[float], n: list[int], b: list[bool], a: int, dim: int) -> void {
    let o = F_AID + AF * a
    n[N_AID + 2 * a + 1] = n[N_TDELAYED]
    for i in 0..dim {
        f[o + AF_INNOV + i] = 0.0
        f[o + AF_INNOVF + i] = 0.0
        f[o + AF_IVAR + i] = f[o + AF_OBSV + i]
        f[o + AF_TR + i] = 0.0
        f[o + AF_TRF + i] = 0.0
    }
    b[B_AID + 2 * a] = false
    b[B_AID + 2 * a + 1] = true
}

fn _aid_tlf(n: list[int], a: int) -> int { return n[N_AID + 2 * a + 1] }

fn _aid_set_tlf(n: list[int], a: int, t: int) -> void { n[N_AID + 2 * a + 1] = t }

fn _aid_rejected(b: list[bool], a: int) -> bool { return b[B_AID + 2 * a] }

fn _aid_innov(f: list[float], a: int, i: int) -> f32 {
    let v: f32 = f[F_AID + AF * a + AF_INNOV + i]
    return v
}

fn _aid_ivar(f: list[float], a: int, i: int) -> f32 {
    let v: f32 = f[F_AID + AF * a + AF_IVAR + i]
    return v
}

fn _aid_obsv(f: list[float], a: int, i: int) -> f32 {
    let v: f32 = f[F_AID + AF * a + AF_OBSV + i]
    return v
}

fn _aid_tr(f: list[float], a: int, i: int) -> f32 {
    let v: f32 = f[F_AID + AF * a + AF_TR + i]
    return v
}

fn _aid_update_axis(
    f: list[float],
    d: list[float],
    n: list[int],
    a: int,
    i: int,
    ts: int,
    obs: float,
    obs_var: f32,
    innov: f32,
    innov_var: f32,
    gate: f32,
    dt_s: f32
) -> bool {
    let o = F_AID + AF * a
    let tr: f32 = _div(_sq(innov), _sq(gate) * innov_var)
    let prev_ts = n[N_AID + 2 * a]
    if prev_ts > 0 and ts > prev_ts {
        let tau: f32 = 0.5
        let alpha: f32 = _constrain(dt_s / (dt_s + tau), 0.0, 1.0)
        let trf: f32 = f[o + AF_TRF + i]
        if _finite(trf) {
            let v: f32 = trf + alpha * (_sgni(innov) * tr - trf)
            f[o + AF_TRF + i] = v
        } else {
            f[o + AF_TRF + i] = tr
        }
        let inf: f32 = f[o + AF_INNOVF + i]
        if _finite(inf) {
            let v: f32 = inf + alpha * (innov - inf)
            f[o + AF_INNOVF + i] = v
        } else {
            f[o + AF_INNOVF + i] = innov
        }
        let lim: f32 = 4.0
        if _gt(tr, lim) {
            f[o + AF_TRF + i] = _constrain(_f(f, o + AF_TRF + i), -lim, lim)
            let two: f32 = 2.0
            let il: f32 = two * gate * _sqrt(innov_var)
            f[o + AF_INNOVF + i] = _constrain(_f(f, o + AF_INNOVF + i), -il, il)
        }
    } else {
        f[o + AF_TRF + i] = tr
        f[o + AF_INNOVF + i] = innov
    }
    f[o + AF_TR + i] = tr
    d[D_AID + 3 * a + i] = obs
    f[o + AF_OBSV + i] = obs_var
    f[o + AF_INNOV + i] = innov
    f[o + AF_IVAR + i] = innov_var
    return _gt(tr, 1.0) or not _finite(tr) or not _finite(innov) or not _finite(innov_var)
}

fn _aid_dt(n: list[int], a: int, ts: int) -> f32 {
    let dtu: f32 = _u64f(ts - n[N_AID + 2 * a])
    return _constrain(dtu * 1e-6, 0.001, 1.0)
}

fn _aid_finish(n: list[int], b: list[bool], a: int, ts: int, rejected: bool) -> void {
    n[N_AID + 2 * a] = ts
    b[B_AID + 2 * a] = rejected
    b[B_AID + 2 * a + 1] = false
}

fn _aid_update1(
    f: list[float],
    d: list[float],
    n: list[int],
    b: list[bool],
    a: int,
    ts: int,
    obs: f32,
    obs_var: f32,
    innov: f32,
    innov_var: f32,
    gate: f32
) -> void {
    let dt: f32 = _aid_dt(n, a, ts)
    let r = _aid_update_axis(f, d, n, a, 0, ts, obs, obs_var, innov, innov_var, gate, dt)
    _aid_finish(n, b, a, ts, r)
}

fn _vert_pos_aid_status(
    f: list[float],
    d: list[float],
    n: list[int],
    b: list[bool],
    a: int,
    ts: int,
    obs: f32,
    obs_var: f32,
    gate: f32
) -> void {
    let innov: f32 = -_f(f, F_GPOS_ALT) - obs
    let iv: f32 = _pp(f, 8, 8) + obs_var
    _aid_update1(f, d, n, b, a, ts, obs, obs_var, innov, iv, gate)
    if b[B_FS + FS_BAD_ACC_V] and _aid_rejected(b, a) {
        let lim: f32 = gate * _sqrt(_aid_ivar(f, a, 0))
        f[F_AID + AF * a + AF_INNOV] = _constrain(_aid_innov(f, a, 0), -lim, lim)
        b[B_AID + 2 * a] = false
    }
}

fn _reset_count(n: list[int], k: int) -> void { n[N_RC + k] = (n[N_RC + k] + 1) % 256 }

fn _first_reset(n: list[int], k: int) -> bool { return n[N_RC + k] == n[N_RCP + k] }

fn _hpos_reset_status(f: list[float], n: list[int], dx: f32, dy: f32) -> void {
    if _first_reset(n, 2) {
        f[F_RS_POSNE] = dx
        f[F_RS_POSNE + 1] = dy
    } else {
        let x: f32 = _f(f, F_RS_POSNE) + dx
        let y: f32 = _f(f, F_RS_POSNE + 1) + dy
        f[F_RS_POSNE] = x
        f[F_RS_POSNE + 1] = y
    }
    _reset_count(n, 2)
}

fn _vpos_reset_status(f: list[float], n: list[int], dz: f32) -> void {
    if _first_reset(n, 3) {
        f[F_RS_POSD] = dz
    } else {
        let z: f32 = _f(f, F_RS_POSD) + dz
        f[F_RS_POSD] = z
    }
    _reset_count(n, 3)
}

fn _terrain_reset_status(f: list[float], n: list[int], dz: f32) -> void {
    if _first_reset(n, 5) {
        f[F_RS_HAGL] = dz
    } else {
        let z: f32 = _f(f, F_RS_HAGL) + dz
        f[F_RS_HAGL] = z
    }
    _reset_count(n, 5)
}

fn _be_reset(f: list[float], o: int) -> void {
    f[o + BE_STATE] = 0.0
    f[o + BE_VAR] = 0.0
    f[o + BE_LPF] = 0.0
    f[o + BE_TNEG] = 0.0
    f[o + BE_TPOS] = 0.0
}

fn _be_init(f: list[float], o: int) -> void {
    f[o + BE_STATE] = 0.0
    f[o + BE_DT] = 0.01
    f[o + BE_GATE] = 3.0
    f[o + BE_VAR] = 0.0
    f[o + BE_PSD] = 1.25e-6
    f[o + BE_VARMAX] = 2.0
    f[o + BE_LPF] = 0.0
    f[o + BE_LPF_A] = 0.0
    f[o + BE_LPF_TAU] = 0.0
    f[o + BE_TNEG] = 0.0
    f[o + BE_TPOS] = 0.0
    f[o + BE_S_BIAS] = 0.0
    f[o + BE_S_BVAR] = 0.0
    f[o + BE_S_INNOV] = 0.0
    f[o + BE_S_IVAR] = 0.0
    f[o + BE_S_RATIO] = _inf()
}

fn _be_active(n: list[int], b: list[bool], o: int, sensor: int) -> bool {
    let act = if o == F_BE_BARO { b[B_BE_BARO_ACT] } else { b[B_BE_GPS_ACT] }
    return n[N_HGT_REF] != sensor and act
}

fn _be_constrain(f: list[float], o: int) -> void {
    f[o + BE_VAR] = _constrain(_f(f, o + BE_VAR), 1e-8, _f(f, o + BE_VARMAX))
}

fn _be_predict(f: list[float], n: list[int], b: list[bool], o: int, sensor: int, dt: f32) -> void {
    if not _be_active(n, b, o, sensor) { return }
    var dsv: f32 = _f(f, o + BE_PSD) * dt
    let tc: f32 = 10.0
    let offset = _gt(fabs(_f(f, o + BE_LPF)), 0.2) or
        _gt(_f(f, o + BE_TPOS), tc) or
        _gt(_f(f, o + BE_TNEG), tc)
    if offset {
        let boost: f32 = 1.0e3
        dsv = dsv * boost
    }
    let v: f32 = _f(f, o + BE_VAR) + dsv
    f[o + BE_VAR] = v
    _be_constrain(f, o)
    if _gt(dt, FLT_EPS) and _gt(fabs(_f(f, o + BE_DT) - dt), 0.001) {
        let den: f32 = tc + dt
        if _gt(den, FLT_EPS) { f[o + BE_LPF_A] = dt / den }
        f[o + BE_LPF_TAU] = tc
        f[o + BE_DT] = dt
    }
    f[o + BE_S_BVAR] = f[o + BE_VAR]
}

fn _be_fuse(
    f: list[float],
    n: list[int],
    b: list[bool],
    o: int,
    sensor: int,
    meas: f32,
    meas_var: f32
) -> void {
    if not _be_active(n, b, o, sensor) { return }
    let sv: f32 = f[o + BE_VAR]
    let iv: f32 = sv + _max(_sq(0.01), meas_var)
    let innov: f32 = meas - _f(f, o + BE_STATE)
    let k: f32 = _div(sv, iv)
    let gate: f32 = f[o + BE_GATE]
    let ratio: f32 = _div(innov * innov, gate * gate * iv)
    if _lt(ratio, 1.0) {
        let st: f32 = _f(f, o + BE_STATE) + k * innov
        f[o + BE_STATE] = st
        let nv: f32 = sv - k * sv
        f[o + BE_VAR] = nv
        _be_constrain(f, o)
    }
    let sr: f32 = _sgni(innov) * ratio
    let lpf: f32 = f[o + BE_LPF]
    let one: f32 = 1.0
    let nl: f32 = lpf + _f(f, o + BE_LPF_A) * (_constrain(sr, -one, one) - lpf)
    f[o + BE_LPF] = nl
    let dt: f32 = f[o + BE_DT]
    if _gt(innov, 0.0) {
        f[o + BE_TPOS] = 0.0
        let tn: f32 = _f(f, o + BE_TNEG) + dt
        f[o + BE_TNEG] = tn
    } else {
        f[o + BE_TNEG] = 0.0
        let tp: f32 = _f(f, o + BE_TPOS) + dt
        f[o + BE_TPOS] = tp
    }
    f[o + BE_S_BIAS] = f[o + BE_STATE]
    f[o + BE_S_BVAR] = f[o + BE_VAR]
    f[o + BE_S_INNOV] = innov
    f[o + BE_S_IVAR] = iv
    f[o + BE_S_RATIO] = ratio
}

fn _be_set_max_noise(f: list[float], o: int, noise: f32) -> void {
    f[o + BE_VARMAX] = _max(_sq(0.01), noise * noise)
}

fn _be_set_psd(f: list[float], o: int, nsd: f32) -> void { f[o + BE_PSD] = nsd * nsd }

fn _reset_altitude(
    f: list[float],
    d: list[float],
    n: list[int],
    b: list[bool],
    new_alt: f32,
    pvar: f32
) -> void {
    let old: f32 = f[F_GPOS_ALT]
    f[F_GPOS_ALT] = new_alt
    if _finite(pvar) { _uncorr1(f, 8, _max(_sq(0.01), pvar)) }
    let dz: f32 = -(new_alt - old)
    f[F_OP + OP_REFALT] = new_alt
    _vpos_reset_status(f, n, dz)
    if _cs(b, CS_BARO_HGT) {
        let bb: f32 = _f(f, F_BE_BARO + BE_STATE) + dz
        f[F_BE_BARO + BE_STATE] = bb
    }
    if _cs(b, CS_GPS_HGT) {
        let gb: f32 = _f(f, F_BE_GPS + BE_STATE) + dz
        f[F_BE_GPS + BE_STATE] = gb
    }
    _terrain_reset_status(f, n, dz)
    let t: f32 = _f(f, S_TERR) + dz
    f[S_TERR] = t
    n[N_T_HGT_FUSE] = n[N_TDELAYED]
}

fn _check_alt_valid(alt: f32) -> bool {
    return _finite(alt) and _gt(alt, -12000.0) and _lt(alt, 100000.0)
}

fn _check_latlon_valid(lat: float, lon: float) -> bool {
    return lat - lat == 0.0 and fabs(lat) <= 90.0 and lon - lon == 0.0 and fabs(lon) <= 180.0
}

fn _init_altitude_to(
    f: list[float],
    d: list[float],
    n: list[int],
    b: list[bool],
    alt: f32,
    pvar: f32
) -> bool {
    if not _check_alt_valid(alt) { return false }
    let oa: f32 = f[F_ORIGIN_ALT]
    if not _finite(oa) {
        let prev: f32 = f[F_GPOS_ALT]
        if not b[B_VPOS_EXC] {
            f[F_ORIGIN_ALT] = alt - prev
        } else {
            f[F_ORIGIN_ALT] = alt
        }
    }
    _reset_altitude(f, d, n, b, alt, pvar)
    return true
}

fn _reset_latlon_to(
    f: list[float],
    d: list[float],
    n: list[int],
    b: list[bool],
    lat: float,
    lon: float,
    pvar: f32
) -> bool {
    if not _check_latlon_valid(lat, lon) { return false }
    var px: f32 = 0.0
    var py: f32 = 0.0
    if not b[B_ORIGIN] {
        px = _proj_x(0.0, 0.0, 0.0, 1.0, _gpos_lat_deg(d), _gpos_lon_deg(d))
        py = _proj_y(0.0, 0.0, 0.0, 1.0, _gpos_lat_deg(d), _gpos_lon_deg(d))
        _origin_init(d, n, b, lat, lon, n[N_TDELAYED])
        if not b[B_HDR_EXC] {
            _reproj(
                d,
                d[D_ORIGIN],
                d[D_ORIGIN + 1],
                d[D_ORIGIN + 2],
                d[D_ORIGIN + 3],
                -px,
                -py,
                D_IN + 2
            )
            _origin_init(d, n, b, d[D_IN + 2], d[D_IN + 3], n[N_TDELAYED])
        }
    } else {
        px = _local_x(d, b, _gpos_lat_deg(d), _gpos_lon_deg(d))
        py = _local_y(d, b, _gpos_lat_deg(d), _gpos_lon_deg(d))
    }
    d[D_GPOS] = lat * DEG2RAD_D
    d[D_GPOS + 1] = lon * DEG2RAD_D
    _op_reset_latlon(d, lat, lon)
    let nx: f32 = _local_x(d, b, _gpos_lat_deg(d), _gpos_lon_deg(d))
    let ny: f32 = _local_y(d, b, _gpos_lat_deg(d), _gpos_lon_deg(d))
    _hpos_reset_status(f, n, nx - px, ny - py)
    if _finite(pvar) {
        let v: f32 = _max(_sq(0.01), pvar)
        _uncorr2(f, 6, v, v)
    }
    n[N_T_HPOS_FUSE] = n[N_TDELAYED]
    return true
}

fn _reset_hpos_to(
    f: list[float],
    d: list[float],
    n: list[int],
    b: list[bool],
    lat: float,
    lon: float,
    var0: f32,
    var1: f32
) -> void {
    var px: f32 = 0.0
    var py: f32 = 0.0
    var qx: f32 = 0.0
    var qy: f32 = 0.0
    if b[B_ORIGIN] {
        px = _proj_x(
            d[D_ORIGIN],
            d[D_ORIGIN + 1],
            d[D_ORIGIN + 2],
            d[D_ORIGIN + 3],
            _gpos_lat_deg(d),
            _gpos_lon_deg(d)
        )
        py = _proj_y(
            d[D_ORIGIN],
            d[D_ORIGIN + 1],
            d[D_ORIGIN + 2],
            d[D_ORIGIN + 3],
            _gpos_lat_deg(d),
            _gpos_lon_deg(d)
        )
        qx = _proj_x(d[D_ORIGIN], d[D_ORIGIN + 1], d[D_ORIGIN + 2], d[D_ORIGIN + 3], lat, lon)
        qy = _proj_y(d[D_ORIGIN], d[D_ORIGIN + 1], d[D_ORIGIN + 2], d[D_ORIGIN + 3], lat, lon)
    } else {
        px = _proj_x(0.0, 0.0, 0.0, 1.0, _gpos_lat_deg(d), _gpos_lon_deg(d))
        py = _proj_y(0.0, 0.0, 0.0, 1.0, _gpos_lat_deg(d), _gpos_lon_deg(d))
        qx = _proj_x(0.0, 0.0, 0.0, 1.0, lat, lon)
        qy = _proj_y(0.0, 0.0, 0.0, 1.0, lat, lon)
    }
    _hpos_reset_status(f, n, qx - px, qy - py)
    d[D_GPOS] = lat * DEG2RAD_D
    d[D_GPOS + 1] = lon * DEG2RAD_D
    _op_reset_latlon(d, lat, lon)
    if _finite(var0) { _uncorr1(f, 6, _max(_sq(0.01), var0)) }
    if _finite(var1) { _uncorr1(f, 7, _max(_sq(0.01), var1)) }
    n[N_T_HPOS_FUSE] = n[N_TDELAYED]
}

fn _reset_hvel_to(f: list[float], n: list[int], vx: f32, vy: f32, var0: f32, var1: f32) -> void {
    let dx: f32 = vx - _f(f, S_VEL)
    let dy: f32 = vy - _f(f, S_VEL + 1)
    f[S_VEL] = vx
    f[S_VEL + 1] = vy
    var h0: f32 = 0.0
    var h1: f32 = 0.0
    if _finite(var0) { h0 = _max(_sq(0.01), var0) } else { h0 = _pp(f, 3, 3) }
    if _finite(var1) { h1 = _max(_sq(0.01), var1) } else { h1 = _pp(f, 4, 4) }
    _uncorr2(f, 3, h0, h1)
    _uncorr2(f, 6, _pp(f, 6, 6), _pp(f, 7, 7))
    _op_reset_hvel(f, n, dx, dy)
    if _first_reset(n, 0) {
        f[F_RS_VELNE] = dx
        f[F_RS_VELNE + 1] = dy
    } else {
        let x: f32 = _f(f, F_RS_VELNE) + dx
        let y: f32 = _f(f, F_RS_VELNE + 1) + dy
        f[F_RS_VELNE] = x
        f[F_RS_VELNE + 1] = y
    }
    _reset_count(n, 0)
    n[N_T_HVEL_FUSE] = n[N_TDELAYED]
}

fn _reset_vvel_to(f: list[float], n: list[int], vz: f32, pvar: f32) -> void {
    let dz: f32 = vz - _f(f, S_VEL + 2)
    f[S_VEL + 2] = vz
    if _finite(pvar) { _uncorr1(f, 5, _max(_sq(0.01), pvar)) }
    _uncorr1(f, 8, _pp(f, 8, 8))
    _op_reset_vvel(f, n, dz)
    if _first_reset(n, 1) {
        f[F_RS_VELD] = dz
    } else {
        let z: f32 = _f(f, F_RS_VELD) + dz
        f[F_RS_VELD] = z
    }
    _reset_count(n, 1)
    n[N_T_VVEL_FUSE] = n[N_TDELAYED]
}

fn _reset_hvel_zero(f: list[float], n: list[int], b: list[bool]) -> void {
    b[B_IE + IE_RESET_VEL_ZERO] = true
    _reset_hvel_to(f, n, 0.0, 0.0, 25.0, 25.0)
}

fn _propagate_quat_reset(f: list[float], n: list[int], qb: quat) -> void {
    let q = _ldq(f, S_Q)
    let qerr = _qnormalized(_qmul(q, _qinv(qb)))
    _op_reset_quat(f, n, qerr)
    let hc: f32 = _wrap_pi(_euler_yaw_q(f, q) - _euler_yaw_q(f, qb))
    f[F_MAG_BIAS_HDG] = _wrap_pi(_f(f, F_MAG_BIAS_HDG) + hc)
    if _first_reset(n, 4) {
        _stq(f, F_RS_QUAT, qerr)
    } else {
        _stq(f, F_RS_QUAT, _qnormalized(_qmul(qerr, _ldq(f, F_RS_QUAT))))
    }
    _reset_count(n, 4)
}

fn _reset_quat_yaw(
    f: list[float],
    d: list[float],
    n: list[int],
    b: list[bool],
    yaw: f32,
    yaw_var: f32
) -> void {
    let qb = _ldq(f, S_Q)
    if _finite(yaw_var) and _gt(yaw_var, FLT_EPS) { _uncorr1(f, 2, yaw_var) }
    _dcm_store(f, F_T9, qb)
    _update_yaw(f, F_T9, yaw, F_R)
    _stq(f, S_Q, _q_from_dcm(f, F_R))
    n[N_T_HDG_FUSE] = n[N_TDELAYED]
    _propagate_quat_reset(f, n, qb)
    let ydiff: f32 = _wrap_pi(yaw - _euler_yaw_q(f, qb))
    if not _ne_aiding(b) and _gt(fabs(ydiff), 0.3) {
        let s: f32 = _sinf(ydiff)
        let c: f32 = _cosf(ydiff)
        let zero: f32 = 0.0
        let v0: f32 = f[S_VEL]
        let v1: f32 = f[S_VEL + 1]
        let x: f32 = zero + c * v0 + -s * v1
        let y: f32 = zero + s * v0 + c * v1
        let vv: f32 = _fmaxf(_pp(f, 3, 3), _pp(f, 4, 4))
        _reset_hvel_to(f, n, x, y, vv, vv)
    }
}

fn _reset_quat_cov(f: list[float], yaw_noise: f32) -> void {
    let t: f32 = _sq(_max(_f(f, P_ANGERR_INIT), 0.01))
    var yv: f32 = _sq(0.01)
    if _finite(yaw_noise) { yv = _sq(yaw_noise) }
    _uncorr3(f, 0, t, t, yv)
}

fn _reset_mag_earth_cov(f: list[float]) -> void {
    let v: f32 = _sq(_f(f, P_MAG_NOISE))
    _uncorr3(f, 15, v, v, v)
}

fn _reset_mag_bias_cov(f: list[float], b: list[bool]) -> void {
    let v: f32 = _sq(_f(f, P_MAG_NOISE))
    _uncorr3(f, 18, v, v, v)
    f[F_MAG_BIAS_HDG] = _euler_yaw(f, F_R)
    b[B_MAG_BIAS_OBS] = false
}

fn _initialise_covariance(f: list[float], b: list[bool]) -> void {
    for i in 0..NS * NS { f[F_P + i] = 0.0 }
    _reset_quat_cov(f, 0.0)
    let vv: f32 = _sq(_fmaxf(_f(f, P_GPS_V_NOISE), 0.01))
    _uncorr3(f, 3, vv, vv, _sq(1.5) * vv)
    var zv: f32 = _sq(_fmaxf(_f(f, P_BARO_NOISE), 0.01))
    let xy: f32 = _sq(_fmaxf(_f(f, P_GPS_P_NOISE), 0.01))
    if _cs(b, CS_GPS_HGT) { zv = _sq(_fmaxf(1.5 * _f(f, P_GPS_P_NOISE), 0.01)) }
    _uncorr3(f, 6, xy, xy, zv)
    let gv: f32 = _sq(_f(f, P_GBIAS_INIT))
    _uncorr3(f, 9, gv, gv, gv)
    let av: f32 = _sq(_f(f, P_ABIAS_INIT))
    _uncorr3(f, 12, av, av, av)
    _reset_mag_earth_cov(f)
    _reset_mag_bias_cov(f, b)
    _uncorr2(f, 21, 1.0, 1.0)
    _uncorr1(f, 23, _sq(_f(f, P_MIN_RNG)))
}

fn _update_parameters(f: list[float]) -> void {
    f[P_GYR_NOISE] = _constrain(_f(f, P_GYR_NOISE), 0.0, 1.0)
    f[P_ACC_NOISE] = _constrain(_f(f, P_ACC_NOISE), 0.0, 1.0)
    f[P_GYR_B_NOISE] = _constrain(_f(f, P_GYR_B_NOISE), 0.0, 1.0)
    f[P_ACC_B_NOISE] = _constrain(_f(f, P_ACC_B_NOISE), 0.0, 1.0)
    f[P_MAG_E_NOISE] = _constrain(_f(f, P_MAG_E_NOISE), 0.0, 1.0)
    f[P_MAG_B_NOISE] = _constrain(_f(f, P_MAG_B_NOISE), 0.0, 1.0)
    f[P_WIND_NSD] = _constrain(_f(f, P_WIND_NSD), 0.0, 1.0)
}

fn _reset(f: list[float], d: list[float], n: list[int], b: list[bool]) -> void {
    _stq(f, S_Q, _q(1.0, 0.0, 0.0, 0.0))
    for i in S_VEL..S_TERR { f[i] = 0.0 }
    f[S_TERR] = -_f(f, F_GPOS_ALT) + _f(f, P_MIN_RNG)
    for i in 0..52 {
        b[B_CS + i] = false
        b[B_CSP + i] = false
    }
    b[B_CS + CS_IN_AIR] = true
    b[B_CSP + CS_IN_AIR] = true
    for i in 0..12 { b[B_FS + i] = false }
    b[B_GNSS_USABLE] = false
    b[B_GNSS_CHK_REP] = false
    n[N_T_GNSS_ACCEPT] = 0
    f[F_ORIGIN_ALT] = _nan()
    _op_reset(f, n, b)
    n[N_T_HOR_AID] = 0
    n[N_T_VPOS_AID] = 0
    n[N_T_VVEL_AID] = 0
    n[N_T_HPOS_FUSE] = 0
    n[N_T_HGT_FUSE] = 0
    n[N_T_HVEL_FUSE] = 0
    n[N_T_VVEL_FUSE] = 0
    n[N_T_HDG_FUSE] = 0
    n[N_T_TERR_FUSE] = 0
    d[D_LK] = 0.0
    d[D_LK + 1] = 0.0
    f[F_LK_ALT] = 0.0
    n[N_BARO_CNT] = 0
    n[N_MAG_CNT] = 0
    n[N_T_BAD_VACC] = 0
    n[N_T_GOOD_VACC] = 0
    for i in 0..3 { n[N_CLIP + i] = 0 }
    n[N_ZVU_T] = 0
    _update_parameters(f)
}

fn _ceil_pos(x: f32) -> int {
    let dx: float = x
    return -int(floor(-dx))
}

fn _init(f: list[float], d: list[float], n: list[int], b: list[bool], t: int) -> void {
    let pus: float = n[PN_PREDICT_US]
    let pusf: f32 = pus
    let period_ms: f32 = pusf / 1000.0
    let dmax: f32 = f[P_DELAY_MAX]
    var imu_len = _ceil_pos(dmax / period_ms)
    if imu_len < 2 { imu_len = 2 }
    let delay_ms: f32 = dmax * 1.5
    var obs_len = _roundf_pos(delay_ms / period_ms) % 256
    if imu_len < obs_len { obs_len = imu_len }
    n[N_IMU_LEN] = imu_len
    n[N_OBS_LEN] = obs_len
    if n[N_IMUB + 2] != imu_len {
        _rb_alloc(n, b, N_IMUB, B_IMUB, imu_len)
        for i in 0..8 * imu_len { f[F_IMUB + i] = 0.0 }
        for i in 0..3 * imu_len { b[B_IMUB + 1 + i] = false }
    }
    if n[N_OPB + 2] != imu_len {
        _rb_alloc(n, b, N_OPB, B_OPB_FW, imu_len)
        _rb_alloc(n, b, N_OPVB, B_OPVB_FW, imu_len)
        _op_reset(f, n, b)
    }
    n[N_TDELAYED] = t
    n[N_TLATEST] = t
    for i in 0..12 { b[B_FS + i] = false }
    b[B_INIT] = true
    _reset(f, d, n, b)
}

fn _set_imu(
    f: list[float],
    d: list[float],
    n: list[int],
    b: list[bool],
    t: int,
    da: vec3,
    dv: vec3,
    dadt: f32,
    dvdt: f32,
    c0: bool,
    c1: bool,
    c2: bool
) -> void {
    if not b[B_INIT] { _init(f, d, n, b, t) }
    n[N_TLATEST] = t
    _op_calc(f, d, n, t, da, dadt, dv, dvdt)
    if _ds_update(f, n, b, t, da, dv, dadt, dvdt, c0, c1, c2) {
        b[B_IMU_UPDATED] = true
        let pus: float = n[PN_PREDICT_US]
        let pusf: f32 = pus
        let period: f32 = pusf * 1e-6
        let lo: f32 = 0.5 * period
        let hi: f32 = 2.0 * period
        let ts = n[N_DS]
        let i = _rb_push(n, b, N_IMUB, B_IMUB, ts)
        for k in 0..6 { f[F_IMUB + 8 * i + k] = f[F_DS + k] }
        f[F_IMUB + 8 * i + 6] = _constrain(_f(f, F_DS + 6), lo, hi)
        f[F_IMUB + 8 * i + 7] = _constrain(_f(f, F_DS + 7), lo, hi)
        for k in 0..3 { b[B_IMUB + 1 + 3 * i + k] = b[B_DS_CLIP + k] }
        _ds_reset(f, n, b)
        n[N_TDELAYED] = n[N_IMUB + 3 + n[N_IMUB + 1]]
        n[N_MIN_OBS] = (t - n[N_TDELAYED]) // (n[N_OBS_LEN] - 1)
    }
}

fn _obs_time(f: list[float], t: int, delay_ms: f32) -> int {
    let dms: f32 = delay_ms * 1000.0
    let half: f32 = _f(f, F_DT_AVG) * 5e5
    return t - int(dms) - int(half)
}

fn _obs_alloc(
    f: list[float],
    n: list[int],
    b: list[bool],
    nb: int,
    fw: int,
    flag: int,
    fo: int,
    width: int,
    bo: int
) -> void {
    if b[flag] { return }
    let size = n[N_OBS_LEN]
    _rb_alloc(n, b, nb, fw, size)
    for i in 0..width * size { f[fo + i] = 0.0 }
    for i in 0..size { b[bo + i] = false }
    b[flag] = true
}

fn _obs_accept(n: list[int], nb: int, t: int) -> bool {
    let newest = n[nb + 3 + n[nb]]
    return t >= newest + n[N_MIN_OBS]
}

fn _set_mag(f: list[float], n: list[int], b: list[bool], t: int, m: vec3, reset: bool) -> void {
    if not b[B_INIT] { return }
    _obs_alloc(f, n, b, N_MAGB, B_MAGB, B_BUF_MAG, F_MAGB, 3, B_MAGB + 1)
    let tt = _obs_time(f, t, _f(f, P_MAG_DELAY))
    if _obs_accept(n, N_MAGB, tt) {
        let i = _rb_push(n, b, N_MAGB, B_MAGB, tt)
        _st3(f, F_MAGB + 3 * i, m)
        b[B_MAGB + 1 + i] = reset
        n[N_T_MAG_PUSH] = n[N_TLATEST]
    }
}

fn _set_baro(f: list[float], n: list[int], b: list[bool], t: int, hgt: f32, reset: bool) -> void {
    if not b[B_INIT] { return }
    _obs_alloc(f, n, b, N_BAROB, B_BAROB, B_BUF_BARO, F_BAROB, 1, B_BAROB + 1)
    let tt = _obs_time(f, t, _f(f, P_BARO_DELAY))
    if _obs_accept(n, N_BAROB, tt) {
        let i = _rb_push(n, b, N_BAROB, B_BAROB, tt)
        f[F_BAROB + i] = hgt
        b[B_BAROB + 1 + i] = reset
        n[N_T_BARO_PUSH] = n[N_TLATEST]
    }
}

fn _set_gps(f: list[float], d: list[float], n: list[int], b: list[bool], t: int) -> void {
    if not b[B_INIT] { return }
    if not b[B_BUF_GPS] {
        let size = n[N_OBS_LEN]
        _rb_alloc(n, b, N_GPSB, B_GPSB, size)
        for i in 0..GS * size { f[F_GPSB + i] = 0.0 }
        for i in 0..2 * size { d[D_GPSB + i] = 0.0 }
        for i in 0..3 * size { n[N_GPSB + 23 + i] = 0 }
        for i in 0..4 * size { b[B_GPSB + 1 + i] = false }
        b[B_BUF_GPS] = true
    }
    let tt = _obs_time(f, t, 0.0)
    if _obs_accept(n, N_GPSB, tt) {
        let i = _rb_push(n, b, N_GPSB, B_GPSB, tt)
        for k in 0..GS { f[F_GPSB + GS * i + k] = f[F_IN + k] }
        d[D_GPSB + 2 * i] = d[D_IN]
        d[D_GPSB + 2 * i + 1] = d[D_IN + 1]
        for k in 0..3 { n[N_GPSB + 23 + 3 * i + k] = n[N_IN + k] }
        for k in 0..4 { b[B_GPSB + 1 + 4 * i + k] = b[B_IN + k] }
        n[N_T_GPS_PUSH] = n[N_TLATEST]
    }
}

fn _set_airspeed(
    f: list[float],
    n: list[int],
    b: list[bool],
    t: int,
    tas: f32,
    eas2tas: f32
) -> void {
    if not b[B_INIT] { return }
    _obs_alloc(f, n, b, N_ASPB, B_ASPB, B_BUF_ASPD, F_ASPB, 2, B_ASPB + 1)
    let tt = _obs_time(f, t, _f(f, P_ASP_DELAY))
    if _obs_accept(n, N_ASPB, tt) {
        let i = _rb_push(n, b, N_ASPB, B_ASPB, tt)
        f[F_ASPB + 2 * i] = tas
        f[F_ASPB + 2 * i + 1] = eas2tas
    }
}

fn _gps_pop(f: list[float], d: list[float], n: list[int], b: list[bool], t: int) -> bool {
    let i = _rb_pop(n, b, N_GPSB, B_GPSB, t, N_GPSS)
    if i < 0 { return false }
    for k in 0..GS { f[F_GPSS + k] = f[F_GPSB + GS * i + k] }
    d[D_GPSS] = d[D_GPSB + 2 * i]
    d[D_GPSS + 1] = d[D_GPSB + 2 * i + 1]
    for k in 0..3 { n[N_GPSS + 1 + k] = n[N_GPSB + 23 + 3 * i + k] }
    for k in 0..4 { b[B_GPSS + k] = b[B_GPSB + 1 + 4 * i + k] }
    return true
}

fn _imu_bias_inhibit(f: list[float], b: list[bool], n: list[int], ti: int) -> void {
    let da = _ld3(f, F_IMUB + 8 * ti)
    let dv = _ld3(f, F_IMUB + 8 * ti + 3)
    let dadt: f32 = f[F_IMUB + 8 * ti + 6]
    let dvdt: f32 = f[F_IMUB + 8 * ti + 7]
    let tau: f32 = f[P_ABL_TAU]
    let gc = _vsub(_vdiv(da, dadt), _ld3(f, S_GB))
    let ag: f32 = _constrain(dadt / tau, 0.0, 1.0)
    let bg: f32 = 1.0 - ag
    f[F_ANG_MAG_FILT] = _fmaxf(_vnorm(gc), bg * _f(f, F_ANG_MAG_FILT))
    let ac = _vsub(_vdiv(dv, dvdt), _ld3(f, S_AB))
    let aa: f32 = _constrain(dvdt / tau, 0.0, 1.0)
    let ba: f32 = 1.0 - aa
    f[F_ACC_MAG_FILT] = _fmaxf(_vnorm(ac), ba * _f(f, F_ACC_MAG_FILT))
    let high = _gt(_f(f, F_ANG_MAG_FILT), _f(f, P_ABL_GYRLIM)) or
        _gt(_f(f, F_ACC_MAG_FILT), _f(f, P_ABL_ACCLIM))
    let ctrl = n[PN_IMU_CTRL]
    let inhibit_gyro = ctrl & 1 == 0
    for i in 0..3 { b[B_GBI + i] = inhibit_gyro }
    let inhibit_acc = ctrl & 2 == 0 or high or b[B_FS + FS_BAD_ACC_V]
    for i in 0..3 {
        var observable = true
        if _cs(b, CS_AT_REST) {
            observable = true
        } elif _cs(b, CS_FAKE_HGT) {
            observable = false
        } elif _cs(b, CS_FAKE_POS) or _cs(b, CS_GRAVITY) {
            observable = _gt(fabs(_f(f, F_R + 6 + i)), 0.966)
        }
        b[B_ABI + i] = inhibit_acc or b[B_IMUB + 1 + 3 * ti + i] or not observable
    }
}

fn _predict_covariance(
    f: list[float],
    d: list[float],
    n: list[int],
    b: list[bool],
    ti: int
) -> void {
    let dadt: f32 = f[F_IMUB + 8 * ti + 6]
    let dvdt: f32 = f[F_IMUB + 8 * ti + 7]
    let half: f32 = 0.5
    let dt: f32 = half * (dvdt + dadt)
    let gn: f32 = f[P_GYR_NOISE]
    let gyro_var: f32 = _sq(gn)
    let an: f32 = f[P_ACC_NOISE]
    let badpn: f32 = 4.9
    for i in 0..3 {
        if b[B_FS + FS_BAD_ACC_V] or b[B_IMUB + 1 + 3 * ti + i] {
            f[F_SYM + 223 + i] = _sq(badpn)
        } else {
            f[F_SYM + 223 + i] = _sq(an)
        }
    }
    _st3(f, F_SYM + 220, _vdiv(_ld3(f, F_IMUB + 8 * ti + 3), dvdt))
    _st3(f, F_SYM + 226, _vdiv(_ld3(f, F_IMUB + 8 * ti), dadt))
    sym_predict_covariance(f, F_ST, F_P, F_SYM + 220, F_SYM + 223, F_SYM + 226, gyro_var, dt, F_SYM)
    for row in 0..9 {
        for col in row..NS {
            let v: f32 = f[F_SYM + NS * row + col]
            f[F_P + NS * row + col] = v
            f[F_P + NS * col + row] = v
        }
    }
    if not _cs(b, CS_HDG_OBS) { _uncorr_heading(f) }
    let gbs: f32 = dt * _f(f, P_GYR_B_NOISE)
    let gbn: f32 = _sq(gbs)
    for i in 9..12 {
        if _lt(_pp(f, i, i), gyro_var) {
            let v: f32 = _pp(f, i, i) + gbn
            f[F_P + NS * i + i] = v
        }
    }
    let abs_: f32 = dt * _f(f, P_ACC_B_NOISE)
    let abn: f32 = _sq(abs_)
    for k in 0..3 {
        let i = 12 + k
        let av: f32 = f[F_SYM + 223 + k]
        if _lt(_pp(f, i, i), av) {
            let v: f32 = _pp(f, i, i) + abn
            f[F_P + NS * i + i] = v
        }
    }
    let mn2: f32 = _sq(_f(f, P_MAG_NOISE))
    let mis: f32 = dt * _f(f, P_MAG_E_NOISE)
    let min_: f32 = _sq(mis)
    for i in 15..18 {
        if _lt(_pp(f, i, i), mn2) {
            let v: f32 = _pp(f, i, i) + min_
            f[F_P + NS * i + i] = v
        }
    }
    let mbs: f32 = dt * _f(f, P_MAG_B_NOISE)
    let mbn: f32 = _sq(mbs)
    for i in 18..21 {
        if _lt(_pp(f, i, i), mn2) {
            let v: f32 = _pp(f, i, i) + mbn
            f[F_P + NS * i + i] = v
        }
    }
    let hr_dt: f32 = dvdt
    let tau: f32 = f[F_HRL_TAU]
    let den: f32 = tau + hr_dt
    if _gt(den, FLT_EPS) { f[F_HRL_A] = hr_dt / den }
    let hs: f32 = f[F_HRL]
    let vz: f32 = f[S_VEL + 2]
    let hr: f32 = hs + _f(f, F_HRL_A) * (vz - hs)
    f[F_HRL] = hr
    let scaler: f32 = 0.5
    let one: f32 = 1.0
    let nsd: f32 = _f(f, P_WIND_NSD) * (one + scaler * fabs(hr))
    let wpn: f32 = _sq(nsd) * dt
    for i in 21..23 {
        if _lt(_pp(f, i, i), 1.0) {
            let v: f32 = _pp(f, i, i) + wpn
            f[F_P + NS * i + i] = v
        }
    }
    if n[N_HGT_REF] != HS_RANGE {
        var tpn: f32 = _sq(dvdt * _f(f, P_TERR_NOISE))
        let v0: f32 = f[S_VEL]
        let v1: f32 = f[S_VEL + 1]
        tpn = tpn + _sq(dvdt * _f(f, P_TERR_GRAD)) * (_sq(v0) + _sq(v1))
        let v: f32 = _pp(f, 23, 23) + tpn
        f[F_P + NS * 23 + 23] = v
    }
    _constrain_variances(f, d, n, b)
}

fn _predict_state(f: list[float], d: list[float], n: list[int], b: list[bool], ti: int) -> void {
    if b[B_ORIGIN] {
        let lat: float = d[D_GPOS]
        let refl: float = d[D_ERLAT]
        if refl != refl or fabs(lat - refl) > 1.0 * DEG2RAD_D {
            d[D_ERLAT] = lat
            let latf: f32 = lat
            let c: f32 = _cosf(latf)
            let s: f32 = _sinf(latf)
            let sp: f32 = EARTH_SPIN
            _st3(f, F_EARTH_RATE, vec3(sp * c, 0.0, -sp * s))
            let g: f32 = _wgs84_gravity(lat)
            f[F_GRAVITY] = g
            f[F_OP + OP_GRAV] = g
        }
    }
    let da = _ld3(f, F_IMUB + 8 * ti)
    let dv = _ld3(f, F_IMUB + 8 * ti + 3)
    let dadt: f32 = f[F_IMUB + 8 * ti + 6]
    let dvdt: f32 = f[F_IMUB + 8 * ti + 7]
    var cda = _vsub(da, _vmul(_ld3(f, S_GB), dadt))
    let vel0 = _ld3(f, S_VEL)
    let tr = _ang_rate_nav(d, f, vel0)
    let er = _ld3(f, F_EARTH_RATE)
    cda = _vsub(cda, _vmul(_mtv(f, F_R, _vadd(er, tr)), dadt))
    let dq = _q_from_rotvec(cda)
    let q = _qnormalized(_qmul(_ldq(f, S_Q), dq))
    _stq(f, S_Q, q)
    _dcm_store(f, F_R, q)
    let cdv = _vsub(dv, _vmul(_ld3(f, S_AB), dvdt))
    let cdv_ef = _mv(f, F_R, cdv)
    var vel = _vadd(vel0, cdv_ef)
    let m2: f32 = -2.0
    let cor = _vmul(_vcross(er, vel0), m2)
    let trc = _vcross(tr, vel0)
    let tra = vec3(-trc.x, -trc.y, -trc.z)
    let zero: f32 = 0.0
    let grav = vec3(zero, zero, _f(f, F_GRAVITY))
    vel = _vadd(vel, _vmul(_vadd(_vadd(grav, cor), tra), dvdt))
    let half: f32 = 0.5
    let dp = _vmul(_vmul(_vadd(vel0, vel), dvdt), half)
    _lla_add(d, f, D_GPOS, F_GPOS_ALT, dp.x, dp.y, dp.z)
    f[S_POS + 2] = -_f(f, F_GPOS_ALT)
    let lim: f32 = f[P_VEL_LIM]
    _st3(
        f,
        S_VEL,
        vec3(
            _constrain(vel.x, -lim, lim),
            _constrain(vel.y, -lim, lim),
            _constrain(vel.z, -lim, lim)
        )
    )
    let inv: f32 = _div(1.0, dvdt)
    let sx: f32 = cdv_ef.x * inv
    let sy: f32 = cdv_ef.y * inv
    let tau: f32 = f[F_AHL_TAU]
    let den: f32 = tau + dvdt
    if _gt(den, FLT_EPS) { f[F_AHL_A] = dvdt / den }
    let a: f32 = f[F_AHL_A]
    let h0: f32 = f[F_AHL]
    let h1: f32 = f[F_AHL + 1]
    let n0: f32 = h0 + a * (sx - h0)
    let n1: f32 = h1 + a * (sy - h1)
    f[F_AHL] = n0
    f[F_AHL + 1] = n1
}

fn _mag_declination(f: list[float], n: list[int], b: list[bool]) -> f32 {
    if _cs(b, CS_MAG_ALIGNED) { return _atan2f(_f(f, S_MAGI + 1), _f(f, S_MAGI)) }
    let dt = n[PN_DECL_TYPE]
    let wd: f32 = f[F_WMM_DECL]
    if dt & 1 != 0 and _finite(wd) { return wd }
    let md: f32 = f[P_MAG_DECL]
    if dt & 2 != 0 and _finite(md) and _gt(fabs(md), 0.0) { return md * DEG2RAD_F }
    return 0.0
}

fn _mag_bias_for_heading(f: list[float]) -> vec3 {
    let v0: f32 = _pp(f, 18, 18)
    let v1: f32 = _pp(f, 19, 19)
    let v2: f32 = _pp(f, 20, 20)
    let mn: f32 = _min(_min(v0, v1), v2)
    let mx: f32 = _max(_max(v0, v1), v2)
    if _gt(mn, 0.0) and _le(mx, _sq(_f(f, P_MAG_NOISE))) { return _ld3(f, S_MAGB) }
    return vec3(0.0, 0.0, 0.0)
}

fn _measured_heading(f: list[float], n: list[int], b: list[bool], m: vec3) -> f32 {
    let bias = _mag_bias_for_heading(f)
    _update_yaw(f, F_R, 0.0, F_T9)
    let pred = _mv(f, F_T9, _vsub(m, bias))
    let decl: f32 = _mag_declination(f, n, b)
    return -_atan2f(pred.y, pred.x) + decl
}

fn _reset_mag_heading(
    f: list[float],
    d: list[float],
    n: list[int],
    b: list[bool],
    m: vec3
) -> void {
    let yaw_new: f32 = _measured_heading(f, n, b, m)
    let yv: f32 = _max(_sq(_f(f, P_HEAD_NOISE)), _sq(0.01))
    _reset_quat_yaw(f, d, n, b, yaw_new, yv)
    f[F_MHI_LPF] = 0.0
    b[B_CS + CS_MAG_HDG_CONS] = true
}

fn _reset_mag_states(
    f: list[float],
    d: list[float],
    n: list[int],
    b: list[bool],
    m: vec3,
    reset_heading: bool
) -> void {
    let kmin: f32 = 0.01
    let wf = _ld3(f, F_WMM_FIELD)
    if _vlonger(wf, 0.0) and _vfinite(wf) {
        if _vlonger(_vsub(_ld3(f, S_MAGI), wf), kmin) {
            _st3(f, S_MAGI, wf)
            _reset_mag_earth_cov(f)
        }
        if not reset_heading and _cs(b, CS_YAW) {
            _inv_dcm_store(f, F_T9, _ldq(f, S_Q))
            _st3(f, S_MAGB, _vsub(m, _mv(f, F_T9, _ld3(f, S_MAGI))))
            _reset_mag_bias_cov(f, b)
        } else {
            _st3(f, S_MAGB, vec3(0.0, 0.0, 0.0))
            _reset_mag_bias_cov(f, b)
        }
        if reset_heading { _reset_mag_heading(f, d, n, b, m) }
    } else {
        _st3(f, S_MAGB, vec3(0.0, 0.0, 0.0))
        _reset_mag_bias_cov(f, b)
        if reset_heading { _reset_mag_heading(f, d, n, b, m) }
        let mi = _mv(f, F_R, m)
        if _vlonger(_vsub(_ld3(f, S_MAGI), mi), kmin) {
            _st3(f, S_MAGI, mi)
            _reset_mag_earth_cov(f)
        }
    }
}

fn _stop_mag(f: list[float], b: list[bool]) -> void {
    if not _cs(b, CS_MAG) { return }
    _reset_mag_earth_cov(f)
    _reset_mag_bias_cov(f, b)
    if _cs(b, CS_YAW) and (_cs(b, CS_MAG_3D) or _cs(b, CS_MAG_HDG)) {
        if not _cs(b, CS_IN_AIR) and not _ne_aiding(b) and not _cs(b, CS_YAW_MANUAL) {
            b[B_CS + CS_YAW] = false
        }
    }
    b[B_CS + CS_MAG] = false
    b[B_CS + CS_MAG_DEC] = false
    b[B_CS + CS_MAG_3D] = false
    if _cs(b, CS_MAG_HDG) {
        b[B_CS + CS_MAG_HDG] = false
        b[B_FS + 3] = false
    }
    b[B_CS + CS_MAG_ALIGNED] = false
    for i in 0..3 { b[B_FS + i] = false }
    b[B_FS + FS_BAD_MAG_DECL] = false
}

fn _update_wmm(f: list[float], d: list[float], lat: float, lon: float) -> bool {
    let dr: f32 = get_mag_declination_degrees(d, D_WMM, lat, lon) * DEG2RAD_F
    let ir: f32 = get_mag_inclination_degrees(d, D_WMM, lat, lon) * DEG2RAD_F
    let sg: f32 = get_mag_strength_gauss(d, D_WMM, lat, lon)
    if _finite(dr) and _finite(ir) and _finite(sg) {
        let one_deg: f32 = DEG2RAD_F
        let dc = _gt(fabs(dr - _f(f, F_WMM_DECL)), one_deg)
        let ic = _gt(fabs(ir - _f(f, F_WMM_INCL)), one_deg)
        let sc = _gt(fabs(sg - _f(f, F_WMM_STR)), 0.01)
        let wf = _ld3(f, F_WMM_FIELD)
        if not _finite(_f(f, F_WMM_DECL)) or
            not _finite(_f(f, F_WMM_INCL)) or
            not _finite(_f(f, F_WMM_STR)) or
            not _vlonger(wf, 0.0) or
            not _vfinite(wf) or
            dc or
            ic or
            sc {
            f[F_WMM_DECL] = dr
            f[F_WMM_INCL] = ir
            f[F_WMM_STR] = sg
            _dcm_from_euler(f, F_T9, 0.0, -ir, dr)
            _st3(f, F_WMM_FIELD, _mv(f, F_T9, vec3(sg, 0.0, 0.0)))
            return true
        }
    }
    return false
}

fn _matching(m: f32, e: f32, g: f32) -> bool { return _ge(m, e - g) and _le(m, e + g) }

fn _check_mag_field(f: list[float], n: list[int], b: list[bool], m: vec3) -> bool {
    b[B_CS + CS_MAG_DIST] = false
    let chk = n[PN_MAG_CHECK]
    if chk == 0 { return true }
    var failing = false
    f[F_MAG_STR] = _vnorm(m)
    if chk & 1 != 0 {
        let ws: f32 = f[F_WMM_STR]
        if _finite(ws) {
            if not _matching(_f(f, F_MAG_STR), ws, _f(f, P_MAG_CHK_STR)) {
                b[B_CS + CS_MAG_DIST] = true
                failing = true
            }
        } elif chk & 4 != 0 {
            failing = true
        } else {
            if not _matching(_vnorm(m), 0.45, 0.40) {
                b[B_CS + CS_MAG_DIST] = true
                failing = true
            }
        }
    }
    let me = _mv(f, F_R, m)
    f[F_MAG_INCL] = _asinf(me.z / _fmaxf(_vnorm(me), 1e-4))
    if chk & 2 != 0 {
        let wi: f32 = f[F_WMM_INCL]
        if _finite(wi) {
            let tol: f32 = _f(f, P_MAG_CHK_INC) * DEG2RAD_F
            let err: f32 = _wrap_pi(_f(f, F_MAG_INCL) - wi)
            if _gt(fabs(err), tol) {
                b[B_CS + CS_MAG_DIST] = true
                failing = true
            }
        } elif chk & 4 != 0 {
            failing = true
        }
    }
    if failing or n[N_T_MAG_CHK_FAIL] == 0 { n[N_T_MAG_CHK_FAIL] = n[N_TDELAYED] }
    return n[N_TDELAYED] - n[N_T_MAG_CHK_FAIL] > 1000000
}

fn _check_mag_heading_consistency(f: list[float], n: list[int], b: list[bool], m: vec3) -> void {
    let mhdg: f32 = _measured_heading(f, n, b, m)
    var innov: f32 = _wrap_pi(_euler_yaw(f, F_R) - mhdg)
    if _cs(b, CS_YAW) {
        let s: f32 = f[F_MHI_LPF]
        let v: f32 = s + _f(f, F_MHI_LPF_A) * (innov - s)
        f[F_MHI_LPF] = v
    } else {
        innov = 0.0
        f[F_MHI_LPF] = innov
    }
    let hn: f32 = f[P_HEAD_NOISE]
    if _lt(fabs(_f(f, F_MHI_LPF)), hn) and _lt(fabs(innov), hn) {
        let ax: f32 = f[F_AHL]
        let ay: f32 = f[F_AHL + 1]
        let zero: f32 = 0.0
        let ns: f32 = zero + ax * ax + ay * ay
        let lim: f32 = f[P_MAG_ACCLIM]
        if _ne_aiding(b) and _gt(ns, lim * lim) { b[B_CS + CS_MAG_HDG_CONS] = true }
    } else {
        b[B_CS + CS_MAG_HDG_CONS] = false
    }
}

fn _fuse_mag(
    f: list[float],
    d: list[float],
    n: list[int],
    b: list[bool],
    r_mag: f32,
    update_all: bool,
    update_tilt: bool
) -> bool {
    let a = A_MAG
    if _aid_rejected(b, a) { return false }
    for i in 0..25 { f[F_SYM + 260 + i] = f[F_ST + i] }
    var dth: f32 = 0.0
    if update_all {
        let dtu: f32 = _u64f(n[N_TDELAYED] - n[N_T_HDG_FUSE])
        dth = _constrain(dtu * 1e-6, 1e-4, 0.2)
    }
    var dhmax: f32 = DEG2RAD_F * dth
    _zero24(f, F_SC)
    for index in 0..3 {
        if index == 1 {
            sym_compute_mag_y_innov_var_and_h(
                f,
                F_SYM + 260,
                F_P,
                r_mag,
                FLT_EPS,
                F_AID + AF * a + AF_IVAR + 1,
                F_H
            )
        } elif index == 2 {
            if _cs(b, CS_SYNT_MAG_Z) { continue }
            sym_compute_mag_z_innov_var_and_h(
                f,
                F_SYM + 260,
                F_P,
                r_mag,
                FLT_EPS,
                F_AID + AF * a + AF_IVAR + 2,
                F_H
            )
        }
        if _lt(_aid_ivar(f, a, index), r_mag) {
            _apply_correction(f, d, b, F_SC)
            if update_all { _reset_quat_cov(f, _f(f, P_HEAD_NOISE)) }
            _reset_mag_earth_cov(f)
            _reset_mag_bias_cov(f, b)
            return false
        }
        _kalman_gain(f, n, F_H, _aid_ivar(f, a, index), F_K)
        if update_all {
            if not update_tilt {
                f[F_K] = 0.0
                f[F_K + 1] = 0.0
                f[F_K + 9] = 0.0
                f[F_K + 10] = 0.0
            }
        } else {
            for i in 0..15 { f[F_K + i] = 0.0 }
            for i in 21..NS { f[F_K + i] = 0.0 }
        }
        var dot: f32 = 0.0
        for i in 0..NS { dot = dot + _f(f, F_H + i) * _f(f, F_SC + i) }
        let ic: f32 = _aid_innov(f, a, index) + dot
        let dh: f32 = _f(f, F_K + 2) * ic
        let dha: f32 = fabs(dh)
        if _gt(dha, dhmax) {
            let sc: f32 = dhmax / _max(dha, FLT_EPS)
            for i in 0..NS {
                let v: f32 = _f(f, F_K + i) * sc
                f[F_K + i] = v
            }
            dhmax = 0.0
        } else {
            dhmax = dhmax - dha
        }
        _accumulate_update(
            f,
            d,
            n,
            b,
            F_K,
            F_H,
            _aid_obsv(f, a, index),
            _aid_innov(f, a, index),
            F_SC
        )
    }
    _apply_correction(f, d, b, F_SC)
    for i in 0..3 { b[B_FS + i] = false }
    b[B_AID + 2 * a + 1] = true
    _aid_set_tlf(n, a, n[N_TDELAYED])
    if update_all { n[N_T_HDG_FUSE] = n[N_TDELAYED] }
    return true
}

fn _fuse_declination(
    f: list[float],
    d: list[float],
    n: list[int],
    b: list[bool],
    decl: f32,
    r: f32,
    update_all: bool,
    update_tilt: bool
) -> bool {
    sym_compute_mag_declination_pred_innov_var_and_h(
        f,
        F_ST,
        F_P,
        r,
        FLT_EPS,
        F_SYM + 290,
        F_SYM + 291,
        F_H
    )
    let pred: f32 = f[F_SYM + 290]
    let iv: f32 = f[F_SYM + 291]
    let innov: f32 = _wrap_pi(pred - decl)
    if _lt(iv, r) {
        b[B_FS + FS_BAD_MAG_DECL] = true
        return false
    }
    _kalman_gain(f, n, F_H, iv, F_K)
    if update_all {
        if not update_tilt {
            f[F_K] = 0.0
            f[F_K + 1] = 0.0
            f[F_K + 9] = 0.0
            f[F_K + 10] = 0.0
        }
    } else {
        for i in 0..15 { f[F_K + i] = 0.0 }
        for i in 21..NS { f[F_K + i] = 0.0 }
    }
    _measurement_update(f, d, n, b, F_K, F_H, r, innov)
    b[B_FS + FS_BAD_MAG_DECL] = false
    return true
}

fn _mag_inflight_align_required(f: list[float], b: list[bool]) -> bool {
    if _cs(b, CS_IN_AIR) and _cs(b, CS_YAW) and not _cs(b, CS_MAG_ALIGNED) {
        let tv: f32 = if b[B_TERR_VALID] { _f(f, S_TERR) } else { _f(f, F_LAST_GND_POSD) }
        return _gt(tv + _f(f, F_GPOS_ALT), 1.5)
    }
    return false
}

fn _control_mag(f: list[float], d: list[float], n: list[int], b: list[bool], ti: int) -> void {
    let a = A_MAG
    if not _csp(b, CS_IN_AIR) and _cs(b, CS_IN_AIR) { b[B_CS + CS_MAG_ALIGNED] = false }
    let mtype = n[PN_MAG_TYPE]
    b[B_FC_AV + FC_MAG] = mtype != 5
    if not (b[B_FC_EN + FC_MAG] and b[B_FC_AV + FC_MAG]) {
        _stop_mag(f, b)
        return
    }
    let t_imu = n[N_IMUB + 3 + ti]
    var idx = -1
    if b[B_BUF_MAG] { idx = _rb_pop(n, b, N_MAGB, B_MAGB, t_imu, N_IN + 4) }
    if idx >= 0 {
        let mt = n[N_IN + 4]
        var m = _ld3(f, F_MAGB + 3 * idx)
        let mreset = b[B_MAGB + 1 + idx]
        if mreset or n[N_MAG_CNT] == 0 {
            b[B_CS + CS_MAG_FAULT] = false
            _st3(f, S_MAGB, vec3(0.0, 0.0, 0.0))
            _reset_mag_bias_cov(f, b)
            _stop_mag(f, b)
            _st3(f, F_MAG_LPF, m)
            n[N_MAG_LPF_T] = mt
            n[N_MAG_CNT] = 1
            if not _cs(b, CS_IN_AIR) and not _cs(b, CS_YAW_MANUAL) { b[B_CS + CS_YAW] = false }
        } else {
            let dtu: f32 = _u64f(mt - n[N_MAG_LPF_T])
            let dt: f32 = dtu * 1e-6
            let tau: f32 = f[F_MAG_LPF_TAU]
            let den: f32 = tau + dt
            if _gt(den, FLT_EPS) { f[F_MAG_LPF_A] = dt / den }
            let al: f32 = f[F_MAG_LPF_A]
            let s = _ld3(f, F_MAG_LPF)
            _st3(f, F_MAG_LPF, _vadd(s, _vmul(_vsub(m, s), al)))
            n[N_MAG_LPF_T] = mt
            n[N_MAG_CNT] = n[N_MAG_CNT] + 1
        }
        var wmm_updated = false
        if b[B_ORIGIN] {
            let newer = n[N_ORIGIN_T] > _aid_tlf(n, a)
            if newer or not b[B_HDR_EXC] and _is_timed_out(n, n[N_WMM_CHECKED], 10000000) {
                if _update_wmm(f, d, _gpos_lat_deg(d), _gpos_lon_deg(d)) { wmm_updated = true }
                n[N_WMM_CHECKED] = n[N_TDELAYED]
            }
        }
        let wf = _ld3(f, F_WMM_FIELD)
        if n[PN_SYNT_MAG_Z] != 0 and n[PN_DECL_TYPE] & 1 != 0 and _vfinite(wf) and _vlonger(wf, 0.0) {
            let el: f32 = _vnorm(wf)
            let mz_abs: f32 = _sqrt(_max(_sq(el) - _sq(m.x) - _sq(m.y), 0.0))
            let zero: f32 = 0.0
            let zp: f32 = zero +
                wf.x * _f(f, F_R + 2) +
                wf.y * _f(f, F_R + 5) +
                wf.z * _f(f, F_R + 8)
            m = vec3(m.x, m.y, if _lt(zp, 0.0) { -mz_abs } else { mz_abs })
            b[B_CS + CS_SYNT_MAG_Z] = true
        } else {
            b[B_CS + CS_SYNT_MAG_Z] = false
        }
        for i in 0..3 { b[B_FS + i] = false }
        let r_mag: f32 = _max(_sq(_f(f, P_MAG_NOISE)), _sq(0.01))
        _st3(f, F_MAGS, m)
        sym_compute_mag_innov_innov_var_and_hx(
            f,
            F_ST,
            F_P,
            F_MAGS,
            r_mag,
            FLT_EPS,
            F_SYM + 250,
            F_SYM + 253,
            F_H
        )
        let dt_s: f32 = _aid_dt(n, a, mt)
        let gate: f32 = _max(_f(f, P_MAG_GATE), 1.0)
        let mf: float = m.x
        let r0 = _aid_update_axis(
            f,
            d,
            n,
            a,
            0,
            mt,
            mf,
            r_mag,
            _f(f, F_SYM + 250),
            _f(f, F_SYM + 253),
            gate,
            dt_s
        )
        let mf1: float = m.y
        let r1 = _aid_update_axis(
            f,
            d,
            n,
            a,
            1,
            mt,
            mf1,
            r_mag,
            _f(f, F_SYM + 251),
            _f(f, F_SYM + 254),
            gate,
            dt_s
        )
        let mf2: float = m.z
        let r2 = _aid_update_axis(
            f,
            d,
            n,
            a,
            2,
            mt,
            mf2,
            r_mag,
            _f(f, F_SYM + 252),
            _f(f, F_SYM + 255),
            gate,
            dt_s
        )
        _aid_finish(n, b, a, mt, r0 or r1 or r2)
        let cont = (mtype == 6 or mtype == 0 or mtype == 1) and
            _cs(b, CS_TILT) and
            (_cs(b, CS_YAW) or not _cs(b, CS_EV_YAW) and not _cs(b, CS_YAW)) and
            _vlonger(m, 0.0) and
            _vfinite(m)
        let start = cont and
            _check_mag_field(f, n, b, m) and
            n[N_MAG_CNT] > 3 and
            _cs(b, CS_YAW) == _csp(b, CS_YAW) and
            n[N_RC + 4] == n[N_RCP + 4] and
            _is_newest_recent(n, n[N_T_MAG_PUSH], 500000)
        _check_mag_heading_consistency(f, n, b, m)
        if _cs(b, CS_MAG_FAULT) and
            _cs(b, CS_MAG_HDG_CONS) and
            _cs(b, CS_MAG) and
            _is_timed_out(n, n[N_T_HDG_FUSE], 7000000) {
            b[B_CS + CS_MAG_FAULT] = false
        }
        let no_ne = not _ne_aiding(b) or _cs(b, CS_AT_REST)
        let cons_or = _cs(b, CS_MAG_HDG_CONS) or not _ne_aiding(b)
        let common = _cs(b, CS_MAG) and
            (_cs(b, CS_YAW) and cons_or or not _cs(b, CS_EV_YAW) and not _cs(b, CS_YAW)) and
            not _cs(b, CS_MAG_FAULT) and
            not _cs(b, CS_MAG_DIST) and
            not _cs(b, CS_EV_YAW) and
            not _cs(b, CS_GNSS_YAW) and
            (not _cs(b, CS_YAW_MANUAL) or _cs(b, CS_MAG_ALIGNED)) and
            not _cs(b, CS_CONST_POS)
        b[B_CS + CS_MAG_3D] = common and mtype == 0 and _cs(b, CS_MAG_ALIGNED)
        b[B_CS + CS_MAG_HDG] = common and (mtype == 1 or mtype == 0 and not _cs(b, CS_MAG_3D))
        b[B_CS + CS_MAG_DEC] = _cs(b, CS_MAG) and no_ne
        let mlpf = _ld3(f, F_MAG_LPF)
        if _cs(b, CS_MAG) {
            if cont and _cs(b, CS_YAW) {
                if _mag_inflight_align_required(f, b) and
                    (_cs(b, CS_MAG_HDG) or _cs(b, CS_MAG_3D) or _cs(b, CS_YAW_MANUAL)) {
                    _reset_mag_states(f, d, n, b, mlpf, false)
                    b[B_CS + CS_MAG_ALIGNED] = true
                    n[N_FLT_MAG_ALIGN] = n[N_TDELAYED]
                    _aid_set_tlf(n, a, t_imu)
                } elif wmm_updated and no_ne {
                    let rh = (_cs(b, CS_MAG_HDG) or _cs(b, CS_MAG_3D)) and
                        not _cs(b, CS_IN_AIR) and
                        not _cs(b, CS_YAW_MANUAL)
                    _reset_mag_states(f, d, n, b, mlpf, rh)
                    _aid_set_tlf(n, a, t_imu)
                } else {
                    let ua = _cs(b, CS_MAG_3D) or _cs(b, CS_MAG_HDG)
                    let ut = _cs(b, CS_MAG_3D)
                    if _fuse_mag(f, d, n, b, r_mag, ua, ut) {
                        let hc: f32 = _wrap_pi(_euler_yaw(f, F_R) - _f(f, F_MAG_BIAS_HDG))
                        if _gt(fabs(hc), 90.0 * DEG2RAD_F) { b[B_MAG_BIAS_OBS] = true }
                    }
                    if ua and ut {
                        b[B_FS] = _lt(_aid_ivar(f, a, 0), _aid_obsv(f, a, 0))
                        b[B_FS + 1] = _lt(_aid_ivar(f, a, 1), _aid_obsv(f, a, 1))
                        b[B_FS + 2] = _lt(_aid_ivar(f, a, 2), _aid_obsv(f, a, 2))
                    }
                    if _cs(b, CS_MAG_DEC) {
                        let rd: f32 = _sq(0.5)
                        let wd: f32 = f[F_WMM_DECL]
                        let md: f32 = f[P_MAG_DECL]
                        if n[PN_DECL_TYPE] & 1 != 0 and _finite(wd) {
                            _fuse_declination(f, d, n, b, wd, rd, ua, ut)
                        } elif n[PN_DECL_TYPE] & 2 != 0 and _finite(md) and _gt(fabs(md), 0.0) {
                            _fuse_declination(f, d, n, b, md * DEG2RAD_F, rd, ua, ut)
                        } else {
                            _fuse_declination(f, d, n, b, 0.0, rd, false, false)
                        }
                    }
                }
                if _is_timed_out(n, _aid_tlf(n, a), 7000000) {
                    if no_ne {
                        _reset_mag_states(f, d, n, b, _ld3(f, F_MAG_LPF), false)
                        _aid_set_tlf(n, a, t_imu)
                    } else {
                        _stop_mag(f, b)
                    }
                }
            } else {
                _stop_mag(f, b)
            }
        } else {
            if start {
                let mi = _ld3(f, S_MAGI)
                let imin: f32 = _min(_min(_pp(f, 15, 15), _pp(f, 16, 16)), _pp(f, 17, 17))
                let bmin: f32 = _min(_min(_pp(f, 18, 18), _pp(f, 19, 19)), _pp(f, 20, 20))
                if not _cs(b, CS_YAW) or
                    wmm_updated or
                    not _vlonger(mi, 0.0) or
                    _lt(imin, 1e-6) or
                    _lt(bmin, 1e-6) {
                    let rh = not _cs(b, CS_YAW)
                    _reset_mag_states(f, d, n, b, mlpf, rh)
                    _aid_set_tlf(n, a, t_imu)
                    if rh {
                        b[B_CS + CS_YAW] = true
                        _aid_reset_zero(f, n, b, a, 3)
                    }
                    b[B_CS + CS_MAG] = true
                } else {
                    if _fuse_mag(f, d, n, b, r_mag, false, false) { b[B_CS + CS_MAG] = true }
                }
            }
        }
    } elif not _is_newest_recent(n, n[N_T_MAG_PUSH], 1000000) {
        _stop_mag(f, b)
    }
}

fn _stop_gps_hgt(n: list[int], b: list[bool]) -> void {
    if _cs(b, CS_GPS_HGT) {
        if n[N_HGT_REF] == HS_GNSS { n[N_HGT_REF] = HS_UNKNOWN }
        b[B_BE_GPS_ACT] = false
        b[B_CS + CS_GPS_HGT] = false
    }
}

fn _stop_gnss(f: list[float], n: list[int], b: list[bool]) -> void {
    b[B_CS + CS_GNSS_VEL] = false
    b[B_CS + CS_GNSS_POS] = false
    _stop_gps_hgt(n, b)
    gsf_reset(f, F_GSF)
    n[N_T_YAWEST] = 0
}

fn _gnss_vel_reset_allowed(b: list[bool], n: list[int]) -> bool {
    if _cs(b, CS_GNSS_FAULT) { return false }
    if n[PN_GPS_MODE] == 0 {
        return not (_other_than(_n_hvel_sources(b), _cs(b, CS_GNSS_VEL)) and not _cs(b, CS_WIND_DR))
    }
    return not _other_than(_n_hpos_sources(b) + _n_hvel_sources(b), _cs(b, CS_GNSS_VEL))
}

fn _gnss_pos_reset_allowed(b: list[bool], n: list[int]) -> bool {
    if _cs(b, CS_GNSS_FAULT) { return false }
    if n[PN_GPS_MODE] == 0 { return not _other_than(_n_hpos_sources(b), _cs(b, CS_GNSS_POS)) }
    return not _other_than(_n_hpos_sources(b) + _n_hvel_sources(b), _cs(b, CS_GNSS_POS))
}

fn _update_gnss_vel(f: list[float], d: list[float], n: list[int], b: list[bool], ti: int) -> void {
    let a = A_GVEL
    let pob = _vsub(_ld3(f, F_GPSS + G_PB), _ld3(f, F_OP + OP_IMUPOS))
    let da = _ld3(f, F_IMUB + 8 * ti)
    let dadt: f32 = f[F_IMUB + 8 * ti + 6]
    let w = _vsub(_vdiv(da, dadt), _ld3(f, S_GB))
    let voe = _mv(f, F_R, _vcross(w, pob))
    let vel = _vsub(_ld3(f, F_GPSS + G_VEL), voe)
    let vv: f32 = _sq(_max(_max(_f(f, F_GPSS + G_SACC), _f(f, P_GPS_V_NOISE)), 0.01))
    let vz: f32 = vv * _sq(1.5)
    let gate: f32 = _max(_f(f, P_GPS_V_GATE), 1.0)
    let ts = n[N_GPSS]
    let dt: f32 = _aid_dt(n, a, ts)
    let sv = _ld3(f, S_VEL)
    let o0: float = vel.x
    let o1: float = vel.y
    let o2: float = vel.z
    let r0 = _aid_update_axis(f, d, n, a, 0, ts, o0, vv, sv.x - vel.x, _pp(f, 3, 3) + vv, gate, dt)
    let r1 = _aid_update_axis(f, d, n, a, 1, ts, o1, vv, sv.y - vel.y, _pp(f, 4, 4) + vv, gate, dt)
    let r2 = _aid_update_axis(f, d, n, a, 2, ts, o2, vz, sv.z - vel.z, _pp(f, 5, 5) + vz, gate, dt)
    _aid_finish(n, b, a, ts, r0 or r1 or r2)
    let bad = b[B_FS + FS_BAD_ACC_V] and
        _gt(_aid_tr(f, a, 2), 1.0) and
        _lt(_aid_tr(f, a, 0), 1.0) and
        _lt(_aid_tr(f, a, 1), 1.0)
    if bad and b[B_GPSS + 3] {
        let lim: f32 = gate * _sqrt(_aid_ivar(f, a, 2))
        f[F_AID + AF * a + AF_INNOV + 2] = _constrain(_aid_innov(f, a, 2), -lim, lim)
        b[B_AID + 2 * a] = false
    }
}

fn _update_gnss_pos(f: list[float], d: list[float], n: list[int], b: list[bool]) -> void {
    let a = A_GPOS
    let pob = _vsub(_ld3(f, F_GPSS + G_PB), _ld3(f, F_OP + OP_IMUPOS))
    let poe = _mv(f, F_R, pob)
    let mlat: float = d[D_GPSS]
    let mlon: float = d[D_GPSS + 1]
    d[D_IN + 2] = mlat * DEG2RAD_D
    d[D_IN + 3] = mlon * DEG2RAD_D
    f[F_IN + 12] = f[F_GPSS + G_ALT]
    _lla_add(d, f, D_IN + 2, F_IN + 12, -poe.x, -poe.y, -poe.z)
    let clat: float = d[D_IN + 2]
    let clon: float = d[D_IN + 3]
    let glat: float = d[D_GPOS]
    let glon: float = d[D_GPOS + 1]
    let galt: f32 = f[F_GPOS_ALT]
    let ix: f32 = _lla_sub_n(glat, glon, galt, clat)
    let iy: f32 = _lla_sub_e(glat, glon, galt, clon)
    var pn: f32 = _max(_f(f, F_GPSS + G_HACC), _f(f, P_GPS_P_NOISE))
    if not _other_than(_n_hpos_sources(b) + _n_hvel_sources(b), _cs(b, CS_GNSS_POS)) {
        if _gt(pn, _f(f, P_NOAID_NOISE)) { pn = f[P_NOAID_NOISE] }
    }
    let pv: f32 = _max(_sq(pn), _sq(0.01))
    let gate: f32 = _max(_f(f, P_GPS_P_GATE), 1.0)
    let ts = n[N_GPSS]
    let dt: f32 = _aid_dt(n, a, ts)
    let r0 = _aid_update_axis(
        f,
        d,
        n,
        a,
        0,
        ts,
        clat * RAD2DEG_D,
        pv,
        ix,
        _pp(f, 6, 6) + pv,
        gate,
        dt
    )
    let r1 = _aid_update_axis(
        f,
        d,
        n,
        a,
        1,
        ts,
        clon * RAD2DEG_D,
        pv,
        iy,
        _pp(f, 7, 7) + pv,
        gate,
        dt
    )
    _aid_finish(n, b, a, ts, r0 or r1)
}

fn _yaw_emergency_available(f: list[float]) -> bool {
    if not gsf_is_active(f, F_GSF) { return false }
    let v: f32 = gsf_yaw_var(f, F_GSF)
    let lim: f32 = 0.262
    return _gt(v, 0.0) and _lt(v, _sq(lim)) and _finite(v)
}

fn _is_yaw_failure(f: list[float], n: list[int], b: list[bool]) -> bool {
    if not _yaw_emergency_available(f) { return false }
    if b[B_YE_RESTARTED] and (n[N_T_YAWEST] == 0 or not _is_timed_out(n, n[N_T_YAWEST], 10000000)) {
        return false
    }
    let err: f32 = _wrap_pi(_euler_yaw(f, F_R) - gsf_yaw(f, F_GSF))
    return _gt(fabs(err), 25.0 * DEG2RAD_F)
}

fn _reset_yaw_to_gsf(f: list[float], d: list[float], n: list[int], b: list[bool]) -> bool {
    if not _yaw_emergency_available(f) { return false }
    _reset_quat_yaw(f, d, n, b, gsf_yaw(f, F_GSF), gsf_yaw_var(f, F_GSF))
    b[B_CS + CS_YAW] = true
    b[B_IE + IE_YAW_IMU_GPS] = true
    return true
}

fn _gnss_yaw_estimator(f: list[float], d: list[float], n: list[int], b: list[bool]) -> void {
    let a = A_GVEL
    let vv: f32 = _aid_obsv(f, a, 0)
    let acc: f32 = _sqrt(vv)
    let vx: f32 = d[D_AID + 3 * a]
    let vy: f32 = d[D_AID + 3 * a + 1]
    if _gt(vv, 0.0) and b[B_GPSS + 3] and _finite(vx) and _finite(vy) {
        gsf_fuse_velocity(f, F_GSF, vx, vy, acc, _cs(b, CS_IN_AIR))
        if gsf_is_active(f, F_GSF) {
            if n[N_T_YAWEST] == 0 {
                n[N_T_YAWEST] = n[N_TDELAYED]
                b[B_YE_RESTARTED] = _cs(b, CS_IN_AIR) and b[B_YE_WAS_ACTIVE]
            }
            if _cs(b, CS_IN_AIR) { b[B_YE_WAS_ACTIVE] = true }
        } else {
            n[N_T_YAWEST] = 0
        }
        if not _cs(b, CS_IN_AIR) {
            b[B_YE_WAS_ACTIVE] = false
            b[B_YE_RESTARTED] = false
        }
        let ctrl = n[PN_GPS_CTRL]
        if (ctrl & 4 != 0 or ctrl & 1 != 0) and not _cs(b, CS_YAW) and _cs(b, CS_TILT) {
            _reset_yaw_to_gsf(f, d, n, b)
        }
    }
}

fn _fuse_velocity3(f: list[float], d: list[float], n: list[int], b: list[bool], a: int) -> bool {
    if _aid_rejected(b, a) {
        b[B_AID + 2 * a + 1] = false
        return false
    }
    let o = F_AID + AF * a
    for i in 0..3 {
        let ob: f32 = d[D_AID + 3 * a + i]
        let v: f32 = _f(f, S_VEL + i) - ob
        f[o + AF_INNOV + i] = v
    }
    _zero24(f, F_SC)
    for i in 0..3 {
        let iv: f32 = _pp(f, 3 + i, 3 + i) + _f(f, o + AF_OBSV + i)
        f[o + AF_IVAR + i] = iv
        _accumulate_direct(
            f,
            d,
            n,
            b,
            _f(f, o + AF_INNOV + i),
            iv,
            _f(f, o + AF_OBSV + i),
            3 + i,
            F_K,
            F_SC,
            true
        )
    }
    _apply_correction(f, d, b, F_SC)
    b[B_AID + 2 * a + 1] = true
    _aid_set_tlf(n, a, n[N_TDELAYED])
    n[N_T_HVEL_FUSE] = n[N_TDELAYED]
    n[N_T_VVEL_FUSE] = n[N_TDELAYED]
    return true
}

fn _fuse_hpos_core(f: list[float], d: list[float], n: list[int], b: list[bool], a: int) -> bool {
    if _aid_rejected(b, a) {
        b[B_AID + 2 * a + 1] = false
        return false
    }
    let o = F_AID + AF * a
    let olat: float = d[D_AID + 3 * a]
    let olon: float = d[D_AID + 3 * a + 1]
    let mlat: float = olat * DEG2RAD_D
    let mlon: float = olon * DEG2RAD_D
    let glat: float = d[D_GPOS]
    let glon: float = d[D_GPOS + 1]
    let galt: f32 = f[F_GPOS_ALT]
    f[o + AF_INNOV] = _lla_sub_n(glat, glon, galt, mlat)
    f[o + AF_INNOV + 1] = _lla_sub_e(glat, glon, galt, mlon)
    _zero24(f, F_SC)
    for i in 0..2 {
        let iv: f32 = _pp(f, 6 + i, 6 + i) + _f(f, o + AF_OBSV + i)
        f[o + AF_IVAR + i] = iv
        _accumulate_direct(
            f,
            d,
            n,
            b,
            _f(f, o + AF_INNOV + i),
            iv,
            _f(f, o + AF_OBSV + i),
            6 + i,
            F_K,
            F_SC,
            true
        )
    }
    _apply_correction(f, d, b, F_SC)
    b[B_AID + 2 * a + 1] = true
    _aid_set_tlf(n, a, n[N_TDELAYED])
    return true
}

fn _reset_vel_to_gnss(f: list[float], d: list[float], n: list[int], b: list[bool]) -> void {
    let a = A_GVEL
    b[B_IE + IE_RESET_VEL_GPS] = true
    let vx: f32 = d[D_AID + 3 * a]
    let vy: f32 = d[D_AID + 3 * a + 1]
    let vz: f32 = d[D_AID + 3 * a + 2]
    _reset_hvel_to(f, n, vx, vy, _aid_obsv(f, a, 0), _aid_obsv(f, a, 1))
    _reset_vvel_to(f, n, vz, _aid_obsv(f, a, 2))
    _aid_reset_zero(f, n, b, a, 3)
}

fn _reset_hpos_to_gnss(f: list[float], d: list[float], n: list[int], b: list[bool]) -> void {
    let a = A_GPOS
    b[B_IE + IE_RESET_POS_GPS] = true
    _reset_latlon_to(
        f,
        d,
        n,
        b,
        d[D_AID + 3 * a],
        d[D_AID + 3 * a + 1],
        _aid_obsv(f, a, 0) + _aid_obsv(f, a, 1)
    )
    _aid_reset_zero(f, n, b, a, 2)
}

fn _control_gnss_vel(
    f: list[float],
    d: list[float],
    n: list[int],
    b: list[bool],
    force_reset: bool
) -> void {
    let a = A_GVEL
    let cont = n[PN_GPS_CTRL] & 4 != 0 and
        _cs(b, CS_TILT) and
        _cs(b, CS_YAW) and
        not _cs(b, CS_GNSS_FAULT) and
        not _cs(b, CS_GNSS_HGT_FAULT)
    if _cs(b, CS_GNSS_VEL) {
        if cont {
            _fuse_velocity3(f, d, n, b, a)
            let timeout = _is_timed_out(n, _aid_tlf(n, a), 7000000)
            if timeout or force_reset {
                if _gnss_vel_reset_allowed(b, n) or force_reset {
                    _reset_vel_to_gnss(f, d, n, b)
                } else {
                    b[B_CS + CS_GNSS_VEL] = false
                }
            }
        } else {
            b[B_CS + CS_GNSS_VEL] = false
        }
    } elif cont {
        var fused = false
        let do_reset = force_reset or not _csp(b, CS_YAW)
        if not do_reset and _lt(_aid_tr(f, a, 0), 1.0) and _lt(_aid_tr(f, a, 1), 1.0) {
            fused = _fuse_velocity3(f, d, n, b, a)
        }
        var reset = false
        if not fused and (_gnss_vel_reset_allowed(b, n) or force_reset) {
            _reset_vel_to_gnss(f, d, n, b)
            reset = true
        }
        if fused or reset {
            b[B_IE + IE_START_GPS] = true
            b[B_CS + CS_GNSS_VEL] = true
        }
    }
}

fn _control_gnss_pos(
    f: list[float],
    d: list[float],
    n: list[int],
    b: list[bool],
    force_reset: bool
) -> void {
    let a = A_GPOS
    let enabled = n[PN_GPS_CTRL] & 1 != 0
    let cont = enabled and _cs(b, CS_TILT) and _cs(b, CS_YAW) and not _cs(b, CS_GNSS_HGT_FAULT)
    let changed = n[N_GPSS + 3] != n[N_GPOS_SEL]
    n[N_GPOS_SEL] = n[N_GPSS + 3]
    if _cs(b, CS_GNSS_POS) {
        if cont and changed {
            if _gnss_pos_reset_allowed(b, n) {
                _reset_hpos_to_gnss(f, d, n, b)
            } else {
                b[B_CS + CS_GNSS_POS] = false
            }
        } elif cont {
            if _fuse_hpos_core(f, d, n, b, a) { n[N_T_HPOS_FUSE] = n[N_TDELAYED] }
            let timeout = _is_timed_out(n, _aid_tlf(n, a), 7000000)
            if timeout or force_reset {
                if _gnss_pos_reset_allowed(b, n) {
                    _reset_hpos_to_gnss(f, d, n, b)
                } else {
                    b[B_CS + CS_GNSS_POS] = false
                    b[B_CS + CS_GNSS_FAULT] = true
                }
            }
        } else {
            b[B_CS + CS_GNSS_POS] = false
        }
    } elif cont {
        var fused = false
        let do_reset = force_reset or not _csp(b, CS_YAW)
        if b[B_ORIGIN] and
            not do_reset and
            _lt(_aid_tr(f, a, 0), 1.0) and
            _lt(_aid_tr(f, a, 1), 1.0) {
            fused = _fuse_hpos_core(f, d, n, b, a)
            if fused { n[N_T_HPOS_FUSE] = n[N_TDELAYED] }
        }
        var reset = false
        if not fused and _gnss_pos_reset_allowed(b, n) or not b[B_ORIGIN] {
            _reset_hpos_to_gnss(f, d, n, b)
            reset = true
        }
        if fused or reset {
            b[B_IE + IE_START_GPS] = true
            b[B_CS + CS_GNSS_POS] = true
            b[B_CS + CS_GNSS_FAULT] = false
        }
    } elif enabled and not b[B_ORIGIN] {
        _reset_hpos_to_gnss(f, d, n, b)
    }
}

fn _control_gps(f: list[float], d: list[float], n: list[int], b: list[bool], ti: int) -> void {
    b[B_FC_AV + FC_GPS] = n[PN_GPS_CTRL] != 0
    if not b[B_BUF_GPS] {
        _stop_gnss(f, n, b)
        return
    }
    if not (b[B_GBI] or b[B_GBI + 1] or b[B_GBI + 2]) {
        gsf_set_gyro_bias(
            f,
            F_GSF,
            _f(f, S_GB),
            _f(f, S_GB + 1),
            _f(f, S_GB + 2),
            _cs(b, CS_AT_REST)
        )
    }
    let o = F_IMUB + 8 * ti
    gsf_predict(
        f,
        F_GSF,
        _f(f, o),
        _f(f, o + 1),
        _f(f, o + 2),
        _f(f, o + 6),
        _f(f, o + 3),
        _f(f, o + 4),
        _f(f, o + 5),
        _f(f, o + 7),
        _cs(b, CS_IN_AIR) and not _cs(b, CS_AT_REST)
    )
    if not (b[B_FC_EN + FC_GPS] and b[B_FC_AV + FC_GPS]) {
        _stop_gnss(f, n, b)
        return
    }
    b[B_GPS_INTERMIT] = not _is_newest_recent(n, n[N_T_GPS_PUSH], 1000000)
    var ready = _gps_pop(f, d, n, b, n[N_IMUB + 3 + ti])
    if ready {
        let usable = b[B_GPSS + 2]
        b[B_GNSS_USABLE] = usable
        if usable and not b[B_GNSS_CHK_REP] {
            b[B_IE + IE_GPS_CHECKS] = true
            b[B_GNSS_CHK_REP] = true
        }
        let v = _ld3(f, F_GPSS + G_VEL)
        let lim: f32 = f[P_VEL_LIM]
        let within = _vfinite(v) and _le(_max(_max(fabs(v.x), fabs(v.y)), fabs(v.z)), lim)
        if usable and within {
            n[N_T_GNSS_ACCEPT] = n[N_TDELAYED]
        } else {
            ready = false
            let using = _cs(b, CS_GNSS_VEL) or _cs(b, CS_GNSS_POS) or _cs(b, CS_GPS_HGT)
            if using and _is_timed_out(n, n[N_T_GNSS_ACCEPT], 7000000) { _stop_gnss(f, n, b) }
        }
        _update_gnss_pos(f, d, n, b)
        _update_gnss_vel(f, d, n, b, ti)
    } elif _cs(b, CS_GNSS_VEL) or _cs(b, CS_GNSS_POS) {
        if not _is_newest_recent(n, n[N_T_GPS_PUSH], 7000000) { _stop_gnss(f, n, b) }
    }
    b[B_GPS_READY] = ready
    if ready {
        _gnss_yaw_estimator(f, d, n, b)
        var do_reset = false
        if not _cs(b, CS_GNSS_FAULT) and _cs(b, CS_IN_AIR) and _is_yaw_failure(f, n, b) {
            let tlo = n[N_T_ON_GROUND]
            let vff = _aid_rejected(b, A_GVEL) and
                _is_timed_out(n, n[N_T_HVEL_FUSE], 1000000) and
                n[N_T_HVEL_FUSE] > tlo
            let pff = _aid_rejected(b, A_GPOS) and
                _is_timed_out(n, n[N_T_HPOS_FUSE], 1000000) and
                n[N_T_HPOS_FUSE] > tlo
            if _cs(b, CS_GNSS_VEL) and vff or _cs(b, CS_GNSS_POS) and pff {
                if _reset_yaw_to_gsf(f, d, n, b) {
                    _uncorr1(f, 11, _sq(_f(f, P_GBIAS_INIT)))
                    if _cs(b, CS_MAG_HDG) or _cs(b, CS_MAG_3D) { b[B_CS + CS_MAG_FAULT] = true }
                    do_reset = true
                }
            }
        }
        _control_gnss_vel(f, d, n, b, do_reset)
        _control_gnss_pos(f, d, n, b, do_reset)
    }
}

fn _fuse_vpos(f: list[float], d: list[float], n: list[int], b: list[bool], a: int) -> bool {
    if not _aid_rejected(b, a) {
        _fuse_direct(
            f,
            d,
            n,
            b,
            _aid_innov(f, a, 0),
            _aid_ivar(f, a, 0),
            _aid_obsv(f, a, 0),
            8,
            true
        )
        b[B_AID + 2 * a + 1] = true
        _aid_set_tlf(n, a, n[N_TDELAYED])
        n[N_T_HGT_FUSE] = n[N_TDELAYED]
        return true
    }
    b[B_AID + 2 * a + 1] = false
    return false
}

fn _height_reset_required(n: list[int]) -> bool {
    return _is_timed_out(n, n[N_T_GOOD_VACC], 500000) or _is_timed_out(n, n[N_T_HGT_FUSE], 5000000)
}

fn _gnss_hgt_reset_allowed(f: list[float], n: list[int], b: list[bool]) -> bool {
    return not (n[PN_GPS_MODE] == 1 and _other_than(_n_vpos_sources(b), _cs(b, CS_GPS_HGT))) or
        not _finite(_f(f, F_ORIGIN_ALT))
}

fn _control_gnss_hgt(f: list[float], d: list[float], n: list[int], b: list[bool]) -> void {
    let a = A_GHGT
    let be = F_BE_GPS
    _be_predict(f, n, b, be, HS_GNSS, _f(f, F_DT_AVG))
    if not (b[B_FC_EN + FC_GPS] and b[B_FC_AV + FC_GPS]) {
        _stop_gps_hgt(n, b)
        return
    }
    if b[B_GPS_READY] {
        var noise: f32 = _max(_f(f, F_GPSS + G_VACC), 1.5 * _f(f, P_GPS_P_NOISE))
        if not _other_than(_n_vpos_sources(b), _cs(b, CS_GPS_HGT)) {
            if _gt(noise, _f(f, P_NOAID_NOISE)) { noise = f[P_NOAID_NOISE] }
        }
        let pob = _vsub(_ld3(f, F_GPSS + G_PB), _ld3(f, F_OP + OP_IMUPOS))
        let poe = _mv(f, F_R, pob)
        let meas: f32 = _f(f, F_GPSS + G_ALT) + poe.z
        let mvar: f32 = _sq(noise)
        let valid = _finite(meas) and _finite(mvar)
        let bias: f32 = f[be + BE_STATE]
        _vert_pos_aid_status(
            f,
            d,
            n,
            b,
            a,
            n[N_GPSS],
            -(meas - bias),
            mvar + _f(f, be + BE_VAR),
            _max(_f(f, P_GPS_P_GATE), 1.0)
        )
        let common = valid and b[B_ORIGIN] and not _cs(b, CS_GNSS_FAULT)
        let cont = n[PN_GPS_CTRL] & 2 != 0 and common
        let start = cont and _is_newest_recent(n, n[N_T_GPS_PUSH], 1000000)
        let changed = n[N_GPSS + 3] != n[N_GHGT_SEL]
        n[N_GHGT_SEL] = n[N_GPSS + 3]
        let alt_init = common and
            not _finite(_f(f, F_ORIGIN_ALT)) and
            n[PN_HGT_REF] == HS_GNSS and
            _is_newest_recent(n, n[N_T_GPS_PUSH], 1000000)
        if _cs(b, CS_GPS_HGT) {
            if cont and changed {
                if n[N_HGT_REF] == HS_GNSS and _gnss_hgt_reset_allowed(f, n, b) {
                    b[B_IE + IE_RESET_HGT_GPS] = true
                    _reset_altitude(f, d, n, b, meas, mvar)
                    _be_reset(f, be)
                } else {
                    f[be + BE_STATE] = -_f(f, F_GPOS_ALT) + meas
                }
                _aid_reset_zero(f, n, b, a, 1)
            } elif cont {
                _be_set_max_noise(f, be, _sqrt(mvar))
                _be_set_psd(f, be, _f(f, P_GPS_HGT_BIAS_NSD))
                _be_fuse(f, n, b, be, HS_GNSS, meas - _f(f, F_GPOS_ALT), mvar + _pp(f, 8, 8))
                _fuse_vpos(f, d, n, b, a)
                let failing = _is_timed_out(n, _aid_tlf(n, a), 5000000)
                if _height_reset_required(n) and
                    n[N_HGT_REF] == HS_GNSS and
                    _gnss_hgt_reset_allowed(f, n, b) {
                    b[B_IE + IE_RESET_HGT_GPS] = true
                    _reset_altitude(f, d, n, b, meas, mvar)
                    f[be + BE_STATE] = -_f(f, F_GPOS_ALT) + meas
                    _aid_reset_zero(f, n, b, a, 1)
                    _aid_set_tlf(n, a, n[N_TDELAYED])
                } elif failing {
                    _stop_gps_hgt(n, b)
                    if not _gnss_hgt_reset_allowed(f, n, b) {
                        b[B_CS + CS_GNSS_HGT_FAULT] = true
                        n[N_T_GNSS_HGT_REJ] = n[N_TDELAYED]
                    }
                }
            } else {
                _stop_gps_hgt(n, b)
            }
        } elif alt_init {
            b[B_IE + IE_RESET_HGT_GPS] = true
            _init_altitude_to(f, d, n, b, meas, mvar)
            _be_reset(f, be)
            if start {
                n[N_HGT_REF] = HS_GNSS
                _aid_reset_zero(f, n, b, a, 1)
                _aid_set_tlf(n, a, n[N_TDELAYED])
                b[B_BE_GPS_ACT] = true
                b[B_CS + CS_GPS_HGT] = true
            }
        } elif start {
            var consistent = true
            if _cs(b, CS_GNSS_HGT_FAULT) {
                if _aid_rejected(b, a) { n[N_T_GNSS_HGT_REJ] = n[N_TDELAYED] }
                consistent = _is_timed_out(n, n[N_T_GNSS_HGT_REJ], 5000000)
            }
            if consistent {
                if n[PN_HGT_REF] == HS_GNSS {
                    var fused = false
                    if _lt(_aid_tr(f, a, 0), 1.0) { fused = _fuse_vpos(f, d, n, b, a) }
                    var reset = false
                    if not fused and _gnss_hgt_reset_allowed(f, n, b) {
                        b[B_IE + IE_RESET_HGT_GPS] = true
                        _reset_altitude(f, d, n, b, meas, mvar)
                        _be_reset(f, be)
                        _aid_reset_zero(f, n, b, a, 1)
                        reset = true
                    }
                    if fused or reset {
                        n[N_HGT_REF] = HS_GNSS
                        _aid_set_tlf(n, a, n[N_TDELAYED])
                        b[B_BE_GPS_ACT] = true
                        b[B_CS + CS_GPS_HGT] = true
                        b[B_CS + CS_GNSS_HGT_FAULT] = false
                    }
                } else {
                    f[be + BE_STATE] = -_f(f, F_GPOS_ALT) + meas
                    _aid_set_tlf(n, a, n[N_TDELAYED])
                    b[B_BE_GPS_ACT] = true
                    b[B_CS + CS_GPS_HGT] = true
                    b[B_CS + CS_GNSS_HGT_FAULT] = false
                }
            }
        }
    } elif _cs(b, CS_GPS_HGT) and not _is_newest_recent(n, n[N_T_GPS_PUSH], 1000000) {
        _stop_gps_hgt(n, b)
    }
}

fn _stop_baro_hgt(n: list[int], b: list[bool]) -> void {
    if _cs(b, CS_BARO_HGT) {
        if n[N_HGT_REF] == HS_BARO { n[N_HGT_REF] = HS_UNKNOWN }
        b[B_BE_BARO_ACT] = false
        b[B_CS + CS_BARO_HGT] = false
    }
}

fn _control_baro(f: list[float], d: list[float], n: list[int], b: list[bool], ti: int) -> void {
    let a = A_BARO
    let be = F_BE_BARO
    b[B_FC_AV + FC_BARO] = n[PN_BARO_CTRL] != 0
    _be_predict(f, n, b, be, HS_BARO, _f(f, F_DT_AVG))
    let t_imu = n[N_IMUB + 3 + ti]
    var idx = -1
    if b[B_BUF_BARO] { idx = _rb_pop(n, b, N_BAROB, B_BAROB, t_imu, N_IN + 5) }
    if idx >= 0 {
        let bt = n[N_IN + 5]
        let meas: f32 = f[F_BAROB + idx]
        let breset = b[B_BAROB + 1 + idx]
        let mvar: f32 = _sq(_f(f, P_BARO_NOISE))
        let valid = _finite(meas) and _finite(mvar)
        if valid {
            if n[N_BARO_CNT] == 0 or breset {
                f[F_BARO_LPF] = meas
                n[N_BARO_CNT] = n[N_BARO_CNT] + 1
                b[B_CS + CS_BARO_FAULT] = false
                _stop_baro_hgt(n, b)
            } else {
                let s: f32 = f[F_BARO_LPF]
                let v: f32 = s + _f(f, F_BARO_LPF_A) * (meas - s)
                f[F_BARO_LPF] = v
                n[N_BARO_CNT] = n[N_BARO_CNT] + 1
            }
            if n[N_BARO_CNT] <= n[N_OBS_LEN] {
                f[be + BE_STATE] = -_f(f, F_GPOS_ALT) + _f(f, F_BARO_LPF)
            }
        }
        let bias: f32 = f[be + BE_STATE]
        _vert_pos_aid_status(
            f,
            d,
            n,
            b,
            a,
            bt,
            -(meas - bias),
            mvar + _f(f, be + BE_VAR),
            _max(_f(f, P_BARO_GATE), 1.0)
        )
        let dz: f32 = f[P_GND_EFF_DZ]
        if _cs(b, CS_GND_EFFECT) and _gt(dz, 0.0) {
            let ds: f32 = 0.0
            let de: f32 = ds + dz
            let inn: f32 = _aid_innov(f, a, 0)
            if _lt(inn, -ds) {
                if _le(inn, -de) {
                    let v: f32 = inn + de
                    f[F_AID + AF * a + AF_INNOV] = v
                } else {
                    f[F_AID + AF * a + AF_INNOV] = -ds
                }
            }
        }
        if valid {
            _be_set_max_noise(f, be, _sqrt(mvar))
            _be_set_psd(f, be, _f(f, P_BARO_BIAS_NSD))
            _be_fuse(f, n, b, be, HS_BARO, meas - _f(f, F_GPOS_ALT), mvar + _pp(f, 8, 8))
        }
        let cont = b[B_FC_EN + FC_BARO] and
            b[B_FC_AV + FC_BARO] and
            valid and
            n[N_BARO_CNT] > n[N_OBS_LEN] and
            not _cs(b, CS_BARO_FAULT)
        let start = cont and _is_newest_recent(n, n[N_T_BARO_PUSH], 400000)
        if _cs(b, CS_BARO_HGT) {
            if cont {
                _fuse_vpos(f, d, n, b, a)
                let failing = _is_timed_out(n, _aid_tlf(n, a), 5000000)
                if _height_reset_required(n) and n[N_HGT_REF] == HS_BARO {
                    b[B_IE + IE_RESET_HGT_BARO] = true
                    _reset_altitude(f, d, n, b, _f(f, F_BARO_LPF) - _f(f, be + BE_STATE), mvar)
                    f[be + BE_STATE] = -_f(f, F_GPOS_ALT) + _f(f, F_BARO_LPF)
                    _aid_reset_zero(f, n, b, a, 1)
                    if not _n_vvel_sources(b) > 0 { _reset_vvel_to(f, n, 0.0, 10.0) }
                    _aid_set_tlf(n, a, t_imu)
                } elif failing {
                    _stop_baro_hgt(n, b)
                    if _is_recent(n, n[N_T_HGT_FUSE], 5000000) { b[B_CS + CS_BARO_FAULT] = true }
                }
            } else {
                _stop_baro_hgt(n, b)
            }
        } elif start {
            if n[PN_HGT_REF] == HS_BARO {
                n[N_HGT_REF] = HS_BARO
                b[B_IE + IE_RESET_HGT_BARO] = true
                _init_altitude_to(f, d, n, b, meas, mvar)
                _be_reset(f, be)
                _aid_reset_zero(f, n, b, a, 1)
            } else {
                f[be + BE_STATE] = -_f(f, F_GPOS_ALT) + _f(f, F_BARO_LPF)
            }
            _aid_set_tlf(n, a, t_imu)
            b[B_BE_BARO_ACT] = true
            b[B_CS + CS_BARO_HGT] = true
        }
    } elif _cs(b, CS_BARO_HGT) and not _is_newest_recent(n, n[N_T_BARO_PUSH], 400000) {
        _stop_baro_hgt(n, b)
    }
}

fn _ratio_check(f: list[float], a: int, i: int, lim: f32) -> bool {
    let iv: f32 = _aid_ivar(f, a, i)
    if _lt(iv, FLT_EPS) { return false }
    let r: f32 = _div(_aid_innov(f, a, i), _sqrt(iv))
    return _gt(r, lim)
}

fn _falling_likelihood(f: list[float], b: list[bool]) -> int {
    var lim_p = false
    var min_p = false
    var lim_g = false
    var min_g = false
    if _cs(b, CS_BARO_HGT) {
        lim_p = _ratio_check(f, A_BARO, 0, 3.0)
        min_p = _ratio_check(f, A_BARO, 0, 1.0)
    }
    if _cs(b, CS_GPS_HGT) {
        lim_g = lim_g or _ratio_check(f, A_GHGT, 0, 3.0)
        min_g = min_g or _ratio_check(f, A_GHGT, 0, 1.0)
    }
    if _cs(b, CS_GNSS_VEL) {
        lim_g = lim_g or _ratio_check(f, A_GVEL, 2, 3.0)
        min_g = min_g or _ratio_check(f, A_GVEL, 2, 1.0)
    }
    if lim_p and min_g or lim_g and min_p { return 2 }
    if lim_p or lim_g { return 1 }
    return 0
}

fn _check_vert_accel_health(f: list[float], n: list[int], b: list[bool], ti: int) -> void {
    let likelihood = _falling_likelihood(f, b)
    let inv: f32 = 1.0 / _f(f, F_DT_AVG)
    let limit = int(inv) % 65536
    var warn0 = false
    var warn1 = false
    var warn2 = false
    var crit = false
    for axis in 0..3 {
        let c = n[N_CLIP + axis]
        if b[B_IMUB + 1 + 3 * ti + axis] and c < limit {
            n[N_CLIP + axis] = c + 1
        } elif c > 0 {
            n[N_CLIP + axis] = c - 1
        }
        let w = n[N_CLIP + axis] >= limit // 2
        if axis == 0 { warn0 = w }
        if axis == 1 { warn1 = w }
        if axis == 2 { warn2 = w }
        if n[N_CLIP + axis] >= limit { crit = true }
    }
    b[B_FS + FS_BAD_ACC_CLIP] = warn0 and warn1 and warn2 or crit
    let frequent = warn2 or b[B_FS + FS_BAD_ACC_CLIP]
    let bad = frequent and likelihood == 1 or likelihood == 2
    let t = n[N_IMUB + 3 + ti]
    if bad { n[N_T_BAD_VACC] = t } else { n[N_T_GOOD_VACC] = t }
    if b[B_FS + FS_BAD_ACC_V] {
        b[B_FS + FS_BAD_ACC_V] = _is_recent(n, n[N_T_BAD_VACC], 3000000)
    } else {
        b[B_FS + FS_BAD_ACC_V] = bad
    }
}

fn _control_height(f: list[float], d: list[float], n: list[int], b: list[bool], ti: int) -> void {
    _check_vert_accel_health(f, n, b, ti)
    if _cs(b, CS_IN_AIR) and not _cs(b, CS_FIXED_WING) {
        if b[B_TERR_VALID] or n[N_HGT_REF] == HS_RANGE {
            let hagl: f32 = _f(f, S_TERR) + _f(f, F_GPOS_ALT)
            b[B_CS + CS_GND_EFFECT] = _lt(hagl, _f(f, P_GND_MAX_HGT))
        } elif _cs(b, CS_GND_EFFECT) {
            if _is_timed_out(n, n[N_T_GND_EFFECT], 10000000) { b[B_CS + CS_GND_EFFECT] = false }
        }
    } else {
        b[B_CS + CS_GND_EFFECT] = false
    }
    _control_baro(f, d, n, b, ti)
    _control_gnss_hgt(f, d, n, b)
    b[B_FC_AV + FC_RNG] = n[PN_RNG_CTRL] != 0
    if n[N_HGT_REF] == HS_UNKNOWN {
        let r = n[PN_HGT_REF]
        var l0 = HS_GNSS
        var l1 = HS_BARO
        var l2 = HS_EV
        var l3 = HS_RANGE
        if r == HS_BARO {
            l0 = HS_BARO
            l1 = HS_GNSS
        } elif r == HS_RANGE {
            l0 = HS_RANGE
            l1 = HS_EV
            l2 = HS_BARO
            l3 = HS_GNSS
        } elif r == HS_EV {
            l0 = HS_EV
            l1 = HS_RANGE
            l2 = HS_BARO
            l3 = HS_GNSS
        }
        for k in 0..4 {
            let s = if k == 0 { l0 } elif k == 1 { l1 } elif k == 2 { l2 } else { l3 }
            if s == HS_BARO and _cs(b, CS_BARO_HGT) or
                s == HS_GNSS and _cs(b, CS_GPS_HGT) or
                s == HS_RANGE and _cs(b, CS_RNG_HGT) or
                s == HS_EV and _cs(b, CS_EV_HGT) {
                n[N_HGT_REF] = s
                break
            }
        }
    }
}

fn _control_gravity(f: list[float], d: list[float], n: list[int], b: list[bool], ti: int) -> void {
    let a = A_GRAV
    let o = F_IMUB + 8 * ti
    let dvdt: f32 = f[o + 7]
    let mv = _vsub(_vdiv(_ld3(f, o + 3), dvdt), _ld3(f, S_AB))
    let meas = _vdiv(mv, _vnorm(mv))
    let mvar: f32 = _max(_sq(_f(f, P_GRAV_NOISE)), _sq(0.01))
    let up: f32 = ONE_G * 1.1
    let lo: f32 = ONE_G * 0.9
    let nsq: f32 = _vdot(_ld3(f, F_ACC_LPF), _ld3(f, F_ACC_LPF))
    let good = _gt(nsq, _sq(lo)) and _lt(nsq, _sq(up))
    b[B_CS + CS_GRAVITY] = n[PN_IMU_CTRL] & 4 != 0 and
        (good or _cs(b, CS_AT_REST)) and
        not _horiz_aiding(b) and
        _cs(b, CS_TILT)
    let zero: f32 = 0.0
    let m1: f32 = -1.0
    let innov = _vsub(_qrot_inv(_ldq(f, S_Q), vec3(zero, zero, m1)), meas)
    sym_compute_gravity_xyz_innov_var_and_hx(f, F_ST, F_P, mvar, F_SYM + 250, F_H)
    let ts = n[N_IMUB + 3 + ti]
    let dt: f32 = _aid_dt(n, a, ts)
    let gate: f32 = 0.25
    let m0: float = meas.x
    let m1d: float = meas.y
    let m2: float = meas.z
    let r0 = _aid_update_axis(f, d, n, a, 0, ts, m0, mvar, innov.x, _f(f, F_SYM + 250), gate, dt)
    let r1 = _aid_update_axis(f, d, n, a, 1, ts, m1d, mvar, innov.y, _f(f, F_SYM + 251), gate, dt)
    let r2 = _aid_update_axis(f, d, n, a, 2, ts, m2, mvar, innov.z, _f(f, F_SYM + 252), gate, dt)
    _aid_finish(n, b, a, ts, r0 or r1 or r2)
    var fused0 = false
    var fused1 = false
    var fused2 = false
    _zero24(f, F_SC)
    let clip = b[B_IMUB + 1 + 3 * ti] or b[B_IMUB + 2 + 3 * ti] or b[B_IMUB + 3 + 3 * ti]
    for index in 0..3 {
        if index == 1 {
            sym_compute_gravity_y_innov_var_and_h(
                f,
                F_ST,
                F_P,
                mvar,
                F_AID + AF * a + AF_IVAR + 1,
                F_H
            )
        } elif index == 2 {
            sym_compute_gravity_z_innov_var_and_h(
                f,
                F_ST,
                F_P,
                mvar,
                F_AID + AF * a + AF_IVAR + 2,
                F_H
            )
        }
        if _cs(b, CS_GRAVITY) and not _aid_rejected(b, a) and not clip {
            _kalman_gain(f, n, F_H, _aid_ivar(f, a, index), F_K)
            _accumulate_update(
                f,
                d,
                n,
                b,
                F_K,
                F_H,
                _aid_obsv(f, a, index),
                _aid_innov(f, a, index),
                F_SC
            )
            if index == 0 { fused0 = true }
            if index == 1 { fused1 = true }
            if index == 2 { fused2 = true }
        }
    }
    if fused0 and fused1 and fused2 {
        _apply_correction(f, d, b, F_SC)
        b[B_AID + 2 * a + 1] = true
        _aid_set_tlf(n, a, ts)
    } else {
        b[B_AID + 2 * a + 1] = false
    }
}

fn _init_terrain(f: list[float]) -> void {
    let mr: f32 = f[P_MIN_RNG]
    f[S_TERR] = -_f(f, F_GPOS_ALT) + mr
    _uncorr1(f, 23, _sq(mr))
}

fn _control_terrain(f: list[float], n: list[int], b: list[bool]) -> void {
    if not _cs(b, CS_IN_AIR) {
        f[F_LAST_GND_POSD] = -_f(f, F_GPOS_ALT)
        b[B_CS + CS_RNG_FAULT] = false
    } elif not _csp(b, CS_IN_AIR) {
        _init_terrain(f)
    }
    if not _cs(b, CS_IN_AIR) {
        let none = not _cs(b, CS_RNG_TERRAIN) and
            not _cs(b, CS_OF_TERRAIN) and
            _is_timed_out(n, n[N_T_TERR_FUSE], 1000000)
        if none and n[N_HGT_REF] != HS_RANGE { _init_terrain(f) }
    }
}

fn _zero_velocity_update(
    f: list[float],
    d: list[float],
    n: list[int],
    b: list[bool],
    ti: int
) -> void {
    let t = n[N_IMUB + 3 + ti]
    if n[N_ZVU_T] + 200000 < t {
        let cont = _cs(b, CS_AT_REST) and
            _csp(b, CS_AT_REST) and
            (not _n_vvel_sources(b) > 0 or not _cs(b, CS_TILT))
        if cont {
            let ov: f32 = if _cs(b, CS_TILT) { _sq(0.2) } else { _sq(0.001) }
            _zero24(f, F_SC)
            for i in 0..3 {
                let zero: f32 = 0.0
                let innov: f32 = _f(f, S_VEL + i) - zero
                let iv: f32 = _pp(f, 3 + i, 3 + i) + ov
                _accumulate_direct(f, d, n, b, innov, iv, ov, 3 + i, F_K, F_SC, true)
            }
            _apply_correction(f, d, b, F_SC)
            n[N_ZVU_T] = t
        }
    }
}

fn _zero_gyro_update(f: list[float], d: list[float], n: list[int], b: list[bool], ti: int) -> void {
    if _cs(b, CS_AT_REST) {
        let o = F_IMUB + 8 * ti
        _st3(f, F_ZGU_DA, _vadd(_ld3(f, F_ZGU_DA), _ld3(f, o)))
        let dt: f32 = _f(f, F_ZGU_DT) + _f(f, o + 6)
        f[F_ZGU_DT] = dt
        if _ge(dt, 0.2) {
            let erb = _qrot_inv(_ldq(f, S_Q), _ld3(f, F_EARTH_RATE))
            let gb = _vsub(_vdiv(_ld3(f, F_ZGU_DA), dt), erb)
            let ov: f32 = _sq(_constrain(_f(f, P_GYR_NOISE), 0.0, 1.0))
            _zero24(f, F_SC)
            let gbv = vec3(gb.x, gb.y, gb.z)
            for i in 0..3 {
                let gi: f32 = if i == 0 { gbv.x } elif i == 1 { gbv.y } else { gbv.z }
                let innov: f32 = _f(f, S_GB + i) - gi
                let iv: f32 = _pp(f, 9 + i, 9 + i) + ov
                _accumulate_direct(f, d, n, b, innov, iv, ov, 9 + i, F_K, F_SC, true)
            }
            _apply_correction(f, d, b, F_SC)
            _st3(f, F_ZGU_DA, vec3(0.0, 0.0, 0.0))
            f[F_ZGU_DT] = 0.0
        }
    } elif _csp(b, CS_AT_REST) {
        _st3(f, F_ZGU_DA, vec3(0.0, 0.0, 0.0))
        f[F_ZGU_DT] = 0.0
    }
}

fn _reset_fake_pos(f: list[float], d: list[float], n: list[int], b: list[bool]) -> void {
    d[D_LK] = d[D_GPOS]
    d[D_LK + 1] = d[D_GPOS + 1]
    b[B_IE + IE_RESET_POS_LK] = true
    let lat: float = d[D_LK]
    let lon: float = d[D_LK + 1]
    let nn: f32 = _sq(_f(f, P_NOAID_NOISE))
    _reset_hpos_to(f, d, n, b, lat * RAD2DEG_D, lon * RAD2DEG_D, nn, nn)
    _reset_hvel_zero(f, n, b)
    _aid_set_tlf(n, A_FPOS, n[N_TDELAYED])
}

fn _fake_pos_machine(
    f: list[float],
    d: list[float],
    n: list[int],
    b: list[bool],
    enable: bool,
    status: bool
) -> bool {
    if status {
        if enable {
            _fuse_hpos_core(f, d, n, b, A_FPOS)
            if _is_timed_out(n, _aid_tlf(n, A_FPOS), 400000) { _reset_fake_pos(f, d, n, b) }
            return true
        }
        return false
    }
    if enable {
        _reset_fake_pos(f, d, n, b)
        return true
    }
    return false
}

fn _control_fake_pos(f: list[float], d: list[float], n: list[int], b: list[bool]) -> void {
    let a = A_FPOS
    let ready = not _horiz_aiding(b) and _is_timed_out(n, _aid_tlf(n, a), 200000)
    if ready {
        var ov: f32 = _sq(0.5)
        if _cs(b, CS_IN_AIR) and _cs(b, CS_TILT) {
            ov = _sq(_fmaxf(_f(f, P_NOAID_NOISE), 1.0))
        } elif not _cs(b, CS_IN_AIR) and _cs(b, CS_AT_REST) {
            ov = _sq(0.01)
        }
        let glat: float = d[D_GPOS]
        let glon: float = d[D_GPOS + 1]
        let galt: f32 = f[F_GPOS_ALT]
        let llat: float = d[D_LK]
        let llon: float = d[D_LK + 1]
        let ix: f32 = _lla_sub_n(glat, glon, galt, llat)
        let iy: f32 = _lla_sub_e(glat, glon, galt, llon)
        let ts = n[N_TDELAYED]
        let dt: f32 = _aid_dt(n, a, ts)
        let gate: f32 = 3.0
        let r0 = _aid_update_axis(
            f,
            d,
            n,
            a,
            0,
            ts,
            llat * RAD2DEG_D,
            ov,
            ix,
            _pp(f, 6, 6) + ov,
            gate,
            dt
        )
        let r1 = _aid_update_axis(
            f,
            d,
            n,
            a,
            1,
            ts,
            llon * RAD2DEG_D,
            ov,
            iy,
            _pp(f, 7, 7) + ov,
            gate,
            dt
        )
        _aid_finish(n, b, a, ts, r0 or r1)
        let valid = _cs(b, CS_CONST_POS) or _cs(b, CS_AT_REST)
        let fake = not valid and
            _gt(_tilt_var(f), _sq(3.0 * DEG2RAD_F)) and
            not _cs(b, CS_GRAVITY) and
            b[B_HDR_EXC]
        b[B_CS + CS_FAKE_POS] = _fake_pos_machine(f, d, n, b, fake, _cs(b, CS_FAKE_POS))
        b[B_CS + CS_VALID_FAKE_POS] = _fake_pos_machine(
            f,
            d,
            n,
            b,
            valid,
            _cs(b, CS_VALID_FAKE_POS)
        )
    } elif (_cs(b, CS_FAKE_POS) or _cs(b, CS_VALID_FAKE_POS)) and _horiz_aiding(b) {
        b[B_CS + CS_FAKE_POS] = false
        b[B_CS + CS_VALID_FAKE_POS] = false
    }
}

fn _reset_fake_hgt(f: list[float], d: list[float], n: list[int], b: list[bool]) -> void {
    f[F_LK_ALT] = f[F_GPOS_ALT]
    _reset_vvel_to(f, n, 0.0, 10.0)
    b[B_IE + IE_RESET_POS_LK] = true
    _reset_altitude(f, d, n, b, _f(f, F_LK_ALT), _sq(_f(f, P_NOAID_NOISE)))
    _aid_set_tlf(n, A_FHGT, n[N_TDELAYED])
}

fn _control_fake_hgt(f: list[float], d: list[float], n: list[int], b: list[bool]) -> void {
    let a = A_FHGT
    let ready = not _vert_aiding(b) and _is_timed_out(n, _aid_tlf(n, a), 200000)
    if ready {
        let ov: f32 = _sq(_f(f, P_NOAID_NOISE))
        let gate: f32 = 3.0
        _vert_pos_aid_status(f, d, n, b, a, n[N_TDELAYED], -_f(f, F_LK_ALT), ov, gate)
        let cont = not _vert_aiding(b)
        let start = cont and b[B_VVEL_EXC] and b[B_VPOS_EXC]
        if _cs(b, CS_FAKE_HGT) {
            if cont {
                let hundred: f32 = 100.0
                if _lt(_aid_tr(f, a, 0), _sq(hundred / gate)) {
                    if not _aid_rejected(b, a) {
                        _fuse_direct(
                            f,
                            d,
                            n,
                            b,
                            _aid_innov(f, a, 0),
                            _aid_ivar(f, a, 0),
                            _aid_obsv(f, a, 0),
                            8,
                            true
                        )
                        b[B_AID + 2 * a + 1] = true
                        _aid_set_tlf(n, a, n[N_TDELAYED])
                    }
                }
                if _is_timed_out(n, _aid_tlf(n, a), 400000) { _reset_fake_hgt(f, d, n, b) }
            } else {
                b[B_CS + CS_FAKE_HGT] = false
            }
        } elif start {
            b[B_CS + CS_FAKE_HGT] = true
            _reset_fake_hgt(f, d, n, b)
        }
    } elif _cs(b, CS_FAKE_HGT) and _vert_aiding(b) {
        b[B_CS + CS_FAKE_HGT] = false
    }
}

fn _reset_wind_cov(f: list[float]) -> void { _uncorr2(f, 21, 1.0, 1.0) }

fn _aspd_var(f: list[float]) -> f32 {
    let s: f32 = _constrain(_f(f, P_EAS_NOISE), 0.5, 5.0) * _constrain(_f(f, F_ASPS + 1), 0.9, 10.0)
    return _sq(s)
}

fn _stop_airspeed(f: list[float], b: list[bool]) -> void {
    if _cs(b, CS_FUSE_ASPD) {
        b[B_CS + CS_FUSE_ASPD] = false
        gsf_set_true_airspeed(f, F_GSF, _nan())
    }
}

fn _reset_wind_using_airspeed(f: list[float], n: list[int], b: list[bool]) -> void {
    let r15: f32 = 15.0 * DEG2RAD_F
    let sideslip_var: f32 = r15 * r15
    let yaw: f32 = _euler_yaw(f, F_R)
    let aspd_var: f32 = _aspd_var(f)
    for i in 0..3 { f[F_WSCR + i] = f[F_P + NS * (3 + i) + 3 + i] }
    sym_compute_wind_init_and_cov_from_airspeed(
        f,
        S_VEL,
        yaw,
        _f(f, F_ASPS),
        F_WSCR,
        _pp(f, 2, 2),
        sideslip_var,
        aspd_var,
        S_WIND,
        F_WSCR + 3
    )
    _uncorr2(f, 21, 0.0, 0.0)
    f[F_P + NS * 21 + 21] = f[F_WSCR + 3]
    f[F_P + NS * 21 + 22] = f[F_WSCR + 4]
    f[F_P + NS * 22 + 21] = f[F_WSCR + 5]
    f[F_P + NS * 22 + 22] = f[F_WSCR + 6]
    _aid_reset_zero(f, n, b, A_ASPD, 1)
}

fn _reset_vel_using_airspeed(f: list[float], n: list[int]) -> void {
    let yaw: f32 = _euler_yaw(f, F_R)
    let tas: f32 = f[F_ASPS]
    let vx: f32 = _f(f, S_WIND) + tas * _cosf(yaw)
    let vy: f32 = _f(f, S_WIND + 1) + tas * _sinf(yaw)
    _reset_hvel_to(f, n, vx, vy, _nan(), _nan())
    _aid_set_tlf(n, A_ASPD, n[N_TDELAYED])
}

fn _update_airspeed(f: list[float], d: list[float], n: list[int], b: list[bool]) -> void {
    let r: f32 = _aspd_var(f)
    let tas: f32 = f[F_ASPS]
    sym_compute_airspeed_innov_and_innov_var(f, F_ST, F_P, tas, r, FLT_EPS, F_WSCR, F_WSCR + 1)
    let innov: f32 = f[F_WSCR]
    let iv: f32 = f[F_WSCR + 1]
    _aid_update1(f, d, n, b, A_ASPD, n[N_ASPS], tas, r, innov, iv, _max(_f(f, P_TAS_GATE), 1.0))
}

fn _keep_wind_gain(f: list[float]) -> void {
    for i in 0..21 { f[F_K + i] = 0.0 }
    f[F_K + 23] = 0.0
}

fn _fuse_airspeed(f: list[float], d: list[float], n: list[int], b: list[bool]) -> void {
    let a = A_ASPD
    if _aid_rejected(b, a) { return }
    let wind_only = not _cs(b, CS_WIND_DR)
    let iv: f32 = _aid_ivar(f, a, 0)
    if _lt(iv, _aid_obsv(f, a, 0)) or _lt(iv, FLT_EPS) {
        if wind_only {
            _reset_wind_using_airspeed(f, n, b)
        } else {
            _initialise_covariance(f, b)
            f[S_WIND] = 0.0
            f[S_WIND + 1] = 0.0
        }
        b[B_FS + FS_BAD_ASPD] = true
        return
    }
    b[B_FS + FS_BAD_ASPD] = false
    sym_compute_airspeed_h(f, F_ST, FLT_EPS, F_H)
    _kalman_gain(f, n, F_H, iv, F_K)
    if wind_only { _keep_wind_gain(f) }
    if b[B_SYNTH_ASPD] {
        f[F_K + 21] = 0.0
        f[F_K + 22] = 0.0
    }
    _measurement_update(f, d, n, b, F_K, F_H, _aid_obsv(f, a, 0), _aid_innov(f, a, 0))
    b[B_AID + 2 * a + 1] = true
    _aid_set_tlf(n, a, n[N_TDELAYED])
    if not wind_only { n[N_T_HVEL_FUSE] = n[N_TDELAYED] }
}

fn _control_air_data(f: list[float], d: list[float], n: list[int], b: list[bool], ti: int) -> void {
    let aspd_out = _is_timed_out(n, _aid_tlf(n, A_ASPD), 10000000)
    let beta_out = _is_timed_out(n, _aid_tlf(n, A_BETA), 10000000)
    if _cs(b, CS_FAKE_POS) or aspd_out and beta_out and n[PN_DRAG_CTRL] == 0 {
        b[B_CS + CS_WIND] = false
    }
    if _cs(b, CS_WIND) and b[B_EXT_WIND] { b[B_EXT_WIND] = false }
    if _cs(b, CS_FIXED_WING) {
        if _cs(b, CS_IN_AIR) and not _cs(b, CS_AT_REST) {
            if not _cs(b, CS_FUSE_ASPD) { gsf_set_true_airspeed(f, F_GSF, _f(f, P_GSF_TAS)) }
        } else {
            gsf_set_true_airspeed(f, F_GSF, 0.0)
        }
    }
    b[B_FC_AV + FC_ASPD] = _gt(_f(f, P_ARSP_THR), 0.0)
    if not (b[B_FC_EN + FC_ASPD] and b[B_FC_AV + FC_ASPD]) {
        _stop_airspeed(f, b)
        return
    }
    let t = n[N_IMUB + 3 + ti]
    var popped = false
    if b[B_BUF_ASPD] {
        let i = _rb_pop(n, b, N_ASPB, B_ASPB, t, N_ASPS)
        if i >= 0 {
            f[F_ASPS] = f[F_ASPB + 2 * i]
            f[F_ASPS + 1] = f[F_ASPB + 2 * i + 1]
            popped = true
        }
    }
    if popped {
        _update_airspeed(f, d, n, b)
        let tas: f32 = f[F_ASPS]
        let cont = _cs(b, CS_IN_AIR) and
            (_cs(b, CS_FIXED_WING) or _cs(b, CS_IN_TRANSITION)) and
            not _cs(b, CS_FAKE_POS)
        let significant = _gt(tas, _f(f, P_ARSP_THR))
        let tr: f32 = _aid_tr(f, A_ASPD, 0)
        let consistent = _gt(tr, 0.0) and _lt(tr, 1.0)
        let start = cont and
            significant and
            (consistent or not _cs(b, CS_WIND) or _cs(b, CS_INERTIAL_DR))
        if _cs(b, CS_FUSE_ASPD) {
            if cont {
                if significant { _fuse_airspeed(f, d, n, b) }
                gsf_set_true_airspeed(f, F_GSF, tas)
                if _is_timed_out(n, _aid_tlf(n, A_ASPD), 10000000) { _stop_airspeed(f, b) }
            } else {
                _stop_airspeed(f, b)
            }
        } elif start {
            let vel_reset = b[B_HDR_EXC] or _cs(b, CS_INERTIAL_DR) and not consistent
            let wvar: f32 = _pp(f, 21, 21) + _pp(f, 22, 22)
            let wind_reset = (not _cs(b, CS_WIND) or _gt(wvar, 1.0)) and not b[B_EXT_WIND]
            if vel_reset {
                if wind_reset {
                    _reset_wind_cov(f)
                    f[S_WIND] = 0.0
                    f[S_WIND + 1] = 0.0
                }
                _reset_vel_using_airspeed(f, n)
            } elif wind_reset {
                _reset_wind_using_airspeed(f, n, b)
                _aid_set_tlf(n, A_ASPD, n[N_TDELAYED])
            } else {
                _fuse_airspeed(f, d, n, b)
            }
            if vel_reset or wind_reset or b[B_AID + 2 * A_ASPD + 1] {
                b[B_CS + CS_WIND] = true
                b[B_CS + CS_FUSE_ASPD] = true
            }
        }
    } elif _cs(b, CS_FUSE_ASPD) and not _is_recent(n, n[N_ASPS], 1000000) {
        _stop_airspeed(f, b)
    }
}

fn _fuse_sideslip(f: list[float], d: list[float], n: list[int], b: list[bool]) -> bool {
    let a = A_BETA
    if _aid_rejected(b, a) { return false }
    let wind_only = not _cs(b, CS_WIND_DR)
    let iv: f32 = _aid_ivar(f, a, 0)
    if _lt(iv, _aid_obsv(f, a, 0)) or _lt(iv, FLT_EPS) {
        b[B_FS + FS_BAD_BETA] = true
        if wind_only {
            _reset_wind_cov(f)
        } else {
            _initialise_covariance(f, b)
            f[S_WIND] = 0.0
            f[S_WIND + 1] = 0.0
        }
        return false
    }
    b[B_FS + FS_BAD_BETA] = false
    sym_compute_sideslip_h(f, F_ST, 1e-3, F_H)
    _kalman_gain(f, n, F_H, iv, F_K)
    if wind_only { _keep_wind_gain(f) }
    _measurement_update(f, d, n, b, F_K, F_H, _aid_obsv(f, a, 0), _aid_innov(f, a, 0))
    b[B_AID + 2 * a + 1] = true
    _aid_set_tlf(n, a, n[N_TDELAYED])
    return true
}

fn _control_beta(f: list[float], d: list[float], n: list[int], b: list[bool]) -> void {
    let on = n[PN_FUSE_BETA] != 0 and
        (_cs(b, CS_FIXED_WING) or _cs(b, CS_FUSE_ASPD)) and
        _cs(b, CS_IN_AIR) and
        not _cs(b, CS_FAKE_POS)
    b[B_CS + CS_FUSE_BETA] = on
    if not on or not _is_timed_out(n, _aid_tlf(n, A_BETA), 150000) { return }
    let r: f32 = _max(_sq(_f(f, P_BETA_NOISE)), _sq(0.01))
    sym_compute_sideslip_innov_and_innov_var(f, F_ST, F_P, r, 1e-3, F_WSCR, F_WSCR + 1)
    let innov: f32 = f[F_WSCR]
    let iv: f32 = f[F_WSCR + 1]
    _aid_update1(
        f,
        d,
        n,
        b,
        A_BETA,
        n[N_TDELAYED],
        0.0,
        r,
        innov,
        iv,
        _max(_f(f, P_BETA_GATE), 1.0)
    )
    if _fuse_sideslip(f, d, n, b) {
        b[B_CS + CS_WIND] = true
    } elif not b[B_EXT_WIND] and not _cs(b, CS_WIND) {
        _reset_wind_cov(f)
    }
}

fn _dead_reckoning(f: list[float], n: list[int], b: list[bool]) -> void {
    var idr = true
    if (_cs(b, CS_GNSS_VEL) or _cs(b, CS_EV_VEL)) and _is_recent(n, n[N_T_HVEL_FUSE], 1000000) {
        idr = false
    }
    if (_cs(b, CS_GNSS_POS) or _cs(b, CS_EV_POS) or _cs(b, CS_AUX_GPOS) or _cs(b, CS_RNGBCN)) and
        _is_recent(n, n[N_T_HPOS_FUSE], 1000000) {
        idr = false
    }
    var expected = false
    if _cs(b, CS_FUSE_ASPD) and
        _is_recent(n, _aid_tlf(n, A_ASPD), 1000000) and
        _cs(b, CS_FUSE_BETA) and
        _is_recent(n, _aid_tlf(n, A_BETA), 1000000) {
        b[B_CS + CS_WIND_DR] = idr
        idr = false
    } else {
        b[B_CS + CS_WIND_DR] = false
        if not _cs(b, CS_IN_AIR) and
            _cs(b, CS_FIXED_WING) and
            n[PN_FUSE_BETA] == 1 and
            b[B_FC_EN + FC_ASPD] and
            b[B_FC_AV + FC_ASPD] and
            _is_recent(n, n[N_AID + 2 * A_ASPD], 1000000) {
            expected = true
        }
    }
    if _is_recent(n, n[N_ZVU_T], 1000000) and expected { idr = false }
    if _cs(b, CS_VALID_FAKE_POS) and _is_recent(n, _aid_tlf(n, A_FPOS), 1000000) and expected {
        idr = false
    }
    if idr {
        if _is_timed_out(n, n[N_T_HOR_AID], n[PN_NOAID_TOUT]) { b[B_HDR_EXC] = true }
    } else {
        if n[N_TDELAYED] > 1000000 { n[N_T_HOR_AID] = n[N_TDELAYED] - 1000000 }
        b[B_HDR_EXC] = false
    }
    b[B_CS + CS_INERTIAL_DR] = idr
    if _n_vpos_sources(b) > 0 {
        n[N_T_VPOS_AID] = n[N_T_HGT_FUSE]
        b[B_VPOS_EXC] = false
    } elif _is_timed_out(n, n[N_T_VPOS_AID], n[PN_NOAID_TOUT]) {
        b[B_VPOS_EXC] = true
    }
    if _n_vvel_sources(b) > 0 {
        n[N_T_VVEL_AID] = n[N_T_VVEL_FUSE]
        b[B_VVEL_EXC] = false
    } elif _is_timed_out(n, n[N_T_VVEL_AID], n[PN_NOAID_TOUT]) and b[B_VPOS_EXC] {
        b[B_VVEL_EXC] = true
    }
}

fn _control_fusion_modes(
    f: list[float],
    d: list[float],
    n: list[int],
    b: list[bool],
    ti: int
) -> void {
    for i in 0..52 { b[B_CSP + i] = b[B_CS + i] }
    for i in 0..6 { n[N_RCP + i] = n[N_RC + i] }
    if not _cs(b, CS_TILT) {
        let t3: f32 = 3.0 * DEG2RAD_F
        if _lt(_tilt_var(f), _sq(t3)) { b[B_CS + CS_TILT] = true }
    }
    _control_mag(f, d, n, b, ti)
    b[B_CS + CS_OPT_FLOW] = false
    b[B_CS + CS_OF_TERRAIN] = false
    b[B_FS + FS_BAD_OF_X] = false
    b[B_FS + FS_BAD_OF_X + 1] = false
    _control_gps(f, d, n, b, ti)
    _control_air_data(f, d, n, b, ti)
    _control_beta(f, d, n, b)
    _control_height(f, d, n, b, ti)
    _control_gravity(f, d, n, b, ti)
    _control_terrain(f, n, b)
    _zero_velocity_update(f, d, n, b, ti)
    if n[PN_IMU_CTRL] & 1 != 0 { _zero_gyro_update(f, d, n, b, ti) }
    _control_fake_pos(f, d, n, b)
    _control_fake_hgt(f, d, n, b)
    _dead_reckoning(f, n, b)
    let yaw_aiding = _cs(b, CS_MAG_HDG) or
        _cs(b, CS_MAG_3D) or
        _cs(b, CS_EV_YAW) or
        _cs(b, CS_GNSS_YAW)
    b[B_CS + CS_HDG_OBS] = _ne_aiding(b) and not _cs(b, CS_AT_REST) or yaw_aiding
}

fn _initialise_filter(f: list[float], d: list[float], n: list[int], b: list[bool]) -> bool {
    let acc = _ld3(f, F_ACC_LPF)
    let an: f32 = _vnorm(acc)
    let gn: f32 = _vnorm(_ld3(f, F_GYR_LPF))
    let g: f32 = ONE_G
    if _lt(an, 0.8 * g) or _gt(an, 1.2 * g) or _gt(gn, 15.0 * DEG2RAD_F) { return false }
    let zero: f32 = 0.0
    let m1: f32 = -1.0
    let q = _q_between(acc, vec3(zero, zero, m1))
    _stq(f, S_Q, q)
    _dcm_store(f, F_R, q)
    _initialise_covariance(f, b)
    _op_align(f, d, n)
    return true
}

fn _update(f: list[float], d: list[float], n: list[int], b: list[bool]) -> bool {
    if not b[B_IMU_UPDATED] { return false }
    b[B_IMU_UPDATED] = false
    let ti = n[N_IMUB + 1]
    let o = F_IMUB + 8 * ti
    let dadt: f32 = f[o + 6]
    let dvdt: f32 = f[o + 7]
    if _lt(dvdt, 1e-4) or _lt(dadt, 1e-4) { return false }
    let pus: float = n[PN_PREDICT_US]
    let pusf: f32 = pus
    let fus: f32 = 1e-6 * pusf
    let half: f32 = 0.5
    let two: f32 = 2.0
    let input: f32 = _constrain(half * (dvdt + dadt), half * fus, two * fus)
    let accel = _vdiv(_ld3(f, o + 3), dvdt)
    let gyro = _vdiv(_ld3(f, o), dadt)
    if b[B_FIRST_IMU] {
        _st3(f, F_ACC_LPF, accel)
        _st3(f, F_GYR_LPF, gyro)
        f[F_DT_AVG] = input
        b[B_FIRST_IMU] = false
    } else {
        let aa: f32 = f[F_ACC_LPF_A]
        let sa = _ld3(f, F_ACC_LPF)
        _st3(f, F_ACC_LPF, _vadd(sa, _vmul(_vsub(accel, sa), aa)))
        let ga: f32 = f[F_GYR_LPF_A]
        let sg = _ld3(f, F_GYR_LPF)
        _st3(f, F_GYR_LPF, _vadd(sg, _vmul(_vsub(gyro, sg), ga)))
        let avg: f32 = 0.99 * _f(f, F_DT_AVG) + 0.01 * input
        f[F_DT_AVG] = avg
    }
    if not b[B_FILT_INIT] {
        b[B_FILT_INIT] = _initialise_filter(f, d, n, b)
        if not b[B_FILT_INIT] { return false }
    }
    _imu_bias_inhibit(f, b, n, ti)
    _predict_covariance(f, d, n, b, ti)
    _predict_state(f, d, n, b, ti)
    _control_fusion_modes(f, d, n, b, ti)
    _op_correct(f, d, n, b, n[N_IMUB + 3 + ti])
    return true
}

fn _alpha(dt: f32, tau: f32) -> f32 {
    let den: f32 = tau + dt
    return dt / den
}

#: Construct the estimator in the buffers (PX4's Ekf constructor): call once, set parameters, then `ekf_params_changed`.
@compile
pub fn ekf_construct(f: list[float], d: list[float], n: list[int], b: list[bool]) -> void {
    f[F_DT_AVG] = 0.01
    f[F_GRAVITY] = ONE_G
    d[D_ERLAT] = _dnan()
    for i in 0..9 { f[F_R + i] = 0.0 }
    f[F_R] = 1.0
    f[F_R + 4] = 1.0
    f[F_R + 8] = 1.0
    let a: f32 = _alpha(0.01, 0.09)
    f[F_ACC_LPF_A] = a
    f[F_GYR_LPF_A] = a
    f[F_BARO_LPF_A] = a
    f[F_MHI_LPF_A] = a
    f[F_MAG_LPF_TAU] = 0.09
    f[F_AHL_TAU] = 1.0
    f[F_HRL_TAU] = 10.0
    f[F_WMM_DECL] = _nan()
    f[F_WMM_INCL] = _nan()
    f[F_WMM_STR] = _nan()
    f[F_MAG_INCL] = _nan()
    f[F_MAG_STR] = _nan()
    _stq(f, F_RS_QUAT, _q(1.0, 0.0, 0.0, 0.0))
    f[F_DS_AVG] = 0.005
    n[PN_PREDICT_US] = 10000
    _ds_reset(f, n, b)
    _be_init(f, F_BE_BARO)
    _be_init(f, F_BE_GPS)
    f[F_OP + OP_DTU] = 0.005
    f[F_OP + OP_DTC] = 0.01
    f[F_OP + OP_VTAU] = 0.25
    f[F_OP + OP_PTAU] = 0.25
    f[F_OP + OP_GRAV] = ONE_G
    _rb_alloc(n, b, N_IMUB, B_IMUB, 12)
    _rb_alloc(n, b, N_OPB, B_OPB_FW, 12)
    _rb_alloc(n, b, N_OPVB, B_OPVB_FW, 12)
    n[N_HGT_REF] = HS_UNKNOWN
    b[B_FIRST_IMU] = true
    b[B_GPS_INTERMIT] = true
    b[B_HDR_EXC] = true
    b[B_VPOS_EXC] = true
    b[B_VVEL_EXC] = true
    gsf_init(f, F_GSF)
    _reset(f, d, n, b)
}

#: Apply PX4's parameter limits after the parameter slots changed (Ekf::updateParameters).
@compile
pub fn ekf_params_changed(f: list[float]) -> void {
    _update_parameters(f)
}

#: Feed one IMU sample: time `n[N_IN + 6]`, delta angle and delta velocity in `f[F_IN + 16:F_IN + 22]`,
#: their integration periods in `f[F_IN + 22]` and `f[F_IN + 23]`, clipping flags in `b[B_IN + 4:B_IN + 7]`.
@compile
pub fn ekf_set_imu(f: list[float], d: list[float], n: list[int], b: list[bool]) -> void {
    let o = F_IN + 16
    _set_imu(
        f,
        d,
        n,
        b,
        n[N_IN + 6],
        _ld3(f, o),
        _ld3(f, o + 3),
        _f(f, o + 6),
        _f(f, o + 7),
        b[B_IN + 4],
        b[B_IN + 5],
        b[B_IN + 6]
    )
}

#: Feed one magnetometer sample: time `n[N_IN + 6]`, field (Gauss) in `f[F_IN + 16:F_IN + 19]`, reset flag `b[B_IN + 4]`.
@compile
pub fn ekf_set_mag(f: list[float], d: list[float], n: list[int], b: list[bool]) -> void {
    _set_mag(f, n, b, n[N_IN + 6], _ld3(f, F_IN + 16), b[B_IN + 4])
}

#: Feed one barometer sample: time `n[N_IN + 6]`, altitude in `f[F_IN + 16]`, reset flag `b[B_IN + 4]`.
@compile
pub fn ekf_set_baro(f: list[float], d: list[float], n: list[int], b: list[bool]) -> void {
    _set_baro(f, n, b, n[N_IN + 6], _f(f, F_IN + 16), b[B_IN + 4])
}

#: Feed one GNSS sample from the input slots (`F_IN`, `D_IN`, `N_IN`, `B_IN`; time in `n[N_IN + 6]`).
@compile
pub fn ekf_set_gps(f: list[float], d: list[float], n: list[int], b: list[bool]) -> void {
    _set_gps(f, d, n, b, n[N_IN + 6])
}

#: Feed one airspeed sample (Ekf::setAirspeedData): time `n[N_IN + 6]`, true airspeed (m/s) in `f[F_IN + 16]` and the
#: EAS to TAS factor in `f[F_IN + 17]`.
@compile
pub fn ekf_set_airspeed(f: list[float], d: list[float], n: list[int], b: list[bool]) -> void {
    _set_airspeed(f, n, b, n[N_IN + 6], _f(f, F_IN + 16), _f(f, F_IN + 17))
}

#: Set whether the vehicle flies as a fixed wing (Ekf::set_is_fixed_wing).
@compile
pub fn ekf_set_fixed_wing(
    f: list[float],
    d: list[float],
    n: list[int],
    b: list[bool],
    fixed_wing: bool
) -> void {
    b[B_CS + CS_FIXED_WING] = fixed_wing
}

#: Set whether a VTOL is in transition (Ekf::set_in_transition).
@compile
pub fn ekf_set_in_transition(
    f: list[float],
    d: list[float],
    n: list[int],
    b: list[bool],
    in_transition: bool
) -> void {
    b[B_CS + CS_IN_TRANSITION] = in_transition
}

#: Mark airspeed samples as synthetic, so their fusion leaves the wind alone (Ekf::setSyntheticAirspeed).
@compile
pub fn ekf_set_synthetic_airspeed(
    f: list[float],
    d: list[float],
    n: list[int],
    b: list[bool],
    synthetic: bool
) -> void {
    b[B_SYNTH_ASPD] = synthetic
}

#: Set the landed state (Ekf::set_in_air_status).
@compile
pub fn ekf_set_in_air(
    f: list[float],
    d: list[float],
    n: list[int],
    b: list[bool],
    in_air: bool
) -> void {
    if not in_air {
        n[N_T_ON_GROUND] = n[N_TDELAYED]
    } else {
        n[N_T_IN_AIR] = n[N_TDELAYED]
    }
    b[B_CS + CS_IN_AIR] = in_air
}

#: Set the at-rest state (Ekf::set_vehicle_at_rest).
@compile
pub fn ekf_set_at_rest(
    f: list[float],
    d: list[float],
    n: list[int],
    b: list[bool],
    at_rest: bool
) -> void {
    b[B_CS + CS_AT_REST] = at_rest
}

#: Mark ground effect as active now (Ekf::set_gnd_effect).
@compile
pub fn ekf_set_gnd_effect(f: list[float], d: list[float], n: list[int], b: list[bool]) -> void {
    b[B_CS + CS_GND_EFFECT] = true
    n[N_T_GND_EFFECT] = n[N_TDELAYED]
}

#: Set the armed state (Ekf::set_armed_status).
@compile
pub fn ekf_set_armed(
    f: list[float],
    d: list[float],
    n: list[int],
    b: list[bool],
    armed: bool
) -> void {
    b[B_CS + CS_ARMED] = armed
}

#: Run one filter update at the delayed horizon if a downsampled IMU sample is ready (Ekf::update).
@compile
pub fn ekf_update(f: list[float], d: list[float], n: list[int], b: list[bool]) -> bool {
    return _update(f, d, n, b)
}

#: Output predictor state at the IMU time: quaternion (w first), velocity NED, then latitude and longitude
#: (degrees) in `d[D_IN + 4:D_IN + 6]` and altitude in `f[F_IN + 24]`; the four floats go to `f[F_IN + 25:]`.
@compile
pub fn ekf_output(f: list[float], d: list[float], n: list[int], b: list[bool]) -> void {
    let o = F_OP
    for k in 0..4 { f[F_IN + 25 + k] = f[o + OP_NEW + k] }
    let v = _vsub(_ld3(f, o + OP_NEW + 4), _ld3(f, o + OP_VREL))
    _st3(f, F_IN + 25 + 4, v)
    let poe = _mv(f, o + OP_RNOW, _ld3(f, o + OP_IMUPOS))
    let p = _vsub(_ld3(f, o + OP_NEW + 7), poe)
    d[D_IN + 4] = d[D_OPREF]
    d[D_IN + 5] = d[D_OPREF + 1]
    f[F_IN + 24] = f[o + OP_REFALT]
    _lla_add(d, f, D_IN + 4, F_IN + 24, p.x, p.y, p.z)
    let la: float = d[D_IN + 4]
    let lo: float = d[D_IN + 5]
    d[D_IN + 4] = la * RAD2DEG_D
    d[D_IN + 5] = lo * RAD2DEG_D
}

#: Slots of the `ekf_report` buffer: what EKF2.cpp's publishers read from the filter.
pub const R_Q: int = 0
pub const R_VEL: int = 4
pub const R_POS: int = 7
pub const R_LAT: int = 10
pub const R_LON: int = 11
pub const R_ALT: int = 12
pub const R_ACC: int = 13
pub const R_ZDERIV: int = 16
pub const R_HEADING: int = 17
pub const R_DHEADING: int = 18
pub const R_EPH: int = 19
pub const R_EPV: int = 20
pub const R_EVH: int = 21
pub const R_EVV: int = 22
pub const R_DXY: int = 23
pub const R_DZ: int = 25
pub const R_DVXY: int = 26
pub const R_DVZ: int = 28
pub const R_RC: int = 29
pub const R_XY_VALID: int = 35
pub const R_Z_VALID: int = 36
pub const R_VZ_VALID: int = 37
pub const R_HDG_GOOD: int = 38
pub const R_ORIGIN: int = 39
pub const R_REF_LAT: int = 40
pub const R_REF_LON: int = 41
pub const R_REF_ALT: int = 42
pub const R_GLOBAL_XY: int = 43
pub const R_GLOBAL_Z: int = 44
pub const R_DEAD_RECKON: int = 45
pub const R_DIST_BOTTOM: int = 46
pub const R_GEPH: int = 47
pub const R_GEPV: int = 48
pub const R_HDG_VAR: int = 49
pub const R_SIZE: int = 56

fn _b2f(v: bool) -> float { return if v { 1.0 } else { 0.0 } }

#: The output predictor's state and the filter's validity, accuracy and reset information as EKF2.cpp's
#: `PublishLocalPosition`, `PublishGlobalPosition` and `PublishAttitude` read it, into `r` (`R_*` slots).
#: Resets the velocity derivative accumulation, as `PublishLocalPosition` does.
@compile
pub fn ekf_report(
    f: list[float],
    d: list[float],
    n: list[int],
    b: list[bool],
    r: list[float]
) -> void {
    ekf_output(f, d, n, b)
    let o = F_OP
    for k in 0..7 { r[R_Q + k] = f[F_IN + 25 + k] }
    let lat: float = d[D_IN + 4]
    let lon: float = d[D_IN + 5]
    let alt: f32 = f[F_IN + 24]
    r[R_LAT] = lat
    r[R_LON] = lon
    r[R_ALT] = alt
    r[R_POS] = _local_x(d, b, lat, lon)
    r[R_POS + 1] = _local_y(d, b, lat, lon)
    let oalt: f32 = f[F_ORIGIN_ALT]
    var oalt0: f32 = 0.0
    if _finite(oalt) { oalt0 = oalt }
    let pd: f32 = -(alt - oalt0)
    r[R_POS + 2] = pd
    let dvdt: f32 = f[o + OP_DVDT]
    if dvdt > FLT_EPS {
        let a = _vdiv(_ld3(f, o + OP_DVSUM), dvdt)
        r[R_ACC] = a.x
        r[R_ACC + 1] = a.y
        r[R_ACC + 2] = a.z
    } else {
        r[R_ACC] = 0.0
        r[R_ACC + 1] = 0.0
        r[R_ACC + 2] = 0.0
    }
    for i in 0..3 { f[o + OP_DVSUM + i] = 0.0 }
    f[o + OP_DVDT] = 0.0
    let vrz: f32 = f[o + OP_VREL + 2]
    let vvn: f32 = f[o + OP_VNEW]
    r[R_ZDERIV] = vvn - vrz
    _dcm_store(f, F_T9, _ldq(f, o + OP_NEW))
    r[R_HEADING] = _euler_psi(f, F_T9)
    _dcm_store(f, F_T9, _ldq(f, F_RS_QUAT))
    r[R_DHEADING] = _euler_psi(f, F_T9)
    let pp = F_P + 6 * NS + 6
    var heph: f32 = _sqrt(_f(f, pp) + _f(f, pp + NS + 1))
    let hdx: f32 = f[F_AID + A_GPOS * AF + AF_INNOV]
    let hdy: f32 = f[F_AID + A_GPOS * AF + AF_INNOV + 1]
    let gpos_innov: f32 = _sqrt(hdx * hdx + hdy * hdy)
    let vdx: f32 = f[F_AID + A_GVEL * AF + AF_INNOV]
    let vdy: f32 = f[F_AID + A_GVEL * AF + AF_INNOV + 1]
    let gvel_innov: f32 = _sqrt(vdx * vdx + vdy * vdy)
    if b[B_HDR_EXC] and _cs(b, CS_GNSS_POS) { heph = _max(heph, gpos_innov) }
    r[R_EPH] = heph
    r[R_EPV] = _sqrt(_f(f, pp + 2 * NS + 2))
    let pv = F_P + 3 * NS + 3
    var hevh: f32 = _sqrt(_f(f, pv) + _f(f, pv + NS + 1))
    if b[B_HDR_EXC] {
        var cons: f32 = 0.0
        if _cs(b, CS_GNSS_POS) { cons = _max(cons, gpos_innov) }
        if _cs(b, CS_GNSS_VEL) { cons = _max(cons, gvel_innov) }
        hevh = _max(hevh, cons)
    }
    r[R_EVH] = hevh
    r[R_EVV] = _sqrt(_f(f, pv + 2 * NS + 2))
    r[R_GEPH] = r[R_EPH]
    r[R_GEPV] = r[R_EPV]
    r[R_DXY] = f[F_RS_POSNE]
    r[R_DXY + 1] = f[F_RS_POSNE + 1]
    r[R_DZ] = f[F_RS_POSD]
    r[R_DVXY] = f[F_RS_VELNE]
    r[R_DVXY + 1] = f[F_RS_VELNE + 1]
    r[R_DVZ] = f[F_RS_VELD]
    for k in 0..6 { r[R_RC + k] = float(n[N_RC + k]) }
    let xy_valid = not b[B_HDR_EXC]
    let z_valid = not b[B_VPOS_EXC]
    let vz_valid = not b[B_VVEL_EXC]
    r[R_XY_VALID] = _b2f(xy_valid)
    r[R_Z_VALID] = _b2f(z_valid or vz_valid)
    r[R_VZ_VALID] = _b2f(vz_valid or z_valid)
    let using_mag = _cs(b, CS_MAG_3D) or _cs(b, CS_MAG_HDG)
    let mag_done = using_mag and
        _cs(b, CS_MAG_ALIGNED) and
        n[N_TDELAYED] - n[N_FLT_MAG_ALIGN] > 1000000
    r[R_HDG_GOOD] = _b2f(_cs(b, CS_YAW) and (mag_done or not using_mag))
    r[R_ORIGIN] = _b2f(b[B_ORIGIN])
    r[R_REF_LAT] = d[D_ORIGIN] * RAD2DEG_D
    r[R_REF_LON] = d[D_ORIGIN + 1] * RAD2DEG_D
    r[R_REF_ALT] = oalt
    r[R_GLOBAL_XY] = _b2f(b[B_ORIGIN] and xy_valid)
    r[R_GLOBAL_Z] = _b2f(oalt == oalt and z_valid)
    r[R_DEAD_RECKON] = _b2f(_cs(b, CS_INERTIAL_DR) or _cs(b, CS_WIND_DR))
    let terr: f32 = f[F_ST + S_TERR]
    r[R_DIST_BOTTOM] = _max(terr + _f(f, F_GPOS_ALT), 0.0)
    r[R_HDG_VAR] = _f(f, F_P + 2 * NS + 2)
}

pub const ST_HDG: int = 0
pub const ST_VEL_XY: int = 1
pub const ST_VEL_Z: int = 2
pub const ST_POS_XY: int = 3
pub const ST_HGT: int = 4
pub const ST_GB_VAR: int = 5
pub const ST_AB_VAR: int = 8
pub const ST_TAS: int = 11
pub const ST_BETA: int = 12
pub const ST_SIZE: int = 13

fn _ratio_out(tr: f32) -> f32 {
    if _finite(tr) and tr >= 0.0 { return _sqrt(tr) }
    return _nan()
}

fn _trf(f: list[float], a: int, i: int) -> f32 { return _fabsf(_f(f, F_AID + AF * a + AF_TRF + i)) }

#: What EKF2.cpp `PublishStatus` and `PublishSensorBias` read for the commander checks, into `out` (`ST_*` slots):
#: the innovation test ratios of `Ekf::getHeadingInnovationTestRatio`, horizontal and vertical velocity, horizontal
#: position and vertical position (NaN without a fused source), the gyro and accel bias variances, then the airspeed
#: and synthetic sideslip test ratios (`getAirspeedInnovationTestRatio`, NaN unless that fusion is active).
@compile
pub fn ekf_status_report(f: list[float], b: list[bool], out: list[float]) -> void {
    var hdg: f32 = -1.0
    if _cs(b, CS_MAG_HDG) or _cs(b, CS_MAG_3D) {
        for i in 0..3 { hdg = _max(hdg, _trf(f, A_MAG, i)) }
    }
    out[ST_HDG] = _ratio_out(hdg)
    var vxy: f32 = -1.0
    var vz: f32 = -1.0
    if _cs(b, CS_GNSS_VEL) {
        for i in 0..2 { vxy = _max(vxy, _trf(f, A_GVEL, i)) }
        vz = _max(vz, _trf(f, A_GVEL, 2))
    }
    out[ST_VEL_XY] = _ratio_out(vxy)
    out[ST_VEL_Z] = _ratio_out(vz)
    var pxy: f32 = -1.0
    if _cs(b, CS_GNSS_POS) {
        for i in 0..2 { pxy = _max(pxy, _trf(f, A_GPOS, i)) }
    }
    out[ST_POS_XY] = _ratio_out(pxy)
    var hsum: f32 = 0.0
    var hn = 0
    if _cs(b, CS_BARO_HGT) {
        hsum += _sqrt(_trf(f, A_BARO, 0))
        hn += 1
    }
    if _cs(b, CS_GPS_HGT) {
        hsum += _sqrt(_trf(f, A_GHGT, 0))
        hn += 1
    }
    if hn > 0 {
        let flt_min: f32 = 1.1754943508222875e-38
        let cnt: f32 = float(hn)
        out[ST_HGT] = _max(hsum / cnt, flt_min)
    } else {
        out[ST_HGT] = _nan()
    }
    for k in 0..3 {
        out[ST_GB_VAR + k] = f[F_P + (9 + k) * (NS + 1)]
        out[ST_AB_VAR + k] = f[F_P + (12 + k) * (NS + 1)]
    }
    out[ST_TAS] = if _cs(b, CS_FUSE_ASPD) { _sqrt(_trf(f, A_ASPD, 0)) } else { _nan() }
    out[ST_BETA] = if _cs(b, CS_FUSE_BETA) { _sqrt(_trf(f, A_BETA, 0)) } else { _nan() }
}

#: Slots of the `ekf_aid_report` buffer: an `estimator_aid_source1d` message (timestamps in microseconds, flags 0 or 1).
pub const AR_TS: int = 0
pub const AR_OBS: int = 1
pub const AR_OBS_VAR: int = 2
pub const AR_INNOV: int = 3
pub const AR_INNOV_F: int = 4
pub const AR_IVAR: int = 5
pub const AR_TR: int = 6
pub const AR_TR_F: int = 7
pub const AR_REJECTED: int = 8
pub const AR_FUSED: int = 9
pub const AR_TLF: int = 10
pub const AR_SIZE: int = 11

#: The status of one-dimensional aid source `a` (`A_ASPD`, `A_BETA`) as EKF2.cpp publishes it, into `out`.
@compile
pub fn ekf_aid_report(
    f: list[float],
    d: list[float],
    n: list[int],
    b: list[bool],
    a: int,
    out: list[float]
) -> void {
    let o = F_AID + AF * a
    let ts: float = n[N_AID + 2 * a]
    let tlf: float = n[N_AID + 2 * a + 1]
    out[AR_TS] = ts
    out[AR_OBS] = d[D_AID + 3 * a]
    out[AR_OBS_VAR] = f[o + AF_OBSV]
    out[AR_INNOV] = f[o + AF_INNOV]
    out[AR_INNOV_F] = f[o + AF_INNOVF]
    out[AR_IVAR] = f[o + AF_IVAR]
    out[AR_TR] = f[o + AF_TR]
    out[AR_TR_F] = f[o + AF_TRF]
    out[AR_REJECTED] = _b2f(b[B_AID + 2 * a])
    out[AR_FUSED] = _b2f(b[B_AID + 2 * a + 1])
    out[AR_TLF] = tlf
}

#: Recorded input calls stored after the state in `d` (14 values per record from `D_SIZE`) and `n` (10 per record
#: from `N_SIZE`): kind (1 IMU, 2 mag, 3 baro, 4 GNSS, 5 in air, 6 at rest, 7 update, 8 airspeed, 9 fixed wing,
#: 10 in transition), time, three ints, four flags.
pub const TAPE_D: int = 14
pub const TAPE_N: int = 10

#: Replay the `count` recorded calls at the end of `d` and `n` (see `TAPE_D`); returns the number of updates that ran.
@compile
pub fn ekf_run_tape(
    f: list[float],
    d: list[float],
    n: list[int],
    b: list[bool],
    count: int
) -> int {
    var ran = 0
    for k in 0..count {
        let ni = N_SIZE + TAPE_N * k
        let di = D_SIZE + TAPE_D * k
        let kind = n[ni]
        let t = n[ni + 1]
        if kind == 1 {
            let da = vec3(_f(d, di), _f(d, di + 1), _f(d, di + 2))
            let dv = vec3(_f(d, di + 3), _f(d, di + 4), _f(d, di + 5))
            _set_imu(
                f,
                d,
                n,
                b,
                t,
                da,
                dv,
                _f(d, di + 6),
                _f(d, di + 7),
                n[ni + 5] != 0,
                n[ni + 6] != 0,
                n[ni + 7] != 0
            )
        } elif kind == 2 {
            _set_mag(f, n, b, t, vec3(_f(d, di), _f(d, di + 1), _f(d, di + 2)), n[ni + 5] != 0)
        } elif kind == 3 {
            _set_baro(f, n, b, t, _f(d, di), n[ni + 5] != 0)
        } elif kind == 4 {
            for j in 0..12 { f[F_IN + j] = d[di + j] }
            d[D_IN] = d[di + 12]
            d[D_IN + 1] = d[di + 13]
            for j in 0..3 { n[N_IN + j] = n[ni + 2 + j] }
            for j in 0..4 { b[B_IN + j] = n[ni + 5 + j] != 0 }
            _set_gps(f, d, n, b, t)
        } elif kind == 5 {
            if n[ni + 5] == 0 {
                n[N_T_ON_GROUND] = n[N_TDELAYED]
            } else {
                n[N_T_IN_AIR] = n[N_TDELAYED]
            }
            b[B_CS + CS_IN_AIR] = n[ni + 5] != 0
        } elif kind == 6 {
            b[B_CS + CS_AT_REST] = n[ni + 5] != 0
        } elif kind == 8 {
            _set_airspeed(f, n, b, t, _f(d, di), _f(d, di + 1))
        } elif kind == 9 {
            b[B_CS + CS_FIXED_WING] = n[ni + 5] != 0
        } elif kind == 10 {
            b[B_CS + CS_IN_TRANSITION] = n[ni + 5] != 0
        } elif kind == 7 {
            if _update(f, d, n, b) { ran += 1 }
        }
    }
    return ran
}

#: Per-model block stride and offsets within a model block: AHRS quaternion (w first), AHRS gyro bias,
#: EKF state (vel N, vel E, yaw), EKF covariance (3x3 row-major), NIS, inverse innovation determinant,
#: velocity innovation and model weight.
pub const GSF_MODEL: int = 24
pub const GSF_Q: int = 0
pub const GSF_GB: int = 4
pub const GSF_X: int = 7
pub const GSF_P: int = 10
pub const GSF_NIS: int = 19
pub const GSF_SDET: int = 20
pub const GSF_INNOV: int = 21
pub const GSF_W: int = 23
#: Global slots after the five model blocks: filtered AHRS specific force, composite yaw and variance,
#: time since the last velocity fusion, true airspeed, tilt-aligned and fusion-started flags (0 or 1),
#: then two 3x3 scratch matrices.
pub const GSF_ACCEL: int = 120
pub const GSF_YAW: int = 123
pub const GSF_YAW_VAR: int = 124
pub const GSF_TSINCE: int = 125
pub const GSF_TAS: int = 126
pub const GSF_ALIGNED: int = 127
pub const GSF_STARTED: int = 128
pub const GSF_R: int = 129
pub const GSF_R2: int = 138
#: Floats the estimator needs in `f`.
pub const GSF_F_SIZE: int = 147

fn _gsf_expf(x: f32) -> f32 {
    if x != x { return x }
    let d: float = x
    let r: f32 = exp(d)
    return r
}

fn _gsf_floorf(x: f32) -> f32 {
    if not _finite(x) { return x }
    let d: float = x
    let r: f32 = floor(d)
    return r
}

fn _gsf_wrap_pi(x: f32) -> f32 {
    let high: f32 = 3.1415927410125732
    let low: f32 = -high
    if _le(low, x) and _lt(x, high) { return x }
    let range: f32 = high - low
    let inv: f32 = 1.0 / range
    let wraps: f32 = _gsf_floorf((x - low) * inv)
    return x - range * wraps
}

fn _gsf_tf_min(x: f32, y: f32) -> f32 {
    if x != x or y != y {
        if x != x and y == y { return y }
        return x
    }
    return if x < y { x } else { y }
}

fn _gsf_tf_max(x: f32, y: f32) -> f32 {
    if x != x or y != y {
        if x != x and y == y { return y }
        return x
    }
    return if x > y { x } else { y }
}

fn _gsf_tf_constrain(x: f32, lo: f32, hi: f32) -> f32 {
    if x != x { return x }
    return _gsf_tf_max(lo, _gsf_tf_min(hi, x))
}

fn _gsf_norm3(x: f32, y: f32, z: f32) -> f32 {
    let s: f32 = 0.0
    let t: f32 = s + x * x + y * y + z * z
    return _sqrt(t)
}

fn _gsf_qnormalize(f: list[float], o: int) -> void {
    let a: f32 = f[o]
    let b: f32 = f[o + 1]
    let c: f32 = f[o + 2]
    let d: f32 = f[o + 3]
    let s: f32 = 0.0
    let n: f32 = _sqrt(s + a * a + b * b + c * c + d * d)
    let k: f32 = _div(1.0, n)
    f[o] = a * k
    f[o + 1] = b * k
    f[o + 2] = c * k
    f[o + 3] = d * k
}

fn _gsf_qmul(
    f: list[float],
    o: int,
    q0: f32,
    q1: f32,
    q2: f32,
    q3: f32,
    p0: f32,
    p1: f32,
    p2: f32,
    p3: f32
) -> void {
    let w: f32 = q0 * p0 - q1 * p1 - q2 * p2 - q3 * p3
    let x: f32 = q1 * p0 + q0 * p1 - q3 * p2 + q2 * p3
    let y: f32 = q2 * p0 + q3 * p1 + q0 * p2 - q1 * p3
    let z: f32 = q3 * p0 - q2 * p1 + q1 * p2 + q0 * p3
    f[o] = w
    f[o + 1] = x
    f[o + 2] = y
    f[o + 3] = z
}

fn _gsf_dcm(f: list[float], qo: int, r: int) -> void {
    let a: f32 = f[qo]
    let b: f32 = f[qo + 1]
    let c: f32 = f[qo + 2]
    let d: f32 = f[qo + 3]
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
    f[r] = one - two * (cc + dd)
    f[r + 1] = two * (bc - ad)
    f[r + 2] = two * (ac + bd)
    f[r + 3] = two * (bc + ad)
    f[r + 4] = one - two * (bb + dd)
    f[r + 5] = two * (cd - ab)
    f[r + 6] = two * (bd - ac)
    f[r + 7] = two * (ab + cd)
    f[r + 8] = one - two * (bb + cc)
}

fn _gsf_quat_from_dcm(f: list[float], r: int, qo: int) -> void {
    let r00: f32 = f[r]
    let r01: f32 = f[r + 1]
    let r02: f32 = f[r + 2]
    let r10: f32 = f[r + 3]
    let r11: f32 = f[r + 4]
    let r12: f32 = f[r + 5]
    let r20: f32 = f[r + 6]
    let r21: f32 = f[r + 7]
    let r22: f32 = f[r + 8]
    let s: f32 = 0.0
    var t: f32 = s + r00 + r11 + r22
    let one: f32 = 1.0
    let half: f32 = 0.5
    if _gt(t, 0.0) {
        t = _sqrt(one + t)
        f[qo] = half * t
        t = half / t
        f[qo + 1] = (r21 - r12) * t
        f[qo + 2] = (r02 - r20) * t
        f[qo + 3] = (r10 - r01) * t
    } elif _gt(r00, r11) and _gt(r00, r22) {
        t = _sqrt(one + r00 - r11 - r22)
        f[qo + 1] = half * t
        t = half / t
        f[qo] = (r21 - r12) * t
        f[qo + 2] = (r10 + r01) * t
        f[qo + 3] = (r02 + r20) * t
    } elif _gt(r11, r22) {
        t = _sqrt(one - r00 + r11 - r22)
        f[qo + 2] = half * t
        t = half / t
        f[qo] = (r02 - r20) * t
        f[qo + 1] = (r10 + r01) * t
        f[qo + 3] = (r21 + r12) * t
    } else {
        t = _sqrt(one - r00 - r11 + r22)
        f[qo + 3] = half * t
        t = half / t
        f[qo] = (r10 - r01) * t
        f[qo + 1] = (r02 + r20) * t
        f[qo + 2] = (r21 + r12) * t
    }
}

fn _gsf_use321(f: list[float], r: int) -> bool {
    let r20: f32 = f[r + 6]
    let r21: f32 = f[r + 7]
    return _lt(_fabsf(r20), _fabsf(r21))
}

fn _gsf_euler_yaw(f: list[float], r: int) -> f32 {
    if _gsf_use321(f, r) {
        let r10: f32 = f[r + 3]
        let r00: f32 = f[r]
        return _atan2f(r10, r00)
    }
    let r01: f32 = f[r + 1]
    let r11: f32 = f[r + 4]
    return _atan2f(-r01, r11)
}

fn _gsf_update_yaw(f: list[float], r: int, yaw: f32, o: int) -> void {
    let r00: f32 = f[r]
    let r02: f32 = f[r + 2]
    let r10: f32 = f[r + 3]
    let r12: f32 = f[r + 5]
    let r20: f32 = f[r + 6]
    let r21: f32 = f[r + 7]
    let r22: f32 = f[r + 8]
    if _gsf_use321(f, r) {
        let theta: f32 = _asinf(-r20)
        var phi: f32 = 0.0
        let half_pi: f32 = 1.5707963705062866
        let tol: f32 = 1.0e-3
        if _lt(_fabsf(theta - half_pi), tol) {
            phi = 0.0
        } elif _lt(_fabsf(theta + half_pi), tol) {
            phi = 0.0
        } else {
            phi = _atan2f(r21, r22)
        }
        let psi: f32 = yaw
        let cos_phi: f32 = _cosf(phi)
        let sin_phi: f32 = _sinf(phi)
        let cos_the: f32 = _cosf(theta)
        let sin_the: f32 = _sinf(theta)
        let cos_psi: f32 = _cosf(psi)
        let sin_psi: f32 = _sinf(psi)
        f[o] = cos_the * cos_psi
        f[o + 1] = -cos_phi * sin_psi + sin_phi * sin_the * cos_psi
        f[o + 2] = sin_phi * sin_psi + cos_phi * sin_the * cos_psi
        f[o + 3] = cos_the * sin_psi
        f[o + 4] = cos_phi * cos_psi + sin_phi * sin_the * sin_psi
        f[o + 5] = -sin_phi * cos_psi + cos_phi * sin_the * sin_psi
        f[o + 6] = -sin_the
        f[o + 7] = sin_phi * cos_the
        f[o + 8] = cos_phi * cos_the
        return
    }
    let roll: f32 = _asinf(r21)
    let pitch: f32 = _atan2f(-r20, r22)
    let c2: f32 = _cosf(pitch)
    let s2: f32 = _sinf(pitch)
    let s1: f32 = _sinf(roll)
    let c1: f32 = _cosf(roll)
    let s0: f32 = _sinf(yaw)
    let c0: f32 = _cosf(yaw)
    f[o] = c0 * c2 - s0 * s1 * s2
    f[o + 4] = c0 * c1
    f[o + 8] = c2 * c1
    f[o + 1] = -c1 * s0
    f[o + 2] = s2 * c0 + c2 * s1 * s0
    f[o + 3] = c2 * s0 + s2 * s1 * c0
    f[o + 5] = s0 * s2 - s1 * c0 * c2
    f[o + 6] = -s2 * c1
    f[o + 7] = s1
}

fn _gsf_accel_gain(f: list[float], g: int) -> f32 {
    let one_g: f32 = 9.806650161743164
    var attenuation: f32 = 2.0
    let tas: f32 = f[g + GSF_TAS]
    let centripetal = _finite(tas) and _gt(tas, FLT_EPS)
    let ax: f32 = f[g + GSF_ACCEL]
    let ay: f32 = f[g + GSF_ACCEL + 1]
    let az: f32 = f[g + GSF_ACCEL + 2]
    let norm: f32 = _gsf_norm3(ax, ay, az)
    if centripetal and _gt(norm, one_g) { attenuation = 1.0 }
    let delta: f32 = (norm - one_g) / one_g
    let one: f32 = 1.0
    let tilt_gain: f32 = 0.2
    return tilt_gain * _sq(one - _min(attenuation * _fabsf(delta), one))
}

fn _gsf_ahrs_predict(
    f: list[float],
    g: int,
    m: int,
    dax: f32,
    day: f32,
    daz: f32,
    dadt: f32
) -> void {
    let o = g + m * GSF_MODEL
    let inv_dt: f32 = _div(1.0, _fmaxf(dadt, 0.001))
    let gbx: f32 = f[o + GSF_GB]
    let gby: f32 = f[o + GSF_GB + 1]
    let gbz: f32 = f[o + GSF_GB + 2]
    let rx: f32 = dax * inv_dt - gbx
    let ry: f32 = day * inv_dt - gby
    let rz: f32 = daz * inv_dt - gbz
    let q0: f32 = f[o]
    let q1: f32 = f[o + 1]
    let q2: f32 = f[o + 2]
    let q3: f32 = f[o + 3]
    let s: f32 = 0.0
    let nsq: f32 = s + q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3
    let a: f32 = _div(q0, nsq)
    let b: f32 = _div(-q1, nsq)
    let c: f32 = _div(-q2, nsq)
    let d: f32 = _div(-q3, nsq)
    let two: f32 = 2.0
    let gx: f32 = two * (a * c + b * d)
    let gy: f32 = two * (c * d - a * b)
    let gz: f32 = a * a - b * b - c * c + d * d
    var ax: f32 = f[g + GSF_ACCEL]
    var ay: f32 = f[g + GSF_ACCEL + 1]
    var az: f32 = f[g + GSF_ACCEL + 2]
    let accel_norm: f32 = _gsf_norm3(ax, ay, az)
    let gain: f32 = _gsf_accel_gain(f, g)
    var tx: f32 = 0.0
    var ty: f32 = 0.0
    var tz: f32 = 0.0
    if _gt(gain, 0.0) {
        let tas: f32 = f[g + GSF_TAS]
        if _finite(tas) and _gt(tas, FLT_EPS) {
            let cx: f32 = 0.0
            let cy: f32 = tas * rz
            let cz: f32 = -tas * ry
            ax = ax - cx
            ay = ay - cy
            az = az - cz
        }
        let crx: f32 = gy * az - gz * ay
        let cry: f32 = -gx * az + gz * ax
        let crz: f32 = gx * ay - gy * ax
        let k: f32 = _div(1.0, accel_norm)
        tx = crx * gain * k
        ty = cry * gain * k
        tz = crz * gain * k
    }
    let pi: f32 = 3.1415927410125732
    let per_deg: f32 = pi / 180.0
    let ten_deg: f32 = 10.0 * per_deg
    var bx: f32 = gbx
    var by: f32 = gby
    var bz: f32 = gbz
    if _lt(_gsf_norm3(rx, ry, rz), ten_deg) {
        let bias_gain: f32 = 0.04
        let k: f32 = bias_gain * dadt
        let lim: f32 = 0.05
        bx = _gsf_tf_constrain(bx - tx * k, -lim, lim)
        by = _gsf_tf_constrain(by - ty * k, -lim, lim)
        bz = _gsf_tf_constrain(bz - tz * k, -lim, lim)
        f[o + GSF_GB] = bx
        f[o + GSF_GB + 1] = by
        f[o + GSF_GB + 2] = bz
    }
    let vx: f32 = dax + (tx - bx) * dadt
    let vy: f32 = day + (ty - by) * dadt
    let vz: f32 = daz + (tz - bz) * dadt
    let angle: f32 = _gsf_norm3(vx, vy, vz)
    var p0: f32 = 1.0
    var p1: f32 = 0.0
    var p2: f32 = 0.0
    var p3: f32 = 0.0
    let tiny: f32 = 1e-10
    if not _lt(angle, tiny) {
        let k: f32 = _div(1.0, _gsf_norm3(vx, vy, vz))
        let ux: f32 = vx * k
        let uy: f32 = vy * k
        let uz: f32 = vz * k
        let half_angle: f32 = angle / 2.0
        let mag: f32 = _sinf(half_angle)
        p0 = _cosf(half_angle)
        p1 = ux * mag
        p2 = uy * mag
        p3 = uz * mag
    }
    _gsf_qmul(f, o, q0, q1, q2, q3, p0, p1, p2, p3)
    _gsf_qnormalize(f, o)
}

fn _gsf_quat_between(
    f: list[float],
    o: int,
    sx: f32,
    sy: f32,
    sz: f32,
    dx: f32,
    dy: f32,
    dz: f32
) -> void {
    var cx: f32 = sy * dz - sz * dy
    var cy: f32 = -sx * dz + sz * dx
    var cz: f32 = sx * dy - sy * dx
    let z: f32 = 0.0
    let dt: f32 = z + sx * dx + sy * dy + sz * dz
    let eps: f32 = 1e-5
    if _lt(_gsf_norm3(cx, cy, cz), eps) and _lt(dt, 0.0) {
        let ax: f32 = _fabsf(sx)
        let ay: f32 = _fabsf(sy)
        let az: f32 = _fabsf(sz)
        var px: f32 = 0.0
        var py: f32 = 0.0
        var pz: f32 = 1.0
        if _lt(ax, ay) {
            if _lt(ax, az) {
                px = 1.0
                pz = 0.0
            }
        } elif _lt(ay, az) {
            py = 1.0
            pz = 0.0
        }
        f[o] = 0.0
        cx = sy * pz - sz * py
        cy = -sx * pz + sz * px
        cz = sx * py - sy * px
    } else {
        let ns: f32 = z + sx * sx + sy * sy + sz * sz
        let nd: f32 = z + dx * dx + dy * dy + dz * dz
        f[o] = dt + _sqrt(ns * nd)
    }
    f[o + 1] = cx
    f[o + 2] = cy
    f[o + 3] = cz
    _gsf_qnormalize(f, o)
}

fn _gsf_align_tilt(f: list[float], g: int, dvx: f32, dvy: f32, dvz: f32) -> void {
    _gsf_quat_between(f, g + GSF_R, dvx, dvy, dvz, 0.0, 0.0, -1.0)
    for m in 0..5 {
        let o = g + m * GSF_MODEL
        for i in 0..4 { f[o + i] = f[g + GSF_R + i] }
    }
}

fn _gsf_align_yaw(f: list[float], g: int) -> void {
    for m in 0..5 {
        let o = g + m * GSF_MODEL
        let yaw: f32 = _gsf_wrap_pi(f[o + GSF_X + 2])
        _gsf_dcm(f, o, g + GSF_R)
        _gsf_update_yaw(f, g + GSF_R, yaw, g + GSF_R2)
        _gsf_quat_from_dcm(f, g + GSF_R2, o)
    }
}

fn _gsf_predict_ekf(
    f: list[float],
    g: int,
    m: int,
    dax: f32,
    day: f32,
    daz: f32,
    dadt: f32,
    dvx: f32,
    dvy: f32,
    dvz: f32,
    dvdt: f32,
    in_air: bool
) -> void {
    _gsf_ahrs_predict(f, g, m, dax, day, daz, dadt)
    if f[g + GSF_STARTED] == 0.0 { return }
    let o = g + m * GSF_MODEL
    let r = g + GSF_R
    _gsf_dcm(f, o, r)
    let yaw: f32 = _gsf_euler_yaw(f, r)
    f[o + GSF_X + 2] = yaw
    let r00: f32 = f[r]
    let r01: f32 = f[r + 1]
    let r02: f32 = f[r + 2]
    let r10: f32 = f[r + 3]
    let r11: f32 = f[r + 4]
    let r12: f32 = f[r + 5]
    let r20: f32 = f[r + 6]
    let r21: f32 = f[r + 7]
    let r22: f32 = f[r + 8]
    let z: f32 = 0.0
    let dn0: f32 = z + r00 * dvx + r01 * dvy + r02 * dvz
    let dn1: f32 = z + r10 * dvx + r11 * dvy + r12 * dvz
    let cos_yaw: f32 = _cosf(yaw)
    let sin_yaw: f32 = _sinf(yaw)
    let vfx: f32 = dn0 * cos_yaw + dn1 * sin_yaw
    let vfy: f32 = -dn0 * sin_yaw + dn1 * cos_yaw
    let dang: f32 = z + r20 * dax + r21 * day + r22 * daz
    var accel_noise: f32 = 4.0
    if in_air { accel_noise = 2.0 }
    let d_vel_var: f32 = _sq(accel_noise * dvdt)
    let gyro_noise: f32 = 0.1
    let d_ang_var: f32 = _sq(gyro_noise * dadt)
    let p = o + GSF_P
    let p00: f32 = f[p]
    let p01: f32 = f[p + 1]
    let p02: f32 = f[p + 2]
    let p11: f32 = f[p + 4]
    let p12: f32 = f[p + 5]
    let p20: f32 = f[p + 6]
    let p21: f32 = f[p + 7]
    let p22: f32 = f[p + 8]
    let t0: f32 = _cosf(yaw)
    let t1: f32 = _sinf(yaw)
    let t2: f32 = -t0 * vfy - t1 * vfx
    let t3: f32 = p02 + p22 * t2
    let t4: f32 = t0 * t0 * d_vel_var + t1 * t1 * d_vel_var
    let t5: f32 = t0 * vfx - t1 * vfy
    let t6: f32 = p12 + p22 * t5
    let one: f32 = 1.0
    let t7: f32 = dang * dang + one
    let n00: f32 = p00 + p20 * t2 + t2 * t3 + t4
    let n01: f32 = p01 + p21 * t2 + t3 * t5
    let n11: f32 = p11 + p21 * t5 + t4 + t5 * t6
    let n02: f32 = t3 * t7
    let n12: f32 = t6 * t7
    let n22: f32 = p22 * (t7 * t7) + d_ang_var
    let min_var: f32 = 1e-6
    f[p] = _fmaxf(n00, min_var)
    f[p + 1] = n01
    f[p + 2] = n02
    f[p + 3] = n01
    f[p + 4] = _fmaxf(n11, min_var)
    f[p + 5] = n12
    f[p + 6] = n02
    f[p + 7] = n12
    f[p + 8] = _fmaxf(n22, min_var)
    let x0: f32 = f[o + GSF_X]
    let x1: f32 = f[o + GSF_X + 1]
    f[o + GSF_X] = x0 + dn0
    f[o + GSF_X + 1] = x1 + dn1
}

fn _gsf_update_ekf(f: list[float], g: int, m: int, vn: f32, ve: f32, accuracy: f32) -> void {
    let o = g + m * GSF_MODEL
    let p = o + GSF_P
    let vel_obs_var: f32 = _sq(_fmaxf(accuracy, 0.01))
    let x0: f32 = f[o + GSF_X]
    let x1: f32 = f[o + GSF_X + 1]
    let x2: f32 = f[o + GSF_X + 2]
    var in0: f32 = x0 - vn
    var in1: f32 = x1 - ve
    let p00: f32 = f[p]
    let p01: f32 = f[p + 1]
    let p02: f32 = f[p + 2]
    let p10: f32 = f[p + 3]
    let p11: f32 = f[p + 4]
    let p12: f32 = f[p + 5]
    let p20: f32 = f[p + 6]
    let p21: f32 = f[p + 7]
    let p22: f32 = f[p + 8]
    let t0: f32 = p11 + vel_obs_var
    let t1: f32 = p00 + vel_obs_var
    let t2: f32 = -p01 * p10 + t0 * t1
    var sgn_min: f32 = 0.0
    if _lt(t2, 0.0) { sgn_min = -1.0 }
    let two: f32 = 2.0
    let one: f32 = 1.0
    let t3: f32 = _div(one, t2 + FLT_EPS * (two * sgn_min + one))
    let t4: f32 = t0 * t3
    let t5: f32 = p10 * t3
    let t6: f32 = p01 * t3
    let t7: f32 = t1 * t3
    let t8: f32 = -p01 * t5
    let t9: f32 = p00 * t4 + t8
    let t10: f32 = -p11 * t5 + t0 * t5
    let t11: f32 = p20 * t4 - p21 * t5
    let t12: f32 = -p00 * t6 + t1 * t6
    let t13: f32 = p11 * t7 + t8
    let t14: f32 = -p20 * t6 + p21 * t7
    let n00: f32 = -p00 * t9 + p00 - p10 * t12
    let n01: f32 = -p01 * t9 + p01 - p11 * t12
    let n11: f32 = -p01 * t10 - p11 * t13 + p11
    let n02: f32 = -p02 * t9 + p02 - p12 * t12
    let n12: f32 = -p02 * t10 - p12 * t13 + p12
    let n22: f32 = -p02 * t11 - p12 * t14 + p22
    let min_var: f32 = 1e-6
    f[p] = _fmaxf(n00, min_var)
    f[p + 1] = n01
    f[p + 2] = n02
    f[p + 3] = n01
    f[p + 4] = _fmaxf(n11, min_var)
    f[p + 5] = n12
    f[p + 6] = n02
    f[p + 7] = n12
    f[p + 8] = _fmaxf(n22, min_var)
    f[o + GSF_SDET] = t3
    let z: f32 = 0.0
    let s01: f32 = -t6
    let s10: f32 = -t5
    let v0: f32 = z + t4 * in0 + s01 * in1
    let v1: f32 = z + s10 * in0 + t7 * in1
    var nis: f32 = z + in0 * v0 + in1 * v1
    let limit: f32 = 25.0
    if _gt(nis, limit) {
        let k: f32 = _sqrt(limit / nis)
        in0 = in0 * k
        in1 = in1 * k
        nis = limit
    }
    f[o + GSF_NIS] = nis
    f[o + GSF_INNOV] = in0
    f[o + GSF_INNOV + 1] = in1
    let k00: f32 = -t9
    let k01: f32 = -t12
    let k10: f32 = -t10
    let k11: f32 = -t13
    let k20: f32 = -t11
    let k21: f32 = -t14
    let ds0: f32 = z + k00 * in0 + k01 * in1
    let ds1: f32 = z + k10 * in0 + k11 * in1
    let ds2: f32 = z + k20 * in0 + k21 * in1
    f[o + GSF_X] = x0 + ds0
    f[o + GSF_X + 1] = x1 + ds1
    f[o + GSF_X + 2] = _gsf_wrap_pi(x2 + ds2)
    let half: f32 = ds2 / 2.0
    let d0: f32 = _cosf(half)
    let d3: f32 = _sinf(half)
    let q0: f32 = f[o]
    let q1: f32 = f[o + 1]
    let q2: f32 = f[o + 2]
    let q3: f32 = f[o + 3]
    _gsf_qmul(f, o, d0, 0.0, 0.0, d3, q0, q1, q2, q3)
    _gsf_qnormalize(f, o)
}

fn _gsf_initialise(f: list[float], g: int, vn: f32, ve: f32, accuracy: f32) -> void {
    let pi: f32 = 3.1415927410125732
    f[g + GSF_YAW] = 0.0
    f[g + GSF_YAW_VAR] = _sq(pi / 2.0)
    let five: f32 = 5.0
    let one: f32 = 1.0
    let w: f32 = one / five
    let two: f32 = 2.0
    let inc: f32 = two * pi / five
    let half: f32 = 0.5
    var mf: f32 = 0.0
    for m in 0..5 {
        let o = g + m * GSF_MODEL
        for i in 0..16 { f[o + GSF_X + i] = 0.0 }
        f[o + GSF_W] = w
        f[o + GSF_X + 2] = -pi + half * inc + mf * inc
        f[o + GSF_X] = vn
        f[o + GSF_X + 1] = ve
        let p00: f32 = _sq(_fmaxf(accuracy, 0.01))
        f[o + GSF_P] = p00
        f[o + GSF_P + 4] = p00
        f[o + GSF_P + 8] = _sq(half * inc)
        mf = mf + one
    }
}

fn _gsf_density(f: list[float], o: int) -> f32 {
    let pi: f32 = 3.1415927410125732
    let two: f32 = 2.0
    let one: f32 = 1.0
    let c: f32 = one / (two * pi)
    let sdet: f32 = f[o + GSF_SDET]
    let nis: f32 = f[o + GSF_NIS]
    let mhalf: f32 = -0.5
    return c * _sqrt(sdet) * _gsf_expf(mhalf * nis)
}

fn _gsf_update_composite(f: list[float], g: int) -> void {
    var y0: f32 = 0.0
    var y1: f32 = 0.0
    for m in 0..5 {
        let o = g + m * GSF_MODEL
        let w: f32 = f[o + GSF_W]
        let x2: f32 = f[o + GSF_X + 2]
        y0 = y0 + w * _cosf(x2)
        y1 = y1 + w * _sinf(x2)
    }
    let yaw: f32 = _atan2f(y1, y0)
    f[g + GSF_YAW] = yaw
    var var_sum: f32 = 0.0
    for m in 0..5 {
        let o = g + m * GSF_MODEL
        let w: f32 = f[o + GSF_W]
        let x2: f32 = f[o + GSF_X + 2]
        let p22: f32 = f[o + GSF_P + 8]
        let delta: f32 = _gsf_wrap_pi(x2 - yaw)
        var_sum = var_sum + w * (p22 + delta * delta)
    }
    f[g + GSF_YAW_VAR] = var_sum
    if _le(var_sum, 0.0) or not _finite(var_sum) { gsf_reset(f, g) }
}

#: Constructor state: identity AHRS quaternions, zeroed filters, no airspeed, then `gsf_reset`.
@compile
pub fn gsf_init(f: list[float], g: int) -> void {
    for i in 0..GSF_F_SIZE { f[g + i] = 0.0 }
    for m in 0..5 { f[g + m * GSF_MODEL] = 1.0 }
    f[g + GSF_TAS] = _nan()
    gsf_reset(f, g)
}

#: `EKFGSF_yaw::reset`: stop velocity fusion and mark the composite yaw variance infinite.
@compile
pub fn gsf_reset(f: list[float], g: int) -> void {
    f[g + GSF_STARTED] = 0.0
    f[g + GSF_TSINCE] = 0.0
    f[g + GSF_YAW_VAR] = _inf()
}

#: `EKFGSF_yaw::predict` with delta angle and delta velocity integrals and their periods.
@compile
pub fn gsf_predict(
    f: list[float],
    g: int,
    dax: f32,
    day: f32,
    daz: f32,
    dadt: f32,
    dvx: f32,
    dvy: f32,
    dvz: f32,
    dvdt: f32,
    in_air: bool
) -> void {
    if not _gt(dvdt, 0.001) { return }
    let k: f32 = _div(1.0, dvdt)
    let accx: f32 = dvx * k
    let accy: f32 = dvy * k
    let accz: f32 = dvz * k
    let ten: f32 = 10.0
    let tilt_gain: f32 = 0.2
    let coef: f32 = _fminf(ten * dvdt * tilt_gain, 1.0)
    let one: f32 = 1.0
    let keep: f32 = one - coef
    for i in 0..3 {
        let a: f32 = f[g + GSF_ACCEL + i]
        var acc: f32 = accx
        if i == 1 { acc = accy }
        if i == 2 { acc = accz }
        f[g + GSF_ACCEL + i] = a * keep + acc * coef
    }
    if f[g + GSF_ALIGNED] == 0.0 {
        let z: f32 = 0.0
        let acc_sq: f32 = z + accx * accx + accy * accy + accz * accz
        let lx: f32 = f[g + GSF_ACCEL]
        let ly: f32 = f[g + GSF_ACCEL + 1]
        let lz: f32 = f[g + GSF_ACCEL + 2]
        let lpf_sq: f32 = z + lx * lx + ly * ly + lz * lz
        let upper: f32 = 10.787315368652344
        let lower: f32 = 8.825984954833984
        let up_sq: f32 = upper * upper
        let lo_sq: f32 = lower * lower
        if _gt(acc_sq, lo_sq) and _lt(acc_sq, up_sq) and _gt(lpf_sq, lo_sq) and _lt(lpf_sq, up_sq) {
            _gsf_align_tilt(f, g, dvx, dvy, dvz)
            f[g + GSF_ALIGNED] = 1.0
        } else {
            return
        }
    }
    for m in 0..5 {
        _gsf_predict_ekf(f, g, m, dax, day, daz, dadt, dvx, dvy, dvz, dvdt, in_air)
    }
    if f[g + GSF_STARTED] != 0.0 {
        let t: f32 = f[g + GSF_TSINCE]
        let t2: f32 = t + dvdt
        f[g + GSF_TSINCE] = t2
        let timeout: f32 = 60.0
        if _gt(t2, timeout) {
            gsf_reset(f, g)
        } else {
            _gsf_update_composite(f, g)
        }
    }
}

#: `EKFGSF_yaw::fuseVelocity` with the NE velocity, its 1-sigma accuracy and the in-air flag.
@compile
pub fn gsf_fuse_velocity(
    f: list[float],
    g: int,
    vn: f32,
    ve: f32,
    accuracy: f32,
    in_air: bool
) -> void {
    f[g + GSF_TSINCE] = 0.0
    if f[g + GSF_STARTED] == 0.0 {
        _gsf_initialise(f, g, vn, ve, accuracy)
        _gsf_align_yaw(f, g)
        let z: f32 = 0.0
        let nsq: f32 = z + vn * vn + ve * ve
        if in_air or _gt(nsq, accuracy * accuracy) { f[g + GSF_STARTED] = 1.0 }
        return
    }
    for m in 0..5 { _gsf_update_ekf(f, g, m, vn, ve, accuracy) }
    var total: f32 = 0.0
    let min_weight: f32 = 1e-5
    for m in 0..5 {
        let o = g + m * GSF_MODEL
        let w0: f32 = f[o + GSF_W]
        var w: f32 = _gsf_density(f, o) * w0
        if _lt(w, min_weight) { w = min_weight }
        f[o + GSF_W] = w
        total = total + w
    }
    let k: f32 = _div(1.0, total)
    for m in 0..5 {
        let o = g + m * GSF_MODEL
        let w: f32 = f[o + GSF_W]
        f[o + GSF_W] = w * k
    }
    _gsf_update_composite(f, g)
}

#: `EKFGSF_yaw::setGyroBias`: copied into every AHRS before tilt alignment or velocity fusion, or when forced.
@compile
pub fn gsf_set_gyro_bias(f: list[float], g: int, bx: f32, by: f32, bz: f32, force: bool) -> void {
    if f[g + GSF_ALIGNED] == 0.0 or f[g + GSF_STARTED] == 0.0 or force {
        for m in 0..5 {
            let o = g + m * GSF_MODEL + GSF_GB
            f[o] = bx
            f[o + 1] = by
            f[o + 2] = bz
        }
    }
}

#: `EKFGSF_yaw::setTrueAirspeed` (NaN disables centripetal compensation).
@compile
pub fn gsf_set_true_airspeed(f: list[float], g: int, tas: f32) -> void {
    f[g + GSF_TAS] = tas
}

#: True once velocity fusion has started (`EKFGSF_yaw::isActive`).
@compile
pub fn gsf_is_active(f: list[float], g: int) -> bool {
    return f[g + GSF_STARTED] != 0.0
}

#: Composite yaw estimate (rad).
@compile
pub fn gsf_yaw(f: list[float], g: int) -> f32 {
    let y: f32 = f[g + GSF_YAW]
    return y
}

#: Composite yaw variance (rad^2).
@compile
pub fn gsf_yaw_var(f: list[float], g: int) -> f32 {
    let v: f32 = f[g + GSF_YAW_VAR]
    return v
}

#: Table layout (offsets from the table base): three 19 by 37 tables (latitude rows from -90, longitude columns from -180).
pub const WMM_DECLINATION: int = 0
pub const WMM_INCLINATION: int = 703
pub const WMM_INTENSITY: int = 1406
pub const WMM_TABLE_SIZE: int = 2109

fn _wmm_index(v: f32, lo: f32, hi: f32) -> int {
    let res: f32 = 10.0
    let c: f32 = _constrain(v, lo, hi - res)
    let k: f32 = (-lo + c) / res
    return int(k)
}

fn _wmm_floor_res(x: f32) -> f32 {
    let res: f32 = 10.0
    let q: f32 = x / res
    let fl: f32 = floor(q)
    return fl * res
}

fn _wmm_table(t: list[float], base: int, lat: float, lon: float) -> f32 {
    let res: f32 = 10.0
    let min_lat: f32 = -90.0
    let max_lat: f32 = 90.0
    let min_lon: f32 = -180.0
    let max_lon: f32 = 180.0
    let full: f32 = 360.0
    let la0: f32 = lat
    var lo: f32 = lon
    let la: f32 = _constrain(la0, min_lat, max_lat)
    if _gt(lo, max_lon) { lo = lo - full }
    if _lt(lo, min_lon) { lo = lo + full }
    var lat_cell: f32 = _wmm_floor_res(la)
    var lon_cell: f32 = _wmm_floor_res(lo)
    let ilat = _wmm_index(lat_cell, min_lat, max_lat)
    lat_cell = _constrain(lat_cell, min_lat, max_lat - res)
    let ilon = _wmm_index(lon_cell, min_lon, max_lon)
    lon_cell = _constrain(lon_cell, min_lon, max_lon - res)
    let sw: f32 = t[base + ilat * 37 + ilon]
    let se: f32 = t[base + ilat * 37 + ilon + 1]
    let ne: f32 = t[base + (ilat + 1) * 37 + ilon + 1]
    let nw: f32 = t[base + (ilat + 1) * 37 + ilon]
    let zero: f32 = 0.0
    let one: f32 = 1.0
    let lat_scale: f32 = _constrain((la - lat_cell) / res, zero, one)
    let lon_scale: f32 = _constrain((lo - lon_cell) / res, zero, one)
    let dmin: f32 = lon_scale * (se - sw) + sw
    let dmax: f32 = lon_scale * (ne - nw) + nw
    return lat_scale * (dmax - dmin) + dmin
}

#: Magnetic declination in degrees at `lat`, `lon` (degrees, rounded to float32 as PX4's float arguments are), with
#: the tables at `t[base:]`.
@compile
pub fn get_mag_declination_degrees(t: list[float], base: int, lat: float, lon: float) -> f32 {
    let scale: f32 = 0.00545143529
    return _wmm_table(t, base + WMM_DECLINATION, lat, lon) * scale
}

#: Magnetic inclination in degrees.
@compile
pub fn get_mag_inclination_degrees(t: list[float], base: int, lat: float, lon: float) -> f32 {
    let scale: f32 = 0.00269892697
    return _wmm_table(t, base + WMM_INCLINATION, lat, lon) * scale
}

#: Magnetic field strength in Gauss.
@compile
pub fn get_mag_strength_gauss(t: list[float], base: int, lat: float, lon: float) -> f32 {
    let scale: f32 = 2.04183477
    let nano: f32 = 1e-9
    let gauss: f32 = 1e4
    let tesla: f32 = _wmm_table(t, base + WMM_INTENSITY, lat, lon) * scale * nano
    return tesla * gauss
}

fn sym_predict_covariance(
    f: list[float],
    state: int,
    p: int,
    accel: int,
    accel_var: int,
    gyro: int,
    gyro_var: f32,
    dt: f32,
    o_res: int
) -> void {
    let p_0_0: f32 = f[p + 0]
    let p_0_1: f32 = f[p + 1]
    let p_0_2: f32 = f[p + 2]
    let p_0_3: f32 = f[p + 3]
    let p_0_4: f32 = f[p + 4]
    let p_0_5: f32 = f[p + 5]
    let p_0_6: f32 = f[p + 6]
    let p_0_7: f32 = f[p + 7]
    let p_0_8: f32 = f[p + 8]
    let p_0_9: f32 = f[p + 9]
    let p_0_10: f32 = f[p + 10]
    let p_0_11: f32 = f[p + 11]
    let p_0_12: f32 = f[p + 12]
    let p_0_13: f32 = f[p + 13]
    let p_0_14: f32 = f[p + 14]
    let p_0_15: f32 = f[p + 15]
    let p_0_16: f32 = f[p + 16]
    let p_0_17: f32 = f[p + 17]
    let p_0_18: f32 = f[p + 18]
    let p_0_19: f32 = f[p + 19]
    let p_0_20: f32 = f[p + 20]
    let p_0_21: f32 = f[p + 21]
    let p_0_22: f32 = f[p + 22]
    let p_0_23: f32 = f[p + 23]
    let p_1_0: f32 = f[p + 24]
    let p_1_1: f32 = f[p + 25]
    let p_1_2: f32 = f[p + 26]
    let p_1_3: f32 = f[p + 27]
    let p_1_4: f32 = f[p + 28]
    let p_1_5: f32 = f[p + 29]
    let p_1_6: f32 = f[p + 30]
    let p_1_7: f32 = f[p + 31]
    let p_1_8: f32 = f[p + 32]
    let p_1_9: f32 = f[p + 33]
    let p_1_10: f32 = f[p + 34]
    let p_1_11: f32 = f[p + 35]
    let p_1_12: f32 = f[p + 36]
    let p_1_13: f32 = f[p + 37]
    let p_1_14: f32 = f[p + 38]
    let p_1_15: f32 = f[p + 39]
    let p_1_16: f32 = f[p + 40]
    let p_1_17: f32 = f[p + 41]
    let p_1_18: f32 = f[p + 42]
    let p_1_19: f32 = f[p + 43]
    let p_1_20: f32 = f[p + 44]
    let p_1_21: f32 = f[p + 45]
    let p_1_22: f32 = f[p + 46]
    let p_1_23: f32 = f[p + 47]
    let p_2_0: f32 = f[p + 48]
    let p_2_1: f32 = f[p + 49]
    let p_2_2: f32 = f[p + 50]
    let p_2_3: f32 = f[p + 51]
    let p_2_4: f32 = f[p + 52]
    let p_2_5: f32 = f[p + 53]
    let p_2_6: f32 = f[p + 54]
    let p_2_7: f32 = f[p + 55]
    let p_2_8: f32 = f[p + 56]
    let p_2_9: f32 = f[p + 57]
    let p_2_10: f32 = f[p + 58]
    let p_2_11: f32 = f[p + 59]
    let p_2_12: f32 = f[p + 60]
    let p_2_13: f32 = f[p + 61]
    let p_2_14: f32 = f[p + 62]
    let p_2_15: f32 = f[p + 63]
    let p_2_16: f32 = f[p + 64]
    let p_2_17: f32 = f[p + 65]
    let p_2_18: f32 = f[p + 66]
    let p_2_19: f32 = f[p + 67]
    let p_2_20: f32 = f[p + 68]
    let p_2_21: f32 = f[p + 69]
    let p_2_22: f32 = f[p + 70]
    let p_2_23: f32 = f[p + 71]
    let p_3_0: f32 = f[p + 72]
    let p_3_1: f32 = f[p + 73]
    let p_3_2: f32 = f[p + 74]
    let p_3_3: f32 = f[p + 75]
    let p_3_4: f32 = f[p + 76]
    let p_3_5: f32 = f[p + 77]
    let p_3_6: f32 = f[p + 78]
    let p_3_7: f32 = f[p + 79]
    let p_3_8: f32 = f[p + 80]
    let p_3_9: f32 = f[p + 81]
    let p_3_10: f32 = f[p + 82]
    let p_3_11: f32 = f[p + 83]
    let p_3_12: f32 = f[p + 84]
    let p_3_13: f32 = f[p + 85]
    let p_3_14: f32 = f[p + 86]
    let p_3_15: f32 = f[p + 87]
    let p_3_16: f32 = f[p + 88]
    let p_3_17: f32 = f[p + 89]
    let p_3_18: f32 = f[p + 90]
    let p_3_19: f32 = f[p + 91]
    let p_3_20: f32 = f[p + 92]
    let p_3_21: f32 = f[p + 93]
    let p_3_22: f32 = f[p + 94]
    let p_3_23: f32 = f[p + 95]
    let p_4_0: f32 = f[p + 96]
    let p_4_1: f32 = f[p + 97]
    let p_4_2: f32 = f[p + 98]
    let p_4_3: f32 = f[p + 99]
    let p_4_4: f32 = f[p + 100]
    let p_4_5: f32 = f[p + 101]
    let p_4_6: f32 = f[p + 102]
    let p_4_7: f32 = f[p + 103]
    let p_4_8: f32 = f[p + 104]
    let p_4_9: f32 = f[p + 105]
    let p_4_10: f32 = f[p + 106]
    let p_4_11: f32 = f[p + 107]
    let p_4_12: f32 = f[p + 108]
    let p_4_13: f32 = f[p + 109]
    let p_4_14: f32 = f[p + 110]
    let p_4_15: f32 = f[p + 111]
    let p_4_16: f32 = f[p + 112]
    let p_4_17: f32 = f[p + 113]
    let p_4_18: f32 = f[p + 114]
    let p_4_19: f32 = f[p + 115]
    let p_4_20: f32 = f[p + 116]
    let p_4_21: f32 = f[p + 117]
    let p_4_22: f32 = f[p + 118]
    let p_4_23: f32 = f[p + 119]
    let p_5_0: f32 = f[p + 120]
    let p_5_1: f32 = f[p + 121]
    let p_5_3: f32 = f[p + 123]
    let p_5_4: f32 = f[p + 124]
    let p_5_5: f32 = f[p + 125]
    let p_5_6: f32 = f[p + 126]
    let p_5_7: f32 = f[p + 127]
    let p_5_8: f32 = f[p + 128]
    let p_5_9: f32 = f[p + 129]
    let p_5_10: f32 = f[p + 130]
    let p_5_11: f32 = f[p + 131]
    let p_5_12: f32 = f[p + 132]
    let p_5_13: f32 = f[p + 133]
    let p_5_14: f32 = f[p + 134]
    let p_5_15: f32 = f[p + 135]
    let p_5_16: f32 = f[p + 136]
    let p_5_17: f32 = f[p + 137]
    let p_5_18: f32 = f[p + 138]
    let p_5_19: f32 = f[p + 139]
    let p_5_20: f32 = f[p + 140]
    let p_5_21: f32 = f[p + 141]
    let p_5_22: f32 = f[p + 142]
    let p_5_23: f32 = f[p + 143]
    let p_6_3: f32 = f[p + 147]
    let p_6_4: f32 = f[p + 148]
    let p_6_5: f32 = f[p + 149]
    let p_6_6: f32 = f[p + 150]
    let p_6_7: f32 = f[p + 151]
    let p_6_8: f32 = f[p + 152]
    let p_6_9: f32 = f[p + 153]
    let p_6_10: f32 = f[p + 154]
    let p_6_11: f32 = f[p + 155]
    let p_6_12: f32 = f[p + 156]
    let p_6_13: f32 = f[p + 157]
    let p_6_14: f32 = f[p + 158]
    let p_6_15: f32 = f[p + 159]
    let p_6_16: f32 = f[p + 160]
    let p_6_17: f32 = f[p + 161]
    let p_6_18: f32 = f[p + 162]
    let p_6_19: f32 = f[p + 163]
    let p_6_20: f32 = f[p + 164]
    let p_6_21: f32 = f[p + 165]
    let p_6_22: f32 = f[p + 166]
    let p_6_23: f32 = f[p + 167]
    let p_7_4: f32 = f[p + 172]
    let p_7_5: f32 = f[p + 173]
    let p_7_7: f32 = f[p + 175]
    let p_7_8: f32 = f[p + 176]
    let p_7_9: f32 = f[p + 177]
    let p_7_10: f32 = f[p + 178]
    let p_7_11: f32 = f[p + 179]
    let p_7_12: f32 = f[p + 180]
    let p_7_13: f32 = f[p + 181]
    let p_7_14: f32 = f[p + 182]
    let p_7_15: f32 = f[p + 183]
    let p_7_16: f32 = f[p + 184]
    let p_7_17: f32 = f[p + 185]
    let p_7_18: f32 = f[p + 186]
    let p_7_19: f32 = f[p + 187]
    let p_7_20: f32 = f[p + 188]
    let p_7_21: f32 = f[p + 189]
    let p_7_22: f32 = f[p + 190]
    let p_7_23: f32 = f[p + 191]
    let p_8_5: f32 = f[p + 197]
    let p_8_8: f32 = f[p + 200]
    let p_8_9: f32 = f[p + 201]
    let p_8_10: f32 = f[p + 202]
    let p_8_11: f32 = f[p + 203]
    let p_8_12: f32 = f[p + 204]
    let p_8_13: f32 = f[p + 205]
    let p_8_14: f32 = f[p + 206]
    let p_8_15: f32 = f[p + 207]
    let p_8_16: f32 = f[p + 208]
    let p_8_17: f32 = f[p + 209]
    let p_8_18: f32 = f[p + 210]
    let p_8_19: f32 = f[p + 211]
    let p_8_20: f32 = f[p + 212]
    let p_8_21: f32 = f[p + 213]
    let p_8_22: f32 = f[p + 214]
    let p_8_23: f32 = f[p + 215]
    let p_9_0: f32 = f[p + 216]
    let p_9_1: f32 = f[p + 217]
    let p_9_2: f32 = f[p + 218]
    let p_9_3: f32 = f[p + 219]
    let p_9_4: f32 = f[p + 220]
    let p_9_5: f32 = f[p + 221]
    let p_9_6: f32 = f[p + 222]
    let p_9_7: f32 = f[p + 223]
    let p_9_8: f32 = f[p + 224]
    let p_9_9: f32 = f[p + 225]
    let p_9_10: f32 = f[p + 226]
    let p_9_11: f32 = f[p + 227]
    let p_9_12: f32 = f[p + 228]
    let p_9_13: f32 = f[p + 229]
    let p_9_14: f32 = f[p + 230]
    let p_9_15: f32 = f[p + 231]
    let p_9_16: f32 = f[p + 232]
    let p_9_17: f32 = f[p + 233]
    let p_9_18: f32 = f[p + 234]
    let p_9_19: f32 = f[p + 235]
    let p_9_20: f32 = f[p + 236]
    let p_9_21: f32 = f[p + 237]
    let p_9_22: f32 = f[p + 238]
    let p_9_23: f32 = f[p + 239]
    let p_10_0: f32 = f[p + 240]
    let p_10_1: f32 = f[p + 241]
    let p_10_2: f32 = f[p + 242]
    let p_10_3: f32 = f[p + 243]
    let p_10_4: f32 = f[p + 244]
    let p_10_5: f32 = f[p + 245]
    let p_10_6: f32 = f[p + 246]
    let p_10_7: f32 = f[p + 247]
    let p_10_8: f32 = f[p + 248]
    let p_10_9: f32 = f[p + 249]
    let p_10_10: f32 = f[p + 250]
    let p_10_11: f32 = f[p + 251]
    let p_10_12: f32 = f[p + 252]
    let p_10_13: f32 = f[p + 253]
    let p_10_14: f32 = f[p + 254]
    let p_10_15: f32 = f[p + 255]
    let p_10_16: f32 = f[p + 256]
    let p_10_17: f32 = f[p + 257]
    let p_10_18: f32 = f[p + 258]
    let p_10_19: f32 = f[p + 259]
    let p_10_20: f32 = f[p + 260]
    let p_10_21: f32 = f[p + 261]
    let p_10_22: f32 = f[p + 262]
    let p_10_23: f32 = f[p + 263]
    let p_11_0: f32 = f[p + 264]
    let p_11_1: f32 = f[p + 265]
    let p_11_2: f32 = f[p + 266]
    let p_11_3: f32 = f[p + 267]
    let p_11_4: f32 = f[p + 268]
    let p_11_5: f32 = f[p + 269]
    let p_11_6: f32 = f[p + 270]
    let p_11_7: f32 = f[p + 271]
    let p_11_8: f32 = f[p + 272]
    let p_11_9: f32 = f[p + 273]
    let p_11_10: f32 = f[p + 274]
    let p_11_11: f32 = f[p + 275]
    let p_11_12: f32 = f[p + 276]
    let p_11_13: f32 = f[p + 277]
    let p_11_14: f32 = f[p + 278]
    let p_11_15: f32 = f[p + 279]
    let p_11_16: f32 = f[p + 280]
    let p_11_17: f32 = f[p + 281]
    let p_11_18: f32 = f[p + 282]
    let p_11_19: f32 = f[p + 283]
    let p_11_20: f32 = f[p + 284]
    let p_11_21: f32 = f[p + 285]
    let p_11_22: f32 = f[p + 286]
    let p_11_23: f32 = f[p + 287]
    let p_12_0: f32 = f[p + 288]
    let p_12_1: f32 = f[p + 289]
    let p_12_2: f32 = f[p + 290]
    let p_12_3: f32 = f[p + 291]
    let p_12_4: f32 = f[p + 292]
    let p_12_5: f32 = f[p + 293]
    let p_12_6: f32 = f[p + 294]
    let p_12_7: f32 = f[p + 295]
    let p_12_8: f32 = f[p + 296]
    let p_12_9: f32 = f[p + 297]
    let p_12_10: f32 = f[p + 298]
    let p_12_11: f32 = f[p + 299]
    let p_12_12: f32 = f[p + 300]
    let p_12_13: f32 = f[p + 301]
    let p_12_14: f32 = f[p + 302]
    let p_12_15: f32 = f[p + 303]
    let p_12_16: f32 = f[p + 304]
    let p_12_17: f32 = f[p + 305]
    let p_12_18: f32 = f[p + 306]
    let p_12_19: f32 = f[p + 307]
    let p_12_20: f32 = f[p + 308]
    let p_12_21: f32 = f[p + 309]
    let p_12_22: f32 = f[p + 310]
    let p_12_23: f32 = f[p + 311]
    let p_13_0: f32 = f[p + 312]
    let p_13_1: f32 = f[p + 313]
    let p_13_2: f32 = f[p + 314]
    let p_13_3: f32 = f[p + 315]
    let p_13_4: f32 = f[p + 316]
    let p_13_5: f32 = f[p + 317]
    let p_13_6: f32 = f[p + 318]
    let p_13_7: f32 = f[p + 319]
    let p_13_8: f32 = f[p + 320]
    let p_13_9: f32 = f[p + 321]
    let p_13_10: f32 = f[p + 322]
    let p_13_11: f32 = f[p + 323]
    let p_13_12: f32 = f[p + 324]
    let p_13_13: f32 = f[p + 325]
    let p_13_14: f32 = f[p + 326]
    let p_13_15: f32 = f[p + 327]
    let p_13_16: f32 = f[p + 328]
    let p_13_17: f32 = f[p + 329]
    let p_13_18: f32 = f[p + 330]
    let p_13_19: f32 = f[p + 331]
    let p_13_20: f32 = f[p + 332]
    let p_13_21: f32 = f[p + 333]
    let p_13_22: f32 = f[p + 334]
    let p_13_23: f32 = f[p + 335]
    let p_14_0: f32 = f[p + 336]
    let p_14_1: f32 = f[p + 337]
    let p_14_2: f32 = f[p + 338]
    let p_14_3: f32 = f[p + 339]
    let p_14_4: f32 = f[p + 340]
    let p_14_5: f32 = f[p + 341]
    let p_14_6: f32 = f[p + 342]
    let p_14_7: f32 = f[p + 343]
    let p_14_8: f32 = f[p + 344]
    let p_14_9: f32 = f[p + 345]
    let p_14_10: f32 = f[p + 346]
    let p_14_11: f32 = f[p + 347]
    let p_14_12: f32 = f[p + 348]
    let p_14_13: f32 = f[p + 349]
    let p_14_14: f32 = f[p + 350]
    let p_14_15: f32 = f[p + 351]
    let p_14_16: f32 = f[p + 352]
    let p_14_17: f32 = f[p + 353]
    let p_14_18: f32 = f[p + 354]
    let p_14_19: f32 = f[p + 355]
    let p_14_20: f32 = f[p + 356]
    let p_14_21: f32 = f[p + 357]
    let p_14_22: f32 = f[p + 358]
    let p_14_23: f32 = f[p + 359]
    let accel_0: f32 = f[accel + 0]
    let accel_1: f32 = f[accel + 1]
    let accel_2: f32 = f[accel + 2]
    let accel_var_0: f32 = f[accel_var + 0]
    let accel_var_1: f32 = f[accel_var + 1]
    let accel_var_2: f32 = f[accel_var + 2]
    let state_0: f32 = f[state + 0]
    let state_1: f32 = f[state + 1]
    let state_2: f32 = f[state + 2]
    let state_3: f32 = f[state + 3]
    let state_13: f32 = f[state + 13]
    let state_14: f32 = f[state + 14]
    let state_15: f32 = f[state + 15]
    let t0: f32 = 2.0 * state_1
    let t1: f32 = t0 * state_3
    let t2: f32 = -t1 * dt
    let t3: f32 = 2.0 * state_0
    let t4: f32 = t3 * state_2
    let t5: f32 = t4 * dt
    let t6: f32 = t2 - t5
    let t7: f32 = _sq(state_3)
    let t8: f32 = t7 * dt
    let t9: f32 = _sq(state_0)
    let t10: f32 = -t9 * dt
    let t11: f32 = _sq(state_2)
    let t12: f32 = t11 * dt
    let t13: f32 = _sq(state_1)
    let t14: f32 = t13 * dt
    let t15: f32 = t10 + t12 - t14 + t8
    let t16: f32 = t13 + t7
    let t17: f32 = t11 + t9
    let t18: f32 = t16 + t17
    let t19: f32 = t0 * state_2
    let t20: f32 = -t19 * dt
    let t21: f32 = t3 * state_3
    let t22: f32 = t21 * dt
    let t23: f32 = t20 + t22
    let t24: f32 = p_0_11 * t18 + p_10_11 * t23 + p_11_11 * t6 + p_9_11 * t15
    let t25: f32 = p_0_10 * t18 + p_10_10 * t23 + p_11_10 * t6 + p_9_10 * t15
    let t26: f32 = p_0_0 * t18 + p_10_0 * t23 + p_11_0 * t6 + p_9_0 * t15
    let t27: f32 = p_0_9 * t18 + p_10_9 * t23 + p_11_9 * t6 + p_9_9 * t15
    let t28: f32 = t10 + t14
    let t29: f32 = -t12 + t28 + t8
    let t30: f32 = t0 * state_0
    let t31: f32 = t30 * dt
    let t32: f32 = 2.0 * state_2 * state_3
    let t33: f32 = -t32 * dt
    let t34: f32 = t31 + t33
    let t35: f32 = p_0_1 * t18 + p_10_1 * t23 + p_11_1 * t6 + p_9_1 * t15
    let t36: f32 = t20 - t22
    let t37: f32 = t23 * gyro_var
    let t38: f32 = t36 * gyro_var
    let t39: f32 = t6 * gyro_var
    let t40: f32 = p_1_10 * t18 + p_10_10 * t29 + p_11_10 * t34 + p_9_10 * t36
    let t41: f32 = p_1_11 * t18 + p_10_11 * t29 + p_11_11 * t34 + p_9_11 * t36
    let t42: f32 = p_1_9 * t18 + p_10_9 * t29 + p_11_9 * t34 + p_9_9 * t36
    let t43: f32 = p_1_1 * t18 + p_10_1 * t29 + p_11_1 * t34 + p_9_1 * t36
    let t44: f32 = t12 + t28 - t8
    let t45: f32 = -t31 + t33
    let t46: f32 = p_0_2 * t18 + p_10_2 * t23 + p_11_2 * t6 + p_9_2 * t15
    let t47: f32 = t2 + t5
    let t48: f32 = p_1_2 * t18 + p_10_2 * t29 + p_11_2 * t34 + p_9_2 * t36
    let t49: f32 = p_10_10 * t45 + p_11_10 * t44 + p_2_10 * t18 + p_9_10 * t47
    let t50: f32 = p_10_11 * t45 + p_11_11 * t44 + p_2_11 * t18 + p_9_11 * t47
    let t51: f32 = p_10_2 * t45 + p_11_2 * t44 + p_2_2 * t18 + p_9_2 * t47
    let t52: f32 = p_10_9 * t45 + p_11_9 * t44 + p_2_9 * t18 + p_9_9 * t47
    let t53: f32 = p_0_12 * t18 + p_10_12 * t23 + p_11_12 * t6 + p_9_12 * t15
    let t54: f32 = -2.0 * t7
    let t55: f32 = -2.0 * t11
    let t56: f32 = t54 + t55 + 1.0
    let t57: f32 = t56 * dt
    let t58: f32 = p_0_13 * t18 + p_10_13 * t23 + p_11_13 * t6 + p_9_13 * t15
    let t59: f32 = -t21
    let t60: f32 = t19 + t59
    let t61: f32 = t60 * dt
    let t62: f32 = p_0_14 * t18 + p_10_14 * t23 + p_11_14 * t6 + p_9_14 * t15
    let t63: f32 = t1 + t4
    let t64: f32 = t63 * dt
    let t65: f32 = -t4
    let t66: f32 = t1 + t65
    let t67: f32 = accel_0 - state_13
    let t68: f32 = -t13
    let t69: f32 = t68 + t7
    let t70: f32 = -t11
    let t71: f32 = t70 + t9
    let t72: f32 = accel_2 - state_15
    let t73: f32 = t30 + t32
    let t74: f32 = accel_1 - state_14
    let t75: f32 = dt * (t66 * t67 + t72 * (t69 + t71) + t73 * t74)
    let t76: f32 = -t19
    let t77: f32 = -t9
    let t78: f32 = -t32
    let t79: f32 = dt * (t67 * (t59 + t76) + t72 * (t30 + t78) + t74 * (t16 + t70 + t77))
    let t80: f32 = p_0_3 * t18 + p_10_3 * t23 + p_11_3 * t6 + p_9_3 * t15
    let t81: f32 = p_1_12 * t18 + p_10_12 * t29 + p_11_12 * t34 + p_9_12 * t36
    let t82: f32 = p_1_13 * t18 + p_10_13 * t29 + p_11_13 * t34 + p_9_13 * t36
    let t83: f32 = p_1_14 * t18 + p_10_14 * t29 + p_11_14 * t34 + p_9_14 * t36
    let t84: f32 = p_1_3 * t18 + p_10_3 * t29 + p_11_3 * t34 + p_9_3 * t36
    let t85: f32 = p_10_12 * t45 + p_11_12 * t44 + p_2_12 * t18 + p_9_12 * t47
    let t86: f32 = p_10_1 * t45 + p_11_1 * t44 + p_2_1 * t18 + p_9_1 * t47
    let t87: f32 = p_10_13 * t45 + p_11_13 * t44 + p_2_13 * t18 + p_9_13 * t47
    let t88: f32 = p_10_14 * t45 + p_11_14 * t44 + p_2_14 * t18 + p_9_14 * t47
    let t89: f32 = p_10_3 * t45 + p_11_3 * t44 + p_2_3 * t18 + p_9_3 * t47
    let t90: f32 = p_1_12 * t75 - p_12_12 * t57 - p_13_12 * t61 - p_14_12 * t64 +
        p_2_12 * t79 +
        p_3_12
    let t91: f32 = p_1_1 * t75 - p_12_1 * t57 - p_13_1 * t61 - p_14_1 * t64 + p_2_1 * t79 + p_3_1
    let t92: f32 = p_1_2 * t75 - p_12_2 * t57 - p_13_2 * t61 - p_14_2 * t64 + p_2_2 * t79 + p_3_2
    let t93: f32 = p_1_13 * t75 - p_12_13 * t57 - p_13_13 * t61 - p_14_13 * t64 +
        p_2_13 * t79 +
        p_3_13
    let t94: f32 = p_1_14 * t75 - p_12_14 * t57 - p_13_14 * t61 - p_14_14 * t64 +
        p_2_14 * t79 +
        p_3_14
    let t95: f32 = _sq(dt)
    let t96: f32 = t95 * accel_var_0
    let t97: f32 = t95 * accel_var_1
    let t98: f32 = t95 * accel_var_2
    let t99: f32 = p_1_3 * t75 - p_12_3 * t57 - p_13_3 * t61 - p_14_3 * t64 + p_2_3 * t79 + p_3_3
    let t100: f32 = 1.0 - 2.0 * t13
    let t101: f32 = t100 + t54
    let t102: f32 = t101 * dt
    let t103: f32 = -t7
    let t104: f32 = t103 + t13
    let t105: f32 = dt * (t60 * t74 + t63 * t72 + t67 * (t104 + t71))
    let t106: f32 = -t30
    let t107: f32 = t106 + t32
    let t108: f32 = t107 * dt
    let t109: f32 = t19 + t21
    let t110: f32 = t109 * dt
    let t111: f32 = -t1
    let t112: f32 = t11 + t77
    let t113: f32 = dt * (t67 * (t111 + t4) + t72 * (t104 + t112) + t74 * (t106 + t78))
    let t114: f32 = p_0_4 * t18 + p_10_4 * t23 + p_11_4 * t6 + p_9_4 * t15
    let t115: f32 = p_1_0 * t18 + p_10_0 * t29 + p_11_0 * t34 + p_9_0 * t36
    let t116: f32 = p_1_4 * t18 + p_10_4 * t29 + p_11_4 * t34 + p_9_4 * t36
    let t117: f32 = p_10_0 * t45 + p_11_0 * t44 + p_2_0 * t18 + p_9_0 * t47
    let t118: f32 = p_10_4 * t45 + p_11_4 * t44 + p_2_4 * t18 + p_9_4 * t47
    let t119: f32 = t56 * t96
    let t120: f32 = t60 * t97
    let t121: f32 = p_1_0 * t75 - p_12_0 * t57 - p_13_0 * t61 - p_14_0 * t64 + p_2_0 * t79 + p_3_0
    let t122: f32 = t63 * t98
    let t123: f32 = p_1_4 * t75 - p_12_4 * t57 - p_13_4 * t61 - p_14_4 * t64 + p_2_4 * t79 + p_3_4
    let t124: f32 = p_0_0 * t113 - p_12_0 * t110 - p_13_0 * t102 - p_14_0 * t108 +
        p_2_0 * t105 +
        p_4_0
    let t125: f32 = p_0_13 * t113 - p_12_13 * t110 - p_13_13 * t102 - p_14_13 * t108 +
        p_2_13 * t105 +
        p_4_13
    let t126: f32 = p_0_14 * t113 - p_12_14 * t110 - p_13_14 * t102 - p_14_14 * t108 +
        p_2_14 * t105 +
        p_4_14
    let t127: f32 = p_0_12 * t113 - p_12_12 * t110 - p_13_12 * t102 - p_14_12 * t108 +
        p_2_12 * t105 +
        p_4_12
    let t128: f32 = p_0_4 * t113 - p_12_4 * t110 - p_13_4 * t102 - p_14_4 * t108 +
        p_2_4 * t105 +
        p_4_4
    let t129: f32 = t100 + t55
    let t130: f32 = t129 * dt
    let t131: f32 = dt * (t67 * (t112 + t69) + t72 * (t111 + t65) + t74 * (t21 + t76))
    let t132: f32 = t73 * dt
    let t133: f32 = t66 * dt
    let t134: f32 = dt * (t107 * t72 + t109 * t67 + t74 * (t103 + t17 + t68))
    let t135: f32 = p_0_5 * t18 + p_10_5 * t23 + p_11_5 * t6 + p_9_5 * t15
    let t136: f32 = p_1_5 * t18 + p_10_5 * t29 + p_11_5 * t34 + p_9_5 * t36
    let t137: f32 = p_10_5 * t45 + p_11_5 * t44 + p_2_5 * t18 + p_9_5 * t47
    let t138: f32 = p_1_5 * t75 - p_12_5 * t57 - p_13_5 * t61 - p_14_5 * t64 + p_2_5 * t79 + p_3_5
    let t139: f32 = p_0_5 * t113 - p_12_5 * t110 - p_13_5 * t102 - p_14_5 * t108 +
        p_2_5 * t105 +
        p_4_5
    let t140: f32 = p_0_14 * t134 +
        p_1_14 * t131 - p_12_14 * t133 - p_13_14 * t132 - p_14_14 * t130 +
        p_5_14
    let t141: f32 = p_0_13 * t134 +
        p_1_13 * t131 - p_12_13 * t133 - p_13_13 * t132 - p_14_13 * t130 +
        p_5_13
    let t142: f32 = p_0_12 * t134 +
        p_1_12 * t131 - p_12_12 * t133 - p_13_12 * t132 - p_14_12 * t130 +
        p_5_12
    let t143: f32 = p_0_5 * t134 +
        p_1_5 * t131 - p_12_5 * t133 - p_13_5 * t132 - p_14_5 * t130 +
        p_5_5
    for k in 0..216 { f[o_res + k] = 0.0 }
    f[o_res + 0] = _sq(t15) * gyro_var +
        t15 * t27 +
        t18 * t26 +
        _sq(t23) * gyro_var +
        t23 * t25 +
        t24 * t6 +
        _sq(t6) * gyro_var
    f[o_res + 1] = t15 * t38 + t18 * t35 + t24 * t34 + t25 * t29 + t27 * t36 + t29 * t37 + t34 * t39
    f[o_res + 25] = t18 * t43 +
        _sq(t29) * gyro_var +
        t29 * t40 +
        _sq(t34) * gyro_var +
        t34 * t41 +
        _sq(t36) * gyro_var +
        t36 * t42
    f[o_res + 2] = t15 * t47 * gyro_var +
        t18 * t46 +
        t24 * t44 +
        t25 * t45 +
        t27 * t47 +
        t37 * t45 +
        t39 * t44
    f[o_res + 26] = t18 * t48 +
        t29 * t45 * gyro_var +
        t34 * t44 * gyro_var +
        t38 * t47 +
        t40 * t45 +
        t41 * t44 +
        t42 * t47
    f[o_res + 50] = t18 * t51 +
        _sq(t44) * gyro_var +
        t44 * t50 +
        _sq(t45) * gyro_var +
        t45 * t49 +
        _sq(t47) * gyro_var +
        t47 * t52
    f[o_res + 3] = t35 * t75 + t46 * t79 - t53 * t57 - t58 * t61 - t62 * t64 + t80
    f[o_res + 27] = t43 * t75 + t48 * t79 - t57 * t81 - t61 * t82 - t64 * t83 + t84
    f[o_res + 51] = t51 * t79 - t57 * t85 - t61 * t87 - t64 * t88 + t75 * t86 + t89
    f[o_res + 75] = _sq(t56) * t96 - t57 * t90 +
        _sq(t60) * t97 - t61 * t93 +
        _sq(t63) * t98 - t64 * t94 +
        t75 * t91 +
        t79 * t92 +
        t99
    f[o_res + 4] = -t102 * t58 + t105 * t46 - t108 * t62 - t110 * t53 + t113 * t26 + t114
    f[o_res + 28] = -t102 * t82 + t105 * t48 - t108 * t83 - t110 * t81 + t113 * t115 + t116
    f[o_res + 52] = -t102 * t87 + t105 * t51 - t108 * t88 - t110 * t85 + t113 * t117 + t118
    f[o_res + 76] = t101 * t120 - t102 * t93 +
        t105 * t92 +
        t107 * t122 - t108 * t94 +
        t109 * t119 - t110 * t90 +
        t113 * t121 +
        t123
    f[o_res + 100] = _sq(t101) * t97 - t102 * t125 +
        t105 * (p_0_2 * t113 - p_12_2 * t110 - p_13_2 * t102 - p_14_2 * t108 + p_2_2 * t105 + p_4_2) +
        _sq(t107) * t98 - t108 * t126 +
        _sq(t109) * t96 - t110 * t127 +
        t113 * t124 +
        t128
    f[o_res + 5] = -t130 * t62 + t131 * t35 - t132 * t58 - t133 * t53 + t134 * t26 + t135
    f[o_res + 29] = t115 * t134 - t130 * t83 + t131 * t43 - t132 * t82 - t133 * t81 + t136
    f[o_res + 53] = t117 * t134 - t130 * t88 + t131 * t86 - t132 * t87 - t133 * t85 + t137
    f[o_res + 77] = t119 * t66 +
        t120 * t73 +
        t121 * t134 +
        t122 * t129 - t130 * t94 +
        t131 * t91 - t132 * t93 - t133 * t90 +
        t138
    f[o_res + 101] = t101 * t73 * t97 +
        t107 * t129 * t98 +
        t109 * t66 * t96 +
        t124 * t134 - t125 * t132 - t126 * t130 - t127 * t133 +
        t131 * (p_0_1 * t113 - p_12_1 * t110 - p_13_1 * t102 - p_14_1 * t108 + p_2_1 * t105 + p_4_1) +
        t139
    f[o_res + 125] = _sq(t129) * t98 - t130 * t140 +
        t131 * (p_0_1 * t134 + p_1_1 * t131 - p_12_1 * t133 - p_13_1 * t132 - p_14_1 * t130 + p_5_1) - t132 * t141 - t133 * t142 +
        t134 * (p_0_0 * t134 + p_1_0 * t131 - p_12_0 * t133 - p_13_0 * t132 - p_14_0 * t130 + p_5_0) +
        t143 +
        _sq(t66) * t96 +
        _sq(t73) * t97
    f[o_res + 6] = p_0_6 * t18 + p_10_6 * t23 + p_11_6 * t6 + p_9_6 * t15 + t80 * dt
    f[o_res + 30] = p_1_6 * t18 + p_10_6 * t29 + p_11_6 * t34 + p_9_6 * t36 + t84 * dt
    f[o_res + 54] = p_10_6 * t45 + p_11_6 * t44 + p_2_6 * t18 + p_9_6 * t47 + t89 * dt
    f[o_res + 78] = p_1_6 * t75 - p_12_6 * t57 - p_13_6 * t61 - p_14_6 * t64 +
        p_2_6 * t79 +
        p_3_6 +
        t99 * dt
    f[o_res + 102] = p_0_6 * t113 - p_12_6 * t110 - p_13_6 * t102 - p_14_6 * t108 +
        p_2_6 * t105 +
        p_4_6 +
        dt * (p_0_3 * t113 - p_12_3 * t110 - p_13_3 * t102 - p_14_3 * t108 + p_2_3 * t105 + p_4_3)
    f[o_res + 126] = p_0_6 * t134 +
        p_1_6 * t131 - p_12_6 * t133 - p_13_6 * t132 - p_14_6 * t130 +
        p_5_6 +
        dt * (p_0_3 * t134 + p_1_3 * t131 - p_12_3 * t133 - p_13_3 * t132 - p_14_3 * t130 + p_5_3)
    f[o_res + 150] = p_3_6 * dt + p_6_6 + dt * (p_3_3 * dt + p_6_3)
    f[o_res + 7] = p_0_7 * t18 + p_10_7 * t23 + p_11_7 * t6 + p_9_7 * t15 + t114 * dt
    f[o_res + 31] = p_1_7 * t18 + p_10_7 * t29 + p_11_7 * t34 + p_9_7 * t36 + t116 * dt
    f[o_res + 55] = p_10_7 * t45 + p_11_7 * t44 + p_2_7 * t18 + p_9_7 * t47 + t118 * dt
    f[o_res + 79] = p_1_7 * t75 - p_12_7 * t57 - p_13_7 * t61 - p_14_7 * t64 +
        p_2_7 * t79 +
        p_3_7 +
        t123 * dt
    f[o_res + 103] = p_0_7 * t113 - p_12_7 * t110 - p_13_7 * t102 - p_14_7 * t108 +
        p_2_7 * t105 +
        p_4_7 +
        t128 * dt
    f[o_res + 127] = p_0_7 * t134 +
        p_1_7 * t131 - p_12_7 * t133 - p_13_7 * t132 - p_14_7 * t130 +
        p_5_7 +
        dt * (p_0_4 * t134 + p_1_4 * t131 - p_12_4 * t133 - p_13_4 * t132 - p_14_4 * t130 + p_5_4)
    f[o_res + 151] = p_3_7 * dt + p_6_7 + dt * (p_3_4 * dt + p_6_4)
    f[o_res + 175] = p_4_7 * dt + p_7_7 + dt * (p_4_4 * dt + p_7_4)
    f[o_res + 8] = p_0_8 * t18 + p_10_8 * t23 + p_11_8 * t6 + p_9_8 * t15 + t135 * dt
    f[o_res + 32] = p_1_8 * t18 + p_10_8 * t29 + p_11_8 * t34 + p_9_8 * t36 + t136 * dt
    f[o_res + 56] = p_10_8 * t45 + p_11_8 * t44 + p_2_8 * t18 + p_9_8 * t47 + t137 * dt
    f[o_res + 80] = p_1_8 * t75 - p_12_8 * t57 - p_13_8 * t61 - p_14_8 * t64 +
        p_2_8 * t79 +
        p_3_8 +
        t138 * dt
    f[o_res + 104] = p_0_8 * t113 - p_12_8 * t110 - p_13_8 * t102 - p_14_8 * t108 +
        p_2_8 * t105 +
        p_4_8 +
        t139 * dt
    f[o_res + 128] = p_0_8 * t134 +
        p_1_8 * t131 - p_12_8 * t133 - p_13_8 * t132 - p_14_8 * t130 +
        p_5_8 +
        t143 * dt
    f[o_res + 152] = p_3_8 * dt + p_6_8 + dt * (p_3_5 * dt + p_6_5)
    f[o_res + 176] = p_4_8 * dt + p_7_8 + dt * (p_4_5 * dt + p_7_5)
    f[o_res + 200] = p_5_8 * dt + p_8_8 + dt * (p_5_5 * dt + p_8_5)
    f[o_res + 9] = t27
    f[o_res + 33] = t42
    f[o_res + 57] = t52
    f[o_res + 81] = p_1_9 * t75 - p_12_9 * t57 - p_13_9 * t61 - p_14_9 * t64 + p_2_9 * t79 + p_3_9
    f[o_res + 105] = p_0_9 * t113 - p_12_9 * t110 - p_13_9 * t102 - p_14_9 * t108 +
        p_2_9 * t105 +
        p_4_9
    f[o_res + 129] = p_0_9 * t134 +
        p_1_9 * t131 - p_12_9 * t133 - p_13_9 * t132 - p_14_9 * t130 +
        p_5_9
    f[o_res + 153] = p_3_9 * dt + p_6_9
    f[o_res + 177] = p_4_9 * dt + p_7_9
    f[o_res + 201] = p_5_9 * dt + p_8_9
    f[o_res + 10] = t25
    f[o_res + 34] = t40
    f[o_res + 58] = t49
    f[o_res + 82] = p_1_10 * t75 - p_12_10 * t57 - p_13_10 * t61 - p_14_10 * t64 +
        p_2_10 * t79 +
        p_3_10
    f[o_res + 106] = p_0_10 * t113 - p_12_10 * t110 - p_13_10 * t102 - p_14_10 * t108 +
        p_2_10 * t105 +
        p_4_10
    f[o_res + 130] = p_0_10 * t134 +
        p_1_10 * t131 - p_12_10 * t133 - p_13_10 * t132 - p_14_10 * t130 +
        p_5_10
    f[o_res + 154] = p_3_10 * dt + p_6_10
    f[o_res + 178] = p_4_10 * dt + p_7_10
    f[o_res + 202] = p_5_10 * dt + p_8_10
    f[o_res + 11] = t24
    f[o_res + 35] = t41
    f[o_res + 59] = t50
    f[o_res + 83] = p_1_11 * t75 - p_12_11 * t57 - p_13_11 * t61 - p_14_11 * t64 +
        p_2_11 * t79 +
        p_3_11
    f[o_res + 107] = p_0_11 * t113 - p_12_11 * t110 - p_13_11 * t102 - p_14_11 * t108 +
        p_2_11 * t105 +
        p_4_11
    f[o_res + 131] = p_0_11 * t134 +
        p_1_11 * t131 - p_12_11 * t133 - p_13_11 * t132 - p_14_11 * t130 +
        p_5_11
    f[o_res + 155] = p_3_11 * dt + p_6_11
    f[o_res + 179] = p_4_11 * dt + p_7_11
    f[o_res + 203] = p_5_11 * dt + p_8_11
    f[o_res + 12] = t53
    f[o_res + 36] = t81
    f[o_res + 60] = t85
    f[o_res + 84] = t90
    f[o_res + 108] = t127
    f[o_res + 132] = t142
    f[o_res + 156] = p_3_12 * dt + p_6_12
    f[o_res + 180] = p_4_12 * dt + p_7_12
    f[o_res + 204] = p_5_12 * dt + p_8_12
    f[o_res + 13] = t58
    f[o_res + 37] = t82
    f[o_res + 61] = t87
    f[o_res + 85] = t93
    f[o_res + 109] = t125
    f[o_res + 133] = t141
    f[o_res + 157] = p_3_13 * dt + p_6_13
    f[o_res + 181] = p_4_13 * dt + p_7_13
    f[o_res + 205] = p_5_13 * dt + p_8_13
    f[o_res + 14] = t62
    f[o_res + 38] = t83
    f[o_res + 62] = t88
    f[o_res + 86] = t94
    f[o_res + 110] = t126
    f[o_res + 134] = t140
    f[o_res + 158] = p_3_14 * dt + p_6_14
    f[o_res + 182] = p_4_14 * dt + p_7_14
    f[o_res + 206] = p_5_14 * dt + p_8_14
    f[o_res + 15] = p_0_15 * t18 + p_10_15 * t23 + p_11_15 * t6 + p_9_15 * t15
    f[o_res + 39] = p_1_15 * t18 + p_10_15 * t29 + p_11_15 * t34 + p_9_15 * t36
    f[o_res + 63] = p_10_15 * t45 + p_11_15 * t44 + p_2_15 * t18 + p_9_15 * t47
    f[o_res + 87] = p_1_15 * t75 - p_12_15 * t57 - p_13_15 * t61 - p_14_15 * t64 +
        p_2_15 * t79 +
        p_3_15
    f[o_res + 111] = p_0_15 * t113 - p_12_15 * t110 - p_13_15 * t102 - p_14_15 * t108 +
        p_2_15 * t105 +
        p_4_15
    f[o_res + 135] = p_0_15 * t134 +
        p_1_15 * t131 - p_12_15 * t133 - p_13_15 * t132 - p_14_15 * t130 +
        p_5_15
    f[o_res + 159] = p_3_15 * dt + p_6_15
    f[o_res + 183] = p_4_15 * dt + p_7_15
    f[o_res + 207] = p_5_15 * dt + p_8_15
    f[o_res + 16] = p_0_16 * t18 + p_10_16 * t23 + p_11_16 * t6 + p_9_16 * t15
    f[o_res + 40] = p_1_16 * t18 + p_10_16 * t29 + p_11_16 * t34 + p_9_16 * t36
    f[o_res + 64] = p_10_16 * t45 + p_11_16 * t44 + p_2_16 * t18 + p_9_16 * t47
    f[o_res + 88] = p_1_16 * t75 - p_12_16 * t57 - p_13_16 * t61 - p_14_16 * t64 +
        p_2_16 * t79 +
        p_3_16
    f[o_res + 112] = p_0_16 * t113 - p_12_16 * t110 - p_13_16 * t102 - p_14_16 * t108 +
        p_2_16 * t105 +
        p_4_16
    f[o_res + 136] = p_0_16 * t134 +
        p_1_16 * t131 - p_12_16 * t133 - p_13_16 * t132 - p_14_16 * t130 +
        p_5_16
    f[o_res + 160] = p_3_16 * dt + p_6_16
    f[o_res + 184] = p_4_16 * dt + p_7_16
    f[o_res + 208] = p_5_16 * dt + p_8_16
    f[o_res + 17] = p_0_17 * t18 + p_10_17 * t23 + p_11_17 * t6 + p_9_17 * t15
    f[o_res + 41] = p_1_17 * t18 + p_10_17 * t29 + p_11_17 * t34 + p_9_17 * t36
    f[o_res + 65] = p_10_17 * t45 + p_11_17 * t44 + p_2_17 * t18 + p_9_17 * t47
    f[o_res + 89] = p_1_17 * t75 - p_12_17 * t57 - p_13_17 * t61 - p_14_17 * t64 +
        p_2_17 * t79 +
        p_3_17
    f[o_res + 113] = p_0_17 * t113 - p_12_17 * t110 - p_13_17 * t102 - p_14_17 * t108 +
        p_2_17 * t105 +
        p_4_17
    f[o_res + 137] = p_0_17 * t134 +
        p_1_17 * t131 - p_12_17 * t133 - p_13_17 * t132 - p_14_17 * t130 +
        p_5_17
    f[o_res + 161] = p_3_17 * dt + p_6_17
    f[o_res + 185] = p_4_17 * dt + p_7_17
    f[o_res + 209] = p_5_17 * dt + p_8_17
    f[o_res + 18] = p_0_18 * t18 + p_10_18 * t23 + p_11_18 * t6 + p_9_18 * t15
    f[o_res + 42] = p_1_18 * t18 + p_10_18 * t29 + p_11_18 * t34 + p_9_18 * t36
    f[o_res + 66] = p_10_18 * t45 + p_11_18 * t44 + p_2_18 * t18 + p_9_18 * t47
    f[o_res + 90] = p_1_18 * t75 - p_12_18 * t57 - p_13_18 * t61 - p_14_18 * t64 +
        p_2_18 * t79 +
        p_3_18
    f[o_res + 114] = p_0_18 * t113 - p_12_18 * t110 - p_13_18 * t102 - p_14_18 * t108 +
        p_2_18 * t105 +
        p_4_18
    f[o_res + 138] = p_0_18 * t134 +
        p_1_18 * t131 - p_12_18 * t133 - p_13_18 * t132 - p_14_18 * t130 +
        p_5_18
    f[o_res + 162] = p_3_18 * dt + p_6_18
    f[o_res + 186] = p_4_18 * dt + p_7_18
    f[o_res + 210] = p_5_18 * dt + p_8_18
    f[o_res + 19] = p_0_19 * t18 + p_10_19 * t23 + p_11_19 * t6 + p_9_19 * t15
    f[o_res + 43] = p_1_19 * t18 + p_10_19 * t29 + p_11_19 * t34 + p_9_19 * t36
    f[o_res + 67] = p_10_19 * t45 + p_11_19 * t44 + p_2_19 * t18 + p_9_19 * t47
    f[o_res + 91] = p_1_19 * t75 - p_12_19 * t57 - p_13_19 * t61 - p_14_19 * t64 +
        p_2_19 * t79 +
        p_3_19
    f[o_res + 115] = p_0_19 * t113 - p_12_19 * t110 - p_13_19 * t102 - p_14_19 * t108 +
        p_2_19 * t105 +
        p_4_19
    f[o_res + 139] = p_0_19 * t134 +
        p_1_19 * t131 - p_12_19 * t133 - p_13_19 * t132 - p_14_19 * t130 +
        p_5_19
    f[o_res + 163] = p_3_19 * dt + p_6_19
    f[o_res + 187] = p_4_19 * dt + p_7_19
    f[o_res + 211] = p_5_19 * dt + p_8_19
    f[o_res + 20] = p_0_20 * t18 + p_10_20 * t23 + p_11_20 * t6 + p_9_20 * t15
    f[o_res + 44] = p_1_20 * t18 + p_10_20 * t29 + p_11_20 * t34 + p_9_20 * t36
    f[o_res + 68] = p_10_20 * t45 + p_11_20 * t44 + p_2_20 * t18 + p_9_20 * t47
    f[o_res + 92] = p_1_20 * t75 - p_12_20 * t57 - p_13_20 * t61 - p_14_20 * t64 +
        p_2_20 * t79 +
        p_3_20
    f[o_res + 116] = p_0_20 * t113 - p_12_20 * t110 - p_13_20 * t102 - p_14_20 * t108 +
        p_2_20 * t105 +
        p_4_20
    f[o_res + 140] = p_0_20 * t134 +
        p_1_20 * t131 - p_12_20 * t133 - p_13_20 * t132 - p_14_20 * t130 +
        p_5_20
    f[o_res + 164] = p_3_20 * dt + p_6_20
    f[o_res + 188] = p_4_20 * dt + p_7_20
    f[o_res + 212] = p_5_20 * dt + p_8_20
    f[o_res + 21] = p_0_21 * t18 + p_10_21 * t23 + p_11_21 * t6 + p_9_21 * t15
    f[o_res + 45] = p_1_21 * t18 + p_10_21 * t29 + p_11_21 * t34 + p_9_21 * t36
    f[o_res + 69] = p_10_21 * t45 + p_11_21 * t44 + p_2_21 * t18 + p_9_21 * t47
    f[o_res + 93] = p_1_21 * t75 - p_12_21 * t57 - p_13_21 * t61 - p_14_21 * t64 +
        p_2_21 * t79 +
        p_3_21
    f[o_res + 117] = p_0_21 * t113 - p_12_21 * t110 - p_13_21 * t102 - p_14_21 * t108 +
        p_2_21 * t105 +
        p_4_21
    f[o_res + 141] = p_0_21 * t134 +
        p_1_21 * t131 - p_12_21 * t133 - p_13_21 * t132 - p_14_21 * t130 +
        p_5_21
    f[o_res + 165] = p_3_21 * dt + p_6_21
    f[o_res + 189] = p_4_21 * dt + p_7_21
    f[o_res + 213] = p_5_21 * dt + p_8_21
    f[o_res + 22] = p_0_22 * t18 + p_10_22 * t23 + p_11_22 * t6 + p_9_22 * t15
    f[o_res + 46] = p_1_22 * t18 + p_10_22 * t29 + p_11_22 * t34 + p_9_22 * t36
    f[o_res + 70] = p_10_22 * t45 + p_11_22 * t44 + p_2_22 * t18 + p_9_22 * t47
    f[o_res + 94] = p_1_22 * t75 - p_12_22 * t57 - p_13_22 * t61 - p_14_22 * t64 +
        p_2_22 * t79 +
        p_3_22
    f[o_res + 118] = p_0_22 * t113 - p_12_22 * t110 - p_13_22 * t102 - p_14_22 * t108 +
        p_2_22 * t105 +
        p_4_22
    f[o_res + 142] = p_0_22 * t134 +
        p_1_22 * t131 - p_12_22 * t133 - p_13_22 * t132 - p_14_22 * t130 +
        p_5_22
    f[o_res + 166] = p_3_22 * dt + p_6_22
    f[o_res + 190] = p_4_22 * dt + p_7_22
    f[o_res + 214] = p_5_22 * dt + p_8_22
    f[o_res + 23] = p_0_23 * t18 + p_10_23 * t23 + p_11_23 * t6 + p_9_23 * t15
    f[o_res + 47] = p_1_23 * t18 + p_10_23 * t29 + p_11_23 * t34 + p_9_23 * t36
    f[o_res + 71] = p_10_23 * t45 + p_11_23 * t44 + p_2_23 * t18 + p_9_23 * t47
    f[o_res + 95] = p_1_23 * t75 - p_12_23 * t57 - p_13_23 * t61 - p_14_23 * t64 +
        p_2_23 * t79 +
        p_3_23
    f[o_res + 119] = p_0_23 * t113 - p_12_23 * t110 - p_13_23 * t102 - p_14_23 * t108 +
        p_2_23 * t105 +
        p_4_23
    f[o_res + 143] = p_0_23 * t134 +
        p_1_23 * t131 - p_12_23 * t133 - p_13_23 * t132 - p_14_23 * t130 +
        p_5_23
    f[o_res + 167] = p_3_23 * dt + p_6_23
    f[o_res + 191] = p_4_23 * dt + p_7_23
    f[o_res + 215] = p_5_23 * dt + p_8_23
}

fn sym_compute_mag_innov_innov_var_and_hx(
    f: list[float],
    state: int,
    p: int,
    meas: int,
    R: f32,
    epsilon: f32,
    o_innov: int,
    o_innov_var: int,
    o_Hx: int
) -> void {
    let p_0_0: f32 = f[p + 0]
    let p_0_1: f32 = f[p + 1]
    let p_0_2: f32 = f[p + 2]
    let p_0_15: f32 = f[p + 15]
    let p_0_16: f32 = f[p + 16]
    let p_0_17: f32 = f[p + 17]
    let p_0_18: f32 = f[p + 18]
    let p_0_19: f32 = f[p + 19]
    let p_0_20: f32 = f[p + 20]
    let p_1_0: f32 = f[p + 24]
    let p_1_1: f32 = f[p + 25]
    let p_1_2: f32 = f[p + 26]
    let p_1_15: f32 = f[p + 39]
    let p_1_16: f32 = f[p + 40]
    let p_1_17: f32 = f[p + 41]
    let p_1_18: f32 = f[p + 42]
    let p_1_19: f32 = f[p + 43]
    let p_1_20: f32 = f[p + 44]
    let p_2_0: f32 = f[p + 48]
    let p_2_1: f32 = f[p + 49]
    let p_2_2: f32 = f[p + 50]
    let p_2_15: f32 = f[p + 63]
    let p_2_16: f32 = f[p + 64]
    let p_2_17: f32 = f[p + 65]
    let p_2_18: f32 = f[p + 66]
    let p_2_19: f32 = f[p + 67]
    let p_2_20: f32 = f[p + 68]
    let p_15_0: f32 = f[p + 360]
    let p_15_1: f32 = f[p + 361]
    let p_15_2: f32 = f[p + 362]
    let p_15_15: f32 = f[p + 375]
    let p_15_16: f32 = f[p + 376]
    let p_15_17: f32 = f[p + 377]
    let p_15_18: f32 = f[p + 378]
    let p_15_19: f32 = f[p + 379]
    let p_15_20: f32 = f[p + 380]
    let p_16_0: f32 = f[p + 384]
    let p_16_1: f32 = f[p + 385]
    let p_16_2: f32 = f[p + 386]
    let p_16_15: f32 = f[p + 399]
    let p_16_16: f32 = f[p + 400]
    let p_16_17: f32 = f[p + 401]
    let p_16_18: f32 = f[p + 402]
    let p_16_19: f32 = f[p + 403]
    let p_16_20: f32 = f[p + 404]
    let p_17_0: f32 = f[p + 408]
    let p_17_1: f32 = f[p + 409]
    let p_17_2: f32 = f[p + 410]
    let p_17_15: f32 = f[p + 423]
    let p_17_16: f32 = f[p + 424]
    let p_17_17: f32 = f[p + 425]
    let p_17_18: f32 = f[p + 426]
    let p_17_19: f32 = f[p + 427]
    let p_17_20: f32 = f[p + 428]
    let p_18_0: f32 = f[p + 432]
    let p_18_1: f32 = f[p + 433]
    let p_18_2: f32 = f[p + 434]
    let p_18_15: f32 = f[p + 447]
    let p_18_16: f32 = f[p + 448]
    let p_18_17: f32 = f[p + 449]
    let p_18_18: f32 = f[p + 450]
    let p_19_0: f32 = f[p + 456]
    let p_19_1: f32 = f[p + 457]
    let p_19_2: f32 = f[p + 458]
    let p_19_15: f32 = f[p + 471]
    let p_19_16: f32 = f[p + 472]
    let p_19_17: f32 = f[p + 473]
    let p_19_19: f32 = f[p + 475]
    let p_20_0: f32 = f[p + 480]
    let p_20_1: f32 = f[p + 481]
    let p_20_2: f32 = f[p + 482]
    let p_20_15: f32 = f[p + 495]
    let p_20_16: f32 = f[p + 496]
    let p_20_17: f32 = f[p + 497]
    let p_20_20: f32 = f[p + 500]
    let meas_0: f32 = f[meas + 0]
    let meas_1: f32 = f[meas + 1]
    let meas_2: f32 = f[meas + 2]
    let state_0: f32 = f[state + 0]
    let state_1: f32 = f[state + 1]
    let state_2: f32 = f[state + 2]
    let state_3: f32 = f[state + 3]
    let state_16: f32 = f[state + 16]
    let state_17: f32 = f[state + 17]
    let state_18: f32 = f[state + 18]
    let state_19: f32 = f[state + 19]
    let state_20: f32 = f[state + 20]
    let state_21: f32 = f[state + 21]
    let t0: f32 = -2.0 * _sq(state_3)
    let t1: f32 = 1.0 - 2.0 * _sq(state_2)
    let t2: f32 = t0 + t1
    let t3: f32 = 2.0 * state_3
    let t4: f32 = t3 * state_0
    let t5: f32 = 2.0 * state_2
    let t6: f32 = t5 * state_1
    let t7: f32 = t4 + t6
    let t8: f32 = t5 * state_0
    let t9: f32 = 2.0 * state_1
    let t10: f32 = t9 * state_3
    let t11: f32 = t10 - t8
    let t12: f32 = -2.0 * _sq(state_1)
    let t13: f32 = t0 + t12 + 1.0
    let t14: f32 = t5 * state_3
    let t15: f32 = t9 * state_0
    let t16: f32 = t14 + t15
    let t17: f32 = -t4 + t6
    let t18: f32 = t1 + t12
    let t19: f32 = t14 - t15
    let t20: f32 = t10 + t8
    let t21: f32 = t3 * state_18
    let t22: f32 = t5 * state_17
    let t23: f32 = t21 + t22
    let t24: f32 = 0.5 * state_2
    let t25: f32 = 2.0 * state_17
    let t26: f32 = t25 * state_3
    let t27: f32 = t5 * state_18
    let t28: f32 = t26 - t27
    let t29: f32 = 0.5 * t28
    let t30: f32 = 4.0 * state_2
    let t31: f32 = t9 * state_17
    let t32: f32 = 2.0 * state_0
    let t33: f32 = t32 * state_18
    let t34: f32 = -t30 * state_16 + t31 - t33
    let t35: f32 = 0.5 * state_1
    let t36: f32 = t9 * state_18
    let t37: f32 = t25 * state_0
    let t38: f32 = 0.5 * t36 + 0.5 * t37 - 2.0 * state_16 * state_3
    let t39: f32 = -t23 * t24 - t29 * state_3 + t34 * t35 + t38 * state_0
    let t40: f32 = 0.5 * t23
    let t41: f32 = 0.5 * state_0
    let t42: f32 = -t24 * t28 + t34 * t41 - t38 * state_1 + t40 * state_3
    let t43: f32 = 0.5 * state_3
    let t44: f32 = -t29 * state_1 - t34 * t43 + t38 * state_2 + t40 * state_0
    let t45: f32 = t3 * state_16
    let t46: f32 = t36 - t45
    let t47: f32 = 0.5 * t46
    let t48: f32 = t9 * state_16
    let t49: f32 = 0.5 * t21 + 0.5 * t48
    let t50: f32 = t5 * state_16
    let t51: f32 = 4.0 * state_17
    let t52: f32 = t33 + t50 - t51 * state_1
    let t53: f32 = t32 * state_16
    let t54: f32 = t27 - t51 * state_3 - t53
    let t55: f32 = t24 * t54 + t41 * t52 - t47 * state_1 - t49 * state_3
    let t56: f32 = -t24 * t52 + t41 * t54 - t47 * state_3 + t49 * state_1
    let t57: f32 = -t24 * t46 - t35 * t54 + t43 * t52 + t49 * state_0
    let t58: f32 = -t31 + t50
    let t59: f32 = 0.5 * t58
    let t60: f32 = t22 + t48
    let t61: f32 = 0.5 * t60
    let t62: f32 = t26 - t30 * state_18 + t53
    let t63: f32 = -0.5 * t37 + 0.5 * t45 - 2.0 * state_1 * state_18
    let t64: f32 = t35 * t62 - t59 * state_3 + t61 * state_0 - t63 * state_2
    let t65: f32 = 0.5 * t62
    let t66: f32 = t24 * t60 - t59 * state_1 + t63 * state_0 - t65 * state_3
    let t67: f32 = -t24 * t58 - t61 * state_1 + t63 * state_3 + t65 * state_0
    f[o_innov + 0] = t11 * state_18 + t2 * state_16 + t7 * state_17 - meas_0 + state_19
    f[o_innov + 1] = t13 * state_17 + t16 * state_18 + t17 * state_16 - meas_1 + state_20
    f[o_innov + 2] = t18 * state_18 + t19 * state_17 + t20 * state_16 - meas_2 + state_21
    f[o_innov_var + 0] = p_0_18 * t44 +
        p_1_18 * t42 +
        p_15_18 * t2 +
        p_16_18 * t7 +
        p_17_18 * t11 +
        p_18_18 +
        p_2_18 * t39 +
        R +
        t11 * (p_0_17 * t44 + p_1_17 * t42 + p_15_17 * t2 + p_16_17 * t7 + p_17_17 * t11 + p_18_17 + p_2_17 * t39) +
        t2 * (p_0_15 * t44 + p_1_15 * t42 + p_15_15 * t2 + p_16_15 * t7 + p_17_15 * t11 + p_18_15 + p_2_15 * t39) +
        t39 * (p_0_2 * t44 + p_1_2 * t42 + p_15_2 * t2 + p_16_2 * t7 + p_17_2 * t11 + p_18_2 + p_2_2 * t39) +
        t42 * (p_0_1 * t44 + p_1_1 * t42 + p_15_1 * t2 + p_16_1 * t7 + p_17_1 * t11 + p_18_1 + p_2_1 * t39) +
        t44 * (p_0_0 * t44 + p_1_0 * t42 + p_15_0 * t2 + p_16_0 * t7 + p_17_0 * t11 + p_18_0 + p_2_0 * t39) +
        t7 * (p_0_16 * t44 + p_1_16 * t42 + p_15_16 * t2 + p_16_16 * t7 + p_17_16 * t11 + p_18_16 + p_2_16 * t39)
    f[o_innov_var + 1] = p_0_19 * t55 +
        p_1_19 * t57 +
        p_15_19 * t17 +
        p_16_19 * t13 +
        p_17_19 * t16 +
        p_19_19 +
        p_2_19 * t56 +
        R +
        t13 * (p_0_16 * t55 + p_1_16 * t57 + p_15_16 * t17 + p_16_16 * t13 + p_17_16 * t16 + p_19_16 + p_2_16 * t56) +
        t16 * (p_0_17 * t55 + p_1_17 * t57 + p_15_17 * t17 + p_16_17 * t13 + p_17_17 * t16 + p_19_17 + p_2_17 * t56) +
        t17 * (p_0_15 * t55 + p_1_15 * t57 + p_15_15 * t17 + p_16_15 * t13 + p_17_15 * t16 + p_19_15 + p_2_15 * t56) +
        t55 * (p_0_0 * t55 + p_1_0 * t57 + p_15_0 * t17 + p_16_0 * t13 + p_17_0 * t16 + p_19_0 + p_2_0 * t56) +
        t56 * (p_0_2 * t55 + p_1_2 * t57 + p_15_2 * t17 + p_16_2 * t13 + p_17_2 * t16 + p_19_2 + p_2_2 * t56) +
        t57 * (p_0_1 * t55 + p_1_1 * t57 + p_15_1 * t17 + p_16_1 * t13 + p_17_1 * t16 + p_19_1 + p_2_1 * t56)
    f[o_innov_var + 2] = p_0_20 * t66 +
        p_1_20 * t67 +
        p_15_20 * t20 +
        p_16_20 * t19 +
        p_17_20 * t18 +
        p_2_20 * t64 +
        p_20_20 +
        R +
        t18 * (p_0_17 * t66 + p_1_17 * t67 + p_15_17 * t20 + p_16_17 * t19 + p_17_17 * t18 + p_2_17 * t64 + p_20_17) +
        t19 * (p_0_16 * t66 + p_1_16 * t67 + p_15_16 * t20 + p_16_16 * t19 + p_17_16 * t18 + p_2_16 * t64 + p_20_16) +
        t20 * (p_0_15 * t66 + p_1_15 * t67 + p_15_15 * t20 + p_16_15 * t19 + p_17_15 * t18 + p_2_15 * t64 + p_20_15) +
        t64 * (p_0_2 * t66 + p_1_2 * t67 + p_15_2 * t20 + p_16_2 * t19 + p_17_2 * t18 + p_2_2 * t64 + p_20_2) +
        t66 * (p_0_0 * t66 + p_1_0 * t67 + p_15_0 * t20 + p_16_0 * t19 + p_17_0 * t18 + p_2_0 * t64 + p_20_0) +
        t67 * (p_0_1 * t66 + p_1_1 * t67 + p_15_1 * t20 + p_16_1 * t19 + p_17_1 * t18 + p_2_1 * t64 + p_20_1)
    for k in 0..24 { f[o_Hx + k] = 0.0 }
    f[o_Hx + 0] = t44
    f[o_Hx + 1] = t42
    f[o_Hx + 2] = t39
    f[o_Hx + 15] = t2
    f[o_Hx + 16] = t7
    f[o_Hx + 17] = t11
    f[o_Hx + 18] = 1.0
}

fn sym_compute_mag_y_innov_var_and_h(
    f: list[float],
    state: int,
    p: int,
    R: f32,
    epsilon: f32,
    o_innov_var: int,
    o_H: int
) -> void {
    let p_0_0: f32 = f[p + 0]
    let p_0_1: f32 = f[p + 1]
    let p_0_2: f32 = f[p + 2]
    let p_0_15: f32 = f[p + 15]
    let p_0_16: f32 = f[p + 16]
    let p_0_17: f32 = f[p + 17]
    let p_0_19: f32 = f[p + 19]
    let p_1_0: f32 = f[p + 24]
    let p_1_1: f32 = f[p + 25]
    let p_1_2: f32 = f[p + 26]
    let p_1_15: f32 = f[p + 39]
    let p_1_16: f32 = f[p + 40]
    let p_1_17: f32 = f[p + 41]
    let p_1_19: f32 = f[p + 43]
    let p_2_0: f32 = f[p + 48]
    let p_2_1: f32 = f[p + 49]
    let p_2_2: f32 = f[p + 50]
    let p_2_15: f32 = f[p + 63]
    let p_2_16: f32 = f[p + 64]
    let p_2_17: f32 = f[p + 65]
    let p_2_19: f32 = f[p + 67]
    let p_15_0: f32 = f[p + 360]
    let p_15_1: f32 = f[p + 361]
    let p_15_2: f32 = f[p + 362]
    let p_15_15: f32 = f[p + 375]
    let p_15_16: f32 = f[p + 376]
    let p_15_17: f32 = f[p + 377]
    let p_15_19: f32 = f[p + 379]
    let p_16_0: f32 = f[p + 384]
    let p_16_1: f32 = f[p + 385]
    let p_16_2: f32 = f[p + 386]
    let p_16_15: f32 = f[p + 399]
    let p_16_16: f32 = f[p + 400]
    let p_16_17: f32 = f[p + 401]
    let p_16_19: f32 = f[p + 403]
    let p_17_0: f32 = f[p + 408]
    let p_17_1: f32 = f[p + 409]
    let p_17_2: f32 = f[p + 410]
    let p_17_15: f32 = f[p + 423]
    let p_17_16: f32 = f[p + 424]
    let p_17_17: f32 = f[p + 425]
    let p_17_19: f32 = f[p + 427]
    let p_19_0: f32 = f[p + 456]
    let p_19_1: f32 = f[p + 457]
    let p_19_2: f32 = f[p + 458]
    let p_19_15: f32 = f[p + 471]
    let p_19_16: f32 = f[p + 472]
    let p_19_17: f32 = f[p + 473]
    let p_19_19: f32 = f[p + 475]
    let state_0: f32 = f[state + 0]
    let state_1: f32 = f[state + 1]
    let state_2: f32 = f[state + 2]
    let state_3: f32 = f[state + 3]
    let state_16: f32 = f[state + 16]
    let state_17: f32 = f[state + 17]
    let state_18: f32 = f[state + 18]
    let t0: f32 = 2.0 * state_2
    let t1: f32 = 2.0 * state_1
    let t2: f32 = t0 * state_3 + t1 * state_0
    let t3: f32 = 2.0 * state_3
    let t4: f32 = t0 * state_1 - t3 * state_0
    let t5: f32 = -2.0 * _sq(state_1) - 2.0 * _sq(state_3) + 1.0
    let t6: f32 = t1 * state_18 - t3 * state_16
    let t7: f32 = 0.5 * t6
    let t8: f32 = 0.5 * t1 * state_16 + 0.5 * t3 * state_18
    let t9: f32 = 4.0 * state_17
    let t10: f32 = 2.0 * state_0
    let t11: f32 = t0 * state_16 + t10 * state_18 - t9 * state_1
    let t12: f32 = 0.5 * t11
    let t13: f32 = 0.5 * t0 * state_18 - 0.5 * t10 * state_16 - 0.5 * t9 * state_3
    let t14: f32 = t12 * state_0 + t13 * state_2 - t7 * state_1 - t8 * state_3
    let t15: f32 = 0.5 * state_2
    let t16: f32 = -t11 * t15 + t13 * state_0 - t7 * state_3 + t8 * state_1
    let t17: f32 = t12 * state_3 - t13 * state_1 - t15 * t6 + t8 * state_0
    let innov_var_v: f32 = p_0_19 * t14 +
        p_1_19 * t17 +
        p_15_19 * t4 +
        p_16_19 * t5 +
        p_17_19 * t2 +
        p_19_19 +
        p_2_19 * t16 +
        R +
        t14 * (p_0_0 * t14 + p_1_0 * t17 + p_15_0 * t4 + p_16_0 * t5 + p_17_0 * t2 + p_19_0 + p_2_0 * t16) +
        t16 * (p_0_2 * t14 + p_1_2 * t17 + p_15_2 * t4 + p_16_2 * t5 + p_17_2 * t2 + p_19_2 + p_2_2 * t16) +
        t17 * (p_0_1 * t14 + p_1_1 * t17 + p_15_1 * t4 + p_16_1 * t5 + p_17_1 * t2 + p_19_1 + p_2_1 * t16) +
        t2 * (p_0_17 * t14 + p_1_17 * t17 + p_15_17 * t4 + p_16_17 * t5 + p_17_17 * t2 + p_19_17 + p_2_17 * t16) +
        t4 * (p_0_15 * t14 + p_1_15 * t17 + p_15_15 * t4 + p_16_15 * t5 + p_17_15 * t2 + p_19_15 + p_2_15 * t16) +
        t5 * (p_0_16 * t14 + p_1_16 * t17 + p_15_16 * t4 + p_16_16 * t5 + p_17_16 * t2 + p_19_16 + p_2_16 * t16)
    f[o_innov_var] = innov_var_v
    for k in 0..24 { f[o_H + k] = 0.0 }
    f[o_H + 0] = t14
    f[o_H + 1] = t17
    f[o_H + 2] = t16
    f[o_H + 15] = t4
    f[o_H + 16] = t5
    f[o_H + 17] = t2
    f[o_H + 19] = 1.0
}

fn sym_compute_mag_z_innov_var_and_h(
    f: list[float],
    state: int,
    p: int,
    R: f32,
    epsilon: f32,
    o_innov_var: int,
    o_H: int
) -> void {
    let p_0_0: f32 = f[p + 0]
    let p_0_1: f32 = f[p + 1]
    let p_0_2: f32 = f[p + 2]
    let p_0_15: f32 = f[p + 15]
    let p_0_16: f32 = f[p + 16]
    let p_0_17: f32 = f[p + 17]
    let p_0_20: f32 = f[p + 20]
    let p_1_0: f32 = f[p + 24]
    let p_1_1: f32 = f[p + 25]
    let p_1_2: f32 = f[p + 26]
    let p_1_15: f32 = f[p + 39]
    let p_1_16: f32 = f[p + 40]
    let p_1_17: f32 = f[p + 41]
    let p_1_20: f32 = f[p + 44]
    let p_2_0: f32 = f[p + 48]
    let p_2_1: f32 = f[p + 49]
    let p_2_2: f32 = f[p + 50]
    let p_2_15: f32 = f[p + 63]
    let p_2_16: f32 = f[p + 64]
    let p_2_17: f32 = f[p + 65]
    let p_2_20: f32 = f[p + 68]
    let p_15_0: f32 = f[p + 360]
    let p_15_1: f32 = f[p + 361]
    let p_15_2: f32 = f[p + 362]
    let p_15_15: f32 = f[p + 375]
    let p_15_16: f32 = f[p + 376]
    let p_15_17: f32 = f[p + 377]
    let p_15_20: f32 = f[p + 380]
    let p_16_0: f32 = f[p + 384]
    let p_16_1: f32 = f[p + 385]
    let p_16_2: f32 = f[p + 386]
    let p_16_15: f32 = f[p + 399]
    let p_16_16: f32 = f[p + 400]
    let p_16_17: f32 = f[p + 401]
    let p_16_20: f32 = f[p + 404]
    let p_17_0: f32 = f[p + 408]
    let p_17_1: f32 = f[p + 409]
    let p_17_2: f32 = f[p + 410]
    let p_17_15: f32 = f[p + 423]
    let p_17_16: f32 = f[p + 424]
    let p_17_17: f32 = f[p + 425]
    let p_17_20: f32 = f[p + 428]
    let p_20_0: f32 = f[p + 480]
    let p_20_1: f32 = f[p + 481]
    let p_20_2: f32 = f[p + 482]
    let p_20_15: f32 = f[p + 495]
    let p_20_16: f32 = f[p + 496]
    let p_20_17: f32 = f[p + 497]
    let p_20_20: f32 = f[p + 500]
    let state_0: f32 = f[state + 0]
    let state_1: f32 = f[state + 1]
    let state_2: f32 = f[state + 2]
    let state_3: f32 = f[state + 3]
    let state_16: f32 = f[state + 16]
    let state_17: f32 = f[state + 17]
    let state_18: f32 = f[state + 18]
    let t0: f32 = 2.0 * state_16
    let t1: f32 = 2.0 * state_17
    let t2: f32 = 0.5 * t0 * state_2 - 0.5 * t1 * state_1
    let t3: f32 = 2.0 * state_1
    let t4: f32 = 0.5 * t1 * state_2 + 0.5 * t3 * state_16
    let t5: f32 = 4.0 * state_18
    let t6: f32 = 0.5 * t0 * state_0 + 0.5 * t1 * state_3 - 0.5 * t5 * state_2
    let t7: f32 = 0.5 * t0 * state_3 - 0.5 * t1 * state_0 - 0.5 * t5 * state_1
    let t8: f32 = -t2 * state_3 + t4 * state_0 + t6 * state_1 - t7 * state_2
    let t9: f32 = -t2 * state_1 + t4 * state_2 - t6 * state_3 + t7 * state_0
    let t10: f32 = -t2 * state_2 - t4 * state_1 + t6 * state_0 + t7 * state_3
    let t11: f32 = -2.0 * _sq(state_1) - 2.0 * _sq(state_2) + 1.0
    let t12: f32 = 2.0 * state_2
    let t13: f32 = t12 * state_3 - t3 * state_0
    let t14: f32 = t12 * state_0 + t3 * state_3
    let innov_var_v: f32 = p_0_20 * t9 +
        p_1_20 * t10 +
        p_15_20 * t14 +
        p_16_20 * t13 +
        p_17_20 * t11 +
        p_2_20 * t8 +
        p_20_20 +
        R +
        t10 * (p_0_1 * t9 + p_1_1 * t10 + p_15_1 * t14 + p_16_1 * t13 + p_17_1 * t11 + p_2_1 * t8 + p_20_1) +
        t11 * (p_0_17 * t9 + p_1_17 * t10 + p_15_17 * t14 + p_16_17 * t13 + p_17_17 * t11 + p_2_17 * t8 + p_20_17) +
        t13 * (p_0_16 * t9 + p_1_16 * t10 + p_15_16 * t14 + p_16_16 * t13 + p_17_16 * t11 + p_2_16 * t8 + p_20_16) +
        t14 * (p_0_15 * t9 + p_1_15 * t10 + p_15_15 * t14 + p_16_15 * t13 + p_17_15 * t11 + p_2_15 * t8 + p_20_15) +
        t8 * (p_0_2 * t9 + p_1_2 * t10 + p_15_2 * t14 + p_16_2 * t13 + p_17_2 * t11 + p_2_2 * t8 + p_20_2) +
        t9 * (p_0_0 * t9 + p_1_0 * t10 + p_15_0 * t14 + p_16_0 * t13 + p_17_0 * t11 + p_2_0 * t8 + p_20_0)
    f[o_innov_var] = innov_var_v
    for k in 0..24 { f[o_H + k] = 0.0 }
    f[o_H + 0] = t9
    f[o_H + 1] = t10
    f[o_H + 2] = t8
    f[o_H + 15] = t14
    f[o_H + 16] = t13
    f[o_H + 17] = t11
    f[o_H + 20] = 1.0
}

fn sym_compute_mag_declination_pred_innov_var_and_h(
    f: list[float],
    state: int,
    p: int,
    R: f32,
    epsilon: f32,
    o_pred: int,
    o_innov_var: int,
    o_H: int
) -> void {
    let p_15_15: f32 = f[p + 375]
    let p_15_16: f32 = f[p + 376]
    let p_16_15: f32 = f[p + 399]
    let p_16_16: f32 = f[p + 400]
    let state_16: f32 = f[state + 16]
    let state_17: f32 = f[state + 17]
    let t0: f32 = epsilon * (_sgn(state_16) + 0.5) + state_16
    let t1: f32 = _div(1.0, _sq(t0) + _sq(state_17))
    let t2: f32 = t1 * state_17
    let t3: f32 = t0 * t1
    let pred_v: f32 = _atan2f(state_17, t0)
    f[o_pred] = pred_v
    let innov_var_v: f32 = R - t2 * (-p_15_15 * t2 + p_16_15 * t3) +
        t3 * (-p_15_16 * t2 + p_16_16 * t3)
    f[o_innov_var] = innov_var_v
    for k in 0..24 { f[o_H + k] = 0.0 }
    f[o_H + 15] = -t2
    f[o_H + 16] = t3
}

fn sym_compute_gravity_xyz_innov_var_and_hx(
    f: list[float],
    state: int,
    p: int,
    R: f32,
    o_innov_var: int,
    o_Hx: int
) -> void {
    let p_0_0: f32 = f[p + 0]
    let p_0_1: f32 = f[p + 1]
    let p_1_0: f32 = f[p + 24]
    let p_1_1: f32 = f[p + 25]
    let state_0: f32 = f[state + 0]
    let state_1: f32 = f[state + 1]
    let state_2: f32 = f[state + 2]
    let state_3: f32 = f[state + 3]
    let t0: f32 = 2.0 * state_0
    let t1: f32 = -t0 * state_3
    let t2: f32 = 2.0 * state_2
    let t3: f32 = t2 * state_1
    let t4: f32 = t1 - t3
    let t5: f32 = _sq(state_3)
    let t6: f32 = _sq(state_0)
    let t7: f32 = _sq(state_1) - _sq(state_2)
    let t8: f32 = -t5 + t6 + t7
    let t9: f32 = t1 + t3
    let t10: f32 = t5 - t6 + t7
    let t11: f32 = t0 * state_1 - t2 * state_3
    let t12: f32 = t2 * state_0 + 2.0 * state_1 * state_3
    f[o_innov_var + 0] = R + t4 * (p_0_0 * t4 + p_1_0 * t8) + t8 * (p_0_1 * t4 + p_1_1 * t8)
    f[o_innov_var + 1] = R + t10 * (p_0_0 * t10 + p_1_0 * t9) + t9 * (p_0_1 * t10 + p_1_1 * t9)
    f[o_innov_var + 2] = R + t11 * (p_0_0 * t11 + p_1_0 * t12) + t12 * (p_0_1 * t11 + p_1_1 * t12)
    for k in 0..24 { f[o_Hx + k] = 0.0 }
    f[o_Hx + 0] = t4
    f[o_Hx + 1] = t8
}

fn sym_compute_gravity_y_innov_var_and_h(
    f: list[float],
    state: int,
    p: int,
    R: f32,
    o_innov_var: int,
    o_Hy: int
) -> void {
    let p_0_0: f32 = f[p + 0]
    let p_0_1: f32 = f[p + 1]
    let p_1_0: f32 = f[p + 24]
    let p_1_1: f32 = f[p + 25]
    let state_0: f32 = f[state + 0]
    let state_1: f32 = f[state + 1]
    let state_2: f32 = f[state + 2]
    let state_3: f32 = f[state + 3]
    let t0: f32 = -2.0 * state_0 * state_3 + 2.0 * state_1 * state_2
    let t1: f32 = -_sq(state_0) + _sq(state_1) - _sq(state_2) + _sq(state_3)
    let innov_var_v: f32 = R + t0 * (p_0_1 * t1 + p_1_1 * t0) + t1 * (p_0_0 * t1 + p_1_0 * t0)
    f[o_innov_var] = innov_var_v
    for k in 0..24 { f[o_Hy + k] = 0.0 }
    f[o_Hy + 0] = t1
    f[o_Hy + 1] = t0
}

fn sym_compute_gravity_z_innov_var_and_h(
    f: list[float],
    state: int,
    p: int,
    R: f32,
    o_innov_var: int,
    o_Hz: int
) -> void {
    let p_0_0: f32 = f[p + 0]
    let p_0_1: f32 = f[p + 1]
    let p_1_0: f32 = f[p + 24]
    let p_1_1: f32 = f[p + 25]
    let state_0: f32 = f[state + 0]
    let state_1: f32 = f[state + 1]
    let state_2: f32 = f[state + 2]
    let state_3: f32 = f[state + 3]
    let t0: f32 = 2.0 * state_2
    let t1: f32 = 2.0 * state_1
    let t2: f32 = -t0 * state_3 + t1 * state_0
    let t3: f32 = t0 * state_0 + t1 * state_3
    let innov_var_v: f32 = R + t2 * (p_0_0 * t2 + p_1_0 * t3) + t3 * (p_0_1 * t2 + p_1_1 * t3)
    f[o_innov_var] = innov_var_v
    for k in 0..24 { f[o_Hz + k] = 0.0 }
    f[o_Hz + 0] = t2
    f[o_Hz + 1] = t3
}

fn sym_compute_yaw_innov_var_and_h(
    f: list[float],
    state: int,
    p: int,
    R: f32,
    o_innov_var: int,
    o_H: int
) -> void {
    let p_2_2: f32 = f[p + 50]
    let innov_var_v: f32 = p_2_2 + R
    f[o_innov_var] = innov_var_v
    for k in 0..24 { f[o_H + k] = 0.0 }
    f[o_H + 2] = 1.0
}

fn sym_compute_airspeed_h(f: list[float], state: int, epsilon: f32, o_res: int) -> void {
    let state_4: f32 = f[state + 4]
    let state_5: f32 = f[state + 5]
    let state_6: f32 = f[state + 6]
    let state_22: f32 = f[state + 22]
    let state_23: f32 = f[state + 23]
    let t0: f32 = -state_23 + state_5
    let t1: f32 = -state_22 + state_4
    let t2: f32 = _rsqrtf(_sq(t0) + _sq(t1) + epsilon + _sq(state_6))
    let t3: f32 = t1 * t2
    let t4: f32 = t0 * t2
    for k in 0..24 { f[o_res + k] = 0.0 }
    f[o_res + 3] = t3
    f[o_res + 4] = t4
    f[o_res + 5] = t2 * state_6
    f[o_res + 21] = -t3
    f[o_res + 22] = -t4
}

fn sym_compute_airspeed_innov_and_innov_var(
    f: list[float],
    state: int,
    p: int,
    airspeed: f32,
    R: f32,
    epsilon: f32,
    o_innov: int,
    o_innov_var: int
) -> void {
    let p_3_3: f32 = f[p + 75]
    let p_3_4: f32 = f[p + 76]
    let p_3_5: f32 = f[p + 77]
    let p_3_21: f32 = f[p + 93]
    let p_3_22: f32 = f[p + 94]
    let p_4_3: f32 = f[p + 99]
    let p_4_4: f32 = f[p + 100]
    let p_4_5: f32 = f[p + 101]
    let p_4_21: f32 = f[p + 117]
    let p_4_22: f32 = f[p + 118]
    let p_5_3: f32 = f[p + 123]
    let p_5_4: f32 = f[p + 124]
    let p_5_5: f32 = f[p + 125]
    let p_5_21: f32 = f[p + 141]
    let p_5_22: f32 = f[p + 142]
    let p_21_3: f32 = f[p + 507]
    let p_21_4: f32 = f[p + 508]
    let p_21_5: f32 = f[p + 509]
    let p_21_21: f32 = f[p + 525]
    let p_21_22: f32 = f[p + 526]
    let p_22_3: f32 = f[p + 531]
    let p_22_4: f32 = f[p + 532]
    let p_22_5: f32 = f[p + 533]
    let p_22_21: f32 = f[p + 549]
    let p_22_22: f32 = f[p + 550]
    let state_4: f32 = f[state + 4]
    let state_5: f32 = f[state + 5]
    let state_6: f32 = f[state + 6]
    let state_22: f32 = f[state + 22]
    let state_23: f32 = f[state + 23]
    let t0: f32 = -state_23 + state_5
    let t1: f32 = -state_22 + state_4
    let t2: f32 = _sqrt(_sq(t0) + _sq(t1) + epsilon + _sq(state_6))
    let t3: f32 = _div(1.0, t2)
    let t4: f32 = t3 * state_6
    let t5: f32 = t1 * t3
    let t6: f32 = t0 * t3
    let innov_v: f32 = t2 - airspeed
    f[o_innov] = innov_v
    let innov_var_v: f32 = R +
        t4 * (-p_21_5 * t5 - p_22_5 * t6 + p_3_5 * t5 + p_4_5 * t6 + p_5_5 * t4) - t5 * (-p_21_21 * t5 - p_22_21 * t6 + p_3_21 * t5 + p_4_21 * t6 + p_5_21 * t4) +
        t5 * (-p_21_3 * t5 - p_22_3 * t6 + p_3_3 * t5 + p_4_3 * t6 + p_5_3 * t4) - t6 * (-p_21_22 * t5 - p_22_22 * t6 + p_3_22 * t5 + p_4_22 * t6 + p_5_22 * t4) +
        t6 * (-p_21_4 * t5 - p_22_4 * t6 + p_3_4 * t5 + p_4_4 * t6 + p_5_4 * t4)
    f[o_innov_var] = innov_var_v
}

fn sym_compute_wind_init_and_cov_from_airspeed(
    f: list[float],
    v_local: int,
    heading: f32,
    airspeed: f32,
    v_var: int,
    heading_var: f32,
    sideslip_var: f32,
    airspeed_var: f32,
    o_wind: int,
    o_P_wind: int
) -> void {
    let v_local_0: f32 = f[v_local + 0]
    let v_local_1: f32 = f[v_local + 1]
    let v_var_0: f32 = f[v_var + 0]
    let v_var_1: f32 = f[v_var + 1]
    let t0: f32 = _cosf(heading)
    let t1: f32 = _sinf(heading)
    let t2: f32 = _sq(t1)
    let t3: f32 = _sq(airspeed)
    let t4: f32 = t3 * sideslip_var
    let t5: f32 = t3 * heading_var
    let t6: f32 = _sq(t0)
    let t7: f32 = t0 * t1
    let t8: f32 = -t4 * t7 - t5 * t7 + t7 * airspeed_var
    f[o_wind + 0] = -t0 * airspeed + v_local_0
    f[o_wind + 1] = -t1 * airspeed + v_local_1
    f[o_P_wind + 0] = t2 * t4 + t2 * t5 + t6 * airspeed_var + v_var_0
    f[o_P_wind + 2] = t8
    f[o_P_wind + 1] = t8
    f[o_P_wind + 3] = t2 * airspeed_var + t4 * t6 + t5 * t6 + v_var_1
}

fn sym_compute_sideslip_innov_and_innov_var(
    f: list[float],
    state: int,
    p: int,
    R: f32,
    epsilon: f32,
    o_innov: int,
    o_innov_var: int
) -> void {
    let p_0_0: f32 = f[p + 0]
    let p_0_1: f32 = f[p + 1]
    let p_0_2: f32 = f[p + 2]
    let p_0_3: f32 = f[p + 3]
    let p_0_4: f32 = f[p + 4]
    let p_0_5: f32 = f[p + 5]
    let p_0_21: f32 = f[p + 21]
    let p_0_22: f32 = f[p + 22]
    let p_1_0: f32 = f[p + 24]
    let p_1_1: f32 = f[p + 25]
    let p_1_2: f32 = f[p + 26]
    let p_1_3: f32 = f[p + 27]
    let p_1_4: f32 = f[p + 28]
    let p_1_5: f32 = f[p + 29]
    let p_1_21: f32 = f[p + 45]
    let p_1_22: f32 = f[p + 46]
    let p_2_0: f32 = f[p + 48]
    let p_2_1: f32 = f[p + 49]
    let p_2_2: f32 = f[p + 50]
    let p_2_3: f32 = f[p + 51]
    let p_2_4: f32 = f[p + 52]
    let p_2_5: f32 = f[p + 53]
    let p_2_21: f32 = f[p + 69]
    let p_2_22: f32 = f[p + 70]
    let p_3_0: f32 = f[p + 72]
    let p_3_1: f32 = f[p + 73]
    let p_3_2: f32 = f[p + 74]
    let p_3_3: f32 = f[p + 75]
    let p_3_4: f32 = f[p + 76]
    let p_3_5: f32 = f[p + 77]
    let p_3_21: f32 = f[p + 93]
    let p_3_22: f32 = f[p + 94]
    let p_4_0: f32 = f[p + 96]
    let p_4_1: f32 = f[p + 97]
    let p_4_2: f32 = f[p + 98]
    let p_4_3: f32 = f[p + 99]
    let p_4_4: f32 = f[p + 100]
    let p_4_5: f32 = f[p + 101]
    let p_4_21: f32 = f[p + 117]
    let p_4_22: f32 = f[p + 118]
    let p_5_0: f32 = f[p + 120]
    let p_5_1: f32 = f[p + 121]
    let p_5_2: f32 = f[p + 122]
    let p_5_3: f32 = f[p + 123]
    let p_5_4: f32 = f[p + 124]
    let p_5_5: f32 = f[p + 125]
    let p_5_21: f32 = f[p + 141]
    let p_5_22: f32 = f[p + 142]
    let p_21_0: f32 = f[p + 504]
    let p_21_1: f32 = f[p + 505]
    let p_21_2: f32 = f[p + 506]
    let p_21_3: f32 = f[p + 507]
    let p_21_4: f32 = f[p + 508]
    let p_21_5: f32 = f[p + 509]
    let p_21_21: f32 = f[p + 525]
    let p_21_22: f32 = f[p + 526]
    let p_22_0: f32 = f[p + 528]
    let p_22_1: f32 = f[p + 529]
    let p_22_2: f32 = f[p + 530]
    let p_22_3: f32 = f[p + 531]
    let p_22_4: f32 = f[p + 532]
    let p_22_5: f32 = f[p + 533]
    let p_22_21: f32 = f[p + 549]
    let p_22_22: f32 = f[p + 550]
    let state_0: f32 = f[state + 0]
    let state_1: f32 = f[state + 1]
    let state_2: f32 = f[state + 2]
    let state_3: f32 = f[state + 3]
    let state_4: f32 = f[state + 4]
    let state_5: f32 = f[state + 5]
    let state_6: f32 = f[state + 6]
    let state_22: f32 = f[state + 22]
    let state_23: f32 = f[state + 23]
    let t0: f32 = 1.0 - 2.0 * _sq(state_3)
    let t1: f32 = t0 - 2.0 * _sq(state_1)
    let t2: f32 = -state_23 + state_5
    let t3: f32 = 2.0 * state_3
    let t4: f32 = t3 * state_0
    let t5: f32 = 2.0 * state_1
    let t6: f32 = t5 * state_2
    let t7: f32 = -t4 + t6
    let t8: f32 = -state_22 + state_4
    let t9: f32 = 2.0 * state_2
    let t10: f32 = t5 * state_0 + t9 * state_3
    let t11: f32 = t1 * t2 + t10 * state_6 + t7 * t8
    let t12: f32 = t0 - 2.0 * _sq(state_2)
    let t13: f32 = t4 + t6
    let t14: f32 = t5 * state_3 - t9 * state_0
    let t15: f32 = t12 * t8 + t13 * t2 + t14 * state_6
    let t16: f32 = t15 + epsilon * (_sgn(t15) + 0.5)
    let t17: f32 = _div(1.0, t16)
    let t18: f32 = t1 * t17
    let t19: f32 = _sq(t16)
    let t20: f32 = _div(t11, t19)
    let t21: f32 = t13 * t20
    let t22: f32 = _div(t19, _sq(t11) + t19)
    let t23: f32 = t22 * (-t18 + t21)
    let t24: f32 = t12 * t20
    let t25: f32 = t17 * t7
    let t26: f32 = t22 * (-t24 + t25)
    let t27: f32 = t22 * (t10 * t17 - t14 * t20)
    let t28: f32 = t3 * state_6
    let t29: f32 = 4.0 * t8
    let t30: f32 = 2.0 * state_0
    let t31: f32 = t30 * state_6
    let t32: f32 = t17 * (t28 + t5 * t8) - t20 * (t2 * t5 - t29 * state_2 - t31)
    let t33: f32 = 0.5 * t22
    let t34: f32 = t33 * state_1
    let t35: f32 = t5 * state_6
    let t36: f32 = t9 * state_6
    let t37: f32 = t17 * (-t3 * t8 + t35) - t20 * (t2 * t3 - t36)
    let t38: f32 = t33 * state_3
    let t39: f32 = 4.0 * t2
    let t40: f32 = t17 * (t31 - t39 * state_1 + t8 * t9) - t20 * (t2 * t9 + t28)
    let t41: f32 = t33 * state_2
    let t42: f32 = t17 * (-t30 * t8 + t36 - t39 * state_3) - t20 * (t2 * t30 - t29 * state_3 + t35)
    let t43: f32 = t33 * state_0
    let t44: f32 = t32 * t34 - t37 * t38 - t40 * t41 + t42 * t43
    let t45: f32 = -t32 * t38 - t34 * t37 + t40 * t43 + t41 * t42
    let t46: f32 = t32 * t43 - t34 * t42 - t37 * t41 + t38 * t40
    let t47: f32 = t22 * (t24 - t25)
    let t48: f32 = t22 * (t18 - t21)
    let innov_v: f32 = _atan2f(t11, t16)
    f[o_innov] = innov_v
    let innov_var_v: f32 = R +
        t23 * (p_0_22 * t45 + p_1_22 * t46 + p_2_22 * t44 + p_21_22 * t47 + p_22_22 * t23 + p_3_22 * t26 + p_4_22 * t48 + p_5_22 * t27) +
        t26 * (p_0_3 * t45 + p_1_3 * t46 + p_2_3 * t44 + p_21_3 * t47 + p_22_3 * t23 + p_3_3 * t26 + p_4_3 * t48 + p_5_3 * t27) +
        t27 * (p_0_5 * t45 + p_1_5 * t46 + p_2_5 * t44 + p_21_5 * t47 + p_22_5 * t23 + p_3_5 * t26 + p_4_5 * t48 + p_5_5 * t27) +
        t44 * (p_0_2 * t45 + p_1_2 * t46 + p_2_2 * t44 + p_21_2 * t47 + p_22_2 * t23 + p_3_2 * t26 + p_4_2 * t48 + p_5_2 * t27) +
        t45 * (p_0_0 * t45 + p_1_0 * t46 + p_2_0 * t44 + p_21_0 * t47 + p_22_0 * t23 + p_3_0 * t26 + p_4_0 * t48 + p_5_0 * t27) +
        t46 * (p_0_1 * t45 + p_1_1 * t46 + p_2_1 * t44 + p_21_1 * t47 + p_22_1 * t23 + p_3_1 * t26 + p_4_1 * t48 + p_5_1 * t27) +
        t47 * (p_0_21 * t45 + p_1_21 * t46 + p_2_21 * t44 + p_21_21 * t47 + p_22_21 * t23 + p_3_21 * t26 + p_4_21 * t48 + p_5_21 * t27) +
        t48 * (p_0_4 * t45 + p_1_4 * t46 + p_2_4 * t44 + p_21_4 * t47 + p_22_4 * t23 + p_3_4 * t26 + p_4_4 * t48 + p_5_4 * t27)
    f[o_innov_var] = innov_var_v
}

fn sym_compute_sideslip_h(f: list[float], state: int, epsilon: f32, o_res: int) -> void {
    let state_0: f32 = f[state + 0]
    let state_1: f32 = f[state + 1]
    let state_2: f32 = f[state + 2]
    let state_3: f32 = f[state + 3]
    let state_4: f32 = f[state + 4]
    let state_5: f32 = f[state + 5]
    let state_6: f32 = f[state + 6]
    let state_22: f32 = f[state + 22]
    let state_23: f32 = f[state + 23]
    let t0: f32 = -state_22 + state_4
    let t1: f32 = 2.0 * state_1
    let t2: f32 = 2.0 * state_6
    let t3: f32 = t2 * state_3
    let t4: f32 = 1.0 - 2.0 * _sq(state_3)
    let t5: f32 = t4 - 2.0 * _sq(state_2)
    let t6: f32 = 2.0 * state_0
    let t7: f32 = t6 * state_3
    let t8: f32 = 2.0 * state_2
    let t9: f32 = t8 * state_1
    let t10: f32 = t7 + t9
    let t11: f32 = -state_23 + state_5
    let t12: f32 = t1 * state_3 - t8 * state_0
    let t13: f32 = t0 * t5 + t10 * t11 + t12 * state_6
    let t14: f32 = t13 + epsilon * (_sgn(t13) + 0.5)
    let t15: f32 = _div(1.0, t14)
    let t16: f32 = t2 * state_0
    let t17: f32 = _sq(t14)
    let t18: f32 = t4 - 2.0 * _sq(state_1)
    let t19: f32 = -t7 + t9
    let t20: f32 = t6 * state_1 + t8 * state_3
    let t21: f32 = t0 * t19 + t11 * t18 + t20 * state_6
    let t22: f32 = _div(t21, t17)
    let t23: f32 = _div(t17, t17 + _sq(t21))
    let t24: f32 = 0.5 * t23
    let t25: f32 = t24 * (t15 * (t0 * t1 + t3) - t22 * (-4.0 * t0 * state_2 + t1 * t11 - t16))
    let t26: f32 = 2.0 * state_3
    let t27: f32 = t2 * state_1
    let t28: f32 = t2 * state_2
    let t29: f32 = t24 * (t15 * (-t0 * t26 + t27) - t22 * (t11 * t26 - t28))
    let t30: f32 = t24 * (t15 * (t0 * t8 - 4.0 * t11 * state_1 + t16) - t22 * (t11 * t8 + t3))
    let t31: f32 = 4.0 * state_3
    let t32: f32 = t24 * (t15 * (-t0 * t6 - t11 * t31 + t28) - t22 * (-t0 * t31 + t11 * t6 + t27))
    let t33: f32 = t22 * t5
    let t34: f32 = t15 * t19
    let t35: f32 = t15 * t18
    let t36: f32 = t10 * t22
    for k in 0..24 { f[o_res + k] = 0.0 }
    f[o_res + 0] = -t25 * state_3 - t29 * state_1 + t30 * state_0 + t32 * state_2
    f[o_res + 1] = t25 * state_0 - t29 * state_2 + t30 * state_3 - t32 * state_1
    f[o_res + 2] = t25 * state_1 - t29 * state_3 - t30 * state_2 + t32 * state_0
    f[o_res + 3] = t23 * (-t33 + t34)
    f[o_res + 4] = t23 * (t35 - t36)
    f[o_res + 5] = t23 * (-t12 * t22 + t15 * t20)
    f[o_res + 21] = t23 * (t33 - t34)
    f[o_res + 22] = t23 * (-t35 + t36)
}
