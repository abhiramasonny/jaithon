#: PX4's GNSS quality checks (src/lib/gnss/gnss_checks.cpp): strict checks that qualify a receiver, relaxed
#: ones once armed. Allocation-free float32 code over four buffers made by `gnss_checks_state()`.
from std.linalg import f32, round32
from std.math import fabs, sqrt, sin, cos, acos

#: Check bits of `vehicle_gnss` (`CHECK_NSATS` ... `CHECK_HKIN`).
pub const CHECK_NSATS: int = 1
pub const CHECK_PDOP: int = 2
pub const CHECK_EPH: int = 4
pub const CHECK_EPV: int = 8
pub const CHECK_SACC: int = 16
pub const CHECK_HDRIFT: int = 32
pub const CHECK_VDRIFT: int = 64
pub const CHECK_HSPEED: int = 128
pub const CHECK_VSPEED: int = 256
pub const CHECK_SPOOFED: int = 512
pub const CHECK_FIX: int = 1024
pub const CHECK_JAMMED: int = 2048
pub const CHECK_HKIN: int = 4096
const ALL_CHECKS: int = 8191
const DRIFT_CHECKS: int = 480
const RELAXED_CHECKS: int = 3612
const PASS_TIMEOUT_US: int = 7000000

#: float32 slots: parameters, filter state, then the sample's float32 fields (`GF_IN_*`, written before `gnss_checks_run`).
pub const GF_REQ_PDOP: int = 0
pub const GF_REQ_EPH: int = 1
pub const GF_REQ_EPV: int = 2
pub const GF_REQ_SACC: int = 3
pub const GF_REQ_HDRIFT: int = 4
pub const GF_REQ_VDRIFT: int = 5
pub const GF_REQ_HKIN: int = 6
pub const GF_HDRIFT_RATE: int = 7
pub const GF_VDRIFT_RATE: int = 8
pub const GF_HVEL_FILT: int = 9
pub const GF_ALT_PREV: int = 10
pub const GF_DERIV: int = 11
pub const GF_VEL_NE: int = 14
pub const GF_VEL_D: int = 16
pub const GF_VEL_NE_PREV: int = 17
pub const GF_KIN: int = 19
pub const GF_IN_ALT: int = 21
pub const GF_IN_VEL: int = 22
pub const GF_IN_HACC: int = 25
pub const GF_IN_VACC: int = 26
pub const GF_IN_SACC: int = 27
pub const GF_IN_PDOP: int = 28
pub const GF_SIZE: int = 29

#: float64 slots: the previous position as a map projection reference (radians, sin and cos of latitude), then the
#: sample's latitude and longitude in degrees.
pub const GD_REF_LAT: int = 0
pub const GD_REF_LON: int = 1
pub const GD_REF_SIN_LAT: int = 2
pub const GD_REF_COS_LAT: int = 3
pub const GD_IN_LAT: int = 4
pub const GD_IN_LON: int = 5
pub const GD_SIZE: int = 6

#: int slots: parameters, fail flags, timestamps.
pub const GN_CHECK_MASK: int = 0
pub const GN_REQ_NSATS: int = 1
pub const GN_REQ_FIX: int = 2
pub const GN_MIN_HEALTH_US: int = 3
pub const GN_STRICT_FAIL: int = 4
pub const GN_RELAXED_FAIL: int = 5
pub const GN_FIX_PREV: int = 6
pub const GN_TIME_LAST_FAIL: int = 7
pub const GN_TIME_LAST_PASS: int = 8
pub const GN_REF_TIME: int = 9
pub const GN_SIZE: int = 10

#: flag slots.
pub const GB_REF_INIT: int = 0
pub const GB_VEL_PREV_VALID: int = 1
pub const GB_INITIAL_STRICT: int = 2
pub const GB_STRICT: int = 3
pub const GB_PASSED: int = 4
pub const GB_PASSED_STRICT: int = 5
pub const GB_SIZE: int = 6

const DEG_TO_RAD: float = 0.017453292519943295
const EARTH_RADIUS: float = 6371000.0

#: The four state buffers `(f, d, n, b)` with PX4's default parameters (`GnssChecks::Params`).
pub fn gnss_checks_state() -> tuple[list[float], list[float], list[int], list[bool]] {
    var f = [0.0] * GF_SIZE
    let d = [0.0] * GD_SIZE
    var n = [0] * GN_SIZE
    var b = [false] * GB_SIZE
    f[GF_REQ_PDOP] = 2.5
    f[GF_REQ_EPH] = 3.0
    f[GF_REQ_EPV] = 5.0
    f[GF_REQ_SACC] = 0.5
    f[GF_REQ_HDRIFT] = 0.10000000149011612
    f[GF_REQ_VDRIFT] = 0.20000000298023224
    f[GF_REQ_HKIN] = 2.0
    let inf = 1.0e308 * 10.0
    let nan = inf - inf
    f[GF_HDRIFT_RATE] = nan
    f[GF_VDRIFT_RATE] = nan
    f[GF_HVEL_FILT] = nan
    n[GN_CHECK_MASK] = 6143
    n[GN_REQ_NSATS] = 6
    n[GN_REQ_FIX] = 3
    n[GN_MIN_HEALTH_US] = 10000000
    b[GB_STRICT] = true
    return (f, d, n, b)
}

fn _lt(a: f32, b: f32) -> bool { return a == a and b == b and a < b }

fn _gt(a: f32, b: f32) -> bool { return a == a and b == b and a > b }

fn _constrain(v: f32, lo: f32, hi: f32) -> f32 {
    if _lt(v, lo) { return lo }
    if _gt(v, hi) { return hi }
    return v
}

fn _nan() -> f32 {
    let big: f32 = 3.0e38
    let inf: f32 = big * 10.0
    return inf - inf
}

fn _sqrt(x: f32) -> f32 {
    if x == x and x >= 0.0 { return sqrt(x) }
    return _nan()
}

fn _gc_set_fail(n: list[int], slot: int, check: int, failed: bool) -> void {
    let v = n[slot]
    if failed {
        n[slot] = v - (v & check) + check
    } else {
        n[slot] = v - (v & check)
    }
}

fn _gc_timed_out(ts: int, now: int, period: int) -> bool { return ts == 0 or ts + period < now }

fn _gc_enabled(n: list[int]) -> int { return n[GN_CHECK_MASK] & ALL_CHECKS }

fn _gc_reset_drift(f: list[float]) -> void {
    for i in 0..3 { f[GF_DERIV + i] = 0.0 }
    f[GF_VEL_NE] = 0.0
    f[GF_VEL_NE + 1] = 0.0
    f[GF_VEL_D] = 0.0
    let nan: f32 = _nan()
    f[GF_HDRIFT_RATE] = nan
    f[GF_VDRIFT_RATE] = nan
    f[GF_HVEL_FILT] = nan
}

fn _gc_init_ref(
    d: list[float],
    n: list[int],
    b: list[bool],
    lat: float,
    lon: float,
    t: int
) -> void {
    n[GN_REF_TIME] = t
    let la: float = lat * DEG_TO_RAD
    let lo: float = lon * DEG_TO_RAD
    d[GD_REF_LAT] = la
    d[GD_REF_LON] = lo
    d[GD_REF_SIN_LAT] = sin(la)
    d[GD_REF_COS_LAT] = cos(la)
    b[GB_REF_INIT] = true
}

fn _gc_project_x(d: list[float], lat: float, lon: float) -> f32 {
    let lat_rad: float = lat * DEG_TO_RAD
    let lon_rad: float = lon * DEG_TO_RAD
    let sl: float = sin(lat_rad)
    let cl: float = cos(lat_rad)
    let ref_lon: float = d[GD_REF_LON]
    let rs: float = d[GD_REF_SIN_LAT]
    let rc: float = d[GD_REF_COS_LAT]
    let cdl: float = cos(lon_rad - ref_lon)
    let k = _gc_k(rs * sl + rc * cl * cdl)
    let x: f32 = k * (rc * sl - rs * cl * cdl) * EARTH_RADIUS
    return x
}

fn _gc_project_y(d: list[float], lat: float, lon: float) -> f32 {
    let lat_rad: float = lat * DEG_TO_RAD
    let lon_rad: float = lon * DEG_TO_RAD
    let sl: float = sin(lat_rad)
    let cl: float = cos(lat_rad)
    let ref_lon: float = d[GD_REF_LON]
    let rs: float = d[GD_REF_SIN_LAT]
    let rc: float = d[GD_REF_COS_LAT]
    let cdl: float = cos(lon_rad - ref_lon)
    let k = _gc_k(rs * sl + rc * cl * cdl)
    let y: f32 = k * cl * sin(lon_rad - ref_lon) * EARTH_RADIUS
    return y
}

fn _gc_k(raw: float) -> float {
    var arg: float = raw
    if arg < -1.0 { arg = -1.0 }
    if arg > 1.0 { arg = 1.0 }
    let c: float = acos(arg)
    if fabs(c) > 0.0 { return c / sin(c) }
    return 1.0
}

fn _gc_kinematic(
    f: list[float],
    d: list[float],
    n: list[int],
    b: list[bool],
    t: int,
    lat: float,
    lon: float,
    vn: f32,
    ve: f32,
    vel_valid: bool,
    fix: int
) -> void {
    let us: f32 = t - n[GN_REF_TIME]
    let dt: f32 = us * 1e-6
    if b[GB_REF_INIT] and
        _gt(dt, 0.0) and
        _lt(dt, 1.0) and
        fix == n[GN_FIX_PREV] and
        vel_valid and
        b[GB_VEL_PREV_VALID] {
        let px: f32 = _gc_project_x(d, lat, lon)
        let py: f32 = _gc_project_y(d, lat, lon)
        let inv: f32 = 1.0 / dt
        let pn: f32 = f[GF_VEL_NE_PREV]
        let pe: f32 = f[GF_VEL_NE_PREV + 1]
        let ix: f32 = px * inv - (pn + vn) * 0.5
        let iy: f32 = py * inv - (pe + ve) * 0.5
        let kx: f32 = f[GF_KIN]
        let ky: f32 = f[GF_KIN + 1]
        let one: f32 = 1.0
        let g: f32 = dt / one
        let nx: f32 = kx + (ix - kx) * g
        let ny: f32 = ky + (iy - ky) * g
        f[GF_KIN] = nx
        f[GF_KIN + 1] = ny
    }
    f[GF_VEL_NE_PREV] = vn
    f[GF_VEL_NE_PREV + 1] = ve
    b[GB_VEL_PREV_VALID] = vel_valid
    n[GN_FIX_PREV] = fix
    let kx2: f32 = f[GF_KIN]
    let ky2: f32 = f[GF_KIN + 1]
    let zero: f32 = 0.0
    let kin: f32 = _sqrt(zero + kx2 * kx2 + ky2 * ky2)
    let req: f32 = f[GF_REQ_HKIN]
    _gc_set_fail(n, GN_STRICT_FAIL, CHECK_HKIN, _gt(kin, req))
}

fn _gc_on_ground(
    f: list[float],
    d: list[float],
    n: list[int],
    b: list[bool],
    t: int,
    lat: float,
    lon: float,
    alt: f32,
    vn: f32,
    ve: f32,
    vd: f32,
    in_air: bool,
    at_rest: bool
) -> void {
    if in_air {
        let v = n[GN_STRICT_FAIL]
        n[GN_STRICT_FAIL] = v - (v & DRIFT_CHECKS)
        _gc_reset_drift(f)
        return
    }
    if not at_rest {
        _gc_reset_drift(f)
        return
    }
    let tc: f32 = 10.0
    let us: f32 = t - n[GN_REF_TIME]
    let lo: f32 = 0.001
    let dt: f32 = _constrain(us * 1e-6, lo, tc)
    let coef: f32 = dt / tc
    var dn: f32 = 0.0
    var de: f32 = 0.0
    if n[GN_REF_TIME] > 0 {
        dn = _gc_project_x(d, lat, lon)
        de = _gc_project_y(d, lat, lon)
    } else {
        _gc_init_ref(d, n, b, lat, lon, t)
        f[GF_ALT_PREV] = alt
    }
    let hd: f32 = f[GF_REQ_HDRIFT]
    let vdr: f32 = f[GF_REQ_VDRIFT]
    let ap: f32 = f[GF_ALT_PREV]
    let dz: f32 = ap - alt
    let inv: f32 = 1.0 / dt
    let one: f32 = 1.0
    let keep: f32 = one - coef
    let ten: f32 = 10.0
    let hl: f32 = ten * hd
    let vl: f32 = ten * vdr
    let f0: f32 = f[GF_DERIV]
    let f1: f32 = f[GF_DERIV + 1]
    let f2: f32 = f[GF_DERIV + 2]
    let a0: f32 = dn * inv * coef + f0 * keep
    let a1: f32 = de * inv * coef + f1 * keep
    let a2: f32 = dz * inv * coef + f2 * keep
    let c0: f32 = _constrain(a0, -hl, hl)
    let c1: f32 = _constrain(a1, -hl, hl)
    let c2: f32 = _constrain(a2, -vl, vl)
    f[GF_DERIV] = c0
    f[GF_DERIV + 1] = c1
    f[GF_DERIV + 2] = c2
    let zero: f32 = 0.0
    let hrate: f32 = _sqrt(zero + c0 * c0 + c1 * c1)
    f[GF_HDRIFT_RATE] = hrate
    _gc_set_fail(n, GN_STRICT_FAIL, CHECK_HDRIFT, _gt(hrate, hd))
    let vrate: f32 = fabs(c2)
    f[GF_VDRIFT_RATE] = vrate
    _gc_set_fail(n, GN_STRICT_FAIL, CHECK_VDRIFT, _gt(vrate, vdr))
    let cn: f32 = _constrain(vn, -hl, hl)
    let ce: f32 = _constrain(ve, -hl, hl)
    let fn0: f32 = f[GF_VEL_NE]
    let fn1: f32 = f[GF_VEL_NE + 1]
    let v0: f32 = cn * coef + fn0 * keep
    let v1: f32 = ce * coef + fn1 * keep
    f[GF_VEL_NE] = v0
    f[GF_VEL_NE + 1] = v1
    let hvel: f32 = _sqrt(zero + v0 * v0 + v1 * v1)
    f[GF_HVEL_FILT] = hvel
    _gc_set_fail(n, GN_STRICT_FAIL, CHECK_HSPEED, _gt(hvel, hd))
    let vz: f32 = _constrain(vd, -vl, vl)
    let fd: f32 = f[GF_VEL_D]
    let vdf: f32 = vz * coef + fd * keep
    f[GF_VEL_D] = vdf
    _gc_set_fail(n, GN_STRICT_FAIL, CHECK_VSPEED, _gt(fabs(vdf), vdr))
}

#: One `GnssChecks::run` on the sample in the `GF_IN_*` and `GD_IN_*` slots and the integer and flag fields given here.
#: Returns whether the receiver may be used.
@compile
pub fn gnss_checks_run(
    f: list[float],
    d: list[float],
    n: list[int],
    b: list[bool],
    t: int,
    fix: int,
    nsats: int,
    vel_valid: bool,
    spoofed: bool,
    jammed: bool,
    armed: bool,
    in_air: bool,
    at_rest: bool
) -> bool {
    let lat: float = d[GD_IN_LAT]
    let lon: float = d[GD_IN_LON]
    let alt: f32 = f[GF_IN_ALT]
    let vn: f32 = f[GF_IN_VEL]
    let ve: f32 = f[GF_IN_VEL + 1]
    let vd: f32 = f[GF_IN_VEL + 2]
    let hacc: f32 = f[GF_IN_HACC]
    let vacc: f32 = f[GF_IN_VACC]
    let sacc: f32 = f[GF_IN_SACC]
    let pdop: f32 = f[GF_IN_PDOP]
    if n[GN_TIME_LAST_PASS] != 0 and _gc_timed_out(n[GN_TIME_LAST_PASS], t, PASS_TIMEOUT_US) {
        b[GB_PASSED] = false
        n[GN_TIME_LAST_PASS] = 0
        n[GN_TIME_LAST_FAIL] = 0
        _gc_reset_drift(f)
        f[GF_KIN] = 0.0
        f[GF_KIN + 1] = 0.0
    }
    if n[GN_TIME_LAST_FAIL] == 0 { n[GN_TIME_LAST_FAIL] = t }
    if not armed and not in_air { b[GB_INITIAL_STRICT] = false }

    _gc_set_fail(n, GN_STRICT_FAIL, CHECK_FIX, fix < n[GN_REQ_FIX])
    _gc_set_fail(n, GN_STRICT_FAIL, CHECK_NSATS, nsats < n[GN_REQ_NSATS])
    let rp: f32 = f[GF_REQ_PDOP]
    let rh: f32 = f[GF_REQ_EPH]
    let rv: f32 = f[GF_REQ_EPV]
    let rs: f32 = f[GF_REQ_SACC]
    _gc_set_fail(n, GN_STRICT_FAIL, CHECK_PDOP, _gt(pdop, rp))
    _gc_set_fail(n, GN_STRICT_FAIL, CHECK_EPH, _gt(hacc, rh))
    _gc_set_fail(n, GN_STRICT_FAIL, CHECK_EPV, _gt(vacc, rv))
    _gc_set_fail(n, GN_STRICT_FAIL, CHECK_SACC, _gt(sacc, rs))
    _gc_set_fail(n, GN_STRICT_FAIL, CHECK_SPOOFED, spoofed)
    _gc_set_fail(n, GN_STRICT_FAIL, CHECK_JAMMED, jammed)
    _gc_kinematic(f, d, n, b, t, lat, lon, vn, ve, vel_valid, fix)
    _gc_on_ground(f, d, n, b, t, lat, lon, alt, vn, ve, vd, in_air, at_rest)
    let enabled = _gc_enabled(n)
    let strict_pass = n[GN_STRICT_FAIL] & ALL_CHECKS & enabled == 0

    let fifty: f32 = 50.0
    let ten: f32 = 10.0
    _gc_set_fail(n, GN_RELAXED_FAIL, CHECK_FIX, fix < 3)
    _gc_set_fail(n, GN_RELAXED_FAIL, CHECK_EPH, _gt(hacc, fifty))
    _gc_set_fail(n, GN_RELAXED_FAIL, CHECK_EPV, _gt(vacc, fifty))
    _gc_set_fail(n, GN_RELAXED_FAIL, CHECK_SACC, _gt(sacc, ten))
    _gc_set_fail(n, GN_RELAXED_FAIL, CHECK_SPOOFED, spoofed)
    _gc_set_fail(n, GN_RELAXED_FAIL, CHECK_JAMMED, jammed)
    let relaxed_pass = n[GN_RELAXED_FAIL] & RELAXED_CHECKS & enabled == 0

    let health = n[GN_MIN_HEALTH_US]
    var relaxed_time = health // 10
    if relaxed_time < 1000000 { relaxed_time = 1000000 }
    let passed_strict = strict_pass and _gc_timed_out(n[GN_TIME_LAST_FAIL], t, health)
    b[GB_PASSED_STRICT] = passed_strict
    var passed = false
    b[GB_STRICT] = true
    if passed_strict {
        b[GB_INITIAL_STRICT] = true
        passed = true
    } elif b[GB_INITIAL_STRICT] {
        b[GB_STRICT] = false
        if relaxed_pass {
            passed = _gc_timed_out(n[GN_TIME_LAST_FAIL], t, relaxed_time)
        } else {
            n[GN_TIME_LAST_FAIL] = t
        }
    } elif not strict_pass {
        n[GN_TIME_LAST_FAIL] = t
    }
    b[GB_PASSED] = passed
    _gc_init_ref(d, n, b, lat, lon, t)
    f[GF_ALT_PREV] = alt
    if passed { n[GN_TIME_LAST_PASS] = t }
    return passed
}

#: The strict fail flags restricted to the enabled checks (`getStrictFailFlags`).
@compile
pub fn strict_fail_flags(n: list[int]) -> int {
    return n[GN_STRICT_FAIL] & _gc_enabled(n)
}

#: Whether the speed accuracy passes the strict check, as `gnssSample.sacc_passes_strict` is set from it.
@compile
pub fn sacc_passes_strict(n: list[int]) -> bool {
    return n[GN_STRICT_FAIL] & _gc_enabled(n) & CHECK_SACC == 0
}

#: The norm of the filtered horizontal kinematic inconsistency (m/s).
@compile
pub fn horizontal_kinematic_inconsistency(f: list[float]) -> f32 {
    let x: f32 = f[GF_KIN]
    let y: f32 = f[GF_KIN + 1]
    let zero: f32 = 0.0
    return _sqrt(zero + x * x + y * y)
}

#: Write a sample's float fields into the input slots (float32 values are rounded to float32).
pub fn set_sample(
    f: list[float],
    d: list[float],
    lat: float,
    lon: float,
    alt: float,
    vn: float,
    ve: float,
    vd: float,
    hacc: float,
    vacc: float,
    sacc: float,
    pdop: float
) -> void {
    d[GD_IN_LAT] = lat
    d[GD_IN_LON] = lon
    f[GF_IN_ALT] = round32(alt)
    f[GF_IN_VEL] = round32(vn)
    f[GF_IN_VEL + 1] = round32(ve)
    f[GF_IN_VEL + 2] = round32(vd)
    f[GF_IN_HACC] = round32(hacc)
    f[GF_IN_VACC] = round32(vacc)
    f[GF_IN_SACC] = round32(sacc)
    f[GF_IN_PDOP] = round32(pdop)
}
