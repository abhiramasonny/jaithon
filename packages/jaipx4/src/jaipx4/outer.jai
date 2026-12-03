#: JaiPX4 outer loop: PX4's multicopter position controller, ControlMath and attitude controller.
#: Allocation-free typed Jaithon in float32; quaternions are `std.linalg.quat` with PX4's w-first math.
from std.linalg import f32, vec3, quat, sin32, cos32
from std.math import fabs, floor, sqrt

const FLT_EPS: f32 = 1.1920928955078125e-07
const ONE_G: f32 = 9.80665
const BIG: f32 = 3.0e38

#: Position controller buffer: gains, limits, hover thrust, integrator and the last thrust setpoint.
pub const PC_POS_P: int = 0
pub const PC_VEL_P: int = 3
pub const PC_VEL_I: int = 6
pub const PC_VEL_D: int = 9
pub const PC_LIM_VH: int = 12
pub const PC_LIM_VUP: int = 13
pub const PC_LIM_VDN: int = 14
pub const PC_THR_MIN: int = 15
pub const PC_THR_MAX: int = 16
pub const PC_XY_MARG: int = 17
pub const PC_TILT: int = 18
pub const PC_HOVER: int = 19
pub const PC_VEL_INT: int = 20
pub const PC_THR_SP: int = 23
pub const PC_SIZE: int = 26

#: Attitude controller buffer: gains, rate limits, reference model and its state (w-first quaternion).
pub const AC_GAIN: int = 0
pub const AC_RATE_LIM: int = 3
pub const AC_YAW_W: int = 6
pub const AC_WN: int = 7
pub const AC_KQ: int = 8
pub const AC_FF_GAIN: int = 9
pub const AC_FF_MAX: int = 10
pub const AC_QREF: int = 11
pub const AC_OMEGA_CORR: int = 15
pub const AC_OMEGA_CMD: int = 18
pub const AC_SIZE: int = 21

#: Outer-step slots: vehicle state and trajectory setpoint in, controller outputs out.
pub const OI_POS: int = 0
pub const OI_VEL: int = 3
pub const OI_ACC: int = 6
pub const OI_YAW: int = 9
pub const OI_POS_SP: int = 10
pub const OI_VEL_SP: int = 13
pub const OI_ACC_SP: int = 16
pub const OI_YAW_SP: int = 19
pub const OI_YAWSPEED_SP: int = 20
pub const OI_Q: int = 21
pub const OI_DT: int = 25
pub const OI_SP_DT: int = 26
pub const OO_VEL_SP: int = 27
pub const OO_ACC_SP: int = 30
pub const OO_THR_SP: int = 33
pub const OO_QD: int = 36
pub const OO_THRUST_Z: int = 40
pub const OO_YAW_SP: int = 41
pub const OO_YAWSPEED_SP: int = 42
pub const OO_RATE_SP: int = 43
pub const OO_QREF: int = 46
pub const OO_SIZE: int = 50

#: Outer-step flags: acceleration decoupling in; validity, setpoint acceptance and reference state out.
pub const OB_DECOUPLE: int = 0
pub const OB_VALID: int = 1
pub const OB_SP_OK: int = 2
pub const OB_REF_INIT: int = 3
pub const OB_SIZE: int = 4

@ieee
fn _finite(x: f32) -> bool { return x - x == 0.0 }

@ieee
fn _lt(a: f32, b: f32) -> bool { return a < b }

@ieee
fn _gt(a: f32, b: f32) -> bool { return a > b }

@ieee
fn _min(a: f32, b: f32) -> f32 { return if _lt(a, b) { a } else { b } }

@ieee
fn _max(a: f32, b: f32) -> f32 { return if _gt(a, b) { a } else { b } }

@ieee
fn _constrain(v: f32, lo: f32, hi: f32) -> f32 {
    if _lt(v, lo) { return lo }
    if _gt(v, hi) { return hi }
    return v
}

@ieee
fn _nan() -> f32 {
    let inf: f32 = BIG * 10.0
    return inf - inf
}

@ieee
fn _sqrt(x: f32) -> f32 { return sqrt(x) }

@ieee
fn _le(a: f32, b: f32) -> bool { return a <= b }

@ieee
fn _ge(a: f32, b: f32) -> bool { return a >= b }

@ieee
fn _div(a: f32, b: f32) -> f32 { return a / b }

@ieee
fn _sin_poly(r: float) -> float {
    let z: float = r * r
    let p: float = -1.0 / 6.0 +
        z * (1.0 / 120.0 + z * (-1.0 / 5040.0 + z * (1.0 / 362880.0 + z * (-1.0 / 39916800.0 + z * (1.0 / 6227020800.0 + z * (-1.0 / 1307674368000.0))))))
    return r + r * z * p
}

@ieee
fn _cos_poly(r: float) -> float {
    let z: float = r * r
    let p: float = 1.0 / 24.0 +
        z * (-1.0 / 720.0 + z * (1.0 / 40320.0 + z * (-1.0 / 3628800.0 + z * (1.0 / 479001600.0 + z * (-1.0 / 87178291200.0 + z * (1.0 / 20922789888000.0))))))
    return 1.0 + z * (-0.5 + z * p)
}

@ieee
fn _sincos_cr(x: f32, cosine: bool) -> f32 {
    if not fabs(x) < 100000.0 { return if cosine { cos32(x) } else { sin32(x) } }
    let d: float = x
    let k: float = floor(d * 0.6366197723675814 + 0.5)
    let r: float = d - k * 1.5707963267341256 - k * 6.077100506506192e-11
    var q = int(k) & 3
    if cosine { q = q + 1 & 3 }
    if q == 0 { return _sin_poly(r) }
    if q == 1 { return _cos_poly(r) }
    if q == 2 { return -_sin_poly(r) }
    return -_cos_poly(r)
}

@ieee
fn _pow2(n: int) -> float {
    var e = n
    var base: float = 2.0
    if e < 0 {
        e = -e
        base = 0.5
    }
    var out: float = 1.0
    while e > 0 {
        if e % 2 == 1 { out = out * base }
        base = base * base
        e = e // 2
    }
    return out
}

@ieee
fn _exp_cr(x: f32) -> f32 {
    if x > 100.0 { return BIG * 10.0 }
    if x < -110.0 { return 0.0 }
    let d: float = x
    let k: float = floor(d * 1.4426950408889634 + 0.5)
    let r: float = d - k * 0.6931471803691238 - k * 1.9082149292705877e-10
    let p: float = 1.0 +
        r * (1.0 + r * (1.0 / 2.0 + r * (1.0 / 6.0 + r * (1.0 / 24.0 + r * (1.0 / 120.0 + r * (1.0 / 720.0 + r * (1.0 / 5040.0 + r * (1.0 / 40320.0 + r * (1.0 / 362880.0 + r * (1.0 / 3628800.0 + r * (1.0 / 39916800.0 + r * (1.0 / 479001600.0 + r / 6227020800.0))))))))))))
    return p * _pow2(int(k))
}

@ieee
fn _atan64(t: float) -> float {
    var x: float = fabs(t)
    if x > 7.378697629483821e19 {
        return if t < 0.0 { -1.5707963267948966 } else { 1.5707963267948966 }
    }
    var id = -1
    if x >= 0.4375 {
        if x < 1.1875 {
            if x < 0.6875 {
                id = 0
                x = (2.0 * x - 1.0) / (2.0 + x)
            } else {
                id = 1
                x = (x - 1.0) / (x + 1.0)
            }
        } elif x < 2.4375 {
            id = 2
            x = (x - 1.5) / (1.0 + 1.5 * x)
        } else {
            id = 3
            x = -1.0 / x
        }
    } elif x < 7.450580596923828e-09 {
        return t
    }
    let z: float = x * x
    let w: float = z * z
    let s1: float = z *
        (0.333333333333329318027 + w * (0.142857142725034663711 + w * (0.0909088713343650656196 + w * (0.0666107313738753120669 + w * (0.0497687799461593236017 + w * 0.0162858201153657823623)))))
    let s2: float = w *
        (-0.199999999998764832476 + w * (-0.111111104054623557880 + w * (-0.0769187620504482999495 + w * (-0.0583357013379057348645 + w * -0.0365315727442169155270))))
    if id < 0 { return t - t * (s1 + s2) }
    var hi: float = 0.463647609000806093515
    var lo: float = 2.26987774529616870924e-17
    if id == 1 {
        hi = 0.785398163397448278999
        lo = 3.06161699786838301793e-17
    } elif id == 2 {
        hi = 0.982793723247329054082
        lo = 1.39033110312309984516e-17
    } elif id == 3 {
        hi = 1.57079632679489655800
        lo = 6.12323399573676603587e-17
    }
    let a: float = hi - (x * (s1 + s2) - lo - x)
    return if t < 0.0 { -a } else { a }
}

@ieee
fn _atan2_64(y: float, x: float) -> float {
    if x > 0.0 { return _atan64(y / x) }
    if x < 0.0 {
        let z: float = _atan64(fabs(y / x))
        let a: float = 3.141592653589793 - (z - 1.2246467991473532e-16)
        return if y < 0.0 { -a } else { a }
    }
    if y > 0.0 { return 1.5707963267948966 }
    if y < 0.0 { return -1.5707963267948966 }
    return y
}

#: `sinf` as C's libm gives it: computed in f64 and rounded once, so correctly rounded in practice.
@compile
@ieee
pub fn sinf(x: f32) -> f32 {
    return if _finite(x) { _sincos_cr(x, false) } else { _nan() }
}

#: `cosf`, computed like `sinf`.
@compile
@ieee
pub fn cosf(x: f32) -> f32 {
    return if _finite(x) { _sincos_cr(x, true) } else { _nan() }
}

#: `expf`, computed in f64 and rounded once.
@compile
@ieee
pub fn expf(x: f32) -> f32 {
    return if x == x { _exp_cr(x) } else { x }
}

#: `acosf`, as `atan2(sqrt((1 - x)(1 + x)), x)` in f64.
@compile
@ieee
pub fn acosf(x: f32) -> f32 {
    if x != x or fabs(x) > 1.0 { return _nan() }
    let d: float = x
    return _atan2_64(sqrt((1.0 - d) * (1.0 + d)), d)
}

#: `asinf`, as `atan2(x, sqrt((1 - x)(1 + x)))` in f64.
@compile
@ieee
pub fn asinf(x: f32) -> f32 {
    if x != x or fabs(x) > 1.0 { return _nan() }
    let d: float = x
    return _atan2_64(d, sqrt((1.0 - d) * (1.0 + d)))
}

#: `atan2f` through fdlibm's double `atan`, rounded once; a zero `x` counts as +0.
@compile
@ieee
pub fn atan2f(y: f32, x: f32) -> f32 {
    if y != y or x != x { return _nan() }
    let yd: float = y
    let xd: float = x
    return _atan2_64(yd, xd)
}

@ieee
fn _dot(a: vec3, b: vec3) -> f32 {
    let s: f32 = 0.0
    return s + a.x * b.x + a.y * b.y + a.z * b.z
}

@ieee
fn _norm(a: vec3) -> f32 { return _sqrt(_dot(a, a)) }

@ieee
fn _unit(a: vec3) -> vec3 { return a * _div(1.0, _norm(a)) }

@ieee
fn _cross(a: vec3, b: vec3) -> vec3 {
    let x: f32 = a.y * b.z - a.z * b.y
    let y: f32 = -a.x * b.z + a.z * b.x
    let z: f32 = a.x * b.y - a.y * b.x
    return vec3(x, y, z)
}

@ieee
fn _q(w: f32, x: f32, y: f32, z: f32) -> quat { return quat(x, y, z, w) }

@ieee
fn _qmul(q: quat, p: quat) -> quat {
    let w: f32 = q.w * p.w - q.x * p.x - q.y * p.y - q.z * p.z
    let x: f32 = q.x * p.w + q.w * p.x - q.z * p.y + q.y * p.z
    let y: f32 = q.y * p.w + q.z * p.x + q.w * p.y - q.x * p.z
    let z: f32 = q.z * p.w - q.y * p.x + q.x * p.y + q.w * p.z
    return _q(w, x, y, z)
}

@ieee
fn _qdot(q: quat) -> f32 {
    let s: f32 = 0.0
    return s + q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z
}

@ieee
fn _qinv(q: quat) -> quat {
    let n: f32 = _qdot(q)
    return _q(_div(q.w, n), _div(-q.x, n), _div(-q.y, n), _div(-q.z, n))
}

@ieee
fn _qscale(q: quat, k: f32) -> quat { return _q(q.w * k, q.x * k, q.y * k, q.z * k) }

@ieee
fn _qnormalized(q: quat) -> quat { return _qscale(q, _div(1.0, _sqrt(_qdot(q)))) }

@ieee
fn _sign_of_first(q: quat) -> f32 {
    if _gt(fabs(q.w), FLT_EPS) { return if q.w < 0.0 { -1.0 } else { 1.0 } }
    if _gt(fabs(q.x), FLT_EPS) { return if q.x < 0.0 { -1.0 } else { 1.0 } }
    if _gt(fabs(q.y), FLT_EPS) { return if q.y < 0.0 { -1.0 } else { 1.0 } }
    if _gt(fabs(q.z), FLT_EPS) { return if q.z < 0.0 { -1.0 } else { 1.0 } }
    return 0.0
}

@ieee
fn _qcanonical(q: quat) -> quat {
    let s = _sign_of_first(q)
    if s == 0.0 { return q }
    return _qscale(q, s)
}

@ieee
fn _dcm_z(q: quat) -> vec3 {
    let a = q.w
    let b = q.x
    let c = q.y
    let d = q.z
    let two: f32 = 2.0
    let x: f32 = two * (a * c + b * d)
    let y: f32 = two * (c * d - a * b)
    let z: f32 = a * a - b * b - c * c + d * d
    return vec3(x, y, z)
}

@ieee
fn _rotate(q: quat, v: vec3) -> vec3 {
    let zero: f32 = 0.0
    let r = _qmul(_qmul(q, _q(zero, v.x, v.y, v.z)), _qinv(q))
    return vec3(r.x, r.y, r.z)
}

@ieee
fn _quat_between(src: vec3, dst: vec3) -> quat {
    var cr = _cross(src, dst)
    let d: f32 = _dot(src, dst)
    var w: f32 = 0.0
    if _lt(_norm(cr), 1e-5) and _lt(d, 0.0) {
        let ax: f32 = fabs(src.x)
        let ay: f32 = fabs(src.y)
        let az: f32 = fabs(src.z)
        var pick = vec3(0.0, 0.0, 1.0)
        if _lt(ax, ay) {
            if _lt(ax, az) { pick = vec3(1.0, 0.0, 0.0) }
        } elif _lt(ay, az) {
            pick = vec3(0.0, 1.0, 0.0)
        }
        cr = _cross(src, pick)
    } else {
        w = d + _sqrt(_dot(src, src) * _dot(dst, dst))
    }
    return _qnormalized(_q(w, cr.x, cr.y, cr.z))
}

@ieee
fn _quat_from_rotvec(v: vec3) -> quat {
    let angle: f32 = _norm(v)
    if _lt(angle, 1e-10) { return _q(1.0, 0.0, 0.0, 0.0) }
    let axis = _unit(v)
    let half: f32 = angle / 2.0
    let mag: f32 = sinf(half)
    return _q(cosf(half), axis.x * mag, axis.y * mag, axis.z * mag)
}

@ieee
fn _quat_from_axes(bx: vec3, by: vec3, bz: vec3) -> quat {
    var t: f32 = 0.0
    t = t + bx.x + by.y + bz.z
    if _gt(t, 0.0) {
        t = _sqrt(1.0 + t)
        let w: f32 = 0.5 * t
        t = 0.5 / t
        return _q(w, (by.z - bz.y) * t, (bz.x - bx.z) * t, (bx.y - by.x) * t)
    }
    if _gt(bx.x, by.y) and _gt(bx.x, bz.z) {
        t = _sqrt(1.0 + bx.x - by.y - bz.z)
        let x: f32 = 0.5 * t
        t = 0.5 / t
        return _q((by.z - bz.y) * t, x, (bx.y + by.x) * t, (bz.x + bx.z) * t)
    }
    if _gt(by.y, bz.z) {
        t = _sqrt(1.0 - bx.x + by.y - bz.z)
        let y: f32 = 0.5 * t
        t = 0.5 / t
        return _q((bz.x - bx.z) * t, (bx.y + by.x) * t, y, (by.z + bz.y) * t)
    }
    t = _sqrt(1.0 - bx.x - by.y + bz.z)
    let z: f32 = 0.5 * t
    t = 0.5 / t
    return _q((bx.y - by.x) * t, (bz.x + bx.z) * t, (by.z + bz.y) * t, z)
}

@ieee
fn _load3(b: list[float], o: int) -> vec3 {
    let x: f32 = b[o]
    let y: f32 = b[o + 1]
    let z: f32 = b[o + 2]
    return vec3(x, y, z)
}

@ieee
fn _store3(b: list[float], o: int, v: vec3) -> void {
    b[o] = v.x
    b[o + 1] = v.y
    b[o + 2] = v.z
}

@ieee
fn _loadq(b: list[float], o: int) -> quat {
    let w: f32 = b[o]
    let x: f32 = b[o + 1]
    let y: f32 = b[o + 2]
    let z: f32 = b[o + 3]
    return _q(w, x, y, z)
}

@ieee
fn _storeq(b: list[float], o: int, q: quat) -> void {
    b[o] = q.w
    b[o + 1] = q.x
    b[o + 2] = q.y
    b[o + 3] = q.z
}

@ieee
fn _add_if_not_nan(sp: f32, add: f32) -> f32 {
    if _finite(sp) and _finite(add) { return sp + add }
    if not _finite(sp) { return add }
    return sp
}

@ieee
fn _vnorm2(x: f32, y: f32) -> f32 {
    let s: f32 = 0.0
    return _sqrt(s + x * x + y * y)
}

#: PX4 `ControlMath::constrainXY` on `(v0x, v0y)` and `(v1x, v1y)`, as a vec3 with z = 0.
@ieee
fn constrain_xy(v0x: f32, v0y: f32, v1x: f32, v1y: f32, limit: f32) -> vec3 {
    let sx: f32 = v0x + v1x
    let sy: f32 = v0y + v1y
    let n0: f32 = _vnorm2(v0x, v0y)
    if _le(_vnorm2(sx, sy), limit) { return vec3(sx, sy, 0.0) }
    if _ge(n0, limit) {
        let k: f32 = _div(1.0, n0)
        return vec3(v0x * k * limit, v0y * k * limit, 0.0)
    }
    let dx: f32 = v1x - v0x
    let dy: f32 = v1y - v0y
    if _lt(fabs(_vnorm2(dx, dy)), 0.001) {
        let k: f32 = _div(1.0, n0)
        return vec3(v0x * k * limit, v0y * k * limit, 0.0)
    }
    if _lt(n0, 0.001) {
        let k: f32 = _div(1.0, _vnorm2(v1x, v1y))
        return vec3(v1x * k * limit, v1y * k * limit, 0.0)
    }
    let k: f32 = _div(1.0, _vnorm2(v1x, v1y))
    let ux: f32 = v1x * k
    let uy: f32 = v1y * k
    let zero: f32 = 0.0
    let m: f32 = zero + ux * v0x + uy * v0y
    let c: f32 = zero + v0x * v0x + v0y * v0y - limit * limit
    let s: f32 = -m + _sqrt(m * m - c)
    return vec3(v0x + ux * s, v0y + uy * s, 0.0)
}

#: PX4 `ControlMath::limitTilt` of `body` against the world z axis.
@ieee
fn limit_tilt(body: vec3, max_angle: f32) -> vec3 {
    let world = vec3(0.0, 0.0, 1.0)
    let d: f32 = _dot(body, world)
    var rej = body - world * d
    var angle: f32 = atan2f(_norm(rej), d)
    angle = _min(angle, max_angle)
    if _lt(_dot(rej, rej), FLT_EPS) { rej = vec3(1.0, rej.y, rej.z) }
    return world * cosf(angle) + _unit(rej) * sinf(angle)
}

#: PX4 `ControlMath::bodyzToAttitude`: the attitude with body z along `body_z` and heading `yaw`.
@ieee
fn bodyz_to_attitude(body_z_in: vec3, yaw: f32) -> quat {
    var bz = body_z_in
    if _lt(_dot(bz, bz), FLT_EPS) { bz = vec3(bz.x, bz.y, 1.0) }
    bz = _unit(bz)
    let yc = vec3(-sinf(yaw), cosf(yaw), 0.0)
    var bx = _cross(yc, bz)
    if _lt(bz.z, 0.0) { bx = -bx }
    if _lt(fabs(bz.z), 0.000001) { bx = vec3(0.0, 0.0, 1.0) }
    bx = _unit(bx)
    let by = _cross(bz, bx)
    return _quat_from_axes(bx, by, bz)
}

#: PX4 `PositionControl::setState`, `setInputSetpoint` and `update(dt)`: P on position, PID on
#: velocity with tracking anti-windup, thrust vector with tilt limit and vertical priority.
#: Returns whether the outputs are valid, as `update` does.
@compile
@ieee
pub fn position_update(pc: list[float], ob: list[bool], oo: list[float]) -> bool {
    let pos = _load3(oo, OI_POS)
    let vel = _load3(oo, OI_VEL)
    let vel_dot = _load3(oo, OI_ACC)
    let yaw: f32 = oo[OI_YAW]
    let pos_sp = _load3(oo, OI_POS_SP)
    var vel_sp = _load3(oo, OI_VEL_SP)
    var acc_sp = _load3(oo, OI_ACC_SP)
    var yaw_sp: f32 = oo[OI_YAW_SP]
    var yawspeed_sp: f32 = oo[OI_YAWSPEED_SP]
    let dt: f32 = oo[OI_DT]
    var thr = _load3(pc, PC_THR_SP)
    var valid = true
    valid = valid and (_finite(pos_sp.x) or _finite(vel_sp.x) or _finite(acc_sp.x))
    valid = valid and (_finite(pos_sp.y) or _finite(vel_sp.y) or _finite(acc_sp.y))
    valid = valid and (_finite(pos_sp.z) or _finite(vel_sp.z) or _finite(acc_sp.z))
    valid = valid and _finite(pos_sp.x) == _finite(pos_sp.y)
    valid = valid and _finite(vel_sp.x) == _finite(vel_sp.y)
    valid = valid and _finite(acc_sp.x) == _finite(acc_sp.y)
    if _finite(pos_sp.x) { valid = valid and _finite(pos.x) }
    if _finite(pos_sp.y) { valid = valid and _finite(pos.y) }
    if _finite(pos_sp.z) { valid = valid and _finite(pos.z) }
    if _finite(vel_sp.x) { valid = valid and _finite(vel.x) and _finite(vel_dot.x) }
    if _finite(vel_sp.y) { valid = valid and _finite(vel.y) and _finite(vel_dot.y) }
    if _finite(vel_sp.z) { valid = valid and _finite(vel.z) and _finite(vel_dot.z) }
    if valid {
        let pp = _load3(pc, PC_POS_P)
        var vsp_pos = vec3(
            (pos_sp.x - pos.x) * pp.x,
            (pos_sp.y - pos.y) * pp.y,
            (pos_sp.z - pos.z) * pp.z
        )
        vel_sp = vec3(
            _add_if_not_nan(vel_sp.x, vsp_pos.x),
            _add_if_not_nan(vel_sp.y, vsp_pos.y),
            _add_if_not_nan(vel_sp.z, vsp_pos.z)
        )
        vsp_pos = vec3(
            _add_if_not_nan(vsp_pos.x, 0.0),
            _add_if_not_nan(vsp_pos.y, 0.0),
            _add_if_not_nan(vsp_pos.z, 0.0)
        )
        let lim_vh: f32 = pc[PC_LIM_VH]
        let lim_up: f32 = pc[PC_LIM_VUP]
        let lim_dn: f32 = pc[PC_LIM_VDN]
        let xy = constrain_xy(
            vsp_pos.x,
            vsp_pos.y,
            vel_sp.x - vsp_pos.x,
            vel_sp.y - vsp_pos.y,
            lim_vh
        )
        vel_sp = vec3(xy.x, xy.y, _constrain(vel_sp.z, -lim_up, lim_dn))

        var vint = _load3(pc, PC_VEL_INT)
        let g: f32 = ONE_G
        vint = vec3(vint.x, vint.y, _constrain(vint.z, -g, g))
        let vp = _load3(pc, PC_VEL_P)
        let vi = _load3(pc, PC_VEL_I)
        let vd = _load3(pc, PC_VEL_D)
        var ex: f32 = vel_sp.x - vel.x
        var ey: f32 = vel_sp.y - vel.y
        var ez: f32 = vel_sp.z - vel.z
        let ax: f32 = ex * vp.x + vint.x - vel_dot.x * vd.x
        let ay: f32 = ey * vp.y + vint.y - vel_dot.y * vd.y
        let az: f32 = ez * vp.z + vint.z - vel_dot.z * vd.z
        acc_sp = vec3(
            _add_if_not_nan(acc_sp.x, ax),
            _add_if_not_nan(acc_sp.y, ay),
            _add_if_not_nan(acc_sp.z, az)
        )

        let hover: f32 = pc[PC_HOVER]
        let thr_min: f32 = pc[PC_THR_MIN]
        let thr_max: f32 = pc[PC_THR_MAX]
        var z_force: f32 = -g
        if not ob[OB_DECOUPLE] { z_force = z_force + acc_sp.z }
        let tilt: f32 = pc[PC_TILT]
        let body_z = limit_tilt(_unit(vec3(-acc_sp.x, -acc_sp.y, -z_force)), tilt)
        let thrust_ned_z: f32 = acc_sp.z * (hover / g) - hover
        let cos_body: f32 = _dot(vec3(0.0, 0.0, 1.0), body_z)
        let collective: f32 = _min(_div(thrust_ned_z, cos_body), -thr_min)
        thr = body_z * collective

        if (_gt(thr.z, -thr_min) or thr.z == -thr_min) and (_gt(ez, 0.0) or ez == 0.0) {
            ez = 0.0
        } elif (_lt(thr.z, -thr_max) or thr.z == -thr_max) and (_lt(ez, 0.0) or ez == 0.0) {
            ez = 0.0
        }
        let txy_x: f32 = thr.x
        let txy_y: f32 = thr.y
        let txy_norm: f32 = _vnorm2(txy_x, txy_y)
        let tmax_sq: f32 = thr_max * thr_max
        let margin: f32 = pc[PC_XY_MARG]
        let alloc_h: f32 = _min(txy_norm, margin)
        let tz_max_sq: f32 = tmax_sq - alloc_h * alloc_h
        thr = vec3(thr.x, thr.y, _max(thr.z, -_sqrt(tz_max_sq)))
        let txy_max_sq: f32 = tmax_sq - thr.z * thr.z
        var txy_max: f32 = 0.0
        if _gt(txy_max_sq, 0.0) { txy_max = sqrt(txy_max_sq) }
        if _gt(txy_norm, txy_max) {
            let k: f32 = _div(1.0, txy_norm)
            thr = vec3(txy_x * k * txy_max, txy_y * k * txy_max, thr.z)
        }
        let gh: f32 = g / hover
        let px: f32 = thr.x * gh
        let py: f32 = thr.y * gh
        let zero: f32 = 0.0
        let want: f32 = zero + acc_sp.x * acc_sp.x + acc_sp.y * acc_sp.y
        let got: f32 = zero + px * px + py * py
        if _gt(want, got) {
            let arw: f32 = 2.0 / vp.x
            ex = ex - (acc_sp.x - px) * arw
            ey = ey - (acc_sp.y - py) * arw
        }
        ex = _add_if_not_nan(ex, 0.0)
        ey = _add_if_not_nan(ey, 0.0)
        ez = _add_if_not_nan(ez, 0.0)
        vint = vec3(vint.x + ex * vi.x * dt, vint.y + ey * vi.y * dt, vint.z + ez * vi.z * dt)
        _store3(pc, PC_VEL_INT, vint)
        _store3(pc, PC_THR_SP, thr)
        if not _finite(yawspeed_sp) { yawspeed_sp = 0.0 }
        if not _finite(yaw_sp) { yaw_sp = yaw }
    }
    _store3(oo, OO_VEL_SP, vel_sp)
    _store3(oo, OO_ACC_SP, acc_sp)
    _store3(oo, OO_THR_SP, thr)
    oo[OO_YAW_SP] = yaw_sp
    oo[OO_YAWSPEED_SP] = yawspeed_sp
    let ok = valid and
        _finite(acc_sp.x) and
        _finite(acc_sp.y) and
        _finite(acc_sp.z) and
        _finite(thr.x) and
        _finite(thr.y) and
        _finite(thr.z)
    ob[OB_VALID] = ok
    return ok
}

#: PX4 `matrix::wrap_pi`: `x` wrapped into [-pi, pi) by whole turns.
@compile
@ieee
pub fn wrap_pi(x: f32) -> f32 {
    let pi: f32 = 3.141592653589793
    let low: f32 = -pi
    if _le(low, x) and _lt(x, pi) { return x }
    let range: f32 = pi - low
    let inv: f32 = 1.0 / range
    let turns: f32 = floor((x - low) * inv)
    return x - range * turns
}

#: PX4 `PositionControl::updateHoverThrust`: set the hover thrust (clamped to [0.1, 0.9]) and move
#: the vertical integrator so the thrust for the current acceleration setpoint is unchanged.
@compile
@ieee
pub fn update_hover_thrust(pc: list[float], oo: list[float], hover: f32) -> void {
    let previous: f32 = pc[PC_HOVER]
    let lo: f32 = 0.1
    let hi: f32 = 0.9
    let h = _constrain(hover, lo, hi)
    pc[PC_HOVER] = h
    let a: f32 = oo[OI_ACC_SP + 2]
    if _finite(a) {
        let g: f32 = ONE_G
        let vz: f32 = pc[PC_VEL_INT + 2]
        pc[PC_VEL_INT + 2] = vz + ((a - g) * previous / h + g - a)
    }
}

#: PX4 `ControlMath::thrustToAttitude` of the last thrust setpoint: `q_d` and body thrust z.
@compile
@ieee
pub fn thrust_to_attitude(oo: list[float]) -> void {
    let thr = _load3(oo, OO_THR_SP)
    let yaw: f32 = oo[OO_YAW_SP]
    let q = bodyz_to_attitude(-thr, yaw)
    _storeq(oo, OO_QD, q)
    oo[OO_THRUST_Z] = -_norm(thr)
}

@ieee
fn _propagate_reference(ac: list[float], qd: quat, yawspeed: f32, dt: f32) -> void {
    let q_ref = _loadq(ac, AC_QREF)
    let q_ref_inv = _qinv(q_ref)
    let yaw_axis = _dcm_z(q_ref_inv)
    var omega_cmd = vec3(0.0, 0.0, 0.0)
    if _finite(yawspeed) { omega_cmd = yaw_axis * yawspeed }
    _store3(ac, AC_OMEGA_CMD, omega_cmd)
    let q_err = _qcanonical(_qmul(q_ref_inv, qd))
    let two: f32 = 2.0
    let e = vec3(q_err.x * two, q_err.y * two, q_err.z * two)
    let wn: f32 = ac[AC_WN]
    let kq: f32 = ac[AC_KQ]
    let w_dt: f32 = wn * dt
    let emt: f32 = expf(-w_dt)
    let a: f32 = (1.0 + w_dt) * emt
    let b: f32 = dt * emt
    let gamma: f32 = kq * dt * emt
    let delta: f32 = (1.0 - w_dt) * emt
    let unlocked = _finite(yawspeed) and _gt(fabs(yawspeed), FLT_EPS)
    var e_heading = vec3(0.0, 0.0, 0.0)
    if unlocked { e_heading = yaw_axis * _dot(e, yaw_axis) }
    let e_f = e - e_heading
    let corr = _load3(ac, AC_OMEGA_CORR)
    let one_a: f32 = 1.0 - a
    let delta_phi = e_f * one_a + corr * b + e_heading
    _store3(ac, AC_OMEGA_CORR, e_f * gamma + corr * delta)
    _storeq(ac, AC_QREF, _qnormalized(_qmul(q_ref, _quat_from_rotvec(delta_phi))))
}

#: PX4 `AttitudeControl::setAttitudeSetpoint`: rejects a setpoint without attitude, snaps the
#: reference model on the first call or a non-positive `dt`, otherwise propagates it.
@compile
@ieee
pub fn attitude_set_setpoint(ac: list[float], ob: list[bool], oo: list[float]) -> bool {
    let qd = _loadq(oo, OO_QD)
    let yawspeed: f32 = oo[OO_YAWSPEED_SP]
    let dt: f32 = oo[OI_SP_DT]
    let norm: f32 = _sqrt(_qdot(qd))
    if not _finite(norm) or _lt(norm, 1e-3) {
        ob[OB_SP_OK] = false
        return false
    }
    let qn = _qscale(qd, 1.0 / norm)
    if ob[OB_REF_INIT] and _gt(dt, 0.0) {
        _propagate_reference(ac, qn, yawspeed, dt)
    } else {
        _storeq(ac, AC_QREF, qn)
        _store3(ac, AC_OMEGA_CORR, vec3(0.0, 0.0, 0.0))
        _store3(ac, AC_OMEGA_CMD, vec3(0.0, 0.0, 0.0))
        ob[OB_REF_INIT] = true
    }
    ob[OB_SP_OK] = true
    return true
}

#: PX4 `AttitudeControl::update(q)`: the body rate setpoint from the reference attitude, with the
#: yaw weight, the reference rates fed forward and the rate limits.
@compile
@ieee
pub fn attitude_update(ac: list[float], oo: list[float]) -> void {
    let q = _loadq(oo, OI_Q)
    let q_ref = _loadq(ac, AC_QREF)
    var qd = q_ref
    let e_z = _dcm_z(q)
    let e_z_d = _dcm_z(qd)
    var qd_red = _quat_between(e_z, e_z_d)
    let one: f32 = 1.0
    let near_one: f32 = one - 1e-5
    if _gt(fabs(qd_red.x), near_one) or _gt(fabs(qd_red.y), near_one) {
        qd_red = qd
    } else {
        qd_red = _qmul(qd_red, q)
    }
    let dyaw = _qcanonical(_qmul(_qinv(qd_red), qd))
    let dw = _constrain(dyaw.w, -1.0, 1.0)
    let dz = _constrain(dyaw.z, -1.0, 1.0)
    let yaw_w: f32 = ac[AC_YAW_W]
    let zero: f32 = 0.0
    qd = _qmul(qd_red, _q(cosf(yaw_w * acosf(dw)), zero, zero, sinf(yaw_w * asinf(dz))))
    let q_inv = _qinv(q)
    let qe = _qcanonical(_qmul(q_inv, qd))
    let two: f32 = 2.0
    let gain = _load3(ac, AC_GAIN)
    var rate = vec3(qe.x * two * gain.x, qe.y * two * gain.y, qe.z * two * gain.z)
    let q_rel = _qmul(q_inv, q_ref)
    rate = rate + _rotate(q_rel, _load3(ac, AC_OMEGA_CMD))
    let ff_gain: f32 = ac[AC_FF_GAIN]
    let ff_max: f32 = ac[AC_FF_MAX]
    let ff_raw = _rotate(q_rel, _load3(ac, AC_OMEGA_CORR))
    var ff = vec3(ff_raw.x * ff_gain, ff_raw.y * ff_gain, ff_raw.z * ff_gain)
    if _gt(ff_max, 0.0) {
        ff = vec3(
            _constrain(ff.x, -ff_max, ff_max),
            _constrain(ff.y, -ff_max, ff_max),
            _constrain(ff.z, -ff_max, ff_max)
        )
    }
    rate = rate + ff
    let lim = _load3(ac, AC_RATE_LIM)
    rate = vec3(
        _constrain(rate.x, -lim.x, lim.x),
        _constrain(rate.y, -lim.y, lim.y),
        _constrain(rate.z, -lim.z, lim.z)
    )
    _store3(oo, OO_RATE_SP, rate)
    _storeq(oo, OO_QREF, q_ref)
}

#: One outer-loop cycle: position control, the attitude setpoint it implies, and the attitude
#: controller's rate setpoint for the current attitude.
@compile
@ieee
pub fn outer_step(pc: list[float], ac: list[float], ob: list[bool], oo: list[float]) -> void {
    position_update(pc, ob, oo)
    thrust_to_attitude(oo)
    attitude_set_setpoint(ac, ob, oo)
    attitude_update(ac, oo)
}

#: `steps` outer cycles over recorded inputs (row `k` of `inputs` holds the 27 input slots).
#: Returns the sum of roll rate setpoints.
@compile
@ieee
pub fn outer_run(
    pc: list[float],
    ac: list[float],
    ob: list[bool],
    oo: list[float],
    inputs: list[float],
    rows: int,
    steps: int
) -> float {
    var total: f32 = 0.0
    for k in 0..steps {
        let r = k % rows
        for j in 0..OO_VEL_SP { oo[j] = inputs[r * OO_VEL_SP + j] }
        outer_step(pc, ac, ob, oo)
        let x: f32 = oo[OO_RATE_SP]
        total = total + x
    }
    return total
}
