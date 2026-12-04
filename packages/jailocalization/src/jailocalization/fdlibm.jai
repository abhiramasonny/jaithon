#: sin, cos, atan, atan2, asin and acos ported from musl (fdlibm lineage) operation for operation, so
#: results are bit-identical to the libm the robot_localization exact oracle links. See NOTICE.
from std.math import frexp, ldexp, sqrt, fabs, copysign, INF, NAN, sin as host_sin, cos as host_cos

let _M52: int = (1 << 52) - 1

#: The IEEE bits of |x| (sign dropped) for finite or infinite x.
pub fn abs_bits(x: float) -> int {
    let ax = fabs(x)
    if ax == 0.0 { return 0 }
    if ax != ax { return 0x7FF8000000000000 }
    if ax == INF { return 0x7FF0000000000000 }
    let (m, e) = frexp(ax)
    if e > -1022 { return e + 1022 << 52 | int(ldexp(m, 53)) - (1 << 52) }
    return int(ldexp(ax, 1074))
}

#: The non-negative double whose IEEE bits are `b`.
pub fn from_bits(b: int) -> float {
    let field = b >> 52
    let mant = b & _M52
    if field == 0 { return ldexp(float(mant), -1074) }
    return ldexp(float((1 << 52) + mant), field - 1075)
}

fn _hi(x: float) -> int { return abs_bits(x) >> 32 }

fn _neg(x: float) -> bool { return copysign(1.0, x) < 0.0 }

#: `x` with the low 32 bits of its significand cleared (musl's SET_LOW_WORD(x, 0)).
fn _clear_low(x: float) -> float {
    let b = abs_bits(x)
    let v = from_bits(b - (b & 0xFFFFFFFF))
    return if _neg(x) { -v } else { v }
}

const _S1: float = -1.66666666666666324348e-01
const _S2: float = 8.33333333332248946124e-03
const _S3: float = -1.98412698298579493134e-04
const _S4: float = 2.75573137070700676789e-06
const _S5: float = -2.50507602534068634195e-08
const _S6: float = 1.58969099521155010221e-10
const _C1: float = 4.16666666666666019037e-02
const _C2: float = -1.38888888888741095749e-03
const _C3: float = 2.48015872894767294178e-05
const _C4: float = -2.75573143513906633035e-07
const _C5: float = 2.08757232129817482790e-09
const _C6: float = -1.13596475577881948265e-11

@compile
fn _ksin(x: float, y: float, iy: int) -> float {
    let z: float = x * x
    let w: float = z * z
    let r: float = _S2 + z * (_S3 + z * _S4) + z * w * (_S5 + z * _S6)
    let v: float = z * x
    if iy == 0 { return x + v * (_S1 + z * r) }
    return x - (z * (0.5 * y - v * r) - y - v * _S1)
}

@compile
fn _kcos(x: float, y: float) -> float {
    let z: float = x * x
    let w: float = z * z
    let r: float = z * (_C1 + z * (_C2 + z * _C3)) + w * w * (_C4 + z * (_C5 + z * _C6))
    let hz: float = 0.5 * z
    let w2: float = 1.0 - hz
    return w2 + (1.0 - w2 - hz + (z * r - x * y))
}

const _TOINT: float = 6755399441055744.0
const _PIO4: float = 0.78539816339744827900
const _INVPIO2: float = 6.36619772367581382433e-01
const _PIO2_1: float = 1.57079632673412561417e+00
const _PIO2_1T: float = 6.07710050650619224932e-11
const _PIO2_2: float = 6.07710050630396597660e-11
const _PIO2_2T: float = 2.02226624879595063154e-21
const _PIO2_3: float = 2.02226624871116645580e-21
const _PIO2_3T: float = 8.47842766036889956997e-32

fn _exp_field(x: float) -> int { return abs_bits(x) >> 52 }

#: musl's __rem_pio2 for |x| < 2^20 pi/2: writes y0, y1 into `y` and returns n.
fn _rem_pio2(x: float, y: list[float]) -> int {
    let ix = _hi(x)
    let sign = _neg(x)
    var medium = false
    if ix <= 0x400F6A7A {
        if ix & 0xFFFFF == 0x921FB {
            medium = true
        } elif ix <= 0x4002D97C {
            return _small(x, sign, 1, y)
        } else {
            return _small(x, sign, 2, y)
        }
    } elif ix <= 0x401C463B {
        if ix <= 0x4015FDBC {
            if ix == 0x4012D97C { medium = true } else { return _small(x, sign, 3, y) }
        } else {
            if ix == 0x401921FB { medium = true } else { return _small(x, sign, 4, y) }
        }
    }
    var fn_: float = x * _INVPIO2 + _TOINT - _TOINT
    var n = int(fn_)
    var r: float = x - fn_ * _PIO2_1
    var w: float = fn_ * _PIO2_1T
    if r - w < -_PIO4 {
        n -= 1
        fn_ = fn_ - 1.0
        r = x - fn_ * _PIO2_1
        w = fn_ * _PIO2_1T
    } elif r - w > _PIO4 {
        n += 1
        fn_ = fn_ + 1.0
        r = x - fn_ * _PIO2_1
        w = fn_ * _PIO2_1T
    }
    y[0] = r - w
    let ex = ix >> 20
    var ey = _exp_field(y[0])
    if ex - ey > 16 {
        var t: float = r
        w = fn_ * _PIO2_2
        r = t - w
        w = fn_ * _PIO2_2T - (t - r - w)
        y[0] = r - w
        ey = _exp_field(y[0])
        if ex - ey > 49 {
            t = r
            w = fn_ * _PIO2_3
            r = t - w
            w = fn_ * _PIO2_3T - (t - r - w)
            y[0] = r - w
        }
    }
    y[1] = r - y[0] - w
    return n
}

fn _small(x: float, sign: bool, k: int, y: list[float]) -> int {
    let kf = float(k)
    if not sign {
        let z: float = x - kf * _PIO2_1
        y[0] = z - kf * _PIO2_1T
        y[1] = z - y[0] - kf * _PIO2_1T
        return k
    }
    let z: float = x + kf * _PIO2_1
    y[0] = z + kf * _PIO2_1T
    y[1] = z - y[0] + kf * _PIO2_1T
    return -k
}

let _LIMIT: float = from_bits(0x413921FB << 32)
let _PIO4_LIMIT: float = from_bits(0x3FE921FC << 32)
let _COS_TINY: float = from_bits(0x3E46A09E << 32)
var _y: list[float] = [0.0, 0.0]

#: sin(x), bit-identical to musl for |x| < 2^20 pi/2 (the host libm above that).
pub fn sin(x: float) -> float {
    let ax = fabs(x)
    if ax < _PIO4_LIMIT {
        if ax < 1.4901161193847656e-08 { return x }
        return _ksin(x, 0.0, 0)
    }
    if x != x or ax == INF { return x - x }
    if ax >= _LIMIT { return host_sin(x) }
    let n = _rem_pio2(x, _y) & 3
    if n == 0 { return _ksin(_y[0], _y[1], 1) }
    if n == 1 { return _kcos(_y[0], _y[1]) }
    if n == 2 { return -_ksin(_y[0], _y[1], 1) }
    return -_kcos(_y[0], _y[1])
}

#: cos(x), bit-identical to musl for |x| < 2^20 pi/2.
pub fn cos(x: float) -> float {
    let ax = fabs(x)
    if ax < _PIO4_LIMIT {
        if ax < _COS_TINY { return 1.0 }
        return _kcos(x, 0.0)
    }
    if x != x or ax == INF { return x - x }
    if ax >= _LIMIT { return host_cos(x) }
    let n = _rem_pio2(x, _y) & 3
    if n == 0 { return _kcos(_y[0], _y[1]) }
    if n == 1 { return -_ksin(_y[0], _y[1], 1) }
    if n == 2 { return -_kcos(_y[0], _y[1]) }
    return _ksin(_y[0], _y[1], 1)
}

let _ATANHI: list[float] = [
    4.63647609000806093515e-01,
    7.85398163397448278999e-01,
    9.82793723247329054082e-01,
    1.57079632679489655800e+00,
]
let _ATANLO: list[float] = [
    2.26987774529616870924e-17,
    3.06161699786838301793e-17,
    1.39033110312309984516e-17,
    6.12323399573676603587e-17,
]
const _AT0: float = 3.33333333333329318027e-01
const _AT1: float = -1.99999999998764832476e-01
const _AT2: float = 1.42857142725034663711e-01
const _AT3: float = -1.11111104054623557880e-01
const _AT4: float = 9.09088713343650656196e-02
const _AT5: float = -7.69187620504482999495e-02
const _AT6: float = 6.66107313738753120669e-02
const _AT7: float = -5.83357013379057348645e-02
const _AT8: float = 4.97687799461593236017e-02
const _AT9: float = -3.65315727442169155270e-02
const _AT10: float = 1.62858201153657823623e-02

#: atan(x), bit-identical to musl.
pub fn atan(x0: float) -> float {
    var x = x0
    let ix = _hi(x)
    let sign = _neg(x)
    var id = -1
    if ix >= 0x44100000 {
        if x != x { return x }
        return if sign { -_ATANHI[3] } else { _ATANHI[3] }
    }
    if ix < 0x3FDC0000 {
        if ix < 0x3E400000 { return x }
    } else {
        x = fabs(x)
        if ix < 0x3FF30000 {
            if ix < 0x3FE60000 {
                id = 0
                x = (2.0 * x - 1.0) / (2.0 + x)
            } else {
                id = 1
                x = (x - 1.0) / (x + 1.0)
            }
        } elif ix < 0x40038000 {
            id = 2
            x = (x - 1.5) / (1.0 + 1.5 * x)
        } else {
            id = 3
            x = -1.0 / x
        }
    }
    let z: float = x * x
    let w: float = z * z
    let s1: float = z * (_AT0 + w * (_AT2 + w * (_AT4 + w * (_AT6 + w * (_AT8 + w * _AT10)))))
    let s2: float = w * (_AT1 + w * (_AT3 + w * (_AT5 + w * (_AT7 + w * _AT9))))
    if id < 0 { return x - x * (s1 + s2) }
    let r: float = _ATANHI[id] - (x * (s1 + s2) - _ATANLO[id] - x)
    return if sign { -r } else { r }
}

const _PI: float = 3.1415926535897931160E+00
const _PI_LO: float = 1.2246467991473531772E-16

#: atan2(y, x), bit-identical to musl.
pub fn atan2(y: float, x: float) -> float {
    if x != x or y != y { return x + y }
    if x == 1.0 { return atan(y) }
    let m = (if _neg(y) { 1 } else { 0 }) | (if _neg(x) { 2 } else { 0 })
    let ax = fabs(x)
    let ay = fabs(y)
    if ay == 0.0 {
        if m < 2 { return y }
        return if m == 2 { _PI } else { -_PI }
    }
    if ax == 0.0 { return if m & 1 == 1 { -_PI / 2.0 } else { _PI / 2.0 } }
    let inf = INF
    if ax == inf {
        if ay == inf {
            if m == 0 { return _PI / 4.0 }
            if m == 1 { return -_PI / 4.0 }
            if m == 2 { return 3.0 * _PI / 4.0 }
            return -3.0 * _PI / 4.0
        }
        if m == 0 { return 0.0 }
        if m == 1 { return -0.0 }
        if m == 2 { return _PI }
        return -_PI
    }
    let ix = _hi(ax)
    let iy = _hi(ay)
    if ix + (64 << 20) < iy or ay == inf { return if m & 1 == 1 { -_PI / 2.0 } else { _PI / 2.0 } }
    var z: float = 0.0
    if not (m & 2 == 2 and iy + (64 << 20) < ix) { z = atan(fabs(y / x)) }
    if m == 0 { return z }
    if m == 1 { return -z }
    if m == 2 { return _PI - (z - _PI_LO) }
    return z - _PI_LO - _PI
}

const _PIO2_HI: float = 1.57079632679489655800e+00
const _PIO2_LO: float = 6.12323399573676603587e-17
const _PS0: float = 1.66666666666666657415e-01
const _PS1: float = -3.25565818622400915405e-01
const _PS2: float = 2.01212532134862925881e-01
const _PS3: float = -4.00555345006794114027e-02
const _PS4: float = 7.91534994289814532176e-04
const _PS5: float = 3.47933107596021167570e-05
const _QS1: float = -2.40339491173441421878e+00
const _QS2: float = 2.02094576023350569471e+00
const _QS3: float = -6.88283971605453293030e-01
const _QS4: float = 7.70381505559019352791e-02

@compile
fn _r(z: float) -> float {
    let p: float = z * (_PS0 + z * (_PS1 + z * (_PS2 + z * (_PS3 + z * (_PS4 + z * _PS5)))))
    let q: float = 1.0 + z * (_QS1 + z * (_QS2 + z * (_QS3 + z * _QS4)))
    return p / q
}

#: asin(x), bit-identical to musl.
pub fn asin(x: float) -> float {
    let ix = _hi(x)
    if ix >= 0x3FF00000 {
        if fabs(x) == 1.0 { return x * _PIO2_HI }
        return NAN
    }
    if ix < 0x3FE00000 {
        if ix < 0x3E500000 and ix >= 0x00100000 { return x }
        return x + x * _r(x * x)
    }
    let z: float = (1.0 - fabs(x)) * 0.5
    let s: float = sqrt(z)
    let r: float = _r(z)
    var v: float = 0.0
    if ix >= 0x3FEF3333 {
        v = _PIO2_HI - (2.0 * (s + s * r) - _PIO2_LO)
    } else {
        let f: float = _clear_low(s)
        let c: float = (z - f * f) / (s + f)
        v = 0.5 * _PIO2_HI - (2.0 * s * r - (_PIO2_LO - 2.0 * c) - (0.5 * _PIO2_HI - 2.0 * f))
    }
    return if _neg(x) { -v } else { v }
}

#: acos(x), bit-identical to musl.
pub fn acos(x: float) -> float {
    let ix = _hi(x)
    if ix >= 0x3FF00000 {
        if x == 1.0 { return 0.0 }
        if x == -1.0 { return 2.0 * _PIO2_HI }
        return NAN
    }
    if ix < 0x3FE00000 {
        if ix <= 0x3C600000 { return _PIO2_HI }
        return _PIO2_HI - (x - (_PIO2_LO - x * _r(x * x)))
    }
    if _neg(x) {
        let z: float = (1.0 + x) * 0.5
        let s: float = sqrt(z)
        let w: float = _r(z) * s - _PIO2_LO
        return 2.0 * (_PIO2_HI - (s + w))
    }
    let z: float = (1.0 - x) * 0.5
    let s: float = sqrt(z)
    let df: float = _clear_low(s)
    let c: float = (z - df * df) / (s + df)
    let w: float = _r(z) * s + c
    return 2.0 * (df + w)
}
