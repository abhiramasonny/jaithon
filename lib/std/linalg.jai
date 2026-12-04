#: 32-bit linear algebra: vectors, matrices, quaternions and rigid transforms.
#: Every operation rounds to `float32`, so interpreted code, the typed tier and GPU kernels agree bit for bit.
#:
#: ```
#: let v = vec3(1.0, 2.0, 3.0)
#: (v + v * 2.0).length()          # 11.224972
#: quat.from_axis_angle(vec3(0.0, 0.0, 1.0), 1.5707964).rotate(vec3(1.0, 0.0, 0.0))
#: ```
import std.math as math

#: A 32-bit float. Interpreted code holds it as a `float` rounded to 32 bits.
pub type float32 = float

#: Short name for `float32`.
pub type f32 = float

#: Sized integers. Compiled code wraps them at their width; interpreted code holds an `int`.
pub type i8 = int

pub type i16 = int

pub type i32 = int

pub type u8 = int

pub type u16 = int

pub type u32 = int

pub type u64 = int

#: `x` rounded to the nearest `float32`.
pub fn round32(x: float32) -> float32 { return __prim__.f32_round(x) }

#: A list of `n` zeros stored as 32-bit floats: stores round, and compiled code reads it with no conversion.
#:
#: ```
#: var xs = zeros32(4)
#: xs[0] = 0.1   # holds round32(0.1)
#: ```
pub fn zeros32(n: int) -> list[float32] { return __prim__.list_typed(4, n) }

fn _r(x: float32) -> float32 { return __prim__.f32_round(x) }

#: The square root of `x` as a `float32`.
pub fn sqrt32(x: float32) -> float32 { return _r(math.sqrt(x)) }

#: `x` clamped into `[low, high]`.
pub fn clamp32(x: float32, low: float32, high: float32) -> float32 { return min(max(x, low), high) }

fn _pow2(n: int) -> float32 {
    var e = n
    var base: float32 = 2.0
    if e < 0 {
        e = -e
        base = 0.5
    }
    var out: float32 = 1.0
    while e > 0 {
        if e % 2 == 1 { out = _r(out * base) }
        base = _r(base * base)
        e = e // 2
    }
    return out
}

fn _sincos(x: float32, cosine: bool) -> float32 {
    var sign: float32 = 1.0
    var a = x
    if a < 0.0 {
        a = -a
        if not cosine { sign = -1.0 }
    }
    var j = int(_r(a * 1.2732394933700562))
    var y = _r(float(j))
    if j % 2 == 1 {
        j += 1
        y = _r(y + 1.0)
    }
    j = j % 8
    if j > 3 {
        sign = -sign
        j -= 4
    }
    if cosine and j > 1 { sign = -sign }
    let z = _r(
        _r(_r(a - _r(y * 0.78515625)) - _r(y * 0.00024187564849853515625)) -
            _r(y * 3.774895063202166e-08)
    )
    let zz = _r(z * z)
    var r: float32 = 0.0
    if (j == 1 or j == 2) != cosine {
        let p = _r(
            _r(_r(_r(2.44331567955669e-05 * zz) - 0.0013887316454201937) * zz) +
                0.04166664555668831
        )
        r = _r(_r(_r(_r(p * zz) * zz) - _r(0.5 * zz)) + 1.0)
    } else {
        let p = _r(
            _r(_r(_r(-0.00019515295571181923 * zz) + 0.008332161232829094) * zz) -
                0.16666655242443085
        )
        r = _r(_r(_r(p * zz) * z) + z)
    }
    return _r(sign * r)
}

#: The sine of `x` (radians), within 2 ulp for `|x| < 8192`.
pub fn sin32(x: float32) -> float32 { return _sincos(x, false) }

#: The cosine of `x` (radians), within 2 ulp for `|x| < 8192`.
pub fn cos32(x: float32) -> float32 { return _sincos(x, true) }

#: The tangent of `x` (radians).
pub fn tan32(x: float32) -> float32 { return _r(sin32(x) / cos32(x)) }

#: `e ** x`.
pub fn exp32(x: float32) -> float32 {
    if x > 88.72283935546875 { return _r(1.0000000150474662e+30 * 1.0000000150474662e+30) }
    if x < -103.97000122070312 { return 0.0 }
    let z = math.floor(_r(_r(1.4426950216293335 * x) + 0.5))
    let n = int(z)
    let a = _r(_r(x - _r(z * 0.693359375)) - _r(z * -0.00021219444170128554))
    let zz = _r(a * a)
    var p = _r(_r(0.00019875691214110702 * a) + 0.001398199936375022)
    p = _r(_r(p * a) + 0.008333452045917511)
    p = _r(_r(p * a) + 0.04166579619050026)
    p = _r(_r(p * a) + 0.1666666567325592)
    p = _r(_r(p * a) + 0.5)
    let y = _r(_r(_r(p * zz) + a) + 1.0)
    if n > 127 { return _r(_r(y * 2.0) * _pow2(n - 1)) }
    if n < -126 { return _r(_r(y * _pow2(n + 64)) * 5.421010862427522e-20) }
    return _r(y * _pow2(n))
}

#: The natural logarithm of `x`; NaN below zero and minus infinity at zero.
pub fn log32(x: float32) -> float32 {
    if not x > 0.0 {
        let inf = _r(1.0000000150474662e+30 * 1.0000000150474662e+30)
        if x == 0.0 { return -inf }
        return _r(inf - inf)
    }
    if x > 3.4028234663852886e38 { return x }
    var m = x
    var e = 0
    var k = 64
    var big: float32 = 18446744073709551616.0
    while k >= 1 {
        if m >= big {
            m = _r(m / big)
            e += k
        }
        if _r(m * big) < 1.0 {
            m = _r(m * big)
            e -= k
        }
        k = k // 2
        big = sqrt32(big)
    }
    m = _r(m * 0.5)
    e += 1
    if m < 0.7071067690849304 {
        e -= 1
        m = _r(_r(m + m) - 1.0)
    } else {
        m = _r(m - 1.0)
    }
    let z = _r(m * m)
    var p = _r(_r(0.07037683576345444 * m) - 0.11514610052108765)
    p = _r(_r(p * m) + 0.11676998436450958)
    p = _r(_r(p * m) - 0.12420140951871872)
    p = _r(_r(p * m) + 0.14249323308467865)
    p = _r(_r(p * m) - 0.16668057441711426)
    p = _r(_r(p * m) + 0.2000071406364441)
    p = _r(_r(p * m) - 0.24999994039535522)
    p = _r(_r(p * m) + 0.3333333134651184)
    var y = _r(_r(p * m) * z)
    let fe = _r(float(e))
    y = _r(y + _r(fe * -0.00021219444170128554))
    y = _r(y - _r(0.5 * z))
    return _r(_r(m + y) + _r(fe * 0.693359375))
}

#: `x ** y` as `exp(y * log(x))`; a few ulp.
pub fn pow32(x: float32, y: float32) -> float32 { return exp32(_r(y * log32(x))) }

#: The arctangent of `x`, in `[-pi/2, pi/2]`.
pub fn atan32(x: float32) -> float32 {
    var sign: float32 = 1.0
    var a = x
    if a < 0.0 {
        sign = -1.0
        a = -a
    }
    var base: float32 = 0.0
    if a > 2.4142136573791504 {
        base = 1.5707963705062866
        a = _r(-1.0 / a)
    } elif a > 0.4142135679721832 {
        base = 0.7853981852531433
        a = _r(_r(a - 1.0) / _r(a + 1.0))
    }
    let z = _r(a * a)
    var p = _r(_r(0.08053744584321976 * z) - 0.13877685368061066)
    p = _r(_r(p * z) + 0.19977711141109467)
    p = _r(_r(p * z) - 0.3333294987678528)
    let r = _r(_r(base + _r(_r(_r(p * z) * a) + a)))
    return _r(sign * r)
}

#: The angle of the point `(x, y)` from the positive x axis, in `[-pi, pi]`.
pub fn atan232(y: float32, x: float32) -> float32 {
    if x == 0.0 {
        if y > 0.0 { return 1.5707963705062866 }
        if y < 0.0 { return -1.5707963705062866 }
        return 0.0
    }
    let t = atan32(_r(y / x))
    if x > 0.0 { return t }
    if y < 0.0 { return _r(t - 3.1415927410125732) }
    return _r(t + 3.1415927410125732)
}

#: The arcsine of `x`, NaN outside `[-1, 1]`.
pub fn asin32(x: float32) -> float32 { return atan232(x, sqrt32(_r(_r(1.0 - x) * _r(1.0 + x)))) }

#: The arccosine of `x`, NaN outside `[-1, 1]`.
pub fn acos32(x: float32) -> float32 { return atan232(sqrt32(_r(_r(1.0 - x) * _r(1.0 + x))), x) }

#: A 2-component vector.
pub class vec2 {
    pub var x: float32
    pub var y: float32

    pub fn init(self, x: float32 = 0.0, y: float32 = 0.0) {
        self.x = _r(x)
        self.y = _r(y)
    }

    pub fn __add__(self, o: vec2) -> vec2 { return vec2(_r(self.x + o.x), _r(self.y + o.y)) }

    pub fn __sub__(self, o: vec2) -> vec2 { return vec2(_r(self.x - o.x), _r(self.y - o.y)) }

    pub fn __mul__(self, s: float32) -> vec2 { return vec2(_r(self.x * s), _r(self.y * s)) }

    pub fn __rmul__(self, s: float32) -> vec2 { return vec2(_r(s * self.x), _r(s * self.y)) }

    pub fn __div__(self, s: float32) -> vec2 { return vec2(_r(self.x / s), _r(self.y / s)) }

    pub fn __neg__(self) -> vec2 { return vec2(-self.x, -self.y) }

    pub fn __eq__(self, o: vec2) -> bool { return self.x == o.x and self.y == o.y }

    #: Component-wise product.
    pub fn cw_mul(self, o: vec2) -> vec2 { return vec2(_r(self.x * o.x), _r(self.y * o.y)) }

    pub fn dot(self, o: vec2) -> float32 { return _r(_r(self.x * o.x) + _r(self.y * o.y)) }

    pub fn length_sq(self) -> float32 { return self.dot(self) }

    pub fn length(self) -> float32 { return sqrt32(self.dot(self)) }

    #: This vector divided by its length.
    pub fn normalized(self) -> vec2 { return self / self.length() }

    pub fn to_list(self) -> list[float] { return [self.x, self.y] }

    pub static fn from_list(c: list[float]) -> vec2 { return vec2(c[0], c[1]) }

    pub fn __str__(self) -> str { return f"vec2({self.x}, {self.y})" }
}

#: A 3-component vector, 16 bytes in arrays like MSL `float3`.
pub class vec3 {
    pub var x: float32
    pub var y: float32
    pub var z: float32

    pub fn init(self, x: float32 = 0.0, y: float32 = 0.0, z: float32 = 0.0) {
        self.x = _r(x)
        self.y = _r(y)
        self.z = _r(z)
    }

    pub fn __add__(self, o: vec3) -> vec3 {
        return vec3(_r(self.x + o.x), _r(self.y + o.y), _r(self.z + o.z))
    }

    pub fn __sub__(self, o: vec3) -> vec3 {
        return vec3(_r(self.x - o.x), _r(self.y - o.y), _r(self.z - o.z))
    }

    pub fn __mul__(self, s: float32) -> vec3 {
        return vec3(_r(self.x * s), _r(self.y * s), _r(self.z * s))
    }

    pub fn __rmul__(self, s: float32) -> vec3 {
        return vec3(_r(s * self.x), _r(s * self.y), _r(s * self.z))
    }

    pub fn __div__(self, s: float32) -> vec3 {
        return vec3(_r(self.x / s), _r(self.y / s), _r(self.z / s))
    }

    pub fn __neg__(self) -> vec3 { return vec3(-self.x, -self.y, -self.z) }

    pub fn __eq__(self, o: vec3) -> bool {
        return self.x == o.x and self.y == o.y and self.z == o.z
    }

    #: Component-wise product.
    pub fn cw_mul(self, o: vec3) -> vec3 {
        return vec3(_r(self.x * o.x), _r(self.y * o.y), _r(self.z * o.z))
    }

    pub fn dot(self, o: vec3) -> float32 {
        return _r(_r(_r(self.x * o.x) + _r(self.y * o.y)) + _r(self.z * o.z))
    }

    pub fn cross(self, o: vec3) -> vec3 {
        return vec3(
            _r(_r(self.y * o.z) - _r(self.z * o.y)),
            _r(_r(self.z * o.x) - _r(self.x * o.z)),
            _r(_r(self.x * o.y) - _r(self.y * o.x))
        )
    }

    pub fn length_sq(self) -> float32 { return self.dot(self) }

    pub fn length(self) -> float32 { return sqrt32(self.dot(self)) }

    #: This vector divided by its length.
    pub fn normalized(self) -> vec3 { return self / self.length() }

    pub fn to_list(self) -> list[float] { return [self.x, self.y, self.z] }

    pub static fn from_list(c: list[float]) -> vec3 { return vec3(c[0], c[1], c[2]) }

    pub fn __str__(self) -> str { return f"vec3({self.x}, {self.y}, {self.z})" }
}

#: A 4-component vector.
pub class vec4 {
    pub var x: float32
    pub var y: float32
    pub var z: float32
    pub var w: float32

    pub fn init(self, x: float32 = 0.0, y: float32 = 0.0, z: float32 = 0.0, w: float32 = 0.0) {
        self.x = _r(x)
        self.y = _r(y)
        self.z = _r(z)
        self.w = _r(w)
    }

    pub fn __add__(self, o: vec4) -> vec4 {
        return vec4(_r(self.x + o.x), _r(self.y + o.y), _r(self.z + o.z), _r(self.w + o.w))
    }

    pub fn __sub__(self, o: vec4) -> vec4 {
        return vec4(_r(self.x - o.x), _r(self.y - o.y), _r(self.z - o.z), _r(self.w - o.w))
    }

    pub fn __mul__(self, s: float32) -> vec4 {
        return vec4(_r(self.x * s), _r(self.y * s), _r(self.z * s), _r(self.w * s))
    }

    pub fn __rmul__(self, s: float32) -> vec4 {
        return vec4(_r(s * self.x), _r(s * self.y), _r(s * self.z), _r(s * self.w))
    }

    pub fn __div__(self, s: float32) -> vec4 {
        return vec4(_r(self.x / s), _r(self.y / s), _r(self.z / s), _r(self.w / s))
    }

    pub fn __neg__(self) -> vec4 { return vec4(-self.x, -self.y, -self.z, -self.w) }

    pub fn __eq__(self, o: vec4) -> bool {
        return self.x == o.x and self.y == o.y and self.z == o.z and self.w == o.w
    }

    #: Component-wise product.
    pub fn cw_mul(self, o: vec4) -> vec4 {
        return vec4(_r(self.x * o.x), _r(self.y * o.y), _r(self.z * o.z), _r(self.w * o.w))
    }

    pub fn dot(self, o: vec4) -> float32 {
        return _r(_r(_r(_r(self.x * o.x) + _r(self.y * o.y)) + _r(self.z * o.z)) + _r(self.w * o.w))
    }

    pub fn length_sq(self) -> float32 { return self.dot(self) }

    pub fn length(self) -> float32 { return sqrt32(self.dot(self)) }

    #: This vector divided by its length.
    pub fn normalized(self) -> vec4 { return self / self.length() }

    pub fn to_list(self) -> list[float] { return [self.x, self.y, self.z, self.w] }

    pub static fn from_list(c: list[float]) -> vec4 { return vec4(c[0], c[1], c[2], c[3]) }

    pub fn __str__(self) -> str { return f"vec4({self.x}, {self.y}, {self.z}, {self.w})" }
}

#: `a . b` for 3-vectors.
pub fn dot(a: vec3, b: vec3) -> float32 { return a.dot(b) }

#: `a x b`.
pub fn cross(a: vec3, b: vec3) -> vec3 { return a.cross(b) }

#: The length of `v`.
pub fn length(v: vec3) -> float32 { return v.length() }

#: `v` divided by its length.
pub fn normalize(v: vec3) -> vec3 { return v.normalized() }

#: A 2x2 matrix stored as rows.
pub class mat22 {
    pub var r0: vec2
    pub var r1: vec2

    pub fn init(self, r0: vec2 = vec2(1.0, 0.0), r1: vec2 = vec2(0.0, 1.0)) {
        self.r0 = r0
        self.r1 = r1
    }

    #: Matrix times column vector.
    pub fn __mul__(self, v: vec2) -> vec2 { return vec2(self.r0.dot(v), self.r1.dot(v)) }

    pub fn __add__(self, o: mat22) -> mat22 { return mat22(self.r0 + o.r0, self.r1 + o.r1) }

    pub fn __sub__(self, o: mat22) -> mat22 { return mat22(self.r0 - o.r0, self.r1 - o.r1) }

    pub fn transpose(self) -> mat22 {
        return mat22(vec2(self.r0.x, self.r1.x), vec2(self.r0.y, self.r1.y))
    }

    #: Matrix product `self * o`.
    pub fn mul(self, o: mat22) -> mat22 {
        let t = o.transpose()
        return mat22(
            vec2(self.r0.dot(t.r0), self.r0.dot(t.r1)),
            vec2(self.r1.dot(t.r0), self.r1.dot(t.r1))
        )
    }

    pub fn det(self) -> float32 { return _r(_r(self.r0.x * self.r1.y) - _r(self.r0.y * self.r1.x)) }

    pub fn inverse(self) -> mat22 {
        let d = self.det()
        return mat22(
            vec2(_r(self.r1.y / d), _r(-self.r0.y / d)),
            vec2(_r(-self.r1.x / d), _r(self.r0.x / d))
        )
    }

    pub fn to_list(self) -> list[float] { return [self.r0.x, self.r0.y, self.r1.x, self.r1.y] }

    pub static fn from_list(c: list[float]) -> mat22 {
        return mat22(vec2(c[0], c[1]), vec2(c[2], c[3]))
    }

    pub fn __eq__(self, o: mat22) -> bool { return self.r0 == o.r0 and self.r1 == o.r1 }

    pub fn __str__(self) -> str { return f"mat22({self.r0}, {self.r1})" }
}

#: A 3x3 matrix stored as rows, 48 bytes in arrays like MSL `float3x3`.
pub class mat33 {
    pub var r0: vec3
    pub var r1: vec3
    pub var r2: vec3

    pub fn init(
        self,
        r0: vec3 = vec3(1.0, 0.0, 0.0),
        r1: vec3 = vec3(0.0, 1.0, 0.0),
        r2: vec3 = vec3(0.0, 0.0, 1.0)
    ) {
        self.r0 = r0
        self.r1 = r1
        self.r2 = r2
    }

    #: Matrix times column vector.
    pub fn __mul__(self, v: vec3) -> vec3 {
        return vec3(self.r0.dot(v), self.r1.dot(v), self.r2.dot(v))
    }

    pub fn __add__(self, o: mat33) -> mat33 {
        return mat33(self.r0 + o.r0, self.r1 + o.r1, self.r2 + o.r2)
    }

    pub fn __sub__(self, o: mat33) -> mat33 {
        return mat33(self.r0 - o.r0, self.r1 - o.r1, self.r2 - o.r2)
    }

    pub fn transpose(self) -> mat33 {
        return mat33(
            vec3(self.r0.x, self.r1.x, self.r2.x),
            vec3(self.r0.y, self.r1.y, self.r2.y),
            vec3(self.r0.z, self.r1.z, self.r2.z)
        )
    }

    #: Matrix product `self * o`.
    pub fn mul(self, o: mat33) -> mat33 {
        let t = o.transpose()
        return mat33(t * self.r0, t * self.r1, t * self.r2)
    }

    pub fn det(self) -> float32 { return self.r0.dot(self.r1.cross(self.r2)) }

    pub fn inverse(self) -> mat33 {
        let c0 = self.r1.cross(self.r2)
        let c1 = self.r2.cross(self.r0)
        let c2 = self.r0.cross(self.r1)
        let d = self.r0.dot(c0)
        return mat33(c0 / d, c1 / d, c2 / d).transpose()
    }

    pub fn to_list(self) -> list[float] {
        return [
            self.r0.x,
            self.r0.y,
            self.r0.z,
            self.r1.x,
            self.r1.y,
            self.r1.z,
            self.r2.x,
            self.r2.y,
            self.r2.z,
        ]
    }

    pub static fn from_list(c: list[float]) -> mat33 {
        return mat33(vec3(c[0], c[1], c[2]), vec3(c[3], c[4], c[5]), vec3(c[6], c[7], c[8]))
    }

    pub fn __eq__(self, o: mat33) -> bool {
        return self.r0 == o.r0 and self.r1 == o.r1 and self.r2 == o.r2
    }

    pub fn __str__(self) -> str { return f"mat33({self.r0}, {self.r1}, {self.r2})" }
}

#: A 4x4 matrix stored as rows.
pub class mat44 {
    pub var r0: vec4
    pub var r1: vec4
    pub var r2: vec4
    pub var r3: vec4

    pub fn init(
        self,
        r0: vec4 = vec4(1.0, 0.0, 0.0, 0.0),
        r1: vec4 = vec4(0.0, 1.0, 0.0, 0.0),
        r2: vec4 = vec4(0.0, 0.0, 1.0, 0.0),
        r3: vec4 = vec4(0.0, 0.0, 0.0, 1.0)
    ) {
        self.r0 = r0
        self.r1 = r1
        self.r2 = r2
        self.r3 = r3
    }

    #: Matrix times column vector.
    pub fn __mul__(self, v: vec4) -> vec4 {
        return vec4(self.r0.dot(v), self.r1.dot(v), self.r2.dot(v), self.r3.dot(v))
    }

    pub fn __add__(self, o: mat44) -> mat44 {
        return mat44(self.r0 + o.r0, self.r1 + o.r1, self.r2 + o.r2, self.r3 + o.r3)
    }

    pub fn __sub__(self, o: mat44) -> mat44 {
        return mat44(self.r0 - o.r0, self.r1 - o.r1, self.r2 - o.r2, self.r3 - o.r3)
    }

    pub fn transpose(self) -> mat44 {
        return mat44(
            vec4(self.r0.x, self.r1.x, self.r2.x, self.r3.x),
            vec4(self.r0.y, self.r1.y, self.r2.y, self.r3.y),
            vec4(self.r0.z, self.r1.z, self.r2.z, self.r3.z),
            vec4(self.r0.w, self.r1.w, self.r2.w, self.r3.w)
        )
    }

    #: Matrix product `self * o`.
    pub fn mul(self, o: mat44) -> mat44 {
        let t = o.transpose()
        return mat44(t * self.r0, t * self.r1, t * self.r2, t * self.r3)
    }

    #: The inverse by cofactors; infinite or NaN entries when singular.
    pub fn inverse(self) -> mat44 {
        let a0 = self.r0.x
        let a1 = self.r0.y
        let a2 = self.r0.z
        let a3 = self.r0.w
        let a4 = self.r1.x
        let a5 = self.r1.y
        let a6 = self.r1.z
        let a7 = self.r1.w
        let a8 = self.r2.x
        let a9 = self.r2.y
        let a10 = self.r2.z
        let a11 = self.r2.w
        let a12 = self.r3.x
        let a13 = self.r3.y
        let a14 = self.r3.z
        let a15 = self.r3.w
        let s0 = _r(_r(a0 * a5) - _r(a4 * a1))
        let s1 = _r(_r(a0 * a6) - _r(a4 * a2))
        let s2 = _r(_r(a0 * a7) - _r(a4 * a3))
        let s3 = _r(_r(a1 * a6) - _r(a5 * a2))
        let s4 = _r(_r(a1 * a7) - _r(a5 * a3))
        let s5 = _r(_r(a2 * a7) - _r(a6 * a3))
        let c5 = _r(_r(a10 * a15) - _r(a14 * a11))
        let c4 = _r(_r(a9 * a15) - _r(a13 * a11))
        let c3 = _r(_r(a9 * a14) - _r(a13 * a10))
        let c2 = _r(_r(a8 * a15) - _r(a12 * a11))
        let c1 = _r(_r(a8 * a14) - _r(a12 * a10))
        let c0 = _r(_r(a8 * a13) - _r(a12 * a9))
        let det = _r(
            _r(_r(_r(_r(_r(s0 * c5) - _r(s1 * c4)) + _r(s2 * c3)) + _r(s3 * c2)) - _r(s4 * c1)) +
                _r(s5 * c0)
        )
        let m = mat44(
            vec4(
                _r(_r(_r(a5 * c5) - _r(a6 * c4)) + _r(a7 * c3)),
                _r(_r(_r(-a1 * c5) + _r(a2 * c4)) - _r(a3 * c3)),
                _r(_r(_r(a13 * s5) - _r(a14 * s4)) + _r(a15 * s3)),
                _r(_r(_r(-a9 * s5) + _r(a10 * s4)) - _r(a11 * s3))
            ),
            vec4(
                _r(_r(_r(-a4 * c5) + _r(a6 * c2)) - _r(a7 * c1)),
                _r(_r(_r(a0 * c5) - _r(a2 * c2)) + _r(a3 * c1)),
                _r(_r(_r(-a12 * s5) + _r(a14 * s2)) - _r(a15 * s1)),
                _r(_r(_r(a8 * s5) - _r(a10 * s2)) + _r(a11 * s1))
            ),
            vec4(
                _r(_r(_r(a4 * c4) - _r(a5 * c2)) + _r(a7 * c0)),
                _r(_r(_r(-a0 * c4) + _r(a1 * c2)) - _r(a3 * c0)),
                _r(_r(_r(a12 * s4) - _r(a13 * s2)) + _r(a15 * s0)),
                _r(_r(_r(-a8 * s4) + _r(a9 * s2)) - _r(a11 * s0))
            ),
            vec4(
                _r(_r(_r(-a4 * c3) + _r(a5 * c1)) - _r(a6 * c0)),
                _r(_r(_r(a0 * c3) - _r(a1 * c1)) + _r(a2 * c0)),
                _r(_r(_r(-a12 * s3) + _r(a13 * s1)) - _r(a14 * s0)),
                _r(_r(_r(a8 * s3) - _r(a9 * s1)) + _r(a10 * s0))
            )
        )
        return mat44(m.r0 / det, m.r1 / det, m.r2 / det, m.r3 / det)
    }

    pub fn to_list(self) -> list[float] {
        var out: list[float] = []
        for r in [self.r0, self.r1, self.r2, self.r3] { out.extend(r.to_list()) }
        return out
    }

    pub static fn from_list(c: list[float]) -> mat44 {
        return mat44(
            vec4(c[0], c[1], c[2], c[3]),
            vec4(c[4], c[5], c[6], c[7]),
            vec4(c[8], c[9], c[10], c[11]),
            vec4(c[12], c[13], c[14], c[15])
        )
    }

    pub fn __eq__(self, o: mat44) -> bool {
        return self.r0 == o.r0 and self.r1 == o.r1 and self.r2 == o.r2 and self.r3 == o.r3
    }

    pub fn __str__(self) -> str { return f"mat44({self.r0}, {self.r1}, {self.r2}, {self.r3})" }
}

#: A rotation quaternion `x i + y j + z k + w`; the default is the identity.
pub class quat {
    pub var x: float32
    pub var y: float32
    pub var z: float32
    pub var w: float32

    pub fn init(self, x: float32 = 0.0, y: float32 = 0.0, z: float32 = 0.0, w: float32 = 1.0) {
        self.x = _r(x)
        self.y = _r(y)
        self.z = _r(z)
        self.w = _r(w)
    }

    #: The rotation by `angle` radians about the unit vector `axis`.
    pub static fn from_axis_angle(axis: vec3, angle: float32) -> quat {
        let h = _r(angle * 0.5)
        let s = sin32(h)
        return quat(_r(axis.x * s), _r(axis.y * s), _r(axis.z * s), cos32(h))
    }

    #: The Hamilton product `self * o`: rotate by `o`, then by `self`.
    pub fn __mul__(self, o: quat) -> quat {
        return quat(
            _r(
                _r(_r(_r(self.w * o.x) + _r(self.x * o.w)) + _r(self.y * o.z)) -
                    _r(self.z * o.y)
            ),
            _r(
                _r(_r(_r(self.w * o.y) - _r(self.x * o.z)) + _r(self.y * o.w)) +
                    _r(self.z * o.x)
            ),
            _r(
                _r(_r(_r(self.w * o.z) + _r(self.x * o.y)) - _r(self.y * o.x)) +
                    _r(self.z * o.w)
            ),
            _r(
                _r(_r(_r(self.w * o.w) - _r(self.x * o.x)) - _r(self.y * o.y)) -
                    _r(self.z * o.z)
            )
        )
    }

    pub fn __add__(self, o: quat) -> quat {
        return quat(_r(self.x + o.x), _r(self.y + o.y), _r(self.z + o.z), _r(self.w + o.w))
    }

    pub fn __eq__(self, o: quat) -> bool {
        return self.x == o.x and self.y == o.y and self.z == o.z and self.w == o.w
    }

    #: Every component times `s`.
    pub fn scale(self, s: float32) -> quat {
        return quat(_r(self.x * s), _r(self.y * s), _r(self.z * s), _r(self.w * s))
    }

    pub fn conjugate(self) -> quat { return quat(-self.x, -self.y, -self.z, self.w) }

    pub fn dot(self, o: quat) -> float32 {
        return _r(_r(_r(_r(self.x * o.x) + _r(self.y * o.y)) + _r(self.z * o.z)) + _r(self.w * o.w))
    }

    pub fn length(self) -> float32 { return sqrt32(self.dot(self)) }

    pub fn normalized(self) -> quat {
        let n = self.length()
        return quat(_r(self.x / n), _r(self.y / n), _r(self.z / n), _r(self.w / n))
    }

    #: `v` rotated by this unit quaternion.
    pub fn rotate(self, v: vec3) -> vec3 {
        let u = vec3(self.x, self.y, self.z)
        let t = u.cross(v) * 2.0
        return v + t * self.w + u.cross(t)
    }

    #: The rotation matrix of this unit quaternion.
    pub fn to_mat33(self) -> mat33 {
        let xx = _r(self.x * self.x)
        let yy = _r(self.y * self.y)
        let zz = _r(self.z * self.z)
        let xy = _r(self.x * self.y)
        let xz = _r(self.x * self.z)
        let yz = _r(self.y * self.z)
        let wx = _r(self.w * self.x)
        let wy = _r(self.w * self.y)
        let wz = _r(self.w * self.z)
        return mat33(
            vec3(
                _r(1.0 - _r(2.0 * _r(yy + zz))),
                _r(2.0 * _r(xy - wz)),
                _r(2.0 * _r(xz + wy))
            ),
            vec3(
                _r(2.0 * _r(xy + wz)),
                _r(1.0 - _r(2.0 * _r(xx + zz))),
                _r(2.0 * _r(yz - wx))
            ),
            vec3(
                _r(2.0 * _r(xz - wy)),
                _r(2.0 * _r(yz + wx)),
                _r(1.0 - _r(2.0 * _r(xx + yy)))
            )
        )
    }

    pub fn to_list(self) -> list[float] { return [self.x, self.y, self.z, self.w] }

    pub static fn from_list(c: list[float]) -> quat { return quat(c[0], c[1], c[2], c[3]) }

    pub fn __str__(self) -> str { return f"quat({self.x}, {self.y}, {self.z}, {self.w})" }
}

#: A rigid transform: rotate by `q`, then translate by `p`.
pub class transform {
    pub var q: quat
    pub var p: vec3

    pub fn init(self, q: quat = quat(), p: vec3 = vec3()) {
        self.q = q
        self.p = p
    }

    #: The point `v` moved by this transform.
    pub fn apply(self, v: vec3) -> vec3 { return self.q.rotate(v) + self.p }

    #: The composition: `o` first, then this transform.
    pub fn mul(self, o: transform) -> transform {
        return transform(self.q * o.q, self.q.rotate(o.p) + self.p)
    }

    pub fn inverse(self) -> transform {
        let c = self.q.conjugate()
        return transform(c, -c.rotate(self.p))
    }

    pub fn to_list(self) -> list[float] {
        return [self.q.x, self.q.y, self.q.z, self.q.w, self.p.x, self.p.y, self.p.z]
    }

    pub static fn from_list(c: list[float]) -> transform {
        return transform(quat(c[0], c[1], c[2], c[3]), vec3(c[4], c[5], c[6]))
    }

    pub fn __eq__(self, o: transform) -> bool { return self.q == o.q and self.p == o.p }

    pub fn __str__(self) -> str { return f"transform({self.q}, {self.p})" }
}
