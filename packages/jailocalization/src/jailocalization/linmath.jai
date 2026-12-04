#: tf2's LinearMath (Vector3, Quaternion, Matrix3x3, Transform) with the same formulas and operation
#: order, on the musl trig port, so robot_localization's frame math rounds exactly as upstream's.
from std.math import sqrt, fabs, copysign, INF, NAN
from .fdlibm import sin, cos, atan2, asin

#: IEEE-754 division: x / 0 is a signed infinity or NaN instead of an error.
pub fn fdiv(a: float, b: float) -> float {
    if b != 0.0 or b != b { return a / b }
    if a != a or a == 0.0 { return NAN }
    return copysign(1.0, a) * copysign(1.0, b) * INF
}

pub const TF2_PI: float = 3.141592653589793

pub class Vec3 {
    pub var x: float
    pub var y: float
    pub var z: float

    pub fn init(self, x: float = 0.0, y: float = 0.0, z: float = 0.0) {
        self.x = x
        self.y = y
        self.z = z
    }

    pub fn dot(self, v: Vec3) -> float { return self.x * v.x + self.y * v.y + self.z * v.z }

    pub fn cross(self, v: Vec3) -> Vec3 {
        return Vec3(
            self.y * v.z - self.z * v.y,
            self.z * v.x - self.x * v.z,
            self.x * v.y - self.y * v.x
        )
    }

    pub fn length2(self) -> float { return self.dot(self) }

    pub fn length(self) -> float { return sqrt(self.length2()) }

    pub fn add(self, v: Vec3) -> Vec3 { return Vec3(self.x + v.x, self.y + v.y, self.z + v.z) }

    pub fn sub(self, v: Vec3) -> Vec3 { return Vec3(self.x - v.x, self.y - v.y, self.z - v.z) }

    pub fn neg(self) -> Vec3 { return Vec3(-self.x, -self.y, -self.z) }

    pub fn scale(self, s: float) -> Vec3 { return Vec3(self.x * s, self.y * s, self.z * s) }

    #: tf2's `v / s`, which multiplies by 1 / s.
    pub fn divide(self, s: float) -> Vec3 { return self.scale(fdiv(1.0, s)) }

    #: tf2's `v * m`: the row vector times a matrix.
    pub fn times(self, m: Mat3) -> Vec3 { return Vec3(m.tdotx(self), m.tdoty(self), m.tdotz(self)) }

    pub fn copy(self) -> Vec3 { return Vec3(self.x, self.y, self.z) }
}

pub class Quat {
    pub var x: float
    pub var y: float
    pub var z: float
    pub var w: float

    pub fn init(self, x: float = 0.0, y: float = 0.0, z: float = 0.0, w: float = 1.0) {
        self.x = x
        self.y = y
        self.z = z
        self.w = w
    }

    pub static fn from_rpy(roll: float, pitch: float, yaw: float) -> Quat {
        let q = Quat()
        q.set_rpy(roll, pitch, yaw)
        return q
    }

    pub fn set_rpy(self, roll: float, pitch: float, yaw: float) -> void {
        let half_yaw = yaw * 0.5
        let half_pitch = pitch * 0.5
        let half_roll = roll * 0.5
        let cy = cos(half_yaw)
        let sy = sin(half_yaw)
        let cp = cos(half_pitch)
        let sp = sin(half_pitch)
        let cr = cos(half_roll)
        let sr = sin(half_roll)
        self.x = sr * cp * cy - cr * sp * sy
        self.y = cr * sp * cy + sr * cp * sy
        self.z = cr * cp * sy - sr * sp * cy
        self.w = cr * cp * cy + sr * sp * sy
    }

    pub fn dot(self, q: Quat) -> float {
        return self.x * q.x + self.y * q.y + self.z * q.z + self.w * q.w
    }

    pub fn length2(self) -> float { return self.dot(self) }

    pub fn length(self) -> float { return sqrt(self.length2()) }

    pub fn normalize(self) -> void {
        let s = fdiv(1.0, self.length())
        self.x = self.x * s
        self.y = self.y * s
        self.z = self.z * s
        self.w = self.w * s
    }

    pub fn inverse(self) -> Quat { return Quat(-self.x, -self.y, -self.z, self.w) }

    pub fn mul(self, q: Quat) -> Quat {
        return Quat(
            self.w * q.x + self.x * q.w + self.y * q.z - self.z * q.y,
            self.w * q.y + self.y * q.w + self.z * q.x - self.x * q.z,
            self.w * q.z + self.z * q.w + self.x * q.y - self.y * q.x,
            self.w * q.w - self.x * q.x - self.y * q.y - self.z * q.z
        )
    }

    #: tf2's `q *= r` (same products as `mul`, written in the member's order).
    pub fn mul_assign(self, q: Quat) -> Quat {
        return Quat(
            self.w * q.x + self.x * q.w + self.y * q.z - self.z * q.y,
            self.w * q.y + self.y * q.w + self.z * q.x - self.x * q.z,
            self.w * q.z + self.z * q.w + self.x * q.y - self.y * q.x,
            self.w * q.w - self.x * q.x - self.y * q.y - self.z * q.z
        )
    }

    pub fn mul_vec(self, v: Vec3) -> Quat {
        return Quat(
            self.w * v.x + self.y * v.z - self.z * v.y,
            self.w * v.y + self.z * v.x - self.x * v.z,
            self.w * v.z + self.x * v.y - self.y * v.x,
            -self.x * v.x - self.y * v.y - self.z * v.z
        )
    }

    pub fn copy(self) -> Quat { return Quat(self.x, self.y, self.z, self.w) }
}

#: tf2's quatRotate.
pub fn quat_rotate(rotation: Quat, v: Vec3) -> Vec3 {
    let q = rotation.mul_vec(v).mul_assign(rotation.inverse())
    return Vec3(q.x, q.y, q.z)
}

#: A row-major 3x3 matrix, tf2's Matrix3x3.
pub class Mat3 {
    pub var m: list[float]

    pub fn init(
        self,
        xx: float = 1.0,
        xy: float = 0.0,
        xz: float = 0.0,
        yx: float = 0.0,
        yy: float = 1.0,
        yz: float = 0.0,
        zx: float = 0.0,
        zy: float = 0.0,
        zz: float = 1.0
    ) {
        self.m = [xx, xy, xz, yx, yy, yz, zx, zy, zz]
    }

    pub static fn from_quat(q: Quat) -> Mat3 {
        let r = Mat3()
        r.set_rotation(q)
        return r
    }

    pub static fn from_rpy(roll: float, pitch: float, yaw: float) -> Mat3 {
        let r = Mat3()
        r.set_rpy(roll, pitch, yaw)
        return r
    }

    pub fn at(self, i: int, j: int) -> float { return self.m[3 * i + j] }

    pub fn row(self, i: int) -> Vec3 {
        return Vec3(self.m[3 * i], self.m[3 * i + 1], self.m[3 * i + 2])
    }

    pub fn set_rotation(self, q: Quat) -> void {
        let d = q.length2()
        let s = fdiv(2.0, d)
        let xs = q.x * s
        let ys = q.y * s
        let zs = q.z * s
        let wx = q.w * xs
        let wy = q.w * ys
        let wz = q.w * zs
        let xx = q.x * xs
        let xy = q.x * ys
        let xz = q.x * zs
        let yy = q.y * ys
        let yz = q.y * zs
        let zz = q.z * zs
        self.m = [
            1.0 - (yy + zz),
            xy - wz,
            xz + wy,
            xy + wz,
            1.0 - (xx + zz),
            yz - wx,
            xz - wy,
            yz + wx,
            1.0 - (xx + yy),
        ]
    }

    pub fn set_rpy(self, roll: float, pitch: float, yaw: float) -> void {
        let ci = cos(roll)
        let cj = cos(pitch)
        let ch = cos(yaw)
        let si = sin(roll)
        let sj = sin(pitch)
        let sh = sin(yaw)
        let cc = ci * ch
        let cs = ci * sh
        let sc = si * ch
        let ss = si * sh
        self.m = [
            cj * ch,
            sj * sc - cs,
            sj * cc + ss,
            cj * sh,
            sj * ss + cc,
            sj * cs - sc,
            -sj,
            cj * si,
            cj * ci,
        ]
    }

    #: tf2's getRPY (solution 1).
    pub fn get_rpy(self) -> (float, float, float) {
        let m = self.m
        if fabs(m[6]) >= 1.0 {
            let delta = atan2(m[7], m[8])
            if m[6] < 0.0 { return (delta, TF2_PI / 2.0, 0.0) }
            return (delta, -TF2_PI / 2.0, 0.0)
        }
        var s = m[6]
        if s < -1.0 { s = -1.0 }
        if s > 1.0 { s = 1.0 }
        let pitch = -asin(s)
        let cp = cos(pitch)
        let roll = atan2(fdiv(m[7], cp), fdiv(m[8], cp))
        let yaw = atan2(fdiv(m[3], cp), fdiv(m[0], cp))
        return (roll, pitch, yaw)
    }

    pub fn get_rotation(self) -> Quat {
        let m = self.m
        let trace = m[0] + m[4] + m[8]
        let t = [0.0, 0.0, 0.0, 0.0]
        if trace > 0.0 {
            var s = sqrt(trace + 1.0)
            t[3] = s * 0.5
            s = fdiv(0.5, s)
            t[0] = (m[7] - m[5]) * s
            t[1] = (m[2] - m[6]) * s
            t[2] = (m[3] - m[1]) * s
        } else {
            let i = if m[0] < m[4] {
                if m[4] < m[8] {
                    2
                } else {
                    1
                }
            } else {
                if m[0] < m[8] {
                    2
                } else {
                    0
                }
            }
            let j = (i + 1) % 3
            let k = (i + 2) % 3
            var s = sqrt(m[4 * i] - m[4 * j] - m[4 * k] + 1.0)
            t[i] = s * 0.5
            s = fdiv(0.5, s)
            t[3] = (m[3 * k + j] - m[3 * j + k]) * s
            t[j] = (m[3 * j + i] + m[3 * i + j]) * s
            t[k] = (m[3 * k + i] + m[3 * i + k]) * s
        }
        return Quat(t[0], t[1], t[2], t[3])
    }

    pub fn tdotx(self, v: Vec3) -> float {
        return self.m[0] * v.x + self.m[3] * v.y + self.m[6] * v.z
    }

    pub fn tdoty(self, v: Vec3) -> float {
        return self.m[1] * v.x + self.m[4] * v.y + self.m[7] * v.z
    }

    pub fn tdotz(self, v: Vec3) -> float {
        return self.m[2] * v.x + self.m[5] * v.y + self.m[8] * v.z
    }

    pub fn mul_vec(self, v: Vec3) -> Vec3 {
        return Vec3(self.row(0).dot(v), self.row(1).dot(v), self.row(2).dot(v))
    }

    pub fn mul(self, o: Mat3) -> Mat3 {
        let a = self.row(0)
        let b = self.row(1)
        let c = self.row(2)
        return Mat3(
            o.tdotx(a),
            o.tdoty(a),
            o.tdotz(a),
            o.tdotx(b),
            o.tdoty(b),
            o.tdotz(b),
            o.tdotx(c),
            o.tdoty(c),
            o.tdotz(c)
        )
    }

    pub fn transpose(self) -> Mat3 {
        let m = self.m
        return Mat3(m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8])
    }

    fn cofac(self, r1: int, c1: int, r2: int, c2: int) -> float {
        return self.m[3 * r1 + c1] * self.m[3 * r2 + c2] - self.m[3 * r1 + c2] * self.m[3 * r2 + c1]
    }

    pub fn inverse(self) -> Mat3 {
        let co = Vec3(self.cofac(1, 1, 2, 2), self.cofac(1, 2, 2, 0), self.cofac(1, 0, 2, 1))
        let det = self.row(0).dot(co)
        let s = fdiv(1.0, det)
        return Mat3(
            co.x * s,
            self.cofac(0, 2, 2, 1) * s,
            self.cofac(0, 1, 1, 2) * s,
            co.y * s,
            self.cofac(0, 0, 2, 2) * s,
            self.cofac(0, 2, 1, 0) * s,
            co.z * s,
            self.cofac(0, 1, 2, 0) * s,
            self.cofac(0, 0, 1, 1) * s
        )
    }

    pub fn transpose_times(self, o: Mat3) -> Mat3 {
        let a = self.m
        let b = o.m
        let r = [0.0] * 9
        for i in 0..3 {
            for j in 0..3 {
                r[3 * i + j] = a[i] * b[j] + a[3 + i] * b[3 + j] + a[6 + i] * b[6 + j]
            }
        }
        return Mat3(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8])
    }

    pub fn copy(self) -> Mat3 {
        let m = self.m
        return Mat3(m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8])
    }
}

#: tf2's Transform: a basis matrix and an origin.
pub class Xform {
    pub var basis: Mat3
    pub var origin: Vec3

    pub fn init(self, basis: Mat3? = null, origin: Vec3? = null) {
        self.basis = basis ?? Mat3()
        self.origin = origin ?? Vec3()
    }

    pub static fn identity() -> Xform { return Xform() }

    pub static fn from_quat(q: Quat, origin: Vec3) -> Xform {
        return Xform(Mat3.from_quat(q), origin)
    }

    pub fn set_identity(self) -> void {
        self.basis = Mat3()
        self.origin = Vec3()
    }

    pub fn set_rotation(self, q: Quat) -> void { self.basis = Mat3.from_quat(q) }

    pub fn get_rotation(self) -> Quat { return self.basis.get_rotation() }

    pub fn apply(self, v: Vec3) -> Vec3 {
        return Vec3(
            self.basis.row(0).dot(v) + self.origin.x,
            self.basis.row(1).dot(v) + self.origin.y,
            self.basis.row(2).dot(v) + self.origin.z
        )
    }

    pub fn mul(self, t: Xform) -> Xform {
        return Xform(self.basis.mul(t.basis), self.apply(t.origin))
    }

    pub fn inverse_times(self, t: Xform) -> Xform {
        let v = t.origin.sub(self.origin)
        return Xform(self.basis.transpose_times(t.basis), v.times(self.basis))
    }

    pub fn inverse(self) -> Xform {
        let inv = self.basis.transpose()
        return Xform(inv, inv.mul_vec(self.origin.neg()))
    }

    pub fn copy(self) -> Xform { return Xform(self.basis.copy(), self.origin.copy()) }
}
