#: Double-precision Vector3, Quaternion and Transform with tf2's formulas and RPY conventions (R = Rz(yaw) Ry(pitch) Rx(roll)).
from std.math import sqrt, sin, cos, acos, asin, atan2, PI, fabs
from jairos.msg.geometry_msgs import Vector3 as Vector3Msg, Quaternion as QuaternionMsg, Transform as TransformMsg, Point as PointMsg

#: A 3-vector of doubles.
pub class Vector3 {
    pub var x: float
    pub var y: float
    pub var z: float

    pub fn init(self, x: float = 0.0, y: float = 0.0, z: float = 0.0) {
        self.x = x
        self.y = y
        self.z = z
    }

    #: The vector held by a `geometry_msgs` Vector3 or Point.
    pub static fn from_msg(msg: any) -> Vector3 { return Vector3(msg.x, msg.y, msg.z) }

    #: A `geometry_msgs/Vector3`.
    pub fn to_msg(self) -> Vector3Msg { return Vector3Msg(self.x, self.y, self.z) }

    #: A `geometry_msgs/Point`.
    pub fn to_point(self) -> PointMsg { return PointMsg(self.x, self.y, self.z) }

    pub fn __add__(self, o: Vector3) -> Vector3 {
        return Vector3(self.x + o.x, self.y + o.y, self.z + o.z)
    }

    pub fn __sub__(self, o: Vector3) -> Vector3 {
        return Vector3(self.x - o.x, self.y - o.y, self.z - o.z)
    }

    pub fn __neg__(self) -> Vector3 { return Vector3(-self.x, -self.y, -self.z) }

    pub fn __mul__(self, s: float) -> Vector3 { return Vector3(self.x * s, self.y * s, self.z * s) }

    pub fn __eq__(self, o: any) -> bool {
        if not o is Vector3 { return false }
        return self.x == o.x and self.y == o.y and self.z == o.z
    }

    pub fn __repr__(self) -> str { return f"Vector3({self.x}, {self.y}, {self.z})" }

    #: The dot product.
    pub fn dot(self, o: Vector3) -> float { return self.x * o.x + self.y * o.y + self.z * o.z }

    #: The cross product.
    pub fn cross(self, o: Vector3) -> Vector3 {
        return Vector3(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x
        )
    }

    pub fn length2(self) -> float { return self.dot(self) }

    pub fn length(self) -> float { return sqrt(self.length2()) }

    #: The unit vector in this direction.
    pub fn normalized(self) -> Vector3 { return self * (1.0 / self.length()) }

    #: `(1 - t) * self + t * o`.
    pub fn lerp(self, o: Vector3, t: float) -> Vector3 {
        let rt = 1.0 - t
        return Vector3(rt * self.x + t * o.x, rt * self.y + t * o.y, rt * self.z + t * o.z)
    }
}

#: A quaternion (x, y, z, w), not assumed normalized.
pub class Quaternion {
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

    #: The quaternion held by a `geometry_msgs` Quaternion.
    pub static fn from_msg(msg: any) -> Quaternion { return Quaternion(msg.x, msg.y, msg.z, msg.w) }

    #: A `geometry_msgs/Quaternion`.
    pub fn to_msg(self) -> QuaternionMsg { return QuaternionMsg(self.x, self.y, self.z, self.w) }

    #: The rotation of `roll`, `pitch`, `yaw` radians about fixed x, y, z (tf2 `Quaternion::setRPY`).
    pub static fn from_rpy(roll: float, pitch: float, yaw: float) -> Quaternion {
        let half_yaw = yaw * 0.5
        let half_pitch = pitch * 0.5
        let half_roll = roll * 0.5
        let cos_yaw = cos(half_yaw)
        let sin_yaw = sin(half_yaw)
        let cos_pitch = cos(half_pitch)
        let sin_pitch = sin(half_pitch)
        let cos_roll = cos(half_roll)
        let sin_roll = sin(half_roll)
        return Quaternion(
            sin_roll * cos_pitch * cos_yaw - cos_roll * sin_pitch * sin_yaw,
            cos_roll * sin_pitch * cos_yaw + sin_roll * cos_pitch * sin_yaw,
            cos_roll * cos_pitch * sin_yaw - sin_roll * sin_pitch * cos_yaw,
            cos_roll * cos_pitch * cos_yaw + sin_roll * sin_pitch * sin_yaw
        )
    }

    #: The rotation of `angle` radians about `axis`.
    pub static fn from_axis_angle(axis: Vector3, angle: float) -> Quaternion {
        let d = axis.length()
        let s = sin(angle * 0.5) / d
        return Quaternion(axis.x * s, axis.y * s, axis.z * s, cos(angle * 0.5))
    }

    #: The rotation of a row-major 3x3 matrix (tf2 `Matrix3x3::getRotation`).
    pub static fn from_matrix(m: list[float]) -> Quaternion {
        let trace = m[0] + m[4] + m[8]
        var t: list[float] = [0.0, 0.0, 0.0, 0.0]
        if trace > 0.0 {
            var s = sqrt(trace + 1.0)
            t[3] = s * 0.5
            s = 0.5 / s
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
            var s = sqrt(m[i * 3 + i] - m[j * 3 + j] - m[k * 3 + k] + 1.0)
            t[i] = s * 0.5
            s = 0.5 / s
            t[3] = (m[k * 3 + j] - m[j * 3 + k]) * s
            t[j] = (m[j * 3 + i] + m[i * 3 + j]) * s
            t[k] = (m[k * 3 + i] + m[i * 3 + k]) * s
        }
        return Quaternion(t[0], t[1], t[2], t[3])
    }

    pub fn __mul__(self, o: Quaternion) -> Quaternion {
        return Quaternion(
            self.w * o.x + self.x * o.w + self.y * o.z - self.z * o.y,
            self.w * o.y + self.y * o.w + self.z * o.x - self.x * o.z,
            self.w * o.z + self.z * o.w + self.x * o.y - self.y * o.x,
            self.w * o.w - self.x * o.x - self.y * o.y - self.z * o.z
        )
    }

    pub fn __eq__(self, o: any) -> bool {
        if not o is Quaternion { return false }
        return self.x == o.x and self.y == o.y and self.z == o.z and self.w == o.w
    }

    pub fn __repr__(self) -> str { return f"Quaternion({self.x}, {self.y}, {self.z}, {self.w})" }

    pub fn length2(self) -> float {
        return self.x * self.x + self.y * self.y + self.z * self.z + self.w * self.w
    }

    pub fn length(self) -> float { return sqrt(self.length2()) }

    #: This quaternion scaled to unit length.
    pub fn normalized(self) -> Quaternion {
        let n = self.length()
        return Quaternion(self.x / n, self.y / n, self.z / n, self.w / n)
    }

    #: The conjugate (x, y, z negated).
    pub fn conjugate(self) -> Quaternion { return Quaternion(-self.x, -self.y, -self.z, self.w) }

    #: The inverse rotation (conjugate over length squared).
    pub fn inverse(self) -> Quaternion {
        let n = self.length2()
        return Quaternion(-self.x / n, -self.y / n, -self.z / n, self.w / n)
    }

    pub fn dot(self, o: Quaternion) -> float {
        return self.x * o.x + self.y * o.y + self.z * o.z + self.w * o.w
    }

    #: The angle of the rotation in radians, in `[0, 2*pi]`.
    pub fn angle(self) -> float { return 2.0 * acos(self.w / self.length()) }

    #: `v` rotated by this quaternion (tf2 `quatRotate`).
    pub fn rotate(self, v: Vector3) -> Vector3 {
        let p = Quaternion(
            self.w * v.x + self.y * v.z - self.z * v.y,
            self.w * v.y + self.z * v.x - self.x * v.z,
            self.w * v.z + self.x * v.y - self.y * v.x,
            -self.x * v.x - self.y * v.y - self.z * v.z
        )
        let r = p * self.inverse()
        return Vector3(r.x, r.y, r.z)
    }

    #: Spherical interpolation to `o` at `t`, following tf2's `Quaternion::slerp` (the shorter arc, `self` when parallel).
    pub fn slerp(self, o: Quaternion, t: float) -> Quaternion {
        let magnitude = sqrt(self.length2() * o.length2())
        let product = self.dot(o) / magnitude
        if fabs(product) < 1.0 {
            let sign = if product < 0.0 { -1.0 } else { 1.0 }
            let theta = acos(sign * product)
            let s1 = sin(sign * t * theta)
            let d = 1.0 / sin(theta)
            let s0 = sin((1.0 - t) * theta)
            return Quaternion(
                (self.x * s0 + o.x * s1) * d,
                (self.y * s0 + o.y * s1) * d,
                (self.z * s0 + o.z * s1) * d,
                (self.w * s0 + o.w * s1) * d
            )
        }
        return self
    }

    #: The row-major 3x3 rotation matrix.
    pub fn to_matrix(self) -> list[float] {
        let d = self.length2()
        let s = 2.0 / d
        let xs = self.x * s
        let ys = self.y * s
        let zs = self.z * s
        let wx = self.w * xs
        let wy = self.w * ys
        let wz = self.w * zs
        let xx = self.x * xs
        let xy = self.x * ys
        let xz = self.x * zs
        let yy = self.y * ys
        let yz = self.y * zs
        let zz = self.z * zs
        return [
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

    #: `(roll, pitch, yaw)` of this rotation with pitch in `[-pi/2, pi/2]` (tf2 `getRPY`, solution 1); `solution` 2 gives the other branch.
    pub fn to_rpy(self, solution: int = 1) -> tuple[float, float, float] {
        let m = self.to_matrix()
        var roll1 = 0.0
        var pitch1 = 0.0
        var yaw1 = 0.0
        var roll2 = 0.0
        var pitch2 = 0.0
        var yaw2 = 0.0
        if fabs(m[6]) >= 1.0 {
            let delta = atan2(m[7], m[8])
            if m[6] < 0.0 {
                pitch1 = PI / 2.0
                pitch2 = PI / 2.0
                roll1 = delta
                roll2 = delta
            } else {
                pitch1 = -PI / 2.0
                pitch2 = -PI / 2.0
                roll1 = -delta
                roll2 = -delta
            }
        } else {
            pitch1 = -asin(m[6])
            pitch2 = PI - pitch1
            roll1 = atan2(m[7] / cos(pitch1), m[8] / cos(pitch1))
            roll2 = atan2(m[7] / cos(pitch2), m[8] / cos(pitch2))
            yaw1 = atan2(m[3] / cos(pitch1), m[0] / cos(pitch1))
            yaw2 = atan2(m[3] / cos(pitch2), m[0] / cos(pitch2))
        }
        if solution == 1 { return (roll1, pitch1, yaw1) }
        return (roll2, pitch2, yaw2)
    }
}

#: A rigid transform: a translation applied after a rotation.
pub class Transform {
    pub var origin: Vector3
    pub var rotation: Quaternion

    pub fn init(self, origin: Vector3? = null, rotation: Quaternion? = null) {
        self.origin = origin ?? Vector3()
        self.rotation = rotation ?? Quaternion()
    }

    #: The transform in a `geometry_msgs/Transform`.
    pub static fn from_msg(msg: TransformMsg) -> Transform {
        return Transform(Vector3.from_msg(msg.translation), Quaternion.from_msg(msg.rotation))
    }

    #: A `geometry_msgs/Transform`.
    pub fn to_msg(self) -> TransformMsg {
        return TransformMsg(self.origin.to_msg(), self.rotation.to_msg())
    }

    #: `self` applied after `o`, composed through rotation matrices and `Matrix3x3::getRotation` like tf2's `Transform::operator*`.
    pub fn __mul__(self, o: Transform) -> Transform {
        let a = self.rotation.to_matrix()
        let b = o.rotation.to_matrix()
        var m: list[float] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        for r in 0..3 {
            for c in 0..3 {
                m[r * 3 + c] = a[r * 3] * b[c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c]
            }
        }
        return Transform(self.apply_point(o.origin), Quaternion.from_matrix(m))
    }

    pub fn __repr__(self) -> str { return f"Transform({self.origin}, {self.rotation})" }

    #: `p` carried through this transform: rotated, then translated.
    pub fn apply_point(self, p: Vector3) -> Vector3 {
        let m = self.rotation.to_matrix()
        return Vector3(
            m[0] * p.x + m[1] * p.y + m[2] * p.z + self.origin.x,
            m[3] * p.x + m[4] * p.y + m[5] * p.z + self.origin.y,
            m[6] * p.x + m[7] * p.y + m[8] * p.z + self.origin.z
        )
    }

    #: `v` rotated by this transform, with no translation.
    pub fn apply_vector(self, v: Vector3) -> Vector3 {
        let m = self.rotation.to_matrix()
        return Vector3(
            m[0] * v.x + m[1] * v.y + m[2] * v.z,
            m[3] * v.x + m[4] * v.y + m[5] * v.z,
            m[6] * v.x + m[7] * v.y + m[8] * v.z
        )
    }

    #: The inverse transform.
    pub fn inverse(self) -> Transform {
        let inv = Transform(
            Vector3(),
            Quaternion.from_matrix(_transpose(self.rotation.to_matrix()))
        )
        inv.origin = inv.apply_vector(-self.origin)
        return inv
    }
}

fn _transpose(m: list[float]) -> list[float] {
    return [m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]]
}

#: The quaternion for roll, pitch, yaw (radians), as `[x, y, z, w]`.
pub fn quaternion_from_euler(roll: float, pitch: float, yaw: float) -> list[float] {
    let q = Quaternion.from_rpy(roll, pitch, yaw)
    return [q.x, q.y, q.z, q.w]
}

#: `[roll, pitch, yaw]` of the quaternion `[x, y, z, w]` (tf2 `getRPY`, solution 1).
pub fn euler_from_quaternion(q: list[float]) -> list[float] {
    let (roll, pitch, yaw) = Quaternion(q[0], q[1], q[2], q[3]).to_rpy()
    return [roll, pitch, yaw]
}
