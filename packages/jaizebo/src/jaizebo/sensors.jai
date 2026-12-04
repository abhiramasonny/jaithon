#: Gazebo's x500 sensors as PX4 sees them: IMU, barometer, magnetometer and NavSat plus the gz_bridge
#: GPS noise, gz-sensors update scheduling, WGS84 geodesy and a seeded Gaussian generator.
from std.linalg import log32
import std.math as math
import .x500 as x500

pub const GYRO_SIGMA: float = 0.0008726646
pub const ACCEL_SIGMA_XY: float = 0.00637
pub const ACCEL_SIGMA_Z: float = 0.00686
pub const BARO_SIGMA: float = 3.0
pub const MAG_SIGMA: float = 3e-7
#: Earth field at the default home from gz-sim's 10 degree tables, ENU, tesla.
pub let MAG_FIELD_ENU: list[float] = [9.678e-07, 2.1614e-05, -4.293e-05]
pub const HOME_LAT: float = 47.397971057728974
pub const HOME_LON: float = 8.546163739800146
pub const HOME_ALT: float = 488.0
pub const IMU_PERIOD_MS: int = 4
pub const MAG_PERIOD_MS: int = 10
pub const BARO_PERIOD_MS: int = 20
pub const GPS_PERIOD_MS: int = 33

#: A xorshift64 generator seeded with `seed`, as the one-element list the compiled noise reads.
pub fn rng(seed: int) -> list[int] {
    var x = seed ^ 0x2545F4914F6CDD1D
    if x == 0 { x = 1 }
    return [x]
}

#: One standard normal sample (Marsaglia polar method) from generator `r`.
@compile
pub fn gaussian(r: list[int]) -> float {
    var s = 2.0
    var u = 0.0
    while s >= 1.0 or s == 0.0 {
        var x = r[0]
        x = x ^ x << 13
        x = x ^ x >> 7
        x = x ^ x << 17
        u = float(x >> 11 & 0xFFFFFFFFFFFFF) / 4503599627370496.0 * 2.0 - 1.0
        x = x ^ x << 13
        x = x ^ x >> 7
        x = x ^ x << 17
        r[0] = x
        let v = float(x >> 11 & 0xFFFFFFFFFFFFF) / 4503599627370496.0 * 2.0 - 1.0
        s = u * u + v * v
    }
    let l = float(log32(s))
    return u * math.sqrt(-2.0 * l / s)
}

fn _count(v: float, scale: float) -> float {
    let k = min(max(math.floor(v / scale + 0.5), -32768.0), 32767.0)
    return (k + (if k >= 0.0 { 0.25 } else { -0.25 })) * scale
}

#: IMU sample in PX4's FRD body frame: `out[0:3]` specific force (m/s^2), `out[3:6]` rate (rad/s).
#: Each value is rounded to the nearest count of simulator_mavlink's int16 FIFO (+-16 g, +-2000 deg/s),
#: offset a quarter count so PX4's truncating cast lands on that count and never wraps.
@compile
pub fn imu(s: list[float], r: list[int], out: list[float]) -> void {
    let ca = 9.80665 / 2048.0
    let cw = 2000.0 / 32768.0 * 3.141592653589793 / 180.0
    out[0] = _count(s[17] + 0.00637 * gaussian(r), ca)
    out[1] = _count(-(s[18] + 0.00637 * gaussian(r)), ca)
    out[2] = _count(-(s[19] + 0.00686 * gaussian(r)), ca)
    out[3] = _count(s[10] + 0.0008726646 * gaussian(r), cw)
    out[4] = _count(-(s[11] + 0.0008726646 * gaussian(r)), cw)
    out[5] = _count(-(s[12] + 0.0008726646 * gaussian(r)), cw)
}

#: Rotation matrix (row-major, body FLU to world ENU) of state `s`.
pub fn rotation(s: list[float]) -> list[float] {
    let w = s[6]
    let x = s[7]
    let y = s[8]
    let z = s[9]
    return [
        1.0 - 2.0 * (y * y + z * z),
        2.0 * (x * y - w * z),
        2.0 * (x * z + w * y),
        2.0 * (x * y + w * z),
        1.0 - 2.0 * (x * x + z * z),
        2.0 * (y * z - w * x),
        2.0 * (x * z - w * y),
        2.0 * (y * z + w * x),
        1.0 - 2.0 * (x * x + y * y),
    ]
}

#: World position (ENU) of the `base_link` origin, where every sensor sits.
pub fn sensor_position(s: list[float]) -> list[float] {
    let r = rotation(s)
    let oz = -x500.com_height()
    return [s[0] + r[2] * oz, s[1] + r[5] * oz, s[2] + r[8] * oz]
}

#: World velocity (ENU) of the `base_link` origin.
pub fn sensor_velocity(s: list[float]) -> list[float] {
    let r = rotation(s)
    let oz = -x500.com_height()
    let bx = s[11] * oz
    let by = -s[10] * oz
    return [
        s[3] + r[0] * bx + r[1] * by,
        s[4] + r[3] * bx + r[4] * by,
        s[5] + r[6] * bx + r[7] * by,
    ]
}

#: Pressure in pascal at height `h` metres, gz-sensors' ISA model with reference altitude 0.
pub fn pressure(h: float) -> float {
    let geo = 6356766.0 * h / (6356766.0 + h)
    let t = 288.15 - 0.0065 * geo
    let k = 9.80665 * 28.9644 / (8314.32 * -0.0065)
    return 101325.0 * math.exp(k * math.log(288.15 / t))
}

#: Barometer sample in pascal.
pub fn baro(s: list[float], r: list[int]) -> float {
    return pressure(sensor_position(s)[2]) + BARO_SIGMA * gaussian(r)
}

#: Differential pressure (Pa) of a pitot tube along body X, as gz-sensors' AirSpeedSensor computes it: air density
#: from the ISA temperature at the home elevation plus height, `q = sign(u) 0.5 rho u^2` for the body-X air velocity
#: `u` (velocity minus `wind`, ENU m/s), plus Gaussian noise of `sigma` Pa.
pub fn airspeed_pressure(
    s: list[float],
    wind: list[float],
    r: list[int],
    sigma: float = 0.01
) -> float {
    let m = rotation(s)
    let v = sensor_velocity(s)
    let ax = v[0] - wind[0]
    let ay = v[1] - wind[1]
    let az = v[2] - wind[2]
    let u = m[0] * ax + m[3] * ay + m[6] * az
    let t = 288.15 - 0.0065 * (HOME_ALT + sensor_position(s)[2])
    let rho = 1.225 / (288.15 / t) ** 4.256
    let q = 0.5 * rho * u * u
    return (if u < 0.0 { -q } else { q }) + sigma * gaussian(r)
}

#: Magnetometer sample in gauss, FRD body frame.
pub fn mag(s: list[float], r: list[int]) -> list[float] {
    let m = rotation(s)
    let f = MAG_FIELD_ENU
    let bx = m[0] * f[0] + m[3] * f[1] + m[6] * f[2] + MAG_SIGMA * gaussian(r)
    let by = m[1] * f[0] + m[4] * f[1] + m[7] * f[2] + MAG_SIGMA * gaussian(r)
    let bz = m[2] * f[0] + m[5] * f[1] + m[8] * f[2] + MAG_SIGMA * gaussian(r)
    return [bx * 1e4, -by * 1e4, -bz * 1e4]
}

const _A: float = 6378137.0
const _F: float = 1.0 / 298.257223563
const _E2: float = _F * (2.0 - _F)

fn _ecef(lat: float, lon: float, h: float) -> list[float] {
    let sl = math.sin(lat)
    let n = _A / math.sqrt(1.0 - _E2 * sl * sl)
    return [
        (n + h) * math.cos(lat) * math.cos(lon),
        (n + h) * math.cos(lat) * math.sin(lon),
        (n * (1.0 - _E2) + h) * sl,
    ]
}

#: Geodetic latitude and longitude (degrees) and height (m) of a point `(east, north, up)` metres
#: from the home origin at `elevation`, through an exact WGS84 ECEF round trip as gz-sim's `LOCAL2` transform does.
pub fn geodetic(east: float, north: float, up: float, elevation: float = HOME_ALT) -> list[float] {
    let lat0 = math.radians(HOME_LAT)
    let lon0 = math.radians(HOME_LON)
    let o = _ecef(lat0, lon0, elevation)
    let sl = math.sin(lat0)
    let cl = math.cos(lat0)
    let so = math.sin(lon0)
    let co = math.cos(lon0)
    let x = o[0] - so * east - sl * co * north + cl * co * up
    let y = o[1] + co * east - sl * so * north + cl * so * up
    let z = o[2] + cl * north + sl * up
    let lon = math.atan2(y, x)
    let pr = math.sqrt(x * x + y * y)
    var lat = math.atan2(z, pr * (1.0 - _E2))
    var h = 0.0
    for _k in 0..6 {
        let s = math.sin(lat)
        let n = _A / math.sqrt(1.0 - _E2 * s * s)
        h = pr / math.cos(lat) - n
        lat = math.atan2(z, pr * (1.0 - _E2 * n / (n + h)))
    }
    return [math.degrees(lat), math.degrees(lon), h]
}

#: The gz_bridge GPS error model: first-order Gauss-Markov position and velocity noise per fix.
pub class GpsNoise {
    pub var pos: list[float]
    pub var vel: list[float]

    pub fn init(self) {
        self.pos = [0.0, 0.0, 0.0]
        self.vel = [0.0, 0.0, 0.0]
    }

    #: Advance one fix; returns `[dN, dE, dD, dvN, dvE, dvD]` in metres and m/s.
    pub fn next(self, r: list[int]) -> list[float] {
        for k in 0..3 {
            let pa = if k == 2 { 1.5 } else { 1.0 }
            let va = if k == 2 { 1.2 } else { 1.0 }
            self.pos[k] = 0.95 * self.pos[k] + 0.01 * gaussian(r) * 0.8 * pa - 0.02 * self.pos[k]
            self.vel[k] = 0.85 * self.vel[k] + 0.2 * gaussian(r) * 0.05 * va
        }
        return [self.pos[0], self.pos[1], self.pos[2], self.vel[0], self.vel[1], self.vel[2]]
    }
}

#: A gz-sensors update clock: fires on the first step at or after each whole-millisecond period.
pub class Schedule {
    pub var period_us: int
    pub var next_us: int

    pub fn init(self, period_ms: int) {
        self.period_us = period_ms * 1000
        self.next_us = 0
    }

    #: Whether the sensor publishes at sim time `now_us`; advances the clock when it does.
    pub fn due(self, now_us: int) -> bool {
        if now_us < self.next_us { return false }
        self.next_us += self.period_us
        while self.next_us <= now_us { self.next_us += self.period_us }
        return true
    }
}
