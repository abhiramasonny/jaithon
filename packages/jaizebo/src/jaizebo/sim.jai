#: The x500 world: physics state, motor commands, sensor clocks and the MAVLink HIL messages
#: (`HIL_SENSOR`, `HIL_GPS`, `HIL_STATE_QUATERNION`) PX4's simulator_mavlink consumes.
import std.math as math
import .mavlink as mav
import .physics as physics
import .sensors as sensors
from .sensors import GpsNoise, Schedule
import .x500 as x500

pub const ACCEL_GYRO: int = 0x3F
pub const MAG_BITS: int = 0x1C0
pub const BARO_BITS: int = 0x1A00
pub const TEMPERATURE_C: float = 15.0

#: One simulated x500 with full sensors, stepped 4 ms at a time.
pub class Sim {
    pub var state: list[float]
    pub var params: list[float]
    pub var cmd: list[float]
    pub var time_us: int
    pub var steps: int
    pub var armed: bool
    pub var world: str
    pub var wind: list[float]
    pub var elevation: float
    var wind_magnitude: float
    pub var tracing: bool
    pub var trace: list[float]
    var noise: list[int]
    var imu_out: list[float]
    var mag_clock: Schedule
    var baro_clock: Schedule
    var gps_clock: Schedule
    var gps_noise: GpsNoise
    var seq: int
    var last_mag: list[float]
    var last_baro: float

    pub fn init(self, seed: int = 1, world: str = "default") {
        self.state = physics.initial_state()
        self.params = x500.params()
        self.world = world
        let (wind, elevation) = x500.world_settings(world)
        self.wind = wind
        self.elevation = elevation
        self.wind_magnitude = 0.0
        self.cmd = [0.0, 0.0, 0.0, 0.0]
        self.time_us = 0
        self.steps = 0
        self.armed = false
        self.tracing = false
        self.trace = []
        self.noise = sensors.rng(seed)
        self.imu_out = [0.0] * 6
        self.mag_clock = sensors.Schedule(sensors.MAG_PERIOD_MS)
        self.baro_clock = sensors.Schedule(sensors.BARO_PERIOD_MS)
        self.gps_clock = sensors.Schedule(sensors.GPS_PERIOD_MS)
        self.gps_noise = sensors.GpsNoise()
        self.seq = 0
        self.last_mag = [0.0, 0.0, 0.0]
        self.last_baro = 0.0
    }

    #: Latch PX4's normalized motor outputs (`HIL_ACTUATOR_CONTROLS.controls`) and armed flag.
    pub fn set_controls(self, controls: list[float], armed: bool) -> void {
        self.armed = armed
        for i in 0..4 { self.cmd[i] = x500.motor_speed(controls[i], armed) }
    }

    #: Advance physics by one step. The wind ramps up as gz's WindEffects does: its horizontal speed
    #: follows the world's `<wind>` through a first-order filter with a 1 s time constant from rest.
    pub fn step(self) -> void {
        let seed = math.sqrt(self.wind[0] * self.wind[0] + self.wind[1] * self.wind[1])
        if seed > 0.0 {
            let k = x500.DT / 1.0
            self.wind_magnitude = (1.0 - k) * self.wind_magnitude + k * seed
            self.params[x500.P_WIND] = self.wind_magnitude * self.wind[0] / seed
            self.params[x500.P_WIND + 1] = self.wind_magnitude * self.wind[1] / seed
        }
        physics.step(self.state, self.params, self.cmd)
        self.time_us += 4000
        self.steps += 1
        if self.tracing {
            let st = self.state
            self.trace.push(self.time_us / 1e6)
            for k in 0..physics.S_ROTOR + 4 { self.trace.push(st[k]) }
        }
    }

    #: The recorded trace as CSV: time (s), position (m), velocity, attitude quaternion (w x y z), body rates
    #: and the four filtered rotor speeds (rad/s), one row per step since `tracing` was set.
    pub fn trace_csv(self) -> str {
        let width = physics.S_ROTOR + 5
        var lines = ["t,x,y,z,vx,vy,vz,qw,qx,qy,qz,wx,wy,wz,r0,r1,r2,r3"]
        var i = 0
        while i + width <= self.trace.len() {
            lines.push(",".join([f"{x}" for x in self.trace[i:i + width]]))
            i += width
        }
        return "\n".join(lines) + "\n"
    }

    fn _frame(self, msgid: int, values: list[any]) -> bytes {
        let out = mav.encode(msgid, values, self.seq)
        self.seq = self.seq + 1 & 0xFF
        return out
    }

    #: The frames to send for the current sim time: `HIL_SENSOR` always, `HIL_GPS` on GPS ticks,
    #: and `HIL_STATE_QUATERNION` when `truth` is set.
    pub fn messages(self, truth: bool = true) -> list[bytes] {
        let out: list[bytes] = []
        let t = self.time_us
        sensors.imu(self.state, self.noise, self.imu_out)
        var fields = ACCEL_GYRO
        if self.mag_clock.due(t) {
            self.last_mag = sensors.mag(self.state, self.noise)
            fields = fields | MAG_BITS
        }
        if self.baro_clock.due(t) {
            self.last_baro = sensors.baro(self.state, self.noise)
            fields = fields | BARO_BITS
        }
        let a = self.imu_out
        let m = self.last_mag
        let alt = 44330.0 * (1.0 - (self.last_baro / 101325.0) ** 0.190295)
        let values: list[any] = [
            t,
            a[0],
            a[1],
            a[2],
            a[3],
            a[4],
            a[5],
            m[0],
            m[1],
            m[2],
            self.last_baro / 100.0,
            0.0,
            alt,
            TEMPERATURE_C,
            fields,
            0,
        ]
        out.push(self._frame(mav.HIL_SENSOR, values))
        if self.gps_clock.due(t) { out.push(self._frame(mav.HIL_GPS, self._gps())) }
        if truth { out.push(self._frame(mav.HIL_STATE_QUATERNION, self._truth())) }
        return out
    }

    fn _gps(self) -> list[any] {
        let p = sensors.sensor_position(self.state)
        let v = sensors.sensor_velocity(self.state)
        let n = self.gps_noise.next(self.noise)
        let geo = sensors.geodetic(p[0], p[1], p[2], self.elevation)
        let lat = geo[0] + math.degrees(n[0] / 6371000.0)
        let lon = geo[1] + math.degrees(n[1] / 6371000.0)
        let alt = geo[2] + n[2]
        let vn = v[1] + n[3]
        let ve = v[0] + n[4]
        let vd = -v[2] + n[5]
        let speed = math.sqrt(vn * vn + ve * ve)
        return [
            0,
            int(math.round(lat * 1e7)),
            int(math.round(lon * 1e7)),
            int(math.round(alt * 1000.0)),
            90,
            178,
            int(math.round(speed * 100.0)),
            int(math.round(vn * 100.0)),
            int(math.round(ve * 100.0)),
            int(math.round(vd * 100.0)),
            65535,
            3,
            10,
            0,
            0,
        ]
    }

    fn _truth(self) -> list[any] {
        let s = self.state
        let r = sensors.rotation(s)
        let n00 = r[3]
        let n01 = -r[4]
        let n02 = -r[5]
        let n10 = r[0]
        let n11 = -r[1]
        let n12 = -r[2]
        let n20 = -r[6]
        let n21 = r[7]
        let n22 = r[8]
        let q = _quat_of(n00, n01, n02, n10, n11, n12, n20, n21, n22)
        let p = sensors.sensor_position(s)
        let v = sensors.sensor_velocity(s)
        let geo = sensors.geodetic(p[0], p[1], p[2], self.elevation)
        let acc: list[float] = [
            s[17] / 9.80665 * 1000.0,
            -s[18] / 9.80665 * 1000.0,
            -s[19] / 9.80665 * 1000.0,
        ]
        return [
            self.time_us,
            q,
            s[10],
            -s[11],
            -s[12],
            int(math.round(geo[0] * 1e7)),
            int(math.round(geo[1] * 1e7)),
            int(math.round(geo[2] * 1000.0)),
            _i16(v[1] * 100.0),
            _i16(v[0] * 100.0),
            _i16(-v[2] * 100.0),
            0,
            0,
            _i16(acc[0]),
            _i16(acc[1]),
            _i16(acc[2]),
        ]
    }
}

fn _i16(x: float) -> int { return int(min(max(math.round(x), -32768.0), 32767.0)) }

fn _quat_of(
    m00: float,
    m01: float,
    m02: float,
    m10: float,
    m11: float,
    m12: float,
    m20: float,
    m21: float,
    m22: float
) -> list[float] {
    let tr = m00 + m11 + m22
    if tr > 0.0 {
        let k = 0.5 / math.sqrt(tr + 1.0)
        return [0.25 / k, (m21 - m12) * k, (m02 - m20) * k, (m10 - m01) * k]
    }
    if m00 > m11 and m00 > m22 {
        let k = 2.0 * math.sqrt(1.0 + m00 - m11 - m22)
        return [(m21 - m12) / k, 0.25 * k, (m01 + m10) / k, (m02 + m20) / k]
    }
    if m11 > m22 {
        let k = 2.0 * math.sqrt(1.0 + m11 - m00 - m22)
        return [(m02 - m20) / k, (m01 + m10) / k, 0.25 * k, (m12 + m21) / k]
    }
    let k = 2.0 * math.sqrt(1.0 + m22 - m00 - m11)
    return [(m10 - m01) / k, (m02 + m20) / k, (m12 + m21) / k, 0.25 * k]
}
