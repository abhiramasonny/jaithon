#: A PX4 gz aircraft in jaiZebo: the `airframe_step` physics, the model's own sensor noise (with gz-sensors' dynamic
#: bias), the differential pressure PX4's `sensor_airspeed_sim` would publish under gz, the gz actuator mapping of
#: `SIM_GZ_EC_*` and `SIM_GZ_SV_*`, and the simulator_mavlink lockstep link.
#: The airspeed formula follows PX4's SensorAirspeedSim.cpp, BSD-3-Clause, Copyright (c) 2023 PX4 Development Team
#: (see packages/jaizebo/NOTICE-PX4); the noise model follows gz-sensors, Apache-2.0 (see packages/jaizebo/NOTICE-GZ).
import std.math as math
from std.net import TcpListener, TcpStream
from std.time import monotonic_ns
import .airframe as af
from .airframe import Airframe
import .airframe_step as st
import .mavlink as mav
from .mavlink import Message, Parser
import .sensors as sensors
from .sensors import GpsNoise, Schedule
from .vehicles import Vehicle
import .x500 as x500

pub const ACCEL_GYRO: int = 0x3F
pub const MAG_BITS: int = 0x1C0
pub const DIFF_PRESS_BITS: int = 0x400
pub const BARO_BITS: int = 0x1A00
pub const TEMPERATURE_C: float = 15.0
#: `sensor_airspeed_sim` runs every 125 ms.
pub const AIRSPEED_PERIOD_MS: int = 125

fn _count(v: float, scale: float) -> float {
    let k = min(max(math.floor(v / scale + 0.5), -32768.0), 32767.0)
    return (k + (if k >= 0.0 { 0.25 } else { -0.25 })) * scale
}

#: One simulated aircraft with full sensors, stepped 4 ms at a time.
pub class AirframeSim {
    pub var airframe: Airframe
    pub var vehicle: Vehicle
    pub var state: list[float]
    pub var params: list[float]
    pub var cmd: list[float]
    pub var scratch: list[float]
    pub var time_us: int
    pub var steps: int
    pub var armed: bool
    pub var elevation: float
    pub var world: str
    pub var wind: list[float]
    var wind_magnitude: float
    pub var tracing: bool
    pub var trace: list[float]
    var noise: list[int]
    var imu_bias: list[float]
    var mag_clock: Schedule
    var baro_clock: Schedule
    var gps_clock: Schedule
    var airspeed_clock: Schedule
    var gps_noise: GpsNoise
    var seq: int
    var last_mag: list[float]
    var last_baro: float
    var last_diff: float
    var motor_channel: dict[int, int]
    var servo_channel: dict[int, int]

    pub fn init(self, vehicle: Vehicle, seed: int = 1, world: str = "default") {
        self.vehicle = vehicle
        self.airframe = Airframe(vehicle.model, vehicle.autostart)
        self.params = self.airframe.params
        self.state = st.initial_state(self.params, 0.0, 0.0, self.airframe.spawn_z)
        self.cmd = [0.0] * st.C_SIZE
        self.scratch = [0.0] * 64
        self.time_us = 0
        self.steps = 0
        self.armed = false
        self.world = world
        let (wind, elevation) = x500.world_settings(world)
        self.wind = wind
        self.elevation = elevation
        self.wind_magnitude = 0.0
        self.tracing = false
        self.trace = []
        self.noise = sensors.rng(seed)
        self.imu_bias = [0.0] * 6
        self.mag_clock = Schedule(sensors.MAG_PERIOD_MS)
        self.baro_clock = Schedule(sensors.BARO_PERIOD_MS)
        self.gps_clock = Schedule(sensors.GPS_PERIOD_MS)
        self.airspeed_clock = Schedule(AIRSPEED_PERIOD_MS)
        self.gps_noise = GpsNoise()
        self.seq = 0
        self.last_mag = [0.0, 0.0, 0.0]
        self.last_baro = 0.0
        self.last_diff = 0.0
        let d = af.airframe_defaults(vehicle.autostart, vehicle.model)
        self.motor_channel = {}
        self.servo_channel = {}
        for i in 1..9 {
            let ec = d.get(f"SIM_GZ_EC_FUNC{i}")
            if ec is not null { self.motor_channel[int(ec)] = i - 1 }
            let sv = d.get(f"SIM_GZ_SV_FUNC{i}")
            if sv is not null { self.servo_channel[int(sv)] = i - 1 }
        }
    }

    #: Latch PX4's HIL outputs (`HIL_ACTUATOR_CONTROLS.controls`, motors in [0, 1], servos in [-1, 1]) and the
    #: armed flag, mapped to rotor speeds and servo angles exactly as gz_bridge's mixing interfaces map them.
    pub fn set_controls(self, controls: list[float], armed: bool) -> void {
        self.armed = armed
        let a = self.airframe
        for (k, f) in self.vehicle.outputs.enumerate() {
            let raw = controls[k]
            let c = if raw != raw { 0.0 } else { raw }
            if f >= 101 and f <= 116 {
                let ch = self.motor_channel.get(f) ?? -1
                let rotor = a.rotor_of_motor.get(ch) ?? -1
                if ch < 0 or rotor < 0 { continue }
                let u = min(max(c, 0.0), 1.0)
                self.cmd[rotor] = if armed {
                    a.ec_min[ch] + (a.ec_max[ch] - a.ec_min[ch]) * u
                } else {
                    0.0
                }
            } elif f >= 201 and f <= 208 {
                let ch = self.servo_channel.get(f) ?? -1
                let servo = a.servo_of_topic.get(ch) ?? -1
                if ch < 0 or servo < 0 { continue }
                let v = min(max(c, -1.0), 1.0)
                self.cmd[st.C_SERVO + servo] = a.sv_min[ch] +
                    (a.sv_max[ch] - a.sv_min[ch]) * (v + 1.0) / 2.0
            }
        }
    }

    #: Advance physics by one step. The world's wind ramps up as gz's WindEffects does (first-order, 1 s time constant
    #: on the horizontal speed from rest) and reaches LiftDrag and the rotor drag through `P_WIND`.
    pub fn step(self) -> void {
        let target = math.sqrt(self.wind[0] * self.wind[0] + self.wind[1] * self.wind[1])
        if target > 0.0 {
            let k = af.DT / 1.0
            self.wind_magnitude = (1.0 - k) * self.wind_magnitude + k * target
            self.params[af.P_WIND] = self.wind_magnitude * self.wind[0] / target
            self.params[af.P_WIND + 1] = self.wind_magnitude * self.wind[1] / target
        }
        st.step(self.state, self.params, self.cmd, self.scratch)
        self.time_us += 4000
        self.steps += 1
        if self.tracing {
            let s = self.state
            self.trace.push(self.time_us / 1e6)
            for k in 0..13 { self.trace.push(s[k]) }
            for k in 0..4 { self.trace.push(s[st.S_ROTOR + k]) }
            for k in 0..int(self.params[af.P_NSRV]) { self.trace.push(s[st.S_SERVO_Q + k]) }
        }
    }

    #: Rotation matrix (row-major, body FLU to world ENU).
    pub fn rotation(self) -> list[float] { return sensors.rotation(self.state) }

    #: World position (ENU) of the `base_link` origin.
    pub fn base_position(self) -> list[float] {
        let s = self.state
        let r = sensors.rotation(s)
        let c = self.airframe.com
        return [
            s[0] - (r[0] * c[0] + r[1] * c[1] + r[2] * c[2]),
            s[1] - (r[3] * c[0] + r[4] * c[1] + r[5] * c[2]),
            s[2] - (r[6] * c[0] + r[7] * c[1] + r[8] * c[2]),
        ]
    }

    #: World velocity (ENU) of the `base_link` origin.
    pub fn base_velocity(self) -> list[float] {
        let s = self.state
        let r = sensors.rotation(s)
        let c = self.airframe.com
        let ox = -c[0]
        let oy = -c[1]
        let oz = -c[2]
        let bx = s[11] * oz - s[12] * oy
        let by = s[12] * ox - s[10] * oz
        let bz = s[10] * oy - s[11] * ox
        return [
            s[3] + r[0] * bx + r[1] * by + r[2] * bz,
            s[4] + r[3] * bx + r[4] * by + r[5] * bz,
            s[5] + r[6] * bx + r[7] * by + r[8] * bz,
        ]
    }

    fn _noisy(self, k: int, value: float, white: list[float]) -> float {
        if white[1] > 0.0 and white[2] > 0.0 {
            let dt = 0.004
            let sd = math.sqrt(
                -white[1] * white[1] * white[2] / 2.0 * math.expm1(-2.0 * dt / white[2])
            )
            self.imu_bias[k] = math.exp(-dt / white[2]) * self.imu_bias[k] +
                sd * sensors.gaussian(self.noise)
        }
        return value + self.imu_bias[k] + white[0] * sensors.gaussian(self.noise)
    }

    #: IMU sample in PX4's FRD frame, rounded to simulator_mavlink's int16 FIFO counts as `sensors.imu` does.
    pub fn imu(self) -> list[float] {
        let s = self.state
        let a = self.airframe
        let gyro = a.imu_gyro
        let axy = a.imu_accel[0:3]
        let az = a.imu_accel[3:6]
        let ca = 9.80665 / 2048.0
        let cw = 2000.0 / 32768.0 * math.PI / 180.0
        return [
            _count(self._noisy(0, s[17], axy), ca),
            _count(-self._noisy(1, s[18], axy), ca),
            _count(-self._noisy(2, s[19], az), ca),
            _count(self._noisy(3, s[10], gyro), cw),
            _count(-self._noisy(4, s[11], gyro), cw),
            _count(-self._noisy(5, s[12], gyro), cw),
        ]
    }

    fn _mag(self) -> list[float] {
        let m = self.rotation()
        let f = sensors.MAG_FIELD_ENU
        let sig = sensors.MAG_SIGMA
        let bx = m[0] * f[0] + m[3] * f[1] + m[6] * f[2] + sig * sensors.gaussian(self.noise)
        let by = m[1] * f[0] + m[4] * f[1] + m[7] * f[2] + sig * sensors.gaussian(self.noise)
        let bz = m[2] * f[0] + m[5] * f[1] + m[8] * f[2] + sig * sensors.gaussian(self.noise)
        return [bx * 1e4, -by * 1e4, -bz * 1e4]
    }

    #: `sensor_airspeed_sim`'s differential pressure (hPa): body-X ground-truth velocity (no wind), ISA density at
    #: the ground-truth altitude, plus 0.01 hPa white noise.
    pub fn diff_pressure(self) -> float {
        let m = self.rotation()
        let v = self.base_velocity()
        let u = m[0] * v[0] + m[3] * v[1] + m[6] * v[2]
        let alt = self.elevation + self.base_position()[2]
        let t = 288.15 - 0.0065 * alt
        let rho = 1.225 / (288.15 / t) ** 4.256
        let sgn = if u > 0.0 { 1.0 } elif u < 0.0 { -1.0 } else { 0.0 }
        return sgn * 0.005 * rho * u * u + sensors.gaussian(self.noise) * 0.01
    }

    fn _frame(self, msgid: int, values: list[any]) -> bytes {
        let out = mav.encode(msgid, values, self.seq)
        self.seq = self.seq + 1 & 0xFF
        return out
    }

    #: The frames to send for the current sim time.
    pub fn messages(self, truth: bool = true) -> list[bytes] {
        let out: list[bytes] = []
        let t = self.time_us
        let a = self.imu()
        var fields = ACCEL_GYRO
        if self.mag_clock.due(t) {
            self.last_mag = self._mag()
            fields = fields | MAG_BITS
        }
        if self.baro_clock.due(t) {
            self.last_baro = sensors.pressure(self.base_position()[2]) +
                self.airframe.baro_sigma * sensors.gaussian(self.noise)
            fields = fields | BARO_BITS
        }
        if self.airspeed_clock.due(t) {
            self.last_diff = self.diff_pressure()
            fields = fields | DIFF_PRESS_BITS
        }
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
            self.last_diff,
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
        let p = self.base_position()
        let v = self.base_velocity()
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
        let r = self.rotation()
        let q = _quat_of(r[3], -r[4], -r[5], r[0], -r[1], -r[2], -r[6], r[7], r[8])
        let p = self.base_position()
        let v = self.base_velocity()
        let geo = sensors.geodetic(p[0], p[1], p[2], self.elevation)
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
            _i16(s[17] / 9.80665 * 1000.0),
            _i16(-s[18] / 9.80665 * 1000.0),
            _i16(-s[19] / 9.80665 * 1000.0),
        ]
    }

    #: The recorded trace as CSV: time, CoM position, velocity, quaternion, body rates, rotor speeds, servo angles.
    pub fn trace_csv(self) -> str {
        let ns = int(self.params[af.P_NSRV])
        let width = 18 + ns
        var head = "t,x,y,z,vx,vy,vz,qw,qx,qy,qz,wx,wy,wz,r0,r1,r2,r3"
        for k in 0..ns { head += f",{self.airframe.servo_names[k]}" }
        var lines = [head]
        var i = 0
        while i + width <= self.trace.len() {
            lines.push(",".join([f"{x}" for x in self.trace[i:i + width]]))
            i += width
        }
        return "\n".join(lines) + "\n"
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

#: The simulator_mavlink lockstep link for an `AirframeSim`, as `bridge.Bridge` is for the x500.
pub class AirframeBridge {
    pub var sim: AirframeSim
    pub var port: int
    pub var stream: TcpStream?
    pub var actuator_messages: int
    pub var timeouts: int
    pub var sim_ns: int
    var listener: TcpListener
    var parser: Parser
    var got_actuators: bool

    pub fn init(self, sim: AirframeSim, instance: int = 0) {
        self.sim = sim
        self.port = 4560 + instance
        self.listener = TcpListener.bind("127.0.0.1", self.port)
        self.stream = null
        self.parser = Parser()
        self.actuator_messages = 0
        self.timeouts = 0
        self.sim_ns = 0
        self.got_actuators = false
    }

    #: Wait up to `timeout` seconds for PX4 to connect; true once connected.
    pub fn accept(self, timeout: float = 60.0) -> bool {
        let s = self.listener.try_accept(timeout)
        if s is null { return false }
        s.set_nodelay(true)
        self.stream = s
        return true
    }

    fn _handle(self, m: Message) -> bool {
        if m.msgid != mav.HIL_ACTUATOR_CONTROLS { return false }
        let controls: list[float] = m.get("controls")
        let mode: int = m.get("mode")
        self.sim.set_controls(controls, mode & 128 != 0)
        self.actuator_messages += 1
        self.got_actuators = true
        return true
    }

    fn _poll(self, timeout: float) -> bool {
        let stream = self.stream ?? (throw ValueError("PX4 is not connected"))
        loop {
            let data = stream.try_recv(65536, timeout)
            if data is null { return false }
            if data.len() == 0 { throw OSError("PX4 closed the simulator link") }
            var got = false
            for m in self.parser.feed(data) {
                if self._handle(m) { got = true }
            }
            if got { return true }
        }
        return false
    }

    #: One lockstep step: sensors out, PX4's actuator reply in, physics forward.
    pub fn step(self, idle_wait: float = 0.004, reply_wait: float = 1.0) -> void {
        let stream = self.stream ?? (throw ValueError("PX4 is not connected"))
        let t0 = monotonic_ns()
        let frames = self.sim.messages()
        let t1 = monotonic_ns()
        for f in frames { stream.send_all(f) }
        let wait = if self.got_actuators { reply_wait } else { idle_wait }
        if not self._poll(wait) and self.got_actuators { self.timeouts += 1 }
        let t2 = monotonic_ns()
        self.sim.step()
        self.sim_ns += t1 - t0 + monotonic_ns() - t2
    }

    #: Close the PX4 connection and stop listening.
    pub fn close(self) -> void {
        let s = self.stream
        if s is not null { s.close() }
        self.listener.close()
    }
}
