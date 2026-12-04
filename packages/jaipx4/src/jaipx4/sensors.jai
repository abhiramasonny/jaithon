#: PX4's sensor path from simulator messages to the estimator: simulator_mavlink's int16 IMU FIFO, the drivers'
#: trapezoid, VehicleIMU's integrators with coning correction, VehicleAirData and VehicleMagnetometer averaging,
#: and VehicleGPSPosition's delay and GNSS checks.
from std.linalg import round32
import std.math as math
from .gnss_checks import gnss_checks_state, gnss_checks_run, set_sample, sacc_passes_strict, strict_fail_flags

const ONE_G: float = 9.80665
#: simulator_mavlink's FIFO scales: `CONSTANTS_ONE_G / 2048.f` and `math::radians(2000.f / 32768.f)` in float32.
pub let ACCEL_SCALE: float = round32(round32(ONE_G) / 2048.0)
pub let GYRO_SCALE: float = round32(
    round32(2000.0 / 32768.0) *
        round32(round32(3.14159265358979) / 180.0)
)
const CLIP_LIMIT: int = 32735

fn _r(x: float) -> float { return round32(x) }

fn _to_i16(x: float) -> int {
    let t = if x < 0.0 { math.ceil(x) } else { math.floor(x) }
    if t > 32767.0 { return 32767 }
    if t < -32768.0 { return -32768 }
    return int(t)
}

#: PX4 `getAltitudeFromPressure` (ISA hypsometric equation) in float32 steps.
pub fn altitude_from_pressure(pressure_pa: float, sealevel_pa: float) -> float {
    let t1 = _r(15.0 + 273.15)
    let a = _r(-6.5 / 1000.0)
    let ratio = _r(pressure_pa / sealevel_pa)
    let expo = _r(_r(-_r(a * 287.1)) / _r(ONE_G))
    let p = _r(ratio ** expo)
    return _r(_r(_r(p * t1) - t1) / a)
}

#: Integrator (`Integrator`/`IntegratorConing` in src/modules/sensors/Integrator.hpp) for one 3-axis signal.
class Integrator {
    pub var alpha: list[float]
    pub var beta: list[float]
    pub var last_val: list[float]
    pub var last_delta: list[float]
    pub var dt: float
    pub var samples: int
    pub var reset_samples: int
    pub var reset_interval: float
    pub var coning: bool

    pub fn init(self, coning: bool) {
        self.alpha = [0.0, 0.0, 0.0]
        self.beta = [0.0, 0.0, 0.0]
        self.last_val = [0.0, 0.0, 0.0]
        self.last_delta = [0.0, 0.0, 0.0]
        self.dt = 0.0
        self.samples = 0
        self.reset_samples = 1
        self.reset_interval = 0.001
        self.coning = coning
    }

    fn _reset(self) -> void {
        self.alpha = [0.0, 0.0, 0.0]
        self.beta = [0.0, 0.0, 0.0]
        self.dt = 0.0
        self.samples = 0
    }

    pub fn put(self, v: list[float], dt: float) -> void {
        if dt > 1e-6 and self.dt + dt < 4294.967295 {
            self.samples += 1
            self.dt = _r(self.dt + dt)
            let h = _r(dt * 0.5)
            let da = [
                _r(_r(v[0] + self.last_val[0]) * h),
                _r(_r(v[1] + self.last_val[1]) * h),
                _r(_r(v[2] + self.last_val[2]) * h),
            ]
            self.last_val = [v[0], v[1], v[2]]
            if self.coning {
                let s = _r(1.0 / 6.0)
                let ax = _r(self.alpha[0] + _r(self.last_delta[0] * s))
                let ay = _r(self.alpha[1] + _r(self.last_delta[1] * s))
                let az = _r(self.alpha[2] + _r(self.last_delta[2] * s))
                self.beta[0] = _r(self.beta[0] + _r(_r(_r(ay * da[2]) - _r(az * da[1])) * 0.5))
                self.beta[1] = _r(self.beta[1] + _r(_r(_r(az * da[0]) - _r(ax * da[2])) * 0.5))
                self.beta[2] = _r(self.beta[2] + _r(_r(_r(ax * da[1]) - _r(ay * da[0])) * 0.5))
                self.last_delta = da
            }
            for k in 0..3 { self.alpha[k] = _r(self.alpha[k] + da[k]) }
        } else {
            self._reset()
            self.last_val = [v[0], v[1], v[2]]
            if self.coning { self.last_delta = [0.0, 0.0, 0.0] }
        }
    }

    pub fn ready(self) -> bool {
        return self.samples >= self.reset_samples or self.dt >= self.reset_interval
    }

    #: The integral (with coning corrections) and its duration in microseconds; resets.
    pub fn take(self) -> tuple[list[float], int] {
        let out = [
            _r(self.alpha[0] + self.beta[0]),
            _r(self.alpha[1] + self.beta[1]),
            _r(self.alpha[2] + self.beta[2]),
        ]
        let us = int(math.round(_r(self.dt * 1e6)))
        self._reset()
        return (out, us)
    }
}

#: The averaging publisher shared by VehicleAirData and VehicleMagnetometer: sums samples and publishes their mean
#: once the mean sample time is one interval past the last publication.
class Averager {
    pub var sums: list[float]
    pub var ts_sum: int
    pub var count: int
    pub var last_pub: int
    pub var interval: int

    pub fn init(self, n: int, rate_hz: float) {
        self.sums = [0.0] * n
        self.ts_sum = 0
        self.count = 0
        self.last_pub = 0
        self.interval = int(_r(1e6 / rate_hz))
    }

    pub fn put(self, ts: int, v: list[float]) -> void {
        for k in 0..v.len() { self.sums[k] = _r(self.sums[k] + v[k]) }
        self.ts_sum += ts
        self.count += 1
    }

    #: The mean values and mean sample time when due, else null; clears the sums when it publishes.
    pub fn poll(self, now: int) -> tuple[list[float], int]? {
        if self.count == 0 { return null }
        let ts = self.ts_sum // self.count
        if ts < self.last_pub + self.interval { return null }
        let n = _r(float(self.count))
        let mean = [_r(s / n) for s in self.sums]
        self.last_pub = ts
        self.sums = [0.0] * self.sums.len()
        self.ts_sum = 0
        self.count = 0
        if now > ts + 1000000 { return null }
        return (mean, ts)
    }
}

#: The sensor front end: feed `hil_sensor` and `hil_gps` frames in time order, then read the outputs flagged as new.
pub class SensorFrontEnd {
    #: Rate-loop gyro sample (rad/s, FRD) from the FIFO path and its time (`sensor_gyro_fifo`).
    pub var gyro_fifo: list[float]
    pub var gyro_fifo_ts: int
    pub var gyro_fifo_dt: int
    #: `sensor_combined` / `vehicle_imu`: angular rate and specific force means over the integration interval.
    pub var imu_new: bool
    pub var imu_ts: int
    pub var gyro_rad: list[float]
    pub var gyro_dt: int
    pub var accel: list[float]
    pub var accel_dt: int
    pub var accel_clipping: list[bool]
    #: `sensor_accel` and `sensor_gyro` of the last sample (driver trapezoid).
    pub var sensor_accel: list[float]
    pub var sensor_gyro: list[float]
    #: `vehicle_air_data`.
    pub var baro_new: bool
    pub var baro_ts: int
    pub var baro_alt: float
    pub var baro_pressure: float
    pub var baro_temp: float
    #: `vehicle_magnetometer` (Gauss).
    pub var mag_new: bool
    pub var mag_ts: int
    pub var mag: list[float]
    #: `vehicle_gnss`.
    pub var gps_new: bool
    pub var gps_ts: int
    pub var gps_ts_sample: int
    pub var gps_lat: float
    pub var gps_lon: float
    pub var gps_alt: float
    pub var gps_vel: list[float]
    pub var gps_eph: float
    pub var gps_epv: float
    pub var gps_sacc: float
    pub var gps_fix: int
    pub var gps_nsats: int
    pub var gps_usable: bool
    pub var gps_sacc_strict: bool
    pub var gps_strict_fail: int
    pub var gps_selection_count: int
    pub var gps_delay_us: int
    pub var qnh_pa: float
    #: Last `sensor_accel`, `sensor_gyro`, `sensor_mag`, `sensor_baro` of instance 0 as the commander checks read them:
    #: device id and timestamp (0 before the first sample).
    pub var accel_device_id: int
    pub var accel_timestamp: int
    pub var gyro_device_id: int
    pub var gyro_timestamp: int
    pub var mag_device_id: int
    pub var mag_timestamp: int
    pub var baro_device_id: int
    pub var baro_timestamp: int
    #: `sensors_status_imu` of instance 0: inconsistency (m/s^2, rad/s) and voter health.
    pub var accel_inconsistency: float
    pub var gyro_inconsistency: float
    pub var accel_healthy: bool
    pub var gyro_healthy: bool
    #: `sensor_preflight_mag.mag_inconsistency_angle` (rad).
    pub var mag_inconsistency_angle: float
    var last_raw_a: list[int]
    var last_raw_g: list[int]
    var last_fifo_ts: int
    var last_gyro_ts: int
    var last_accel_ts: int
    var gint: Integrator
    var aint: Integrator
    var configured: int
    var baro_avg: Averager
    var mag_avg: Averager
    var gc: tuple[list[float], list[float], list[int], list[bool]]
    var armed: bool
    var in_air: bool
    var at_rest: bool

    pub fn init(
        self,
        baro_rate_hz: float = 20.0,
        mag_rate_hz: float = 15.0,
        gps_delay_ms: int = 110
    ) {
        self.gyro_fifo = [0.0, 0.0, 0.0]
        self.gyro_fifo_ts = 0
        self.gyro_fifo_dt = 0
        self.imu_new = false
        self.imu_ts = 0
        self.gyro_rad = [0.0, 0.0, 0.0]
        self.gyro_dt = 0
        self.accel = [0.0, 0.0, 0.0]
        self.accel_dt = 0
        self.accel_clipping = [false, false, false]
        self.sensor_accel = [0.0, 0.0, 0.0]
        self.sensor_gyro = [0.0, 0.0, 0.0]
        self.baro_new = false
        self.baro_ts = 0
        self.baro_alt = 0.0
        self.baro_pressure = 0.0
        self.baro_temp = 15.0
        self.mag_new = false
        self.mag_ts = 0
        self.mag = [0.0, 0.0, 0.0]
        self.gps_new = false
        self.gps_ts = 0
        self.gps_ts_sample = 0
        self.gps_lat = 0.0
        self.gps_lon = 0.0
        self.gps_alt = 0.0
        self.gps_vel = [0.0, 0.0, 0.0]
        self.gps_eph = 0.0
        self.gps_epv = 0.0
        self.gps_sacc = 0.0
        self.gps_fix = 0
        self.gps_nsats = 0
        self.gps_usable = false
        self.gps_sacc_strict = false
        self.gps_strict_fail = 0
        self.gps_selection_count = 1
        self.gps_delay_us = gps_delay_ms * 1000
        self.qnh_pa = 101325.0
        self.accel_device_id = 0
        self.accel_timestamp = 0
        self.gyro_device_id = 0
        self.gyro_timestamp = 0
        self.mag_device_id = 0
        self.mag_timestamp = 0
        self.baro_device_id = 0
        self.baro_timestamp = 0
        self.accel_inconsistency = 0.0
        self.gyro_inconsistency = 0.0
        self.accel_healthy = false
        self.gyro_healthy = false
        self.mag_inconsistency_angle = 0.0
        self.last_raw_a = [0, 0, 0]
        self.last_raw_g = [0, 0, 0]
        self.last_fifo_ts = 0
        self.last_gyro_ts = 0
        self.last_accel_ts = 0
        self.gint = Integrator(true)
        self.aint = Integrator(false)
        self.configured = 0
        self.baro_avg = Averager(3, baro_rate_hz)
        self.mag_avg = Averager(3, mag_rate_hz)
        self.gc = gnss_checks_state()
        self.armed = false
        self.in_air = false
        self.at_rest = false
    }

    #: Vehicle state the GNSS checks read.
    pub fn set_vehicle_state(self, armed: bool, in_air: bool, at_rest: bool) -> void {
        self.armed = armed
        self.in_air = in_air
        self.at_rest = at_rest
    }

    #: Clear the new-data flags before the next frame.
    pub fn clear(self) -> void {
        self.imu_new = false
        self.baro_new = false
        self.mag_new = false
        self.gps_new = false
    }

    #: One `HIL_SENSOR` at time `t` (us): accel (m/s^2), gyro (rad/s), mag (Gauss), pressure (hPa), temperature,
    #: and the `fields_updated` bits.
    pub fn hil_sensor(
        self,
        t: int,
        acc: list[float],
        gyr: list[float],
        mag: list[float],
        abs_pressure: float,
        temperature: float,
        fields: int
    ) -> void {
        if fields & 0x7 == 0x7 {
            self.accel_device_id = 1310988
            self.accel_timestamp = t
            self.accel_healthy = true
        }
        if fields & 0x38 == 0x38 {
            self.gyro_device_id = 1310988
            self.gyro_timestamp = t
            self.gyro_healthy = true
        }
        if fields & 0x1C0 == 0x1C0 {
            self.mag_device_id = 197388
            self.mag_timestamp = t
        }
        if fields & 0x1A00 == 0x1A00 {
            self.baro_device_id = 6620172
            self.baro_timestamp = t
        }
        if fields & 0x7 != 0 and fields & 0x38 != 0 { self._imu(t, acc, gyr) }
        if fields & 0x1C0 != 0 { self.mag_avg.put(t, [_r(mag[0]), _r(mag[1]), _r(mag[2])]) }
        if fields & 0x1A00 != 0 {
            self.baro_temp = temperature
            let p = _r(abs_pressure * 100.0)
            self.baro_avg.put(t, [p, _r(temperature), altitude_from_pressure(p, self.qnh_pa)])
        }
        let mo = self.mag_avg.poll(t)
        if mo is not null {
            let (m, ts) = mo
            self.mag = m
            self.mag_ts = ts
            self.mag_new = true
        }
        let bo = self.baro_avg.poll(t)
        if bo is not null {
            let (b, ts) = bo
            self.baro_pressure = b[0]
            self.baro_alt = altitude_from_pressure(b[0], self.qnh_pa)
            self.baro_ts = ts
            self.baro_new = true
        }
    }

    fn _imu(self, t: int, acc: list[float], gyr: list[float]) -> void {
        let ra: list[int] = [0, 0, 0]
        let rg: list[int] = [0, 0, 0]
        let asc = _r(ACCEL_SCALE)
        let gsc = _r(GYRO_SCALE)
        for k in 0..3 {
            ra[k] = _to_i16(_r(_r(acc[k]) / asc))
            rg[k] = _to_i16(_r(_r(gyr[k]) / gsc))
        }
        let sa: list[float] = [0.0, 0.0, 0.0]
        let sg: list[float] = [0.0, 0.0, 0.0]
        var aclip: list[bool] = [false, false, false]
        for k in 0..3 {
            sa[k] = _r(_r(0.5 * _r(float(self.last_raw_a[k] + ra[k]))) * asc)
            sg[k] = _r(_r(0.5 * _r(float(self.last_raw_g[k] + rg[k]))) * gsc)
            aclip[k] = ra[k] >= CLIP_LIMIT or ra[k] <= -CLIP_LIMIT
            self.gyro_fifo[k] = _r(gsc * float(rg[k]))
        }
        self.last_raw_a = ra
        self.last_raw_g = rg
        self.sensor_accel = sa
        self.sensor_gyro = sg
        self.gyro_fifo_dt = t - self.last_fifo_ts
        self.last_fifo_ts = t
        self.gyro_fifo_ts = t
        let gdt = _r(float(t - self.last_gyro_ts) * 1e-6)
        self.last_gyro_ts = t
        self.gint.put(sg, gdt)
        let adt = _r(float(t - self.last_accel_ts) * 1e-6)
        self.last_accel_ts = t
        self.aint.put(sa, adt)
        for k in 0..3 {
            if aclip[k] { self.accel_clipping[k] = true }
        }
        if self.configured < 10 {
            self.configured += 1
            if self.aint.ready() and self.gint.ready() {
                let _a = self.aint.take()
                let _g = self.gint.take()
            }
            if self.configured == 10 {
                self.gint.reset_samples = 1
                self.aint.reset_samples = 1
                self.gint.reset_interval = 0.002
                self.aint.reset_interval = 0.002
            }
            return
        }
        if self.aint.ready() and self.gint.ready() {
            let (dv, dvdt) = self.aint.take()
            let (da, dadt) = self.gint.take()
            let ginv = _r(1e6 / float(dadt))
            let ainv = _r(1e6 / float(dvdt))
            self.gyro_rad = [_r(da[0] * ginv), _r(da[1] * ginv), _r(da[2] * ginv)]
            self.accel = [_r(dv[0] * ainv), _r(dv[1] * ainv), _r(dv[2] * ainv)]
            self.gyro_dt = dadt
            self.accel_dt = dvdt
            self.imu_ts = t
            self.imu_new = true
        }
    }

    #: Clipping flags of the last published IMU sample; cleared once read.
    pub fn take_clipping(self) -> list[bool] {
        let c = self.accel_clipping
        self.accel_clipping = [false, false, false]
        return c
    }

    #: One `HIL_GPS` received at time `t`: lat/lon in 1e-7 deg, alt in mm, eph/epv in cm, velocities in cm/s.
    pub fn hil_gps(
        self,
        t: int,
        lat_e7: int,
        lon_e7: int,
        alt_mm: int,
        eph_cm: int,
        epv_cm: int,
        vn_cm: int,
        ve_cm: int,
        vd_cm: int,
        fix: int,
        sats: int
    ) -> void {
        let lat = lat_e7 / 1e7
        let lon = lon_e7 / 1e7
        let alt = alt_mm / 1e3
        let vn = _r(_r(float(vn_cm)) / 100.0)
        let ve = _r(_r(float(ve_cm)) / 100.0)
        let vd = _r(_r(float(vd_cm)) / 100.0)
        let eph = _r(_r(float(eph_cm)) * _r(1e-2))
        let epv = _r(_r(float(epv_cm)) * _r(1e-2))
        let sacc = _r(0.25)
        let ts_sample = t - self.gps_delay_us
        let (f, d, n, b) = self.gc
        set_sample(f, d, lat, lon, alt, vn, ve, vd, eph, epv, sacc, 0.0)
        self.gps_usable = gnss_checks_run(
            f,
            d,
            n,
            b,
            ts_sample,
            fix,
            sats,
            true,
            false,
            false,
            self.armed,
            self.in_air,
            self.at_rest
        )
        self.gps_sacc_strict = sacc_passes_strict(n)
        self.gps_strict_fail = strict_fail_flags(n)
        self.gps_ts = t
        self.gps_ts_sample = ts_sample
        self.gps_lat = lat
        self.gps_lon = lon
        self.gps_alt = alt
        self.gps_vel = [vn, ve, vd]
        self.gps_eph = eph
        self.gps_epv = epv
        self.gps_sacc = sacc
        self.gps_fix = fix
        self.gps_nsats = sats
        self.gps_new = true
    }
}
