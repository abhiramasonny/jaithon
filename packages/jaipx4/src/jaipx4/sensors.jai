#: PX4's sensor path as SITL runs it, from simulator_mavlink's HIL_SENSOR/HIL_GPS handling through the PX4 sensor
#: drivers, VehicleIMU, VehicleAngularVelocity, VehicleAcceleration, VehicleAirData, VehicleMagnetometer,
#: VehicleGPSPosition and voted_sensors_update, on a single-threaded uORB with PX4's queues and work queue order.
import std.math as math
from std.linalg import f32, round32, zeros32
import .ieee as ie
import .inner as inner
import .loops as loops
import .sensor_kernels as k
from .sensor_bus import Bus, Work, Topic, Sub, CallbackSub, WQ_RATE_CTRL, WQ_NAV, WQ_INS0
from .sensor_msgs import SensorImu, SensorFifo, SensorMag, SensorBaro, SensorGnss, VehicleImuMsg, VehicleImuStatus, SensorSelection, EstimatorSensorBias, EstimatorStatusFlags, ArmedMsg, LandMsg, AngularVelocityMsg, AccelerationMsg, SensorCombined, SensorsStatusImu, SensorsStatus, AirDataMsg, MagnetometerMsg, PreflightMag, VehicleGnssMsg
from .gnss_checks import gnss_checks_state, gnss_checks_run, set_sample, strict_fail_flags, GN_CHECK_MASK, GN_REQ_NSATS, GN_REQ_FIX, GN_MIN_HEALTH_US, GN_RELAXED_FAIL, GB_PASSED, GB_STRICT, GF_REQ_PDOP, GF_REQ_EPH, GF_REQ_EPV, GF_REQ_SACC, GF_REQ_HDRIFT, GF_REQ_VDRIFT, GF_REQ_HKIN
from .paramstore import ParamStore
import .failure_injection as finj
from .failure_injection import Config, Stuck, ImuFailureState, FailureInjectionTopic

const ONE_G: float = 9.80665
const FLT_EPS: float = 1.1920928955078125e-07
const U64: float = 18446744073709551616.0
let NAN: float = math.NAN
#: simulator_mavlink's FIFO scales: `CONSTANTS_ONE_G / 2048.f` and `math::radians(2000.f / 32768.f)` in float32.
pub let ACCEL_SCALE: float = round32(round32(ONE_G) / 2048.0)
pub let GYRO_SCALE: float = round32(
    round32(2000.0 / 32768.0) *
        round32(round32(3.141592653589793) / 180.0)
)
let ACCEL_RANGE: float = round32(16.0 * round32(ONE_G))
let GYRO_RANGE: float = round32(2000.0 * round32(round32(3.141592653589793) / 180.0))
const GPS_ID: int = 11469056

fn _r(x: float) -> float { return round32(x) }

fn _f(i: int) -> float { return round32(float(i)) }

fn _uf(i: int) -> float { return round32(if i < 0 { float(i) + U64 } else { float(i) }) }

fn _abs(x: float) -> float { return if ie.lt(x, 0.0) { -x } else { x } }

fn _finite3(v: list[float]) -> bool {
    return ie.finite(v[0]) and ie.finite(v[1]) and ie.finite(v[2])
}

#: C `roundf`: half away from zero.
fn _roundf(x: float) -> float {
    if not ie.finite(x) { return x }
    let t = if x < 0.0 { math.ceil(x) } else { math.floor(x) }
    if _abs(x - t) >= 0.5 { return t + (if x < 0.0 { -1.0 } else { 1.0 }) }
    return t
}

#: float to int16 as clang emits it on arm64: saturate to int32 (NaN to 0), keep the low 16 bits.
pub fn to_i16(x: float) -> int {
    var t = 0
    if ie.finite(x) {
        let tr = if x < 0.0 { math.ceil(x) } else { math.floor(x) }
        if tr >= 2147483647.0 {
            t = 2147483647
        } elif tr <= -2147483648.0 {
            t = -2147483648
        } else {
            t = int(tr)
        }
    } elif x == x {
        t = if x > 0.0 { 2147483647 } else { -2147483648 }
    }
    return (t & 0xFFFF ^ 0x8000) - 0x8000
}

#: float to an unsigned integer (truncation; negatives and NaN to 0).
fn _to_uint(x: float, bits: int) -> int {
    if not ie.gt(x, 0.0) { return 0 }
    let m = (1 << bits) - 1
    if x >= float(m) { return m }
    return int(math.floor(x))
}

fn _vec32(v: list[float]) -> list[f32] {
    var o: list[f32] = zeros32(3)
    for i in 0..3 { o[i] = v[i] }
    return o
}

fn _vec64(v: list[f32]) -> list[float] { return [v[0], v[1], v[2]] }

#: PX4 `getAltitudeFromPressure` (ISA hypsometric equation) with a correctly rounded `powf`.
pub fn altitude_from_pressure(pressure_pa: float, sealevel_pa: float) -> float {
    let t1 = _r(15.0 - _r(-273.15))
    let a = _r(-6.5 / 1000.0)
    let ratio = _r(pressure_pa / sealevel_pa)
    let expo = _r(_r(-_r(a * _r(287.1))) / _r(ONE_G))
    let p = _r(ratio ** expo)
    return _r(_r(_r(p * t1) - t1) / a)
}

fn _density(pressure_pa: float, temperature_c: float) -> float {
    return _r(pressure_pa / _r(_r(287.1) * _r(temperature_c - _r(-273.15))))
}

#: Parameter values with PX4's int32/float32 typing.
class Params {
    pub var store: ParamStore

    pub fn init(self, store: ParamStore) { self.store = store }

    pub fn get(self, name: str, fallback: float) -> float {
        return if self.store.has(name) { _r(self.store.get(name)) } else { fallback }
    }

    pub fn get_int(self, name: str, fallback: int) -> int {
        return if self.store.has(name) { int(self.store.get(name)) } else { fallback }
    }
}

fn _dcm(roll: float, pitch: float, yaw: float) -> list[float] {
    let cphi = _r(math.cos(roll))
    let sphi = _r(math.sin(roll))
    let cthe = _r(math.cos(pitch))
    let sthe = _r(math.sin(pitch))
    let cpsi = _r(math.cos(yaw))
    let spsi = _r(math.sin(yaw))
    return [
        _r(cthe * cpsi),
        _r(_r(-cphi * spsi) + _r(_r(sphi * sthe) * cpsi)),
        _r(_r(sphi * spsi) + _r(_r(cphi * sthe) * cpsi)),
        _r(cthe * spsi),
        _r(_r(cphi * cpsi) + _r(_r(sphi * sthe) * spsi)),
        _r(_r(-sphi * cpsi) + _r(_r(cphi * sthe) * spsi)),
        -sthe,
        _r(sphi * cthe),
        _r(cphi * cthe),
    ]
}

#: `Dcmf(GetSensorLevelAdjustment()) * get_rot_matrix(ROTATION_NONE)` (SENS_BOARD_ROT 0 and the level offsets).
pub fn level_rotation(p: Params) -> list[float] {
    let k_rad = _r(_r(3.141592653589793) / 180.0)
    let lvl = _dcm(
        _r(p.get("SENS_BOARD_X_OFF", 0.0) * k_rad),
        _r(p.get("SENS_BOARD_Y_OFF", 0.0) * k_rad),
        _r(p.get("SENS_BOARD_Z_OFF", 0.0) * k_rad)
    )
    let id = _dcm(0.0, 0.0, 0.0)
    var out = [0.0] * 9
    for i in 0..3 {
        for c in 0..3 {
            var s = 0.0
            for j in 0..3 { s = _r(s + _r(lvl[3 * i + j] * id[3 * j + c])) }
            out[3 * i + c] = s
        }
    }
    return out
}

#: lib/sensor_calibration Accelerometer, Gyroscope, Magnetometer and Barometer with the board rotation (identity in
#: SITL), offsets, scales and priority from CAL_<type><n>_*.
class Calibration {
    pub var kind: str
    pub var device_id: int
    pub var external: bool
    pub var priority: int
    pub var index: int
    pub var count: int
    pub var cal: list[f32]
    pub var offset1: float
    var p: Params

    pub fn init(self, p: Params, kind: str) {
        self.p = p
        self.kind = kind
        self.device_id = 0
        self.external = false
        self.priority = -1
        self.index = -1
        self.count = 0
        self.cal = zeros32(k.CAL_SIZE)
        self.offset1 = 0.0
        self.reset()
    }

    fn _identity(self) -> void {
        let r = level_rotation(self.p)
        for i in 0..9 { self.cal[k.CAL_ROT + i] = r[i] }
        for i in 0..3 { self.cal[k.CAL_SCALE + i] = 1.0 }
    }

    fn _default_priority(self) -> int {
        if self.kind == "MAG" or self.kind == "BARO" { return if self.external { 75 } else { 50 } }
        return if self.external { 25 } else { 50 }
    }

    pub fn enabled(self) -> bool { return self.priority > 0 }

    pub fn calibrated(self) -> bool { return self.device_id != 0 and self.index >= 0 }

    pub fn set_device_id(self, device_id: int, external: bool) -> void {
        if self.device_id != device_id or self.external != external {
            self.device_id = device_id
            self.external = external
            self.reset()
            self.parameters_update()
        }
    }

    pub fn reset(self) -> void {
        self._identity()
        for i in 0..3 {
            self.cal[k.CAL_OFF + i] = 0.0
            self.cal[k.CAL_THERM + i] = 0.0
        }
        self.offset1 = 0.0
        self.priority = self._default_priority()
        self.index = -1
        self.count = 0
    }

    #: `FindCurrentCalibrationIndex`.
    fn _find(self) -> int {
        if self.device_id == 0 { return -1 }
        for i in 0..4 {
            let name = f"CAL_{self.kind}{i}_ID"
            if self.p.store.has(name) and self.p.get_int(name, 0) & 0xFFFFFFFF == self.device_id {
                return i
            }
        }
        return -1
    }

    pub fn parameters_update(self) -> void {
        if self.device_id == 0 { return }
        self.index = self._find()
        if self.index == -1 {
            self.reset()
        } else {
            self._load()
        }
    }

    fn _load(self) -> void {
        let pre = f"CAL_{self.kind}{self.index}_"
        self.priority = self.p.get_int(pre + "PRIO", -1)
        if self.priority < 0 or self.priority > 100 { self.priority = self._default_priority() }
        if self.kind == "BARO" {
            let _o = self.set_offset1(self.p.get(pre + "OFF", 0.0))
            return
        }
        let off = [
            self.p.get(pre + "XOFF", 0.0),
            self.p.get(pre + "YOFF", 0.0),
            self.p.get(pre + "ZOFF", 0.0),
        ]
        let _o = self.set_offset3(off)
        if self.kind == "ACC" {
            let sc = [
                self.p.get(pre + "XSCALE", 1.0),
                self.p.get(pre + "YSCALE", 1.0),
                self.p.get(pre + "ZSCALE", 1.0),
            ]
            var d = 0.0
            for i in 0..3 {
                let e = _r(self.cal[k.CAL_SCALE + i] - sc[i])
                d = _r(d + _r(e * e))
            }
            if d > 0.0001 and _finite3(sc) and sc[0] > 0.0 and sc[1] > 0.0 and sc[2] > 0.0 {
                for i in 0..3 { self.cal[k.CAL_SCALE + i] = sc[i] }
                self.count += 1
            }
        }
    }

    pub fn set_offset3(self, off: list[float]) -> bool {
        var d = 0.0
        for i in 0..3 {
            let e = _r(self.cal[k.CAL_OFF + i] - off[i])
            d = _r(d + _r(e * e))
        }
        if ie.gt(d, 0.0001) and _finite3(off) {
            for i in 0..3 { self.cal[k.CAL_OFF + i] = off[i] }
            self.count += 1
            return true
        }
        return false
    }

    pub fn set_offset1(self, off: float) -> bool {
        if ie.gt(_abs(_r(self.offset1 - off)), _r(0.01)) and ie.finite(off) {
            self.offset1 = off
            self.count += 1
            return true
        }
        return false
    }

    #: `Correct` of a vector (accel, gyro, magnetometer).
    pub fn correct(self, v: list[float]) -> list[float] {
        var out: list[f32] = zeros32(3)
        k.cal_correct(self.cal, _vec32(v), out)
        return _vec64(out)
    }

    #: `Barometer::Correct`.
    pub fn correct1(self, x: float) -> float { return _r(_r(x - 0.0) - self.offset1) }
}

#: One DataValidator (sensors/data_validator): the state that sets confidence and the error flags.
class Validator {
    pub var time_last: int
    pub var event_count: int
    pub var error_count: int
    pub var error_density: int
    pub var priority: int
    pub var value: list[float]
    pub var equal_count: int
    pub var equal_threshold: int
    pub var timeout: int
    pub var mask: int

    pub fn init(self, timeout: int, threshold: int) {
        self.time_last = 0
        self.event_count = 0
        self.error_count = 0
        self.error_density = 0
        self.priority = 0
        self.value = [0.0, 0.0, 0.0]
        self.equal_count = 0
        self.equal_threshold = threshold
        self.timeout = timeout
        self.mask = 0
    }

    pub fn put(self, ts: int, val: list[float], error_count: int, priority: int) -> void {
        self.event_count += 1
        if error_count > self.error_count {
            self.error_density += error_count - self.error_count
        } elif self.error_density > 0 {
            self.error_density -= 1
        }
        self.error_count = error_count
        self.priority = priority & 255
        for i in 0..val.len() {
            if ie.finite(val[i]) {
                if self.time_last != 0 {
                    if ie.lt(_abs(_r(self.value[i] - val[i])), _r(0.000001)) {
                        self.equal_count += 1
                    } else {
                        self.equal_count = 0
                    }
                }
                self.value[i] = val[i]
            }
        }
        self.time_last = ts
    }

    pub fn confidence(self, ts: int) -> float {
        var ret = 1.0
        if self.time_last == 0 {
            self.mask = self.mask | 1
            ret = 0.0
        } elif ts > self.time_last + self.timeout {
            self.mask = self.mask | 4
            ret = 0.0
        } elif self.equal_count > self.equal_threshold {
            self.mask = self.mask | 2
            ret = 0.0
        } elif self.error_count > 10000 {
            self.mask = self.mask | 8
            ret = 0.0
        } elif self.error_density > 100 {
            self.mask = self.mask | 16
            self.error_density = 100
        }
        if ret > 0.0 {
            ret = _r(1.0 - _r(_f(self.error_density) / 100.0))
            if ret > 0.0 { self.mask = 0 }
        }
        return ret
    }
}

#: DataValidatorGroup: best sensor by confidence and priority, failover bookkeeping.
class Voter {
    pub var v: list[Validator]
    pub var curr_best: int
    pub var prev_best: int
    pub var toggle_count: int
    var timeout: int
    var threshold: int

    pub fn init(self, timeout: int = 40000, threshold: int = 100) {
        self.timeout = timeout
        self.threshold = threshold
        self.v = [Validator(timeout, threshold)]
        self.curr_best = -1
        self.prev_best = -1
        self.toggle_count = 0
    }

    pub fn add_new_validator(self) -> void { self.v.push(Validator(self.timeout, self.threshold)) }

    pub fn put(
        self,
        index: int,
        ts: int,
        val: list[float],
        error_count: int,
        priority: int
    ) -> void {
        if index < self.v.len() { self.v[index].put(ts, val, error_count, priority) }
    }

    pub fn get_best(self, ts: int) -> int {
        let pre_best = self.curr_best
        var pre_conf = 1.0
        var pre_prio = -1
        var max_conf = -1.0
        var max_prio = -1000
        var max_index = -1
        var best = -1
        for i in 0..self.v.len() {
            if i == pre_best {
                let n = self.v[i]
                let prio = n.priority
                let conf = n.confidence(ts)
                pre_prio = prio
                pre_conf = conf
                if prio > 0 {
                    max_index = i
                    max_conf = conf
                    max_prio = prio
                    best = i
                }
                break
            }
        }
        for i in 0..self.v.len() {
            let n = self.v[i]
            let conf = n.confidence(ts)
            if n.priority == 0 { continue }
            if (max_conf < 0.9 and conf >= 0.9 or conf > max_conf and n.priority >= max_prio or _abs(_r(conf - max_conf)) < _r(0.01) and n.priority > max_prio) and
                conf > 0.0 {
                max_index = i
                max_conf = conf
                max_prio = n.priority
                best = i
            }
        }
        if max_index != self.curr_best or max_conf < FLT_EPS and self.curr_best >= 0 {
            var true_failsafe = true
            if pre_prio == 0 or
                pre_prio != -1 and pre_prio < max_prio and _abs(_r(pre_conf - max_conf)) < _r(0.1) {
                true_failsafe = false
                if best >= 0 { self.v[best].mask = 0 }
            }
            if self.curr_best < 0 {
                self.prev_best = max_index
            } else {
                self.prev_best = pre_best
                if true_failsafe {
                    self.toggle_count += 1
                    if max_conf < FLT_EPS { max_index = -1 }
                }
            }
            self.curr_best = max_index
        }
        return max_index
    }

    pub fn state(self, index: int) -> int {
        return if index >= 0 and index < self.v.len() { self.v[index].mask } else { 0xFFFFFFFF }
    }

    pub fn priority(self, index: int) -> int {
        return if index >= 0 and index < self.v.len() { self.v[index].priority } else { 0 }
    }

    pub fn set_priority(self, index: int, prio: int) -> void {
        if index >= 0 and index < self.v.len() { self.v[index].priority = prio & 255 }
    }

    pub fn failover_index(self) -> int {
        for i in 0..self.v.len() {
            let n = self.v[i]
            if n.time_last > 0 and n.mask != 0 and i == self.prev_best { return i }
        }
        return -1
    }

    pub fn failover_state(self) -> int {
        for i in 0..self.v.len() {
            let n = self.v[i]
            if n.time_last > 0 and n.mask != 0 and i == self.prev_best { return n.mask }
        }
        return 0
    }
}

#: PX4Accelerometer / PX4Gyroscope with the simulated FIFO (`updateFIFO`, one sample per message).
class ImuDriver {
    pub var device_id: int
    pub var scale: float
    pub var range: float
    pub var clip_limit: float
    pub var temperature: float
    pub var last: list[int]
    var bus: Bus
    var pub_topic: Topic
    var fifo_topic: Topic?
    var fifo_name: str
    pub var fi: Config
    pub var fi_state: ImuFailureState
    pub var fi_instance: int
    pub var fi_params: ParamStore?
    var fi_unit: int

    pub fn init(self, bus: Bus, gyro: bool, device_id: int) {
        self.bus = bus
        self.device_id = device_id
        self.scale = 1.0
        self.range = if gyro { GYRO_RANGE } else { ACCEL_RANGE }
        self.clip_limit = self.range
        self.temperature = NAN
        self.last = [0, 0, 0]
        self.pub_topic = bus.advertise_multi(if gyro { "sensor_gyro" } else { "sensor_accel" }, 8)
        self.fifo_topic = null
        self.fifo_name = if gyro { "sensor_gyro_fifo" } else { "sensor_accel_fifo" }
        self.fi = Config()
        self.fi_state = ImuFailureState()
        self.fi_instance = 0
        self.fi_params = null
        self.fi_unit = if gyro {
            finj.FAILURE_UNIT_SENSOR_GYRO
        } else {
            finj.FAILURE_UNIT_SENSOR_ACCEL
        }
    }

    fn _clip(self) -> void { self.clip_limit = _abs(_r(_r(self.range / self.scale) * _r(0.999))) }

    pub fn set_scale(self, s: float) -> void {
        if ie.gt(_abs(_r(s - self.scale)), FLT_EPS) {
            let rescale = _r(self.scale / s)
            for i in 0..3 { self.last[i] = to_i16(_roundf(_r(_f(self.last[i]) * rescale))) }
            self.scale = s
            self._clip()
        }
    }

    pub fn set_range(self, r: float) -> void {
        self.range = r
        self._clip()
    }

    pub fn update_fifo(self, t: int, dt: float, raw: list[int]) -> void {
        let m = SensorFifo()
        m.timestamp = self.bus.now
        m.timestamp_sample = t
        m.device_id = self.device_id
        m.dt = dt
        m.scale = self.scale
        m.samples = 1
        m.raw = raw
        if self.fifo_topic is null {
            self.fifo_topic = self.bus.advertise_multi(self.fifo_name, if self.fifo_name == "sensor_gyro_fifo" {
                4
            } else {
                1
            })
        }
        let _u = self.fi.update()
        let processed = finj.process_imu_fifo(
            self.fi,
            self.fi_unit,
            self.fi_instance,
            m,
            self.fi_state,
            self.fi_params
        )
        if processed is null { return }
        let sample: SensorFifo = processed
        let ft: Topic = self.fifo_topic ?? self.pub_topic
        self.bus.publish(ft, sample)
        let rs = sample.raw
        let r = SensorImu()
        r.timestamp_sample = t
        r.device_id = self.device_id
        r.temperature = self.temperature
        let sc = _r(self.scale / 1.0)
        let lim = to_i16(if ie.lt(self.clip_limit, 32766.0) { self.clip_limit } else { 32766.0 })
        var v: list[float] = [0.0, 0.0, 0.0]
        for i in 0..3 {
            v[i] = _r(_r(_r(0.5 * _f(self.last[i] + rs[i])) + 0.0) * sc)
            self.last[i] = rs[i]
            r.clip[i] = if rs[i] <= -lim or rs[i] >= lim { 1 } else { 0 }
        }
        r.x = v[0]
        r.y = v[1]
        r.z = v[2]
        r.samples = 1
        r.timestamp = self.bus.now
        self.bus.publish(self.pub_topic, r)
    }
}

#: PX4Magnetometer.
class MagDriver {
    pub var device_id: int
    pub var temperature: float
    pub var fi: Config
    pub var fi_instance: int
    var fi_stuck: Stuck
    var bus: Bus
    var topic: Topic?

    pub fn init(self, bus: Bus, device_id: int) {
        self.bus = bus
        self.device_id = device_id
        self.temperature = NAN
        self.topic = null
        self.fi = Config()
        self.fi_instance = 0
        self.fi_stuck = Stuck()
    }

    pub fn update(self, t: int, x: float, y: float, z: float) -> void {
        let r = SensorMag()
        r.timestamp_sample = t
        r.device_id = self.device_id
        r.temperature = self.temperature
        r.x = _r(x * 1.0)
        r.y = _r(y * 1.0)
        r.z = _r(z * 1.0)
        r.timestamp = self.bus.now
        if self.topic is null { self.topic = self.bus.advertise_multi("sensor_mag", 4) }
        let tp: Topic = self.topic ?? self.bus.advertise_multi("sensor_mag", 4)
        let _u = self.fi.update()
        let mode = self.fi.mode(finj.FAILURE_UNIT_SENSOR_MAG, self.fi_instance + 1)
        let out = finj.process(mode, r, self.fi_stuck, finj.clone_mag)
        if out is null { return }
        self.bus.publish(tp, out)
    }
}

#: PX4Barometer.
class BaroDriver {
    pub var device_id: int
    pub var temperature: float
    pub var fi: Config
    pub var fi_instance: int
    var fi_stuck: Stuck
    var bus: Bus
    var topic: Topic?

    pub fn init(self, bus: Bus, device_id: int) {
        self.bus = bus
        self.device_id = device_id
        self.temperature = 15.0
        self.topic = null
        self.fi = Config()
        self.fi_instance = 0
        self.fi_stuck = Stuck()
    }

    pub fn update(self, t: int, pressure: float) -> void {
        if not ie.finite(pressure) { return }
        let r = SensorBaro()
        r.timestamp_sample = t
        r.device_id = self.device_id
        r.pressure = pressure
        r.temperature = self.temperature
        r.timestamp = self.bus.now
        if self.topic is null { self.topic = self.bus.advertise_multi("sensor_baro", 4) }
        let tp: Topic = self.topic ?? self.bus.advertise_multi("sensor_baro", 4)
        let _u = self.fi.update()
        let mode = self.fi.mode(finj.FAILURE_UNIT_SENSOR_BARO, self.fi_instance + 1)
        let out = finj.process(mode, r, self.fi_stuck, finj.clone_baro)
        if out is null { return }
        self.bus.publish(tp, out)
    }
}

#: simulator_mavlink's sensor instances (`SimulatorMavlink.hpp`) and `update_sensors` / `handle_message_hil_gps`.
class Sim {
    pub var accel: list[ImuDriver]
    pub var gyro: list[ImuDriver]
    pub var mag: list[MagDriver]
    pub var baro: list[BaroDriver]
    pub var temperature: float
    var last_accel_fifo: int
    var last_gyro_fifo: int
    var bus: Bus
    var gnss_topic: Topic?
    pub var fi: Config
    pub var fi_params: ParamStore?
    var gnss_stuck: Stuck
    #: simulator_mavlink's airspeed and VIO failure state (the x500 has neither sensor).
    pub var airspeed_disconnected: bool
    pub var airspeed_blocked_timestamp: int
    pub var vio_blocked: bool

    pub fn init(self, bus: Bus) {
        self.bus = bus
        self.accel = [
            ImuDriver(bus, false, 1310988),
            ImuDriver(bus, false, 1310996),
            ImuDriver(bus, false, 1311004),
        ]
        self.gyro = [
            ImuDriver(bus, true, 1310988),
            ImuDriver(bus, true, 1310996),
            ImuDriver(bus, true, 1311004),
        ]
        self.mag = [MagDriver(bus, 197388), MagDriver(bus, 197644)]
        self.baro = [BaroDriver(bus, 6620172), BaroDriver(bus, 6620428)]
        self.temperature = 0.0
        self.last_accel_fifo = 0
        self.last_gyro_fifo = 0
        self.gnss_topic = null
        self.fi = Config()
        self.fi_params = null
        self.gnss_stuck = Stuck()
        self.airspeed_disconnected = false
        self.airspeed_blocked_timestamp = 0
        self.vio_blocked = false
    }

    pub fn update_sensors(
        self,
        time: int,
        fields: int,
        a: list[float],
        g: list[float],
        m: list[float],
        abs_pressure: float,
        temp: float
    ) -> void {
        if fields & 0x1A00 == 0x1A00 and ie.finite(temp) { self.temperature = temp }
        if fields & 0x7 == 0x7 {
            let d = self.accel[0]
            d.set_scale(ACCEL_SCALE)
            d.set_range(ACCEL_RANGE)
            d.temperature = self.temperature
            let raw = [
                to_i16(_r(a[0] / ACCEL_SCALE)),
                to_i16(_r(a[1] / ACCEL_SCALE)),
                to_i16(_r(a[2] / ACCEL_SCALE)),
            ]
            let dt = _uf(time - self.last_accel_fifo)
            self.last_accel_fifo = time
            d.update_fifo(time, dt, raw)
        }
        if fields & 0x38 == 0x38 {
            let d = self.gyro[0]
            d.set_scale(GYRO_SCALE)
            d.set_range(GYRO_RANGE)
            d.temperature = self.temperature
            let raw = [
                to_i16(_r(g[0] / GYRO_SCALE)),
                to_i16(_r(g[1] / GYRO_SCALE)),
                to_i16(_r(g[2] / GYRO_SCALE)),
            ]
            let dt = _uf(time - self.last_gyro_fifo)
            self.last_gyro_fifo = time
            d.update_fifo(time, dt, raw)
        }
        if fields & 0x1C0 == 0x1C0 {
            self.mag[0].temperature = self.temperature
            self.mag[0].update(time, m[0], m[1], m[2])
        }
        if fields & 0x1A00 == 0x1A00 {
            self.baro[0].temperature = temp
            self.baro[0].update(time, _r(abs_pressure * 100.0))
        }
    }

    pub fn hil_gps(
        self,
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
        let s = SensorGnss()
        s.device_id = GPS_ID
        s.lat = lat_e7 / 1e7
        s.lon = lon_e7 / 1e7
        s.alt = alt_mm / 1e3
        s.sacc = 0.25
        s.fix = fix
        s.eph = _r(_f(eph_cm) * _r(0.01))
        s.epv = _r(_f(epv_cm) * _r(0.01))
        s.vel = [_r(_f(vn_cm) / 100.0), _r(_f(ve_cm) / 100.0), _r(_f(vd_cm) / 100.0)]
        s.vel_ned_valid = true
        s.sats = sats
        s.timestamp = self.bus.now
        if self.gnss_topic is null { self.gnss_topic = self.bus.advertise_multi("sensor_gnss", 1) }
        let t: Topic = self.gnss_topic ?? self.bus.advertise_multi("sensor_gnss", 1)
        let out = finj.process_gnss(self.fi, 0, s, self.gnss_stuck, self.fi_params)
        if out is null { return }
        self.bus.publish(t, out)
    }

    #: `updateFailureConfig`, once per control output: refresh the cached failures; airspeed Off disconnects the
    #: pitot, Wrong starts its blockage ramp; VIO Off blocks odometry.
    pub fn update_failure_config(self) -> void {
        let _u = self.fi.update()
        let airspeed = self.fi.mode(finj.FAILURE_UNIT_SENSOR_AIRSPEED, 1)
        self.airspeed_disconnected = airspeed == finj.FAILURE_TYPE_OFF
        if airspeed == finj.FAILURE_TYPE_WRONG {
            if self.airspeed_blocked_timestamp == 0 {
                self.airspeed_blocked_timestamp = self.bus.now
            }
        } else {
            self.airspeed_blocked_timestamp = 0
        }
        self.vio_blocked = self.fi.mode(finj.FAILURE_UNIT_SENSOR_VIO, 1) == finj.FAILURE_TYPE_OFF
    }

    #: Bind the simulator and its drivers to the `failure_injection` topic, each with its own Config.
    pub fn attach_failure_injection(
        self,
        topic: FailureInjectionTopic,
        params: ParamStore
    ) -> void {
        self.fi = Config(topic)
        self.fi_params = params
        for (i, d) in self.accel.enumerate() {
            d.fi = Config(topic)
            d.fi_instance = i
            d.fi_params = params
        }
        for (i, d) in self.gyro.enumerate() {
            d.fi = Config(topic)
            d.fi_instance = i
            d.fi_params = params
        }
        for (i, d) in self.mag.enumerate() {
            d.fi = Config(topic)
            d.fi_instance = i
        }
        for (i, d) in self.baro.enumerate() {
            d.fi = Config(topic)
            d.fi_instance = i
        }
    }
}

#: VehicleIMU (instance 0): accel and gyro integrators, interval statistics, integrator configuration, vehicle_imu
#: and vehicle_imu_status. The in-flight IMU calibration (SENS_IMU_AUTOCAL) needs stable estimator biases and is not
#: ported.
class VehicleImu extends Work {
    var accel_sub: Sub
    var gyro_sub: CallbackSub
    var control_sub: Sub
    var imu_topic: Topic
    var status_topic: Topic
    var accel_cal: Calibration
    var gyro_cal: Calibration
    var af: list[f32]
    var an: list[int]
    var gf: list[f32]
    var gn: list[int]
    var integration_interval_us: int
    var accel_ts_last: int
    var gyro_ts_last: int
    var gyro_timestamp_last: int
    var raw_accel_count: int
    var raw_gyro_count: int
    var w: list[list[f32]]
    var wc: list[list[int]]
    var accel_interval_us: float
    var gyro_interval_us: float
    var accel_last_gen: int
    var gyro_last_gen: int
    var status: VehicleImuStatus
    var backup_us: int
    var data_gap: bool
    var update_config: bool
    var configured: bool
    var publish_status: bool
    var armed: bool
    var dv_clip: int
    var da_clip: int
    var accel_vib: list[f32]
    var gyro_vib: list[f32]
    var coning: list[f32]
    var accel_temp_sum: float
    var accel_temp_count: int
    var gyro_temp_sum: float
    var gyro_temp_count: int

    pub fn init(self, bus: Bus, p: Params, instance: int) {
        self.bus = bus
        self.prio = WQ_INS0
        self.queued = false
        self.deadline = 0
        self.accel_sub = Sub(bus, "sensor_accel", instance)
        self.gyro_sub = CallbackSub(bus, self, "sensor_gyro", instance)
        self.control_sub = Sub(bus, "vehicle_control_mode", 0)
        self.imu_topic = bus.advertise_multi("vehicle_imu", 1)
        self.status_topic = bus.advertise_multi("vehicle_imu_status", 1)
        self.accel_cal = Calibration(p, "ACC")
        self.gyro_cal = Calibration(p, "GYRO")
        self.af = zeros32(k.IF_SIZE)
        self.an = [0] * k.IN_SIZE
        self.gf = zeros32(k.IF_SIZE)
        self.gn = [0] * k.IN_SIZE
        let rate = min(max(p.get_int("IMU_INTEG_RATE", 200), 50), 1000)
        self.integration_interval_us = _to_uint(_r(1000000.0 / _f(rate)), 32)
        self._set_reset_interval(self.af, self.integration_interval_us)
        self.an[k.IN_RESET_SAMPLES] = 8
        self._set_reset_interval(self.gf, self.integration_interval_us)
        self.gn[k.IN_RESET_SAMPLES] = 8
        self.gyro_sub.required = 1
        self.accel_ts_last = 0
        self.gyro_ts_last = 0
        self.gyro_timestamp_last = 0
        self.raw_accel_count = 0
        self.raw_gyro_count = 0
        self.w = []
        self.wc = []
        for _ in 0..6 {
            var wf: list[f32] = zeros32(k.WM_SIZE)
            self.w.push(wf)
            self.wc.push([0])
        }
        self.accel_interval_us = NAN
        self.gyro_interval_us = NAN
        self.accel_last_gen = 0
        self.gyro_last_gen = 0
        self.status = VehicleImuStatus()
        self.backup_us = 20000
        self.data_gap = false
        self.update_config = true
        self.configured = false
        self.publish_status = true
        self.armed = false
        self.dv_clip = 0
        self.da_clip = 0
        self.accel_vib = zeros32(4)
        self.gyro_vib = zeros32(4)
        self.coning = zeros32(2)
        self.accel_temp_sum = NAN
        self.accel_temp_count = 0
        self.gyro_temp_sum = NAN
        self.gyro_temp_count = 0
    }

    fn _set_reset_interval(self, f: list[f32], us: int) -> void {
        f[k.IF_RESET_INTERVAL] = _r(_f(us) * _r(0.000001))
    }

    pub fn start(self) -> void {
        let _r1 = self.gyro_sub.register()
        self.schedule_now()
    }

    fn _mean(self, i: int) -> float { return self.w[i][k.WM_MEAN] }

    fn _valid(self, i: int) -> bool { return self.wc[i][0] > 2 }

    pub fn run(self) -> void {
        let now = self.bus.now
        if not self.accel_cal.enabled() or not self.gyro_cal.enabled() {
            self.gyro_sub.unregister()
            self.schedule_delayed(1000000)
            return
        }
        self.schedule_delayed(self.backup_us)
        if self.control_sub.updated() {
            let m = self.control_sub.copy()
            if m is not null {
                let a: ArmedMsg = m
                self.armed = a.armed
            }
        }
        self.data_gap = false
        var n = 0
        while (self.gyro_sub.updated() or self.accel_sub.updated()) and n < 8 {
            n += 1
            var updated = false
            var consume_all = not self.configured or self.data_gap
            if self.configured and
                not consume_all and
                self.gyro_sub.updated() and
                self._valid(5) and
                self._valid(2) and
                ie.gt(self._mean(5), self._mean(2)) {
                consume_all = true
            }
            if not k.integ_ready(self.gf, self.gn) or consume_all {
                if self._update_gyro() { updated = true }
            }
            var m = 0
            while self.accel_sub.updated() and
                m < 8 and
                (not k.integ_ready(self.af, self.an) or not self.configured or self.data_gap or ie.lt(_uf(self.accel_ts_last), _r(_uf(self.gyro_ts_last) - _r(0.5 * self.accel_interval_us)))) {
                m += 1
                if self._update_accel() { updated = true }
            }
            if self.update_config or not self.configured { self._configure() }
            if (consume_all or self.data_gap) and self.gyro_sub.updated() { continue }
            if self.configured and
                k.integ_ready(self.af, self.an) and
                k.integ_ready(self.gf, self.gn) {
                if self._publish() { break }
            }
            if not updated { break }
        }
    }

    fn _interval(self, ts: int, last: int, samples: int, mi: int, fi: int, member: float) -> void {
        let interval = _uf(ts - last)
        let _a = k.welford_update(self.w[mi], self.wc[mi], interval)
        let _b = k.welford_update(self.w[fi], self.wc[fi], _r(interval / _f(max(samples, 1))))
        if self._valid(mi) and self.wc[mi][0] % 10 == 0 {
            let mean = self._mean(mi)
            let d = _r(mean - member)
            let exceeds = ie.gt(_r(d * d), k.welford_variance(self.w[mi], self.wc[mi]))
            if not ie.finite(member) or exceeds { self.update_config = true }
        }
    }

    fn _update_accel(self) -> bool {
        let msg = self.accel_sub.update()
        if msg is null { return false }
        let a: SensorImu = msg
        if self.accel_sub.last_generation() != self.accel_last_gen + 1 {
            self.data_gap = true
        } elif a.timestamp_sample > self.accel_ts_last and self.accel_ts_last != 0 {
            self._interval(
                a.timestamp_sample,
                self.accel_ts_last,
                a.samples,
                0,
                1,
                self.accel_interval_us
            )
        }
        self.accel_last_gen = self.accel_sub.last_generation()
        self.accel_cal.set_device_id(a.device_id, a.is_external)
        if a.error_count != self.status.accel_error_count {
            self.publish_status = true
            self.status.accel_error_count = a.error_count
        }
        if ie.finite(a.temperature) {
            if self.accel_temp_count == 0 or not ie.finite(self.accel_temp_sum) {
                self.accel_temp_sum = a.temperature
                self.accel_temp_count = 1
            } else {
                self.accel_temp_sum = _r(self.accel_temp_sum + a.temperature)
                self.accel_temp_count += 1
            }
        }
        let dt = _r(_uf(a.timestamp_sample - self.accel_ts_last) * _r(0.000001))
        self.accel_ts_last = a.timestamp_sample
        self.raw_accel_count += 1
        k.integ_put(self.af, self.an, a.x, a.y, a.z, dt, false)
        if a.clip[0] > 0 or a.clip[1] > 0 or a.clip[2] > 0 {
            for i in 0..3 {
                if a.clip[i] > 0 {
                    self.status.accel_clipping[i] += a.clip[i]
                    self.dv_clip = self.dv_clip | 1 << i
                }
            }
            self.publish_status = true
        }
        return true
    }

    fn _update_gyro(self) -> bool {
        let msg = self.gyro_sub.update()
        if msg is null { return false }
        let g: SensorImu = msg
        if self.gyro_sub.last_generation() != self.gyro_last_gen + 1 {
            self.data_gap = true
        } elif g.timestamp_sample > self.gyro_ts_last and self.gyro_ts_last != 0 {
            self._interval(
                g.timestamp_sample,
                self.gyro_ts_last,
                g.samples,
                2,
                3,
                self.gyro_interval_us
            )
        }
        self.gyro_last_gen = self.gyro_sub.last_generation()
        let dt = _r(_uf(g.timestamp_sample - self.gyro_ts_last) * _r(0.000001))
        self.gyro_ts_last = g.timestamp_sample
        self.gyro_timestamp_last = g.timestamp
        self.gyro_cal.set_device_id(g.device_id, g.is_external)
        if g.error_count != self.status.gyro_error_count {
            self.publish_status = true
            self.status.gyro_error_count = g.error_count
        }
        if ie.finite(g.temperature) {
            if self.gyro_temp_count == 0 or not ie.finite(self.gyro_temp_sum) {
                self.gyro_temp_sum = g.temperature
                self.gyro_temp_count = 1
            } else {
                self.gyro_temp_sum = _r(self.gyro_temp_sum + g.temperature)
                self.gyro_temp_count += 1
            }
        }
        self.raw_gyro_count += 1
        k.integ_put(self.gf, self.gn, g.x, g.y, g.z, dt, true)
        if g.clip[0] > 0 or g.clip[1] > 0 or g.clip[2] > 0 {
            for i in 0..3 {
                if g.clip[i] > 0 {
                    self.status.gyro_clipping[i] += g.clip[i]
                    self.da_clip = self.da_clip | 1 << i
                }
            }
            self.publish_status = true
        }
        return true
    }

    fn _publish(self) -> bool {
        var beta: list[f32] = zeros32(3)
        for i in 0..3 { beta[i] = self.gf[k.IF_BETA + i] }
        var dv: list[f32] = zeros32(3)
        var da: list[f32] = zeros32(3)
        let dv_dt = k.integ_reset(self.af, self.an, dv, false)
        if dv_dt < 0 { return false }
        let da_dt = k.integ_reset(self.gf, self.gn, da, true)
        if da_dt < 0 { return false }
        if not (self.accel_cal.enabled() and self.gyro_cal.enabled()) { return false }
        var dac: list[f32] = zeros32(3)
        let gyro_dt_s = k.imu_publish(self.gyro_cal.cal, da, da_dt, self.gyro_vib, dac)
        k.coning_accumulate(self.coning, beta, gyro_dt_s)
        var dvc: list[f32] = zeros32(3)
        let _adt = k.imu_publish(self.accel_cal.cal, dv, dv_dt, self.accel_vib, dvc)
        let now = self.bus.now
        let exceeded = now - self.status.timestamp >= 100000
        if self.raw_accel_count > 2 and
            self.raw_gyro_count > 2 and
            self._valid(0) and
            self._valid(2) and
            (self.publish_status or exceeded) {
            let s = self.status
            s.accel_device_id = self.accel_cal.device_id
            s.accel_rate_hz = _r(1000000.0 / self._mean(0))
            s.accel_raw_rate_hz = _r(1000000.0 / self._mean(1))
            s.temperature_accel = if self.accel_temp_count > 0 and ie.finite(self.accel_temp_sum) {
                _r(self.accel_temp_sum / _f(self.accel_temp_count))
            } else {
                NAN
            }
            s.gyro_device_id = self.gyro_cal.device_id
            s.gyro_rate_hz = _r(1000000.0 / self._mean(2))
            s.gyro_raw_rate_hz = _r(1000000.0 / self._mean(3))
            s.delta_angle_coning_metric = _r(self.coning[0] / self.coning[1])
            self.coning[0] = 0.0
            self.coning[1] = 0.0
            s.temperature_gyro = if self.gyro_temp_count > 0 and ie.finite(self.gyro_temp_sum) {
                _r(self.gyro_temp_sum / _f(self.gyro_temp_count))
            } else {
                NAN
            }
            s.accel_vibration_metric = self.accel_vib[0]
            s.gyro_vibration_metric = self.gyro_vib[0]
            s.timestamp = now
            self.bus.publish(self.status_topic, s.copy())
            self.publish_status = false
            if exceeded {
                self.raw_accel_count = 0
                self.accel_temp_sum = NAN
                self.accel_temp_count = 0
                self.raw_gyro_count = 0
                self.gyro_temp_sum = NAN
                self.gyro_temp_count = 0
            }
        }
        let m = VehicleImuMsg()
        m.timestamp_sample = self.gyro_ts_last
        m.accel_device_id = self.accel_cal.device_id
        m.gyro_device_id = self.gyro_cal.device_id
        m.delta_angle = _vec64(dac)
        m.delta_velocity = _vec64(dvc)
        m.delta_angle_dt = da_dt
        m.delta_velocity_dt = dv_dt
        m.delta_angle_clipping = self.da_clip
        m.delta_velocity_clipping = self.dv_clip
        m.accel_calibration_count = self.accel_cal.count
        m.gyro_calibration_count = self.gyro_cal.count
        m.timestamp = now
        self.bus.publish(self.imu_topic, m)
        self.da_clip = 0
        self.dv_clip = 0
        let _l1 = k.welford_update(
            self.w[5],
            self.wc[5],
            _uf(m.timestamp - self.gyro_timestamp_last)
        )
        let _l2 = k.welford_update(self.w[4], self.wc[4], _uf(m.timestamp - self.gyro_ts_last))
        return true
    }

    fn _configure(self) -> void {
        if not (self._valid(0) and self._valid(2)) { return }
        let accel_interval = self._mean(0)
        let gyro_interval = self._mean(2)
        let ii = _f(self.integration_interval_us)
        var gs = max(1, int(_roundf(_r(ii / gyro_interval)))) & 255
        if gs > 8 { gs = max(1, int(_roundf(_r(_r(ii / gyro_interval) / 2.0))) * 2) & 255 }
        let integration_us = _to_uint(_roundf(_r(_f(gs) * gyro_interval)), 32)
        let as_ = max(1, int(_roundf(_r(_f(integration_us) / accel_interval)))) & 255
        self._set_reset_interval(
            self.af,
            _to_uint(_roundf(_r(_r(_f(as_) - 0.5) * accel_interval)), 32)
        )
        self.an[k.IN_RESET_SAMPLES] = as_
        self._set_reset_interval(
            self.gf,
            _to_uint(_roundf(_r(_r(_f(gs) - 0.5) * gyro_interval)), 32)
        )
        self.gn[k.IN_RESET_SAMPLES] = gs
        let ma = _r(7.0 * accel_interval)
        let mg = _r(7.0 * gyro_interval)
        let mn = if ie.lt(ma, mg) { ma } else { mg }
        self.backup_us = min(max(int(mn), 1000), 20000)
        var g = gs
        var nn = 8
        while nn > 0 {
            if g > 8 { g = g // 2 }
            if g % nn == 0 {
                if ie.lt(_f(self.backup_us), _r(_f(nn) * gyro_interval)) {
                    self.backup_us = _to_uint(_r(_f(nn + 1) * gyro_interval), 32)
                }
                self.gyro_sub.required = nn
                let _r2 = self.gyro_sub.register()
                self.configured = true
                self.update_config = false
                self.accel_interval_us = accel_interval
                self.gyro_interval_us = gyro_interval
                break
            }
            nn -= 1
        }
    }
}

#: VehicleAngularVelocity on the gyro FIFO: selection, sample rate, filter resets, calibration and estimator bias.
class AngularVelocity extends Work {
    pub var out: AngularVelocityMsg
    var p: Params
    var cal: Calibration
    var selection_sub: CallbackSub
    var fifo_sub: CallbackSub
    var bias_sub: Sub
    var topic: Topic
    var gy: list[f32]
    var prev: list[f32]
    var bias: list[float]
    var av: list[float]
    var aa: list[float]
    var selected: int
    var fs: float
    var update_rate: bool
    var reset_filters: bool
    var fifo: bool
    var last_publish: int
    var interval_min: int
    var ratemax: int

    pub fn init(self, bus: Bus, p: Params) {
        self.bus = bus
        self.prio = WQ_RATE_CTRL
        self.queued = false
        self.deadline = 0
        self.p = p
        self.out = AngularVelocityMsg()
        self.cal = Calibration(p, "GYRO")
        self.selection_sub = CallbackSub(bus, self, "sensor_selection", 0)
        self.fifo_sub = CallbackSub(bus, self, "sensor_gyro_fifo", 0)
        self.bias_sub = Sub(bus, "estimator_sensor_bias", 0)
        self.topic = bus.advertise("vehicle_angular_velocity", 0, 1)
        self.gy = zeros32(inner.GY_SIZE)
        self.prev = zeros32(3)
        self.bias = [0.0, 0.0, 0.0]
        self.av = [0.0, 0.0, 0.0]
        self.aa = [0.0, 0.0, 0.0]
        self.selected = 0
        self.fs = NAN
        self.update_rate = true
        self.reset_filters = true
        self.fifo = false
        self.last_publish = 0
        self.interval_min = 0
        let rm = p.get_int("IMU_GYRO_RATEMAX", 400)
        self.ratemax = min(max(if rm <= 0 { 400 } else { rm }, 50), 10000)
    }

    pub fn start(self) -> void {
        if not self._selection(self.bus.now, true) { self.schedule_now() }
        let _r1 = self.selection_sub.register()
    }

    fn _imu_status(self, i: int) -> VehicleImuStatus? {
        let s = Sub(self.bus, "vehicle_imu_status", i)
        let m = s.copy()
        if m is null { return null }
        let st: VehicleImuStatus = m
        return st
    }

    fn _selection(self, now: int, force: bool) -> bool {
        if not (self.selection_sub.updated() or self.selected == 0 or force) { return false }
        let sm = self.selection_sub.copy()
        var device = 0
        if sm is not null {
            let sel: SensorSelection = sm
            device = sel.gyro_device_id
        }
        var valid = false
        var first = 0
        for i in 0..4 {
            let sub = Sub(self.bus, "vehicle_imu_status", i)
            if not sub.advertised() { continue }
            let m = sub.copy()
            if m is null { continue }
            let st: VehicleImuStatus = m
            if st.timestamp != 0 and now < st.timestamp + 1000000 and st.gyro_device_id != 0 {
                if device != 0 and st.gyro_device_id == device { valid = true }
                if first == 0 { first = st.gyro_device_id }
            }
        }
        if device == 0 or not valid { device = first }
        if self.selected != device or force {
            let device_valid = device != 0
            for i in 0..4 {
                let sub = Sub(self.bus, "sensor_gyro_fifo", i)
                if not sub.advertised() { continue }
                let m = sub.copy()
                if m is null { continue }
                let f: SensorFifo = m
                if f.timestamp != 0 and f.device_id != 0 and now < f.timestamp + 1000000 {
                    if not device_valid { device = f.device_id }
                    if f.device_id == device and self.fifo_sub.change_instance(i) {
                        self.cal.set_device_id(f.device_id, f.is_external)
                        self.selected = device
                        self.fs = _r(1.0 / _r(f.dt * _r(0.000001)))
                        self.update_rate = true
                        self.reset_filters = true
                        self.bias = [0.0, 0.0, 0.0]
                        self.fifo = true
                        if self.fifo_sub.register() { return true }
                    }
                }
            }
            self.selected = 0
        }
        return false
    }

    fn _update_rate(self) -> bool {
        var sr = NAN
        var pr = NAN
        for i in 0..4 {
            let st = self._imu_status(i)
            let gid = if st is null { 0 } else { st.gyro_device_id }
            if gid == self.selected {
                if st is not null {
                    sr = st.gyro_raw_rate_hz
                    pr = st.gyro_rate_hz
                } else {
                    sr = 0.0
                    pr = 0.0
                }
                break
            }
        }
        if ie.finite(sr) and sr > 10.0 and sr < 10000.0 and ie.finite(pr) and pr > 0.0 {
            let changed = ie.gt(_r(_abs(_r(sr - self.fs)) / sr), _r(0.01))
            if self.update_rate or changed or ie.le(self.fs, FLT_EPS) or not ie.finite(self.fs) {
                if changed or not ie.finite(self.fs) { self.reset_filters = true }
                self.fs = sr
                self.update_rate = false
                let configured = _r(1000000.0 / _f(self.ratemax))
                let interval = _r(1000000.0 / pr)
                let samples = _to_uint(_roundf(_r(configured / interval)), 8)
                self.fifo_sub.required = min(max(samples, 1), 4)
                self.interval_min = min(
                    max(int(_roundf(_r(configured - _r(interval * 0.5)))), 125),
                    10000
                )
            }
        }
        return ie.finite(self.fs) and self.fs > 0.0
    }

    fn _bias_update(self, force: bool) -> void {
        if self.bias_sub.updated() or force {
            let m = self.bias_sub.copy()
            if m is not null {
                let b: EstimatorSensorBias = m
                if b.gyro_device_id == self.selected {
                    self.bias = b.gyro_bias.copy()
                    return
                }
            }
            self.bias = [0.0, 0.0, 0.0]
        }
    }

    fn _reset_filters(self) -> void {
        if not (self.fs > 0.0 and ie.finite(self.fs)) { return }
        var avu: list[float] = [0.0, 0.0, 0.0]
        var aau: list[float] = [0.0, 0.0, 0.0]
        if self.last_publish != 0 {
            var t: list[f32] = zeros32(3)
            k.rot_mul_t(
                self.cal.cal,
                _vec32(
                    [
                        _r(self.av[0] + self.bias[0]),
                        _r(self.av[1] + self.bias[1]),
                        _r(self.av[2] + self.bias[2]),
                    ]
                ),
                t
            )
            let u = [
                _r(_r(t[0] + 0.0) + self.cal.cal[k.CAL_OFF]),
                _r(_r(t[1] + 0.0) + self.cal.cal[k.CAL_OFF + 1]),
                _r(_r(t[2] + 0.0) + self.cal.cal[k.CAL_OFF + 2]),
            ]
            if _finite3(u) { avu = u }
            var a: list[f32] = zeros32(3)
            k.rot_mul_t(self.cal.cal, _vec32(self.aa), a)
            let aa = _vec64(a)
            if _finite3(aa) { aau = aa }
        }
        let cutoff = self.p.get("IMU_GYRO_CUTOFF", 40.0)
        let dcut = self.p.get("IMU_DGYRO_CUTOFF", 30.0)
        for axis in 0..3 {
            let base = axis * inner.GY_AXIS
            loops.lpf_cutoff(self.gy, base + inner.GY_LPF, self.fs, cutoff)
            let _o = inner.lpf_reset(self.gy, base + inner.GY_LPF, avu[axis])
            if dcut > 0.0 and loops.alpha_cutoff(self.gy, base + inner.GY_DTERM, self.fs, dcut) {
                self.gy[base + inner.GY_DTERM + inner.AF_STATE] = aau[axis]
            } else {
                self.gy[base + inner.GY_DTERM + inner.AF_ALPHA] = 1.0
            }
        }
        for i in 0..3 { self.prev[i] = avu[i] }
        self.reset_filters = false
    }

    pub fn run(self) -> void {
        self.schedule_delayed(10000)
        let now = self.bus.now
        let sel = self._selection(now, false)
        if sel or self.update_rate {
            if not self._update_rate() { return }
        }
        self._bias_update(sel)
        if self.reset_filters {
            self._reset_filters()
            if self.reset_filters { return }
        }
        if self.fifo {
            var n = 0
            while n < 4 {
                let m = self.fifo_sub.update()
                if m is null { break }
                n += 1
                let f: SensorFifo = m
                let inv_dt = _r(1000000.0 / f.dt)
                if f.dt > 0.0 and f.samples > 0 and f.samples <= 32 {
                    var o: list[f32] = zeros32(6)
                    k.gyro_fifo_filter(self.gy, f.raw, f.scale, inv_dt, self.prev, o)
                    if not self.fifo_sub.updated() {
                        if self._publish(f.timestamp_sample, [o[0], o[1], o[2]], [o[3], o[4], o[5]]) {
                            return
                        }
                    }
                }
            }
        }
        if now > self.last_publish + 500000 { let _s = self._selection(now, true) }
    }

    fn _publish(self, ts: int, avu: list[float], aau: list[float]) -> bool {
        if ts < self.last_publish + self.interval_min { return false }
        let c = self.cal.correct(avu)
        self.av = [_r(c[0] - self.bias[0]), _r(c[1] - self.bias[1]), _r(c[2] - self.bias[2])]
        var a: list[f32] = zeros32(3)
        k.rot_mul(self.cal.cal, _vec32(aau), a)
        self.aa = _vec64(a)
        let m = AngularVelocityMsg()
        m.timestamp_sample = ts
        m.xyz = self.av.copy()
        m.xyz_derivative = self.aa.copy()
        m.timestamp = self.bus.now
        self.out = m
        self.bus.publish(self.topic, m)
        self.last_publish = min(
            max(self.last_publish + self.interval_min, ts - self.interval_min),
            ts
        )
        return true
    }
}

#: VehicleAcceleration: the selected accel, calibrated, estimator bias removed, IMU_ACCEL_CUTOFF low-pass.
class Acceleration extends Work {
    pub var out: AccelerationMsg
    var p: Params
    var cal: Calibration
    var selection_sub: CallbackSub
    var sensor_sub: CallbackSub
    var bias_sub: Sub
    var topic: Topic
    var lp: list[f32]
    var cutoff: float
    var fs: float
    var bias: list[float]
    var prev: list[float]

    pub fn init(self, bus: Bus, p: Params) {
        self.bus = bus
        self.prio = WQ_NAV
        self.queued = false
        self.deadline = 0
        self.p = p
        self.out = AccelerationMsg()
        self.cal = Calibration(p, "ACC")
        self.selection_sub = CallbackSub(bus, self, "sensor_selection", 0)
        self.sensor_sub = CallbackSub(bus, self, "sensor_accel", 0)
        self.bias_sub = Sub(bus, "estimator_sensor_bias", 0)
        self.topic = bus.advertise("vehicle_acceleration", 0, 1)
        self.lp = zeros32(k.L3_SIZE)
        self.lp[k.L3_B0] = 1.0
        self.cutoff = 0.0
        self.fs = NAN
        self.bias = [0.0, 0.0, 0.0]
        self.prev = [0.0, 0.0, 0.0]
        self._check_filters()
    }

    pub fn start(self) -> void {
        self._check_filters()
        let _r1 = self.selection_sub.register()
        if not self._selection(true) { let _r2 = self.sensor_sub.register() }
    }

    fn _set_cutoff(self, fs: float, fc: float) -> void {
        let valid = ie.finite(fs) and ie.finite(fc) and fs > 0.0 and fc > 0.0 and fc < _r(fs / 2.0)
        var tmp: list[f32] = zeros32(inner.LP_SIZE)
        tmp[inner.LP_B0] = 1.0
        if valid { loops.lpf_cutoff(tmp, 0, fs, fc) }
        self.lp[k.L3_A1] = tmp[inner.LP_A1]
        self.lp[k.L3_A2] = tmp[inner.LP_A2]
        self.lp[k.L3_B0] = tmp[inner.LP_B0]
        self.lp[k.L3_B1] = tmp[inner.LP_B1]
        self.lp[k.L3_B2] = tmp[inner.LP_B2]
        for i in 0..6 { self.lp[k.L3_D1 + i] = 0.0 }
        self.cutoff = if valid {
            if ie.gt(fc, _r(fs * _r(0.001))) {
                fc
            } else {
                _r(fs * _r(0.001))
            }
        } else {
            0.0
        }
    }

    fn _check_filters(self) -> void {
        var changed = false
        for i in 0..4 {
            let sub = Sub(self.bus, "vehicle_imu_status", i)
            let m = sub.copy()
            if m is null { continue }
            let st: VehicleImuStatus = m
            let sr = st.accel_rate_hz
            if sub.advertised() and
                st.timestamp != 0 and
                st.accel_device_id != 0 and
                st.accel_device_id == self.cal.device_id and
                ie.finite(sr) and
                sr > 0.0 {
                if not ie.finite(self.fs) or ie.gt(_r(_abs(_r(sr - self.fs)) / self.fs), _r(0.01)) {
                    self.fs = sr
                    changed = true
                    let rate = self.p.get_int("IMU_INTEG_RATE", 200)
                    if rate > 0 {
                        let configured = _r(1000000.0 / _f(rate))
                        let avg = _r(1000000.0 / sr)
                        let q = _roundf(_r(configured / avg))
                        let c = if ie.lt(q, 1.0) { 1.0 } elif ie.gt(q, 8.0) { 8.0 } else { q }
                        self.sensor_sub.required = _to_uint(c, 8)
                    } else {
                        self.sensor_sub.required = 1
                    }
                    break
                }
            }
        }
        let fc = self.p.get("IMU_ACCEL_CUTOFF", 30.0)
        if changed or ie.gt(_abs(_r(self.cutoff - fc)), _r(0.1)) {
            self._set_cutoff(self.fs, fc)
            var o: list[f32] = zeros32(3)
            k.lpf3_reset(self.lp, _vec32(self.prev), o)
        }
    }

    fn _selection(self, force: bool) -> bool {
        if not (self.selection_sub.updated() or self.cal.device_id == 0 or force) { return false }
        let sm = self.selection_sub.copy()
        if sm is null { return false }
        let sel: SensorSelection = sm
        if sel.accel_device_id != 0 and self.cal.device_id != sel.accel_device_id {
            for i in 0..4 {
                let sub = Sub(self.bus, "sensor_accel", i)
                let m = sub.copy()
                if m is null { continue }
                let a: SensorImu = m
                if sub.advertised() and
                    a.timestamp != 0 and
                    a.device_id != 0 and
                    a.device_id == sel.accel_device_id {
                    if self.sensor_sub.change_instance(i) and self.sensor_sub.register() {
                        self.bias = [0.0, 0.0, 0.0]
                        self.cal.set_device_id(a.device_id, a.is_external)
                        self._check_filters()
                        return true
                    }
                }
            }
            self.cal.set_device_id(0, self.cal.external)
        }
        return false
    }

    pub fn run(self) -> void {
        self.schedule_delayed(10000)
        let sel = self._selection(false)
        if self.bias_sub.updated() or sel {
            let m = self.bias_sub.copy()
            if m is not null {
                let b: EstimatorSensorBias = m
                self.bias = if b.accel_device_id == self.cal.device_id {
                    b.accel_bias.copy()
                } else {
                    [0.0, 0.0, 0.0]
                }
            }
        }
        if not ie.finite(self.fs) {
            self._check_filters()
            if not ie.finite(self.fs) { return }
        }
        var n = 0
        while n < 8 {
            let m = self.sensor_sub.update()
            if m is null { break }
            n += 1
            let a: SensorImu = m
            let raw = [a.x, a.y, a.z]
            if _finite3(raw) {
                let c = self.cal.correct(raw)
                let corrected = [
                    _r(c[0] - self.bias[0]),
                    _r(c[1] - self.bias[1]),
                    _r(c[2] - self.bias[2]),
                ]
                var o: list[f32] = zeros32(3)
                k.lpf3_apply(self.lp, _vec32(corrected), o)
                self.prev = corrected
                if not self.sensor_sub.updated() {
                    let msg = AccelerationMsg()
                    msg.timestamp_sample = a.timestamp_sample
                    msg.xyz = _vec64(o)
                    msg.timestamp = self.bus.now
                    self.out = msg
                    self.bus.publish(self.topic, msg)
                    return
                }
            }
        }
    }
}

#: VehicleAirData: averaging at SENS_BARO_RATE, voting, ISA altitude, relative calibration and the baro GNSS
#: altitude offset (SENS_BAR_AUTOCAL).
class AirData extends Work {
    pub var out: AirDataMsg
    pub var status_topic: Topic
    var p: Params
    var cal: list[Calibration]
    var subs: list[CallbackSub]
    var flags_sub: Sub
    var gnss_sub: Sub
    var status_sub: Sub
    var topic: Topic
    var voter: Voter
    var last_failover: int
    var ts_sum: list[int]
    var data_sum: list[float]
    var temp_sum: list[float]
    var count: list[int]
    var last_pub: list[int]
    var last_data: list[float]
    var advertised: list[bool]
    var diff: list[float]
    var priority: list[int]
    var selected: int
    var last_baro_fault: bool
    var armed: bool
    var relative_done: bool
    var gnss_done: bool
    var cal_t_first: int
    var lpf_alpha: float
    var lpf_tau: float
    var lpf_state: float
    var offset_t1: float
    var t_first_gnss: int

    pub fn init(self, bus: Bus, p: Params) {
        self.bus = bus
        self.prio = WQ_NAV
        self.queued = false
        self.deadline = 0
        self.p = p
        self.out = AirDataMsg()
        self.topic = bus.advertise("vehicle_air_data", 0, 1)
        self.status_topic = bus.advertise("sensors_status_baro", 0, 1)
        self.cal = []
        self.subs = []
        for i in 0..4 {
            self.cal.push(Calibration(p, "BARO"))
            self.subs.push(CallbackSub(bus, self, "sensor_baro", i))
        }
        self.flags_sub = Sub(bus, "estimator_status_flags", 0)
        self.gnss_sub = Sub(bus, "vehicle_gnss", 0)
        self.status_sub = Sub(bus, "vehicle_status", 0)
        self.voter = Voter(300000, 100)
        self.last_failover = 0
        self.ts_sum = [0, 0, 0, 0]
        self.data_sum = [0.0, 0.0, 0.0, 0.0]
        self.temp_sum = [0.0, 0.0, 0.0, 0.0]
        self.count = [0, 0, 0, 0]
        self.last_pub = [0, 0, 0, 0]
        self.last_data = [0.0, 0.0, 0.0, 0.0]
        self.advertised = [false, false, false, false]
        self.diff = [0.0, 0.0, 0.0, 0.0]
        self.priority = [0, 0, 0, 0]
        self.selected = -1
        self.last_baro_fault = false
        self.armed = false
        self.relative_done = false
        self.gnss_done = false
        self.cal_t_first = 0
        self.lpf_alpha = 0.0
        self.lpf_tau = 0.0
        self.lpf_state = 0.0
        self.offset_t1 = NAN
        self.t_first_gnss = 0
    }

    pub fn start(self) -> void { self.schedule_now() }

    fn _params_update(self) -> void {
        for i in 0..4 {
            let old = self.cal[i].priority
            self.cal[i].parameters_update()
            let new = self.cal[i].priority
            if old != new {
                if self.priority[i] == old & 255 {
                    self.priority[i] = new & 255
                } else {
                    self.priority[i] = if new == 0 {
                        0
                    } else {
                        min(max(self.priority[i] + new - old, 1), 100)
                    }
                }
            }
        }
    }

    fn _qnh(self) -> float { return _r(self.p.get("SENS_BARO_QNH", 1013.25) * 100.0) }

    pub fn run(self) -> void {
        let now = self.bus.now
        let fm = self.flags_sub.update()
        let flags_updated = fm is not null
        var updated = [false, false, false, false]
        for i in 0..4 {
            let was = self.advertised[i]
            if not self.advertised[i] {
                if self.last_pub[i] == 0 or now > self.last_pub[i] + 1000000 {
                    if self.subs[i].advertised() {
                        self.advertised[i] = true
                    } else {
                        self.last_pub[i] = now
                    }
                }
            }
            if self.advertised[i] {
                var n = 0
                while n < 4 {
                    let m = self.subs[i].update()
                    if m is null { break }
                    n += 1
                    let r: SensorBaro = m
                    if self.cal[i].device_id != r.device_id {
                        self.cal[i].set_device_id(r.device_id, r.is_external)
                        self.priority[i] = self.cal[i].priority & 255
                    }
                    if not was {
                        if i > 0 { self.voter.add_new_validator() }
                        if self.selected < 0 and self.priority[i] > 0 {
                            let _g = self.subs[i].register()
                        }
                        self._params_update()
                    }
                    if flags_updated and
                        self.selected >= 0 and
                        self.selected == i and
                        self.priority[i] > 0 {
                        let fl: EstimatorStatusFlags = fm
                        if fl.cs_baro_fault and not self.last_baro_fault { self.priority[i] = 1 }
                    }
                    let pc = self.cal[i].correct1(r.pressure)
                    self.voter.put(
                        i,
                        r.timestamp,
                        [pc, r.temperature, altitude_from_pressure(pc, self._qnh())],
                        r.error_count,
                        self.priority[i]
                    )
                    self.ts_sum[i] += r.timestamp_sample
                    self.data_sum[i] = _r(self.data_sum[i] + pc)
                    self.temp_sum[i] = _r(self.temp_sum[i] + r.temperature)
                    self.count[i] += 1
                    self.last_data[i] = pc
                    updated[i] = true
                }
            }
        }
        if flags_updated {
            let fl: EstimatorStatusFlags = fm
            self.last_baro_fault = fl.cs_baro_fault
        }
        let best = self.voter.get_best(now)
        if self.selected != best {
            for s in self.subs { s.unregister() }
            self.selected = best
            if best >= 0 { let _g = self.subs[best].register() }
        }
        let sm = self.status_sub.update()
        if sm is not null {
            let a: ArmedMsg = sm
            self.armed = a.armed
        }
        var running = false
        if self.selected >= 0 {
            let lm = self.flags_sub.copy()
            if lm is not null {
                let lf: EstimatorStatusFlags = lm
                if not lf.cs_in_air {
                    if not self.relative_done {
                        self.relative_done = self._relative(now)
                    } elif self.p.get_int("SENS_BAR_AUTOCAL", 1) != 0 and
                        lf.cs_gps_hgt and
                        (not self.armed or not self.gnss_done) {
                        running = true
                        if self._gnss_offset() { self.gnss_done = true }
                    }
                }
            }
        }
        if not running { self.t_first_gnss = 0 }
        let rate = self.p.get("SENS_BARO_RATE", 20.0)
        if rate > 0.0 {
            let interval = int(_r(1000000.0 / rate))
            for i in 0..4 {
                if updated[i] and self.count[i] > 0 {
                    let ts = self.ts_sum[i] // self.count[i]
                    if ts >= self.last_pub[i] + interval {
                        var publish = now <= ts + 1000000
                        if publish {
                            publish = self.selected >= 0 and
                                i == self.selected and
                                self.voter.state(self.selected) == 0
                        }
                        if publish {
                            let pressure = _r(self.data_sum[i] / _f(self.count[i]))
                            let tb = _r(self.temp_sum[i] / _f(self.count[i]))
                            let source = if self.cal[i].external { 1 } else { 0 }
                            let t0 = if source == 1 { tb } else { 15.0 }
                            let ambient = if ie.lt(t0, -60.0) {
                                -60.0
                            } elif ie.gt(t0, 60.0) {
                                60.0
                            } else {
                                t0
                            }
                            let o = AirDataMsg()
                            o.timestamp_sample = ts
                            o.baro_device_id = self.cal[i].device_id
                            o.baro_alt_meter = altitude_from_pressure(pressure, self._qnh())
                            o.ambient_temperature = ambient
                            o.temperature_source = source
                            o.baro_pressure_pa = pressure
                            o.rho = _density(pressure, ambient)
                            o.calibration_count = self.cal[i].count & 255
                            o.timestamp = self.bus.now
                            self.out = o
                            self.bus.publish(self.topic, o)
                        }
                        self.last_pub[i] += interval
                        if ts > self.last_pub[i] + interval { self.last_pub[i] = ts }
                        self.ts_sum[i] = 0
                        self.data_sum[i] = 0.0
                        self.temp_sum[i] = 0.0
                        self.count[i] = 0
                    }
                }
            }
        }
        if self.last_failover != self.voter.toggle_count {
            let fi = self.voter.failover_index()
            if self.voter.failover_state() != 0 and fi >= 0 and fi < 4 and self.priority[fi] > 0 {
                self.priority[fi] = 1
            }
            self.last_failover = self.voter.toggle_count
        }
        self._status()
        self.schedule_delayed(50000)
    }

    fn _relative(self, now: int) -> bool {
        if self.cal_t_first == 0 { self.cal_t_first = now }
        if now - self.cal_t_first > 1000000 and self.count[self.selected] > 0 {
            let primary = _r(self.data_sum[self.selected] / _f(self.count[self.selected]))
            for i in 0..4 {
                if i != self.selected and self.cal[i].device_id != 0 and self.count[i] > 0 {
                    let sec = _r(self.data_sum[i] / _f(self.count[i]))
                    let _s = self.cal[i].set_offset1(_r(_r(sec - primary) + self.cal[i].offset1))
                }
            }
            return true
        }
        return false
    }

    fn _gnss_offset(self) -> bool {
        let s = self.selected
        if self.count[s] == 0 { return false }
        let gm = self.gnss_sub.update()
        if gm is null { return false }
        let g: VehicleGnssMsg = gm
        let sealevel = _r(self.p.get("SENS_BARO_QNH", 1013.25) * 100.0)
        let pressure = _r(self.data_sum[s] / _f(self.count[s]))
        let baro_alt = altitude_from_pressure(pressure, sealevel)
        let delta = _r(baro_alt - _r(g.receiver.alt))
        var stable = false
        if g.failed_strict_checks != 0 or self.t_first_gnss == 0 {
            self.offset_t1 = NAN
            self.cal_t_first = 0
            self.t_first_gnss = g.timestamp
            return false
        }
        if self.cal_t_first == 0 {
            self.cal_t_first = g.timestamp
            let dt = _r(_uf(self.cal_t_first - self.t_first_gnss) * _r(0.000001))
            let tau = _r(_f(if self.gnss_done { 5000000 } else { 2000000 }) * _r(0.000001))
            let den = _r(tau + dt)
            if ie.gt(den, FLT_EPS) { self.lpf_alpha = _r(dt / den) }
            self.lpf_tau = tau
            self.lpf_state = delta
        } else {
            self.lpf_state = _r(self.lpf_state + _r(self.lpf_alpha * _r(delta - self.lpf_state)))
        }
        if self.gnss_done {
            stable = g.timestamp - self.cal_t_first > 15000000 and ie.gt(_abs(self.lpf_state), 0.5)
        } elif g.timestamp - self.cal_t_first > 2000000 and not ie.finite(self.offset_t1) {
            self.offset_t1 = self.lpf_state
        } elif g.timestamp - self.cal_t_first > 4000000 and ie.finite(self.offset_t1) {
            if ie.gt(_abs(_r(self.lpf_state - self.offset_t1)), 4.0) {
                self.offset_t1 = NAN
                self.cal_t_first = 0
                self.t_first_gnss = 0
            } else {
                stable = true
            }
        }
        if not stable { return false }
        self.t_first_gnss = 0
        let target = _r(baro_alt - self.lpf_state)
        var low = -10000.0
        var high = 10000.0
        var offset = NAN
        for _ in 0..100 {
            let mid = _r(low + _r(_r(high - low) / 2.0))
            let calibrated = altitude_from_pressure(_r(pressure - mid), sealevel)
            if ie.gt(calibrated, _r(target + _r(0.1))) {
                high = mid
            } elif ie.lt(calibrated, _r(target - _r(0.1))) {
                low = mid
            } else {
                offset = mid
                break
            }
        }
        if not ie.finite(offset) { return false }
        for i in 0..4 {
            if self.cal[i].device_id != 0 {
                let _s = self.cal[i].set_offset1(_r(self.cal[i].offset1 + offset))
                self.data_sum[i] = _r(self.data_sum[i] - _r(offset * _f(self.count[i])))
                self.last_data[i] = _r(self.last_data[i] - offset)
            }
        }
        return true
    }

    fn _status(self) -> void {
        var mean = 0.0
        var n = 0
        var known = 0
        for i in 0..4 {
            if self.cal[i].device_id != 0 {
                known += 1
                if self.cal[i].enabled() {
                    n += 1
                    mean = _r(mean + self.last_data[i])
                }
            }
        }
        if known == 0 { return }
        if n > 0 { mean = _r(mean / _f(n)) }
        if self.cal[0].device_id != 0 {
            if n > 0 {
                let d = _r(self.last_data[0] - mean)
                self.diff[0] = if ie.finite(self.diff[0]) {
                    _r(_r(_r(0.95) * self.diff[0]) + _r(_r(0.05) * d))
                } else {
                    d
                }
            } else {
                self.diff[0] = NAN
            }
        }
        let inc = if self.cal[0].device_id != 0 { self.diff[0] } else { NAN }
        self.bus.publish(
            self.status_topic,
            SensorsStatus(self.bus.now, inc, self.voter.state(0) == 0)
        )
    }
}

#: VehicleMagnetometer with one magnetometer: calibration, voting, averaging at SENS_MAG_RATE, sensor_preflight_mag.
class Magnetometer extends Work {
    pub var out: MagnetometerMsg
    pub var preflight: float
    var p: Params
    var cal: list[Calibration]
    var subs: list[CallbackSub]
    var control_sub: Sub
    var topic: Topic
    var preflight_topic: Topic
    var status_topic: Topic
    var voter: Voter
    var last_failover: int
    var ts_sum: list[int]
    var data_sum: list[list[float]]
    var count: list[int]
    var last_pub: list[int]
    var last_data: list[list[float]]
    var advertised: list[bool]
    var priority: list[int]
    var diff: list[f32]
    var selected: int
    var armed: bool

    pub fn init(self, bus: Bus, p: Params) {
        self.bus = bus
        self.prio = WQ_NAV
        self.queued = false
        self.deadline = 0
        self.p = p
        self.out = MagnetometerMsg()
        self.preflight = 0.0
        self.cal = []
        self.subs = []
        for i in 0..4 {
            self.cal.push(Calibration(p, "MAG"))
            self.subs.push(CallbackSub(bus, self, "sensor_mag", i))
        }
        self.control_sub = Sub(bus, "vehicle_control_mode", 0)
        self.voter = Voter(300000, 1000)
        self.last_failover = 0
        self.ts_sum = [0, 0, 0, 0]
        self.data_sum = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        self.count = [0, 0, 0, 0]
        self.last_pub = [0, 0, 0, 0]
        self.last_data = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        self.advertised = [false, false, false, false]
        self.priority = [0, 0, 0, 0]
        self.diff = zeros32(3)
        self.selected = -1
        self.armed = false
        self._params_update()
        self.topic = bus.advertise("vehicle_magnetometer", 0, 1)
        self.preflight_topic = bus.advertise("sensor_preflight_mag", 0, 1)
        self.status_topic = bus.advertise("sensors_status_mag", 0, 1)
    }

    pub fn start(self) -> void { self.schedule_now() }

    fn _params_update(self) -> void {
        if self.armed { return }
        for i in 0..4 {
            let old = self.cal[i].priority
            self.cal[i].parameters_update()
            let new = self.cal[i].priority
            if self.cal[i].enabled() {
                if old != new {
                    if self.priority[i] == old {
                        self.priority[i] = new
                    } else {
                        self.priority[i] = min(max(self.priority[i] + new - old, 1), 100)
                    }
                }
            } else {
                self.priority[i] = 0
            }
        }
    }

    pub fn run(self) -> void {
        let now = self.bus.now
        if self.control_sub.updated() {
            let m = self.control_sub.copy()
            if m is not null {
                let a: ArmedMsg = m
                self.armed = a.armed
            }
        }
        var updated = [false, false, false, false]
        for i in 0..4 {
            let was = self.advertised[i]
            if not self.advertised[i] {
                if self.last_pub[i] == 0 or now > self.last_pub[i] + 1000000 {
                    if self.subs[i].advertised() {
                        self.advertised[i] = true
                    } else {
                        self.last_pub[i] = now
                    }
                }
            }
            if self.advertised[i] {
                var n = 0
                while n < 4 {
                    let m = self.subs[i].update()
                    if m is null { break }
                    n += 1
                    let r: SensorMag = m
                    if self.cal[i].device_id != r.device_id {
                        self.cal[i].set_device_id(r.device_id, r.is_external)
                        self.priority[i] = self.cal[i].priority
                    }
                    if not was {
                        if i > 0 { self.voter.add_new_validator() }
                        if self.selected < 0 and self.priority[i] > 0 {
                            let _g = self.subs[i].register()
                        }
                        self._params_update()
                    }
                    let c = self.cal[i].correct([r.x, r.y, r.z])
                    let v = [_r(c[0] - 0.0), _r(c[1] - 0.0), _r(c[2] - 0.0)]
                    self.voter.put(i, r.timestamp, v, r.error_count, self.priority[i])
                    self.last_data[i] = v
                    if self.cal[i].enabled() {
                        self.ts_sum[i] += r.timestamp_sample
                        for a in 0..3 { self.data_sum[i][a] = _r(self.data_sum[i][a] + v[a]) }
                        self.count[i] += 1
                        updated[i] = true
                    }
                }
            }
        }
        let best = self.voter.get_best(now)
        if self.selected != best {
            for s in self.subs { s.unregister() }
            self.selected = best
            if best >= 0 { let _g = self.subs[best].register() }
        }
        let rate = self.p.get("SENS_MAG_RATE", 15.0)
        if rate > 0.0 {
            let interval = int(_r(1000000.0 / rate))
            let multi = self.p.get_int("SENS_MAG_MODE", 1) == 0
            for i in 0..4 {
                if updated[i] and self.count[i] > 0 {
                    let ts = self.ts_sum[i] // self.count[i]
                    if ts >= self.last_pub[i] + interval {
                        var publish = now <= ts + 1000000
                        if not multi and publish {
                            publish = self.selected >= 0 and
                                i == self.selected and
                                self.voter.state(self.selected) == 0
                        }
                        if publish and i == 0 {
                            let inv = _r(1.0 / _f(self.count[i]))
                            let o = MagnetometerMsg()
                            o.timestamp_sample = ts
                            o.device_id = self.cal[i].device_id
                            o.magnetometer_ga = [
                                _r(self.data_sum[i][0] * inv),
                                _r(self.data_sum[i][1] * inv),
                                _r(self.data_sum[i][2] * inv),
                            ]
                            o.calibration_count = self.cal[i].count & 255
                            o.timestamp = self.bus.now
                            self.out = o
                            self.bus.publish(self.topic, o)
                        }
                        self.last_pub[i] = ts
                        self.ts_sum[i] = 0
                        self.data_sum[i] = [0.0, 0.0, 0.0]
                        self.count[i] = 0
                    }
                }
            }
        }
        if self.p.get_int("SENS_MAG_MODE", 1) != 0 and self.last_failover != self.voter.toggle_count {
            let fi = self.voter.failover_index()
            if self.voter.failover_state() != 0 and fi >= 0 and fi < 4 and self.priority[fi] > 0 {
                self.priority[fi] = 1
            }
            self.last_failover = self.voter.toggle_count
        }
        if not self.armed and self.selected >= 0 {
            self.preflight = 0.0
            self.bus.publish(self.preflight_topic, PreflightMag(self.bus.now, 0.0))
        }
        self._status()
        self.schedule_delayed(50000)
    }

    fn _status(self) -> void {
        if self.cal[0].device_id == 0 { return }
        let v = self.last_data[0]
        var n = 0
        var mean: list[float] = [0.0, 0.0, 0.0]
        if self.cal[0].enabled() {
            n = 1
            mean = [_r(0.0 + v[0]), _r(0.0 + v[1]), _r(0.0 + v[2])]
            let inv = _r(1.0 / 1.0)
            mean = [_r(mean[0] * inv), _r(mean[1] * inv), _r(mean[2] * inv)]
        }
        var inc = NAN
        if n > 0 {
            for a in 0..3 {
                self.diff[a] = _r(_r(_r(0.95) * self.diff[a]) + _r(_r(0.05) * _r(v[a] - mean[a])))
            }
            inc = k.norm3(self.diff, 0)
        }
        self.bus.publish(
            self.status_topic,
            SensorsStatus(self.bus.now, inc, self.voter.state(0) == 0)
        )
    }
}

#: VehicleGPSPosition with one receiver: the GNSS delay, `GnssChecks` and the selector's output.
class GpsPosition extends Work {
    pub var out: VehicleGnssMsg?
    var p: Params
    var subs: list[CallbackSub]
    var status_sub: Sub
    var land_sub: Sub
    var topic: Topic
    var gc: tuple[list[float], list[float], list[int], list[bool]]
    var armed: bool
    var in_air: bool
    var at_rest: bool
    var delay_us: int

    pub fn init(self, bus: Bus, p: Params) {
        self.bus = bus
        self.prio = WQ_NAV
        self.queued = false
        self.deadline = 0
        self.p = p
        self.out = null
        self.subs = [
            CallbackSub(bus, self, "sensor_gnss", 0),
            CallbackSub(bus, self, "sensor_gnss", 1),
        ]
        self.status_sub = Sub(bus, "vehicle_status", 0)
        self.land_sub = Sub(bus, "vehicle_land_detected", 0)
        self.topic = bus.advertise("vehicle_gnss", 0, 1)
        self.gc = gnss_checks_state()
        let (f, _d, n, _b) = self.gc
        n[GN_CHECK_MASK] = p.get_int("GNSS_CHECK", n[GN_CHECK_MASK])
        n[GN_REQ_NSATS] = p.get_int("GNSS_REQ_NSATS", n[GN_REQ_NSATS])
        n[GN_REQ_FIX] = p.get_int("GNSS_REQ_FIX", n[GN_REQ_FIX])
        if p.store.has("GNSS_REQ_TIME") {
            n[GN_MIN_HEALTH_US] = int(_r(p.get("GNSS_REQ_TIME", 10.0) * 1000000.0))
        }
        f[GF_REQ_PDOP] = p.get("GNSS_REQ_PDOP", f[GF_REQ_PDOP])
        f[GF_REQ_EPH] = p.get("GNSS_REQ_EPH", f[GF_REQ_EPH])
        f[GF_REQ_EPV] = p.get("GNSS_REQ_EPV", f[GF_REQ_EPV])
        f[GF_REQ_SACC] = p.get("GNSS_REQ_SACC", f[GF_REQ_SACC])
        f[GF_REQ_HDRIFT] = p.get("GNSS_REQ_HDRIFT", f[GF_REQ_HDRIFT])
        f[GF_REQ_VDRIFT] = p.get("GNSS_REQ_VDRIFT", f[GF_REQ_VDRIFT])
        f[GF_REQ_HKIN] = p.get("GNSS_REQ_HKIN", f[GF_REQ_HKIN])
        self.armed = false
        self.in_air = false
        self.at_rest = false
        self.delay_us = p.get_int("SENS_GNSS0_DELAY", 110) * 1000
    }

    pub fn start(self) -> void {
        for s in self.subs { let _g = s.register() }
        self.schedule_now()
    }

    pub fn run(self) -> void {
        let sm = self.status_sub.update()
        if sm is not null {
            let a: ArmedMsg = sm
            self.armed = a.armed
        }
        let lm = self.land_sub.update()
        if lm is not null {
            let l: LandMsg = lm
            self.in_air = not l.landed
            self.at_rest = l.at_rest
        }
        let m = self.subs[0].update()
        if m is not null {
            let s: SensorGnss = m
            let r = SensorGnss()
            r.timestamp = s.timestamp
            r.device_id = s.device_id
            r.lat = s.lat
            r.lon = s.lon
            r.alt = s.alt
            r.eph = s.eph
            r.epv = s.epv
            r.vel = s.vel
            r.sacc = s.sacc
            r.vel_ned_valid = s.vel_ned_valid
            r.fix = s.fix
            r.sats = s.sats
            r.timestamp_sample = if s.timestamp_sample != 0 and s.timestamp_sample < s.timestamp {
                s.timestamp_sample
            } elif self.delay_us > 0 and s.timestamp > self.delay_us {
                s.timestamp - self.delay_us
            } else {
                s.timestamp
            }
            let (f, d, n, b) = self.gc
            set_sample(
                f,
                d,
                r.lat,
                r.lon,
                _r(r.alt),
                r.vel[0],
                r.vel[1],
                r.vel[2],
                r.eph,
                r.epv,
                r.sacc,
                0.0
            )
            let _ok = gnss_checks_run(
                f,
                d,
                n,
                b,
                r.timestamp_sample,
                r.fix,
                r.sats,
                r.vel_ned_valid,
                false,
                false,
                self.armed,
                self.in_air,
                self.at_rest
            )
            if not self.subs[0].registered { let _g = self.subs[0].register() }
            let o = VehicleGnssMsg(r)
            o.selected_instance = 0
            o.selection_count = 0
            o.usable = b[GB_PASSED]
            o.strict = b[GB_STRICT]
            o.failed_strict_checks = strict_fail_flags(n)
            o.failed_relaxed_checks = n[GN_RELAXED_FAIL]
            o.timestamp_sample = r.timestamp_sample
            o.timestamp = self.bus.now
            self.out = o
            self.bus.publish(self.topic, o)
        }
        self.schedule_delayed(300000)
    }
}

#: The sensors module (`Sensors::Run`) with voted_sensors_update for the IMUs: vehicle_imu to sensor_combined,
#: sensor_selection and sensors_status_imu.
class SensorsModule extends Work {
    pub var combined: SensorCombined
    pub var status: SensorsStatusImu
    pub var air: AirData
    pub var mag: Magnetometer
    pub var gps: GpsPosition
    pub var imus: list[VehicleImu]
    var p: Params
    var control_sub: Sub
    var imu_subs: list[CallbackSub]
    var imu_status_subs: list[Sub]
    var selection_sub: Sub
    var combined_topic: Topic
    var selection_topic: Topic
    var status_topic: Topic
    var armed: bool
    var deferred: bool
    var last_config: int
    var prev_ts: int
    var counts: list[int]
    var acc_voter: Voter
    var gyr_voter: Voter
    var acc_prio: list[int]
    var gyr_prio: list[int]
    var acc_prio_cfg: list[int]
    var gyr_prio_cfg: list[int]
    var acc_adv: list[bool]
    var gyr_adv: list[bool]
    var acc_best: int
    var gyr_best: int
    var acc_failover: int
    var gyr_failover: int
    var acc_ids: list[int]
    var gyr_ids: list[int]
    var last: list[SensorCombined]
    var last_accel_ts: list[int]
    var acc_diff: list[f32]
    var gyr_diff: list[f32]
    var selection: SensorSelection
    var selection_changed: bool
    var param_update: bool
    var air_started: bool
    var gps_started: bool
    var mag_started: bool

    pub fn init(self, bus: Bus, p: Params) {
        self.air_started = false
        self.gps_started = false
        self.mag_started = false
        self.bus = bus
        self.prio = WQ_NAV
        self.queued = false
        self.deadline = 0
        self.p = p
        self.combined = SensorCombined()
        self.combined.accelerometer_timestamp_relative = 2147483647
        self.status = SensorsStatusImu()
        self.imu_subs = []
        self.imu_status_subs = []
        for i in 0..4 {
            self.imu_subs.push(CallbackSub(bus, self, "vehicle_imu", i))
            self.imu_status_subs.push(Sub(bus, "vehicle_imu_status", i))
        }
        self.selection_sub = Sub(bus, "sensor_selection", 0)
        self.control_sub = Sub(bus, "vehicle_control_mode", 0)
        self.acc_voter = Voter()
        self.gyr_voter = Voter()
        self.acc_prio = [0, 0, 0, 0]
        self.gyr_prio = [0, 0, 0, 0]
        self.acc_prio_cfg = [0, 0, 0, 0]
        self.gyr_prio_cfg = [0, 0, 0, 0]
        self.acc_adv = [false, false, false, false]
        self.gyr_adv = [false, false, false, false]
        self.acc_best = 0
        self.gyr_best = 0
        self.acc_failover = 0
        self.gyr_failover = 0
        self.acc_ids = [0, 0, 0, 0]
        self.gyr_ids = [0, 0, 0, 0]
        self.last = [SensorCombined(), SensorCombined(), SensorCombined(), SensorCombined()]
        self.last_accel_ts = [0, 0, 0, 0]
        self.acc_diff = zeros32(12)
        self.gyr_diff = zeros32(12)
        self.selection = SensorSelection()
        self.selection_changed = true
        self.param_update = false
        self.selection_topic = bus.advertise("sensor_selection", 0, 1)
        self.status_topic = bus.advertise("sensors_status_imu", 0, 1)
        self._init_sensors()
        self._voted_params(false)
        self.armed = false
        self.deferred = false
        self.last_config = 0
        self.prev_ts = 0
        self.counts = [0, 0, 0, 0, 0, 0, 0]
        self.combined_topic = bus.advertise("sensor_combined", 0, 1)
        self.air = AirData(bus, p)
        self.gps = GpsPosition(bus, p)
        self.mag = Magnetometer(bus, p)
        self.imus = []
        self._params_update()
        self._init_imus()
    }

    pub fn start(self) -> void {
        let _g = self.imu_subs[0].register()
        self.schedule_now()
    }

    fn _init_imus(self) -> void {
        for i in 0..4 {
            if i < self.imus.len() { continue }
            let a = Sub(self.bus, "sensor_accel", i)
            let g = Sub(self.bus, "sensor_gyro", i)
            if a.advertised() and g.advertised() {
                let imu = VehicleImu(self.bus, self.p, i)
                imu.start()
                self.imus.push(imu)
            } else {
                return
            }
        }
    }

    fn _params_update(self) -> void {
        if self.armed {
            self._voted_params(true)
            self.deferred = true
            return
        }
        self._voted_params(false)
        if self.p.get_int("SYS_HAS_BARO", 1) != 0 and not self.air_started {
            self.air_started = true
            self.air.start()
        }
        if self.p.get_int("SYS_HAS_GPS", 1) != 0 and not self.gps_started {
            self.gps_started = true
            self.gps.start()
        }
        if self.p.get_int("SYS_HAS_MAG", 1) != 0 and not self.mag_started {
            self.mag_started = true
            self.mag.start()
        }
    }

    fn _init_class(self, accel: bool) -> void {
        var added = false
        for i in 0..4 {
            let adv = if accel { self.acc_adv } else { self.gyr_adv }
            let sub = Sub(self.bus, if accel { "sensor_accel" } else { "sensor_gyro" }, i)
            if not adv[i] and sub.advertised() {
                adv[i] = true
                if accel {
                    self.acc_prio[i] = 50
                    self.acc_prio_cfg[i] = 50
                } else {
                    self.gyr_prio[i] = 50
                    self.gyr_prio_cfg[i] = 50
                }
                if i > 0 {
                    if accel {
                        self.acc_voter.add_new_validator()
                    } else {
                        self.gyr_voter.add_new_validator()
                    }
                    added = true
                }
            }
        }
        if added { self._voted_params(false) }
    }

    fn _init_sensors(self) -> void {
        self._init_class(false)
        self._init_class(true)
    }

    fn _enabled(self, i: int) -> bool { return self.acc_prio[i] > 0 and self.gyr_prio[i] > 0 }

    fn _update_priority(self, accel: bool, i: int, configured: int, armed: bool) -> void {
        let cfg = if accel { self.acc_prio_cfg } else { self.gyr_prio_cfg }
        let pr = if accel { self.acc_prio } else { self.gyr_prio }
        let old = cfg[i]
        if configured == old { return }
        if armed and configured != 0 { return }
        cfg[i] = configured
        pr[i] = if configured == 0 { 0 } else { min(max(pr[i] + configured - old, 1), 100) }
    }

    fn _cal_index(self, kind: str, device_id: int) -> int {
        if device_id == 0 { return -1 }
        for i in 0..4 {
            let name = f"CAL_{kind}{i}_ID"
            if self.p.store.has(name) and self.p.get_int(name, 0) & 0xFFFFFFFF == device_id {
                return i
            }
        }
        return -1
    }

    fn _voted_params(self, armed: bool) -> void {
        self.param_update = true
        for i in 0..4 {
            let s = Sub(self.bus, "vehicle_imu", i)
            let m = s.copy()
            if s.advertised() and m is not null {
                let imu: VehicleImuMsg = m
                if imu.timestamp != 0 and imu.accel_device_id != 0 and imu.gyro_device_id != 0 {
                    let ai = self._cal_index("ACC", imu.accel_device_id)
                    if ai >= 0 {
                        self._update_priority(
                            true,
                            i,
                            self.p.get_int(f"CAL_ACC{ai}_PRIO", -1),
                            armed
                        )
                    }
                    let gi = self._cal_index("GYRO", imu.gyro_device_id)
                    if gi >= 0 {
                        self._update_priority(
                            false,
                            i,
                            self.p.get_int(f"CAL_GYRO{gi}_PRIO", -1),
                            armed
                        )
                    }
                }
            }
            if not self._enabled(i) {
                self.acc_voter.set_priority(i, 0)
                self.gyr_voter.set_priority(i, 0)
                self.acc_ids[i] = 0
                self.gyr_ids[i] = 0
                for a in 0..3 {
                    self.acc_diff[3 * i + a] = 0.0
                    self.gyr_diff[3 * i + a] = 0.0
                }
            }
        }
    }

    pub fn run(self) -> void {
        let now = self.bus.now
        if self.control_sub.updated() {
            let m = self.control_sub.copy()
            if m is not null {
                let a: ArmedMsg = m
                self.armed = a.armed
            }
        }
        if not self.armed and self.deferred {
            self.deferred = false
            self._params_update()
        }
        if not self.armed and now - self.last_config > 500000 or self.last_config == 0 {
            var updated = false
            let names = [
                "sensor_baro",
                "differential_pressure",
                "sensor_gnss",
                "sensor_mag",
                "sensor_optical_flow",
            ]
            for i in 0..5 {
                let c = self.bus.group_count(names[i])
                if c != self.counts[i] {
                    self.counts[i] = c
                    updated = true
                }
            }
            let na = self.bus.group_count("sensor_accel")
            let ng = self.bus.group_count("sensor_gyro")
            if na != self.counts[5] or ng != self.counts[6] or updated {
                self.counts[5] = na
                self.counts[6] = ng
                self._params_update()
            }
            self._init_sensors()
            self._init_imus()
            self.last_config = now
        }
        self._poll()
        if self.combined.timestamp != self.prev_ts {
            let b = self.acc_best
            if self.last_accel_ts[b] != 0 {
                self.combined.accelerometer_timestamp_relative = self.last_accel_ts[b] -
                    self.combined.timestamp
            }
            self.bus.publish(self.combined_topic, self.combined.copy())
            self.prev_ts = self.combined.timestamp
        }
        self.schedule_delayed(10000)
    }

    fn _poll(self) -> void {
        let now = self.bus.now
        for i in 0..4 {
            if not self._enabled(i) and not (self.acc_adv[i] and self.gyr_adv[i]) { continue }
            let m = self.imu_subs[i].update()
            if m is null or not self._enabled(i) { continue }
            let imu: VehicleImuMsg = m
            let sm = self.imu_status_subs[i].update()
            var acc_err = 0
            var gyr_err = 0
            if sm is not null {
                let st: VehicleImuStatus = sm
                acc_err = st.accel_error_count
                gyr_err = st.gyro_error_count
            }
            self.acc_ids[i] = imu.accel_device_id
            self.gyr_ids[i] = imu.gyro_device_id
            var acc: list[f32] = zeros32(3)
            k.per_second(_vec32(imu.delta_velocity), imu.delta_velocity_dt, acc)
            var gyr: list[f32] = zeros32(3)
            k.per_second(_vec32(imu.delta_angle), imu.delta_angle_dt, gyr)
            let l = self.last[i]
            l.timestamp = imu.timestamp_sample
            l.accelerometer_m_s2 = _vec64(acc)
            l.accelerometer_integral_dt = imu.delta_velocity_dt
            l.accelerometer_clipping = imu.delta_velocity_clipping
            l.gyro_rad = _vec64(gyr)
            l.gyro_integral_dt = imu.delta_angle_dt
            l.gyro_clipping = imu.delta_angle_clipping
            l.accel_calibration_count = imu.accel_calibration_count
            l.gyro_calibration_count = imu.gyro_calibration_count
            self.last_accel_ts[i] = imu.timestamp_sample
            self.acc_voter.put(i, imu.timestamp, l.accelerometer_m_s2, acc_err, self.acc_prio[i])
            self.gyr_voter.put(i, imu.timestamp, l.gyro_rad, gyr_err, self.gyr_prio[i])
        }
        var ab = self.acc_best
        var gb = self.gyr_best
        if not self.param_update {
            ab = self.acc_voter.get_best(now)
            gb = self.gyr_voter.get_best(now)
            if self.p.get_int("SENS_IMU_MODE", 1) == 0 and
                (self.selection.timestamp != 0 or self.selection_sub.updated()) {
                let sm = self.selection_sub.update()
                if sm is not null {
                    let s: SensorSelection = sm
                    self.selection = s
                    for a in 0..12 {
                        self.acc_diff[a] = 0.0
                        self.gyr_diff[a] = 0.0
                    }
                }
                for i in 0..4 {
                    if self.acc_ids[i] != 0 and self.acc_ids[i] == self.selection.accel_device_id {
                        ab = i
                    }
                    if self.gyr_ids[i] != 0 and self.gyr_ids[i] == self.selection.gyro_device_id {
                        gb = i
                    }
                }
            } else {
                self._check_failover(true)
                self._check_failover(false)
            }
        }
        if ab >= 0 and
            ab < 4 and
            self.acc_ids[ab] != 0 and
            gb >= 0 and
            gb < 4 and
            self.gyr_ids[gb] != 0 {
            let c = self.combined
            c.timestamp = self.last[gb].timestamp
            c.accelerometer_m_s2 = self.last[ab].accelerometer_m_s2.copy()
            c.gyro_rad = self.last[gb].gyro_rad.copy()
            c.accelerometer_integral_dt = self.last[ab].accelerometer_integral_dt
            c.accelerometer_clipping = self.last[ab].accelerometer_clipping
            c.accel_calibration_count = self.last[ab].accel_calibration_count
            c.gyro_integral_dt = self.last[gb].gyro_integral_dt
            c.gyro_clipping = self.last[gb].gyro_clipping
            c.gyro_calibration_count = self.last[gb].gyro_calibration_count
            if ab != self.acc_best or self.selection.accel_device_id != self.acc_ids[ab] {
                self.acc_best = ab & 255
                self.selection.accel_device_id = self.acc_ids[ab]
                self.selection_changed = true
            }
            if self.gyr_best != gb or self.selection.gyro_device_id != self.gyr_ids[gb] {
                self.gyr_best = gb & 255
                self.selection.gyro_device_id = self.gyr_ids[gb]
                self.selection_changed = true
                for s in self.imu_subs { s.unregister() }
                for i in 0..4 {
                    let m = self.imu_subs[i].copy()
                    if m is not null {
                        let r: VehicleImuMsg = m
                        if r.gyro_device_id != 0 and r.gyro_device_id == self.gyr_ids[gb] {
                            let _g = self.imu_subs[i].register()
                        }
                    }
                }
            }
        }
        if self.p.get_int("SENS_IMU_MODE", 1) != 0 or self.selection.timestamp == 0 {
            if self.selection_changed {
                if self.selection.accel_device_id > 0 and self.selection.gyro_device_id > 0 {
                    self.selection.timestamp = now
                    let s = SensorSelection()
                    s.timestamp = now
                    s.accel_device_id = self.selection.accel_device_id
                    s.gyro_device_id = self.selection.gyro_device_id
                    self.bus.publish(self.selection_topic, s)
                    self.selection_changed = false
                }
                for a in 0..12 {
                    self.acc_diff[a] = 0.0
                    self.gyr_diff[a] = 0.0
                }
            }
        }
        let st = SensorsStatusImu()
        if self.acc_ids[0] != 0 and self._enabled(0) {
            var d: list[f32] = zeros32(3)
            for a in 0..3 { d[a] = self.acc_diff[a] }
            st.accel_inconsistency = k.inconsistency_one(d, _vec32(self.last[0].accelerometer_m_s2))
            for a in 0..3 { self.acc_diff[a] = d[a] }
            st.accel_healthy = self.acc_voter.state(0) == 0
            st.accel_priority = self.acc_voter.priority(0)
        }
        if self.gyr_ids[0] != 0 and self._enabled(0) {
            var d: list[f32] = zeros32(3)
            for a in 0..3 { d[a] = self.gyr_diff[a] }
            st.gyro_inconsistency = k.inconsistency_one(d, _vec32(self.last[0].gyro_rad))
            for a in 0..3 { self.gyr_diff[a] = d[a] }
            st.gyro_healthy = self.gyr_voter.state(0) == 0
            st.gyro_priority = self.gyr_voter.priority(0)
        }
        st.timestamp = now
        self.status = st
        self.bus.publish(self.status_topic, st)
        self.param_update = false
    }

    fn _check_failover(self, accel: bool) -> void {
        let v = if accel { self.acc_voter } else { self.gyr_voter }
        let last = if accel { self.acc_failover } else { self.gyr_failover }
        if last != v.toggle_count {
            if v.failover_state() != 0 {
                let fi = v.failover_index()
                if fi != -1 {
                    let pr = if accel { self.acc_prio } else { self.gyr_prio }
                    if pr[fi] > 0 { pr[fi] = 1 }
                }
            }
            if accel {
                self.acc_failover = v.toggle_count
            } else {
                self.gyr_failover = v.toggle_count
            }
        }
    }
}

#: The sensor front end: feed `hil_sensor` and `hil_gps` frames and the estimator/vehicle state in time order, then
#: read the outputs flagged as new.
pub class SensorFrontEnd {
    #: Rate-loop gyro sample (rad/s, FRD) from the FIFO path and its time (`sensor_gyro_fifo` times its scale).
    pub var gyro_fifo: list[float]
    pub var gyro_fifo_ts: int
    pub var gyro_fifo_dt: int
    #: `vehicle_angular_velocity`: filtered, calibrated, estimator bias removed; `rates_new` when published.
    pub var rates_new: bool
    pub var rates_ts: int
    pub var rates: list[float]
    pub var rates_derivative: list[float]
    #: `vehicle_acceleration` (bias removed, IMU_ACCEL_CUTOFF low-pass); `accel_filtered_new` when published.
    pub var accel_filtered_new: bool
    pub var accel_filtered_ts: int
    pub var accel_filtered: list[float]
    #: `sensor_combined`: angular rate and specific force over the integration interval.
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
    #: `vehicle_air_data` baro device id and calibration count (EKF2 resets its baro bias when either changes).
    pub var air_baro_device_id: int
    pub var air_calibration_count: int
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
    #: The uORB of the sensor modules (topics by name, for replay and logging).
    pub var bus: Bus
    #: When not null, the input events in sensref's tape format are appended here.
    pub var tape: list[str]?
    var sim: Sim
    var sensors: SensorsModule
    var vav: AngularVelocity
    var vacc: Acceleration
    var bias_topic: Topic
    var flags_topic: Topic
    var control_topic: Topic
    var status_topic: Topic
    var land_topic: Topic
    var armed: bool
    var in_air: bool
    var at_rest: bool
    var state_set: bool
    var flags_last: list[bool]
    var bias_last: list[float]
    var bias_last_ts: int
    var flags_sent: bool

    pub fn init(
        self,
        baro_rate_hz: float = 20.0,
        mag_rate_hz: float = 15.0,
        gps_delay_ms: int = 110,
        params: ParamStore? = null
    ) {
        let store = params ?? ParamStore()
        let p = Params(store)
        self.gyro_fifo = [0.0, 0.0, 0.0]
        self.gyro_fifo_ts = 0
        self.gyro_fifo_dt = 0
        self.rates_new = false
        self.rates_ts = 0
        self.rates = [0.0, 0.0, 0.0]
        self.rates_derivative = [0.0, 0.0, 0.0]
        self.accel_filtered_new = false
        self.accel_filtered_ts = 0
        self.accel_filtered = [0.0, 0.0, 0.0]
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
        self.gps_selection_count = 0
        self.gps_delay_us = gps_delay_ms * 1000
        self.qnh_pa = 101325.0
        self.air_baro_device_id = 0
        self.air_calibration_count = 0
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
        self.tape = null
        self.armed = false
        self.in_air = false
        self.at_rest = false
        self.state_set = false
        self.flags_last = [false, false, false]
        self.bias_last = [0.0] * 6
        self.bias_last_ts = -1
        self.flags_sent = false
        let bus = Bus()
        self.bus = bus
        bus.now = 1
        self.sim = Sim(bus)
        self.bias_topic = bus.advertise("estimator_sensor_bias", 0, 1)
        self.flags_topic = bus.advertise("estimator_status_flags", 0, 1)
        self.control_topic = bus.advertise("vehicle_control_mode", 0, 1)
        self.status_topic = bus.advertise("vehicle_status", 0, 1)
        self.land_topic = bus.advertise("vehicle_land_detected", 0, 1)
        self.vacc = Acceleration(bus, p)
        self.vav = AngularVelocity(bus, p)
        self.sensors = SensorsModule(bus, p)
        self.vacc.start()
        self.vav.start()
        self.sensors.start()
        self._drain()
    }

    #: Clear the new-data flags before the next frame.
    pub fn clear(self) -> void {
        self.imu_new = false
        self.baro_new = false
        self.mag_new = false
        self.gps_new = false
        self.rates_new = false
        self.accel_filtered_new = false
    }

    fn _drain(self) -> void {
        let bus = self.bus
        bus.drain()
        let published = bus.published
        bus.published = []
        for t in published {
            let m = t.data[if t.queue > 1 { (t.gen - 1) % t.queue } else { 0 }]
            if t.name == "sensor_combined" {
                let c: SensorCombined = m
                self.imu_new = true
                self.imu_ts = c.timestamp
                self.gyro_rad = c.gyro_rad
                self.gyro_dt = c.gyro_integral_dt
                self.accel = c.accelerometer_m_s2
                self.accel_dt = c.accelerometer_integral_dt
                self.accel_clipping = [
                    c.accelerometer_clipping & 1 != 0,
                    c.accelerometer_clipping & 2 != 0,
                    c.accelerometer_clipping & 4 != 0,
                ]
            } elif t.name == "vehicle_angular_velocity" {
                let a: AngularVelocityMsg = m
                self.rates_new = true
                self.rates_ts = a.timestamp_sample
                self.rates = a.xyz
                self.rates_derivative = a.xyz_derivative
            } elif t.name == "vehicle_acceleration" {
                let a: AccelerationMsg = m
                self.accel_filtered_new = true
                self.accel_filtered_ts = a.timestamp_sample
                self.accel_filtered = a.xyz
            } elif t.name == "vehicle_air_data" {
                let a: AirDataMsg = m
                self.baro_new = true
                self.baro_ts = a.timestamp_sample
                self.baro_alt = a.baro_alt_meter
                self.baro_pressure = a.baro_pressure_pa
                self.baro_temp = a.ambient_temperature
                self.air_baro_device_id = a.baro_device_id
                self.air_calibration_count = a.calibration_count
            } elif t.name == "vehicle_magnetometer" {
                let a: MagnetometerMsg = m
                self.mag_new = true
                self.mag_ts = a.timestamp_sample
                self.mag = a.magnetometer_ga
            } elif t.name == "vehicle_gnss" {
                let g: VehicleGnssMsg = m
                let r = g.receiver
                self.gps_new = true
                self.gps_ts = g.timestamp
                self.gps_ts_sample = g.timestamp_sample
                self.gps_lat = r.lat
                self.gps_lon = r.lon
                self.gps_alt = r.alt
                self.gps_vel = r.vel
                self.gps_eph = r.eph
                self.gps_epv = r.epv
                self.gps_sacc = r.sacc
                self.gps_fix = r.fix
                self.gps_nsats = r.sats
                self.gps_usable = g.usable
                self.gps_sacc_strict = g.failed_strict_checks & 32 == 0
                self.gps_strict_fail = g.failed_strict_checks
                self.gps_selection_count = g.selection_count
            } elif t.name == "sensor_accel" and t.instance == 0 {
                let a: SensorImu = m
                self.sensor_accel = [a.x, a.y, a.z]
                self.accel_device_id = a.device_id
                self.accel_timestamp = a.timestamp
            } elif t.name == "sensor_gyro" and t.instance == 0 {
                let a: SensorImu = m
                self.sensor_gyro = [a.x, a.y, a.z]
                self.gyro_device_id = a.device_id
                self.gyro_timestamp = a.timestamp
            } elif t.name == "sensor_gyro_fifo" and t.instance == 0 {
                let f: SensorFifo = m
                self.gyro_fifo = [
                    _r(f.scale * _f(f.raw[0])),
                    _r(f.scale * _f(f.raw[1])),
                    _r(f.scale * _f(f.raw[2])),
                ]
                self.gyro_fifo_dt = int(f.dt)
                self.gyro_fifo_ts = f.timestamp_sample
            } elif t.name == "sensor_mag" and t.instance == 0 {
                let a: SensorMag = m
                self.mag_device_id = a.device_id
                self.mag_timestamp = a.timestamp
            } elif t.name == "sensor_baro" and t.instance == 0 {
                let a: SensorBaro = m
                self.baro_device_id = a.device_id
                self.baro_timestamp = a.timestamp
            } elif t.name == "sensors_status_imu" {
                let s: SensorsStatusImu = m
                self.accel_inconsistency = s.accel_inconsistency
                self.gyro_inconsistency = s.gyro_inconsistency
                self.accel_healthy = s.accel_healthy
                self.gyro_healthy = s.gyro_healthy
            } elif t.name == "sensor_preflight_mag" {
                let s: PreflightMag = m
                self.mag_inconsistency_angle = s.mag_inconsistency_angle
            }
        }
    }

    #: Append an input event to the tape when recording.
    pub fn record(self, line: str) -> void {
        let t = self.tape
        if t is not null { t.push(line) }
    }

    #: Vehicle state from the commander and land detector (`vehicle_control_mode`, `vehicle_status`,
    #: `vehicle_land_detected`), published when it changes.
    pub fn set_vehicle_state(self, armed: bool, in_air: bool, at_rest: bool) -> void {
        let now = self.bus.now
        if not self.state_set or armed != self.armed { self.armed_state(now, armed) }
        if not self.state_set or in_air != self.in_air or at_rest != self.at_rest {
            self.land_state(now, not in_air, at_rest)
        }
        self.state_set = true
        self.armed = armed
        self.in_air = in_air
        self.at_rest = at_rest
    }

    #: Publish `vehicle_control_mode` and `vehicle_status` with the arming state at `t`.
    pub fn armed_state(self, t: int, armed: bool) -> void {
        if self.tape is not null { self.record(f"A {t} {if armed { 1 } else { 0 }}") }
        self.bus.set_clock(t)
        let now = self.bus.now
        self.bus.publish(self.control_topic, ArmedMsg(now, armed))
        self.bus.publish(self.status_topic, ArmedMsg(now, armed))
        self._drain()
    }

    #: Publish `vehicle_land_detected` at `t`.
    pub fn land_state(self, t: int, landed: bool, at_rest: bool) -> void {
        if self.tape is not null {
            self.record(f"L {t} {if landed { 1 } else { 0 }} {if at_rest { 1 } else { 0 }}")
        }
        self.bus.set_clock(t)
        self.bus.publish(self.land_topic, LandMsg(self.bus.now, landed, at_rest))
        self._drain()
    }

    #: EKF2's `estimator_sensor_bias` at time `t` (EKF2::PublishSensorBias decides when).
    pub fn estimator_bias(
        self,
        t: int,
        timestamp_sample: int,
        gyro_device_id: int,
        accel_device_id: int,
        gyro_bias: list[float],
        accel_bias: list[float],
        gyro_valid: bool,
        accel_valid: bool
    ) -> void {
        let gv = if gyro_valid { 1 } else { 0 }
        let av = if accel_valid { 1 } else { 0 }
        if self.tape is not null {
            self.record(
                f"B {t} {timestamp_sample} {gyro_device_id} {accel_device_id} {_fmt(gyro_bias[0])} {_fmt(gyro_bias[1])} {_fmt(gyro_bias[2])} {_fmt(accel_bias[0])} {_fmt(accel_bias[1])} {_fmt(accel_bias[2])} {gv} {av}"
            )
        }
        self.bus.set_clock(t)
        let b = EstimatorSensorBias()
        b.timestamp = t
        b.timestamp_sample = timestamp_sample
        b.gyro_device_id = gyro_device_id
        b.accel_device_id = accel_device_id
        b.gyro_bias = [_r(gyro_bias[0]), _r(gyro_bias[1]), _r(gyro_bias[2])]
        b.accel_bias = [_r(accel_bias[0]), _r(accel_bias[1]), _r(accel_bias[2])]
        b.gyro_bias_valid = gyro_valid
        b.accel_bias_valid = accel_valid
        self.bus.publish(self.bias_topic, b)
        self._drain()
    }

    #: Publish the `estimator_status_flags` bits VehicleAirData reads.
    pub fn estimator_flags(self, t: int, in_air: bool, gps_hgt: bool, baro_fault: bool) -> void {
        self.flags_sent = true
        self.flags_last = [in_air, gps_hgt, baro_fault]
        if self.tape is not null {
            self.record(
                f"F {t} {if in_air { 1 } else { 0 }} {if gps_hgt { 1 } else { 0 }} {if baro_fault { 1 } else { 0 }}"
            )
        }
        self.bus.set_clock(t)
        let f = EstimatorStatusFlags()
        f.timestamp = t
        f.cs_in_air = in_air
        f.cs_gps_hgt = gps_hgt
        f.cs_baro_fault = baro_fault
        self.bus.publish(self.flags_topic, f)
        self._drain()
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
        let a = [_r(acc[0]), _r(acc[1]), _r(acc[2])]
        let g = [_r(gyr[0]), _r(gyr[1]), _r(gyr[2])]
        let m = [_r(mag[0]), _r(mag[1]), _r(mag[2])]
        let p = _r(abs_pressure)
        let tc = _r(temperature)
        if self.tape is not null {
            self.record(
                f"S {t} {fields} {_fmt(a[0])} {_fmt(a[1])} {_fmt(a[2])} {_fmt(g[0])} {_fmt(g[1])} {_fmt(g[2])} {_fmt(m[0])} {_fmt(m[1])} {_fmt(m[2])} {_fmt(p)} {_fmt(tc)}"
            )
        }
        self.bus.set_clock(t)
        self.sim.update_sensors(self.bus.now, fields, a, g, m, p, tc)
        self._drain()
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
        if self.tape is not null {
            self.record(
                f"G {t} {lat_e7} {lon_e7} {alt_mm} {eph_cm} {epv_cm} {vn_cm} {ve_cm} {vd_cm} {fix} {sats}"
            )
        }
        self.bus.set_clock(t)
        self.sim.hil_gps(
            lat_e7,
            lon_e7,
            alt_mm,
            eph_cm & 0xFFFF,
            epv_cm & 0xFFFF,
            vn_cm,
            ve_cm,
            vd_cm,
            fix,
            sats
        )
        self._drain()
    }

    #: Clipping flags of the last `sensor_combined`.
    pub fn take_clipping(self) -> list[bool] { return self.accel_clipping }

    #: Apply the failures published on `topic` in simulator_mavlink and the sensor drivers.
    pub fn attach_failure_injection(
        self,
        topic: FailureInjectionTopic,
        params: ParamStore
    ) -> void {
        self.sim.attach_failure_injection(topic, params)
    }

    #: simulator_mavlink's `updateFailureConfig` (each control output, before the controls go out).
    pub fn update_failure_config(self) -> void { self.sim.update_failure_config() }
}

fn _fmt(x: float) -> str {
    if not ie.finite(x) {
        if x != x { return "nan" }
        return if x > 0.0 { "inf" } else { "-inf" }
    }
    return f"{x}"
}
