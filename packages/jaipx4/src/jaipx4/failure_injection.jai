#: PX4's failure injection: `failure_injection_manager` (FailureTable, FailureStrings, MAV_CMD_INJECT_FAILURE acks and
#: announcements) and the `failure_injection::` consumer helpers (`lib/failure_injection`) applied where data is produced.
import std.math as math
from std.linalg import round32
from std.random import Random
import .ieee as ie
from .paramstore import ParamStore
from .topics import VehicleCommand
from .sensor_msgs import SensorGnss, SensorFifo, SensorMag, SensorBaro

pub const MAX_FAILURES: int = 4

pub const FAILURE_UNIT_SENSOR_GYRO: int = 0
pub const FAILURE_UNIT_SENSOR_ACCEL: int = 1
pub const FAILURE_UNIT_SENSOR_MAG: int = 2
pub const FAILURE_UNIT_SENSOR_BARO: int = 3
pub const FAILURE_UNIT_SENSOR_GPS: int = 4
pub const FAILURE_UNIT_SENSOR_OPTICAL_FLOW: int = 5
pub const FAILURE_UNIT_SENSOR_VIO: int = 6
pub const FAILURE_UNIT_SENSOR_DISTANCE_SENSOR: int = 7
pub const FAILURE_UNIT_SENSOR_AIRSPEED: int = 8
pub const FAILURE_UNIT_SYSTEM_BATTERY: int = 100
pub const FAILURE_UNIT_SYSTEM_MOTOR: int = 101
pub const FAILURE_UNIT_SYSTEM_SERVO: int = 102
pub const FAILURE_UNIT_SYSTEM_AVOIDANCE: int = 103
pub const FAILURE_UNIT_SYSTEM_RC_SIGNAL: int = 104
pub const FAILURE_UNIT_SYSTEM_MAVLINK_SIGNAL: int = 105
pub const FAILURE_UNIT_SYSTEM_ESC: int = 106
pub const FAILURE_UNIT_SYSTEM_TRAFFIC_AVOIDANCE: int = 107
pub const FAILURE_UNIT_DATALINK_LTE: int = 150
pub const FAILURE_UNIT_DATALINK_WIFI: int = 151
pub const FAILURE_UNIT_DATALINK_TELEM_RADIO: int = 152
pub const FAILURE_UNIT_BUS_CAN: int = 200
pub const FAILURE_UNIT_BUS_I2C: int = 201

#: Failure types, also the `Mode` values.
pub const FAILURE_TYPE_OK: int = 0
pub const FAILURE_TYPE_OFF: int = 1
pub const FAILURE_TYPE_STUCK: int = 2
pub const FAILURE_TYPE_GARBAGE: int = 3
pub const FAILURE_TYPE_WRONG: int = 4
pub const FAILURE_TYPE_SLOW: int = 5
pub const FAILURE_TYPE_DELAYED: int = 6
pub const FAILURE_TYPE_INTERMITTENT: int = 7
pub const FAILURE_TYPE_DRIFT: int = 8

pub const ACK_ACCEPTED: int = 0
pub const ACK_UNSUPPORTED: int = 1
pub const ACK_REJECTED: int = 2

pub const VEHICLE_CMD_INJECT_FAILURE: int = 420
const RESULT_ACCEPTED: int = 0
const RESULT_TEMPORARILY_REJECTED: int = 1
const RESULT_UNSUPPORTED: int = 3
const SEV_WARNING: int = 4

pub const ACTUATOR_FUNCTION_MOTOR1: int = 101
pub const ACTUATOR_FUNCTION_MOTOR_MAX: int = 112
pub const CONNECTED_ESC_MAX: int = 12

#: `failure_injection` (timestamp left to the publisher).
pub class FailureInjectionMsg {
    pub var timestamp: int
    pub var count: int
    pub var unit: list[int]
    pub var instance_mask: list[int]
    pub var failure_type: list[int]

    pub fn init(self) {
        self.timestamp = 0
        self.count = 0
        self.unit = [0, 0, 0, 0]
        self.instance_mask = [0, 0, 0, 0]
        self.failure_type = [0, 0, 0, 0]
    }
}

#: The `failure_injection` topic: the last message and a generation that advances with each publish.
pub class FailureInjectionTopic {
    pub var msg: FailureInjectionMsg
    pub var generation: int

    pub fn init(self) {
        self.msg = FailureInjectionMsg()
        self.generation = 0
    }

    pub fn publish(self, msg: FailureInjectionMsg) -> void {
        self.msg = msg
        self.generation += 1
    }
}

#: `FailureTable::isSupported`: the (unit, type) capability catalogue.
pub fn is_supported(unit: int, t: int) -> bool {
    let ok_off = t == FAILURE_TYPE_OK or t == FAILURE_TYPE_OFF
    if unit == FAILURE_UNIT_SENSOR_GYRO or unit == FAILURE_UNIT_SENSOR_ACCEL {
        return ok_off or
            t == FAILURE_TYPE_STUCK or
            t == FAILURE_TYPE_WRONG or
            t == FAILURE_TYPE_GARBAGE or
            t == FAILURE_TYPE_DRIFT
    }
    if unit == FAILURE_UNIT_SENSOR_MAG or
        unit == FAILURE_UNIT_SENSOR_BARO or
        unit == FAILURE_UNIT_SENSOR_DISTANCE_SENSOR or
        unit == FAILURE_UNIT_SENSOR_VIO {
        return ok_off or t == FAILURE_TYPE_STUCK
    }
    if unit == FAILURE_UNIT_SENSOR_GPS or unit == FAILURE_UNIT_SENSOR_AIRSPEED {
        return ok_off or t == FAILURE_TYPE_STUCK or t == FAILURE_TYPE_WRONG
    }
    if unit == FAILURE_UNIT_SYSTEM_TRAFFIC_AVOIDANCE or unit == FAILURE_UNIT_BUS_CAN {
        return ok_off
    }
    if unit == FAILURE_UNIT_SYSTEM_MOTOR {
        return ok_off or t == FAILURE_TYPE_WRONG or t == FAILURE_TYPE_STUCK
    }
    if unit == FAILURE_UNIT_SYSTEM_ESC or unit == FAILURE_UNIT_SYSTEM_BATTERY {
        return ok_off or t == FAILURE_TYPE_WRONG
    }
    return false
}

#: `FailureTable::instanceToMask`: 0 is all instances, 1..16 its bit, above 16 nothing.
pub fn instance_to_mask(instance: int) -> int {
    if instance == 0 { return 0xFFFF }
    if instance > 16 { return 0 }
    return 1 << instance - 1
}

#: `FailureTable`: the active failures, one entry per (unit, type) with an instance mask, at most MAX_FAILURES.
pub class FailureTable {
    var units: list[int]
    var masks: list[int]
    var types: list[int]
    var n: int
    var changed_flag: bool

    pub fn init(self) {
        self.units = [0, 0, 0, 0]
        self.masks = [0, 0, 0, 0]
        self.types = [0, 0, 0, 0]
        self.n = 0
        self.changed_flag = false
    }

    #: True if the table changed since the last `clear_changed`.
    pub fn changed(self) -> bool { return self.changed_flag }

    pub fn clear_changed(self) -> void { self.changed_flag = false }

    pub fn count(self) -> int { return self.n }

    fn _find(self, unit: int, t: int) -> int {
        for i in 0..self.n {
            if self.units[i] == unit and self.types[i] == t { return i }
        }
        return -1
    }

    fn _clear_instances(self, unit: int, mask: int, keep_type: int) -> void {
        for i in 0..self.n {
            if self.units[i] == unit and self.types[i] != keep_type and self.masks[i] & mask != 0 {
                self.masks[i] = self.masks[i] & ~mask & 0xFFFF
                self.changed_flag = true
            }
        }
        self._compact()
    }

    fn _compact(self) -> void {
        var w = 0
        for r in 0..self.n {
            if self.masks[r] != 0 {
                self.units[w] = self.units[r]
                self.masks[w] = self.masks[r]
                self.types[w] = self.types[r]
                w += 1
            }
        }
        self.n = w
        for i in w..MAX_FAILURES {
            self.units[i] = 0
            self.masks[i] = 0
            self.types[i] = 0
        }
    }

    #: A request addressed by one 1-based instance (0 for all).
    pub fn inject(self, unit: int, t: int, instance: int) -> int {
        return self.inject_mask(unit, t, instance_to_mask(instance))
    }

    #: A request addressed by an instance bitmask (bit i is instance i+1); returns ACK_*.
    pub fn inject_mask(self, unit: int, t: int, mask: int) -> int {
        if not is_supported(unit, t) { return ACK_UNSUPPORTED }
        if mask == 0 { return ACK_ACCEPTED }
        let su = self.units.copy()
        let sm = self.masks.copy()
        let st = self.types.copy()
        let sn = self.n
        let sc = self.changed_flag
        if t == FAILURE_TYPE_OK {
            self._clear_instances(unit, mask, 0xFF)
            return ACK_ACCEPTED
        }
        self._clear_instances(unit, mask, t)
        var idx = self._find(unit, t)
        if idx < 0 {
            if self.n >= MAX_FAILURES {
                self.units = su
                self.masks = sm
                self.types = st
                self.n = sn
                self.changed_flag = sc
                return ACK_REJECTED
            }
            idx = self.n
            self.n += 1
            self.units[idx] = unit
            self.types[idx] = t
            self.masks[idx] = 0
            self.changed_flag = true
        }
        if self.masks[idx] & mask != mask {
            self.masks[idx] = self.masks[idx] | mask
            self.changed_flag = true
        }
        return ACK_ACCEPTED
    }

    #: The table as a `failure_injection` message.
    pub fn fill(self) -> FailureInjectionMsg {
        let m = FailureInjectionMsg()
        m.count = self.n
        for i in 0..self.n {
            m.unit[i] = self.units[i]
            m.instance_mask[i] = self.masks[i]
            m.failure_type[i] = self.types[i]
        }
        return m
    }
}

let _UNIT_NAMES: dict[int, str] = {
    FAILURE_UNIT_SENSOR_GYRO: "gyro",
    FAILURE_UNIT_SENSOR_ACCEL: "accel",
    FAILURE_UNIT_SENSOR_MAG: "mag",
    FAILURE_UNIT_SENSOR_BARO: "baro",
    FAILURE_UNIT_SENSOR_GPS: "gps",
    FAILURE_UNIT_SENSOR_OPTICAL_FLOW: "optical_flow",
    FAILURE_UNIT_SENSOR_VIO: "vio",
    FAILURE_UNIT_SENSOR_DISTANCE_SENSOR: "distance_sensor",
    FAILURE_UNIT_SENSOR_AIRSPEED: "airspeed",
    FAILURE_UNIT_SYSTEM_BATTERY: "battery",
    FAILURE_UNIT_SYSTEM_MOTOR: "motor",
    FAILURE_UNIT_SYSTEM_SERVO: "servo",
    FAILURE_UNIT_SYSTEM_AVOIDANCE: "avoidance",
    FAILURE_UNIT_SYSTEM_RC_SIGNAL: "rc_signal",
    FAILURE_UNIT_SYSTEM_MAVLINK_SIGNAL: "mavlink_signal",
    FAILURE_UNIT_SYSTEM_ESC: "esc",
    FAILURE_UNIT_SYSTEM_TRAFFIC_AVOIDANCE: "traffic",
    FAILURE_UNIT_DATALINK_LTE: "lte",
    FAILURE_UNIT_DATALINK_WIFI: "wifi",
    FAILURE_UNIT_DATALINK_TELEM_RADIO: "telem_radio",
    FAILURE_UNIT_BUS_CAN: "can",
    FAILURE_UNIT_BUS_I2C: "i2c",
}

let _TYPE_NAMES: list[str] = [
    "ok",
    "off",
    "stuck",
    "garbage",
    "wrong",
    "slow",
    "delayed",
    "intermittent",
    "drift",
]

#: The `failure` console command's name of a unit, "unknown" if unmapped.
pub fn unit_name(unit: int) -> str { return _UNIT_NAMES.get(unit) ?? "unknown" }

#: The name of a failure type, "unknown" if unmapped.
pub fn type_name(t: int) -> str {
    return if t >= 0 and t < _TYPE_NAMES.len() { _TYPE_NAMES[t] } else { "unknown" }
}

#: `instancePhrase` into a `size`-byte buffer: "all instances", "no instances" or "instances 1,2,4".
pub fn instance_phrase(mask: int, size: int = 64) -> str {
    if size <= 0 { return "" }
    var text = ""
    if mask == 0 {
        text = "no instances"
    } elif mask == 0xFFFF {
        text = "all instances"
    } else {
        text = "instances "
        var first = true
        for bit in 0..16 {
            if text.len() >= size { break }
            if mask & 1 << bit != 0 {
                text = text + (if first { f"{bit + 1}" } else { f",{bit + 1}" })
                first = false
            }
        }
    }
    return if text.len() > size - 1 { text.slice(0, size - 1) } else { text }
}

#: `failure_injection::Config`: the cached failure configuration a consumer looks its (unit, instance) up in.
pub class Config {
    var topic: FailureInjectionTopic?
    var seen: int
    var n: int
    var units: list[int]
    var masks: list[int]
    var types: list[int]

    pub fn init(self, topic: FailureInjectionTopic? = null) {
        self.topic = topic
        self.seen = 0
        self.n = 0
        self.units = [0, 0, 0, 0]
        self.masks = [0, 0, 0, 0]
        self.types = [0, 0, 0, 0]
    }

    #: Take a new `failure_injection` message if one was published; true when one was.
    pub fn update(self) -> bool {
        let t = self.topic
        if t is null { return false }
        if t.generation == self.seen { return false }
        self.seen = t.generation
        self.set(t.msg)
        return true
    }

    #: Cache a message directly.
    pub fn set(self, cfg: FailureInjectionMsg) -> void {
        self.n = if cfg.count <= MAX_FAILURES { cfg.count } else { MAX_FAILURES }
        for i in 0..self.n {
            self.units[i] = cfg.unit[i]
            self.masks[i] = cfg.instance_mask[i]
            self.types[i] = cfg.failure_type[i]
        }
    }

    #: The active mode (FAILURE_TYPE_*) of a 1-based instance of `unit` (0 matches any), FAILURE_TYPE_OK if none.
    pub fn mode(self, unit: int, instance: int) -> int {
        for i in 0..self.n {
            if self.units[i] != unit { continue }
            if instance == 0 or instance <= 16 and self.masks[i] & 1 << instance - 1 != 0 {
                return self.types[i]
            }
        }
        return FAILURE_TYPE_OK
    }

    pub fn any_active(self) -> bool { return self.n > 0 }
}

#: The last good sample of one consumer, replayed by Stuck.
pub class Stuck {
    pub var valid: bool
    pub var value: any

    pub fn init(self) {
        self.valid = false
        self.value = null
    }
}

#: The generic Ok/Off/Stuck processor: null when the message must be suppressed (Off), else the message to publish
#: (for Stuck a `clone` of the last good sample with the live timestamps; `timestamp_sample` too when `has_sample`).
pub fn process(
    mode: int,
    msg: any,
    stuck: Stuck,
    clone: fn(any) -> any,
    has_sample: bool = true
) -> any {
    if mode == FAILURE_TYPE_OFF { return null }
    if mode == FAILURE_TYPE_STUCK {
        if stuck.valid {
            let r = clone(stuck.value)
            r.timestamp = msg.timestamp
            if has_sample { r.timestamp_sample = msg.timestamp_sample }
            return r
        }
        return msg
    }
    stuck.value = msg
    stuck.valid = true
    return msg
}

#: The message-less processor: false if the signal is suppressed (Off).
pub fn process_signal(mode: int) -> bool { return mode != FAILURE_TYPE_OFF }

#: `process(config, unit, uorb_instance)`: the 0-based uORB instance looked up as failure instance + 1.
pub fn process_instance(config: Config, unit: int, uorb_instance: int) -> bool {
    return process_signal(config.mode(unit, uorb_instance + 1))
}

pub fn clone_gnss(m: any) -> any {
    let s: SensorGnss = m
    let r = SensorGnss()
    r.timestamp = s.timestamp
    r.timestamp_sample = s.timestamp_sample
    r.device_id = s.device_id
    r.lat = s.lat
    r.lon = s.lon
    r.alt = s.alt
    r.eph = s.eph
    r.epv = s.epv
    r.hdop = s.hdop
    r.vdop = s.vdop
    r.vel = s.vel.copy()
    r.sacc = s.sacc
    r.vel_ned_valid = s.vel_ned_valid
    r.fix = s.fix
    r.sats = s.sats
    r.jamming_state = s.jamming_state
    return r
}

pub fn clone_fifo(m: any) -> any {
    let s: SensorFifo = m
    let r = SensorFifo()
    r.timestamp = s.timestamp
    r.timestamp_sample = s.timestamp_sample
    r.device_id = s.device_id
    r.is_external = s.is_external
    r.dt = s.dt
    r.scale = s.scale
    r.samples = s.samples
    r.raw = s.raw.copy()
    return r
}

pub fn clone_mag(m: any) -> any {
    let s: SensorMag = m
    let r = SensorMag()
    r.timestamp = s.timestamp
    r.timestamp_sample = s.timestamp_sample
    r.device_id = s.device_id
    r.is_external = s.is_external
    r.x = s.x
    r.y = s.y
    r.z = s.z
    r.temperature = s.temperature
    r.error_count = s.error_count
    return r
}

pub fn clone_baro(m: any) -> any {
    let s: SensorBaro = m
    let r = SensorBaro()
    r.timestamp = s.timestamp
    r.timestamp_sample = s.timestamp_sample
    r.device_id = s.device_id
    r.is_external = s.is_external
    r.pressure = s.pressure
    r.temperature = s.temperature
    r.error_count = s.error_count
    return r
}

fn _param_int(p: ParamStore?, name: str, fallback: int) -> int {
    if p is null { return fallback }
    if not p.has(name) { return fallback }
    return p.get_int(name)
}

fn _param(p: ParamStore?, name: str, fallback: float) -> float {
    if p is null { return fallback }
    if not p.has(name) { return fallback }
    return p.get(name)
}

#: `process_gnss`: Off and Stuck as `process`; Wrong reports SYS_FAIL_GPS_WRG's fix type and, unless 0,
#: SYS_FAIL_GPS_JAM's jamming state with the position untouched. Null when suppressed.
pub fn process_gnss(
    config: Config,
    uorb_instance: int,
    gnss: SensorGnss,
    stuck: Stuck,
    p: ParamStore?
) -> SensorGnss? {
    let mode = config.mode(FAILURE_UNIT_SENSOR_GPS, uorb_instance + 1)
    let r = process(mode, gnss, stuck, clone_gnss)
    if r is null { return null }
    var out: SensorGnss = r
    if mode == FAILURE_TYPE_WRONG {
        out = clone_gnss(out)
        out.fix = _param_int(p, "SYS_FAIL_GPS_WRG", 2) & 0xFF
        let jam = _param_int(p, "SYS_FAIL_GPS_JAM", 0)
        if jam != 0 { out.jamming_state = jam & 0xFF }
    }
    return out
}

#: `differential_pressure` (the fields the airspeed failures touch).
pub class DifferentialPressure {
    pub var timestamp: int
    pub var timestamp_sample: int
    pub var differential_pressure_pa: float

    pub fn init(self, timestamp: int = 0, pa: float = 0.0) {
        self.timestamp = timestamp
        self.timestamp_sample = timestamp
        self.differential_pressure_pa = pa
    }
}

fn _clone_dp(m: any) -> any {
    let s: DifferentialPressure = m
    let r = DifferentialPressure(s.timestamp, s.differential_pressure_pa)
    r.timestamp_sample = s.timestamp_sample
    return r
}

#: Per-consumer airspeed failure state.
pub class AirspeedState {
    pub var stuck: Stuck
    pub var blocked_timestamp: int

    pub fn init(self) {
        self.stuck = Stuck()
        self.blocked_timestamp = 0
    }
}

#: `process_airspeed`: Off and Stuck as `process`; Wrong ramps the pressure down over 30 s to 30 % (pitot blockage).
pub fn process_airspeed(
    config: Config,
    uorb_instance: int,
    dp: DifferentialPressure,
    state: AirspeedState
) -> DifferentialPressure? {
    let mode = config.mode(FAILURE_UNIT_SENSOR_AIRSPEED, uorb_instance + 1)
    if mode != FAILURE_TYPE_WRONG { state.blocked_timestamp = 0 }
    let r = process(mode, dp, state.stuck, _clone_dp)
    if r is null { return null }
    var out: DifferentialPressure = r
    if mode == FAILURE_TYPE_WRONG {
        if state.blocked_timestamp == 0 { state.blocked_timestamp = out.timestamp }
        out = _clone_dp(out)
        let ramp = round32(round32(float(out.timestamp - state.blocked_timestamp)) / 30000000.0)
        let scale = max(round32(1.0 - round32(0.7)), min(1.0, round32(1.0 - ramp)))
        out.differential_pressure_pa = round32(out.differential_pressure_pa * scale)
    }
    return out
}

#: One `esc_report`.
pub class EscReport {
    pub var timestamp: int
    pub var actuator_function: int
    pub var esc_voltage: float
    pub var esc_current: float
    pub var esc_rpm: int
    pub var esc_temperature: float
    pub var esc_errorcount: int

    pub fn init(self) {
        self.timestamp = 0
        self.actuator_function = 0
        self.esc_voltage = 0.0
        self.esc_current = 0.0
        self.esc_rpm = 0
        self.esc_temperature = 0.0
        self.esc_errorcount = 0
    }

    pub fn copy(self) -> EscReport {
        let r = EscReport()
        r.timestamp = self.timestamp
        r.actuator_function = self.actuator_function
        r.esc_voltage = self.esc_voltage
        r.esc_current = self.esc_current
        r.esc_rpm = self.esc_rpm
        r.esc_temperature = self.esc_temperature
        r.esc_errorcount = self.esc_errorcount
        return r
    }
}

#: `esc_status`.
pub class EscStatus {
    pub var timestamp: int
    pub var esc_count: int
    pub var esc_online_flags: int
    pub var esc_armed_flags: int
    pub var esc: list[EscReport]

    pub fn init(self) {
        self.timestamp = 0
        self.esc_count = 0
        self.esc_online_flags = 0
        self.esc_armed_flags = 0
        self.esc = [EscReport() for _i in 0..CONNECTED_ESC_MAX]
    }
}

#: `process_esc`: a copy of `status` with the ESC failures applied per actuator function (Off: offline, unarmed,
#: zeroed telemetry; Wrong: voltage and current x0.1, rpm x10).
pub fn process_esc(config: Config, status: EscStatus) -> EscStatus {
    let r = EscStatus()
    r.timestamp = status.timestamp
    r.esc_count = status.esc_count
    r.esc_online_flags = status.esc_online_flags
    r.esc_armed_flags = status.esc_armed_flags
    r.esc = [e.copy() for e in status.esc]
    for i in 0..min(r.esc_count, CONNECTED_ESC_MAX) {
        let function = r.esc[i].actuator_function
        if function < ACTUATOR_FUNCTION_MOTOR1 or function > ACTUATOR_FUNCTION_MOTOR_MAX {
            continue
        }
        let mode = config.mode(FAILURE_UNIT_SYSTEM_ESC, function - ACTUATOR_FUNCTION_MOTOR1 + 1)
        if mode == FAILURE_TYPE_OFF {
            r.esc_online_flags = r.esc_online_flags & ~(1 << i) & 0xFFFF
            r.esc_armed_flags = r.esc_armed_flags & ~(1 << i) & 0xFFFF
            let e = EscReport()
            e.actuator_function = function
            r.esc[i] = e
        } elif mode == FAILURE_TYPE_WRONG {
            let e = r.esc[i]
            e.esc_voltage = round32(e.esc_voltage * round32(0.1))
            e.esc_current = round32(e.esc_current * round32(0.1))
            e.esc_rpm = e.esc_rpm * 10
        }
    }
    return r
}

#: `process_motor`: (stop_mask, failure_mask) of injected motor failures: Wrong stops outputs undetected, Off is a
#: detected failure removed from the allocation.
pub fn process_motor(config: Config) -> tuple[int, int] {
    var stop = 0
    var failed = 0
    for i in 0..CONNECTED_ESC_MAX {
        let mode = config.mode(FAILURE_UNIT_SYSTEM_MOTOR, i + 1)
        if mode == FAILURE_TYPE_OFF {
            failed = failed | 1 << i
        } elif mode == FAILURE_TYPE_WRONG {
            stop = stop | 1 << i
        }
    }
    return (stop, failed)
}

#: `process_battery` on an object with `remaining` and `warning`: false when the publication is suppressed (Off);
#: Wrong reports SYS_FAIL_BAT_LVL's warning with the charge 0.01 below its threshold.
pub fn process_battery(config: Config, instance: int, status: any, p: ParamStore?) -> bool {
    let mode = config.mode(FAILURE_UNIT_SYSTEM_BATTERY, instance)
    if mode == FAILURE_TYPE_OFF { return false }
    if mode != FAILURE_TYPE_WRONG { return true }
    var level = _param_int(p, "SYS_FAIL_BAT_LVL", 2)
    var name = "BAT_CRIT_THR"
    if level == 1 {
        name = "BAT_LOW_THR"
    } elif level == 3 {
        name = "BAT_EMERGEN_THR"
    } else {
        level = 2
    }
    status.warning = level
    let threshold = _param(p, name, 0.0)
    let margin = round32(0.01)
    status.remaining = if threshold > margin { round32(threshold - margin) } else { 0.0 }
    return true
}

#: Per-(consumer, instance) IMU failure state: the Stuck sample and the drift onset.
pub class ImuFailureState {
    pub var stuck: Stuck
    pub var drift_start: int
    pub var rng: Random

    pub fn init(self) {
        self.stuck = Stuck()
        self.drift_start = 0
        self.rng = Random()
    }
}

#: `imu_offset`: the per-axis offset of an IMU failure mode (Wrong bias, Garbage uniform noise, Drift growing bias),
#: zero otherwise; latches or resets `state.drift_start`.
pub fn imu_offset(
    mode: int,
    unit: int,
    now: int,
    state: ImuFailureState,
    p: ParamStore?
) -> list[float] {
    let gyro = unit == FAILURE_UNIT_SENSOR_GYRO
    if mode != FAILURE_TYPE_DRIFT { state.drift_start = 0 }
    if mode == FAILURE_TYPE_WRONG {
        let b = round32(_param(p, if gyro { "SYS_FAIL_G_BIAS" } else { "SYS_FAIL_A_BIAS" }, 0.0))
        return [b, b, b]
    }
    if mode == FAILURE_TYPE_GARBAGE {
        let a = round32(_param(p, if gyro { "SYS_FAIL_G_NOISE" } else { "SYS_FAIL_A_NOISE" }, 0.0))
        var o: list[float] = [0.0, 0.0, 0.0]
        for k in 0..3 { o[k] = round32(a * round32(2.0 * state.rng.next_float() - 1.0)) }
        return o
    }
    if mode == FAILURE_TYPE_DRIFT {
        let rate = round32(_param(p, if gyro {
            "SYS_FAIL_G_DRIFT"
        } else {
            "SYS_FAIL_A_DRIFT"
        }, 0.0))
        if state.drift_start == 0 { state.drift_start = now }
        let m = round32(rate * round32(round32(float(now - state.drift_start)) * round32(1e-6)))
        return [m, m, m]
    }
    return [0.0, 0.0, 0.0]
}

fn _roundf(x: float) -> float {
    let t = if x < 0.0 { math.ceil(x) } else { math.floor(x) }
    let d = x - t
    if d >= 0.5 { return t + 1.0 }
    if d <= -0.5 { return t - 1.0 }
    return t
}

#: `add_imu_offset` on a FIFO message (raw int16 samples, offset converted with the message scale), in place.
pub fn add_fifo_offset(msg: SensorFifo, offset: list[float]) -> void {
    if not (offset[0] != 0.0 or offset[1] != 0.0 or offset[2] != 0.0) { return }
    var raw: list[int] = [0, 0, 0]
    for k in 0..3 {
        let o = round32(offset[k] / msg.scale)
        let v = _roundf(round32(float(msg.raw[k]) + o))
        raw[k] = int(max(-32768.0, min(32767.0, v)))
    }
    msg.raw = raw
}

#: `process_imu` on a gyro or accel FIFO message: Off and Stuck as `process` (the cache keeps the uncorrupted
#: sample), then the Wrong/Garbage/Drift offset. Null when suppressed.
pub fn process_imu_fifo(
    config: Config,
    unit: int,
    uorb_instance: int,
    msg: SensorFifo,
    state: ImuFailureState,
    p: ParamStore?
) -> SensorFifo? {
    let mode = config.mode(unit, uorb_instance + 1)
    let offset = imu_offset(mode, unit, msg.timestamp, state, p)
    let r = process(mode, msg, state.stuck, clone_fifo)
    if r is null { return null }
    var out: SensorFifo = r
    if offset[0] != 0.0 or offset[1] != 0.0 or offset[2] != 0.0 {
        out = clone_fifo(out)
        add_fifo_offset(out, offset)
    }
    return out
}

fn _lround(x: float) -> int {
    if not ie.finite(x) { return 0 }
    return int(_roundf(x))
}

#: `FailureInjectionManager`: the one consumer of VEHICLE_CMD_INJECT_FAILURE. Keeps the FailureTable, answers each
#: command (acks as (command, result)), announces applied changes and republishes `failure_injection` only when the
#: table changed. Started only when SYS_FAILURE_EN is set, as PX4's rcS does.
pub class FailureInjectionManager {
    pub var table: FailureTable
    pub var topic: FailureInjectionTopic
    pub var acks: list[tuple[int, int]]
    pub var messages: list[tuple[int, str]]
    var p: ParamStore
    var rc_active: bool
    var rc_unit: int
    var rc_mask: int

    pub fn init(self, p: ParamStore, topic: FailureInjectionTopic) {
        self.p = p
        self.topic = topic
        self.table = FailureTable()
        self.acks = []
        self.messages = []
        self.rc_active = false
        self.rc_unit = 0
        self.rc_mask = 0
    }

    #: `Run`: the queued vehicle commands, the RC trigger (`aux` null without a new manual_control_setpoint),
    #: then a publish if the table changed.
    pub fn run(
        self,
        now: int,
        commands: list[VehicleCommand],
        aux: list[float]? = null,
        aux_valid: bool = false
    ) -> void {
        for c in commands {
            if c.command == VEHICLE_CMD_INJECT_FAILURE { self._handle(c) }
        }
        if aux is not null { self._rc(aux, aux_valid) }
        if self.table.changed() {
            let m = self.table.fill()
            m.timestamp = now
            self.topic.publish(m)
            self.table.clear_changed()
        }
    }

    fn _rc(self, aux: list[float], valid: bool) -> void {
        let src = self.p.get_int("SYS_FAIL_RC_SRC")
        if src == 0 { return }
        var value = math.NAN
        if valid and src >= 1 and src <= 6 and src <= aux.len() { value = aux[src - 1] }
        let triggered = ie.gt(value, 0.5)
        if triggered and not self.rc_active {
            let raw = self.p.get_int("SYS_FAIL_RC_INST")
            self.rc_unit = self.p.get_int("SYS_FAIL_RC_UNIT") & 0xFF
            self.rc_mask = if raw == 0 { 0xFFFF } else { raw & 0xFFFF }
            self.rc_active = true
            let t = self.p.get_int("SYS_FAIL_RC_MODE") & 0xFF
            if self.table.inject_mask(self.rc_unit, t, self.rc_mask) == ACK_ACCEPTED {
                self._announce(self.rc_unit, t, self.rc_mask)
            }
        } elif not triggered and self.rc_active {
            if self.table.inject_mask(self.rc_unit, FAILURE_TYPE_OK, self.rc_mask) == ACK_ACCEPTED {
                self._announce(self.rc_unit, FAILURE_TYPE_OK, self.rc_mask)
            }
            self.rc_active = false
        }
    }

    fn _handle(self, c: VehicleCommand) -> void {
        let unit = _lround(c.param1) & 0xFF
        let t = _lround(c.param2) & 0xFF
        var mask = 0
        if ie.finite(c.param3) {
            mask = instance_to_mask(_lround(c.param3) & 0xFF)
        } else {
            mask = if ie.finite(c.param4) { _lround(c.param4) & 0xFFFF } else { 0 }
        }
        let ack = self.table.inject_mask(unit, t, mask)
        if ack == ACK_ACCEPTED and mask != 0 { self._announce(unit, t, mask) }
        let result = if ack == ACK_ACCEPTED {
            RESULT_ACCEPTED
        } elif ack == ACK_REJECTED {
            RESULT_TEMPORARILY_REJECTED
        } else {
            RESULT_UNSUPPORTED
        }
        self.acks.push((c.command, result))
    }

    fn _announce(self, unit: int, t: int, mask: int) -> void {
        let phrase = instance_phrase(mask)
        if t == FAILURE_TYPE_OK {
            self.messages.push((SEV_WARNING, f"Cleared: {unit_name(unit)}, {phrase}"))
        } else {
            self.messages.push(
                (SEV_WARNING, f"Injected: {unit_name(unit)} {type_name(t)}, {phrase}")
            )
        }
    }
}
