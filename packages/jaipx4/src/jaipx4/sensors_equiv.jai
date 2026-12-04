#: Replays the event files of `harness/sensors/sensref` through JaiPX4's sensor path and scores every published
#: field against PX4's, topic by topic in publication order.
from std.io import read_lines
from std.linalg import round32
from std.math import copysign, fabs, is_nan
from .paramstore import ParamStore
from .sensors import SensorFrontEnd
from .sensor_bus import Topic
from .sensor_msgs import SensorImu, SensorFifo, SensorCombined, VehicleImuMsg, VehicleImuStatus, AngularVelocityMsg, AccelerationMsg, SensorSelection, SensorsStatusImu, AirDataMsg, MagnetometerMsg, VehicleGnssMsg, SensorsStatus, PreflightMag

#: The tags sensref writes and the topics they come from.
pub let TAGS: list[str] = [
    "osa",
    "osg",
    "ofg",
    "oav",
    "oac",
    "oimu",
    "ois",
    "osc",
    "osel",
    "ossi",
    "oad",
    "omag",
    "ognss",
    "osb",
    "opm",
]

#: Agreement with PX4 for one topic: values compared, exact matches, worst error, first difference, line counts.
pub class TopicScore {
    pub var count: int
    pub var exact: int
    pub var max_err: float
    pub var first: str
    pub var px4_lines: int
    pub var lines: int

    pub fn init(self) {
        self.count = 0
        self.exact = 0
        self.max_err = 0.0
        self.first = ""
        self.px4_lines = 0
        self.lines = 0
    }

    #: Exact means the same float32 (NaN matches NaN, zeros agree in sign); the error is relative above magnitude 1.
    pub fn value(self, got: float, want: float, where: str) -> void {
        self.count += 1
        let g = round32(got)
        let w = round32(want)
        if g == w and copysign(1.0, g) == copysign(1.0, w) or is_nan(g) and is_nan(w) {
            self.exact += 1
            return
        }
        var err = 1.0e30
        if not is_nan(g) and not is_nan(w) { err = fabs(g - w) / max(1.0, fabs(w)) }
        if err > self.max_err { self.max_err = err }
        if self.first == "" { self.first = f"{where}: got {g}, PX4 {w}" }
    }

    pub fn exact_field(self, got: float, want: float, where: str) -> void {
        self.count += 1
        if got == want or is_nan(got) and is_nan(want) {
            self.exact += 1
        } else {
            self.max_err = 1.0e30
            if self.first == "" { self.first = f"{where}: got {got}, PX4 {want}" }
        }
    }
}

fn _b(v: bool) -> float { return if v { 1.0 } else { 0.0 } }

#: The fields of one publication in sensref's order, and which are integers (compared exactly).
fn _fields(t: Topic, m: any) -> tuple[str, list[float], list[bool]]? {
    if (t.name == "sensor_accel" or t.name == "sensor_gyro") and t.instance == 0 {
        let a: SensorImu = m
        return (if t.name == "sensor_accel" {
            "osa"
        } else {
            "osg"
        }, [float(a.timestamp_sample), a.x, a.y, a.z, float(a.clip[0]), float(a.clip[1]), float(a.clip[2])], [true, false, false, false, true, true, true])
    }
    if t.name == "sensor_gyro_fifo" and t.instance == 0 {
        let f: SensorFifo = m
        return (
            "ofg",
            [
                float(f.timestamp_sample),
                f.dt,
                float(f.raw[0]),
                float(f.raw[1]),
                float(f.raw[2]),
            ],
            [true, false, true, true, true]
        )
    }
    if t.name == "vehicle_angular_velocity" {
        let a: AngularVelocityMsg = m
        return (
            "oav",
            [
                float(a.timestamp_sample),
                a.xyz[0],
                a.xyz[1],
                a.xyz[2],
                a.xyz_derivative[0],
                a.xyz_derivative[1],
                a.xyz_derivative[2],
            ],
            [true, false, false, false, false, false, false]
        )
    }
    if t.name == "vehicle_acceleration" {
        let a: AccelerationMsg = m
        return (
            "oac",
            [float(a.timestamp_sample), a.xyz[0], a.xyz[1], a.xyz[2]],
            [true, false, false, false]
        )
    }
    if t.name == "vehicle_imu" and t.instance == 0 {
        let a: VehicleImuMsg = m
        return (
            "oimu",
            [
                float(a.timestamp_sample),
                a.delta_angle[0],
                a.delta_angle[1],
                a.delta_angle[2],
                float(a.delta_angle_dt),
                a.delta_velocity[0],
                a.delta_velocity[1],
                a.delta_velocity[2],
                float(a.delta_velocity_dt),
                float(a.delta_angle_clipping),
                float(a.delta_velocity_clipping),
            ],
            [true, false, false, false, true, false, false, false, true, true, true]
        )
    }
    if t.name == "vehicle_imu_status" and t.instance == 0 {
        let a: VehicleImuStatus = m
        return (
            "ois",
            [
                a.accel_rate_hz,
                a.gyro_rate_hz,
                a.accel_raw_rate_hz,
                a.gyro_raw_rate_hz,
                a.accel_vibration_metric,
                a.gyro_vibration_metric,
                a.delta_angle_coning_metric,
                a.temperature_accel,
                a.temperature_gyro,
            ],
            [false, false, false, false, false, false, false, false, false]
        )
    }
    if t.name == "sensor_combined" {
        let c: SensorCombined = m
        return (
            "osc",
            [
                float(c.timestamp),
                c.gyro_rad[0],
                c.gyro_rad[1],
                c.gyro_rad[2],
                float(c.gyro_integral_dt),
                c.accelerometer_m_s2[0],
                c.accelerometer_m_s2[1],
                c.accelerometer_m_s2[2],
                float(c.accelerometer_integral_dt),
                float(c.accelerometer_timestamp_relative),
                float(c.accelerometer_clipping),
                float(c.gyro_clipping),
            ],
            [true, false, false, false, true, false, false, false, true, true, true, true]
        )
    }
    if t.name == "sensor_selection" {
        let s: SensorSelection = m
        return ("osel", [float(s.accel_device_id), float(s.gyro_device_id)], [true, true])
    }
    if t.name == "sensors_status_imu" {
        let s: SensorsStatusImu = m
        return (
            "ossi",
            [
                s.accel_inconsistency,
                s.gyro_inconsistency,
                _b(s.accel_healthy),
                _b(s.gyro_healthy),
                float(s.accel_priority),
                float(s.gyro_priority),
            ],
            [false, false, true, true, true, true]
        )
    }
    if t.name == "vehicle_air_data" {
        let a: AirDataMsg = m
        return (
            "oad",
            [
                float(a.timestamp_sample),
                a.baro_alt_meter,
                a.baro_pressure_pa,
                a.ambient_temperature,
                a.rho,
                float(a.temperature_source),
                float(a.calibration_count),
            ],
            [true, false, false, false, false, true, true]
        )
    }
    if t.name == "vehicle_magnetometer" and t.instance == 0 {
        let a: MagnetometerMsg = m
        return (
            "omag",
            [
                float(a.timestamp_sample),
                a.magnetometer_ga[0],
                a.magnetometer_ga[1],
                a.magnetometer_ga[2],
                float(a.calibration_count),
            ],
            [true, false, false, false, true]
        )
    }
    if t.name == "vehicle_gnss" {
        let g: VehicleGnssMsg = m
        let r = g.receiver
        return (
            "ognss",
            [
                float(g.timestamp_sample),
                r.lat,
                r.lon,
                r.alt,
                r.vel[0],
                r.vel[1],
                r.vel[2],
                r.eph,
                r.epv,
                r.sacc,
                float(r.fix),
                float(r.sats),
                _b(g.usable),
                _b(g.strict),
                float(g.failed_strict_checks),
                float(g.failed_relaxed_checks),
                float(g.selection_count),
            ],
            [
                true,
                true,
                true,
                true,
                false,
                false,
                false,
                false,
                false,
                false,
                true,
                true,
                true,
                true,
                true,
                true,
                true,
            ]
        )
    }
    if t.name == "sensors_status_baro" {
        let s: SensorsStatus = m
        return ("osb", [s.inconsistency, _b(s.healthy)], [false, true])
    }
    if t.name == "sensor_preflight_mag" {
        let s: PreflightMag = m
        return ("opm", [s.mag_inconsistency_angle], [false])
    }
    return null
}

#: Fields of sensref's `ois` line that the port computes (the raw means and variances are not ported).
let OIS_PICK: list[int] = [0, 1, 2, 3, 4, 5, 6, 19, 20]

#: Scores of one replay by tag.
pub class SensorReplay {
    pub var scores: dict[str, TopicScore]
    pub var inputs: int

    pub fn init(self) {
        self.scores = {}
        for t in TAGS { self.scores[t] = TopicScore() }
        self.inputs = 0
    }

    #: Values compared and exact over all topics.
    pub fn totals(self) -> tuple[int, int] {
        var c = 0
        var e = 0
        for t in TAGS {
            let s = self.scores[t]
            c += s.count
            e += s.exact
        }
        return (c, e)
    }
}

fn _f(w: str) -> float {
    if w == "nan" or w == "-nan" { return float("nan") }
    return float(w)
}

#: Replay one event file written by `sensref run` or `sensref gen`.
pub fn replay_file(path: str) -> SensorReplay {
    let r = SensorReplay()
    let lines = read_lines(path)
    let store = ParamStore()
    for line in lines {
        if line.starts_with("P ") {
            let w = line.split(" ")
            if store.has(w[1]) { let _s = store.set(w[1], float(w[2])) }
        }
    }
    var want: dict[str, list[list[str]]] = {}
    for t in TAGS { want[t] = [] }
    var started = false
    for line in lines {
        if line.starts_with("o") {
            let w = line.split(" ")
            if started and w[0] in want { want[w[0]].push(w) }
        } elif not line.starts_with("P") and line != "" {
            started = true
        }
    }
    var got: list[tuple[Topic, any]] = []
    let fe = SensorFrontEnd(20.0, 15.0, 110, store)
    fe.bus.log = got
    for line in lines {
        if line == "" or line.starts_with("o") or line.starts_with("P") { continue }
        let w = line.split(" ")
        let t = int(w[1])
        r.inputs += 1
        if w[0] == "S" {
            fe.hil_sensor(
                t,
                [_f(w[3]), _f(w[4]), _f(w[5])],
                [_f(w[6]), _f(w[7]), _f(w[8])],
                [_f(w[9]), _f(w[10]), _f(w[11])],
                _f(w[12]),
                _f(w[13]),
                int(w[2])
            )
        } elif w[0] == "G" {
            fe.hil_gps(
                t,
                int(w[2]),
                int(w[3]),
                int(w[4]),
                int(w[5]),
                int(w[6]),
                int(w[7]),
                int(w[8]),
                int(w[9]),
                int(w[10]),
                int(w[11])
            )
        } elif w[0] == "B" {
            fe.estimator_bias(
                t,
                int(w[2]),
                int(w[3]),
                int(w[4]),
                [_f(w[5]), _f(w[6]), _f(w[7])],
                [_f(w[8]), _f(w[9]), _f(w[10])],
                w[11] == "1",
                w[12] == "1"
            )
        } elif w[0] == "F" {
            fe.estimator_flags(t, w[2] == "1", w[3] == "1", w[4] == "1")
        } elif w[0] == "A" {
            fe.armed_state(t, w[2] == "1")
        } elif w[0] == "L" {
            fe.land_state(t, w[2] == "1", w[3] == "1")
        }
    }
    var idx: dict[str, int] = {}
    for t in TAGS { idx[t] = 0 }
    for (topic, msg) in got {
        let fo = _fields(topic, msg)
        if fo is null { continue }
        let (tag, vals, ints) = fo
        let s = r.scores[tag]
        s.lines += 1
        let k = idx[tag]
        idx[tag] = k + 1
        if k >= want[tag].len() { continue }
        let w = want[tag][k]
        for i in 0..vals.len() {
            let wi = if tag == "ois" { OIS_PICK[i] + 1 } else { i + 1 }
            let where = f"{tag}[{k}].{i}"
            if ints[i] {
                s.exact_field(vals[i], _f(w[wi]), where)
            } else {
                s.value(vals[i], _f(w[wi]), where)
            }
        }
    }
    for t in TAGS { r.scores[t].px4_lines = want[t].len() }
    return r
}
