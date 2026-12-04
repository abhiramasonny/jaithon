#: robot_localization's RosFilter without the node plumbing: parameter loading, message preparation
#: (frames, masks, covariance rotation, differential and relative modes, gravity removal), the
#: measurement queue and lagged-data smoothing, and the periodic update. `node.jai` wires it to jaiROS.
from std.math import fabs, INF
from jairos.params import ParameterStore, ParameterType, ParameterUninitializedError
from jairos.tf2.buffer import BufferCore, stamp_ns, make_stamp
from jairos.tf2.errors import TransformException
from jairos.msg.std_msgs import Header
from jairos.msg.nav_msgs import Odometry
from jairos.msg.sensor_msgs import Imu
from jairos.msg.geometry_msgs import AccelWithCovarianceStamped, PoseWithCovarianceStamped, TransformStamped, Twist, TwistStamped, TwistWithCovarianceStamped, Quaternion as QuaternionMsg
from .filter import Filter, Measurement, STATE_SIZE, X, Y, Z, ROLL, PITCH, YAW, VX, VY, VZ, VROLL, VPITCH, VYAW, AX, AY, AZ, DBL_MAX, to_sec, seconds, from_seconds, normalize_angle
from .linmath import Vec3, Quat, Mat3, Xform, fdiv
from .eigen import mm, transpose

pub const OK: int = 0
pub const WARN: int = 1
pub const ERROR: int = 2
pub const STALE: int = 3

pub let STATE_NAMES: list[str] = [
    "X",
    "Y",
    "Z",
    "ROLL",
    "PITCH",
    "YAW",
    "X_VELOCITY",
    "Y_VELOCITY",
    "Z_VELOCITY",
    "ROLL_VELOCITY",
    "PITCH_VELOCITY",
    "YAW_VELOCITY",
    "X_ACCELERATION",
    "Y_ACCELERATION",
    "Z_ACCELERATION",
]

#: robot_localization's CallbackData: one input's name, update vector and options.
pub class CallbackData {
    pub var topic_name: str
    pub var update_vector: list[bool]
    pub var update_sum: int
    pub var differential: bool
    pub var relative: bool
    pub var pose_use_child_frame: bool
    pub var rejection_threshold: float

    pub fn init(
        self,
        topic_name: str,
        update_vector: list[bool],
        update_sum: int,
        differential: bool,
        relative: bool,
        pose_use_child_frame: bool,
        rejection_threshold: float
    ) {
        self.topic_name = topic_name
        self.update_vector = update_vector
        self.update_sum = update_sum
        self.differential = differential
        self.relative = relative
        self.pose_use_child_frame = pose_use_child_frame
        self.rejection_threshold = rejection_threshold
    }
}

#: One configured input: kind is "odom", "pose", "twist" or "imu"; `name` is e.g. "odom0".
pub class Input {
    pub var kind: str
    pub var name: str
    pub var topic: str
    pub var queue_size: int
    pub var pose: CallbackData?
    pub var twist: CallbackData?
    pub var accel: CallbackData?

    pub fn init(self, kind: str, name: str, topic: str, queue_size: int) {
        self.kind = kind
        self.name = name
        self.topic = topic
        self.queue_size = queue_size
        self.pose = null
        self.twist = null
        self.accel = null
    }
}

#: A saved filter state for lagged-data smoothing.
class FilterState {
    pub var state: list[float]
    pub var covariance: list[float]
    pub var last_measurement_time: int
    pub var latest_control: list[float]
    pub var latest_control_time: int

    pub fn init(self, f: Filter) {
        self.state = f.state.copy()
        self.covariance = f.covariance.copy()
        self.last_measurement_time = f.last_measurement_time
        self.latest_control = f.latest_control.copy()
        self.latest_control_time = f.latest_control_time
    }
}

#: What one periodic update produced.
pub class Output {
    pub var odometry: Odometry?
    pub var acceleration: AccelWithCovarianceStamped?
    pub var transform: TransformStamped?
    pub var initialized: bool

    pub fn init(self) {
        self.odometry = null
        self.acceleration = null
        self.transform = null
        self.initialized = false
    }
}

fn _heap_less(a: Measurement, b: Measurement) -> bool { return a.time > b.time }

fn _push_heap_at(h: list[Measurement], hole0: int, top: int, value: Measurement) -> void {
    var hole = hole0
    var parent = (hole - 1) // 2
    while hole > top and _heap_less(h[parent], value) {
        h[hole] = h[parent]
        hole = parent
        parent = (hole - 1) // 2
    }
    h[hole] = value
}

#: std::priority_queue::push with libstdc++'s push_heap.
fn _heap_push(h: list[Measurement], m: Measurement) -> void {
    h.push(m)
    _push_heap_at(h, h.len() - 1, 0, m)
}

#: std::priority_queue::pop with libstdc++'s pop_heap and __adjust_heap.
fn _heap_pop(h: list[Measurement]) -> void {
    let n = h.len()
    if n > 1 {
        let len = n - 1
        let value = h[len]
        h[len] = h[0]
        var hole = 0
        var second = 0
        while second < (len - 1) // 2 {
            second = 2 * (second + 1)
            if _heap_less(h[second], h[second - 1]) { second -= 1 }
            h[hole] = h[second]
            hole = second
        }
        if len & 1 == 0 and second == (len - 2) // 2 {
            second = 2 * (second + 1)
            h[hole] = h[second - 1]
            hole = second - 1
        }
        _push_heap_at(h, hole, 0, value)
    }
    h.pop()
}

fn _rpy(q: Quat) -> (float, float, float) { return Mat3.from_quat(q).get_rpy() }

fn _quat_msg(q: Quat) -> QuaternionMsg { return QuaternionMsg(q.x, q.y, q.z, q.w) }

fn _quat_of(m: QuaternionMsg) -> Quat { return Quat(m.x, m.y, m.z, m.w) }

#: tf2::timeFromSec(toSec(ns)): the nanoseconds tf2 sees for an rclcpp time.
fn _tf_time(ns: int) -> int { return int(to_sec(ns) * 1000000000.0) }

fn _is_inf(x: float) -> bool { return x == INF or x == -INF }

pub class RosFilter {
    pub var filter: Filter
    pub var params: ParameterStore
    pub var buffer: BufferCore
    pub var now: fn() -> int
    pub var inputs: list[Input]
    pub var print_diagnostics: bool
    pub var publish_acceleration: bool
    pub var publish_transform: bool
    pub var reset_on_time_jump: bool
    pub var smooth_lagged_data: bool
    pub var toggled_on: bool
    pub var two_d_mode: bool
    pub var use_control: bool
    pub var stamped_control: bool
    pub var disabled_at_startup: bool
    pub var enabled: bool
    pub var permit_corrected_publication: bool
    pub var predict_to_current_time: bool
    pub var frequency: float
    pub var gravitational_acceleration: float
    pub var history_length: int
    pub var sensor_timeout: int
    pub var tf_timeout: int
    pub var tf_timeout_odom_bl: int
    pub var tf_time_offset: int
    pub var map_frame_id: str
    pub var odom_frame_id: str
    pub var base_link_frame_id: str
    pub var base_link_output_frame_id: str
    pub var world_frame_id: str
    pub var latest_control: list[float]
    pub var latest_control_time: int
    pub var last_set_pose_time: int
    pub var last_published_stamp: int
    pub var last_diag_time: int
    pub var last_diff_time: float
    pub var process_noise: list[float]
    pub var initial_estimate_covariance: list[float]
    pub var angular_acceleration: Vec3
    pub var angular_acceleration_cov: list[float]
    pub var last_state_twist_rot: Vec3
    pub var static_diagnostics: dict[str, str]
    pub var dynamic_diagnostics: dict[str, str]
    pub var static_diag_level: int
    pub var dynamic_diag_level: int
    pub var debug: bool
    var queue: list[Measurement]
    var measurement_history: list[Measurement]
    var state_history: list[FilterState]
    var initial_measurements: dict[str, Xform]
    var previous_measurements: dict[str, Xform]
    var previous_measurement_covariances: dict[str, list[float]]
    var last_message_times: dict[str, int]
    var remove_gravity: dict[str, bool]
    var world_base_link_trans: TransformStamped

    #: `kind` is "ekf" or "ukf"; `now` returns the node clock in nanoseconds.
    pub fn init(self, kind: str, params: ParameterStore, buffer: BufferCore, now: fn() -> int) {
        self.filter = Filter(kind)
        self.params = params
        self.buffer = buffer
        self.now = now
        self.inputs = []
        self.print_diagnostics = true
        self.publish_acceleration = false
        self.publish_transform = true
        self.reset_on_time_jump = false
        self.smooth_lagged_data = false
        self.toggled_on = true
        self.two_d_mode = false
        self.use_control = false
        self.stamped_control = false
        self.disabled_at_startup = false
        self.enabled = false
        self.permit_corrected_publication = false
        self.predict_to_current_time = false
        self.frequency = 30.0
        self.gravitational_acceleration = 9.80665
        self.history_length = 0
        self.sensor_timeout = 0
        self.tf_timeout = 0
        self.tf_timeout_odom_bl = 0
        self.tf_time_offset = 0
        self.map_frame_id = "map"
        self.odom_frame_id = "odom"
        self.base_link_frame_id = "base_link"
        self.base_link_output_frame_id = "base_link"
        self.world_frame_id = "odom"
        self.latest_control = []
        self.latest_control_time = 0
        self.last_set_pose_time = 0
        self.last_published_stamp = 0
        self.last_diag_time = 0
        self.last_diff_time = 0.0
        self.process_noise = [0.0] * 225
        self.initial_estimate_covariance = [0.0] * 225
        self.angular_acceleration = Vec3()
        self.angular_acceleration_cov = [0.0] * 9
        self.last_state_twist_rot = Vec3()
        self.static_diagnostics = {}
        self.dynamic_diagnostics = {}
        self.static_diag_level = OK
        self.dynamic_diag_level = OK
        self.debug = false
        self.queue = []
        self.measurement_history = []
        self.state_history = []
        self.initial_measurements = {}
        self.previous_measurements = {}
        self.previous_measurement_covariances = {}
        self.last_message_times = {}
        self.remove_gravity = {}
        self.world_base_link_trans = TransformStamped()
        if kind == "ukf" {
            let alpha = self._p("alpha", 0.001)
            let kappa = self._p("kappa", 0.0)
            let beta = self._p("beta", 2.0)
            self.filter.set_constants(alpha, kappa, beta)
        }
    }

    fn _p(self, name: str, default: any) -> any {
        if not self.params.has(name) { self.params.declare(name, default) }
        return self.params.get(name).value
    }

    fn _opt(self, name: str, t: ParameterType) -> any {
        if not self.params.has(name) { self.params.declare(name, t) }
        try {
            return self.params.get(name).value
        } catch _e: ParameterUninitializedError {
            return null
        }
        return null
    }

    #: RosFilter::reset.
    pub fn reset(self) -> void {
        self.initial_measurements = {}
        self.previous_measurements = {}
        self.previous_measurement_covariances = {}
        self.queue = []
        self.state_history = []
        self.measurement_history = []
        self.angular_acceleration = Vec3()
        self.angular_acceleration_cov = [0.01, 0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.01]
        self.last_state_twist_rot = Vec3()
        self.last_set_pose_time = 0
        self.last_diag_time = 0
        self.latest_control_time = 0
        self.last_published_stamp = 0
        self.last_diff_time = seconds(self.now())
        self.buffer.clear()
        self.last_message_times = {}
        self.filter.reset()
        self.filter.sensor_timeout = self.sensor_timeout
        self.filter.set_process_noise(self.process_noise)
        self.filter.covariance = self.initial_estimate_covariance.copy()
    }

    #: RosFilter::initialize, minus the node objects: state that the constructor and loadParams set.
    pub fn initialize(self) -> void {
        self.angular_acceleration = Vec3()
        self.angular_acceleration_cov = [1e-6, 0.0, 0.0, 0.0, 1e-6, 0.0, 0.0, 0.0, 1e-6]
        self.last_state_twist_rot = Vec3()
        self.load_params()
        self.last_diag_time = self.now()
        self.last_diff_time = seconds(self.now())
    }

    #: The timer period in nanoseconds, as RosFilter::initialize casts 1 / frequency.
    pub fn period_ns(self) -> int { return int(1.0 / self.frequency * 1000000000.0) }

    pub fn add_diagnostic(self, level: int, key: str, message: str, is_static: bool) -> void {
        if is_static {
            self.static_diagnostics[key] = message
            if level > self.static_diag_level { self.static_diag_level = level }
        } else {
            self.dynamic_diagnostics[key] = message
            if level > self.dynamic_diag_level { self.dynamic_diag_level = level }
        }
    }

    #: RosFilter::aggregateDiagnostics: (level, summary, key/value pairs); clears the dynamic ones.
    pub fn aggregate_diagnostics(self) -> (int, str, list[(str, str)]) {
        let level = if self.static_diag_level > self.dynamic_diag_level {
            self.static_diag_level
        } else {
            self.dynamic_diag_level
        }
        var summary = ""
        if level == ERROR {
            summary = "Erroneous data or settings detected for a robot_localization state estimation this->"
        } elif level == WARN {
            summary = "Potentially erroneous data or settings detected for a robot_localization state estimation this->"
        } elif level == STALE {
            summary = "The state of the robot_localization state estimation node is stale."
        } elif level == OK {
            summary = "The robot_localization state estimation node appears to be functioning properly."
        }
        let pairs: list[(str, str)] = []
        for k in sorted(self.static_diagnostics.keys()) {
            pairs.push((k, self.static_diagnostics[k]))
        }
        for k in sorted(self.dynamic_diagnostics.keys()) {
            pairs.push((k, self.dynamic_diagnostics[k]))
        }
        self.dynamic_diagnostics = {}
        self.dynamic_diag_level = OK
        return (level, summary, pairs)
    }

    fn _update_config(self, name: str) -> list[bool] {
        let v = self._p(name + "_config", [false] * STATE_SIZE)
        let out: list[bool] = []
        for b in v { out.push(b) }
        return out
    }

    static fn _append_prefix(prefix: str, frame: str) -> str {
        if prefix == "" { return frame }
        let p = if prefix.starts_with("/") { prefix.slice(1, prefix.len()) } else { prefix }
        let f = if frame.starts_with("/") { frame.slice(1, frame.len()) } else { frame }
        return p + "/" + f
    }

    fn _load_covariance(self, name: str) -> list[float]? {
        let v = self._opt(name, ParameterType.DOUBLE_ARRAY)
        if v == null { return null }
        let flat: list[float] = v
        let out = [0.0] * 225
        if flat.len() == STATE_SIZE {
            for i in 0..STATE_SIZE { out[i * 16] = flat[i] }
        } else {
            for c in 0..STATE_SIZE {
                for r in 0..STATE_SIZE {
                    let k = c * STATE_SIZE + r
                    out[r * STATE_SIZE + c] = if k < flat.len() { flat[k] } else { 0.0 }
                }
            }
        }
        return out
    }

    #: RosFilter::loadParams: every parameter, the inputs to subscribe, and the filter settings.
    pub fn load_params(self) -> void {
        self.print_diagnostics = self._p("print_diagnostics", false)
        self.gravitational_acceleration = self._p(
            "gravitational_acceleration",
            self.gravitational_acceleration
        )
        self.debug = self._p("debug", false)
        if self.debug { self._p("debug_out_file", "robot_localization_debug.txt") }
        self.map_frame_id = self._p("map_frame", "map")
        self.odom_frame_id = self._p("odom_frame", "odom")
        self.base_link_frame_id = self._p("base_link_frame", "base_link")
        self.base_link_output_frame_id = self._p("base_link_frame_output", self.base_link_frame_id)
        self.world_frame_id = self._p("world_frame", self.odom_frame_id)
        let prefix = self._opt("tf_prefix", ParameterType.STRING)
        if prefix != null {
            let p: str = prefix
            self.map_frame_id = RosFilter._append_prefix(p, self.map_frame_id)
            self.odom_frame_id = RosFilter._append_prefix(p, self.odom_frame_id)
            self.base_link_frame_id = RosFilter._append_prefix(p, self.base_link_frame_id)
            self.base_link_output_frame_id = RosFilter._append_prefix(
                p,
                self.base_link_output_frame_id
            )
            self.world_frame_id = RosFilter._append_prefix(p, self.world_frame_id)
        }
        self.publish_transform = self._p("publish_tf", true)
        self.publish_acceleration = self._p("publish_acceleration", false)
        self.permit_corrected_publication = self._p("permit_corrected_publication", false)
        self.tf_time_offset = from_seconds(self._p("transform_time_offset", 0.0))
        self.tf_timeout = from_seconds(self._p("transform_timeout", 0.0))
        self.tf_timeout_odom_bl = from_seconds(self._p("transform_timeout_odom_bl", 0.0))
        self.frequency = self._p("frequency", 30.0)
        self.predict_to_current_time = self._p("predict_to_current_time", false)
        self.sensor_timeout = from_seconds(self._p("sensor_timeout", 1.0 / self.frequency))
        self.filter.sensor_timeout = self.sensor_timeout
        self.two_d_mode = self._p("two_d_mode", false)
        self.smooth_lagged_data = self._p("smooth_lagged_data", false)
        let history: float = self._p("history_length", 0.0)
        self.history_length = from_seconds(fabs(history))
        self.reset_on_time_jump = self._p("reset_on_time_jump", false)
        var control_update_vector: list[bool] = []
        var acceleration_limits: list[float] = []
        var acceleration_gains: list[float] = []
        var deceleration_limits: list[float] = []
        var deceleration_gains: list[float] = []
        self.use_control = self._p("use_control", false)
        self.stamped_control = self._p("stamped_control", false)
        let control_timeout: float = self._p("control_timeout", 0.0)
        if self.use_control {
            let cfg = self._opt("control_config", ParameterType.BOOL_ARRAY)
            if cfg != null {
                for b in cfg { control_update_vector.push(b) }
                if control_update_vector.len() != 6 { self.use_control = false }
            } else {
                self.use_control = false
            }
            let al = self._opt("acceleration_limits", ParameterType.DOUBLE_ARRAY)
            if al != null {
                for v in al { acceleration_limits.push(v) }
                if acceleration_limits.len() != 6 { self.use_control = false }
            } else {
                acceleration_limits = [1.0] * 6
            }
            let ag = self._opt("acceleration_gains", ParameterType.DOUBLE_ARRAY)
            if ag != null {
                for v in ag { acceleration_gains.push(v) }
                acceleration_gains = _gain_fix(acceleration_gains)
            }
            let dl = self._opt("deceleration_limits", ParameterType.DOUBLE_ARRAY)
            if dl != null {
                for v in dl { deceleration_limits.push(v) }
                if deceleration_limits.len() != 6 { self.use_control = false }
            } else {
                deceleration_limits = acceleration_limits.copy()
            }
            let dg = self._opt("deceleration_gains", ParameterType.DOUBLE_ARRAY)
            if dg != null {
                for v in dg { deceleration_gains.push(v) }
                deceleration_gains = _gain_fix(deceleration_gains)
            } else {
                deceleration_gains = acceleration_gains.copy()
            }
        } else {
            control_update_vector = [false] * 6
            acceleration_limits = [1.0] * 6
            acceleration_gains = [1.0] * 6
            deceleration_limits = [1.0] * 6
            deceleration_gains = [1.0] * 6
        }
        self.filter.use_dynamic_process_noise = self._p("dynamic_process_noise_covariance", false)
        let initial = self._opt("initial_state", ParameterType.DOUBLE_ARRAY)
        if initial != null {
            let s: list[float] = initial
            if s.len() == STATE_SIZE { self.filter.state = s.copy() }
        }
        self.disabled_at_startup = self._p("disabled_at_startup", false)
        self.enabled = not self.disabled_at_startup
        self.filter.last_measurement_time = self.now()
        var abs_counts = [0] * 6
        var twist_counts = [0] * 6
        self._load_odom(abs_counts, twist_counts)
        self._load_pose(abs_counts, twist_counts)
        self._load_twist(twist_counts)
        self._load_imu(abs_counts, twist_counts, control_update_vector)
        var control_sum = 0
        for b in control_update_vector {
            if b { control_sum += 1 }
        }
        if self.use_control and control_sum == 0 { self.use_control = false }
        if self.use_control {
            self.latest_control = [0.0] * 6
            self.filter.set_control_params(
                control_update_vector,
                from_seconds(control_timeout),
                acceleration_limits,
                acceleration_gains,
                deceleration_limits,
                deceleration_gains
            )
        }
        if self.print_diagnostics { self._configuration_diagnostics(abs_counts, twist_counts) }
        let q = self._load_covariance("process_noise_covariance")
        if q != null {
            self.process_noise = q
            self.filter.set_process_noise(q)
        }
        let p0 = self._load_covariance("initial_estimate_covariance")
        if p0 != null {
            self.initial_estimate_covariance = p0
            self.filter.covariance = p0.copy()
        }
    }

    fn _configuration_diagnostics(self, abs_counts: list[int], twist_counts: list[int]) -> void {
        for v in 0..6 {
            if abs_counts[v] > 1 {
                self.add_diagnostic(
                    WARN,
                    STATE_NAMES[v] + "_configuration",
                    f"{abs_counts[v]} absolute pose inputs detected for {STATE_NAMES[v]}. This may result in oscillations. Please ensure that your variances for each measured variable are set appropriately.",
                    true
                )
            } elif abs_counts[v] == 0 {
                let twist_zero = twist_counts[v] == 0
                let flat = v == Z or v == ROLL or v == PITCH
                if twist_zero and (not flat or not self.two_d_mode) {
                    self.add_diagnostic(
                        ERROR,
                        STATE_NAMES[v] + "_configuration",
                        f"Neither {STATE_NAMES[v]} nor its velocity is being measured. This will result in unbounded error growth and erratic filter behavior.",
                        true
                    )
                }
            }
        }
    }

    fn _thresh(self, name: str) -> float { return self._p(name, DBL_MAX) }

    fn _differential_relative(self, name: str) -> (bool, bool) {
        let differential: bool = self._p(name + "_differential", false)
        var relative: bool = self._p(name + "_relative", false)
        if relative and differential { relative = false }
        return (differential, relative)
    }

    fn _load_odom(self, abs_counts: list[int], twist_counts: list[int]) -> void {
        var i = 0
        loop {
            let name = f"odom{i}"
            i += 1
            let topic = self._opt(name, ParameterType.STRING)
            if topic == null { break }
            let (differential, relative) = self._differential_relative(name)
            let use_child: bool = self._p(name + "_pose_use_child_frame", false)
            let pose_thresh = self._thresh(name + "_pose_rejection_threshold")
            let twist_thresh = self._thresh(name + "_twist_rejection_threshold")
            let queue: int = self._p(name + "_queue_size", 10)
            let update = self._update_config(name)
            let pose_vec = update.copy()
            for k in 6..12 { pose_vec[k] = false }
            let twist_vec = update.copy()
            for k in 0..6 { twist_vec[k] = false }
            let ps = _sum(pose_vec)
            let ts = _sum(twist_vec)
            let input = Input("odom", name, topic, queue)
            input.pose = CallbackData(
                name + "_pose",
                pose_vec,
                ps,
                differential,
                relative,
                use_child,
                pose_thresh
            )
            input.twist = CallbackData(
                name + "_twist",
                twist_vec,
                ts,
                false,
                false,
                false,
                twist_thresh
            )
            if ps + ts > 0 {
                self.inputs.push(input)
            } else {
                self.add_diagnostic(
                    WARN,
                    topic + "_configuration",
                    f"{topic} is listed as an input topic, but all update variables are false",
                    true
                )
            }
            if ps > 0 { _count_pose(pose_vec, differential, abs_counts, twist_counts, true) }
            if ts > 0 {
                twist_counts[0] += _b(twist_vec[VX])
                twist_counts[1] += _b(twist_vec[VX])
                twist_counts[2] += _b(twist_vec[VZ])
                twist_counts[3] += _b(twist_vec[VROLL])
                twist_counts[4] += _b(twist_vec[VPITCH])
                twist_counts[5] += _b(twist_vec[VYAW])
            }
        }
    }

    fn _load_pose(self, abs_counts: list[int], twist_counts: list[int]) -> void {
        var i = 0
        loop {
            let name = f"pose{i}"
            i += 1
            let topic = self._opt(name, ParameterType.STRING)
            if topic == null { break }
            let (differential, relative) = self._differential_relative(name)
            let thresh = self._thresh(name + "_rejection_threshold")
            let queue: int = self._p(name + "_queue_size", 10)
            let pose_vec = self._update_config(name)
            for k in 6..15 { pose_vec[k] = false }
            let ps = _sum(pose_vec)
            if ps > 0 {
                let input = Input("pose", name, topic, queue)
                input.pose = CallbackData(name, pose_vec, ps, differential, relative, false, thresh)
                self.inputs.push(input)
                _count_pose(pose_vec, differential, abs_counts, twist_counts, true)
            }
        }
    }

    fn _load_twist(self, twist_counts: list[int]) -> void {
        var i = 0
        loop {
            let name = f"twist{i}"
            i += 1
            let topic = self._opt(name, ParameterType.STRING)
            if topic == null { break }
            let thresh = self._thresh(name + "_rejection_threshold")
            let queue: int = self._p(name + "_queue_size", 10)
            let twist_vec = self._update_config(name)
            for k in 0..6 { twist_vec[k] = false }
            let ts = _sum(twist_vec)
            if ts > 0 {
                let input = Input("twist", name, topic, queue)
                input.twist = CallbackData(name, twist_vec, ts, false, false, false, thresh)
                self.inputs.push(input)
                for k in 0..6 { twist_counts[k] += _b(twist_vec[VX + k]) }
            }
        }
    }

    fn _load_imu(
        self,
        abs_counts: list[int],
        twist_counts: list[int],
        control: list[bool]
    ) -> void {
        var i = 0
        loop {
            let name = f"imu{i}"
            i += 1
            let topic = self._opt(name, ParameterType.STRING)
            if topic == null { break }
            let (differential, relative) = self._differential_relative(name)
            let pose_thresh = self._thresh(name + "_pose_rejection_threshold")
            let twist_thresh = self._thresh(name + "_twist_rejection_threshold")
            let accel_thresh = self._thresh(name + "_linear_acceleration_rejection_threshold")
            let remove: bool = self._p(name + "_remove_gravitational_acceleration", false)
            self.remove_gravity[name + "_acceleration"] = remove
            let queue: int = self._p(name + "_queue_size", 10)
            let update = self._update_config(name)
            let pose_vec = update.copy()
            for k in 0..3 { pose_vec[k] = false }
            for k in 6..15 { pose_vec[k] = false }
            let twist_vec = update.copy()
            for k in 0..9 { twist_vec[k] = false }
            for k in 12..15 { twist_vec[k] = false }
            let accel_vec = update.copy()
            for k in 0..12 { accel_vec[k] = false }
            let ps = _sum(pose_vec)
            let ts = _sum(twist_vec)
            let acs = _sum(accel_vec)
            if control.len() == 6 {
                if control[0] and accel_vec[AX] { control[0] = false }
                if control[1] and accel_vec[AY] { control[1] = false }
                if control[2] and accel_vec[AZ] { control[2] = false }
            }
            if ps + ts + acs > 0 {
                let input = Input("imu", name, topic, queue)
                input.pose = CallbackData(
                    name + "_pose",
                    pose_vec,
                    ps,
                    differential,
                    relative,
                    false,
                    pose_thresh
                )
                input.twist = CallbackData(
                    name + "_twist",
                    twist_vec,
                    ts,
                    differential,
                    relative,
                    false,
                    twist_thresh
                )
                input.accel = CallbackData(
                    name + "_acceleration",
                    accel_vec,
                    acs,
                    differential,
                    relative,
                    false,
                    accel_thresh
                )
                self.inputs.push(input)
            }
            if ps > 0 {
                if differential {
                    for k in 3..6 { twist_counts[k] += _b(pose_vec[k]) }
                } else {
                    for k in 3..6 { abs_counts[k] += _b(pose_vec[k]) }
                }
            }
            if ts > 0 {
                for k in 3..6 { twist_counts[k] += _b(twist_vec[VX + k]) }
            }
        }
    }

    fn _enqueue(
        self,
        topic: str,
        measurement: list[float],
        covariance: list[float],
        update: list[bool],
        thresh: float,
        time: int
    ) -> void {
        let m = Measurement(
            topic,
            measurement.copy(),
            covariance.copy(),
            update.copy(),
            time,
            thresh,
            self.latest_control.copy(),
            self.latest_control_time
        )
        _heap_push(self.queue, m)
    }

    #: Remove queued measurements (RosFilter::clearMeasurementQueue).
    pub fn clear_measurement_queue(self) -> void { self.queue = [] }

    #: The number of queued measurements.
    pub fn queue_size(self) -> int { return self.queue.len() }

    fn _lookup(self, target: str, source: str, time_ns: int) -> Xform? {
        let t = _tf_time(time_ns)
        var got: TransformStamped? = null
        try {
            got = self.buffer.lookup_transform(target, source, t)
        } catch _e: TransformException {
            try {
                got = self.buffer.lookup_transform(target, source, 0)
            } catch _e2: TransformException {
                got = null
            }
        }
        if got != null {
            let tr = (got ?? TransformStamped()).transform
            return Xform.from_quat(
                _quat_of(tr.rotation),
                Vec3(tr.translation.x, tr.translation.y, tr.translation.z)
            )
        }
        if target == source { return Xform.identity() }
        return null
    }

    fn _two_d(self, measurement: list[float], cov: list[float], update: list[bool]) -> void {
        let idx = [Z, ROLL, PITCH, VZ, VROLL, VPITCH, AZ]
        for i in idx { measurement[i] = 0.0 }
        for i in idx {
            for r in 0..STATE_SIZE { cov[r * STATE_SIZE + i] = 0.0 }
        }
        for i in idx {
            for c in 0..STATE_SIZE { cov[i * STATE_SIZE + c] = 0.0 }
        }
        for i in idx { cov[i * STATE_SIZE + i] = 1e-6 }
        for i in idx { update[i] = true }
    }

    fn _copy_covariance(
        self,
        arr: list[float],
        topic: str,
        update: list[bool],
        offset: int,
        dim: int
    ) -> list[float] {
        let c = [0.0] * (dim * dim)
        for i in 0..dim {
            for j in 0..dim {
                c[i * dim + j] = arr[dim * i + j]
                if self.print_diagnostics {
                    let iv = STATE_NAMES[offset + i]
                    let v = c[i * dim + j]
                    if v > 1e3 and (update[offset + i] or update[offset + j]) {
                        let jv = STATE_NAMES[offset + j]
                        let what = if i == j {
                            iv + " variance"
                        } else {
                            iv + " and " + jv + " covariance"
                        }
                        let which = if i == j { iv } else { iv + " and/or " + jv }
                        self.add_diagnostic(
                            WARN,
                            topic + "_covariance",
                            f"The covariance at position ({dim * i + j}), which corresponds to {what}, the value is extremely large ({v}), but the update vector for {which}is set to true. This may produce undesirable results.",
                            false
                        )
                    } elif update[i] and i == j and v == 0.0 {
                        self.add_diagnostic(
                            WARN,
                            topic + "_covariance",
                            f"The covariance at position ({dim * i + j}), which corresponds to {iv} variance, was zero. Thiswill be replaced with a small value to maintain filter stability, but should be corrected at the message origin this->",
                            false
                        )
                    } elif update[i] and i == j and v < 0.0 {
                        self.add_diagnostic(
                            WARN,
                            topic + "_covariance",
                            f"The covariance at position ({dim * i + j}), which corresponds to {iv} variance, wasnegative. This will be replaced with a small positive value to maintainfilter stability, but should be corrected at the message origin this->",
                            false
                        )
                    }
                }
            }
        }
        return c
    }

    fn _stale(self, topic: str, stamp: int, nanosec: int, before_reset: bool) -> void {
        if before_reset {
            self.add_diagnostic(
                WARN,
                topic + "_timestamp",
                f"The {topic} message has a timestamp equal to or before the last filter reset, this message will be ignored. This may indicate an empty or bad timestamp. (message time: {to_sec(stamp)})",
                false
            )
        } else {
            self.add_diagnostic(
                WARN,
                topic + "_timestamp",
                f"The {topic} message has a timestamp before that of the previous message received, this message will be ignored. This may indicate a bad timestamp. (message time: {nanosec})",
                false
            )
        }
    }

    #: RosFilter::odometryCallback.
    pub fn on_odometry(self, msg: Odometry, input: Input) -> void {
        let stamp = stamp_ns(msg.header.stamp)
        if self.last_set_pose_time >= stamp {
            self._stale(input.name, stamp, msg.header.stamp.nanosec, true)
            return
        }
        let pcd = input.pose ?? (throw ValueError("odometry input without pose data"))
        let tcd = input.twist ?? (throw ValueError("odometry input without twist data"))
        if pcd.update_sum > 0 {
            let p = PoseWithCovarianceStamped(
                Header(msg.header.stamp, msg.header.frame_id),
                msg.pose
            )
            let src = if pcd.pose_use_child_frame {
                msg.child_frame_id
            } else {
                self.base_link_frame_id
            }
            self.on_pose(p, pcd, self.world_frame_id, src, false)
        }
        if tcd.update_sum > 0 {
            let t = TwistWithCovarianceStamped(
                Header(msg.header.stamp, msg.child_frame_id),
                msg.twist
            )
            self.on_twist(t, tcd, self.base_link_frame_id)
        }
    }

    #: RosFilter::imuCallback.
    pub fn on_imu(self, msg: Imu, input: Input) -> void {
        let stamp = stamp_ns(msg.header.stamp)
        if self.last_set_pose_time >= stamp {
            self._stale(input.name, stamp, msg.header.stamp.nanosec, true)
            return
        }
        let pcd = input.pose ?? (throw ValueError("imu input without pose data"))
        let tcd = input.twist ?? (throw ValueError("imu input without twist data"))
        let acd = input.accel ?? (throw ValueError("imu input without acceleration data"))
        if pcd.update_sum > 0 {
            if not fabs(msg.orientation_covariance[0] + 1.0) < 1e-9 {
                let p = PoseWithCovarianceStamped(Header(msg.header.stamp, msg.header.frame_id))
                p.pose.pose.orientation = QuaternionMsg(
                    msg.orientation.x,
                    msg.orientation.y,
                    msg.orientation.z,
                    msg.orientation.w
                )
                for i in 0..3 {
                    for j in 0..3 {
                        p.pose.covariance[6 * (i + 3) + (j + 3)] = msg.orientation_covariance[3 * i + j]
                    }
                }
                self.on_pose(p, pcd, self.base_link_frame_id, self.base_link_frame_id, true)
            }
        }
        if tcd.update_sum > 0 {
            if not fabs(msg.angular_velocity_covariance[0] + 1.0) < 1e-9 {
                let t = TwistWithCovarianceStamped(Header(msg.header.stamp, msg.header.frame_id))
                t.twist.twist.angular.x = msg.angular_velocity.x
                t.twist.twist.angular.y = msg.angular_velocity.y
                t.twist.twist.angular.z = msg.angular_velocity.z
                for i in 0..3 {
                    for j in 0..3 {
                        t.twist.covariance[6 * (i + 3) + (j + 3)] = msg.angular_velocity_covariance[3 * i + j]
                    }
                }
                self.on_twist(t, tcd, self.base_link_frame_id)
            }
        }
        if acd.update_sum > 0 {
            if not fabs(msg.linear_acceleration_covariance[0] + 1.0) < 1e-9 {
                self.on_acceleration(msg, acd, self.base_link_frame_id)
            }
        }
    }

    #: RosFilter::accelerationCallback.
    pub fn on_acceleration(self, msg: Imu, cd: CallbackData, target_frame: str) -> void {
        let stamp = stamp_ns(msg.header.stamp)
        if self.last_set_pose_time >= stamp { return }
        let topic = cd.topic_name
        if not self.last_message_times.has(topic) { self.last_message_times[topic] = stamp }
        if self.last_message_times[topic] <= stamp {
            let measurement = [0.0] * STATE_SIZE
            let cov = [0.0] * 225
            let update = cd.update_vector.copy()
            if self._prepare_acceleration(
                msg,
                topic,
                target_frame,
                cd.relative,
                update,
                measurement,
                cov
            ) {
                self._enqueue(topic, measurement, cov, update, cd.rejection_threshold, stamp)
            }
            self.last_message_times[topic] = stamp
        } else {
            self._stale(topic, stamp, msg.header.stamp.nanosec, false)
        }
    }

    #: RosFilter::poseCallback.
    pub fn on_pose(
        self,
        msg: PoseWithCovarianceStamped,
        cd: CallbackData,
        target_frame: str,
        source_frame: str,
        imu_data: bool
    ) -> void {
        let topic = cd.topic_name
        let stamp = stamp_ns(msg.header.stamp)
        if self.last_set_pose_time >= stamp {
            self._stale(topic, stamp, msg.header.stamp.nanosec, true)
            return
        }
        if not self.last_message_times.has(topic) { self.last_message_times[topic] = stamp }
        if self.last_message_times[topic] <= stamp {
            let measurement = [0.0] * STATE_SIZE
            let cov = [0.0] * 225
            let update = cd.update_vector.copy()
            if self._prepare_pose(
                msg,
                topic,
                target_frame,
                source_frame,
                cd.differential,
                cd.relative,
                imu_data,
                update,
                measurement,
                cov
            ) {
                self._enqueue(topic, measurement, cov, update, cd.rejection_threshold, stamp)
            }
            self.last_message_times[topic] = stamp
        } else {
            self._stale(topic, stamp, msg.header.stamp.nanosec, false)
        }
    }

    #: RosFilter::twistCallback.
    pub fn on_twist(
        self,
        msg: TwistWithCovarianceStamped,
        cd: CallbackData,
        target_frame: str
    ) -> void {
        let topic = cd.topic_name
        let stamp = stamp_ns(msg.header.stamp)
        if self.last_set_pose_time >= stamp {
            self._stale(topic, stamp, msg.header.stamp.nanosec, true)
            return
        }
        if not self.last_message_times.has(topic) { self.last_message_times[topic] = stamp }
        if self.last_message_times[topic] <= stamp {
            let measurement = [0.0] * STATE_SIZE
            let cov = [0.0] * 225
            let update = cd.update_vector.copy()
            if self._prepare_twist(msg, topic, target_frame, update, measurement, cov) {
                self._enqueue(topic, measurement, cov, update, cd.rejection_threshold, stamp)
            }
            self.last_message_times[topic] = stamp
        } else {
            self._stale(topic, stamp, msg.header.stamp.nanosec, false)
        }
    }

    #: RosFilter::controlCallback: an unstamped command, stamped now in the base_link frame.
    pub fn on_control(self, msg: Twist) -> void {
        let ts = TwistStamped(Header(make_stamp(self.now()), self.base_link_frame_id), msg)
        self.on_control_stamped(ts)
    }

    #: RosFilter::controlStampedCallback.
    pub fn on_control_stamped(self, msg: TwistStamped) -> void {
        if msg.header.frame_id == self.base_link_frame_id or msg.header.frame_id == "" {
            if self.latest_control.len() != 6 { self.latest_control = [0.0] * 6 }
            self.latest_control[0] = msg.twist.linear.x
            self.latest_control[1] = msg.twist.linear.y
            self.latest_control[2] = msg.twist.linear.z
            self.latest_control[3] = msg.twist.angular.x
            self.latest_control[4] = msg.twist.angular.y
            self.latest_control[5] = msg.twist.angular.z
            self.latest_control_time = stamp_ns(msg.header.stamp)
            self.filter.set_control(self.latest_control, self.latest_control_time)
        }
    }

    #: RosFilter::setPoseCallback (the `set_pose` topic and service).
    pub fn set_pose(self, msg: PoseWithCovarianceStamped) -> void {
        self.initial_measurements = {}
        self.previous_measurements = {}
        self.previous_measurement_covariances = {}
        self.queue = []
        self.state_history = []
        self.measurement_history = []
        self.last_set_pose_time = stamp_ns(msg.header.stamp)
        let measurement = [0.0] * STATE_SIZE
        let cov = [0.0] * 225
        for i in 0..STATE_SIZE { cov[i * 16] = 1e-6 }
        let update = [true] * STATE_SIZE
        self._prepare_pose(
            msg,
            "set_pose",
            self.world_frame_id,
            self.base_link_frame_id,
            false,
            false,
            false,
            update,
            measurement,
            cov
        )
        self.filter.state = measurement
        self.filter.covariance = cov
        self.filter.last_measurement_time = self.now()
    }

    #: The `toggle` service: returns the response status.
    pub fn toggle(self, on: bool) -> bool {
        if on == self.toggled_on { return false }
        self.toggled_on = on
        return true
    }

    #: The `enable` service.
    pub fn enable(self) -> void { self.enabled = true }

    fn _prepare_acceleration(
        self,
        msg: Imu,
        topic: str,
        target_frame: str,
        relative: bool,
        update: list[bool],
        measurement: list[float],
        cov: list[float]
    ) -> bool {
        var acc = Vec3(
            msg.linear_acceleration.x,
            msg.linear_acceleration.y,
            msg.linear_acceleration.z
        )
        let frame = if msg.header.frame_id == "" {
            self.base_link_frame_id
        } else {
            msg.header.frame_id
        }
        var mask = Mat3(
            _f(update[AX]),
            0.0,
            0.0,
            0.0,
            _f(update[AY]),
            0.0,
            0.0,
            0.0,
            _f(update[AZ])
        )
        var rotated = self._copy_covariance(
            msg.linear_acceleration_covariance,
            topic,
            update,
            AX,
            3
        )
        let trans = self._lookup(target_frame, frame, stamp_ns(msg.header.stamp))
        if trans == null { return false }
        let t = trans ?? Xform()
        let state = self.filter.state
        let rot_vel = Vec3(state[VROLL], state[VPITCH], state[VYAW])
        acc = t.basis.mul_vec(acc).add(t.origin.cross(self.angular_acceleration)).sub(
            t.origin.cross(rot_vel).cross(rot_vel)
        )
        if self.remove_gravity.get(topic) ?? false {
            let g = Vec3(0.0, 0.0, self.gravitational_acceleration)
            var rot_norm = Vec3()
            if fabs(msg.orientation_covariance[0] + 1.0) < 1e-9 {
                let st = Mat3.from_rpy(state[ROLL], state[PITCH], state[YAW])
                rot_norm = st.mul(t.basis).inverse().mul_vec(g)
            } else {
                let q = _quat_of(msg.orientation)
                if fabs(q.length() - 1.0) > 0.01 { q.normalize() }
                let b = Mat3.from_quat(q)
                if not relative {
                    rot_norm = b.inverse().mul_vec(g)
                } else {
                    rot_norm = t.basis.inverse().mul(b.inverse()).mul_vec(g)
                }
            }
            acc = Vec3(acc.x - rot_norm.x, acc.y - rot_norm.y, acc.z - rot_norm.z)
        }
        mask = t.basis.mul(mask)
        update[AX] = mask.row(0).length() >= 1e-6
        update[AY] = mask.row(1).length() >= 1e-6
        update[AZ] = mask.row(2).length() >= 1e-6
        let rot = Mat3.from_quat(t.get_rotation())
        let r3 = rot.m.copy()
        rotated = mm(mm(r3, 3, 3, rotated, 3), 3, 3, transpose(r3, 3, 3), 3)
        measurement[AX] = acc.x
        measurement[AY] = acc.y
        measurement[AZ] = acc.z
        for i in 0..3 {
            for j in 0..3 { cov[(AX + i) * STATE_SIZE + AX + j] = rotated[i * 3 + j] }
        }
        if self.two_d_mode { self._two_d(measurement, cov, update) }
        return true
    }

    static fn _rot6(rot: Mat3) -> list[float] {
        let r = [0.0] * 36
        for i in 0..6 { r[i * 7] = 1.0 }
        for i in 0..3 {
            for j in 0..3 {
                r[i * 6 + j] = rot.m[i * 3 + j]
                r[(i + 3) * 6 + 3 + j] = rot.m[i * 3 + j]
            }
        }
        return r
    }

    fn _prepare_pose(
        self,
        msg: PoseWithCovarianceStamped,
        topic: str,
        target_frame: str,
        source_frame: str,
        differential: bool,
        relative: bool,
        imu_data: bool,
        update: list[bool],
        measurement: list[float],
        mcov: list[float]
    ) -> bool {
        var final_target = ""
        var pose_frame = ""
        if target_frame == "" {
            final_target = if msg.header.frame_id == "" {
                self.world_frame_id
            } else {
                msg.header.frame_id
            }
            pose_frame = final_target
        } else {
            final_target = target_frame
            pose_frame = if differential and not imu_data {
                final_target
            } else {
                msg.header.frame_id
            }
        }
        let stamp_sec = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) / 1000000000.0
        let pose_ns = int(int(stamp_sec * 1000000000.0) / 1000000000.0)
        var pose_tmp = Xform()
        pose_tmp.origin = Vec3(
            msg.pose.pose.position.x,
            msg.pose.pose.position.y,
            msg.pose.pose.position.z
        )
        let o = msg.pose.pose.orientation
        var orientation = Quat()
        if o.x == 0.0 and o.y == 0.0 and o.z == 0.0 and o.w == 0.0 {
            orientation = Quat(0.0, 0.0, 0.0, 1.0)
            if update[ROLL] or update[PITCH] or update[YAW] {
                self.add_diagnostic(
                    WARN,
                    topic + "_orientation",
                    f"The {topic} message contains an invalid orientation quaternion, but its configuration is such that orientation data is being used. Correcting...",
                    false
                )
            }
        } else {
            orientation = _quat_of(o)
            if fabs(orientation.length() - 1.0) > 0.01 { orientation.normalize() }
        }
        pose_tmp.set_rotation(orientation)
        let trans = self._lookup(final_target, pose_frame, pose_ns)
        var src: Xform? = null
        if source_frame != self.base_link_frame_id {
            src = self._lookup(source_frame, self.base_link_frame_id, pose_ns)
        }
        if trans == null { return false }
        var target_trans = trans ?? Xform()
        var mask_pos = Mat3(
            _f(update[X]),
            0.0,
            0.0,
            0.0,
            _f(update[Y]),
            0.0,
            0.0,
            0.0,
            _f(update[Z])
        )
        var mask_rot = Mat3(
            _f(update[ROLL]),
            0.0,
            0.0,
            0.0,
            _f(update[PITCH]),
            0.0,
            0.0,
            0.0,
            _f(update[YAW])
        )
        if imu_data {
            let (_, _, yaw) = target_trans.basis.get_rpy()
            let tmp = Mat3.from_rpy(0.0, 0.0, yaw)
            mask_pos = tmp.mul(mask_pos)
            mask_rot = tmp.mul(mask_rot)
        } else {
            mask_pos = target_trans.basis.mul(mask_pos)
            mask_rot = target_trans.basis.mul(mask_rot)
        }
        update[X] = mask_pos.row(0).length() >= 1e-6
        update[Y] = mask_pos.row(1).length() >= 1e-6
        update[Z] = mask_pos.row(2).length() >= 1e-6
        update[ROLL] = mask_rot.row(0).length() >= 1e-6
        update[PITCH] = mask_rot.row(1).length() >= 1e-6
        update[YAW] = mask_rot.row(2).length() >= 1e-6
        var covariance = self._copy_covariance(msg.pose.covariance, topic, update, X, 6)
        if src != null {
            let r6 = RosFilter._rot6(Mat3.from_quat((src ?? Xform()).get_rotation()))
            covariance = mm(mm(transpose(r6, 6, 6), 6, 6, covariance, 6), 6, 6, r6, 6)
        }
        var rot = Mat3()
        if imu_data {
            let (_, _, yaw) = target_trans.basis.get_rpy()
            rot = Mat3.from_rpy(0.0, 0.0, yaw)
        } else {
            rot = Mat3.from_quat(target_trans.get_rotation())
        }
        let rot6d = RosFilter._rot6(rot)
        var rotated = mm(mm(rot6d, 6, 6, covariance, 6), 6, 6, transpose(rot6d, 6, 6), 6)
        if imu_data {
            let (ro, po, yo) = _rpy(target_trans.get_rotation())
            let (r, p, y) = _rpy(pose_tmp.get_rotation())
            var angles = Vec3(
                normalize_angle(r - ro),
                normalize_angle(p - po),
                normalize_angle(y - yo)
            )
            angles = Mat3.from_rpy(0.0, 0.0, yo).mul_vec(angles)
            pose_tmp.basis = Mat3.from_rpy(angles.x, angles.y, angles.z)
            target_trans = Xform()
        }
        if differential {
            var success = false
            let current = pose_tmp.copy()
            if self.previous_measurements.has(topic) and
                self.previous_measurement_covariances.has(topic) {
                let prev = self.previous_measurements[topic]
                pose_tmp = prev.inverse_times(pose_tmp)
                target_trans.origin = Vec3()
                pose_tmp = target_trans.mul(pose_tmp)
                let last = self.last_message_times[topic]
                let dt = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9 -
                    to_sec(last)
                let xv = fdiv(pose_tmp.origin.x, dt)
                let yv = fdiv(pose_tmp.origin.y, dt)
                let zv = fdiv(pose_tmp.origin.z, dt)
                let (rr, pr, yr) = _rpy(pose_tmp.get_rotation())
                let tw = TwistWithCovarianceStamped(Header(msg.header.stamp, source_frame))
                tw.twist.twist.linear.x = xv
                tw.twist.twist.linear.y = yv
                tw.twist.twist.linear.z = zv
                tw.twist.twist.angular.x = fdiv(rr, dt)
                tw.twist.twist.angular.y = fdiv(pr, dt)
                tw.twist.twist.angular.z = fdiv(yr, dt)
                let tv = [false] * STATE_SIZE
                for k in 0..6 { tv[VX + k] = update[k] }
                for k in 0..STATE_SIZE { update[k] = tv[k] }
                let prev_rot = mm(
                    mm(rot6d, 6, 6, self.previous_measurement_covariances[topic], 6),
                    6,
                    6,
                    transpose(rot6d, 6, 6),
                    6
                )
                for k in 0..36 { rotated[k] = (rotated[k] + prev_rot[k]) * dt }
                for k in 0..36 { tw.twist.covariance[k] = rotated[k] }
                success = self._prepare_twist(
                    tw,
                    topic + "_twist",
                    self.base_link_frame_id,
                    update,
                    measurement,
                    mcov
                )
            }
            self.previous_measurements[topic] = current
            self.previous_measurement_covariances[topic] = covariance
            return success
        }
        if src != null { pose_tmp = pose_tmp.mul(src ?? Xform()) }
        if relative {
            if not self.initial_measurements.has(topic) {
                self.initial_measurements[topic] = pose_tmp.copy()
            }
            pose_tmp = self.initial_measurements[topic].inverse_times(pose_tmp)
        }
        pose_tmp = target_trans.mul(pose_tmp)
        measurement[X] = pose_tmp.origin.x
        measurement[Y] = pose_tmp.origin.y
        measurement[Z] = pose_tmp.origin.z
        let (r, p, y) = _rpy(pose_tmp.get_rotation())
        measurement[ROLL] = r
        measurement[PITCH] = p
        measurement[YAW] = y
        for i in 0..6 {
            for j in 0..6 { mcov[i * STATE_SIZE + j] = rotated[i * 6 + j] }
        }
        if self.two_d_mode { self._two_d(measurement, mcov, update) }
        return true
    }

    fn _prepare_twist(
        self,
        msg: TwistWithCovarianceStamped,
        topic: str,
        target_frame: str,
        update: list[bool],
        measurement: list[float],
        mcov: list[float]
    ) -> bool {
        var lin = Vec3(msg.twist.twist.linear.x, msg.twist.twist.linear.y, msg.twist.twist.linear.z)
        var ang = Vec3(
            msg.twist.twist.angular.x,
            msg.twist.twist.angular.y,
            msg.twist.twist.angular.z
        )
        let state = self.filter.state
        let rot_vel = Vec3(state[VROLL], state[VPITCH], state[VYAW])
        let frame = if msg.header.frame_id == "" { target_frame } else { msg.header.frame_id }
        var mask_lin = Mat3(
            _f(update[VX]),
            0.0,
            0.0,
            0.0,
            _f(update[VY]),
            0.0,
            0.0,
            0.0,
            _f(update[VZ])
        )
        var mask_rot = Mat3(
            _f(update[VROLL]),
            0.0,
            0.0,
            0.0,
            _f(update[VPITCH]),
            0.0,
            0.0,
            0.0,
            _f(update[VYAW])
        )
        var rotated = self._copy_covariance(msg.twist.covariance, topic, update, VX, 6)
        let trans = self._lookup(target_frame, frame, stamp_ns(msg.header.stamp))
        if trans == null { return false }
        let t = trans ?? Xform()
        ang = t.basis.mul_vec(ang)
        lin = t.basis.mul_vec(lin).add(t.origin.cross(rot_vel))
        mask_lin = t.basis.mul(mask_lin)
        mask_rot = t.basis.mul(mask_rot)
        update[VX] = mask_lin.row(0).length() >= 1e-6
        update[VY] = mask_lin.row(1).length() >= 1e-6
        update[VZ] = mask_lin.row(2).length() >= 1e-6
        update[VROLL] = mask_rot.row(0).length() >= 1e-6
        update[VPITCH] = mask_rot.row(1).length() >= 1e-6
        update[VYAW] = mask_rot.row(2).length() >= 1e-6
        let rot6d = RosFilter._rot6(Mat3.from_quat(t.get_rotation()))
        rotated = mm(mm(rot6d, 6, 6, rotated, 6), 6, 6, transpose(rot6d, 6, 6), 6)
        measurement[VX] = lin.x
        measurement[VY] = lin.y
        measurement[VZ] = lin.z
        measurement[VROLL] = ang.x
        measurement[VPITCH] = ang.y
        measurement[VYAW] = ang.z
        for i in 0..6 {
            for j in 0..6 { mcov[(VX + i) * STATE_SIZE + VX + j] = rotated[i * 6 + j] }
        }
        if self.two_d_mode { self._two_d(measurement, mcov, update) }
        return true
    }

    fn _save_state(self) -> void { self.state_history.push(FilterState(self.filter)) }

    fn _revert_to(self, time: int) -> bool {
        var last: FilterState? = null
        while not self.state_history.is_empty() and
            self.state_history[self.state_history.len() - 1].last_measurement_time > time {
            last = self.state_history.pop()
        }
        var ok = false
        if not self.state_history.is_empty() {
            ok = true
            last = self.state_history[self.state_history.len() - 1]
        }
        if last != null {
            let s = last ?? (throw ValueError("state"))
            self.filter.state = s.state.copy()
            self.filter.covariance = s.covariance.copy()
            self.filter.last_measurement_time = s.last_measurement_time
            while not self.measurement_history.is_empty() and
                self.measurement_history[self.measurement_history.len() - 1].time > time {
                let m = self.measurement_history[self.measurement_history.len() - 1]
                if s.last_measurement_time <= m.time { _heap_push(self.queue, m) }
                self.measurement_history.pop()
            }
        }
        return ok
    }

    fn _clear_expired_history(self, cutoff: int) -> void {
        var a = 0
        while a < self.measurement_history.len() and self.measurement_history[a].time < cutoff {
            a += 1
        }
        if a > 0 {
            self.measurement_history = self.measurement_history.slice(
                a,
                self.measurement_history.len()
            )
        }
        var b = 0
        while b < self.state_history.len() and self.state_history[b].last_measurement_time < cutoff {
            b += 1
        }
        if b > 0 { self.state_history = self.state_history.slice(b, self.state_history.len()) }
    }

    #: RosFilter::integrateMeasurements.
    pub fn integrate_measurements(self, current_time: int) -> void {
        var predict_now = self.predict_to_current_time
        let f = self.filter
        if not self.queue.is_empty() {
            let first = self.queue[0]
            var restored = 0
            if self.smooth_lagged_data and first.time < f.last_measurement_time {
                let original = self.queue.len()
                self._revert_to(first.time - 1)
                restored = self.queue.len() - original
            }
            while not self.queue.is_empty() {
                let m = self.queue[0]
                if current_time < m.time { break }
                _heap_pop(self.queue)
                if self.use_control and restored > 0 {
                    f.set_control(m.latest_control, m.latest_control_time)
                    restored -= 1
                }
                f.process_measurement(m)
                if self.smooth_lagged_data {
                    self.measurement_history.push(m)
                    if self.queue.is_empty() or self.queue[0].time != f.last_measurement_time {
                        self._save_state()
                    }
                }
            }
        } elif f.initialized {
            if current_time - f.last_measurement_time >= f.sensor_timeout { predict_now = true }
        }
        if f.initialized and predict_now {
            let delta = current_time - f.last_measurement_time
            f.predict(current_time, delta)
            if f.trace != null { f.trace(4, f, null) }
            f.last_measurement_time = f.last_measurement_time + delta
        }
    }

    #: RosFilter::differentiateMeasurements.
    pub fn differentiate_measurements(self, current_time: int) -> void {
        if not self.filter.initialized { return }
        let now = to_sec(current_time)
        let dt = now - self.last_diff_time
        let s = self.filter.state
        let rot = Vec3(s[VROLL], s[VPITCH], s[VYAW])
        self.angular_acceleration = rot.sub(self.last_state_twist_rot).divide(dt)
        let p = self.filter.covariance
        for i in 0..3 {
            for j in 0..3 {
                self.angular_acceleration_cov[i * 3 + j] = fdiv(
                    p[(i + VROLL) * STATE_SIZE + j + VROLL] *
                        2.0,
                    dt * dt
                )
            }
        }
        self.last_state_twist_rot = rot
        self.last_diff_time = now
    }

    #: RosFilter::getFilteredOdometryMessage, or null before the filter is initialized.
    pub fn filtered_odometry(self) -> Odometry? {
        if not self.filter.initialized { return null }
        let s = self.filter.state
        let p = self.filter.covariance
        let q = Quat.from_rpy(s[ROLL], s[PITCH], s[YAW])
        let o = Odometry()
        o.pose.pose.position.x = s[X]
        o.pose.pose.position.y = s[Y]
        o.pose.pose.position.z = s[Z]
        o.pose.pose.orientation = _quat_msg(q)
        o.twist.twist.linear.x = s[VX]
        o.twist.twist.linear.y = s[VY]
        o.twist.twist.linear.z = s[VZ]
        o.twist.twist.angular.x = s[VROLL]
        o.twist.twist.angular.y = s[VPITCH]
        o.twist.twist.angular.z = s[VYAW]
        for i in 0..6 {
            for j in 0..6 {
                o.pose.covariance[6 * i + j] = p[i * STATE_SIZE + j]
                o.twist.covariance[6 * i + j] = p[(i + VX) * STATE_SIZE + j + VX]
            }
        }
        o.header = Header(make_stamp(self.filter.last_measurement_time), self.world_frame_id)
        o.child_frame_id = self.base_link_output_frame_id
        return o
    }

    #: RosFilter::getFilteredAccelMessage, or null before the filter is initialized.
    pub fn filtered_acceleration(self) -> AccelWithCovarianceStamped? {
        if not self.filter.initialized { return null }
        let s = self.filter.state
        let p = self.filter.covariance
        let a = AccelWithCovarianceStamped()
        a.accel.accel.linear.x = s[AX]
        a.accel.accel.linear.y = s[AY]
        a.accel.accel.linear.z = s[AZ]
        a.accel.accel.angular.x = self.angular_acceleration.x
        a.accel.accel.angular.y = self.angular_acceleration.y
        a.accel.accel.angular.z = self.angular_acceleration.z
        for i in 0..3 {
            for j in 0..3 {
                a.accel.covariance[6 * i + j] = p[(i + AX) * STATE_SIZE + j + AX]
                a.accel.covariance[6 * (i + 3) + j + 3] = self.angular_acceleration_cov[i * 3 + j]
            }
        }
        a.header = Header(
            make_stamp(self.filter.last_measurement_time),
            self.base_link_output_frame_id
        )
        return a
    }

    #: RosFilter::periodicUpdate: integrate, then the odometry, acceleration and transform to publish.
    pub fn periodic_update(self) -> Output {
        let out = Output()
        if not self.enabled { return out }
        let cur = self.now()
        if self.toggled_on {
            self.integrate_measurements(cur)
            self.differentiate_measurements(cur)
        } else {
            self.queue = []
            if self.filter.initialized { self.filter.last_measurement_time = self.now() }
        }
        let odom = self.filtered_odometry()
        var corrected = false
        if odom != null {
            let o = odom ?? Odometry()
            out.initialized = true
            let stamp = stamp_ns(o.header.stamp)
            let wb = TransformStamped(
                Header(make_stamp(stamp + self.tf_time_offset), o.header.frame_id),
                o.child_frame_id
            )
            wb.transform.translation.x = o.pose.pose.position.x
            wb.transform.translation.y = o.pose.pose.position.y
            wb.transform.translation.z = o.pose.pose.position.z
            wb.transform.rotation = o.pose.pose.orientation
            self.world_base_link_trans = wb
            corrected = not self.permit_corrected_publication and self.last_published_stamp >= stamp
            if self.publish_transform and not corrected {
                if o.header.frame_id == self.odom_frame_id {
                    out.transform = wb
                } elif o.header.frame_id == self.map_frame_id {
                    let bl_odom = self._lookup(self.base_link_frame_id, self.odom_frame_id, stamp)
                    if bl_odom != null {
                        let r = wb.transform.rotation
                        let world_bl = Xform.from_quat(
                            _quat_of(r),
                            Vec3(
                                wb.transform.translation.x,
                                wb.transform.translation.y,
                                wb.transform.translation.z
                            )
                        )
                        let map_odom = world_bl.mul(bl_odom ?? Xform())
                        let mo = TransformStamped(
                            Header(
                                make_stamp(stamp + self.tf_time_offset),
                                self.map_frame_id
                            ),
                            self.odom_frame_id
                        )
                        mo.transform.translation.x = map_odom.origin.x
                        mo.transform.translation.y = map_odom.origin.y
                        mo.transform.translation.z = map_odom.origin.z
                        mo.transform.rotation = _quat_msg(map_odom.get_rotation())
                        out.transform = mo
                    }
                }
            }
            self.last_published_stamp = stamp
            if not corrected { out.odometry = o }
        }
        if not corrected and self.publish_acceleration {
            out.acceleration = self.filtered_acceleration()
        }
        if self.smooth_lagged_data {
            self._clear_expired_history(self.filter.last_measurement_time - self.history_length)
        }
        return out
    }
}

fn _f(b: bool) -> float { return if b { 1.0 } else { 0.0 } }

fn _b(b: bool) -> int { return if b { 1 } else { 0 } }

fn _sum(v: list[bool]) -> int {
    var s = 0
    for b in v { s += _b(b) }
    return s
}

fn _gain_fix(g: list[float]) -> list[float] {
    if g.len() == 6 { return g }
    let out = g.copy()
    for i in 0..out.len() {
        if i < 6 { out[i] = 1.0 }
    }
    while out.len() < 6 { out.push(1.0) }
    return out.slice(0, 6)
}

fn _count_pose(
    v: list[bool],
    differential: bool,
    abs_counts: list[int],
    twist_counts: list[int],
    all: bool
) -> void {
    if differential {
        for k in 0..6 { twist_counts[k] += _b(v[k]) }
    } else {
        for k in 0..6 { abs_counts[k] += _b(v[k]) }
    }
}
