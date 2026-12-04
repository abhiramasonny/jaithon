#: Deterministic bag replay through RosFilter on the same fixed schedule as the C++ oracle
#: (tools/oracle/rl_oracle.cpp): ticks at t0 + k * period, every message with a receive time at or
#: before a tick delivered first, in receive order, with the clock at its receive time.
from std.io import read_file
from jairos.params import ParameterStore, load_params_file
from jairos.tf2.buffer import BufferCore, make_stamp
from jairos.bag.bag import BagReader, BagMessage
from jairos.msg.std_msgs import Header
from jairos.msg.nav_msgs import Odometry
from jairos.msg.sensor_msgs import Imu
from jairos.msg.tf2_msgs import TFMessage
from jairos.msg.geometry_msgs import PoseWithCovarianceStamped, TransformStamped, TwistWithCovarianceStamped, Twist, TwistStamped
from .ros_filter import RosFilter, Input
from .linmath import Quat

#: The 256 doubles the oracle writes per tick, after its three int64 fields.
pub const RECORD_FLOATS: int = 256

pub class Event {
    pub var time: int
    pub var kind: str
    pub var words: list[str]
    pub var values: list[float]

    pub fn init(self, time: int, kind: str, words: list[str], values: list[float]) {
        self.time = time
        self.kind = kind
        self.words = words
        self.values = values
    }
}

#: Parse an oracle events file: `time kind args...`, `#` comments.
pub fn read_events(path: str?) -> list[Event] {
    let out: list[Event] = []
    if path == null { return out }
    for line in read_file(path).split("\n") {
        let t = line.strip()
        if t == "" or t.starts_with("#") { continue }
        let parts = t.split(" ").filter(|p| p != "")
        let words: list[str] = []
        let values: list[float] = []
        for p in parts.slice(2, parts.len()) {
            try {
                values.push(float(p))
            } catch e: ValueError {
                words.push(p)
            }
        }
        out.push(Event(int(parts[0]), parts[1], words, values))
    }
    return out
}

#: The overrides for `node` from a ROS 2 parameter file (entries matching the node name or `/**`).
pub fn overrides_for(path: str, node: str) -> dict[str, any] {
    var out: dict[str, any] = {}
    for e in load_params_file(path) {
        let p = e.pattern.lstrip("/")
        if p == node or p == "**" or p.ends_with("/" + node) {
            for (k, v) in e.params.items() { out[k] = v }
        }
    }
    return out
}

#: One tick of a replay: the oracle's record fields.
pub class Tick {
    pub var time: int
    pub var flags: int
    pub var stamp: int
    pub var values: list[float]

    pub fn init(self, time: int, flags: int, stamp: int, values: list[float]) {
        self.time = time
        self.flags = flags
        self.stamp = stamp
        self.values = values
    }
}

pub class Replay {
    pub var filter: RosFilter
    pub var clock: int
    var by_topic: dict[str, Input]
    var messages: list[BagMessage]

    #: `kind` is "ekf" or "ukf"; `params` a parameter file; `bag` an MCAP bag directory.
    pub fn init(self, kind: str, params: str, bag: str) {
        self.clock = 0
        let node = if kind == "ukf" { "ukf_filter_node" } else { "ekf_filter_node" }
        let store = ParameterStore(node, overrides_for(params, node), false)
        self.filter = RosFilter(kind, store, BufferCore(), || self.clock)
        let reader = BagReader(bag)
        var msgs: list[BagMessage] = []
        for m in reader.messages() { msgs.push(m) }
        reader.close()
        self.messages = msgs.sorted(key: |m| m.log_time)
        self.by_topic = {}
    }

    fn _deliver(self, m: BagMessage) -> void {
        if m.topic == "/tf" or m.topic == "/tf_static" {
            let tf: TFMessage = m.decode()
            for t in tf.transforms {
                self.filter.buffer.set_transform(t, "bag", m.topic == "/tf_static")
            }
            return
        }
        let input = self.by_topic.get(m.topic)
        if input == null { return }
        let i = input ?? (throw ValueError("input"))
        if i.kind == "odom" {
            self.filter.on_odometry(m.decode(), i)
        } elif i.kind == "imu" {
            self.filter.on_imu(m.decode(), i)
        } elif i.kind == "pose" {
            let p: PoseWithCovarianceStamped = m.decode()
            self.filter.on_pose(
                p,
                i.pose ?? (throw ValueError("pose")),
                self.filter.world_frame_id,
                self.filter.base_link_frame_id,
                false
            )
        } elif i.kind == "twist" {
            let t: TwistWithCovarianceStamped = m.decode()
            self.filter.on_twist(
                t,
                i.twist ?? (throw ValueError("twist")),
                self.filter.base_link_frame_id
            )
        }
    }

    fn _fire(self, e: Event) -> void {
        let f = self.filter
        if e.kind == "static" {
            let t = TransformStamped(Header(make_stamp(0), e.words[0]), e.words[1])
            t.transform.translation.x = e.values[0]
            t.transform.translation.y = e.values[1]
            t.transform.translation.z = e.values[2]
            let q = Quat.from_rpy(e.values[3], e.values[4], e.values[5])
            t.transform.rotation.x = q.x
            t.transform.rotation.y = q.y
            t.transform.rotation.z = q.z
            t.transform.rotation.w = q.w
            f.buffer.set_transform(t, "harness", true)
        } elif e.kind == "set_pose" {
            let stamp = int(e.values[0])
            let p = PoseWithCovarianceStamped(Header(make_stamp(stamp), f.world_frame_id))
            p.pose.pose.position.x = e.values[1]
            p.pose.pose.position.y = e.values[2]
            p.pose.pose.position.z = e.values[3]
            let q = Quat.from_rpy(e.values[4], e.values[5], e.values[6])
            p.pose.pose.orientation.x = q.x
            p.pose.pose.orientation.y = q.y
            p.pose.pose.orientation.z = q.z
            p.pose.pose.orientation.w = q.w
            for i in 0..36 { p.pose.covariance[i] = if i % 7 == 0 { e.values[7] } else { 0.0 } }
            f.set_pose(p)
        } elif e.kind == "toggle" {
            f.toggle(e.values[0] != 0.0)
        } elif e.kind == "enable" {
            f.enable()
        } elif e.kind == "reset" {
            f.reset()
        }
    }

    #: Run the whole bag, calling `on_tick` after every periodic update.
    pub fn run(self, events: list[Event], on_tick: fn(Tick) -> void) -> int {
        if self.messages.is_empty() { return 0 }
        let t0 = self.messages[0].log_time
        self.clock = t0
        let f = self.filter
        f.initialize()
        for i in f.inputs { self.by_topic[i.topic] = i }
        let period = f.period_ns()
        var mi = 0
        var ei = 0
        var tick = t0 + period
        let end = self.messages[self.messages.len() - 1].log_time + period
        var count = 0
        while tick <= end {
            loop {
                let has_m = mi < self.messages.len() and self.messages[mi].log_time <= tick
                let has_e = ei < events.len() and events[ei].time <= tick
                if not has_m and not has_e { break }
                if has_e and (not has_m or events[ei].time <= self.messages[mi].log_time) {
                    self.clock = if events[ei].time > t0 { events[ei].time } else { t0 }
                    self._fire(events[ei])
                    ei += 1
                } else {
                    self.clock = self.messages[mi].log_time
                    self._deliver(self.messages[mi])
                    mi += 1
                }
            }
            self.clock = tick
            let prev = f.last_published_stamp
            let out = f.periodic_update()
            let odom = f.filtered_odometry()
            var flags = 0
            var stamp = 0
            let values = [0.0] * RECORD_FLOATS
            if odom != null {
                let o = odom ?? Odometry()
                stamp = o.header.stamp.sec * 1000000000 + o.header.stamp.nanosec
                let corrected = not f.permit_corrected_publication and prev >= stamp
                flags = 2
                if not corrected and f.enabled { flags = 3 }
                values[240] = o.pose.pose.orientation.x
                values[241] = o.pose.pose.orientation.y
                values[242] = o.pose.pose.orientation.z
                values[243] = o.pose.pose.orientation.w
            } else {
                let q = Quat()
                values[240] = 0.0
                values[241] = 0.0
                values[242] = 0.0
                values[243] = q.w
            }
            for k in 0..15 { values[k] = f.filter.state[k] }
            for k in 0..225 { values[15 + k] = f.filter.covariance[k] }
            values[244] = f.angular_acceleration.x
            values[245] = f.angular_acceleration.y
            values[246] = f.angular_acceleration.z
            for k in 0..9 { values[247 + k] = f.angular_acceleration_cov[k] }
            on_tick(Tick(tick, flags, stamp, values))
            count += 1
            tick += period
        }
        return count
    }
}
