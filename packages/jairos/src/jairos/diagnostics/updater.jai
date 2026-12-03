#: diagnostic_updater: an Updater that runs diagnostic tasks and publishes their statuses on `/diagnostics`,
#: plus the standard tasks (frequency, timestamp, composite) and the topic and publisher wrappers.
from ..node import Node
from ..time import Time
from ..msg.diagnostic_msgs import DiagnosticArray, DiagnosticStatus, KeyValue

#: The diagnostic levels.
pub const OK: int = 0
pub const WARN: int = 1
pub const ERROR: int = 2
pub const STALE: int = 3

#: A status being filled in by a task: `summary`, `merge_summary`, `add` and `clear_summary` as in the C++ wrapper.
pub class DiagnosticStatusWrapper {
    pub var level: int
    pub var name: str
    pub var message: str
    pub var hardware_id: str
    pub var values: list[KeyValue]

    pub fn init(self, name: str = "", hardware_id: str = "") {
        self.level = OK
        self.name = name
        self.message = ""
        self.hardware_id = hardware_id
        self.values = []
    }

    #: Set level and message.
    pub fn summary(self, level: int, message: str) -> void {
        self.level = level
        self.message = message
    }

    #: Merge `level` and `message` into the summary: equal severity classes join messages with "; ",
    #: a worse level replaces them.
    pub fn merge_summary(self, level: int, message: str) -> void {
        if (level == OK) == (self.level == OK) {
            if self.message != "" and message != "" {
                self.message = self.message + "; " + message
            } elif message != "" {
                self.message = message
            }
            if level > self.level { self.level = level }
        } elif level > self.level {
            self.level = level
            self.message = message
        }
    }

    #: Reset level and message.
    pub fn clear_summary(self) -> void { self.summary(OK, "") }

    #: Add a key-value pair (the value is converted with `str`, bools as `True`/`False`).
    pub fn add(self, key: str, value: any) -> void {
        let text = if value is bool { if value { "True" } else { "False" } } else { str(value) }
        self.values.push(KeyValue(key, text))
    }

    #: Add a float formatted like C's `%f`.
    pub fn addf(self, key: str, value: float) -> void {
        self.values.push(KeyValue(key, f"{value:.6f}"))
    }

    #: As a `diagnostic_msgs/DiagnosticStatus`.
    pub fn to_msg(self) -> DiagnosticStatus {
        return DiagnosticStatus(self.level, self.name, self.message, self.hardware_id, self.values)
    }
}

#: A named task that fills in a status when the updater runs it. Subclass and override `run`, or use
#: `FunctionDiagnosticTask`.
pub class DiagnosticTask {
    pub var name: str

    pub fn init(self, name: str) { self.name = name }

    #: The task name.
    pub fn get_name(self) -> str { return self.name }

    #: Fill in `stat`.
    pub fn run(self, stat: DiagnosticStatusWrapper) -> void { }
}

#: A task backed by a function taking the status wrapper.
pub class FunctionDiagnosticTask extends DiagnosticTask {
    pub var fn_: any

    pub fn init(self, name: str, fn_: any) {
        super.init(name)
        self.fn_ = fn_
    }

    pub fn run(self, stat: DiagnosticStatusWrapper) -> void { self.fn_(stat) }
}

#: Several tasks reported as one status: values are concatenated and summaries merged.
pub class CompositeDiagnosticTask extends DiagnosticTask {
    pub var tasks: list[DiagnosticTask]

    pub fn init(self, name: str) {
        self.name = name
        self.tasks = []
    }

    #: Add a task.
    pub fn add_task(self, task: DiagnosticTask) -> void { self.tasks.push(task) }

    pub fn run(self, stat: DiagnosticStatusWrapper) -> void {
        let combined = DiagnosticStatusWrapper()
        let original = DiagnosticStatusWrapper()
        original.summary(stat.level, stat.message)
        for t in self.tasks {
            stat.summary(original.level, original.message)
            t.run(stat)
            combined.merge_summary(stat.level, stat.message)
        }
        stat.summary(combined.level, combined.message)
    }
}

#: FrequencyStatus parameters: acceptable range `[min_freq, max_freq]` widened by `tolerance`, over the
#: last `window_size` updates.
pub class FrequencyStatusParam {
    pub var min_freq: float
    pub var max_freq: float
    pub var tolerance: float
    pub var window_size: int

    pub fn init(
        self,
        min_freq: float = 0.0,
        max_freq: float = float("inf"),
        tolerance: float = 0.1,
        window_size: int = 5
    ) {
        self.min_freq = min_freq
        self.max_freq = max_freq
        self.tolerance = tolerance
        self.window_size = window_size
    }
}

#: Checks that `tick()` is called at a rate inside the configured range.
pub class FrequencyStatus extends DiagnosticTask {
    pub var params: FrequencyStatusParam
    pub var clock: any
    pub var count: int
    pub var times: list[int]
    pub var seqs: list[int]
    pub var index: int

    pub fn init(self, params: FrequencyStatusParam, clock: any, name: str = "Frequency Status") {
        super.init(name)
        self.params = params
        self.clock = clock
        self.count = 0
        let now = clock.now().nanoseconds
        self.times = [now] * params.window_size
        self.seqs = [0] * params.window_size
        self.index = 0
    }

    #: Record one event.
    pub fn tick(self) -> void { self.count += 1 }

    #: Forget the history.
    pub fn clear(self) -> void {
        let now = self.clock.now().nanoseconds
        self.count = 0
        self.times = [now] * self.params.window_size
        self.seqs = [0] * self.params.window_size
        self.index = 0
    }

    pub fn run(self, stat: DiagnosticStatusWrapper) -> void {
        let now = self.clock.now().nanoseconds
        let events = self.count - self.seqs[self.index]
        let window = float(now - self.times[self.index]) / 1e9
        let freq = if window > 0.0 { float(events) / window } else { 0.0 }
        self.seqs[self.index] = self.count
        self.times[self.index] = now
        self.index = (self.index + 1) % self.params.window_size
        let p = self.params
        if events == 0 {
            stat.summary(ERROR, "No events recorded.")
        } elif freq < p.min_freq * (1.0 - p.tolerance) {
            stat.summary(WARN, "Frequency too low.")
        } elif freq > p.max_freq * (1.0 + p.tolerance) {
            stat.summary(WARN, "Frequency too high.")
        } else {
            stat.summary(OK, "Desired frequency met")
        }
        stat.add("Events in window", events)
        stat.add("Events since startup", self.count)
        stat.addf("Duration of window (s)", window)
        stat.addf("Actual frequency (Hz)", freq)
        if p.min_freq == p.max_freq { stat.addf("Target frequency (Hz)", p.min_freq) }
        if p.min_freq > 0.0 {
            stat.addf("Minimum acceptable frequency (Hz)", p.min_freq * (1.0 - p.tolerance))
        }
        if p.max_freq - p.max_freq == 0.0 {
            stat.addf("Maximum acceptable frequency (Hz)", p.max_freq * (1.0 + p.tolerance))
        }
    }
}

#: TimeStampStatus parameters: acceptable delay between a stamp and now, in seconds.
pub class TimeStampStatusParam {
    pub var min_acceptable: float
    pub var max_acceptable: float

    pub fn init(self, min_acceptable: float = -1.0, max_acceptable: float = 5.0) {
        self.min_acceptable = min_acceptable
        self.max_acceptable = max_acceptable
    }
}

#: Checks that ticked timestamps are neither zero, too old nor too far in the future.
pub class TimeStampStatus extends DiagnosticTask {
    pub var params: TimeStampStatusParam
    pub var clock: any
    pub var valid: bool
    pub var min_delta: float
    pub var max_delta: float
    pub var zero_seen: bool
    pub var early: int
    pub var late: int
    pub var zero_count: int

    pub fn init(self, params: TimeStampStatusParam, clock: any, name: str = "Timestamp Status") {
        super.init(name)
        self.params = params
        self.clock = clock
        self.valid = false
        self.min_delta = 0.0
        self.max_delta = 0.0
        self.zero_seen = false
        self.early = 0
        self.late = 0
        self.zero_count = 0
    }

    #: Record an event stamped `stamp` (a `Time`, a `builtin_interfaces/Time` or seconds).
    pub fn tick(self, stamp: any) -> void {
        var s = 0.0
        if stamp is float or stamp is int {
            s = float(stamp)
        } elif stamp is Time {
            s = stamp.seconds()
        } else {
            s = float(stamp.sec) + float(stamp.nanosec) / 1e9
        }
        if s == 0.0 {
            self.zero_seen = true
            return
        }
        let delta = self.clock.now().seconds() - s
        if not self.valid or delta > self.max_delta { self.max_delta = delta }
        if not self.valid or delta < self.min_delta { self.min_delta = delta }
        self.valid = true
    }

    pub fn run(self, stat: DiagnosticStatusWrapper) -> void {
        stat.summary(OK, "Timestamps are reasonable.")
        if not self.valid {
            stat.summary(WARN, "No data since last update.")
        } else {
            if self.min_delta < self.params.min_acceptable {
                stat.summary(ERROR, "Timestamps too far in future seen.")
                self.early += 1
            }
            if self.max_delta > self.params.max_acceptable {
                stat.summary(ERROR, "Timestamps too far in past seen.")
                self.late += 1
            }
            if self.zero_seen {
                stat.summary(ERROR, "Zero timestamp seen.")
                self.zero_count += 1
            }
        }
        stat.addf("Earliest timestamp delay:", self.min_delta)
        stat.addf("Latest timestamp delay:", self.max_delta)
        stat.addf("Earliest acceptable timestamp delay:", self.params.min_acceptable)
        stat.addf("Latest acceptable timestamp delay:", self.params.max_acceptable)
        stat.add("Late diagnostic update count:", self.late)
        stat.add("Early diagnostic update count:", self.early)
        stat.add("Zero seen diagnostic update count:", self.zero_count)
        self.valid = false
        self.min_delta = 0.0
        self.max_delta = 0.0
        self.zero_seen = false
    }
}

#: Runs its tasks every `period` seconds (parameter `diagnostic_updater.period`) and publishes one status
#: per task, named `<node name>: <task name>`, on `/diagnostics`.
#:
#: ```
#: let updater = Updater(node)
#: updater.set_hardware_id("arm")
#: updater.add("Motor temperature", fn(stat: DiagnosticStatusWrapper) -> void { stat.summary(OK, "fine") })
#: ```
pub class Updater {
    pub var node: Node
    pub var tasks: list[DiagnosticTask]
    pub var hardware_id: str
    pub var period: float
    pub var pub_: any
    pub var timer: any
    pub var warned: bool
    pub var prefix: str

    pub fn init(self, node: Node, period: float = 1.0) {
        self.node = node
        self.tasks = []
        self.hardware_id = ""
        self.warned = false
        if not node.has_parameter("diagnostic_updater.period") {
            node.declare_parameter("diagnostic_updater.period", period)
        }
        if not node.has_parameter("diagnostic_updater.use_fqn") {
            node.declare_parameter("diagnostic_updater.use_fqn", false)
        }
        self.period = node.get_parameter("diagnostic_updater.period").value
        self.prefix = if node.get_parameter("diagnostic_updater.use_fqn").value {
            node.get_fully_qualified_name()
        } else {
            node.get_name()
        }
        self.pub_ = node.publisher(DiagnosticArray, "/diagnostics")
        self.timer = node.create_timer(self.period, self.update)
    }

    #: Set the hardware id every status carries.
    pub fn set_hardware_id(self, hardware_id: str) -> void { self.hardware_id = hardware_id }

    #: Add a task: a `DiagnosticTask`, or a name and a function taking the status wrapper.
    pub fn add(self, task: any, fn_: any = null) -> void {
        if task is DiagnosticTask {
            self.tasks.push(task)
        } else {
            self.tasks.push(FunctionDiagnosticTask(str(task), fn_))
        }
    }

    #: Remove the task named `name`; returns whether one was removed.
    pub fn remove(self, name: str) -> bool {
        let before = self.tasks.len()
        self.tasks = self.tasks.filter(|t| t.name != name)
        return self.tasks.len() != before
    }

    #: The seconds between updates.
    pub fn get_period(self) -> float { return self.period }

    #: Change the update period.
    pub fn set_period(self, period: float) -> void {
        self.period = period
        self.node.destroy_timer(self.timer)
        self.timer = self.node.create_timer(period, self.update)
    }

    fn status_for(self, task: DiagnosticTask) -> DiagnosticStatusWrapper {
        let stat = DiagnosticStatusWrapper(self.prefix + ": " + task.get_name(), self.hardware_id)
        stat.summary(ERROR, "No message was set")
        task.run(stat)
        return stat
    }

    #: Run every task now and publish.
    pub fn force_update(self) -> void { self.update() }

    #: Run every task and publish (what the timer calls).
    pub fn update(self) -> void {
        if self.hardware_id == "" and not self.warned {
            self.warned = true
            self.node.get_logger().warn(
                "diagnostic_updater: No HW_ID was set. This is probably a bug. Please report it. For devices that do not have a HW_ID, set this value to 'none'."
            )
        }
        var out: list[DiagnosticStatus] = []
        for t in self.tasks { out.push(self.status_for(t).to_msg()) }
        self.publish(out)
    }

    #: Publish `message` at `level` for every task, without running them (as during start-up).
    pub fn broadcast(self, level: int, message: str) -> void {
        var out: list[DiagnosticStatus] = []
        for t in self.tasks {
            let stat = DiagnosticStatusWrapper(self.prefix + ": " + t.get_name(), self.hardware_id)
            stat.summary(level, message)
            out.push(stat.to_msg())
        }
        self.publish(out)
    }

    fn publish(self, statuses: list[DiagnosticStatus]) -> void {
        let a = DiagnosticArray()
        a.header.stamp = self.node.now().to_msg()
        a.status = statuses
        self.pub_.publish(a)
    }
}

#: A frequency check for a topic without headers, added to `updater` as `<name> topic status`.
pub class HeaderlessTopicDiagnostic extends CompositeDiagnosticTask {
    pub var freq: FrequencyStatus

    pub fn init(self, name: str, updater: Updater, freq: FrequencyStatusParam) {
        super.init(name + " topic status")
        self.freq = FrequencyStatus(freq, updater.node.get_clock())
        self.add_task(self.freq)
        updater.add(self)
    }

    #: Record one message.
    pub fn tick(self) -> void { self.freq.tick() }

    #: Forget the frequency history.
    pub fn clear_window(self) -> void { self.freq.clear() }
}

#: A frequency and timestamp check for a topic with headers.
pub class TopicDiagnostic extends CompositeDiagnosticTask {
    pub var freq: FrequencyStatus
    pub var stamp: TimeStampStatus

    pub fn init(
        self,
        name: str,
        updater: Updater,
        freq: FrequencyStatusParam,
        stamp: TimeStampStatusParam
    ) {
        super.init(name + " topic status")
        self.freq = FrequencyStatus(freq, updater.node.get_clock())
        self.stamp = TimeStampStatus(stamp, updater.node.get_clock())
        self.add_task(self.freq)
        self.add_task(self.stamp)
        updater.add(self)
    }

    #: Record one message stamped `stamp`.
    pub fn tick(self, stamp: any) -> void {
        self.freq.tick()
        self.stamp.tick(stamp)
    }
}

#: A publisher whose `publish` also ticks a `TopicDiagnostic` with the message's `header.stamp`.
pub class DiagnosedPublisher {
    pub var publisher: any
    pub var diagnostic: TopicDiagnostic

    pub fn init(
        self,
        publisher: any,
        updater: Updater,
        freq: FrequencyStatusParam,
        stamp: TimeStampStatusParam
    ) {
        self.publisher = publisher
        self.diagnostic = TopicDiagnostic(publisher.get_topic_name(), updater, freq, stamp)
    }

    #: Publish and tick.
    pub fn publish(self, msg: any) -> void {
        self.diagnostic.tick(msg.header.stamp)
        self.publisher.publish(msg)
    }
}
