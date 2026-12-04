#: Diagnostics: the updater's tasks and naming, frequency and timestamp checks, composite tasks, and the
#: aggregator's analyzers (generic, discard, groups, expected items, staleness, Other) and top-level state.
import jairos as ros
from jairos import Context, TimeSource, SingleThreadedExecutor, Node, Time
from jairos.diagnostics import Updater, DiagnosticStatusWrapper, FrequencyStatusParam, TimeStampStatusParam
from jairos.diagnostics import HeaderlessTopicDiagnostic, TopicDiagnostic, Aggregator, OK, WARN, ERROR, STALE
from jairos.msg.diagnostic_msgs import DiagnosticArray, DiagnosticStatus
from std.test import assert_eq, assert_true, assert_false

class Bench {
    pub let ts: TimeSource
    pub let ctx: Context
    pub let ex: SingleThreadedExecutor
    pub let node: Node
    pub var t: int

    fn init(self) {
        self.t = 100_000_000_000
        self.ts = TimeSource.manual_at(self.t)
        self.ctx = Context(args: [], time: self.ts)
        self.ex = SingleThreadedExecutor(self.ctx)
        self.node = Node("driver", context: self.ctx, enable_rosout: false)
        self.ex.add_node(self.node)
    }

    pub fn advance(self, seconds: float) -> void {
        let steps = int(seconds * 100.0)
        for i in 0..steps {
            self.t += 10_000_000
            self.ts.set(self.t)
            for k in 0..6 {
                if self.ex.spin_some() == 0 { break }
            }
        }
    }
}

fn _values(s: DiagnosticStatus) -> dict[str, str] {
    var out: dict[str, str] = {}
    for kv in s.values { out[kv.key] = kv.value }
    return out
}

fn test_updater_tasks_and_frequency() -> void {
    let b = Bench()
    var got: list[DiagnosticArray] = []
    b.node.subscribe(DiagnosticArray, "/diagnostics", |m| got.push(m))
    let up = Updater(b.node)
    up.set_hardware_id("arm-7")
    up.add("Battery", fn(stat: DiagnosticStatusWrapper) -> void {
        stat.summary(WARN, "low")
        stat.add("voltage", 11.1)
        stat.add("charging", false)
    })
    let topic = HeaderlessTopicDiagnostic("/scan", up, FrequencyStatusParam(10.0, 10.0, 0.1, 5))
    for i in 0..40 {
        topic.tick()
        b.advance(0.1)
    }
    assert_true(got.len() >= 3, f"{got.len()} arrays")
    let last = got[got.len() - 1]
    assert_eq(last.status.map(|s| s.name), ["driver: Battery", "driver: /scan topic status"])
    assert_eq(last.status[0].level, WARN)
    assert_eq(last.status[0].hardware_id, "arm-7")
    assert_eq(_values(last.status[0]), {"voltage": "11.1", "charging": "False"})
    assert_eq(last.status[1].level, OK)
    assert_eq(last.status[1].message, "Desired frequency met")
    let fv = _values(last.status[1])
    assert_eq(fv["Target frequency (Hz)"], "10.000000")
    assert_eq(fv["Minimum acceptable frequency (Hz)"], "9.000000")
    b.advance(1.0)
    assert_eq(got[got.len() - 1].status[1].message, "Frequency too low.")
    b.advance(5.0)
    let quiet = got[got.len() - 1]
    assert_eq(quiet.status[1].level, ERROR)
    assert_eq(quiet.status[1].message, "No events recorded.")
    up.broadcast(STALE, "shutting down")
    b.advance(0.02)
    assert_eq(got[got.len() - 1].status.map(|s| s.message), ["shutting down", "shutting down"])
    b.ctx.shutdown()
}

fn test_timestamp_status_and_merge() -> void {
    let b = Bench()
    let up = Updater(b.node)
    up.set_hardware_id("none")
    let td = TopicDiagnostic(
        "/image",
        up,
        FrequencyStatusParam(0.0, float("inf")),
        TimeStampStatusParam(-1.0, 0.5)
    )
    td.tick(Time(nanoseconds: b.t - 2_000_000_000))
    let stat = DiagnosticStatusWrapper()
    td.stamp.run(stat)
    assert_eq(stat.level, ERROR)
    assert_eq(stat.message, "Timestamps too far in past seen.")
    let stat2 = DiagnosticStatusWrapper()
    td.stamp.run(stat2)
    assert_eq(stat2.message, "No data since last update.")
    assert_eq(_values(stat2.to_msg())["Late diagnostic update count:"], "1")
    td.tick(Time(nanoseconds: b.t))
    let stat3 = DiagnosticStatusWrapper()
    td.run(stat3)
    assert_eq(stat3.level, OK)
    assert_eq(stat3.message, "Desired frequency met; Timestamps are reasonable.")
    let w = DiagnosticStatusWrapper()
    w.summary(WARN, "a")
    w.merge_summary(WARN, "b")
    assert_eq(w.message, "a; b")
    w.merge_summary(ERROR, "c")
    assert_eq((w.level, w.message), (ERROR, "a; b; c"))
    w.merge_summary(OK, "fine")
    assert_eq((w.level, w.message), (ERROR, "a; b; c"))
    b.ctx.shutdown()
}

fn _status(name: str, level: int, message: str) -> DiagnosticStatus {
    return DiagnosticStatus(level, name, message, "", [])
}

fn test_aggregator_tree_staleness_and_toplevel() -> void {
    let b = Bench()
    let agg = Aggregator(
        context: b.ctx,
        parameter_overrides: {
            "pub_rate": 2.0,
            "base_path": "robot",
            "analyzers.motors.type": "diagnostic_aggregator/GenericAnalyzer",
            "analyzers.motors.path": "Motors",
            "analyzers.motors.startswith": ["motor"],
            "analyzers.motors.timeout": 1.0,
            "analyzers.sensors.type": "diagnostic_aggregator/AnalyzerGroup",
            "analyzers.sensors.path": "Sensors",
            "analyzers.sensors.analyzers.cams.type": "diagnostic_aggregator/GenericAnalyzer",
            "analyzers.sensors.analyzers.cams.path": "Cameras",
            "analyzers.sensors.analyzers.cams.contains": ["camera"],
            "analyzers.sensors.analyzers.cams.expected": ["camera: front", "camera: rear"],
            "analyzers.sensors.analyzers.cams.remove_prefix": ["camera"],
            "analyzers.noise.type": "diagnostic_aggregator/DiscardAnalyzer",
            "analyzers.noise.path": "Noise",
            "analyzers.noise.name": ["chatter"],
        }
    )
    b.ex.add_node(agg)
    var aggs: list[DiagnosticArray] = []
    var tops: list[DiagnosticStatus] = []
    b.node.subscribe(DiagnosticArray, "/diagnostics_agg", |m| aggs.push(m))
    b.node.subscribe(DiagnosticStatus, "/diagnostics_toplevel_state", |m| tops.push(m))
    let p = b.node.publisher(DiagnosticArray, "/diagnostics")
    p.publish(
        DiagnosticArray(
            status: [
                _status("motor_left", OK, "spinning"),
                _status("motor_right", WARN, "hot"),
                _status("camera: front", OK, "30 fps"),
                _status("chatter", ERROR, "ignored"),
                _status("gps", OK, "fix"),
            ]
        )
    )
    b.advance(0.6)
    let first = aggs[aggs.len() - 1]
    var by: dict[str, DiagnosticStatus] = {}
    for s in first.status { by[s.name] = s }
    assert_eq(by["/robot/Motors"].level, WARN)
    assert_eq(by["/robot/Motors"].message, "Warning")
    assert_eq(by["/robot/Motors/motor_right"].message, "hot")
    assert_eq(by["/robot/Sensors"].level, ERROR)
    assert_eq(by["/robot/Sensors/Cameras"].level, ERROR)
    assert_eq(by["/robot/Sensors/Cameras/front"].message, "30 fps")
    assert_eq(by["/robot/Sensors/Cameras/rear"].level, STALE)
    assert_eq(by["/robot/Other/gps"].message, "fix")
    assert_false(by.has("/robot/Noise"))
    assert_false(first.status.any(|s| s.name.contains("chatter")))
    let top = tops[tops.len() - 1]
    assert_eq(top.name, "toplevel_state")
    assert_eq(top.level, ERROR)
    assert_eq(top.message, "/robot/Sensors/Cameras/rear: Missing")
    b.advance(1.5)
    var later: dict[str, DiagnosticStatus] = {}
    for s in aggs[aggs.len() - 1].status { later[s.name] = s }
    assert_eq(later["/robot/Motors"].level, STALE)
    assert_eq(later["/robot/Motors/motor_left"].level, STALE)
    b.advance(5.0)
    assert_false(aggs[aggs.len() - 1].status.any(|s| s.name == "/robot/Other/gps"))
    b.ctx.shutdown()
}
