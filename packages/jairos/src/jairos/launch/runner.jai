#: Runs a launch plan: starts processes and in-process nodes in dependency order, prints their
#: output, fires timers and event handlers, drives lifecycle nodes and containers, respawns, and
#: shuts everything down with SIGINT, SIGTERM and SIGKILL escalation.
import std.os as os
from std.io import open, write_file, File, stdout
from std.io.path import Path
from std.isolate import Channel, Isolate, spawn_with, Priority
from std.time import monotonic_ns, realtime_ns, sleep_until_ns
from std.datetime.common import ordinal_to_ymd, pad
from ..runtime import Context, init as runtime_init
from ..node import Node, NodeOptions, with_node_options
from ..lifecycle import LifecycleNode
from ..executor import SingleThreadedExecutor, StaticSingleThreadedExecutor
from ..component import find_component
from ..params import Parameter
from ..graph import SealedError
import jairos.msg.lifecycle_msgs as lm
import jairos.msg.composition_interfaces as ci
from .model import LaunchError
from .plan import Plan, Unit, Step, ComposableSpec

const SIGINT: int = 2
const SIGTERM: int = 15
const SIGKILL: int = 9
const TICK_NS: int = 10_000_000

let _TRANSITION_IDS: dict[str, int] = {
    "configure": 1,
    "cleanup": 2,
    "activate": 3,
    "deactivate": 4,
    "unconfigured_shutdown": 5,
    "inactive_shutdown": 6,
    "active_shutdown": 7,
    "destroy": 8,
    "shutdown": 5,
}

#: A new log directory name in ROS's form: `<date>-<time>-<micros>-<host>-<pid>`.
pub fn log_dir_name() -> str {
    let ns = realtime_ns()
    let secs = ns // 1_000_000_000
    let (y, mo, d) = ordinal_to_ymd(secs // 86400 + 719163)
    let s = secs % 86400
    let micros = ns // 1000 % 1_000_000
    return f"{y}-{pad(mo, 2)}-{pad(d, 2)}-{pad(s // 3600, 2)}-{pad(s % 3600 // 60, 2)}-{pad(s % 60, 2)}-{pad(micros, 6)}-{os.hostname()}-{os.pid()}"
}

class _Stream {
    pub let file: File
    pub let prefix: str
    pub let screen: bool
    pub var partial: str
    pub var offset: int

    pub fn init(self, file: File, prefix: str, screen: bool) {
        self.file = file
        self.prefix = prefix
        self.screen = screen
        self.partial = ""
        self.offset = 0
    }
}

class _Running {
    pub let unit: Unit
    pub var process: any
    pub var isolate: Isolate?
    pub var stop: any
    pub var pid: int
    pub var streams: list[_Stream]
    pub var exit_code: int?
    pub var ready: bool
    pub var state: str
    pub var stopping: bool
    pub var signal_at: int
    pub var signal_stage: int
    pub var node_obj: any

    pub fn init(self, unit: Unit) {
        self.node_obj = null
        self.unit = unit
        self.process = null
        self.isolate = null
        self.stop = null
        self.pid = 0
        self.streams = []
        self.exit_code = null
        self.ready = false
        self.state = ""
        self.stopping = false
        self.signal_at = 0
        self.signal_stage = 0
    }
}

#: Builds the nodes of one isolate of an app (or a sealed app), reports each node's full name
#: or error on `report`, waits for `go` when sealed, then spins until stopped.
pub fn app_isolate(
    ctx: Context,
    specs: list[list[any]],
    sealed: bool,
    report: Channel[any],
    go: Channel[any]
) -> int {
    runtime_init(context: ctx)
    let ex: any = if sealed {
        StaticSingleThreadedExecutor(ctx)
    } else {
        SingleThreadedExecutor(ctx)
    }
    var built: list[Node] = []
    for spec in specs {
        try {
            let n = build_node(ctx, spec[1], spec[2], spec[3], spec[4], spec[5])
            ex.add_node(n)
            built.push(n)
            report.send(["built", spec[0], true, n.get_fully_qualified_name(), n is LifecycleNode])
        } catch e: Error {
            report.send(["built", spec[0], false, e.message])
        }
    }
    if built.len() == 0 { return 0 }
    let stop = built[0].create_guard_condition(fn() -> void { ex.cancel() })
    report.send(["stop", specs[0][0], stop.handle()])
    if sealed {
        let (ok, start) = go.recv_timeout(60_000)
        if not ok or start != true { return 0 }
    }
    try {
        var driven = false
        for n in built {
            if not driven { driven = n.spin_driver(ex) }
        }
        if not driven { ex.spin() }
    } catch e: Error {
        report.send(["died", specs[0][0], e.message])
        return 1
    }
    for n in built {
        if not n.is_destroyed() { n.destroy_node() }
    }
    return 0
}

#: Build one node: a class from module `module_name` named `cls_name`, or component `plugin`
#: (registered by `module_name`), with ROS arguments and parameter overrides.
pub fn build_node(
    ctx: Context,
    module_name: str,
    cls_name: str,
    plugin: str,
    node_args: list[str],
    overrides: dict[str, any]
) -> Node {
    var factory: any = null
    if plugin != "" {
        factory = find_component(module_name, plugin)
    } else {
        let m = __prim__.import_module(module_name)
        factory = __prim__.obj_get_field(m, cls_name)
    }
    return with_node_options(NodeOptions(node_args, overrides, ctx), factory)
}

#: Options for running a plan: stop after `timeout` seconds (0 runs until everything exits or a
#: shutdown), `quiet` suppresses launch's own messages, `show_all` prints every process's output.
pub class RunOptions {
    pub var timeout: float
    pub var quiet: bool
    pub var show_all: bool
    #: Where printed lines go (a function taking the line); default `print`.
    pub var sink: any

    pub fn init(
        self,
        timeout: float = 0.0,
        quiet: bool = false,
        show_all: bool = false,
        sink: any = null
    ) {
        self.timeout = timeout
        self.quiet = quiet
        self.show_all = show_all
        self.sink = sink
    }
}

#: Runs one plan to completion.
pub class Launcher {
    pub let plan: Plan
    pub let options: RunOptions
    pub var running: dict[str, _Running]
    pub var pending: list[(Unit, int)]
    pub var timers: list[(int, Step)]
    pub var handlers: list[Step]
    pub var log_dir: str
    pub var log_file: File?
    pub var shutting_down: bool
    pub var shutdown_reason: str
    pub var shutdown_at: int
    pub var ctx: Context?
    pub var node: Node?
    pub var executor: any
    pub var reports: Channel[any]
    pub var go: Channel[any]
    pub var loads: list[Step]
    pub var change_requests: list[(str, str)]
    pub var watched: dict[str, bool]
    pub var autostarted: dict[str, bool]
    pub var clients: dict[str, any]
    pub var started_isolates: bool
    pub var exit_code: int
    pub var lines: list[str]

    pub fn init(self, plan: Plan, options: RunOptions? = null) {
        self.plan = plan
        self.options = options ?? RunOptions()
        self.running = {}
        self.pending = []
        self.timers = []
        self.handlers = []
        self.log_dir = f"{plan.log_dir}/{log_dir_name()}"
        self.log_file = null
        self.shutting_down = false
        self.shutdown_reason = ""
        self.shutdown_at = 0
        self.ctx = null
        self.node = null
        self.executor = null
        self.reports = Channel[any](capacity: 1024)
        self.go = Channel[any](capacity: 64)
        self.loads = []
        self.change_requests = []
        self.watched = {}
        self.autostarted = {}
        self.clients = {}
        self.started_isolates = false
        self.exit_code = 0
        self.lines = []
    }

    fn out(self, line: str) -> void {
        self.lines.push(line)
        let sink = self.options.sink
        if sink == null {
            stdout.write(line + "\n")
            stdout.flush()
        } else {
            sink(line)
        }
    }

    #: Print and log a launch message.
    pub fn say(self, level: str, who: str, text: str) -> void {
        let line = f"[{level}] [{who}]: {text}"
        let f = self.log_file
        if f != null {
            f.write(line + "\n")
            f.flush()
        }
        if not self.options.quiet or level == "ERROR" { self.out(line) }
    }

    fn needs_ros(self) -> bool {
        for u in self.plan.units {
            if u.kind == "inproc" or u.lifecycle { return true }
            for d in u.after {
                let t = self.plan.find_unit(d)
                if t != null and t.node != "" { return true }
            }
        }
        return _has_ros_steps(self.plan.steps)
    }

    fn ensure_ros(self) -> void {
        if self.node != null { return }
        let c = Context(args: [])
        self.ctx = c
        runtime_init(context: c)
        let n = Node(
            f"_launch_{os.pid()}",
            context: c,
            enable_rosout: false,
            start_parameter_services: false,
            start_parameter_event_publisher: false,
            start_type_description_service: false
        )
        self.node = n
        let ex = SingleThreadedExecutor(c)
        ex.add_node(n)
        self.executor = ex
    }

    #: Run the plan; returns the exit code (0 unless a step failed).
    pub fn run(self) -> int {
        Path(self.log_dir).mkdir(parents: true, exist_ok: true)
        self.log_file = open(f"{self.log_dir}/launch.log", "w")
        self.say("INFO", "launch", f"All log files can be found below {self.log_dir}")
        self.say("INFO", "launch", "Default logging verbosity is set to INFO")
        for w in self.plan.warnings { self.say("WARNING", "launch", w) }
        if self.needs_ros() { self.ensure_ros() }
        let start = monotonic_ns()
        let deadline = if self.options.timeout > 0.0 {
            start + int(self.options.timeout * 1e9)
        } else {
            0
        }
        try {
            self.start_inproc()
            self.steps(self.plan.steps)
            self.start_pending(monotonic_ns())
            loop {
                let now = monotonic_ns()
                if deadline > 0 and now >= deadline and not self.shutting_down {
                    self.begin_shutdown("launch timeout reached")
                }
                let live_ctx = self.ctx
                if live_ctx != null and not live_ctx.ok() and not self.shutting_down {
                    self.begin_shutdown("context shut down")
                }
                self.poll(now)
                if self.shutting_down and self.all_stopped() { break }
                if not self.shutting_down and self.idle() { break }
                if self.executor != null {
                    self.executor.spin_once(0.01)
                } else {
                    sleep_until_ns(monotonic_ns() + TICK_NS)
                }
            }
        } catch e: Error {
            if e.message == "interrupted" {
                self.say("WARNING", "launch", "user interrupted with ctrl-c (SIGINT)")
            } else {
                self.say(
                    "ERROR",
                    "launch",
                    f"Caught exception in launch (see debug for traceback): {e.message}"
                )
                self.exit_code = 1
            }
            if not self.shutting_down { self.begin_shutdown(e.message) }
            while not self.all_stopped() {
                self.poll(monotonic_ns())
                sleep_until_ns(monotonic_ns() + TICK_NS)
            }
        }
        self.drain_output()
        let n = self.node
        if n != null { n.destroy_node() }
        let c = self.ctx
        if c != null and c.ok() { c.shutdown("launch finished") }
        let f = self.log_file
        if f != null { f.close() }
        return self.exit_code
    }

    fn idle(self) -> bool {
        if self.pending.len() > 0 or self.timers.len() > 0 or self.loads.len() > 0 { return false }
        for r in self.running.values() {
            if r.exit_code == null { return false }
        }
        return true
    }

    fn all_stopped(self) -> bool {
        for r in self.running.values() {
            if r.exit_code == null { return false }
        }
        return true
    }

    fn steps(self, steps: list[Step]) -> void {
        for s in steps { self.step(s) }
    }

    fn step(self, s: Step) -> void {
        if self.shutting_down and s.kind != "log" { return }
        let k = s.kind
        if k == "start" {
            let u = s.unit ?? (throw LaunchError(["start step without a unit"]))
            if u.kind == "inproc" and self.plan.sealed { return }
            self.pending.push((u, 0))
        } elif k == "log" {
            self.say("INFO", "launch.user", s.text)
        } elif k == "shutdown" {
            self.begin_shutdown(if s.text == "" { "Shutdown action" } else { s.text })
        } elif k == "timer" {
            self.timers.push((monotonic_ns() + int(s.period * 1e9), s))
        } elif k == "handler" {
            self.handlers.push(s)
            if s.event == "state_transition" {
                let t = self.plan.find_unit(s.target)
                if t != null { self.watch_lifecycle(t) }
            }
        } elif k == "change_state" {
            self.change_requests.push((s.target, s.text))
        } elif k == "load" {
            self.ensure_ros()
            self.loads.push(s)
        }
    }

    fn emit(
        self,
        event: str,
        u: Unit?,
        start_state: str = "",
        goal_state: str = "",
        text: str = ""
    ) -> void {
        for h in self.handlers.copy() {
            if h.event != event { continue }
            if u != null and h.target != "" {
                let t = self.plan.find_unit(h.target)
                if t == null or t.id != u.id { continue }
            }
            if event == "state_transition" {
                if h.goal_state != "" and h.goal_state != goal_state { continue }
                if h.start_state != "" and h.start_state != start_state { continue }
            }
            self.steps(h.steps)
        }
    }

    fn deps_ready(self, u: Unit) -> bool {
        for d in u.after {
            let t = self.plan.find_unit(d)
            if t == null { continue }
            let r = self.running.get(t.id)
            if r == null or not self.is_ready(r) { return false }
        }
        return true
    }

    fn is_ready(self, r: _Running) -> bool {
        if r.unit.lifecycle { return r.state == "active" }
        if r.ready { return true }
        if r.unit.kind == "process" and r.exit_code == null and r.unit.node != "" {
            let n = self.node
            if n == null { return true }
            let names = n.get_node_names_and_namespaces().map(|p| if p[1] == "/" {
                "/" + p[0]
            } else {
                p[1] + "/" + p[0]
            })
            if names.contains(r.unit.node) { r.ready = true }
            return r.ready
        }
        return r.unit.kind == "process" and r.exit_code == null and r.pid > 0
    }

    fn start_process(self, u: Unit) -> void {
        let out_path = f"{self.log_dir}/{u.name}-stdout.log"
        let err_path = f"{self.log_dir}/{u.name}-stderr.log"
        write_file(out_path, "")
        write_file(err_path, "")
        let script = f"exec \"$@\" >>{_shq(out_path)} 2>>{_shq(err_path)}"
        var env = u.env.copy()
        if not env.has("RCUTILS_LOGGING_BUFFERED_STREAM") {
            env["RCUTILS_LOGGING_BUFFERED_STREAM"] = "0"
        }
        let perl = os.which("perl")
        let wrapper = if perl != null {
            [perl, "-e", _PERL_EXEC, out_path, err_path]
        } else {
            ["/bin/sh", "-c", script, "sh"]
        }
        let p = os.spawn(wrapper + u.cmd, cwd: u.cwd, environment: env)
        let r = self.running.get(u.id) ?? _Running(u)
        r.process = p
        r.pid = p.pid
        r.exit_code = null
        r.ready = false
        r.stopping = false
        r.signal_stage = 0
        let screen_out = u.output == "screen" or u.output == "both" or self.options.show_all
        let screen_err = screen_out or u.output == "log"
        r.streams = [
            _Stream(open(out_path, "r"), f"[{u.name}] ", screen_out),
            _Stream(open(err_path, "r"), f"[{u.name}] ", screen_err),
        ]
        self.running[u.id] = r
        self.say("INFO", u.name, f"process started with pid [{p.pid}]")
        self.watch_lifecycle(u)
        self.emit("process_start", u)
    }

    fn watch_lifecycle(self, u: Unit) -> void {
        if not u.lifecycle or u.node == "" or self.watched.has(u.id) { return }
        self.ensure_ros()
        self.watched[u.id] = true
        let n = self.node ?? (throw LaunchError(["no launch node"]))
        let id = u.id
        n.subscribe(lm.TransitionEvent, f"{u.node}/transition_event", fn(e: any) -> void {
            self.on_transition(id, e)
        }, qos: 10)
    }

    #: A lifecycle node of unit `id` changed state.
    pub fn on_transition(self, id: str, e: any) -> void {
        let r = self.running.get(id)
        let start = e.start_state.label
        let goal = e.goal_state.label
        if r != null { r.state = goal }
        let u = self.plan.find_unit(id)
        if u != null { self.say("INFO", u.name, f"Transition from state {start} to {goal}") }
        self.emit("state_transition", u, start, goal)
    }

    fn client_for(self, kind: any, name: str) -> any {
        let known = self.clients.get(name)
        if known != null { return known }
        let n = self.node ?? (throw LaunchError(["no launch node"]))
        let c = n.client(kind, name)
        self.clients[name] = c
        return c
    }

    #: Ask lifecycle node `target` for `transition`, then run `then` on success.
    pub fn change_state(self, target: str, transition: str, then: any = null) -> void {
        let u = self.plan.find_unit(target)
        let node_name = if u != null and u.node != "" { u.node } else { target }
        let id = _TRANSITION_IDS.get(transition) ?? (throw LaunchError([f"unknown transition {transition}"]))
        let c = self.client_for(lm.ChangeState, f"{node_name}/change_state")
        let req = lm.ChangeState.Request(transition: lm.Transition(id, ""))
        c.call_async(req).then(fn(resp: any) -> void {
            if not resp.success {
                self.say("ERROR", "launch_ros", f"Failed to make transition '{transition}' for LifecycleNode '{node_name}'")
            }
            if then != null and resp.success {
                then()
            }
        })
    }

    fn start_inproc(self) -> void {
        if not self.plan.sealed { return }
        var by_isolate: dict[str, list[Unit]] = {}
        var main_units: list[Unit] = []
        for u in self.plan.units {
            if u.kind != "inproc" { continue }
            if u.isolate == "" {
                main_units.push(u)
            } else {
                if not by_isolate.has(u.isolate) { by_isolate[u.isolate] = [] }
                by_isolate[u.isolate].push(u)
            }
        }
        if main_units.len() == 0 and by_isolate.len() == 0 { return }
        for u in self.ordered(main_units) { self.build_main(u) }
        var expected = 0
        for (iso_name, units) in by_isolate.items() {
            expected += self.spawn_isolate(iso_name, units)
        }
        var failures: list[str] = []
        let wait_until = monotonic_ns() + 30_000_000_000
        while expected > 0 and monotonic_ns() < wait_until {
            let (got, received) = self.reports.recv_timeout(100)
            if not got { continue }
            let msg: any = received
            self.report(msg, failures)
            if msg[0] == "built" { expected -= 1 }
        }
        if expected > 0 { failures.push(f"{expected} nodes did not start within 30 s") }
        if failures.len() == 0 { failures = failures + self.seal() }
        for _i in 0..by_isolate.len() { self.go.send(failures.len() == 0) }
        if failures.len() > 0 { throw LaunchError(failures) }
    }

    fn build_main(self, u: Unit) -> void {
        let c = self.ctx ?? (throw LaunchError(["no context"]))
        let r = _Running(u)
        self.running[u.id] = r
        try {
            var n: any = null
            if u.cls != null {
                n = with_node_options(NodeOptions(u.node_args, u.overrides, c), u.cls)
            } else {
                n = build_node(c, u.module_name, u.cls_name, u.plugin, u.node_args, u.overrides)
            }
            self.executor.add_node(n)
            r.node_obj = n
            self.built(r, n.get_fully_qualified_name(), n is LifecycleNode, "this process")
        } catch e: Error {
            r.exit_code = 1
            throw LaunchError([f"{u.origin}: cannot build {u.name}: {e.message}"])
        }
    }

    fn built(self, r: _Running, fqn: str, lifecycle: bool, where: str) -> void {
        let u = r.unit
        u.node = fqn
        if lifecycle { u.lifecycle = true }
        r.ready = true
        r.pid = os.pid()
        self.say("INFO", u.name, f"node {fqn} started in {where}")
        self.watch_lifecycle(u)
        self.emit("process_start", u)
    }

    fn spawn_isolate(self, iso_name: str, units: list[Unit]) -> int {
        let c = self.ctx ?? (throw LaunchError(["no context"]))
        var specs: list[list[any]] = []
        var prio = Priority.NORMAL
        for u in self.ordered(units) {
            specs.push([u.id, u.module_name, u.cls_name, u.plugin, u.node_args, u.overrides])
            let p = u.priority
            if p != null and p.ordinal() > prio.ordinal() { prio = p }
            self.running[u.id] = _Running(u)
        }
        let iso = spawn_with(
            app_isolate,
            [c, specs, self.plan.sealed, self.reports, self.go],
            name: iso_name,
            priority: prio
        )
        for u in units { self.running[u.id].isolate = iso }
        return units.len()
    }

    fn start_pending(self, now: int) -> void {
        var waiting: list[(Unit, int)] = []
        var ready_iso: dict[str, list[Unit]] = {}
        for (u, at) in self.pending {
            if now < at or not self.deps_ready(u) {
                waiting.push((u, at))
            } elif u.kind == "process" {
                self.start_process(u)
            } elif u.isolate == "" {
                try {
                    self.build_main(u)
                } catch e: LaunchError {
                    self.say("ERROR", u.name, e.message)
                    self.exit_code = 1
                }
            } else {
                if not ready_iso.has(u.isolate) { ready_iso[u.isolate] = [] }
                ready_iso[u.isolate].push(u)
            }
        }
        for (name, units) in ready_iso.items() {
            var all = true
            for (u, _at) in waiting {
                if u.kind == "inproc" and u.isolate == name { all = false }
            }
            if all {
                self.spawn_isolate(name, units)
            } else {
                for u in units { waiting.push((u, 0)) }
            }
        }
        self.pending = waiting
    }

    fn ordered(self, units: list[Unit]) -> list[Unit] {
        var out: list[Unit] = []
        var seen: dict[str, bool] = {}
        for u in units { self.order_visit(u, units, seen, out) }
        return out
    }

    fn order_visit(
        self,
        u: Unit,
        pool: list[Unit],
        seen: dict[str, bool],
        out: list[Unit]
    ) -> void {
        if seen.has(u.id) { return }
        seen[u.id] = true
        for d in u.after {
            let t = self.plan.find_unit(d)
            if t != null and pool.contains(t) { self.order_visit(t, pool, seen, out) }
        }
        out.push(u)
    }

    fn report(self, msg: any, failures: list[str]) -> void {
        let r = self.running.get(msg[1])
        if r == null { return }
        if msg[0] == "built" {
            if msg[2] {
                self.built(r, msg[3], msg[4], f"isolate '{r.unit.isolate}'")
            } else {
                failures.push(f"{r.unit.origin}: cannot build {r.unit.name}: {msg[3]}")
                r.exit_code = 1
            }
        } elif msg[0] == "stop" {
            for other in self.running.values() {
                if other.isolate != null and
                    r.isolate != null and
                    id(other.isolate) == id(r.isolate) {
                    other.stop = msg[2]
                }
            }
            if self.shutting_down { msg[2].trigger() }
        } elif msg[0] == "died" {
            self.say("ERROR", r.unit.name, f"isolate '{r.unit.isolate}' died: {msg[2]}")
        }
    }

    fn seal(self) -> list[str] {
        let c = self.ctx ?? (throw LaunchError(["no context"]))
        let n = self.node ?? (throw LaunchError(["no launch node"]))
        var problems: list[str] = []
        let g = c.domain.snapshot()
        var pubs: dict[str, list[any]] = {}
        var subs: list[any] = []
        for e in g["endpoints"].values() {
            if e.get("remote") == true { continue }
            let t: str = e["topic"]
            if t.starts_with("rq") or
                t.starts_with("rr") or
                t == "/rosout" or
                t == "/parameter_events" or
                t.contains("/_action/") or
                t.ends_with("/transition_event") {
                continue
            }
            if e["node_name"] == n.get_name() { continue }
            if e["kind"] == "pub" {
                if not pubs.has(t) { pubs[t] = [] }
                pubs[t].push(e)
            } else {
                subs.push(e)
            }
        }
        for s in subs {
            if not pubs.has(s["topic"]) {
                let ns = if s["node_ns"] == "/" { "" } else { s["node_ns"] }
                problems.push(
                    f"sealed app: subscription to {s["topic"]} on {ns}/{s["node_name"]} has no publisher in the app"
                )
            }
        }
        if problems.len() == 0 { c.domain.seal() }
        return problems
    }

    fn poll(self, now: int) -> void {
        var msg_failures: list[str] = []
        loop {
            let (got, msg) = self.reports.try_recv()
            if not got { break }
            self.report(msg, msg_failures)
        }
        for f in msg_failures { self.say("ERROR", "launch", f) }
        self.drain_output()
        for r in self.running.values() {
            if r.exit_code != null { continue }
            if r.process != null {
                let code = r.process.poll()
                if code != null { self.exited(r, code) } else { self.escalate(r, now) }
            } elif r.isolate != null {
                let iso: Isolate = r.isolate
                if not iso.is_alive() {
                    self.exited(r, 0)
                } elif self.shutting_down and now - self.shutdown_at > 15_000_000_000 {
                    self.say(
                        "ERROR",
                        r.unit.name,
                        f"isolate '{r.unit.isolate}' did not stop within 15 s of shutdown; leaving it"
                    )
                    self.exited(r, 1)
                }
            }
        }
        var due: list[Step] = []
        var keep: list[(int, Step)] = []
        for (at, s) in self.timers {
            if at <= now { due.push(s) } else { keep.push((at, s)) }
        }
        self.timers = keep
        for s in due { self.steps(s.steps) }
        if not self.shutting_down {
            self.start_pending(now)
            self.lifecycle_work()
            self.load_work()
        }
    }

    fn lifecycle_work(self) -> void {
        if self.node == null { return }
        for r in self.running.values() {
            let u = r.unit
            if not u.lifecycle or
                not u.autostart or
                self.autostarted.has(u.id) or
                r.exit_code != null {
                continue
            }
            if not self.node_visible(u.node) { continue }
            self.autostarted[u.id] = true
            let target = u.id
            self.change_state(target, "configure", fn() -> void {
                self.change_state(target, "activate")
            })
        }
        if self.change_requests.len() > 0 {
            var later: list[(str, str)] = []
            for (target, transition) in self.change_requests {
                let u = self.plan.find_unit(target)
                let name = if u != null and u.node != "" { u.node } else { target }
                if self.node_visible(name) {
                    self.change_state(target, transition)
                } else {
                    later.push((target, transition))
                }
            }
            self.change_requests = later
        }
    }

    fn node_visible(self, fqn: str) -> bool {
        let n = self.node
        if n == null or fqn == "" { return false }
        for (name, ns) in n.get_node_names_and_namespaces() {
            let full = if ns == "/" { "/" + name } else { ns + "/" + name }
            if full == fqn { return true }
        }
        return false
    }

    fn load_work(self) -> void {
        var later: list[Step] = []
        for s in self.loads {
            let container = if s.target.starts_with("/") { s.target } else { "/" + s.target }
            if not self.node_visible(container) {
                later.push(s)
                continue
            }
            let c = self.client_for(ci.LoadNode, f"{container}/_container/load_node")
            if s.composables.len() > 0 { self.load_one(c, container, s.composables, 0) }
        }
        self.loads = later
    }

    #: Load `specs[i]`, then the next once it answered: launch_ros loads one node at a time.
    fn load_one(self, c: any, container: str, specs: list[ComposableSpec], i: int) -> void {
        let spec = specs[i]
        var params: list[any] = []
        for (k, v) in spec.parameters.items() { params.push(Parameter(k, v).to_parameter_msg()) }
        var extra: list[any] = []
        for (k, v) in spec.extra.items() { extra.push(Parameter(k, v).to_parameter_msg()) }
        let req = ci.LoadNode.Request(
            package_name: spec.module_name,
            plugin_name: spec.plugin,
            node_name: spec.name,
            node_namespace: spec.namespace,
            remap_rules: spec.remaps,
            parameters: params,
            extra_arguments: extra
        )
        c.call_async(req).then(fn(resp: any) -> void {
            self.drain_output()
            if resp.success {
                self.say("INFO", "launch_ros.actions.load_composable_nodes", f"Loaded node '{resp.full_node_name}' in container '{container}'")
            } else {
                self.say("ERROR", "launch_ros.actions.load_composable_nodes", f"Failed to load node '{spec.name}' of type '{spec.plugin}' in container '{container}': {resp.error_message}")
            }
            if i + 1 < specs.len() {
                self.load_one(c, container, specs, i + 1)
            }
        })
    }

    fn exited(self, r: _Running, code: int) -> void {
        r.exit_code = code
        self.drain_output()
        let u = r.unit
        if r.process != null {
            if code == 0 {
                self.say("INFO", u.name, f"process has finished cleanly [pid {r.pid}]")
            } else {
                self.say(
                    "ERROR",
                    u.name,
                    f"process has died [pid {r.pid}, exit code {code}, cmd '{' '.join(u.cmd)}']."
                )
            }
        }
        self.emit("process_exit", u)
        self.emit("execution_complete", u)
        self.steps(u.on_exit)
        if u.respawn and not self.shutting_down {
            self.pending.push((u, monotonic_ns() + int(u.respawn_delay * 1e9)))
        }
    }

    fn escalate(self, r: _Running, now: int) -> void {
        if not r.stopping { return }
        if r.signal_stage == 1 and now >= r.signal_at {
            self.say(
                "ERROR",
                r.unit.name,
                f"process[{r.unit.name}] failed to terminate '{r.unit.sigterm_timeout}' seconds after receiving 'SIGINT', escalating to 'SIGTERM'"
            )
            r.process.signal(SIGTERM)
            r.signal_stage = 2
            r.signal_at = now + int(r.unit.sigkill_timeout * 1e9)
        } elif r.signal_stage == 2 and now >= r.signal_at {
            self.say(
                "ERROR",
                r.unit.name,
                f"process[{r.unit.name}] failed to terminate '{r.unit.sigkill_timeout}' seconds after receiving 'SIGTERM', escalating to 'SIGKILL'"
            )
            r.process.signal(SIGKILL)
            r.signal_stage = 3
        }
    }

    #: Begin shutting down: run shutdown handlers, then signal every process (SIGINT first) and stop
    #: every isolate.
    pub fn begin_shutdown(self, reason: str) -> void {
        if self.shutting_down { return }
        if reason != "interrupted" { self.say("INFO", "launch", f"shutting down: {reason}") }
        self.emit("shutdown", null, text: reason)
        self.shutting_down = true
        self.shutdown_reason = reason
        self.shutdown_at = monotonic_ns()
        self.pending = []
        self.timers = []
        self.loads = []
        let now = monotonic_ns()
        for r in self.running.values() {
            if r.exit_code != null { continue }
            if r.process != null {
                self.say("INFO", r.unit.name, f"sending signal 'SIGINT' to process[{r.unit.name}]")
                r.process.signal(SIGINT)
                r.stopping = true
                r.signal_stage = 1
                r.signal_at = now + int(r.unit.sigterm_timeout * 1e9)
            } elif r.isolate != null {
                if r.stop != null { r.stop.trigger() }
            } else {
                let n = r.node_obj
                if n != null {
                    self.executor.remove_node(n)
                    if not n.is_destroyed() { n.destroy_node() }
                }
                r.exit_code = 0
                self.emit("process_exit", r.unit)
            }
        }
    }

    fn drain_output(self) -> void {
        for r in self.running.values() {
            for s in r.streams { self.drain(r, s) }
        }
    }

    fn drain(self, r: _Running, s: _Stream) -> void {
        s.file.seek(s.offset)
        let data = s.file.read_bytes()
        if data.len() == 0 { return }
        s.offset += data.len()
        let text = s.partial + data.decode()
        let parts = text.split("\n")
        s.partial = parts[parts.len() - 1]
        for i in 0..parts.len() - 1 {
            if s.screen { self.out(s.prefix + parts[i]) }
            self.emit("process_io", r.unit, text: parts[i])
        }
    }
}

fn _has_ros_steps(steps: list[Step]) -> bool {
    for s in steps {
        if s.kind == "change_state" or s.kind == "load" { return true }
        if s.kind == "handler" and s.event == "state_transition" { return true }
        if _has_ros_steps(s.steps) { return true }
        let u = s.unit
        if u != null and _has_ros_steps(u.on_exit) { return true }
    }
    return false
}

fn _shq(text: str) -> str { return "'" + text.replace("'", "'\\''") + "'" }

let _PERL_EXEC: str = "my ($o, $e) = splice(@ARGV, 0, 2); $SIG{INT} = 'DEFAULT'; open(STDOUT, '>>', $o) or die \"$o: $!\\n\"; open(STDERR, '>>', $e) or die \"$e: $!\\n\"; exec { $ARGV[0] } @ARGV or die \"cannot run $ARGV[0]: $!\\n\";"
