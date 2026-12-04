#: Contexts and the per-isolate runtime: init and shutdown, the inbox every link and wake-up arrives
#: on, and the refresh that keeps each isolate's endpoints in step with the shared graph.
from std.isolate import Channel, is_main, current_id
from std.os import pid, argv, home_dir
from std.time import monotonic_ns, realtime_ns
from std.io import Path
from .graph import Domain
from .names import RosArgs, parse_ros_args

export { RosArgs }
from .time import TimeSource
from .log import Logger, set_logger_level, set_default_level, parse_severity, set_console_enabled, set_log_file
from .host import host_enabled
from .link import HostGraph, HostPort
from .transport import Inbox
from .network import NetConfig, NetShared, net_config_from_env
from .netsec import net_ciphers
from .security.keystore import SecurityError
from .netd import net_main
from std.isolate import spawn_with
from std.net import UdpSocket, Poller
from .security.guard import Security

#: Inbox entry kind: a message for a subscription.
pub const DATA: int = 0
#: Inbox entry kind: a graph or shutdown wake-up.
pub const WAKE: int = 1
#: Inbox entry kind: a guard condition trigger.
pub const GUARD: int = 2
#: Inbox entry kind: a message from another host (the publisher's gid last).
pub const NET: int = 3
#: Inbox entry kind: samples from another host the network gave up on.
pub const NET_LOST: int = 4

#: Raised when an operation needs a context that is shut down, or a context that was never set up
#: in this isolate.
pub class ContextError extends RuntimeError {
    pub fn init(self, message: str) { super(message) }
}

#: One ROS context: a domain (the shared graph and time source) plus the global arguments. Send a
#: context to another isolate (as a spawn argument) and call `ros.init(context: ctx)` there to join
#: the same graph.
pub class Context {
    pub let domain: Domain
    #: The parsed global `--ros-args`.
    pub let args: RosArgs
    #: Debug mode: published messages are fingerprinted and mutation after publish raises.
    pub let debug: bool
    #: How many inbox entries an isolate buffers before senders drop or wait.
    pub let inbox_capacity: int
    #: The network isolate, or null when this context is off the network.
    pub var net_isolate: any
    #: The enclave this context runs as (`security.guard.Security`), or null with security off.
    pub let security: any
    #: The process log file every isolate of this context appends to, or null.
    pub var log_file: str?

    #: `args` are command-line arguments (ROS arguments go after `--ros-args`). `domain_id`
    #: defaults to `ROS_DOMAIN_ID` or 0; `time` defaults to the real clocks; `debug` defaults to
    #: `JAIROS_DEBUG=1`. `host` joins the host registry so other processes on this machine see the
    #: graph; it defaults to on, except with an injected manual time source (hermetic), with
    #: `ROS_AUTOMATIC_DISCOVERY_RANGE=OFF` or with `JAIROS_HOST=0`. Security follows
    #: `ROS_SECURITY_*` from `security_env` (default: the process environment). `net` puts the
    #: context on the network (see `NetConfig`); it defaults to `network.net_config_from_env()`,
    #: which is off unless `JAIROS_NET` or static peers are set, and is never on for a manual time
    #: source. With security on, network links are admitted, signed and encrypted like shared memory
    #: ones (see `netsec`).
    pub fn init(
        self,
        args: list[str]? = null,
        domain_id: int? = null,
        time: TimeSource? = null,
        debug: bool? = null,
        inbox_capacity: int = 4096,
        host: bool? = null,
        net: NetConfig? = null,
        security_env: dict[str, str]? = null
    ) {
        let env_id = _env_int("ROS_DOMAIN_ID") ?? 0
        let id = domain_id ?? env_id
        if id < 0 or id > 232 { throw ValueError(f"domain id must be 0..232, got {id}") }
        let source = time ?? TimeSource()
        let me = pid()
        var cfg = net
        if cfg == null and not source.is_manual() and host != false { cfg = net_config_from_env() }
        var want_host = host_enabled(host, source.is_manual())
        var tag = __prim__.os_env().get("JAIROS_HOST_TAG") ?? ""
        if cfg != null {
            cfg.resolve_for(id)
            if cfg.tag != "" { tag = cfg.tag }
            if not want_host { cfg = null }
        }
        let graph = if want_host { HostGraph(id, me, tag) } else { null }
        self.domain = Domain(id, source, me, graph)
        self.args = parse_ros_args(args ?? argv())
        self.security = Security.from_env(self.args.enclave, security_env ?? __prim__.os_env())
        if graph != null { graph.security = self.security }
        self.debug = debug ?? __prim__.os_env().get("JAIROS_DEBUG") == "1"
        self.inbox_capacity = inbox_capacity
        self.net_isolate = null
        self.log_file = null
        if cfg != null and graph != null { self.start_net(cfg, graph) }
    }

    fn start_net(self, cfg: NetConfig, graph: HostGraph) -> void {
        let reg = graph.reg
        var networked = false
        for (_slot, owner, rec) in reg.entries() {
            if owner == reg.pid and rec["k"] == "net" and rec.get("host") == null { return }
            if owner != 0 and rec["k"] == "net" and rec.get("host") == null { networked = true }
        }
        if not networked {
            for (slot, owner, rec) in reg.entries() {
                if owner == 0 and rec.get("host") != null { reg.drop_any(slot) }
            }
        }
        let data = UdpSocket(cfg.address.contains(":"))
        data.bind(cfg.address, 0)
        data.set_nonblocking(true)
        try { data.set_recv_buffer(8 * 1024 * 1024) } catch _e: Error { }
        try { data.set_send_buffer(4 * 1024 * 1024) } catch _e2: Error { }
        let key = __prim__.random_u64() & 0x7FFFFFFF | 1
        let poller = Poller()
        let shared = NetShared(
            self.domain.domain_id,
            key,
            cfg.address,
            data.local_addr()[1],
            cfg.mtu,
            data.fd,
            poller.fileno(),
            cfg.fault
        )
        var net_rec: dict[str, any] = {"k": "net", "ip": shared.ip, "port": shared.port, "key": key}
        if self.security != null {
            let ciphers = net_ciphers()
            net_rec["ciph"] = ciphers
            net_rec["nsig"] = self.security.sign_net(
                self.domain.domain_id,
                pid(),
                reg.host_id(),
                shared.ip,
                shared.port,
                key,
                ciphers
            )
        }
        shared.slot = reg.put(net_rec)
        reg.wake_fd = data.fd
        reg.wake_ip = cfg.address
        self.domain.net = shared
        reg.bump()
        self.net_isolate = spawn_with(
            net_main,
            [self, shared, cfg, data, poller],
            name: "jairos-net"
        )
    }

    fn stop_net(self) -> void {
        let shared = self.domain.net
        if shared == null { return }
        shared.stop.store(1)
        let poke = UdpSocket(shared.ip.contains(":"))
        try {
            poke.bind(shared.ip, 0)
            poke.send_to(bytes("w"), shared.ip, shared.port)
        } catch _e: Error {
        } finally {
            poke.close()
        }
        let iso = self.net_isolate
        if iso != null { let _done = iso.join_timeout(1000) }
        if shared.slot >= 0 { self.domain.host.reg.drop(shared.slot) }
        self.domain.host.reg.bump()
    }

    #: True until `shutdown` runs in any isolate.
    pub fn ok(self) -> bool { return self.domain.down.load() == 0 }

    #: Shut the context down everywhere: every executor in every isolate stops, and this isolate's
    #: on-shutdown callbacks run.
    pub fn shutdown(self, reason: str = "user called shutdown") -> void {
        if not self.domain.down.cas(0, 1) { throw ContextError(f"context already shut down") }
        if self.domain.host != null {
            let rt = _runtimes.get(self.domain.key())
            if rt != null and rt.port != null {
                rt.port.flush_net()
                rt.port.close_all()
            }
            self.stop_net()
            self.domain.update(fn(g: dict[str, any]) -> any {
                g["host_down"] = true
                return null
            })
        }
        self.domain.wake_all()
        let rt = _runtimes.get(self.domain.key())
        if rt != null { rt.run_shutdown_callbacks(reason) }
    }

    #: `shutdown` that does nothing when already shut down. Returns whether it shut down.
    pub fn try_shutdown(self, reason: str = "user called shutdown") -> bool {
        if not self.ok() { return false }
        self.shutdown(reason)
        return true
    }

    #: Run `callback(reason)` in this isolate when the context shuts down.
    pub fn on_shutdown(self, callback: any) -> void {
        self.runtime().shutdown_callbacks.push(callback)
    }

    #: This isolate's runtime for this context.
    pub fn runtime(self) -> Runtime {
        let key = self.domain.key()
        let found = _runtimes.get(key)
        if found != null { return found }
        let rt = Runtime(self)
        _runtimes[key] = rt
        return rt
    }

    #: The domain id.
    pub fn get_domain_id(self) -> int { return self.domain.domain_id }
}

fn _env_int(name: str) -> int? {
    let v = __prim__.os_env().get(name)
    if v == null { return null }
    return v.to_int()
}

var _runtimes: dict[int, any] = {}
var _default: Context? = null

#: The state one isolate keeps for one context: its inbox, its live endpoints, timers and guard
#: conditions by id, and the graph version it last refreshed against.
pub class Runtime {
    pub let ctx: Context
    pub let domain: Domain
    #: This isolate's id in the graph.
    pub let rid: int
    pub let inbox: Channel[any]
    #: The host transport of this isolate (`link.HostPort`), or null when the domain is
    #: process-local.
    pub let port: any
    pub var subs: dict[int, any]
    pub var pubs: dict[int, any]
    pub var guards: dict[int, any]
    pub var nodes: list[any]
    pub var shutdown_callbacks: list[any]
    pub var seen_version: int
    #: Arrival counter: the order the events executor runs callbacks in.
    pub var arrivals: int
    #: Bumped when entities are created or destroyed, so executors know to recollect.
    pub var structure: int
    #: Messages queued in this isolate's subscriptions (executors skip the scan at zero).
    pub var backlog: int
    #: Subscriptions that have messages queued, each listed once (`Subscription.listed`), so an
    #: executor pass visits only those.
    pub var ready: list[any]
    #: QoS event callbacks queued on this isolate's endpoints.
    pub var event_backlog: int
    #: Samples consumed on arrival by an `intercept` (completed service calls).
    pub var completions: int
    var shut: bool
    var refreshing: bool
    var timed: list[any]
    var timed_key: int

    pub fn init(self, ctx: Context) {
        self.ctx = ctx
        self.domain = ctx.domain
        self.rid = ctx.domain.next_id()
        let graph = ctx.domain.host
        if graph != null {
            let reg = graph.reg
            let box = Inbox(ctx.inbox_capacity, reg, reg.claim_runtime())
            self.inbox = box
            self.port = HostPort(self, graph, box)
        } else {
            self.inbox = Channel[any](capacity: ctx.inbox_capacity)
            self.port = null
        }
        self.subs = {}
        self.pubs = {}
        self.guards = {}
        self.nodes = []
        self.shutdown_callbacks = []
        self.seen_version = -1
        self.arrivals = 0
        self.structure = 0
        self.backlog = 0
        self.ready = []
        self.event_backlog = 0
        self.completions = 0
        self.shut = false
        self.refreshing = false
        self.timed = []
        self.timed_key = -1
        let rid = self.rid
        let inbox = self.inbox
        let isolate = current_id()
        ctx.domain.update(fn(g: dict[str, any]) -> any {
            g["inboxes"][rid] = inbox
            g["isolates"][rid] = isolate
            return null
        })
    }

    #: The next arrival number.
    pub fn arrival(self) -> int {
        self.arrivals += 1
        return self.arrivals
    }

    #: Run on-shutdown callbacks once.
    pub fn run_shutdown_callbacks(self, reason: str) -> void {
        if self.shut { return }
        self.shut = true
        for cb in self.shutdown_callbacks { cb(reason) }
    }

    #: Raise unless the context is still up.
    pub fn check_ok(self) -> void {
        if not self.ctx.ok() {
            self.run_shutdown_callbacks("context shut down")
            throw ContextError("the context is shut down")
        }
    }

    fn dispatch(self, entry: any) -> void {
        let kind = entry[0]
        if kind == DATA {
            let sub = self.subs.get(entry[1])
            if sub != null { sub.receive_remote(entry) }
        } elif kind == GUARD {
            let g = self.guards.get(entry[1])
            if g != null { g.set_triggered() }
        } elif kind == NET {
            let sub = self.subs.get(entry[1])
            if sub != null { sub.enqueue(entry.slice(0, 10), entry[10]) }
        } elif kind == NET_LOST {
            let sub = self.subs.get(entry[1])
            if sub != null { sub.note_lost(entry[2]) }
        }
    }

    #: Bring every local endpoint up to date with the graph if it changed.
    pub fn refresh(self) -> void {
        if self.port != null { self.domain.snapshot() }
        let v = self.domain.version.load()
        if v == self.seen_version or self.refreshing { return }
        self.refreshing = true
        try {
            let g = self.domain.snapshot()
            self.seen_version = v
            for p in self.pubs.values() { p.refresh(g) }
            for s in self.subs.values() { s.refresh(g) }
        } finally {
            self.refreshing = false
        }
    }

    #: Drain the inbox without blocking, then refresh. Returns how many entries arrived.
    pub fn pump(self) -> int {
        var n = 0
        loop {
            let (got, entry) = self.inbox.try_recv()
            if not got { break }
            self.dispatch(entry)
            n += 1
        }
        if self.port != null { n += self.port.drain() }
        self.refresh()
        return n
    }

    #: Block until an inbox entry arrives or the steady clock reaches `until_ns` (negative waits
    #: forever, `null` does not block), then pump. With a manual time source the wait is at most
    #: `real_cap_ns` of real time.
    pub fn wait(self, until_ns: int, real_cap_ns: int = 50_000_000) -> int {
        if self.port != null { return self.port.wait(until_ns) }
        let time = self.domain.time
        if time.is_manual() {
            let (got, entry) = self.inbox.recv_timeout(max(0, real_cap_ns // 1_000_000))
            if not got { return self.pump() }
            self.dispatch(entry)
            return self.pump() + 1
        }
        loop {
            if not self.ctx.ok() { return 0 }
            let now = monotonic_ns()
            let left = if until_ns < 0 { 100_000_000 } else { until_ns - now }
            if left <= 0 { return self.pump() }
            if left >= 2_500_000 {
                let (got, entry) = self.inbox.recv_timeout((left - 2_000_000) // 1_000_000)
                if got {
                    self.dispatch(entry)
                    return self.pump() + 1
                }
            } else {
                let (got, entry) = self.inbox.try_recv()
                if got {
                    self.dispatch(entry)
                    return self.pump() + 1
                }
                time.sleep_until(min(until_ns, now + 250_000))
            }
            if self.domain.version.load() != self.seen_version {
                self.refresh()
                return 0
            }
        }
    }

    #: Run QoS timing checks (deadlines, liveliness) and return the earliest steady time a check is
    #: next due, or -1.
    pub fn check_timing(self) -> int {
        let key = self.seen_version * 1_000_003 + self.pubs.len() * 1009 + self.subs.len()
        if key != self.timed_key {
            self.timed_key = key
            var timed: list[any] = []
            for p in self.pubs.values() { if p.timed() { timed.push(p) } }
            for s in self.subs.values() { if s.timed() { timed.push(s) } }
            self.timed = timed
        }
        if self.timed.len() == 0 { return -1 }
        let now = self.domain.time.steady_ns()
        var next = -1
        for e in self.timed {
            let t = e.check_timing(now)
            if t >= 0 and (next < 0 or t < next) { next = t }
        }
        return next
    }
}

#: rclpy's `init`: set up the default context of this isolate. `args` are the command-line arguments (default
#: `std.os.argv()`); `context` joins a context created in another isolate. Logging options from the
#: arguments (`--log-level`, `--disable-stdout-logs`) take effect here.
pub fn init(
    args: list[str]? = null,
    context: Context? = null,
    domain_id: int? = null,
    time: TimeSource? = null,
    debug: bool? = null
) -> Context {
    if _default != null and _default.ok() and context == null {
        throw ContextError(
            "ros.init() was already called in this isolate; call ros.shutdown() first"
        )
    }
    let ctx = context ?? Context(args, domain_id, time, debug)
    for (name, level) in ctx.args.log_levels {
        if name == "" {
            set_default_level(parse_severity(level))
        } else {
            set_logger_level(name, parse_severity(level))
        }
    }
    set_console_enabled(ctx.args.stdout_logs)
    if context == null and ctx.args.external_lib_logs {
        try {
            ctx.log_file = _open_log_file(ctx.args)
        } catch e: ContextError {
            ctx.shutdown("logging setup failed")
            throw e
        }
    }
    set_log_file(ctx.log_file)
    ctx.runtime()
    _default = ctx
    return ctx
}

#: rcl_logging_spdlog's file: `<ROS_LOG_DIR, else $ROS_HOME/log, else ~/.ros/log>/<name>_<pid>_<ms>.log`,
#: where name is `--log-file-name` or the program's file stem.
fn _open_log_file(args: RosArgs) -> str {
    if args.log_config_file != null {
        throw ContextError(
            "failed to configure logging: spdlog logging backend doesn't currently support external configuration"
        )
    }
    let env = __prim__.os_env()
    let explicit = env.get("ROS_LOG_DIR") ?? ""
    let home = env.get("ROS_HOME") ?? ""
    let dir = if explicit != "" {
        explicit
    } elif home != "" {
        f"{home}/log"
    } else {
        f"{home_dir()}/.ros/log"
    }
    Path(dir).mkdir(parents: true, exist_ok: true)
    let prog = argv()
    let name = args.log_file_name ?? (if prog.len() > 0 { Path(prog[0]).stem() } else { "jaithon" })
    return f"{dir}/{name}_{pid()}_{realtime_ns() // 1_000_000}.log"
}

#: The default context of this isolate, created on first use in the main isolate. Other isolates
#: must join one with `init(context: ctx)` first, so a node never silently lands in a separate graph.
pub fn default_context() -> Context {
    let d = _default
    if d != null { return d }
    if not is_main() {
        throw ContextError(
            "this isolate has no ROS context: pass the context to the spawned function and call ros.init(context: ctx) there"
        )
    }
    return init()
}

#: Is the default context (or `context`) still up?
pub fn ok(context: Context? = null) -> bool {
    let c = context ?? _default
    if c == null { return false }
    return c.ok()
}

#: Shut down `context` (default: this isolate's default context).
pub fn shutdown(context: Context? = null, reason: str = "user called shutdown") -> void {
    let c = context ?? _default
    if c == null { throw ContextError("ros.shutdown() before ros.init()") }
    c.shutdown(reason)
    if context == null or _default != null and id(context) == id(_default) { _default = null }
}

#: Forget this isolate's default context without shutting it down (for tests that make several).
pub fn reset_default() -> void { _default = null }
