#: `jros doctor` (and `jros wtf`): checks of the host registry, stale shared memory, QoS mismatches,
#: the clock, discovery settings and the platform, with `ros2 doctor`'s report layout.
import std.os as os
from std.io import Path
from jairos.host import registry_name
from jairos.names import node_fqn
from .args import Parser, eprint
from .graphview import GraphView, snapshot, domain_id

const MAGIC: int = 0x4A524731
const ENT_BASE: int = 4096 + 1024 * 64
const ENT_BYTES: int = 2048
const RT_BASE: int = 4096
const SIZE: int = ENT_BASE + 4096 * ENT_BYTES

class _Check {
    pub let name: str
    pub var errors: list[str]
    pub var warnings: list[str]
    pub var report: list[(str, str)]

    fn init(self, name: str) {
        self.name = name
        self.errors = []
        self.warnings = []
        self.report = []
    }

    #: Add one `key : value` row to the report.
    pub fn add(self, key: str, value: any) -> void { self.report.push((key, str(value))) }
}

fn _raw_registry(c: _Check) -> bool {
    let name = registry_name(domain_id())
    let h = __prim__.shm_open(name, 0, 0)
    c.add("registry", name)
    if h < 0 {
        c.add("status", "absent (no jaiROS process has joined this domain yet)")
        return false
    }
    let size = __prim__.shm_size(h)
    c.add("size", f"{size} bytes")
    let magic = __prim__.shm_load_u32(h, 0)
    c.add("magic", f"0x{magic:08x}")
    c.add("layout version", __prim__.shm_load_u32(h, 4))
    if size < SIZE {
        c.errors.push(
            f"{name} is {size} bytes; this build needs {SIZE}. Stop every jaiROS process and unlink it"
        )
    }
    if magic != MAGIC {
        c.errors.push(
            f"{name} has magic 0x{magic:08x}, not 0x{MAGIC:08x}: a different or damaged layout"
        )
    }
    if size < SIZE or magic != MAGIC {
        __prim__.shm_close(h)
        return false
    }
    c.add("graph changes", __prim__.shm_load_u64(h, 16))
    var runtimes = 0
    var pids: dict[int, bool] = {}
    var dead_runtimes = 0
    for i in 0..__prim__.shm_load_u64(h, 24) {
        let at = RT_BASE + i * 64
        if __prim__.shm_load_u32(h, at) != 1 { continue }
        runtimes += 1
        let p = __prim__.shm_load_u64(h, at + 16)
        if __prim__.shm_pid_alive(p) { pids[p] = true } else { dead_runtimes += 1 }
    }
    var live = 0
    var stale = 0
    for i in 0..__prim__.shm_load_u64(h, 32) {
        let at = ENT_BASE + i * ENT_BYTES
        if __prim__.shm_load_u32(h, at) != 1 { continue }
        live += 1
        if not __prim__.shm_pid_alive(__prim__.shm_load_u64(h, at + 8)) { stale += 1 }
    }
    __prim__.shm_close(h)
    c.add("live processes", pids.len())
    c.add("runtime slots in use", f"{runtimes} of 1024")
    c.add("entries in use", f"{live} of 4096")
    if dead_runtimes > 0 or stale > 0 {
        c.warnings.push(
            f"{dead_runtimes} runtime slot(s) and {stale} entr(ies) belong to processes that exited; the next jaiROS process reaps them"
        )
    }
    if live > 3600 { c.warnings.push(f"the registry is {live * 100 // 4096}% full") }
    return true
}

fn _segments(c: _Check, g: GraphView) -> void {
    var named: dict[str, int] = {}
    for (owner, seg) in g.segments { named[seg] = owner }
    c.add("publisher segments", named.len())
    for (seg, owner) in named.items() {
        if not __prim__.shm_pid_alive(owner) {
            c.warnings.push(f"segment {seg} belongs to exited process {owner}")
        }
    }
    let dev = Path("/dev/shm")
    if not dev.is_dir() {
        c.add(
            "orphan scan",
            "not available on this platform (no /dev/shm); checked registry segments only"
        )
        return
    }
    let prefix = f"jairos.{domain_id()}."
    var orphans = 0
    for f in dev.list() {
        let n = f.name()
        if not n.starts_with(prefix) or n.ends_with("registry") { continue }
        var base = "/" + n
        let large = base.rfind("L")
        if large > prefix.len() { base = base.slice(0, large) }
        if not named.has(base) {
            orphans += 1
            c.warnings.push(
                f"/{n} has no publisher in the registry (left by a crashed process); remove it with std.shm SharedMemory.unlink"
            )
        }
    }
    c.add("orphan segments", orphans)
}

fn _qos(c: _Check, g: GraphView, compat: list[(str, str, str, str)]) -> void {
    var topics: list[str] = []
    for e in g.topic_endpoints() { if not topics.contains(e["topic"]) { topics.push(e["topic"]) } }
    for topic in sorted(topics) {
        for l in g.links(topic) {
            let status = if l.kind.starts_with("incompatible") { l.kind } else { "OK" }
            compat.push((topic, l.publisher, l.subscription, status))
            if status != "OK" {
                c.errors.push(f"{topic}: {l.publisher} -> {l.subscription} is {l.kind}")
            }
            if l.dropped > 0 or l.rejected > 0 {
                c.warnings.push(
                    f"{topic}: {l.publisher} -> {l.subscription} ({l.kind}): {l.counters()}"
                )
            }
        }
    }
    let policies = [
        "INVALID",
        "DURABILITY",
        "DEADLINE",
        "LIVELINESS",
        "RELIABILITY",
        "HISTORY",
        "LIFESPAN",
        "DEPTH",
        "LIVELINESS_LEASE_DURATION",
        "AVOID_ROS_NAMESPACE_CONVENTIONS",
    ]
    for rec in g.incompat {
        let at = int(rec["policy"])
        let policy = if at >= 0 and at < policies.len() { policies[at] } else { str(rec["policy"]) }
        var mine = ""
        var theirs = ""
        for e in g.endpoints {
            if e["pid"] == rec["pid"] and mine.is_empty() {
                mine = node_fqn(e["node_name"], e["node_ns"])
            }
            if e["pid"] == int(rec["target_pid"]) and e["id"] == int(rec["target"]) {
                theirs = f"{node_fqn(e["node_name"], e["node_ns"])} on {e["topic"]}"
            }
        }
        let other = if theirs.is_empty() {
            f"an endpoint of process {rec["target_pid"]} that was refused"
        } else {
            theirs
        }
        c.errors.push(
            f"QoS mismatch ({policy}): {other} and an endpoint of {mine} (process {rec["pid"]}) cannot match, {rec["count"]} time(s)"
        )
    }
}

fn _clock(c: _Check, g: GraphView) -> void {
    let pubs = g.on_topic("/clock", "pub")
    let subs = g.on_topic("/clock", "sub")
    c.add("/clock publishers", pubs.len())
    c.add("/clock subscribers (nodes with use_sim_time)", subs.len())
    if pubs.len() > 1 {
        c.errors.push(
            f"/clock has {pubs.len()} publishers ({", ".join(pubs.map(|e| node_fqn(e["node_name"], e["node_ns"])))}); simulated time jumps between them"
        )
    }
    if subs.len() > 0 and pubs.len() == 0 {
        c.warnings.push(
            f"{subs.len()} node(s) use simulated time but nothing publishes /clock; their clocks stand still"
        )
    }
}

fn _network(c: _Check) -> void {
    let raw = os.env("ROS_DOMAIN_ID")
    c.add("ROS_DOMAIN_ID", raw ?? "(unset, 0)")
    if raw != null {
        let n = raw.to_int()
        if n == null or n < 0 or n > 232 { c.errors.push(f"ROS_DOMAIN_ID={raw} is not 0..232") }
    }
    let range = os.env("ROS_AUTOMATIC_DISCOVERY_RANGE") ?? "(unset, SUBNET)"
    c.add("ROS_AUTOMATIC_DISCOVERY_RANGE", range)
    if range.upper() == "OFF" {
        c.warnings.push(
            "ROS_AUTOMATIC_DISCOVERY_RANGE=OFF keeps every process to itself: no host registry"
        )
    }
    let peers = os.env("ROS_STATIC_PEERS") ?? ""
    let jpeers = os.env("JAIROS_PEERS") ?? ""
    c.add("ROS_STATIC_PEERS", if peers.is_empty() { "(unset)" } else { peers })
    c.add("JAIROS_PEERS", if jpeers.is_empty() { "(unset)" } else { jpeers })
    if not peers.is_empty() or not jpeers.is_empty() {
        c.warnings.push(
            "static peers are set, but jaiROS discovery is same-host only in this build; other hosts are not reached"
        )
    }
    if (os.env("ROS_LOCALHOST_ONLY") ?? "") == "1" {
        c.warnings.push(
            "ROS_LOCALHOST_ONLY is deprecated; use ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST"
        )
    }
    if (os.env("JAIROS_HOST") ?? "1") == "0" {
        c.warnings.push("JAIROS_HOST=0 turns host discovery off for every process that sees it")
    }
    c.add("discovery", "same host, shared memory registry")
}

fn _platform(c: _Check) -> void {
    c.add("system", os.platform())
    c.add("cpu count", os.cpu_count())
    c.add("jaithon", os.exe_path())
    c.add("jaiROS", "jazzy-compatible (distribution name: jazzy)")
}

fn _topics(c: _Check, g: GraphView) -> void {
    for (topic, _types) in g.topics(false) {
        let p = g.on_topic(topic, "pub").len()
        let s = g.on_topic(topic, "sub").len()
        c.add("topic", topic)
        c.add("publisher count", p)
        c.add("subscriber count", s)
        if p > 0 and s == 0 and topic != "/rosout" and topic != "/parameter_events" {
            c.warnings.push(f"Publisher without subscriber detected on {topic}.")
        }
        if s > 0 and p == 0 and topic != "/parameter_events" {
            c.warnings.push(f"Subscriber without publisher detected on {topic}.")
        }
    }
}

fn _print_report(title: str, rows: list[(str, str)]) -> void {
    print("")
    print(f"   {title}")
    var width = 0
    for (k, _v) in rows { width = max(width, k.len()) }
    for (k, v) in rows { print(f"{k.pad_right(width + 1)}: {v}") }
}

#: `jros doctor [-h] [--report | --report-fail] [--include-warning]`.
pub fn main_doctor(args: list[str]) -> int {
    let p = Parser("jros doctor", "Check jaiROS setup and other potential issues")
    p.flag("--report -r", "report", help: "Print all reports")
    p.flag("--report-fail -rf", "report_fail", help: "Print reports of failed checks only")
    p.flag(
        "--include-warning -iw",
        "include_warning",
        help: "Include warnings as failed checks. Warnings are ignored by default"
    )
    let a = p.parse(args)
    if a == null { return p.status }
    let registry = _Check("registry")
    let present = _raw_registry(registry)
    let segments = _Check("shared memory")
    let qos = _Check("qos compatibility")
    let clock = _Check("clock")
    let topics = _Check("topic")
    var compat: list[(str, str, str, str)] = []
    if present {
        let g = snapshot()
        _segments(segments, g)
        _qos(qos, g, compat)
        _clock(clock, g)
        _topics(topics, g)
    }
    let network = _Check("network")
    _network(network)
    let platform = _Check("platform")
    _platform(platform)
    let checks: list[_Check] = [network, platform, registry, segments, qos, clock, topics]
    var failed: list[str] = []
    for c in checks {
        for w in c.warnings { eprint(f"UserWarning: {w}") }
        for e in c.errors { eprint(f"UserWarning: ERROR: {e}") }
        if c.errors.len() > 0 or a["include_warning"] and c.warnings.len() > 0 {
            failed.push(c.name)
        }
    }
    if a["report"] or a["report_fail"] {
        for c in checks {
            if a["report_fail"] and not failed.contains(c.name) { continue }
            if c.name == "qos compatibility" {
                var rows: list[(str, str)] = []
                for (topic, pub_, sub, status) in compat {
                    rows.push(("topic", topic))
                    rows.push(("publisher", pub_))
                    rows.push(("subscriber", sub))
                    rows.push(("compatibility status", status))
                }
                _print_report("QOS COMPATIBILITY LIST", rows)
            } elif c.name == "topic" {
                _print_report("TOPIC LIST", c.report)
            } else {
                _print_report(c.name.upper() + (if c.name == "network" {
                    " CONFIGURATION"
                } elif c.name == "platform" {
                    " INFORMATION"
                } else {
                    ""
                }), c.report)
            }
        }
    }
    if failed.len() == 0 {
        print("")
        print(f"All {checks.len()} checks passed\n")
        return 0
    }
    print("")
    print(f"{failed.len()}/{checks.len()} check(s) failed")
    print(f"Failed modules:  {" ".join(failed)}")
    return 1
}
