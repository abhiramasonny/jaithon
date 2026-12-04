#: Same-host transport between separate jaithon processes: discovery, talker/listener, QoS errors,
#: late joiners, publisher crash cleanup, one publisher to four subscriber processes, and loans.
import jairos as ros
from jairos import Context, Node, QoS, Durability, SingleThreadedExecutor, QoSIncompatibleError, BackPressureError
from jairos.msg.std_msgs import String, Int32, Empty
from jairos.msg.geometry_msgs import Twist
from std.io import Path, read_file
from jairos.testing import claim_test_domain, release_test_domain
from std.os import exe_path, pid, spawn, temp_dir, Process
from std.shm import SharedMemory
from std.time import monotonic_ns
from std.test import assert_eq, assert_true, assert_false

let DOMAIN: int = claim_test_domain()
var _serial = 0

fn peer_script() -> str {
    for line in __prim__.traceback() {
        let at = line.find("test_host.jai")
        if at >= 0 {
            var dir = line.slice(line.find(" (") + 2, at)
            if dir.starts_with("<test ") { dir = dir.slice(6, dir.len()) }
            if not dir.starts_with("/") { dir = __prim__.os_cwd() + "/" + dir }
            return dir + "host_peer.jai"
        }
    }
    throw RuntimeError("cannot locate host_peer.jai")
}

fn prefix() -> str {
    _serial += 1
    return f"/h{pid()}x{_serial}"
}

class Peer {
    pub let process: Process
    pub let report: str

    pub fn init(self, process: Process, report: str) {
        self.process = process
        self.report = report
    }

    #: The value of the first `key` line the peer reported, waiting up to `timeout_ms` for it.
    pub fn expect(self, key: str, timeout_ms: int = 15000) -> str {
        let found = self.values(key, 1, timeout_ms)
        return found[0]
    }

    #: The values of the first `count` `key` lines.
    pub fn values(self, key: str, count: int, timeout_ms: int = 15000) -> list[str] {
        let deadline = monotonic_ns() + timeout_ms * 1_000_000
        loop {
            var out: list[str] = []
            if Path(self.report).exists() {
                let lines = read_file(self.report).split("\n")
                for line in lines.slice(0, lines.len() - 1) {
                    if line.starts_with(key + " ") {
                        out.push(line.slice(key.len() + 1, line.len()))
                    }
                }
            }
            if out.len() >= count { return out }
            if monotonic_ns() > deadline or self.process.poll() != null {
                let text = if Path(self.report).exists() { read_file(self.report) } else { "" }
                throw RuntimeError(
                    f"peer did not report {count} x {key}: {text} {self.process.read_stderr()}"
                )
            }
            __prim__.sleep(0.002)
        }
    }

    #: Wait for the peer to exit (killing it after `timeout_ms`) and return its status.
    pub fn finish(self, timeout_ms: int = 10000) -> int {
        let deadline = monotonic_ns() + timeout_ms * 1_000_000
        while self.process.poll() == null and monotonic_ns() < deadline { __prim__.sleep(0.005) }
        if self.process.poll() == null { self.process.kill() }
        let status = self.process.wait()
        if Path(self.report).exists() { Path(self.report).remove() }
        return status
    }
}

fn start(role: str, pre: str, n: int = 0) -> Peer {
    _serial += 1
    let report = f"{temp_dir()}/jairos_peer_{pid()}_{_serial}.txt"
    let child = spawn([exe_path(), "run", peer_script(), role, f"{DOMAIN}", pre, f"{n}", report])
    child.close_stdin()
    return Peer(child, report)
}

fn spin_until(ex: SingleThreadedExecutor, done: any, timeout_ms: int) -> bool {
    let deadline = monotonic_ns() + timeout_ms * 1_000_000
    while not done() and monotonic_ns() < deadline { ex.spin_once(0.002) }
    return done()
}

fn quit(node: Node, ex: SingleThreadedExecutor, pre: str, peers: int) -> void {
    let q = node.publisher(Empty, pre + "/quit", qos: QoS(depth: 10))
    spin_until(ex, || q.get_subscription_count() >= peers, 5000)
    q.publish(Empty())
    spin_until(ex, || false, 20)
}

fn make() -> (Context, Node, SingleThreadedExecutor) {
    let ctx = Context(args: [], domain_id: DOMAIN, host: true)
    let node = Node("host_test", context: ctx, enable_rosout: false)
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(node)
    return (ctx, node, ex)
}

fn test_talker_to_listener_process_with_fast_discovery() -> void {
    let (ctx, node, ex) = make()
    let pre = prefix()
    let p = node.publisher(String, pre + "/chatter", qos: QoS(depth: 100))
    let child = start("listener", pre, 20)
    assert_true(
        spin_until(ex, || node.count_subscribers(pre + "/chatter") >= 1, 15000),
        "the listener never appeared"
    )
    let seen = monotonic_ns()
    assert_true(
        spin_until(ex, || p.get_subscription_count() == 1, 5000),
        "the listener never matched"
    )
    let created = child.expect("before").to_int() ?? 0
    assert_true(seen - created < 2_000_000_000, f"discovery took {(seen - created) / 1000} us")
    assert_eq(p.link_stats()[0].transport, "shared-memory")
    for i in 0..20 { p.publish(String(data: f"hello {i}")) }
    assert_eq(child.expect("count"), "20")
    assert_eq(child.expect("last"), "hello 19")
    let links = ros.topic_info(node, pre + "/chatter")
    assert_eq(links.len(), 1)
    assert_eq(links[0].kind, "shared-memory")
    assert_eq(links[0].sent, 20)
    assert_eq(links[0].dropped, 0)
    assert_eq(links[0].taken, 20)
    assert_true(
        links[0].age_ms >= 0.0 and links[0].age_max_ms >= links[0].age_ms,
        links[0].counters()
    )
    assert_true(links[0].rate_hz > 0.0, links[0].counters())
    assert_true(links[0].counters().contains("taken 20, age "), links[0].counters())
    let text = ros.describe_topic(node, pre + "/chatter")
    assert_true(text.contains("Subscription count: 1"), text)
    assert_true(text.contains("shared-memory, sent=20"), text)
    quit(node, ex, pre, 1)
    assert_eq(child.finish(), 0)
    ctx.shutdown()
}

fn test_qos_mismatch_across_processes_raises_and_reaches_the_publisher() -> void {
    let (ctx, node, ex) = make()
    let pre = prefix()
    let child = start("best_effort_pub", pre)
    let topic = child.expect("ready")
    assert_true(
        spin_until(ex, || node.count_publishers(topic) >= 1, 5000),
        "the publisher never appeared"
    )
    var message = ""
    try {
        node.subscribe(Int32, topic, |m| null, qos: QoS(depth: 10))
    } catch e: QoSIncompatibleError {
        message = e.message
    }
    assert_true(message.contains("peer_best_effort_pub"), message)
    assert_true(message.contains("RELIABILITY"), message)
    assert_eq(child.expect("incompatible"), "1")
    quit(node, ex, pre, 1)
    assert_eq(child.finish(), 0)
    ctx.shutdown()
}

fn test_late_joiner_gets_transient_local_history_from_another_process() -> void {
    let (ctx, node, ex) = make()
    let pre = prefix()
    let child = start("latched_pub", pre, 8)
    assert_eq(child.expect("ready"), "8")
    var got: list[int] = []
    node.subscribe(
        Int32,
        pre + "/latched",
        |m| got.push(m.data),
        qos: QoS(depth: 10, durability: Durability.TRANSIENT_LOCAL)
    )
    assert_true(spin_until(ex, || got.len() >= 5, 5000), f"got {got}")
    assert_eq(got, [3, 4, 5, 6, 7])
    quit(node, ex, pre, 1)
    assert_eq(child.finish(), 0)
    ctx.shutdown()
}

fn test_publisher_crash_is_reaped_and_reported() -> void {
    let (ctx, node, ex) = make()
    let pre = prefix()
    let child = start("spinning_pub", pre)
    let topic = child.expect("ready")
    var got = 0
    var changes: list[int] = []
    node.subscribe(Int32, topic, fn(m: any) -> void {
        got += 1
    }, qos: QoS(depth: 10), on_liveliness_changed: fn(st: any) -> void {
        changes.push(st.alive_count_change)
    })
    assert_true(spin_until(ex, || got >= 3, 5000), f"got {got}")
    var seg = ""
    for e in ctx.domain.snapshot()["endpoints"].values() {
        if e["topic"] == topic and e["kind"] == "pub" { seg = e["seg"] }
    }
    assert_true(SharedMemory.exists(seg), seg)
    child.process.kill()
    let killed = monotonic_ns()
    child.finish()
    assert_true(spin_until(ex, || changes.contains(-1), 3000), f"liveliness changes {changes}")
    let took = monotonic_ns() - killed
    assert_true(took < 1_000_000_000, f"crash noticed after {took / 1_000_000} ms")
    assert_eq(node.count_publishers(topic), 0)
    assert_false(SharedMemory.exists(seg))
    ctx.shutdown()
}

fn test_one_publisher_feeds_four_subscriber_processes() -> void {
    let (ctx, node, ex) = make()
    let pre = prefix()
    let p = node.publisher(String, pre + "/chatter", qos: QoS(depth: 100))
    var children: list[Peer] = []
    for _i in 0..4 { children.push(start("listener", pre, 50)) }
    assert_true(
        spin_until(ex, || p.get_subscription_count() == 4, 15000),
        "not every listener matched"
    )
    for i in 0..49 { p.publish(String(data: f"hello {i}")) }
    p.publish(String(data: "hello 49 " + "x" * 100000))
    for c in children {
        assert_eq(c.expect("count"), "50")
        assert_eq(c.expect("last"), "hello 49 xxx")
        assert_eq(c.expect("lastlen"), "100009")
    }
    for l in p.link_stats() {
        assert_eq(l.transport, "shared-memory")
        assert_eq(l.sent, 50)
        assert_eq(l.dropped, 0)
    }
    quit(node, ex, pre, 4)
    for c in children { assert_eq(c.finish(), 0) }
    ctx.shutdown()
}

fn test_stalled_keep_all_subscriber_raises_back_pressure() -> void {
    let (ctx, node, ex) = make()
    let pre = prefix()
    let p = node.publisher(Int32, pre + "/stall", qos: QoS(depth: 10, keep_all_timeout: 0.2))
    let child = start("stalled_sub", pre, 1)
    assert_true(
        spin_until(ex, || p.get_subscription_count() == 1, 15000),
        "the subscriber never matched"
    )
    assert_eq(child.expect("ready"), "1")
    var raised = false
    var sent = 0
    try {
        for i in 0..500 {
            p.publish(Int32(data: i))
            sent += 1
        }
    } catch e: BackPressureError {
        raised = true
    }
    assert_true(raised, f"sent {sent} without back-pressure")
    assert_true(sent >= 20, f"raised after {sent}")
    child.finish()
    ctx.shutdown()
}

fn test_stalled_keep_last_subscriber_drops_oldest_and_counts() -> void {
    let (ctx, node, ex) = make()
    let pre = prefix()
    let p = node.publisher(Int32, pre + "/stall", qos: QoS(depth: 10))
    let child = start("stalled_sub", pre, 0)
    assert_true(
        spin_until(ex, || p.get_subscription_count() == 1, 15000),
        "the subscriber never matched"
    )
    assert_eq(child.expect("ready"), "1")
    for i in 0..50 { p.publish(Int32(data: i)) }
    let links = ros.topic_info(node, pre + "/stall")
    assert_eq(links[0].sent, 50)
    assert_eq(links[0].dropped, 45)
    child.finish()
    ctx.shutdown()
}

fn test_clean_shutdown_removes_segments() -> void {
    let (ctx, node, ex) = make()
    let pre = prefix()
    let p = node.publisher(String, pre + "/chatter", qos: QoS(depth: 100))
    let child = start("listener", pre, 1)
    assert_true(
        spin_until(ex, || p.get_subscription_count() == 1, 15000),
        "the listener never matched"
    )
    let seg = ctx.domain.host.segment_for(pre + "/chatter", p.id)
    p.publish(String(data: "x" * 100000))
    assert_eq(child.expect("lastlen"), "100000")
    assert_true(SharedMemory.exists(seg))
    assert_true(SharedMemory.exists(seg + "L1"))
    quit(node, ex, pre, 1)
    child.finish()
    ctx.shutdown()
    assert_false(SharedMemory.exists(seg))
    assert_false(SharedMemory.exists(seg + "L1"))
}

fn test_unchanged_graph_does_not_churn_the_registry() -> void {
    let (ctx, node, ex) = make()
    let p = node.publisher(Int32, prefix() + "/quiet", qos: QoS(depth: 10))
    p.publish(Int32(data: 1))
    let before = str(ctx.domain.snapshot()["host_out"])
    p.publish(Int32(data: 2))
    ctx.domain.update(fn(g: dict[str, any]) -> any { return null })
    ctx.domain.update(fn(g: dict[str, any]) -> any { return null })
    assert_eq(str(ctx.domain.snapshot()["host_out"]), before)
    ctx.shutdown()
}

fn test_loaned_messages_reach_another_process_without_a_copy() -> void {
    let (ctx, node, ex) = make()
    let pre = prefix()
    let p = node.publisher(Twist, pre + "/loan", qos: QoS(depth: 10))
    let child = start("loan_listener", pre, 3)
    assert_true(
        spin_until(ex, || p.get_subscription_count() == 1, 15000),
        "the listener never matched"
    )
    var addresses: list[str] = []
    for i in 0..3 {
        let loan = p.loan_slot()
        let v = loan.f64(0, 6)
        v[0] = float(i)
        v[5] = 0.5
        loan.length = 48
        addresses.push(loan.address())
        p.publish(loan)
    }
    let seen = child.values("loan", 3)
    for i in 0..3 {
        let parts = seen[i].split(" ")
        assert_true(addresses.contains(parts[0]), parts[0])
        assert_eq(parts[1], f"{float(i)}")
        assert_eq(parts[2], "0.5")
    }
    assert_eq(child.expect("copied"), "0")
    assert_eq(child.expect("loans"), "3")
    let stats = ctx.runtime().port.writer_stats(p)
    assert_eq(stats[0], 0)
    assert_eq(stats[1], 3)
    assert_eq(child.finish(), 0)
    ctx.shutdown()
}

fn test_test_domains_are_claimed_exclusively() -> void {
    let a = claim_test_domain()
    let b = claim_test_domain()
    assert_true(a != b and a != DOMAIN and b != DOMAIN)
    release_test_domain(a)
    let c = claim_test_domain()
    assert_true(c != b and c != DOMAIN)
    release_test_domain(b)
    release_test_domain(c)
}
