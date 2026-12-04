#: The network transport end to end between two simulated hosts on 127.0.0.1, or a real second machine
#: over ssh with JAIROS_TEST_REMOTE=user@host:dir, JAIROS_TEST_LOCAL_IP and JAIROS_TEST_REMOTE_IP.
import jairos as ros
from jairos.testing import claim_test_domain
from jairos import Context, Node, QoS, Durability, History, Liveliness, SingleThreadedExecutor, NetConfig
from jairos import QoSIncompatibleError, TypeMismatchError, BackPressureError, ActionClient
from jairos.msg.std_msgs import String, Int32, Empty, UInt8MultiArray, MultiArrayLayout
from jairos.msg.example_interfaces import AddTwoInts, Fibonacci
from jairos.msg.sensor_msgs import Image
from jairos.msg.tf2_msgs import TFMessage
from jairos.tf2.buffer import BufferCore
from jairos.host import registry_name, HostRegistry, host_enabled
from jairos.network import net_config_from_env, parse_peer
from std.io import Path, read_file
from std.net import UdpSocket
from std.os import exe_path, pid, spawn, temp_dir, environ, set_env, env, Process
from std.shm import SharedMemory
from std.time import monotonic_ns
from std.test import assert_eq, assert_true, assert_false

var _serial = 0
let REMOTE = env("JAIROS_TEST_REMOTE") ?? ""
let LOCAL_IP = env("JAIROS_TEST_LOCAL_IP") ?? "127.0.0.1"
let REMOTE_IP = env("JAIROS_TEST_REMOTE_IP") ?? "127.0.0.1"

fn peer_script() -> str {
    for line in __prim__.traceback() {
        let at = line.find("test_net.jai")
        if at >= 0 {
            var dir = line.slice(line.find(" (") + 2, at)
            if dir.starts_with("<test ") { dir = dir.slice(6, dir.len()) }
            if not dir.starts_with("/") { dir = __prim__.os_cwd() + "/" + dir }
            return dir + "net_peer.jai"
        }
    }
    throw RuntimeError("cannot locate net_peer.jai")
}

fn forget(name: str) -> void {
    if SharedMemory.exists(name) { SharedMemory.unlink(name) }
}

let PORT_DOMAIN: int = claim_test_domain()
var _ports = 0

#: A discovery port for this test file: below every ephemeral range (so no socket bound to port 0
#: anywhere can take it between choosing and binding) and inside a block only this file uses,
#: picked by the test domain it claimed.
fn free_port() -> int {
    _ports = (_ports + 1) % 64
    return 20000 + (PORT_DOMAIN - 100) * 64 + _ports
}

fn ssh_command(remote: str) -> list[str] {
    let home = env("HOME") ?? ""
    return [
        "ssh",
        "-o",
        "IdentityAgent=none",
        "-i",
        f"{home}/.ssh/id_ed25519",
        "-o",
        "BatchMode=yes",
        remote,
    ]
}

class Peer {
    pub let process: Process
    pub let report: str
    pub let tag: str
    pub let domain: int
    pub let pattern: str

    pub fn init(self, process: Process, report: str, tag: str, domain: int, pattern: str) {
        self.process = process
        self.report = report
        self.tag = tag
        self.domain = domain
        self.pattern = pattern
    }

    #: Kill the peer process (on the remote machine too) without letting it say goodbye.
    pub fn kill(self) -> void {
        if REMOTE != "" {
            let at = REMOTE.find(":")
            let k = spawn(
                ssh_command(REMOTE.slice(0, at)) +
                    [f"pkill -9 -f '[n]{self.pattern.slice(1, self.pattern.len())}'"]
            )
            k.close_stdin()
            k.wait()
        }
        self.process.kill()
    }

    pub fn expect(self, key: str, timeout_ms: int = 20000) -> str {
        let deadline = monotonic_ns() + timeout_ms * 1_000_000
        loop {
            if Path(self.report).exists() {
                let lines = read_file(self.report).split("\n")
                for line in lines.slice(0, lines.len() - 1) {
                    if line.starts_with(key + " ") { return line.slice(key.len() + 1, line.len()) }
                }
            }
            if monotonic_ns() > deadline or self.process.poll() != null {
                let text = if Path(self.report).exists() { read_file(self.report) } else { "" }
                throw RuntimeError(
                    f"peer did not report {key}: {text} {self.process.read_stderr()}"
                )
            }
            __prim__.sleep(0.002)
        }
    }

    pub fn finish(self, timeout_ms: int = 10000) -> int {
        let deadline = monotonic_ns() + timeout_ms * 1_000_000
        while self.process.poll() == null and monotonic_ns() < deadline { __prim__.sleep(0.005) }
        if self.process.poll() == null {
            print("KILLED", read_file(self.report))
            self.process.kill()
        }
        let status = self.process.wait()
        if Path(self.report).exists() { Path(self.report).remove() }
        if self.tag != "" { forget(registry_name(self.domain, self.tag)) }
        return status
    }
}

#: One test's pair of simulated hosts: this process (host A) and a child process (host B).
class Hosts {
    pub let domain: int
    pub let port_a: int
    pub let port_b: int
    pub let tag_a: str
    pub let tag_b: str
    pub let lease_ms: int

    pub fn init(self, lease_ms: int = 5000) {
        _serial += 1
        self.domain = 100 + (pid() * 7 + _serial) % 120
        self.lease_ms = lease_ms
        if REMOTE != "" {
            self.port_a = 7700 + 2 * self.domain
            self.port_b = self.port_a
            self.tag_a = ""
            self.tag_b = ""
            return
        }
        self.port_a = free_port()
        self.port_b = free_port()
        self.tag_a = f"na{pid() % 100000}x{_serial}"
        self.tag_b = f"nb{pid() % 100000}x{_serial}"
    }

    pub fn context(self, peers: bool = true) -> Context {
        let peer_list = if peers { [f"{REMOTE_IP}:{self.port_b}"] } else { [] }
        let cfg = NetConfig(
            address: LOCAL_IP,
            port: self.port_a,
            peers: peer_list,
            tag: self.tag_a,
            lease_ms: self.lease_ms
        )
        return Context(args: [], domain_id: self.domain, net: cfg)
    }

    pub fn start(self, role: str, pre: str, n: int = 0, extra: dict[str, str] = {}) -> Peer {
        _serial += 1
        let report = f"{temp_dir()}/jairos_net_{pid()}_{_serial}.txt"
        var env = environ()
        env["JAIROS_NET"] = "127.0.0.1"
        env["JAIROS_DISCOVERY_PORT"] = f"{self.port_b}"
        env["JAIROS_PEERS"] = f"127.0.0.1:{self.port_a}"
        env["JAIROS_NET_MULTICAST"] = "0"
        env["JAIROS_HOST_TAG"] = self.tag_b
        env["JAIROS_NET_LEASE_MS"] = f"{self.lease_ms}"
        for (k, v) in extra.items() { env[k] = v }
        let pattern = f"net_peer.jai {role} {self.domain} {pre} "
        if REMOTE != "" {
            let at = REMOTE.find(":")
            var vars = f"JAIROS_NET={REMOTE_IP} JAIROS_PEERS={LOCAL_IP} JAIROS_NET_LEASE_MS={self.lease_ms} JAIROS_NET_MULTICAST=0"
            for (k, v) in extra.items() { vars = vars + f" {k}={v}" }
            let line = f"cd {REMOTE.slice(at + 1, REMOTE.len())} && {vars} ./jaithon run packages/jairos/tests/net_peer.jai {role} {self.domain} {pre} {n} -"
            let ssh = " ".join(ssh_command(REMOTE.slice(0, at)))
            let child = spawn(["sh", "-c", f"{ssh} \"{line}\" > {report} 2>&1"])
            child.close_stdin()
            return Peer(child, report, "", self.domain, pattern)
        }
        let child = spawn(
            [
                exe_path(),
                "run",
                peer_script(),
                role,
                f"{self.domain}",
                pre,
                f"{n}",
                report,
            ],
            environment: env
        )
        child.close_stdin()
        return Peer(child, report, self.tag_b, self.domain, pattern)
    }

    pub fn close(self, ctx: Context) -> void {
        if ctx.ok() { ctx.shutdown() }
        forget(registry_name(self.domain, self.tag_a))
    }
}

fn spin_until(ex: SingleThreadedExecutor, done: any, timeout_ms: int) -> bool {
    let deadline = monotonic_ns() + timeout_ms * 1_000_000
    while not done() and monotonic_ns() < deadline { ex.spin_once(0.002) }
    return done()
}

fn setup(h: Hosts) -> (Context, Node, SingleThreadedExecutor) {
    let ctx = h.context()
    let node = Node("net_test", context: ctx, enable_rosout: false)
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(node)
    return (ctx, node, ex)
}

fn quit(node: Node, ex: SingleThreadedExecutor, pre: str, peers: int = 1) -> void {
    let q = node.publisher(Empty, pre + "/quit", qos: QoS(depth: 10))
    spin_until(ex, || q.get_subscription_count() >= peers, 10000)
    q.publish(Empty())
    spin_until(ex, || false, 50)
}

fn test_talker_to_listener_on_another_host() -> void {
    let h = Hosts()
    let (ctx, node, ex) = setup(h)
    let pre = "/n"
    let p = node.publisher(String, pre + "/chatter", qos: QoS(depth: 100))
    let child = h.start("listener", pre, 30)
    let started = child.expect("start").to_int() ?? 0
    assert_true(
        spin_until(ex, || p.get_subscription_count() == 1, 20000),
        "the listener never matched"
    )
    let took = monotonic_ns() - started
    assert_true(took < 10_000_000_000, f"discovery took {took // 1_000_000} ms")
    assert_eq(p.link_stats()[0].transport, "network")
    for i in 0..30 { p.publish(String(data: f"hello {i}")) }
    assert_eq(child.expect("count"), "30")
    assert_eq(child.expect("last"), "hello 29")
    assert_eq(child.expect("lost"), "0")
    let links = ros.topic_info(node, pre + "/chatter")
    assert_eq(links.len(), 1)
    assert_eq(links[0].kind, "network")
    assert_eq(links[0].sent, 30)
    assert_true(node.get_node_names().contains("net_listener"), f"{node.get_node_names()}")
    quit(node, ex, pre)
    assert_eq(child.finish(), 0)
    h.close(ctx)
}

fn test_large_messages_are_fragmented_and_reassembled() -> void {
    let h = Hosts()
    let (ctx, node, ex) = setup(h)
    let pre = "/n"
    let p = node.publisher(UInt8MultiArray, pre + "/big", qos: QoS(depth: 4))
    let child = h.start("big", pre, 3)
    assert_true(
        spin_until(ex, || p.get_subscription_count() == 1, 20000),
        "the receiver never matched"
    )
    var sizes: list[int] = []
    for k in 0..3 {
        let size = [1_000_000, 70_000, 1399][k]
        var vals: list[int] = []
        for i in 0..size { vals.push(i * 7 + k & 255) }
        let data = __prim__.bytes_new(vals)
        sizes.push(size)
        p.publish(UInt8MultiArray(MultiArrayLayout(), data))
        spin_until(ex, || false, 30)
    }
    assert_eq(child.expect("count"), "3")
    assert_eq(child.expect("sizes"), f"{sizes}")
    quit(node, ex, pre)
    assert_eq(child.finish(), 0)
    h.close(ctx)
}

fn test_late_joiner_gets_transient_local_history_from_another_host() -> void {
    let h = Hosts()
    let (ctx, node, ex) = setup(h)
    let pre = "/n"
    let child = h.start("latched_pub", pre, 8)
    assert_eq(child.expect("ready"), "8")
    assert_true(
        spin_until(ex, || node.count_publishers(pre + "/latched") >= 1, 20000),
        "the publisher never appeared"
    )
    var got: list[int] = []
    node.subscribe(
        Int32,
        pre + "/latched",
        |m| got.push(m.data),
        qos: QoS(depth: 10, durability: Durability.TRANSIENT_LOCAL)
    )
    assert_true(spin_until(ex, || got.len() >= 5, 10000), f"got {got}")
    assert_eq(got, [3, 4, 5, 6, 7])
    quit(node, ex, pre)
    assert_eq(child.finish(), 0)
    h.close(ctx)
}

fn test_qos_and_type_mismatch_across_hosts_raise() -> void {
    let h = Hosts()
    let (ctx, node, ex) = setup(h)
    let pre = "/n"
    let child = h.start("best_effort_pub", pre)
    let topic = child.expect("ready")
    let typed = h.start("string_pub", pre)
    let typed_topic = typed.expect("ready")
    assert_true(
        spin_until(
            ex,
            || node.count_publishers(topic) >= 1 and node.count_publishers(typed_topic) >= 1,
            20000
        ),
        "the publishers never appeared"
    )
    var message = ""
    try {
        node.subscribe(Int32, topic, |m| null, qos: QoS(depth: 10))
    } catch e: QoSIncompatibleError {
        message = e.message
    }
    assert_true(message.contains("net_best_effort_pub"), message)
    assert_true(message.contains("RELIABILITY"), message)
    assert_eq(child.expect("incompatible", 20000), "1")
    var wrong = ""
    try {
        node.subscribe(Int32, typed_topic, |m| null, qos: QoS(depth: 10))
    } catch e2: TypeMismatchError {
        wrong = e2.message
    }
    assert_true(wrong.contains("std_msgs/msg/String"), wrong)
    quit(node, ex, pre, 2)
    assert_eq(child.finish(), 0)
    assert_eq(typed.finish(), 0)
    h.close(ctx)
}

fn test_stalled_keep_all_subscriber_on_another_host_raises_back_pressure() -> void {
    let h = Hosts()
    let (ctx, node, ex) = setup(h)
    let pre = "/n"
    let p = node.publisher(
        Int32,
        pre + "/stall",
        qos: QoS(depth: 16, history: History.KEEP_ALL, keep_all_timeout: 0.3)
    )
    let child = h.start("stalled_sub", pre)
    assert_true(
        spin_until(ex, || p.get_subscription_count() == 1, 20000),
        "the subscriber never matched"
    )
    child.expect("matched")
    var raised = false
    var sent = 0
    try {
        for i in 0..2000 {
            p.publish(Int32(data: i))
            sent += 1
        }
    } catch e: BackPressureError {
        raised = true
        assert_true(e.message.contains("another host"), e.message)
    }
    assert_true(raised, f"sent {sent} without back-pressure")
    assert_true(sent >= 16 and sent < 2000, f"sent {sent}")
    child.finish()
    h.close(ctx)
}

fn test_service_and_action_across_hosts() -> void {
    let h = Hosts()
    let (ctx, node, ex) = setup(h)
    let pre = "/n"
    let server = h.start("server", pre)
    let acts = h.start("action_server", pre)
    server.expect("ready")
    acts.expect("ready")
    let client = node.client(AddTwoInts, pre + "/add")
    assert_true(client.wait_for_service(20.0), "the service never appeared")
    var sums: list[int] = []
    for i in 0..5 {
        client.call_async(AddTwoInts.Request(a: i, b: 100)).add_done_callback(fn(f: any) -> void {
            sums.push(f.result().sum)
        })
    }
    assert_true(spin_until(ex, || sums.len() == 5, 10000), f"sums {sums}")
    assert_eq(sorted(sums), [100, 101, 102, 103, 104])
    assert_eq(client.call(AddTwoInts.Request(a: 40, b: 2), 5.0).sum, 42)
    let ac = ActionClient(node, Fibonacci, pre + "/fib")
    assert_true(ac.wait_for_server(20.0), "the action server never appeared")
    var feedback = 0
    let goal = ac.send_goal(Fibonacci.Goal(order: 8), feedback_callback: fn(m: any) -> void {
        feedback += 1
    })
    assert_true(goal.accepted, "goal rejected")
    let result = goal.get_result_async()
    ex.spin_until_future_complete(result, 10.0)
    assert_eq(result.result().result.sequence, [0, 1, 1, 2, 3, 5, 8, 13, 21])
    assert_true(spin_until(ex, || feedback > 0, 3000), "no feedback")
    quit(node, ex, pre, 2)
    assert_eq(server.finish(), 0)
    assert_eq(acts.finish(), 0)
    h.close(ctx)
}

fn test_dead_host_disappears_within_the_lease() -> void {
    let h = Hosts(1500)
    let (ctx, node, ex) = setup(h)
    let pre = "/n"
    let child = h.start("talker", pre)
    let topic = child.expect("ready")
    var got = 0
    var changes: list[int] = []
    node.subscribe(String, topic, fn(m: any) -> void {
        got += 1
    }, qos: QoS(depth: 10), on_liveliness_changed: fn(st: any) -> void {
        changes.push(st.alive_count_change)
    })
    assert_true(spin_until(ex, || got >= 3, 20000), f"got {got}")
    child.kill()
    let killed = monotonic_ns()
    child.finish()
    assert_true(spin_until(ex, || changes.contains(-1), 10000), f"liveliness changes {changes}")
    let took = monotonic_ns() - killed
    assert_true(took < 6_000_000_000, f"loss noticed after {took // 1_000_000} ms")
    assert_eq(node.count_publishers(topic), 0)
    h.close(ctx)
}

fn test_deadline_and_manual_liveliness_across_hosts() -> void {
    let h = Hosts()
    let (ctx, node, ex) = setup(h)
    let pre = "/n"
    let child = h.start("manual_pub", pre, 5)
    let topic = child.expect("ready")
    var got = 0
    var missed = 0
    var changes: list[(int, int)] = []
    node.subscribe(Int32, topic, fn(m: any) -> void {
        got += 1
    }, qos: QoS(depth: 10, liveliness: Liveliness.MANUAL_BY_TOPIC, lease: 0.4, deadline: 0.15), on_deadline_missed: fn(st: any) -> void {
        missed = st.total_count
    }, on_liveliness_changed: fn(st: any) -> void {
        changes.push((st.alive_count_change, st.not_alive_count_change))
    })
    assert_true(
        spin_until(ex, || node.count_publishers(topic) == 1, 20000),
        "the publisher was never discovered"
    )
    assert_true(spin_until(ex, || got == 5, 20000), f"got {got} of 5 after discovery")
    assert_true(spin_until(ex, || changes.contains((-1, 1)), 3000), f"liveliness changes {changes}")
    assert_true(spin_until(ex, || missed > 0, 2000), "no deadline missed")
    assert_eq(changes[0], (1, 0))
    quit(node, ex, pre)
    assert_eq(child.finish(), 0)
    h.close(ctx)
}

fn test_speaker_leaving_does_not_drop_its_neighbours() -> void {
    let h = Hosts()
    let (ctx, node, ex) = setup(h)
    let first = h.start("talker", "/s1")
    let topic_1 = first.expect("ready")
    let second = h.start("talker", "/s2")
    let topic_2 = second.expect("ready")
    var got = 0
    var changes: list[int] = []
    node.subscribe(String, topic_2, fn(m: any) -> void {
        got += 1
    }, qos: QoS(depth: 10), on_liveliness_changed: fn(st: any) -> void {
        changes.push(st.alive_count_change)
    })
    assert_true(
        spin_until(ex, || got >= 3 and node.count_publishers(topic_1) == 1, 20000),
        f"got {got}"
    )
    quit(node, ex, "/s1")
    assert_eq(first.finish(), 0)
    assert_true(
        spin_until(ex, || node.count_publishers(topic_1) == 0, 5000),
        "the leaving process stayed"
    )
    let before = got
    spin_until(ex, || false, 1500)
    assert_true(got > before + 10, f"messages stopped: {before} then {got}")
    assert_eq(changes, [1])
    assert_eq(node.count_publishers(topic_2), 1)
    quit(node, ex, "/s2")
    assert_eq(second.finish(), 0)
    h.close(ctx)
}

fn test_image_stream_and_tf_across_hosts() -> void {
    let h = Hosts()
    let (ctx, node, ex) = setup(h)
    let pre = "/n"
    let tf = h.start("tf_pub", pre)
    tf.expect("ready")
    let buffer = BufferCore()
    var transforms = 0
    node.subscribe(TFMessage, "/tf", fn(m: any) -> void {
        for t in m.transforms {
            buffer.set_transform(t, "net", false)
        }
        transforms += 1
    }, qos: QoS(depth: 100))
    let p = node.publisher(
        Image,
        pre + "/image",
        qos: QoS(depth: 4, history: History.KEEP_ALL, keep_all_timeout: 30.0)
    )
    let child = h.start("image_sub", pre, 20)
    assert_true(
        spin_until(ex, || p.get_subscription_count() == 1 and transforms >= 5, 20000),
        f"tf {transforms}"
    )
    let frame = __prim__.bytes_new([9] * (512 * 2048))
    for i in 0..20 {
        p.publish(Image(width: 512, height: 512, encoding: "rgba8", step: 2048, data: frame))
        spin_until(ex, || false, 30)
    }
    assert_eq(child.expect("count"), "20")
    assert_eq(child.expect("size"), f"{512 * 2048}")
    let got = buffer.lookup_transform("map", "base_link", 0)
    assert_true(got.transform.translation.x >= 1.0, f"{got.transform.translation.x}")
    assert_eq(got.transform.translation.y, 2.0)
    quit(node, ex, pre, 2)
    assert_eq(child.finish(), 0)
    assert_eq(tf.finish(), 0)
    h.close(ctx)
}

fn test_imports_left_by_a_crashed_host_are_dropped_at_start() -> void {
    let h = Hosts()
    let reg = HostRegistry(h.domain, pid(), h.tag_a)
    let ghost_host = 12345
    reg.put(
        {
            "k": "net",
            "ip": "127.0.0.1",
            "port": 9,
            "key": 7,
            "host": ghost_host,
            "hpid": 4242,
            "gk": "4242a",
            "gh": "x",
        },
        true
    )
    reg.put(
        {
            "k": "node",
            "id": 1,
            "name": "ghost",
            "ns": "/",
            "enclave": "/",
            "host": ghost_host,
            "hpid": 4242,
            "gk": "4242n1",
            "gh": "y",
        },
        true
    )
    let ctx = h.context(false)
    let node = Node("net_test", context: ctx, enable_rosout: false)
    assert_false(node.get_node_names().contains("ghost"), f"{node.get_node_names()}")
    h.close(ctx)
}

fn test_keep_all_images_cross_a_lossy_link() -> void {
    images_through("drop=10,reorder=10,max=1300")
}

fn test_keep_all_images_cross_a_bottleneck() -> void { images_through("bw=30") }

fn images_through(fault: str) -> void {
    let h = Hosts()
    let cfg = NetConfig(
        address: "127.0.0.1",
        port: h.port_a,
        peers: [f"127.0.0.1:{h.port_b}"],
        tag: h.tag_a
    )
    cfg.fault = fault
    cfg.rate_mbps = 100
    let ctx = Context(args: [], domain_id: h.domain, net: cfg)
    let node = Node("net_test", context: ctx, enable_rosout: false)
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(node)
    let pre = "/n"
    let p = node.publisher(
        Image,
        pre + "/image",
        qos: QoS(depth: 4, history: History.KEEP_ALL, keep_all_timeout: 30.0)
    )
    let child = h.start(
        "image_sub",
        pre,
        6,
        {"JAIROS_NET_FAULT": fault, "JAIROS_NET_RATE_MBPS": "100"}
    )
    assert_true(
        spin_until(ex, || p.get_subscription_count() == 1, 20000),
        "the receiver never matched"
    )
    let frame = __prim__.bytes_new([3] * (512 * 2048))
    for _i in 0..6 {
        p.publish(Image(width: 512, height: 512, encoding: "rgba8", step: 2048, data: frame))
    }
    assert_eq(child.expect("count", 60000), "6")
    assert_eq(child.expect("size"), f"{512 * 2048}")
    quit(node, ex, pre)
    assert_eq(child.finish(), 0)
    h.close(ctx)
}

fn test_hosts_in_a_chain_of_peers_find_each_other() -> void {
    if REMOTE != "" { return }
    let h = Hosts()
    let (ctx, node, ex) = setup(h)
    let middle = h.start("talker", "/m")
    middle.expect("ready")
    let port_c = free_port()
    let tag_c = f"nc{pid() % 10000}"
    let next = h.start(
        "talker",
        "/c",
        0,
        {
            "JAIROS_DISCOVERY_PORT": f"{port_c}",
            "JAIROS_PEERS": f"127.0.0.1:{h.port_b}",
            "JAIROS_HOST_TAG": tag_c,
        }
    )
    next.expect("ready")
    let tag_d = f"nd{pid() % 10000}"
    let far = h.start(
        "talker",
        "/n",
        0,
        {
            "JAIROS_DISCOVERY_PORT": f"{free_port()}",
            "JAIROS_PEERS": f"127.0.0.1:{port_c}",
            "JAIROS_HOST_TAG": tag_d,
        }
    )
    let topic = far.expect("ready")
    var got = 0
    node.subscribe(String, topic, fn(m: any) -> void { got += 1 }, qos: QoS(depth: 10))
    assert_true(spin_until(ex, || got >= 3, 20000), f"got {got} from a host three peer hops away")
    for (who, ns, tag) in [(far, "/n", tag_d), (next, "/c", tag_c)] {
        quit(node, ex, ns)
        who.finish()
        forget(registry_name(h.domain, tag))
    }
    quit(node, ex, "/m")
    assert_eq(middle.finish(), 0)
    h.close(ctx)
}

fn test_talker_to_listener_over_ipv6() -> void {
    if REMOTE != "" { return }
    let h = Hosts()
    let cfg = NetConfig(address: "::1", port: h.port_a, peers: [f"[::1]:{h.port_b}"], tag: h.tag_a)
    let ctx = Context(args: [], domain_id: h.domain, net: cfg)
    let node = Node("net_test", context: ctx, enable_rosout: false)
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(node)
    let child = h.start(
        "talker",
        "/n",
        0,
        {"JAIROS_NET": "::1", "JAIROS_PEERS": f"[::1]:{h.port_a}"}
    )
    let topic = child.expect("ready")
    var got = 0
    node.subscribe(String, topic, fn(m: any) -> void { got += 1 }, qos: QoS(depth: 10))
    assert_true(spin_until(ex, || got >= 3, 20000), f"got {got} over ::1")
    let pubs = node.get_publishers_info_by_topic(topic)
    assert_eq(pubs.len(), 1)
    quit(node, ex, "/n")
    assert_eq(child.finish(), 0)
    h.close(ctx)
}

fn test_other_domains_stay_apart() -> void {
    let h = Hosts()
    let (ctx, node, ex) = setup(h)
    let pre = "/n"
    let child = h.start("talker", pre)
    child.expect("ready")
    let other = Hosts()
    let far = Context(
        args: [],
        domain_id: other.domain,
        net: NetConfig(
            address: "127.0.0.1",
            port: other.port_a,
            peers: [f"127.0.0.1:{h.port_b}"],
            tag: other.tag_a
        )
    )
    let far_node = Node("far", context: far, enable_rosout: false)
    let far_ex = SingleThreadedExecutor(far)
    far_ex.add_node(far_node)
    assert_true(
        spin_until(ex, || node.count_publishers(pre + "/chatter") >= 1, 20000),
        "same domain not seen"
    )
    spin_until(far_ex, || false, 300)
    assert_eq(far_node.count_publishers(pre + "/chatter"), 0)
    other.close(far)
    quit(node, ex, pre)
    assert_eq(child.finish(), 0)
    h.close(ctx)
}

fn loopback_multicast(port: int) -> bool {
    let r = UdpSocket()
    let w = UdpSocket()
    try {
        r.set_reuse_addr()
        r.set_reuse_port()
        r.bind("239.255.74.82", port)
        r.join_multicast("239.255.74.82", "127.0.0.1")
        w.bind("127.0.0.1", 0)
        w.set_multicast_interface("127.0.0.1")
        w.set_multicast_loop(true)
        w.send_to(bytes("probe"), "239.255.74.82", port)
        return r.try_recv(64, 0.5) != null
    } catch _e: Error {
        return false
    } finally {
        r.close()
        w.close()
    }
}

fn test_multicast_scouting_finds_a_host_without_static_peers() -> void {
    if REMOTE != "" or not loopback_multicast(free_port()) { return }
    let h = Hosts()
    let scout = free_port()
    let cfg = NetConfig(address: "127.0.0.1", port: h.port_a, tag: h.tag_a, multicast: true)
    cfg.scout_port = scout
    let ctx = Context(args: [], domain_id: h.domain, net: cfg)
    let node = Node("net_test", context: ctx, enable_rosout: false)
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(node)
    let pre = "/n"
    let child = h.start(
        "talker",
        pre,
        0,
        {
            "JAIROS_PEERS": "",
            "JAIROS_NET_MULTICAST": "1",
            "JAIROS_SCOUT_PORT": f"{scout}",
        }
    )
    child.expect("ready")
    assert_true(
        spin_until(ex, || node.count_publishers(pre + "/chatter") >= 1, 20000),
        "scouting found nothing"
    )
    quit(node, ex, pre)
    assert_eq(child.finish(), 0)
    h.close(ctx)
}

fn test_environment_decides_whether_to_network() -> void {
    let keys = [
        "ROS_AUTOMATIC_DISCOVERY_RANGE",
        "JAIROS_PEERS",
        "ROS_STATIC_PEERS",
        "JAIROS_NET",
        "JAIROS_NET_MULTICAST",
    ]
    var saved: dict[str, str?] = {}
    for k in keys { saved[k] = __prim__.os_env().get(k) }
    for k in keys { set_env(k, "") }
    assert_eq(net_config_from_env(), null)
    set_env("JAIROS_NET", "127.0.0.1")
    let subnet = net_config_from_env()
    assert_true(subnet != null and subnet.multicast, "SUBNET scouts")
    set_env("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST")
    assert_eq(net_config_from_env(), null)
    set_env("ROS_STATIC_PEERS", "10.0.0.7;robot:7000")
    let local = net_config_from_env()
    assert_true(local != null and not local.multicast, "LOCALHOST uses static peers only")
    assert_eq(local.peers, [("10.0.0.7", 0), ("robot", 7000)])
    assert_eq(parse_peer("[fd7a::1]:7000", 0), ("fd7a::1", 7000))
    assert_eq(parse_peer("fd7a::1", 9), ("fd7a::1", 9))
    assert_eq(parse_peer("robot:7000", 0), ("robot", 7000))
    set_env("ROS_AUTOMATIC_DISCOVERY_RANGE", "OFF")
    assert_eq(net_config_from_env(), null)
    assert_false(host_enabled(null, false), "OFF also keeps this host's processes apart")
    for k in keys { set_env(k, saved[k] ?? "") }
}
