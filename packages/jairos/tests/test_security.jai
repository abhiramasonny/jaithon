#: Security: keystores, enclaves and SROS2 policies, local access checks under Enforce and
#: Permissive, encrypted links between processes, refused publishers and tampered samples.
import jairos as ros
from jairos.testing import claim_test_domain
from jairos import Context, Node, QoS, SingleThreadedExecutor, NetConfig, Durability
from jairos.msg.std_msgs import String, Empty
from jairos.msg.geometry_msgs import Twist
from jairos.security.keystore import SecurityError, create_keystore, create_enclave, create_permission
from jairos.security.keystore import list_enclaves, load_enclave, generate_artifacts, enclave_dir
from jairos.security.guard import AccessDeniedError, seal_payload, open_payload, PROTECT_SIGN, PROTECT_ENCRYPT
from jairos.security.guard import PROTECT_NONE, ALG_GCM, ALG_CHACHA, link_cipher
from jairos.security.crypto import gcm_hardware
from jairos.security.policy import fnmatch, classify, parse_policy, parse_governance, default_governance_xml, Permissions
from jairos.security.crypto import random_bytes, ed25519_sign
from jairos.transport import SG_PROTECT, SG_N, SG_STRIDE, CHUNK_BASE, CH_HEAD
from std.io import Path, read_file, write_file
from std.os import environ, exe_path, pid, spawn, temp_dir, Process
from std.time import monotonic_ns
from std.net import UdpSocket
from std.shm import SharedMemory
from jairos.host import registry_name
from jairos.netsec import net_cipher, record_statement
from std.test import assert_eq, assert_true, assert_false, assert_throws

let DOMAIN: int = claim_test_domain()
var _serial = 0

let POLICY: str = "\n".join(
    [
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>",
        "<policy version=\"0.2.0\">",
        "  <enclaves>",
        "    <enclave path=\"/demo/talker\">",
        "      <profiles>",
        "        <profile ns=\"/\" node=\"talker\">",
        "          <topics publish=\"ALLOW\"><topic>chatter*</topic><topic>rosout</topic><topic>parameter_events</topic><topic>jairos/discovery</topic></topics>",
        "          <topics subscribe=\"ALLOW\"><topic>chatter*_quit</topic></topics>",
        "          <services reply=\"ALLOW\"><service>~/get_*</service><service>/peer_*/*</service></services>",
        "        </profile>",
        "      </profiles>",
        "    </enclave>",
        "    <enclave path=\"/demo/listener\">",
        "      <profiles>",
        "        <profile ns=\"/\" node=\"listener\">",
        "          <topics subscribe=\"ALLOW\"><topic>chatter*</topic></topics>",
        "          <topics publish=\"ALLOW\"><topic>chatter*_quit</topic><topic>parameter_events</topic><topic>jairos/discovery</topic></topics>",
        "          <actions call=\"ALLOW\"><action>fibonacci</action></actions>",
        "          <services reply=\"ALLOW\"><service>/listener/*</service></services>",
        "        </profile>",
        "      </profiles>",
        "    </enclave>",
        "    <enclave path=\"/demo/rogue\">",
        "      <profiles>",
        "        <profile ns=\"/\" node=\"rogue\">",
        "          <topics subscribe=\"ALLOW\"><topic>chatter*_quit</topic></topics>",
        "          <topics publish=\"DENY\"><topic>chatter*</topic></topics>",
        "          <topics publish=\"ALLOW\"><topic>parameter_events</topic><topic>jairos/discovery</topic></topics>",
        "          <services reply=\"ALLOW\"><service>/peer_rogue/*</service><service>/rogue/*</service></services>",
        "        </profile>",
        "      </profiles>",
        "    </enclave>",
        "    <enclave path=\"/demo/quiet\">",
        "      <profiles>",
        "        <profile ns=\"/\" node=\"quiet\">",
        "          <topics publish=\"ALLOW\"><topic>parameter_events</topic></topics>",
        "        </profile>",
        "      </profiles>",
        "    </enclave>",
        "  </enclaves>",
        "</policy>",
        "",
    ]
)

var _keystore = ""

fn keystore() -> str {
    if _keystore != "" { return _keystore }
    let root = f"{temp_dir()}/jairos_ks_{pid()}"
    if Path(root).exists() { Path(root).remove(recursive: true) }
    let policy = root + "_policy.xml"
    write_file(policy, POLICY)
    generate_artifacts(root, ["/demo/other"], [policy])
    _keystore = root
    return root
}

var _sign_keystore = ""

fn sign_keystore() -> str {
    if _sign_keystore != "" { return _sign_keystore }
    let root = f"{temp_dir()}/jairos_ks_sign_{pid()}"
    if Path(root).exists() { Path(root).remove(recursive: true) }
    let policy = root + "_policy.xml"
    write_file(policy, POLICY)
    create_keystore(root, "SIGN")
    generate_artifacts(root, [], [policy])
    _sign_keystore = root
    return root
}

var _open_keystore = ""

fn open_keystore() -> str {
    if _open_keystore != "" { return _open_keystore }
    let root = f"{temp_dir()}/jairos_ks_open_{pid()}"
    if Path(root).exists() { Path(root).remove(recursive: true) }
    let policy = root + "_policy.xml"
    write_file(policy, POLICY)
    create_keystore(root, "NONE")
    generate_artifacts(root, [], [policy])
    _open_keystore = root
    return root
}

fn env(
    enclave: str,
    strategy: str = "Enforce",
    signed: bool = false,
    open: bool = false
) -> dict[str, str] {
    return {"ROS_SECURITY_ENABLE": "true", "ROS_SECURITY_KEYSTORE": if open {
        open_keystore()
    } elif signed {
        sign_keystore()
    } else {
        keystore()
    }, "ROS_SECURITY_ENCLAVE_OVERRIDE": enclave, "ROS_SECURITY_STRATEGY": strategy}
}

fn here() -> str {
    for line in __prim__.traceback() {
        let at = line.find("test_security.jai")
        if at >= 0 {
            var dir = line.slice(line.find(" (") + 2, at)
            if dir.starts_with("<test ") { dir = dir.slice(6, dir.len()) }
            if not dir.starts_with("/") { dir = __prim__.os_cwd() + "/" + dir }
            return dir
        }
    }
    throw RuntimeError("cannot locate the tests directory")
}

class Peer {
    pub let process: Process
    pub let report: str

    pub fn init(self, process: Process, report: str) {
        self.process = process
        self.report = report
    }

    pub fn wait_ready(self) -> str {
        let deadline = monotonic_ns() + 30_000_000_000
        while monotonic_ns() < deadline {
            if Path(self.report).exists() {
                let t = read_file(self.report)
                if t.starts_with("ready ") { return t.strip().slice(6, t.strip().len()) }
            }
            if self.process.poll() != null {
                throw RuntimeError(f"peer exited: {self.process.read_stderr()}")
            }
            __prim__.sleep(0.005)
        }
        throw RuntimeError("peer never got ready")
    }

    pub fn stop(self) -> void {
        let deadline = monotonic_ns() + 5_000_000_000
        while self.process.poll() == null and monotonic_ns() < deadline { __prim__.sleep(0.01) }
        if self.process.poll() == null { self.process.kill() }
        self.process.wait()
        if Path(self.report).exists() { Path(self.report).remove() }
    }
}

fn start(role: str, topic: str, extra: dict[str, str]) -> Peer {
    _serial += 1
    let report = f"{temp_dir()}/jairos_sec_{pid()}_{_serial}.txt"
    var e = environ()
    for k in [
        "ROS_SECURITY_ENABLE",
        "ROS_SECURITY_KEYSTORE",
        "ROS_SECURITY_ENCLAVE_OVERRIDE",
        "ROS_SECURITY_STRATEGY",
    ] {
        e.remove(k)
    }
    for (k, v) in extra.items() { e[k] = v }
    let child = spawn(
        [
            exe_path(),
            "run",
            here() + "security_peer.jai",
            role,
            f"{DOMAIN}",
            topic,
            report,
        ],
        environment: e
    )
    child.close_stdin()
    return Peer(child, report)
}

fn topic() -> str {
    _serial += 1
    return f"/chatter_{pid()}_{_serial}"
}

fn listener(
    strategy: str = "Enforce",
    signed: bool = false
) -> (Context, Node, SingleThreadedExecutor) {
    let ctx = Context(
        args: [],
        domain_id: DOMAIN,
        host: true,
        security_env: env("/demo/listener", strategy, signed)
    )
    let node = Node("listener", context: ctx, enable_rosout: false, start_parameter_services: false)
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(node)
    return (ctx, node, ex)
}

fn spin_for(ex: SingleThreadedExecutor, ms: int, done: any) -> bool {
    let deadline = monotonic_ns() + ms * 1_000_000
    while not done() and monotonic_ns() < deadline { ex.spin_once(0.005) }
    return done()
}

fn quit(node: Node, ex: SingleThreadedExecutor, t: str) -> void {
    let q = node.publisher(Empty, t + "_quit", qos: QoS(depth: 10))
    spin_for(ex, 3000, || q.get_subscription_count() >= 1)
    q.publish(Empty())
    spin_for(ex, 30, || false)
}

fn test_policies_wildcards_and_classification() -> void {
    assert_true(fnmatch("chatter*", "chatter_12"))
    assert_true(fnmatch("*", "/a/b"))
    assert_true(fnmatch("/a/?", "/a/b"))
    assert_false(fnmatch("chatter", "chatter2"))
    assert_eq(classify("/chatter", true), ("publish", "/chatter"))
    assert_eq(classify("rq/add_two_intsRequest", true), ("request", "/add_two_ints"))
    assert_eq(classify("rq/add_two_intsRequest", false), ("reply", "/add_two_ints"))
    assert_eq(classify("rr/add_two_intsReply", false), ("request", "/add_two_ints"))
    assert_eq(classify("rq/fibonacci/_action/send_goalRequest", true), ("call", "/fibonacci"))
    assert_eq(classify("/fibonacci/_action/feedback", true), ("execute", "/fibonacci"))
    let rules = parse_policy(POLICY)
    let talker = Permissions("/demo/talker", rules["/demo/talker"])
    assert_true(talker.allows("publish", "/chatter_1"))
    assert_false(talker.allows("subscribe", "/chatter_1"))
    assert_true(talker.allows("reply", "/talker/get_parameters"))
    assert_false(talker.allows("reply", "/talker/set_parameters"))
    let rogue = Permissions("/demo/rogue", rules["/demo/rogue"])
    assert_false(rogue.allows("publish", "/chatter_1"))
    let listen = Permissions("/demo/listener", rules["/demo/listener"])
    assert_true(listen.allows("call", "/fibonacci"))
    assert_false(listen.allows("execute", "/fibonacci"))
    let gov = parse_governance(default_governance_xml("SIGN"))
    assert_false(gov.allow_unauthenticated_participants)
    assert_eq(gov.protection("/chatter"), PROTECT_SIGN)
    assert_throws(ValueError, || parse_policy("<policy></policy>"))
}

fn test_keystore_enclaves_and_signed_documents() -> void {
    let ks = keystore()
    assert_eq(
        list_enclaves(ks),
        ["/demo/listener", "/demo/other", "/demo/quiet", "/demo/rogue", "/demo/talker"]
    )
    let id = load_enclave(ks, "/demo/talker")
    assert_eq(id.enclave, "/demo/talker")
    assert_true(id.permissions.allows("publish", "/chatter_x"))
    assert_true(load_enclave(ks, "/demo/other").permissions.allows("publish", "/anything"))
    assert_false(create_enclave(ks, "/demo/talker"))
    assert_throws(SecurityError, || load_enclave(ks, "/demo/nobody"))
    let perms = enclave_dir(ks, "/demo/other").join("permissions.json").to_str()
    let good = read_file(perms)
    write_file(perms, good.replace("\"allow\":true", "\"allow\":false"))
    assert_throws(SecurityError, || load_enclave(ks, "/demo/other"))
    write_file(perms, good)
    load_enclave(ks, "/demo/other")
}

fn test_local_endpoints_are_checked_enforce_raises_permissive_warns() -> void {
    let ctx = Context(args: [], host: false, security_env: env("/demo/rogue"))
    let n = Node("rogue", context: ctx, enable_rosout: false, start_parameter_services: false)
    assert_throws(AccessDeniedError, || n.publisher(String, "/chatter_local"))
    n.subscribe(String, "/chatter_local_quit", |m| null)
    ctx.shutdown()
    let strict = Context(args: [], host: false, security_env: env("/demo/talker"))
    assert_throws(AccessDeniedError, || Node("unlisted", context: strict, enable_rosout: false))
    strict.shutdown()
    let lax = Context(args: [], host: false, security_env: env("/demo/rogue", "Permissive"))
    let m = Node("rogue", context: lax, enable_rosout: false, start_parameter_services: false)
    m.publisher(String, "/chatter_local")
    assert_true(lax.security.rejected >= 1)
    lax.shutdown()
}

fn test_missing_enclave_enforce_refuses_permissive_runs_unsecured() -> void {
    assert_throws(
        SecurityError,
        || Context(args: [], host: false, security_env: env("/demo/nobody"))
    )
    let ctx = Context(args: [], host: false, security_env: env("/demo/nobody", "Permissive"))
    assert_eq(ctx.security, null)
    ctx.shutdown()
    let off = Context(args: [], host: false, security_env: {"ROS_SECURITY_ENABLE": "false"})
    assert_eq(off.security, null)
    off.shutdown()
    var e = env("/demo/listener")
    e["ROS_SECURITY_STRATEGY"] = "Sometimes"
    assert_throws(SecurityError, || Context(args: [], host: false, security_env: e))
}

fn test_payload_protection_detects_any_change() -> void {
    let key = random_bytes(32)
    let data = bytes("hello world")
    for (mode, alg) in [
        (PROTECT_SIGN, ALG_CHACHA),
        (PROTECT_ENCRYPT, ALG_CHACHA),
        (PROTECT_SIGN, 1),
        (PROTECT_ENCRYPT, 1),
    ] {
        let sealed = seal_payload(mode, key, "/seg", 7, 99, data, alg)
        assert_eq(open_payload(mode, key, "/seg", 7, 99, sealed, alg), data)
        assert_eq(open_payload(mode, key, "/seg", 8, 99, sealed, alg), null)
        assert_eq(open_payload(mode, key, "/seg", 7, 98, sealed, alg), null)
        assert_eq(open_payload(mode, key, "/other", 7, 99, sealed, alg), null)
        var flipped = sealed.to_list()
        flipped[3] = flipped[3] ^ 1
        assert_eq(open_payload(mode, key, "/seg", 7, 99, bytes(flipped), alg), null)
    }
    assert_true(seal_payload(PROTECT_SIGN, key, "/seg", 1, 1, data).find(data) == 0)
    assert_true(seal_payload(PROTECT_ENCRYPT, key, "/seg", 1, 1, data).find(data) < 0)
}

fn encrypted_link(chacha: bool) -> void {
    let t = topic()
    var extra = env("/demo/talker")
    if chacha { extra["JAIROS_LINK_CIPHER"] = "chacha" }
    let talker = start("talker", t, extra)
    assert_eq(talker.wait_ready(), "/demo/talker")
    let (ctx, node, ex) = listener()
    var got: list[str] = []
    node.subscribe(String, t, |m| got.push(m.data), qos: QoS(depth: 100))
    assert_true(spin_for(ex, 15000, || got.len() >= 20), f"got {got.len()}")
    for g in got { assert_true(g.starts_with("secret message "), g) }
    let links = ros.topic_info(node, t)
    assert_eq(links[0].kind, "shared-memory")
    assert_eq(links[0].rejected, 0)
    var seg = ""
    for e in ctx.domain.snapshot()["endpoints"].values() {
        if e["topic"] == t and e["kind"] == "pub" { seg = e["seg"] }
    }
    let h = __prim__.shm_open(seg, 0, 0)
    assert_eq(__prim__.shm_load_u32(h, SG_PROTECT), PROTECT_ENCRYPT | (if chacha {
        ALG_CHACHA
    } else {
        link_cipher()
    }) << 8)
    let pool = __prim__.shm_read_bytes(
        h,
        CHUNK_BASE,
        __prim__.shm_load_u32(h, SG_N) * __prim__.shm_load_u32(h, SG_STRIDE)
    )
    assert_true(pool.find(bytes("secret message")) < 0, "plaintext found in the segment")
    __prim__.shm_close(h)
    quit(node, ex, t)
    talker.stop()
    ctx.shutdown()
}

fn test_encrypted_link_between_enclaves() -> void { encrypted_link(false) }

fn test_encrypted_link_with_the_chacha20_poly1305_fallback() -> void { encrypted_link(true) }

fn test_unauthenticated_and_unauthorized_publishers_are_refused() -> void {
    for (role, extra) in [("plain", {}), ("rogue", env("/demo/rogue"))] {
        let t = topic()
        let peer = start(role, t, extra)
        peer.wait_ready()
        let (ctx, node, ex) = listener()
        var got = 0
        node.subscribe(String, t, fn(m: any) -> void { got += 1 }, qos: QoS(depth: 100))
        spin_for(ex, 15000, || node.count_publishers(t) >= 1 and ctx.security.rejected >= 1)
        spin_for(ex, 300, || false)
        assert_eq(got, 0, f"{role} publisher was heard")
        assert_true(ctx.security.rejected >= 1, f"{role} publisher was not refused")
        quit(node, ex, t)
        peer.stop()
        ctx.shutdown()
    }
}

fn test_permissive_listener_hears_an_unauthenticated_publisher_with_a_warning() -> void {
    let t = topic()
    let peer = start("plain", t, {})
    peer.wait_ready()
    let (ctx, node, ex) = listener("Permissive")
    var got = 0
    node.subscribe(String, t, fn(m: any) -> void { got += 1 }, qos: QoS(depth: 100))
    assert_true(spin_for(ex, 30000, || got >= 5), f"got {got}")
    assert_true(ctx.security.rejected >= 1)
    quit(node, ex, t)
    peer.stop()
    ctx.shutdown()
}

fn test_tampered_samples_are_dropped_and_counted() -> void {
    let t = topic()
    let talker = start("talker", t, env("/demo/talker"))
    talker.wait_ready()
    let (ctx, node, ex) = listener()
    var got: list[str] = []
    node.subscribe(String, t, |m| got.push(m.data), qos: QoS(depth: 100))
    assert_true(spin_for(ex, 15000, || got.len() >= 3), f"got {got.len()}")
    var seg = ""
    for e in ctx.domain.snapshot()["endpoints"].values() {
        if e["topic"] == t and e["kind"] == "pub" { seg = e["seg"] }
    }
    let h = __prim__.shm_open(seg, 0, 0)
    let n = __prim__.shm_load_u32(h, SG_N)
    let stride = __prim__.shm_load_u32(h, SG_STRIDE)
    let deadline = monotonic_ns() + 5_000_000_000
    while monotonic_ns() < deadline and ros.topic_info(node, t)[0].rejected < 3 {
        for i in 0..n {
            __prim__.shm_write_bytes(h, CHUNK_BASE + i * stride + CH_HEAD + 5, bytes([0x5A]))
        }
        ex.spin_once(0.001)
    }
    __prim__.shm_close(h)
    let link = ros.topic_info(node, t)[0]
    assert_true(link.rejected >= 3, link.counters())
    for g in got { assert_true(g.starts_with("secret message "), g) }
    quit(node, ex, t)
    talker.stop()
    ctx.shutdown()
}

fn test_forged_and_malformed_identity_records_are_refused_without_raising() -> void {
    let ctx = Context(args: [], host: false, security_env: env("/demo/listener"))
    let other = Context(args: [], host: false, security_env: env("/demo/talker"))
    let sec = ctx.security
    let good = other.security.id_record(7, 4242, 99)
    assert_true(sec.peer_from(7, 4242, good) != null)
    assert_eq(sec.peer_from(7, 4243, good), null, "a record copied to another pid does not verify")
    var forged: dict[str, any] = {}
    for (k, v) in good.items() { forged[k] = v }
    forged["enclave"] = "/demo/other"
    assert_eq(sec.peer_from(7, 4242, forged), null)
    assert_eq(sec.peer_from(7, 1, {"k": "id"}), null)
    assert_eq(
        sec.peer_from(
            7,
            2,
            {
                "k": "id",
                "sig": "zz",
                "x": "00",
                "cert": "{",
                "csig": "",
                "enclave": "/x",
                "token": 1,
            }
        ),
        null
    )
    let zero = "00" * 32
    let statement = f"7|4244|99|/demo/talker|{zero}"
    var low: dict[str, any] = {}
    for (k, v) in good.items() { low[k] = v }
    low["x"] = zero
    low["sig"] = ed25519_sign(other.security.identity.seed, statement).hex()
    let peer = sec.peer_from(7, 4244, low)
    assert_true(peer != null, "a validly signed record with a low-order key still verifies")
    assert_eq(sec.wrap(peer.x_public, "/seg", 0, 1, random_bytes(32)), null)
    assert_eq(sec.unwrap(peer.x_public, "/seg", 0, 1, random_bytes(48)), null)
    assert_eq(sec.wrap(bytes([1, 2, 3]), "/seg", 0, 1, random_bytes(32)), null)
    ctx.shutdown()
    other.shutdown()
}

fn loans_on(signed: bool) -> void {
    let t = topic()
    let talker = start("loan_talker", t, env("/demo/talker", signed: signed))
    talker.wait_ready()
    let (ctx, node, ex) = listener(signed: signed)
    var got: list[float] = []
    var kinds: list[str] = []
    let s = node.subscribe(Twist, t, fn(m: any) -> void {
        kinds.push(type_of(m))
        got.push(if m is Twist {
            m.linear.x
        } else {
            m.f64(0, 1)[0]
        })
    }, qos: QoS(depth: 100))
    s.receive_loans()
    assert_true(spin_for(ex, 15000, || got.len() >= 10), f"got {got.len()}")
    for x in got { assert_true(x >= 0.0, f"{x}") }
    let link = ros.topic_info(node, t)[0]
    assert_eq(link.rejected, 0)
    var seg = ""
    for e in ctx.domain.snapshot()["endpoints"].values() {
        if e["topic"] == t and e["kind"] == "pub" { seg = e["seg"] }
    }
    let h = __prim__.shm_open(seg, 0, 0)
    assert_eq(__prim__.shm_load_u32(h, SG_PROTECT), (if signed {
        PROTECT_SIGN
    } else {
        PROTECT_ENCRYPT
    }) | link_cipher() << 8)
    __prim__.shm_close(h)
    assert_eq(
        kinds[0],
        "Loan",
        "a protected sample is verified on a private copy and handed over as a loan of it"
    )
    quit(node, ex, t)
    talker.stop()
    ctx.shutdown()
}

fn test_loans_are_signed_in_place() -> void { loans_on(true) }

fn test_loans_are_encrypted_in_place() -> void { loans_on(false) }

var _ports = 0

fn free_port() -> int {
    _ports = (_ports + 1) % 64
    return 20000 + (DOMAIN - 100) * 64 + _ports
}

fn net_listener(
    strategy: str = "Enforce",
    fault: str = "",
    open: bool = false
) -> (Context, Node, SingleThreadedExecutor, dict[str, str]) {
    _serial += 1
    let mine = free_port()
    let theirs = free_port()
    let tag_a = f"sa{pid() % 10000}{_serial}"
    let tag_b = f"sb{pid() % 10000}{_serial}"
    let cfg = NetConfig(
        address: "127.0.0.1",
        port: mine,
        peers: [f"127.0.0.1:{theirs}"],
        multicast: false,
        tag: tag_a
    )
    cfg.fault = fault
    let ctx = Context(
        args: [],
        domain_id: DOMAIN,
        net: cfg,
        security_env: env("/demo/listener", strategy, open: open)
    )
    let node = Node("listener", context: ctx, enable_rosout: false, start_parameter_services: false)
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(node)
    let peer_env = {
        "JAIROS_NET": "127.0.0.1",
        "JAIROS_DISCOVERY_PORT": f"{theirs}",
        "JAIROS_PEERS": f"127.0.0.1:{mine}",
        "JAIROS_NET_MULTICAST": "0",
        "JAIROS_HOST_TAG": tag_b,
        "JAIROS_TEST_TAGS": f"{tag_a},{tag_b}",
    }
    return (ctx, node, ex, peer_env)
}

fn net_done(ctx: Context, peer_env: dict[str, str]) -> void {
    ctx.shutdown()
    for tag in peer_env["JAIROS_TEST_TAGS"].split(",") {
        let name = registry_name(DOMAIN, tag)
        if SharedMemory.exists(name) { SharedMemory.unlink(name) }
    }
}

fn with_env(a: dict[str, str], b: dict[str, str]) -> dict[str, str] {
    var out: dict[str, str] = {}
    for (k, v) in a.items() { out[k] = v }
    for (k, v) in b.items() { out[k] = v }
    return out
}

fn test_encrypted_network_link_between_enclaves() -> void {
    let t = topic()
    let (ctx, node, ex, peer_env) = net_listener()
    let talker = start("talker", t, with_env(env("/demo/talker"), peer_env))
    assert_eq(talker.wait_ready(), "/demo/talker")
    var got: list[str] = []
    node.subscribe(String, t, |m| got.push(m.data), qos: QoS(depth: 100))
    assert_true(spin_for(ex, 20000, || got.len() >= 20), f"got {got.len()}")
    for g in got { assert_true(g.starts_with("secret message "), g) }
    assert_eq(ctx.security.rejected, 0)
    let want = if gcm_hardware() { ALG_GCM } else { ALG_CHACHA }
    assert_eq(ctx.runtime().port.recv.protections(), [[PROTECT_ENCRYPT, want]])
    quit(node, ex, t)
    talker.stop()
    net_done(ctx, peer_env)
}

fn test_forged_gossip_from_a_secured_host_is_ignored() -> void {
    let t = topic()
    let (ctx, node, ex, peer_env) = net_listener()
    let talker = start("talker", t, with_env(env("/demo/talker"), peer_env))
    talker.wait_ready()
    var got = 0
    node.subscribe(String, t, fn(m: any) -> void { got += 1 }, qos: QoS(depth: 100))
    assert_true(spin_for(ex, 20000, || got >= 5), f"got {got}")
    var host = 0
    var their_pid = 0
    for e in ctx.domain.snapshot()["endpoints"].values() {
        if e["topic"] == t and e["kind"] == "pub" {
            host = e["host"]
            their_pid = e["pid"]
        }
    }
    let port = peer_env["JAIROS_PEERS"].split(":")[1].to_int() ?? 0
    let s = UdpSocket()
    s.bind("127.0.0.1", 0)
    let bye = f"{{\"t\":\"bye\",\"pid\":{their_pid},\"d\":{DOMAIN},\"h\":{host}}}"
    s.send_to(bytes(bye), "127.0.0.1", port)
    s.send_to(bytes(bye + "\n" + "00" * 64), "127.0.0.1", port)
    let insider = Context(
        args: [],
        domain_id: DOMAIN,
        host: false,
        security_env: env("/demo/talker")
    )
    let signed_bye = fn(n: int) -> bytes {
        let text = f"{{\"t\":\"bye\",\"pid\":{their_pid},\"d\":{DOMAIN},\"h\":{host},\"n\":{n}}}"
        return bytes(text + "\n" + insider.security.sign_text(text))
    }
    s.send_to(signed_bye(__prim__.time_wall() - 10_000_000_000), "127.0.0.1", port)
    let before = got
    spin_for(ex, 1500, || false)
    assert_eq(node.count_publishers(t), 1, "a forged or replayed bye removed the publisher")
    assert_true(got > before + 5, f"delivery stopped after a forged bye: {before} then {got}")
    s.send_to(signed_bye(__prim__.time_wall()), "127.0.0.1", port)
    assert_true(
        spin_for(ex, 3000, || node.count_publishers(t) == 0),
        "the same bye, fresh, was not believed"
    )
    s.close()
    insider.shutdown()
    talker.stop()
    net_done(ctx, peer_env)
}

fn test_only_enclaves_with_the_discovery_permission_speak_for_a_host() -> void {
    let listener_ctx = Context(
        args: [],
        domain_id: DOMAIN,
        host: false,
        security_env: env("/demo/listener")
    )
    let talker_ctx = Context(
        args: [],
        domain_id: DOMAIN,
        host: false,
        security_env: env("/demo/talker")
    )
    let other_ctx = Context(
        args: [],
        domain_id: DOMAIN,
        host: false,
        security_env: env("/demo/quiet")
    )
    let lax_ctx = Context(
        args: [],
        domain_id: DOMAIN,
        host: false,
        security_env: env("/demo/quiet", "Permissive")
    )
    let sec = listener_ctx.security
    assert_true(sec.speaks())
    assert_true(sec.may_speak(talker_ctx.security.signer()))
    assert_false(other_ctx.security.speaks(), "an enclave without the permission spoke")
    assert_false(
        sec.may_speak(other_ctx.security.signer()),
        "a speaker without the permission was believed"
    )
    assert_true(lax_ctx.security.speaks(), "Permissive refuses with a warning only")
    for c in [listener_ctx, talker_ctx, other_ctx, lax_ctx] { c.shutdown() }
}

fn test_network_streams_fall_back_to_chacha20_poly1305_when_one_end_has_no_aes() -> void {
    let t = topic()
    let (ctx, node, ex, peer_env) = net_listener()
    var talker_env = with_env(env("/demo/talker"), peer_env)
    talker_env["JAIROS_LINK_CIPHER"] = "chacha"
    let talker = start("talker", t, talker_env)
    talker.wait_ready()
    var got: list[str] = []
    node.subscribe(String, t, |m| got.push(m.data), qos: QoS(depth: 100))
    assert_true(spin_for(ex, 20000, || got.len() >= 10), f"got {got.len()}")
    assert_eq(ctx.runtime().port.recv.protections(), [[PROTECT_ENCRYPT, ALG_CHACHA]])
    assert_eq(ctx.security.rejected, 0)
    quit(node, ex, t)
    talker.stop()
    net_done(ctx, peer_env)
}

fn test_access_controlled_unprotected_topics_are_signed_on_the_network() -> void {
    let t = topic()
    let (ctx, node, ex, peer_env) = net_listener("Enforce", "", true)
    let talker = start("talker", t, with_env(env("/demo/talker", open: true), peer_env))
    talker.wait_ready()
    var got: list[str] = []
    node.subscribe(String, t, |m| got.push(m.data), qos: QoS(depth: 100))
    assert_true(spin_for(ex, 20000, || got.len() >= 10), f"got {got.len()}")
    for g in got { assert_true(g.starts_with("secret message "), g) }
    assert_eq(ctx.security.protection(t), PROTECT_NONE)
    for m in ctx.runtime().port.recv.protections() { assert_eq(m[0], PROTECT_SIGN) }
    assert_true(
        ctx.runtime().port.recv.protected() >= 1,
        "the access-controlled stream is not signed"
    )
    quit(node, ex, t)
    talker.stop()
    net_done(ctx, peer_env)
}

fn test_tampered_network_samples_are_dropped_and_counted() -> void {
    let t = topic()
    let (ctx, node, ex, peer_env) = net_listener("Enforce", "flip=30")
    let talker = start("talker", t, with_env(env("/demo/talker"), peer_env))
    talker.wait_ready()
    var got: list[str] = []
    node.subscribe(String, t, |m| got.push(m.data), qos: QoS(depth: 100))
    assert_true(
        spin_for(ex, 45000, || got.len() >= 10 and ctx.security.rejected >= 3),
        f"got {got.len()}, rejected {ctx.security.rejected}"
    )
    for g in got { assert_true(g.starts_with("secret message "), g) }
    quit(node, ex, t)
    talker.stop()
    net_done(ctx, peer_env)
}

fn test_large_encrypted_samples_cross_a_lossy_link() -> void {
    let t = topic()
    let (ctx, node, ex, peer_env) = net_listener("Enforce", "drop=5")
    var talker_env = with_env(env("/demo/talker"), peer_env)
    talker_env["JAIROS_NET_FAULT"] = "drop=5"
    let talker = start("big", t, talker_env)
    talker.wait_ready()
    var got: list[str] = []
    node.subscribe(String, t, |m| got.push(m.data), qos: QoS(depth: 100))
    assert_true(spin_for(ex, 30000, || got.len() >= 10), f"got {got.len()}")
    for g in got {
        assert_true(g.starts_with("secret message ") and g.len() > 20000, g.slice(0, 40))
    }
    assert_eq(ctx.security.rejected, 0)
    quit(node, ex, t)
    talker.stop()
    net_done(ctx, peer_env)
}

fn test_late_joiner_gets_encrypted_transient_local_samples() -> void {
    let t = topic()
    let (ctx, node, ex, peer_env) = net_listener()
    let talker = start("latched", t, with_env(env("/demo/talker"), peer_env))
    talker.wait_ready()
    spin_for(ex, 500, || false)
    var got: list[str] = []
    node.subscribe(
        String,
        t,
        |m| got.push(m.data),
        qos: QoS(depth: 10, durability: Durability.TRANSIENT_LOCAL)
    )
    assert_true(spin_for(ex, 20000, || got.len() >= 5), f"got {got.len()}")
    assert_eq(
        got,
        [
            "secret message 0",
            "secret message 1",
            "secret message 2",
            "secret message 3",
            "secret message 4",
        ]
    )
    quit(node, ex, t)
    talker.stop()
    net_done(ctx, peer_env)
}

fn test_identity_records_are_bound_to_their_network_address() -> void {
    let ctx = Context(args: [], domain_id: DOMAIN, host: false, security_env: env("/demo/listener"))
    let sec = ctx.security
    let rec = sec.id_record(DOMAIN, 4242, 77)
    let offer = "aes-256-gcm,chacha20-poly1305"
    let sig = sec.sign_net(DOMAIN, 4242, 9, "10.0.0.5", 7700, 123, offer)
    assert_true(sec.net_verified(DOMAIN, 4242, 9, ["10.0.0.5", 7700, 123, sig, offer], rec))
    assert_false(
        sec.net_verified(DOMAIN, 4242, 9, ["10.0.0.6", 7700, 123, sig, offer], rec),
        "another address"
    )
    assert_false(
        sec.net_verified(DOMAIN, 4242, 10, ["10.0.0.5", 7700, 123, sig, offer], rec),
        "another host"
    )
    assert_false(
        sec.net_verified(DOMAIN, 4243, 9, ["10.0.0.5", 7700, 123, sig, offer], rec),
        "another process"
    )
    assert_false(
        sec.net_verified(DOMAIN, 4242, 9, ["10.0.0.5", 7700, 123, sig, "chacha20-poly1305"], rec),
        "downgraded ciphers"
    )
    assert_false(
        sec.net_verified(DOMAIN, 4242, 9, ["10.0.0.5", 7700, 123, null, offer], rec),
        "unsigned"
    )
    assert_eq(net_cipher("aes-256-gcm,chacha20-poly1305", "chacha20-poly1305"), "chacha20-poly1305")
    assert_eq(net_cipher("aes-256-gcm,chacha20-poly1305", offer), "aes-256-gcm")
    assert_eq(net_cipher("chacha20-poly1305", "aes-256-gcm"), "")
    assert_eq(net_cipher("chacha20-poly1305", null), "")
    var pub_rec: dict[str, any] = {
        "k": "pub",
        "id": 3,
        "topic": "/chatter",
        "type": "std_msgs/msg/String",
        "a0": 5,
    }
    let sig_rec = sec.sign_text(record_statement(DOMAIN, 4242, 9, pub_rec))
    pub_rec["a0"] = 6
    pub_rec["host"] = 9
    assert_true(
        sec.signed_by(rec, record_statement(DOMAIN, 4242, 9, pub_rec), sig_rec),
        "imported fields and the assertion stamp are not signed"
    )
    pub_rec["topic"] = "/other"
    assert_false(
        sec.signed_by(rec, record_statement(DOMAIN, 4242, 9, pub_rec), sig_rec),
        "changed topic"
    )
    assert_false(sec.signed_by(sec.signer(), "text", null), "no signature")
    ctx.shutdown()
}

fn test_network_refuses_unauthenticated_and_unauthorized_publishers() -> void {
    for (role, extra) in [("plain", {}), ("rogue", env("/demo/rogue"))] {
        let t = topic()
        let (ctx, node, ex, peer_env) = net_listener()
        let peer = start(role, t, with_env(extra, peer_env))
        peer.wait_ready()
        var got = 0
        node.subscribe(String, t, fn(m: any) -> void { got += 1 }, qos: QoS(depth: 100))
        spin_for(ex, 20000, || node.count_publishers(t) >= 1 and ctx.security.rejected >= 1)
        spin_for(ex, 300, || false)
        assert_eq(got, 0, f"{role} publisher was heard over the network")
        assert_true(ctx.security.rejected >= 1, f"{role} publisher was not refused")
        quit(node, ex, t)
        peer.stop()
        net_done(ctx, peer_env)
    }
}

fn test_permissive_network_listener_hears_an_unauthenticated_publisher() -> void {
    let t = topic()
    let (ctx, node, ex, peer_env) = net_listener("Permissive")
    let peer = start("plain", t, peer_env)
    peer.wait_ready()
    var got = 0
    node.subscribe(String, t, fn(m: any) -> void { got += 1 }, qos: QoS(depth: 100))
    assert_true(spin_for(ex, 20000, || got >= 5), f"got {got}")
    assert_true(ctx.security.rejected >= 1)
    quit(node, ex, t)
    peer.stop()
    net_done(ctx, peer_env)
}

fn test_zz_cleanup() -> void {
    for root in [_keystore, _sign_keystore, _open_keystore] {
        if root != "" {
            Path(root).remove(recursive: true)
            Path(root + "_policy.xml").remove()
        }
    }
    __prim__.shm_unlink(f"/jairos.{DOMAIN}.registry")
}
