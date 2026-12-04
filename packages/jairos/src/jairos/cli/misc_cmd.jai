#: `jros daemon` (jaiROS needs none), `jros multicast` (UDP multicast reachability) and
#: `jros security` (SROS2's keystore, enclave and permission verbs).
from std.net.errors import TimeoutError
from .args import Parser, dispatch, eprint
from .graphview import domain_id

fn _daemon_note() -> str {
    return f"jaiROS needs no daemon: discovery is the shared memory registry /jairos.{domain_id()}.registry, which every process reads directly"
}

fn _daemon_verb(name: str, first: str) -> any {
    return fn(args: list[str]) -> int {
        let p = Parser(f"jros daemon {name}", f"{first}")
        let a = p.parse(args)
        if a == null {
            return p.status
        }
        print(first)
        print(_daemon_note())
        return 0
    }
}

#: `jros daemon <start|stop|status>`: explains that there is no daemon; exit 0.
pub fn main_daemon(args: list[str]) -> int {
    let table: dict[str, any] = {
        "start": _daemon_verb("start", "The daemon is not needed"),
        "status": _daemon_verb("status", "The daemon is not running"),
        "stop": _daemon_verb("stop", "The daemon is not running"),
    }
    let help: dict[str, str] = {
        "start": "Start the daemon if it isn't running (jaiROS has none)",
        "status": "Output the status of the daemon",
        "stop": "Stop the daemon if it is running (jaiROS has none)",
    }
    return dispatch("jros daemon", args, table, help)
}

fn _is_multicast(group: str) -> bool {
    let first = group.split(".")[0].to_int() ?? 0
    return first >= 224 and first <= 239
}

fn _net_options(p: Parser) -> Parser {
    p.value(
        "-g --group",
        "group",
        "225.0.0.1",
        help: "The multicast group address (default: 225.0.0.1)"
    )
    p.value("-p --port", "port", "49150", help: "The UDP port (default: 49150)")
    return p
}

fn cmd_send(args: list[str]) -> int {
    let p = _net_options(Parser("jros multicast send", "Send a single UDP multicast packet"))
    p.value("--ttl", "ttl", help: "The multicast TTL")
    let a = p.parse(args)
    if a == null { return p.status }
    let net = __prim__.import_module("std.net.udp")
    let sock = net.UdpSocket()
    let group: str = a["group"]
    let port = a["port"].to_int() ?? 49150
    if a["ttl"] != null { sock.set_multicast_ttl(a["ttl"].to_int() ?? 1) }
    print("Sending one UDP multicast datagram...")
    sock.send_to(bytes("Hello World!"), group, port)
    sock.close()
    return 0
}

fn cmd_receive(args: list[str]) -> int {
    let p = _net_options(Parser("jros multicast receive", "Receive a single UDP multicast packet"))
    p.value("-t --timeout", "timeout", help: "Give up after this many seconds")
    let a = p.parse(args)
    if a == null { return p.status }
    let net = __prim__.import_module("std.net.udp")
    let sock = net.UdpSocket()
    let group: str = a["group"]
    let port = a["port"].to_int() ?? 49150
    sock.set_reuse_addr(true)
    sock.set_reuse_port(true)
    if _is_multicast(group) {
        sock.bind("", port)
        sock.join_multicast(group)
    } else {
        sock.bind(group, port)
    }
    print("Waiting for UDP multicast datagram...")
    let timeout: float? = if a["timeout"] != null { a["timeout"].to_float() } else { null }
    try {
        let (data, host, from_port) = sock.recv_from(65535, timeout)
        print(f"Received from {host}:{from_port}: '{data.decode()}'")
    } catch _e: TimeoutError {
        eprint("Timed out waiting for a datagram")
        return 1
    } finally {
        sock.close()
    }
    return 0
}

#: `jros multicast <send|receive>`.
pub fn main_multicast(args: list[str]) -> int {
    let table: dict[str, any] = {"receive": cmd_receive, "send": cmd_send}
    let help: dict[str, str] = {
        "receive": "Receive a single UDP multicast packet",
        "send": "Send a single UDP multicast packet",
    }
    return dispatch("jros multicast", args, table, help)
}

fn _keystore() -> any { return __prim__.import_module("jairos.security.keystore") }

fn _guarded(run: any) -> int {
    try {
        return run()
    } catch e: Error {
        eprint(f"error: {e.message}")
        return 1
    }
}

fn sec_create_keystore(args: list[str]) -> int {
    let p = Parser("jros security create_keystore", "Create keystore")
    p.positional("ROOT", help: "root path of keystore")
    let a = p.parse(args)
    if a == null { return p.status }
    return _guarded(fn() -> int {
        if not _keystore().create_keystore(a["ROOT"]) {
            print(f"keystore {a["ROOT"]} already exists")
        }
        return 0
    })
}

fn sec_create_enclave(args: list[str]) -> int {
    let p = Parser("jros security create_enclave", "Create enclave")
    p.positional("ROOT", help: "root path of keystore")
    p.positional("NAME", help: "enclave name")
    let a = p.parse(args)
    if a == null { return p.status }
    return _guarded(fn() -> int {
        if not _keystore().create_enclave(a["ROOT"], a["NAME"]) {
            print(f"enclave {a["NAME"]} already exists")
        }
        return 0
    })
}

fn sec_create_permission(args: list[str]) -> int {
    let p = Parser("jros security create_permission", "Create permission")
    p.positional("ROOT", help: "root path of keystore")
    p.positional("NAME", help: "enclave name")
    p.positional("POLICY_FILE_PATH", help: "path of the policy xml file")
    let a = p.parse(args)
    if a == null { return p.status }
    return _guarded(fn() -> int {
        _keystore().create_permission(a["ROOT"], a["NAME"], a["POLICY_FILE_PATH"])
        return 0
    })
}

fn sec_list_enclaves(args: list[str]) -> int {
    let p = Parser("jros security list_enclaves", "List enclaves in keystore")
    p.positional("ROOT", help: "root path of keystore")
    let a = p.parse(args)
    if a == null { return p.status }
    return _guarded(fn() -> int {
        for e in _keystore().list_enclaves(a["ROOT"]) {
            print(e)
        }
        return 0
    })
}

fn sec_generate_artifacts(args: list[str]) -> int {
    let p = Parser(
        "jros security generate_artifacts",
        "Generate keys and permission files from a list of identities and policy files"
    )
    p.value("-k --keystore-root-path", "keystore", help: "root path of keystore")
    p.many("-e --enclaves", "enclaves", help: "list of identities, aka ROS security enclave names")
    p.many("-p --policy-files", "policies", help: "list of policy xml file paths")
    let a = p.parse(args)
    if a == null { return p.status }
    return _guarded(fn() -> int {
        let from_env = __prim__.os_env().get("ROS_SECURITY_KEYSTORE") ?? ""
        let root = a["keystore"] ?? from_env
        if root == "" {
            throw RuntimeError("give the keystore with -k or ROS_SECURITY_KEYSTORE")
        }
        for e in _keystore().generate_artifacts(root, a["enclaves"], a["policies"]) {
            print(f"generated {e}")
        }
        return 0
    })
}

fn sec_generate_policy(args: list[str]) -> int {
    if args.contains("-h") or args.contains("--help") {
        print("usage: jros security generate_policy [-h] POLICY_FILE_PATH")
        return 0
    }
    eprint(
        "jros security generate_policy is not implemented: write the policy XML by hand (SROS2 format) and apply it with create_permission"
    )
    return 1
}

#: `jros security <verb>`: SROS2's keystore, enclave and permission verbs.
pub fn main_security(args: list[str]) -> int {
    let table: dict[str, any] = {
        "create_enclave": sec_create_enclave,
        "create_keystore": sec_create_keystore,
        "create_permission": sec_create_permission,
        "generate_artifacts": sec_generate_artifacts,
        "generate_policy": sec_generate_policy,
        "list_enclaves": sec_list_enclaves,
    }
    let help: dict[str, str] = {
        "create_enclave": "Create enclave",
        "create_keystore": "Create keystore",
        "create_permission": "Create permission",
        "generate_artifacts": "Generate keys and permission files from a list of identities and policy files",
        "generate_policy": "Generate XML policy file from ROS graph data",
        "list_enclaves": "List enclaves in keystore",
    }
    return dispatch("jros security", args, table, help)
}
