#: `jros daemon` (jaiROS needs none), `jros multicast` (UDP multicast reachability) and
#: `jros security` (SROS2's counterpart is phase 1j, not built yet).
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

fn _security_verb(name: str, creates: bool) -> any {
    return fn(args: list[str]) -> int {
        if args.contains("-h") or args.contains("--help") {
            print(f"usage: jros security {name} [-h] ...")
            print("")
            print("jaiROS security (the SROS2 counterpart: keystores, enclaves, permissions) is phase 1j and not implemented yet.")
            return 0
        }
        eprint(f"jros security {name}: jaiROS security (the SROS2 counterpart) is phase 1j and not implemented yet")
        return if creates {
            1
        } else {
            0
        }
    }
}

#: `jros security <verb>`: a stub until phase 1j.
pub fn main_security(args: list[str]) -> int {
    let names: list[(str, bool, str)] = [
        ("create_enclave", true, "Create enclave"),
        ("create_keystore", true, "Create keystore"),
        ("create_permission", true, "Create permission"),
        (
            "generate_artifacts",
            true,
            "Generate keys and permission files from a list of identities and policy files"
        ),
        (
            "generate_policy",
            true,
            "Generate XML policy file from ROS graph data"
        ),
        ("list_enclaves", false, "List enclaves in keystore"),
    ]
    var table: dict[str, any] = {}
    var help: dict[str, str] = {}
    for (name, creates, text) in names {
        table[name] = _security_verb(name, creates)
        help[name] = text
    }
    return dispatch("jros security", args, table, help)
}
