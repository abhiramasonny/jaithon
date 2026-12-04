#: `jros` against running jaiROS systems: the ros2 goldens' demo system, then live verbs, lifecycle,
#: components, parameters and bags. Each test uses its own domain (from the pid) and kills its peers.
import std.os as os
from std.os import Completed, Process
from jairos.testing import claim_test_domain
from std.io import Path, read_file
from std.json import parse
from std.time import monotonic_ns
from std.re import Regex
from std.test import assert_true

#: The `packages/jairos/tests` directory.
pub fn tests_dir() -> str {
    for line in __prim__.traceback() {
        let at = line.find("test_cli.jai")
        if at >= 0 {
            var dir = line.slice(line.find(" (") + 2, at)
            if dir.starts_with("<test ") { dir = dir.slice(6, dir.len()) }
            if not dir.starts_with("/") { dir = os.cwd() + "/" + dir }
            return dir
        }
    }
    let fallback = Path(os.cwd()).join("packages", "jairos", "tests")
    return fallback.to_str() + "/"
}

fn _main() -> str {
    return Path(tests_dir()).join("..", "src", "jairos", "cli", "main.jai").normalize().to_str()
}

fn _env(domain: int) -> dict[str, str] {
    var e = os.environ()
    e["ROS_DOMAIN_ID"] = str(domain)
    e["JROS_SERVICE_WAIT"] = "60"
    e.remove("JROS_TRACEBACK")
    return e
}

#: Run `jros args...` on `domain` to completion.
pub fn jros(domain: int, args: list[str], stdin_text: str? = null) -> Completed {
    return os.run(
        [os.exe_path(), "run", _main(), "--"] + args,
        environment: _env(domain),
        stdin_text: stdin_text
    )
}

#: Start `jros args...` on `domain` in the background.
pub fn spawn_jros(domain: int, args: list[str]) -> Process {
    let p = os.spawn([os.exe_path(), "run", _main(), "--"] + args, environment: _env(domain))
    p.close_stdin()
    return p
}

#: Stop a background `jros` and return what it printed.
pub fn stop(p: Process) -> str {
    if p.poll() == null { p.kill() }
    let out = p.read_stdout()
    p.wait()
    return out
}

var _serial = 0

#: Demo processes of one test, killed by `close`.
pub class Peers {
    pub let domain: int
    pub var procs: list[Process]
    pub var reports: list[str]

    pub fn init(self, domain: int) {
        self.domain = domain
        self.procs = []
        self.reports = []
    }

    #: Start `cli_peer.jai role` and wait until it reports ready.
    pub fn start(self, role: str, rate: float = 10.0) -> str {
        _serial += 1
        let report = f"{os.temp_dir()}/jros_peer_{os.pid()}_{_serial}.txt"
        let child = os.spawn(
            [
                os.exe_path(),
                "run",
                Path(tests_dir()).join("cli_peer.jai").to_str(),
                role,
                str(self.domain),
                report,
                str(rate),
            ]
        )
        child.close_stdin()
        self.procs.push(child)
        self.reports.push(report)
        self.wait_for(report, "ready", 30000, child)
        return report
    }

    #: Wait until the report file `report` has a line starting with `key`; returns that line.
    pub fn wait_for(self, report: str, key: str, timeout_ms: int, child: Process? = null) -> str {
        let deadline = monotonic_ns() + timeout_ms * 1_000_000
        loop {
            if Path(report).exists() {
                for line in read_file(report).split("\n") {
                    if line.starts_with(key) { return line }
                }
            }
            if monotonic_ns() > deadline {
                throw RuntimeError(f"peer report {report} never said {key}")
            }
            if child != null and child.poll() != null {
                throw RuntimeError(f"peer for {report} exited: {child.read_stderr()}")
            }
            __prim__.sleep(0.01)
        }
    }

    #: Kill every peer, remove the reports and unlink the domain's registry.
    pub fn close(self) -> void {
        for p in self.procs {
            if p.poll() == null { p.kill() }
            p.wait()
        }
        for r in self.reports {
            if Path(r).exists() { Path(r).remove() }
        }
        self.procs = []
        jros(self.domain, ["topic", "list"])
        unlink_registry(self.domain)
    }
}

#: Unlink `/jairos.<domain>.registry`.
pub fn unlink_registry(domain: int) -> void { __prim__.shm_unlink(f"/jairos.{domain}.registry") }

fn _golden_dir() -> Path { return Path(tests_dir()).join("golden", "cli") }

#: The text of golden `name` (without `.txt`).
pub fn golden(name: str) -> str { return _golden_dir().join(name + ".txt").read_text() }

#: The `ros2` arguments golden `name` was captured with, discovery flags included.
pub fn golden_args(name: str) -> list[str] {
    let index = parse(_golden_dir().join("index.json").read_text())
    let argv: list[any] = index[name]["argv"]
    return argv.slice(1, argv.len()).map(|a| str(a))
}

#: The goldens whose names start with `prefix`.
pub fn golden_names(prefix: str) -> list[str] {
    let index = parse(_golden_dir().join("index.json").read_text())
    return sorted(index.keys().filter(|k| k.starts_with(prefix)))
}

#: Collects mismatches so one test reports all of them.
pub class Diffs {
    pub var items: list[str]

    pub fn init(self) { self.items = [] }

    #: Record a mismatch when `got` differs from `want`.
    pub fn same(self, what: str, got: str, want: str) -> void {
        if got != want { self.items.push(f"{what}:\n--- got\n{got}\n--- want\n{want}") }
    }

    #: Record `what` unless `ok`.
    pub fn check(self, what: str, ok: bool) -> void {
        if not ok { self.items.push(what) }
    }

    #: Everything recorded, as one message.
    pub fn text(self) -> str { return "\n\n".join(self.items) }
}

let GRAPH_DOMAIN: int = claim_test_domain()

fn drop_lines(text: str, keep: any) -> str { return "\n".join(text.split("\n").filter(keep)) }

fn no_hidden(text: str) -> str { return drop_lines(text, |l| not l.starts_with("/_")) }

fn node_info(text: str) -> str {
    return drop_lines(
        text,
        |l| l != "    /parameter_events: rcl_interfaces/msg/ParameterEvent" and l.strip() != ""
    )
}

fn topic_info_v(text: str) -> str {
    let depth = Regex("KEEP_LAST \\(\\d+\\)")
    var out: list[str] = []
    for line in text.split("\n") {
        if line == "Links:" { break }
        if line.starts_with("GID: ") { continue }
        out.push(depth.replace_all(line, "UNKNOWN"))
    }
    return "\n".join(out).rstrip("\n")
}

fn chatter_only(text: str) -> str {
    return drop_lines(text, |l| not l.starts_with(" * ") or l.contains("/chatter"))
}

fn counter(text: str) -> str {
    return Regex("Hello World: \\d+").replace_all(text, "Hello World: N")
}

fn sim_time_only(text: str) -> str {
    return drop_lines(
        text,
        |l| l.starts_with("/") or l.strip() == "use_sim_time" or l.strip() == ""
    )
}

fn compare(d: Diffs, name: str, normalize: any) -> void {
    let r = jros(GRAPH_DOMAIN, golden_args(name))
    d.same(
        f"{name} (exit {r.exit_code}, stderr {r.stderr})",
        normalize(r.stdout),
        normalize(golden(name))
    )
}

fn test_list_info_and_calls_match_ros2() -> void {
    let peers = Peers(GRAPH_DOMAIN)
    let d = Diffs()
    try {
        peers.start("talker", 10.0)
        peers.start("listener")
        peers.start("add_two_ints_server")
        peers.start("fibonacci")
        let same = |t| t
        for name in [
            "node_list",
            "node_list_-c",
            "topic_list",
            "topic_list_-t",
            "topic_list_-c",
            "topic_info_.chatter",
            "topic_type_.chatter",
            "topic_find_std_msgs.msg.String",
            "service_list",
            "service_list_-t",
            "service_list_-c",
            "service_type_.add_two_ints",
            "service_find_example_interfaces.srv.AddTwoInts",
            "action_list",
            "action_list_-t",
            "action_info_.fibonacci",
            "action_info_.fibonacci_-t",
            "action_type_.fibonacci",
            "param_get_.talker_use_sim_time",
            "param_get_.talker_use_sim_time_--hide-type",
            "param_describe_.talker_use_sim_time",
        ] {
            compare(d, name, same)
        }
        compare(d, "node_list_-a", no_hidden)
        for name in [
            "node_info_.talker",
            "node_info_.listener",
            "node_info_.add_two_ints_server",
            "node_info_.minimal_action_server",
        ] {
            compare(d, name, node_info)
        }
        compare(d, "topic_info_.chatter_-v", topic_info_v)
        let links = jros(GRAPH_DOMAIN, ["topic", "info", "/chatter", "--verbose"]).stdout
        d.check(
            f"links: {links}",
            Regex("\nLinks:\n  /talker pid \\d+ \\(std_msgs/msg/String\\) -> /listener pid \\d+ \\(std_msgs/msg/String\\): shared-memory, sent \\d+, dropped 0, taken \\d+(, age [0-9.]+ ms \\(max [0-9.]+\\))?(, [0-9.]+ Hz)?\n").find(links) !=
                null
        )
        compare(d, "topic_list_-v", chatter_only)
        compare(d, "param_list_.talker", sim_time_only)
        compare(d, "param_list", sim_time_only)
        compare(d, "topic_echo_.chatter_--once", counter)
        compare(d, "topic_echo_.chatter_--once_--csv", counter)
        compare(d, "topic_echo_.chatter_--once_--field_data", counter)
        compare(
            d,
            "service_call_.add_two_ints_example_interfaces.srv.AddTwoInts",
            |t| drop_lines(t, |l| l != "waiting for service to become available...")
        )
        let goal_id = |t| Regex("ID: [0-9a-f]{32}").replace_all(t, "ID: X")
        compare(d, "action_send_goal_.fibonacci_example_interfaces.action.Fibonacci", goal_id)
        compare(d, "action_send_goal_.fibonacci_example_interfaces.action.Fibonacci_-f", goal_id)
        let dump = jros(GRAPH_DOMAIN, ["param", "dump", "/talker"])
        d.check(
            f"param dump: {dump.stdout} {dump.stderr} exit {dump.exit_code}",
            dump.stdout.starts_with("/talker:\n  ros__parameters:\n") and
                dump.stdout.contains("\n    use_sim_time: false\n")
        )
        d.check(
            "ros2 dumps use_sim_time the same way",
            golden("param_dump_.talker").contains("\n    use_sim_time: false\n")
        )
        compare(d, "param_set_.talker_use_sim_time_false", |t| t)
        let missing = jros(GRAPH_DOMAIN, golden_args("node_info_.nonexistent"))
        d.check(
            f"node info of a missing node: {missing.exit_code} {missing.stderr}",
            missing.exit_code == 1 and missing.stderr.contains("Unable to find node '/nonexistent'")
        )
        let echo = spawn_jros(
            GRAPH_DOMAIN,
            ["topic", "echo", "/jros_golden", "std_msgs/msg/String"]
        )
        compare(
            d,
            "topic_pub_--once_.jros_golden_std_msgs.msg.String",
            |t| drop_lines(t, |l| not l.starts_with("Waiting for at least"))
        )
        let heard = stop(echo)
        d.check(f"echo saw the published message: {heard}", heard.contains("data: hi"))
        let daemon = jros(GRAPH_DOMAIN, ["daemon", "status"])
        d.same("daemon status", daemon.stdout.split("\n")[0], golden("daemon_status").strip())
        let doctor = jros(GRAPH_DOMAIN, ["doctor"])
        d.same(
            "doctor",
            Regex("\\d+").replace_all(doctor.stdout, "N"),
            Regex("\\d+").replace_all(golden("doctor"), "N")
        )
    } finally {
        peers.close()
    }
    assert_true(d.items.len() == 0, d.text())
}

let LIVE_DOMAIN: int = claim_test_domain()

fn run_for(args: list[str], seconds: float) -> str {
    let p = spawn_jros(LIVE_DOMAIN, args)
    __prim__.sleep(seconds)
    return stop(p)
}

fn run_until(args: list[str], pattern: str) -> str {
    let rx = Regex(pattern)
    var out = ""
    for seconds in [3.0, 6.0, 12.0] {
        out = run_for(args, seconds)
        if rx.find(out) != null { return out }
    }
    return out
}

fn wait_subscribed(domain: int, topic: str, count: int) -> bool {
    let deadline = monotonic_ns() + 60_000_000_000
    while monotonic_ns() < deadline {
        if jros(domain, ["topic", "info", topic]).stdout.contains(f"Subscription count: {count}") {
            return true
        }
        __prim__.sleep(0.1)
    }
    return false
}

fn test_live_verbs_lifecycle_components_and_params() -> void {
    let peers = Peers(LIVE_DOMAIN)
    let d = Diffs()
    let j = |args| jros(LIVE_DOMAIN, args)
    try {
        peers.start("talker", 20.0)
        peers.start("stamped", 20.0)
        peers.start("latched")
        let sink = peers.start("sink")
        peers.start("lifecycle")
        peers.start("params")
        peers.start("container")
        let hz_pattern = "average rate: \\d+\\.\\d{3}\n\tmin: \\d+\\.\\d{3}s max: \\d+\\.\\d{3}s std dev: \\d+\\.\\d{5}s window: \\d+"
        let hz = run_until(["topic", "hz", "/chatter", "--window", "50"], hz_pattern)
        d.check(f"hz: {hz}", Regex(hz_pattern).find(hz) != null)
        let bw_pattern = "B/s from \\d+ messages\n\tMessage size mean: \\d+\\.\\d\\d B"
        let bw = run_until(["topic", "bw", "/chatter"], bw_pattern)
        d.check(
            f"bw: {bw}",
            bw.starts_with("Subscribed to [/chatter]\n") and Regex(bw_pattern).find(bw) != null
        )
        let delay_pattern = "average delay: -?\\d+\\.\\d{3}\n\tmin: "
        let delay = run_until(["topic", "delay", "/pose"], delay_pattern)
        d.check(f"delay: {delay}", Regex(delay_pattern).find(delay) != null)
        let no_header = j(["topic", "delay", "/chatter"])
        d.check(
            f"delay without a header: {no_header.stderr}",
            no_header.exit_code == 1 and no_header.stderr.contains("msg does not have header")
        )
        let flow = j(["topic", "echo", "/pose", "--once", "--flow-style"])
        d.check(
            f"flow style: {flow.stdout}",
            flow.stdout.starts_with("{header: {stamp: {sec: ") and
                flow.stdout.contains("frame_id: map}")
        )
        let latched = j(["topic", "echo", "/latched", "--once"])
        d.same("latched echo", latched.stdout, "data: kept\n---\n")
        let no_arr = j(["topic", "echo", "/pose", "--once", "--field", "header.frame_id"])
        d.same("nested field", no_arr.stdout, "map\n---\n")
        let pub_ = j(
            [
                "topic",
                "pub",
                "-t",
                "3",
                "-r",
                "20",
                "/jros_out",
                "std_msgs/msg/String",
                "{data: hello}",
            ]
        )
        d.check(
            f"pub -t 3: {pub_.stdout}",
            pub_.exit_code == 0 and
                pub_.stdout.contains("publishing #3: std_msgs.msg.String(data='hello')")
        )
        peers.wait_for(sink, "got hello", 5000)
        let info = j(["topic", "info", "/chatter", "-v"])
        d.check(
            f"info lists the CLI-free talker link: {info.stdout}",
            info.stdout.contains("Links:") or info.stdout.contains("Subscription count: 0")
        )
        d.same("lifecycle nodes", j(["lifecycle", "nodes"]).stdout, "/lc_talker\n")
        d.same(
            "lifecycle get",
            j(["lifecycle", "get", "/lc_talker"]).stdout,
            golden("lifecycle_get_.lc_talker")
        )
        d.same(
            "lifecycle list",
            j(["lifecycle", "list", "/lc_talker"]).stdout,
            golden("lifecycle_list_.lc_talker")
        )
        d.same(
            "lifecycle list -a",
            j(["lifecycle", "list", "/lc_talker", "-a"]).stdout,
            golden("lifecycle_list_.lc_talker_-a")
        )
        let set_ = j(["lifecycle", "set", "/lc_talker", "configure"])
        d.same(
            f"lifecycle set (exit {set_.exit_code}, stderr {set_.stderr}, nodes {j(["node", "list", "-a"]).stdout})",
            set_.stdout,
            golden("lifecycle_set_.lc_talker_configure")
        )
        d.same(
            "lifecycle get after configure",
            j(["lifecycle", "get", "/lc_talker"]).stdout,
            golden("lifecycle_get_.lc_talker_after_configure")
        )
        let bad = j(["lifecycle", "set", "/lc_talker", "configure"])
        d.check(
            f"configure twice: {bad.stderr}",
            bad.exit_code == 1 and bad.stderr.contains("Unknown transition requested")
        )
        d.same(
            "param list --param-type",
            j(["param", "list", "/param_node", "--param-type"]).stdout,
            "  enabled (type: boolean)\n  gain (type: double)\n  label (type: string)\n  names (type: string array)\n  ns.inner (type: integer)\n  qos_overrides./parameter_events.publisher.depth (type: integer)\n  qos_overrides./parameter_events.publisher.durability (type: string)\n  qos_overrides./parameter_events.publisher.history (type: string)\n  qos_overrides./parameter_events.publisher.reliability (type: string)\n  rate (type: integer)\n  start_type_description_service (type: boolean)\n  temp (type: integer)\n  use_sim_time (type: boolean)\n"
        )
        d.same(
            "param get string array",
            j(["param", "get", "/param_node", "names"]).stdout,
            "String values are: ['a', 'b']\n"
        )
        d.same(
            "param set negative",
            j(["param", "set", "/param_node", "gain", "-0.25"]).stdout,
            "Set parameter successful\n"
        )
        d.same(
            "param get double",
            j(["param", "get", "/param_node", "gain"]).stdout,
            "Double value is: -0.25\n"
        )
        let wrong = j(["param", "set", "/param_node", "rate", "fast"])
        d.check(
            f"param set wrong type: {wrong.stderr}",
            wrong.exit_code == 0 and wrong.stderr.starts_with("Setting parameter failed")
        )
        let file = f"{os.temp_dir()}/jros_params_{os.pid()}.yaml"
        Path(file).write_text(
            "/param_node:\n  ros__parameters:\n    rate: 42\n/**:\n  ros__parameters:\n    gain: 2.0\n"
        )
        d.same(
            "param load",
            j(["param", "load", "/param_node", file]).stdout,
            "Set parameter rate successful\nSet parameter gain successful\n"
        )
        d.same(
            "param load --no-use-wildcard",
            j(["param", "load", "/param_node", file, "--no-use-wildcard"]).stdout,
            "Set parameter rate successful\n"
        )
        Path(file).remove()
        let dump = j(["param", "dump", "/param_node"]).stdout
        d.check(
            f"param dump: {dump}",
            dump.contains("    rate: 42\n") and dump.contains("    ns:\n      inner: 3\n")
        )
        let deleted = j(["param", "delete", "/param_node", "temp"])
        d.same(
            f"param delete (exit {deleted.exit_code}, stderr {deleted.stderr})",
            deleted.stdout,
            "Deleted parameter successfully\n"
        )
        d.same(
            "param after delete",
            j(["param", "get", "/param_node", "temp"]).stdout,
            "Parameter not set.\n"
        )
        let static_ = j(["param", "delete", "/param_node", "label"])
        d.check(
            f"deleting a statically typed parameter: {static_.stderr}",
            static_.exit_code == 0 and static_.stderr.starts_with("Deleting parameter failed")
        )
        let missing = j(["param", "get", "/nobody", "x"])
        d.check(
            f"param on a missing node: {missing.stderr}",
            missing.exit_code == 1 and missing.stderr.contains("Node not found")
        )
        d.same(
            "component list --containers-only",
            j(["component", "list", "--containers-only"]).stdout,
            "/ComponentManager\n"
        )
        let load = j(
            [
                "component",
                "load",
                "/ComponentManager",
                "composition",
                "composition::Talker",
            ]
        )
        d.same(
            "component load",
            load.stdout,
            "Loaded component 1 into '/ComponentManager' container node as '/talker'\n"
        )
        let load2 = j(
            [
                "component",
                "load",
                "/ComponentManager",
                "composition",
                "composition::Listener",
                "-n",
                "heard",
                "-r",
                "chatter:=chat2",
            ]
        )
        d.same(
            "component load with a name",
            load2.stdout,
            "Loaded component 2 into '/ComponentManager' container node as '/heard'\n"
        )
        d.same(
            "component list",
            j(["component", "list"]).stdout,
            "/ComponentManager\n  1  /talker\n  2  /heard\n"
        )
        d.check(
            "the loaded listener subscribes to the remapped topic",
            j(["node", "info", "/heard"]).stdout.contains("    /chat2: std_msgs/msg/String")
        )
        d.same(
            "component unload",
            j(["component", "unload", "/ComponentManager", "1"]).stdout,
            "Unloaded component 1 from '/ComponentManager' container node\n"
        )
        let types = j(["component", "types"]).stdout
        d.check(
            f"component types: {types}",
            types.contains("composition\n  composition::Client\n  composition::Listener\n")
        )
        let bogus = j(
            [
                "component",
                "load",
                "/ComponentManager",
                "composition",
                "composition::Nope",
            ]
        )
        d.check(
            f"loading a missing component: {bogus.stderr}",
            bogus.exit_code == 1 and bogus.stderr.contains("Failed to load component")
        )
        let standalone = spawn_jros(
            LIVE_DOMAIN,
            [
                "component",
                "standalone",
                "composition",
                "composition::Listener",
                "-c",
                "solo",
                "-n",
                "solo_listener",
            ]
        )
        let deadline = monotonic_ns() + 60_000_000_000
        var nodes = ""
        while monotonic_ns() < deadline and not nodes.contains("/solo_listener") {
            nodes = j(["node", "list"]).stdout
            __prim__.sleep(0.1)
        }
        d.check(
            f"component standalone: {nodes}",
            nodes.contains("/solo\n") and nodes.contains("/solo_listener\n")
        )
        d.same(
            "standalone container list",
            j(["component", "list", "/solo"]).stdout,
            "  1  /solo_listener\n"
        )
        stop(standalone)
        peers.start("introspected")
        let events = spawn_jros(LIVE_DOMAIN, ["service", "echo", "/add_ints", "--once"])
        let ready = wait_subscribed(LIVE_DOMAIN, "/add_ints/_service_event", 1)
        let call = j(
            [
                "service",
                "call",
                "/add_ints",
                "example_interfaces/srv/AddTwoInts",
                "{a: 4, b: 5}",
            ]
        )
        d.check(f"service call: {call.stdout}", call.stdout.contains("AddTwoInts_Response(sum=9)"))
        let deadline2 = monotonic_ns() + 60_000_000_000
        while events.poll() == null and monotonic_ns() < deadline2 { __prim__.sleep(0.05) }
        let echoed = stop(events)
        d.check(
            f"service echo: subscribed {ready}, got {echoed}",
            echoed.contains("info:\n  event_type: ") and echoed.contains("\n---")
        )
        let hidden = j(["node", "list", "-a"]).stdout
        d.check(
            f"the CLI's own nodes are gone after each verb: {hidden}",
            not hidden.contains("/_jros_")
        )
    } finally {
        peers.close()
    }
    assert_true(d.items.len() == 0, d.text())
}

let BAG_DOMAIN: int = claim_test_domain()

fn test_bag_record_play_info_convert_reindex_and_doctor() -> void {
    let peers = Peers(BAG_DOMAIN)
    let d = Diffs()
    let j = |args| jros(BAG_DOMAIN, args)
    let base = f"{os.temp_dir()}/jros_bag_{os.pid()}"
    try {
        peers.start("talker", 20.0)
        peers.start("stamped", 20.0)
        let rec = j(["bag", "record", "/chatter", "/pose", "-o", base, "--max-messages", "30"])
        d.check(
            f"record: {rec.stdout} {rec.stderr}",
            rec.exit_code == 0 and
                rec.stdout.contains("Subscribed to topic '/chatter'") and
                rec.stdout.contains("Recording stopped")
        )
        let info = j(["bag", "info", base])
        d.check(
            f"bag info: {info.stdout}",
            info.stdout.contains("Storage id:        mcap") and
                info.stdout.contains("Messages:          30") and
                info.stdout.contains("Topic: /chatter | Type: std_msgs/msg/String")
        )
        d.same("bag info -t", j(["bag", "info", base, "-t"]).stdout, "/chatter\n/pose\n")
        let echo = spawn_jros(BAG_DOMAIN, ["topic", "echo", "/replayed", "std_msgs/msg/String"])
        d.check("the echo before play subscribed", wait_subscribed(BAG_DOMAIN, "/replayed", 1))
        let play = j(
            [
                "bag",
                "play",
                base,
                "--topics",
                "/chatter",
                "-m",
                "/chatter:=/replayed",
                "-r",
                "4",
                "--clock",
                "20",
            ]
        )
        d.check(f"play: {play.stderr}", play.exit_code == 0)
        __prim__.sleep(0.3)
        let heard = stop(echo)
        d.check(f"the replay reached a subscriber: {heard}", heard.contains("data: 'Hello World: "))
        Path(base + "_out.yaml").write_text(
            f"output_bags:\n- uri: {base}_pose\n  topics: [/pose]\n"
        )
        let conv = j(["bag", "convert", "-i", base, "-o", base + "_out.yaml"])
        d.check(f"convert: {conv.stdout} {conv.stderr}", conv.exit_code == 0)
        d.same("converted topics", j(["bag", "info", base + "_pose", "-t"]).stdout, "/pose\n")
        Path(base).join("metadata.yaml").remove()
        let re = j(["bag", "reindex", base])
        d.check(
            f"reindex: {re.stdout}",
            re.stdout.contains(": 30 messages") and Path(base).join("metadata.yaml").exists()
        )
        d.same("bag list storage", j(["bag", "list", "storage"]).stdout, "mcap\n")
        peers.start("be_pub")
        let refused = peers.start("rel_sub")
        peers.wait_for(refused, "refused", 5000)
        let doc = j(["doctor"])
        d.check(
            f"doctor sees the QoS mismatch: {doc.stdout} {doc.stderr}",
            doc.exit_code == 1 and
                doc.stdout.contains("Failed modules:  qos compatibility") and
                doc.stderr.contains("QoS mismatch (RELIABILITY)")
        )
        let report = j(["doctor", "--report"]).stdout
        d.check(
            f"doctor report: {report}",
            report.contains("   REGISTRY\n") and
                report.contains("   TOPIC LIST\n") and
                Regex("\ntopic +: /chatter\n").find(report) != null
        )
    } finally {
        peers.close()
        for suffix in ["", "_pose"] {
            let dir = Path(base + suffix)
            if dir.exists() {
                for f in dir.list() { f.remove() }
                dir.remove()
            }
        }
        if Path(base + "_out.yaml").exists() { Path(base + "_out.yaml").remove() }
    }
    assert_true(d.items.len() == 0, d.text())
}
