#: `jros` verbs that need no running system: `interface` against the ros2 goldens, argument parsing
#: and exit codes, message YAML, daemon, security, multicast over loopback, and doctor on an empty domain.
import std.os as os
from std.os import Completed
from jairos.testing import claim_test_domain
from std.io import Path
from std.json import parse
from std.test import assert_eq, assert_true
from jairos.cli.args import Parser
from jairos.cli.msgfmt import resolve, build, parse_values, message_yaml, message_csv, Abbrev, py_repr

let DOMAIN: int = claim_test_domain()

fn tests_dir() -> str {
    for line in __prim__.traceback() {
        let at = line.find("test_cli_offline.jai")
        if at >= 0 {
            var dir = line.slice(line.find(" (") + 2, at)
            if dir.starts_with("<test ") { dir = dir.slice(6, dir.len()) }
            if not dir.starts_with("/") { dir = os.cwd() + "/" + dir }
            return dir
        }
    }
    return Path(os.cwd()).join("packages", "jairos", "tests").to_str() + "/"
}

fn jros(args: list[str]) -> Completed {
    var e = os.environ()
    e["ROS_DOMAIN_ID"] = str(DOMAIN)
    let main = Path(tests_dir()).join("..", "src", "jairos", "cli", "main.jai").normalize().to_str()
    return os.run([os.exe_path(), "run", main, "--"] + args, environment: e)
}

fn golden_dir() -> Path { return Path(tests_dir()).join("golden", "cli") }

fn _not_in_env(line: str) -> bool {
    let t = line.strip()
    return t.starts_with("control_msgs") or
        t.starts_with("controller_manager_msgs") or
        t.starts_with("ackermann_msgs") or
        t.starts_with("action_tutorials_interfaces") or
        t.starts_with("turtlesim") or
        t.starts_with("moveit_msgs") or
        t.starts_with("object_recognition_msgs") or
        t.starts_with("octomap_msgs")
}

fn test_interface_verbs_match_ros2() -> void {
    let index = parse(golden_dir().join("index.json").read_text())
    var diffs: list[str] = []
    var count = 0
    for name in sorted(index.keys()) {
        if not name.starts_with("interface_") { continue }
        let entry = index[name]
        if entry["exit_code"] != 0 { continue }
        let argv: list[any] = entry["argv"]
        let r = jros(argv.slice(1, argv.len()).map(|a| str(a)))
        let want = golden_dir().join(name + ".txt").read_text()
        let unordered = name.starts_with("interface_package_")
        let got_lines = r.stdout.split("\n").filter(|l| not _not_in_env(l))
        let got_text = if unordered { "\n".join(sorted(got_lines)) } else { "\n".join(got_lines) }
        let want_text = if unordered { "\n".join(sorted(want.split("\n"))) } else { want }
        if got_text != want_text {
            diffs.push(
                f"{name} (exit {r.exit_code} {r.stderr}):\n--- got\n{r.stdout}\n--- want\n{want}"
            )
        }
        count += 1
    }
    assert_true(count >= 40, f"only {count} interface goldens")
    assert_true(diffs.len() == 0, "\n\n".join(diffs))
}

fn test_interface_short_names_and_unknown_types() -> void {
    let short = jros(["interface", "show", "std_msgs/String"])
    assert_eq(short.stdout, golden_dir().join("interface_show_std_msgs.msg.String.txt").read_text())
    let unknown = jros(["interface", "show", "std_msgs/msg/Nope"])
    assert_eq(unknown.exit_code, 1)
    assert_true(unknown.stderr.contains("Unknown interface"), unknown.stderr)
}

fn test_parser_handles_short_flags_numbers_and_usage_errors() -> void {
    let p = Parser("jros topic pub")
    p.flag("-1 --once", "once")
    p.value("-t --times", "times", "0")
    p.positional("topic")
    p.positional("value", required: false)
    let a = p.parse(["-1", "-t", "3", "/x", "-0.5"]) ?? {}
    assert_eq(a["once"], true)
    assert_eq(a["times"], "3")
    assert_eq(a["topic"], "/x")
    assert_eq(a["value"], "-0.5")
    let q = Parser("jros x")
    q.positional("name")
    assert_true(q.parse([]) == null)
    assert_eq(q.status, 2)
    let usage = jros(["topic", "list", "--bogus"])
    assert_eq(usage.exit_code, 2)
    assert_true(
        usage.stderr.contains("jros topic list: error: unrecognized arguments: --bogus"),
        usage.stderr
    )
    let missing = jros(["topic", "echo"])
    assert_eq(missing.exit_code, 2)
    assert_true(
        missing.stderr.contains("the following arguments are required: topic_name"),
        missing.stderr
    )
    let verbs = jros(["topic"])
    assert_eq(verbs.exit_code, 2)
    assert_true(
        verbs.stdout.contains("  hz     Print the average receiving rate to screen"),
        verbs.stdout
    )
    let bad = jros(["nope"])
    assert_eq(bad.exit_code, 2)
    let help = jros(["--help"])
    assert_eq(help.exit_code, 0)
    for verb in [
        "action",
        "bag",
        "component",
        "daemon",
        "doctor",
        "interface",
        "lifecycle",
        "multicast",
        "node",
        "param",
        "security",
        "service",
        "topic",
        "wtf",
    ] {
        assert_true(help.stdout.contains(f"  {verb}"), verb)
    }
}

fn test_messages_print_as_ros2_yaml_and_csv() -> void {
    let js = resolve("sensor_msgs/msg/JointState")
    let m = build(
        js,
        parse_values("{name: [a, 'yes'], position: [1, 2.5], header: {frame_id: ''}}")
    )
    let y = message_yaml(m, js.TYPE_NAME, Abbrev())
    assert_eq(
        y,
        "header:\n  stamp:\n    sec: 0\n    nanosec: 0\n  frame_id: ''\nname:\n- a\n- 'yes'\nposition:\n- 1.0\n- 2.5\nvelocity: []\neffort: []\n"
    )
    assert_eq(
        message_yaml(m, js.TYPE_NAME, Abbrev(), true),
        "{header: {stamp: {sec: 0, nanosec: 0}, frame_id: ''}, name: [a, 'yes'], position: [1.0, 2.5], velocity: [], effort: []}\n"
    )
    assert_eq(message_csv(m, js.TYPE_NAME, Abbrev()), "0,0,,a,yes,1.0,2.5")
    let short = message_yaml(m, js.TYPE_NAME, Abbrev(1, true, true))
    assert_true(short.contains("name: '<sequence type: string, length: 2>'"), short)
    assert_true(short.contains("frame_id: '<string length: <0>>'"), short)
    let s = resolve("std_msgs/String")
    let long = build(s, parse_values("data: abcdef"))
    assert_eq(message_yaml(long, s.TYPE_NAME, Abbrev(3)), "data: abc...\n")
    assert_eq(py_repr(long, s.TYPE_NAME), "std_msgs.msg.String(data='abcdef')")
    let stamped = build(resolve("geometry_msgs/msg/PoseStamped"), parse_values("{header: auto}"))
    assert_true(stamped.header.stamp.sec > 1_600_000_000)
    let pub_ = jros(["topic", "pub", "/x", "std_msgs/msg/String", "{nope: 1}"])
    assert_eq(pub_.exit_code, 1)
    assert_true(pub_.stderr.contains("has no attribute 'nope'"), pub_.stderr)
}

fn test_daemon_security_doctor_and_multicast() -> void {
    let daemon = jros(["daemon", "status"])
    assert_eq(daemon.exit_code, 0)
    assert_true(
        daemon.stdout.starts_with("The daemon is not running\njaiROS needs no daemon"),
        daemon.stdout
    )
    let ks = f"{os.temp_dir()}/jros_ks_{os.pid()}"
    assert_eq(jros(["security", "create_keystore", ks]).exit_code, 0)
    assert_eq(jros(["security", "create_enclave", ks, "/demo/talker"]).exit_code, 0)
    let listed = jros(["security", "list_enclaves", ks])
    assert_eq(listed.exit_code, 0)
    assert_eq(listed.stdout, "/demo/talker\n")
    let missing = jros(["security", "list_enclaves", ks + "_none"])
    assert_eq(missing.exit_code, 1)
    assert_true(missing.stderr.contains("not a keystore"), missing.stderr)
    Path(ks).remove(recursive: true)
    __prim__.shm_unlink(f"/jairos.{DOMAIN}.registry")
    let doc = jros(["wtf", "--report"])
    assert_eq(doc.exit_code, 0)
    assert_true(
        doc.stdout.contains("absent (no jaiROS process has joined this domain yet)"),
        doc.stdout
    )
    var e = os.environ()
    let main = Path(tests_dir()).join("..", "src", "jairos", "cli", "main.jai").normalize().to_str()
    let port = 40000 + os.pid() % 20000
    let receiver = os.spawn(
        [
            os.exe_path(),
            "run",
            main,
            "--",
            "multicast",
            "receive",
            "-g",
            "127.0.0.1",
            "-p",
            str(port),
            "-t",
            "20",
        ],
        environment: e
    )
    receiver.close_stdin()
    __prim__.sleep(1.0)
    var sent = jros(["multicast", "send", "-g", "127.0.0.1", "-p", str(port)])
    assert_eq(sent.stdout, "Sending one UDP multicast datagram...\n")
    var waited = 0
    while receiver.poll() == null and waited < 100 {
        __prim__.sleep(0.1)
        waited += 1
        if waited % 20 == 0 {
            sent = jros(["multicast", "send", "-g", "127.0.0.1", "-p", str(port)])
        }
    }
    if receiver.poll() == null { receiver.kill() }
    let out = receiver.read_stdout()
    receiver.wait()
    assert_true(out.contains("Received from 127.0.0.1:") and out.contains(": 'Hello World!'"), out)
}
