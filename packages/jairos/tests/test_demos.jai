#: The ported ROS 2 Jazzy demos print what the real ones print: each scenario runs on jaiROS and
#: is compared, process by process and stream by stream, with goldens recorded from ROS 2.
import std.os as os
from std.os import Process
from std.io import Path, write_file
from std.tty import Pty
from std.json import parse
from std.time import monotonic_ns
from std.re import Regex
from std.test import assert_true
from jairos.testing import claim_test_domain, release_test_domain

#: The `packages/jairos/tests` directory.
pub fn tests_dir() -> str {
    for line in __prim__.traceback() {
        let at = line.find("test_demos.jai")
        if at >= 0 {
            var dir = line.slice(line.find(" (") + 2, at)
            if dir.starts_with("<test ") { dir = dir.slice(6, dir.len()) }
            if not dir.starts_with("/") { dir = os.cwd() + "/" + dir }
            return dir
        }
    }
    return Path(os.cwd()).join("packages", "jairos", "tests").to_str() + "/"
}

fn _golden_dir() -> Path { return Path(tests_dir()).join("golden", "demos") }

fn _main() -> str {
    return Path(tests_dir()).join("..", "src", "jairos", "cli", "main.jai").normalize().to_str()
}

#: The parsed `scenarios.json`.
pub fn load_spec() -> any { return parse(_golden_dir().join("scenarios.json").read_text()) }

#: The scenario named `name`.
pub fn scenario(spec: any, name: str) -> any {
    for s in spec["scenarios"] {
        if s["name"] == name { return s }
    }
    throw KeyError(f"no demo scenario {name}")
}

#: The recorded ROS 2 result of scenario `name`.
pub fn golden(name: str) -> any { return parse(_golden_dir().join(name + ".json").read_text()) }

#: Normalizes identity and time (timestamps, ids, escapes) in output lines, nothing else.
pub class Normalizer {
    var rules: list[tuple[Regex, str]]
    var addresses: Regex

    pub fn init(self, spec: any) {
        self.addresses = Regex(spec["addresses"])
        self.rules = []
        for r in spec["normalize"] { self.rules.push((Regex(r[0]), str(r[1]))) }
    }

    #: Each distinct memory address in `found` becomes `<ADDR1>`, `<ADDR2>`, ... in order of first
    #: appearance, so equal addresses (zero-copy handoff) stay visibly equal.
    pub fn number_addresses(self, found: list[str]) -> list[str] {
        var seen: dict[str, str] = {}
        var out: list[str] = []
        for line in found {
            var text = ""
            var at = 0
            for m in self.addresses.find_all(line) {
                let a = m.text()
                if not seen.has(a) { seen[a] = f"<ADDR{seen.len() + 1}>" }
                text += line.slice(at, m.start) + seen[a]
                at = m.end
            }
            out.push(text + line.slice(at, line.len()))
        }
        return out
    }

    #: `text` with every rule applied in order.
    pub fn apply(self, text: str) -> str {
        var t = text
        for (re, repl) in self.rules { t = re.replace_all(t, repl) }
        return t
    }
}

fn _jros_args(conf: any) -> list[str] {
    if conf.has("jros") { return conf["jros"].map(|w| str(w)) }
    if conf.has("run") { return ["run"] + conf["run"].map(|w| str(w)) }
    if conf.has("launch") { return ["launch"] + conf["launch"].map(|w| str(w)) }
    return conf["cli"].map(|w| str(w))
}

fn _read_lines(path: str, norm: Normalizer) -> list[str] {
    if not Path(path).exists() { return [] }
    let text = Path(path).read_text()
    var out: list[str] = []
    for line in text.split("\n") { out.push(norm.apply(line)) }
    if out.len() > 0 and out[out.len() - 1] == "" { out.pop() }
    return norm.number_addresses(out)
}

#: One demo process: its output goes to two files so neither pipe can fill.
pub class DemoProc {
    pub let id: str
    pub let conf: any
    pub let out: str
    pub let err: str
    pub var proc: Process?
    pub var code: int?
    pub var stopped: bool
    pub var pty: Pty?

    pub fn init(self, conf: any, dir: str) {
        self.id = conf["id"]
        self.conf = conf
        self.out = f"{dir}/{self.id}.out"
        self.err = f"{dir}/{self.id}.err"
        self.proc = null
        self.code = null
        self.stopped = false
        self.pty = null
    }

    #: Start `jros <args>` with `env`, with SIGINT back at its default even when the test runner was
    #: started with it ignored (a background job), since the demos are stopped with SIGINT.
    pub fn start(self, env: dict[str, str], procs: dict[str, DemoProc]) -> void {
        if self.conf.has("keys") {
            let keys = self.conf["keys"]
            let target = procs[keys["proc"]].pty
            if target != null { target.type_keys(keys["text"]) }
            write_file(self.out, "")
            write_file(self.err, "")
            let k = os.spawn(["/usr/bin/true"])
            k.wait()
            self.proc = k
            return
        }
        var input = ""
        if self.conf.get("tty") ?? false {
            let t = Pty()
            self.pty = t
            input = f" <&{t.slave}"
        }
        let cmd = [os.exe_path(), "run", _main(), "--"] + _jros_args(self.conf)
        var e = env.copy()
        e["OUT"] = self.out
        e["ERR"] = self.err
        let p = os.spawn(
            ["/bin/sh", "-c", "exec /usr/bin/perl -e '$SIG{INT} = \"DEFAULT\"; exec @ARGV or die' \"$@\" >\"$OUT\" 2>\"$ERR\"" + input, "sh"] +
                cmd,
            cwd: Path(self.out).parent().text,
            environment: e
        )
        p.close_stdin()
        self.proc = p
    }

    #: Whether it was started and has not exited.
    pub fn running(self) -> bool {
        let p = self.proc
        if p == null { return false }
        if self.code == null { self.code = p.poll() }
        return self.code == null
    }

    #: Normalized lines of `stream` ("stdout" or "stderr").
    pub fn lines(self, stream: str, norm: Normalizer) -> list[str] {
        return _read_lines(if stream == "stdout" { self.out } else { self.err }, norm)
    }

    #: SIGINT, then SIGKILL after `grace_s`.
    pub fn stop(self, grace_s: float = 5.0) -> void {
        let p = self.proc
        if p == null or not self.running() { return }
        self.stopped = true
        p.signal(os.SIGINT)
        let deadline = monotonic_ns() + int(grace_s * 1e9)
        while p.poll() == null and monotonic_ns() < deadline { __prim__.sleep(0.02) }
        if p.poll() == null { p.kill() }
        p.wait()
    }
}

#: Counts lines of `file` matching `pattern` and exits once there are `count`, polling every 10 ms.
#: It runs as its own unstressed process, so a stop line is seen when it is printed even while the
#: harness itself is slowed down (`--gc-stress`), and a periodic demo is stopped where ROS 2 was.
let _WATCH = "my ($f, $re, $n) = @ARGV; my ($pos, $buf, $c) = (0, '', 0);" +
    " while (1) { if (open(my $h, '<', $f)) { seek($h, $pos, 0); local $/; my $d = <$h>;" +
    " if (defined $d) { $pos += length $d; $buf .= $d } close $h }" +
    " while ($buf =~ s/^([^\\n]*)\\n//) { $c++ if $1 =~ /$re/ }" +
    " exit 0 if $c + ($buf =~ /$re/ ? 1 : 0) >= $n; select(undef, undef, undef, 0.01) }"

fn _met(cond: any, procs: dict[str, DemoProc], watchers: dict[str, Process], start: int) -> bool {
    if cond.has("elapsed") {
        let secs: float = float(cond["elapsed"])
        return monotonic_ns() - start >= int(secs * 1e9)
    }
    let p = procs[cond["proc"]]
    if cond.get("exit") ?? false { return p.proc != null and not p.running() }
    if p.proc == null { return false }
    let stream = cond.get("stream") ?? "stderr"
    let pattern = cond.get("pattern") ?? ""
    let count: int = cond.get("count") ?? 1
    let key = f"{p.id} {stream} {count} {pattern}"
    if not watchers.has(key) {
        let file = if stream == "stdout" { p.out } else { p.err }
        watchers[key] = os.spawn(["/usr/bin/perl", "-e", _WATCH, file, pattern, str(count)])
    }
    return watchers[key].poll() != null
}

#: Run scenario `s` on jaiROS domain `domain`; returns the same shape as a golden's `procs`.
pub fn run_scenario(spec: any, s: any, domain: int) -> dict[str, any] {
    let norm = Normalizer(spec)
    let dir = f"{os.temp_dir()}/jairos_demo_{os.pid()}_{s["name"]}"
    if not Path(dir).exists() { Path(dir).mkdir() }
    var env = os.environ()
    for k in [
        "ROS_LOCALHOST_ONLY",
        "RCUTILS_LOGGING_USE_STDOUT",
        "RCUTILS_CONSOLE_OUTPUT_FORMAT",
        "JROS_TRACEBACK",
    ] {
        env.remove(k)
    }
    env["ROS_DOMAIN_ID"] = str(domain)
    env["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"
    env["RCUTILS_COLORIZED_OUTPUT"] = "0"
    env["JROS_SERVICE_WAIT"] = "120"
    let extra = s.get("env") ?? {}
    for k in extra.keys() { env[k] = str(extra[k]) }
    var order: list[DemoProc] = []
    var procs: dict[str, DemoProc] = {}
    for c in s["procs"] {
        let p = DemoProc(c, dir)
        order.push(p)
        procs[p.id] = p
    }
    let timeout_s: float = max(float(s.get("timeout") ?? 60), 240.0)
    let started = monotonic_ns()
    let deadline = started + int(timeout_s * 1e9)
    var last_start = 0
    var watchers: dict[str, Process] = {}
    try {
        loop {
            if monotonic_ns() > deadline {
                var seen: list[str] = []
                for p in order {
                    seen.push(f"{p.id}: {p.lines("stdout", norm)} {p.lines("stderr", norm)}")
                }
                throw RuntimeError(f"demo {s["name"]} timed out:\n" + "\n".join(seen))
            }
            for p in order {
                if p.proc != null { continue }
                var ready = true
                for c in p.conf.get("after") ?? [] {
                    if not _met(c, procs, watchers, started) { ready = false }
                }
                if not ready { break }
                let delay: float = float(p.conf.get("delay") ?? 0)
                if monotonic_ns() - last_start < int(delay * 1e9) { break }
                p.start(env, procs)
                last_start = monotonic_ns()
            }
            var done = true
            for c in s["until"] {
                if not _met(c, procs, watchers, started) { done = false }
            }
            if done { break }
            __prim__.sleep(0.05)
        }
        __prim__.sleep(float(s.get("settle") ?? 0))
    } finally {
        for w in watchers.values() {
            if w.poll() == null { w.kill() }
            w.wait()
        }
        for p in order.reversed() { p.stop(if p.conf.has("launch") { 20.0 } else { 5.0 }) }
    }
    var result: dict[str, any] = {}
    for p in order {
        let take = p.conf.get("take") ?? {}
        var entry: dict[str, any] = {}
        for stream in ["stdout", "stderr"] {
            var got = p.lines(stream, norm)
            if take.has(stream) {
                let n: int = take[stream]
                if got.len() > n { got = got.slice(0, n) }
            }
            entry[stream] = got
        }
        entry["exit"] = if p.stopped or p.conf.get("compare_exit") == false { null } else { p.code }
        result[p.id] = entry
    }
    for p in order {
        let t = p.pty
        if t != null { t.close() }
    }
    for f in Path(dir).list() { f.remove() }
    Path(dir).remove()
    return result
}

#: Differences between `got` and the golden `want`, one readable entry per process stream.
pub fn compare(got: dict[str, any], want: any) -> list[str] {
    var diffs: list[str] = []
    for id in want.keys() {
        let w = want[id]
        let g = got.get(id)
        if g == null {
            diffs.push(f"{id}: not run")
            continue
        }
        for stream in ["stdout", "stderr"] {
            let gl: list[any] = g[stream]
            let wl: list[any] = w[stream]
            if gl != wl {
                diffs.push(
                    f"{id} {stream}:\n--- jaiROS\n" +
                        "\n".join(gl.map(|l| str(l))) +
                        "\n--- ROS 2\n" +
                        "\n".join(wl.map(|l| str(l)))
                )
            }
        }
        if g["exit"] != w["exit"] {
            diffs.push(f"{id} exit: jaiROS {g["exit"]}, ROS 2 {w["exit"]}")
        }
    }
    return diffs
}

#: Run scenario `name` on `domain` and return its differences from the golden.
pub fn check_demo(name: str, domain: int) -> list[str] {
    let spec = load_spec()
    let got = run_scenario(spec, scenario(spec, name), domain)
    return compare(got, golden(name)["procs"])
}

fn _demo(name: str) -> void {
    let domain = claim_test_domain()
    var diffs: list[str] = []
    try {
        diffs = check_demo(name, domain)
    } finally {
        release_test_domain(domain)
    }
    assert_true(diffs.len() == 0, f"demo {name} differs from ROS 2:\n" + "\n\n".join(diffs))
}

fn test_talker_listener() -> void { _demo("talker_listener") }

fn test_listener_best_effort() -> void { _demo("listener_best_effort") }

fn test_add_two_ints() -> void { _demo("add_two_ints") }

fn test_add_two_ints_async() -> void { _demo("add_two_ints_async") }

fn test_add_two_ints_one_shot() -> void { _demo("add_two_ints_one_shot") }

fn test_add_two_ints_waiting() -> void { _demo("add_two_ints_waiting") }

fn test_one_off_timer() -> void { _demo("one_off_timer") }

fn test_reuse_timer() -> void { _demo("reuse_timer") }

fn test_even_parameters() -> void { _demo("even_parameters") }

fn test_list_parameters() -> void { _demo("list_parameters") }

fn test_list_parameters_async() -> void { _demo("list_parameters_async") }

fn test_set_and_get_parameters() -> void { _demo("set_and_get_parameters") }

fn test_set_and_get_parameters_async() -> void { _demo("set_and_get_parameters_async") }

fn test_parameter_events() -> void { _demo("parameter_events") }

fn test_parameter_events_async() -> void { _demo("parameter_events_async") }

fn test_parameter_event_handler() -> void { _demo("parameter_event_handler") }

fn test_set_parameters_callback() -> void { _demo("set_parameters_callback") }

fn test_parameter_blackboard() -> void { _demo("parameter_blackboard") }

fn test_content_filtering() -> void { _demo("content_filtering") }

fn test_serialized_messages() -> void { _demo("serialized_messages") }

fn test_loaned_messages() -> void { _demo("loaned_messages") }

fn test_matched_event_detect() -> void { _demo("matched_event_detect") }

fn test_use_logger_service() -> void { _demo("use_logger_service") }

fn test_qos_deadline() -> void { _demo("qos_deadline") }

fn test_qos_lifespan() -> void { _demo("qos_lifespan") }

fn test_qos_liveliness_automatic() -> void { _demo("qos_liveliness_automatic") }

fn test_qos_liveliness_manual() -> void { _demo("qos_liveliness_manual") }

fn test_qos_incompatible_durability() -> void { _demo("qos_incompatible_durability") }

fn test_qos_incompatible_reliability() -> void { _demo("qos_incompatible_reliability") }

fn test_qos_incompatible_deadline() -> void { _demo("qos_incompatible_deadline") }

fn test_qos_incompatible_liveliness() -> void { _demo("qos_incompatible_liveliness") }

fn test_qos_incompatible_lease() -> void { _demo("qos_incompatible_lease") }

fn test_qos_overrides() -> void { _demo("qos_overrides") }

fn test_fibonacci_action() -> void { _demo("fibonacci_action") }

fn test_fibonacci_action_cli() -> void { _demo("fibonacci_action_cli") }

fn test_lifecycle_cli() -> void { _demo("lifecycle_cli") }

fn test_composition_manual() -> void { _demo("composition_manual") }

fn test_composition_container() -> void { _demo("composition_container") }

fn test_composition_launch() -> void { _demo("composition_launch") }

fn test_tf2_static_echo() -> void { _demo("tf2_static_echo") }

fn test_tf2_static_legacy_args() -> void { _demo("tf2_static_legacy_args") }

fn test_tf2_learning_broadcasters() -> void { _demo("tf2_learning_broadcasters") }

fn test_tf2_view_frames() -> void { _demo("tf2_view_frames") }

#: ROS's allocator hands each new message the block the previous one freed, so every line shows one
#: address; jaiROS allocates a fresh object per message. Compared with the address numbers erased,
#: plus the zero-copy invariant: each message is received at the address it was published from.
fn test_intra_process_two_node_pipeline() -> void {
    let name = "intra_process_two_node_pipeline"
    let spec = load_spec()
    let domain = claim_test_domain()
    var got: dict[str, any] = {}
    try {
        got = run_scenario(spec, scenario(spec, name), domain)
    } finally {
        release_test_domain(domain)
    }
    let erase = Regex("<ADDR[0-9]+>")
    let lines: list[any] = got["node"]["stdout"]
    let want: list[any] = golden(name)["procs"]["node"]["stdout"]
    let mine = lines.map(|l| erase.replace_all(str(l), "<ADDR>"))
    let theirs = want.map(|l| erase.replace_all(str(l), "<ADDR>"))
    assert_true(mine == theirs, f"{lines}")
    for i in range(lines.len() // 2) {
        let sent = str(lines[2 * i])
        let heard = str(lines[2 * i + 1])
        assert_true(
            sent.slice(sent.find("address"), sent.len()) ==
                heard.slice(heard.find("address"), heard.len()),
            f"{sent} / {heard}"
        )
    }
}

fn test_intra_process_cyclic_pipeline() -> void { _demo("intra_process_cyclic_pipeline") }

fn test_introspection() -> void { _demo("introspection") }

fn test_composition_dlopen() -> void { _demo("composition_dlopen") }

fn test_qos_message_lost() -> void { _demo("qos_message_lost") }

fn test_lifecycle_demo() -> void { _demo("lifecycle_demo") }

fn test_turtlesim_services() -> void { _demo("turtlesim_services") }

fn test_turtlesim_rotate_absolute() -> void { _demo("turtlesim_rotate_absolute") }

fn test_turtle_tf2_broadcaster() -> void { _demo("turtle_tf2_broadcaster") }

fn test_turtle_tf2_demo() -> void { _demo("turtle_tf2_demo") }

fn test_ex_cpp_publisher_lambda() -> void { _demo("ex_cpp_publisher_lambda") }

fn test_ex_cpp_publisher_member_function() -> void { _demo("ex_cpp_publisher_member_function") }

fn test_ex_cpp_publisher_member_function_with_type_adapter() -> void {
    _demo("ex_cpp_publisher_member_function_with_type_adapter")
}

fn test_ex_cpp_publisher_not_composable() -> void { _demo("ex_cpp_publisher_not_composable") }

fn test_ex_cpp_publisher_wait_for_all_acked() -> void {
    _demo("ex_cpp_publisher_wait_for_all_acked")
}

fn test_ex_cpp_subscriber_lambda() -> void { _demo("ex_cpp_subscriber_lambda") }

fn test_ex_cpp_subscriber_not_composable() -> void { _demo("ex_cpp_subscriber_not_composable") }

fn test_ex_cpp_subscriber_member_function_with_topic_statistics() -> void {
    _demo("ex_cpp_subscriber_member_function_with_topic_statistics")
}

fn test_ex_cpp_subscriber_member_function_with_type_adapter() -> void {
    _demo("ex_cpp_subscriber_member_function_with_type_adapter")
}

fn test_ex_cpp_static_wait_set_subscriber() -> void { _demo("ex_cpp_static_wait_set_subscriber") }

fn test_ex_cpp_time_triggered_wait_set_subscriber() -> void {
    _demo("ex_cpp_time_triggered_wait_set_subscriber")
}

fn test_ex_cpp_wait_set_subscriber() -> void { _demo("ex_cpp_wait_set_subscriber") }

fn test_ex_cpp_subscriber_content_filtering() -> void {
    _demo("ex_cpp_subscriber_content_filtering")
}

fn test_ex_cpp_timer_lambda() -> void { _demo("ex_cpp_timer_lambda") }

fn test_ex_cpp_timer_member_function() -> void { _demo("ex_cpp_timer_member_function") }

fn test_ex_cpp_service_client() -> void { _demo("ex_cpp_service_client") }

fn test_ex_cpp_composition_pub_sub() -> void { _demo("ex_cpp_composition_pub_sub") }

fn test_ex_cpp_composition_composed() -> void { _demo("ex_cpp_composition_composed") }

fn test_ex_cpp_action_client_member_functions() -> void {
    _demo("ex_cpp_action_client_member_functions")
}

fn test_ex_cpp_action_client_not_composable() -> void {
    _demo("ex_cpp_action_client_not_composable")
}

fn test_ex_cpp_action_client_not_composable_with_feedback() -> void {
    _demo("ex_cpp_action_client_not_composable_with_feedback")
}

fn test_ex_cpp_action_client_not_composable_with_cancel() -> void {
    _demo("ex_cpp_action_client_not_composable_with_cancel")
}

fn test_ex_cpp_multithreaded_executor() -> void { _demo("ex_cpp_multithreaded_executor") }

fn test_ex_py_publisher_local_function() -> void { _demo("ex_py_publisher_local_function") }

fn test_ex_py_publisher_member_function() -> void { _demo("ex_py_publisher_member_function") }

fn test_ex_py_publisher_old_school() -> void { _demo("ex_py_publisher_old_school") }

fn test_ex_py_publisher_member_function_with_wait_for_all_acked() -> void {
    _demo("ex_py_publisher_member_function_with_wait_for_all_acked")
}

fn test_ex_py_subscriber_lambda() -> void { _demo("ex_py_subscriber_lambda") }

fn test_ex_py_subscriber_old_school() -> void { _demo("ex_py_subscriber_old_school") }

fn test_ex_py_service_client() -> void { _demo("ex_py_service_client") }

fn test_ex_py_service_member_function_client() -> void {
    _demo("ex_py_service_member_function_client")
}

fn test_ex_py_service_client_async() -> void { _demo("ex_py_service_client_async") }

fn test_ex_py_service_client_async_callback() -> void {
    _demo("ex_py_service_client_async_callback")
}

fn test_ex_py_service_client_async_member_function() -> void {
    _demo("ex_py_service_client_async_member_function")
}

fn test_ex_py_server_client() -> void { _demo("ex_py_server_client") }

fn test_ex_py_server_defer_client() -> void { _demo("ex_py_server_defer_client") }

fn test_ex_py_server_not_composable_client_not_composable() -> void {
    _demo("ex_py_server_not_composable_client_not_composable")
}

fn test_ex_py_server_client_cancel() -> void { _demo("ex_py_server_client_cancel") }

fn test_ex_py_server_queue_goals_client() -> void { _demo("ex_py_server_queue_goals_client") }

fn test_ex_py_server_single_goal_client() -> void { _demo("ex_py_server_single_goal_client") }

fn test_ex_py_executors_talker() -> void { _demo("ex_py_executors_talker") }

fn test_ex_py_executors_listener() -> void { _demo("ex_py_executors_listener") }

fn test_ex_py_executors_composed() -> void { _demo("ex_py_executors_composed") }

fn test_ex_py_executors_custom_callback_group() -> void {
    _demo("ex_py_executors_custom_callback_group")
}

fn test_turtle_teleop_key() -> void { _demo("turtle_teleop_key") }

fn test_qos_interactive() -> void { _demo("qos_interactive") }
