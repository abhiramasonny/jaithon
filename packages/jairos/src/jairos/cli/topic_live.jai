#: `jros topic echo`, `pub`, `hz`, `bw` and `delay`: each joins the graph with one hidden node and
#: subscribes with a profile every publisher can serve (keep last, best effort), so it never slows a
#: publisher down.
from std.time import monotonic_ns
from jairos.qos import QoS
from jairos.endpoint import SerializedMessage
from .args import Parser, eprint, discovery, expand
from .live import Live, emit, qos_options, reader_qos, apply_qos
from .msgfmt import resolve, full_name, Abbrev, message_yaml, message_csv, field_at, value_tree, tree_yaml
from .msgfmt import parse_values, build, py_repr, fields_of

fn _wait_for_type(live: Live, topic: str) -> str {
    var warned = false
    loop {
        let types = live.view().topic_types(topic)
        if types.len() > 0 { return types[0] }
        if not warned {
            eprint(f"WARNING: topic [{topic}] does not appear to be published yet")
            warned = true
        }
        live.spin_for(0.1)
    }
    return ""
}

fn _plain(v: any) -> str {
    if v is bool { return if v { "True" } else { "False" } }
    if v is list {
        return "[" + ", ".join(v.map(|x| if x is str { "'" + x + "'" } else { _plain(x) })) + "]"
    }
    if v is dict { return tree_yaml(v).rstrip("\n") }
    return str(v)
}

fn _type_for(live: Live, topic: str, given: str?) -> str {
    if given != null { return full_name(given, ["msg"]) }
    return _wait_for_type(live, topic)
}

#: `jros topic echo [-h] [options] topic_name [message_type]`.
pub fn cmd_echo(args: list[str]) -> int {
    let p = qos_options(discovery(Parser("jros topic echo", "Output messages from a topic")))
    p.flag(
        "--csv",
        "csv",
        help: "Output all recursive fields separated by commas (e.g. for plotting)"
    )
    p.value(
        "--field",
        "field",
        help: "Echo a selected field of a message. Use '.' to select sub-fields"
    )
    p.flag(
        "--full-length -f",
        "full_length",
        help: "Output all elements for arrays, bytes, and string with a length > '--truncate-length', by default they are truncated after '--truncate-length' elements with '...'"
    )
    p.value(
        "--truncate-length -l",
        "truncate_length",
        "128",
        help: "The length to truncate arrays, bytes, and string to (default: 128)"
    )
    p.flag("--no-arr", "no_arr", help: "Don't print array fields of messages")
    p.flag("--no-str", "no_str", help: "Don't print string fields of messages")
    p.flag(
        "--flow-style",
        "flow_style",
        help: "Print collections in the block style (not available with csv format)"
    )
    p.flag("--lost-messages", "lost", help: "Report when a message is lost")
    p.flag("--raw", "raw", help: "Echo the raw binary representation")
    p.flag("--once", "once", help: "Print the first message received and then exit")
    p.flag("--include-message-info -i", "info", help: "Shows the associated message info")
    p.flag("--clear -c", "clear", help: "Clear screen before printing next message")
    p.value(
        "--filter",
        "filter",
        help: "Python expression to filter messages (not supported by jaiROS)"
    )
    p.positional("topic_name", help: "Name of the ROS topic to listen to (e.g. '/chatter')")
    p.positional(
        "message_type",
        required: false,
        help: "Type of the ROS message (e.g. 'std_msgs/msg/String')"
    )
    let a = p.parse(args)
    if a == null { return p.status }
    if a["filter"] != null {
        eprint(
            "jros topic echo: --filter takes a Python expression; jaiROS has no Python. Use --field instead"
        )
        return 2
    }
    let topic = expand(a["topic_name"])
    let truncate = if a["full_length"] { 0 } else { a["truncate_length"].to_int() ?? 128 }
    let abbrev = Abbrev(truncate, a["no_arr"], a["no_str"])
    let live = Live()
    try {
        let type_name = _type_for(live, topic, a["message_type"])
        let cls = resolve(type_name, ["msg"])
        let pubs = live.view().on_topic(topic, "pub")
        let qos = reader_qos(a, pubs)
        var done = false
        let field = a["field"] ?? ""
        let csv = a["csv"]
        let flow = a["flow_style"]
        let raw = a["raw"]
        let once = a["once"]
        let info = a["info"]
        let clear = a["clear"]
        let on_message = fn(m: any, mi: any) -> void {
            if done {
                return
            }
            if clear {
                emit("\x1b[2J\x1b[H")
            }
            if raw {
                let s: SerializedMessage = m
                emit(repr(s.data))
                emit("---")
            } else {
                let (value, vtype, f) = field_at(m, type_name, field)
                if csv {
                    let shown = if vtype.is_empty() and f != null {
                        value_tree(value, f, abbrev)
                    } else {
                        value
                    }
                    emit(message_csv(shown, vtype, abbrev))
                } else {
                    let text = if not vtype.is_empty() {
                        message_yaml(value, vtype, abbrev, flow)
                    } elif f != null {
                        _plain(value_tree(value, f, abbrev))
                    } else {
                        tree_yaml(value, flow)
                    }
                    emit(text.rstrip("\n"))
                    emit("---")
                }
            }
            if info and mi != null {
                emit(f"source_timestamp: {mi.source_timestamp}")
                emit(f"received_timestamp: {mi.received_timestamp}")
                emit(f"publication_sequence_number: {mi.publication_sequence_number}")
                emit(f"reception_sequence_number: {mi.reception_sequence_number}")
                emit("---")
            }
            if once {
                done = true
            }
        }
        let lost = a["lost"]
        live.node.subscribe(cls, topic, fn(m: any, mi: any) -> void {
            on_message(m, mi)
        }, qos: qos, with_info: true, raw: raw, on_message_lost: fn(st: any) -> void {
            if lost {
                emit(f"A message was lost!!!\n\ttotal count change:{st.total_count_change}\n\ttotal count: {st.total_count}")
            }
        })
        live.spin_until(|| done, -1.0)
    } finally {
        live.close()
    }
    return 0
}

fn _has_now(v: any) -> bool {
    if v is str { return v == "now" or v == "auto" }
    if v is dict { return v.values().any(|x| _has_now(x)) }
    if v is list { return v.any(|x| _has_now(x)) }
    return false
}

#: `jros topic pub [-h] [options] topic_name message_type [values]`.
pub fn cmd_pub(args: list[str]) -> int {
    let p = qos_options(discovery(Parser("jros topic pub", "Publish a message to a topic")))
    p.value("-r --rate", "rate", "1.0", help: "Publishing rate in Hz (default: 1)")
    p.value(
        "-p --print",
        "print_nth",
        "1",
        help: "Only print every N-th published message (default: 1)"
    )
    p.flag("-1 --once", "once", help: "Publish one message and exit")
    p.value("-t --times", "times", "0", help: "Publish this number of times and then exit")
    p.value(
        "-w --wait-matching-subscriptions",
        "wait",
        help: "Wait until finding the specified number of matching subscriptions. Defaults to 1 when using \"-1\"/\"--once\"/\"--times\", otherwise defaults to 0."
    )
    p.value(
        "--keep-alive",
        "keep_alive",
        "0.1",
        help: "Keep publishing node alive for N seconds after the last msg (default: 0.1)"
    )
    p.value(
        "--max-wait-time-secs",
        "max_wait",
        help: "This sets the maximum wait time in seconds if --wait-matching-subscriptions is set. By default, this option waits forever."
    )
    p.value("-n --node-name", "node_name", help: "Name of the created publishing node")
    p.positional("topic_name", help: "Name of the ROS topic to publish to (e.g. '/chatter')")
    p.positional("message_type", help: "Type of the ROS message (e.g. 'std_msgs/String')")
    p.positional(
        "values",
        required: false,
        help: "Values to fill the message with in YAML format (e.g. 'data: Hello World'), otherwise the message will be published with default values"
    )
    let a = p.parse(args)
    if a == null { return p.status }
    let topic = expand(a["topic_name"])
    let cls = resolve(full_name(a["message_type"], ["msg"]), ["msg"])
    let type_name: str = cls.TYPE_NAME
    let values = parse_values(a["values"] ?? "{}")
    var msg = build(cls, values)
    let rebuild = _has_now(values)
    let rate = a["rate"].to_float() ?? 1.0
    let every = max(1, a["print_nth"].to_int() ?? 1)
    let times = if a["once"] { 1 } else { a["times"].to_int() ?? 0 }
    let wait_default = if times > 0 { 1 } else { 0 }
    let wait_for = if a["wait"] != null { a["wait"].to_int() ?? wait_default } else { wait_default }
    let max_wait = if a["max_wait"] != null { a["max_wait"].to_float() ?? -1.0 } else { -1.0 }
    let keep_alive = a["keep_alive"].to_float() ?? 0.1
    let live = Live(a["node_name"] ?? "")
    try {
        let qos = apply_qos(a, QoS(1))
        let pub_ = live.node.publisher(cls, topic, qos: qos)
        if wait_for > 0 and pub_.get_subscription_count() < wait_for {
            emit(f"Waiting for at least {wait_for} matching subscription(s)...")
            if not live.spin_until(|| pub_.get_subscription_count() >= wait_for, max_wait) {
                eprint(
                    f"Timed out waiting for subscribers: {pub_.get_subscription_count()} matching subscription(s) found"
                )
                return 1
            }
        }
        emit("publisher: beginning loop")
        var count = 0
        let period_ns = if rate > 0.0 { int(1e9 / rate) } else { 0 }
        var next = monotonic_ns()
        loop {
            if rebuild and count > 0 { msg = build(cls, values) }
            pub_.publish(msg)
            count += 1
            if count % every == 0 { emit(f"publishing #{count}: {py_repr(msg, type_name)}\n") }
            if times > 0 and count >= times { break }
            next += period_ns
            live.spin_until(|| monotonic_ns() >= next, max(0.0, (next - monotonic_ns()) / 1e9))
        }
        live.spin_for(keep_alive)
    } finally {
        live.close()
    }
    return 0
}

class _Window {
    pub var stamps: list[int]
    pub var sizes: list[int]
    pub var delays: list[float]
    pub var total: int
    pub var printed: int

    fn init(self) {
        self.stamps = []
        self.sizes = []
        self.delays = []
        self.total = 0
        self.printed = 0
    }
}

fn _stats(values: list[float]) -> (float, float, float, float) {
    let n = values.len()
    var sum = 0.0
    for v in values { sum += v }
    let mean = sum / n
    var sq = 0.0
    for v in values { sq += (v - mean) * (v - mean) }
    let std = (sq / n) ** 0.5
    return (mean, values.min(), values.max(), std)
}

fn _window_option(p: Parser, default: str) -> Parser {
    p.value(
        "-w --window",
        "window",
        default,
        help: f"maximum window size, in # of messages, for calculating rate (default: {default})"
    )
    return p
}

fn _rate_loop(live: Live, report: any) -> void {
    var next = monotonic_ns() + 1_000_000_000
    loop {
        live.spin_until(|| monotonic_ns() >= next, 1.0)
        next += 1_000_000_000
        report()
    }
}

fn _topic_type(live: Live, topic: str) -> str { return _wait_for_type(live, topic) }

#: `jros topic hz [-h] [--window WINDOW] [--wall-time] topic_name [topic_name ...]`.
pub fn cmd_hz(args: list[str]) -> int {
    let p = _window_option(
        discovery(Parser("jros topic hz", "Print the average publishing rate to screen")),
        "10000"
    )
    p.flag(
        "--wall-time",
        "wall_time",
        help: "calculates rate using wall time which can be helpful when clock is not published during simulation"
    )
    p.value(
        "--filter",
        "filter",
        help: "Python expression to filter messages (not supported by jaiROS)"
    )
    p.positional(
        "topic_name",
        many: true,
        help: "Names of the ROS topics to listen to (e.g. '/chatter')"
    )
    let a = p.parse(args)
    if a == null { return p.status }
    let topics: list[str] = a["topic_name"].map(|t| expand(t))
    if topics.len() == 0 {
        p.error("the following arguments are required: topic_name")
        return 2
    }
    let window = a["window"].to_int() ?? 10000
    let live = Live()
    try {
        var windows: dict[str, _Window] = {}
        for topic in topics {
            let type_name = _topic_type(live, topic)
            let cls = resolve(type_name, ["msg"])
            let w = _Window()
            windows[topic] = w
            let qos = reader_qos(a, live.view().on_topic(topic, "pub"))
            live.node.subscribe(cls, topic, fn(_m: any) -> void {
                w.stamps.push(monotonic_ns())
                w.total += 1
                if w.stamps.len() > window + 1 {
                    w.stamps = w.stamps.slice(1, w.stamps.len())
                }
            }, qos: qos, raw: true)
        }
        _rate_loop(live, fn() -> void {
            for topic in topics {
                let w = windows[topic]
                if w.total == w.printed or w.stamps.len() < 2 {
                    if w.total == w.printed {
                        emit("no new messages")
                    }
                    continue
                }
                w.printed = w.total
                var gaps: list[float] = []
                for i in 1..w.stamps.len() {
                    gaps.push((w.stamps[i] - w.stamps[i - 1]) / 1e9)
                }
                let (mean, lo, hi, std) = _stats(gaps)
                let head = if topics.len() > 1 {
                    f"{topic}\n"
                } else {
                    ""
                }
                emit(f"{head}average rate: {1.0 / mean:.3f}\n\tmin: {lo:.3f}s max: {hi:.3f}s std dev: {std:.5f}s window: {w.stamps.len()}")
            }
        })
    } finally {
        live.close()
    }
    return 0
}

fn _bytes_text(v: float) -> str {
    if v < 1000.0 { return f"{v:.2f} B" }
    if v < 1000000.0 { return f"{v / 1000.0:.2f} KB" }
    return f"{v / 1000000.0:.2f} MB"
}

#: `jros topic bw [-h] [--window WINDOW] topic_name`.
pub fn cmd_bw(args: list[str]) -> int {
    let p = _window_option(
        discovery(Parser("jros topic bw", "Display bandwidth used by topic")),
        "100"
    )
    p.positional("topic_name", help: "Name of the ROS topic to listen to (e.g. '/chatter')")
    let a = p.parse(args)
    if a == null { return p.status }
    let topic = expand(a["topic_name"])
    let window = a["window"].to_int() ?? 100
    let live = Live()
    try {
        let cls = resolve(_topic_type(live, topic), ["msg"])
        let w = _Window()
        let qos = reader_qos(a, live.view().on_topic(topic, "pub"))
        live.node.subscribe(cls, topic, fn(m: any) -> void {
            let s: SerializedMessage = m
            w.stamps.push(monotonic_ns())
            w.sizes.push(s.data.len())
            w.total += 1
            if w.stamps.len() > window {
                w.stamps = w.stamps.slice(1, w.stamps.len())
                w.sizes = w.sizes.slice(1, w.sizes.len())
            }
        }, qos: qos, raw: true)
        emit(f"Subscribed to [{topic}]")
        _rate_loop(live, fn() -> void {
            if w.stamps.len() < 2 or w.total == w.printed {
                return
            }
            w.printed = w.total
            var total = 0
            for s in w.sizes {
                total += s
            }
            let span = (monotonic_ns() - w.stamps[0]) / 1e9
            let bw = total / span
            let sizes: list[float] = w.sizes.map(|s| float(s))
            let (mean, lo, hi, _std) = _stats(sizes)
            emit(f"{_bytes_text(bw)}/s from {w.sizes.len()} messages\n\tMessage size mean: {_bytes_text(mean)} min: {_bytes_text(lo)} max: {_bytes_text(hi)}")
        })
    } finally {
        live.close()
    }
    return 0
}

#: `jros topic delay [-h] [--window WINDOW] topic_name`: now minus `header.stamp` of each message.
pub fn cmd_delay(args: list[str]) -> int {
    let p = _window_option(
        discovery(
            Parser("jros topic delay", "Display delay of topic from timestamp in header")
        ),
        "10000"
    )
    p.positional("topic_name", help: "Name of the ROS topic to listen to (e.g. '/chatter')")
    let a = p.parse(args)
    if a == null { return p.status }
    let topic = expand(a["topic_name"])
    let window = a["window"].to_int() ?? 10000
    let live = Live()
    try {
        let type_name = _topic_type(live, topic)
        let cls = resolve(type_name, ["msg"])
        if not fields_of(type_name).any(|f| f.name == "header" and f.nested == "std_msgs/msg/Header") {
            eprint("msg does not have header")
            return 1
        }
        let w = _Window()
        let qos = reader_qos(a, live.view().on_topic(topic, "pub"))
        live.node.subscribe(cls, topic, fn(m: any) -> void {
            let stamp = m.header.stamp.sec * 1_000_000_000 + m.header.stamp.nanosec
            w.delays.push((live.node.now().nanoseconds - stamp) / 1e9)
            w.total += 1
            if w.delays.len() > window {
                w.delays = w.delays.slice(1, w.delays.len())
            }
        }, qos: qos)
        _rate_loop(live, fn() -> void {
            if w.delays.len() == 0 or w.total == w.printed {
                return
            }
            w.printed = w.total
            let (mean, lo, hi, std) = _stats(w.delays)
            emit(f"average delay: {mean:.3f}\n\tmin: {lo:.3f}s max: {hi:.3f}s std dev: {std:.5f}s window: {w.delays.len()}")
        })
    } finally {
        live.close()
    }
    return 0
}
