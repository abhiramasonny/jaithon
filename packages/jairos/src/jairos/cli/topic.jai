#: `jros topic`: list, info, type and find read the host registry; echo, pub, hz, bw and delay
#: (in `topic_live`) join the graph with one hidden node.
from .args import Parser, dispatch, eprint
from .graphview import snapshot, qos_lines, gid_text

#: Expand a topic name given on the command line (`chatter` is `/chatter`).
pub fn expand(name: str) -> str {
    if name.starts_with("/") { return name }
    if name.starts_with("~/") { return "/" + name.slice(2, name.len()) }
    return "/" + name
}

fn _discovery(p: Parser) -> Parser {
    p.value(
        "-s --spin-time",
        "spin_time",
        help: "Spin time in seconds to wait for discovery (ignored: discovery is immediate)"
    )
    p.flag("--use-sim-time", "use_sim_time", help: "Enable ROS simulation time (ignored here)")
    p.flag(
        "--no-daemon",
        "no_daemon",
        help: "Do not spawn nor use an already running daemon (jaiROS has none)"
    )
    return p
}

fn _plural(n: int, word: str) -> str { return if n == 1 { f"{n} {word}" } else { f"{n} {word}s" } }

fn cmd_list(args: list[str]) -> int {
    let p = _discovery(Parser("jros topic list", "Output a list of available topics"))
    p.flag("-t --show-types", "types", help: "Additionally show the topic type")
    p.flag("-c --count-topics", "count", help: "Only display the number of topics discovered")
    p.flag("--include-hidden-topics", "hidden", help: "Consider hidden topics as well")
    p.flag("-v --verbose", "verbose", help: "List full details about each topic")
    let a = p.parse(args)
    if a == null { return p.status }
    let g = snapshot()
    let topics = g.topics(a["hidden"])
    if a["count"] {
        print(topics.len())
        return 0
    }
    if a["verbose"] {
        for (title, kind, word) in [("Published topics:", "pub", "publisher"), ("Subscribed topics:", "sub", "subscriber")] {
            print(title)
            for (name, types) in topics {
                let n = g.on_topic(name, kind).len()
                if n == 0 { continue }
                print(f" * {name} [{", ".join(types)}] {_plural(n, word)}")
            }
            print("")
        }
        return 0
    }
    for (name, types) in topics {
        if a["types"] { print(f"{name} [{", ".join(types)}]") } else { print(name) }
    }
    return 0
}

fn cmd_info(args: list[str]) -> int {
    let p = _discovery(Parser("jros topic info", "Print information about a topic"))
    p.flag(
        "-v --verbose",
        "verbose",
        help: "Prints detailed information like the node name, node namespace, topic type, GUID and QoS Profile of the publishers and subscribers to this topic, and the links between them"
    )
    p.positional("topic_name", help: "Name of the ROS topic to get info (e.g. '/chatter')")
    let a = p.parse(args)
    if a == null { return p.status }
    let topic = expand(a["topic_name"])
    let g = snapshot()
    let types = g.topic_types(topic)
    if types.len() == 0 {
        eprint(f"Unknown topic '{topic}'")
        return 1
    }
    let pubs = g.on_topic(topic, "pub")
    let subs = g.on_topic(topic, "sub")
    var lines: list[str] = [f"Type: {", ".join(types)}"]
    if not a["verbose"] {
        lines.push(f"Publisher count: {pubs.len()}")
        lines.push(f"Subscription count: {subs.len()}")
        print("\n".join(lines))
        return 0
    }
    lines.push("")
    for (title, kind, group) in [("Publisher", "PUBLISHER", pubs), ("Subscription", "SUBSCRIPTION", subs)] {
        lines.push(f"{title} count: {group.len()}")
        lines.push("")
        for e in group {
            lines.push(f"Node name: {e["node_name"]}")
            lines.push(f"Node namespace: {e["node_ns"]}")
            lines.push(f"Topic type: {e["type"]}")
            lines.push(f"Topic type hash: {e["hash"]}")
            lines.push(f"Endpoint type: {kind}")
            lines.push(f"GID: {gid_text(e["gid"])}")
            lines.push("QoS profile:")
            lines = lines + qos_lines(e["qos"])
            lines.push("")
        }
    }
    let links = g.links(topic)
    if links.len() > 0 {
        lines.push("Links:")
        for l in links {
            let counts = if l.sent < 0 { "" } else { f", sent {l.sent}, dropped {l.dropped}" }
            lines.push(f"  {l.publisher} -> {l.subscription}: {l.kind}{counts}")
        }
        lines.push("")
    }
    print("\n".join(lines))
    return 0
}

fn cmd_type(args: list[str]) -> int {
    let p = _discovery(Parser("jros topic type", "Print a topic's type"))
    p.flag("--include-hidden-topics", "hidden", help: "Consider hidden topics as well")
    p.positional("topic_name", help: "Name of the ROS topic to get type (e.g. '/chatter')")
    let a = p.parse(args)
    if a == null { return p.status }
    let types = snapshot().topic_types(expand(a["topic_name"]))
    if types.len() == 0 { return 1 }
    for t in types { print(t) }
    return 0
}

fn cmd_find(args: list[str]) -> int {
    let p = _discovery(
        Parser("jros topic find", "Output a list of available topics of a given type")
    )
    p.flag("-c --count-topics", "count", help: "Only display the number of topics discovered")
    p.flag("--include-hidden-topics", "hidden", help: "Consider hidden topics as well")
    p.positional(
        "topic_type",
        help: "Name of the ROS topic type to filter for (e.g. 'std_msgs/msg/String')"
    )
    let a = p.parse(args)
    if a == null { return p.status }
    let wanted = _long_type(a["topic_type"])
    let found = snapshot().topics(a["hidden"]).filter(|t| t[1].contains(wanted))
    if a["count"] {
        print(found.len())
        return 0
    }
    for (name, _types) in found { print(name) }
    return 0
}

fn _long_type(name: str) -> str {
    let parts = name.split("/")
    if parts.len() == 2 { return f"{parts[0]}/msg/{parts[1]}" }
    return name
}

fn _live(verb: str) -> any {
    let m = __prim__.import_module("jairos.cli.topic_live")
    return __prim__.obj_get_field(m, verb)
}

#: `jros topic <verb> ...`; returns the exit code.
pub fn main_topic(args: list[str]) -> int {
    let table: dict[str, any] = {
        "bw": |rest| _live("cmd_bw")(rest),
        "delay": |rest| _live("cmd_delay")(rest),
        "echo": |rest| _live("cmd_echo")(rest),
        "find": cmd_find,
        "hz": |rest| _live("cmd_hz")(rest),
        "info": cmd_info,
        "list": cmd_list,
        "pub": |rest| _live("cmd_pub")(rest),
        "type": cmd_type,
    }
    let help: dict[str, str] = {
        "bw": "Display bandwidth used by topic",
        "delay": "Display delay of topic from timestamp in header",
        "echo": "Output messages from a topic",
        "find": "Output a list of available topics of a given type",
        "hz": "Print the average publishing rate to screen",
        "info": "Print information about a topic",
        "list": "Output a list of available topics",
        "pub": "Publish a message to a topic",
        "type": "Print a topic's type",
    }
    return dispatch("jros topic", args, table, help)
}
