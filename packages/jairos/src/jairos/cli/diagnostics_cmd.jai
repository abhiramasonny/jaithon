#: `jros diagnostics`: list the statuses on `/diagnostics`, show them with their values, or print the
#: aggregated tree from `/diagnostics_agg` (what rqt_robot_monitor shows).
from .args import Parser, dispatch, discovery

let _LEVELS = ["OK", "WARN", "ERROR", "STALE"]

fn _level(l: int) -> str { return if l >= 0 and l < 4 { _LEVELS[l] } else { str(l) } }

fn _collect(topic: str, seconds: float, once: bool) -> list[any] {
    let live = __prim__.import_module("jairos.cli.live").Live()
    let dm = __prim__.import_module("jairos.msg.diagnostic_msgs")
    let qos = __prim__.import_module("jairos.qos").QoS(10)
    var latest: dict[str, any] = {}
    var order: list[str] = []
    var got: list[int] = []
    live.node.subscribe(dm.DiagnosticArray, topic, fn(m: any) -> void {
        got.push(1)
        for s in m.status {
            if not latest.has(s.name) {
                order.push(s.name)
            }
            latest[s.name] = s
        }
    }, qos: qos)
    try {
        live.spin_until(|| once and got.len() > 0, seconds)
    } finally {
        live.close()
    }
    return order.map(|n| latest[n])
}

fn _parser(verb: str, description: str) -> Parser {
    let p = discovery(Parser("jros diagnostics " + verb, description))
    p.value("--duration -d", "duration", "2.0", help: "Seconds to listen (default: 2)")
    p.value("--filter -f", "filter", help: "Only statuses whose name contains this text")
    p.value(
        "--level -l",
        "level",
        help: "Only statuses at or above this level (ok, warn, error, stale)"
    )
    return p
}

fn _keep(a: dict[str, any], s: any) -> bool {
    if a["filter"] != null and not s.name.contains(str(a["filter"])) { return false }
    if a["level"] != null {
        let name = str(a["level"]).upper()
        var want = 0
        for (i, l) in _LEVELS.enumerate() {
            if l == name { want = i }
        }
        if s.level < want { return false }
    }
    return true
}

fn cmd_list(args: list[str]) -> int {
    let p = _parser("list", "List the status names published on /diagnostics")
    let a = p.parse(args)
    if a == null { return p.status }
    for s in _collect("/diagnostics", str(a["duration"]).to_float() ?? 2.0, false) {
        if _keep(a, s) { print(s.name) }
    }
    return 0
}

fn _show(a: dict[str, any], topic: str, tree: bool) -> int {
    let statuses = _collect(topic, str(a["duration"]).to_float() ?? 2.0, a["once"])
    for s in statuses {
        if not _keep(a, s) { continue }
        let depth = if tree { max(0, s.name.split("/").len() - 2) } else { 0 }
        let pad = "  " * depth
        let label = if tree { s.name.split("/")[s.name.split("/").len() - 1] } else { s.name }
        print(f"{pad}[{_level(s.level)}] {label}: {s.message}")
        if a["values"] {
            if s.hardware_id != "" { print(f"{pad}    hardware_id: {s.hardware_id}") }
            for kv in s.values { print(f"{pad}    {kv.key}: {kv.value}") }
        }
    }
    return if statuses.is_empty() { 1 } else { 0 }
}

fn cmd_show(args: list[str]) -> int {
    let p = _parser("show", "Show the latest status of every item on /diagnostics")
    p.flag("--values -v", "values", help: "Also print hardware ids and key/value pairs")
    p.flag("--once -1", "once", help: "Stop after the first message")
    let a = p.parse(args)
    if a == null { return p.status }
    return _show(a, "/diagnostics", false)
}

fn cmd_tree(args: list[str]) -> int {
    let p = _parser("tree", "Show the aggregated tree from /diagnostics_agg")
    p.flag("--values -v", "values", help: "Also print hardware ids and key/value pairs")
    p.flag("--once -1", "once", help: "Stop after the first message")
    let a = p.parse(args)
    if a == null { return p.status }
    return _show(a, "/diagnostics_agg", true)
}

#: `jros diagnostics <verb> ...`; returns the exit code.
pub fn main_diagnostics(args: list[str]) -> int {
    let table: dict[str, any] = {"list": cmd_list, "show": cmd_show, "tree": cmd_tree}
    let help: dict[str, str] = {
        "list": "List the status names published on /diagnostics",
        "show": "Show the latest status of every item on /diagnostics",
        "tree": "Show the aggregated tree from /diagnostics_agg",
    }
    return dispatch("jros diagnostics", args, table, help)
}
