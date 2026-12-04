#: `jros rqt`: rqt_graph, rqt_plot, rqt_console and rqt_reconfigure rendered headless to PNG from the live
#: graph (listening for `--duration` seconds where the tool needs messages).
from .args import Parser, dispatch, discovery, eprint
from .live import Live

fn _rqt() -> any { return __prim__.import_module("jairos.rqt") }

fn _parser(verb: str, description: str, out: str) -> Parser {
    let p = discovery(Parser("jros rqt " + verb, description))
    p.value("--output -o", "output", out, help: f"PNG file to write (default: {out})")
    return p
}

fn _seconds(a: dict[str, any]) -> float { return str(a["duration"]).to_float() ?? 2.0 }

fn cmd_graph(args: list[str]) -> int {
    let p = _parser("graph", "Draw the node and topic graph", "rqt_graph.png")
    p.value("--mode -m", "mode", "nodes_topics", help: "nodes_topics (default) or nodes")
    p.value(
        "--filter -f",
        "filter",
        "",
        help: "Only names containing this text and their neighbours"
    )
    p.flag("--show-debug", "debug", help: "Show /rosout, /parameter_events and hidden names")
    p.flag("--hide-dead-sinks", "dead", help: "Hide topics nobody subscribes to")
    p.flag(
        "--hide-leaf-topics",
        "leaf",
        help: "Hide topics with only publishers or only subscribers"
    )
    let a = p.parse(args)
    if a == null { return p.status }
    let live = Live()
    try {
        live.spin_for(0.3)
        let r = _rqt()
        let g = r.graph_from_node(
            live.node,
            mode: str(a["mode"]),
            hide_debug: not a["debug"],
            hide_dead_sinks: a["dead"],
            hide_leaf_topics: a["leaf"],
            filter: str(a["filter"])
        )
        r.save_png(r.render_graph(g), str(a["output"]))
        print(
            f"wrote {a["output"]} ({g.names("node").len()} nodes, {g.names("topic").len()} topics)"
        )
    } finally {
        live.close()
    }
    return 0
}

fn cmd_plot(args: list[str]) -> int {
    let p = _parser("plot", "Plot numeric topic fields over time", "rqt_plot.png")
    p.positional("fields", many: true, help: "Fields to plot, e.g. /joint_states/position[0]")
    p.value("--duration -d", "duration", "5.0", help: "Seconds to record (default: 5)")
    p.value("--size", "size", "800x480", help: "Image size WIDTHxHEIGHT")
    let a = p.parse(args)
    if a == null { return p.status }
    let live = Live()
    try {
        live.spin_for(0.3)
        let r = _rqt()
        let plot = r.RqtPlot(live.node, window: _seconds(a))
        for spec in a["fields"] {
            try {
                plot.add(str(spec))
            } catch err: ValueError {
                eprint(f"jros rqt plot: {err.message}")
                return 1
            }
        }
        live.spin_for(_seconds(a))
        let size = str(a["size"]).split("x")
        r.save_png(plot.render(size[0].to_int() ?? 800, size[1].to_int() ?? 480), str(a["output"]))
        var samples = 0
        for s in plot.series { samples += s.values.len() }
        print(f"wrote {a["output"]} ({samples} samples)")
    } finally {
        live.close()
    }
    return 0
}

fn cmd_console(args: list[str]) -> int {
    let p = _parser("console", "Show /rosout messages in a table", "rqt_console.png")
    p.value("--duration -d", "duration", "2.0", help: "Seconds to listen (default: 2)")
    p.value(
        "--level -l",
        "level",
        "debug",
        help: "Minimum severity: debug, info, warn, error, fatal"
    )
    p.append("--include", "include", help: "Only messages containing this text (may repeat)")
    p.append("--exclude", "exclude", help: "Drop messages containing this text (may repeat)")
    p.append("--node", "nodes", help: "Only messages from this logger name (may repeat)")
    p.value("--rows", "rows", "40", help: "Rows to draw")
    let a = p.parse(args)
    if a == null { return p.status }
    let levels: dict[str, int] = {"debug": 10, "info": 20, "warn": 30, "error": 40, "fatal": 50}
    let live = Live()
    try {
        let r = _rqt()
        let console = r.RqtConsole()
        console.attach(live.node)
        live.spin_for(_seconds(a))
        console.min_level = levels.get(str(a["level"]).lower(), 0)
        console.include = a["include"].map(|t| str(t))
        console.exclude = a["exclude"].map(|t| str(t))
        console.nodes = a["nodes"].map(|t| str(t))
        r.save_png(console.render(rows: str(a["rows"]).to_int() ?? 40), str(a["output"]))
        print(
            f"wrote {a["output"]} ({console.visible().len()} of {console.entries.len()} messages)"
        )
    } finally {
        live.close()
    }
    return 0
}

fn cmd_reconfigure(args: list[str]) -> int {
    let p = _parser(
        "reconfigure",
        "Show (and set) node parameters as rqt_reconfigure does",
        "rqt_reconfigure.png"
    )
    p.positional("node_name", required: false, help: "Node to open (default: the first)")
    p.append("--set", "set", help: "NAME:=VALUE to set on the open node first (may repeat)")
    p.value("--timeout -t", "timeout", "5.0", help: "Seconds to wait for each reply")
    let a = p.parse(args)
    if a == null { return p.status }
    let live = Live()
    try {
        live.spin_for(0.3)
        let r = _rqt()
        let timeout = str(a["timeout"]).to_float() ?? 5.0
        let wait = |f| live.ex.spin_until_future_complete(f, timeout)
        var names: list[str] = []
        for (svc, types) in live.node.get_service_names_and_types() {
            if svc.ends_with("/list_parameters") { names.push(svc.slice(0, svc.len() - 16)) }
        }
        names = sorted(names)
        let want = if a["node_name"] != null {
            str(a["node_name"])
        } else {
            if names.is_empty() {
                ""
            } else {
                names[0]
            }
        }
        if want == "" or not names.contains(want) {
            eprint(f"jros rqt reconfigure: no parameter services for '{want}'")
            return 1
        }
        for item in a["set"] {
            let text = str(item)
            let k = text.find(":=")
            if k == null {
                eprint(f"jros rqt reconfigure: --set takes NAME:=VALUE, got '{text}'")
                return 1
            }
            let at = k ?? 0
            let value = __prim__.import_module("jairos.yaml").parse_yaml(
                text.slice(at + 2, text.len())
            )
            let (ok, reason) = r.set_node_param(live.node, want, text.slice(0, at), value, wait)
            if not ok {
                eprint(f"jros rqt reconfigure: setting {text.slice(0, at)} failed: {reason}")
            }
        }
        var all: list[any] = []
        for n in names {
            all.push(if n == want {
                r.fetch_node_params(live.node, n, wait)
            } else {
                r.NodeParams(n, [])
            })
        }
        var open = 0
        for (i, n) in names.enumerate() {
            if n == want { open = i }
        }
        r.save_png(r.render_reconfigure(all, selected: open), str(a["output"]))
        print(f"wrote {a["output"]} ({names.len()} nodes)")
    } finally {
        live.close()
    }
    return 0
}

#: `jros rqt <tool> ...`; returns the exit code.
pub fn main_rqt(args: list[str]) -> int {
    let table: dict[str, any] = {
        "graph": cmd_graph,
        "plot": cmd_plot,
        "console": cmd_console,
        "reconfigure": cmd_reconfigure,
    }
    let help: dict[str, str] = {
        "graph": "Draw the node and topic graph (rqt_graph)",
        "plot": "Plot numeric topic fields over time (rqt_plot)",
        "console": "Show /rosout messages in a table (rqt_console)",
        "reconfigure": "Show and set node parameters (rqt_reconfigure)",
    }
    return dispatch("jros rqt", args, table, help)
}
