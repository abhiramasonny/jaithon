#: `jros lifecycle`: nodes reads the host registry (lifecycle nodes serve `~/get_state`); get, list
#: and set call the node's lifecycle services from one hidden node.
from .args import Parser, dispatch, eprint, discovery
from .graphview import snapshot

fn _lifecycle_nodes(hidden: bool) -> list[str] {
    var out: list[str] = []
    for (svc, types) in snapshot().services(true) {
        if svc.ends_with("/get_state") and types.contains("lifecycle_msgs/srv/GetState") {
            let node = svc.slice(0, svc.len() - 10)
            if hidden or not node.split("/")[-1].starts_with("_") { out.push(node) }
        }
    }
    return out
}

fn cmd_nodes(args: list[str]) -> int {
    let p = discovery(Parser("jros lifecycle nodes", "Output a list of nodes with lifecycle"))
    p.flag("-a --all", "all", help: "Display all nodes even hidden ones")
    p.flag("-c --count-nodes", "count", help: "Only display the number of nodes discovered")
    let a = p.parse(args)
    if a == null { return p.status }
    let nodes = _lifecycle_nodes(a["all"])
    if a["count"] {
        print(nodes.len())
        return 0
    }
    for n in nodes { print(n) }
    return 0
}

fn _fqn(name: str) -> str { return if name.starts_with("/") { name } else { "/" + name } }

fn _call(live: any, srv: any, name: str, request: any) -> any {
    let c = live.node.client(srv, name)
    if not c.wait_for_service(live.wait(10.0)) {
        throw RuntimeError(f"no lifecycle service {name}")
    }
    return c.call(request, live.wait(15.0))
}

fn _with_live(body: any) -> int {
    let m = __prim__.import_module("jairos.cli.live")
    let live = m.Live()
    try {
        return body(live)
    } finally {
        live.close()
    }
    return 0
}

fn _lm() -> any { return __prim__.import_module("jairos.msg.lifecycle_msgs") }

fn cmd_get(args: list[str]) -> int {
    let p = discovery(Parser("jros lifecycle get", "Get lifecycle state for one or more nodes"))
    p.flag("--include-hidden-nodes", "hidden", help: "Consider hidden nodes as well")
    p.positional("node_name", required: false, help: "Name of the ROS node")
    let a = p.parse(args)
    if a == null { return p.status }
    let all = _lifecycle_nodes(a["hidden"])
    var nodes = all
    if a["node_name"] != null {
        let want = _fqn(a["node_name"])
        if not all.contains(want) {
            eprint(f"Node not found")
            return 1
        }
        nodes = [want]
    }
    return _with_live(fn(live: any) -> int {
        let lm = _lm()
        for n in nodes {
            let resp = _call(live, lm.GetState, n + "/get_state", lm.GetState.Request())
            let text = f"{resp.current_state.label} [{resp.current_state.id}]"
            print(if a["node_name"] != null {
                text
            } else {
                f"{n}: {text}"
            })
        }
        return 0
    })
}

fn _transition_lines(t: any) -> list[str] {
    return [
        f"- {t.transition.label} [{t.transition.id}]",
        f"\tStart: {t.start_state.label}",
        f"\tGoal: {t.goal_state.label}",
    ]
}

fn cmd_list(args: list[str]) -> int {
    let p = discovery(Parser("jros lifecycle list", "Output a list of available transitions"))
    p.flag("--include-hidden-nodes", "hidden", help: "Consider hidden nodes as well")
    p.flag("-a --all", "all", help: "Display all existing transitions")
    p.positional("node_name", help: "Name of the ROS node")
    let a = p.parse(args)
    if a == null { return p.status }
    let n = _fqn(a["node_name"])
    if not _lifecycle_nodes(true).contains(n) {
        eprint("Node not found")
        return 1
    }
    return _with_live(fn(live: any) -> int {
        let lm = _lm()
        let which = if a["all"] {
            "/get_transition_graph"
        } else {
            "/get_available_transitions"
        }
        let resp = _call(live, lm.GetAvailableTransitions, n + which, lm.GetAvailableTransitions.Request())
        for t in resp.available_transitions {
            print("\n".join(_transition_lines(t)))
        }
        return 0
    })
}

fn cmd_set(args: list[str]) -> int {
    let p = discovery(Parser("jros lifecycle set", "Trigger lifecycle state transition"))
    p.flag("--include-hidden-nodes", "hidden", help: "Consider hidden nodes as well")
    p.positional("node_name", help: "Name of the ROS node")
    p.positional("transition", help: "The lifecycle transition")
    let a = p.parse(args)
    if a == null { return p.status }
    let n = _fqn(a["node_name"])
    if not _lifecycle_nodes(true).contains(n) {
        eprint("Node not found")
        return 1
    }
    let wanted: str = a["transition"]
    return _with_live(fn(live: any) -> int {
        let lm = _lm()
        let avail = _call(live, lm.GetAvailableTransitions, n + "/get_available_transitions", lm.GetAvailableTransitions.Request())
        var chosen: any = null
        for t in avail.available_transitions {
            if t.transition.label == wanted or str(t.transition.id) == wanted {
                chosen = t.transition
            }
        }
        if chosen == null {
            eprint("Unknown transition requested, available ones are:")
            for t in avail.available_transitions {
                eprint(f"- {t.transition.label} [{t.transition.id}]")
            }
            return 1
        }
        let resp = _call(live, lm.ChangeState, n + "/change_state", lm.ChangeState.Request(transition: chosen))
        if resp.success {
            print("Transitioning successful")
            return 0
        }
        print("Transitioning failed")
        return 1
    })
}

#: `jros lifecycle <verb> ...`; returns the exit code.
pub fn main_lifecycle(args: list[str]) -> int {
    let table: dict[str, any] = {
        "get": cmd_get,
        "list": cmd_list,
        "nodes": cmd_nodes,
        "set": cmd_set,
    }
    let help: dict[str, str] = {
        "get": "Get lifecycle state for one or more nodes",
        "list": "Output a list of available transitions",
        "nodes": "Output a list of nodes with lifecycle",
        "set": "Trigger lifecycle state transition",
    }
    return dispatch("jros lifecycle", args, table, help)
}
