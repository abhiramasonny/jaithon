#: `jros action`: list, info and type read the host registry (an action is the hidden services
#: under `<action>/_action/`); send_goal joins the graph with one hidden node.
from .args import Parser, dispatch, eprint, discovery, expand
from .graphview import snapshot

fn cmd_list(args: list[str]) -> int {
    let p = discovery(Parser("jros action list", "Output a list of action names"))
    p.flag("-t --show-types", "types", help: "Additionally show the action type")
    p.flag("-c --count-actions", "count", help: "Only display the number of actions discovered")
    let a = p.parse(args)
    if a == null { return p.status }
    let g = snapshot()
    var by: dict[str, list[str]] = {}
    for (name, types) in g.actions("server") + g.actions("client") {
        let have = by.get(name) ?? []
        for t in types { if not have.contains(t) { have.push(t) } }
        by[name] = have
    }
    let names = sorted(by.keys())
    if a["count"] {
        print(names.len())
        return 0
    }
    for n in names {
        if a["types"] { print(f"{n} [{", ".join(sorted(by[n]))}]") } else { print(n) }
    }
    return 0
}

fn cmd_info(args: list[str]) -> int {
    let p = discovery(Parser("jros action info", "Print information about an action"))
    p.flag("-t --show-types", "types", help: "Additionally show the action type")
    p.flag(
        "-c --count",
        "count",
        help: "Only display the number of action clients and action servers"
    )
    p.positional("action_name", help: "Name of the ROS action to get info (e.g. '/fibonacci')")
    let a = p.parse(args)
    if a == null { return p.status }
    let name = expand(a["action_name"])
    let g = snapshot()
    let clients = g.action_nodes(name, "client")
    let servers = g.action_nodes(name, "server")
    print(f"Action: {name}")
    print(f"Action clients: {clients.len()}")
    if not a["count"] {
        for (n, types) in clients {
            print(if a["types"] { f"    {n} [{", ".join(types)}]" } else { f"    {n}" })
        }
    }
    print(f"Action servers: {servers.len()}")
    if not a["count"] {
        for (n, types) in servers {
            print(if a["types"] { f"    {n} [{", ".join(types)}]" } else { f"    {n}" })
        }
    }
    return 0
}

fn cmd_type(args: list[str]) -> int {
    let p = discovery(Parser("jros action type", "Print a action's type"))
    p.positional("action_name", help: "Name of the ROS action to get type (e.g. '/fibonacci')")
    let a = p.parse(args)
    if a == null { return p.status }
    let name = expand(a["action_name"])
    let g = snapshot()
    var found = false
    for (n, types) in g.actions("server") + g.actions("client") {
        if n != name or found { continue }
        for t in types { print(t) }
        found = true
    }
    if not found {
        eprint(f"Unable to find action '{name}'")
        return 1
    }
    return 0
}

fn _send(args: list[str]) -> int {
    let m = __prim__.import_module("jairos.cli.action_live")
    let f = __prim__.obj_get_field(m, "cmd_send_goal")
    return f(args)
}

#: `jros action <verb> ...`; returns the exit code.
pub fn main_action(args: list[str]) -> int {
    let table: dict[str, any] = {
        "info": cmd_info,
        "list": cmd_list,
        "send_goal": _send,
        "type": cmd_type,
    }
    let help: dict[str, str] = {
        "info": "Print information about an action",
        "list": "Output a list of action names",
        "send_goal": "Send an action goal",
        "type": "Print a action's type",
    }
    return dispatch("jros action", args, table, help)
}
