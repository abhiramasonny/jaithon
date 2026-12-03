#: `jros node list` and `jros node info`, answered from the host registry.
from .args import Parser, dispatch, eprint, discovery
from .graphview import snapshot, GraphView

fn cmd_list(args: list[str]) -> int {
    let p = discovery(Parser("jros node list", "Output a list of available nodes"))
    p.flag("-a --all", "all", help: "Display all nodes even hidden ones")
    p.flag("-c --count-nodes", "count", help: "Only display the number of nodes discovered")
    let a = p.parse(args)
    if a == null { return p.status }
    let names = snapshot().node_names(a["all"])
    if a["count"] {
        print(names.len())
        return 0
    }
    for n in names { print(n) }
    return 0
}

fn _section(title: str, items: list[(str, list[str])]) -> list[str] {
    var lines: list[str] = [f"  {title}:"]
    if items.len() == 0 {
        lines.push("")
        return lines
    }
    for (name, types) in items { lines.push(f"    {name}: {", ".join(types)}") }
    return lines
}

#: The `ros2 node info` text for node `fqn`.
pub fn node_info_text(g: GraphView, fqn: str, hidden: bool) -> str {
    var lines: list[str] = [fqn]
    lines = lines + _section("Subscribers", g.node_topics(fqn, "sub", hidden))
    lines = lines + _section("Publishers", g.node_topics(fqn, "pub", hidden))
    lines = lines + _section("Service Servers", g.node_services(fqn, "server", hidden))
    lines = lines + _section("Service Clients", g.node_services(fqn, "client", hidden))
    lines = lines + _section("Action Servers", g.actions("server", fqn))
    lines = lines + _section("Action Clients", g.actions("client", fqn))
    return "\n".join(lines)
}

fn cmd_info(args: list[str]) -> int {
    let p = discovery(Parser("jros node info", "Output information about a node"))
    p.flag(
        "--include-hidden",
        "hidden",
        help: "Display hidden topics, services, and actions as well"
    )
    p.positional(
        "node_name",
        help: "Fully qualified node name to request information with Type Description Service"
    )
    let a = p.parse(args)
    if a == null { return p.status }
    var fqn: str = a["node_name"]
    if not fqn.starts_with("/") { fqn = "/" + fqn }
    let g = snapshot()
    let count = g.find_nodes(fqn).len()
    if count == 0 {
        eprint(f"Unable to find node '{fqn}'")
        return 1
    }
    if count > 1 {
        eprint(
            f"WARNING: There are {count} nodes in the graph with the exact name \"{fqn}\". You are seeing information about only one of them."
        )
    }
    print(node_info_text(g, fqn, a["hidden"]))
    return 0
}

#: `jros node <verb> ...`; returns the exit code.
pub fn main_node(args: list[str]) -> int {
    let table: dict[str, any] = {"info": cmd_info, "list": cmd_list}
    let help: dict[str, str] = {
        "info": "Output information about a node",
        "list": "Output a list of available nodes",
    }
    return dispatch("jros node", args, table, help)
}
