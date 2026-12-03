#: `jros service`: list, type and find read the host registry (services are the hidden request
#: topics `rq<service>Request`); call and echo join the graph with one hidden node.
from .args import Parser, dispatch, eprint, discovery, expand
from .graphview import snapshot

fn cmd_list(args: list[str]) -> int {
    let p = discovery(Parser("jros service list", "Output a list of available services"))
    p.flag("-t --show-types", "types", help: "Additionally show the service type")
    p.flag("-c --count-services", "count", help: "Only display the number of services discovered")
    p.flag("--include-hidden-services", "hidden", help: "Consider hidden services as well")
    let a = p.parse(args)
    if a == null { return p.status }
    let services = snapshot().services(a["hidden"])
    if a["count"] {
        print(services.len())
        return 0
    }
    for (name, types) in services {
        if a["types"] { print(f"{name} [{", ".join(types)}]") } else { print(name) }
    }
    return 0
}

fn cmd_type(args: list[str]) -> int {
    let p = discovery(Parser("jros service type", "Output a service's type"))
    p.positional(
        "service_name",
        help: "Name of the ROS service to get type (e.g. '/talker/list_parameters')"
    )
    let a = p.parse(args)
    if a == null { return p.status }
    let name = expand(a["service_name"])
    var found = false
    for (svc, types) in snapshot().services(true, clients: true) {
        if svc != name { continue }
        for t in types { print(t) }
        found = true
    }
    return if found { 0 } else { 1 }
}

fn cmd_find(args: list[str]) -> int {
    let p = discovery(
        Parser("jros service find", "Output a list of available services of a given type")
    )
    p.flag("-c --count-services", "count", help: "Only display the number of services discovered")
    p.flag("--include-hidden-services", "hidden", help: "Consider hidden services as well")
    p.positional(
        "service_type",
        help: "Name of the ROS service type to filter for (e.g. 'rcl_interfaces/srv/ListParameters')"
    )
    let a = p.parse(args)
    if a == null { return p.status }
    let parts = a["service_type"].split("/")
    let wanted = if parts.len() == 2 { f"{parts[0]}/srv/{parts[1]}" } else { a["service_type"] }
    let found = snapshot().services(a["hidden"]).filter(|s| s[1].contains(wanted))
    if a["count"] {
        print(found.len())
        return 0
    }
    for (name, _types) in found { print(name) }
    return 0
}

fn _live(verb: str) -> any {
    let m = __prim__.import_module("jairos.cli.service_live")
    return __prim__.obj_get_field(m, verb)
}

#: `jros service <verb> ...`; returns the exit code.
pub fn main_service(args: list[str]) -> int {
    let table: dict[str, any] = {
        "call": |rest| _live("cmd_call")(rest),
        "echo": |rest| _live("cmd_echo")(rest),
        "find": cmd_find,
        "list": cmd_list,
        "type": cmd_type,
    }
    let help: dict[str, str] = {
        "call": "Call a service",
        "echo": "Echo a service",
        "find": "Output a list of available services of a given type",
        "list": "Output a list of available services",
        "type": "Output a service's type",
    }
    return dispatch("jros service", args, table, help)
}
