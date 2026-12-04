#: `jros component`: list, load and unload call a container's `~/_container/*` services from one
#: hidden node; types lists registered components by package; standalone runs a container here.
from .args import Parser, dispatch, eprint, discovery
from .graphview import snapshot

fn _containers() -> list[str] {
    var out: list[str] = []
    for (svc, types) in snapshot().services(true) {
        if svc.ends_with("/_container/list_nodes") and
            types.contains("composition_interfaces/srv/ListNodes") {
            out.push(svc.slice(0, svc.len() - 22))
        }
    }
    return out
}

fn _fqn(name: str) -> str { return if name.starts_with("/") { name } else { "/" + name } }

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

fn _ci() -> any { return __prim__.import_module("jairos.msg.composition_interfaces") }

fn _call(live: any, srv: any, name: str, request: any) -> any {
    let c = live.node.client(srv, name)
    if not c.wait_for_service(live.wait(10.0)) {
        throw RuntimeError(f"no container service {name}")
    }
    return c.call(request, live.wait(15.0))
}

#: The module that registers package `package`'s components (from the package index), or the
#: name itself when it already is a module or the package is unknown.
pub fn component_module(package: str) -> str {
    if package.contains(".") { return package }
    try {
        let idx = __prim__.import_module("jairos.launch.packages").package_index()
        let pkg = idx.find(package)
        if pkg != null and pkg.modules.len() > 0 { return pkg.modules[0] }
    } catch _e: Error {
    }
    return package
}

fn cmd_list(args: list[str]) -> int {
    let p = discovery(
        Parser("jros component list", "Output a list of running containers and components")
    )
    p.flag("--containers-only", "only", help: "List found containers nodes only")
    p.positional(
        "container_node_name",
        required: false,
        help: "Name of the container node to list components from"
    )
    let a = p.parse(args)
    if a == null { return p.status }
    var containers = _containers()
    if a["container_node_name"] != null {
        let want = _fqn(a["container_node_name"])
        if not containers.contains(want) {
            eprint(f"Unable to find container node '{want}'")
            return 1
        }
        containers = [want]
    }
    if a["only"] {
        for c in containers { print(c) }
        return 0
    }
    return _with_live(fn(live: any) -> int {
        let ci = _ci()
        for c in containers {
            let resp = _call(live, ci.ListNodes, c + "/_container/list_nodes", ci.ListNodes.Request())
            if a["container_node_name"] == null {
                print(c)
            }
            for (i, name) in resp.full_node_names.enumerate() {
                print(f"  {resp.unique_ids[i]}  {name}")
            }
        }
        return 0
    })
}

fn _parameters(items: list[str]) -> list[any] {
    let pm = __prim__.import_module("jairos.params")
    let pc = __prim__.import_module("jairos.cli.param_cmd")
    var out: list[any] = []
    for item in items {
        let colon = item.find(":=")
        if colon < 0 { throw ValueError(f"'{item}' is not name:=value") }
        let p = pm.Parameter(
            item.slice(0, colon),
            pc.parse_value(item.slice(colon + 2, item.len()))
        )
        out.push(p.to_parameter_msg())
    }
    return out
}

fn cmd_load(args: list[str]) -> int {
    let p = discovery(Parser("jros component load", "Load a component into a container node"))
    p.value("-n --node-name", "node_name", help: "Component node name")
    p.value("--node-namespace", "node_namespace", help: "Component node namespace")
    p.value("--log-level", "log_level", help: "Component node log level")
    p.append(
        "-r --remap-rule",
        "remaps",
        help: "Component node remapping rules, in the 'from:=to' form",
        metavar: "REMAP_RULES"
    )
    p.append(
        "-p --parameter",
        "parameters",
        help: "Component node parameters, in the 'name:=value' form",
        metavar: "PARAMETERS"
    )
    p.append(
        "-e --extra-argument",
        "extra",
        help: "Extra arguments for the container, in the 'name:=value' form",
        metavar: "EXTRA_ARGUMENTS"
    )
    p.flag("-q --quiet", "quiet", help: "Only print the component unique id")
    p.positional("container_node_name", help: "Container node name to load component into")
    p.positional("package_name", help: "Name of the package where the component is to be found")
    p.positional("plugin_name", help: "Type name of the component to be loaded")
    let a = p.parse(args)
    if a == null { return p.status }
    let container = _fqn(a["container_node_name"])
    if not _containers().contains(container) {
        eprint(f"Unable to find container node '{container}'")
        return 1
    }
    let levels: dict[str, int] = {"debug": 10, "info": 20, "warn": 30, "error": 40, "fatal": 50}
    let level = if a["log_level"] != null { levels.get(a["log_level"].lower()) ?? 0 } else { 0 }
    return _with_live(fn(live: any) -> int {
        let ci = _ci()
        let req = ci.LoadNode.Request(package_name: component_module(a["package_name"]), plugin_name: a["plugin_name"], node_name: a["node_name"] ?? "", node_namespace: a["node_namespace"] ?? "", log_level: level, remap_rules: a["remaps"], parameters: _parameters(a["parameters"]), extra_arguments: _parameters(a["extra"]))
        let resp = _call(live, ci.LoadNode, container + "/_container/load_node", req)
        if not resp.success {
            eprint(f"Failed to load component into '{container}' container node: {resp.error_message}")
            return 1
        }
        if a["quiet"] {
            print(resp.unique_id)
        } else {
            print(f"Loaded component {resp.unique_id} into '{container}' container node as '{resp.full_node_name}'")
        }
        return 0
    })
}

fn cmd_unload(args: list[str]) -> int {
    let p = discovery(Parser("jros component unload", "Unload a component from a container node"))
    p.flag("-q --quiet", "quiet", help: "Only print the outcome")
    p.positional("container_node_name", help: "Container node name to unload component from")
    p.positional(
        "component_uid",
        many: true,
        help: "Component unique identifier as reported by 'jros component list'"
    )
    let a = p.parse(args)
    if a == null { return p.status }
    let container = _fqn(a["container_node_name"])
    if not _containers().contains(container) {
        eprint(f"Unable to find container node '{container}'")
        return 1
    }
    return _with_live(fn(live: any) -> int {
        let ci = _ci()
        var code = 0
        for uid in a["component_uid"] {
            let id = uid.to_int() ?? -1
            let resp = _call(live, ci.UnloadNode, container + "/_container/unload_node", ci.UnloadNode.Request(unique_id: id))
            if resp.success {
                if not a["quiet"] {
                    print(f"Unloaded component {id} from '{container}' container node")
                }
            } else {
                eprint(f"Failed to unload component {id} from '{container}' container node\n    {resp.error_message}")
                code = 1
            }
        }
        return code
    })
}

fn cmd_types(args: list[str]) -> int {
    let p = Parser(
        "jros component types",
        "Output a list of components registered in the package index"
    )
    let a = p.parse(args)
    if a == null { return p.status }
    let comp = __prim__.import_module("jairos.component")
    let idx = __prim__.import_module("jairos.launch.packages").package_index()
    for name in idx.names() {
        let pkg = idx.get(name)
        if pkg.modules.len() == 0 { continue }
        let before = comp.component_types()
        for m in pkg.modules {
            try {
                __prim__.import_module(m)
            } catch _e: Error {
            }
        }
        var mine: list[str] = []
        for exe in pkg.executables.values() {
            if exe.kind == "component" and
                pkg.modules.contains(exe.target) and
                not exe.plugin.is_empty() and
                not mine.contains(exe.plugin) {
                mine.push(exe.plugin)
            }
        }
        if mine.len() == 0 {
            for t in comp.component_types() {
                if not before.contains(t) { mine.push(t) }
            }
        }
        if mine.len() == 0 { continue }
        print(name)
        for t in sorted(mine) { print(f"  {t}") }
    }
    return 0
}

fn cmd_standalone(args: list[str]) -> int {
    let p = Parser(
        "jros component standalone",
        "Run a component into its own standalone container node"
    )
    p.value(
        "-c --container-node-name",
        "container",
        "_jros_standalone_container",
        help: "Container node name"
    )
    p.value("-n --node-name", "node_name", help: "Component node name")
    p.value("--node-namespace", "node_namespace", help: "Component node namespace")
    p.append(
        "-r --remap-rule",
        "remaps",
        help: "Component node remapping rules, in the 'from:=to' form",
        metavar: "REMAP_RULES"
    )
    p.append(
        "-p --parameter",
        "parameters",
        help: "Component node parameters, in the 'name:=value' form",
        metavar: "PARAMETERS"
    )
    p.positional("package_name", help: "Name of the package where the component is to be found")
    p.positional("plugin_name", help: "Type name of the component to be loaded")
    let a = p.parse(args)
    if a == null { return p.status }
    let comp = __prim__.import_module("jairos.component")
    let rt = __prim__.import_module("jairos.runtime")
    let pm = __prim__.import_module("jairos.params")
    let gv = __prim__.import_module("jairos.cli.graphview")
    let pc = __prim__.import_module("jairos.cli.param_cmd")
    let ctx = rt.Context(args: [], domain_id: gv.domain_id(), host: true)
    let container = comp.ComponentContainer(a["container"], context: ctx)
    var params: dict[str, any] = {}
    for item in a["parameters"] {
        let colon = item.find(":=")
        if colon > 0 {
            params[item.slice(0, colon)] = pc.parse_value(item.slice(colon + 2, item.len()))
        }
    }
    let req = comp.LoadRequest(
        component_module(a["package_name"]),
        a["plugin_name"],
        a["node_name"] ?? "",
        a["node_namespace"] ?? "",
        a["remaps"],
        params
    )
    let (id, fqn) = container.load(req)
    print(
        f"Loaded component {id} into '{container.node.get_fully_qualified_name()}' container node as '{fqn}'"
    )
    container.spin()
    return 0
}

#: `jros component <verb> ...`; returns the exit code.
pub fn main_component(args: list[str]) -> int {
    let table: dict[str, any] = {
        "list": cmd_list,
        "load": cmd_load,
        "standalone": cmd_standalone,
        "types": cmd_types,
        "unload": cmd_unload,
    }
    let help: dict[str, str] = {
        "list": "Output a list of running containers and components",
        "load": "Load a component into a container node",
        "standalone": "Run a component into its own standalone container node",
        "types": "Output a list of components registered in the package index",
        "unload": "Unload a component from a container node",
    }
    return dispatch("jros component", args, table, help)
}
