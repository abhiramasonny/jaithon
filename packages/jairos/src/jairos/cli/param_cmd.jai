#: `jros param`: list, get, set, delete, describe, dump and load through the remote node's parameter
#: services, called from one hidden node.
from std.io import write_file, Path
from jairos.params import Parameter, ParameterType, load_params_file, overrides_for, dump_params
from jairos.param_services import SyncParametersClient
from jairos.yaml import yaml_scalar, parse_yaml
from .args import Parser, dispatch, eprint, discovery
from .live import Live, emit

let _TYPE_NAMES: list[str] = [
    "not set",
    "boolean",
    "integer",
    "double",
    "string",
    "byte array",
    "boolean array",
    "integer array",
    "double array",
    "string array",
]

let _LABELS: list[str] = [
    "",
    "Boolean value is:",
    "Integer value is:",
    "Double value is:",
    "String value is:",
    "Byte values are:",
    "Boolean values are:",
    "Integer values are:",
    "Double values are:",
    "String values are:",
]

let _ARRAY_CODES: dict[int, str] = {7: "q", 8: "d"}

fn _fqn(name: str) -> str { return if name.starts_with("/") { name } else { "/" + name } }

fn _py(v: any) -> str {
    if v == null { return "None" }
    if v is bool { return if v { "True" } else { "False" } }
    if v is str { return "'" + v.replace("\\", "\\\\").replace("'", "\\'") + "'" }
    if v is bytes { return "[" + ", ".join(list(v).map(|b| f"b'\\x{b:02x}'")) + "]" }
    if v is list { return "[" + ", ".join(v.map(|x| _py(x))) + "]" }
    return str(v)
}

fn _value_text(p: Parameter) -> str {
    let t = p.type_.ordinal()
    if t == 4 { return p.value }
    if t == 1 or t == 2 or t == 3 { return _py(p.value) }
    let code = _ARRAY_CODES.get(t)
    if code != null { return f"array('{code}', {_py(p.value)})" }
    return _py(p.value)
}

fn _servers(live: Live) -> list[str] {
    var out: list[str] = []
    for (svc, _types) in live.view().services(true) {
        if svc.ends_with("/list_parameters") { out.push(svc.slice(0, svc.len() - 16)) }
    }
    return out
}

fn _client(live: Live, fqn: str, timeout: float) -> SyncParametersClient? {
    if not _servers(live).contains(fqn) {
        eprint("Node not found")
        return null
    }
    let c = SyncParametersClient(live.node, fqn, timeout_sec: timeout)
    if not c.wait_for_service(timeout) {
        eprint(f"Wait for service timed out waiting for parameter services for node {fqn}")
        return null
    }
    return c
}

fn _timeout(p: Parser) -> Parser {
    p.value(
        "--timeout",
        "timeout",
        "1",
        help: "Wait for N seconds until node is found (default: 1 second)"
    )
    return p
}

fn _with(args: list[str], p: Parser, body: any) -> int {
    let a = p.parse(args)
    if a == null { return p.status }
    let live = Live()
    try {
        return body(live, a)
    } finally {
        live.close()
    }
    return 0
}

fn _names(c: SyncParametersClient, prefixes: list[str]) -> list[str] {
    return sorted(c.list_parameters(prefixes, 0).names)
}

fn cmd_list(args: list[str]) -> int {
    let p = _timeout(discovery(Parser("jros param list", "Output a list of available parameters")))
    p.flag("--include-hidden-nodes", "hidden", help: "Consider hidden nodes as well")
    p.many(
        "--param-prefixes",
        "prefixes",
        help: "Only list parameters with the provided prefixes",
        metavar: "PARAM_PREFIXES"
    )
    p.flag("--param-type", "types", help: "Print parameter types with parameter names")
    p.value(
        "--filter",
        "filter",
        help: "Only list parameters whose names match this regular expression"
    )
    p.positional("node_name", required: false, help: "Name of the ROS node")
    return _with(args, p, fn(live: Live, a: dict[str, any]) -> int {
        var nodes = _servers(live)
        if not a["hidden"] {
            nodes = nodes.filter(|n| not n.split("/")[-1].starts_with("_"))
        }
        if a["node_name"] != null {
            let want = _fqn(a["node_name"])
            if not nodes.contains(want) {
                eprint("Node not found")
                return 1
            }
            nodes = [want]
        }
        let timeout = a["timeout"].to_float() ?? 1.0
        let rx = if a["filter"] != null {
            __prim__.import_module("std.re").Regex(a["filter"])
        } else {
            null
        }
        for n in nodes {
            let c = SyncParametersClient(live.node, n, timeout_sec: timeout)
            if not c.wait_for_service(timeout) {
                continue
            }
            var names = _names(c, a["prefixes"])
            if rx != null {
                names = names.filter(|x| rx.find(x) != null)
            }
            emit(f"{n}:")
            if a["types"] and names.len() > 0 {
                let types = c.get_parameter_types(names)
                for (i, name) in names.enumerate() {
                    emit(f"  {name} (type: {_TYPE_NAMES[types[i].ordinal()]})")
                }
            } else {
                for name in names {
                    emit(f"  {name}")
                }
            }
        }
        return 0
    })
}

fn cmd_get(args: list[str]) -> int {
    let p = _timeout(discovery(Parser("jros param get", "Get parameter")))
    p.flag("--include-hidden-nodes", "hidden", help: "Consider hidden nodes as well")
    p.flag("--hide-type", "hide_type", help: "Hide the type information")
    p.positional("node_name", help: "Name of the ROS node")
    p.positional("parameter_name", help: "Name of the parameter")
    return _with(args, p, fn(live: Live, a: dict[str, any]) -> int {
        let c = _client(live, _fqn(a["node_name"]), a["timeout"].to_float() ?? 1.0)
        if c == null {
            return 1
        }
        let got = c.get_parameters([a["parameter_name"]])
        if got.len() == 0 or got[0].type_ == ParameterType.NOT_SET {
            emit("Parameter not set.")
            return 1
        }
        let param = got[0]
        let text = _value_text(param)
        emit(if a["hide_type"] {
            text
        } else {
            f"{_LABELS[param.type_.ordinal()]} {text}"
        })
        return 0
    })
}

#: A command-line parameter value: YAML, so `1` is an integer, `1.0` a double, `[1, 2]` an
#: integer array and anything else a string.
pub fn parse_value(text: str) -> any {
    var v: any = null
    try {
        v = parse_yaml(text, "<value>")
    } catch _e: Error {
        return text
    }
    if v == null { return text }
    if v is dict { return text }
    return v
}

fn cmd_set(args: list[str]) -> int {
    let p = _timeout(discovery(Parser("jros param set", "Set parameter")))
    p.flag("--include-hidden-nodes", "hidden", help: "Consider hidden nodes as well")
    p.positional("node_name", help: "Name of the ROS node")
    p.positional("parameter_name", help: "Name of the parameter")
    p.positional("value", help: "Value of the parameter")
    return _with(args, p, fn(live: Live, a: dict[str, any]) -> int {
        let c = _client(live, _fqn(a["node_name"]), a["timeout"].to_float() ?? 1.0)
        if c == null {
            return 1
        }
        let result = c.set_parameters([Parameter(a["parameter_name"], parse_value(a["value"]))])[0]
        if result.successful {
            emit("Set parameter successful")
            return 0
        }
        var msg = "Setting parameter failed"
        if not result.reason.is_empty() {
            msg += f": {result.reason}"
        }
        eprint(msg)
        return 1
    })
}

fn cmd_delete(args: list[str]) -> int {
    let p = _timeout(discovery(Parser("jros param delete", "Delete parameter")))
    p.flag("--include-hidden-nodes", "hidden", help: "Consider hidden nodes as well")
    p.positional("node_name", help: "Name of the ROS node")
    p.positional("parameter_name", many: true, help: "Name of the parameter")
    return _with(args, p, fn(live: Live, a: dict[str, any]) -> int {
        let c = _client(live, _fqn(a["node_name"]), a["timeout"].to_float() ?? 1.0)
        if c == null {
            return 1
        }
        var code = 0
        for result in c.delete_parameters(a["parameter_name"]) {
            if result.successful {
                emit("Deleted parameter successfully")
            } else {
                var msg = "Deleting parameter failed"
                if not result.reason.is_empty() {
                    msg += f": {result.reason}"
                }
                eprint(msg)
                code = 1
            }
        }
        return code
    })
}

fn cmd_describe(args: list[str]) -> int {
    let p = _timeout(
        discovery(
            Parser(
                "jros param describe",
                "Show descriptive information about declared parameters"
            )
        )
    )
    p.flag("--include-hidden-nodes", "hidden", help: "Consider hidden nodes as well")
    p.positional("node_name", help: "Name of the ROS node")
    p.positional("parameter_names", many: true, help: "Names of the parameters")
    return _with(args, p, fn(live: Live, a: dict[str, any]) -> int {
        let c = _client(live, _fqn(a["node_name"]), a["timeout"].to_float() ?? 1.0)
        if c == null {
            return 1
        }
        for d in c.describe_parameters(a["parameter_names"]) {
            emit(f"Parameter name: {d.name}")
            emit(f"  Type: {_TYPE_NAMES[d.type_.ordinal()]}")
            if not d.description.is_empty() {
                emit(f"  Description: {d.description}")
            }
            if d.additional_constraints.is_empty() and not d.read_only and d.floating_point_range.len() == 0 and d.integer_range.len() == 0 {
                continue
            }
            emit("  Constraints:")
            if d.read_only {
                emit("    Read only: true")
            }
            if d.dynamic_typing {
                emit("    Dynamic typing: true")
            }
            if not d.additional_constraints.is_empty() {
                emit(f"    Additional constraints: {d.additional_constraints}")
            }
            for r in d.floating_point_range + d.integer_range {
                emit(f"    Min value: {r.from_value}")
                emit(f"    Max value: {r.to_value}")
                if r.step != 0 {
                    emit(f"    Step: {r.step}")
                }
            }
        }
        return 0
    })
}

fn _tree(c: SyncParametersClient) -> dict[str, any] {
    let names = _names(c, [])
    var tree: dict[str, any] = {}
    for param in c.get_parameters(names) {
        let parts = param.name.split(".")
        var at = tree
        for k in 0..parts.len() - 1 {
            if not at.has(parts[k]) { at[parts[k]] = {} }
            at = at[parts[k]]
        }
        at[parts[-1]] = param.value
    }
    return tree
}

fn cmd_dump(args: list[str]) -> int {
    let p = _timeout(
        discovery(
            Parser(
                "jros param dump",
                "Show all of the parameters of a node in a YAML file format"
            )
        )
    )
    p.flag("--include-hidden-nodes", "hidden", help: "Consider hidden nodes as well")
    p.value(
        "--output-dir",
        "output_dir",
        help: "DEPRECATED: The absolute path where to save the generated file"
    )
    p.flag("--print", "print_", help: "DEPRECATED: Does nothing")
    p.positional("node_name", help: "Name of the ROS node")
    return _with(args, p, fn(live: Live, a: dict[str, any]) -> int {
        let fqn = _fqn(a["node_name"])
        let c = _client(live, fqn, a["timeout"].to_float() ?? 1.0)
        if c == null {
            return 1
        }
        let text = dump_params(fqn, _tree(c))
        if a["output_dir"] != null {
            let file = Path(a["output_dir"]).join(fqn.slice(1, fqn.len()).replace("/", "__") + ".yaml")
            emit(f"Saving to:  {file.to_str()}")
            write_file(file.to_str(), text)
            return 0
        }
        emit(text.rstrip("\n"))
        return 0
    })
}

fn cmd_load(args: list[str]) -> int {
    let p = _timeout(discovery(Parser("jros param load", "Load parameter file for a node")))
    p.flag("--include-hidden-nodes", "hidden", help: "Consider hidden nodes as well")
    p.flag(
        "--no-use-wildcard",
        "no_wildcard",
        help: "Do not load parameters in the '/**' namespace into the node"
    )
    p.positional("node_name", help: "Name of the ROS node")
    p.positional("parameter_file", help: "Parameter file")
    return _with(args, p, fn(live: Live, a: dict[str, any]) -> int {
        let fqn = _fqn(a["node_name"])
        let c = _client(live, fqn, a["timeout"].to_float() ?? 1.0)
        if c == null {
            return 1
        }
        var entries = load_params_file(a["parameter_file"])
        if a["no_wildcard"] {
            entries = entries.filter(|e| not e.pattern.contains("*"))
        }
        let values = overrides_for(entries, fqn)
        var params: list[Parameter] = []
        for (k, v) in values.items() {
            params.push(Parameter(k, v))
        }
        if params.len() == 0 {
            return 0
        }
        var code = 0
        for (i, result) in c.set_parameters(params).enumerate() {
            if result.successful {
                emit(f"Set parameter {params[i].name} successful")
            } else {
                var msg = f"Set parameter {params[i].name} failed"
                if not result.reason.is_empty() {
                    msg += f": {result.reason}"
                }
                emit(msg)
                code = 1
            }
        }
        return code
    })
}

#: `jros param <verb> ...`; returns the exit code.
pub fn main_param(args: list[str]) -> int {
    let table: dict[str, any] = {
        "delete": cmd_delete,
        "describe": cmd_describe,
        "dump": cmd_dump,
        "get": cmd_get,
        "list": cmd_list,
        "load": cmd_load,
        "set": cmd_set,
    }
    let help: dict[str, str] = {
        "delete": "Delete parameter",
        "describe": "Show descriptive information about declared parameters",
        "dump": "Show all of the parameters of a node in a YAML file format",
        "get": "Get parameter",
        "list": "Output a list of available parameters",
        "load": "Load parameter file for a node",
        "set": "Set parameter",
    }
    return dispatch("jros param", args, table, help)
}
