#: `jros service call` and `jros service echo`, through one hidden node.
from std.time import monotonic_ns
from .args import Parser, eprint, discovery, expand
from .live import Live, emit, qos_options, reader_qos
from .msgfmt import resolve, full_name, parse_values, build, py_repr, message_yaml, Abbrev

fn _service_type(live: Live, name: str, given: str?) -> str {
    if given != null { return full_name(given, ["srv"]) }
    var warned = false
    loop {
        for (svc, types) in live.view().services(true, clients: true) {
            if svc == name { return types[0] }
        }
        if not warned {
            eprint(f"WARNING: service [{name}] does not appear to be available yet")
            warned = true
        }
        live.spin_for(0.1)
    }
    return ""
}

#: `jros service call [-h] [-r RATE] service_name service_type [values]`.
pub fn cmd_call(args: list[str]) -> int {
    let p = Parser("jros service call", "Call a service")
    p.value("-r --rate", "rate", help: "Repeat the call at a specific rate in Hz")
    p.positional("service_name", help: "Name of the ROS service to call to (e.g. '/add_two_ints')")
    p.positional("service_type", help: "Type of the ROS service (e.g. 'std_srvs/srv/Empty')")
    p.positional(
        "values",
        required: false,
        help: "Values to fill the service request with in YAML format (e.g. '{a: 1, b: 2}'), otherwise the service request will be published with default values"
    )
    let a = p.parse(args)
    if a == null { return p.status }
    let name = expand(a["service_name"])
    let srv = resolve(full_name(a["service_type"], ["srv"]), ["srv"])
    let values = parse_values(a["values"] ?? "{}")
    let rate = if a["rate"] != null { a["rate"].to_float() ?? 0.0 } else { 0.0 }
    let live = Live()
    try {
        let client = live.node.client(srv, name)
        if not client.service_is_ready() {
            emit("waiting for service to become available...")
            client.wait_for_service()
        }
        let req_type: str = srv.Request.TYPE_NAME
        let resp_type: str = srv.Response.TYPE_NAME
        let period_ns = if rate > 0.0 { int(1e9 / rate) } else { 0 }
        var next = monotonic_ns()
        loop {
            let request = build(srv.Request, values)
            emit(f"requester: making request: {py_repr(request, req_type)}\n")
            let response = client.call(request)
            emit(f"response:\n{py_repr(response, resp_type)}\n")
            if period_ns == 0 { break }
            next += period_ns
            live.spin_until(|| monotonic_ns() >= next, max(0.0, (next - monotonic_ns()) / 1e9))
        }
    } finally {
        live.close()
    }
    return 0
}

#: `jros service echo [-h] [options] service_name [service_type]`: the service's introspection
#: events (`<service>/_service_event`), which the server or client must have turned on.
pub fn cmd_echo(args: list[str]) -> int {
    let p = qos_options(discovery(Parser("jros service echo", "Echo a service")))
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
    p.flag("--flow-style", "flow_style", help: "Print collections in the block style")
    p.flag("--once", "once", help: "Print the first event received and then exit")
    p.positional("service_name", help: "Name of the ROS service to echo (e.g. '/add_two_ints')")
    p.positional(
        "service_type",
        required: false,
        help: "Type of the ROS service (e.g. 'example_interfaces/srv/AddTwoInts')"
    )
    let a = p.parse(args)
    if a == null { return p.status }
    let name = expand(a["service_name"])
    let truncate = if a["full_length"] { 0 } else { a["truncate_length"].to_int() ?? 128 }
    let abbrev = Abbrev(truncate, a["no_arr"], a["no_str"])
    let live = Live()
    try {
        let srv = resolve(_service_type(live, name, a["service_type"]), ["srv"])
        let event_type: str = srv.Event.TYPE_NAME
        let topic = name + "/_service_event"
        let pubs = live.view().on_topic(topic, "pub")
        if pubs.len() == 0 {
            eprint(
                f"WARNING: no service introspection events on '{topic}' yet; the server or client must call configure_introspection"
            )
        }
        var done = false
        let once = a["once"]
        let flow = a["flow_style"]
        live.node.subscribe(srv.Event, topic, fn(m: any) -> void {
            if done {
                return
            }
            emit(message_yaml(m, event_type, abbrev, flow).rstrip("\n"))
            emit("---")
            if once {
                done = true
            }
        }, qos: reader_qos(a, pubs))
        live.spin_until(|| done, -1.0)
    } finally {
        live.close()
    }
    return 0
}
