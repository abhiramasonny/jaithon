#: The node's parameter, type description and logger services, the parameter event handler, and
#: the asynchronous and synchronous parameter clients.
from .qos import QoS
from .params import Parameter, ParameterType, ParameterDescriptor, SetParametersResult, parameter_type_from_int
from .params import load_params_file, overrides_for
from .service import Service, SyncCallError, ServiceTimeoutError, service_type_of
from .entities import Future, in_callback, spin_node_until
from .typedesc import describe
from .registry import lookup
from .log import Severity, set_logger_level, get_logger_level, level_number
import jairos.msg.rcl_interfaces as rcl
import jairos.msg.type_description_interfaces as tdi

fn _catching(f: any) -> bool {
    try {
        f()
        return true
    } catch e: Error {
        return false
    }
}

#: The six parameter services of a node (`~/get_parameters`, `~/get_parameter_types`,
#: `~/set_parameters`, `~/set_parameters_atomically`, `~/describe_parameters`,
#: `~/list_parameters`), answering like rclcpp's ParameterService.
pub class ParameterService {
    pub let node: any
    pub var services: list[Service]

    pub fn init(self, node: any, qos: QoS? = null) {
        self.node = node
        let q = qos ?? QoS.parameters()
        self.services = [
            node.service(
                rcl.GetParameters,
                "~/get_parameters",
                self.get_parameters,
                qos: q
            ),
            node.service(
                rcl.GetParameterTypes,
                "~/get_parameter_types",
                self.get_parameter_types,
                qos: q
            ),
            node.service(
                rcl.SetParameters,
                "~/set_parameters",
                self.set_parameters,
                qos: q
            ),
            node.service(
                rcl.SetParametersAtomically,
                "~/set_parameters_atomically",
                self.set_parameters_atomically,
                qos: q
            ),
            node.service(
                rcl.DescribeParameters,
                "~/describe_parameters",
                self.describe_parameters,
                qos: q
            ),
            node.service(
                rcl.ListParameters,
                "~/list_parameters",
                self.list_parameters,
                qos: q
            ),
        ]
    }

    #: `~/get_parameters`: the values, or none at all when any name is unknown.
    pub fn get_parameters(self, req: any, resp: any) -> any {
        var values: list[any] = []
        let ok = _catching(fn() -> void {
            for n in req.names {
                values.push(self.node.get_parameter(n).get_parameter_value())
            }
        })
        resp.values = if ok { values } else { [] }
        return resp
    }

    #: `~/get_parameter_types`: NOT_SET for unknown names.
    pub fn get_parameter_types(self, req: any, resp: any) -> any {
        var types: list[int] = []
        for n in req.names {
            var t = 0
            _catching(fn() -> void { t = self.node.parameters.type_of(n).ordinal() })
            types.push(t)
        }
        resp.types = types
        return resp
    }

    #: `~/set_parameters`: each parameter on its own.
    pub fn set_parameters(self, req: any, resp: any) -> any {
        var results: list[any] = []
        for p in req.parameters { results.push(_set_atomically(self.node, [p]).to_msg()) }
        resp.results = results
        return resp
    }

    #: `~/set_parameters_atomically`: all or none.
    pub fn set_parameters_atomically(self, req: any, resp: any) -> any {
        resp.result = _set_atomically(self.node, req.parameters).to_msg()
        return resp
    }

    #: `~/describe_parameters`: the descriptors, or none when any name is unknown.
    pub fn describe_parameters(self, req: any, resp: any) -> any {
        var out: list[any] = []
        let ok = _catching(fn() -> void {
            for n in req.names {
                out.push(self.node.describe_parameter(n).to_msg())
            }
        })
        resp.descriptors = if ok { out } else { [] }
        return resp
    }

    #: `~/list_parameters` with rclcpp's prefix and depth rules.
    pub fn list_parameters(self, req: any, resp: any) -> any {
        let (names, prefixes) = self.node.parameters.list(req.prefixes, req.depth)
        resp.result = rcl.ListParametersResult(names, prefixes)
        return resp
    }

    #: Remove the services.
    pub fn destroy(self) -> void { for s in self.services { s.destroy() } }
}

fn _set_atomically(node: any, msgs: list[any]) -> SetParametersResult {
    var result = SetParametersResult(false, "")
    try {
        result = node.set_parameters_atomically(msgs.map(|m| Parameter.from_parameter_msg(m)))
    } catch e: Error {
        result = SetParametersResult(false, e.message)
    }
    return result
}

fn _field_msg(f: any) -> any {
    return tdi.Field(
        f.name,
        tdi.FieldType(f.type_id, f.capacity, f.string_capacity, f.nested),
        f.default_value
    )
}

fn _individual_msg(t: any) -> any {
    return tdi.IndividualTypeDescription(t.name, t.fields.map(|f| _field_msg(f)))
}

#: Jazzy's `~/get_type_description` service: the full description of a type this node uses.
pub class TypeDescriptionService {
    pub let node: any
    pub let service: Service

    pub fn init(self, node: any) {
        self.node = node
        self.service = node.service(
            tdi.GetTypeDescription,
            "~/get_type_description",
            self.handle,
            qos: QoS.services()
        )
    }

    #: The type names this node's publishers, subscriptions, services and clients use.
    pub fn used_types(self) -> list[str] {
        var out: list[str] = []
        for e in self.node.context.domain.snapshot()["endpoints"].values() {
            if e["node_id"] != self.node.id { continue }
            let t = service_type_of(e["type"])
            if not out.contains(t) { out.push(t) }
        }
        return out
    }

    #: Answer one request.
    pub fn handle(self, req: any, resp: any) -> any {
        if not self.used_types().contains(req.type_name) {
            resp.successful = false
            resp.failure_reason = f"type {req.type_name} is not used by {self.node.get_fully_qualified_name()}"
            return resp
        }
        let entry = lookup(req.type_name)
        if req.type_hash != "" and req.type_hash != entry.TYPE_HASH {
            resp.successful = false
            resp.failure_reason = f"type {req.type_name} has hash {entry.TYPE_HASH}, not {req.type_hash}"
            return resp
        }
        let full = describe(req.type_name)
        resp.type_description = tdi.TypeDescription(
            _individual_msg(full.top),
            full.referenced.map(|t| _individual_msg(t))
        )
        resp.successful = true
        resp.extra_information = [tdi.KeyValue("type_hash", entry.TYPE_HASH)]
        return resp
    }

    #: Remove the service.
    pub fn destroy(self) -> void { self.service.destroy() }
}

let _SEVERITIES: list[Severity] = [
    Severity.UNSET,
    Severity.DEBUG,
    Severity.INFO,
    Severity.WARN,
    Severity.ERROR,
    Severity.FATAL,
]

#: The logger services `~/get_logger_levels` and `~/set_logger_levels` (rclcpp's logger service).
pub class LoggerService {
    pub var services: list[Service]

    pub fn init(self, node: any) {
        self.services = [
            node.service(
                rcl.GetLoggerLevels,
                "~/get_logger_levels",
                self.get_levels
            ),
            node.service(
                rcl.SetLoggerLevels,
                "~/set_logger_levels",
                self.set_levels
            ),
        ]
    }

    #: `~/get_logger_levels`.
    pub fn get_levels(self, req: any, resp: any) -> any {
        resp.levels = req.names.map(|n| rcl.LoggerLevel(n, level_number(get_logger_level(n))))
        return resp
    }

    #: `~/set_logger_levels`; levels are 0, 10, 20, 30, 40 or 50.
    pub fn set_levels(self, req: any, resp: any) -> any {
        var results: list[any] = []
        for l in req.levels {
            if l.level < 0 or l.level > 50 or l.level % 10 != 0 {
                results.push(
                    rcl.SetLoggerLevelsResult(
                        false,
                        f"{l.level} is not a log level (0, 10, 20, 30, 40 or 50)"
                    )
                )
            } else {
                set_logger_level(l.name, _SEVERITIES[l.level // 10])
                results.push(rcl.SetLoggerLevelsResult(true, ""))
            }
        }
        resp.results = results
        return resp
    }

    #: Remove the services.
    pub fn destroy(self) -> void { for s in self.services { s.destroy() } }
}

#: What `add_parameter_callback` returns: pass it to `remove_parameter_callback`.
pub class ParameterEventCallbackHandle {
    pub let parameter_name: str
    pub let node_name: str
    pub let callback: any

    pub fn init(self, parameter_name: str, node_name: str, callback: any) {
        self.parameter_name = parameter_name
        self.node_name = node_name
        self.callback = callback
    }
}

#: rclcpp's ParameterEventHandler: callbacks for changes of one parameter of one node, and for
#: every event, from `/parameter_events`. Callbacks registered later run first, as in rclcpp.
pub class ParameterEventHandler {
    pub let node: any
    pub var parameter_callbacks: list[ParameterEventCallbackHandle]
    pub var event_callbacks: list[any]
    pub var subscription: any

    pub fn init(self, node: any, qos: QoS? = null) {
        self.node = node
        self.parameter_callbacks = []
        self.event_callbacks = []
        self.subscription = node.subscribe(
            rcl.ParameterEvent,
            "/parameter_events",
            self.on_event,
            qos: qos ?? QoS.parameter_events()
        )
    }

    fn resolve(self, node_name: str) -> str {
        if node_name == "" { return self.node.get_fully_qualified_name() }
        if node_name.starts_with("/") { return node_name }
        let ns = self.node.get_namespace()
        return if ns == "/" { "/" + node_name } else { ns + "/" + node_name }
    }

    #: Call `callback(parameter)` when `parameter_name` of `node_name` (default: this node;
    #: relative names are in this node's namespace) is declared or changes.
    pub fn add_parameter_callback(
        self,
        parameter_name: str,
        callback: any,
        node_name: str = ""
    ) -> ParameterEventCallbackHandle {
        let h = ParameterEventCallbackHandle(parameter_name, self.resolve(node_name), callback)
        self.parameter_callbacks = [h] + self.parameter_callbacks
        return h
    }

    #: Stop calling a parameter callback.
    pub fn remove_parameter_callback(self, handle: ParameterEventCallbackHandle) -> void {
        let before = self.parameter_callbacks.len()
        self.parameter_callbacks = self.parameter_callbacks.filter(|h| id(h) != id(handle))
        if before == self.parameter_callbacks.len() {
            throw ValueError("that parameter callback is not registered")
        }
    }

    #: Call `callback(event)` for every `rcl_interfaces/ParameterEvent`.
    pub fn add_parameter_event_callback(self, callback: any) -> ParameterEventCallbackHandle {
        let h = ParameterEventCallbackHandle("", "", callback)
        self.event_callbacks = [h] + self.event_callbacks
        return h
    }

    #: Stop calling an event callback.
    pub fn remove_parameter_event_callback(self, handle: ParameterEventCallbackHandle) -> void {
        let before = self.event_callbacks.len()
        self.event_callbacks = self.event_callbacks.filter(|h| id(h) != id(handle))
        if before == self.event_callbacks.len() {
            throw ValueError("that event callback is not registered")
        }
    }

    #: Dispatch one event (the subscription callback).
    pub fn on_event(self, event: any) -> void {
        for h in self.parameter_callbacks {
            if h.node_name != event.node { continue }
            let p = get_parameter_from_event(event, h.parameter_name, h.node_name)
            if p != null { h.callback(p) }
        }
        for h in self.event_callbacks { h.callback(event) }
    }

    #: Stop listening.
    pub fn destroy(self) -> void { self.node.destroy_subscription(self.subscription) }
}

#: The new or changed value of `parameter_name` in `event` when it comes from `node_name`, else null.
pub fn get_parameter_from_event(event: any, parameter_name: str, node_name: str) -> Parameter? {
    if event.node != node_name { return null }
    for p in event.new_parameters + event.changed_parameters {
        if p.name == parameter_name { return Parameter.from_parameter_msg(p) }
    }
    return null
}

#: Every new and changed parameter in `event`.
pub fn get_parameters_from_event(event: any) -> list[Parameter] {
    return (event.new_parameters + event.changed_parameters).map(
        |p| Parameter.from_parameter_msg(p)
    )
}

#: rclcpp's AsyncParametersClient: the parameter services of `remote_node_name` (default: this
#: node; relative names resolve in this node's namespace). Every call returns a `Future`.
pub class AsyncParametersClient {
    pub let node: any
    pub let remote_node_name: str
    pub var get_client: any
    pub var types_client: any
    pub var set_client: any
    pub var atomic_client: any
    pub var describe_client: any
    pub var list_client: any

    pub fn init(self, node: any, remote_node_name: str = "", qos: QoS? = null) {
        self.node = node
        let remote = if remote_node_name == "" {
            node.get_fully_qualified_name()
        } else {
            node.resolve_topic_name(remote_node_name)
        }
        self.remote_node_name = remote
        let q = qos ?? QoS.parameters()
        self.get_client = node.client(rcl.GetParameters, remote + "/get_parameters", qos: q)
        self.types_client = node.client(
            rcl.GetParameterTypes,
            remote + "/get_parameter_types",
            qos: q
        )
        self.set_client = node.client(rcl.SetParameters, remote + "/set_parameters", qos: q)
        self.atomic_client = node.client(
            rcl.SetParametersAtomically,
            remote + "/set_parameters_atomically",
            qos: q
        )
        self.describe_client = node.client(
            rcl.DescribeParameters,
            remote + "/describe_parameters",
            qos: q
        )
        self.list_client = node.client(rcl.ListParameters, remote + "/list_parameters", qos: q)
    }

    fn clients(self) -> list[any] {
        return [
            self.get_client,
            self.types_client,
            self.set_client,
            self.atomic_client,
            self.describe_client,
            self.list_client,
        ]
    }

    #: Are all six services available?
    pub fn service_is_ready(self) -> bool {
        for c in self.clients() { if not c.service_is_ready() { return false } }
        return true
    }

    #: Wait until all six services are available (or `timeout_sec` passes).
    pub fn wait_for_service(self, timeout_sec: any = null) -> bool {
        for c in self.clients() { if not c.wait_for_service(timeout_sec) { return false } }
        return true
    }

    #: Values of `names` as `Parameter`s (empty when any is unknown).
    pub fn get_parameters(self, names: list[str]) -> Future {
        return self.get_client.call_async(rcl.GetParameters.Request(names: names)).then(fn(r: any) -> any {
            var out: list[Parameter] = []
            for i in 0..r.values.len() {
                out.push(Parameter(names[i], _value(r.values[i]), parameter_type_from_int(r.values[i].type_)))
            }
            return out
        })
    }

    #: Types of `names` as `ParameterType`s.
    pub fn get_parameter_types(self, names: list[str]) -> Future {
        return self.types_client.call_async(rcl.GetParameterTypes.Request(names: names)).then(
            |r| list(r.types).map(|t| parameter_type_from_int(t))
        )
    }

    #: Set each parameter on its own; completes with a `SetParametersResult` per parameter.
    pub fn set_parameters(self, parameters: list[Parameter]) -> Future {
        let msgs = parameters.map(|p| p.to_parameter_msg())
        return self.set_client.call_async(rcl.SetParameters.Request(parameters: msgs)).then(
            |r| r.results.map(|x| SetParametersResult(x.successful, x.reason))
        )
    }

    #: Set all parameters or none; completes with one `SetParametersResult`.
    pub fn set_parameters_atomically(self, parameters: list[Parameter]) -> Future {
        let msgs = parameters.map(|p| p.to_parameter_msg())
        return self.atomic_client.call_async(rcl.SetParametersAtomically.Request(parameters: msgs)).then(
            |r| SetParametersResult(r.result.successful, r.result.reason)
        )
    }

    #: Undeclare `names` (sets them to NOT_SET); one result per name.
    pub fn delete_parameters(self, names: list[str]) -> Future {
        return self.set_parameters(names.map(|n| Parameter(n, null)))
    }

    #: Descriptors of `names` as `ParameterDescriptor`s.
    pub fn describe_parameters(self, names: list[str]) -> Future {
        return self.describe_client.call_async(rcl.DescribeParameters.Request(names: names)).then(
            |r| r.descriptors.map(|d| ParameterDescriptor.from_msg(d))
        )
    }

    #: `rcl_interfaces/ListParametersResult` for `prefixes` and `depth` (0 means any depth).
    pub fn list_parameters(self, prefixes: list[str] = [], depth: int = 0) -> Future {
        return self.list_client.call_async(rcl.ListParameters.Request(prefixes: prefixes, depth: depth)).then(
            |r| r.result
        )
    }

    #: Set the parameters a YAML parameter file gives the remote node; one result per parameter.
    pub fn load_parameters(self, path: str) -> Future {
        let values = overrides_for(load_params_file(path), self.remote_node_name)
        var params: list[Parameter] = []
        for (k, v) in values.items() { params.push(Parameter(k, v)) }
        return self.set_parameters(params)
    }

    #: Call `callback(event)` for every `/parameter_events` message.
    pub fn on_parameter_event(self, callback: any, qos: QoS? = null) -> any {
        return self.node.subscribe(
            rcl.ParameterEvent,
            "/parameter_events",
            callback,
            qos: qos ?? QoS.parameter_events()
        )
    }

    #: Remove the six clients.
    pub fn destroy(self) -> void { for c in self.clients() { self.node.destroy_client(c) } }
}

fn _value(pv: any) -> any {
    let t = pv.type_
    if t == 0 { return null }
    if t == 1 { return pv.bool_value }
    if t == 2 { return pv.integer_value }
    if t == 3 { return pv.double_value }
    if t == 4 { return pv.string_value }
    if t == 5 { return pv.byte_array_value }
    if t == 6 { return pv.bool_array_value }
    if t == 7 { return pv.integer_array_value }
    if t == 8 { return pv.double_array_value }
    return pv.string_array_value
}

#: rclcpp's SyncParametersClient: the same calls as `AsyncParametersClient`, waiting for each by
#: spinning the node's executor. Raises `SyncCallError` inside a callback and `ServiceTimeoutError`
#: after `timeout_sec`.
pub class SyncParametersClient {
    pub let client: AsyncParametersClient
    pub let timeout_sec: any

    pub fn init(
        self,
        node: any,
        remote_node_name: str = "",
        timeout_sec: any = 5.0,
        qos: QoS? = null
    ) {
        self.client = AsyncParametersClient(node, remote_node_name, qos)
        self.timeout_sec = timeout_sec
    }

    fn wait(self, f: Future) -> any {
        if in_callback() {
            throw SyncCallError(
                f"SyncParametersClient of {self.client.remote_node_name} used inside a callback would deadlock; use AsyncParametersClient and Future.then"
            )
        }
        if not spin_node_until(self.client.node, f, self.timeout_sec) {
            throw ServiceTimeoutError(
                f"no reply from the parameter services of {self.client.remote_node_name} within {self.timeout_sec} s"
            )
        }
        return f.result()
    }

    #: Wait until the services are available.
    pub fn wait_for_service(self, timeout_sec: any = null) -> bool {
        return self.client.wait_for_service(timeout_sec)
    }

    #: See `AsyncParametersClient.get_parameters`.
    pub fn get_parameters(self, names: list[str]) -> list[Parameter] {
        return self.wait(self.client.get_parameters(names))
    }

    #: One parameter's value, or `default` when the remote node does not have it.
    pub fn get_parameter(self, name: str, default: any = null) -> any {
        let ps = self.get_parameters([name])
        if ps.len() == 0 or ps[0].value == null { return default }
        return ps[0].value
    }

    #: Does the remote node have `name`?
    pub fn has_parameter(self, name: str) -> bool {
        return self.list_parameters([name], 1).names.contains(name)
    }

    #: See `AsyncParametersClient.get_parameter_types`.
    pub fn get_parameter_types(self, names: list[str]) -> list[ParameterType] {
        return self.wait(self.client.get_parameter_types(names))
    }

    #: See `AsyncParametersClient.set_parameters`.
    pub fn set_parameters(self, parameters: list[Parameter]) -> list[SetParametersResult] {
        return self.wait(self.client.set_parameters(parameters))
    }

    #: See `AsyncParametersClient.set_parameters_atomically`.
    pub fn set_parameters_atomically(self, parameters: list[Parameter]) -> SetParametersResult {
        return self.wait(self.client.set_parameters_atomically(parameters))
    }

    #: See `AsyncParametersClient.delete_parameters`.
    pub fn delete_parameters(self, names: list[str]) -> list[SetParametersResult] {
        return self.wait(self.client.delete_parameters(names))
    }

    #: See `AsyncParametersClient.describe_parameters`.
    pub fn describe_parameters(self, names: list[str]) -> list[ParameterDescriptor] {
        return self.wait(self.client.describe_parameters(names))
    }

    #: See `AsyncParametersClient.list_parameters`.
    pub fn list_parameters(self, prefixes: list[str] = [], depth: int = 0) -> any {
        return self.wait(self.client.list_parameters(prefixes, depth))
    }

    #: See `AsyncParametersClient.load_parameters`.
    pub fn load_parameters(self, path: str) -> list[SetParametersResult] {
        return self.wait(self.client.load_parameters(path))
    }
}
