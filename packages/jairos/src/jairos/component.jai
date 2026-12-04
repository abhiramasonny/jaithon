#: Components: node classes registered by name (rclcpp_components), loaded by name into a
#: ComponentContainer at run time through its composition services, or composed by hand.
from std.isolate import Channel, Isolate, spawn_with
from .node import Node, NodeOptions, with_node_options
from .executor import SingleThreadedExecutor
from .runtime import Context, init
from .params import Parameter
from .log import Severity, set_logger_level
import jairos.msg.composition_interfaces as ci

#: A component that cannot be found, built or unloaded.
pub class ComponentError extends RuntimeError {
    pub fn init(self, message: str) { super(message) }
}

var _components: dict[str, any] = {}

#: Register `factory` (a node class whose `init` takes no arguments, or a function returning a
#: node) as component `name`, such as `"composition::Talker"` (rclcpp's
#: `RCLCPP_COMPONENTS_REGISTER_NODE`). Do it at the top level of the module that defines it.
pub fn register_component(name: str, factory: any) -> void { _components[name] = factory }

#: Every registered component name, sorted (`ros2 component types`).
pub fn component_types() -> list[str] { return sorted(_components.keys()) }

#: The factory of component `plugin`, importing module `package` first when the component is not
#: registered yet (the dlopen step of ROS's dynamic composition).
pub fn find_component(package: str, plugin: str) -> any {
    if not _components.has(plugin) and package != "" {
        try {
            __prim__.import_module(package)
        } catch e: Error {
            throw ComponentError(f"cannot import component package {package}: {e.message}")
        }
    }
    let f = _components.get(plugin)
    if f == null {
        throw ComponentError(
            f"no component named {plugin} (package {package}); registered: {component_types()}"
        )
    }
    return f
}

#: Build component `plugin` of `package` with `options`.
pub fn load_component(package: str, plugin: str, options: NodeOptions) -> Node {
    let factory = find_component(package, plugin)
    return with_node_options(options, factory)
}

let _SEVERITIES: list[Severity] = [
    Severity.UNSET,
    Severity.DEBUG,
    Severity.INFO,
    Severity.WARN,
    Severity.ERROR,
    Severity.FATAL,
]

#: What a `load_node` request asks for, checked: command-line arguments (node name, namespace,
#: remaps), parameter overrides, the log level and the extra arguments.
pub class LoadRequest {
    pub let package: str
    pub let plugin: str
    pub let cli_args: list[str]
    pub let overrides: dict[str, any]
    pub let log_level: int
    pub let forward_global_arguments: bool

    pub fn init(
        self,
        package: str,
        plugin: str,
        node_name: str = "",
        node_namespace: str = "",
        remap_rules: list[str] = [],
        parameters: dict[str, any] = {},
        log_level: int = 0,
        extra: dict[str, any] = {}
    ) {
        if log_level != 0 and (log_level % 10 != 0 or log_level > 50) {
            throw ComponentError(f"log level {log_level} is not one of 10, 20, 30, 40, 50")
        }
        var args: list[str] = []
        if node_name != "" { args = args + ["-r", "__node:=" + node_name] }
        if node_namespace != "" { args = args + ["-r", "__ns:=" + node_namespace] }
        for r in remap_rules { args = args + ["-r", r] }
        var forward = true
        for (k, v) in extra.items() {
            if k == "use_intra_process_comms" or k == "forward_global_arguments" {
                if not v is bool {
                    throw ComponentError(f"extra argument {k} must be a bool, got {repr(v)}")
                }
                if k == "forward_global_arguments" { forward = v }
            } else {
                throw ComponentError(
                    f"unsupported extra argument {k}; supported: use_intra_process_comms, forward_global_arguments"
                )
            }
        }
        self.package = package
        self.plugin = plugin
        self.cli_args = args
        self.overrides = parameters
        self.log_level = log_level
        self.forward_global_arguments = forward
    }

    #: The request of a `composition_interfaces/LoadNode` call.
    pub static fn from_msg(req: any) -> LoadRequest {
        var params: dict[str, any] = {}
        for p in req.parameters { params[p.name] = Parameter.from_parameter_msg(p).value }
        var extra: dict[str, any] = {}
        for p in req.extra_arguments { extra[p.name] = Parameter.from_parameter_msg(p).value }
        return LoadRequest(
            req.package_name,
            req.plugin_name,
            req.node_name,
            req.node_namespace,
            req.remap_rules,
            params,
            req.log_level,
            extra
        )
    }

    #: The node options for context `ctx`.
    pub fn options(self, ctx: Context) -> NodeOptions {
        return NodeOptions(self.cli_args, self.overrides, ctx, self.forward_global_arguments)
    }
}

fn _apply_level(node: Node, level: int) -> void {
    if level != 0 { set_logger_level(node.get_logger().name, _SEVERITIES[level // 10]) }
}

class _Remote {
    pub let fqn: str
    pub let stop: any
    pub let isolate: Isolate

    pub fn init(self, fqn: str, stop: any, isolate: Isolate) {
        self.fqn = fqn
        self.stop = stop
        self.isolate = isolate
    }
}

#: Runs a loaded component in an isolate of its own (`ComponentContainer(isolated: true)`).
pub fn component_isolate(
    ctx: Context,
    package: str,
    plugin: str,
    cli_args: list[str],
    overrides: dict[str, any],
    level: int,
    forward: bool,
    reply: Channel[any]
) -> int {
    init(context: ctx)
    var node: any = null
    try {
        node = load_component(package, plugin, NodeOptions(cli_args, overrides, ctx, forward))
    } catch e: Error {
        reply.send([false, e.message, null])
        return 0
    }
    let n: Node = node
    _apply_level(n, level)
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(n)
    let stop = n.create_guard_condition(fn() -> void { ex.cancel() })
    reply.send([true, n.get_fully_qualified_name(), stop.handle()])
    ex.spin()
    n.destroy_node()
    return 1
}

#: A component container (rclcpp's ComponentManager in `component_container`): a node named
#: `ComponentManager` that serves `~/_container/load_node`, `~/_container/unload_node` and
#: `~/_container/list_nodes`, and runs every loaded component on its executor. With
#: `isolated: true` each component gets an isolate of its own (`component_container_isolated`,
#: which is also what `component_container_mt` buys in ROS: parallel components).
pub class ComponentContainer {
    pub let node: Node
    pub let executor: any
    pub let isolated: bool
    pub var loaded: dict[int, any]
    pub var next_id: int

    pub fn init(
        self,
        name: str = "ComponentManager",
        namespace: str = "",
        context: Context? = null,
        isolated: bool = false,
        executor: any = null
    ) {
        self.node = Node(name, namespace: namespace, context: context)
        self.executor = executor ?? SingleThreadedExecutor(self.node.context)
        self.executor.add_node(self.node)
        self.isolated = isolated
        self.loaded = {}
        self.next_id = 1
        self.node.service(ci.LoadNode, "~/_container/load_node", self.on_load)
        self.node.service(ci.UnloadNode, "~/_container/unload_node", self.on_unload)
        self.node.service(ci.ListNodes, "~/_container/list_nodes", self.on_list)
    }

    #: Add a node built by hand (manual composition); returns its unique id.
    pub fn add_node(self, node: Node) -> int {
        self.executor.add_node(node)
        let id = self.next_id
        self.next_id += 1
        self.loaded[id] = node
        return id
    }

    #: Load component `request`; returns `(unique_id, full_node_name)`.
    pub fn load(self, request: LoadRequest) -> (int, str) {
        if not self.isolated {
            let log = self.node.get_logger()
            let factory = f"rclcpp_components::NodeFactoryTemplate<{request.plugin}>"
            log.info(f"Load Library: {request.package}")
            find_component(request.package, request.plugin)
            log.info(f"Found class: {factory}")
            log.info(f"Instantiate class: {factory}")
            let n = load_component(
                request.package,
                request.plugin,
                request.options(self.node.context)
            )
            _apply_level(n, request.log_level)
            return (self.add_node(n), n.get_fully_qualified_name())
        }
        let reply = Channel[any](capacity: 1)
        let iso = spawn_with(
            component_isolate,
            [
                self.node.context,
                request.package,
                request.plugin,
                request.cli_args,
                request.overrides,
                request.log_level,
                request.forward_global_arguments,
                reply,
            ],
            name: request.plugin
        )
        let (got, answer) = reply.recv_timeout(10_000)
        if not got { throw ComponentError(f"component {request.plugin} did not start within 10 s") }
        if not answer[0] {
            iso.join()
            throw ComponentError(answer[1])
        }
        let id = self.next_id
        self.next_id += 1
        self.loaded[id] = _Remote(answer[1], answer[2], iso)
        return (id, answer[1])
    }

    #: Unload the component with `unique_id`; false when there is none.
    pub fn unload(self, unique_id: int) -> bool {
        let entry = self.loaded.get(unique_id)
        if entry == null { return false }
        self.loaded.remove(unique_id)
        if entry is _Remote {
            let r: _Remote = entry
            r.stop.trigger()
            r.isolate.join_timeout(5000)
        } else {
            let n: Node = entry
            self.executor.remove_node(n)
            n.destroy_node()
        }
        return true
    }

    #: `(unique_id, full_node_name)` of every loaded component, in load order.
    pub fn list(self) -> list[(int, str)] {
        var out: list[(int, str)] = []
        for id in sorted(self.loaded.keys()) {
            let e = self.loaded[id]
            out.push((id, if e is _Remote { e.fqn } else { e.get_fully_qualified_name() }))
        }
        return out
    }

    #: `~/_container/load_node`.
    pub fn on_load(self, req: any, resp: any) -> any {
        try {
            let (id, fqn) = self.load(LoadRequest.from_msg(req))
            resp.success = true
            resp.unique_id = id
            resp.full_node_name = fqn
        } catch e: Error {
            resp.success = false
            resp.error_message = e.message
            self.node.get_logger().error(f"failed to load component {req.plugin_name}: {e.message}")
        }
        return resp
    }

    #: `~/_container/unload_node`.
    pub fn on_unload(self, req: any, resp: any) -> any {
        resp.success = self.unload(req.unique_id)
        if not resp.success {
            resp.error_message = f"No node found with unique_id: {req.unique_id}"
        }
        return resp
    }

    #: `~/_container/list_nodes`.
    pub fn on_list(self, req: any, resp: any) -> any {
        let items = self.list()
        resp.full_node_names = items.map(|p| p[1])
        resp.unique_ids = items.map(|p| p[0])
        return resp
    }

    #: Spin the container's executor until the context shuts down.
    pub fn spin(self) -> void { self.executor.spin() }

    #: Unload every component and remove the container node.
    pub fn destroy(self) -> void {
        for id in sorted(self.loaded.keys()) { self.unload(id) }
        self.executor.remove_node(self.node)
        self.node.destroy_node()
    }
}
