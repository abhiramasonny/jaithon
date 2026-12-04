#: The parameter demos of ROS 2's `demo_nodes_cpp`, as components. Demos that are a `main()` in
#: ROS do their work in the constructor and shut the context down, as the ROS components do.
import jairos as ros
from jairos import Node, Parameter, ParameterDescriptor, SetParametersResult, ParameterType
from jairos import ParameterEventHandler
from jairos import AsyncParametersClient, SyncParametersClient, Future
from jairos.component import register_component
from std.io import stdout

#: demo_nodes_cpp `even_parameters_node`: accepts only even integers (and deletions).
pub class EvenParameterNode extends Node {
    pub fn init(self) {
        super.init("even_parameters_node", allow_undeclared_parameters: true)
        let log = self.get_logger()
        log.info("This example node shows a parameter callback that rejects")
        log.info("all parameter updates except for those that set an even integer.")
        log.info("Try running 'ros2 param set /even_parameters_node myint 2' to")
        log.info("successfully set a parameter.")
        self.add_on_set_parameters_callback(self.on_set)
    }

    #: Validate one batch.
    pub fn on_set(self, parameters: list[Parameter]) -> SetParametersResult {
        var ok = true
        var reason = ""
        let log = self.get_logger()
        for p in parameters {
            if p.type_ == ParameterType.NOT_SET {
                log.info(f"parameter '{p.name}' deleted successfully")
            } elif p.type_ == ParameterType.INTEGER {
                let v: int = p.value
                if v % 2 != 0 {
                    log.info(
                        f"Requested value '{v}' for parameter '{p.name}' is not an even number: rejecting change..."
                    )
                    reason = "only even integers can be set"
                    ok = false
                } else {
                    log.info(f"parameter '{p.name}' has changed and is now: {p.value_to_string()}")
                }
            } else {
                log.info(
                    f"only integer parameters can be set\nrequested value for parameter '{p.name}' is not an even number, rejecting change..."
                )
                reason = "only integer parameters can be set"
                ok = false
            }
        }
        return SetParametersResult(ok, reason)
    }
}

fn _declare_list_params(node: Node) -> void {
    node.declare_parameter("foo", 0)
    node.declare_parameter("bar", "")
    node.declare_parameter("baz", 0.0)
    node.declare_parameter("foo.first", 0)
    node.declare_parameter("foo.second", 0)
    node.declare_parameter("foobar", false)
}

fn _list_values() -> list[Parameter] {
    return [
        Parameter("foo", 2),
        Parameter("bar", "hello"),
        Parameter("baz", 1.45),
        Parameter("foo.first", 8),
        Parameter("foo.second", 42),
        Parameter("foobar", true),
    ]
}

fn _wait_for_services(node: Node, client: any) -> void {
    while not client.wait_for_service(1.0) {
        node.get_logger().info("service not available, waiting again...")
    }
}

fn _listing(result: any) -> str {
    var text = "\nParameter names:"
    for name in result.names { text += f"\n {name}" }
    text += "\nParameter prefixes:"
    for prefix in result.prefixes { text += f"\n {prefix}" }
    return text
}

#: demo_nodes_cpp `list_parameters`: sets six parameters on itself and lists two prefixes.
pub class ListParameters extends Node {
    pub fn init(self) {
        super.init("list_parameters")
        _declare_list_params(self)
        let client = SyncParametersClient(self)
        _wait_for_services(self, client)
        self.get_logger().info("Setting parameters...")
        client.set_parameters(_list_values())
        self.get_logger().info("Listing parameters...")
        self.get_logger().info(_listing(client.list_parameters(["foo", "bar"], 10)))
        self.context.shutdown("list_parameters is done")
    }
}

#: demo_nodes_cpp `list_parameters_async`: the same through the asynchronous client.
pub class ListParametersAsync extends Node {
    pub fn init(self) {
        super.init("list_parameters_async")
        _declare_list_params(self)
        let client = AsyncParametersClient(self)
        _wait_for_services(self, client)
        self.get_logger().info("Setting parameters...")
        ros.spin_until_future_complete(self, client.set_parameters(_list_values()))
        self.get_logger().info("Listing parameters...")
        let listed = client.list_parameters(["foo", "bar"], 10)
        if not ros.spin_until_future_complete(self, listed) {
            self.get_logger().error("service call failed, exiting tutorial.")
        } else {
            self.get_logger().info(_listing(listed.result()))
        }
        self.context.shutdown("list_parameters_async is done")
    }
}

fn _declare_set_get(node: Node) -> void {
    node.declare_parameter("foo", 0)
    node.declare_parameter("bar", "")
    node.declare_parameter("baz", 0.0)
    node.declare_parameter("foobar", false)
    node.declare_parameter("foobarbaz", [], ParameterDescriptor(type_: ParameterType.BOOL_ARRAY))
    node.declare_parameter("toto", bytes([]))
}

fn _set_get_values() -> list[Parameter] {
    return [
        Parameter("foo", 2),
        Parameter("bar", "hello"),
        Parameter("baz", 1.45),
        Parameter("foobar", true),
        Parameter("foobarbaz", [true, false]),
        Parameter("toto", bytes([255, 127])),
    ]
}

fn _report_set(node: Node, results: list[any]) -> void {
    for r in results {
        if not r.successful { node.get_logger().error(f"Failed to set parameter: {r.reason}") }
    }
}

fn _values_text(params: list[Parameter]) -> str {
    var text = ""
    for p in params {
        text += f"\nParameter name: {p.name}"
        text += f"\nParameter value ({p.get_type_name()}): {p.value_to_string()}"
    }
    return text
}

#: demo_nodes_cpp `set_and_get_parameters`.
pub class SetAndGetParameters extends Node {
    pub fn init(self) {
        super.init("set_and_get_parameters")
        _declare_set_get(self)
        let client = SyncParametersClient(self)
        _wait_for_services(self, client)
        _report_set(self, client.set_parameters(_set_get_values()))
        self.get_logger().info(
            _values_text(client.get_parameters(["foo", "baz", "foobarbaz", "toto"]))
        )
        self.context.shutdown("set_and_get_parameters is done")
    }
}

#: demo_nodes_cpp `set_and_get_parameters_async`.
pub class SetAndGetParametersAsync extends Node {
    pub fn init(self) {
        super.init("set_and_get_parameters_async")
        _declare_set_get(self)
        let client = AsyncParametersClient(self)
        _wait_for_services(self, client)
        let set = client.set_parameters(_set_get_values())
        ros.spin_until_future_complete(self, set)
        _report_set(self, set.result())
        let got = client.get_parameters(["foo", "baz", "foobarbaz", "toto"])
        ros.spin_until_future_complete(self, got)
        self.get_logger().info(_values_text(got.result()))
        self.context.shutdown("set_and_get_parameters_async is done")
    }
}

fn _event_text(event: any) -> str? {
    let fresh = event.new_parameters.filter(|p| not p.name.starts_with("qos_overrides."))
    if fresh.len() == 0 and
        event.changed_parameters.len() == 0 and
        event.deleted_parameters.len() == 0 {
        return null
    }
    var text = "\nParameter event:\n new parameters:"
    for p in fresh { text += f"\n  {p.name}" }
    text += "\n changed parameters:"
    for p in event.changed_parameters { text += f"\n  {p.name}" }
    text += "\n deleted parameters:"
    for p in event.deleted_parameters { text += f"\n  {p.name}" }
    return text + "\n"
}

#: demo_nodes_cpp `parameter_events` (and `parameter_events_async`): logs the parameter events
#: its own declarations and two batches of sets cause, then exits after ten.
pub class ParameterEvents extends Node {
    pub var seen: int
    pub var all_seen: Future
    pub var sub: any

    pub fn init(self, name: str = "parameter_events", sync: bool = true) {
        super.init(name)
        self.seen = 0
        self.all_seen = Future()
        let client = AsyncParametersClient(self)
        _wait_for_services(self, client)
        self.sub = client.on_parameter_event(self.on_event)
        self.declare_parameter("foo", 0)
        self.declare_parameter("bar", "")
        self.declare_parameter("baz", 0.0)
        self.declare_parameter("foobar", false)
        let first = [
            Parameter("foo", 2),
            Parameter("bar", "hello"),
            Parameter("baz", 1.45),
            Parameter("foobar", true),
        ]
        let second = [Parameter("foo", 3), Parameter("bar", "world")]
        if sync {
            let s = SyncParametersClient(self)
            s.set_parameters(first)
            s.set_parameters(second)
        } else {
            client.set_parameters(first)
            client.set_parameters(second)
        }
        ros.spin_until_future_complete(self, self.all_seen)
        self.context.shutdown("parameter_events is done")
    }

    #: One event from `/parameter_events`.
    pub fn on_event(self, event: any) -> void {
        let text = _event_text(event)
        if text != null {
            self.get_logger().info(text)
            self.seen += 1
        }
        if self.seen == 10 and not self.all_seen.done() { self.all_seen.set_result(true) }
    }
}

#: demo_nodes_cpp `parameter_events_async`.
pub class ParameterEventsAsync extends ParameterEvents {
    pub fn init(self) { super.init("parameter_events", false) }
}

#: demo_nodes_cpp `parameter_event_handler`: callbacks for one local and one remote parameter,
#: and for every event of this node and of `/a_namespace/*`.
pub class ParameterEventHandlerDemo extends Node {
    pub var remote: Node
    pub var handler: ParameterEventHandler
    pub var handles: list[any]

    pub fn init(self) {
        super.init("this_node")
        self.declare_parameter("an_int_param", 0)
        self.remote = Node("a_remote_node", namespace: "/a_namespace", context: self.context)
        self.remote.declare_parameter("a_string_param", "default_string_value")
        self.handler = ParameterEventHandler(self)
        self.handles = [
            self.handler.add_parameter_callback("an_int_param", self.cb1),
            self.handler.add_parameter_callback(
                "a_string_param",
                self.cb2,
                "/a_namespace/a_remote_node"
            ),
            self.handler.add_parameter_event_callback(self.cb3),
        ]
        print("This demo is monitoring for the following parameter changes:\n")
        print("\tnode: \"this_node\"")
        print("\tparameter: \"an_int_param\"")
        print("")
        print("\tnode: \"/a_namespace/a_remote_node\"")
        print("\tparameter: \"a_string_param\"")
        print("")
        print(
            "To activate the callbacks, from a separate shell/console window, execute either of the following example commands:\n"
        )
        print("\t$ ros2 param set this_node an_int_param 21")
        print(
            "\t$ ros2 param set /a_namespace/a_remote_node a_string_param \"string value to set\"\n"
        )
        stdout.flush()
    }

    #: The remote node spins in the same executor (ROS gives it a thread of its own).
    pub fn spin_driver(self, executor: any) -> bool {
        executor.add_node(self.remote)
        return false
    }

    #: `an_int_param` of this node changed.
    pub fn cb1(self, p: Parameter) -> void {
        self.get_logger().info(
            f"cb1: Received an update to parameter \"{p.name}\" of type {p.get_type_name()}: \"{p.value}\""
        )
    }

    #: `a_string_param` of the remote node changed.
    pub fn cb2(self, p: Parameter) -> void {
        self.get_logger().info(
            f"cb2: Received an update to parameter \"{p.name}\" of type: {p.get_type_name()}: \"{p.value}\""
        )
    }

    #: Any parameter event.
    pub fn cb3(self, event: any) -> void {
        let node: str = event.node
        if not (node.starts_with("/a_namespace/") or node == "/this_node") { return }
        let p = ros.get_parameter_from_event(event, "a_string_param", "/a_namespace/a_remote_node")
        if p != null {
            self.get_logger().info(
                f"cb3: Received an update to parameter \"{p.name}\" of type: {p.get_type_name()}: \"{p.value}\""
            )
        }
        for q in ros.get_parameters_from_event(event) {
            self.get_logger().info(
                f"cb3: Received an update to parameter \"{q.name}\" of type: {q.get_type_name()}: \"{q.value_to_string()}\""
            )
        }
    }
}

#: demo_nodes_cpp `set_parameters_callback`: pre-set, on-set and post-set callbacks.
pub class SetParametersCallback extends Node {
    pub var value_1: float
    pub var value_2: float

    pub fn init(self) {
        super.init("set_param_callback_node")
        self.declare_parameter("param1", 1.0)
        self.value_1 = self.get_parameter("param1").value
        self.value_2 = self.declare_parameter("param2", 2.0).value
        self.add_pre_set_parameters_callback(self.modify)
        self.add_on_set_parameters_callback(self.validate)
        self.add_post_set_parameters_callback(self.react)
        let log = self.get_logger()
        log.info("This node demonstrates the use of parameter callbacks.")
        log.info("As an example, it exhibits the following behavior:")
        log.info(" * Two parameters of type double are declared in the node: 'param1' and 'param2'")
        log.info(" * 'param1' cannot be set to a value > 5.0")
        log.info(" * 'param2' cannot be set to a value < -5.0")
        log.info(" * Each time 'param1' is set, 'param2' is automatically set to 4.0")
        log.info(
            " * Member variables 'value_1_' and 'value_2_' are updated upon change of the parameters."
        )
        log.info("To try it out set a parameter, e.g.:")
        log.info("  ros2 param set set_param_callback_node param1 10.0")
        log.info("  ros2 param set set_param_callback_node param1 3.0")
        log.info("The first command will fail.")
        log.info("The 2nd command will set 'param1' to 3.0 and 'param2' to 4.0.")
    }

    #: Setting param1 also sets param2 to 4.0.
    pub fn modify(self, parameters: list[Parameter]) -> list[Parameter] {
        var out = parameters
        for p in parameters {
            if p.name == "param1" { out = out + [Parameter("param2", 4.0)] }
        }
        return out
    }

    #: Bounds: param1 at most 5.0, param2 at least -5.0.
    pub fn validate(self, parameters: list[Parameter]) -> SetParametersResult {
        for p in parameters {
            let v: float = float(p.value)
            if p.name == "param1" and v > 5.0 {
                return SetParametersResult(false, "cannot set 'param1' > 5.0")
            }
            if p.name == "param2" and v < -5.0 {
                return SetParametersResult(false, "cannot set 'param2' < -5.0")
            }
        }
        return SetParametersResult(true)
    }

    #: Mirror the new values.
    pub fn react(self, parameters: list[Parameter]) -> void {
        for p in parameters {
            if p.name == "param1" {
                self.value_1 = float(p.value)
                self.get_logger().info(f"Member variable 'value_1_' set to: {self.value_1:.6f}.")
            }
            if p.name == "param2" {
                self.value_2 = float(p.value)
                self.get_logger().info(f"Member variable 'value_2_' set to: {self.value_2:.6f}.")
            }
        }
    }
}

#: demo_nodes_cpp `parameter_blackboard`: holds whatever parameters it is given.
pub class ParameterBlackboard extends Node {
    pub fn init(self) {
        super.init(
            "parameter_blackboard",
            allow_undeclared_parameters: true,
            automatically_declare_parameters_from_overrides: true
        )
        let n = self.list_parameters([], 0).names.len()
        self.get_logger().info(
            f"Parameter blackboard node named '{self.get_fully_qualified_name()}' ready, and serving '{n}' parameters already!"
        )
    }
}

register_component("demo_nodes_cpp::EvenParameterNode", EvenParameterNode)
register_component("demo_nodes_cpp::ListParameters", ListParameters)
register_component("demo_nodes_cpp::ListParametersAsync", ListParametersAsync)
register_component("demo_nodes_cpp::SetAndGetParameters", SetAndGetParameters)
register_component("demo_nodes_cpp::SetAndGetParametersAsync", SetAndGetParametersAsync)
register_component("demo_nodes_cpp::ParameterEvents", ParameterEvents)
register_component("demo_nodes_cpp::ParameterEventsAsync", ParameterEventsAsync)
register_component("demo_nodes_cpp::ParameterEventHandler", ParameterEventHandlerDemo)
register_component("demo_nodes_cpp::SetParametersCallback", SetParametersCallback)
register_component("demo_nodes_cpp::ParameterBlackboard", ParameterBlackboard)
