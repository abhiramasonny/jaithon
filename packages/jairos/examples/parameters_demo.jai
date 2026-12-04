#: The ROS 2 parameter demos (demo_nodes parameter_blackboard, set_and_get_parameters,
#: parameter_events) in one run: a node declares typed parameters with descriptors, overrides come
#: from parameters.yaml and `-p`, a remote node changes them through the parameter services, and a
#: ParameterEventHandler reports each change.
#:     ./jaithon run packages/jairos/examples/parameters_demo.jai [-- --ros-args -p controller:mode:=safe]
import jairos as ros
from jairos import Node, Parameter, ParameterDescriptor, SetParametersResult, SingleThreadedExecutor
from jairos import SyncParametersClient, ParameterEventHandler, InvalidParameterTypeError
from std.os import argv
from std.io import Path

let here = Path(argv()[0]).parent().text
ros.init(args: argv() + ["--ros-args", "--params-file", here + "/parameters.yaml"])
let controller = Node("controller", namespace: "demo")
let gain = controller.declare_parameter(
    "gain",
    0.5,
    ParameterDescriptor(description: "proportional gain", range: (0.0, 10.0), step: 0.5)
)
let max_speed = controller.param("limits.max_speed", 1.0, desc: "m/s", range: (0.0, 3.0))
controller.declare_parameter("limits.max_turn", 0.5)
controller.declare_parameter("frames", ["base_link"])
controller.declare_parameter(
    "mode",
    "normal",
    ParameterDescriptor(additional_constraints: "one of normal, fast, safe")
)
controller.declare_parameter("robot_id", 7, ParameterDescriptor(read_only: true))
controller.add_on_set_parameters_callback(fn(ps: list[Parameter]) -> SetParametersResult {
    for p in ps {
        if p.name == "mode" and not ["normal", "fast", "safe"].contains(p.value) {
            return SetParametersResult(false, f"mode must be normal, fast or safe, not {p.value}")
        }
    }
    return SetParametersResult(true)
})
let log = controller.get_logger()
log.info(f"gain = {gain.value} (the file says 2; it became a double because gain is a double)")
log.info(f"limits.max_speed = {max_speed}, mode = {controller.get_parameter("mode").value}")
try {
    controller.declare_parameter(
        "frames_count",
        2.5,
        ParameterDescriptor(type_: ros.ParameterType.INTEGER)
    )
} catch e: InvalidParameterTypeError {
    log.info(f"typed error: {e.message}")
}

let tuner = Node("tuner", namespace: "demo")
let handler = ParameterEventHandler(tuner)
handler.add_parameter_callback(
    "gain",
    |p| log.info(f"event: gain is now {p.value}"),
    node_name: "controller"
)
let ex = SingleThreadedExecutor()
ex.add_node(controller)
ex.add_node(tuner)
let remote = SyncParametersClient(tuner, "controller")
remote.wait_for_service(2.0)
log.info(f"listed: {remote.list_parameters([], 0).names}")
for r in remote.set_parameters(
    [
        Parameter("gain", 3.5),
        Parameter("gain", 3.3),
        Parameter("mode", "turbo"),
        Parameter("robot_id", 8),
    ]
) {
    log.info(f"set: successful={r.successful} {r.reason}")
}
log.info(
    f"atomic: {remote.set_parameters_atomically([Parameter("gain", 4.0), Parameter("mode", "safe")]).successful}"
)
ex.spin_all()
log.info("dump:\n" + controller.dump_parameters())
ros.shutdown()
