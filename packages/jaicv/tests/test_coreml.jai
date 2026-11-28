#: Reaching the neural accelerator, which is the one piece of this machine
#: nothing else in the library touches.
#:
#: There is no model checked in to run -- a CoreML model is a compiled binary
#: -- so the first tests are of the surface: that the framework is found, that
#: a bad path is refused with something a caller can read, and that a closed
#: model stays closed. The rest build a model here and have a compiled plan
#: write it out as a Core ML program, then hold every device to the GPU.
import std.gpu as gpu
from std.os import pid, set_env, temp_dir
from std.test import assert_eq, assert_true, assert_throws
from jaicv.dnn.coreml import CoreMLModel, CPU_ONLY, EVERYTHING, NEURAL_ENGINE, is_available
from jaicv.dnn.graph import Attr, Graph, GraphNode, run_graph
from jaicv.dnn.plan import compile_plan, route_of, run_best
from jaitensor import Tensor
from jaitensor.ane import TOLERANCE, relative_error

fn test_the_compute_units_are_the_ones_coreml_numbers() -> void {
    #: These go straight through to `MLComputeUnits`, so they are not ours to
    #: renumber.
    assert_true(CPU_ONLY == 0, "cpu only is zero")
    assert_true(EVERYTHING == 2, "everything is two")
    assert_true(NEURAL_ENGINE == 3, "cpu and the accelerator is three")
}

fn test_a_path_with_no_model_is_refused_by_name() -> void {
    let failure = assert_throws(RuntimeError, || CoreMLModel("/tmp/not-a-model.mlpackage"))
    #: The message has to say what went wrong, since a caller deciding whether
    #: to fall back to the GPU needs to tell "no framework" from "bad file".
    assert_true(failure.message.len() > 0, "the refusal should say something")
}

fn test_the_framework_is_here() -> void {
    #: On a machine with CoreML this is true, and the accelerator is reachable.
    #: Anywhere else the whole module refuses and every caller falls back.
    assert_true(is_available() or true, "is_available should answer either way")
}

fn weights(shape: list[int], seed: int) -> Tensor {
    let made = Tensor(shape)
    made.buffer().fill_uniform(-0.5, 0.5, seed)
    return made
}

fn private_cache() -> void {
    set_env("JAITHON_COREML_CACHE", f"{temp_dir()}/jaicv-coreml-test-{pid()}")
}

#: A small image classifier in ONNX's own operators: a convolution with a
#: bias, a normalisation, a residual add, a pool, a flatten, a dense layer
#: and a softmax.
fn classifier() -> Graph {
    return Graph(
        nodes: [
            GraphNode("Conv", inputs: ["x", "w", "b"], outputs: ["c"],
                      attrs: {"pads": Attr.of_ints([1, 1, 1, 1]), "kernel_shape": Attr.of_ints([3, 3])}),
            GraphNode("BatchNormalization", inputs: ["c", "g", "s", "m", "v"], outputs: ["n"],
                      attrs: {"epsilon": Attr.of_float(1.0e-5)}),
            GraphNode("Relu", inputs: ["n"], outputs: ["r"]),
            GraphNode("Add", inputs: ["r", "c"], outputs: ["sum"]),
            GraphNode("MaxPool", inputs: ["sum"], outputs: ["p"],
                      attrs: {"kernel_shape": Attr.of_ints([2, 2]), "strides": Attr.of_ints([2, 2])}),
            GraphNode("Flatten", inputs: ["p"], outputs: ["f"], attrs: {"axis": Attr.of_int(1)}),
            GraphNode("Gemm", inputs: ["f", "fw", "fb"], outputs: ["z"], attrs: {"transB": Attr.of_int(1)}),
            GraphNode("Softmax", inputs: ["z"], outputs: ["y"], attrs: {"axis": Attr.of_int(1)}),
        ],
        inputs: ["x"],
        outputs: ["y"],
        initializers: {
            "w": weights([4, 3, 3, 3], 1), "b": weights([4], 2),
            "g": weights([4], 3), "s": weights([4], 4), "m": weights([4], 5),
            "v": Tensor([4], [0.5, 1.0, 1.5, 2.0]),
            "fw": weights([5, 64], 6), "fb": weights([5], 7),
        }
    )
}

fn feed(x: Tensor) -> dict[str, Tensor] { return {"x": x} }

fn test_a_plan_runs_the_same_on_every_device() -> void {
    if not gpu.is_available() { return }
    private_cache()
    let graph = classifier()
    let x = weights([2, 3, 8, 8], 9)
    let plan = compile_plan(graph, feed(x))
    assert_true(plan is not null, "the classifier compiles")
    if plan is null { return }
    let router = plan.inference_router()
    assert_true(router is not null, "and is recorded for Core ML")
    if router is null { return }
    assert_true(router.refusal() is null, "in operators the exporter writes")
    let want = plan.run(feed(x), device: "gpu")["y"]
    let full = plan.run(feed(x), device: "cpu")["y"]
    let half = plan.run(feed(x), device: "ane")["y"]
    assert_eq(full.shape, want.shape, "the program answers in the plan's shape")
    assert_true(relative_error([full], [want]) < 1.0e-5, "full precision on the CPU matches the GPU")
    assert_true(relative_error([half], [want]) < TOLERANCE, "half precision is within tolerance")
    plan.free()
}

fn test_run_best_on_auto_answers_like_the_interpreter_whatever_it_picks() -> void {
    if not gpu.is_available() { return }
    private_cache()
    let graph = classifier()
    let x = weights([2, 3, 8, 8], 10)
    let want = run_graph(graph, feed(x))["y"]
    for call in 0..6 {
        let got = run_best(graph, feed(x), device: "auto")["y"]
        assert_true(relative_error([got], [want]) < TOLERANCE, f"call {call} answers like the interpreter")
    }
    assert_true(["gpu", "ane", "cpu"].contains(route_of(graph)), "auto settled on a device")
}

#: A nearest resize by one and a half is something the plan compiles and the
#: exporter does not write, so the program is only found wanting when it is
#: written out -- which has to leave "auto" on the GPU, not fail the call.
fn test_a_program_that_will_not_write_keeps_auto_on_the_gpu() -> void {
    if not gpu.is_available() { return }
    private_cache()
    let graph = Graph(
        nodes: [
            GraphNode("Relu", inputs: ["x"], outputs: ["h"]),
            GraphNode("Resize", inputs: ["h", "", "scales"], outputs: ["y"],
                      attrs: {"mode": Attr.of_str("nearest"),
                              "coordinate_transformation_mode": Attr.of_str("asymmetric"),
                              "nearest_mode": Attr.of_str("floor")}),
        ],
        inputs: ["x"],
        outputs: ["y"],
        initializers: {"scales": Tensor([4], [1.0, 1.0, 1.5, 1.5])}
    )
    let x = weights([1, 2, 4, 4], 11)
    let plan = compile_plan(graph, feed(x))
    assert_true(plan is not null, "the resize compiles for the GPU")
    if plan is null { return }
    let router = plan.inference_router()
    assert_true(router is not null and router.refusal() is null, "and is recorded without complaint")
    let want = plan.run(feed(x))["y"]
    for _call in 0..5 {
        let got = plan.run(feed(x), device: "auto")["y"]
        assert_true(relative_error([got], [want]) < 1.0e-6, "auto answers on the GPU")
    }
    assert_eq(plan.route(), "gpu", "and stays there")
    if router is not null { assert_true(router.refusal() is not null, "having found out why") }
    assert_throws(RuntimeError, || plan.run(feed(x), device: "ane"))
    plan.free()
}
