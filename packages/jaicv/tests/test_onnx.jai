#: Reading ONNX models, against the runtimes that wrote them.
#:
#: `tools/onnx_fixtures.py` exports five small networks out of torch, runs each
#: one, and writes what came back into `tests/models/onnx_cases.txt`. Nothing
#: here reads the specification and decides what a `Conv` ought to do: the
#: numbers being compared against are torch's own, so an importer that mislays
#: a transposed weight or a bias fails whatever the specification says.
#:
#: The three fixtures torch cannot write are built with `onnx.helper` instead.
#: One holds an initializer of every data type the importer decodes, in both
#: encodings, which is checked exactly -- decoding bytes is not arithmetic and
#: a decoder that is close is a decoder that is wrong. One is an opset-11
#: `Softmax` over a rank-4 input, where the pre-13 rule gives a different
#: answer from the modern one and onnxruntime says which; that case is the
#: whole reason the importer rewrites those nodes rather than passing them on.
#: The last few hold nothing runnable at all and exist to be refused.
#:
#: The fixtures are checked in, so this needs neither torch, onnx, nor
#: onnxruntime installed.
import std.gpu as gpu
import std.io as io
import std.math
from jaicv.core.types import CV_32F, CV_MAKETYPE
from jaicv.core.mat import Mat
from jaicv.dnn.graph import run_graph
from jaicv.dnn.onnx import free_onnx_weights, read_net_from_onnx, read_net_from_onnx_as_net, read_net_from_onnx_bytes, read_onnx_engine, read_onnx_model
from jaitensor import Tensor
from std.test import assert_contains, assert_eq, assert_throws, assert_true

let MODELS = "packages/jaicv/tests/models/"

#: One tensor the reference recorded: `<kind> <name> <rank> <dims...> <values...>`.
class Recorded {
    pub let name: str
    pub let shape: list[int]
    pub let values: list[float]

    pub fn init(self, name: str, shape: list[int], values: list[float]) {
        self.name = name
        self.shape = shape
        self.values = values
    }

    pub fn upload(self) -> Tensor { return Tensor(self.shape, self.values) }
}

#: One model, its input, what the reference produced, and any weight whose
#: decoding is being checked without running anything.
class Case {
    pub let file: str
    pub var feeds: list[Recorded]
    pub var wants: list[Recorded]
    pub var weights: list[Recorded]

    pub fn init(self, file: str) {
        self.file = file
        self.feeds = []
        self.wants = []
        self.weights = []
    }

    pub fn path(self) -> str { return MODELS + self.file }
}

#: A recorded value. The three that have no digits are written as words,
#: because a float that cannot be printed cannot be read back either.
fn number(text: str) -> float {
    if text == "nan" { return math.NAN }
    if text == "inf" { return math.INF }
    if text == "-inf" { return -math.INF }
    return float(text)
}

fn read_recorded(fields: list[str], start: int) -> Recorded {
    let rank = int(fields[start + 1])
    var shape: list[int] = []
    for index in 0..rank { shape.push(int(fields[start + 2 + index])) }
    var values: list[float] = []
    for index in start + 2 + rank..fields.len() {
        if fields[index].len() == 0 { continue }
        values.push(number(fields[index]))
    }
    return Recorded(fields[start], shape, values)
}

fn load_cases() -> dict[str, Case] {
    var cases: dict[str, Case] = {}
    var current: Case? = null
    for line in io.read_file(MODELS + "onnx_cases.txt").split("\n") {
        if line.len() == 0 or line[0] == "#" { continue }
        let fields = line.split(" ")
        if fields[0] == "model" {
            let started = Case(fields[1])
            cases[fields[1]] = started
            current = started
            continue
        }
        let item = current
        if item is null { throw ValueError("the case file has a line before its first model") }
        let recorded = read_recorded(fields, 1)
        if fields[0] == "feed" {
            item.feeds.push(recorded)
        } elif fields[0] == "want" {
            item.wants.push(recorded)
        } elif fields[0] == "init" {
            item.weights.push(recorded)
        } else {
            throw ValueError(f"the case file has a line starting {fields[0]}")
        }
    }
    return cases
}

var _cases: dict[str, Case] = {}

fn case_for(file: str) -> Case {
    if _cases.len() == 0 { _cases = load_cases() }
    let found = _cases.get(file, null)
    if found is null { throw ValueError(f"the case file has nothing for {file}") }
    return found
}

#: How far one value is from the reference, scaled so that anything above one
#: is judged relatively and anything below it absolutely.
#:
#: The infinities and the NaN are compared as themselves rather than
#: subtracted, since a difference of two infinities is a NaN and would pass
#: every threshold there is.
fn difference(got: float, want: float) -> float {
    if want != want { return if got != got { 0.0 } else { 1.0 } }
    if got != got { return 1.0 }
    if want == math.INF or want == -math.INF { return if got == want { 0.0 } else { 1.0 } }
    if got == math.INF or got == -math.INF { return 1.0 }
    return abs(got - want) / max(1.0, abs(want))
}

fn compare(got: list[float], want: Recorded, what: str) -> float {
    assert_eq(got.len(), want.values.len(), f"{what} has the wrong number of values")
    var worst = 0.0
    for (index, value) in got.enumerate() {
        let gap = difference(value, want.values[index])
        if gap > worst { worst = gap }
    }
    return worst
}

#: Import one model, run it on what the reference was given, and return the
#: worst difference from what the reference produced.
fn worst_difference(file: str) -> float {
    let item = case_for(file)
    let graph = read_net_from_onnx(item.path())
    defer { free_onnx_weights(graph) }
    assert_eq(graph.inputs.len(), item.feeds.len(), f"{file} does not take one feed per input")
    var feeds: dict[str, Tensor] = {}
    for (index, name) in graph.inputs.enumerate() { feeds[name] = item.feeds[index].upload() }
    defer {
        for (_name, tensor) in feeds.items() { tensor.free() }
    }
    let produced = run_graph(graph, feeds)
    defer {
        for (_name, tensor) in produced.items() { tensor.free() }
    }
    var worst = 0.0
    for (index, name) in graph.outputs.enumerate() {
        let want = item.wants[index]
        let output = produced[name]
        assert_eq(output.shape, want.shape, f"{file} output {name} has the wrong shape")
        let gap = compare(output.download(), want, f"{file} output {name}")
        if gap > worst { worst = gap }
    }
    return worst
}

fn check(file: str, tolerance: float) -> void {
    let worst = worst_difference(file)
    assert_true(worst <= tolerance, f"{file} is off the reference by {worst}")
}

#: The declared shapes, which `read_net_from_onnx` drops on the floor.
#:
#: A caller that has to size its input before it can feed the graph -- letterbox
#: to the right square, decode the right number of rows -- needs these, and the
#: alternative is hardcoding one model's numbers and silently working with only
#: that model. `examples/yolo_detect` reads its input size and class count this
#: way.
fn test_a_model_carries_the_shapes_it_declared() -> void {
    if not gpu.is_available() { return }
    let item = case_for("onnx_mlp.onnx")
    let model = read_onnx_model(item.path())
    defer { free_onnx_weights(model.graph) }

    assert_true(model.graph.inputs.len() > 0, "the model declares an input")
    assert_true(model.graph.outputs.len() > 0, "the model declares an output")

    let declared = model.shapes.get(model.graph.inputs[0], [])
    assert_true(declared.len() > 0, "the input shape should have been kept")
    for dimension in declared {
        assert_true(dimension != 0, "no declared dimension is zero")
    }
    #: The graph still runs, so keeping the shapes has not changed the reading.
    check("onnx_mlp.onnx", 1e-6)
}

#: A model handed over as bytes has no directory to look beside.
fn test_a_sidecar_from_bytes_is_refused() -> void {
    let data = io.read_bytes(MODELS + "onnx_external.onnx")
    let error = assert_throws(ValueError, || read_net_from_onnx_bytes(data))
    assert_contains(error.message, "onnx_external.onnx.data")
    assert_contains(error.message, "read it from its path")
}

#: The `Net` an OpenCV detector would be holding, fed the blob layout
#: `blob_from_image` produces: `N * C` rows of `H * W`.
fn test_the_net_wrapper_runs_the_cnn() -> void {
    if not gpu.is_available() { return }
    let item = case_for("onnx_cnn.onnx")
    let feed = item.feeds[0]
    let net = read_net_from_onnx_as_net(item.path())
    assert_true(not net.empty(), "a Net around a model is not empty")
    let blob = Mat.from_list(
        feed.shape[0] * feed.shape[1],
        feed.shape[2] * feed.shape[3],
        CV_MAKETYPE(CV_32F, 1),
        feed.values
    )
    net.set_input(blob)
    let output = net.forward()
    let want = item.wants[0]
    assert_eq([output.rows, output.cols], want.shape, "the output blob is the wrong shape")
    let worst = compare(output.values(), want, "the Net's output")
    assert_true(worst <= 1e-6, f"the Net is off torch by {worst}")
}

#: The engine behind that `Net`, which is what a caller holds when the weights
#: have to be freed again.
fn test_the_engine_reports_the_declared_shape() -> void {
    if not gpu.is_available() { return }
    let engine = read_onnx_engine(MODELS + "onnx_cnn.onnx")
    defer { free_onnx_weights(engine.graph) }
    assert_eq(engine.input_name, "input")
    assert_eq(engine.input_shape, [1, 1, 8, 8])
    assert_eq(engine.output_name, "output")
}
