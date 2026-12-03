#: Reading frozen TensorFlow graphs, against TensorFlow's own answers.
#:
#: `tools/tensorflow_fixtures.py` builds a graph per test with TensorFlow
#: 2.21, freezes each one with `convert_variables_to_constants_v2`, writes the
#: binary `GraphDef` into `tests/models/`, then runs the frozen graph and
#: records the input it ran on and the output it produced in
#: `tensorflow_cases.txt`. Both are written already permuted into `NCHW`, so
#: this test feeds and compares without reordering anything: a transposition
#: this importer gets wrong has nothing here to cancel against.
#:
#: Every extent in every fixture differs -- an 11x7 image through a 3x2 kernel,
#: a 7x4 image through a depthwise 3x2 -- because a swapped `H` and `W`, or an
#: `HWIO` filter read as `OIHW`, comes out of a square graph looking perfectly
#: plausible.
#:
#: `tools/tensorflow_hostile_fixtures.py` builds a second kind of fixture the
#: same way `tests/test_protobuf.jai`'s malformed cases are built: by hand,
#: straight against TensorFlow's own protobuf message classes rather than by
#: tracing a `tf.function`. TensorFlow's tracer would refuse half of these
#: itself -- there is no way to trace a node with too few inputs, and `Relu`
#: has no complex kernel -- so what a real graph would never produce is built
#: directly instead, the way a hand-edited or truncated model file could
#: arrive at this reader's door.
import std.gpu as gpu
import std.io as io
import std.math
from jaicv.dnn.graph import Attr, run_graph
from jaicv.dnn.tensorflow import read_net_from_tensorflow, read_net_from_tensorflow_bytes
from jaitensor import Tensor
from std.test import assert_eq, assert_true

let MODELS = "packages/jaicv/tests/models/"

#: One tensor as TensorFlow had it.
class Recorded {
    pub let shape: list[int]
    pub let values: list[float]

    pub fn init(self, shape: list[int], values: list[float]) {
        self.shape = shape
        self.values = values
    }

    pub fn upload(self) -> Tensor {
        #: TensorFlow has rank-zero tensors and the executor does not.
        let dims = if self.shape.len() == 0 { [1] } else { self.shape }
        return Tensor(dims, self.values)
    }
}

#: One frozen graph, its feed, and what TensorFlow produced from it.
class Case {
    pub let name: str
    pub var inputs: list[str]
    pub var outputs: list[str]
    pub var feeds: list[Recorded]
    pub var wants: list[Recorded]

    pub fn init(self, name: str) {
        self.name = name
        self.inputs = []
        self.outputs = []
        self.feeds = []
        self.wants = []
    }
}

fn words(line: str) -> list[str] {
    var out: list[str] = []
    for part in line.split(" ") {
        if part.len() > 0 { out.push(part) }
    }
    return out
}

fn read_recorded(parts: list[str]) -> Recorded {
    let rank = int(parts[1])
    var shape: list[int] = []
    for axis in 0..rank { shape.push(int(parts[2 + axis])) }
    let count = int(parts[2 + rank])
    var values: list[float] = []
    for index in 0..count { values.push(float(parts[3 + rank + index])) }
    return Recorded(shape, values)
}

fn load_cases() -> list[Case] {
    var cases: list[Case] = []
    var current: Case? = null
    for line in io.read_file(MODELS + "tensorflow_cases.txt").split("\n") {
        let parts = words(line)
        if parts.len() == 0 or parts[0].starts_with("#") { continue }
        if parts[0] == "graph" {
            let started = Case(parts[1])
            cases.push(started)
            current = started
            continue
        }
        let item = current
        if item is null { throw ValueError("the oracle file has a line before its first graph") }
        if parts[0] == "input" {
            item.inputs.push(parts[1])
        } elif parts[0] == "output" {
            item.outputs.push(parts[1])
        } elif parts[0] == "feed" {
            item.feeds.push(read_recorded(parts))
        } elif parts[0] == "want" {
            item.wants.push(read_recorded(parts))
        } else {
            throw ValueError(f"the oracle file has a line starting {parts[0]}")
        }
    }
    return cases
}

var _cases: list[Case] = []

fn case_named(name: str) -> Case {
    if _cases.len() == 0 { _cases = load_cases() }
    for item in _cases {
        if item.name == name { return item }
    }
    throw ValueError(f"the oracle file has no graph called {name}")
}

#: How far one graph's output is from TensorFlow's, as the largest absolute
#: difference over every output tensor.
fn disagreement(name: str) -> float {
    let item = case_named(name)
    let graph = read_net_from_tensorflow(MODELS + name + ".pb")
    defer { for (_key, weight) in graph.initializers.items() { weight.free() } }
    assert_eq(graph.inputs.len(), item.inputs.len(), f"{name} takes a different number of inputs")
    for (slot, wanted) in item.inputs.enumerate() {
        assert_eq(graph.inputs[slot], wanted, f"{name} names its input differently")
    }
    assert_eq(
        graph.outputs.len(),
        item.outputs.len(),
        f"{name} produces a different number of outputs"
    )
    var feeds: dict[str, Tensor] = {}
    for (slot, fed) in item.feeds.enumerate() { feeds[item.inputs[slot]] = fed.upload() }
    defer { for (_key, fed) in feeds.items() { fed.free() } }
    let produced = run_graph(graph, feeds)
    defer { for (_key, got) in produced.items() { got.free() } }
    var worst = 0.0
    for (slot, wanted) in item.outputs.enumerate() {
        let found = produced.get(wanted, null)
        assert_true(found is not null, f"{name} produced no output called {wanted}")
        let got: Tensor = found
        let expected = item.wants[slot]
        let dims = if expected.shape.len() == 0 { [1] } else { expected.shape }
        assert_eq(got.shape, dims, f"{name}'s output {wanted} came out the wrong shape")
        let values = got.download()
        for index in 0..values.len() {
            let apart = abs(values[index] - expected.values[index])
            if apart > worst { worst = apart }
        }
    }
    return worst
}

fn only_ending(weights: dict[str, Tensor], suffix: str) -> Tensor {
    var found: Tensor? = null
    for (key, tensor) in weights.items() {
        if key.ends_with(suffix) {
            assert_true(found is null, f"two initializers end with {suffix}")
            found = tensor
        }
    }
    if found is null { throw ValueError(f"no initializer ends with {suffix}") }
    let only: Tensor = found
    return only
}

#: The message a call threw, or `""` when it returned.
fn refusal_of(path: str) -> str {
    try {
        let graph = read_net_from_tensorflow(path)
        for (_key, weight) in graph.initializers.items() { weight.free() }
    } catch e: Error {
        return e.message
    }
    return ""
}

#: Reading from a path and reading from bytes must agree, because the second
#: is what a caller who already has the file uses.
fn test_bytes_and_path_agree() -> void {
    if not gpu.is_available() { return }
    let from_path = read_net_from_tensorflow(MODELS + "tf_mean.pb")
    defer { for (_key, weight) in from_path.initializers.items() { weight.free() } }
    let from_bytes = read_net_from_tensorflow_bytes(io.read_bytes(MODELS + "tf_mean.pb"))
    defer { for (_key, weight) in from_bytes.initializers.items() { weight.free() } }
    assert_eq(from_path.nodes.len(), from_bytes.nodes.len(), "the two readings differ in size")
    for (slot, node) in from_path.nodes.enumerate() {
        assert_eq(node.op, from_bytes.nodes[slot].op, "the two readings differ in operators")
        assert_eq(node.name, from_bytes.nodes[slot].name, "the two readings differ in names")
    }
}
