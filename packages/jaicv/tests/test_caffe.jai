#: Reading Caffe models, against torch's answers and protobuf's own bytes.
#:
#: `tools/caffe_fixtures.py` writes every fixture in `tests/models/` through
#: the real protobuf package from upstream's caffe.proto, so a `.caffemodel`
#: here is a genuine `NetParameter` and a `.prototxt` is what protobuf's text
#: printer produces. The same script records, into `caffe_cases.txt`, the feeds
#: it made up, the raw contents of every weight blob it wrote, and a forward
#: pass computed by torch in float64.
#:
#: torch is the reference because it is the only thing to hand that reproduces
#: the two details of Caffe most easily got wrong: `max_pool2d` and
#: `avg_pool2d` round up, drop the last window when it would begin inside the
#: padding, and divide an average by the window clipped to the padded image --
#: which is Caffe exactly, and is none of ONNX's settings on their own. Both
#: shapes are in `opsnet` on purpose: a pool whose last window overhangs, and
#: one that ceil alone would give an extra column.
#:
#: The weights are checked separately from the arithmetic, because the classic
#: way to import a Caffe model wrongly is to run it beautifully on the wrong
#: numbers: `bnnet` carries a BatchNorm scale factor of 7.5, another of 3, and
#: a third of 0, and the test compares the imported statistics against the raw
#: blobs divided by each.
import std.gpu as gpu
import std.io as io
from jaicv.dnn.caffe import free_caffe_weights, parse_net_text, read_net_from_caffe, read_net_from_caffe_bytes, translated_layers
from jaicv.dnn.graph import Graph, is_implemented, run_graph
from jaitensor import Tensor
from std.test import assert_contains, assert_eq, assert_near, assert_throws, assert_true

let MODELS = "packages/jaicv/tests/models/"

#: One tensor as the fixture recorded it.
class Recorded {
    pub let shape: list[int]
    pub let values: list[float]

    pub fn init(self, shape: list[int], values: list[float]) {
        self.shape = shape
        self.values = values
    }

    pub fn upload(self) -> Tensor { return Tensor(self.shape, self.values) }
}

#: One net: what to feed it, what its weights are, and what should come out.
class Case {
    pub var feeds: dict[str, Recorded]
    pub var blobs: dict[str, list[float]]
    pub var wants: dict[str, Recorded]
    pub var outputs: list[str]
    pub var order: list[str]

    pub fn init(self) {
        self.feeds = {}
        self.blobs = {}
        self.wants = {}
        self.outputs = []
        self.order = []
    }
}

fn words(line: str) -> list[str] {
    var out: list[str] = []
    for part in line.split(" ") {
        if part != "" { out.push(part) }
    }
    return out
}

fn whole(text: str) -> int { return text.to_int() ?? 0 }

fn number(text: str) -> float { return text.to_float() ?? 0.0 }

#: `<tag> <name> <rank> <dims...> <count> <values...>`.
fn read_tensor(parts: list[str]) -> Recorded {
    let rank = whole(parts[2])
    var shape: list[int] = []
    for axis in 0..rank { shape.push(whole(parts[3 + axis])) }
    let count = whole(parts[3 + rank])
    var values: list[float] = []
    for index in 0..count { values.push(number(parts[4 + rank + index])) }
    return Recorded(shape, values)
}

var _cases: dict[str, Case] = {}

fn cases() -> dict[str, Case] {
    if _cases.len() > 0 { return _cases }
    var current = Case()
    for line in io.read_file(MODELS + "caffe_cases.txt").split("\n") {
        let parts = words(line)
        if parts.len() == 0 { continue }
        if parts[0] == "net" {
            current = Case()
            _cases[parts[1]] = current
        } elif parts[0] == "feed" {
            current.feeds[parts[1]] = read_tensor(parts)
            current.order.push(parts[1])
        } elif parts[0] == "blob" {
            let count = whole(parts[3])
            var values: list[float] = []
            for index in 0..count { values.push(number(parts[4 + index])) }
            current.blobs[f"{parts[1]}#{parts[2]}"] = values
        } elif parts[0] == "want" {
            current.wants[parts[1]] = read_tensor(parts)
            current.outputs.push(parts[1])
        } else {
            throw ValueError(f"caffe_cases.txt has a line starting {parts[0]}")
        }
    }
    return _cases
}

fn case_of(name: str) -> Case {
    let found = cases().get(name, null)
    if found is null { throw ValueError(f"caffe_cases.txt has no net {name}") }
    let item: Case = found
    return item
}

fn open_net(name: str) -> Graph {
    return read_net_from_caffe(f"{MODELS}caffe_{name}.prototxt", f"{MODELS}caffe_{name}.caffemodel")
}

#: Compare against the reference, relative above one and absolute below it,
#: which is the same rule `test_dnn_graph.jai` uses.
fn agrees(actual: list[float], expected: list[float], tolerance: float, what: str) -> void {
    assert_eq(actual.len(), expected.len(), f"{what} has the wrong number of values")
    for index in 0..actual.len() {
        let want = expected[index]
        let magnitude = if want < 0.0 { -want } else { want }
        let allowed = if magnitude > 1.0 { tolerance * magnitude } else { tolerance }
        assert_near(actual[index], want, allowed, f"{what} at {index}")
    }
}

#: Run a whole net against the recorded forward pass.
fn check_forward(name: str, tolerance: float) -> void {
    let graph = open_net(name)
    let item = case_of(name)
    assert_eq(graph.inputs, item.order, f"{name} declares the wrong inputs")
    assert_eq(graph.outputs, item.outputs, f"{name} produces the wrong outputs")

    var feeds: dict[str, Tensor] = {}
    for (blob, recorded) in item.feeds.items() { feeds[blob] = recorded.upload() }
    let produced = run_graph(graph, feeds)
    for (blob, recorded) in item.wants.items() {
        let found = produced.get(blob, null)
        assert_true(found is not null, f"{name} produced nothing called {blob}")
        let tensor: Tensor = found
        assert_eq(tensor.shape, recorded.shape, f"{name} shaped {blob} wrongly")
        agrees(tensor.download(), recorded.values, tolerance, f"{name}'s {blob}")
    }
    for (_blob, tensor) in produced.items() { tensor.free() }
    for (_blob, tensor) in feeds.items() { tensor.free() }
    free_caffe_weights(graph)
}

#: The rest of the layer table, with the two awkward pooling shapes.
pub fn test_opsnet_forward() -> void {
    if not gpu.is_available() { return }
    check_forward("opsnet", 2e-6)
}

fn ops_of(graph: Graph) -> list[str] {
    var out: list[str] = []
    for node in graph.nodes { out.push(node.op) }
    return out
}

fn parse_and_build(text: str) -> Graph {
    return read_net_from_caffe_bytes(bytes(text.bytes()))
}
