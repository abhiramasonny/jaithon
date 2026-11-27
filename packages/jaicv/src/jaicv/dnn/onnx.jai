#: Reading an ONNX model.
#:
#: An `.onnx` file is one `ModelProto` in protobuf's wire format, so the
#: reading of it belongs to `protobuf.jai` and what is left here is the schema
#: -- which field number means what -- and the translation into the `Graph`
#: the shared executor runs. That translation is unusually thin, because the
#: executor already speaks ONNX: an operator name goes straight across. Nearly
#: all of this module is the other two jobs, which are getting the weights out
#: of whichever encoding they arrived in and papering over the places where an
#: operator's meaning shifted under it between opsets.
#:
#: Every field number below was read off onnx 1.22's own descriptors rather
#: than a document; `tools/onnx_fixtures.py` prints them again.
#:
#: Three things here are load-bearing.
#:
#: A tensor's numbers arrive in one of two encodings, and the same type does
#: not use the same bytes in both. `raw_data` is fixed-width little-endian, so
#: an `int32` there is always four bytes, while `int32_data` is a packed varint
#: repeat, so the same number is one to ten. A reader that hands `raw_data` to
#: a varint decoder gets numbers rather than an error, which is the worst way
#: to be wrong, so the two routes are separate below and the raw one checks its
#: length against the dimensions before it reads a byte.
#:
#: Before opset 13 a `Softmax` did not normalise along its axis. It flattened
#: the input to two dimensions at that axis and normalised whole rows of the
#: result, which above rank two is a different answer, and its default axis was
#: 1 rather than -1. The executor implements the modern rule only, so a pre-13
#: `Softmax` is rewritten here into the four operators that spell the old rule
#: out -- `Shape`, `Flatten`, `Softmax`, `Reshape` -- rather than passed
#: through to quietly mean something else.
#:
#: `Constant` nodes are folded into initializers as the file is read. Partly
#: that saves the executor a node, but mostly it collects the weights: what a
#: file holds as a mix of initializers and constants comes back as one
#: dictionary, and a model is freed by walking it.
#:
#: Ownership: every tensor an imported graph holds is this module's doing, and
#: `free_onnx_weights` releases all of them -- the initializers and the tensor
#: an attribute may carry. Nothing else in the graph touches the GPU.
#:
#: ```
#: let graph = read_net_from_onnx("mobilenet.onnx")
#: defer { free_onnx_weights(graph) }
#: let outputs = run_graph(graph, {"input": blob})
#: ```
import std.io as io
from jaitensor import Tensor
from ..core.mat import Mat
from ..core.types import CV_32F, CV_MAKETYPE
from .blob import Net, Runnable
from .graph import Attr, Graph, GraphNode, is_implemented, mark_rank_zero
from .plan import run_best
from .protobuf import Field, as_float, field_by_number, fields_by_number, parse_message, parse_nested
from .onnx.schema import MODEL_GRAPH, MODEL_OPSET, OPSET_DOMAIN, OPSET_VERSION, GRAPH_NODE
from .onnx.schema import GRAPH_INITIALIZER, GRAPH_INPUT, GRAPH_OUTPUT, GRAPH_SPARSE_INITIALIZER
from .onnx.schema import NODE_INPUT, NODE_OUTPUT, NODE_NAME, NODE_OP_TYPE, NODE_ATTRIBUTE
from .onnx.schema import NODE_DOMAIN, ATTR_NAME, ATTR_FLOAT, ATTR_INT, ATTR_STRING, ATTR_TENSOR
from .onnx.schema import ATTR_GRAPH, ATTR_FLOATS, ATTR_INTS, ATTR_STRINGS, ATTR_TENSORS
from .onnx.schema import ATTR_GRAPHS, ATTR_KIND, ATTR_REF, ATTR_SPARSE, ATTR_SPARSES
from .onnx.schema import KIND_UNDEFINED, KIND_FLOAT, KIND_INT, KIND_STRING, KIND_TENSOR
from .onnx.schema import KIND_GRAPH, KIND_FLOATS, KIND_INTS, KIND_STRINGS, TENSOR_DIMS
from .onnx.schema import VALUE_NAME
from .onnx.schema import AXIS_SOFTMAX_OPSET
from .onnx.tensors import repeated_varints, repeated_floats, repeated_strings, optional_string
from .onnx.tensors import optional_int, ExternalFiles, MAX_ELEMENTS, read_blob, declared_shape

#: A model, once read: the graph, and the shapes its inputs and outputs were
#: declared with, which the graph itself has no room for.
pub class Model {
    pub let graph: Graph
    pub let shapes: dict[str, list[int]]

    pub fn init(self, graph: Graph, shapes: dict[str, list[int]]) {
        self.graph = graph
        self.shapes = shapes
    }
}

#: The reading in progress.
#:
#: It exists to hold the weights, so that a failure halfway through a file
#: releases the tensors already uploaded instead of stranding them on the GPU.
class Reading {
    pub var opset: int
    pub var weights: dict[str, Tensor]
    pub var nodes: list[GraphNode]
    pub var taken: dict[str, bool]
    #: The weights the file wrote as rank-zero scalars; see `Blob.scalar`.
    pub var scalars: dict[str, bool]
    #: The constants the file wrote with a zero-width dimension, which hold
    #: nothing and so are not weights; see `constant_is_empty`.
    pub var empty: dict[str, bool]
    #: Where external tensors are read from, or null for a model that came
    #: as bytes and so has no directory to look in.
    pub var files: ExternalFiles?
    var minted: int

    pub fn init(self, files: ExternalFiles? = null) {
        self.opset = 0
        self.weights = {}
        self.nodes = []
        self.taken = {}
        self.scalars = {}
        self.empty = {}
        self.files = files
        self.minted = 0
    }

    #: Every tensor read so far, released. Called only on the failing path.
    pub fn discard(self) -> void {
        for (_name, tensor) in self.weights.items() { tensor.free() }
        for node in self.nodes { free_node_tensors(node) }
    }

    #: A name no other value in the file has, for a node this module inserts.
    pub fn mint(self, stem: str) -> str {
        var candidate = stem
        while self.taken.get(candidate, false) {
            self.minted += 1
            candidate = f"{stem}_{self.minted}"
        }
        self.taken[candidate] = true
        return candidate
    }

    #: Take ownership of a tensor and give it a name the graph can read.
    pub fn adopt(self, name: str, tensor: Tensor, where: str) -> void {
        if name.len() == 0 or self.weights.get(name, null) is not null {
            tensor.free()
            if name.len() == 0 {
                throw ValueError(f"{where} has no name, so nothing could read it")
            }
            throw ValueError(f"{where} is the second weight in this file called {name}")
        }
        self.weights[name] = tensor
        self.taken[name] = true
    }

    pub fn hold(self, name: str, shape: list[int], values: list[float], where: str) -> void {
        self.adopt(name, Tensor(shape, values), where)
    }
}

#: Release every tensor a node's attributes carry.
#:
#: A node that is thrown away rather than returned is a node nothing else will
#: ever walk, so whatever it uploaded has to go here.
fn free_node_tensors(node: GraphNode) -> void {
    for (_key, attr) in node.attrs.items() {
        let held = attr.tensor
        if held is not null { held.free() }
    }
}

#: Which of `Attr`'s seven shapes an attribute is in.
#:
#: An exporter old enough to predate the `type` field leaves it out, and then
#: the only evidence is which payload field is present -- which is enough,
#: since each shape has a field number of its own, and only an empty repeat is
#: ambiguous. That one is refused rather than guessed at, because guessing
#: `ints` for what was meant as `floats` writes a field the executor never
#: reads.
fn attribute_kind(fields: list[Field], where: str) -> int {
    let declared = optional_int(fields, ATTR_KIND, KIND_UNDEFINED)
    if declared != KIND_UNDEFINED { return declared }
    if field_by_number(fields, ATTR_FLOATS) is not null { return KIND_FLOATS }
    if field_by_number(fields, ATTR_INTS) is not null { return KIND_INTS }
    if field_by_number(fields, ATTR_STRINGS) is not null { return KIND_STRINGS }
    if field_by_number(fields, ATTR_TENSORS) is not null { return KIND_GRAPH }
    if field_by_number(fields, ATTR_GRAPH) is not null { return KIND_GRAPH }
    if field_by_number(fields, ATTR_GRAPHS) is not null { return KIND_GRAPH }
    if field_by_number(fields, ATTR_SPARSE) is not null { return KIND_GRAPH }
    if field_by_number(fields, ATTR_SPARSES) is not null { return KIND_GRAPH }
    if field_by_number(fields, ATTR_TENSOR) is not null { return KIND_TENSOR }
    if field_by_number(fields, ATTR_STRING) is not null { return KIND_STRING }
    if field_by_number(fields, ATTR_INT) is not null { return KIND_INT }
    if field_by_number(fields, ATTR_FLOAT) is not null { return KIND_FLOAT }
    throw ValueError(f"{where} declares no type and carries no value, so it cannot be read")
}

#: Every attribute of one node.
#:
#: A failure partway through releases the tensors already built, because the
#: node they would have hung off is never returned.
fn read_attributes(fields: list[Field], label: str, files: ExternalFiles?) -> dict[str, Attr] {
    var attrs: dict[str, Attr] = {}
    try {
        for attribute in fields_by_number(fields, NODE_ATTRIBUTE) {
            let (key, value) = read_attribute(parse_nested(attribute), label, files)
            if key.len() == 0 { throw ValueError(f"{label} carries an attribute with no name") }
            #: A repeated name would otherwise drop the first attribute on the
            #: floor, and with it the device buffer its tensor had already
            #: uploaded -- unreachable from the graph and never freed.
            if key in attrs {
                throw ValueError(f"{label} carries two attributes named {key}")
            }
            attrs[key] = value
        }
    } catch failure: Error {
        for (_key, attr) in attrs.items() {
            let held = attr.tensor
            if held is not null { held.free() }
        }
        throw failure
    }
    return attrs
}

fn read_attribute(fields: list[Field], label: str, files: ExternalFiles?) -> tuple[str, Attr] {
    let name = optional_string(fields, ATTR_NAME)
    var where = f"an unnamed attribute of {label}"
    if name.len() > 0 { where = f"the attribute {name} of {label}" }
    if field_by_number(fields, ATTR_REF) is not null {
        throw ValueError(f"{where} refers to a function's argument, and functions are not expanded")
    }
    let kind = attribute_kind(fields, where)
    if kind == KIND_FLOAT {
        let held = field_by_number(fields, ATTR_FLOAT)
        return (name, Attr.of_float(if held is null { 0.0 } else { as_float(held) }))
    }
    if kind == KIND_INT {
        return (name, Attr.of_int(optional_int(fields, ATTR_INT, 0)))
    }
    if kind == KIND_STRING {
        return (name, Attr.of_str(optional_string(fields, ATTR_STRING)))
    }
    if kind == KIND_FLOATS {
        return (name, Attr.of_floats(repeated_floats(fields, ATTR_FLOATS, where)))
    }
    if kind == KIND_INTS {
        return (name, Attr.of_ints(repeated_varints(fields, ATTR_INTS, where)))
    }
    if kind == KIND_STRINGS {
        return (name, Attr.of_strs(repeated_strings(fields, ATTR_STRINGS)))
    }
    if kind == KIND_TENSOR {
        let held = field_by_number(fields, ATTR_TENSOR)
        if held is null { throw ValueError(f"{where} is a tensor attribute holding no tensor") }
        let blob = read_blob(held, where, files)
        return (name, Attr.of_tensor(Tensor(blob.shape, blob.values)))
    }
    throw ValueError(
        f"{where} is a subgraph or a sparse tensor, which no operator this executor runs takes"
    )
}

#: The tensor a `Constant` node stands for, in whichever of its five shapes the
#: exporter wrote it.
#:
#: For the `value` form this is the attribute's own tensor rather than a copy
#: of it, so the caller must not free that attribute afterwards.
fn constant_tensor(node: GraphNode, label: str) -> Tensor {
    let held = node.attrs.get("value", null)
    if held is not null {
        let stored = held.tensor
        if stored is null { throw ValueError(f"{label} carries a value that is not a tensor") }
        return stored
    }
    let single = node.attrs.get("value_float", null)
    if single is not null { return Tensor([1], [single.f]) }
    let whole = node.attrs.get("value_int", null)
    if whole is not null { return Tensor([1], [float(whole.i)]) }
    let many = node.attrs.get("value_floats", null)
    if many is not null {
        if many.floats.len() == 0 { throw ValueError(f"{label} holds no floats to be a constant") }
        return Tensor([many.floats.len()], many.floats)
    }
    let counts = node.attrs.get("value_ints", null)
    if counts is not null {
        if counts.ints.len() == 0 { throw ValueError(f"{label} holds no ints to be a constant") }
        return Tensor([counts.ints.len()], [float(value) for value in counts.ints])
    }
    throw ValueError(f"{label} has no value attribute, or holds it as a sparse tensor")
}

#: The four operators a pre-13 `Softmax` actually meant.
#:
#: Flatten at the axis, normalise rows of the two-dimensional result, put the
#: shape back. That is the old rule verbatim, and it is also the modern rule
#: whenever the input is already two-dimensional, so nothing is lost by
#: rewriting a file that would have been read correctly either way.
fn legacy_softmax(reading: Reading, node: GraphNode) -> list[GraphNode] {
    if node.inputs.len() != 1 or node.outputs.len() != 1 {
        throw ValueError(f"{node.label()} takes one input and gives one output, and does not here")
    }
    let source = node.inputs[0]
    let target = node.outputs[0]
    let axis = node.attrs.get("axis", null)
    let coerce = if axis is null { 1 } else { axis.i }
    let shape_name = reading.mint(f"{target}_shape")
    let flat_name = reading.mint(f"{target}_flat")
    let normalized = reading.mint(f"{target}_rows")
    #: Nodes are often anonymous in an exported file, and three more anonymous
    #: ones would name nothing in an error, so the value they produce stands in.
    var stem = node.name
    if stem.len() == 0 { stem = target }
    return [
        GraphNode("Shape", name: f"{stem}_shape", inputs: [source], outputs: [shape_name]),
        GraphNode(
            "Flatten",
            name: f"{stem}_flatten",
            inputs: [source],
            outputs: [flat_name],
            attrs: {"axis": Attr.of_int(coerce)}
        ),
        GraphNode(
            node.op,
            name: node.name,
            inputs: [flat_name],
            outputs: [normalized],
            attrs: {"axis": Attr.of_int(1)}
        ),
        GraphNode(
            "Reshape",
            name: f"{stem}_reshape",
            inputs: [normalized, shape_name],
            outputs: [target]
        ),
    ]
}

#: Whether a `Constant` stands for a rank-zero scalar: a `value` tensor with
#: no dimensions, or the `value_float` and `value_int` forms, which are
#: scalars by definition. Read off the attribute fields themselves, because
#: once a tensor is uploaded a scalar and a one-element vector look the same.
fn constant_is_scalar(fields: list[Field]) -> bool {
    for attribute in fields_by_number(fields, NODE_ATTRIBUTE) {
        let parts = parse_nested(attribute)
        let key = optional_string(parts, ATTR_NAME)
        if key == "value_float" or key == "value_int" { return true }
        if key != "value" { continue }
        let held = field_by_number(parts, ATTR_TENSOR)
        if held is null { return false }
        return field_by_number(parse_nested(held), TENSOR_DIMS) is null
    }
    return false
}

#: Whether a `Constant` holds an empty tensor -- a dimension of zero. The one
#: use exporters have for such a thing is the shape a `ConstantOfShape` is
#: given to make a scalar, which `place_node` folds; anything else that reads
#: it finds no value and says so.
fn constant_is_empty(fields: list[Field]) -> bool {
    for attribute in fields_by_number(fields, NODE_ATTRIBUTE) {
        let parts = parse_nested(attribute)
        if optional_string(parts, ATTR_NAME) != "value" { continue }
        let held = field_by_number(parts, ATTR_TENSOR)
        if held is null { return false }
        let dims = repeated_varints(parse_nested(held), TENSOR_DIMS, "a constant")
        return 0 in dims
    }
    return false
}

#: One `NodeProto`, as the nodes it becomes -- usually one, none for a
#: `Constant` that has been folded into the weights, four for a `Softmax` old
#: enough to have meant something else.
fn read_node(reading: Reading, fields: list[Field]) -> list[GraphNode] {
    let op = optional_string(fields, NODE_OP_TYPE)
    let name = optional_string(fields, NODE_NAME)
    if op.len() == 0 {
        var which = "a node in this file"
        if name.len() > 0 { which = f"the node {name}" }
        throw ValueError(f"{which} names no operator")
    }
    let inputs = repeated_strings(fields, NODE_INPUT)
    let outputs = repeated_strings(fields, NODE_OUTPUT)
    if op == "Constant" and outputs.len() == 1 and constant_is_empty(fields) {
        reading.empty[outputs[0]] = true
        return []
    }
    var node = GraphNode(op, name: name, inputs: inputs, outputs: outputs)
    let label = node.label()
    let domain = optional_string(fields, NODE_DOMAIN)
    if domain.len() > 0 and domain != "ai.onnx" {
        throw ValueError(f"{label} comes from the {domain} operator set, which is not implemented")
    }
    for (key, value) in read_attributes(fields, label, reading.files).items() {
        node.attrs[key] = value
    }
    let scalar = op == "Constant" and constant_is_scalar(fields)
    try {
        return place_node(reading, node, label, scalar)
    } catch failure: Error {
        free_node_tensors(node)
        throw failure
    }
}

#: What becomes of a node once it has been read: folded away, rewritten, or
#: kept.
#:
#: Whatever throws in here, the caller frees the node's attributes -- which is
#: why the tensor a `Constant` hands over is taken out of them first rather
#: than freed beside them. It is either in the weights or it is nowhere, and
#: never in both.
fn place_node(reading: Reading, node: GraphNode, label: str, scalar: bool) -> list[GraphNode] {
    let op = node.op
    if op == "Constant" {
        if node.outputs.len() != 1 {
            throw ValueError(
                f"{label} names {node.outputs.len()} outputs and a constant is one value"
            )
        }
        let kept = constant_tensor(node, label)
        let _moved = node.attrs.pop("value", null)
        reading.adopt(node.outputs[0], kept, label)
        free_node_tensors(node)
        if scalar { reading.scalars[node.outputs[0]] = true }
        return []
    }
    #: `ConstantOfShape` of an empty shape is a scalar, which is how the
    #: TorchScript exporter writes one: the value attribute, held as `[1]`.
    if op == "ConstantOfShape" and
        node.inputs.len() == 1 and
        reading.empty.get(node.inputs[0], false) {
        let held = node.attrs.get("value", null)
        var value = 0.0
        if held is not null and held.tensor is not null { value = held.tensor.download()[0] }
        reading.hold(node.outputs[0], [1], [value], label)
        reading.scalars[node.outputs[0]] = true
        free_node_tensors(node)
        return []
    }
    if not is_implemented(op) {
        throw ValueError(f"{label} is not an operator this executor implements")
    }
    #: Reshape took its shape as an attribute until opset 5 and as an input
    #: after it. The executor only reads the input, so the old form becomes a
    #: weight and the node grows the second input it would have had.
    if op == "Reshape" and node.inputs.len() == 1 {
        let shape = node.attrs.get("shape", null)
        if shape is not null {
            let held = reading.mint(f"{node.name}_shape")
            reading.hold(held, [shape.ints.len()], [float(value) for value in shape.ints], label)
            node.inputs.push(held)
        }
    }
    if reading.opset < AXIS_SOFTMAX_OPSET and (op == "Softmax" or op == "LogSoftmax") {
        if reading.opset == 0 {
            throw ValueError(
                f"{label} is in a file that declares no opset, and what a {op} means " +
                    "depends on whether that opset is below 13"
            )
        }
        let rewritten = legacy_softmax(reading, node)
        free_node_tensors(node)
        return rewritten
    }
    return [node]
}

#: The whole file, as a graph and the shapes it declared.
fn import_model(data: bytes, files: ExternalFiles? = null) -> Model {
    var fields: list[Field] = []
    try {
        fields = parse_message(data)
    } catch failure: ValueError {
        throw ValueError(f"this file is not a readable ONNX model: {failure.message}")
    }
    let graph_field = field_by_number(fields, MODEL_GRAPH)
    if graph_field is null {
        throw ValueError("this file is not an ONNX model: it holds no graph")
    }

    let reading = Reading(files)
    for entry in fields_by_number(fields, MODEL_OPSET) {
        let declared = parse_nested(entry)
        let domain = optional_string(declared, OPSET_DOMAIN)
        if domain.len() == 0 or domain == "ai.onnx" {
            reading.opset = optional_int(declared, OPSET_VERSION, reading.opset)
        }
    }

    try {
        return assemble(reading, parse_nested(graph_field))
    } catch failure: Error {
        reading.discard()
        throw failure
    }
}

#: Everything under a `GraphProto`, in the order that lets a name be checked
#: against what came before it.
fn assemble(reading: Reading, fields: list[Field]) -> Model {
    if field_by_number(fields, GRAPH_SPARSE_INITIALIZER) is not null {
        throw ValueError("this model has sparse initializers, which are not implemented")
    }
    for entry in fields_by_number(fields, GRAPH_INITIALIZER) {
        let blob = read_blob(entry, "the initializer", reading.files)
        reading.hold(blob.name, blob.shape, blob.values, f"the initializer {blob.name}")
        if blob.scalar { reading.scalars[blob.name] = true }
    }

    #: Every name the file uses, gathered before a node is rewritten so that an
    #: inserted name cannot collide with one further down the file.
    var node_messages: list[list[Field]] = []
    for entry in fields_by_number(fields, GRAPH_NODE) { node_messages.push(parse_nested(entry)) }
    for node in node_messages {
        for name in repeated_strings(node, NODE_INPUT) { reading.taken[name] = true }
        for name in repeated_strings(node, NODE_OUTPUT) { reading.taken[name] = true }
    }

    var shapes: dict[str, list[int]] = {}
    var inputs: list[str] = []
    for entry in fields_by_number(fields, GRAPH_INPUT) {
        let declared = parse_nested(entry)
        let name = optional_string(declared, VALUE_NAME)
        reading.taken[name] = true
        shapes[name] = declared_shape(declared)
        #: An input the file also gives a weight for is a default rather than
        #: something the caller has to supply, so it is not asked for.
        if reading.weights.get(name, null) is null { inputs.push(name) }
    }
    var outputs: list[str] = []
    for entry in fields_by_number(fields, GRAPH_OUTPUT) {
        let declared = parse_nested(entry)
        let name = optional_string(declared, VALUE_NAME)
        reading.taken[name] = true
        shapes[name] = declared_shape(declared)
        outputs.push(name)
    }
    if outputs.len() == 0 {
        throw ValueError("this model names no outputs, so there is nothing to run it for")
    }

    for message in node_messages {
        for node in read_node(reading, message) { reading.nodes.push(node) }
    }
    #: The one place a scalar's rank changes an answer: a `Gather` indexed by
    #: one drops its axis. Marked now, while the file's ranks are still known.
    mark_rank_zero(reading.nodes, reading.scalars)
    let graph = Graph(
        nodes: reading.nodes,
        inputs: inputs,
        outputs: outputs,
        initializers: reading.weights
    )
    #: Ordering the graph now turns a file whose names do not join up into an
    #: error at the point it was read, rather than at the first forward pass.
    let _order = graph.topological()
    return Model(graph, shapes)
}

#: Every tensor an imported graph holds, released.
#:
#: A `Graph` is otherwise plain data, so this is what a program that loads more
#: than one model needs. A tensor that has already been freed ignores being
#: freed again, so calling this twice is harmless -- but running the graph
#: after it is not.
pub fn free_onnx_weights(graph: Graph) -> void {
    for (_name, tensor) in graph.initializers.items() { tensor.free() }
    for node in graph.nodes { free_node_tensors(node) }
}

#: The graph in an ONNX model already in memory.
pub fn read_net_from_onnx_bytes(data: bytes) -> Graph { return import_model(data).graph }

#: The graph in an ONNX model on disk.
#:
#: Raises `ValueError` for a file that is not an ONNX model, for one truncated
#: partway, for a weight this reader cannot decode, and for an operator the
#: executor does not implement -- naming the node in the last case, so that a
#: model can be turned away before a forward pass rather than during one.
pub fn read_net_from_onnx(path: str) -> Graph { return import_from(path).graph }

#: The directory a model's external data is looked for in: the model's own.
fn directory_of(path: str) -> str {
    let cut = path.rfind("/")
    if cut < 0 { return "" }
    if cut == 0 { return "/" }
    return path[0:cut]
}

#: A model read from its path, which is what lets it follow its external
#: data -- `.onnx.data` beside the model is how every torch export from 2.9 on
#: is written by default, and the only way a model past 2 GB can be.
fn import_from(path: str) -> Model {
    return import_model(io.read_bytes(path), ExternalFiles(directory_of(path)))
}

#: The model in an ONNX file: the graph, and the shapes it declared for its
#: inputs and outputs.
#:
#: `read_net_from_onnx` throws the shapes away, which is fine until a caller
#: has to know them before it can feed the graph anything -- a detector cannot
#: letterbox to the network's input size without being told what that is, and
#: hardcoding it is how a reader ends up only ever working with one model. A
#: dimension the file left symbolic reads as `-1`.
pub fn read_onnx_model(path: str) -> Model { return import_from(path) }

#: A network behind `Runnable`, so an ONNX file can stand where OpenCV's
#: detector code puts a `dnn::Net`.
#:
#: One blob goes in and one comes out, which is what that interface is: a model
#: with more than one input or more than one output is refused here and wants
#: `run_graph`, where every name can be given a tensor of its own.
pub class OnnxNet: Runnable {
    #: The imported graph. Free it with `free_onnx_weights` when done.
    pub let graph: Graph
    #: The name the model gives its input, and the shape it declared for it,
    #: with `-1` for a dimension the file left symbolic.
    pub let input_name: str
    pub let input_shape: list[int]
    pub let output_name: str

    pub fn init(self, model: Model) {
        let graph = model.graph
        if graph.inputs.len() != 1 {
            throw ValueError(
                f"this model takes {graph.inputs.len()} inputs, and a Net feeds one blob"
            )
        }
        if graph.outputs.len() != 1 {
            throw ValueError(
                f"this model gives {graph.outputs.len()} outputs, and a Net returns one blob"
            )
        }
        self.graph = graph
        self.input_name = graph.inputs[0]
        self.input_shape = model.shapes.get(self.input_name, [])
        self.output_name = graph.outputs[0]
    }

    #: Run one blob through and return what comes out.
    #:
    #: The blob arrives as the two-dimensional `Mat` `blob_from_image` builds,
    #: which has lost the shape it stands for, so the declared input shape is
    #: what puts it back. A symbolic dimension -- the batch, usually -- is
    #: worked out from how many values actually arrived.
    #:
    #: What comes back is flattened the same way round: the output's first
    #: dimension is the rows and everything after it the columns, so an
    #: `N x C` result is itself and an `N x C x H x W` one is `N` rows of the
    #: rest.
    pub fn run(self, blob: Mat) -> Mat {
        if blob.channels() != 1 {
            throw ValueError(
                f"a blob is one channel and this one has {blob.channels()}; " +
                    "blob_from_image is what lays an image out planar"
            )
        }
        #: The blob is already on the device, so the tensor shares its
        #: storage where it can rather than making a round trip through the
        #: host to say so. A blob that is a view of something larger is copied,
        #: since a tensor wants the whole of what it is given.
        let count = blob.rows * blob.cols
        let fed = if blob.is_continuous() {
            Tensor(self.resolved_shape(count), storage: blob.buffer().view(blob.offset, count))
        } else {
            let values = blob.values()
            Tensor(self.resolved_shape(values.len()), values)
        }
        defer { fed.free() }
        #: `run_best` interprets the first call and compiles the model after,
        #: which is most of the speed for anything run more than once.
        let produced = run_best(self.graph, {self.input_name: fed})
        defer {
            for (_name, tensor) in produced.items() { tensor.free() }
        }
        let output = produced[self.output_name]
        let flat = output.download()
        let rows = output.shape[0]
        return Mat.from_list(rows, flat.len() // rows, CV_MAKETYPE(CV_32F, 1), flat)
    }

    fn resolved_shape(self, count: int) -> list[int] {
        if self.input_shape.len() == 0 {
            throw ValueError(
                f"this model declares no shape for {self.input_name}, so a flat blob " +
                    "cannot be laid out for it"
            )
        }
        var shape = [dimension for dimension in self.input_shape]
        var known = 1
        var symbolic = -1
        for (axis, dimension) in shape.enumerate() {
            if dimension > 0 {
                #: Bounded the same way the initializer shapes are; see
                #: `element_count`. This product is also file-controlled.
                if known > MAX_ELEMENTS // dimension {
                    throw ValueError(
                        f"{self.input_name} is declared {self.input_shape}, which is more elements than a tensor can hold"
                    )
                }
                known *= dimension
                continue
            }
            if dimension == 0 {
                throw ValueError(
                    f"{self.input_name} is declared {self.input_shape}, which is empty"
                )
            }
            if symbolic >= 0 {
                throw ValueError(
                    f"{self.input_name} is declared {self.input_shape}, which leaves more " +
                        "than one dimension for the blob to settle"
                )
            }
            symbolic = axis
        }
        if symbolic < 0 {
            if count != known {
                throw ValueError(f"{self.input_name} is {self.input_shape} and {count} values came")
            }
            return shape
        }
        if known == 0 or count % known != 0 {
            throw ValueError(
                f"{count} values do not divide into {self.input_shape} for {self.input_name}"
            )
        }
        shape[symbolic] = count // known
        return shape
    }
}

#: An ONNX model on disk, behind `Runnable`.
#:
#: Hold on to this rather than the `Net` around it if the weights have to be
#: freed: a `Net` has nowhere to keep a destructor, and this is what knows
#: which graph to hand `free_onnx_weights`.
pub fn read_onnx_engine(path: str) -> OnnxNet {
    return OnnxNet(import_from(path))
}

#: An ONNX model on disk, as the `Net` OpenCV's `readNetFromONNX` returns.
pub fn read_net_from_onnx_as_net(path: str) -> Net { return Net(read_onnx_engine(path)) }
