#: The graph IR, its topological order, and every operator the executor runs.
#:
#: The operator cases are onnxruntime's own answers rather than a reading of
#: the ONNX specification: `tools/dnn_graph_oracle.py ops` builds a one-node
#: model for each case, runs it, and writes what came back to
#: `tests/oracle/dnn_graph_cases.txt`. The network at the bottom is torch's
#: answer instead, in `tests/oracle/dnn_graph_network.txt`, because torch is
#: what someone porting a model has in front of them. Both files are checked
#: in, so this runs with neither package installed; the script's docstring has
#: the two commands that rebuild them.
#:
#: Tolerances are relative above one and absolute below it, and are set per
#: group rather than globally -- a convolution accumulates a hundred products
#: on the GPU and will never match a CPU sum to the last bit, while `Relu`
#: should.
import std.gpu as gpu
from std.io import Path
from std.test import assert_contains, assert_eq, assert_near, assert_throws, assert_true
from jaicv.dnn.graph import Attr, Graph, GraphNode, is_implemented, mark_rank_zero, run_graph
from jaicv.dnn.plan import Plan, compile_plan, run_best
from jaitensor import Tensor

#: One tensor out of the oracle file: `<tag> <rank> <dims...> <values...>`.
class Recorded {
    pub let shape: list[int]
    pub let values: list[float]

    pub fn init(self, shape: list[int], values: list[float]) {
        self.shape = shape
        self.values = values
    }

    pub fn upload(self) -> Tensor { return Tensor(self.shape, self.values) }
}

#: One operator, its inputs, and what the reference produced. `feeds` holds
#: `null` where ONNX leaves an optional input out, because position is what
#: identifies an argument.
class Case {
    pub let op: str
    pub let name: str
    pub var feeds: list[Recorded?]
    pub var attrs: dict[str, Attr]
    pub var wants: list[Recorded]
    #: The input positions the reference fed a rank-zero scalar. They are
    #: uploaded as `[1]` like any scalar here; this is what the importer would
    #: have known from the file, and is handed to `mark_rank_zero` the same way.
    pub var scalars: list[int]

    pub fn init(self, op: str, name: str) {
        self.op = op
        self.name = name
        self.feeds = []
        self.attrs = {}
        self.wants = []
        self.scalars = []
    }

    #: This case's one node, under the names a test graph gives its inputs.
    pub fn node(self, names: list[str], outs: list[str]) -> GraphNode {
        let built = GraphNode(
            self.op,
            name: self.name,
            inputs: names,
            outputs: outs,
            attrs: self.attrs
        )
        var scalar_names: dict[str, bool] = {}
        for slot in self.scalars { scalar_names[names[slot]] = true }
        mark_rank_zero([built], scalar_names)
        return built
    }
}

fn read_tensor(fields: list[str], start: int) -> Recorded {
    let rank = int(fields[start])
    var shape: list[int] = []
    for index in 0..rank { shape.push(int(fields[start + 1 + index])) }
    var values: list[float] = []
    for index in start + 1 + rank..fields.len() {
        if fields[index].len() == 0 { continue }
        values.push(float(fields[index]))
    }
    return Recorded(shape, values)
}

fn read_attr(item: Case, fields: list[str]) -> void {
    let key = fields[1]
    let kind = fields[2]
    if kind == "int" {
        item.attrs[key] = Attr.of_int(int(fields[3]))
        return
    }
    if kind == "float" {
        item.attrs[key] = Attr.of_float(float(fields[3]))
        return
    }
    if kind == "str" {
        item.attrs[key] = Attr.of_str(fields[3])
        return
    }
    if kind == "ints" {
        var values: list[int] = []
        for index in 3..fields.len() { values.push(int(fields[index])) }
        item.attrs[key] = Attr.of_ints(values)
        return
    }
    if kind == "floats" {
        var values: list[float] = []
        for index in 3..fields.len() { values.push(float(fields[index])) }
        item.attrs[key] = Attr.of_floats(values)
        return
    }
    if kind == "tensor" {
        item.attrs[key] = Attr.of_tensor(read_tensor(fields, 3).upload())
        return
    }
    throw ValueError(f"the oracle file has an attribute of kind {kind}")
}

fn load_cases(path: Path) -> dict[str, list[Case]] {
    if not path.exists() { throw ValueError(f"the oracle file {path} is missing") }
    var groups: dict[str, list[Case]] = {}
    var group = "ungrouped"
    var current: Case? = null
    for line in path.read_text().split("\n") {
        if line.len() == 0 or line[0] == "#" { continue }
        let fields = line.split(" ")
        if fields[0] == "group" {
            group = fields[1]
            continue
        }
        if fields[0] == "case" {
            let started = Case(fields[1], fields[2])
            current = started
            if groups.get(group, null) is null { groups[group] = [] }
            groups[group].push(started)
            continue
        }
        let item = current
        if item is null { throw ValueError("the oracle file has a line before its first case") }
        if fields[0] == "attr" {
            read_attr(item, fields)
        } elif fields[0] == "in" {
            item.feeds.push(if fields[1] == "null" { null } else { read_tensor(fields, 1) })
        } elif fields[0] == "out" {
            item.wants.push(read_tensor(fields, 1))
        } elif fields[0] == "scalar" {
            item.scalars.push(int(fields[1]))
        } else {
            throw ValueError(f"the oracle file has a line starting {fields[0]}")
        }
    }
    return groups
}

var _cases: dict[str, list[Case]] = {}

fn cases_in(group: str) -> list[Case] {
    if _cases.len() == 0 {
        _cases = load_cases(Path("packages/jaicv/tests/oracle/dnn_graph_cases.txt"))
    }
    let found = _cases.get(group, null)
    if found is null { throw ValueError(f"the oracle file has no {group} group") }
    return found
}

#: The larger of two differences, with NaN the largest of all. A plain `>`
#: is false against NaN, so an operator that came back NaN used to leave the
#: worst at zero and pass.
fn widen(worst: float, gap: float) -> float {
    if gap != gap { return 1.0e30 }
    return if gap > worst { gap } else { worst }
}

#: Run one case as a one-node graph and return the worst difference from the
#: reference, scaled so a value of ten gets ten times the slack of a value of
#: one and anything under one is judged absolutely.
fn worst_difference(item: Case) -> float {
    var names: list[str] = []
    var declared: list[str] = []
    var feeds: dict[str, Tensor] = {}
    for (index, feed) in item.feeds.enumerate() {
        if feed is null {
            #: An omitted optional input keeps its position and gets no name.
            names.push("")
            continue
        }
        let name = f"in{index}"
        names.push(name)
        declared.push(name)
        feeds[name] = feed.upload()
    }
    var outs: list[str] = []
    for slot in 0..item.wants.len() { outs.push(f"out{slot}") }
    let graph = Graph(nodes: [item.node(names, outs)], inputs: declared, outputs: outs)
    let produced = run_graph(graph, feeds)
    var worst = 0.0
    for (slot, want) in item.wants.enumerate() {
        let got = produced[outs[slot]]
        assert_eq(got.shape, want.shape, f"{item.name} output {slot} has the wrong shape")
        let values = got.download()
        for index in 0..values.len() {
            let expected = want.values[index]
            let gap = abs(values[index] - expected) / max(1.0, abs(expected))
            worst = widen(worst, gap)
        }
    }
    for (_name, tensor) in produced.items() { tensor.free() }
    for (_name, tensor) in feeds.items() { tensor.free() }
    return worst
}

#: The same case, run through the compiled graph rather than the interpreter.
#:
#: A negative number means the compiler declined it, which is allowed -- the
#: interpreter answers then, and the whole point of the fallback is that a
#: graph it cannot express still runs. What is not allowed is compiling it and
#: getting a different answer, which is what this catches.
fn compiled_difference(item: Case, weights_are_constant: bool) -> float {
    var names: list[str] = []
    var declared: list[str] = []
    var feeds: dict[str, Tensor] = {}
    var fixed: dict[str, Tensor] = {}
    for (index, feed) in item.feeds.enumerate() {
        if feed is null {
            names.push("")
            continue
        }
        let name = f"in{index}"
        names.push(name)
        #: With `weights_are_constant`, everything after the first input is an
        #: initializer rather than something fed -- which is what a real model
        #: looks like, and what lets the compiler fold and reorder weights.
        if weights_are_constant and index > 0 {
            fixed[name] = feed.upload()
        } else {
            declared.push(name)
            feeds[name] = feed.upload()
        }
    }
    var outs: list[str] = []
    for slot in 0..item.wants.len() { outs.push(f"out{slot}") }
    let graph = Graph(
        nodes: [item.node(names, outs)],
        inputs: declared,
        outputs: outs,
        initializers: fixed
    )
    var plan: Plan? = null
    try {
        plan = compile_plan(graph, feeds)
    } catch _failure: Error {
        plan = null
    }
    let built = plan
    if built is null {
        for (_name, tensor) in feeds.items() { tensor.free() }
        for (_name, tensor) in fixed.items() { tensor.free() }
        return -1.0
    }
    let produced = built.run(feeds)
    var worst = 0.0
    for (slot, want) in item.wants.enumerate() {
        let got = produced[outs[slot]]
        assert_eq(got.shape, want.shape, f"{item.name} compiled to the wrong shape")
        let values = got.download()
        for index in 0..values.len() {
            let expected = want.values[index]
            let gap = abs(values[index] - expected) / max(1.0, abs(expected))
            worst = widen(worst, gap)
        }
    }
    for (_name, tensor) in produced.items() { tensor.free() }
    for (_name, tensor) in feeds.items() { tensor.free() }
    for (_name, tensor) in fixed.items() { tensor.free() }
    built.free()
    return worst
}

#: Every case the compiler accepts has to give the reference answer.
fn check_compiled(group: str, tolerance: float) -> int {
    var compiled = 0
    #: Both ways round: with the operands fed, and with all but the first
    #: baked in as weights. The second is what a real model looks like and is
    #: the only shape in which the compiler will fold or reorder anything.
    for constant in [false, true] {
        for item in cases_in(group) {
            let gap = compiled_difference(item, constant)
            if gap < 0.0 { continue }
            compiled += 1
            assert_true(
                gap <= tolerance,
                f"{item.op} case {item.name}, compiled, is off the reference by {gap}"
            )
        }
    }
    return compiled
}

#: The compiled graph against the same references the interpreter is held to.
#:
#: Counted as well as checked: if a change quietly stopped the compiler taking
#: anything at all, every case would be skipped and the test would pass while
#: testing nothing.
fn test_the_compiled_graph_matches_onnxruntime() -> void {
    if not gpu.is_available() { return }
    var compiled = 0
    for (group, tolerance) in [
        ("elementwise", 1e-6),
        ("broadcast", 1e-6),
        ("shape", 1e-6),
        ("window", 5e-6),
        ("linear", 1e-6),
        ("norm", 1e-5),
        ("reduce", 1e-6),
        ("resample", 3e-6),
        ("recurrent", 3e-5),
    ] {
        compiled += check_compiled(group, tolerance)
    }
    assert_true(compiled >= 40, f"only {compiled} cases compiled, which is too few to mean much")
}

fn check_group(group: str, tolerance: float) -> void {
    let cases = cases_in(group)
    assert_true(cases.len() > 0, f"the {group} group is empty")
    for item in cases {
        let gap = worst_difference(item)
        assert_true(
            gap <= tolerance,
            f"{item.op} case {item.name} is off the reference by {gap}, over {tolerance}"
        )
    }
}

fn chain_graph() -> Graph {
    #: Written back to front, so an executor trusting the file's order would
    #: read `b` before anything had written it.
    return Graph(
        nodes: [
            GraphNode("Relu", name: "third", inputs: ["b"], outputs: ["c"]),
            GraphNode("Neg", name: "second", inputs: ["a"], outputs: ["b"]),
            GraphNode("Abs", name: "first", inputs: ["x"], outputs: ["a"]),
        ],
        inputs: ["x"],
        outputs: ["c"]
    )
}

fn diamond_graph() -> Graph {
    return Graph(
        nodes: [
            GraphNode("Add", name: "join", inputs: ["left", "right"], outputs: ["out"]),
            GraphNode("Neg", name: "right_arm", inputs: ["split"], outputs: ["right"]),
            GraphNode("Abs", name: "left_arm", inputs: ["split"], outputs: ["left"]),
            GraphNode("Relu", name: "fork", inputs: ["x"], outputs: ["split"]),
        ],
        inputs: ["x"],
        outputs: ["out"]
    )
}

fn network_graph() -> Graph {
    return Graph(
        nodes: [
            GraphNode(
                "Conv",
                name: "conv",
                inputs: ["x", "w", "b"],
                outputs: ["conv_out"],
                attrs: {
                    "kernel_shape": Attr.of_ints([3, 3]),
                    "pads": Attr.of_ints([1, 1, 1, 1]),
                    "strides": Attr.of_ints([1, 1]),
                }
            ),
            GraphNode(
                "BatchNormalization",
                name: "norm",
                inputs: ["conv_out", "gamma", "beta", "mean", "var"],
                outputs: ["norm_out"],
                attrs: {"epsilon": Attr.of_float(1e-5)}
            ),
            GraphNode("Relu", name: "act", inputs: ["norm_out"], outputs: ["act_out"]),
            GraphNode(
                "MaxPool",
                name: "pool",
                inputs: ["act_out"],
                outputs: ["pool_out"],
                attrs: {"kernel_shape": Attr.of_ints([2, 2]), "strides": Attr.of_ints([2, 2])}
            ),
            GraphNode(
                "Flatten",
                name: "flatten",
                inputs: ["pool_out"],
                outputs: ["flat"],
                attrs: {"axis": Attr.of_int(1)}
            ),
            GraphNode(
                "Gemm",
                name: "dense",
                inputs: ["flat", "dense_w", "dense_b"],
                outputs: ["logits"],
                attrs: {"transB": Attr.of_int(1)}
            ),
            GraphNode(
                "Softmax",
                name: "probabilities",
                inputs: ["logits"],
                outputs: ["probs"],
                attrs: {"axis": Attr.of_int(1)}
            ),
        ],
        inputs: ["x"],
        outputs: ["probs"]
    )
}

#: `x * w` with the placeholders created in the opposite order to the one the
#: plan lists them in. The executable takes its inputs in its own order, so a
#: plan that handed them over in the caller's would feed `x` to `w`.
fn product_plan(policy: str?) -> Plan {
    let builder = __prim__.graph_new()
    let w = __prim__.graph_input(builder, [3])
    let x = __prim__.graph_input(builder, [2, 3])
    let product = __prim__.graph_binary(builder, x, w, 2)
    let handle = __prim__.graph_compile(builder, [x, w], [product], policy)
    __prim__.graph_free(builder)
    assert_true(handle is not null, f"the {policy} product would not compile")
    return Plan(handle, ["x", "w"], [[2, 3], [3]], ["y"], [[2, 3]])
}

#: A model whose output comes straight out of a Resize, with nothing after it
#: to reshape. MPSGraph's shape inference on macOS 27 left every such output
#: [-1, -1, -1, -1], the plan took that as its output shape, and `run_best`
#: threw on the second frame -- the first one the plan ran -- instead of either
#: answering or going back to the interpreter.
fn resize_output_graph(sampling: str, placing: str) -> Graph {
    return Graph(
        nodes: [
            GraphNode("Relu", name: "act", inputs: ["x"], outputs: ["h"], attrs: {}),
            GraphNode(
                "Resize",
                name: "grow",
                inputs: ["h", "", "scales"],
                outputs: ["y"],
                attrs: {
                    "mode": Attr.of_str(sampling),
                    "coordinate_transformation_mode": Attr.of_str(placing),
                    "nearest_mode": Attr.of_str("floor"),
                }
            ),
        ],
        inputs: ["x"],
        outputs: ["y"],
        initializers: {"scales": Tensor([4], [1.0, 1.0, 2.0, 2.0])}
    )
}

fn test_a_resize_output_runs_compiled_from_the_second_frame() -> void {
    if not gpu.is_available() { return }
    for (sampling, placing) in [("nearest", "asymmetric"), ("linear", "half_pixel")] {
        let graph = resize_output_graph(sampling, placing)
        var values: list[float] = []
        for index in 0..24 { values.push(float(index % 7) * 0.75 - 2.0) }
        let x = Tensor([1, 2, 3, 4], values)

        for frame in 1..4 {
            let planned = run_best(graph, {"x": x})
            let plain = run_graph(graph, {"x": x})
            assert_eq(planned["y"].shape, [1, 2, 6, 8], f"{sampling} frame {frame} shape")
            let got = planned["y"].download()
            let want = plain["y"].download()
            assert_eq(got.len(), want.len(), f"{sampling} frame {frame} came back the wrong size")
            for index in 0..got.len() {
                assert_near(
                    got[index],
                    want[index],
                    1e-3,
                    f"{sampling} frame {frame} differs at {index}"
                )
            }
            planned["y"].free()
            plain["y"].free()
        }

        #: Falling back would also pass the loop above; the plan has to exist.
        let plan = compile_plan(graph, {"x": x})
        assert_true(plan is not null, f"{sampling} resize did not compile")
        if plan is not null {
            assert_eq(plan.output_shapes, [[1, 2, 6, 8]], f"{sampling} resize output shape")
            plan.free()
        }
        x.free()
    }
}
