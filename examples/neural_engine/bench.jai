#: GPU against the neural engine against the CPU, per model and batch, and
#: the two accelerators run at once.
#:
#:     ./scripts/bench/gpu_lock.sh ./jaithon run examples/neural_engine/bench.jai \
#:         jt:mlp:1 jt:cnn:64 zoo:resnet18 onnx:block.onnx:16,128,256
#:
#: `jt:mlp:B` and `jt:cnn:B` are jaitensor models run by `predict`;
#: `zoo:TAG` is an export from examples/onnx_zoo; `onnx:PATH:DIMS` is any ONNX
#: file with one input. Each row is the median of seven samples in
#: milliseconds: the GPU path, the exported program on the neural engine and
#: on the CPU, the GPU and engine running one inference each at the same time,
#: the share of the program's estimated cost Core ML puts on the engine, the
#: engine's relative error against the GPU, and the device "auto" picks.
import std.gpu as gpu
import std.io as io
from std.os import argv, home_dir
from std.time import Instant
from jaitensor import Activation, Conv2d, Dataset, Dense, MaxPool2d, Flatten, Sequential
from jaitensor import SparseCategoricalCrossentropy, Tensor
from jaitensor.ane import CoreMLProgram, CoreMLRunner, CPU_ONLY, NEURAL_ENGINE, engine_share
from jaitensor.ane import relative_error
from jaitensor.infer import inference_program
from jaicv.dnn.onnx import read_onnx_model
from jaicv.dnn.plan import compile_plan

fn median(values: list[float]) -> float {
    let ordered = sorted(values)
    return ordered[ordered.len() // 2]
}

fn time_ms(call: fn() -> void) -> float {
    for _i in 0..3 { call() }
    let probe = Instant.now()
    call()
    let once = probe.elapsed().to_seconds() * 1000.0
    let reps = max(1, int(30.0 / max(once, 0.01)))
    var times: list[float] = []
    for _s in 0..7 {
        let clock = Instant.now()
        for _r in 0..reps { call() }
        times.push(clock.elapsed().to_seconds() * 1000.0 / float(reps))
    }
    return median(times)
}

fn random(shape: list[int]) -> Tensor {
    let made = Tensor(shape)
    made.buffer().fill_uniform(-1.0, 1.0, 17)
    return made
}

fn free_all(tensors: list[Tensor]) -> void {
    for t in tensors { t.free() }
}

class Case {
    pub let name: str
    pub let inputs: list[Tensor]
    pub let gpu_run: fn(list[Tensor]) -> list[Tensor]
    pub let program: CoreMLProgram

    pub fn init(self, name: str, inputs: list[Tensor], gpu_run: fn(list[Tensor]) -> list[Tensor], program: CoreMLProgram) {
        self.name = name
        self.inputs = inputs
        self.gpu_run = gpu_run
        self.program = program
    }
}

fn jaitensor_case(kind: str, batch: int) -> Case? {
    let model = if kind == "mlp" {
        Sequential([Dense(512, activation: Activation.Relu), Dense(512, activation: Activation.Relu), Dense(10)])
    } else {
        Sequential([
            Conv2d(32, 3, padding: 1, activation: Activation.Relu), MaxPool2d(2),
            Conv2d(64, 3, padding: 1, activation: Activation.Relu), MaxPool2d(2),
            Conv2d(128, 3, padding: 1, activation: Activation.Relu), MaxPool2d(2),
            Flatten(), Dense(256, activation: Activation.Relu), Dense(10)])
    }
    let shape = if kind == "mlp" { [784] } else { [32, 32, 3] }
    if kind == "mlp" {
        model.build(784)
    } else {
        model.compile(loss: SparseCategoricalCrossentropy(from_logits: true))
        model.evaluate(Dataset(random([8, 32, 32, 3]), Tensor.zeros([8])), batch_size: 8)
    }
    var width = 1
    for d in shape { width *= d }
    let x = random([batch, width])
    let (program, why) = inference_program(model.layers, batch, shape, false)
    if program is null or why is not null {
        print(f"jt:{kind}:{batch}: no program ({why})")
        return null
    }
    return Case(f"jt:{kind}:{batch}", [x], fn(given: list[Tensor]) -> list[Tensor] {
        return [model.predict(given[0], device: "gpu")]
    }, program)
}

fn onnx_case(name: str, path: str, dims: list[int]) -> Case? {
    let graph = read_onnx_model(path).graph
    let x = random(dims)
    let plan = compile_plan(graph, {graph.inputs[0]: x})
    if plan is null {
        print(f"{name}: no GPU plan")
        return null
    }
    let held = plan
    let router = held.inference_router()
    if router is null {
        print(f"{name}: no program")
        return null
    }
    let why = router.refusal()
    if why is not null {
        print(f"{name}: not exportable ({why})")
        return null
    }
    let input = graph.inputs[0]
    return Case(name, [x], fn(given: list[Tensor]) -> list[Tensor] {
        let out = held.run_gpu({input: given[0]})
        return [out[held.outputs[0]]]
    }, router.program)
}

fn zoo_dims(tag: str) -> tuple[str, list[int]] {
    let meta = io.read_lines(f"{home_dir()}/.cache/jaithon/onnx_zoo/{tag}.meta")
    var model = ""
    var dims: list[int] = []
    for line in meta {
        let fields = line.split(" ")
        if fields[0] == "model" { model = fields[1] }
        if fields[0] == "input" and dims.len() == 0 {
            for axis in 0..int(fields[2]) { dims.push(int(fields[3 + axis])) }
        }
    }
    return (model, dims)
}

fn measure(work: Case) -> void {
    let clock = Instant.now()
    let path = work.program.compile(true)
    let compile_ms = clock.elapsed().to_seconds() * 1000.0
    let full = work.program.compile(false)
    let engine = CoreMLRunner(path, NEURAL_ENGINE)
    let cpu = CoreMLRunner(full, CPU_ONLY)
    let reference = work.gpu_run(work.inputs)
    gpu.synchronize()
    let answer = engine.run(work.inputs)
    let error = relative_error(answer, reference)
    free_all(answer)
    free_all(reference)

    let gpu_ms = time_ms(fn() {
        let outs = work.gpu_run(work.inputs)
        gpu.synchronize()
        free_all(outs)
    })
    let ane_ms = time_ms(fn() { free_all(engine.run(work.inputs)) })
    let cpu_ms = time_ms(fn() { free_all(cpu.run(work.inputs)) })
    let both_ms = time_ms(fn() {
        let (ticket, pending) = engine.start(work.inputs)
        let outs = work.gpu_run(work.inputs)
        gpu.synchronize()
        engine.wait(ticket)
        free_all(outs)
        free_all(pending)
    })
    let share = engine_share(path)
    let best = if ane_ms < gpu_ms * 0.9 and ane_ms <= cpu_ms { "ane" } elif cpu_ms < gpu_ms * 0.9 { "cpu" } else { "gpu" }
    print(f"{work.name}\t{gpu_ms:.3f}\t{ane_ms:.3f}\t{cpu_ms:.3f}\t{both_ms:.3f}\t{gpu_ms + ane_ms:.3f}\t{share:.2f}\t{error:.1e}\t{best}\t{compile_ms:.0f}")
    engine.close()
    cpu.close()
}

fn main() -> void {
    print("model\tgpu\tane\tcpu\tgpu+ane at once\tgpu+ane in turn\tane share\tane err\tpick\tcompile ms")
    for (index, arg) in argv().enumerate() {
        if index == 0 { continue }
        let parts = arg.split(":")
        var work: Case? = null
        if parts[0] == "jt" {
            work = jaitensor_case(parts[1], int(parts[2]))
        } elif parts[0] == "zoo" {
            let (model, dims) = zoo_dims(parts[1])
            work = onnx_case(arg, model, dims)
        } elif parts[0] == "onnx" {
            var dims: list[int] = []
            for d in parts[2].split(",") { dims.push(int(d)) }
            work = onnx_case(io.Path(parts[1]).name(), parts[1], dims)
        }
        let held = work
        if held is not null { measure(held) }
    }
}
