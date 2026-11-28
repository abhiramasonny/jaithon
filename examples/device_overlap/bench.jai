#: The GPU and the neural engine working at once, through `std.device`.
#:
#:     ./scripts/bench/gpu_lock.sh ./jaithon run examples/device_overlap/bench.jai [resnet18]
#:
#: Three rows, each the median of interleaved samples in milliseconds:
#: - overlap: a stack of GPU products and a run of engine predictions, one
#:   after the other and then with the predictions submitted first;
#: - pipeline: a jaicv detector loop, blurring and resizing each 1080p frame
#:   on the GPU and running a classifier on the engine, frame by frame and
#:   then with frames n + 1 and n + 2 queued on the GPU while frame n is on
#:   the engine and frame n - 1's answer is read, as a detector drawing the
#:   frame before does;
#: - split: independent batch-one calls all on the GPU, all on the engine,
#:   and divided between them by `InferenceRouter.run_many`.
#: The overlapped column should sit near the slower device, not the sum.
import jaicv as cv
import std.device as sched
import std.gpu as gpu
import std.io as io
from std.os import argv, home_dir
from std.time import Instant
from jaicv import Mat, Size
from jaicv.dnn.blob import blob_from_image
from jaicv.dnn.onnx import read_onnx_model
from jaicv.dnn.plan import compile_plan
from jaicv.imgproc.filter import gaussian_blur
from jaitensor import Tensor
from jaitensor.ane import CoreMLProgram, CoreMLRunner, NEURAL_ENGINE

let SAMPLES = 9

fn median(values: list[float]) -> float {
    let ordered = sorted(values)
    return ordered[ordered.len() // 2]
}

fn interleaved(calls: list[fn() -> void]) -> list[float] {
    for call in calls {
        call()
        call()
    }
    var times: list[list[float]] = [[] for _call in calls]
    for _sample in 0..SAMPLES {
        for (index, call) in calls.enumerate() {
            let clock = Instant.now()
            call()
            times[index].push(clock.elapsed().to_seconds() * 1000.0)
        }
    }
    return [median(row) for row in times]
}

fn random(shape: list[int], seed: int) -> Tensor {
    let made = Tensor(shape)
    made.buffer().fill_uniform(-1.0, 1.0, seed)
    return made
}

fn product_program(rows: int, inner: int, columns: int) -> CoreMLProgram {
    let builder = __prim__.graph_new()
    let x = __prim__.graph_input(builder, [rows, inner])
    let w = __prim__.graph_constant(builder, [float((i * 7) % 13) * 0.01 - 0.06 for i in 0..inner * columns], [inner, columns])
    let y = __prim__.graph_unary(builder, __prim__.graph_matmul(builder, x, w), 1)
    let program = CoreMLProgram.of(builder, [x], [y])
    __prim__.graph_free(builder)
    if program is null { throw RuntimeError("no Core ML here") }
    return program
}

fn free_all(tensors: list[Tensor]) -> void {
    for t in tensors { t.free() }
}

fn overlap_row() -> void {
    let program = product_program(256, 1024, 1024)
    let engine = CoreMLRunner(program.compile(true), NEURAL_ENGINE)
    let x = random([256, 1024], 3)
    let a = random([2048, 2048], 4)
    let b = random([2048, 2048], 5)
    let c = Tensor([2048, 2048])
    let gpu_work = fn() {
        for _i in 0..6 { gpu.matmul_async(a.buffer(), b.buffer(), c.buffer(), 2048, 2048, 2048) }
    }
    let engine_runs = 12
    let gpu_alone = fn() {
        gpu_work()
        gpu.synchronize()
    }
    let ane_alone = fn() {
        for _i in 0..engine_runs { free_all(engine.run([x])) }
    }
    let in_turn = fn() {
        ane_alone()
        gpu_alone()
    }
    let at_once = fn() {
        var held: list[list[Tensor]] = []
        for _i in 0..engine_runs {
            let (pending, outs) = engine.submit([x])
            pending.drop()
            held.push(outs)
        }
        gpu_work()
        gpu.synchronize()
        sched.wait_all()
        for outs in held { free_all(outs) }
    }
    let ms = interleaved([gpu_alone, ane_alone, in_turn, at_once])
    print(f"overlap\tgpu {ms[0]:.2f}\tane {ms[1]:.2f}\tin turn {ms[2]:.2f}\tat once {ms[3]:.2f}\tslower {max(ms[0], ms[1]):.2f}")
    free_all([x, a, b, c])
    engine.close()
    program.free()
}

fn zoo_model(tag: str) -> str {
    for line in io.read_lines(f"{home_dir()}/.cache/jaithon/onnx_zoo/{tag}.meta") {
        let fields = line.split(" ")
        if fields[0] == "model" { return fields[1] }
    }
    throw RuntimeError(f"no {tag} in the ONNX zoo cache")
}

fn pipeline_row(tag: str) -> void {
    let graph = read_onnx_model(zoo_model(tag)).graph
    let input = graph.inputs[0]
    let output = graph.outputs[0]
    let warm = random([1, 3, 224, 224], 1)
    let plan = compile_plan(graph, {input: warm})
    if plan is null { throw RuntimeError("no plan") }
    let held = plan
    let frames = [cv.randu(Size(1920, 1080), cv.CV_32FC3, 0.0, 1.0) for _i in 0..4]
    let frame_count = 16
    let prepare = fn(index: int) -> Tensor {
        let smooth = gaussian_blur(frames[index % frames.len()], Size(9, 9), 2.0)
        let blob = blob_from_image(smooth, 1.0, Size(224, 224))
        return Tensor([1, 3, 224, 224], storage: blob.buffer().view(blob.offset, 3 * 224 * 224))
    }
    let prep_alone = fn() {
        for i in 0..frame_count { prepare(i) }
        gpu.synchronize()
    }
    let model_alone = fn() {
        for _i in 0..frame_count { held.run({input: warm}, "ane")[output].download() }
    }
    let in_turn = fn() {
        for i in 0..frame_count {
            let fed = prepare(i)
            held.run({input: fed}, "ane")[output].download()
        }
    }
    let pipelined = fn() {
        var ahead = [prepare(0), prepare(1)]
        gpu.flush()
        var previous: Tensor? = null
        for i in 0..frame_count {
            let outs = held.submit({input: ahead[0]}, "ane")
            if i + 2 < frame_count {
                ahead = [ahead[1], prepare(i + 2)]
                gpu.flush()
            } elif ahead.len() > 1 {
                ahead = [ahead[1]]
            }
            let shown = previous
            if shown is not null { shown.download() }
            previous = outs[output]
        }
        let last = previous
        if last is not null { last.download() }
    }
    let ms = interleaved([prep_alone, model_alone, in_turn, pipelined])
    print(f"pipeline {tag} x{frame_count}\tgpu prep {ms[0]:.2f}\tane model {ms[1]:.2f}\tin turn {ms[2]:.2f}\tpipelined {ms[3]:.2f}\tslower {max(ms[0], ms[1]):.2f}")

    let router = held.inference_router()
    if router is null { return }
    let gpu_path = fn(given: list[Tensor]) -> list[Tensor] {
        return [held.run_gpu({input: given[0]})[output]]
    }
    let calls = [[random([1, 3, 224, 224], 10 + i)] for i in 0..32]
    let gpu_ms = interleaved([fn() {
        free_all(gpu_path([warm]))
        gpu.synchronize()
    }])[0]
    let ane_ms = interleaved([fn() { free_all(router.run([warm], gpu_path, "ane")) }])[0]
    router.assume(gpu_ms, ane_ms)
    router.error = 0.0
    let read = fn(results: list[list[Tensor]]) {
        for outs in results {
            outs[0].download()
            free_all(outs)
        }
    }
    let all_gpu = fn() { read(router.run_many(calls, gpu_path, "gpu")) }
    let all_ane = fn() { read(router.run_many(calls, gpu_path, "ane")) }
    let split = fn() { read(router.run_many(calls, gpu_path, "auto")) }
    let split_ms = interleaved([all_gpu, all_ane, split])
    let share = sched.split(31, ane_ms, gpu_ms)
    print(f"split {tag} x32\tgpu {split_ms[0]:.2f}\tane {split_ms[1]:.2f}\tsplit {split_ms[2]:.2f} ({share + 1} on the engine)\tone call gpu {gpu_ms:.3f} ane {ane_ms:.3f}")
}

fn main() -> void {
    overlap_row()
    let tag = if argv().len() > 1 { argv()[1] } else { "resnet18" }
    pipeline_row(tag)
}
