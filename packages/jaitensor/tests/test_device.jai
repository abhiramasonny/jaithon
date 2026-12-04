#: The device scheduler: deterministic routing, Core ML work running off the
#: calling thread behind the same waits GPU work uses, and failures that
#: reach whoever reads the result.
import std.device as sched
import std.gpu as gpu
import std.gpu.host as accel
from std.os import pid, set_env, temp_dir
from std.time import realtime_ns
from std.test import assert_eq, assert_lt, assert_throws, assert_true
from std.time import Duration, Instant, sleep
from jaitensor import Activation, Dataset, Dense, Sequential, SparseCategoricalCrossentropy, Tensor
from jaitensor.optimizers import SGD
from jaitensor.replay import replay_policy
from jaitensor.ane import CoreMLProgram, CoreMLRunner, CPU_ONLY, InferenceRouter, NEURAL_ENGINE
from jaitensor.ane import relative_error
from jaitensor.host import host_chain_wins, set_host_route

fn here() -> bool {
    if not gpu.is_available() { return false }
    set_env("JAITHON_COREML_CACHE", f"{temp_dir()}/jaithon-device-test-{pid()}-{realtime_ns()}")
    let builder = __prim__.graph_new()
    let x = __prim__.graph_input(builder, [1, 1])
    let program = CoreMLProgram.of(builder, [x], [__prim__.graph_unary(builder, x, 0)])
    __prim__.graph_free(builder)
    if program is null { return false }
    program.free()
    return true
}

fn random(shape: list[int], seed: int) -> Tensor {
    let made = Tensor(shape)
    made.buffer().fill_uniform(-1.0, 1.0, seed)
    return made
}

fn product_program(rows: int, inner: int, columns: int) -> CoreMLProgram? {
    let builder = __prim__.graph_new()
    let x = __prim__.graph_input(builder, [rows, inner])
    let w = __prim__.graph_constant(
        builder,
        [float(i * 7 % 13) * 0.01 - 0.06 for i in 0..inner * columns],
        [inner, columns]
    )
    let y = __prim__.graph_unary(builder, __prim__.graph_matmul(builder, x, w), 1)
    let program = CoreMLProgram.of(builder, [x], [y])
    __prim__.graph_free(builder)
    return program
}

fn identity(n: int) -> Tensor {
    var values: list[float] = []
    for i in 0..n {
        for j in 0..n { values.push(if i == j { 1.0 } else { 0.0 }) }
    }
    return Tensor([n, n], values)
}

fn test_products_route_by_size_and_residency_alone() -> void {
    if not accel.available() { return }
    assert_eq(
        sched.product_device(16, 16, 16, false),
        "cpu",
        "a small product with settled operands"
    )
    assert_eq(sched.product_device(16, 16, 16, true), "gpu", "the same product behind GPU work")
    assert_eq(sched.product_device(1024, 1024, 1024, false), "gpu", "a large product")
    assert_eq(
        sched.product_device(16, 16, 16, false, "float16"),
        "gpu",
        "half precision stays on the GPU"
    )
    let written = Tensor([64, 64])
    let a = random([64, 64], 3)
    let b = random([64, 64], 4)
    gpu.matmul_async(a.buffer(), b.buffer(), written.buffer(), 64, 64, 64)
    assert_true(sched.resident(written.buffer()), "a buffer the GPU just wrote is resident")
    sleep(Duration.from_millis(30))
    assert_true(sched.resident(written.buffer()), "and stays so however long the GPU has had")
    let _seen = written.download()
    assert_true(not sched.resident(written.buffer()), "until the host reads it")
    let fresh = Tensor([64, 64])
    assert_true(not sched.resident(fresh.buffer()), "a fresh buffer is not")
    for t in [written, a, b, fresh] { t.free() }
}

fn test_chains_and_models_are_weighed_in_one_place() -> void {
    set_env("JAITHON_COREML_CACHE", f"{temp_dir()}/jaithon-device-test-{pid()}-{realtime_ns()}")
    let small = [[4, 16, 1], [16, 3, 0]]
    assert_eq(sched.chain_device(small, 30, 3, 0.33, extra_kernels: 15), "cpu", "an iris step")
    assert_eq(sched.chain_device([[4096, 4096, 0]], 64, 1, 1.0), "gpu", "a wide product")
    if accel.available() {
        assert_eq(
            host_chain_wins(small, 30, 3, 0.33, extra_kernels: 15),
            true,
            "the CPU route asks the scheduler"
        )
    }
    assert_eq(sched.model_device(2.0, 1.0, -1.0), "ane", "an engine twice as fast")
    assert_eq(sched.model_device(1.0, 0.95, -1.0), "gpu", "one that barely wins")
    assert_eq(sched.model_device(1.0, 2.0, 0.3), "cpu", "a faster CPU")
    assert_eq(sched.split(10, 1.0, 1.0), 5, "equal devices share evenly")
    assert_eq(sched.split(12, 1.0, 2.0), 8, "the faster device takes more")
    assert_eq(sched.split(7, -1.0, 2.0), 0, "an unusable device takes none")
    let key = f"test-device-{pid()}"
    sched.record(key, 1.5, 0.5, -1.0, "ane")
    let back = sched.measured(key)
    assert_true(back is not null, "timings are read back")
    if back is not null {
        assert_eq(back.choice, "ane", "with the choice")
        assert_lt((back.gpu_ms - 1.5) ** 2.0, 1.0e-9, "and the times")
    }
    assert_eq(sched.measured("never-recorded"), null, "an unknown key has none")
}

fn test_a_submitted_prediction_reads_back_what_a_run_gives() -> void {
    if not here() { return }
    let program = product_program(64, 256, 64)
    if program is null { return }
    let runner = CoreMLRunner(program.compile(false), CPU_ONLY)
    let x = random([64, 256], 9)
    let want = runner.run([x])
    let (pending, got) = runner.submit([x])
    assert_lt(relative_error(got, want), 1.0e-6, "the outputs wait for the prediction when read")
    assert_true(pending.ready(), "and it has finished by then")
    pending.wait()
    let (again, queued) = runner.submit([x])
    let through = Tensor([64, 64])
    let eye = identity(64)
    gpu.matmul_async(queued[0].buffer(), eye.buffer(), through.buffer(), 64, 64, 64)
    assert_lt(relative_error([through], want), 1.0e-5, "a GPU encode waits for it too")
    again.drop()
    let (third, freed) = runner.submit([x])
    for t in freed { t.free() }
    third.wait()
    for t in [x, through, eye] { t.free() }
    for t in want + got + queued { t.free() }
    runner.close()
    program.free()
}

fn test_a_background_failure_reaches_the_reader() -> void {
    if not here() { return }
    let program = product_program(8, 16, 8)
    if program is null { return }
    let runner = CoreMLRunner(program.compile(false), CPU_ONLY)
    let x = random([8, 16], 2)
    sched.fail_next_predictions(1)
    let (pending, outs) = runner.submit([x])
    let failure = assert_throws(RuntimeError, fn() { outs[0].download() })
    assert_true(failure.message.contains("injected"), f"the reader sees why: {failure.message}")
    assert_throws(RuntimeError, fn() { pending.wait() })
    let later = runner.run([x])
    assert_eq(later[0].shape, [8, 8], "the next prediction runs")
    let fine = Tensor([4], [1.0, 2.0, 3.0, 4.0])
    assert_eq(fine.download(), [1.0, 2.0, 3.0, 4.0], "and the GPU error state is clear")
    for t in outs + later + [x, fine] { t.free() }

    let router = InferenceRouter(program, "test-device-failure")
    router.assume(2.0, 0.5, -1.0)
    let gpu_path = fn(given: list[Tensor]) -> list[Tensor] { return runner.run(given) }
    sched.fail_next_predictions(1)
    let broken = router.submit([random([8, 16], 5)], gpu_path, "auto")
    assert_throws(RuntimeError, fn() { broken[0].download() })
    sched.wait_all()
    let recovered = router.submit([random([8, 16], 6)], gpu_path, "auto")
    assert_true(router.failed is not null, "the router notices the failure")
    assert_eq(router.route(), "gpu", "and sends auto calls to the GPU path")
    assert_eq(recovered[0].shape, [8, 8], "which still answers")
    router.free()
    runner.close()
}

fn test_gpu_work_runs_while_a_prediction_is_held() -> void {
    if not here() { return }
    let program = product_program(16, 32, 16)
    if program is null { return }
    let runner = CoreMLRunner(program.compile(false), CPU_ONLY)
    let x = random([16, 32], 4)
    let want = runner.run([x])
    let a = random([128, 128], 5)
    let b = random([128, 128], 6)
    let c = Tensor([128, 128])
    sched.hold_next_prediction(300)
    let clock = Instant.now()
    let (pending, outs) = runner.submit([x])
    assert_lt(
        clock.elapsed().to_seconds(),
        0.2,
        "submit returns without waiting for the prediction"
    )
    assert_true(not pending.ready(), "which is still held")
    assert_eq(sched.backlog("cpu").pending, 1, "and counted as queued")
    gpu.matmul_async(a.buffer(), b.buffer(), c.buffer(), 128, 128, 128)
    gpu.synchronize()
    assert_true(not pending.ready(), "unrelated GPU work finished while it ran")
    assert_lt(relative_error(outs, want), 1.0e-6, "reading the output waits for it")
    assert_true(pending.ready(), "and it is done after")
    pending.wait()
    sched.wait_all()
    assert_eq(sched.backlog("cpu").pending, 0, "nothing is left queued")
    for t in want + outs + [x, a, b, c] { t.free() }
    runner.close()
    program.free()
}

let COPY = """
#include <metal_stdlib>
using namespace metal;
kernel void copy_twice(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]],
                       constant uint& count [[buffer(2)]], uint id [[thread_position_in_grid]]) {
    if (id < count) dst[id] = 2.0f * src[id];
}
"""

fn test_every_gpu_entry_point_waits_for_a_held_output() -> void {
    if not here() { return }
    let program = product_program(16, 32, 16)
    if program is null { return }
    let runner = CoreMLRunner(program.compile(false), CPU_ONLY)
    let x = random([16, 32], 8)
    let want = runner.run([x])
    let expected = want[0].download()

    sched.hold_next_prediction(150)
    let (first, held) = runner.submit([x])
    let doubled = Tensor([16, 16])
    let kernel = gpu.Kernel.compile(COPY, "copy_twice")
    kernel.dispatch_async([held[0].buffer(), doubled.buffer()], 256, [256])
    let got = doubled.download()
    var worst = 0.0
    for i in 0..256 { worst = max(worst, (got[i] - 2.0 * expected[i]) ** 2.0) }
    assert_lt(worst, 1.0e-8, "a kernel dispatch reads the finished output")
    first.wait()

    sched.hold_next_prediction(150)
    let (second, again) = runner.submit([x])
    let through = Tensor([16, 16])
    let eye = identity(16)
    gpu.matmul_async(again[0].buffer(), eye.buffer(), through.buffer(), 16, 16, 16)
    assert_lt(relative_error([through], want), 1.0e-5, "so does an MPS product")
    second.wait()

    let builder = __prim__.graph_new()
    let input = __prim__.graph_input(builder, [16, 16])
    let negated = __prim__.graph_unary(builder, input, 0)
    let plan = __prim__.graph_compile(builder, [input], [negated], "latency")
    __prim__.graph_free(builder)
    if plan is not null {
        sched.hold_next_prediction(150)
        let (third, last) = runner.submit([x])
        let graphed = Tensor([16, 16])
        __prim__.graph_run(plan, [last[0].buffer().handle_of()], [graphed.buffer().handle_of()])
        let ran = graphed.download()
        var worst_graph = 0.0
        for i in 0..256 { worst_graph = max(worst_graph, (ran[i] - expected[i]) ** 2.0) }
        assert_lt(worst_graph, 1.0e-8, "a graph plan reads the finished output (ReLU of a sigmoid)")
        third.wait()
        __prim__.graph_plan_free(plan)
        for t in last + [graphed] { t.free() }
    }

    sched.hold_next_prediction(150)
    let (fourth, before) = runner.submit([x])
    x.buffer().upload([0.0 for _i in 0..512])
    assert_lt(
        relative_error(before, want),
        1.0e-6,
        "a host write to an input waits for the prediction reading it"
    )
    fourth.wait()
    for t in want + held + again + before + [x, doubled, through, eye] { t.free() }
    kernel.free()
    runner.close()
    program.free()
}

fn test_an_auto_router_compiles_in_the_background_and_switches_when_ready() -> void {
    if not here() { return }
    let program = product_program(32, 64, 32)
    if program is null { return }
    let exact = CoreMLRunner(program.compile(false), CPU_ONLY)
    var served = [0]
    let gpu_path = fn(given: list[Tensor]) -> list[Tensor] {
        served[0] += 1
        return exact.run(given)
    }
    let structure = f"test-background-{pid()}"
    sched.record(
        f"test-background:{__prim__.jaic_build_id()}:{structure}",
        2.0,
        -1.0,
        0.5,
        "cpu",
        1.0
    )
    let fresh = product_program(32, 64, 32)
    if fresh is null { return }
    let router = InferenceRouter(fresh, "test-background", warm: 0, structure: structure)
    let x = random([32, 64], 3)
    var worst = 0.0
    var calls = 0
    let clock = Instant.now()
    while router.choice == "" and clock.elapsed().to_seconds() < 20.0 {
        let one = Instant.now()
        for t in router.run([x], gpu_path, "auto") { t.free() }
        if router.choice == "" { worst = max(worst, one.elapsed().to_seconds()) }
        calls += 1
    }
    assert_eq(
        router.route(),
        "cpu",
        "the structure's timings pick the CPU program once it has loaded"
    )
    assert_true(served[0] >= 1, f"the GPU path served the {served[0]} calls made while it compiled")
    assert_true(router.prepare_ms > 0.0, "the compile and load were timed")
    assert_lt(
        worst * 1000.0,
        max(router.prepare_ms, 50.0),
        "no call served while compiling waited for the compile"
    )
    router.free()
    exact.close()
    program.free()
}

fn test_a_replayed_step_is_weighed_against_the_cpu_route() -> void {
    let products = [[784, 128, 0], [128, 64, 0], [64, 10, 0]]
    let work = 64 * (784 * 128 + 128 * 64 + 64 * 10)
    let adam = sched.host_update_seconds(109386, 2)
    let plain = sched.chain_device(
        products,
        64,
        3,
        0.005,
        extra_kernels: 15,
        capped: false,
        host_extra_seconds: adam
    )
    let slow_replay = sched.chain_device(
        products,
        64,
        3,
        0.005,
        extra_kernels: 15,
        capped: false,
        host_extra_seconds: adam,
        gpu_step_seconds: 1.0
    )
    assert_eq(slow_replay, plain, "a replay slower than both changes nothing")
    let replayed = sched.chain_device(
        products,
        64,
        3,
        0.005,
        extra_kernels: 15,
        capped: false,
        host_extra_seconds: adam,
        gpu_step_seconds: sched.replay_step_seconds(work)
    )
    assert_eq(replayed, "gpu", "an Adam step replayed on the GPU beats the CPU route")
    assert_lt(
        sched.replay_step_seconds(work),
        0.0001,
        "and is modelled near the 71-85 us it measured"
    )
}

fn test_a_small_dense_fit_trains_where_replay_wins() -> void {
    if not here() or replay_policy() == 0 { return }
    let was = set_host_route(1)
    defer { set_host_route(was) }
    let x = random([640, 784], 7)
    var labels: list[float] = []
    for i in 0..640 { labels.push(float(i % 10)) }
    let y = Tensor([640], labels)
    let model = Sequential(
        [
            Dense(128, activation: Activation.Relu),
            Dense(64, activation: Activation.Relu),
            Dense(10),
        ]
    )
    model.compile(
        optimizer: SGD(learning_rate: 0.01, momentum: 0.9),
        loss: SparseCategoricalCrossentropy(from_logits: true)
    )
    model.fit(Dataset(x, y), epochs: 1, batch_size: 64, verbose: false, plot_path: null)
    assert_eq(
        model.training_route(),
        "compiled",
        "momentum at [784-128-64-10] by 64 replays on the GPU rather than the CPU route"
    )
    model.free()
}

fn test_export_pays_only_for_enough_calls() -> void {
    let known = sched.Timings(1.0, 0.4, -1.0, "ane", 300.0)
    assert_true(
        not sched.export_pays(known, 1.0, 10.0),
        "ten calls saving 0.6 ms do not pay for 300 ms"
    )
    assert_true(sched.export_pays(known, 1.0, 1000.0), "a thousand do")
    assert_true(
        not sched.export_pays(sched.Timings(1.0, 2.0, -1.0, "gpu", 1.0), 1.0, 1.0e9),
        "a GPU choice never exports"
    )
    assert_true(
        sched.export_pays(null, 2.0, 400.0),
        "unmeasured, half of a 2 ms call over 400 calls pays for the prior"
    )
    assert_true(not sched.export_pays(null, 2.0, 200.0), "over 200 it does not")
    assert_eq(sched.expected_calls(3, 10.0), 10.0, "the learned run length stands when longer")
    assert_eq(sched.expected_calls(50, 10.0), 50.0, "else the calls so far")
}

fn test_run_many_splits_calls_and_keeps_their_order() -> void {
    if not here() { return }
    let program = product_program(16, 32, 16)
    if program is null { return }
    let exact = CoreMLRunner(program.compile(false), CPU_ONLY)
    let gpu_path = fn(given: list[Tensor]) -> list[Tensor] { return exact.run(given) }
    let router = InferenceRouter(program, "test-device-many")
    router.assume(1.0, 1.0, -1.0)
    router.error = 0.001
    var calls: list[list[Tensor]] = []
    var wanted: list[list[Tensor]] = []
    for seed in 0..9 {
        let x = random([16, 32], 20 + seed)
        calls.push([x])
        wanted.push(exact.run([x]))
    }
    let got = router.run_many(calls, gpu_path)
    assert_eq(got.len(), 9, "one answer per call")
    for (index, outs) in got.enumerate() {
        assert_lt(relative_error(outs, wanted[index]), 0.03, f"call {index} answered in order")
    }
    assert_eq(router.failed, null, "nothing failed")
    router.free()
    exact.close()
}
