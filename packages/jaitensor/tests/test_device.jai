#: The device scheduler: deterministic routing, Core ML work running off the
#: calling thread behind the same waits GPU work uses, and failures that
#: reach whoever reads the result.
import std.device as sched
import std.gpu as gpu
import std.gpu.host as accel
from std.os import pid, set_env, temp_dir
from std.test import assert_eq, assert_lt, assert_throws, assert_true
from std.time import Duration, Instant, sleep
from jaitensor import Tensor
from jaitensor.ane import CoreMLProgram, CoreMLRunner, CPU_ONLY, InferenceRouter, NEURAL_ENGINE
from jaitensor.ane import relative_error
from jaitensor.host import host_chain_wins

fn here() -> bool {
    if not gpu.is_available() { return false }
    set_env("JAITHON_COREML_CACHE", f"{temp_dir()}/jaithon-device-test-{pid()}")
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
    let w = __prim__.graph_constant(builder, [float((i * 7) % 13) * 0.01 - 0.06 for i in 0..inner * columns], [inner, columns])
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
    assert_eq(sched.product_device(16, 16, 16, false), "cpu", "a small product with settled operands")
    assert_eq(sched.product_device(16, 16, 16, true), "gpu", "the same product behind GPU work")
    assert_eq(sched.product_device(1024, 1024, 1024, false), "gpu", "a large product")
    assert_eq(sched.product_device(16, 16, 16, false, "float16"), "gpu", "half precision stays on the GPU")
    let written = Tensor([64, 64])
    let a = random([64, 64], 3)
    let b = random([64, 64], 4)
    gpu.matmul_async(a.buffer(), b.buffer(), written.buffer(), 64, 64, 64)
    assert_true(sched.resident(written.buffer()), "a buffer the GPU just wrote is resident")
    sleep(Duration.from_millis(30))
    assert_true(sched.resident(written.buffer()), "and stays so however long the GPU has had")
    let _seen = written.download()
    assert_true(not sched.resident(written.buffer()), "until the host reads it")
    gpu.matmul_async(a.buffer(), b.buffer(), written.buffer(), 64, 64, 64)
    gpu.synchronize()
    assert_true(not sched.resident(written.buffer()), "or synchronizes")
    let fresh = Tensor([64, 64])
    assert_true(not sched.resident(fresh.buffer()), "a fresh buffer is not")
    for t in [written, a, b, fresh] { t.free() }
}

fn test_chains_and_models_are_weighed_in_one_place() -> void {
    let small = [[4, 16, 1], [16, 3, 0]]
    assert_eq(sched.chain_device(small, 30, 3, 0.33, extra_kernels: 15), "cpu", "an iris step")
    assert_eq(sched.chain_device([[4096, 4096, 0]], 64, 1, 1.0), "gpu", "a wide product")
    if accel.available() {
        assert_eq(host_chain_wins(small, 30, 3, 0.33, extra_kernels: 15), true, "the CPU route asks the scheduler")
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

fn test_a_submit_returns_before_the_engine_finishes() -> void {
    if not here() { return }
    let program = product_program(512, 1024, 1024)
    if program is null { return }
    let runner = CoreMLRunner(program.compile(true), NEURAL_ENGINE)
    let x = random([512, 1024], 4)
    for t in runner.run([x]) { t.free() }
    let clock = Instant.now()
    for t in runner.run([x]) { t.free() }
    let synchronous = clock.elapsed().to_seconds()
    var early = 0
    for _attempt in 0..5 {
        let (pending, outs) = runner.submit([x])
        let busy = sched.backlog("ane").pending
        if not pending.ready() and busy >= 1 { early += 1 }
        pending.wait()
        for t in outs { t.free() }
    }
    assert_true(early >= 3 or synchronous < 0.0005, f"submit returned while the engine ran ({early} of 5)")
    sched.wait_all()
    assert_eq(sched.backlog("ane").pending, 0, "nothing is left queued")
    x.free()
    runner.close()
    program.free()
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
