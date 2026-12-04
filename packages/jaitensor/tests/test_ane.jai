#: Exporting a model to Core ML and choosing where its inference runs.
#:
#: The full-precision program run on the CPU has to give back what the GPU
#: gives, to a few parts in a million: it is the same arithmetic in another
#: order, so anything more is an export bug. The half-precision program the
#: neural engine runs is held to the router's own tolerance instead.
import std.gpu as gpu
from std.os import pid, set_env, temp_dir
from std.time import realtime_ns
from std.test import assert_eq, assert_lt, assert_throws, assert_true
from jaitensor import Dataset, Sequential, Tensor
from jaitensor.ane import CoreMLProgram, CoreMLRunner, CPU_ONLY, InferenceRouter, TOLERANCE
from jaitensor.ane import CHECK_EVERY, WARM_CALLS, compile_count, prune_cache, relative_error
from jaitensor.model import MAX_ROUTERS
from jaitensor.ops import copy_into
from jaitensor.optimizers import SGD
from std.io import Path
from std.time import Duration, sleep
from jaitensor.infer import inference_program
from jaitensor.layers import Activate, Activation, BatchNorm2d, Conv2d, Dense, Dropout, Flatten
from jaitensor.layers import LayerNorm, Layer, MaxPool2d, AvgPool2d
from jaitensor.losses import SparseCategoricalCrossentropy
from jaitensor.ops import add
from std.random import Random

fn here() -> bool {
    if not gpu.is_available() { return false }
    set_env("JAITHON_COREML_CACHE", f"{temp_dir()}/jaithon-ane-test-{pid()}-{realtime_ns()}")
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

fn image_model(layers: list[any], side: int, channels: int) -> Sequential {
    let model = Sequential(layers)
    model.compile(loss: SparseCategoricalCrossentropy(from_logits: true))
    model.evaluate(Dataset(random([4, side, side, channels], 3), Tensor.zeros([4])), batch_size: 4)
    return model
}

fn assert_devices_agree(model: Sequential, x: Tensor, what: str) -> void {
    let want = model.predict(x, device: "gpu")
    let full = model.predict(x, device: "cpu")
    let half = model.predict(x, device: "ane")
    gpu.synchronize()
    assert_eq(full.shape, want.shape, f"{what}: the exported program answers in the GPU's shape")
    assert_lt(relative_error([full], [want]), 1.0e-5, f"{what}: full precision matches the GPU")
    assert_lt(
        relative_error([half], [want]),
        TOLERANCE,
        f"{what}: half precision is within tolerance"
    )
    want.free()
    full.free()
    half.free()
}

fn test_a_dense_model_exports_and_matches_the_gpu() -> void {
    if not here() { return }
    let model = Sequential(
        [
            Dense(64, activation: Activation.Relu),
            Dropout(0.5),
            Dense(32, activation: Activation.Gelu),
            Dense(16, activation: Activation.Silu),
            Dense(5, activation: Activation.Softmax),
        ]
    )
    model.build(20)
    for rows in [1, 7] {
        assert_devices_agree(model, random([rows, 20], rows), f"dense rows {rows}")
    }
    model.free()
}

fn test_channels_last_convolutions_pools_and_norms_export() -> void {
    if not here() { return }
    let model = image_model(
        [
            Conv2d(8, 3, padding: 1, activation: Activation.Relu),
            BatchNorm2d(relu: true),
            MaxPool2d(2),
            Conv2d(6, 3, stride: 2, padding: 1, activation: Activation.Tanh),
            AvgPool2d(2),
            Activate(Activation.LeakyRelu),
            Flatten(),
            Dense(12, activation: Activation.Sigmoid),
            LayerNorm(),
            Dense(3),
        ],
        16,
        3
    )
    assert_devices_agree(model, random([5, 16 * 16 * 3], 9), "convolutional")
    model.free()
}

class Doubled: Layer {
    var width: int

    pub fn init(self) { self.width = 0 }

    pub fn forward(self, x: Tensor) -> Tensor { return add(x, x) }

    pub fn parameters(self) -> list[Tensor] { return [] }

    pub fn build(self, input_units: int, rng: Random) -> void { self.width = input_units }

    pub fn output_width(self) -> int { return self.width }

    pub fn free(self) -> void { }
}

fn test_a_layer_core_ml_cannot_take_stays_on_the_gpu() -> void {
    if not here() { return }
    let model = image_model([Conv2d(4, 3, padding: 1), Flatten(), Doubled(), Dense(2)], 8, 3)
    let (program, why) = inference_program(model.layers, 2, [8, 8, 3], false)
    assert_true(program is null, "a layer of the caller's own is not one the exporter writes")
    assert_true(why is not null, "and it says why")
    let x = random([2, 8 * 8 * 3], 4)
    let want = model.predict(x, device: "gpu")
    for _call in 0..5 {
        let got = model.predict(x, device: "auto")
        assert_lt(relative_error([got], [want]), 1.0e-6, "auto answers on the GPU")
        got.free()
    }
    let refused = assert_throws(RuntimeError, fn() { model.predict(x, device: "ane") })
    assert_true(
        refused.message.contains("cannot run"),
        "an explicit neural engine call says it cannot"
    )
    want.free()
    model.free()
}

fn test_an_operation_the_exporter_lacks_refuses_the_program() -> void {
    if not here() { return }
    let builder = __prim__.graph_new()
    let x = __prim__.graph_input(builder, [4])
    let hot = __prim__.graph_onehot(builder, x, 3)
    let program = CoreMLProgram.of(builder, [x], [hot])
    __prim__.graph_free(builder)
    assert_true(program is not null, "the program is still taken")
    if program is null { return }
    let why = program.refusal()
    assert_true(why is not null, "but it refuses to be written")
    assert_throws(RuntimeError, fn() { program.compile(true) })
    let router = InferenceRouter(program, "test")
    assert_eq(router.route(), "gpu", "the router keeps such a model on the GPU")
    let feed = Tensor([4], [0.0, 1.0, 2.0, 1.0])
    let ran = router.run([feed], fn(given: list[Tensor]) -> list[Tensor] {
        return [given[0]]
    }, "auto")
    assert_true(ran[0] is feed, "auto ran the GPU path")
    router.free()
}

fn identical_program() -> CoreMLProgram? {
    let builder = __prim__.graph_new()
    let x = __prim__.graph_input(builder, [3, 8])
    let w = __prim__.graph_constant(builder, [float(i) * 0.01 for i in 0..32], [8, 4])
    let y = __prim__.graph_unary(builder, __prim__.graph_matmul(builder, x, w), 1)
    let program = CoreMLProgram.of(builder, [x], [y])
    __prim__.graph_free(builder)
    return program
}

fn test_a_compiled_program_is_cached_by_its_digest() -> void {
    if not here() { return }
    let first = identical_program()
    let second = identical_program()
    if first is null or second is null { return }
    assert_eq(first.digest(true), second.digest(true), "the same graph and weights digest alike")
    assert_true(first.digest(true) != first.digest(false), "the precision is part of the digest")
    let before = compile_count()
    let path = first.compile(true)
    assert_eq(compile_count(), before + 1, "the first compile is paid")
    let again = second.compile(true)
    assert_eq(again, path, "the second program finds the first one's compile")
    assert_eq(compile_count(), before + 1, "and pays nothing")
    assert_true(path.contains(first.digest(true)), "the cache is keyed by the digest")
    let runner = CoreMLRunner(path, CPU_ONLY)
    assert_eq(runner.output_shapes, [[3, 4]], "the compiled program has the graph's output")
    runner.close()
    first.free()
    second.free()
}

fn test_the_router_takes_the_faster_device_and_keeps_its_timing() -> void {
    if not here() { return }
    let program = identical_program()
    if program is null { return }
    let router = InferenceRouter(program, "test-timing")
    router.assume(2.0, 1.0)
    assert_eq(router.route(), "ane", "an engine twice as fast is taken")
    router.assume(1.0, 0.95)
    assert_eq(router.route(), "gpu", "one that barely wins is not")
    router.assume(1.0, 2.0, 0.3)
    assert_eq(router.route(), "cpu", "nor is it taken over a faster CPU")
    router.assume(1.0, 2.0)
    assert_eq(router.route(), "gpu", "an idle GPU that wins keeps its calls")
    let x = random([3, 8], 6)
    let slow = fn(given: list[Tensor]) -> list[Tensor] {
        sleep(Duration.from_millis(5))
        return [Tensor.zeros([3, 4])]
    }
    for _call in 0..2 * CHECK_EVERY { router.run([x], slow, "auto") }
    assert_eq(router.route(), "ane", "a GPU slowed past the engine sends its calls there")
    let quick = fn(given: list[Tensor]) -> list[Tensor] { return [Tensor([3, 4])] }
    for _call in 0..CHECK_EVERY { router.run([x], quick, "auto") }
    assert_eq(router.route(), "gpu", "and takes them back once it recovers")
    router.assume(5.0, 1.0)
    assert_eq(router.failed, null, "nothing failed on the way")
    assert_eq(router.route(), "ane", "an engine chosen on a busy GPU")
    for _call in 0..CHECK_EVERY { router.run([x], quick, "auto") }
    assert_eq(router.route(), "gpu", "gives the calls back when the GPU turns out faster")
    router.free()

    let measured = identical_program()
    if measured is null { return }
    let fed = random([3, 8], 2)
    let reference = CoreMLRunner(measured.compile(false), CPU_ONLY)
    let gpu_path = fn(given: list[Tensor]) -> list[Tensor] { return reference.run(given) }
    let deciding = InferenceRouter(measured, "test-persist")
    for _call in 0..4 { for t in deciding.run([fed], gpu_path, "auto") { t.free() } }
    deciding.settle([fed], gpu_path)
    assert_true(deciding.choice.len() > 0, "auto decided after its warm calls")
    assert_true(deciding.gpu_ms > 0.0, "and timed the GPU path")
    let again = identical_program()
    if again is null { return }
    let remembered = InferenceRouter(again, "test-persist")
    for _call in 0..4 { for t in remembered.run([fed], gpu_path, "auto") { t.free() } }
    remembered.settle([fed], gpu_path)
    assert_eq(remembered.choice, deciding.choice, "a later router reads the decision back")
    assert_eq(
        f"{remembered.gpu_ms:.4f}",
        f"{deciding.gpu_ms:.4f}",
        "with the timing it was made on"
    )
    deciding.free()
    remembered.free()
}

fn test_new_weights_are_exported_again() -> void {
    if not here() { return }
    let model = Sequential([Dense(4, activation: Activation.Relu), Dense(3)])
    model.build(5)
    let x = random([2, 5], 8)
    let before = model.predict(x, device: "cpu")
    var weights = model.get_weights()
    for (index, values) in weights.enumerate() {
        weights[index] = [v * 2.0 + 0.5 for v in values]
    }
    model.set_weights(weights)
    let want = model.predict(x, device: "gpu")
    let after = model.predict(x, device: "cpu")
    assert_lt(relative_error([after], [want]), 1.0e-5, "the program follows set_weights")
    assert_true(relative_error([before], [want]) > 1.0e-3, "and is not the old one")
    before.free()
    after.free()
    want.free()
    model.free()
}

fn assert_export_follows(model: Sequential, x: Tensor, before: Tensor, what: str) -> void {
    let after = model.predict(x, device: "cpu")
    let want = model.predict(x, device: "gpu")
    assert_lt(relative_error([after], [want]), 1.0e-5, f"the export follows {what}")
    assert_true(relative_error([before], [want]) > 1.0e-3, f"and is not the one from before {what}")
    after.free()
    want.free()
}

fn test_every_parameter_write_is_exported_again() -> void {
    if not here() { return }
    let model = Sequential([Dense(4), Dense(3)])
    model.build(5)
    let x = random([2, 5], 8)
    let params = model.layers[0].parameters()
    let weight = params[0]

    var before = model.predict(x, device: "cpu")
    for param in params { param.grad = Tensor.full(param.shape, 0.5) }
    SGD(learning_rate: 0.3).step(params)
    assert_export_follows(model, x, before, "an optimizer step")
    before.free()

    before = model.predict(x, device: "cpu")
    weight.upload([v * 3.0 for v in weight.download()])
    assert_export_follows(model, x, before, "an upload")
    before.free()

    before = model.predict(x, device: "cpu")
    let row = weight.view(4, [4])
    copy_into(Tensor.full([4], 2.0), row)
    row.free()
    assert_export_follows(model, x, before, "a copy into a view")
    before.free()

    before = model.predict(x, device: "cpu")
    weight.zero_()
    assert_export_follows(model, x, before, "zeroing")
    before.free()
    model.free()
}

fn test_a_strict_call_answers_in_full_precision() -> void {
    if not here() { return }
    let model = Sequential([Dense(64, activation: Activation.Gelu), Dense(64), Dense(8)])
    model.build(32)
    let x = random([16, 32], 5)
    for _call in 0..4 { model.predict(x).free() }
    let want = model.predict(x, device: "gpu")
    let strict = model.predict(x, strict: true)
    assert_eq(relative_error([strict], [want]), 0.0, "strict is the GPU's own answer")
    want.free()
    strict.free()
    model.free()
}

fn test_a_model_retrained_every_few_calls_never_exports() -> void {
    if not here() { return }
    let model = Sequential([Dense(512, activation: Activation.Relu), Dense(512), Dense(8)])
    model.build(256)
    let x = random([256, 256], 4)
    let before = compile_count()
    for round in 0..5 {
        model.set_weights(model.get_weights())
        for _call in 0..CHECK_EVERY // 3 { model.predict(x).free() }
        assert_eq(
            model.routed_shapes(),
            0,
            f"round {round}: ten calls between weight changes never pay for an export"
        )
    }
    assert_eq(compile_count(), before, "and nothing was compiled")
    model.free()
}

fn test_routers_are_kept_for_a_bounded_number_of_shapes() -> void {
    if not here() { return }
    let model = Sequential([Dense(6), Dense(2)])
    model.build(3)
    for rows in 1..MAX_ROUTERS + 4 {
        let x = random([rows, 3], rows)
        model.predict(x, device: "cpu").free()
        x.free()
    }
    assert_eq(model.routed_shapes(), MAX_ROUTERS, "the least recently used shapes are let go")
    model.free()
}

fn test_the_compiled_cache_is_trimmed_least_recently_used_first() -> void {
    if not here() { return }
    let dir = f"{temp_dir()}/jaithon-ane-prune-test-{pid()}-{realtime_ns()}"
    set_env("JAITHON_COREML_CACHE", dir)
    let first = identical_program()
    if first is null { return }
    let kept = first.compile(true)
    let builder = __prim__.graph_new()
    let x = __prim__.graph_input(builder, [2, 3])
    let other = CoreMLProgram.of(builder, [x], [__prim__.graph_unary(builder, x, 2)])
    __prim__.graph_free(builder)
    if other is null { return }
    assert_eq(prune_cache(), 0, "nothing goes while the cache is under its limit")
    set_env("JAITHON_COREML_CACHE_MB", "0")
    let newest = other.compile(true)
    set_env("JAITHON_COREML_CACHE_MB", "")
    assert_true(Path(newest).exists(), "the program just compiled stays")
    assert_true(not Path(kept).exists(), "the older one is evicted past the limit")
    let again = first.compile(true)
    assert_eq(again, kept, "an evicted program compiles again to the same place")
    first.free()
    other.free()
    set_env("JAITHON_COREML_CACHE", f"{temp_dir()}/jaithon-ane-test-{pid()}-{realtime_ns()}")
}
