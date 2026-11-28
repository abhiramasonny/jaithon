#: Exporting a model to Core ML and choosing where its inference runs.
#:
#: The full-precision program run on the CPU has to give back what the GPU
#: gives, to a few parts in a million: it is the same arithmetic in another
#: order, so anything more is an export bug. The half-precision program the
#: neural engine runs is held to the router's own tolerance instead.
import std.gpu as gpu
from std.os import pid, set_env, temp_dir
from std.test import assert_eq, assert_lt, assert_throws, assert_true
from jaitensor import Dataset, Sequential, Tensor
from jaitensor.ane import CoreMLProgram, CoreMLRunner, CPU_ONLY, InferenceRouter, TOLERANCE
from jaitensor.ane import CHECK_EVERY, compile_count, relative_error
from std.time import Duration, sleep
from jaitensor.infer import inference_program
from jaitensor.layers import Activate, Activation, BatchNorm2d, Conv2d, Dense, Dropout, Flatten
from jaitensor.layers import GroupNorm2d, LayerNorm, MaxPool2d, AvgPool2d
from jaitensor.losses import SparseCategoricalCrossentropy

fn here() -> bool {
    if not gpu.is_available() { return false }
    set_env("JAITHON_COREML_CACHE", f"{temp_dir()}/jaithon-ane-test-{pid()}")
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
    assert_lt(relative_error([half], [want]), TOLERANCE, f"{what}: half precision is within tolerance")
    want.free()
    full.free()
    half.free()
}

fn test_channels_last_convolutions_pools_and_norms_export() -> void {
    if not here() { return }
    let model = image_model([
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
    ], 16, 3)
    assert_devices_agree(model, random([5, 16 * 16 * 3], 9), "convolutional")
    model.free()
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
    assert_true(deciding.choice.len() > 0, "auto decided after its warm calls")
    assert_true(deciding.gpu_ms > 0.0, "and timed the GPU path")
    let again = identical_program()
    if again is null { return }
    let remembered = InferenceRouter(again, "test-persist")
    for _call in 0..4 { for t in remembered.run([fed], gpu_path, "auto") { t.free() } }
    assert_eq(remembered.choice, deciding.choice, "a later router reads the decision back")
    assert_eq(f"{remembered.gpu_ms:.4f}", f"{deciding.gpu_ms:.4f}", "with the timing it was made on")
    deciding.free()
    remembered.free()
}
