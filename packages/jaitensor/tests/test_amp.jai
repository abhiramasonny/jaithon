#: Mixed-precision training: dynamic loss scaling, half-precision gradients and
#: the one precision switch every route follows.
import jaitensor as jt
import jaitensor.gemm.half as half
import std.gpu as gpu
import std.math as math
from std.random import Random
from std.test import assert_eq, assert_near, assert_throws, assert_true
from jaitensor import Dataset, LossScaler, Sequential, Tensor
from jaitensor.compiled import compile_step, refusal, set_compiled_step
from jaitensor.host import set_host_route
from jaitensor.ops.attention_half import half_attention_ok
from jaitensor.layers import Activation, Conv2d, Dense, Flatten, Layer, MaxPool2d
from jaitensor.optimizers import Adam, Optimizer, SGD, prepare_state, steps_taken

fn ready() -> bool { return jt.is_available() and half.supported() }

fn device_tensor(shape: list[int], seed: int) -> Tensor {
    let tensor = Tensor(shape)
    tensor.buffer().fill_uniform(-1.0, 1.0, seed)
    return tensor
}

fn test_the_scale_backs_off_on_overflow_and_grows_after_clean_steps() -> void {
    let scaler = LossScaler(init_scale: 1024.0, growth_interval: 3)
    defer { scaler.free() }
    scaler.update(true)
    scaler.update(true)
    assert_eq(scaler.scale, 1024.0)
    scaler.update(true)
    assert_eq(scaler.scale, 2048.0)
    assert_eq(scaler.clean_steps, 0)
    scaler.update(true)
    scaler.update(false)
    assert_eq(scaler.scale, 1024.0)
    assert_eq(scaler.clean_steps, 0)
    assert_eq(scaler.skipped_steps, 1)
    assert_throws(ValueError, || LossScaler(init_scale: 0.0))
    assert_throws(ValueError, || LossScaler(backoff_factor: 1.0))
}

fn test_set_mixed_precision_is_the_matmul_precision_switch() -> void {
    if not gpu.is_available() { return }
    jt.set_mixed_precision(true)
    assert_eq(jt.matmul_precision(), "fp16")
    assert_eq(jt.matmul_precision(backward: true), "fp32")
    assert_true(gpu.mixed_precision(), "the graph routes did not follow")
    assert_true(jt.mixed_precision(), "mixed_precision() disagrees")
    jt.set_matmul_precision("bf16")
    assert_true(not gpu.mixed_precision(), "bfloat16 is not the float16 graph flag")
    assert_true(jt.mixed_precision(), "bfloat16 is a mixed precision")
    jt.set_mixed_precision(false)
    assert_eq(jt.matmul_precision(), "fp32")
    assert_true(not gpu.mixed_precision(), "switching off left the graph flag on")
    jt.set_matmul_precision("fp16", backward: "bf16")
    assert_eq(jt.matmul_precision(backward: true), "bf16")
    jt.set_matmul_precision("fp32")
}

fn test_a_scaled_backward_runs_its_products_in_the_forward_precision() -> void {
    jt.set_matmul_precision("fp16")
    defer { jt.set_matmul_precision("fp32") }
    assert_eq(half.default_precision(backward: true), "fp32")
    half.enter_scaled_backward()
    assert_eq(half.default_precision(backward: true), "fp16")
    half.leave_scaled_backward()
    assert_eq(half.default_precision(backward: true), "fp32")
    jt.set_matmul_precision("fp16", backward: "fp32")
    half.enter_scaled_backward()
    assert_eq(half.default_precision(backward: true), "fp32")
    half.leave_scaled_backward()
}

fn test_a_live_scaler_lets_ops_that_choose_at_forward_time_go_half() -> void {
    jt.set_matmul_precision("fp16")
    defer { jt.set_matmul_precision("fp32") }
    let ok_before = half_attention_ok(256, 256, 4, 64, false, "fp16")
    let scaler = LossScaler()
    assert_eq(half.default_precision(backward: true), "fp16")
    let ok_with = half_attention_ok(256, 256, 4, 64, false, "fp16")
    scaler.free()
    scaler.free()
    assert_eq(half.default_precision(backward: true), "fp32")
    assert_true(not ok_before, "half attention without a scaler or a half backward")
    assert_eq(ok_with, half.supported("fp16"))
}

fn stepped(scaler: LossScaler, optimizer: Optimizer, params: list[Tensor]) -> bool {
    let before = scaler.skipped_steps
    scaler.step(optimizer, params).free()
    scaler.settle()
    return scaler.skipped_steps == before
}

fn product_grads(scaler: LossScaler?, forward: str) -> list[float] {
    jt.set_matmul_precision(forward)
    defer { jt.set_matmul_precision("fp32") }
    let a = device_tensor([256, 320], 81)
    let b = device_tensor([320, 288], 82)
    a.requires_grad = true
    b.requires_grad = true
    let product = jt.matmul(a, b)
    let total = jt.sum(product)
    let held = if scaler is not null { scaler.backward(total) } else { total.backward() }
    if scaler is not null { stepped(scaler, SGD(learning_rate: 1.0e-30), [a, b]) }
    let grad = a.grad
    let values = if grad is not null { grad.download() } else { [] }
    for tensor in held { tensor.free() }
    for tensor in [total, product, a, b] { tensor.free() }
    return values
}

fn test_scaling_and_unscaling_a_float32_backward_changes_nothing() -> void {
    if not jt.is_available() { return }
    let scaler = LossScaler(init_scale: 4096.0)
    defer { scaler.free() }
    assert_eq(product_grads(scaler, "fp32"), product_grads(null, "fp32"))
}

fn test_a_scaled_backward_gives_half_precision_gradients_close_to_float32() -> void {
    if not ready() { return }
    let wide = product_grads(null, "fp32")
    let kept = product_grads(null, "fp16")
    let scaler = LossScaler(init_scale: 1024.0)
    defer { scaler.free() }
    let narrow = product_grads(scaler, "fp16")
    assert_eq(kept, wide)
    assert_true(narrow != wide, "the scaled backward stayed float32")
    for i in 0..wide.len() {
        assert_true(
            math.fabs(narrow[i] - wide[i]) < 0.05,
            f"grad {i}: {narrow[i]} against {wide[i]}"
        )
    }
}

fn test_an_infinite_gradient_skips_the_step_and_halves_the_scale() -> void {
    if not jt.is_available() { return }
    let weight = Tensor([4], [1.0, 2.0, 3.0, 4.0])
    weight.requires_grad = true
    defer { weight.free() }
    let optimizer = Adam(learning_rate: 0.1)
    let scaler = LossScaler(init_scale: 8.0)
    defer { scaler.free() }

    weight.grad = Tensor([4], [8.0, 8.0, math.INF, 8.0])
    assert_true(not stepped(scaler, optimizer, [weight]), "an infinite gradient was stepped on")
    assert_eq(weight.download(), [1.0, 2.0, 3.0, 4.0])
    assert_eq(steps_taken(weight), 0)
    assert_eq(scaler.scale, 4.0)
    assert_eq(scaler.skipped_steps, 1)

    let stale = weight.grad
    if stale is not null { stale.free() }
    weight.grad = Tensor([4], [4.0, 4.0, 4.0, 4.0])
    assert_true(stepped(scaler, optimizer, [weight]), "a finite gradient was skipped")
    let moved = weight.download()
    assert_near(moved[0], 0.9, 1e-5, "Adam's first step moves by the rate")
    assert_eq(steps_taken(weight), 1)
    let last = weight.grad
    if last is not null { last.free() }
    weight.grad = null
}

let BATCH = 32
let SIDE = 8
let CHANNELS = 3
let CLASSES = 5

fn convolutional(seed: int) -> list[Layer] {
    let rng = Random.with_seed(seed)
    let layers: list[Layer] = [
        Conv2d(
            16,
            3,
            padding: 1,
            in_channels: CHANNELS,
            activation: Activation.Relu
        ),
        MaxPool2d(2),
        Flatten(),
        Dense(64, activation: Activation.Relu),
        Dense(CLASSES, activation: Activation.Linear),
    ]
    var current = [SIDE, SIDE, CHANNELS]
    for layer in layers {
        layer.build_from_shape(current, rng)
        current = layer.output_shape()
    }
    return layers
}

fn batch() -> tuple[Tensor, Tensor] {
    let x = Tensor([BATCH, SIDE, SIDE, CHANNELS])
    x.buffer().fill_uniform(-1.0, 1.0, 3)
    var labels: list[float] = []
    for index in 0..BATCH { labels.push(float(index % CLASSES)) }
    return (x, Tensor([BATCH], labels))
}

fn values_of(layers: list[Layer]) -> list[list[float]] {
    var out: list[list[float]] = []
    for layer in layers {
        for param in layer.parameters() { out.push(param.download()) }
    }
    return out
}

fn params_of(layers: list[Layer]) -> list[Tensor] {
    var out: list[Tensor] = []
    for layer in layers { out.extend(layer.parameters()) }
    return out
}

fn free_layers(layers: list[Layer]) -> void {
    for layer in layers { layer.free() }
}

fn test_a_compiled_step_skips_an_overflowing_step_on_the_device() -> void {
    if not ready() { return }
    let (x, y) = batch()
    defer { x.free() }
    defer { y.free() }
    jt.set_matmul_precision("fp16")
    defer { jt.set_matmul_precision("fp32") }
    let layers = convolutional(5)
    defer { free_layers(layers) }
    let params = params_of(layers)
    prepare_state(params, [0.01, 0.9, 0.999, 1.0e-7], 1)
    let before = values_of(layers)
    let scaler = LossScaler(init_scale: 2.0 ** 126.0, growth_interval: 4)
    defer { scaler.free() }
    let step = compile_step(
        layers,
        [BATCH, SIDE, SIDE, CHANNELS],
        CLASSES,
        0.01,
        adam: true,
        shared_state: true,
        scaler: scaler
    )
    assert_true(step is not null, f"would not compile: {refusal()}")
    if step is null { return }
    step.resume()
    step.run(x, y)
    step.settle()
    assert_eq(values_of(layers), before)
    assert_eq(steps_taken(params[0]), 0)
    assert_eq(scaler.scale, 2.0 ** 125.0)
    assert_eq(scaler.skipped_steps, 1)

    scaler.set_state([1024.0, 0.0, 0.0])
    step.resume()
    let first = step.run(x, y)
    var last = first
    for _ in 0..20 { last = step.run(x, y) }
    step.settle()
    step.free()
    assert_true(values_of(layers) != before, "a finite step left the weights alone")
    assert_eq(steps_taken(params[0]), 21)
    assert_eq(scaler.skipped_steps, 0)
    assert_eq(scaler.scale, 1024.0 * 2.0 ** 5.0)
    assert_true(last < first, f"the scaled half step is not learning: {first} to {last}")
}

fn test_a_scaled_float32_compiled_step_matches_the_unscaled_one() -> void {
    if not jt.is_available() { return }
    let (x, y) = batch()
    defer { x.free() }
    defer { y.free() }
    fn run(scaler: LossScaler?) -> list[list[float]] {
        let layers = convolutional(9)
        defer { free_layers(layers) }
        let step = compile_step(
            layers,
            [BATCH, SIDE, SIDE, CHANNELS],
            CLASSES,
            0.05,
            momentum: 0.9,
            scaler: scaler
        )
        if step is null { throw RuntimeError(f"would not compile: {refusal()}") }
        step.resume()
        for _ in 0..5 { step.run(x, y) }
        step.free()
        return values_of(layers)
    }
    let scaler = LossScaler(init_scale: 256.0)
    defer { scaler.free() }
    let plain = run(null)
    let scaled = run(scaler)
    for (index, values) in plain.enumerate() {
        for i in 0..values.len() {
            assert_near(
                scaled[index][i],
                values[i],
                1e-5 + 1e-5 * math.fabs(values[i]),
                f"param {index}[{i}]"
            )
        }
    }
}

fn test_a_bfloat16_compiled_step_trains() -> void {
    if not jt.is_available() or not half.supported("bf16") { return }
    let (x, y) = batch()
    defer { x.free() }
    defer { y.free() }
    jt.set_matmul_precision("bf16")
    defer { jt.set_matmul_precision("fp32") }
    let layers = convolutional(5)
    defer { free_layers(layers) }
    let step = compile_step(layers, [BATCH, SIDE, SIDE, CHANNELS], CLASSES, 0.05)
    assert_true(step is not null, f"would not compile: {refusal()}")
    if step is null { return }
    let first = step.run(x, y)
    var last = first
    for _ in 0..10 { last = step.run(x, y) }
    step.free()
    assert_true(math.is_finite(last) and last < first, f"bf16 step: {first} to {last}")
}

fn rows(samples: int, width: int) -> Dataset {
    let rng = Random.with_seed(4)
    var features: list[float] = []
    var labels: list[float] = []
    for index in 0..samples {
        let label = index % 4
        for column in 0..width {
            let signal = if column % 4 == label { 1.0 } else { 0.0 }
            features.push(signal + 0.3 * (rng.next_float() - 0.5))
        }
        labels.push(float(label))
    }
    return Dataset(Tensor([samples, width], features), Tensor([samples], labels))
}

fn test_mixed_precision_fit_uses_a_scaler_on_the_compiled_route() -> void {
    if not ready() { return }
    let data = rows(1000, 64)
    defer { data.free() }
    let model = Sequential(
        [
            Dense(256, activation: Activation.Relu),
            Dense(256, activation: Activation.Relu),
            Dense(4, activation: Activation.Softmax),
        ]
    )
    defer { model.free() }
    model.compile(optimizer: SGD(learning_rate: 0.05, momentum: 0.9), mixed_precision: true)
    defer { jt.set_matmul_precision("fp32") }
    let history = model.fit(data, epochs: 4, batch_size: 128, verbose: false, plot_path: null)
    assert_eq(model.training_route(), "compiled")
    let scaler = model.loss_scaler()
    assert_true(scaler is not null, "a float16 fit made no scaler")
    assert_true(history.loss[3] < history.loss[0] * 0.5, f"loss {history.loss}")
    let scored = model.evaluate(data)
    assert_true(scored.accuracy > 95.0, f"accuracy {scored.accuracy}")
}

fn test_mixed_precision_fit_keeps_the_fused_route_in_float16() -> void {
    if not ready() { return }
    let host_was = set_host_route(0)
    defer { set_host_route(host_was) }
    let data = rows(1024, 784)
    defer { data.free() }
    let model = Sequential(
        [
            Dense(256, activation: Activation.Relu),
            Dense(4, activation: Activation.Softmax),
        ]
    )
    defer { model.free() }
    model.compile(optimizer: SGD(learning_rate: 0.05, momentum: 0.9), mixed_precision: true)
    defer { jt.set_matmul_precision("fp32") }
    let history = model.fit(data, epochs: 3, batch_size: 128, verbose: false, plot_path: null)
    assert_eq(model.training_route(), "fused-mlp")
    assert_true(gpu.mixed_precision(), "the fused graphs were not asked for float16")
    assert_true(history.loss[2] < history.loss[0], f"loss {history.loss}")
}

fn test_compile_without_mixed_precision_keeps_the_global_setting() -> void {
    if not jt.is_available() { return }
    jt.set_matmul_precision("bf16")
    defer { jt.set_matmul_precision("fp32") }
    let model = Sequential([Dense(4, activation: Activation.Softmax)])
    defer { model.free() }
    model.compile()
    assert_eq(jt.matmul_precision(), "bf16")
    assert_true(model.loss_scaler() is null, "bfloat16 needs no scaler")
    model.compile(mixed_precision: false)
    assert_eq(jt.matmul_precision(), "fp32")
}

fn test_an_eager_overflow_backs_the_scale_off_until_the_step_is_finite() -> void {
    if not ready() { return }
    jt.set_matmul_precision("fp16")
    defer { jt.set_matmul_precision("fp32") }
    let a = device_tensor([256, 320], 81)
    let b = device_tensor([320, 288], 82)
    defer { a.free() }
    defer { b.free() }
    a.requires_grad = true
    let scaler = LossScaler()
    defer { scaler.free() }
    let optimizer = SGD(learning_rate: 1.0e-6)
    var taken = false
    var tries = 0
    while not taken and tries < 20 {
        let product = jt.matmul(a, b)
        let total = jt.sum(product)
        let held = scaler.backward(total)
        taken = stepped(scaler, optimizer, [a])
        for tensor in held { tensor.free() }
        total.free()
        product.free()
        let grad = a.grad
        if grad is not null { grad.free() }
        a.grad = null
        tries += 1
    }
    assert_true(taken, "the scale never came down far enough")
    assert_true(scaler.skipped_steps >= 1, "65536 times a unit seed should overflow float16")
    assert_eq(scaler.scale, 65536.0 * 0.5 ** float(scaler.skipped_steps))
}

fn test_mixed_precision_fit_scales_on_the_eager_routes() -> void {
    if not ready() { return }
    let data = rows(1000, 64)
    defer { data.free() }
    set_compiled_step(false)
    defer { set_compiled_step(true) }
    let model = Sequential(
        [
            Dense(256, activation: Activation.Relu),
            Dense(256, activation: Activation.Relu),
            Dense(4, activation: Activation.Softmax),
        ]
    )
    defer { model.free() }
    model.compile(optimizer: SGD(learning_rate: 0.05, momentum: 0.9), mixed_precision: true)
    defer { jt.set_matmul_precision("fp32") }
    let history = model.fit(data, epochs: 4, batch_size: 128, verbose: false, plot_path: null)
    let route = model.training_route()
    assert_true(route == "static" or route == "autograd", f"route {route}")
    assert_true(model.loss_scaler() is not null, "no scaler")
    assert_true(history.loss[3] < history.loss[0] * 0.5, f"loss {history.loss}")
}
