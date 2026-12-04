#: A dense training step recorded once and replayed, against the eager path.
#:
#: The replay runs the eager path's own products, so twelve steps of it have
#: to land where twelve eager steps do, for every optimizer it carries.
import jaitensor as jt
import std.gpu as gpu
from std.random import Random
from std.test import assert_eq, assert_near, assert_true
from jaitensor import Dataset, Tensor
from jaitensor.layers import Activation, Dense, Flatten, Layer
from jaitensor.losses import SparseCategoricalCrossentropy
from jaitensor.optimizers import Optimizer, SGD, prepare_state, set_steps_taken, steps_taken
from jaitensor.compiled import set_flat_policy
from jaitensor.host import set_host_route
from jaitensor.replay import replay_refusal, replay_step, set_replay_step

let BATCH = 16
let WIDTH = 12
let CLASSES = 5
let RATE = 0.05

fn stack(seed: int, hidden: Activation) -> list[Layer] {
    let rng = Random.with_seed(seed)
    let layers: list[Layer] = [
        Flatten(),
        Dense(20, activation: hidden),
        Dense(8, activation: hidden),
        Dense(CLASSES, activation: Activation.Linear),
    ]
    var current = [WIDTH]
    for layer in layers {
        layer.build_from_shape(current, rng)
        current = layer.output_shape()
    }
    return layers
}

fn batch(seed: int) -> tuple[Tensor, Tensor] {
    let x = Tensor([BATCH, WIDTH])
    x.buffer().fill_uniform(-1.0, 1.0, seed)
    var labels: list[float] = []
    for index in 0..BATCH { labels.push(float((index * 3 + seed) % CLASSES)) }
    return (x, Tensor([BATCH], labels))
}

fn parameters_of(layers: list[Layer]) -> list[Tensor] {
    var params: list[Tensor] = []
    for layer in layers {
        for param in layer.parameters() { params.push(param) }
    }
    return params
}

fn eager(layers: list[Layer], optimizer: Optimizer, steps: int) -> list[float] {
    let loss = SparseCategoricalCrossentropy(from_logits: true)
    let params = parameters_of(layers)
    prepare_state(params, optimizer.settings(), optimizer.kind())
    var losses: list[float] = []
    for index in 0..steps {
        let (x, y) = batch(index % 3 + 1)
        var carried = x
        for layer in layers { carried = layer.forward(carried) }
        let value = loss.forward(carried, y)
        losses.push(value.download()[0])
        value.backward()
        optimizer.step(params)
        for param in params { param.grad = null }
    }
    return losses
}

fn replayed(layers: list[Layer], optimizer: Optimizer, steps: int) -> list[float] {
    let settings = optimizer.settings()
    let step = if optimizer.kind() == 1 {
        replay_step(layers, [BATCH, WIDTH], CLASSES, settings[0], adam: true, beta1: settings[1], beta2: settings[2], epsilon: settings[3])
    } else {
        replay_step(layers, [BATCH, WIDTH], CLASSES, settings[0], settings[1], settings[2] > 0.5)
    }
    assert_true(step is not null, f"would not record: {replay_refusal()}")
    var losses: list[float] = []
    for index in 0..steps {
        let (x, y) = batch(index % 3 + 1)
        losses.push(step.run(x, y))
    }
    step.free()
    return losses
}

fn agree(optimizer: fn() -> Optimizer, hidden: Activation, name: str) -> void {
    let through_replay = stack(7, hidden)
    let through_eager = stack(7, hidden)
    let got = replayed(through_replay, optimizer(), 12)
    let want = eager(through_eager, optimizer(), 12)
    for index in 0..got.len() {
        assert_near(got[index], want[index], 1e-5, f"{name}: loss of step {index}")
    }
    let mine = parameters_of(through_replay)
    let theirs = parameters_of(through_eager)
    for (index, param) in mine.enumerate() {
        let a = param.download()
        let b = theirs[index].download()
        for slot in 0..a.len() {
            assert_near(a[slot], b[slot], 1e-5, f"{name}: parameter {index} slot {slot}")
        }
    }
}

fn test_plain_descent_lands_where_the_eager_path_does() -> void {
    if not gpu.is_available() { return }
    agree(|| SGD(learning_rate: RATE), Activation.Relu, "sgd relu")
    agree(|| SGD(learning_rate: RATE), Activation.Tanh, "sgd tanh")
    agree(|| SGD(learning_rate: RATE), Activation.Sigmoid, "sgd sigmoid")
}

fn test_momentum_and_nesterov_carry_their_velocity() -> void {
    if not gpu.is_available() { return }
    agree(|| SGD(learning_rate: RATE, momentum: 0.9), Activation.Relu, "momentum")
    agree(|| SGD(learning_rate: RATE, momentum: 0.9, nesterov: true), Activation.Relu, "nesterov")
}

fn test_adam_counts_its_steps_on_the_device() -> void {
    if not gpu.is_available() { return }
    agree(|| jt.Adam(learning_rate: 0.01), Activation.Relu, "adam")
}

#: Adam's count is the optimizer table's while the step shares its state: a
#: step that resumes from it and settles back leaves the count advanced.
fn test_a_shared_adam_count_survives_resume_and_settle() -> void {
    if not gpu.is_available() { return }
    let layers = stack(3, Activation.Relu)
    let params = parameters_of(layers)
    let optimizer = jt.Adam(learning_rate: 0.01)
    prepare_state(params, optimizer.settings(), optimizer.kind())
    set_steps_taken(params, 4)
    let step = replay_step(layers, [BATCH, WIDTH], CLASSES, 0.01, adam: true, shared_state: true)
    assert_true(step is not null, f"would not record: {replay_refusal()}")
    step.resume()
    for index in 0..3 {
        let (x, y) = batch(index + 1)
        let _ = step.run(x, y)
    }
    step.settle()
    assert_eq(steps_taken(params[0]), 7)
    step.free()
}

fn test_a_stack_it_cannot_replay_is_refused_with_a_reason() -> void {
    if not gpu.is_available() { return }
    let layers = stack(2, Activation.Gelu)
    let step = replay_step(layers, [BATCH, WIDTH], CLASSES, RATE)
    assert_true(step is null, "a gelu stack should keep the graph")
    let why = replay_refusal() ?? ""
    assert_true(why.contains("activation"), f"refused for {why}")
    let was = set_replay_step(false)
    assert_true(replay_step(stack(2, Activation.Relu), [BATCH, WIDTH], CLASSES, RATE) is null)
    set_replay_step(was)
}

#: A step records once and replays many times; a batch of the wrong size is
#: an error rather than a read past its buffers.
fn test_a_batch_of_another_size_is_rejected() -> void {
    if not gpu.is_available() { return }
    let step = replay_step(stack(2, Activation.Relu), [BATCH, WIDTH], CLASSES, RATE)
    assert_true(step is not null, f"would not record: {replay_refusal()}")
    assert_true(step.length() > 0)
    let small = Tensor([BATCH - 1, WIDTH])
    let labels = Tensor([BATCH - 1])
    var refused = false
    try {
        step.step_into(small, labels, Tensor([BATCH, CLASSES]), Tensor([1]))
    } catch _error: ValueError {
        refused = true
    }
    assert_true(refused)
    step.free()
}

#: A step whose products are big enough that the graph's run faster keeps
#: the graph.
fn test_a_large_step_is_left_to_the_graph() -> void {
    if not gpu.is_available() { return }
    let rng = Random.with_seed(5)
    let layers: list[Layer] = [
        Dense(2048, activation: Activation.Relu),
        Dense(2048, activation: Activation.Relu),
        Dense(CLASSES),
    ]
    var current = [WIDTH]
    for layer in layers {
        layer.build_from_shape(current, rng)
        current = layer.output_shape()
    }
    assert_true(replay_step(layers, [BATCH, WIDTH], CLASSES, RATE) is null)
    let why = replay_refusal() ?? ""
    assert_true(why.contains("multiply-adds"), f"refused for {why}")
}

fn learnable_rows(samples: int, width: int, classes: int, seed: int) -> Dataset {
    let rng = Random.with_seed(seed)
    var features: list[float] = []
    var labels: list[float] = []
    for sample in 0..samples {
        let kind = sample % classes
        for slot in 0..width {
            let signal = if slot % classes == kind { 1.0 } else { 0.0 }
            features.push(signal + (rng.next_float() - 0.5) * 0.2)
        }
        labels.push(float(kind))
    }
    return Dataset(Tensor([samples, width], features), Tensor([samples], labels))
}

fn optimizer_named(name: str) -> Optimizer {
    if name == "adam" { return jt.Adam(learning_rate: 0.01) }
    if name == "momentum" { return SGD(learning_rate: 0.05, momentum: 0.9) }
    return SGD(learning_rate: 0.1)
}

#: `fit` takes the replayed step where the model allows it, and over several
#: epochs, a short last batch included, lands where the graph does.
fn test_fit_replays_and_agrees_with_the_graph() -> void {
    if not gpu.is_available() { return }
    let host_was = set_host_route(0)
    defer { set_host_route(host_was) }
    let policy = set_flat_policy(2)
    defer { set_flat_policy(policy) }
    let replay_was = set_replay_step(true)
    defer { set_replay_step(replay_was) }
    for name in ["sgd", "momentum", "adam"] {
        var seen: list[list[float]] = []
        for replaying in [true, false] {
            set_replay_step(replaying)
            let data = learnable_rows(120, 20, 4, 9)
            let model = jt.Sequential(
                [
                    Dense(32, activation: Activation.Relu),
                    Dense(16, activation: Activation.Relu),
                    Dense(4, activation: Activation.Softmax),
                ]
            )
            model.compile(optimizer: optimizer_named(name), loss: SparseCategoricalCrossentropy())
            let history = model.fit(
                data,
                epochs: 6,
                batch_size: 32,
                verbose: false,
                plot_path: null
            )
            assert_eq(model.training_route(), "compiled", f"{name} took the wrong path")
            if replaying {
                assert_true(replay_refusal() is null, f"{name} did not replay: {replay_refusal()}")
            }
            seen.push(history.loss)
            model.free()
            data.free()
        }
        for (index, value) in seen[0].enumerate() {
            assert_near(value, seen[1][index], 1e-4, f"{name} epoch {index}")
        }
        assert_true(seen[0][5] < seen[0][0] * 0.5, f"{name} is not learning: {seen[0]}")
    }
}
