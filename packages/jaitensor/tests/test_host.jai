#: The CPU route (`jaitensor.host`): a small model trained, evaluated and run
#: through Accelerate lands where the GPU routes land, and moves between the
#: two without losing its optimizer state.
import jaitensor as jt
import std.gpu as gpu
import std.math
from std.random import Random
from std.test import assert_eq, assert_near, assert_true
from jaitensor import Dataset, Optimizer, Sequential, Tensor
from jaitensor.host import host_chain_wins, set_host_route
from jaitensor.layers import Activation, Dense, Embedding, Flatten
from jaitensor.losses import SparseCategoricalCrossentropy
from jaitensor.optimizers import SGD

fn rows_of(samples: int, width: int, classes: int, seed: int) -> Dataset {
    let rng = Random.with_seed(seed)
    var features: list[float] = []
    var labels: list[float] = []
    for sample in 0..samples {
        let kind = sample % classes
        for slot in 0..width {
            let signal = if slot % classes == kind { 1.0 } else { 0.0 }
            features.push(signal + (rng.next_float() - 0.5) * 0.4)
        }
        labels.push(float(kind))
    }
    return Dataset(Tensor([samples, width], features), Tensor([samples], labels))
}

fn optimizer_named(name: str) -> Optimizer {
    if name == "adam" { return jt.Adam(learning_rate: 0.01) }
    if name == "adam-decay" { return jt.Adam(learning_rate: 0.01, weight_decay: 0.01) }
    if name == "adamw" { return jt.AdamW(learning_rate: 0.01, weight_decay: 0.05) }
    if name == "momentum" { return SGD(learning_rate: 0.05, momentum: 0.9) }
    if name == "nesterov" { return SGD(learning_rate: 0.05, momentum: 0.9, nesterov: true) }
    if name == "sgd-decay" { return SGD(learning_rate: 0.1, weight_decay: 0.01) }
    return SGD(learning_rate: 0.1)
}

fn small_model(head: Activation) -> Sequential {
    return Sequential(
        [
            Dense(16, activation: Activation.Tanh),
            Dense(8, activation: Activation.Relu),
            Dense(6, activation: Activation.Sigmoid),
            Dense(3, activation: head),
        ]
    )
}

fn assert_all_near(
    actual: list[float],
    expected: list[float],
    tolerance: float,
    what: str
) -> void {
    assert_eq(actual.len(), expected.len(), what)
    for (index, value) in actual.enumerate() {
        let scale = max(1.0, math.fabs(expected[index]))
        assert_true(
            math.fabs(value - expected[index]) <= tolerance * scale,
            f"{what}[{index}]: {value} against {expected[index]}"
        )
    }
}

fn weights_of(model: Sequential) -> list[float] {
    var flat: list[float] = []
    for values in model.get_weights() { flat.extend(values) }
    return flat
}

#: One fit per policy, the same model and data each time: the losses, the
#: validation losses and the trained weights agree, for every update rule
#: the CPU route runs, with a short last batch (70 rows in 16s).
fn test_the_host_route_trains_to_where_the_gpu_routes_do() -> void {
    if not gpu.is_available() { return }
    let was = set_host_route(1)
    defer { set_host_route(was) }
    for name in ["sgd", "momentum", "nesterov", "sgd-decay", "adam", "adam-decay", "adamw"] {
        var losses: list[list[float]] = []
        var validations: list[list[float]] = []
        var weights: list[list[float]] = []
        for policy in [0, 2] {
            set_host_route(policy)
            let data = rows_of(70, 6, 3, 5)
            let held = rows_of(21, 6, 3, 6)
            let model = small_model(Activation.Linear)
            model.compile(
                optimizer: optimizer_named(name),
                loss: SparseCategoricalCrossentropy(from_logits: true)
            )
            let history = model.fit(
                data,
                epochs: 4,
                batch_size: 16,
                verbose: false,
                validation_data: held,
                plot_path: null
            )
            assert_eq(model.training_route() == "host", policy == 2, f"{name} policy {policy}")
            losses.push(history.loss)
            validations.push(history.val_loss)
            weights.push(weights_of(model))
            model.free()
            data.free()
            held.free()
        }
        assert_all_near(losses[1], losses[0], 1e-4, f"{name} loss")
        assert_all_near(validations[1], validations[0], 1e-4, f"{name} validation loss")
        assert_all_near(weights[1], weights[0], 1e-4, f"{name} weights")
    }
}

#: An embedding, a flatten and dense layers predict on the CPU route as on the
#: GPU, one row at a time as a generation loop asks.
fn test_an_embedding_model_predicts_one_row_at_a_time_on_the_host() -> void {
    if not gpu.is_available() { return }
    let was = set_host_route(0)
    defer { set_host_route(was) }
    let model = Sequential(
        [
            Embedding(11, 5),
            Flatten(),
            Dense(12, activation: Activation.Gelu),
            Dense(11, activation: Activation.Softmax),
        ]
    )
    model.compile(optimizer: SGD(), loss: SparseCategoricalCrossentropy())
    model.build(4)
    let context = Tensor([1, 4], [3.0, 0.0, 10.0, 7.0])
    var rows: list[list[float]] = []
    for policy in [0, 2] {
        set_host_route(policy)
        let scores = model.predict(context)
        rows.push(scores.download())
        scores.free()
    }
    assert_all_near(rows[1], rows[0], 1e-5, "embedding predict")
    var total = 0.0
    for value in rows[1] { total += value }
    assert_near(total, 1.0, 1e-5)
    context.free()
    model.free()
}
