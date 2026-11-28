#: The CPU route (`jaitensor.host`): a small model trained, evaluated and run
#: through Accelerate lands where the GPU routes land, and moves between the
#: two without losing its optimizer state.
import jaitensor as jt
import std.gpu as gpu
import std.math
from std.random import Random
from std.test import assert_eq, assert_near, assert_true, assert_throws
from jaitensor import Dataset, Optimizer, Sequential, Tensor
from jaitensor.host import host_chain_wins, set_host_route
from jaitensor.layers import Activation, Dense, Embedding, Flatten
from jaitensor.losses import SparseCategoricalCrossentropy
from jaitensor.optimizers import SGD
import std.gpu.host as accel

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

fn tokens_of(samples: int, span: int, vocab: int, seed: int) -> Dataset {
    let rng = Random.with_seed(seed)
    var features: list[float] = []
    var labels: list[float] = []
    for _sample in 0..samples {
        var last = 0
        for _slot in 0..span {
            last = rng.next_int() % vocab
            features.push(float(last))
        }
        labels.push(float((last + 1) % vocab))
    }
    return Dataset(Tensor([samples, span], features), Tensor([samples], labels))
}

fn token_model(vocab: int, head: Activation) -> Sequential {
    return Sequential(
        [
            Embedding(vocab, 4),
            Dense(16, activation: Activation.Relu),
            Dense(vocab, activation: head),
        ]
    )
}

#: A language model whose first layer is an embedding trains on the CPU route
#: to where the GPU route takes it: the table's gradient is the scatter of
#: the first dense layer's input gradient, so the table moves the same way.
fn test_an_embedding_model_trains_on_the_host_as_on_the_gpu() -> void {
    if not gpu.is_available() { return }
    let was = set_host_route(0)
    defer { set_host_route(was) }
    for (name, head) in [("adam", Activation.Softmax), ("momentum", Activation.Linear)] {
        var losses: list[list[float]] = []
        var weights: list[list[float]] = []
        for policy in [0, 2] {
            set_host_route(policy)
            let data = tokens_of(70, 5, 9, 21)
            let held = tokens_of(20, 5, 9, 22)
            let model = token_model(9, head)
            model.compile(
                optimizer: optimizer_named(name),
                loss: SparseCategoricalCrossentropy(from_logits: head == Activation.Linear)
            )
            let history = model.fit(
                data,
                epochs: 3,
                batch_size: 16,
                verbose: false,
                validation_data: held,
                plot_path: null
            )
            assert_eq(model.training_route() == "host", policy == 2, f"{name} policy {policy}")
            var seen = [value for value in history.loss]
            seen.extend(history.val_loss)
            losses.push(seen)
            weights.push(weights_of(model))
            model.free()
            data.free()
            held.free()
        }
        assert_all_near(losses[1], losses[0], 1e-4, f"{name} embedding losses")
        assert_all_near(weights[1], weights[0], 1e-4, f"{name} embedding weights")
    }
}

#: The cost model takes a small embedding model to the CPU by itself.
fn test_the_cost_model_trains_a_small_embedding_model_on_the_host() -> void {
    if not gpu.is_available() { return }
    let was = set_host_route(1)
    defer { set_host_route(was) }
    let data = tokens_of(64, 8, 27, 31)
    let model = token_model(27, Activation.Softmax)
    model.compile(optimizer: optimizer_named("adam"), loss: SparseCategoricalCrossentropy())
    let _history = model.fit(data, epochs: 1, batch_size: 32, verbose: false, plot_path: null)
    assert_eq(model.training_route(), "host")
    model.free()
    data.free()
}

#: An Adam update large enough to be split across the cores (40000
#: parameters) is the update written out one element at a time, for Adam,
#: Adam with L2 decay and AdamW, over two steps.
fn test_a_large_host_adam_update_matches_the_formula() -> void {
    if not gpu.is_available() { return }
    let count = 40000
    let rate = 0.01
    let b1 = 0.9
    let b2 = 0.999
    let eps = 1e-7
    let decay = 0.0371
    for kind in [1, 3, 4] {
        var w: list[float] = []
        var g: list[float] = []
        for index in 0..count {
            w.push(float(index % 97) * 0.01 - 0.5)
            g.push(float((index * 7) % 89) * 0.02 - 0.9)
        }
        let value = Tensor([count], w)
        let grad = Tensor([count], g)
        let first = Tensor.zeros([count])
        let second = Tensor.zeros([count])
        var m = [0.0 for _slot in 0..count]
        var v = [0.0 for _slot in 0..count]
        for step in 1..3 {
            accel.param_update(
                value.buffer(),
                grad.buffer(),
                first.buffer(),
                second.buffer(),
                count,
                kind,
                step,
                rate,
                b1,
                b2,
                eps,
                decay
            )
            let c1 = 1.0 - b1 ** float(step)
            let c2 = 1.0 - b2 ** float(step)
            for index in 0..count {
                var gi = g[index]
                if kind == 3 { gi += decay * w[index] }
                m[index] = b1 * m[index] + (1.0 - b1) * gi
                v[index] = b2 * v[index] + (1.0 - b2) * gi * gi
                var wi = w[index]
                if kind == 4 { wi *= 1.0 - rate * decay }
                w[index] = wi - rate * (m[index] / c1) / (math.sqrt(v[index] / c2) + eps)
            }
        }
        assert_all_near(value.download(), w, 1e-5, f"kind {kind} weights")
        assert_all_near(first.download(), m, 1e-5, f"kind {kind} first moment")
        assert_all_near(second.download(), v, 1e-5, f"kind {kind} second moment")
        value.free()
        grad.free()
        first.free()
        second.free()
    }
}

#: The embedding backward at a story_chat-sized table (4096 x 512) sums every
#: row an index picks, repeated indices included, and zeroes the rest.
fn test_scatter_add_rows_sums_repeated_indices_into_a_large_table() -> void {
    if not gpu.is_available() { return }
    let vocab = 4096
    let dim = 512
    let picks = [7.0, 4095.0, 7.0, 0.0, 7.0, 1234.0]
    let count = picks.len()
    var rows: list[float] = []
    for index in 0..count * dim { rows.push(float(index % 13) - 6.0) }
    let upstream = Tensor([count, dim], rows)
    let indices = Tensor([count], picks)
    let grad = Tensor([vocab, dim])
    grad.buffer().fill_uniform(-1.0, 1.0, 5)
    accel.scatter_add_rows(upstream.buffer(), indices.buffer(), grad.buffer(), count, dim, vocab)
    let found = grad.download()
    var expected = [0.0 for _slot in 0..vocab * dim]
    for (index, pick) in picks.enumerate() {
        let row = int(pick)
        for column in 0..dim { expected[row * dim + column] += rows[index * dim + column] }
    }
    assert_all_near(found, expected, 1e-6, "scattered table")
    let wrong = Tensor([1], [4096.0])
    assert_throws(
        ValueError,
        || accel.scatter_add_rows(upstream.buffer(), wrong.buffer(), grad.buffer(), 1, dim, vocab)
    )
    upstream.free()
    indices.free()
    grad.free()
    wrong.free()
}
