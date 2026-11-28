#: The CPU route for dense models (see `jaitensor.host`): when it wins, inference, and a training epoch on Accelerate.
import std.device as sched
import std.gpu.host as accel
from std.gpu import Buffer
from ..data import Dataset
from ..host import host_chain_wins
from ..layers import Layer
from ..optimizers import Optimizer, host_step
from ..losses import Loss
from ..tensor import Tensor
from .history import Metrics

#: Whether `predict` on `rows` rows runs on the CPU route: every layer can,
#: and the products cost less there than queued and waited for.
pub fn host_infer_wins(layers: list[Layer], rows: int, host_route: bool) -> bool {
    var products: list[list[int]] = []
    var others = 0
    for layer in layers {
        if not layer.host_eval_ready() { return false }
        let product = layer.host_product()
        if product.len() == 3 { products.push(product) } else { others += 1 }
    }
    if products.len() == 0 { return false }
    return host_chain_wins(
        products,
        rows,
        1,
        1.0,
        extra_kernels: others + 1,
        capped: not host_route
    )
}

#: An inference pass on the CPU route. Nothing is recorded, so each layer's
#: input is released as soon as the next layer has consumed it.
pub fn host_infer(layers: list[Layer], x: Tensor) -> Tensor {
    var current = x
    for layer in layers {
        let next = layer.host_eval_forward(current)
        if current is not x and next is not current { release_consumed(current, next) }
        current = next
    }
    return current
}

#: `host_infer`, with the softmax applied when the last layer wants one.
pub fn host_predict(layers: list[Layer], features: Tensor) -> Tensor {
    let raw = host_infer(layers, features)
    if not layers[layers.len() - 1].wants_softmax_output() { return raw }
    let probabilities = Tensor(raw.shape)
    accel.softmax_rows(raw.buffer(), probabilities.buffer(), raw.shape[0], raw.shape[1])
    raw.free()
    return probabilities
}

#: Whether an epoch of `dataset` in batches of `batch_size` runs on the CPU
#: route: dense layers (optionally behind a first-layer embedding), flat rows,
#: sparse cross-entropy, a built-in update rule and no shuffling, and then
#: only when the estimated cost beats the GPU's. `replay_seconds` prices a
#: replayed GPU step for the given products and moment count.
pub fn host_epoch_wins(
    layers: list[Layer],
    parameters: list[Tensor],
    loss: Loss?,
    optimizer: Optimizer?,
    dataset: Dataset,
    batch_size: int,
    training: bool,
    shuffle: bool,
    replay_seconds: fn(list[list[int]], int) -> float
) -> bool {
    if training and shuffle { return false }
    if loss is null or optimizer is null or not loss.is_sparse_categorical() { return false }
    let kind = optimizer.kind()
    if training and (kind < 0 or kind > 4) { return false }
    if dataset.image_shape is not null or dataset.features.rank() != 2 { return false }
    if dataset.samples <= 0 { return false }
    let rows = min(batch_size, dataset.samples)
    var products: list[list[int]] = []
    var table_floats = 0
    for (index, layer) in layers.enumerate() {
        let lookup = layer.host_lookup()
        if lookup.len() == 3 {
            if index != 0 or lookup[2] != dataset.feature_count { return false }
            let gathered = rows * lookup[1] * lookup[2]
            table_floats += if training {
                7 * lookup[0] * lookup[1] + 2 * gathered
            } else {
                gathered
            }
        } elif layer.host_dense() < 0 {
            return false
        } else {
            products.push(layer.host_product())
        }
        if training {
            for parameter in layer.parameters() {
                if not parameter.requires_grad { return false }
            }
        }
    }
    if products.len() == 0 { return false }
    let steps = (dataset.samples + rows - 1) // rows
    let passes = if training { 3 } else { 1 }
    let extra = if training { 4 * layers.len() + 3 } else { 2 }
    var update = 0.0
    var replayed = -1.0
    if training {
        var count = 0
        for parameter in parameters { count += parameter.size }
        let moments = if optimizer.kind() == 1 or optimizer.kind() >= 3 {
            2
        } elif optimizer.settings().len() > 1 and optimizer.settings()[1] != 0.0 {
            1
        } else {
            0
        }
        update = sched.host_update_seconds(count, moments)
        replayed = replay_seconds(products, moments)
    }
    return host_chain_wins(
        products,
        rows,
        passes,
        1.0 / float(steps),
        extra_kernels: extra,
        host_floats: table_floats,
        host_extra_seconds: update,
        gpu_step_seconds: replayed
    )
}

#: One epoch of a dense model on the CPU route: forward, loss, backward and
#: update for each batch, every one an Accelerate call on the shared buffers
#: the GPU route uses too, into activations held for the epoch.
pub fn run_host_epoch(
    layers: list[Layer],
    parameters: list[Tensor],
    optimizer: Optimizer,
    dataset: Dataset,
    batch_size: int,
    training: bool
) -> Metrics {
    let samples = dataset.samples
    let width = dataset.feature_count
    let rows = min(batch_size, samples)
    let last = layers.len() - 1
    let classes = layers[last].output_width()
    var outputs: list[Buffer] = []
    var input_grads: list[Buffer] = []
    let lookup = layers[0].host_lookup()
    for (index, layer) in layers.enumerate() {
        outputs.push(Buffer(rows * layer.output_width()))
        if training and index > 0 { input_grads.push(Buffer(rows * layer.host_product()[0])) }
    }
    let logits_grad = if training { Buffer(rows * classes) } else { null }
    defer {
        for buffer in outputs { buffer.free() }
        for buffer in input_grads { buffer.free() }
        if logits_grad is not null { logits_grad.free() }
    }
    let settings = optimizer.settings()
    let kind = optimizer.kind()
    let features = dataset.features.buffer()
    let labels = dataset.labels.buffer()
    var loss_total = 0.0
    var correct = 0
    var start = 0
    while start < samples {
        let count = min(rows, samples - start)
        let x = features.view(start * width, count * width)
        let y = labels.view(start, count)
        var current = x
        for (index, layer) in layers.enumerate() {
            let owned = layer.parameters()
            if index == 0 and lookup.len() == 3 {
                accel.gather_rows(
                    owned[0].buffer(),
                    x,
                    outputs[0],
                    count * lookup[2],
                    lookup[1],
                    lookup[0]
                )
                current = outputs[0]
                continue
            }
            let product = layer.host_product()
            accel.gemm(
                current,
                owned[0].buffer(),
                outputs[index],
                owned[1].buffer(),
                count,
                product[0],
                product[1],
                epilogue: layer.host_dense() + 1
            )
            current = outputs[index]
        }
        let (batch_loss, hits) = accel.sparse_ce(current, y, logits_grad, count, classes)
        loss_total += batch_loss
        correct += hits
        if training and logits_grad is not null {
            var upstream = logits_grad
            var index = last
            while index >= 0 {
                let layer = layers[index]
                let owned = layer.parameters()
                if index == 0 and lookup.len() == 3 {
                    let table_grad = owned[0].grad
                    if table_grad is null {
                        throw RuntimeError("the CPU route needs every parameter to have a gradient")
                    }
                    accel.scatter_add_rows(
                        upstream,
                        x,
                        table_grad.buffer(),
                        count * lookup[2],
                        lookup[1],
                        lookup[0]
                    )
                    break
                }
                let weight_grad = owned[0].grad
                let bias_grad = owned[1].grad
                if weight_grad is null or bias_grad is null {
                    throw RuntimeError("the CPU route needs every parameter to have a gradient")
                }
                let product = layer.host_product()
                let input = if index == 0 { x } else { outputs[index - 1] }
                let input_grad = if index == 0 { null } else { input_grads[index - 1] }
                accel.dense_backward(
                    input,
                    owned[0].buffer(),
                    outputs[index],
                    upstream,
                    weight_grad.buffer(),
                    bias_grad.buffer(),
                    input_grad,
                    count,
                    product[0],
                    product[1],
                    layer.host_dense()
                )
                if input_grad is not null { upstream = input_grad }
                index -= 1
            }
            host_step(parameters, settings, kind)
        }
        x.free()
        y.free()
        start += count
    }
    return Metrics(loss_total / float(samples), 100.0 * float(correct) / float(samples))
}

#: Free `consumed`, a layer's input no graph recorded, now that the layer has
#: produced `produced` from it. A view (`Flatten` reshapes) may share its
#: memory, so then it is tied to the view's lifetime instead.
pub fn release_consumed(consumed: Tensor, produced: Tensor) -> void {
    if not produced.borrowed {
        consumed.free()
        return
    }
    if produced.backing is null { produced.backing = consumed }
}
