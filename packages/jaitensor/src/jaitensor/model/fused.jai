#: The hand-fused MLP training routes ("fused-sgd", "fused-mlp"): which models they take, and their batch loops.
import std.gpu as gpu
from ..data import DataLoader, Dataset
from ..layers import Layer
from ..losses import Loss
from ..optimizers import Optimizer
from ..tensor import Tensor

#: How many ReLU dense layers sit in front of a classification head, when that
#: is 1 or 3 (the shapes the fused kernels cover), else 0.
pub fn fused_relu_layers(layers: list[Layer]) -> int {
    if layers.len() < 2 { return 0 }
    if not layers[layers.len() - 1].is_classification_head() { return 0 }
    let hidden = layers.len() - 1
    if hidden != 1 and hidden != 3 { return 0 }
    for index in 0..hidden {
        if not layers[index].is_relu_dense() { return 0 }
    }
    return hidden
}

#: The fused hidden widths, or empty when any is narrower than 256.
pub fn fused_hidden_widths(layers: list[Layer]) -> list[int] {
    let hidden = fused_relu_layers(layers)
    if hidden == 0 { return [] }
    var widths: list[int] = []
    for index in 0..hidden {
        let width = layers[index].output_width()
        if width < 256 { return [] }
        widths.push(width)
    }
    return widths
}

fn flush_cadence(layers: list[Layer]) -> int {
    let widths = fused_hidden_widths(layers)
    var widest = 0
    for width in widths {
        if width > widest { widest = width }
    }
    if widest >= 4096 { return 1 }
    if widest >= 1024 { return 2 }
    return 4
}

#: Whether the layers take the fused kernels and a batch can be handed to them
#: as a window into the dataset. The array view pads its innermost dimension
#: to sixteen bytes, so a window into rows that are not a multiple of four
#: floats would read the wrong values.
fn fused_shape_ok(layers: list[Layer], input_units: int, loss: Loss?) -> bool {
    if input_units % 4 != 0 { return false }
    let hidden_layers = fused_relu_layers(layers)
    if hidden_layers != 1 and hidden_layers != 3 { return false }
    if fused_hidden_widths(layers).len() != hidden_layers { return false }
    return loss is not null and loss.is_sparse_categorical()
}

#: Whether the whole SGD step runs as one fused kernel ("fused-sgd").
pub fn can_fuse_sgd(
    layers: list[Layer],
    input_units: int,
    loss: Loss?,
    optimizer: Optimizer?
) -> bool {
    if not fused_shape_ok(layers, input_units, loss) { return false }
    if optimizer is null or optimizer.kind() != 0 { return false }
    let settings = optimizer.settings()
    return settings.len() >= 2 and settings[1] == 0.0
}

#: Whether the fused forward-backward kernels run the step ("fused-mlp").
pub fn can_fuse_mlp_step(
    layers: list[Layer],
    input_units: int,
    loss: Loss?,
    optimizer: Optimizer?
) -> bool {
    if can_fuse_sgd(layers, input_units, loss, optimizer) { return false }
    if not fused_shape_ok(layers, input_units, loss) { return false }
    if optimizer is null { return false }
    let kind = optimizer.kind()
    return kind == 0 or kind == 1
}

#: The rows of `dataset` from `start`, as a view of `count` samples.
pub fn slice_features(dataset: Dataset, start: int, count: int) -> Tensor {
    let width = dataset.feature_count
    if dataset.features.rank() == 4 {
        let shape = dataset.image_shape
        if shape is null { throw RuntimeError("NHWC dataset missing image_shape") }
        return dataset.features.view(start * width, [count, shape[0], shape[1], shape[2]])
    }
    return dataset.features.view(start * width, [count, width])
}

#: The labels of `dataset` from `start`, as a view of `count` samples.
pub fn slice_labels(dataset: Dataset, start: int, count: int) -> Tensor {
    return dataset.labels.view(start, [count])
}

fn fused_batch(
    loader: DataLoader?,
    dataset: Dataset,
    start: int,
    batch_size: int
) -> tuple[Tensor, Tensor] {
    if loader is not null { return loader.next_batch() }
    let count = min(batch_size, dataset.samples - start)
    return (slice_features(dataset, start, count), slice_labels(dataset, start, count))
}

#: Train one epoch through the fused SGD kernels, returning the samples
#: trained on. A short last batch is dropped.
pub fn fused_sgd_train(
    layers: list[Layer],
    parameters: list[Tensor],
    inputs: int,
    loader: DataLoader?,
    dataset: Dataset,
    batch_size: int,
    learning_rate: float,
    total_loss: Tensor,
    total_correct: Tensor?,
    flush_each_epoch: bool
) -> int {
    let hidden_layers = fused_relu_layers(layers)
    let head = layers[layers.len() - 1]
    let widths = fused_hidden_widths(layers)
    let classes = head.output_width()
    let expected = (hidden_layers + 1) * 2
    if parameters.len() != expected {
        throw RuntimeError(
            f"fused SGD needs {hidden_layers + 1} dense layers with weights and bias"
        )
    }
    if widths.len() != hidden_layers {
        throw RuntimeError("fused SGD missing hidden widths")
    }
    let flush_every = if flush_each_epoch { 0x7fffffff } else { flush_cadence(layers) }
    let correct = if total_correct is null { null } else { total_correct.buffer() }
    if dataset.features.rank() == 2 and loader is null {
        if hidden_layers == 1 {
            return gpu.mlp_sgd_epoch(
                dataset.features.buffer(),
                parameters[0].buffer(),
                parameters[1].buffer(),
                parameters[2].buffer(),
                parameters[3].buffer(),
                dataset.labels.buffer(),
                total_loss.buffer(),
                dataset.samples,
                batch_size,
                inputs,
                widths[0],
                classes,
                learning_rate,
                flush_every: flush_every,
                correct_acc: correct
            )
        }
        return gpu.mlp3_sgd_epoch(
            dataset.features.buffer(),
            parameters[0].buffer(),
            parameters[1].buffer(),
            parameters[2].buffer(),
            parameters[3].buffer(),
            parameters[4].buffer(),
            parameters[5].buffer(),
            parameters[6].buffer(),
            parameters[7].buffer(),
            dataset.labels.buffer(),
            total_loss.buffer(),
            dataset.samples,
            batch_size,
            inputs,
            widths[0],
            classes,
            learning_rate,
            flush_every: flush_every,
            correct_acc: correct,
            hidden2: widths[1],
            hidden3: widths[2]
        )
    }
    var start = 0
    var batches = 0
    var processed = 0
    while start < dataset.samples {
        let (batch_features, batch_labels) = fused_batch(loader, dataset, start, batch_size)
        let count = batch_features.shape[0]
        if count != batch_size and processed > 0 {
            batch_features.free()
            batch_labels.free()
            break
        }
        let correct = if total_correct is null { null } else { total_correct.buffer() }
        if hidden_layers == 1 {
            gpu.mlp_sgd_step(
                batch_features.buffer(),
                parameters[0].buffer(),
                parameters[1].buffer(),
                parameters[2].buffer(),
                parameters[3].buffer(),
                batch_labels.buffer(),
                total_loss.buffer(),
                count,
                inputs,
                widths[0],
                classes,
                learning_rate,
                correct_acc: correct
            )
        } else {
            gpu.mlp3_sgd_step(
                batch_features.buffer(),
                parameters[0].buffer(),
                parameters[1].buffer(),
                parameters[2].buffer(),
                parameters[3].buffer(),
                parameters[4].buffer(),
                parameters[5].buffer(),
                parameters[6].buffer(),
                parameters[7].buffer(),
                batch_labels.buffer(),
                total_loss.buffer(),
                count,
                inputs,
                widths[0],
                classes,
                learning_rate,
                correct_acc: correct,
                hidden2: widths[1],
                hidden3: widths[2]
            )
        }
        batch_features.free()
        batch_labels.free()
        start += count
        processed += count
        batches += 1
        if flush_each_epoch {
            if start >= dataset.samples { gpu.flush() }
        } elif batches % flush_every == 0 or start >= dataset.samples {
            gpu.flush()
        }
    }
    return processed
}

#: Train one epoch through the fused forward-backward kernels, with
#: `optimizer` stepping after each batch. Returns the samples trained on; a
#: short last batch is dropped.
pub fn fused_bwd_train(
    layers: list[Layer],
    parameters: list[Tensor],
    inputs: int,
    loader: DataLoader?,
    dataset: Dataset,
    batch_size: int,
    optimizer: Optimizer,
    total_loss: Tensor,
    total_correct: Tensor?
) -> int {
    let hidden_layers = fused_relu_layers(layers)
    let head = layers[layers.len() - 1]
    let widths = fused_hidden_widths(layers)
    let classes = head.output_width()
    let expected = (hidden_layers + 1) * 2
    if parameters.len() != expected {
        throw RuntimeError(
            f"fused MLP step needs {hidden_layers + 1} dense layers with weights and bias"
        )
    }
    if widths.len() != hidden_layers {
        throw RuntimeError("fused MLP step missing hidden widths")
    }
    let flush_every = flush_cadence(layers)
    var start = 0
    var batches = 0
    var processed = 0
    while start < dataset.samples {
        let (batch_features, batch_labels) = fused_batch(loader, dataset, start, batch_size)
        let count = batch_features.shape[0]
        if count != batch_size and processed > 0 {
            batch_features.free()
            batch_labels.free()
            break
        }
        let correct = if total_correct is null { null } else { total_correct.buffer() }
        if hidden_layers == 1 {
            gpu.mlp_bwd_step(
                batch_features.buffer(),
                parameters[0].buffer(),
                parameters[1].buffer(),
                parameters[2].buffer(),
                parameters[3].buffer(),
                batch_labels.buffer(),
                parameters[0].grad.buffer(),
                parameters[1].grad.buffer(),
                parameters[2].grad.buffer(),
                parameters[3].grad.buffer(),
                total_loss.buffer(),
                count,
                inputs,
                widths[0],
                classes,
                correct_acc: correct
            )
        } else {
            gpu.mlp3_bwd_step(
                batch_features.buffer(),
                parameters[0].buffer(),
                parameters[1].buffer(),
                parameters[2].buffer(),
                parameters[3].buffer(),
                parameters[4].buffer(),
                parameters[5].buffer(),
                parameters[6].buffer(),
                parameters[7].buffer(),
                batch_labels.buffer(),
                parameters[0].grad.buffer(),
                parameters[1].grad.buffer(),
                parameters[2].grad.buffer(),
                parameters[3].grad.buffer(),
                parameters[4].grad.buffer(),
                parameters[5].grad.buffer(),
                parameters[6].grad.buffer(),
                parameters[7].grad.buffer(),
                total_loss.buffer(),
                count,
                inputs,
                widths[0],
                classes,
                correct_acc: correct,
                hidden2: widths[1],
                hidden3: widths[2]
            )
        }
        optimizer.step(parameters)
        batch_features.free()
        batch_labels.free()
        start += count
        processed += count
        batches += 1
        if batches % flush_every == 0 or start >= dataset.samples { gpu.flush() }
    }
    return processed
}
