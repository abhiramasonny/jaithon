#: A `Sequential` model's forward pass as a Core ML program, for the router
#: in `ane` to place on the neural engine.
#:
#: The layers are emitted exactly as a compiled training step emits them, with
#: the parameters frozen into constants, so the program computes what
#: `predict` computes. Training never comes here. The layers a training step
#: does not express -- attention, embeddings, group normalisation and residual
#: blocks -- are written here for inference only: attention as two batched
#: products around a softmax, which Core ML places on the neural engine whole.
import std.math
from .ane import CoreMLProgram
from .compiled import Build, Built, emit_activation, emit_layer
from .layers import Activate, Activation, Dense, Dropout, Embedding, GroupNorm2d, Layer, LayerNorm
from .layers import MultiHeadAttention, PositionalEmbedding, ResBlock

const OP_ADD = 0
const OP_MUL = 2
const MASKED = -30000.0

#: The program for `layers` over a batch of `batch` rows of `features`
#: numbers each, shaped as `input_shape` inside the model. `softmax` appends
#: the softmax `predict` applies after a softmax head. The second value says
#: why there is no program when the first is null.
pub fn inference_program(
    layers: list[Layer],
    batch: int,
    input_shape: list[int],
    softmax: bool
) -> tuple[CoreMLProgram?, str?] {
    var builder = -1
    try {
        builder = __prim__.graph_new()
    } catch _failure: RuntimeError {
        return (null, "there is no device to build a graph for")
    }
    var features = 1
    for dim in input_shape { features *= dim }
    let state = Build(builder, frozen: true)
    let input = __prim__.graph_input(builder, [batch, features])
    var shape = [batch]
    for dim in input_shape { shape.push(dim) }
    var carried = Built(input, [batch, features])
    if input_shape.len() > 1 { carried = Built(__prim__.graph_reshape(builder, input, shape), shape) }
    for layer in layers {
        let next = if layer is Dropout { carried } else { emit_inference_layer(state, layer, carried) }
        if next is null {
            __prim__.graph_free(builder)
            return (null, state.refused ?? "a layer the exporter does not express")
        }
        carried = next
    }
    var output = carried.value
    if softmax {
        output = __prim__.graph_softmax(builder, output, carried.shape.len() - 1)
    }
    let program = CoreMLProgram.of(builder, [input], [output])
    __prim__.graph_free(builder)
    if program is null { return (null, "there is no Core ML on this machine") }
    return (program, program.refusal())
}

#: One layer's inference forward as graph operations, or null with the reason
#: left on `state`. Row-wise layers given more than two axes run on the rows
#: folded together.
pub fn emit_inference_layer(state: Build, layer: Layer, input: Built) -> Built? {
    if layer is MultiHeadAttention { return emit_attention(state, layer, input) }
    if layer is Embedding { return emit_embedding(state, layer, input) }
    if layer is PositionalEmbedding { return emit_positions(state, layer, input) }
    if layer is GroupNorm2d { return emit_group_norm(state, layer, input) }
    if layer is ResBlock { return emit_res_block(state, layer, input) }
    let row_wise = layer is Dense or layer is LayerNorm or layer is Activate
    if row_wise and input.shape.len() > 2 {
        let width = input.shape[input.shape.len() - 1]
        let rows = product(input.shape) // width
        let flat = Built(reshaped(state, input.value, [rows, width]), [rows, width])
        let made = emit_inference_layer(state, layer, flat)
        if made is null { return null }
        var shape = [d for d in input.shape]
        shape[shape.len() - 1] = made.shape[1]
        return Built(reshaped(state, made.value, shape), shape)
    }
    if layer is Activate { return emit_standalone(state, layer, input) }
    return emit_layer(state, layer, input)
}

fn product(shape: list[int]) -> int {
    var n = 1
    for d in shape { n *= d }
    return n
}

fn reshaped(state: Build, value: int, shape: list[int]) -> int {
    return __prim__.graph_reshape(state.builder, value, shape)
}

fn scalar(state: Build, value: float) -> int {
    return __prim__.graph_constant(state.builder, [value], [1])
}

fn emit_standalone(state: Build, layer: any, input: Built) -> Built? {
    if not layer is Activate { return null }
    let made = emit_activation(state, input.value, layer.activation)
    if made < 0 { return null }
    return Built(made, input.shape)
}

#: Self-attention as the layer computes it: the four projections as products
#: with constant weights, the heads split out to `[batch, heads, seq, hd]`, the
#: scaled scores masked when causal, a softmax and the product with the values.
#: Rank two is one sequence; rank three is batch- or sequence-first as the
#: layer reads it.
fn emit_attention(state: Build, layer: any, input: Built) -> Built? {
    if not layer is MultiHeadAttention { return null }
    let b = state.builder
    let dim = layer.dim
    let heads = layer.heads
    let hd = dim // heads
    let rank = input.shape.len()
    if input.shape[rank - 1] != dim or rank < 2 or rank > 3 {
        state.refuse(f"attention over {input.shape}, which is not rows of {dim}")
        return null
    }
    let seq_first = rank == 3 and not layer.batch_first
    let seq = if rank == 2 or seq_first { input.shape[0] } else { input.shape[1] }
    let batch = if rank == 2 { 1 } elif seq_first { input.shape[1] } else { input.shape[0] }
    let params = layer.parameters()
    let rows = reshaped(state, input.value, [seq * batch, dim])
    let split = if seq_first { [seq, batch, heads, hd] } else { [batch, seq, heads, hd] }
    let order = if seq_first { [1, 2, 0, 3] } else { [0, 2, 1, 3] }
    let keys_order = if seq_first { [1, 2, 3, 0] } else { [0, 2, 3, 1] }
    let factor = 1.0 / math.sqrt(float(hd))
    let q = __prim__.graph_matmul(b, rows, state.parameter(params[0]))
    let k = __prim__.graph_matmul(b, rows, state.parameter(params[1]))
    let v = __prim__.graph_matmul(b, rows, state.parameter(params[2]))
    let scaled = __prim__.graph_binary(b, q, scalar(state, factor), OP_MUL)
    let qh = __prim__.graph_transpose(b, reshaped(state, scaled, split), order)
    let kt = __prim__.graph_transpose(b, reshaped(state, k, split), keys_order)
    let vh = __prim__.graph_transpose(b, reshaped(state, v, split), order)
    var scores = __prim__.graph_matmul(b, qh, kt)
    if layer.causal {
        var mask: list[float] = []
        for row in 0..seq {
            for column in 0..seq { mask.push(if column > row { MASKED } else { 0.0 }) }
        }
        scores = __prim__.graph_binary(b, scores, __prim__.graph_constant(b, mask, [seq, seq]), OP_ADD)
    }
    let weights = __prim__.graph_softmax(b, scores, 3)
    let context = __prim__.graph_matmul(b, weights, vh)
    let back = if seq_first { [2, 0, 1, 3] } else { [0, 2, 1, 3] }
    let merged = reshaped(state, __prim__.graph_transpose(b, context, back), [seq * batch, dim])
    let projected = __prim__.graph_matmul(b, merged, state.parameter(params[3]))
    for id in [rows, q, k, v, qh, kt, vh, scores, weights, context, merged, projected] {
        if id < 0 {
            state.refuse("an attention the platform would not build")
            return null
        }
    }
    return Built(reshaped(state, projected, input.shape), input.shape)
}

#: A lookup of each index's row of the table, laid out as `forward` lays it:
#: `[rows, span * dim]`.
fn emit_embedding(state: Build, layer: any, input: Built) -> Built? {
    if not layer is Embedding { return null }
    if input.shape.len() != 2 {
        state.refuse(f"an embedding of indices shaped {input.shape}")
        return null
    }
    let table = state.parameter(layer.parameters()[0])
    let found = __prim__.graph_gather(state.builder, table, input.value, 0)
    if found < 0 {
        state.refuse("an embedding the platform would not build")
        return null
    }
    let shape = [input.shape[0], input.shape[1] * layer.dim]
    return Built(reshaped(state, found, shape), shape)
}

#: The table's first `seq` rows added to every sequence, as one constant.
fn emit_positions(state: Build, layer: any, input: Built) -> Built? {
    if not layer is PositionalEmbedding { return null }
    let rank = input.shape.len()
    if rank < 2 or rank > 3 or input.shape[rank - 1] != layer.dim {
        state.refuse(f"positions added to {input.shape}")
        return null
    }
    let seq_first = rank == 3 and not layer.batch_first
    let seq = if seq_first { input.shape[0] } else { input.shape[rank - 2] }
    if seq > layer.max_seq {
        state.refuse(f"{seq} positions from a table of {layer.max_seq}")
        return null
    }
    let values = layer.parameters()[0].download()
    let rows = [values[i] for i in 0..seq * layer.dim]
    let shape = if seq_first { [seq, 1, layer.dim] } else { [seq, layer.dim] }
    let table = __prim__.graph_constant(state.builder, rows, shape)
    return Built(__prim__.graph_binary(state.builder, input.value, table, OP_ADD), input.shape)
}

#: Each group of channels normalised over the picture, then the per-channel
#: scale and shift: the channels split into `[groups, channels / groups]` and
#: the moments taken over the spatial axis and the second of those.
fn emit_group_norm(state: Build, layer: any, input: Built) -> Built? {
    if not layer is GroupNorm2d { return null }
    if input.shape.len() != 4 {
        state.refuse("a group normalisation over something that is not a batch of pictures")
        return null
    }
    let b = state.builder
    let s = input.shape
    let groups = layer.groups
    let split = reshaped(state, input.value, [s[0], s[1] * s[2], groups, s[3] // groups])
    let normed = __prim__.graph_layer_norm(b, split, -1, -1, [1, 3], 1.0e-5)
    if normed < 0 {
        state.refuse("a group normalisation the platform would not build")
        return null
    }
    let params = layer.parameters()
    let scaled = __prim__.graph_binary(b, reshaped(state, normed, s), state.parameter(params[0]), OP_MUL)
    return Built(__prim__.graph_binary(b, scaled, state.parameter(params[1]), OP_ADD), s)
}

fn convolution(state: Build, input: Built, kernel: any, stride: int, pad: int) -> Built? {
    let made = __prim__.graph_conv(
        state.builder,
        input.value,
        state.parameter(kernel),
        -1,
        [stride, stride, pad, pad, pad, pad, 1, 1, 1, 1, 1]
    )
    if made < 0 {
        state.refuse("a residual convolution the platform would not build")
        return null
    }
    let size = kernel.shape[0]
    let height = (input.shape[1] + 2 * pad - size) // stride + 1
    let width = (input.shape[2] + 2 * pad - size) // stride + 1
    return Built(made, [input.shape[0], height, width, kernel.shape[3]])
}

fn batch_norm(state: Build, input: Built, gamma: any, beta: any) -> int {
    return __prim__.graph_layer_norm(
        state.builder,
        input.value,
        state.parameter(gamma),
        state.parameter(beta),
        [0, 1, 2],
        1.0e-5
    )
}

#: `relu(bn2(conv2(relu(bn1(conv1(x))))) + shortcut(x))`, the batch norms by
#: the batch's own statistics as the layer's are.
fn emit_res_block(state: Build, layer: any, input: Built) -> Built? {
    if not layer is ResBlock { return null }
    if input.shape.len() != 4 {
        state.refuse("a residual block over something that is not a batch of pictures")
        return null
    }
    let b = state.builder
    let p = layer.parameters()
    let first = convolution(state, input, p[0], layer.stride, 1)
    if first is null { return null }
    let inner = Built(
        emit_activation(state, batch_norm(state, first, p[1], p[2]), Activation.Relu),
        first.shape
    )
    let second = convolution(state, inner, p[3], 1, 1)
    if second is null { return null }
    var skip = input.value
    if layer.projects and p.len() > 6 {
        let projected = convolution(state, input, p[6], layer.stride, 0)
        if projected is null { return null }
        skip = batch_norm(state, projected, p[7], p[8])
    }
    let summed = __prim__.graph_binary(b, batch_norm(state, second, p[4], p[5]), skip, OP_ADD)
    return Built(emit_activation(state, summed, Activation.Relu), second.shape)
}
