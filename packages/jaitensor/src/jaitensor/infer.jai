#: A `Sequential` model's forward pass as a Core ML program, for the router
#: in `ane` to place on the neural engine.
#:
#: The layers are emitted exactly as a compiled training step emits them, with
#: the parameters frozen into constants, so the program computes what
#: `predict` computes. Training never comes here.
from .ane import CoreMLProgram
from .compiled import Build, Built, emit_activation, emit_layer
from .layers import Activate, Dropout, Layer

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
        let next = if layer is Dropout {
            carried
        } elif layer is Activate {
            emit_standalone(state, layer, carried)
        } else {
            emit_layer(state, layer, carried)
        }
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

fn emit_standalone(state: Build, layer: any, input: Built) -> Built? {
    if not layer is Activate { return null }
    let made = emit_activation(state, input.value, layer.activation)
    if made < 0 { return null }
    return Built(made, input.shape)
}
