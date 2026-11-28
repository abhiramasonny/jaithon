#: The exports `test_jaitensor.jai` does not reach.
#:
#: Twenty-one of jaitensor's ninety-six exports had no caller in any test:
#: three normalisation layers, an embedding, two losses, four activations and
#: element-wise ops, and the pooling and permute an image model needs. A layer
#: nobody built is a layer whose `build` may not agree with its `forward`, and
#: an op nobody differentiated is a backward nobody has compared against
#: anything.
#:
#: So each one is exercised here, and where the op is differentiable its
#: gradient is checked against a central difference of the same computation --
#: the same contract `test_jaitensor.jai` holds its own backward passes to.
#: `1e-2` throughout, which is what a `1e-3` step over float32 buys.
import jaitensor as jt
import std.math
from jaitensor.layers import Activate, Activation, BatchNorm2d, Embedding
from jaitensor.layers import GroupNorm2d, Layer, LayerNorm
from jaitensor.losses import BinaryCrossentropy, MeanSquaredError
from jaitensor.model import Metrics
from jaitensor.ops import avg_pool2d, batch_norm, conv2d, leaky_relu, maximum, minimum
from jaitensor.ops import permute, rsqrt, silu
from jaitensor.plots import save_history_plot
from jaitensor.optimizers import zero_grad
from jaitensor.tensor import Tensor
from std.io import Path
from std.os import temp_dir
from std.random import Random
from std.test import assert_eq, assert_near, assert_true

fn numerical_grad(f: fn(list[float]) -> float, x: list[float], index: int) -> float {
    let eps = 1e-3
    var plus = [value for value in x]
    var minus = [value for value in x]
    plus[index] += eps
    minus[index] -= eps
    return (f(plus) - f(minus)) / (2.0 * eps)
}

#: Every analytic gradient of a one-input op against the same op's central
#: difference, summed to a scalar so there is one number to differentiate.
fn check_gradient(apply: fn(Tensor) -> Tensor, shape: list[int], values: list[float]) -> void {
    let loss_of = fn(x: list[float]) -> float {
        let input = Tensor(shape, x)
        let output = apply(input)
        let total = jt.sum(output)
        let result = total.download()[0]
        input.free()
        output.free()
        total.free()
        return result
    }
    let input = Tensor(shape, values, requires_grad: true)
    let output = apply(input)
    let total = jt.sum(output)
    let intermediates = total.backward()
    let gradient = input.grad
    if gradient is null { throw AssertionError("expected a gradient after backward()") }
    let analytic = gradient.download()
    for index in 0..values.len() {
        assert_near(analytic[index], numerical_grad(loss_of, values, index), 1e-2)
    }
    for tensor in intermediates { tensor.free() }
    input.free()
    total.free()
}

#: Away from zero on both sides, and never at the kink `leaky_relu` has there,
#: because a central difference across a kink measures neither side.
let UNARY_INPUT = [1.5, -0.75, 0.4, -2.25, 3.0, -0.6]

fn test_permute_moves_the_axes_and_differentiates() -> void {
    if not jt.is_available() { return }
    let values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    let input = Tensor([2, 3], values)
    let moved = permute(input, [1, 0])
    assert_eq(moved.shape, [3, 2])
    assert_eq(moved.download(), [1.0, 4.0, 2.0, 5.0, 3.0, 6.0])
    input.free()
    moved.free()

    let apply = fn(x: Tensor) -> Tensor { return permute(x, [1, 0]) }
    check_gradient(apply, [2, 3], values)
}

fn run_layer(layer: Layer, shape: list[int], values: list[float]) -> list[float] {
    let rng = Random.with_seed(7)
    layer.build(shape[shape.len() - 1], rng)
    let input = Tensor(shape, values)
    let output = layer.forward(input)
    let result = output.download()
    input.free()
    output.free()
    layer.free()
    return result
}

fn test_a_history_plot_is_written() -> void {
    let path = Path(temp_dir()).join("jaitensor_reachable_history.svg")
    save_history_plot(
        path.to_str(),
        [1.2, 0.8, 0.5],
        [40.0, 65.0, 78.0],
        val_loss: [1.3, 0.9, 0.7],
        val_accuracy: [38.0, 62.0, 74.0],
        test_loss: 0.6,
        test_accuracy: 76.0
    )
    assert_true(path.exists())
    path.remove()
}

#: The convolution's three gradients against a central difference of the same
#: convolution.
#:
#: All three take a different route from the arithmetic above: the input's and
#: the weights' are the device's own convolution-gradient primitives, with an
#: im2col pair as the fallback, and the bias's is a reduction over the leading
#: axes that is split when there are far more rows than columns -- which for a
#: convolution there always are. Each was a place a wrong answer could hide and
#: still train to a plausible loss.
fn conv_loss(
    shape: list[int],
    wshape: list[int],
    values: list[float],
    which: int
) -> fn(list[float]) -> float {
    return fn(x: list[float]) -> float {
        var input_values: list[float] = []
        var weight_values: list[float] = []
        var bias_values: list[float] = []
        let input_count = element_count_of(shape)
        let weight_count = element_count_of(wshape)
        for index in 0..input_count {
            input_values.push(if which == 0 {
                x[index]
            } else {
                values[index]
            })
        }
        for index in 0..weight_count {
            let at = input_count + index
            weight_values.push(if which == 1 {
                x[at]
            } else {
                values[at]
            })
        }
        for index in 0..wshape[3] {
            let at = input_count + weight_count + index
            bias_values.push(if which == 2 {
                x[at]
            } else {
                values[at]
            })
        }
        let input = Tensor(shape, input_values)
        let weights = Tensor(wshape, weight_values)
        let bias = Tensor([wshape[3]], bias_values)
        let output = conv2d(input, weights, bias: bias, padding: 1)
        let total = jt.sum(output)
        let result = total.download()[0]
        input.free()
        weights.free()
        bias.free()
        output.free()
        total.free()
        return result
    }
}

fn element_count_of(shape: list[int]) -> int {
    var total = 1
    for size in shape { total *= size }
    return total
}
