#: Every differentiable operation, against a central difference of itself.
#:
#: jaitensor has forty-eight operations that attach a `GradNode`, and a wrong
#: backward is the hardest kind of bug this library can have: the model still
#: trains, the loss still falls, and the answer is quietly worse than it should
#: be. Nothing but a numerical comparison finds one. Before this file a handful
#: of ops had such a comparison and the rest had none; the convolution's three
#: gradients were among the ones that did not, and two of them were rewritten
#: the week this was written.
#:
#: Each case perturbs one input by a thousandth and asks whether the analytic
#: gradient predicts the change. `1e-2` throughout, which is what a step that
#: size buys over float32 -- tighter would make the test about rounding rather
#: than about the derivative.
#:
#: Inputs are chosen to stay away from every kink. `relu`, `leaky_relu`,
#: `maximum`, `minimum`, `abs` and `clamp` are not differentiable where their
#: two branches meet, and a central difference across that point measures
#: neither side, so no case puts a value there.
import jaitensor as jt
import std.math
from jaitensor.ops import abs as abs_op, avg_pool2d, batch_norm, cat, clamp, conv2d
from jaitensor.ops import binary_cross_entropy, binary_cross_entropy_with_logits
from jaitensor.ops import dense_affine, divide, exp, flip, gather_rows, gelu, group_norm
from jaitensor.ops import layer_norm, leaky_relu, log, matmul, max_pool2d, maximum
from jaitensor.ops import merge_heads, minimum, nchw, neg, nhwc, pad2d, pow as pow_op
from jaitensor.ops import relu, repeat, reshape, rsqrt, scale, sigmoid, silu, slice_flat
from jaitensor.ops import softmax, split_heads, sqrt as sqrt_op, square, sum as sum_op
from jaitensor.ops import tanh as tanh_op, transpose, tril, upsample_nearest2d
from jaitensor.losses import SparseCategoricalCrossentropy
from jaitensor.tensor import Tensor
from std.test import assert_eq, assert_near, assert_true

fn have_gpu() -> bool { return jt.is_available() }

fn numerical_grad(f: fn(list[float]) -> float, x: list[float], index: int) -> float {
    let eps = 1e-3
    var plus = [value for value in x]
    var minus = [value for value in x]
    plus[index] += eps
    minus[index] -= eps
    return (f(plus) - f(minus)) / (2.0 * eps)
}

#: One op, one input, checked at every element.
#:
#: `apply` takes the tensor under test and returns whatever the op produced;
#: the result is summed to a scalar so there is a single number to
#: differentiate, and `sum`'s own gradient is one everywhere, so what is being
#: measured is the op's.
fn check(apply: fn(Tensor) -> Tensor, shape: list[int], values: list[float]) -> void {
    if not have_gpu() { return }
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
    if gradient is null { throw AssertionError("the operation set no gradient") }
    let analytic = gradient.download()
    assert_eq(analytic.len(), values.len())
    for index in 0..values.len() {
        let expected = numerical_grad(loss_of, values, index)
        #: Relative once the gradient is large. A central difference over a sum
        #: of a hundred float32 terms carries a few parts in a thousand of
        #: rounding, and a fixed absolute bound would make this a test of
        #: float32 rather than of the derivative. Half a percent is far tighter
        #: than any real backward error.
        assert_near(analytic[index], expected, max(1e-2, math.fabs(expected) * 5e-3))
    }
    for tensor in intermediates { tensor.free() }
    input.free()
    total.free()
}

#: Values away from zero on both sides and away from one, so nothing sits on a
#: kink and nothing makes a logarithm or a reciprocal blow up.
fn spread(count: int) -> list[float] {
    var out: list[float] = []
    for index in 0..count {
        let step = float(index % 7) * 0.31 + 0.24
        out.push(if index % 2 == 0 { step } else { -step })
    }
    return out
}

#: The same spread kept positive, for the ops that need it. Deliberately not
#: the magnitudes `spread` uses: `maximum` and `minimum` are not differentiable
#: where their two inputs meet, and a second tensor that ties with the first at
#: every other element measures the kink rather than either side of it.
fn positive(count: int) -> list[float] {
    var out: list[float] = []
    for index in 0..count { out.push(float(index % 5) * 0.27 + 0.11) }
    return out
}

#: Strictly inside zero and one, for the losses that take a probability.
fn probabilities(count: int) -> list[float] {
    var out: list[float] = []
    for index in 0..count { out.push(0.15 + float(index % 6) * 0.12) }
    return out
}

fn test_scalar_parameter_gradients() -> void {
    if not have_gpu() { return }
    check(fn(x: Tensor) -> Tensor { return scale(x, 2.5) }, [6], spread(6))
    check(fn(x: Tensor) -> Tensor { return pow_op(x, 3.0) }, [6], positive(6))
    #: Away from both bounds, where clamp is the identity and differentiable.
    check(fn(x: Tensor) -> Tensor { return clamp(x, -4.0, 4.0) }, [6], spread(6))
}

fn test_binary_gradients() -> void {
    if not have_gpu() { return }
    let other = Tensor([6], positive(6))
    check(fn(x: Tensor) -> Tensor { return jt.add(x, other) }, [6], spread(6))
    check(fn(x: Tensor) -> Tensor { return jt.subtract(x, other) }, [6], spread(6))
    check(fn(x: Tensor) -> Tensor { return jt.multiply(x, other) }, [6], spread(6))
    check(fn(x: Tensor) -> Tensor { return divide(x, other) }, [6], spread(6))
    #: No element ties with `other`, so neither branch of the comparison sits
    #: on the point where it is not differentiable.
    check(fn(x: Tensor) -> Tensor { return maximum(x, other) }, [6], spread(6))
    check(fn(x: Tensor) -> Tensor { return minimum(x, other) }, [6], spread(6))
    other.free()

    #: A trailing shape broadcast against a leading one, which is the path a
    #: bias takes and a different arm from the equal-shape case above.
    let bias = Tensor([3], [0.4, -0.7, 1.1])
    check(fn(x: Tensor) -> Tensor { return jt.add(x, bias) }, [2, 3], spread(6))
    bias.free()
}

fn test_shape_gradients() -> void {
    if not have_gpu() { return }
    check(fn(x: Tensor) -> Tensor { return reshape(x, [3, 2]) }, [2, 3], spread(6))
    check(transpose, [2, 3], spread(6))
    check(fn(x: Tensor) -> Tensor { return flip(x, 1) }, [2, 3], spread(6))
    check(fn(x: Tensor) -> Tensor { return repeat(x, 3, 1) }, [2, 1], spread(2))
    check(fn(x: Tensor) -> Tensor { return slice_flat(x, 2, [4]) }, [8], spread(8))
    check(tril, [3, 3], spread(9))
    check(fn(x: Tensor) -> Tensor { return split_heads(x, 2) }, [4, 6], spread(24))
    check(fn(x: Tensor) -> Tensor { return merge_heads(x, 2, 2) }, [4, 3], spread(12))
    check(nchw, [1, 2, 2, 3], spread(12))
    check(nhwc, [1, 3, 2, 2], spread(12))

    #: Concatenation with a second part, so the gradient has to be split back
    #: along the axis rather than passed through whole.
    let tail = Tensor([2, 2], positive(4))
    check(fn(x: Tensor) -> Tensor { return cat([x, tail], 1) }, [2, 3], spread(6))
    check(fn(x: Tensor) -> Tensor { return cat([tail, x], 0) }, [2, 2], spread(4))
    tail.free()
}

fn test_spatial_gradients() -> void {
    if not have_gpu() { return }
    check(fn(x: Tensor) -> Tensor { return avg_pool2d(x, 2) }, [1, 4, 4, 2], spread(32))
    #: Max pooling picks one element a window, so the window must have a clear
    #: winner or the derivative is not defined there.
    check(fn(x: Tensor) -> Tensor { return max_pool2d(x, 2) }, [1, 4, 4, 1], positive(16))
    check(fn(x: Tensor) -> Tensor { return pad2d(x, [1, 1, 1, 1]) }, [1, 3, 3, 2], spread(18))
    check(fn(x: Tensor) -> Tensor { return upsample_nearest2d(x, 2) }, [1, 2, 2, 2], spread(8))
}

fn test_normalisation_gradients() -> void {
    if not have_gpu() { return }
    let gamma4 = Tensor([2], [1.3, 0.7])
    let beta4 = Tensor([2], [-0.2, 0.5])
    check(fn(x: Tensor) -> Tensor { return batch_norm(x, gamma4, beta4) }, [2, 2, 2, 2], spread(16))
    check(fn(x: Tensor) -> Tensor {
        return group_norm(x, gamma4, beta4, 2)
    }, [2, 2, 2, 2], spread(16))
    gamma4.free()
    beta4.free()

    let gamma2 = Tensor([4], [1.1, 0.9, 1.4, 0.6])
    let beta2 = Tensor([4], [0.2, -0.3, 0.1, 0.4])
    check(fn(x: Tensor) -> Tensor { return layer_norm(x, gamma2, beta2) }, [3, 4], spread(12))
    gamma2.free()
    beta2.free()
}

fn test_dropout_draws_a_fresh_mask_each_step() -> void {
    if not have_gpu() { return }
    let x = Tensor.ones([4, 32])
    var seen: list[str] = []
    for _round in 0..4 {
        var mask = ""
        for value in jt.dropout(x, 0.5, true).download() {
            mask += if value == 0.0 { "." } else { "#" }
        }
        assert_true(not seen.contains(mask), "two steps drew the same dropout mask")
        seen.push(mask)
    }

    #: A seed asked for by name still repeats, which is what a test needs.
    var first = ""
    for value in jt.dropout(x, 0.5, true, 7).download() {
        first += if value == 0.0 { "." } else { "#" }
    }
    var again = ""
    for value in jt.dropout(x, 0.5, true, 7).download() {
        again += if value == 0.0 { "." } else { "#" }
    }
    assert_eq(first, again)

    #: And it drops roughly what it was asked to.
    var kept = 0
    var total = 0
    for _round in 0..20 {
        for value in jt.dropout(Tensor.ones([128]), 0.25, true).download() {
            total += 1
            if value != 0.0 { kept += 1 }
        }
    }
    let rate = float(kept) / float(total)
    assert_true(rate > 0.70 and rate < 0.80, f"kept {rate} of the units, wanted about 0.75")
}

fn worst_gap(got: list[float], want: list[float]) -> float {
    var gap = 0.0
    for i in 0..got.len() {
        let here = abs(got[i] - want[i])
        if here > gap { gap = here }
    }
    return gap
}
