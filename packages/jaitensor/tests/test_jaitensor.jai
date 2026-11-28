#: The tensor surface: construction, the elementwise and shape operations, and views.
import jaitensor as jt
import std.math
from jaitensor.tensor import Tensor
from std.test import assert_eq, assert_near, assert_throws, assert_true

fn assert_values_near(actual: list[float], expected: list[float], tolerance: float = 1e-5) -> void {
    assert_eq(actual.len(), expected.len())
    for (index, value) in actual.enumerate() {
        assert_near(value, expected[index], tolerance)
    }
}

fn test_tensor_constructors_shape_helpers_and_round_trip() -> void {
    if not jt.is_available() { return }
    let tensor = jt.Tensor([2, 2], [1.0, 2.0, 3.0, 4.0])
    let constant = jt.constant([5.0, 6.0], [2])
    let zeroes = jt.zeros([2])
    let ones = jt.ones([3])
    let full = jt.fill([2], 2.5)
    defer { tensor.free() }
    defer { constant.free() }
    defer { zeroes.free() }
    defer { ones.free() }
    defer { full.free() }
    assert_eq(tensor.shape, [2, 2])
    assert_eq(tensor.rank(), 2)
    assert_eq(tensor.dim(0), 2)
    assert_eq(tensor.dim(-1), 2)
    assert_eq(tensor.download(), [1.0, 2.0, 3.0, 4.0])
    assert_eq(constant.download(), [5.0, 6.0])
    assert_eq(zeroes.download(), [0.0, 0.0])
    assert_eq(ones.download(), [1.0, 1.0, 1.0])
    assert_eq(full.download(), [2.5, 2.5])
    let _error = assert_throws(IndexError, || tensor.dim(2))
}

fn test_matrix_activation_and_classification_operations() -> void {
    if not jt.is_available() { return }
    let a = jt.Tensor([2, 3], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    let b = jt.Tensor([3, 2], [1.0, 2.0, 0.0, 1.0, 2.0, 0.0])
    let product = jt.matmul(a, b)
    let transposed = jt.transpose(a)
    let values = jt.Tensor([1, 3], [-1.0, 0.0, 1.0])
    let relu = jt.relu(values)
    let sigmoid = jt.sigmoid(values)
    let tanh = jt.tanh(values)
    let probabilities = jt.softmax(values)
    let classes = jt.argmax(probabilities)
    let hot = jt.one_hot(classes, 3)
    defer { a.free() }
    defer { b.free() }
    defer { product.free() }
    defer { transposed.free() }
    defer { values.free() }
    defer { relu.free() }
    defer { sigmoid.free() }
    defer { tanh.free() }
    defer { probabilities.free() }
    defer { classes.free() }
    defer { hot.free() }
    assert_values_near(product.download(), [7.0, 4.0, 16.0, 13.0])
    assert_values_near(transposed.download(), [1.0, 4.0, 2.0, 5.0, 3.0, 6.0])
    assert_values_near(relu.download(), [0.0, 0.0, 1.0])
    assert_values_near(sigmoid.download(), [0.268941, 0.5, 0.731059], 1e-5)
    assert_values_near(tanh.download(), [-0.761594, 0.0, 0.761594], 1e-5)
    let result = probabilities.download()
    assert_near(result[0] + result[1] + result[2], 1.0, 1e-5)
    assert_eq(classes.download(), [2.0])
    assert_eq(hot.download(), [0.0, 0.0, 1.0])
}

fn test_device_metric_kernels_accumulate_loss_and_correct_counts() -> void {
    if not jt.is_available() { return }
    let logits = jt.Tensor([2, 3], [0.0, 2.0, 1.0, 4.0, 0.0, 1.0])
    let labels = jt.Tensor([2], [1.0, 0.0])
    let correct = jt.zeros([1])
    let loss_total = jt.zeros([1])
    let mean = jt.Tensor([1], [0.5])
    defer { logits.free() }
    defer { labels.free() }
    defer { correct.free() }
    defer { loss_total.free() }
    defer { mean.free() }
    jt.add_correct_into(logits, labels, correct)
    jt.add_scaled_into(mean, loss_total, 4)
    assert_values_near(correct.download(), [2.0])
    assert_values_near(loss_total.download(), [2.0])
}

fn shaped_identity(x: Tensor[float, 2, 3]) -> Tensor[float, 2, 3] {
    return x
}

fn test_unary_abs_neg_square_and_gelu() -> void {
    if not jt.is_available() { return }
    let x = jt.Tensor([4], [-2.0, -0.0, 0.5, 2.0])
    defer { x.free() }
    let a = jt.abs(x)
    let n = jt.neg(x)
    let s = jt.square(x)
    let g = jt.gelu(jt.Tensor([1], [0.0]))
    defer { a.free() }
    defer { n.free() }
    defer { s.free() }
    defer { g.free() }
    assert_values_near(a.download(), [2.0, 0.0, 0.5, 2.0], 1e-5)
    assert_values_near(n.download(), [2.0, 0.0, -0.5, -2.0], 1e-5)
    assert_values_near(s.download(), [4.0, 0.0, 0.25, 4.0], 1e-5)
    assert_values_near(g.download(), [0.0], 1e-5)
}

fn test_where_squeeze_stack_and_pow() -> void {
    if not jt.is_available() { return }
    let cond = jt.Tensor([3], [1.0, 0.0, 1.0])
    let left = jt.Tensor([3], [2.0, 3.0, 4.0])
    let right = jt.Tensor([3], [8.0, 9.0, 10.0])
    defer { cond.free() }
    defer { left.free() }
    defer { right.free() }
    let picked = jt.where(cond, left, right)
    defer { picked.free() }
    assert_values_near(picked.download(), [2.0, 9.0, 4.0], 1e-5)
    let unit = jt.unsqueeze(left, 0)
    defer { unit.free() }
    assert_eq(unit.shape, [1, 3])
    let back = jt.squeeze(unit, axis: 0)
    defer { back.free() }
    assert_eq(back.shape, [3])
    let stacked = jt.stack([left, right])
    defer { stacked.free() }
    assert_eq(stacked.shape, [2, 3])
    let squared = jt.pow(left, 2.0)
    defer { squared.free() }
    assert_values_near(squared.download(), [4.0, 9.0, 16.0], 1e-4)
}

fn test_ones_full_skip_host_lists_and_layouts() -> void {
    if not jt.is_available() { return }
    let ones = jt.ones([3])
    let filled = jt.fill([2], 7.0)
    defer { ones.free() }
    defer { filled.free() }
    assert_eq(ones.download(), [1.0, 1.0, 1.0])
    assert_eq(filled.download(), [7.0, 7.0])
    let nhwc = jt.Tensor([1, 2, 2, 1], [1.0, 2.0, 3.0, 4.0])
    defer { nhwc.free() }
    let nchw = jt.nchw(nhwc)
    defer { nchw.free() }
    assert_eq(nchw.shape, [1, 1, 2, 2])
    assert_values_near(nchw.download(), [1.0, 2.0, 3.0, 4.0], 1e-5)
    let back = jt.nhwc(nchw)
    defer { back.free() }
    assert_values_near(back.download(), [1.0, 2.0, 3.0, 4.0], 1e-5)
    let src = jt.Tensor([2, 1], [1.0, 2.0])
    defer { src.free() }
    let tiled = jt.repeat(src, 3)
    defer { tiled.free() }
    assert_eq(tiled.shape, [2, 3])
    assert_values_near(tiled.download(), [1.0, 1.0, 1.0, 2.0, 2.0, 2.0], 1e-5)
    let pred = jt.Tensor([2], [0.9, 0.1])
    let target = jt.Tensor([2], [1.0, 0.0])
    defer { pred.free() }
    defer { target.free() }
    let loss = jt.binary_cross_entropy(pred, target)
    defer { loss.free() }
    assert_true(loss.download()[0] > 0.0)
    assert_true(loss.download()[0] < 0.5)
}

fn test_eye_flip_upsample_and_split_heads() -> void {
    if not jt.is_available() { return }
    let ident = jt.eye(3)
    defer { ident.free() }
    assert_eq(ident.download(), [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0])
    let src = jt.Tensor([2, 3], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    defer { src.free() }
    let flipped = jt.flip(src)
    defer { flipped.free() }
    assert_eq(flipped.download(), [3.0, 2.0, 1.0, 6.0, 5.0, 4.0])
    let image = jt.Tensor([1, 1, 2, 1], [1.0, 2.0])
    defer { image.free() }
    let up = jt.upsample_nearest2d(image, 2)
    defer { up.free() }
    assert_eq(up.shape, [1, 2, 4, 1])
    assert_eq(up.download(), [1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 2.0, 2.0])
    #: A channel count that divides by four takes the widened kernel, which
    #: moves a float4 a thread and works out its position once for the group
    #: rather than once a channel. The row above keeps the narrow one covered.
    let wide_in = jt.Tensor([1, 1, 2, 4], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    defer { wide_in.free() }
    let wide_up = jt.upsample_nearest2d(wide_in, 2)
    defer { wide_up.free() }
    assert_eq(wide_up.shape, [1, 2, 4, 4])
    let one_row = [1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 5.0, 6.0, 7.0, 8.0]
    assert_eq(wide_up.download(), one_row + one_row)
    let packed_in = jt.Tensor([2, 4], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    defer { packed_in.free() }
    let split = jt.split_heads(packed_in, 2)
    defer { split.free() }
    assert_eq(split.shape, [4, 2])
    assert_eq(split.download(), [1.0, 2.0, 5.0, 6.0, 3.0, 4.0, 7.0, 8.0])
    let merged = jt.merge_heads(split, 2, 2)
    defer { merged.free() }
    assert_eq(merged.download(), packed_in.download())
}

fn test_tril_and_bce_with_logits() -> void {
    if not jt.is_available() { return }
    let square = jt.Tensor([2, 2], [1.0, 2.0, 3.0, 4.0])
    defer { square.free() }
    let lower = jt.tril(square)
    defer { lower.free() }
    assert_eq(lower.download(), [1.0, 0.0, 3.0, 4.0])
    let logits = jt.Tensor([2], [0.0, 10.0], requires_grad: true)
    let target = jt.Tensor([2], [0.0, 1.0])
    defer { logits.free() }
    defer { target.free() }
    let loss = jt.binary_cross_entropy_with_logits(logits, target)
    defer { loss.free() }
    assert_near(loss.download()[0], math.log(2.0) / 2.0, 1e-4)
    let extras = loss.backward()
    for tensor in extras { tensor.free() }
    let g = logits.grad
    if g is null { throw AssertionError("expected logits.grad after bce_with_logits") }
    assert_near(g.download()[0], 0.25, 1e-4)
    assert_near(g.download()[1], 0.0, 1e-4)
}

#: The four exports no test called directly.
#:
#: Three of them are reached through something else -- the activations through
#: `Dense`, the NCHW convolution through jaicv's imported graphs -- so the gap
#: was in this suite rather than in the code. `rsqrt` had no caller anywhere,
#: which is the one worth checking: an unused export is an unverified one.
fn test_the_exports_no_test_reached() -> void {
    if not jt.is_available() { return }
    let x = jt.Tensor([2, 3], [4.0, 1.0, 0.25, 16.0, 100.0, 0.0625])
    defer { x.free() }
    let roots = jt.rsqrt(x).download()
    let wanted = [0.5, 1.0, 2.0, 0.25, 0.1, 4.0]
    for index in 0..wanted.len() {
        assert_near(roots[index], wanted[index], 1e-5, f"rsqrt at {index}")
    }

    let mixed = jt.Tensor([2, 3], [-2.0, -0.5, 0.0, 0.5, 2.0, 3.0])
    defer { mixed.free() }
    let curved = jt.silu(mixed).download()
    for (index, value) in [-2.0, -0.5, 0.0, 0.5, 2.0, 3.0].enumerate() {
        #: x * sigmoid(x), which is what the layer applies.
        let want = value / (1.0 + math.exp(-value))
        assert_near(curved[index], want, 1e-5, f"silu at {index}")
    }
    #: A hundredth below zero, which is the slope the kernel is written with.
    let leaky = jt.leaky_relu(mixed).download()
    for (index, value) in [-2.0, -0.5, 0.0, 0.5, 2.0, 3.0].enumerate() {
        let want = if value > 0.0 { value } else { value * 0.01 }
        assert_near(leaky[index], want, 1e-5, f"leaky_relu at {index}")
    }

    #: One channel, one 2x2 kernel of ones over a 3x3 ramp: each output is the
    #: sum of the square it covers.
    let image = jt.Tensor([1, 1, 3, 3], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])
    defer { image.free() }
    let weights = jt.Tensor([1, 1, 2, 2], [1.0, 1.0, 1.0, 1.0])
    defer { weights.free() }
    let convolved = jt.conv2d_nchw(image, weights)
    defer { convolved.free() }
    assert_eq(convolved.shape, [1, 1, 2, 2])
    let sums = convolved.download()
    for (index, want) in [12.0, 16.0, 24.0, 28.0].enumerate() {
        assert_near(sums[index], want, 1e-5, f"conv2d_nchw at {index}")
    }
}
