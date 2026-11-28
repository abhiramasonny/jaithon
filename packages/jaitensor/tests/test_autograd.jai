#: Backward passes against a central difference, and against arithmetic done here.
import jaitensor as jt
import std.gpu as gpu
import std.math
import std.os
from std.random import Random
from jaitensor.losses import sparse_ce_with_delta
from jaitensor.tensor import GradNode, Tensor
from std.test import assert_eq, assert_near, assert_true

fn numerical_grad(
    f: fn(list[float]) -> float,
    x: list[float],
    index: int,
    eps: float = 1e-3
) -> float {
    var plus = [value for value in x]
    var minus = [value for value in x]
    plus[index] += eps
    minus[index] -= eps
    return (f(plus) - f(minus)) / (2.0 * eps)
}

fn reduce_to_scalar_for_test(t: Tensor) -> Tensor {
    return jt.sum(t)
}

fn assert_values_near(actual: list[float], expected: list[float], tolerance: float = 1e-5) -> void {
    assert_eq(actual.len(), expected.len())
    for (index, value) in actual.enumerate() {
        assert_near(value, expected[index], tolerance)
    }
}

fn test_gather_rows_scatters_embedding_grads() -> void {
    if not jt.is_available() { return }
    let table = jt.Tensor([3, 2], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], requires_grad: true)
    defer { table.free() }
    let ids = jt.Tensor([3], [0.0, 2.0, 0.0])
    defer { ids.free() }
    let rows = jt.gather_rows(table, ids)
    let total = jt.sum(rows)
    defer { total.free() }
    let extras = total.backward()
    for tensor in extras { tensor.free() }
    let g = table.grad
    if g is null { throw AssertionError("expected table.grad after embedding gather") }
    assert_values_near(g.download(), [2.0, 2.0, 0.0, 0.0, 1.0, 1.0], 1e-5)
}

#: The group-norm backward worked out on the host from the definition, with
#: nothing in common with the kernels but the shape.
#:
#: Returns the input gradient, then gamma's, then beta's.
fn group_norm_backward_by_hand(
    values: list[float],
    up: list[float],
    gamma: list[float],
    n: int,
    spatial: int,
    channels: int,
    groups: int
) -> tuple[list[float], list[float], list[float]] {
    let gs = channels // groups
    let members = spatial * gs
    var grad_input = [0.0 for _slot in 0..values.len()]
    var grad_gamma = [0.0 for _channel in 0..channels]
    var grad_beta = [0.0 for _channel in 0..channels]
    for sample in 0..n {
        for group in 0..groups {
            var total = 0.0
            for hw in 0..spatial {
                for k in 0..gs {
                    total += values[(sample * spatial + hw) * channels + group * gs + k]
                }
            }
            let centre = total / float(members)
            var spread = 0.0
            for hw in 0..spatial {
                for k in 0..gs {
                    let d = values[(sample * spatial + hw) * channels + group * gs + k] - centre
                    spread += d * d
                }
            }
            let inv = 1.0 / math.sqrt(spread / float(members) + 1e-5)
            var sum_dy = 0.0
            var sum_dy_xhat = 0.0
            for hw in 0..spatial {
                for k in 0..gs {
                    let index = (sample * spatial + hw) * channels + group * gs + k
                    let xhat = (values[index] - centre) * inv
                    let dy = up[index] * gamma[group * gs + k]
                    sum_dy += dy
                    sum_dy_xhat += dy * xhat
                }
            }
            for hw in 0..spatial {
                for k in 0..gs {
                    let index = (sample * spatial + hw) * channels + group * gs + k
                    let xhat = (values[index] - centre) * inv
                    let dy = up[index] * gamma[group * gs + k]
                    let pull = (sum_dy + xhat * sum_dy_xhat) / float(members)
                    grad_input[index] = inv * (dy - pull)
                    grad_gamma[group * gs + k] += up[index] * xhat
                    grad_beta[group * gs + k] += up[index]
                }
            }
        }
    }
    return (grad_input, grad_gamma, grad_beta)
}

fn free_graph(held: list[Tensor]) -> void {
    for tensor in held { tensor.free() }
}

fn clear_grad(tensor: Tensor) -> void {
    let gradient = tensor.grad
    if gradient is not null {
        gradient.free()
        tensor.grad = null
    }
}

#: `op` applied with the constant on the left (`swap` false) or the right.
fn binary_by_name(name: str, constant: Tensor, x: Tensor, swap: bool) -> Tensor {
    let a = if swap { x } else { constant }
    let b = if swap { constant } else { x }
    if name == "add" { return jt.add(a, b) }
    if name == "subtract" { return jt.subtract(a, b) }
    if name == "multiply" { return jt.multiply(a, b) }
    return jt.divide(a, b)
}

#: d/dx of sum(op(c, x)) or sum(op(x, c)), elementwise, done here.
fn binary_grad_by_hand(name: str, c: float, x: float, swap: bool) -> float {
    if name == "add" { return 1.0 }
    if name == "subtract" { return if swap { 1.0 } else { -1.0 } }
    if name == "multiply" { return c }
    return if swap { 1.0 / c } else { -c / (x * x) }
}

fn test_backward_releases_what_only_one_op_saved_for_its_backward() -> void {
    if not jt.is_available() { return }
    if os.env_or("JAITENSOR_BACKWARD_FREE", "1") == "0" { return }
    let logits = jt.Tensor([2, 3], [1.0, 2.0, 0.5, 0.5, -1.0, 2.0], requires_grad: true)
    defer { logits.free() }
    let labels = jt.Tensor([2], [1.0, 2.0])
    defer { labels.free() }
    let loss = jt.SparseCategoricalCrossentropy(from_logits: true).forward(logits, labels)
    let node = loss.creator
    if node is null { throw AssertionError("expected a recorded loss") }
    let saved = node.extras
    assert_true(saved.len() > 0)
    let held = loss.backward()
    for tensor in saved { assert_true(tensor.is_freed()) }
    assert_true(logits.grad is not null)
    free_graph(held)
    loss.free()
}

fn test_no_grad_records_nothing_and_restores_the_previous_state() -> void {
    if not jt.is_available() { return }
    let x = jt.Tensor([2, 2], [1.0, 2.0, 3.0, 4.0])
    defer { x.free() }
    let w = jt.Tensor([2, 2], [0.5, -1.0, 1.5, 2.0], requires_grad: true)
    defer { w.free() }
    let gamma = jt.Tensor([2], [1.0, 1.0], requires_grad: true)
    defer { gamma.free() }
    let beta = jt.Tensor([2], [0.0, 0.0], requires_grad: true)
    defer { beta.free() }
    let labels = jt.Tensor([2], [0.0, 1.0])
    defer { labels.free() }
    assert_true(jt.is_grad_enabled())
    gpu.synchronize()
    let before = gpu.live_buffers()
    var seen: list[bool] = []
    jt.no_grad(fn() -> void {
        seen.push(jt.is_grad_enabled())
        let y = jt.matmul(x, w)
        assert_true(y.creator is null)
        assert_true(not y.requires_grad)
        let z = jt.add(y, w)
        assert_true(z.creator is null)
        let n = jt.layer_norm(z, gamma, beta)
        assert_true(n.creator is null)
        let loss = jt.SparseCategoricalCrossentropy(from_logits: true).forward(n, labels)
        assert_true(loss.creator is null)
        #: Fused while nothing records; the two-step form would leave its
        #: middle tensor to a graph that is never built.
        let gelu_out = jt.linear_gelu(x, w, beta)
        assert_true(gelu_out.creator is null)
        let residual_out = jt.linear_residual(x, w, x)
        assert_true(residual_out.creator is null)
        jt.no_grad(fn() -> void { seen.push(jt.is_grad_enabled()) })
        seen.push(jt.is_grad_enabled())
        for tensor in [y, z, n, loss, gelu_out, residual_out] { tensor.free() }
    })
    assert_eq(seen, [false, false, false])
    assert_true(jt.is_grad_enabled())
    gpu.synchronize()
    assert_eq(gpu.live_buffers(), before)
    assert_true(w.grad is null)

    var raised = false
    try {
        jt.no_grad(fn() -> void { throw ValueError("inside") })
    } catch _failure: ValueError {
        raised = true
    }
    assert_true(raised)
    assert_true(jt.is_grad_enabled())

    let previous = jt.set_grad_enabled(false)
    assert_true(previous)
    let off = jt.matmul(x, w)
    assert_true(off.creator is null)
    off.free()
    assert_true(not jt.set_grad_enabled(true))
    let on = jt.matmul(x, w)
    assert_true(on.creator is not null)
    free_graph(on.discard_graph())
    on.free()
}

#: Softmax cross-entropy of one row and its gradient, in double precision here.
fn ce_row_by_hand(row: list[float], label: int, scale: float) -> (float, list[float]) {
    var peak = row[0]
    for value in row { if value > peak { peak = value } }
    var total = 0.0
    for value in row { total += math.exp(value - peak) }
    let loss = peak + math.log(total) - row[label]
    var grad: list[float] = []
    for (index, value) in row.enumerate() {
        let hit = if index == label { 1.0 } else { 0.0 }
        grad.push((math.exp(value - peak) / total - hit) * scale)
    }
    return (loss, grad)
}

fn filled(shape: list[int], seed: int, requires_grad: bool = false) -> Tensor {
    let tensor = jt.Tensor(shape, requires_grad: requires_grad)
    tensor.buffer().fill_uniform(0.1, 0.9, seed)
    return tensor
}

#: Buffers left behind by three calls of `body` inside `no_grad`, each freeing
#: what it returns, after one call to fill any per-shape cache.
fn no_grad_drift(body: fn() -> Tensor) -> int {
    jt.no_grad(fn() -> void { body().free() })
    gpu.synchronize()
    let before = gpu.live_buffers()
    for _i in 0..3 { jt.no_grad(fn() -> void { body().free() }) }
    gpu.synchronize()
    return gpu.live_buffers() - before
}

fn assert_no_grad_drift(name: str, body: fn() -> Tensor) -> void {
    let drift = no_grad_drift(body)
    if drift != 0 { throw AssertionError(f"{name} left {drift} buffers behind under no_grad") }
}

#: A parameter straight into an op that composes others. Each used to keep
#: its temporaries for a graph because the parameter requires a gradient,
#: and inside `no_grad` no graph ever came to free them.
fn test_no_grad_frees_the_temporaries_of_composed_ops() -> void {
    if not jt.is_available() { return }
    let w = filled([4, 8], 3, requires_grad: true)
    defer { w.free() }
    let t = filled([4, 8], 5)
    defer { t.free() }
    let seq = filled([16, 32], 7, requires_grad: true)
    defer { seq.free() }
    let kv = filled([24, 32], 9, requires_grad: true)
    defer { kv.free() }
    assert_no_grad_drift("mean", || jt.mean(w))
    assert_no_grad_drift("mean over rows", || jt.mean(w, axis: -1))
    assert_no_grad_drift("mse", || jt.mse(w, t))
    assert_no_grad_drift("mse of a target", || jt.mse(t, w))
    assert_no_grad_drift("binary_cross_entropy", || jt.binary_cross_entropy(w, t))
    assert_no_grad_drift("bce with logits", || jt.binary_cross_entropy_with_logits(w, t))
    assert_no_grad_drift("MeanSquaredError", || jt.MeanSquaredError().forward(w, t))
    assert_no_grad_drift("BinaryCrossentropy", || jt.BinaryCrossentropy().forward(w, t))
    assert_no_grad_drift(
        "scaled_dot_product_attention",
        || jt.scaled_dot_product_attention(w, w, w)
    )
    assert_no_grad_drift("multi_head_attention", || jt.multi_head_attention(seq, seq, seq, 4))
    assert_no_grad_drift(
        "multi_head_attention over a longer key",
        || jt.multi_head_attention(seq, kv, kv, 4, causal: true)
    )
    assert_true(w.grad is null)
}

fn std_random() -> Random { return Random.with_seed(1) }
