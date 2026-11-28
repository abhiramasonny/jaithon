#: Attention, fused and flash, against the same arithmetic written one head at a time.
import jaitensor as jt
import std.gpu as gpu
import std.math
from jaitensor.layers import MultiHeadAttention
from jaitensor.tensor import Tensor
from std.io import Path
from std.random import Random
from std.test import assert_eq, assert_near, assert_throws, assert_true

fn assert_values_near(actual: list[float], expected: list[float], tolerance: float = 1e-5) -> void {
    assert_eq(actual.len(), expected.len())
    for (index, value) in actual.enumerate() {
        assert_near(value, expected[index], tolerance)
    }
}

#: `multi_head_attention` against the same arithmetic written one head at a
#: time, at sizes the batched GEMM actually tiles.
#:
#: The tests above run at sequence two and head dimension two, where every
#: product is a single tile and split-K never engages, so they say nothing
#: about the batched dispatch that carries the per-head products. These sizes
#: do: 128 divides the tile shape exactly and takes the direct kernel, 100 does
#: not and takes the staged one, and both run enough heads that a mistake in
#: the per-matrix stride shows as one head holding another head's answer rather
#: than as rounding.
#:
#: The temporaries come back rather than being freed here because the caller
#: that asks for gradients needs them alive until backward has read them.
fn attention_by_head(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    heads: int,
    seq: int,
    hd: int
) -> (Tensor, list[Tensor]) {
    let factor = 1.0 / math.sqrt(float(hd))
    let qs = jt.split_heads(query, heads)
    let ks = jt.split_heads(key, heads)
    let vs = jt.split_heads(value, heads)
    var held: list[Tensor] = [qs, ks, vs]
    var parts: list[Tensor] = []
    for h in 0..heads {
        let qh = jt.slice_flat(qs, h * seq * hd, [seq, hd])
        let kh = jt.slice_flat(ks, h * seq * hd, [seq, hd])
        let vh = jt.slice_flat(vs, h * seq * hd, [seq, hd])
        let scores = jt.matmul(qh, kh, trans_b: true)
        let scaled = jt.scale(scores, factor)
        let probs = jt.softmax(scaled)
        parts.push(jt.matmul(probs, vh))
        for tensor in [qh, kh, vh, scores, scaled, probs] { held.push(tensor) }
    }
    let packed = jt.cat(parts)
    for part in parts { held.push(part) }
    held.push(packed)
    return (jt.merge_heads(packed, heads, seq), held)
}

#: Q, K and V carry gradients so that the differentiable composition runs.
#:
#: Without `requires_grad` this routes to the fused inference kernel, which
#: never materialises the scores and shares no code with the path under test:
#: the check then passes with the batched dispatch's per-matrix stride set to
#: zero. The gradient test below cannot stand in for this one either, because
#: the gradients of `sum(attention(q, k, v))` are recomputed from the
#: probabilities and never read the forward context product at all.
fn check_attention_against_per_head(seq: int, dim: int, heads: int) -> void {
    let hd = dim // heads
    let q = Tensor([seq, dim], requires_grad: true)
    let k = Tensor([seq, dim], requires_grad: true)
    let v = Tensor([seq, dim], requires_grad: true)
    defer { q.free() }
    defer { k.free() }
    defer { v.free() }
    q.buffer().fill_uniform(-1.0, 1.0, 11)
    k.buffer().fill_uniform(-1.0, 1.0, 22)
    v.buffer().fill_uniform(-1.0, 1.0, 33)
    let fused = jt.multi_head_attention(q, k, v, heads)
    defer { fused.free() }
    defer { for tensor in fused.discard_graph() { tensor.free() } }
    let (apart, held) = attention_by_head(q, k, v, heads, seq, hd)
    defer { apart.free() }
    defer { for tensor in held { if not tensor.is_freed() { tensor.free() } } }
    assert_eq(fused.shape, [seq, dim])
    assert_values_near(fused.download(), apart.download(), 1e-3)
}

#: Deterministic values in [-1, 1] that a host reference can rebuild exactly.
fn wave(count: int, phase: float) -> list[float] {
    var out: list[float] = []
    for index in 0..count { out.push(math.sin(float(index) * 0.731 + phase)) }
    return out
}

#: Attention computed on the host in float64, for `query` `[tq, heads * hd]`
#: against `key`/`value` `[tk, heads * hd]`. With `causal`, query row `i`
#: sees key rows up to `i + tk - tq`, which is the alignment a KV cache needs.
fn host_attention(
    query: list[float],
    key: list[float],
    value: list[float],
    tq: int,
    tk: int,
    heads: int,
    hd: int,
    causal: bool
) -> list[float] {
    let dim = heads * hd
    let factor = 1.0 / math.sqrt(float(hd))
    var out: list[float] = [0.0 for _ in 0..tq * dim]
    for h in 0..heads {
        for i in 0..tq {
            let limit = if causal { i + tk - tq + 1 } else { tk }
            var scores: list[float] = []
            var peak = -1.0e300
            for j in 0..limit {
                var dot = 0.0
                for d in 0..hd { dot += query[i * dim + h * hd + d] * key[j * dim + h * hd + d] }
                let s = dot * factor
                scores.push(s)
                if s > peak { peak = s }
            }
            var total = 0.0
            for j in 0..limit {
                scores[j] = math.exp(scores[j] - peak)
                total += scores[j]
            }
            for d in 0..hd {
                var acc = 0.0
                for j in 0..limit { acc += scores[j] * value[j * dim + h * hd + d] }
                out[i * dim + h * hd + d] = acc / total
            }
        }
    }
    return out
}

fn host_matmul(a: list[float], b: list[float], rows: int, inner: int, columns: int) -> list[float] {
    var out: list[float] = [0.0 for _ in 0..rows * columns]
    for r in 0..rows {
        for c in 0..columns {
            var acc = 0.0
            for i in 0..inner { acc += a[r * inner + i] * b[i * columns + c] }
            out[r * columns + c] = acc
        }
    }
    return out
}

fn free_all(tensors: list[Tensor]) -> void {
    for tensor in tensors { if not tensor.is_freed() { tensor.free() } }
}

#: `sum(layer(x) * w)` for the finite-difference checks below, freeing the
#: graph it built.
fn layer_objective(layer: MultiHeadAttention, x: Tensor, w: Tensor) -> float {
    let y = layer.forward(x)
    let product = jt.multiply(y, w)
    let total = jt.sum(product)
    let value = total.download()[0]
    free_all(total.discard_graph())
    total.free()
    return value
}

#: One recorded torch case: `[seq, heads * hd]` causal attention.
class TorchCase {
    pub let seq: int
    pub let hd: int
    pub let heads: int
    pub let loss: float
    pub let rows: list[list[float]]

    pub fn init(self, seq: int, hd: int, heads: int, loss: float, rows: list[list[float]]) {
        self.seq = seq
        self.hd = hd
        self.heads = heads
        self.loss = loss
        self.rows = rows
    }
}

fn torch_cases() -> list[TorchCase] {
    let lines = Path("packages/jaitensor/tests/oracle/causal_sdpa.txt").read_text().split("\n")
    var cases: list[TorchCase] = []
    var index = 0
    while index + 4 < lines.len() {
        let header = lines[index].split(" ")
        if header.len() != 5 or header[0] != "case" {
            index += 1
            continue
        }
        var rows: list[list[float]] = []
        for offset in 1..5 {
            rows.push([float(text) for text in lines[index + offset].split(" ")])
        }
        cases.push(
            TorchCase(int(header[1]), int(header[2]), int(header[3]), float(header[4]), rows)
        )
        index += 5
    }
    return cases
}

fn sample_positions(size: int) -> list[int] {
    return [(j * 7919 + 13) % size for j in 0..64]
}

fn assert_samples_near(
    values: list[float],
    expected: list[float],
    positions: list[int],
    absolute: float,
    relative: float
) -> void {
    for (j, position) in positions.enumerate() {
        let want = expected[j]
        assert_near(values[position], want, absolute + relative * math.fabs(want))
    }
}

#: Every inference route against the host, including the ones the torch cases
#: do not reach: fewer queries than keys (a continued sequence), the decode
#: kernel at one to seven rows, the MPSGraph fallback at a head width neither
#: device kernel takes, and one head.
fn check_route(tq: int, tk: int, heads: int, hd: int, causal: bool, tolerance: float) -> void {
    let dim = heads * hd
    let qs = wave(tq * dim, 0.2)
    let ks = wave(tk * dim, 1.3)
    let vs = wave(tk * dim, 2.4)
    let q = Tensor([tq, dim], qs)
    let k = Tensor([tk, dim], ks)
    let v = Tensor([tk, dim], vs)
    let y = jt.multi_head_attention(q, k, v, heads, causal: causal)
    let expected = host_attention(qs, ks, vs, tq, tk, heads, hd, causal)
    assert_values_near(y.download(), expected, tolerance)
    let qg = Tensor([tq, dim], qs, requires_grad: true)
    let yg = jt.multi_head_attention(qg, k, v, heads, causal: causal)
    assert_values_near(yg.download(), expected, 1e-4)
    free_all(yg.discard_graph())
    free_all([q, k, v, y, qg, yg])
}

#: A cached layer fed a prompt and then one row at a time gives, for every new
#: row, what the uncached causal layer gives for that row of the whole prefix,
#: and allocates nothing that outlives a step.
fn check_cache_matches_whole_prefix(dim: int, heads: int, prompt: int, total: int) -> void {
    let layer = jt.MultiHeadAttention(dim, heads: heads, causal: true)
    defer { layer.free() }
    layer.build(dim, Random.with_seed(7))
    for parameter in layer.parameters() { parameter.requires_grad = false }
    let xs = wave(total * dim, 0.6)
    let whole = Tensor([total, dim], xs)
    defer { whole.free() }
    let reference = layer.forward(whole)
    let expected = reference.download()
    reference.free()
    layer.start_cache(total)
    var got: list[float] = []
    var live = -1
    var start = 0
    while start < total {
        let count = if start == 0 { prompt } else { 1 }
        let rows = whole.view(start * dim, [count, dim])
        let y = layer.forward(rows)
        for value in y.download() { got.push(value) }
        y.free()
        rows.free()
        start += count
        gpu.synchronize()
        if start > prompt + 1 {
            if live < 0 { live = gpu.live_buffers() }
            assert_eq(gpu.live_buffers(), live)
        }
    }
    assert_eq(layer.cache_length(), total)
    #: The whole-prefix forward takes the half-precision prefill kernel; the
    #: decode kernel reads float32.
    assert_values_near(got, expected, 4e-3)
    layer.reset_cache()
    assert_eq(layer.cache_length(), 0)
    let again = whole.view(0, [prompt, dim])
    let first = layer.forward(again)
    assert_values_near(first.download(), expected[0:prompt * dim], 4e-3)
    first.free()
    again.free()
    layer.free_cache()
}

#: Gradients of `sum(attention(q, k, v) * w)` for whichever of Q, K and V
#: train, as host lists in Q, K, V order; an input that does not train gives
#: an empty list. Runs `steps` times and checks the last runs allocate
#: nothing that outlives a step.
fn batched_grads(
    shape: list[int],
    heads: int,
    causal: bool,
    trains: list[bool],
    steps: int
) -> list[list[float]] {
    let count = shape[0] * shape[1] * shape[2]
    let inputs = [
        Tensor(shape, wave(count, 0.3), requires_grad: trains[0]),
        Tensor(shape, wave(count, 1.1), requires_grad: trains[1]),
        Tensor(shape, wave(count, 2.3), requires_grad: trains[2]),
    ]
    let w = Tensor(shape, wave(count, 0.9))
    var grads: list[list[float]] = [[], [], []]
    var live = -1
    for step in 0..steps {
        let y = jt.multi_head_attention(inputs[0], inputs[1], inputs[2], heads, causal: causal)
        let total = jt.sum(jt.multiply(y, w))
        let held = total.backward()
        for (index, input) in inputs.enumerate() {
            let g = input.grad
            if trains[index] {
                assert_true(g is not null)
                if g is not null { grads[index] = g.download() }
            }
            if g is not null { g.free() }
            input.grad = null
        }
        free_all(held)
        free_all([total, y])
        gpu.synchronize()
        if step == 1 { live = gpu.live_buffers() }
        if step > 1 { assert_eq(gpu.live_buffers(), live) }
    }
    free_all(inputs)
    w.free()
    return grads
}

#: Gradients of the layer's parameters with some of them frozen, as host
#: lists (empty for a frozen one), over `steps` steps that must not grow the
#: live buffer count.
fn layer_grads_with_frozen(frozen: list[int], causal: bool, steps: int) -> list[list[float]] {
    let seq = 64
    let dim = 64
    let layer = jt.MultiHeadAttention(dim, heads: 1, causal: causal)
    defer { layer.free() }
    layer.build(dim, Random.with_seed(3))
    let params = layer.parameters()
    for index in frozen { params[index].requires_grad = false }
    let x = Tensor([seq, dim], wave(seq * dim, 0.4))
    let w = Tensor([seq, dim], wave(seq * dim, 1.9))
    var grads: list[list[float]] = [[], [], [], []]
    var live = -1
    for step in 0..steps {
        jt.zero_grad(params)
        let y = layer.forward(x)
        let total = jt.sum(jt.multiply(y, w))
        let held = total.backward()
        #: A frozen parameter that feeds a recorded product may still be
        #: handed a gradient (matmul's backward fills both operands), so
        #: only the trained ones are checked; `zero_grad` frees the rest.
        for (index, param) in params.enumerate() {
            if index in frozen { continue }
            let g = param.grad
            assert_true(g is not null)
            if g is not null { grads[index] = g.download() }
        }
        free_all(held)
        free_all([total, y])
        gpu.synchronize()
        if step == 1 { live = gpu.live_buffers() }
        if step > 1 { assert_eq(gpu.live_buffers(), live) }
    }
    jt.zero_grad(params)
    free_all([x, w])
    return grads
}

#: Rows `lo..hi` of every sequence in a `[batch, total, dim]` host block, as
#: a `[batch, hi - lo, dim]` block.
fn sequence_rows(
    values: list[float],
    batch: int,
    total: int,
    dim: int,
    lo: int,
    hi: int
) -> list[float] {
    var out: list[float] = []
    for b in 0..batch {
        let base = b * total * dim
        for value in values[base + lo * dim:base + hi * dim] { out.push(value) }
    }
    return out
}

#: The layer's output and gradients for `sum(layer(x) * w)`, in the order
#: output, dx, then each parameter's gradient. `x` is fed as one
#: `[batch, seq, dim]` block when `batched`, and otherwise one `[seq, dim]`
#: sequence at a time with the parameter gradients summed across them.
fn layer_batch_pass(
    layer: MultiHeadAttention,
    batch: int,
    seq: int,
    xs: list[float],
    ws: list[float],
    batched: bool,
    trains: bool
) -> list[list[float]] {
    let dim = layer.dim
    let params = layer.parameters()
    jt.zero_grad(params)
    var out: list[list[float]] = [[], []]
    let pieces = if batched { [[batch, seq, dim]] } else { [[seq, dim] for _ in 0..batch] }
    for (index, shape) in pieces.enumerate() {
        let lo = index * seq * dim
        let hi = if batched { batch * seq * dim } else { lo + seq * dim }
        let x = Tensor(shape, xs[lo:hi], requires_grad: trains)
        let w = Tensor(shape, ws[lo:hi])
        let y = layer.forward(x)
        assert_eq(y.shape, shape)
        for value in y.download() { out[0].push(value) }
        if trains {
            let total = jt.sum(jt.multiply(y, w))
            free_all(total.backward())
            total.free()
            let g = x.grad
            assert_true(g is not null)
            if g is not null { for value in g.download() { out[1].push(value) } }
        }
        free_all([x, w, y])
    }
    if trains {
        for param in params {
            let g = param.grad
            assert_true(g is not null)
            if g is not null { out.push(g.download()) }
        }
    }
    jt.zero_grad(params)
    return out
}

#: A batch through the layer must equal each sequence through it alone, with
#: gradients recorded and without, and leak nothing a step.
fn check_layer_takes_a_batch(batch: int, seq: int, dim: int, heads: int, causal: bool) -> void {
    let layer = jt.MultiHeadAttention(dim, heads: heads, causal: causal)
    defer { layer.free() }
    layer.build(dim, Random.with_seed(4))
    let xs = wave(batch * seq * dim, 0.7)
    let ws = wave(batch * seq * dim, 1.9)
    let together = layer_batch_pass(layer, batch, seq, xs, ws, true, true)
    let alone = layer_batch_pass(layer, batch, seq, xs, ws, false, true)
    assert_eq(together.len(), 6)
    for (index, values) in together.enumerate() {
        assert_values_near(values, alone[index], 1e-4)
    }
    #: Without a graph the batch takes the inference kernels, which hold Q, K
    #: and V in half precision, and must hand back everything it allocates.
    for param in layer.parameters() { param.requires_grad = false }
    let quick = layer_batch_pass(layer, batch, seq, xs, ws, true, false)
    assert_values_near(quick[0], alone[0], 4e-3)
    var live = -1
    for step in 0..3 {
        let x = Tensor([batch, seq, dim], xs)
        let y = layer.forward(x)
        free_all([x, y])
        gpu.synchronize()
        if step == 1 { live = gpu.live_buffers() }
        if step > 1 { assert_eq(gpu.live_buffers(), live) }
    }
    for param in layer.parameters() { param.requires_grad = true }
}

#: A batch of sequences decoded through the cache, a prompt and then one row
#: at a time, equals the uncached batch for every sequence and position.
fn check_batched_cache(batch: int, dim: int, heads: int, prompt: int, total: int) -> void {
    let layer = jt.MultiHeadAttention(dim, heads: heads, causal: true)
    defer { layer.free() }
    layer.build(dim, Random.with_seed(11))
    for parameter in layer.parameters() { parameter.requires_grad = false }
    let xs = wave(batch * total * dim, 0.6)
    let whole = Tensor([batch, total, dim], xs)
    defer { whole.free() }
    let reference = layer.forward(whole)
    let expected = reference.download()
    reference.free()
    layer.start_cache(total, batch: batch)
    assert_eq(layer.cache_batch_size(), batch)
    var got: list[list[float]] = [[] for _ in 0..batch]
    var live = -1
    var start = 0
    while start < total {
        let count = if start == 0 { prompt } else { 1 }
        let rows = Tensor(
            [batch, count, dim],
            sequence_rows(xs, batch, total, dim, start, start + count)
        )
        let y = layer.forward(rows)
        assert_eq(y.shape, [batch, count, dim])
        let values = y.download()
        for b in 0..batch {
            for value in values[b * count * dim:(b + 1) * count * dim] { got[b].push(value) }
        }
        free_all([y, rows])
        start += count
        gpu.synchronize()
        if start > prompt + 1 {
            if live < 0 { live = gpu.live_buffers() }
            assert_eq(gpu.live_buffers(), live)
        }
    }
    assert_eq(layer.cache_length(), total)
    for b in 0..batch {
        assert_values_near(got[b], expected[b * total * dim:(b + 1) * total * dim], 4e-3)
    }
    #: A rank-two input is one sequence, which a cache of several is not.
    let single = Tensor([1, dim], xs[0:dim])
    defer { single.free() }
    layer.reset_cache()
    if batch > 1 { assert_throws(ValueError, || layer.forward(single)) }
    layer.free_cache()
    assert_eq(layer.cache_batch_size(), 1)
}

#: `[batch, seq, dim]` host values reordered as `[seq, batch, dim]`, or back
#: again with the first two counts swapped.
fn swap_leading(values: list[float], first: int, second: int, dim: int) -> list[float] {
    var out: list[float] = []
    for j in 0..second {
        for i in 0..first {
            let base = (i * second + j) * dim
            for value in values[base:base + dim] { out.push(value) }
        }
    }
    return out
}

#: Output, dx and every parameter gradient of `sum(layer(x) * w)` for one
#: rank-three block, as host lists in that order.
fn layer_block_pass(
    layer: MultiHeadAttention,
    shape: list[int],
    xs: list[float],
    ws: list[float]
) -> list[list[float]] {
    let params = layer.parameters()
    jt.zero_grad(params)
    let x = Tensor(shape, xs, requires_grad: true)
    let w = Tensor(shape, ws)
    let y = layer.forward(x)
    assert_eq(y.shape, shape)
    var out = [y.download()]
    let total = jt.sum(jt.multiply(y, w))
    free_all(total.backward())
    total.free()
    for t in [x] + params {
        let g = t.grad
        assert_true(g is not null)
        if g is not null { out.push(g.download()) }
    }
    free_all([x, w, y])
    jt.zero_grad(params)
    return out
}

#: A sequence-first layer on `[seq, batch, dim]` gives what a batch-first one
#: with the same weights gives on `[batch, seq, dim]`, gradients included, and
#: its unrecorded forward and cache hand back everything they allocate.
fn check_seq_first(batch: int, seq: int, dim: int, heads: int, causal: bool) -> void {
    let first = jt.MultiHeadAttention(dim, heads: heads, causal: causal)
    let second = jt.MultiHeadAttention(dim, heads: heads, causal: causal, batch_first: false)
    defer { first.free() }
    defer { second.free() }
    first.build(dim, Random.with_seed(9))
    second.build(dim, Random.with_seed(9))
    let xs = wave(batch * seq * dim, 0.45)
    let ws = wave(batch * seq * dim, 2.05)
    let want = layer_block_pass(first, [batch, seq, dim], xs, ws)
    let got = layer_block_pass(
        second,
        [seq, batch, dim],
        swap_leading(xs, batch, seq, dim),
        swap_leading(ws, batch, seq, dim)
    )
    assert_eq(got.len(), 6)
    assert_values_near(swap_leading(got[0], seq, batch, dim), want[0], 1e-4)
    assert_values_near(swap_leading(got[1], seq, batch, dim), want[1], 1e-4)
    for index in 2..6 { assert_values_near(got[index], want[index], 1e-4) }
    for param in second.parameters() { param.requires_grad = false }
    let x = Tensor([seq, batch, dim], swap_leading(xs, batch, seq, dim))
    defer { x.free() }
    var live = -1
    for step in 0..3 {
        let y = second.forward(x)
        if step == 0 {
            assert_values_near(swap_leading(y.download(), seq, batch, dim), want[0], 4e-3)
        }
        y.free()
        gpu.synchronize()
        if step == 1 { live = gpu.live_buffers() }
        if step > 1 { assert_eq(gpu.live_buffers(), live) }
    }
    #: Through the cache: a prompt of three rows, then one at a time.
    if causal {
        second.start_cache(seq, batch: batch)
        var decoded: list[float] = []
        var at = 0
        while at < seq {
            let count = if at == 0 { min(3, seq) } else { 1 }
            let rows = x.view(at * batch * dim, [count, batch, dim])
            let y = second.forward(rows)
            for value in y.download() { decoded.push(value) }
            free_all([y, rows])
            at += count
        }
        assert_values_near(swap_leading(decoded, seq, batch, dim), want[0], 4e-3)
        second.free_cache()
    }
}

#: `batch_first: false` is the order that folds for free; it must be the same
#: attention as the batch-first order, on both training routes.
fn test_attention_layer_takes_a_sequence_first_batch() -> void {
    if not jt.is_available() { return }
    check_seq_first(3, 64, 128, 2, true)
    check_seq_first(2, 20, 64, 2, true)
    check_seq_first(2, 64, 128, 2, false)
}
