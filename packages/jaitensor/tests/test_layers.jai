#: The layer objects: what shape each one builds itself for and hands on.
import jaitensor as jt
import std.gpu as gpu
import std.math
from std.gpu import Buffer
from std.random import Random
from std.test import assert_eq, assert_near, assert_throws, assert_true
from jaitensor import Layer, ResBlock, Tensor

#: Several recorded forwards at different lengths and offsets, then one
#: backward. Each gather reads its index again in the backward, so asking for
#: another length must not free the index an earlier forward still needs: it
#: threw "this Tensor has already been freed". Both layouts and the rank-two
#: case, and the graph frees what it took, so nothing is left over.
fn test_positions_at_several_lengths_share_one_backward() -> void {
    if not jt.is_available() { return }
    let width = 4
    let max_seq = 10
    let batch = 2
    for batch_first in [true, false] {
        let positions = jt.PositionalEmbedding(max_seq, width, batch_first: batch_first)
        defer { positions.free() }
        positions.build(width, Random.with_seed(3))
        let table = positions.parameters()[0]
        let short = if batch_first { [batch, 3, width] } else { [3, batch, width] }
        let long = if batch_first { [batch, 6, width] } else { [6, batch, width] }
        var live = -1
        for round in 0..3 {
            let xa = jt.Tensor.zeros(short)
            let xb = jt.Tensor.zeros(long)
            let xc = jt.Tensor.zeros([5, width])
            let a = positions.forward_at(xa, 0)
            let b = positions.forward_at(xb, 4)
            let c = positions.forward(xc)
            let total = jt.add(jt.add(jt.sum(a), jt.sum(b)), jt.sum(c))
            for held in total.backward() { held.free() }
            for t in [total, xa, xb, xc] { t.free() }
            let grad = table.grad
            assert_true(grad is not null)
            if grad is not null {
                let g = grad.download()
                for row in 0..max_seq {
                    var want = 0.0
                    if row < 3 { want += float(batch) }
                    if row >= 4 { want += float(batch) }
                    if row < 5 { want += 1.0 }
                    for column in 0..width { assert_near(g[row * width + column], want, 1e-6) }
                }
            }
            jt.zero_grad(positions.parameters())
            if round == 1 { live = gpu.live_buffers() }
            if round == 2 { assert_eq(gpu.live_buffers(), live) }
        }
    }
}

fn formula(count: int, f: fn(int) -> float) -> list[float] {
    return [f(index) for index in 0..count]
}

#: A built block with every parameter set by formula: the formulas the
#: PyTorch reference values in `test_resblock_matches_torch` were made from.
fn residual_block_for(shape: list[int], channels: int, stride: int) -> ResBlock {
    let block = jt.ResBlock(channels, stride: stride)
    block.build_from_shape(shape, Random.with_seed(1))
    let inputs = shape[2]
    let parameters = block.parameters()
    parameters[0].upload(formula(9 * inputs * channels, |i| 0.2 * math.cos(0.53 * float(i))))
    parameters[3].upload(
        formula(9 * channels * channels, |i| 0.2 * math.sin(0.29 * float(i) + 0.4))
    )
    var norm_slots = [1, 4]
    if parameters.len() > 6 {
        parameters[6].upload(formula(inputs * channels, |i| 0.3 * math.cos(0.71 * float(i) + 0.2)))
        norm_slots.push(7)
    }
    for (which, slot) in norm_slots.enumerate() {
        parameters[slot].upload(formula(channels, |k| 1.0 + 0.1 * math.sin(float(k + which))))
        parameters[slot + 1].upload(formula(channels, |k| 0.05 * math.cos(float(k + which))))
    }
    return block
}

#: Forward the block, or the same thing written out op by op, and take
#: sum(out * r) back through it. Returns the output, then every gradient:
#: input first, then the parameters in `parameters()` order.
fn residual_gradients(
    block: ResBlock,
    shape: list[int],
    batch: int,
    composed: bool
) -> list[list[float]] {
    let full = [batch, shape[0], shape[1], shape[2]]
    var size = batch
    for d in shape { size *= d }
    let x = jt.Tensor(full, formula(size, |i| math.sin(0.37 * float(i) + 0.1)), requires_grad: true)
    let p = block.parameters()
    for parameter in p { parameter.grad = null }
    let out = if composed {
        let inner = jt.relu(jt.batch_norm(jt.conv2d(x, p[0], stride: block.stride, padding: 1), p[1], p[2]))
        let main = jt.batch_norm(jt.conv2d(inner, p[3], padding: 1), p[4], p[5])
        let skip = if block.projects {
            jt.batch_norm(jt.conv2d(x, p[6], stride: block.stride), p[7], p[8])
        } else {
            x
        }
        jt.relu(jt.add(main, skip))
    } else {
        block.forward(x)
    }
    let r = jt.Tensor(out.shape, formula(out.size, |i| math.cos(0.11 * float(i))))
    let total = jt.sum(jt.multiply(out, r))
    let held = total.backward()
    var results: list[list[float]] = [out.download(), [total.download()[0]]]
    let dx = x.grad
    if dx is null { throw AssertionError("no input gradient") }
    results.push(dx.download())
    for parameter in p {
        let gradient = parameter.grad
        if gradient is null { throw AssertionError("a parameter has no gradient") }
        results.push(gradient.download())
        gradient.free()
        parameter.grad = null
    }
    for tensor in held { tensor.free() }
    dx.free()
    total.free()
    out.free()
    r.free()
    x.free()
    return results
}

fn total_of(values: list[float]) -> float {
    var sum = 0.0
    for value in values { sum += value }
    return sum
}

#: The block's gradients are the composed ops' gradients, value for value, for
#: a projecting stride-2 block and an identity one -- the guard for any later
#: change to how the block computes, such as a fused norm, add and ReLU.
fn test_resblock_grads_equal_the_composed_ops() -> void {
    if not jt.is_available() { return }
    for (shape, channels, stride, batch) in [([6, 6, 3], 4, 2, 2), ([4, 4, 4], 4, 1, 3)] {
        let block = residual_block_for(shape, channels, stride)
        assert_eq(block.projects, stride != 1)
        let by_block = residual_gradients(block, shape, batch, false)
        let by_ops = residual_gradients(block, shape, batch, true)
        assert_eq(by_block.len(), by_ops.len())
        for which in 0..by_ops.len() {
            assert_eq(by_block[which].len(), by_ops[which].len())
            for index in 0..by_ops[which].len() {
                assert_near(by_block[which][index], by_ops[which][index], 1e-5)
            }
        }
        block.free()
    }
}

#: The highest handle among the next 256 buffers. Handles are handed out
#: lowest free slot first, so this stays put while everything made in between
#: is freed, and climbs by one for every handle something kept below it. (One
#: probe is not enough: a kept handle can sit above a slot a later free opens.)
fn handle_frontier() -> int {
    var probes: list[Buffer] = []
    var top = 0
    for _index in 0..256 {
        let probe = Buffer(1)
        top = max(top, probe.handle_of())
        probes.push(probe)
    }
    for probe in probes { probe.free() }
    return top
}
