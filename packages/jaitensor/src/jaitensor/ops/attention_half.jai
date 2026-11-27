#: Multi-head attention with its products in float16 or bfloat16 and its
#: softmax in float32, forward and backward, on packed `[seq, heads * hd]`
#: Q, K and V. The probabilities a backward pass reads stay float32.
import ..gemm.half as half
from std.gpu import Buffer, Kernel
from ..tensor import GradNode, Tensor
from .kernels import f32_bits

let SOFTMAX_SOURCE = """#include <metal_stdlib>
using namespace metal;

inline uint causal_limit(uint row, uint columns, uint causal_rows) {
    if (causal_rows == 0u) return columns;
    return min(columns, row % causal_rows + columns - causal_rows + 1u);
}

inline float group_max(float value, threadgroup float* lanes, threadgroup float* shared,
                       uint lid, uint lane, uint warp) {
    if (lid < 32u) lanes[lid] = -3.402823e+38f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    value = simd_max(value);
    if (lane == 0u) lanes[warp] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0u) {
        float m = -3.402823e+38f;
        for (uint j = 0u; j < 32u; j++) m = max(m, lanes[j]);
        *shared = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return *shared;
}

inline float group_sum(float value, threadgroup float* lanes, threadgroup float* shared,
                       uint lid, uint lane, uint warp) {
    if (lid < 32u) lanes[lid] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    value = simd_sum(value);
    if (lane == 0u) lanes[warp] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0u) {
        float s = 0.0f;
        for (uint j = 0u; j < 32u; j++) s += lanes[j];
        *shared = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return *shared;
}

kernel void softmax_to_ET(device float* scores [[buffer(0)]],
                          device ET* narrowed [[buffer(1)]],
                          constant uint& rows [[buffer(2)]],
                          constant uint& columns [[buffer(3)]],
                          constant uint& scale_bits [[buffer(4)]],
                          constant uint& causal_rows [[buffer(5)]],
                          uint row [[threadgroup_position_in_grid]],
                          uint lid [[thread_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint warp [[simdgroup_index_in_threadgroup]]) {
    if (row >= rows) return;
    threadgroup float lanes[32];
    threadgroup float shared;
    const uint base = row * columns;
    const float factor = as_type<float>(scale_bits);
    const uint valid = causal_limit(row, columns, causal_rows);
    float peak = -3.402823e+38f;
    for (uint i = lid; i < valid; i += 256u) peak = max(peak, scores[base + i] * factor);
    const float m = group_max(peak, lanes, &shared, lid, lane, warp);
    float total = 0.0f;
    for (uint i = lid; i < valid; i += 256u) total += exp(scores[base + i] * factor - m);
    const float denominator = group_sum(total, lanes, &shared, lid, lane, warp);
    for (uint i = lid; i < valid; i += 256u) {
        const float p = exp(scores[base + i] * factor - m) / denominator;
        scores[base + i] = p;
        narrowed[base + i] = ET(p);
    }
    for (uint i = valid + lid; i < columns; i += 256u) {
        scores[base + i] = 0.0f;
        narrowed[base + i] = ET(0.0f);
    }
}

kernel void softmax_backward_to_ET(device const float* probs [[buffer(0)]],
                                   device const float* grad [[buffer(1)]],
                                   device ET* narrowed [[buffer(2)]],
                                   constant uint& rows [[buffer(3)]],
                                   constant uint& columns [[buffer(4)]],
                                   constant uint& scale_bits [[buffer(5)]],
                                   constant uint& causal_rows [[buffer(6)]],
                                   uint row [[threadgroup_position_in_grid]],
                                   uint lid [[thread_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint warp [[simdgroup_index_in_threadgroup]]) {
    if (row >= rows) return;
    threadgroup float lanes[32];
    threadgroup float shared;
    const uint base = row * columns;
    const float factor = as_type<float>(scale_bits);
    const uint valid = causal_limit(row, columns, causal_rows);
    float dot = 0.0f;
    for (uint i = lid; i < valid; i += 256u) dot += grad[base + i] * probs[base + i];
    const float total = group_sum(dot, lanes, &shared, lid, lane, warp);
    for (uint i = lid; i < valid; i += 256u)
        narrowed[base + i] = ET(factor * (probs[base + i] * (grad[base + i] - total)));
    for (uint i = valid + lid; i < columns; i += 256u) narrowed[base + i] = ET(0.0f);
}
"""

var _kernels: dict[str, Kernel] = {}

fn softmax_kernel(entry: str, element: str) -> Kernel {
    let name = entry.replace("ET", element)
    let existing = _kernels.get(name, null)
    if existing is not null { return existing }
    let kernel = Kernel.compile(SOFTMAX_SOURCE.replace("ET", element), name)
    _kernels[name] = kernel
    return kernel
}

let MAX_SCORES = 67108864

#: Whether `multi_head_attention_half` runs this shape in `precision`.
#:
#: Only where it measured faster than the float32 MMA kernels: equal lengths
#: in whole 64-row tiles, heads 64 wide, no causal mask (the float32 kernels
#: skip the masked tiles; these cannot), at most `MAX_SCORES` scores, and a
#: backward default that is narrow too. The pass is bound by writing the
#: float32 score matrix, so a narrow forward alone gains nothing.
pub fn half_attention_ok(
    seq: int,
    kv_seq: int,
    heads: int,
    hd: int,
    causal: bool,
    precision: str
) -> bool {
    if precision == half.FP32 or half.default_precision(backward: true) == half.FP32 {
        return false
    }
    if causal or seq != kv_seq or hd != 64 or seq % 64 != 0 { return false }
    if heads * seq * seq > MAX_SCORES { return false }
    return half.supported(precision)
}

fn narrowed_tensor(values: int) -> Tensor { return Tensor([(values + 1) // 2]) }

#: Attention over packed Q, K and V with QK^T and PV in `precision`.
#:
#: The scores and the softmax are float32; the softmax writes the float32
#: probabilities a float32 backward reads and the narrowed copy PV multiplies.
#: `backward_precision` resolves, when backward runs, which gradient path
#: is taken: the float32 one in `fallback_grads`, or the narrowed one here.
pub fn multi_head_attention_half(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    heads: int,
    seq: int,
    hd: int,
    factor: float,
    causal: bool,
    precision: str,
    backward_precision: fn() -> str,
    fallback_grads: fn(Tensor, Tensor) -> list[Tensor]
) -> Tensor {
    let element = half.element_of(precision)
    let dim = heads * hd
    let square = heads * seq * seq
    let q = half.narrow(query.buffer(), seq * dim, element)
    let k = half.narrow(key.buffer(), seq * dim, element)
    let v = half.narrow(value.buffer(), seq * dim, element)
    let probs = Tensor([heads * seq, seq])
    half.encode_narrowed(
        q,
        k,
        probs.buffer(),
        seq,
        hd,
        seq,
        false,
        true,
        element,
        batch: heads,
        stride_a: hd,
        stride_b: hd,
        stride_out: seq * seq,
        lda: dim,
        ldb: dim
    )
    let narrowed = narrowed_tensor(square)
    softmax_kernel("softmax_to_ET", element).dispatch_async([probs.buffer(), narrowed.buffer()], heads * seq * 256, [heads * seq, seq, f32_bits(factor), if causal {
        seq
    } else {
        0
    }], group_size: 256)
    let output = Tensor([seq, dim])
    half.encode_narrowed(
        narrowed.buffer(),
        v,
        output.buffer(),
        seq,
        seq,
        hd,
        false,
        false,
        element,
        batch: heads,
        stride_a: seq * seq,
        stride_b: hd,
        stride_out: hd,
        ldb: dim,
        ldc: dim
    )
    q.free()
    k.free()
    v.free()
    if query.requires_grad or key.requires_grad or value.requires_grad {
        output.attach_creator(GradNode([query, key, value], fn(upstream: Tensor) -> list[Tensor] {
            let chosen = backward_precision()
            if chosen == half.FP32 or not half.supported(chosen) {
                return fallback_grads(upstream, probs)
            }
            return half_grads(upstream, query, key, value, probs, narrowed, heads, seq, hd, factor, causal, half.element_of(chosen), element)
        }, extras: [probs, narrowed]))
    } else {
        narrowed.free()
        probs.free()
    }
    return output
}

fn half_grads(
    upstream: Tensor,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    probs: Tensor,
    narrowed_probs: Tensor,
    heads: int,
    seq: int,
    hd: int,
    factor: float,
    causal: bool,
    element: str,
    forward_element: str
) -> list[Tensor] {
    let dim = heads * hd
    let square = heads * seq * seq
    let q = half.narrow(query.buffer(), seq * dim, element)
    let k = half.narrow(key.buffer(), seq * dim, element)
    let v = half.narrow(value.buffer(), seq * dim, element)
    let u = half.narrow(upstream.buffer(), seq * dim, element)
    let p = if element == forward_element {
        narrowed_probs.buffer()
    } else {
        half.narrow(probs.buffer(), square, element)
    }
    let grad_q = Tensor([seq, dim])
    let grad_k = Tensor([seq, dim])
    let grad_v = Tensor([seq, dim])
    let grad_probs = Tensor([heads * seq, seq])
    half.encode_narrowed(
        u,
        v,
        grad_probs.buffer(),
        seq,
        hd,
        seq,
        false,
        true,
        element,
        batch: heads,
        stride_a: hd,
        stride_b: hd,
        stride_out: seq * seq,
        lda: dim,
        ldb: dim
    )
    half.encode_narrowed(
        p,
        u,
        grad_v.buffer(),
        seq,
        seq,
        hd,
        true,
        false,
        element,
        batch: heads,
        stride_a: seq * seq,
        stride_b: hd,
        stride_out: hd,
        ldb: dim,
        ldc: dim
    )
    let grad_scores = Buffer((square + 1) // 2)
    softmax_kernel("softmax_backward_to_ET", element).dispatch_async([probs.buffer(), grad_probs.buffer(), grad_scores], heads * seq * 256, [heads * seq, seq, f32_bits(factor), if causal {
        seq
    } else {
        0
    }], group_size: 256)
    half.encode_narrowed(
        grad_scores,
        k,
        grad_q.buffer(),
        seq,
        seq,
        hd,
        false,
        false,
        element,
        batch: heads,
        stride_a: seq * seq,
        stride_b: hd,
        stride_out: hd,
        ldb: dim,
        ldc: dim
    )
    half.encode_narrowed(
        grad_scores,
        q,
        grad_k.buffer(),
        seq,
        seq,
        hd,
        true,
        false,
        element,
        batch: heads,
        stride_a: seq * seq,
        stride_b: hd,
        stride_out: hd,
        ldb: dim,
        ldc: dim
    )
    q.free()
    k.free()
    v.free()
    u.free()
    if element != forward_element { p.free() }
    grad_scores.free()
    grad_probs.free()
    return [grad_q, grad_k, grad_v]
}
