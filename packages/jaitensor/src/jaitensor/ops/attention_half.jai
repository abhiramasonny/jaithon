#: Fused multi-head attention for training, forward and backward, with Q, K,
#: V and the upstream gradient narrowed to float16 or bfloat16 and every
#: product accumulated in float32 on Metal tensor ops. The scores, the softmax
#: and its row statistics are float32; the probabilities and their gradients
#: are narrowed only to feed the second product of each pair, in threadgroup
#: memory. Nothing `seq * seq` is ever written to device memory.
import ..gemm.half as half
from std.gpu import Buffer, Kernel
from ..tensor import GradNode, Tensor
from .kernels import f32_bits

let FLASH_SOURCE = """#include <metal_stdlib>
using namespace metal;

constant constexpr uint HD = _HD_;
typedef _ET_ elem;
typedef vec<_ET_, 4> elem4;

inline float grad_scale(device const uint* peak) {
    const float m = as_type<float>(*peak);
    if (!(m > 0.0f) || !isfinite(m)) return 1.0f;
    return ldexp(1.0f, clamp(-int(ceil(log2(m))), -100, 100));
}

kernel void fa_scaled_cast(device const float4* src [[buffer(0)]],
                           device elem4* dst [[buffer(1)]],
                           device const uint* peak [[buffer(2)]],
                           constant uint& count [[buffer(3)]],
                           uint id [[thread_position_in_grid]]) {
    if (id < count) dst[id] = elem4(src[id] * grad_scale(peak));
}

kernel void fa_unscale(device float4* a [[buffer(0)]],
                       device float4* b [[buffer(1)]],
                       device float4* c [[buffer(2)]],
                       device const uint* peak [[buffer(3)]],
                       constant uint& count [[buffer(4)]],
                       uint id [[thread_position_in_grid]]) {
    if (id >= count) return;
    const float s = 1.0f / grad_scale(peak);
    a[id] *= s;
    b[id] *= s;
    c[id] *= s;
}

kernel void fa_absmax(device const float4* src [[buffer(0)]],
                      device atomic_uint* peak [[buffer(1)]],
                      constant uint& count [[buffer(2)]],
                      uint id [[thread_position_in_grid]]) {
    float m = 0.0f;
    if (id < count) {
        const float4 x = abs(src[id]);
        m = max(max(x.x, x.y), max(x.z, x.w));
    }
    m = simd_max(m);
    if (simd_is_first()) atomic_fetch_max_explicit(peak, as_type<uint>(m), memory_order_relaxed);
}

kernel void fa_pack(device const float* Q [[buffer(0)]],
                     device const float* K [[buffer(1)]],
                     device const float* V [[buffer(2)]],
                     device elem* Qh [[buffer(3)]],
                     device elem* Kh [[buffer(4)]],
                     device elem* Vh [[buffer(5)]],
                     constant uint& seq [[buffer(6)]],
                     constant uint& kseq [[buffer(7)]],
                     constant uint& heads [[buffer(8)]],
                     uint id [[thread_position_in_grid]]) {
    const uint vecs = HD / 4u;
    const uint seq_pad = (seq + 63u) & ~63u;
    const uint kv_pad = (kseq + 63u) & ~63u;
    const uint rows = max(seq_pad, kv_pad);
    if (id >= heads * rows * vecs) return;
    const uint d4 = id % vecs;
    const uint s = (id / vecs) % rows;
    const uint h = id / (vecs * rows);
    const uint packed = s * heads * HD + h * HD + d4 * 4u;
    if (s < seq_pad) {
        float4 x = s < seq ? *reinterpret_cast<device const float4*>(Q + packed) : float4(0.0f);
        *reinterpret_cast<device elem4*>(Qh + (h * seq_pad + s) * HD + d4 * 4u) = elem4(x);
    }
    if (s < kv_pad) {
        float4 k = float4(0.0f);
        float4 v = float4(0.0f);
        if (s < kseq) {
            k = *reinterpret_cast<device const float4*>(K + packed);
            v = *reinterpret_cast<device const float4*>(V + packed);
        }
        const uint at = (h * kv_pad + s) * HD + d4 * 4u;
        *reinterpret_cast<device elem4*>(Kh + at) = elem4(k);
        *reinterpret_cast<device elem4*>(Vh + at) = elem4(v);
    }
}

kernel void fa_prep(device const float* grad [[buffer(0)]],
                    device const float* out [[buffer(1)]],
                    device elem* grad_h [[buffer(2)]],
                    device float* delta [[buffer(3)]],
                    device const uint* peak [[buffer(4)]],
                    constant uint& rows [[buffer(5)]],
                    constant uint& padded [[buffer(6)]],
                    constant uint& heads [[buffer(7)]],
                    uint id [[thread_position_in_grid]]) {
    if (id >= heads * padded) return;
    const uint s = id % padded;
    const uint h = id / padded;
    device elem* dst = grad_h + id * HD;
    if (s >= rows) {
        for (uint d = 0; d < HD; d += 4u) *reinterpret_cast<device elem4*>(dst + d) = elem4(float4(0.0f));
        delta[id] = 0.0f;
        return;
    }
    const uint base = s * heads * HD + h * HD;
    const float sigma = grad_scale(peak);
    float total = 0.0f;
    for (uint d = 0; d < HD; d += 4u) {
        const float4 g = *reinterpret_cast<device const float4*>(grad + base + d);
        const float4 o = *reinterpret_cast<device const float4*>(out + base + d);
        total += dot(g, o);
        *reinterpret_cast<device elem4*>(dst + d) = elem4(g * sigma);
    }
    delta[id] = total * sigma;
}
"""

let TENSOR_SOURCE = """#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant constexpr int HD = _HD_;
constant constexpr int TILE = _TILE_;
constant constexpr int BLOCK = _BLOCK_;
constant constexpr float LOG2E = 1.4426950408889634f;
typedef _ET_ elem;
typedef tensor<device elem, dextents<int32_t, 2>, tensor_inline> rows_t;

inline float grad_unscale(device const uint* peak) {
    const float m = as_type<float>(*peak);
    if (!(m > 0.0f) || !isfinite(m)) return 1.0f;
    return ldexp(1.0f, clamp(int(ceil(log2(m))), -100, 100));
}

inline rows_t rows_at(device const elem* base, int count) {
    return rows_t((device elem*)base, dextents<int32_t, 2>(HD, count), array<int32_t, 2>{1, HD});
}

kernel void fa_grad_kv(device const elem* Q [[buffer(0)]],
                       device const elem* K [[buffer(1)]],
                       device const elem* V [[buffer(2)]],
                       device const elem* G [[buffer(3)]],
                       device const float* L [[buffer(4)]],
                       device const float* Dl [[buffer(5)]],
                       device float* dK [[buffer(6)]],
                       device float* dV [[buffer(7)]],
                       device const uint* peak [[buffer(8)]],
                       constant uint& seq [[buffer(9)]],
                       constant uint& kseq [[buffer(10)]],
                       constant uint& heads [[buffer(11)]],
                       constant uint& causal [[buffer(12)]],
                       constant uint& scale_bits [[buffer(13)]],
                       uint wid [[threadgroup_position_in_grid]]) {
    const uint seq_pad = (seq + 63u) & ~63u;
    const uint kv_pad = (kseq + 63u) & ~63u;
    const uint head = wid % heads;
    const uint k0 = (wid / heads) * TILE;
    const uint shift = kseq - seq;
    const float scale = as_type<float>(scale_bits);
    const float scale2 = scale * LOG2E;
    threadgroup elem Ps[TILE * BLOCK];
    threadgroup elem Ss[TILE * BLOCK];
    tensor<threadgroup elem, dextents<int32_t, 2>, tensor_inline> Pt(Ps, dextents<int32_t, 2>(BLOCK, TILE), array<int32_t, 2>{1, BLOCK});
    tensor<threadgroup elem, dextents<int32_t, 2>, tensor_inline> St(Ss, dextents<int32_t, 2>(BLOCK, TILE), array<int32_t, 2>{1, BLOCK});
    auto Kt = rows_at(K + (head * kv_pad + k0) * HD, TILE);
    auto Vt = rows_at(V + (head * kv_pad + k0) * HD, TILE);
    device const elem* qbase = Q + head * seq_pad * HD;
    device const elem* gbase = G + head * seq_pad * HD;
    device const float* lbase = L + head * seq_pad;
    device const float* dbase = Dl + head * seq_pad;
    constexpr auto score_desc = matmul2d_descriptor(TILE, BLOCK, HD, false, true, false);
    matmul2d<score_desc, execution_simdgroups<4>> score_op;
    constexpr auto acc_desc = matmul2d_descriptor(TILE, HD, BLOCK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<acc_desc, execution_simdgroups<4>> acc_op;
    auto dv = acc_op.get_destination_cooperative_tensor<decltype(Pt), rows_t, float>();
    auto dk = acc_op.get_destination_cooperative_tensor<decltype(St), rows_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < dv.get_capacity(); ++i) {
        if (dv.is_valid_element(i)) dv[i] = 0.0f;
    }
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < dk.get_capacity(); ++i) {
        if (dk.is_valid_element(i)) dk[i] = 0.0f;
    }
    const uint q_start = causal != 0u && k0 > shift ? ((k0 - shift) / BLOCK) * BLOCK : 0u;
    for (uint q0 = q_start; q0 < seq; q0 += BLOCK) {
        auto Qb = rows_at(qbase + q0 * HD, BLOCK);
        auto Gb = rows_at(gbase + q0 * HD, BLOCK);
        auto s = score_op.get_destination_cooperative_tensor<rows_t, rows_t, float>();
        auto dp = score_op.get_destination_cooperative_tensor<rows_t, rows_t, float>();
        score_op.run(Kt, Qb, s);
        score_op.run(Vt, Gb, dp);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < s.get_capacity(); ++i) {
            if (s.is_valid_element(i)) {
                auto idx = s.get_multidimensional_index(i);
                const uint query = q0 + uint(idx[0]);
                const uint key = k0 + uint(idx[1]);
                const float p = causal == 0u || key <= query + shift ? fast::exp2(s[i] * scale2 - lbase[query]) : 0.0f;
                Ps[idx[1] * BLOCK + idx[0]] = elem(p);
                Ss[idx[1] * BLOCK + idx[0]] = elem(p * (dp[i] - dbase[query]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        acc_op.run(Pt, Gb, dv);
        acc_op.run(St, Qb, dk);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint stride = heads * HD;
    const float unscale = grad_unscale(peak);
    const float key_scale = scale * unscale;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < dv.get_capacity(); ++i) {
        if (dv.is_valid_element(i)) {
            auto idx = dv.get_multidimensional_index(i);
            const uint key = k0 + uint(idx[1]);
            if (key < kseq) dV[key * stride + head * HD + uint(idx[0])] = dv[i] * unscale;
        }
    }
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < dk.get_capacity(); ++i) {
        if (dk.is_valid_element(i)) {
            auto idx = dk.get_multidimensional_index(i);
            const uint key = k0 + uint(idx[1]);
            if (key < kseq) dK[key * stride + head * HD + uint(idx[0])] = dk[i] * key_scale;
        }
    }
}

kernel void fa_grad_q(device const elem* Q [[buffer(0)]],
                      device const elem* K [[buffer(1)]],
                      device const elem* V [[buffer(2)]],
                      device const elem* G [[buffer(3)]],
                      device const float* L [[buffer(4)]],
                      device const float* Dl [[buffer(5)]],
                      device float* dQ [[buffer(6)]],
                      device const uint* peak [[buffer(7)]],
                      constant uint& seq [[buffer(8)]],
                      constant uint& kseq [[buffer(9)]],
                      constant uint& heads [[buffer(10)]],
                      constant uint& causal [[buffer(11)]],
                      constant uint& scale_bits [[buffer(12)]],
                      uint wid [[threadgroup_position_in_grid]],
                      uint lid [[thread_index_in_threadgroup]]) {
    const uint seq_pad = (seq + 63u) & ~63u;
    const uint kv_pad = (kseq + 63u) & ~63u;
    const uint tiles = seq_pad / TILE;
    const uint head = wid % heads;
    const uint order = wid / heads;
    const uint q0 = (causal != 0u ? tiles - 1u - order : order) * TILE;
    const uint shift = kseq - seq;
    const float scale = as_type<float>(scale_bits);
    const float scale2 = scale * LOG2E;
    threadgroup elem Ss[TILE * BLOCK];
    threadgroup float Lq[TILE];
    threadgroup float Dq[TILE];
    tensor<threadgroup elem, dextents<int32_t, 2>, tensor_inline> St(Ss, dextents<int32_t, 2>(BLOCK, TILE), array<int32_t, 2>{1, BLOCK});
    for (uint i = lid; i < uint(TILE); i += 128u) {
        Lq[i] = L[head * seq_pad + q0 + i];
        Dq[i] = Dl[head * seq_pad + q0 + i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto Qt = rows_at(Q + (head * seq_pad + q0) * HD, TILE);
    auto Gt = rows_at(G + (head * seq_pad + q0) * HD, TILE);
    device const elem* kbase = K + head * kv_pad * HD;
    device const elem* vbase = V + head * kv_pad * HD;
    constexpr auto score_desc = matmul2d_descriptor(TILE, BLOCK, HD, false, true, false);
    matmul2d<score_desc, execution_simdgroups<4>> score_op;
    constexpr auto acc_desc = matmul2d_descriptor(TILE, HD, BLOCK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<acc_desc, execution_simdgroups<4>> acc_op;
    auto dq = acc_op.get_destination_cooperative_tensor<decltype(St), rows_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < dq.get_capacity(); ++i) {
        if (dq.is_valid_element(i)) dq[i] = 0.0f;
    }
    const uint k_end = causal != 0u ? min(kseq, q0 + uint(TILE) + shift) : kseq;
    for (uint k0 = 0; k0 < k_end; k0 += BLOCK) {
        auto Kb = rows_at(kbase + k0 * HD, BLOCK);
        auto Vb = rows_at(vbase + k0 * HD, BLOCK);
        auto s = score_op.get_destination_cooperative_tensor<rows_t, rows_t, float>();
        auto dp = score_op.get_destination_cooperative_tensor<rows_t, rows_t, float>();
        score_op.run(Qt, Kb, s);
        score_op.run(Gt, Vb, dp);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < s.get_capacity(); ++i) {
            if (s.is_valid_element(i)) {
                auto idx = s.get_multidimensional_index(i);
                const uint col = k0 + uint(idx[0]);
                const uint row = q0 + uint(idx[1]);
                const bool seen = col < kseq && (causal == 0u || col <= row + shift);
                const float p = seen ? fast::exp2(s[i] * scale2 - Lq[idx[1]]) : 0.0f;
                Ss[idx[1] * BLOCK + idx[0]] = elem(p * (dp[i] - Dq[idx[1]]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        acc_op.run(St, Kb, dq);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint stride = heads * HD;
    const float query_scale = scale * grad_unscale(peak);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < dq.get_capacity(); ++i) {
        if (dq.is_valid_element(i)) {
            auto idx = dq.get_multidimensional_index(i);
            const uint row = q0 + uint(idx[1]);
            if (row < seq) dQ[row * stride + head * HD + uint(idx[0])] = dq[i] * query_scale;
        }
    }
}

kernel void fa_forward(device const elem* Q [[buffer(0)]],
                       device const elem* K [[buffer(1)]],
                       device const elem* V [[buffer(2)]],
                       device float* O [[buffer(3)]],
                       device float* L [[buffer(4)]],
                       constant uint& seq [[buffer(5)]],
                       constant uint& kseq [[buffer(6)]],
                       constant uint& heads [[buffer(7)]],
                       constant uint& causal [[buffer(8)]],
                       constant uint& scale_bits [[buffer(9)]],
                       uint wid [[threadgroup_position_in_grid]],
                       uint lid [[thread_index_in_threadgroup]]) {
    constexpr uint LANES = 128u / uint(TILE);
    constexpr uint SPAN = uint(BLOCK) / LANES;
    const uint seq_pad = (seq + 63u) & ~63u;
    const uint kv_pad = (kseq + 63u) & ~63u;
    const uint tiles = seq_pad / TILE;
    const uint head = wid % heads;
    const uint order = wid / heads;
    const uint q0 = (causal != 0u ? tiles - 1u - order : order) * TILE;
    const uint shift = kseq - seq;
    const float scale2 = as_type<float>(scale_bits) * LOG2E;
    threadgroup float Sf[TILE * BLOCK];
    threadgroup elem Ps[TILE * BLOCK];
    threadgroup float rescale[TILE];
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> St(Sf, dextents<int32_t, 2>(BLOCK, TILE), array<int32_t, 2>{1, BLOCK});
    tensor<threadgroup elem, dextents<int32_t, 2>, tensor_inline> Pt(Ps, dextents<int32_t, 2>(BLOCK, TILE), array<int32_t, 2>{1, BLOCK});
    auto Qt = rows_at(Q + (head * seq_pad + q0) * HD, TILE);
    device const elem* kbase = K + head * kv_pad * HD;
    device const elem* vbase = V + head * kv_pad * HD;
    constexpr auto score_desc = matmul2d_descriptor(TILE, BLOCK, HD, false, true, false);
    matmul2d<score_desc, execution_simdgroups<4>> score_op;
    constexpr auto acc_desc = matmul2d_descriptor(TILE, HD, BLOCK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<acc_desc, execution_simdgroups<4>> acc_op;
    auto o = acc_op.get_destination_cooperative_tensor<decltype(Pt), rows_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o.get_capacity(); ++i) {
        if (o.is_valid_element(i)) o[i] = 0.0f;
    }
    const uint local = lid / LANES;
    const uint c0 = (lid % LANES) * SPAN;
    const uint row = q0 + local;
    float m = -INFINITY;
    float l = 0.0f;
    const uint k_end = causal != 0u ? min(kseq, q0 + uint(TILE) + shift) : kseq;
    for (uint k0 = 0; k0 < k_end; k0 += BLOCK) {
        auto Kb = rows_at(kbase + k0 * HD, BLOCK);
        auto Vb = rows_at(vbase + k0 * HD, BLOCK);
        auto s = score_op.get_destination_cooperative_tensor<rows_t, rows_t, float>();
        score_op.run(Qt, Kb, s);
        s.store(St);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float x[SPAN];
        float peak = -INFINITY;
        #pragma clang loop unroll(full)
        for (uint c = 0; c < SPAN; ++c) {
            const uint col = k0 + c0 + c;
            const bool seen = col < kseq && (causal == 0u || col <= row + shift);
            x[c] = seen ? Sf[local * BLOCK + c0 + c] * scale2 : -INFINITY;
            peak = max(peak, x[c]);
        }
        #pragma clang loop unroll(full)
        for (uint w = 1u; w < LANES; w <<= 1u) peak = max(peak, simd_shuffle_xor(peak, w));
        const float next = max(m, peak);
        const float alpha = next == -INFINITY ? 1.0f : fast::exp2(m - next);
        m = next;
        float total = 0.0f;
        #pragma clang loop unroll(full)
        for (uint c = 0; c < SPAN; ++c) {
            const float p = x[c] == -INFINITY ? 0.0f : fast::exp2(x[c] - m);
            total += p;
            Ps[local * BLOCK + c0 + c] = elem(p);
        }
        #pragma clang loop unroll(full)
        for (uint w = 1u; w < LANES; w <<= 1u) total += simd_shuffle_xor(total, w);
        l = l * alpha + total;
        if (c0 == 0u) rescale[local] = alpha;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < o.get_capacity(); ++i) {
            if (o.is_valid_element(i)) o[i] *= rescale[o.get_multidimensional_index(i)[1]];
        }
        acc_op.run(Pt, Vb, o);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (c0 == 0u) {
        rescale[local] = l > 0.0f ? 1.0f / l : 0.0f;
        L[head * seq_pad + row] = row < seq ? m + log2(l) : INFINITY;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint stride = heads * HD;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o.get_capacity(); ++i) {
        if (o.is_valid_element(i)) {
            auto idx = o.get_multidimensional_index(i);
            const uint r = q0 + uint(idx[1]);
            if (r < seq) O[r * stride + head * HD + uint(idx[0])] = o[i] * rescale[idx[1]];
        }
    }
}
"""

var _kernels: dict[str, Kernel] = {}

fn tile_rows(hd: int) -> int { return if hd == 128 { 32 } else { 64 } }

let GROUP = 128

fn flash_kernel(entry: str, element: str, hd: int) -> Kernel {
    let name = f"{entry}_{element}_{hd}"
    let existing = _kernels.get(name, null)
    if existing is not null { return existing }
    let fused = entry == "fa_forward" or entry == "fa_grad_kv" or entry == "fa_grad_q"
    var source = if fused { TENSOR_SOURCE } else { FLASH_SOURCE }
    source = source.replace("_ET_", element).replace("_HD_", f"{hd}")
    source = source.replace("_TILE_", f"{tile_rows(hd)}").replace("_BLOCK_", "32")
    let kernel = Kernel.compile(source, entry)
    if fused and kernel.max_group_size() < GROUP {
        throw RuntimeError(
            f"{name} needs a threadgroup of {GROUP}, the device allows {kernel.max_group_size()}"
        )
    }
    _kernels[name] = kernel
    return kernel
}

#: Whether `multi_head_attention_half` runs this shape in `precision`.
#:
#: The head width has to be 32, 64 or 128, the widths the kernels are built
#: for, and the backward default has to be narrow too: a float32 backward
#: needs the probabilities, which this path never forms.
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
    if hd != 32 and hd != 64 and hd != 128 { return false }
    return half.supported(precision)
}

fn padded(rows: int) -> int { return (rows + 63) // 64 * 64 }

fn upstream_peak(upstream: Tensor, peak: Tensor, values: int, element: str) -> void {
    peak.buffer().fill_zero()
    flash_kernel("fa_absmax", element, 64).dispatch_async(
        [upstream.buffer(), peak.buffer()],
        values // 4,
        [values // 4]
    )
}

fn scaled_narrow(upstream: Tensor, peak: Tensor, values: int, element: str) -> Buffer {
    upstream_peak(upstream, peak, values, element)
    let copy = Buffer((values + 1) // 2)
    flash_kernel("fa_scaled_cast", element, 64).dispatch_async(
        [upstream.buffer(), copy, peak.buffer()],
        values // 4,
        [values // 4]
    )
    return copy
}

fn narrowed(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    seq: int,
    kv_seq: int,
    heads: int,
    hd: int,
    element: str
) -> list[Tensor] {
    let q = Tensor([(heads * padded(seq) * hd + 1) // 2])
    let k = Tensor([(heads * padded(kv_seq) * hd + 1) // 2])
    let v = Tensor([(heads * padded(kv_seq) * hd + 1) // 2])
    let rows = max(padded(seq), padded(kv_seq))
    flash_kernel("fa_pack", element, hd).dispatch_async(
        [query.buffer(), key.buffer(), value.buffer(), q.buffer(), k.buffer(), v.buffer()],
        heads * rows * hd // 4,
        [seq, kv_seq, heads]
    )
    return [q, k, v]
}

fn forward_into(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    output: Tensor,
    lse: Tensor,
    heads: int,
    seq: int,
    kv_seq: int,
    hd: int,
    factor: float,
    causal: bool,
    element: str
) -> void {
    let mask = if causal { 1 } else { 0 }
    let groups = padded(seq) // tile_rows(hd) * heads
    let buffers = [q.buffer(), k.buffer(), v.buffer(), output.buffer(), lse.buffer()]
    flash_kernel("fa_forward", element, hd).dispatch_async(
        buffers,
        groups * GROUP,
        [seq, kv_seq, heads, mask, f32_bits(factor)],
        group_size: GROUP
    )
}

#: Attention over packed `[seq, heads * hd]` Q and `[kv_seq, heads * hd]` K
#: and V in `precision`: one packing pass and one fused kernel forward, and
#: a gradient-packing pass and two fused kernels (dK and dV, then dQ) back.
#:
#: The forward keeps the narrowed Q, K and V and each row's log-sum-exp for
#: the backward, which recomputes the probabilities tile by tile. A causal
#: mask skips every key tile wholly above a query tile, in both directions.
#: `backward_precision` names, when backward runs, the element the gradient
#: kernels narrow to; float32 there keeps the forward's.
pub fn multi_head_attention_half(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    heads: int,
    seq: int,
    kv_seq: int,
    hd: int,
    factor: float,
    causal: bool,
    precision: str,
    backward_precision: fn() -> str
) -> Tensor {
    let element = half.element_of(precision)
    let packed = narrowed(query, key, value, seq, kv_seq, heads, hd, element)
    let q = packed[0]
    let k = packed[1]
    let v = packed[2]
    let lse = Tensor([heads * padded(seq)])
    let output = Tensor([seq, heads * hd])
    forward_into(q, k, v, output, lse, heads, seq, kv_seq, hd, factor, causal, element)
    if query.requires_grad or key.requires_grad or value.requires_grad {
        output.attach_creator(GradNode([query, key, value], fn(upstream: Tensor) -> list[Tensor] {
            let chosen = backward_precision()
            let wanted = if chosen == half.FP32 or not half.supported(chosen) {
                element
            } else {
                half.element_of(chosen)
            }
            if wanted == element {
                return flash_grads(upstream, output, q, k, v, lse, heads, seq, kv_seq, hd, factor, causal, element)
            }
            let again = narrowed(query, key, value, seq, kv_seq, heads, hd, wanted)
            let q2 = again[0]
            let k2 = again[1]
            let v2 = again[2]
            let lse2 = Tensor([heads * padded(seq)])
            let output2 = Tensor([seq, heads * hd])
            forward_into(q2, k2, v2, output2, lse2, heads, seq, kv_seq, hd, factor, causal, wanted)
            let grads = flash_grads(upstream, output2, q2, k2, v2, lse2, heads, seq, kv_seq, hd, factor, causal, wanted)
            for tensor in [q2, k2, v2, lse2, output2] {
                tensor.free()
            }
            return grads
        }, extras: [q, k, v, lse]))
    } else {
        for tensor in [q, k, v, lse] { tensor.free() }
    }
    return output
}

fn flash_grads(
    upstream: Tensor,
    output: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    lse: Tensor,
    heads: int,
    seq: int,
    kv_seq: int,
    hd: int,
    factor: float,
    causal: bool,
    element: str
) -> list[Tensor] {
    let dim = heads * hd
    let pad = padded(seq)
    let mask = if causal { 1 } else { 0 }
    let g = Tensor([(heads * pad * hd + 1) // 2])
    let delta = Tensor([heads * pad])
    let peak = Tensor([1])
    upstream_peak(upstream, peak, seq * dim, element)
    flash_kernel("fa_prep", element, hd).dispatch_async(
        [upstream.buffer(), output.buffer(), g.buffer(), delta.buffer(), peak.buffer()],
        heads * pad,
        [seq, pad, heads]
    )
    let grad_q = Tensor([seq, dim])
    let grad_k = Tensor([kv_seq, dim])
    let grad_v = Tensor([kv_seq, dim])
    let bits = f32_bits(factor)
    let tile = tile_rows(hd)
    flash_kernel("fa_grad_kv", element, hd).dispatch_async(
        [
            q.buffer(),
            k.buffer(),
            v.buffer(),
            g.buffer(),
            lse.buffer(),
            delta.buffer(),
            grad_k.buffer(),
            grad_v.buffer(),
            peak.buffer(),
        ],
        padded(kv_seq) // tile * heads * GROUP,
        [seq, kv_seq, heads, mask, bits],
        group_size: GROUP
    )
    flash_kernel("fa_grad_q", element, hd).dispatch_async(
        [
            q.buffer(),
            k.buffer(),
            v.buffer(),
            g.buffer(),
            lse.buffer(),
            delta.buffer(),
            grad_q.buffer(),
            peak.buffer(),
        ],
        pad // tile * heads * GROUP,
        [seq, kv_seq, heads, mask, bits],
        group_size: GROUP
    )
    g.free()
    delta.free()
    peak.free()
    return [grad_q, grad_k, grad_v]
}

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

var _softmax_kernels: dict[str, Kernel] = {}

fn softmax_kernel(entry: str, element: str) -> Kernel {
    let name = entry.replace("ET", element)
    let existing = _softmax_kernels.get(name, null)
    if existing is not null { return existing }
    let kernel = Kernel.compile(SOFTMAX_SOURCE.replace("ET", element), name)
    _softmax_kernels[name] = kernel
    return kernel
}

let GEMM_MAX_ROWS = 4096

#: Most scores `multi_head_attention_gemm` may write: it holds two float32
#: `heads * seq * seq` matrices and two narrowed ones through the backward.
let GEMM_MAX_SCORES = 67108864

#: Whether `multi_head_attention_gemm` can run this shape in `precision` at
#: all: equal lengths in whole 64-row tiles, heads 64 wide, no causal mask,
#: at most `GEMM_MAX_SCORES` scores, and a backward default that is narrow too.
pub fn gemm_attention_legal(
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
    if heads * seq * seq > GEMM_MAX_SCORES { return false }
    return half.supported(precision)
}

#: Whether `multi_head_attention_gemm` is the static choice for this shape,
#: before any shape has been timed: legal, and at most `GEMM_MAX_ROWS` rows
#: over all heads. Below that the fused kernels have too few 64-row tiles to
#: fill the device; above it they usually win.
pub fn gemm_attention_ok(
    seq: int,
    kv_seq: int,
    heads: int,
    hd: int,
    causal: bool,
    precision: str
) -> bool {
    if heads * seq > GEMM_MAX_ROWS { return false }
    return gemm_attention_legal(seq, kv_seq, heads, hd, causal, precision)
}

#: A digest of every kernel source the half-precision routes compile, so a
#: route measured against other kernels is never believed.
pub fn route_sources_digest() -> int {
    return hash(FLASH_SOURCE) ^ hash(TENSOR_SOURCE) ^ hash(SOFTMAX_SOURCE)
}

fn narrowed_tensor(values: int) -> Tensor { return Tensor([(values + 1) // 2]) }

#: Attention over packed Q, K and V with QK^T and PV in `precision`.
#:
#: The scores and the softmax are float32; the softmax writes the float32
#: probabilities a float32 backward reads and the narrowed copy PV multiplies.
#: `backward_precision` resolves, when backward runs, which gradient path
#: is taken: the float32 one in `fallback_grads`, or the narrowed one here.
pub fn multi_head_attention_gemm(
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
            return gemm_grads(upstream, query, key, value, probs, narrowed, heads, seq, hd, factor, causal, half.element_of(chosen), element)
        }, extras: [probs, narrowed]))
    } else {
        narrowed.free()
        probs.free()
    }
    return output
}

fn gemm_grads(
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
    let peak = Tensor([1])
    let u = scaled_narrow(upstream, peak, seq * dim, element)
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
    flash_kernel("fa_unscale", element, 64).dispatch_async(
        [grad_q.buffer(), grad_k.buffer(), grad_v.buffer(), peak.buffer()],
        seq * dim // 4,
        [seq * dim // 4]
    )
    peak.free()
    return [grad_q, grad_k, grad_v]
}
