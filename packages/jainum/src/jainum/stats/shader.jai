from ..array import PRELUDE

pub let SOURCE = PRELUDE + """
constexpr constant uint NST_TILE = 512u;
constexpr constant uint NST_STAGED_BINS = 1024u;

constexpr constant uint NST_LINEAR = 0u;
constexpr constant uint NST_LOWER = 1u;
constexpr constant uint NST_HIGHER = 2u;
constexpr constant uint NST_MIDPOINT = 3u;
constexpr constant uint NST_NEAREST = 4u;
constexpr constant uint NST_HAZEN = 5u;
constexpr constant uint NST_WEIBULL = 6u;
constexpr constant uint NST_MEDIAN_UNBIASED = 7u;
constexpr constant uint NST_NORMAL_UNBIASED = 8u;

inline float nst_nan() { return as_type<float>(0x7fc00000u); }

/* The plotting position (alpha, beta) that separates the continuous quantile
 * rules from one another. Every one of them is
 *
 *     virtual = alpha + q * (m - alpha - beta + 1) - 1
 *
 * so the rules cost a branch here and share the interpolation below. The four
 * discontinuous ones take (1, 1) and then round the result their own way,
 * which is also how numpy defines them. */
inline float2 nst_plotting(uint method) {
    if (method == NST_HAZEN) return float2(0.5f, 0.5f);
    if (method == NST_WEIBULL) return float2(0.0f, 0.0f);
    if (method == NST_MEDIAN_UNBIASED) return float2(1.0f / 3.0f, 1.0f / 3.0f);
    if (method == NST_NORMAL_UNBIASED) return float2(0.375f, 0.375f);
    return float2(1.0f, 1.0f);
}

/* One quantile of one already-sorted segment.
 *
 * `valid[seg]` is how many of the segment's `n` slots are not NaN. The sort
 * put the NaNs last, so the live values are the prefix and the nan-aware
 * family needs no second arrangement -- it just reads a shorter row. With
 * `skip_nan` off, a segment that lost anything answers NaN, which is what
 * numpy's plain `median` does.
 *
 * A thread per output looks like the starved grid this package warns about,
 * and is not: the sort ahead of it already visited every element, and this
 * pass is two loads deep. */
kernel void nst_quantile(device float* dst [[buffer(0)]],
                         device const float* sorted [[buffer(1)]],
                         device const float* probabilities [[buffer(2)]],
                         device const float* valid [[buffer(3)]],
                         constant uint& outputs [[buffer(4)]],
                         constant uint& segments [[buffer(5)]],
                         constant uint& n [[buffer(6)]],
                         constant uint& method [[buffer(7)]],
                         constant uint& skip_nan [[buffer(8)]],
                         uint id [[thread_position_in_grid]]) {
    if (id >= outputs) return;
    uint which = id / segments;
    uint seg = id - which * segments;
    uint m = uint(valid[seg]);
    if (m == 0u || (skip_nan == 0u && m < n)) {
        dst[id] = nst_nan();
        return;
    }
    float q = probabilities[which];
    float2 ab = nst_plotting(method);
    float top = float(m) - 1.0f;
    float virt = clamp(ab.x + q * (float(m) - ab.x - ab.y + 1.0f) - 1.0f, 0.0f, top);

    float below = floor(virt);
    float above = min(below + 1.0f, top);
    float weight = virt - below;
    if (method == NST_LOWER) { above = below; weight = 0.0f; }
    if (method == NST_HIGHER) { below = ceil(virt); above = below; weight = 0.0f; }
    if (method == NST_NEAREST) { below = rint(virt); above = below; weight = 0.0f; }
    if (method == NST_MIDPOINT) { above = ceil(virt); weight = 0.5f; }

    device const float* row = sorted + seg * n;
    float low = row[uint(below)];
    dst[id] = low + weight * (row[uint(above)] - low);
}

/* Add into a bin nobody owns exclusively.
 *
 * Relaxed ordering: the bins are independent counters and no thread reads
 * another's, so there is nothing for an acquire to make visible. */
inline void nst_bump(device float* bins, uint at, float amount) {
    atomic_fetch_add_explicit((device atomic<float>*)(bins + at), amount, memory_order_relaxed);
}

/* Which bin one value falls in along one dimension, or -1 for outside.
 *
 * Even edges are a multiply and a truncate. That matters more than it looks:
 * the general path is a bisection, twelve dependent loads deep at 4096 bins,
 * and the device has no integer divide to shorten it. The top edge is closed
 * and every other is half-open, which is numpy's rule -- hence the explicit
 * equality rather than letting the multiply round a boundary value into a bin
 * that does not exist.
 *
 * A NaN fails `value >= low` and lands outside, counted nowhere. */
inline int nst_bin_of(
    device const float* edges,
    uint base,
    uint bins,
    uint even,
    float value
) {
    float low = edges[base];
    float high = edges[base + bins];
    if (!(value >= low) || value > high) return -1;
    if (value == high) return int(bins) - 1;
    if (even != 0u) {
        int at = int((value - low) * float(bins) / (high - low));
        return clamp(at, 0, int(bins) - 1);
    }
    uint lo = 0u;
    uint hi = bins;
    while (hi - lo > 1u) {
        uint mid = (lo + hi) >> 1;
        if (value < edges[base + mid]) hi = mid; else lo = mid;
    }
    return int(lo);
}

/* One sample's flat bin over every dimension, row-major so that dimension
 * zero is the slowest -- the layout numpy's `histogramdd` returns.
 *
 * `meta` is [dims, bins per dim, edge base per dim, evenness per dim]. The
 * sample block is dense [rows, dims], materialised by the caller, so the
 * position is a multiply and not a strided walk. */
inline int nst_flat_bin(
    device const float* sample,
    device const float* edges,
    device const float* meta,
    uint dims,
    uint row
) {
    int flat = 0;
    for (uint d = 0u; d < dims; d++) {
        uint bins = uint(meta[1u + d]);
        uint base = uint(meta[1u + dims + d]);
        uint even = uint(meta[1u + 2u * dims + d]);
        int at = nst_bin_of(edges, base, bins, even, sample[row * dims + d]);
        if (at < 0) return -1;
        flat = flat * int(bins) + at;
    }
    return flat;
}

/* Straight to device atomics. For a histogram too wide to stage, and for
 * every weighted one -- a threadgroup `atomic<float>` is not a thing this
 * repo relies on anywhere, and the merge below only totals integers. */
kernel void nst_hist(device float* counts [[buffer(0)]],
                     device const float* sample [[buffer(1)]],
                     device const float* edges [[buffer(2)]],
                     device const float* weights [[buffer(3)]],
                     device const float* meta [[buffer(4)]],
                     constant uint& rows [[buffer(5)]],
                     constant uint& dims [[buffer(6)]],
                     constant uint& use_weights [[buffer(7)]],
                     uint id [[thread_position_in_grid]]) {
    if (id >= rows) return;
    int flat = nst_flat_bin(sample, edges, meta, dims, id);
    if (flat < 0) return;
    nst_bump(counts, uint(flat), use_weights != 0u ? weights[id] : 1.0f);
}

/* Tallied in threadgroup memory and merged once.
 *
 * A grid-stride loop over a fixed grid rather than a thread per sample,
 * because every thread has to reach both barriers and an early return would
 * hang the group. */
kernel void nst_hist_staged(device float* counts [[buffer(0)]],
                            device const float* sample [[buffer(1)]],
                            device const float* edges [[buffer(2)]],
                            device const float* meta [[buffer(3)]],
                            constant uint& rows [[buffer(4)]],
                            constant uint& dims [[buffer(5)]],
                            constant uint& bins [[buffer(6)]],
                            constant uint& stride [[buffer(7)]],
                            uint id [[thread_position_in_grid]],
                            uint lid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint tally[NST_STAGED_BINS];
    for (uint slot = lid; slot < bins; slot += ND_GROUP) {
        atomic_store_explicit(&tally[slot], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint row = id; row < rows; row += stride) {
        int flat = nst_flat_bin(sample, edges, meta, dims, row);
        if (flat < 0) continue;
        atomic_fetch_add_explicit(&tally[uint(flat)], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint slot = lid; slot < bins; slot += ND_GROUP) {
        uint mine = atomic_load_explicit(&tally[slot], memory_order_relaxed);
        if (mine != 0u) nst_bump(counts, slot, float(mine));
    }
}

/* `bincount`: the bin *is* the value, so there is no edge search at all.
 *
 * `quad` says the samples are a multiple of four long and sixteen-byte
 * aligned, which lets one thread pull four of them in a single load and cut
 * the launched grid to a quarter. The atomics per sample are unchanged --
 * they are the floor of this operation -- but the loads are not, and on a
 * ten-million-element count that is the difference the vector path buys. */
kernel void nst_bincount(device float* counts [[buffer(0)]],
                         device const float* values [[buffer(1)]],
                         device const float* weights [[buffer(2)]],
                         constant uint& count [[buffer(3)]],
                         constant uint& bins [[buffer(4)]],
                         constant uint& use_weights [[buffer(5)]],
                         constant uint& quad [[buffer(6)]],
                         uint id [[thread_position_in_grid]]) {
    if (quad != 0u) {
        if (id * 4u >= count) return;
        float4 four = ((device const float4*)values)[id];
        float4 mass = use_weights != 0u
            ? ((device const float4*)weights)[id]
            : float4(1.0f);
        for (uint k = 0u; k < 4u; k++) {
            uint at = uint(four[k]);
            if (at < bins) nst_bump(counts, at, mass[k]);
        }
        return;
    }
    if (id >= count) return;
    uint at = uint(values[id]);
    if (at < bins) nst_bump(counts, at, use_weights != 0u ? weights[id] : 1.0f);
}

kernel void nst_bincount_staged(device float* counts [[buffer(0)]],
                                device const float* values [[buffer(1)]],
                                constant uint& count [[buffer(2)]],
                                constant uint& bins [[buffer(3)]],
                                constant uint& stride [[buffer(4)]],
                                uint id [[thread_position_in_grid]],
                                uint lid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint tally[NST_STAGED_BINS];
    for (uint slot = lid; slot < bins; slot += ND_GROUP) {
        atomic_store_explicit(&tally[slot], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint row = id; row < count; row += stride) {
        uint at = uint(values[row]);
        if (at < bins) atomic_fetch_add_explicit(&tally[at], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint slot = lid; slot < bins; slot += ND_GROUP) {
        uint mine = atomic_load_explicit(&tally[slot], memory_order_relaxed);
        if (mine != 0u) nst_bump(counts, slot, float(mine));
    }
}

/* The gradient along one axis of a dense [segments, n] block.
 *
 * The interior is the three-point formula for uneven spacing,
 *
 *     (hs^2 f[i+1] + (hd^2 - hs^2) f[i] - hd^2 f[i-1]) / (hs hd (hs + hd))
 *
 * which collapses to the familiar (f[i+1] - f[i-1]) / 2h when hs == hd and is
 * second order either way. The two ends are one-sided: a plain forward or
 * backward difference at `edge_order` 1, and the three-point one-sided
 * formula at 2.
 *
 * A group owns 256 consecutive points of one segment and stages them with a
 * halo of one on each side. Every interior thread reads i-1, i and i+1, so
 * the tile turns three device reads per point into one. The two edge threads
 * of the whole segment read from device instead -- there are two of them and
 * the halo would have to grow to three to hold what they want. */
kernel void nst_gradient(device float* dst [[buffer(0)]],
                         device const float* src [[buffer(1)]],
                         device const float* coords [[buffer(2)]],
                         constant uint& segments [[buffer(3)]],
                         constant uint& n [[buffer(4)]],
                         constant uint& chunks [[buffer(5)]],
                         constant uint& even [[buffer(6)]],
                         constant uint& step_bits [[buffer(7)]],
                         constant uint& edge_order [[buffer(8)]],
                         uint group [[threadgroup_position_in_grid]],
                         uint lid [[thread_index_in_threadgroup]]) {
    threadgroup float tile[ND_GROUP + 2u];
    uint seg = group / chunks;
    uint chunk = group - seg * chunks;
    uint start = chunk * ND_GROUP;
    uint base = seg * n;
    uint i = start + lid;
    bool live = seg < segments;

    tile[lid + 1u] = (live && i < n) ? src[base + i] : 0.0f;
    if (lid == 0u) {
        tile[0] = (live && start > 0u) ? src[base + start - 1u] : 0.0f;
        uint after = start + ND_GROUP;
        tile[ND_GROUP + 1u] = (live && after < n) ? src[base + after] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!live || i >= n) return;

    float step = as_type<float>(step_bits);
    if (i > 0u && i + 1u < n) {
        float hs = even != 0u ? step : coords[i] - coords[i - 1u];
        float hd = even != 0u ? step : coords[i + 1u] - coords[i];
        float back = tile[lid];
        float here = tile[lid + 1u];
        float ahead = tile[lid + 2u];
        dst[base + i] = (hs * hs * ahead + (hd * hd - hs * hs) * here - hd * hd * back)
            / (hs * hd * (hs + hd));
        return;
    }
    if (edge_order == 1u || n < 3u) {
        if (i == 0u) {
            float h = even != 0u ? step : coords[1] - coords[0];
            dst[base] = (src[base + 1u] - src[base]) / h;
        } else {
            float h = even != 0u ? step : coords[n - 1u] - coords[n - 2u];
            dst[base + i] = (src[base + n - 1u] - src[base + n - 2u]) / h;
        }
        return;
    }
    if (i == 0u) {
        float h0 = even != 0u ? step : coords[1] - coords[0];
        float h1 = even != 0u ? step : coords[2] - coords[1];
        dst[base] = -(2.0f * h0 + h1) / (h0 * (h0 + h1)) * src[base]
            + (h0 + h1) / (h0 * h1) * src[base + 1u]
            - h0 / (h1 * (h0 + h1)) * src[base + 2u];
        return;
    }
    float h1 = even != 0u ? step : coords[n - 2u] - coords[n - 3u];
    float h0 = even != 0u ? step : coords[n - 1u] - coords[n - 2u];
    dst[base + i] = h0 / (h1 * (h1 + h0)) * src[base + n - 3u]
        - (h1 + h0) / (h1 * h0) * src[base + n - 2u]
        + (2.0f * h0 + h1) / (h0 * (h1 + h0)) * src[base + n - 1u];
}

/* One query to a thread: bisect the abscissae, then one lerp.
 *
 * `left_mode` and `right_mode` of zero mean "hold the end value", which spares
 * the host a download of `fp`'s first and last elements just to pass them back
 * down as constants. */
kernel void nst_interp(device float* dst [[buffer(0)]],
                       device const float* x [[buffer(1)]],
                       device const float* xp [[buffer(2)]],
                       device const float* fp [[buffer(3)]],
                       constant uint& count [[buffer(4)]],
                       constant uint& samples [[buffer(5)]],
                       constant uint& left_mode [[buffer(6)]],
                       constant uint& left_bits [[buffer(7)]],
                       constant uint& right_mode [[buffer(8)]],
                       constant uint& right_bits [[buffer(9)]],
                       uint id [[thread_position_in_grid]]) {
    if (id >= count) return;
    float value = x[id];
    if (isnan(value)) {
        dst[id] = value;
        return;
    }
    uint last = samples - 1u;
    if (value < xp[0]) {
        dst[id] = left_mode != 0u ? as_type<float>(left_bits) : fp[0];
        return;
    }
    if (value > xp[last]) {
        dst[id] = right_mode != 0u ? as_type<float>(right_bits) : fp[last];
        return;
    }
    uint lo = 0u;
    uint hi = last;
    while (hi - lo > 1u) {
        uint mid = (lo + hi) >> 1;
        if (value < xp[mid]) hi = mid; else lo = mid;
    }
    float span = xp[hi] - xp[lo];
    /* Repeated abscissae are legal input and would divide by zero here.
     * Holding the left value is what a zero-width interval means and is what
     * numpy answers. */
    float t = span != 0.0f ? (value - xp[lo]) / span : 0.0f;
    dst[id] = fp[lo] + t * (fp[hi] - fp[lo]);
}

/* out[o] = sum_k a[o - pad + k] * taps[k], zero outside `a`.
 *
 * Convolution and correlation are the same kernel: the caller reverses the
 * taps for one of them and picks `pad` from the mode.
 *
 * Neighbouring outputs read windows that overlap in all but one element, so
 * the group stages its whole span -- 256 outputs need 255 + m values -- and
 * the inner loop reads threadgroup memory. Taps come from device and are the
 * same address for every thread in the group, which is a broadcast; when
 * there are a multiple of four of them they come four at a time, the tap
 * buffer being a fresh contiguous copy and therefore aligned. */
kernel void nst_correlate(device float* dst [[buffer(0)]],
                          device const float* a [[buffer(1)]],
                          device const float* taps [[buffer(2)]],
                          constant uint& outputs [[buffer(3)]],
                          constant uint& n [[buffer(4)]],
                          constant uint& m [[buffer(5)]],
                          constant uint& pad [[buffer(6)]],
                          constant uint& staged [[buffer(7)]],
                          uint group [[threadgroup_position_in_grid]],
                          uint lid [[thread_index_in_threadgroup]]) {
    threadgroup float tile[NST_TILE];
    uint o = group * ND_GROUP + lid;
    if (staged != 0u) {
        int origin = int(group * ND_GROUP) - int(pad);
        uint span = ND_GROUP + m - 1u;
        for (uint k = lid; k < span; k += ND_GROUP) {
            int at = origin + int(k);
            tile[k] = (at >= 0 && at < int(n)) ? a[at] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (o >= outputs) return;

    float total = 0.0f;
    if (staged == 0u) {
        int origin = int(o) - int(pad);
        for (uint k = 0u; k < m; k++) {
            int at = origin + int(k);
            if (at >= 0 && at < int(n)) total += a[at] * taps[k];
        }
        dst[o] = total;
        return;
    }
    uint k = 0u;
    if ((m & 3u) == 0u) {
        uint quads = m >> 2;
        for (uint q = 0u; q < quads; q++) {
            float4 four = ((device const float4*)taps)[q];
            uint at = lid + q * 4u;
            total += tile[at] * four.x + tile[at + 1u] * four.y
                + tile[at + 2u] * four.z + tile[at + 3u] * four.w;
        }
        k = m;
    }
    for (; k < m; k++) total += tile[lid + k] * taps[k];
    dst[o] = total;
}
"""
