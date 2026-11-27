from ..array import PRELUDE

pub let SOURCE = PRELUDE + """
/* Tile geometry. 64x64 outputs over 256 threads is a 4x4 accumulator per
 * thread, held in four float4s: a step of the inner axis stages 64 + 64 values
 * and spends 64*64 multiplies on them, so threadgroup memory is read sixteen
 * times for each time it is written. BK of 8 keeps both stages to 4 KB
 * together, which leaves room for the accumulators. */
constexpr constant uint MM_BM = 64u;
constexpr constant uint MM_BN = 64u;
constexpr constant uint MM_BK = 8u;
constexpr constant uint MM_TM = 4u;
constexpr constant uint MM_TN = 4u;
constexpr constant uint MM_LOADS = MM_BM * MM_BK / ND_GROUP;

/* `flags` bit 0: `a` is stored column-major. Bit 1: `b` is. Bit 2: both
 * operands walk the inner axis with unit stride from a 16-byte boundary, so
 * `mm_fold` may read them four at a time. */

kernel void mm_tile(device float* out [[buffer(0)]],
                    device const float* a [[buffer(1)]],
                    device const float* b [[buffer(2)]],
                    constant uint& rows [[buffer(3)]],
                    constant uint& inner [[buffer(4)]],
                    constant uint& columns [[buffer(5)]],
                    constant uint& flags [[buffer(6)]],
                    constant uint& a_at [[buffer(7)]],
                    constant uint& b_at [[buffer(8)]],
                    constant uint& out_at [[buffer(9)]],
                    constant uint& tiles [[buffer(10)]],
                    constant uint& a_stride [[buffer(11)]],
                    constant uint& b_stride [[buffer(12)]],
                    constant uint& out_stride [[buffer(13)]],
                    uint group [[threadgroup_position_in_grid]],
                    uint lid [[thread_index_in_threadgroup]]) {
    /* Staged as float4 so the arrays are 16-byte aligned and the inner loop
     * can take a whole row of the micro-tile in one load. */
    threadgroup float4 a_pool[MM_BM * MM_BK / 4u];
    threadgroup float4 b_pool[MM_BK * MM_BN / 4u];
    threadgroup float* As = (threadgroup float*)a_pool;
    threadgroup float* Bs = (threadgroup float*)b_pool;

    const bool trans_a = (flags & 1u) != 0u;
    const bool trans_b = (flags & 2u) != 0u;
    /* `tiles` of zero means one product, which is every caller but the batched
     * one; taking it as a sentinel keeps the single case free of a divide. */
    const uint item = tiles == 0u ? 0u : group / tiles;
    const uint local = tiles == 0u ? group : group - item * tiles;
    const uint across = (columns + MM_BN - 1u) / MM_BN;
    const uint band = local / across;
    const uint tile_row = band * MM_BM;
    const uint tile_col = (local - band * across) * MM_BN;
    const uint ty = lid / (MM_BN / MM_TN);
    const uint tx = lid - ty * (MM_BN / MM_TN);

    device const float* ap = a + a_at + item * a_stride;
    device const float* bp = b + b_at + item * b_stride;

    float4 acc[MM_TM];
    for (uint i = 0u; i < MM_TM; i++) acc[i] = float4(0.0f);

    for (uint k0 = 0u; k0 < inner; k0 += MM_BK) {
        /* Guards the previous pass's reads before this one overwrites them. */
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint t = 0u; t < MM_LOADS; t++) {
            const uint idx = lid + t * ND_GROUP;
            /* Neighbouring threads must walk whichever axis the operand is
             * contiguous along, or the loads stop coalescing -- so the split
             * of the flat load index goes the other way for a column-major
             * operand. One divide and a subtraction either way. */
            uint mm = idx / MM_BK;
            uint kk = idx - mm * MM_BK;
            if (trans_a) {
                kk = idx / MM_BM;
                mm = idx - kk * MM_BM;
            }
            const uint gm = tile_row + mm;
            const uint gk = k0 + kk;
            float value = 0.0f;
            if (gm < rows && gk < inner) {
                value = trans_a ? ap[gk * rows + gm] : ap[gm * inner + gk];
            }
            As[kk * MM_BM + mm] = value;
        }
        for (uint t = 0u; t < MM_LOADS; t++) {
            const uint idx = lid + t * ND_GROUP;
            uint kk = idx / MM_BN;
            uint nn = idx - kk * MM_BN;
            if (trans_b) {
                nn = idx / MM_BK;
                kk = idx - nn * MM_BK;
            }
            const uint gn = tile_col + nn;
            const uint gk = k0 + kk;
            float value = 0.0f;
            if (gn < columns && gk < inner) {
                value = trans_b ? bp[gn * inner + gk] : bp[gk * columns + gn];
            }
            Bs[kk * MM_BN + nn] = value;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < MM_BK; kk++) {
            const float4 av = a_pool[kk * (MM_BM / 4u) + ty];
            const float4 bv = b_pool[kk * (MM_BN / 4u) + tx];
            acc[0] += av.x * bv;
            acc[1] += av.y * bv;
            acc[2] += av.z * bv;
            acc[3] += av.w * bv;
        }
    }

    /* The whole micro-tile stores as one float4 when the result's rows are a
     * multiple of four -- which is also when MPS would have taken the product,
     * so this path is for the tiles a misaligned `a` or `b` sent here. */
    const uint column = tile_col + tx * MM_TN;
    const bool packed = (columns & 3u) == 0u && column + MM_TN <= columns;
    device float* dst = out + out_at + item * out_stride + column;
    for (uint i = 0u; i < MM_TM; i++) {
        const uint r = tile_row + ty * MM_TM + i;
        if (r >= rows) return;
        device float* line = dst + r * columns;
        if (packed) {
            *((device float4*)line) = acc[i];
            continue;
        }
        if (column < columns) line[0] = acc[i].x;
        if (column + 1u < columns) line[1] = acc[i].y;
        if (column + 2u < columns) line[2] = acc[i].z;
        if (column + 3u < columns) line[3] = acc[i].w;
    }
}

/* One threadgroup per output element, folding along the inner axis.
 *
 * `mm_tile` cuts the *output* into tiles, so a small result leaves the device
 * idle however long the product actually is: a 4x4 answer over a million-long
 * inner axis is sixteen million multiplies in one threadgroup. This is the
 * same product with the parallelism taken from the axis that has it. */
kernel void mm_fold(device float* out [[buffer(0)]],
                    device const float* a [[buffer(1)]],
                    device const float* b [[buffer(2)]],
                    constant uint& rows [[buffer(3)]],
                    constant uint& inner [[buffer(4)]],
                    constant uint& columns [[buffer(5)]],
                    constant uint& flags [[buffer(6)]],
                    constant uint& a_at [[buffer(7)]],
                    constant uint& b_at [[buffer(8)]],
                    constant uint& out_at [[buffer(9)]],
                    uint group [[threadgroup_position_in_grid]],
                    uint lid [[thread_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]],
                    uint warp [[simdgroup_index_in_threadgroup]]) {
    threadgroup float warp_totals[ND_WARPS];
    const uint r = group / columns;
    const uint c = group - r * columns;
    const bool trans_a = (flags & 1u) != 0u;
    const bool trans_b = (flags & 2u) != 0u;
    device const float* row = a + a_at + (trans_a ? r : r * inner);
    device const float* col = b + b_at + (trans_b ? c * inner : c);
    const uint a_step = trans_a ? rows : 1u;
    const uint b_step = trans_b ? 1u : columns;

    float total = 0.0f;
    if ((flags & 4u) != 0u) {
        device const float4* row4 = (device const float4*)row;
        device const float4* col4 = (device const float4*)col;
        const uint quads = inner / 4u;
        for (uint q = lid; q < quads; q += ND_GROUP) {
            const float4 part = row4[q] * col4[q];
            total += part.x + part.y + part.z + part.w;
        }
    } else {
        for (uint k = lid; k < inner; k += ND_GROUP) total += row[k * a_step] * col[k * b_step];
    }

    total = simd_sum(total);
    if (lane == 0u) warp_totals[warp] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid != 0u) return;
    float sum = 0.0f;
    for (uint j = 0u; j < ND_WARPS; j++) sum += warp_totals[j];
    out[out_at + group] = sum;
}

/* Pass one of a vector dot product: each group folds its share of the inner
 * axis. One output means `mm_fold` would run a single threadgroup, so the
 * grid is fixed and every group strides the whole vector. */
kernel void mm_dot_partial(device float* partials [[buffer(0)]],
                           device const float* a [[buffer(1)]],
                           device const float* b [[buffer(2)]],
                           constant uint& count [[buffer(3)]],
                           constant uint& packed [[buffer(4)]],
                           constant uint& a_at [[buffer(5)]],
                           constant uint& b_at [[buffer(6)]],
                           uint group [[threadgroup_position_in_grid]],
                           uint groups [[threadgroups_per_grid]],
                           uint lid [[thread_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint warp [[simdgroup_index_in_threadgroup]]) {
    threadgroup float warp_totals[ND_WARPS];
    const uint start = group * ND_GROUP + lid;
    const uint stride = groups * ND_GROUP;
    float total = 0.0f;
    if (packed != 0u) {
        device const float4* av = (device const float4*)(a + a_at);
        device const float4* bv = (device const float4*)(b + b_at);
        const uint quads = count / 4u;
        for (uint q = start; q < quads; q += stride) {
            const float4 part = av[q] * bv[q];
            total += part.x + part.y + part.z + part.w;
        }
    } else {
        for (uint at = start; at < count; at += stride) total += a[a_at + at] * b[b_at + at];
    }
    total = simd_sum(total);
    if (lane == 0u) warp_totals[warp] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid != 0u) return;
    float sum = 0.0f;
    for (uint j = 0u; j < ND_WARPS; j++) sum += warp_totals[j];
    partials[group] = sum;
}

/* Pass two: one group folds the partials into the single answer. */
kernel void mm_dot_finish(device float* out [[buffer(0)]],
                          device const float* partials [[buffer(1)]],
                          constant uint& count [[buffer(2)]],
                          constant uint& out_at [[buffer(3)]],
                          uint lid [[thread_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint warp [[simdgroup_index_in_threadgroup]]) {
    threadgroup float warp_totals[ND_WARPS];
    float total = 0.0f;
    for (uint at = lid; at < count; at += ND_GROUP) total += partials[at];
    total = simd_sum(total);
    if (lane == 0u) warp_totals[warp] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid != 0u) return;
    float sum = 0.0f;
    for (uint j = 0u; j < ND_WARPS; j++) sum += warp_totals[j];
    out[out_at] = sum;
}

/* A row-major `src_rows x src_columns` plane starting at `src_at`, copied into
 * a zero-filled `dst_rows x dst_columns` one so that MPS can read it. Zero and
 * not just anything finite: a padded inner position meets the other operand's
 * padding, and 0 * NaN is NaN. */
kernel void mm_pad(device float* dst [[buffer(0)]],
                   device const float* src [[buffer(1)]],
                   constant uint& src_rows [[buffer(2)]],
                   constant uint& src_columns [[buffer(3)]],
                   constant uint& dst_rows [[buffer(4)]],
                   constant uint& dst_columns [[buffer(5)]],
                   constant uint& src_at [[buffer(6)]],
                   uint id [[thread_position_in_grid]]) {
    if (id >= dst_rows * dst_columns) return;
    const uint r = id / dst_columns;
    const uint c = id - r * dst_columns;
    dst[id] = (r < src_rows && c < src_columns) ? src[src_at + r * src_columns + c] : 0.0f;
}

/* The top-left `rows x columns` of a padded product, written at `out_at`. */
kernel void mm_unpad(device float* out [[buffer(0)]],
                     device const float* src [[buffer(1)]],
                     constant uint& rows [[buffer(2)]],
                     constant uint& columns [[buffer(3)]],
                     constant uint& src_columns [[buffer(4)]],
                     constant uint& out_at [[buffer(5)]],
                     uint id [[thread_position_in_grid]]) {
    if (id >= rows * columns) return;
    const uint r = id / columns;
    const uint c = id - r * columns;
    out[out_at + id] = src[r * src_columns + c];
}
"""
