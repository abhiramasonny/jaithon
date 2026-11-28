#: The Metal source of the GEMM kernel family and the tile configurations it is instantiated for.

let TEMPLATE = """
kernel void NAME(device const float* a [[buffer(0)]],
                 device const float* b [[buffer(1)]],
                 device float* output [[buffer(2)]],
                 device const float* bias [[buffer(3)]],
                 constant uint& rows [[buffer(4)]],
                 constant uint& inner [[buffer(5)]],
                 constant uint& columns [[buffer(6)]],
                 constant uint& trans_a [[buffer(7)]],
                 constant uint& trans_b [[buffer(8)]],
                 constant uint& epilogue [[buffer(9)]],
                 constant uint& splits [[buffer(10)]],
                 constant uint& stride_a [[buffer(11)]],
                 constant uint& stride_b [[buffer(12)]],
                 constant uint& stride_out [[buffer(13)]],
                 uint lid [[thread_index_in_threadgroup]],
                 uint wid [[threadgroup_position_in_grid]],
                 uint sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint BM = _BM_;
    constexpr uint BN = _BN_;
    constexpr uint BK = _BK_;
    constexpr uint WM = _WM_;
    constexpr uint WN = _WN_;
    constexpr uint THREADS = WM * WN * 32u;
    constexpr uint TM = BM / WM / 8u;
    constexpr uint TN = BN / WN / 8u;
    constexpr uint ALOAD = BM * BK / THREADS;
    constexpr uint BLOAD = BK * BN / THREADS;
    constexpr uint SGW = BN / WN;
    constexpr uint STAGE = (BM * BK + BK * BN) * sizeof(_ET_);
    constexpr uint EPILOGUE_BYTES = WM * WN * 8u * SGW * 4u;
    constexpr uint POOL = ((STAGE > EPILOGUE_BYTES ? STAGE : EPILOGUE_BYTES) + 3u) / 4u;

    threadgroup float pool[POOL];
    threadgroup _ET_* As = (threadgroup _ET_*)pool;
    threadgroup _ET_* Bs = As + BM * BK;

    const uint groups_x = (columns + BN - 1u) / BN;
    const uint groups_y = (rows + BM - 1u) / BM;
    const uint tiles = groups_x * groups_y;
    const uint per_item = tiles * splits;
    const uint item = wid / per_item;
    const uint local = wid - item * per_item;
    const uint slice = local / tiles;
    const uint tile = local - slice * tiles;
    a += item * stride_a;
    b += item * stride_b;
    output += item * stride_out;
    const uint tile_row = (tile / groups_x) * BM;
    const uint tile_col = (tile % groups_x) * BN;
    const uint sg_m = sgitg / WN;
    const uint sg_n = sgitg % WN;

    const uint chunk = ((inner + splits - 1u) / splits + BK - 1u) / BK * BK;
    const uint k_begin = slice * chunk;
    const uint k_stop = min(inner, k_begin + chunk);

    simdgroup_matrix<float, 8, 8> acc[TM][TN];
    for (uint i = 0; i < TM; ++i)
        for (uint j = 0; j < TN; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    float areg[ALOAD];
    float breg[BLOAD];

    if (k_begin < k_stop) {
        for (uint t = 0; t < ALOAD; ++t) {
            uint idx = lid + t * THREADS;
            uint m = tile_row + idx / BK;
            uint kk = k_begin + idx % BK;
            float v = 0.0f;
            if (m < rows && kk < k_stop)
                v = trans_a ? a[kk * rows + m] : a[m * inner + kk];
            areg[t] = v;
        }
        for (uint t = 0; t < BLOAD; ++t) {
            uint idx = lid + t * THREADS;
            uint kk = k_begin + idx / BN;
            uint n = tile_col + idx % BN;
            float v = 0.0f;
            if (n < columns && kk < k_stop)
                v = trans_b ? b[n * inner + kk] : b[kk * columns + n];
            breg[t] = v;
        }

        for (uint k0 = k_begin; k0 < k_stop; k0 += BK) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint t = 0; t < ALOAD; ++t) As[lid + t * THREADS] = (_ET_)areg[t];
            for (uint t = 0; t < BLOAD; ++t) Bs[lid + t * THREADS] = (_ET_)breg[t];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint next = k0 + BK;
            if (next < k_stop) {
                for (uint t = 0; t < ALOAD; ++t) {
                    uint idx = lid + t * THREADS;
                    uint m = tile_row + idx / BK;
                    uint kk = next + idx % BK;
                    float v = 0.0f;
                    if (m < rows && kk < k_stop)
                        v = trans_a ? a[kk * rows + m] : a[m * inner + kk];
                    areg[t] = v;
                }
                for (uint t = 0; t < BLOAD; ++t) {
                    uint idx = lid + t * THREADS;
                    uint kk = next + idx / BN;
                    uint n = tile_col + idx % BN;
                    float v = 0.0f;
                    if (n < columns && kk < k_stop)
                        v = trans_b ? b[n * inner + kk] : b[kk * columns + n];
                    breg[t] = v;
                }
            }

            for (uint kk = 0; kk < BK; kk += 8u) {
                simdgroup_matrix<_ET_, 8, 8> af[TM];
                simdgroup_matrix<_ET_, 8, 8> bf[TN];
                for (uint i = 0; i < TM; ++i)
                    simdgroup_load(af[i], As + (sg_m * TM * 8u + i * 8u) * BK + kk, BK);
                for (uint j = 0; j < TN; ++j)
                    simdgroup_load(bf[j], Bs + kk * BN + sg_n * TN * 8u + j * 8u, BN);
                for (uint i = 0; i < TM; ++i)
                    for (uint j = 0; j < TN; ++j)
                        simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
            }
        }
    }

    device float* dest = output + slice * rows * columns;

    /* A tile that lies wholly inside the matrix and has no epilogue to apply
     * can go straight from the accumulators to memory. The path below it exists
     * for the bias and the activation, which are per element and so have to see
     * the values one at a time; routing every tile through it costs two
     * barriers and a threadgroup round trip per row of fragments, and on a
     * short inner dimension that is a large share of the whole kernel. */
    const bool whole = tile_row + BM <= rows && tile_col + BN <= columns;
    if (whole && (epilogue == 0u || splits != 1u)) {
        for (uint i = 0; i < TM; ++i) {
            const uint r = tile_row + sg_m * TM * 8u + i * 8u;
            for (uint j = 0; j < TN; ++j) {
                const uint c = tile_col + sg_n * TN * 8u + j * 8u;
                simdgroup_store(acc[i][j], dest + r * columns + c, columns);
            }
        }
        return;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* scratch = pool + sgitg * 8u * SGW;
    const uint lane = lid % 32u;
    for (uint i = 0; i < TM; ++i) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0; j < TN; ++j)
            simdgroup_store(acc[i][j], scratch + j * 8u, SGW);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = lane; e < 8u * SGW; e += 32u) {
            uint r = tile_row + sg_m * TM * 8u + i * 8u + e / SGW;
            uint c = tile_col + sg_n * SGW + e % SGW;
            if (r < rows && c < columns) {
                float total = scratch[e];
                if (splits == 1u) {
                    if (epilogue == 6u) total += bias[r * columns + c];
                    else if (epilogue != 0u) total += bias[c];
                    if (epilogue == 2u) total = max(total, 0.0f);
                    else if (epilogue == 3u) total = 1.0f / (1.0f + exp(-total));
                    else if (epilogue == 4u) total = gemm_tanh(total);
                    else if (epilogue == 5u) total = 0.5f * total * (1.0f + gemm_tanh(0.7978845608f * (total + 0.044715f * total * total * total)));
                }
                dest[r * columns + c] = total;
            }
        }
    }
}
"""

let DIRECT_LOOP = """
        for (uint k = k_begin; k < k_stop; k += 8u) {
            simdgroup_matrix<float, 8, 8> af[TM];
            simdgroup_matrix<float, 8, 8> bf[TN];
            for (uint i = 0; i < TM; ++i) { _LOAD_A_; }
            for (uint j = 0; j < TN; ++j) { _LOAD_B_; }
            for (uint i = 0; i < TM; ++i)
                for (uint j = 0; j < TN; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
        }
"""

let LOAD_A_PLAIN = "simdgroup_load(af[i], a + (row0 + i * 8u) * inner + k, inner)"
let LOAD_A_TRANS = "simdgroup_load(af[i], a + k * rows + row0 + i * 8u, rows, ulong2(0), true)"
let LOAD_B_PLAIN = "simdgroup_load(bf[j], b + k * columns + col0 + j * 8u, columns)"
let LOAD_B_TRANS = "simdgroup_load(bf[j], b + (col0 + j * 8u) * inner + k, inner, ulong2(0), true)"

fn direct_loop(load_a: str, load_b: str) -> str {
    var text = DIRECT_LOOP.replace("_LOAD_A_", load_a)
    return text.replace("_LOAD_B_", load_b)
}

#: The four transpose combinations, each with its own copy of the inner loop.
#:
#: `simdgroup_load`'s transpose argument has to be a compile-time constant for
#: the shader compiler to pick an addressing mode; deciding it per fragment from
#: a `constant uint&` cost a factor of five on every shape measured.
fn direct_loops() -> str {
    var text = "    if (trans_a == 0u && trans_b == 0u) {\n"
    text = text + direct_loop(LOAD_A_PLAIN, LOAD_B_PLAIN)
    text = text + "    } else if (trans_a != 0u && trans_b == 0u) {\n"
    text = text + direct_loop(LOAD_A_TRANS, LOAD_B_PLAIN)
    text = text + "    } else if (trans_a == 0u && trans_b != 0u) {\n"
    text = text + direct_loop(LOAD_A_PLAIN, LOAD_B_TRANS)
    text = text + "    } else {\n"
    text = text + direct_loop(LOAD_A_TRANS, LOAD_B_TRANS)
    return text + "    }\n"
}

let DIRECT_TEMPLATE = """
kernel void NAME(device const float* a [[buffer(0)]],
                 device const float* b [[buffer(1)]],
                 device float* output [[buffer(2)]],
                 device const float* bias [[buffer(3)]],
                 constant uint& rows [[buffer(4)]],
                 constant uint& inner [[buffer(5)]],
                 constant uint& columns [[buffer(6)]],
                 constant uint& trans_a [[buffer(7)]],
                 constant uint& trans_b [[buffer(8)]],
                 constant uint& epilogue [[buffer(9)]],
                 constant uint& splits [[buffer(10)]],
                 constant uint& stride_a [[buffer(11)]],
                 constant uint& stride_b [[buffer(12)]],
                 constant uint& stride_out [[buffer(13)]],
                 uint lid [[thread_index_in_threadgroup]],
                 uint wid [[threadgroup_position_in_grid]],
                 uint sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint BM = _BM_;
    constexpr uint BN = _BN_;
    constexpr uint WM = _WM_;
    constexpr uint WN = _WN_;
    constexpr uint TM = BM / WM / 8u;
    constexpr uint TN = BN / WN / 8u;
    constexpr uint SGW = BN / WN;

    threadgroup float pool[WM * WN * 8u * SGW];

    const uint groups_x = columns / BN;
    const uint tiles = groups_x * (rows / BM);
    const uint per_item = tiles * splits;
    const uint item = wid / per_item;
    const uint local = wid - item * per_item;
    const uint slice = local / tiles;
    const uint tile = local - slice * tiles;
    a += item * stride_a;
    b += item * stride_b;
    output += item * stride_out;
    const uint sg_m = sgitg / WN;
    const uint sg_n = sgitg % WN;
    const uint row0 = (tile / groups_x) * BM + sg_m * TM * 8u;
    const uint col0 = (tile % groups_x) * BN + sg_n * TN * 8u;

    const uint chunk = ((inner + splits - 1u) / splits + 7u) / 8u * 8u;
    const uint k_begin = slice * chunk;
    const uint k_stop = min(inner, k_begin + chunk);

    simdgroup_matrix<float, 8, 8> acc[TM][TN];
    for (uint i = 0; i < TM; ++i)
        for (uint j = 0; j < TN; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

_KLOOPS_
    device float* dest = output + slice * rows * columns;

    /* Straight from the accumulators when there is no epilogue to apply, for
     * the same reason the staged kernel does it: the threadgroup round trip
     * below exists only so that a bias and an activation can see one value at
     * a time. */
    if (epilogue == 0u || splits != 1u) {
        for (uint i = 0; i < TM; ++i)
            for (uint j = 0; j < TN; ++j)
                simdgroup_store(acc[i][j], dest + (row0 + i * 8u) * columns + col0 + j * 8u, columns);
        return;
    }

    threadgroup float* scratch = pool + sgitg * 8u * SGW;
    const uint lane = lid % 32u;
    for (uint i = 0; i < TM; ++i) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0; j < TN; ++j)
            simdgroup_store(acc[i][j], scratch + j * 8u, SGW);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = lane; e < 8u * SGW; e += 32u) {
            uint r = row0 + i * 8u + e / SGW;
            uint c = col0 + e % SGW;
            float total = scratch[e];
            if (splits == 1u) {
                if (epilogue == 6u) total += bias[r * columns + c];
                else if (epilogue != 0u) total += bias[c];
                if (epilogue == 2u) total = max(total, 0.0f);
                else if (epilogue == 3u) total = 1.0f / (1.0f + exp(-total));
                else if (epilogue == 4u) total = gemm_tanh(total);
                else if (epilogue == 5u) total = 0.5f * total * (1.0f + gemm_tanh(0.7978845608f * (total + 0.044715f * total * total * total)));
            }
            dest[r * columns + c] = total;
        }
    }
}
"""

#: A product whose output is thin -- a row or a column, a batch of one, a
#: one-wide head -- or whose inner axis is a handful of steps.
#:
#: The tile kernels cannot take these: a direct tile has to divide the shape,
#: and the staged one that took them instead computes a 32x32 tile in a single
#: simdgroup. With one threadgroup or two on the whole device there is nothing
#: to hide a load behind, and every step of K cost a full trip to memory: 42 us
#: for a 1x64x64 product and 140 us for 1x256x64, against 6 us for a direct
#: 32x64x64 that does 32 times the arithmetic.
#:
#: Here every lane owns one output and a slice of K. Lanes run along the fast
#: axis -- the columns (`_AXIS_` 0) or the rows (1) -- `fw` of them to a
#: simdgroup, and the simdgroup's other `32 / fw` lanes take interleaved steps
#: of K for the same outputs. The eight simdgroups are `sg_slow` rows of the
#: slow axis by `8 / sg_slow` more slices of K. Each lane keeps four
#: independent sums so four loads are in flight at once; the K slices meet by
#: shuffles inside the simdgroup and through threadgroup memory across them,
#: always in the same order. The host chooses `fw` and `sg_slow` per shape
#: (see `thin_layout`) and passes them after the usual arguments.
let THIN_TEMPLATE = """
kernel void NAME(device const float* a [[buffer(0)]],
                 device const float* b [[buffer(1)]],
                 device float* output [[buffer(2)]],
                 device const float* bias [[buffer(3)]],
                 constant uint& rows [[buffer(4)]],
                 constant uint& inner [[buffer(5)]],
                 constant uint& columns [[buffer(6)]],
                 constant uint& trans_a [[buffer(7)]],
                 constant uint& trans_b [[buffer(8)]],
                 constant uint& epilogue [[buffer(9)]],
                 constant uint& splits [[buffer(10)]],
                 constant uint& stride_a [[buffer(11)]],
                 constant uint& stride_b [[buffer(12)]],
                 constant uint& stride_out [[buffer(13)]],
                 constant uint& fw [[buffer(14)]],
                 constant uint& sg_slow [[buffer(15)]],
                 uint wid [[threadgroup_position_in_grid]],
                 uint sgitg [[simdgroup_index_in_threadgroup]],
                 uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint AXIS = _AXIS_;
    constexpr uint WARPS = 8u;
    threadgroup float partial[WARPS * 32u];

    const uint fast_extent = AXIS == 0u ? columns : rows;
    const uint slow_extent = AXIS == 0u ? rows : columns;
    const uint fast_groups = (fast_extent + fw - 1u) / fw;
    const uint slow_groups = (slow_extent + sg_slow - 1u) / sg_slow;
    const uint tiles = fast_groups * slow_groups;
    const uint per_item = tiles * splits;
    const uint item = wid / per_item;
    const uint local = wid - item * per_item;
    const uint slice = local / tiles;
    const uint tile = local - slice * tiles;
    a += item * stride_a;
    b += item * stride_b;
    output += item * stride_out;

    const uint sg_k = WARPS / sg_slow;
    const uint kl = 32u / fw;
    const uint slow_in = sgitg / sg_k;
    const uint kg = sgitg - slow_in * sg_k;
    const uint f = lane % fw;
    const uint kq = lane / fw;
    const uint fast = (tile % fast_groups) * fw + f;
    const uint slow = (tile / fast_groups) * sg_slow + slow_in;
    const uint m = AXIS == 0u ? slow : fast;
    const uint n = AXIS == 0u ? fast : slow;
    const bool live = m < rows && n < columns;

    const uint chunk = (inner + splits - 1u) / splits;
    const uint k_begin = slice * chunk;
    const uint k_stop = min(inner, k_begin + chunk);
    const uint step = sg_k * kl;

    float s0 = 0.0f;
    float s1 = 0.0f;
    float s2 = 0.0f;
    float s3 = 0.0f;
    if (live) {
        const uint a_base = trans_a ? m : m * inner;
        const uint a_step = trans_a ? rows : 1u;
        const uint b_base = trans_b ? n * inner : n;
        const uint b_step = trans_b ? 1u : columns;
        uint k = k_begin + kg * kl + kq;
        for (; k + 3u * step < k_stop; k += 4u * step) {
            s0 = fma(a[a_base + k * a_step], b[b_base + k * b_step], s0);
            s1 = fma(a[a_base + (k + step) * a_step], b[b_base + (k + step) * b_step], s1);
            s2 = fma(a[a_base + (k + 2u * step) * a_step], b[b_base + (k + 2u * step) * b_step], s2);
            s3 = fma(a[a_base + (k + 3u * step) * a_step], b[b_base + (k + 3u * step) * b_step], s3);
        }
        for (; k < k_stop; k += step) s0 = fma(a[a_base + k * a_step], b[b_base + k * b_step], s0);
    }
    float total = (s0 + s1) + (s2 + s3);
    for (uint off = 16u; off >= fw; off >>= 1u) total += simd_shuffle_xor(total, off);
    if (sg_k > 1u) {
        if (kq == 0u) partial[sgitg * 32u + f] = total;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (kg != 0u || kq != 0u || !live) return;
        total = 0.0f;
        for (uint g = 0u; g < sg_k; ++g) total += partial[(slow_in * sg_k + g) * 32u + f];
    } else if (kq != 0u || !live) {
        return;
    }
    device float* dest = output + slice * rows * columns;
    if (splits == 1u) {
        if (epilogue == 6u) total += bias[m * columns + n];
        else if (epilogue != 0u) total += bias[n];
        if (epilogue == 2u) total = max(total, 0.0f);
        else if (epilogue == 3u) total = 1.0f / (1.0f + exp(-total));
        else if (epilogue == 4u) total = gemm_tanh(total);
        else if (epilogue == 5u) total = 0.5f * total * (1.0f + gemm_tanh(0.7978845608f * (total + 0.044715f * total * total * total)));
    }
    dest[m * columns + n] = total;
}
"""

let REDUCE_SOURCE = """
kernel void split_reduce(device const float* partials [[buffer(0)]],
                         device float* output [[buffer(1)]],
                         device const float* bias [[buffer(2)]],
                         constant uint& count [[buffer(3)]],
                         constant uint& columns [[buffer(4)]],
                         constant uint& splits [[buffer(5)]],
                         constant uint& epilogue [[buffer(6)]],
                         constant uint& batch [[buffer(7)]],
                         uint id [[thread_position_in_grid]]) {
    if (id >= count * batch) return;
    const uint item = id / count;
    const uint local = id - item * count;
    float total = 0.0f;
    for (uint s = 0; s < splits; ++s) total += partials[(item * splits + s) * count + local];
    if (epilogue == 6u) total += bias[local];
    else if (epilogue != 0u) total += bias[local % columns];
    if (epilogue == 2u) total = max(total, 0.0f);
    else if (epilogue == 3u) total = 1.0f / (1.0f + exp(-total));
    else if (epilogue == 4u) total = gemm_tanh(total);
    else if (epilogue == 5u) total = 0.5f * total * (1.0f + gemm_tanh(0.7978845608f * (total + 0.044715f * total * total * total)));
    output[id] = total;
}

/* A row-major matrix copied into a wider and/or taller one, zero-filled.
 * MPS reads a matrix by its row bytes, which must be a multiple of sixteen;
 * a padded copy is what lets a 50-wide operand go there at all. The fill has
 * to be zero and not merely finite-garbage: padded inner positions are
 * multiplied by the other operand's padding, and 0 * NaN is NaN. */
kernel void gemm_pad(device const float* src [[buffer(0)]],
                     device float* dst [[buffer(1)]],
                     constant uint& src_rows [[buffer(2)]],
                     constant uint& src_columns [[buffer(3)]],
                     constant uint& dst_rows [[buffer(4)]],
                     constant uint& dst_columns [[buffer(5)]],
                     uint id [[thread_position_in_grid]]) {
    if (id >= dst_rows * dst_columns) return;
    const uint r = id / dst_columns;
    const uint c = id - r * dst_columns;
    dst[id] = (r < src_rows && c < src_columns) ? src[r * src_columns + c] : 0.0f;
}

/* The padded product's top-left block copied out, with the epilogue applied
 * on the way, so a padded MPS product costs one pass over its result and not
 * two. */
kernel void gemm_unpad(device const float* src [[buffer(0)]],
                       device float* output [[buffer(1)]],
                       device const float* bias [[buffer(2)]],
                       constant uint& rows [[buffer(3)]],
                       constant uint& columns [[buffer(4)]],
                       constant uint& src_columns [[buffer(5)]],
                       constant uint& epilogue [[buffer(6)]],
                       uint id [[thread_position_in_grid]]) {
    if (id >= rows * columns) return;
    const uint r = id / columns;
    const uint c = id - r * columns;
    float total = src[r * src_columns + c];
    if (epilogue == 6u) total += bias[id];
    else if (epilogue != 0u) total += bias[c];
    if (epilogue == 2u) total = max(total, 0.0f);
    else if (epilogue == 3u) total = 1.0f / (1.0f + exp(-total));
    else if (epilogue == 4u) total = gemm_tanh(total);
    else if (epilogue == 5u) total = 0.5f * total * (1.0f + gemm_tanh(0.7978845608f * (total + 0.044715f * total * total * total)));
    output[id] = total;
}
"""

#: One tile shape the GEMM kernel is instantiated for.
#:
#: `staged` kernels copy both operands through threadgroup memory, so they
#: convert to float16 on the way in and handle any shape; they carry four
#: fragments each way, so a threadgroup holds sixteen accumulators. `direct`
#: kernels read simdgroup fragments straight out of device memory: no barriers
#: and no conversion, which wins once a shape is large enough to be compute
#: bound, at the cost of requiring the tile to divide the matrix exactly. They
#: hold two fragments down and four across: device loads have far longer
#: latency than threadgroup loads, and sixteen accumulators alongside them
#: spilled, costing a factor of ten.
pub class Config {
    #: Kernel entry point name.
    pub let entry: str
    #: Whether operands are staged in threadgroup memory.
    pub let staged: bool
    #: Rows of the output tile a threadgroup owns.
    pub let tile_rows: int
    #: Columns of the output tile a threadgroup owns.
    pub let tile_columns: int
    #: Inner-dimension step consumed per iteration.
    pub let step: int
    #: Simdgroups down the tile.
    pub let warps_rows: int
    #: Simdgroups across the tile.
    pub let warps_columns: int
    #: -1 for a tile kernel; for a thin kernel, the axis its lanes run along:
    #: 0 for the columns, 1 for the rows. See `THIN_TEMPLATE`.
    pub let axis: int

    pub fn init(
        self,
        entry: str,
        staged: bool,
        tile_rows: int,
        tile_columns: int,
        step: int,
        warps_rows: int,
        warps_columns: int,
        axis: int = -1
    ) {
        self.entry = entry
        self.staged = staged
        self.tile_rows = tile_rows
        self.tile_columns = tile_columns
        self.step = step
        self.warps_rows = warps_rows
        self.warps_columns = warps_columns
        self.axis = axis
    }

    #: Whether this is one of the thin kernels rather than a tile kernel.
    pub fn thin(self) -> bool { return self.axis >= 0 }

    #: Threads in a threadgroup.
    pub fn group_size(self) -> int { return self.warps_rows * self.warps_columns * 32 }
}

pub let CONFIGS = [
    Config("gemm128x128", true, 128, 128, 16, 4, 4),
    Config("gemm128x64", true, 128, 64, 16, 4, 2),
    Config("gemm64x64", true, 64, 64, 16, 2, 2),
    Config("gemm64x32", true, 64, 32, 16, 2, 1),
    Config("gemm32x32", true, 32, 32, 16, 1, 1),
    #: The same tiles again over a deeper step. A staged kernel pays two
    #: barriers per step whatever the step is, so doubling `BK` halves what
    #: the barriers cost: at the price of twice the threadgroup memory, which
    #: is what keeps this from simply replacing the family above it.
    Config("gemm128x128k32", true, 128, 128, 32, 4, 4),
    Config("direct128x64", false, 128, 64, 8, 8, 2),
    Config("direct64x128", false, 64, 128, 8, 4, 4),
    Config("direct64x64", false, 64, 64, 8, 4, 2),
    Config("direct32x64", false, 32, 64, 8, 2, 2),
    Config("direct32x32", false, 32, 32, 8, 2, 1),
    #: The thin kernels, last so the indices above them stay what plan
    #: caches and tests already name. Their tile is chosen per shape; the
    #: extents here are only the most a threadgroup covers.
    Config("thin_n", false, 8, 32, 1, 8, 1, axis: 0),
    Config("thin_m", false, 32, 8, 1, 8, 1, axis: 1),
]

fn instantiate(config: Config, element: str) -> str {
    if config.thin() {
        let thin = THIN_TEMPLATE.replace("NAME", config.entry)
        return thin.replace("_AXIS_", f"{config.axis}u")
    }
    let template = if config.staged { TEMPLATE } else { DIRECT_TEMPLATE }
    var text = template.replace("NAME", config.entry)
    if not config.staged { text = text.replace("_KLOOPS_", direct_loops()) }
    text = text.replace("_ET_", element)
    text = text.replace("_BM_", f"{config.tile_rows}")
    text = text.replace("_BN_", f"{config.tile_columns}")
    text = text.replace("_BK_", f"{config.step}")
    text = text.replace("_WM_", f"{config.warps_rows}")
    text = text.replace("_WN_", f"{config.warps_columns}")
    return text
}

#: The epilogues' tanh: the precise one.
#:
#: Kernels compile in fast-math mode, and there `tanh` is worked out through
#: an exponential that overflows: it returned 0 at 44 and NaN from 45 up, so
#: a tanh layer whose pre-activation reached 45 gave NaN, and GELU -- whose
#: argument carries a cube -- gave NaN from an input of 20. Clamping the
#: argument to 15 fixed that but laundered a NaN into -1, since `clamp` is a
#: max and a min and each drops a NaN: a diverged tanh layer read as finite
#: outputs with a zero gradient instead of a NaN loss. `precise::tanh` is 1 at
#: 45 and at infinity and NaN at NaN, and it runs once per output, after the
#: product.
let GEMM_PRELUDE = """#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
static inline float gemm_tanh(float x) { return precise::tanh(x); }
"""

pub fn build_source(element: str) -> str {
    var text = GEMM_PRELUDE
    for config in CONFIGS { text = text + instantiate(config, element) }
    return text + REDUCE_SOURCE
}
