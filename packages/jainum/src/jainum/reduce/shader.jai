from ..array import PRELUDE

pub let SOURCE = PRELUDE + """
constexpr constant uint NR_SUM = 0u;
constexpr constant uint NR_PROD = 1u;
constexpr constant uint NR_MIN = 2u;
constexpr constant uint NR_MAX = 3u;
constexpr constant uint NR_ANY = 4u;
constexpr constant uint NR_ALL = 5u;
constexpr constant uint NR_NONZERO = 6u;
constexpr constant uint NR_FINITE = 7u;
constexpr constant uint NR_CENTERED = 8u;

/* Spelled from the bits rather than from `INFINITY` and `NAN`, which are
 * library macros this repo has not leaned on anywhere else. The largest finite
 * float is not a substitute: an array that genuinely holds an infinity would
 * beat it and a minimum would come back wrong. */
inline float nr_inf() { return as_type<float>(0x7f800000u); }
inline float nr_nan() { return as_type<float>(0x7fc00000u); }

/* Every NaN test below is `isnan` and never `x != x`.
 *
 * The runtime compiles these with the default `MTLCompileOptions`, which
 * leaves fast math on, and fast math folds `x != x` to false: written that way
 * `nansum` totalled NaN, plain `min` answered +inf for an all-NaN slice, and
 * `nanargmax` picked slot 0 out of one. `isnan` and the bit test both survive;
 * `isnan` is what `sorting.jai` already reaches for, so this matches it. */

/* What a fold starts from, and therefore what an element the nan flag drops
 * turns into.
 *
 * `nanmin` starts from NaN, not from +inf. Paired with the combine below --
 * which prefers a real operand over a NaN one -- that makes an all-NaN slice
 * fold to NaN, matching numpy, without the extra pass a count would cost. */
inline float nr_identity(uint op, uint skip_nan) {
    if (op == NR_PROD || op == NR_ALL) return 1.0f;
    if (op == NR_MIN) return skip_nan != 0u ? nr_nan() : nr_inf();
    if (op == NR_MAX) return skip_nan != 0u ? nr_nan() : -nr_inf();
    return 0.0f;
}

/* Join two accumulators. Associative in every case, which is what lets the
 * tree below reorder the work.
 *
 * `min` and `max` need the NaN branches written out: Metal's return the
 * non-NaN operand, and numpy's propagate. */
inline float nr_combine(float a, float b, uint op, uint skip_nan) {
    if (op == NR_PROD) return a * b;
    if (op == NR_MIN || op == NR_ALL) {
        if (skip_nan != 0u) return isnan(a) ? b : (isnan(b) ? a : min(a, b));
        return isnan(a) ? a : (isnan(b) ? b : min(a, b));
    }
    if (op == NR_MAX || op == NR_ANY) {
        if (skip_nan != 0u) return isnan(a) ? b : (isnan(b) ? a : max(a, b));
        return isnan(a) ? a : (isnan(b) ? b : max(a, b));
    }
    return a + b;
}

/* One element turned into the accumulator the fold carries. */
inline float nr_ingest(float value, float center, uint op, uint skip_nan) {
    if (skip_nan != 0u && isnan(value)) return nr_identity(op, skip_nan);
    if (op == NR_ANY || op == NR_ALL || op == NR_NONZERO) return value != 0.0f ? 1.0f : 0.0f;
    if (op == NR_FINITE) return isnan(value) ? 0.0f : 1.0f;
    if (op == NR_CENTERED) { float d = value - center; return d * d; }
    return value;
}

inline float4 nr_combine4(float4 a, float4 b, uint op, uint skip_nan) {
    if (op == NR_PROD) return a * b;
    if (op == NR_MIN || op == NR_ALL) {
        if (skip_nan != 0u) return select(select(min(a, b), a, isnan(b)), b, isnan(a));
        return select(select(min(a, b), b, isnan(b)), a, isnan(a));
    }
    if (op == NR_MAX || op == NR_ANY) {
        if (skip_nan != 0u) return select(select(max(a, b), a, isnan(b)), b, isnan(a));
        return select(select(max(a, b), b, isnan(b)), a, isnan(a));
    }
    return a + b;
}

inline float4 nr_ingest4(float4 v, float center, uint op, uint skip_nan) {
    float4 out;
    if (op == NR_ANY || op == NR_ALL || op == NR_NONZERO)
        out = select(float4(0.0f), float4(1.0f), v != 0.0f);
    else if (op == NR_FINITE) out = select(float4(1.0f), float4(0.0f), isnan(v));
    else if (op == NR_CENTERED) { float4 d = v - center; out = d * d; }
    else out = v;
    /* The identity replaces what the lane contributes, not what the transform
     * above reads -- the order the scalar gets for free by returning early.
     * Substituting first cost `nanvar` its answer: a dropped NaN became a zero
     * that the centring then squared into `center * center`. */
    if (skip_nan != 0u) out = select(out, float4(nr_identity(op, skip_nan)), isnan(v));
    return out;
}

/* A linear index over `rank` axes turned into a float-slot displacement.
 *
 * One division per axis and a subtraction for the remainder, never a `/`
 * beside a `%`: the device has no integer divide and spelling it twice pays
 * for it twice. Extents and strides sit at separate bases so one walk serves
 * two operands over the same shape, which is what the scan needs. */
inline int nr_walk(
    device const float* meta,
    uint ext_at,
    uint str_at,
    uint rank,
    uint linear
) {
    int at = 0;
    uint rest = linear;
    for (uint axis = rank; axis > 0u; axis--) {
        uint extent = uint(meta[ext_at + axis - 1u]);
        uint next = rest / extent;
        at += int(rest - next * extent) * int(meta[str_at + axis - 1u]);
        rest = next;
    }
    return at;
}

/* The fold, and the only kernel that matters for throughput.
 *
 * `width` threads share one segment and a group of 256 therefore covers
 * 256/width of them, so the same code is a group per segment when the reduced
 * axis is long and a lane per segment when it is three elements wide. Both
 * shapes are needed: the first keeps a short output axis from starving the
 * grid, the second keeps a long one from wasting 98% of every group.
 *
 * `flags` bit 0 says the kept axes are a dense run and bit 1 says the reduced
 * ones are, which replaces a walk with a multiply. Bit 2 additionally says the
 * reduced run is unit-strided, a multiple of four long, and sixteen-byte
 * aligned for every segment, which is the float4 path.
 *
 * `chunks` splits one segment across several groups; the caller runs this a
 * second time over the partials to join them. */
kernel void nr_fold(device float* dst [[buffer(0)]],
                    device const float* src [[buffer(1)]],
                    device const float* center [[buffer(2)]],
                    device const float* meta [[buffer(3)]],
                    constant uint& segments [[buffer(4)]],
                    constant uint& n [[buffer(5)]],
                    constant uint& op [[buffer(6)]],
                    constant uint& skip_nan [[buffer(7)]],
                    constant uint& flags [[buffer(8)]],
                    constant uint& base [[buffer(9)]],
                    constant uint& per [[buffer(10)]],
                    constant uint& chunks [[buffer(11)]],
                    constant uint& width [[buffer(12)]],
                    uint gid [[threadgroup_position_in_grid]],
                    uint lid [[thread_index_in_threadgroup]]) {
    threadgroup float scratch[ND_GROUP];
    uint block = gid / chunks;
    uint chunk = gid - block * chunks;
    uint sub = lid / width;
    uint slot = lid - sub * width;
    uint seg = block * (ND_GROUP / width) + sub;

    float ident = nr_identity(op, skip_nan);
    float mine = ident;
    /* No early return: every thread has to reach the barriers below, so a
     * segment past the end contributes the identity instead of leaving. */
    if (seg < segments) {
        uint outer_rank = uint(meta[0]);
        uint inner_rank = uint(meta[1]);
        int off = int(base);
        if ((flags & 1u) != 0u) off += int(meta[2]) * int(seg);
        else off += nr_walk(meta, 4u, 4u + outer_rank, outer_rank, seg);
        float c = (op == NR_CENTERED) ? center[seg] : 0.0f;
        uint start = chunk * per;
        uint stop = min(n, start + per);
        if ((flags & 4u) != 0u) {
            device const float4* row = (device const float4*)(src + off);
            float4 acc = float4(ident);
            uint last = stop >> 2u;
            for (uint j = (start >> 2u) + slot; j < last; j += width)
                acc = nr_combine4(acc, nr_ingest4(row[j], c, op, skip_nan), op, skip_nan);
            mine = nr_combine(
                nr_combine(acc.x, acc.y, op, skip_nan),
                nr_combine(acc.z, acc.w, op, skip_nan),
                op,
                skip_nan
            );
        } else if ((flags & 2u) != 0u) {
            int step = int(meta[3]);
            for (uint k = start + slot; k < stop; k += width)
                mine = nr_combine(
                    mine, nr_ingest(src[off + int(k) * step], c, op, skip_nan), op, skip_nan);
        } else {
            uint ext = 4u + 2u * uint(meta[0]);
            for (uint k = start + slot; k < stop; k += width) {
                int at = off + nr_walk(meta, ext, ext + inner_rank, inner_rank, k);
                mine = nr_combine(mine, nr_ingest(src[at], c, op, skip_nan), op, skip_nan);
            }
        }
    }

    scratch[lid] = mine;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    /* `span` and not `half`, which names Metal's sixteen-bit float and cannot
     * also name a variable.
     *
     * Bit 3 of `flags` finishes the tree in registers once the span is inside
     * a simdgroup: a segment's slots are width-aligned lanes, so for a span of
     * 16 or less a slot's partner is `span` lanes down in its own simdgroup.
     * The same operands meet in the same order as through threadgroup memory,
     * so the answer is the same to the bit, without five barrier rounds. */
    uint span = width >> 1u;
    uint stop = (flags & 8u) != 0u ? 16u : 0u;
    for (; span > stop; span >>= 1u) {
        if (slot < span) scratch[lid] = nr_combine(scratch[lid], scratch[lid + span], op, skip_nan);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float folded = scratch[lid];
    for (; span > 0u; span >>= 1u) {
        float other = simd_shuffle_down(folded, ushort(span));
        if (slot < span) folded = nr_combine(folded, other, op, skip_nan);
    }
    if (slot == 0u && seg < segments) dst[seg * chunks + chunk] = folded;
}

/* argmin and argmax, in the same width/chunk shape as the fold.
 *
 * No float4 path: four lanes need four candidate indices and the compare
 * ladder that picks between them costs more than the wider load saves.
 *
 * Three things are reduced at once. The best key -- the value, negated for
 * argmin so one comparison serves both -- the lowest index carrying it, and
 * the lowest index of any NaN. The last is separate because numpy's argmax
 * answers with the first NaN when one is present, and no float key sorts
 * above every other one including +inf. `skip_nan` switches that off, which
 * is all `nanargmax` is. */
kernel void nr_arg(device float* index [[buffer(0)]],
                   device float* value [[buffer(1)]],
                   device const float* src [[buffer(2)]],
                   device const float* meta [[buffer(3)]],
                   constant uint& segments [[buffer(4)]],
                   constant uint& n [[buffer(5)]],
                   constant uint& smallest [[buffer(6)]],
                   constant uint& skip_nan [[buffer(7)]],
                   constant uint& flags [[buffer(8)]],
                   constant uint& base [[buffer(9)]],
                   constant uint& per [[buffer(10)]],
                   constant uint& chunks [[buffer(11)]],
                   constant uint& width [[buffer(12)]],
                   uint gid [[threadgroup_position_in_grid]],
                   uint lid [[thread_index_in_threadgroup]]) {
    threadgroup float keys[ND_GROUP];
    threadgroup uint spots[ND_GROUP];
    threadgroup uint nans[ND_GROUP];
    uint block = gid / chunks;
    uint chunk = gid - block * chunks;
    uint sub = lid / width;
    uint slot = lid - sub * width;
    uint seg = block * (ND_GROUP / width) + sub;

    float peak = -nr_inf();
    uint best = 0xffffffffu;
    uint nan_at = 0xffffffffu;
    if (seg < segments) {
        uint outer_rank = uint(meta[0]);
        uint inner_rank = uint(meta[1]);
        int off = int(base);
        if ((flags & 1u) != 0u) off += int(meta[2]) * int(seg);
        else off += nr_walk(meta, 4u, 4u + outer_rank, outer_rank, seg);
        int step = int(meta[3]);
        uint ext = 4u + 2u * outer_rank;
        uint start = chunk * per;
        uint stop = min(n, start + per);
        for (uint k = start + slot; k < stop; k += width) {
            int at = (flags & 2u) != 0u
                ? off + int(k) * step
                : off + nr_walk(meta, ext, ext + inner_rank, inner_rank, k);
            float v = src[at];
            if (isnan(v)) {
                if (skip_nan == 0u && k < nan_at) nan_at = k;
                continue;
            }
            float key = smallest != 0u ? -v : v;
            /* Strictly greater, so a tie leaves `best` at the earlier index.
             * The emptiness test beside it is not redundant: a slice that is
             * every bit -inf never beats the starting key, and would come back
             * as the -1 of an empty segment where numpy answers 0. */
            if (best == 0xffffffffu || key > peak) { peak = key; best = k; }
        }
    }

    keys[lid] = peak;
    spots[lid] = best;
    nans[lid] = nan_at;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint span = width >> 1u; span > 0u; span >>= 1u) {
        if (slot < span) {
            uint other = lid + span;
            bool take = keys[other] > keys[lid]
                || (keys[other] == keys[lid] && spots[other] < spots[lid]);
            if (take) { keys[lid] = keys[other]; spots[lid] = spots[other]; }
            nans[lid] = min(nans[lid], nans[other]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (slot != 0u || seg >= segments) return;
    uint at = seg * chunks + chunk;
    if (nans[lid] != 0xffffffffu) {
        index[at] = float(nans[lid]);
        value[at] = nr_nan();
    } else if (spots[lid] == 0xffffffffu) {
        /* Nothing to choose from: an empty chunk, or a slice the nan flag
         * emptied. -1 and not a huge sentinel, because 0xffffffff is not a
         * float32 and would come back one larger than it went in. */
        index[at] = -1.0f;
        value[at] = -nr_inf();
    } else {
        index[at] = float(spots[lid]);
        value[at] = keys[lid];
    }
}

/* Join the per-chunk winners. One thread a segment and a serial walk of the
 * chunks: there are at most 1024 of them and the pass reads 1024 floats, so
 * anything cleverer costs more to launch than to run. */
kernel void nr_arg_finish(device float* dst [[buffer(0)]],
                          device const float* index [[buffer(1)]],
                          device const float* value [[buffer(2)]],
                          constant uint& segments [[buffer(3)]],
                          constant uint& chunks [[buffer(4)]],
                          uint seg [[thread_position_in_grid]]) {
    if (seg >= segments) return;
    float peak = 0.0f;
    int best = -1;
    int first_nan = -1;
    bool seen = false;
    for (uint c = 0u; c < chunks; c++) {
        uint at = seg * chunks + c;
        float v = value[at];
        int i = int(index[at]);
        if (isnan(v)) {
            if (first_nan < 0 || i < first_nan) first_nan = i;
            continue;
        }
        if (i < 0) continue;
        if (!seen || v > peak || (v == peak && i < best)) { peak = v; best = i; seen = true; }
    }
    dst[seg] = first_nan >= 0 ? float(first_nan) : float(best);
}

/* sqrt in place, which is all that separates a standard deviation from a
 * variance. Its own kernel rather than a `ufunc` import: `reduce` and `ufunc`
 * are the same layer and the package forbids a sideways dependency. */
kernel void nr_root(device float* values [[buffer(0)]],
                    constant uint& count [[buffer(1)]],
                    uint id [[thread_position_in_grid]]) {
    if (id >= count) return;
    values[id] = sqrt(values[id]);
}

/* The elementwise half of `allclose` and `array_equal`, through the shared
 * layout buffer so both sides broadcast. `exact` skips the tolerance, and an
 * infinity is only ever close to the same infinity -- `|inf - inf|` is NaN and
 * would otherwise report every pair of them as far apart. */
kernel void nr_close(device float* dst [[buffer(0)]],
                     device const float* a [[buffer(1)]],
                     device const float* b [[buffer(2)]],
                     device const float* meta [[buffer(3)]],
                     constant uint& count [[buffer(4)]],
                     constant uint& exact [[buffer(5)]],
                     constant uint& rtol_bits [[buffer(6)]],
                     constant uint& atol_bits [[buffer(7)]],
                     constant uint& equal_nan [[buffer(8)]],
                     uint id [[thread_position_in_grid]]) {
    if (id >= count) return;
    float x = a[nd_offset(meta, 1u, id)];
    float y = b[nd_offset(meta, 2u, id)];
    bool ok;
    if (isnan(x) || isnan(y)) ok = equal_nan != 0u && isnan(x) && isnan(y);
    else if (exact != 0u || isinf(x) || isinf(y)) ok = x == y;
    else ok = fabs(x - y) <= as_type<float>(atol_bits) + as_type<float>(rtol_bits) * fabs(y);
    dst[nd_offset(meta, 0u, id)] = ok ? 1.0f : 0.0f;
}

/* Pass one of the scan: every chunk scanned as if it started from the
 * identity, plus the chunk's total for pass two.
 *
 * Each thread owns a contiguous run so the serial half of the scan stays in
 * registers, then a Hillis-Steele over the 256 thread totals turns those into
 * bases. Hillis-Steele and not `simd_prefix_exclusive_sum`, which exists only
 * for sum and product: cumulative max and min need the same ladder. */
kernel void nr_scan_chunk(device float* dst [[buffer(0)]],
                          device const float* src [[buffer(1)]],
                          device const float* meta [[buffer(2)]],
                          device float* partials [[buffer(3)]],
                          constant uint& segments [[buffer(4)]],
                          constant uint& n [[buffer(5)]],
                          constant uint& op [[buffer(6)]],
                          constant uint& per [[buffer(7)]],
                          constant uint& chunks [[buffer(8)]],
                          constant uint& src_base [[buffer(9)]],
                          uint gid [[threadgroup_position_in_grid]],
                          uint lid [[thread_index_in_threadgroup]]) {
    threadgroup float scratch[ND_GROUP];
    uint seg = gid / chunks;
    uint chunk = gid - seg * chunks;
    /* Every thread of the group shares `seg`, so leaving together is safe. */
    if (seg >= segments) return;

    uint rank = uint(meta[0]);
    int sstep = int(meta[1]);
    int dstep = int(meta[2]);
    int soff = int(src_base) + nr_walk(meta, 3u, 3u + rank, rank, seg);
    int doff = nr_walk(meta, 3u, 3u + 2u * rank, rank, seg);

    uint start = chunk * per;
    uint stop = min(n, start + per);
    uint each = (per + ND_GROUP - 1u) / ND_GROUP;
    uint from = min(stop, start + lid * each);
    uint to = min(stop, from + each);

    float ident = nr_identity(op, 0u);
    float mine = ident;
    for (uint k = from; k < to; k++) mine = nr_combine(mine, src[soff + int(k) * sstep], op, 0u);

    scratch[lid] = mine;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint reach = 1u; reach < ND_GROUP; reach <<= 1u) {
        float other = lid >= reach ? scratch[lid - reach] : ident;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        scratch[lid] = nr_combine(scratch[lid], other, op, 0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float running = lid == 0u ? ident : scratch[lid - 1u];
    if (lid == 0u && chunks > 1u) partials[seg * chunks + chunk] = scratch[ND_GROUP - 1u];

    for (uint k = from; k < to; k++) {
        running = nr_combine(running, src[soff + int(k) * sstep], op, 0u);
        dst[doff + int(k) * dstep] = running;
    }
}

/* Pass two: one group a segment turns that segment's chunk totals into the
 * base each chunk starts from. Serial in the chunk count, which is capped at
 * 1024 for exactly this reason. */
kernel void nr_scan_bases(device float* partials [[buffer(0)]],
                          constant uint& chunks [[buffer(1)]],
                          constant uint& op [[buffer(2)]],
                          uint seg [[threadgroup_position_in_grid]],
                          uint lid [[thread_index_in_threadgroup]]) {
    threadgroup float scratch[ND_GROUP];
    uint each = (chunks + ND_GROUP - 1u) / ND_GROUP;
    uint from = min(chunks, lid * each);
    uint to = min(chunks, from + each);
    float ident = nr_identity(op, 0u);
    float mine = ident;
    for (uint k = from; k < to; k++) mine = nr_combine(mine, partials[seg * chunks + k], op, 0u);

    scratch[lid] = mine;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint reach = 1u; reach < ND_GROUP; reach <<= 1u) {
        float other = lid >= reach ? scratch[lid - reach] : ident;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        scratch[lid] = nr_combine(scratch[lid], other, op, 0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float running = lid == 0u ? ident : scratch[lid - 1u];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = from; k < to; k++) {
        float held = partials[seg * chunks + k];
        partials[seg * chunks + k] = running;
        running = nr_combine(running, held, op, 0u);
    }
}

/* Pass three: fold each chunk's base back into the values pass one wrote.
 * A thread an element, because there is one of those per output and the
 * output is the whole array. */
kernel void nr_scan_apply(device float* dst [[buffer(0)]],
                          device const float* meta [[buffer(1)]],
                          device const float* partials [[buffer(2)]],
                          constant uint& segments [[buffer(3)]],
                          constant uint& n [[buffer(4)]],
                          constant uint& op [[buffer(5)]],
                          constant uint& per [[buffer(6)]],
                          constant uint& chunks [[buffer(7)]],
                          uint id [[thread_position_in_grid]]) {
    if (id >= segments * n) return;
    uint seg = id / n;
    uint k = id - seg * n;
    uint chunk = k / per;
    if (chunk == 0u) return;
    uint rank = uint(meta[0]);
    int dstep = int(meta[2]);
    int doff = nr_walk(meta, 3u, 3u + 2u * rank, rank, seg);
    int at = doff + int(k) * dstep;
    dst[at] = nr_combine(partials[seg * chunks + chunk], dst[at], op, 0u);
}

/* `nr_scan_chunk` for a dense last axis of at most SCAN_ROW_MAX, with the
 * row staged in threadgroup memory.
 *
 * The arithmetic is the one-chunk scan's, step for step: thread `lid` folds
 * slots [lid * each, lid * each + each) from the identity, the same ladder
 * turns the 256 totals into bases, and each slot is its base folded with the
 * thread's earlier slots. So the answer is the same to the bit, for every op.
 * What changes is the memory: the row comes in and goes out with neighbouring
 * threads on neighbouring addresses, where the chunk kernel had each thread
 * stride through its own run of device memory twice and walk `meta` for its
 * offsets. The tile is skewed by one slot in every sixteen so the runs of a
 * simdgroup fall in different banks. */
constexpr constant uint SCAN_ROW_MAX = 4096u;

inline uint nr_skew(uint slot) { return slot + (slot >> 4u); }

/* The ladder both row scans share: the 256 run totals scanned inclusive in
 * threadgroup memory, handing each thread the total of the runs before its
 * own. The same Hillis-Steele steps as `nr_scan_chunk`. */
inline float nr_scan_ladder(float mine, threadgroup float* scratch, uint lid, uint op, float ident) {
    scratch[lid] = mine;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint reach = 1u; reach < ND_GROUP; reach <<= 1u) {
        float other = lid >= reach ? scratch[lid - reach] : ident;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        scratch[lid] = nr_combine(scratch[lid], other, op, 0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return lid == 0u ? ident : scratch[lid - 1u];
}

/* `nr_scan_rows` with each thread's run held in registers rather than a
 * tile, for a row whose runs are EACH slots of whole float4s: n a multiple of
 * four and EACH = ceil(n / 256) one of 4, 8 or 16. A thread's run is then
 * EACH / 4 aligned float4s that a simdgroup reads as one contiguous span, so
 * the row needs no staging at all and the group no 17 KB tile. The folds and
 * the ladder are the tile kernel's, step for step. */
template <uint EACH>
inline void nr_scan_held(device float* dst, device const float* src, uint n, uint op,
                         uint src_base, uint seg, uint lid, threadgroup float* scratch) {
    uint from = min(n, lid * EACH);
    uint to = min(n, from + EACH);
    device const float4* in = (device const float4*)(src + src_base + seg * n + from);
    device float4* out = (device float4*)(dst + seg * n + from);
    float r[EACH];
    for (uint q = 0u; q < EACH / 4u; q++) {
        float4 x = from + q * 4u < to ? in[q] : float4(0.0f);
        r[q * 4u] = x.x;
        r[q * 4u + 1u] = x.y;
        r[q * 4u + 2u] = x.z;
        r[q * 4u + 3u] = x.w;
    }
    float ident = nr_identity(op, 0u);
    float mine = ident;
    for (uint k = 0u; k < EACH; k++) {
        if (from + k < to) mine = nr_combine(mine, r[k], op, 0u);
    }
    float running = nr_scan_ladder(mine, scratch, lid, op, ident);
    for (uint k = 0u; k < EACH; k++) {
        if (from + k < to) {
            running = nr_combine(running, r[k], op, 0u);
            r[k] = running;
        }
    }
    for (uint q = 0u; q < EACH / 4u; q++) {
        if (from + q * 4u < to) out[q] = float4(r[q * 4u], r[q * 4u + 1u], r[q * 4u + 2u], r[q * 4u + 3u]);
    }
}

kernel void nr_scan_held4(device float* dst [[buffer(0)]],
                             device const float* src [[buffer(1)]],
                             constant uint& n [[buffer(2)]],
                             constant uint& op [[buffer(3)]],
                             constant uint& src_base [[buffer(4)]],
                             uint seg [[threadgroup_position_in_grid]],
                             uint lid [[thread_index_in_threadgroup]]) {
    threadgroup float scratch[ND_GROUP];
    nr_scan_held<4u>(dst, src, n, op, src_base, seg, lid, scratch);
}
kernel void nr_scan_held8(device float* dst [[buffer(0)]],
                             device const float* src [[buffer(1)]],
                             constant uint& n [[buffer(2)]],
                             constant uint& op [[buffer(3)]],
                             constant uint& src_base [[buffer(4)]],
                             uint seg [[threadgroup_position_in_grid]],
                             uint lid [[thread_index_in_threadgroup]]) {
    threadgroup float scratch[ND_GROUP];
    nr_scan_held<8u>(dst, src, n, op, src_base, seg, lid, scratch);
}
kernel void nr_scan_held16(device float* dst [[buffer(0)]],
                             device const float* src [[buffer(1)]],
                             constant uint& n [[buffer(2)]],
                             constant uint& op [[buffer(3)]],
                             constant uint& src_base [[buffer(4)]],
                             uint seg [[threadgroup_position_in_grid]],
                             uint lid [[thread_index_in_threadgroup]]) {
    threadgroup float scratch[ND_GROUP];
    nr_scan_held<16u>(dst, src, n, op, src_base, seg, lid, scratch);
}

kernel void nr_scan_rows(device float* dst [[buffer(0)]],
                         device const float* src [[buffer(1)]],
                         constant uint& n [[buffer(2)]],
                         constant uint& op [[buffer(3)]],
                         constant uint& src_base [[buffer(4)]],
                         uint seg [[threadgroup_position_in_grid]],
                         uint lid [[thread_index_in_threadgroup]]) {
    threadgroup float tile[SCAN_ROW_MAX + SCAN_ROW_MAX / 16u];
    threadgroup float scratch[ND_GROUP];
    device const float* row = src + src_base + seg * n;
    for (uint slot = lid; slot < n; slot += ND_GROUP) tile[nr_skew(slot)] = row[slot];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint each = (n + ND_GROUP - 1u) / ND_GROUP;
    uint from = min(n, lid * each);
    uint to = min(n, from + each);
    float ident = nr_identity(op, 0u);
    float mine = ident;
    for (uint k = from; k < to; k++) mine = nr_combine(mine, tile[nr_skew(k)], op, 0u);

    scratch[lid] = mine;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint reach = 1u; reach < ND_GROUP; reach <<= 1u) {
        float other = lid >= reach ? scratch[lid - reach] : ident;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        scratch[lid] = nr_combine(scratch[lid], other, op, 0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float running = lid == 0u ? ident : scratch[lid - 1u];
    for (uint k = from; k < to; k++) {
        running = nr_combine(running, tile[nr_skew(k)], op, 0u);
        tile[nr_skew(k)] = running;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float* out = dst + seg * n;
    for (uint slot = lid; slot < n; slot += ND_GROUP) out[slot] = tile[nr_skew(slot)];
}
"""
