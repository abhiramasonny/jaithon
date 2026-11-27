from std.gpu import Kernel

let SOURCE = """#include <metal_stdlib>
using namespace metal;

constexpr constant long WIDE_SCALE = 16777216L;

constexpr constant uint AGG_SUM = 0u;
constexpr constant uint AGG_MEAN = 1u;
constexpr constant uint AGG_COUNT = 2u;
constexpr constant uint AGG_SIZE = 3u;
constexpr constant uint AGG_MIN = 4u;
constexpr constant uint AGG_MAX = 5u;
constexpr constant uint AGG_FIRST = 6u;
constexpr constant uint AGG_LAST = 7u;
constexpr constant uint AGG_ANY = 8u;

inline void wide_store(device float* low, device float* high, uint at, long value) {
    long hi = value >> 24;
    low[at] = (float)(value - (hi << 24));
    high[at] = (float)hi;
}

/* float32 reordered into a uint that compares the same way, so that a minimum
 * and a maximum can run on `atomic_fetch_min`/`max`. Metal has no float
 * atomic minimum, and a compare-and-swap loop over a whole column is slower
 * than this by the width of the contention on a popular cell. */
inline uint order_bits(float value) {
    uint bits = as_type<uint>(value);
    return (bits & 0x80000000u) != 0u ? ~bits : (bits | 0x80000000u);
}

/* Two rows carry the same key when both are missing, or when both lanes agree.
 *
 * NaN is compared equal to NaN on purpose: `col_hash` already folds every NaN
 * pattern to one hash, so leaving them unequal here would send them round the
 * probe forever looking for a slot that can never match. */
inline bool key_equal(device const float* values,
                      device const float* wide,
                      device const float* valid,
                      uint has_wide,
                      uint has_valid,
                      uint a,
                      uint b) {
    bool a_null = has_valid != 0u && valid[a] == 0.0f;
    bool b_null = has_valid != 0u && valid[b] == 0.0f;
    if (a_null || b_null) return a_null && b_null;
    float va = values[a];
    float vb = values[b];
    bool same = va == vb || (isnan(va) && isnan(vb));
    if (same && has_wide != 0u) same = wide[a] == wide[b];
    return same;
}

/* Linear probing with one compare-and-swap per insertion, over a table of
 * `mask + 1` slots holding `row + 1` so that a zeroed allocation reads as
 * empty and no fill kernel is needed.
 *
 * The slot ends up holding the *lowest* row carrying its key, which is what
 * makes the codes come out in first-appearance order two dispatches later.
 * Lowering it while other threads are still probing is safe because every row
 * in a slot carries the same key, so a comparison against whichever one is
 * there right now gives the same answer. */
kernel void frame_factorize_probe(device const uint* hashes [[buffer(0)]],
                                  device const float* values [[buffer(1)]],
                                  device const float* wide [[buffer(2)]],
                                  device const float* valid [[buffer(3)]],
                                  device atomic_uint* table [[buffer(4)]],
                                  device uint* slot_of_row [[buffer(5)]],
                                  constant uint& count [[buffer(6)]],
                                  constant uint& mask [[buffer(7)]],
                                  constant uint& has_wide [[buffer(8)]],
                                  constant uint& has_valid [[buffer(9)]],
                                  uint gid [[thread_position_in_grid]]) {
    if (gid >= count) return;
    uint slot = hashes[gid] & mask;
    uint steps = 0u;
    while (steps <= mask) {
        uint seen = atomic_load_explicit(&table[slot], memory_order_relaxed);
        if (seen == 0u) {
            uint expected = 0u;
            bool won = atomic_compare_exchange_weak_explicit(&table[slot],
                                                             &expected,
                                                             gid + 1u,
                                                             memory_order_relaxed,
                                                             memory_order_relaxed);
            if (won) break;
            /* Re-read the same slot rather than moving on. A weak exchange may
             * fail spuriously with the slot still empty, and advancing on that
             * would put one key in two slots. */
            continue;
        }
        if (key_equal(values, wide, valid, has_wide, has_valid, seen - 1u, gid)) break;
        slot = (slot + 1u) & mask;
        steps++;
    }
    slot_of_row[gid] = slot;
    atomic_fetch_min_explicit(&table[slot], gid + 1u, memory_order_relaxed);
}

kernel void frame_factorize_mark(device const uint* table [[buffer(0)]],
                                 device const uint* slot_of_row [[buffer(1)]],
                                 device float* owner [[buffer(2)]],
                                 device float* first [[buffer(3)]],
                                 constant uint& count [[buffer(4)]],
                                 uint gid [[thread_position_in_grid]]) {
    if (gid >= count) return;
    uint holder = table[slot_of_row[gid]] - 1u;
    owner[gid] = (float)holder;
    first[gid] = holder == gid ? 1.0f : 0.0f;
}

/* The scan of the first-occurrence flags is already the code: the number of
 * distinct keys that first appeared before a row is that row's key's rank. */
kernel void frame_factorize_codes(device const float* owner [[buffer(0)]],
                                  device const float* first [[buffer(1)]],
                                  device const float* offsets [[buffer(2)]],
                                  device float* codes [[buffer(3)]],
                                  device float* first_rows [[buffer(4)]],
                                  constant uint& count [[buffer(5)]],
                                  uint gid [[thread_position_in_grid]]) {
    if (gid >= count) return;
    float code = offsets[(uint)owner[gid]];
    codes[gid] = code;
    if (first[gid] != 0.0f) first_rows[(uint)code] = (float)gid;
}

/* Mixed-radix accumulation of one more key's codes, in the two-lane integer
 * encoding so that a product of cardinalities up to 2^48 stays exact. */
kernel void frame_combine_codes(device float* low [[buffer(0)]],
                                device float* high [[buffer(1)]],
                                device const float* codes [[buffer(2)]],
                                constant uint& count [[buffer(3)]],
                                constant uint& cardinality [[buffer(4)]],
                                uint gid [[thread_position_in_grid]]) {
    if (gid >= count) return;
    long carried = (long)high[gid] * WIDE_SCALE + (long)low[gid];
    wide_store(low, high, gid, carried * (long)cardinality + (long)codes[gid]);
}

/* The same accumulation in one float lane, for the unobserved-category path
 * where the product of the level counts is bounded by MAX_ROWS and so is
 * exact in float32 without the second lane. */
kernel void frame_combine_dense(device float* codes [[buffer(0)]],
                                device const float* add [[buffer(1)]],
                                constant uint& count [[buffer(2)]],
                                constant uint& cardinality [[buffer(3)]],
                                uint gid [[thread_position_in_grid]]) {
    if (gid >= count) return;
    codes[gid] = codes[gid] * (float)cardinality + add[gid];
}

/* One digit of a mixed-radix cell number: one division to drop the levels
 * below it and one more for the digit itself, with the remainder taken by a
 * subtraction rather than a second modulo. */
kernel void frame_unstride(device float* positions [[buffer(0)]],
                           constant uint& count [[buffer(1)]],
                           constant uint& inner [[buffer(2)]],
                           constant uint& cardinality [[buffer(3)]],
                           uint gid [[thread_position_in_grid]]) {
    if (gid >= count) return;
    uint above = gid / inner;
    positions[gid] = (float)(above - (above / cardinality) * cardinality);
}

kernel void frame_fill_u32(device uint* out [[buffer(0)]],
                           constant uint& count [[buffer(1)]],
                           constant uint& value [[buffer(2)]],
                           uint gid [[thread_position_in_grid]]) {
    if (gid >= count) return;
    out[gid] = value;
}

kernel void frame_and_valid(device const float* valid [[buffer(0)]],
                            device float* mask [[buffer(1)]],
                            constant uint& count [[buffer(2)]],
                            uint gid [[thread_position_in_grid]]) {
    if (gid >= count) return;
    if (valid[gid] == 0.0f) mask[gid] = 0.0f;
}

/* The whole of `pivot`: every input row claims its cell and leaves its row
 * number there, and the cells nobody claimed keep MISSING_POSITION, which
 * `take(allow_missing: true)` turns into nulls.
 *
 * The claim counter is what makes a duplicate pair an error rather than a
 * coin flip. Every loser writes the same 1.0 into `conflict`, so that race is
 * benign and the host reads one float instead of scanning a lane. */
kernel void frame_pivot_scatter(device const float* row_codes [[buffer(0)]],
                                device const float* col_codes [[buffer(1)]],
                                device atomic_uint* claim [[buffer(2)]],
                                device float* positions [[buffer(3)]],
                                device float* conflict [[buffer(4)]],
                                constant uint& count [[buffer(5)]],
                                constant uint& rows [[buffer(6)]],
                                uint gid [[thread_position_in_grid]]) {
    if (gid >= count) return;
    uint cell = (uint)col_codes[gid] * rows + (uint)row_codes[gid];
    uint taken = atomic_fetch_add_explicit(&claim[cell], 1u, memory_order_relaxed);
    if (taken != 0u) {
        conflict[0] = 1.0f;
        return;
    }
    positions[cell] = (float)gid;
}

inline void agg_update(device atomic_float* acc,
                       device atomic_uint* aux,
                       uint cell,
                       uint op,
                       float value,
                       uint row) {
    if (op == AGG_SUM || op == AGG_MEAN) {
        atomic_fetch_add_explicit(&acc[cell], value, memory_order_relaxed);
        atomic_fetch_add_explicit(&aux[cell], 1u, memory_order_relaxed);
        return;
    }
    if (op == AGG_COUNT || op == AGG_SIZE) {
        atomic_fetch_add_explicit(&aux[cell], 1u, memory_order_relaxed);
        return;
    }
    /* Everything below reduces into `aux` in a way that cannot distinguish an
     * empty cell from an occupied one, so `acc` carries the occupancy. */
    atomic_fetch_add_explicit(&acc[cell], 1.0f, memory_order_relaxed);
    if (op == AGG_MIN) {
        atomic_fetch_min_explicit(&aux[cell], order_bits(value), memory_order_relaxed);
    } else if (op == AGG_MAX) {
        atomic_fetch_max_explicit(&aux[cell], order_bits(value), memory_order_relaxed);
    } else if (op == AGG_FIRST) {
        atomic_fetch_min_explicit(&aux[cell], row + 1u, memory_order_relaxed);
    } else if (op == AGG_LAST) {
        atomic_fetch_max_explicit(&aux[cell], row + 1u, memory_order_relaxed);
    } else if (op == AGG_ANY) {
        atomic_fetch_max_explicit(&aux[cell], value != 0.0f ? 1u : 0u, memory_order_relaxed);
    } else {
        atomic_fetch_min_explicit(&aux[cell], value != 0.0f ? 1u : 0u, memory_order_relaxed);
    }
}

/* Margins cost three more atomic updates per row rather than a second pass
 * over the data, and they are correct for every reduction here because each
 * one is associative and the margin cell simply sees more of the rows. */
kernel void frame_agg_cells(device const float* lane [[buffer(0)]],
                            device const float* valid [[buffer(1)]],
                            device const float* row_codes [[buffer(2)]],
                            device const float* col_codes [[buffer(3)]],
                            device atomic_float* acc [[buffer(4)]],
                            device atomic_uint* aux [[buffer(5)]],
                            constant uint& count [[buffer(6)]],
                            constant uint& rows [[buffer(7)]],
                            constant uint& cols [[buffer(8)]],
                            constant uint& op [[buffer(9)]],
                            constant uint& has_valid [[buffer(10)]],
                            constant uint& margins [[buffer(11)]],
                            uint gid [[thread_position_in_grid]]) {
    if (gid >= count) return;
    bool present = has_valid == 0u || valid[gid] != 0.0f;
    if (!present && op != AGG_SIZE) return;
    float value = lane[gid];
    uint height = rows + (margins != 0u ? 1u : 0u);
    uint r = (uint)row_codes[gid];
    uint c = (uint)col_codes[gid];
    agg_update(acc, aux, c * height + r, op, value, gid);
    if (margins == 0u) return;
    agg_update(acc, aux, c * height + rows, op, value, gid);
    agg_update(acc, aux, cols * height + r, op, value, gid);
    agg_update(acc, aux, cols * height + rows, op, value, gid);
}

/* The row that carried a cell's extremum, lowest wins a tie.
 *
 * A second pass rather than a wider accumulator: there is no 64-bit atomic to
 * hold the value and the row together, and a compare-and-swap loop that keeps
 * the pair consistent serialises on exactly the cells that have the most rows
 * in them. */
kernel void frame_agg_pick_row(device const float* lane [[buffer(0)]],
                               device const float* valid [[buffer(1)]],
                               device const float* row_codes [[buffer(2)]],
                               device const float* col_codes [[buffer(3)]],
                               device const uint* aux [[buffer(4)]],
                               device atomic_uint* chosen [[buffer(5)]],
                               constant uint& count [[buffer(6)]],
                               constant uint& rows [[buffer(7)]],
                               constant uint& cols [[buffer(8)]],
                               constant uint& has_valid [[buffer(9)]],
                               constant uint& margins [[buffer(10)]],
                               uint gid [[thread_position_in_grid]]) {
    if (gid >= count) return;
    if (has_valid != 0u && valid[gid] == 0.0f) return;
    uint bits = order_bits(lane[gid]);
    uint height = rows + (margins != 0u ? 1u : 0u);
    uint r = (uint)row_codes[gid];
    uint c = (uint)col_codes[gid];
    uint cell = c * height + r;
    if (aux[cell] == bits) atomic_fetch_min_explicit(&chosen[cell], gid + 1u, memory_order_relaxed);
    if (margins == 0u) return;
    cell = c * height + rows;
    if (aux[cell] == bits) atomic_fetch_min_explicit(&chosen[cell], gid + 1u, memory_order_relaxed);
    cell = cols * height + r;
    if (aux[cell] == bits) atomic_fetch_min_explicit(&chosen[cell], gid + 1u, memory_order_relaxed);
    cell = cols * height + rows;
    if (aux[cell] == bits) atomic_fetch_min_explicit(&chosen[cell], gid + 1u, memory_order_relaxed);
}

kernel void frame_agg_positions(device const float* acc [[buffer(0)]],
                                device const uint* chosen [[buffer(1)]],
                                device float* positions [[buffer(2)]],
                                constant uint& cells [[buffer(3)]],
                                uint gid [[thread_position_in_grid]]) {
    if (gid >= cells) return;
    uint picked = chosen[gid];
    bool occupied = acc[gid] > 0.0f && picked != 0u && picked != 0xFFFFFFFFu;
    positions[gid] = occupied ? (float)(picked - 1u) : -1.0f;
}

kernel void frame_agg_finalize(device const float* acc [[buffer(0)]],
                               device const uint* aux [[buffer(1)]],
                               device float* out_values [[buffer(2)]],
                               device float* out_wide [[buffer(3)]],
                               device float* out_valid [[buffer(4)]],
                               constant uint& cells [[buffer(5)]],
                               constant uint& op [[buffer(6)]],
                               constant uint& to_wide [[buffer(7)]],
                               uint gid [[thread_position_in_grid]]) {
    if (gid >= cells) return;
    uint n = aux[gid];
    float total = acc[gid];
    bool present;
    float result;
    if (op == AGG_SUM) {
        present = n > 0u;
        result = total;
    } else if (op == AGG_MEAN) {
        present = n > 0u;
        result = present ? total / (float)n : 0.0f;
    } else if (op == AGG_COUNT || op == AGG_SIZE) {
        present = n > 0u;
        result = (float)n;
    } else {
        present = total > 0.0f;
        result = present ? (float)n : 0.0f;
    }
    out_valid[gid] = present ? 1.0f : 0.0f;
    if (to_wide != 0u) {
        wide_store(out_values, out_wide, gid, present ? (long)result : 0L);
        return;
    }
    out_values[gid] = present ? result : 0.0f;
}

/* Written into a second lane, not in place: the divisors are cells of the same
 * grid, and a thread that normalised its own margin before its neighbour read
 * it would hand that neighbour a ratio of ratios. */
kernel void frame_normalize_cells(device const float* src [[buffer(0)]],
                                  device float* dst [[buffer(1)]],
                                  constant uint& cells [[buffer(2)]],
                                  constant uint& height [[buffer(3)]],
                                  constant uint& width [[buffer(4)]],
                                  constant uint& mode [[buffer(5)]],
                                  uint gid [[thread_position_in_grid]]) {
    if (gid >= cells) return;
    uint c = gid / height;
    uint r = gid - c * height;
    float divisor;
    if (mode == 0u) divisor = src[(width - 1u) * height + (height - 1u)];
    else if (mode == 1u) divisor = src[(width - 1u) * height + r];
    else divisor = src[c * height + (height - 1u)];
    dst[gid] = divisor != 0.0f ? src[gid] / divisor : 0.0f;
}

kernel void frame_fill_nulls(device float* values [[buffer(0)]],
                             device float* wide [[buffer(1)]],
                             device float* valid [[buffer(2)]],
                             constant uint& count [[buffer(3)]],
                             constant uint& has_wide [[buffer(4)]],
                             constant uint& fill_low [[buffer(5)]],
                             constant int& fill_high [[buffer(6)]],
                             uint gid [[thread_position_in_grid]]) {
    if (gid >= count) return;
    if (valid[gid] != 0.0f) return;
    valid[gid] = 1.0f;
    if (has_wide != 0u) {
        values[gid] = (float)fill_low;
        wide[gid] = (float)fill_high;
        return;
    }
    values[gid] = as_type<float>(fill_low);
}

/* melt and wide_to_long: block `b` of the output repeats every input row, so
 * the source row is the offset within the block and the block number is the
 * variable's code. One division, remainder by subtraction. */
kernel void frame_tile_positions(device float* positions [[buffer(0)]],
                                 device float* blocks [[buffer(1)]],
                                 constant uint& count [[buffer(2)]],
                                 constant uint& rows [[buffer(3)]],
                                 uint gid [[thread_position_in_grid]]) {
    if (gid >= count) return;
    uint block = gid / rows;
    positions[gid] = (float)(gid - block * rows);
    blocks[gid] = (float)block;
}

/* stack: the output runs row-major over a column-major staging column, so the
 * gather stride is what turns one layout into the other. */
kernel void frame_stack_positions(device float* value_positions [[buffer(0)]],
                                  device float* row_positions [[buffer(1)]],
                                  device float* column_codes [[buffer(2)]],
                                  constant uint& count [[buffer(3)]],
                                  constant uint& cols [[buffer(4)]],
                                  constant uint& rows [[buffer(5)]],
                                  uint gid [[thread_position_in_grid]]) {
    if (gid >= count) return;
    uint row = gid / cols;
    uint col = gid - row * cols;
    value_positions[gid] = (float)(col * rows + row);
    row_positions[gid] = (float)row;
    column_codes[gid] = (float)col;
}

kernel void frame_transpose_positions(device float* positions [[buffer(0)]],
                                      constant uint& count [[buffer(1)]],
                                      constant uint& cols [[buffer(2)]],
                                      constant uint& rows [[buffer(3)]],
                                      uint gid [[thread_position_in_grid]]) {
    if (gid >= count) return;
    uint out_col = gid / cols;
    uint out_row = gid - out_col * cols;
    positions[gid] = (float)(out_row * rows + out_col);
}

/* get_dummies: one thread per output slot across every indicator column at
 * once, so the whole expansion is a single dispatch over `levels * rows`. */
kernel void frame_dummy_indicators(device const float* codes [[buffer(0)]],
                                   device const float* valid [[buffer(1)]],
                                   device float* out [[buffer(2)]],
                                   device float* out_valid [[buffer(3)]],
                                   constant uint& count [[buffer(4)]],
                                   constant uint& rows [[buffer(5)]],
                                   constant uint& base [[buffer(6)]],
                                   constant uint& has_valid [[buffer(7)]],
                                   constant uint& dst_has_valid [[buffer(8)]],
                                   uint gid [[thread_position_in_grid]]) {
    if (gid >= count) return;
    uint level = gid / rows;
    uint row = gid - level * rows;
    bool present = has_valid == 0u || valid[row] != 0.0f;
    out[gid] = present && (uint)codes[row] == level + base ? 1.0f : 0.0f;
    if (dst_has_valid != 0u) out_valid[gid] = present ? 1.0f : 0.0f;
}

/* The same expansion four rows at a time. The innermost run of the output is
 * the rows within one indicator column, so a row count divisible by four makes
 * both the code read and the indicator write a float4. */
kernel void frame_dummy_indicators4(device const float4* codes [[buffer(0)]],
                                    device const float4* valid [[buffer(1)]],
                                    device float4* out [[buffer(2)]],
                                    device float4* out_valid [[buffer(3)]],
                                    constant uint& quads [[buffer(4)]],
                                    constant uint& row_quads [[buffer(5)]],
                                    constant uint& base [[buffer(6)]],
                                    constant uint& has_valid [[buffer(7)]],
                                    constant uint& dst_has_valid [[buffer(8)]],
                                    uint gid [[thread_position_in_grid]]) {
    if (gid >= quads) return;
    uint level = gid / row_quads;
    uint quad = gid - level * row_quads;
    float4 present = has_valid == 0u
        ? float4(1.0f)
        : select(float4(0.0f), float4(1.0f), valid[quad] != 0.0f);
    float4 hit = select(float4(0.0f), float4(1.0f), codes[quad] == (float)(level + base));
    out[gid] = hit * present;
    if (dst_has_valid != 0u) out_valid[gid] = present;
}

kernel void frame_explode_counts(device const float* codes [[buffer(0)]],
                                 device const float* valid [[buffer(1)]],
                                 device const float* per_level [[buffer(2)]],
                                 device float* counts [[buffer(3)]],
                                 constant uint& count [[buffer(4)]],
                                 constant uint& levels [[buffer(5)]],
                                 constant uint& has_valid [[buffer(6)]],
                                 uint gid [[thread_position_in_grid]]) {
    if (gid >= count) return;
    if (has_valid != 0u && valid[gid] == 0.0f) {
        counts[gid] = 1.0f;
        return;
    }
    int code = (int)codes[gid];
    counts[gid] = code < 0 || code >= (int)levels ? 1.0f : per_level[code];
}

kernel void frame_scatter_starts(device const float* starts [[buffer(0)]],
                                 device float* flags [[buffer(1)]],
                                 constant uint& count [[buffer(2)]],
                                 uint gid [[thread_position_in_grid]]) {
    if (gid >= count) return;
    flags[(uint)starts[gid]] = 1.0f;
}

/* An inclusive scan of the run-start flags is the source row of every output
 * slot, which is how a variable-length expansion is inverted without a search
 * per output row. */
kernel void frame_expand_rows(device const float* scanned [[buffer(0)]],
                              device const float* flags [[buffer(1)]],
                              device float* source_rows [[buffer(2)]],
                              constant uint& count [[buffer(3)]],
                              uint gid [[thread_position_in_grid]]) {
    if (gid >= count) return;
    source_rows[gid] = scanned[gid] + flags[gid] - 1.0f;
}

kernel void frame_explode_codes(device const float* source_rows [[buffer(0)]],
                                device const float* starts [[buffer(1)]],
                                device const float* codes [[buffer(2)]],
                                device const float* level_start [[buffer(3)]],
                                device const float* parts [[buffer(4)]],
                                device const float* valid [[buffer(5)]],
                                device float* out_codes [[buffer(6)]],
                                device float* out_valid [[buffer(7)]],
                                constant uint& count [[buffer(8)]],
                                constant uint& has_valid [[buffer(9)]],
                                constant uint& dst_has_valid [[buffer(10)]],
                                uint gid [[thread_position_in_grid]]) {
    if (gid >= count) return;
    uint row = (uint)source_rows[gid];
    bool present = has_valid == 0u || valid[row] != 0.0f;
    if (dst_has_valid != 0u) out_valid[gid] = present ? 1.0f : 0.0f;
    if (!present) {
        out_codes[gid] = 0.0f;
        return;
    }
    uint at = (uint)level_start[(uint)codes[row]] + (uint)((float)gid - starts[row]);
    out_codes[gid] = parts[at];
}
"""

var _kernels: dict[str, Kernel] = {}

#: The compiled pipeline for one entry point in the reshaping shader library.
pub fn reshape_kernel(entry: str) -> Kernel {
    let existing = _kernels.get(entry, null)
    if existing is not null { return existing }
    let kernel = Kernel.compile(SOURCE, entry)
    _kernels[entry] = kernel
    return kernel
}
