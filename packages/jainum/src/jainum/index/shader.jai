from ..array import PRELUDE

pub let SOURCE = PRELUDE + """
/* One index resolved against an axis of `limit` elements.
 *
 * `MODE_RAISE` is checked on the host before the dispatch -- a kernel cannot
 * raise -- so the clamp on that path is a guard that never fires rather than
 * a rule. `MODE_CLIP` cannot share the branch: numpy's clip does not read a
 * negative index as counting from the end, which is the whole difference
 * between it and the other two. */
inline int ix_resolve(int at, int limit, uint mode) {
    if (mode == 3u) return at;
    if (mode == 1u) {
        /* A C remainder lands in (-limit, limit), so one addition brings it
         * home. Two modulos would be the obvious spelling and twice the cost
         * on a device with no integer divide unit. */
        int folded = at % limit;
        return folded < 0 ? folded + limit : folded;
    }
    if (mode == 2u) return clamp(at, 0, limit - 1);
    if (at < 0) at += limit;
    return clamp(at, 0, limit - 1);
}

/* The signed step `_index_layout` appends after `operands` operand blocks.
 *
 * A step is a stride, a stride is signed here -- a reversed view is still a
 * view -- and `Kernel.dispatch` binds its trailing scalars as unsigned. So it
 * travels in the float block beside the other strides rather than beside the
 * element count. */
inline int ix_step(device const float* meta, uint operands) {
    int rank = int(meta[0]);
    return int(meta[1 + rank + int(operands) * (rank + 1)]);
}

/* Two operands' slots and the innermost coordinate, from one pass of divides.
 *
 * `nd_offset` re-walks the shape once per operand and these kernels want two
 * at a time, so sharing the walk halves the divides. The coordinate falls out
 * of it for free and is what the float4 path below tests. */
inline void ix_walk2(device const float* meta,
                     uint linear,
                     thread int* first,
                     thread int* second,
                     thread int* inner) {
    int rank = int(meta[0]);
    int a_base = 1 + rank;
    int b_base = a_base + rank + 1;
    int at = int(meta[a_base]);
    int bt = int(meta[b_base]);
    uint rest = linear;
    *inner = 0;
    for (int axis = rank - 1; axis >= 0; axis--) {
        uint extent = uint(meta[1 + axis]);
        uint next = rest / extent;
        /* One divide per level and a subtraction for the remainder. */
        int coord = int(rest - next * extent);
        rest = next;
        if (axis == rank - 1) *inner = coord;
        at += coord * int(meta[a_base + 1 + axis]);
        bt += coord * int(meta[b_base + 1 + axis]);
    }
    *first = at;
    *second = bt;
}

/* dst[k] = src[walk(k) + resolve(index[k]) * step].
 *
 * Operand 0 is the source viewed at the output's shape with a stride of zero
 * on the axis being indexed, operand 1 the index array viewed at the same
 * shape with a stride of zero on every axis it does not supply. `take`,
 * `take_along_axis`, `choose`, `compress` and the multi-axis key all reach
 * here; they differ only in which axes carry the zeros.
 *
 * The destination is always a fresh contiguous allocation, so its slot is the
 * linear index times the lane count and it needs no layout of its own. */
/* The furthest an index array reaches, counting a negative index from the end,
 * in one pass over one threadgroup.
 *
 * The bounds check this replaced was four dispatches and three temporaries --
 * negate, subtract, maximum, reduce -- and then a download. Over a [4096]
 * index array against a [50000, 512] table it cost 0.52 ms where the gather
 * it guards costs 0.085: `take` was seven parts checking to one part working.
 * The download is still here, and is now most of what is left. */
kernel void ix_reach(device float* out [[buffer(0)]],
                     device const float* index [[buffer(1)]],
                     constant uint& count [[buffer(2)]],
                     uint lid [[thread_index_in_threadgroup]]) {
    threadgroup float parts[ND_GROUP];
    float best = -1.0f;
    for (uint at = lid; at < count; at += ND_GROUP) {
        float key = index[at];
        best = max(best, key < 0.0f ? (-key - 1.0f) : key);
    }
    parts[lid] = best;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    /* `half` is a type name in Metal, so the fold counter cannot be called
     * the obvious thing. */
    for (uint span = ND_GROUP / 2u; span > 0u; span >>= 1u) {
        if (lid < span) parts[lid] = max(parts[lid], parts[lid + span]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0u) out[0] = parts[0];
}

kernel void ix_gather_axis(device float* dst [[buffer(0)]],
                           device const float* src [[buffer(1)]],
                           device const float* index [[buffer(2)]],
                           device const float* meta [[buffer(3)]],
                           constant uint& count [[buffer(4)]],
                           constant uint& lanes [[buffer(5)]],
                           constant uint& limit [[buffer(6)]],
                           constant uint& mode [[buffer(7)]],
                           uint id [[thread_position_in_grid]]) {
    uint start = id * 4u;
    if (start >= count) return;
    uint span = min(4u, count - start);
    int rank = int(meta[0]);
    int step = ix_step(meta, 2u);
    int from = 0;
    int key = 0;
    int inner = 0;
    ix_walk2(meta, start, &from, &key, &inner);
    int at = from + ix_resolve(int(index[key]), int(limit), mode) * step;

    /* Four neighbouring outputs read four neighbouring sources exactly when
     * the innermost axis is one the source walks with unit stride and the
     * index does not walk at all -- which is every trailing axis a `take`
     * carries through, and where a gather spends nearly all of its bandwidth.
     * The scalar tail re-walks, which costs what the plain kernel would. */
    if (span == 4u && lanes == 1u && rank > 0 && (at & 3) == 0) {
        bool dense_run = int(meta[1 + 2 * rank]) == 1 && int(meta[2 + 3 * rank]) == 0;
        if (dense_run && inner + 4 <= int(meta[rank])) {
            *((device float4*)(dst + start)) = *((device const float4*)(src + at));
            return;
        }
    }
    for (uint k = 0u; k < span; k++) {
        int slot = at;
        if (k != 0u) {
            ix_walk2(meta, start + k, &from, &key, &inner);
            slot = from + ix_resolve(int(index[key]), int(limit), mode) * step;
        }
        uint to = (start + k) * lanes;
        for (uint lane = 0u; lane < lanes; lane++) dst[to + lane] = src[slot + int(lane)];
    }
}

/* dst[walk(k) + resolve(index[k]) * step] = src[k], the gather run backwards.
 *
 * Operand 0 is the array being written, operand 1 the index array and operand
 * 2 the values, all viewed at the iteration shape. Two indices naming one
 * slot race and which lands is undefined -- the promise `nd_scatter` already
 * makes, and one a thread grid cannot improve on.
 *
 * The values get `nd_offset` rather than a place in the shared walk: a
 * scatter is bound by its random writes, not by the third set of divides. */
kernel void ix_scatter_axis(device float* dst [[buffer(0)]],
                            device const float* index [[buffer(1)]],
                            device const float* src [[buffer(2)]],
                            device const float* meta [[buffer(3)]],
                            constant uint& count [[buffer(4)]],
                            constant uint& lanes [[buffer(5)]],
                            constant uint& limit [[buffer(6)]],
                            constant uint& mode [[buffer(7)]],
                            uint id [[thread_position_in_grid]]) {
    if (id >= count) return;
    int to = 0;
    int key = 0;
    int inner = 0;
    ix_walk2(meta, id, &to, &key, &inner);
    to += ix_resolve(int(index[key]), int(limit), mode) * ix_step(meta, 3u);
    int from = nd_offset(meta, 2u, id);
    for (uint lane = 0u; lane < lanes; lane++) dst[to + int(lane)] = src[from + int(lane)];
}

/* a.flat[resolve(index[k])] = values[k % supply], for an `a` that need not be
 * dense.
 *
 * The layout's iteration shape is the destination's own, so `nd_offset` turns
 * a flat position into a strided slot -- which is what lets `put` write
 * through a transpose or a slice without materialising it first. The grid
 * runs over the indices and not over `a`, so the walk is driven by the index
 * value rather than by the thread id. */
kernel void ix_put_flat(device float* dst [[buffer(0)]],
                        device const float* index [[buffer(1)]],
                        device const float* src [[buffer(2)]],
                        device const float* meta [[buffer(3)]],
                        constant uint& count [[buffer(4)]],
                        constant uint& lanes [[buffer(5)]],
                        constant uint& limit [[buffer(6)]],
                        constant uint& supply [[buffer(7)]],
                        constant uint& mode [[buffer(8)]],
                        uint id [[thread_position_in_grid]]) {
    if (id >= count) return;
    int at = ix_resolve(int(index[id]), int(limit), mode);
    int to = nd_offset(meta, 0u, uint(at));
    uint from = (id % supply) * lanes;
    for (uint lane = 0u; lane < lanes; lane++) dst[to + int(lane)] = src[from + lane];
}

/* Both masked writes numpy has, which differ only in what indexes the values.
 *
 * `putmask` takes them by flat position, so every thread already knows its
 * own; `place` takes them by rank among the survivors, which is what the
 * exclusive scan hands over. When `by_rank` is zero the rank buffer is bound
 * to the mask, which is read-only and already resident. */
kernel void ix_place(device float* dst [[buffer(0)]],
                     device const float* mask [[buffer(1)]],
                     device const float* rank_of [[buffer(2)]],
                     device const float* values [[buffer(3)]],
                     device const float* meta [[buffer(4)]],
                     constant uint& count [[buffer(5)]],
                     constant uint& lanes [[buffer(6)]],
                     constant uint& supply [[buffer(7)]],
                     constant uint& by_rank [[buffer(8)]],
                     uint id [[thread_position_in_grid]]) {
    if (id >= count) return;
    if (mask[id] == 0.0f) return;
    uint pick = by_rank != 0u ? uint(rank_of[id]) : id;
    uint from = (pick % supply) * lanes;
    int to = nd_offset(meta, 0u, id);
    for (uint lane = 0u; lane < lanes; lane++) dst[to + int(lane)] = values[from + lane];
}

/* One row of coordinates per non-zero, at the row the scan assigned it.
 *
 * The mask is dense in element order, so a thread's linear id is both where
 * it reads and the multi-index it decomposes into -- `nonzero`, `argwhere`
 * and `flatnonzero` are this kernel at three ranks. Most threads return at
 * the first branch, which is what a compaction looks like when the survivors
 * are sparse. */
kernel void ix_where_write(device float* dst [[buffer(0)]],
                           device const float* mask [[buffer(1)]],
                           device const float* offsets [[buffer(2)]],
                           device const float* meta [[buffer(3)]],
                           constant uint& count [[buffer(4)]],
                           uint id [[thread_position_in_grid]]) {
    if (id >= count) return;
    if (mask[id] == 0.0f) return;
    int rank = int(meta[0]);
    uint base = uint(offsets[id]) * uint(rank);
    uint rest = id;
    for (int axis = rank - 1; axis >= 0; axis--) {
        uint extent = uint(meta[1 + axis]);
        uint next = rest / extent;
        dst[base + uint(axis)] = float(rest - next * extent);
        rest = next;
    }
}
"""
