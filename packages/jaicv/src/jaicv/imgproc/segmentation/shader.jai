# Metal source for the GPU kernels behind connected components, distance transforms and integral images, compiled on demand.
from std.gpu import Kernel

#: Fill a connected region of similar colour, starting from one pixel.
#:
#: `lo_diff` and `up_diff` say how far below and above a pixel a neighbour may
#: be and still join it. Without `FLOODFILL_FIXED_RANGE` the comparison is
#: against the pixel already in the region, which lets the fill drift across a
#: gradient; with it, every pixel is compared against the seed.
#:
#: Returns the number of pixels filled and the box they occupy, which is what
#: OpenCV returns as well.
let SOURCE = """#include <metal_stdlib>
using namespace metal;

/* Where a pixel falls in the order components are first met.
 *
 * Four-connected scanning is pixel by pixel, so that is the linear index.
 * Eight-connected is two by two blocks, because every foreground pixel in
 * such a block is connected to every other -- which is how OpenCV numbers
 * them, and the numbering is what a caller sees. */
inline uint scan_position(uint y, uint x, uint cols, uint connectivity) {
    if (connectivity == 4u) return y * cols + x;
    uint blocks = (cols + 1u) / 2u;
    return ((y / 2u) * blocks + (x / 2u)) * 4u + (y % 2u) * 2u + (x % 2u);
}

/* Every foreground pixel starts as its own component, named for where it is.
 * Background keeps zero, which no pixel can be confused with because the
 * names are one-based. */
/* `first` is cleared here rather than in a pass of its own: the numbering
 * fills it by atomic minimum later and needs it to start high, and a second
 * walk over the whole frame to write one constant is a walk too many. */
kernel void cc_seed(device const float* src [[buffer(0)]],
                    device uint* labels [[buffer(1)]],
                    device uint* first [[buffer(2)]],
                    constant uint& count [[buffer(3)]],
                    constant uint& cols [[buffer(4)]],
                    constant uint& off [[buffer(5)]],
                    constant uint& step [[buffer(6)]],
                    uint id [[thread_position_in_grid]]) {
    if (id >= count) return;
    uint y = id / cols;
    uint x = id - y * cols;
    labels[id] = src[off + y * step + x] != 0.0f ? id + 1u : 0u;
    first[id] = 0xFFFFFFFFu;
}

/* One round of joining: a pixel that can see a smaller name than its own
 * tells its own component's root about it.
 *
 * Writing to the root rather than to the neighbour is what makes this
 * converge -- two halves of a component that meet anywhere pull their whole
 * chains together, instead of the news travelling one pixel a round. */
/* Labels are one-based: zero is background, and a foreground pixel starts out
 * naming itself. A tree's root `r` is the label with `labels[r - 1] == r`, and
 * a link always points from a larger label to a smaller one, so following
 * parents strictly decreases and cannot cycle.
 *
 * This replaces a round of "take the smallest label next to me" repeated until
 * nothing moves. That carries a label one pixel a round, so the host fired a
 * batch of passes over the whole frame and read back to ask whether they had
 * settled. Joining the trees instead settles in one pass however far apart the
 * two ends are, because joining is transitive -- no rounds, and nothing to
 * read back. */
inline uint cc_find(device atomic_uint* labels, uint label) {
    while (true) {
        uint parent = atomic_load_explicit(&labels[label - 1u], memory_order_relaxed);
        if (parent == label) return label;
        uint grand = atomic_load_explicit(&labels[parent - 1u], memory_order_relaxed);
        /* Halve the path on the way past, as a minimum rather than a store:
         * the value just read is an ancestor, and another thread may have
         * found a nearer one since. */
        atomic_fetch_min_explicit(&labels[label - 1u], grand, memory_order_relaxed);
        label = grand;
    }
}

inline void cc_join(device atomic_uint* labels, uint left, uint right) {
    while (true) {
        left = cc_find(labels, left);
        right = cc_find(labels, right);
        if (left == right) return;
        if (left < right) {
            uint held = left;
            left = right;
            right = held;
        }
        uint expected = left;
        /* Hang the larger root under the smaller. Losing the exchange means
         * somebody moved it first, and the retry picks up where they put it. */
        if (atomic_compare_exchange_weak_explicit(&labels[left - 1u], &expected, right,
                                                  memory_order_relaxed,
                                                  memory_order_relaxed)) {
            return;
        }
    }
}

/* Held to `CC_TILE` and `CC_GROUP` on the host. */
#define CC_TILE 16u
#define CC_HALO 18u

/* Whether the neighbour at `(dy, dx)` is inside the picture and lit, read from
 * the threadgroup tile the union pass staged. */
inline bool cc_tile_lit(threadgroup const bool* tile, uint ly, uint lx,
                        int dy, int dx, int y, int x, uint rows, uint cols) {
    int ny = y + dy;
    int nx = x + dx;
    if (ny < 0 || nx < 0 || ny >= int(rows) || nx >= int(cols)) return false;
    return tile[uint(int(ly) + dy + 1) * CC_HALO + uint(int(lx) + dx + 1)];
}

/* Only the neighbours behind this pixel in raster order are joined. Joining is
 * symmetric, so the ones ahead are covered when their own thread runs.
 *
 * What a neighbour contributes is only a way into its tree, and a foreground
 * pixel's first label is its own index plus one -- which is known without
 * reading anything. So this reads the picture, not the labels: plain
 * coalesced loads instead of atomic ones, and through a threadgroup tile,
 * because the pixels a thread looks at are the pixels its neighbours look at.
 * Nine reads a pixel become one and a quarter. */
kernel void cc_union(device atomic_uint* labels [[buffer(0)]],
                     device const float* src [[buffer(1)]],
                     constant uint& rows [[buffer(2)]],
                     constant uint& cols [[buffer(3)]],
                     constant uint& off [[buffer(4)]],
                     constant uint& step [[buffer(5)]],
                     constant uint& connectivity [[buffer(6)]],
                     constant uint& across [[buffer(7)]],
                     uint lid [[thread_index_in_threadgroup]],
                     uint wid [[threadgroup_position_in_grid]]) {
    threadgroup bool tile[CC_HALO * CC_HALO];
    uint ty = wid / across;
    uint tx = wid - ty * across;
    int originX = int(tx * CC_TILE) - 1;
    int originY = int(ty * CC_TILE) - 1;
    for (uint at = lid; at < CC_HALO * CC_HALO; at += CC_TILE * CC_TILE) {
        uint row = at / CC_HALO;
        int ny = originY + int(row);
        int nx = originX + int(at - row * CC_HALO);
        bool lit = false;
        if (ny >= 0 && nx >= 0 && ny < int(rows) && nx < int(cols)) {
            lit = src[off + uint(ny) * step + uint(nx)] != 0.0f;
        }
        tile[at] = lit;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint ly = lid / CC_TILE;
    uint lx = lid - ly * CC_TILE;
    uint y = ty * CC_TILE + ly;
    uint x = tx * CC_TILE + lx;
    if (y >= rows || x >= cols) return;
    if (!tile[(ly + 1u) * CC_HALO + lx + 1u]) return;

    uint mine = y * cols + x + 1u;

    /* Most of the joins behind a pixel are already made by another pixel.
     *
     * Every lit pixel runs this, so a pair that some OTHER thread will join
     * need not be joined here: the partition comes out the same and each pair
     * skipped is a global atomic that never happens. Naming the four
     * neighbours behind in raster order -- `up` at (-1,0), `left` at (0,-1),
     * and the two diagonals -- under eight-connectivity:
     *
     *   - `up` lit makes the other three redundant. `up_left` is `up`'s own
     *     left, `up_right` has `up` as ITS left, and `left` has `up` as its
     *     up-right, so each joins itself to `up` when its own thread runs.
     *     Joining `mine` to `up` therefore puts all five in one set.
     *   - `up` dark and `left` lit makes `up_left` redundant, since `up_left`
     *     is `left`'s own up.
     *
     * `up_right` is never implied while `up` is dark: it sits two columns from
     * `left` and shares no lit neighbour with it. So four joins become one
     * through the interior of a region and at most two anywhere. The bench
     * frame is a third lit, which took roughly 2.7M atomic joins to near 700k.
     *
     * Four-connectivity keeps both of its neighbours: neither implies the
     * other without the diagonal that connectivity does not have. */
    bool up = cc_tile_lit(tile, ly, lx, -1, 0, int(y), int(x), rows, cols);
    bool left = cc_tile_lit(tile, ly, lx, 0, -1, int(y), int(x), rows, cols);
    if (connectivity == 4u) {
        if (up) cc_join(labels, mine, (y - 1u) * cols + x + 1u);
        if (left) cc_join(labels, mine, y * cols + x);
        return;
    }
    if (up) {
        cc_join(labels, mine, (y - 1u) * cols + x + 1u);
        return;
    }
    if (left) {
        cc_join(labels, mine, y * cols + x);
    } else if (cc_tile_lit(tile, ly, lx, -1, -1, int(y), int(x), rows, cols)) {
        cc_join(labels, mine, (y - 1u) * cols + x);
    }
    if (cc_tile_lit(tile, ly, lx, -1, 1, int(y), int(x), rows, cols)) {
        cc_join(labels, mine, (y - 1u) * cols + x + 2u);
    }
}

/* Point every pixel straight at its root, and note against the root the
 * earliest place the scan meets its component.
 *
 * The joining is finished before this runs, so the root each pixel finds is
 * final, and the earliest place can be kept here rather than in a pass of its
 * own over the flattened labels. */
kernel void cc_flatten(device atomic_uint* labels [[buffer(0)]],
                       device atomic_uint* first [[buffer(1)]],
                       constant uint& count [[buffer(2)]],
                       constant uint& cols [[buffer(3)]],
                       constant uint& connectivity [[buffer(4)]],
                       uint id [[thread_position_in_grid]]) {
    if (id >= count) return;
    uint mine = atomic_load_explicit(&labels[id], memory_order_relaxed);
    if (mine == 0u) return;
    uint root = cc_find(labels, mine);
    if (root != mine) atomic_store_explicit(&labels[id], root, memory_order_relaxed);
    uint y = id / cols;
    uint x = id - y * cols;
    atomic_fetch_min_explicit(&first[root - 1u], scan_position(y, x, cols, connectivity),
                              memory_order_relaxed);
}


/* One entry per component: which pixel is its root, and where it was first
 * met. Only these travel to the host, and there are as many of them as there
 * are components rather than as there are pixels. */
kernel void cc_collect(device const uint* labels [[buffer(0)]],
                       device const uint* first [[buffer(1)]],
                       device atomic_uint* counter [[buffer(2)]],
                       device float* roots [[buffer(3)]],
                       device float* seen [[buffer(4)]],
                       constant uint& count [[buffer(5)]],
                       uint id [[thread_position_in_grid]]) {
    if (id >= count) return;
    if (labels[id] != id + 1u) return;
    uint slot = atomic_fetch_add_explicit(counter, 1u, memory_order_relaxed);
    if (slot >= count) return;
    roots[slot] = float(id);
    seen[slot] = float(first[id]);
}

/* The new numbering scattered back against the roots it belongs to. */
kernel void cc_assign(device const float* ordered [[buffer(0)]],
                      device uint* remap [[buffer(1)]],
                      constant uint& count [[buffer(2)]],
                      uint id [[thread_position_in_grid]]) {
    if (id >= count) return;
    remap[uint(ordered[id])] = id + 1u;
}

kernel void cc_apply(device const uint* labels [[buffer(0)]],
                     device const uint* remap [[buffer(1)]],
                     device float* dst [[buffer(2)]],
                     constant uint& count [[buffer(3)]],
                     constant uint& cols [[buffer(4)]],
                     constant uint& d_off [[buffer(5)]],
                     constant uint& d_step [[buffer(6)]],
                     uint id [[thread_position_in_grid]]) {
    if (id >= count) return;
    uint y = id / cols;
    uint x = id - y * cols;
    uint mine = labels[id];
    dst[d_off + y * d_step + x] = mine == 0u ? 0.0f : float(remap[mine - 1u]);
}

/* A sum too wide for one word, carried into a second.
 *
 * The x coordinates of every pixel of a 4K frame come to thirty-two billion,
 * so a single `uint` wraps. The carry costs one predictable branch that is
 * almost never taken. */
inline void add_wide(device atomic_uint* slot, uint value) {
    uint before = atomic_fetch_add_explicit(&slot[0], value, memory_order_relaxed);
    if (before + value < before) atomic_fetch_add_explicit(&slot[1], 1u, memory_order_relaxed);
}

/* Extremes start where nothing can beat them: the smallest at the top of the
 * range and the largest at the bottom. Seeding both ends the same way leaves
 * whichever comparison points the wrong way untouched for ever. */
kernel void cc_reset_box(device uint* boxes [[buffer(0)]],
                         constant uint& count [[buffer(1)]],
                         uint id [[thread_position_in_grid]]) {
    if (id >= count) return;
    boxes[id] = (id % 4u) < 2u ? 0xFFFFFFFFu : 0u;
}

/* Each component's extent and weight, gathered by the pixels themselves.
 *
 * A handful of atomics a pixel against a host loop over every pixel of the
 * frame, which for a 640 by 480 picture was most of what the labelling cost
 * once the labelling itself moved to the device. */
kernel void cc_stats(device const float* labels [[buffer(0)]],
                     device atomic_uint* boxes [[buffer(1)]],
                     device atomic_uint* sums [[buffer(2)]],
                     constant uint& count [[buffer(3)]],
                     constant uint& cols [[buffer(4)]],
                     constant uint& l_off [[buffer(5)]],
                     constant uint& l_step [[buffer(6)]],
                     constant uint& components [[buffer(7)]],
                     uint id [[thread_position_in_grid]]) {
    if (id >= count) return;
    uint y = id / cols;
    uint x = id - y * cols;
    uint label = uint(labels[l_off + y * l_step + x]);
    if (label >= components) return;
    device atomic_uint* box = &boxes[label * 4u];
    atomic_fetch_min_explicit(&box[0], x, memory_order_relaxed);
    atomic_fetch_min_explicit(&box[1], y, memory_order_relaxed);
    atomic_fetch_max_explicit(&box[2], x, memory_order_relaxed);
    atomic_fetch_max_explicit(&box[3], y, memory_order_relaxed);
    device atomic_uint* sum = &sums[label * 6u];
    add_wide(&sum[0], 1u);
    add_wide(&sum[2], x);
    add_wide(&sum[4], y);
}

/* A word in two halves, because a float32 cannot carry thirty-two bits of
 * integer and rounds the top of the range -- which is how an untouched
 * extreme came back as four billion and one rather than four billion. */
kernel void cc_split(device const uint* src [[buffer(0)]],
                     device float* out [[buffer(1)]],
                     constant uint& count [[buffer(2)]],
                     uint id [[thread_position_in_grid]]) {
    if (id >= count) return;
    uint value = src[id];
    out[id * 2u + 0u] = float(value & 0xFFFFu);
    out[id * 2u + 1u] = float(value >> 16u);
}


/* The chamfer distance as a fixed point rather than as two sweeps.
 *
 * The sweeps are sequential by construction -- each pixel reads the one
 * before it -- so they cannot be spread over the device at all. Relaxing
 * every pixel against its whole neighbourhood at once converges on the same
 * answer, because the sweeps and the relaxation are both looking for the
 * shortest path through the chamfer mask and there is only one of those.
 *
 * Reading the previous round rather than this one keeps the result the same
 * whichever order the threads happen to run in. */
kernel void dt_seed(device const float* src [[buffer(0)]],
                    device float* dist [[buffer(1)]],
                    constant uint& count [[buffer(2)]],
                    constant uint& cols [[buffer(3)]],
                    constant uint& off [[buffer(4)]],
                    constant uint& step [[buffer(5)]],
                    uint id [[thread_position_in_grid]]) {
    if (id >= count) return;
    uint y = id / cols;
    uint x = id - y * cols;
    dist[id] = src[off + y * step + x] == 0.0f ? 0.0f : 1e10f;
}

inline float dt_reach(device const float* dist, int rows, int cols,
                      int y, int x, float weight, float best) {
    if (y < 0 || x < 0 || y >= rows || x >= cols) return best;
    return min(best, dist[y * cols + x] + weight);
}

kernel void dt_relax(device const float* dist [[buffer(0)]],
                     device float* next [[buffer(1)]],
                     device float* changed [[buffer(2)]],
                     constant uint& count [[buffer(3)]],
                     constant uint& rows [[buffer(4)]],
                     constant uint& cols [[buffer(5)]],
                     constant uint& straight_bits [[buffer(6)]],
                     constant uint& diagonal_bits [[buffer(7)]],
                     constant uint& knight_bits [[buffer(8)]],
                     constant uint& wide [[buffer(9)]],
                     constant uint& round [[buffer(10)]],
                     uint id [[thread_position_in_grid]]) {
    if (id >= count) return;
    float here = dist[id];
    if (here == 0.0f) {
        next[id] = 0.0f;
        return;
    }
    int y = int(id / cols);
    int x = int(id - uint(y) * cols);
    int high = int(rows);
    int side = int(cols);
    /* Single steps only. Relaxing against a run of `n` of them at once, with
     * `n` times the weight, crosses an empty frame in far fewer rounds -- but
     * `n * w` and `w` added `n` times are not the same float, so the last bit
     * keeps moving and the rounds never settle. */
    float straight = as_type<float>(straight_bits);
    float diagonal = as_type<float>(diagonal_bits);
    float knight = as_type<float>(knight_bits);

    float best = here;
    best = dt_reach(dist, high, side, y, x - 1, straight, best);
    best = dt_reach(dist, high, side, y, x + 1, straight, best);
    best = dt_reach(dist, high, side, y - 1, x, straight, best);
    best = dt_reach(dist, high, side, y + 1, x, straight, best);
    best = dt_reach(dist, high, side, y - 1, x - 1, diagonal, best);
    best = dt_reach(dist, high, side, y - 1, x + 1, diagonal, best);
    best = dt_reach(dist, high, side, y + 1, x - 1, diagonal, best);
    best = dt_reach(dist, high, side, y + 1, x + 1, diagonal, best);
    if (wide != 0u) {
        best = dt_reach(dist, high, side, y - 2, x - 1, knight, best);
        best = dt_reach(dist, high, side, y - 2, x + 1, knight, best);
        best = dt_reach(dist, high, side, y - 1, x - 2, knight, best);
        best = dt_reach(dist, high, side, y - 1, x + 2, knight, best);
        best = dt_reach(dist, high, side, y + 2, x - 1, knight, best);
        best = dt_reach(dist, high, side, y + 2, x + 1, knight, best);
        best = dt_reach(dist, high, side, y + 1, x - 2, knight, best);
        best = dt_reach(dist, high, side, y + 1, x + 2, knight, best);
    }
    next[id] = best;
    if (best < here) changed[0] = float(round);
}

kernel void dt_write(device const float* dist [[buffer(0)]],
                     device float* out [[buffer(1)]],
                     constant uint& count [[buffer(2)]],
                     constant uint& cols [[buffer(3)]],
                     constant uint& d_off [[buffer(4)]],
                     constant uint& d_step [[buffer(5)]],
                     uint id [[thread_position_in_grid]]) {
    if (id >= count) return;
    uint y = id / cols;
    uint x = id - y * cols;
    out[d_off + y * d_step + x] = dist[id];
}

/* The running sum along each row, one threadgroup to a row.
 *
 * A prefix sum is a dependent chain, so the trick is to break it into pieces
 * that are not: each simdgroup sums its own lane run, the eight of them are
 * stitched together in threadgroup memory, and a carry walks from one block
 * of 256 to the next. The host loop this replaces walked all two million
 * pixels one at a time and cost twenty-four milliseconds at 1080p. */
kernel void integral_rows(device const float* src [[buffer(0)]],
                          device float* dst [[buffer(1)]],
                          constant uint& rows [[buffer(2)]],
                          constant uint& cols [[buffer(3)]],
                          constant uint& cn [[buffer(4)]],
                          constant uint& s_off [[buffer(5)]],
                          constant uint& s_step [[buffer(6)]],
                          constant uint& d_off [[buffer(7)]],
                          constant uint& d_step [[buffer(8)]],
                          uint gid [[threadgroup_position_in_grid]],
                          uint lid [[thread_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint warp [[simdgroup_index_in_threadgroup]]) {
    const uint GROUP = 256u;
    uint y = gid / cn;
    uint channel = gid - y * cn;
    if (y >= rows) return;
    threadgroup float warp_total[32];
    threadgroup float carry;
    if (lid == 0u) carry = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint base = 0u; base < cols; base += GROUP) {
        uint at = base + lid;
        float value = at < cols ? src[s_off + y * s_step + at * cn + channel] : 0.0f;
        float run = simd_prefix_inclusive_sum(value);
        if (lid < 32u) warp_total[lid] = 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 31u) warp_total[warp] = run;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float before = 0.0f;
        for (uint w = 0u; w < warp; ++w) before += warp_total[w];
        if (at < cols) {
            dst[d_off + (y + 1u) * d_step + (at + 1u) * cn + channel] = carry + before + run;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lid == 0u) {
            float whole = 0.0f;
            for (uint w = 0u; w < 8u; ++w) whole += warp_total[w];
            carry += whole;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* And then down the columns, a thread apiece.
 *
 * Serial down the column and parallel across them, which is the way round
 * that reads whole rows at a time: neighbouring threads want neighbouring
 * addresses at every step. */
kernel void integral_cols(device float* dst [[buffer(0)]],
                          constant uint& rows [[buffer(1)]],
                          constant uint& cols [[buffer(2)]],
                          constant uint& cn [[buffer(3)]],
                          constant uint& d_off [[buffer(4)]],
                          constant uint& d_step [[buffer(5)]],
                          uint id [[thread_position_in_grid]]) {
    uint wide = (cols + 1u) * cn;
    if (id >= wide) return;
    uint x = id / cn;
    uint channel = id - x * cn;
    float running = 0.0f;
    for (uint y = 1u; y <= rows; ++y) {
        uint at = d_off + y * d_step + x * cn + channel;
        running += dst[at];
        dst[at] = running;
    }
}

/* The numbering on the device, so the labels never wait on the host.
 *
 * A component's number is how many components were first met before it. Each
 * root sets one bit at the scan position where its component was first met,
 * and its number is how many bits are set before that one: a count of bits in
 * each group of positions, one group to turn those counts into where each
 * group starts, and every root adding up the bits ahead of it in its own
 * group. The host used to read the roots back, sort them by where they were
 * first seen and upload the order, which split the work into two command
 * buffers with a round trip and a sort between them.
 *
 * Bits rather than a word per position: a frame's worth is a thirty-second of
 * the size, so clearing, counting and scanning it is small, and only roots
 * write it. Positions run over whole 2x2 blocks for eight-connectivity, so an
 * odd side leaves positions no pixel owns; their bits stay clear. Held to
 * `CC_RANK_GROUP` on the host. */
#define CC_RANK_GROUP 256u
#define CC_RANK_WORDS 8u
#define CC_RANK_WARPS 8u

kernel void cc_mark(device const uint* labels [[buffer(0)]],
                    device const uint* first [[buffer(1)]],
                    device atomic_uint* bits [[buffer(2)]],
                    constant uint& count [[buffer(3)]],
                    uint id [[thread_position_in_grid]]) {
    if (id >= count) return;
    if (labels[id] != id + 1u) return;
    uint at = first[id];
    atomic_fetch_or_explicit(&bits[at >> 5], 1u << (at & 31u), memory_order_relaxed);
}

/* Where each group's numbers start: one group of threads, each counting
 * the bits of one group of positions and carrying the running total from
 * block to block. A few thousand groups on a 1080p frame, so a single
 * threadgroup gets through them before a second dispatch would have started. */
kernel void cc_rank_bases(device const uint* bits [[buffer(0)]],
                          device uint* bases [[buffer(1)]],
                          device float* total [[buffer(2)]],
                          constant uint& groups [[buffer(3)]],
                          uint lid [[thread_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint warp [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint lanes[CC_RANK_WARPS];
    threadgroup uint carry;
    if (lid == 0u) carry = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint base = 0u; base < groups; base += CC_RANK_GROUP) {
        uint at = base + lid;
        uint mine = 0u;
        if (at < groups) {
            for (uint w = 0u; w < CC_RANK_WORDS; w++) mine += popcount(bits[at * CC_RANK_WORDS + w]);
        }
        uint before = simd_prefix_exclusive_sum(mine);
        uint whole = simd_sum(mine);
        if (lane == 0u) lanes[warp] = whole;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint ahead = 0u;
        for (uint w = 0u; w < warp; w++) ahead += lanes[w];
        uint block = 0u;
        for (uint w = 0u; w < CC_RANK_WARPS; w++) block += lanes[w];
        if (at < groups) bases[at] = carry + ahead + before;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lid == 0u) carry += block;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0u) total[0] = float(carry);
}

/* Every pixel's label: one more than the number of bits set before the one
 * its component's root set. The pixels of a component all read the same few
 * words, so this costs about what reading a remap table did. */
kernel void cc_number(device const uint* labels [[buffer(0)]],
                      device const uint* first [[buffer(1)]],
                      device const uint* bits [[buffer(2)]],
                      device const uint* bases [[buffer(3)]],
                      device float* dst [[buffer(4)]],
                      constant uint& count [[buffer(5)]],
                      constant uint& cols [[buffer(6)]],
                      constant uint& d_off [[buffer(7)]],
                      constant uint& d_step [[buffer(8)]],
                      uint id [[thread_position_in_grid]]) {
    if (id >= count) return;
    uint y = id / cols;
    uint x = id - y * cols;
    uint mine = labels[id];
    float value = 0.0f;
    if (mine != 0u) {
        uint at = first[mine - 1u];
        uint group = at / CC_RANK_GROUP;
        uint word = at >> 5;
        uint rank = bases[group];
        for (uint w = group * CC_RANK_WORDS; w < word; w++) rank += popcount(bits[w]);
        rank += popcount(bits[word] & ((1u << (at & 31u)) - 1u));
        value = float(rank + 1u);
    }
    dst[d_off + y * d_step + x] = value;
}

kernel void cc_tally(device const uint* value [[buffer(0)]],
                     device float* out [[buffer(1)]],
                     constant uint& count [[buffer(2)]],
                     uint id [[thread_position_in_grid]]) {
    if (id >= count) return;
    out[id] = float(value[id]);
}
"""

var _kernels: dict[str, Kernel] = {}

pub fn kernel_for(entry: str) -> Kernel {
    let existing = _kernels.get(entry, null)
    if existing is not null { return existing }
    let compiled = Kernel.compile(SOURCE, entry)
    _kernels[entry] = compiled
    return compiled
}
