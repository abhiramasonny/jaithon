from std.gpu import Kernel
from ..base import cached_kernel

let SOURCE = """#include <metal_stdlib>
using namespace metal;

constexpr constant uint GROUP = 256u;

/* The widest histogram the split scan can hold in a threadgroup. Kept equal to
 * `MAX_BINS` on the host, which is where a caller's `n_bins` is checked. */
constexpr constant uint SCAN_WIDTH = 256u;

/* The identity of a maximum over gains. Not `-INFINITY`: see `sh_feature_best`
 * for why an infinity cannot be compared against in these shaders. */
constexpr constant float WORST = -3.4028235e38f;

/* `base.jai`'s two helpers again, because a Metal library is compiled per
 * source string and nothing crosses between them. The NaN test reads the bits
 * rather than writing `v != v`, which the default compile options fold to
 * false; the mixer is splitmix64, whose avalanche makes neighbouring thread
 * ids give uncorrelated draws. */
static inline bool not_a_number(float v) {
    uint bits = as_type<uint>(v);
    return (bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u;
}

static inline float splitmix(uint a, uint b) {
    ulong state = ((ulong)a + 1ul) * 0x9E3779B97F4A7C15ul + (ulong)b * 0xBF58476D1CE4E5B9ul;
    state ^= state >> 30; state *= 0xBF58476D1CE4E5B9ul;
    state ^= state >> 27; state *= 0x94D049BB133111EBul;
    state ^= state >> 31;
    return (float((state >> 40) & 0xFFFFFFul) + 1.0f) * (1.0f / 16777217.0f);
}

/* The largest of a threadgroup's candidates and where it came from, ties to
 * the lowest slot, which is what every argmax in the package promises. */
static inline void group_argmax(threadgroup float *best, threadgroup uint *at, uint lid) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint step = GROUP >> 1; step > 0u; step >>= 1) {
        if (lid < step) {
            float other = best[lid + step];
            uint other_at = at[lid + step];
            if (other > best[lid] || (other == best[lid] && other_at < at[lid])) {
                best[lid] = other;
                at[lid] = other_at;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

static inline float group_total(
    float value,
    threadgroup float *lanes,
    uint lid,
    uint lane,
    uint warp
) {
    if (lid < 32u) lanes[lid] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    value = simd_sum(value);
    if (lane == 0u) lanes[warp] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint j = 0u; j < 32u; j++) total += lanes[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

kernel void sh_copy(device const float* src [[buffer(0)]],
                    device float* dst [[buffer(1)]],
                    constant uint& count [[buffer(2)]],
                    uint id [[thread_position_in_grid]]) {
    if (id < count) dst[id] = src[id];
}

/* Equally spaced cuts between a column's extremes.
 *
 * A constant column has every cut on top of the only value it holds, and
 * because `sh_bin_codes` counts the cuts strictly below a value, every sample
 * then lands in bin 0 and the histogram over that feature offers no split.
 * That is the right answer for a feature that carries nothing. */
kernel void sh_uniform_edges(device const float* low [[buffer(0)]],
                             device const float* high [[buffer(1)]],
                             device float* edges [[buffer(2)]],
                             constant uint& width [[buffer(3)]],
                             constant uint& cuts [[buffer(4)]],
                             uint id [[thread_position_in_grid]]) {
    if (id >= width * cuts) return;
    uint feature = id / cuts;
    uint cut = id - feature * cuts;
    float span = high[feature] - low[feature];
    edges[id] = low[feature] + span * float(cut + 1u) / float(cuts + 1u);
}

/* Which bin each element falls in, by a binary search over its feature's cuts.
 *
 * A search and not a walk: the cuts run to a couple of hundred and this is the
 * one kernel in the binning path that touches every element, so eight steps
 * against two hundred and fifty-six is a pass over the matrix against thirty.
 * A value on a cut goes to the bin below it -- the edges read as `(cut[b-1],
 * cut[b]]` -- and a NaN gets code -1, which every consumer here skips, so a
 * histogram can be built over a column an imputer has not reached yet. */
kernel void sh_bin_codes(device const float* x [[buffer(0)]],
                         device const float* edges [[buffer(1)]],
                         device float* codes [[buffer(2)]],
                         constant uint& count [[buffer(3)]],
                         constant uint& width [[buffer(4)]],
                         constant uint& cuts [[buffer(5)]],
                         uint id [[thread_position_in_grid]]) {
    if (id >= count) return;
    float value = x[id];
    if (not_a_number(value)) { codes[id] = -1.0f; return; }
    device const float* row = edges + (id % width) * cuts;
    uint lo = 0u;
    uint hi = cuts;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1;
        if (row[mid] < value) lo = mid + 1u; else hi = mid;
    }
    codes[id] = float(lo);
}

/* A representative value for every bin.
 *
 * The interior bins take the midpoint of the two cuts that bound them. The
 * outer two are open and have no midpoint, so they mirror the width of the bin
 * beside them; with a single cut there is no neighbouring width to mirror and
 * the half-unit is arbitrary, chosen only to keep the centres ordered. An
 * inverse transform that needs better than that should keep the column's
 * extremes, which this does not see. */
kernel void sh_bin_centres(device const float* edges [[buffer(0)]],
                           device float* centres [[buffer(1)]],
                           constant uint& width [[buffer(2)]],
                           constant uint& cuts [[buffer(3)]],
                           uint id [[thread_position_in_grid]]) {
    uint bins = cuts + 1u;
    if (id >= width * bins) return;
    uint feature = id / bins;
    uint bin = id - feature * bins;
    device const float* row = edges + feature * cuts;
    if (bin == 0u) {
        float step = cuts > 1u ? row[1] - row[0] : 1.0f;
        centres[id] = row[0] - 0.5f * step;
    } else if (bin == cuts) {
        float step = cuts > 1u ? row[cuts - 1u] - row[cuts - 2u] : 1.0f;
        centres[id] = row[cuts - 1u] + 0.5f * step;
    } else {
        centres[id] = 0.5f * (row[bin - 1u] + row[bin]);
    }
}

/* One Lloyd pass of the one-dimensional k-means behind `BIN_KMEANS`.
 *
 * Assignment and accumulation share a dispatch: which centre an element is
 * nearest is that thread's own business, and writing the answer out only to
 * read it back in the next kernel costs a whole extra pass over the matrix.
 * The atomics contend over `bins * width` slots -- a few hundred -- which is
 * the trade `base_scatter_add_rows` already takes, paid twenty times per fit
 * rather than once. */
kernel void sh_kmeans_totals(device const float* x [[buffer(0)]],
                             device const float* centres [[buffer(1)]],
                             device float* sums [[buffer(2)]],
                             device float* counts [[buffer(3)]],
                             constant uint& count [[buffer(4)]],
                             constant uint& width [[buffer(5)]],
                             constant uint& bins [[buffer(6)]],
                             uint id [[thread_position_in_grid]]) {
    if (id >= count) return;
    float value = x[id];
    if (not_a_number(value)) return;
    uint feature = id % width;
    uint pick = 0u;
    float best = INFINITY;
    for (uint bin = 0u; bin < bins; ++bin) {
        float gap = fabs(value - centres[bin * width + feature]);
        if (gap < best) { best = gap; pick = bin; }
    }
    uint slot = pick * width + feature;
    atomic_fetch_add_explicit((device atomic<float>*)(sums + slot), value, memory_order_relaxed);
    atomic_fetch_add_explicit((device atomic<float>*)(counts + slot), 1.0f, memory_order_relaxed);
}

/* An empty cluster keeps the centre it had rather than collapsing to zero,
 * which would drag it across the column and reorder that feature's bins. */
kernel void sh_kmeans_update(device const float* sums [[buffer(0)]],
                             device const float* counts [[buffer(1)]],
                             device float* centres [[buffer(2)]],
                             constant uint& slots [[buffer(3)]],
                             uint id [[thread_position_in_grid]]) {
    if (id >= slots) return;
    float seen = counts[id];
    if (seen > 0.0f) centres[id] = sums[id] / seen;
}

kernel void sh_kmeans_edges(device const float* centres [[buffer(0)]],
                            device float* edges [[buffer(1)]],
                            constant uint& width [[buffer(2)]],
                            constant uint& cuts [[buffer(3)]],
                            uint id [[thread_position_in_grid]]) {
    if (id >= width * cuts) return;
    uint feature = id / cuts;
    uint cut = id - feature * cuts;
    edges[id] = 0.5f * (centres[cut * width + feature] + centres[(cut + 1u) * width + feature]);
}

/* Every statistic totalled per feature and bin, with device atomics.
 *
 * The one kernel that reads the samples during a split search: after it,
 * choosing a split is arithmetic over `n_features * n_bins` numbers and never
 * touches a row again. One thread per `(sample, feature)` pair, because the
 * pair is what decides a slot and a thread per statistic would multiply the
 * code reads for nothing.
 *
 * The count goes in behind the caller's columns. Left to the caller as a
 * column of ones, a criterion needing counts would silently read a class total
 * the first time somebody forgot; one more atomic per pair is cheaper.
 *
 * Additions land in an order nothing fixes and float addition is not
 * associative, so a total's last bits move between runs on the same data --
 * the trade `base_scatter_add_rows` documents. */
kernel void sh_histogram(device const float* codes [[buffer(0)]],
                         device const float* stats [[buffer(1)]],
                         device const float* picks [[buffer(2)]],
                         device float* out [[buffer(3)]],
                         constant uint& draws [[buffer(4)]],
                         constant uint& rows [[buffer(5)]],
                         constant uint& width [[buffer(6)]],
                         constant uint& n_stats [[buffer(7)]],
                         constant uint& bins [[buffer(8)]],
                         constant uint& subset [[buffer(9)]],
                         uint id [[thread_position_in_grid]]) {
    if (id >= draws * width) return;
    uint draw = id / width;
    uint feature = id - draw * width;
    uint row = draw;
    if (subset != 0u) {
        float asked = picks[draw];
        if (not_a_number(asked) || asked < 0.0f) return;
        row = uint(asked + 0.5f);
        if (row >= rows) return;
    }
    float code = codes[row * width + feature];
    if (not_a_number(code) || code < 0.0f) return;
    uint bin = uint(code + 0.5f);
    if (bin >= bins) return;
    uint planes = n_stats + 1u;
    device float* slot = out + (feature * bins + bin) * planes;
    for (uint s = 0u; s < n_stats; ++s) {
        atomic_fetch_add_explicit(
            (device atomic<float>*)(slot + s),
            stats[row * n_stats + s],
            memory_order_relaxed
        );
    }
    atomic_fetch_add_explicit(
        (device atomic<float>*)(slot + n_stats),
        1.0f,
        memory_order_relaxed
    );
}

/* Running totals up each feature's bins: a threadgroup per `(feature, plane)`,
 * a thread per bin.
 *
 * A split at bin `b` sends bins `0..b` left, so the gain needs the prefix, and
 * one plane's prefix is a scan of at most `SCAN_WIDTH` numbers -- small enough
 * to stay in threadgroup memory throughout. Hillis-Steele over a pair of
 * scratch rows: eight barriered steps against the `n_bins` serial additions a
 * thread-per-bin version would do. Threads past the real bin count carry
 * zero. */
kernel void sh_prefix_bins(device const float* hist [[buffer(0)]],
                           device float* left [[buffer(1)]],
                           constant uint& width [[buffer(2)]],
                           constant uint& bins [[buffer(3)]],
                           constant uint& planes [[buffer(4)]],
                           uint slot [[threadgroup_position_in_grid]],
                           uint lid [[thread_index_in_threadgroup]]) {
    threadgroup float scratch[2][SCAN_WIDTH];
    if (slot >= width * planes) return;
    uint feature = slot / planes;
    uint plane = slot - feature * planes;
    uint at = (feature * bins + lid) * planes + plane;
    scratch[0][lid] = lid < bins ? hist[at] : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint src = 0u;
    for (uint step = 1u; step < SCAN_WIDTH; step <<= 1) {
        float carried = lid >= step ? scratch[src][lid - step] : 0.0f;
        scratch[1u - src][lid] = scratch[src][lid] + carried;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        src = 1u - src;
    }
    if (lid < bins) left[at] = scratch[src][lid];
}

/* What each candidate split is worth, one thread per `(feature, bin)`.
 *
 * Every criterion is `cost(parent) - cost(left) - cost(right)`, and the
 * parent's cost is the same for every bin of a feature, so a positive gain
 * always means a better partition. Gini and the squared error drop to sums of
 * squares over the totals, exact and needing no impurity of their own.
 *
 * Everything a rule refuses -- a masked feature, an undersized child, too
 * little hessian, too little gain -- leaves `-inf` rather than a flag beside a
 * number, so `best_split` is a maximum and nothing re-applies the rule. */
kernel void sh_split_gains(device const float* left [[buffer(0)]],
                           device const float* mask [[buffer(1)]],
                           device const float* limits [[buffer(2)]],
                           device float* gains [[buffer(3)]],
                           constant uint& width [[buffer(4)]],
                           constant uint& bins [[buffer(5)]],
                           constant uint& planes [[buffer(6)]],
                           constant uint& criterion [[buffer(7)]],
                           constant uint& min_leaf [[buffer(8)]],
                           constant uint& masked [[buffer(9)]],
                           uint id [[thread_position_in_grid]]) {
    if (id >= width * bins) return;
    uint feature = id / bins;
    uint bin = id - feature * bins;
    gains[id] = -INFINITY;
    if (masked != 0u && mask[feature] == 0.0f) return;
    /* The last bin puts every sample on the left, so it is not a split. */
    if (bin + 1u >= bins) return;
    uint n_stats = planes - 1u;
    device const float* here = left + (feature * bins + bin) * planes;
    device const float* whole = left + (feature * bins + bins - 1u) * planes;
    float count_l = here[n_stats];
    float count_all = whole[n_stats];
    float count_r = count_all - count_l;
    /* Both children have to hold something before anything is divided by their
     * counts, whatever `min_samples_leaf` was set to. */
    if (count_l <= 0.0f || count_r <= 0.0f) return;
    if (count_l < float(min_leaf) || count_r < float(min_leaf)) return;
    float min_child = limits[0];
    float l2 = limits[1];
    float min_gain = limits[2];
    float gain = 0.0f;
    if (criterion == 3u) {
        float gl = here[0];
        float hl = here[1];
        float gt = whole[0];
        float ht = whole[1];
        float gr = gt - gl;
        float hr = ht - hl;
        if (hl < min_child || hr < min_child) return;
        if (hl + l2 <= 0.0f || hr + l2 <= 0.0f || ht + l2 <= 0.0f) return;
        gain = 0.5f * (gl * gl / (hl + l2) + gr * gr / (hr + l2) - gt * gt / (ht + l2));
    } else {
        if (count_l < min_child || count_r < min_child) return;
        if (criterion == 2u) {
            float sl = here[0];
            float st = whole[0];
            float sr = st - sl;
            gain = sl * sl / count_l + sr * sr / count_r - st * st / count_all;
        } else {
            for (uint k = 0u; k < n_stats; ++k) {
                float l = here[k];
                float t = whole[k];
                float r = t - l;
                if (criterion == 0u) {
                    gain += l * l / count_l + r * r / count_r - t * t / count_all;
                } else {
                    if (l > 0.0f) gain += l * log(l / count_l);
                    if (r > 0.0f) gain += r * log(r / count_r);
                    if (t > 0.0f) gain -= t * log(t / count_all);
                }
            }
        }
    }
    /* Strictly greater, so a pure node's zero-gain split is refused and a
     * total that came back as a NaN never wins a node. */
    if (not_a_number(gain) || gain <= min_gain) return;
    gains[id] = gain;
}

/* The best bin of each feature, then the best feature, then both packed with
 * the gain so a node costs one read back of three floats.
 *
 * Two stages of its own rather than jaitensor's row reduction, which starts
 * its running maximum at -FLT_MAX and so cannot tell a refused split from a
 * merely bad one: a node whose rule rejected everything came back with a
 * plausible feature index and a gain of -3.4e38.
 *
 * Nothing here compares against an infinity either, for the same reason
 * jaitensor does not. The shaders are compiled with the default options, whose
 * fast math licenses the compiler to assume no operand is infinite, so `WORST`
 * is the identity and a `-inf` the split kernel wrote simply never wins a
 * comparison. An empty pick is carried as an index of -1 instead. */
kernel void sh_feature_best(device const float* gains [[buffer(0)]],
                            device float* value [[buffer(1)]],
                            device float* index [[buffer(2)]],
                            constant uint& width [[buffer(3)]],
                            constant uint& bins [[buffer(4)]],
                            uint feature [[threadgroup_position_in_grid]],
                            uint lid [[thread_index_in_threadgroup]]) {
    threadgroup float best[GROUP];
    threadgroup uint at[GROUP];
    if (feature >= width) return;
    float mine = WORST;
    uint pick = bins;
    for (uint bin = lid; bin < bins; bin += GROUP) {
        float here = gains[feature * bins + bin];
        if (here > mine || (here == mine && bin < pick)) { mine = here; pick = bin; }
    }
    best[lid] = mine;
    at[lid] = pick;
    group_argmax(best, at, lid);
    if (lid != 0u) return;
    value[feature] = best[0];
    index[feature] = at[0] < bins ? float(at[0]) : -1.0f;
}

kernel void sh_overall_best(device const float* value [[buffer(0)]],
                            device const float* index [[buffer(1)]],
                            device float* out [[buffer(2)]],
                            constant uint& width [[buffer(3)]],
                            uint lid [[thread_index_in_threadgroup]]) {
    threadgroup float best[GROUP];
    threadgroup uint at[GROUP];
    float mine = WORST;
    uint pick = width;
    for (uint feature = lid; feature < width; feature += GROUP) {
        if (index[feature] < 0.0f) continue;
        float here = value[feature];
        if (here > mine || (here == mine && feature < pick)) { mine = here; pick = feature; }
    }
    best[lid] = mine;
    at[lid] = pick;
    group_argmax(best, at, lid);
    if (lid != 0u) return;
    bool found = at[0] < width;
    out[0] = found ? float(at[0]) : -1.0f;
    out[1] = found ? index[at[0]] : -1.0f;
    out[2] = best[0];
}

/* One thread walks one sample down to its leaf.
 *
 * A thread per sample and not per level: the descent is a chain of dependent
 * loads no width of threads can shorten, and the samples are what there are
 * millions of. The loop is bounded by the node count rather than written
 * `while (true)` -- arrays built wrong would otherwise hang the command
 * buffer, and a hung GPU takes the process with it. */
kernel void sh_tree_walk(device const float* x [[buffer(0)]],
                         device const float* feature [[buffer(1)]],
                         device const float* threshold [[buffer(2)]],
                         device const float* left [[buffer(3)]],
                         device const float* right [[buffer(4)]],
                         device float* leaf [[buffer(5)]],
                         constant uint& rows [[buffer(6)]],
                         constant uint& width [[buffer(7)]],
                         constant uint& nodes [[buffer(8)]],
                         uint id [[thread_position_in_grid]]) {
    if (id >= rows) return;
    uint node = 0u;
    for (uint depth = 0u; depth < nodes; ++depth) {
        float which = feature[node];
        if (which < 0.0f) break;
        uint column = uint(which + 0.5f);
        if (column >= width) break;
        float value = x[id * width + column];
        float next = value <= threshold[node] ? left[node] : right[node];
        if (next < 0.0f) break;
        uint step = uint(next + 0.5f);
        if (step >= nodes) break;
        node = step;
    }
    leaf[id] = float(node);
}

/* The leaf values a walk landed on, written or accumulated. `accumulate` is
 * what a forest and a booster want: the answer stays on the device across
 * however many trees there are and is never read back between them. */
kernel void sh_tree_emit(device const float* leaf [[buffer(0)]],
                         device const float* value [[buffer(1)]],
                         device const float* weight [[buffer(2)]],
                         device float* out [[buffer(3)]],
                         constant uint& count [[buffer(4)]],
                         constant uint& outputs [[buffer(5)]],
                         constant uint& nodes [[buffer(6)]],
                         constant uint& accumulate [[buffer(7)]],
                         uint id [[thread_position_in_grid]]) {
    if (id >= count) return;
    uint row = id / outputs;
    uint slot = id - row * outputs;
    uint node = uint(max(leaf[row], 0.0f) + 0.5f);
    float held = node < nodes ? value[node * outputs + slot] : 0.0f;
    if (accumulate != 0u) out[id] += weight[0] * held;
    else out[id] = held;
}

kernel void sh_bootstrap(device float* out [[buffer(0)]],
                         constant uint& count [[buffer(1)]],
                         constant uint& rows [[buffer(2)]],
                         constant uint& salt [[buffer(3)]],
                         uint id [[thread_position_in_grid]]) {
    if (id >= count) return;
    out[id] = float(min(uint(splitmix(id, salt) * float(rows)), rows - 1u));
}

/* Exactly `k` features marked, by ranking one key per feature.
 *
 * `width^2` comparisons in a single dispatch. Sorting the keys is less
 * arithmetic but it is a chain of a couple of dozen dispatches, and this runs
 * once per node of a forest -- thousands of times in a fit -- where the chain
 * and not the arithmetic is what shows up. Ties break on the feature index, so
 * the ranks are a permutation and the mask always holds exactly `k` ones. */
kernel void sh_choose_features(device float* mask [[buffer(0)]],
                               constant uint& width [[buffer(1)]],
                               constant uint& k [[buffer(2)]],
                               constant uint& salt [[buffer(3)]],
                               uint id [[thread_position_in_grid]]) {
    if (id >= width) return;
    float mine = splitmix(id, salt);
    uint rank = 0u;
    for (uint other = 0u; other < width; ++other) {
        if (other == id) continue;
        float theirs = splitmix(other, salt);
        if (theirs < mine || (theirs == mine && other < id)) rank += 1u;
    }
    mask[id] = rank < k ? 1.0f : 0.0f;
}

kernel void sh_add_bias(device const float* x [[buffer(0)]],
                        device float* out [[buffer(1)]],
                        constant uint& count [[buffer(2)]],
                        constant uint& width [[buffer(3)]],
                        uint id [[thread_position_in_grid]]) {
    if (id >= count) return;
    uint wide = width + 1u;
    uint row = id / wide;
    uint column = id - row * wide;
    out[id] = column < width ? x[row * width + column] : 1.0f;
}

kernel void sh_add_row_vector(device float* m [[buffer(0)]],
                              device const float* v [[buffer(1)]],
                              constant uint& count [[buffer(2)]],
                              constant uint& width [[buffer(3)]],
                              uint id [[thread_position_in_grid]]) {
    if (id >= count) return;
    m[id] += v[id % width];
}

kernel void sh_soft_threshold(device const float* v [[buffer(0)]],
                              device const float* amount [[buffer(1)]],
                              device float* out [[buffer(2)]],
                              constant uint& count [[buffer(3)]],
                              uint id [[thread_position_in_grid]]) {
    if (id >= count) return;
    float value = v[id];
    float shrunk = fabs(value) - amount[0];
    out[id] = shrunk > 0.0f ? copysign(shrunk, value) : 0.0f;
}

/* One threadgroup per column striding the samples, for the same reason
 * `base_column_reduce` does it: a thread per column leaves a GPU running a
 * whole matrix's work on as many threads as the data has features. */
kernel void sh_column_norms(device const float* x [[buffer(0)]],
                            device float* out [[buffer(1)]],
                            constant uint& rows [[buffer(2)]],
                            constant uint& width [[buffer(3)]],
                            constant uint& squared [[buffer(4)]],
                            uint column [[threadgroup_position_in_grid]],
                            uint lid [[thread_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint warp [[simdgroup_index_in_threadgroup]]) {
    threadgroup float lanes[32];
    if (column >= width) return;
    float running = 0.0f;
    for (uint row = lid; row < rows; row += GROUP) {
        float value = x[row * width + column];
        running += value * value;
    }
    float total = group_total(running, lanes, lid, lane, warp);
    if (lid == 0u) out[column] = squared != 0u ? total : sqrt(total);
}
"""

pub fn shared_kernel(entry: str) -> Kernel { return cached_kernel(SOURCE, entry) }
