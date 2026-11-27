# Metal compute kernels for the feature detectors, held as one source string.
from std.gpu import Kernel
from ..common import PRELUDE

let SOURCE = PRELUDE + """

/* The circle vote: every edge pixel walks the gradient both ways, dropping a
 * vote at each radius for where a centre could be.
 *
 * Up to twice the picture's width of radii per edge pixel, which on the host is
 * hundreds of millions of steps -- 24.7 seconds for a 640 by 480 frame. Each
 * pixel is independent and the votes are atomic, as in `hough_accumulate`.
 *
 * `mask` records which pixels counted as edges, because the radius estimate
 * later needs to walk exactly those. */
kernel void hough_circle_vote(device const float* gradient_x [[buffer(0)]],
                              device const float* gradient_y [[buffer(1)]],
                              device atomic_uint* accumulator [[buffer(2)]],
                              device float* mask [[buffer(3)]],
                              constant uint& count [[buffer(4)]],
                              constant uint& cols [[buffer(5)]],
                              constant uint& acc_rows [[buffer(6)]],
                              constant uint& acc_cols [[buffer(7)]],
                              constant uint& lower [[buffer(8)]],
                              constant uint& upper [[buffer(9)]],
                              constant uint& dp_bits [[buffer(10)]],
                              constant uint& floor_bits [[buffer(11)]],
                              uint id [[thread_position_in_grid]]) {
    if (id >= count) return;
    mask[id] = 0.0f;
    float gx = gradient_x[id];
    float gy = gradient_y[id];
    float strength = sqrt(gx * gx + gy * gy);
    if (strength < as_type<float>(floor_bits)) return;
    mask[id] = 1.0f;

    float dp = as_type<float>(dp_bits);
    uint y = id / cols;
    uint x = id - y * cols;
    float ux = gx / strength;
    float uy = gy / strength;
    for (uint direction = 0u; direction < 2u; ++direction) {
        float sign = direction == 0u ? 1.0f : -1.0f;
        for (uint radius = lower; radius < upper; ++radius) {
            /* Fused, not `x + u * r`. The host walks these in double and this
             * in single, and the intermediate rounding of a separate multiply
             * and add is enough to drop a vote in the neighbouring cell --
             * which on a marginal threshold loses whole circles. One rounding
             * instead of two puts the two back in step. */
            float cx = fma(sign * ux, float(radius), float(x));
            float cy = fma(sign * uy, float(radius), float(y));
            int ax = int(cx / dp);
            int ay = int(cy / dp);
            if (ax < 0 || ay < 0 || ax >= int(acc_cols) || ay >= int(acc_rows)) break;
            device atomic_uint *cell = &accumulator[uint(ay) * acc_cols + uint(ax)];
            atomic_fetch_add_explicit(cell, 1u, memory_order_relaxed);
        }
    }
}

/* Which radius the edge pixels around one centre agree on.
 *
 * Run once per surviving centre, over the whole picture, skipping what the
 * vote pass did not mark as an edge. On the host this is centres times edges,
 * and with a textured frame that is the larger half of what `hough_circles`
 * costs. */
kernel void hough_radius_vote(device const float* mask [[buffer(0)]],
                              device atomic_uint* votes [[buffer(1)]],
                              constant uint& count [[buffer(2)]],
                              constant uint& cols [[buffer(3)]],
                              constant uint& lower [[buffer(4)]],
                              constant uint& upper [[buffer(5)]],
                              constant uint& cx_bits [[buffer(6)]],
                              constant uint& cy_bits [[buffer(7)]],
                              uint id [[thread_position_in_grid]]) {
    if (id >= count) return;
    if (mask[id] == 0.0f) return;
    float cx = as_type<float>(cx_bits);
    float cy = as_type<float>(cy_bits);
    uint ey = id / cols;
    uint ex = id - ey * cols;
    float gap = sqrt((float(ex) - cx) * (float(ex) - cx) + (float(ey) - cy) * (float(ey) - cy));
    int radius = int(gap + 0.5f);
    if (radius < int(lower) || radius > int(upper)) return;
    atomic_fetch_add_explicit(&votes[uint(radius)], 1u, memory_order_relaxed);
}

/* The Hough vote, a pixel to a thread.
 *
 * Every edge pixel votes for every angle, and the votes land wherever the
 * arithmetic sends them, so the accumulator is shared and the increments are
 * atomic. On the host the same loop is edge pixels times angles in Jaithon: a
 * 400 by 400 edge map took half a second there.
 *
 * The `+ 0.5` and the floor are kept exactly as the host had them; rounding a
 * vote into the neighbouring cell would move a line. */
kernel void hough_accumulate(device const float* src [[buffer(0)]],
                             device atomic_uint* accumulator [[buffer(1)]],
                             device const float* table_cos [[buffer(2)]],
                             device const float* table_sin [[buffer(3)]],
                             constant uint& count [[buffer(4)]],
                             constant uint& cols [[buffer(5)]],
                             constant uint& angles [[buffer(6)]],
                             constant uint& distances [[buffer(7)]],
                             constant uint& width [[buffer(8)]],
                             constant uint& centre [[buffer(9)]],
                             constant uint& src_off [[buffer(10)]],
                             constant uint& src_step [[buffer(11)]],
                             uint id [[thread_position_in_grid]]) {
    if (id >= count) return;
    uint y = id / cols;
    uint x = id - y * cols;
    /* Through the offset and the row gap, so a view of a bigger picture reads
     * its own pixels. Taking the storage as packed is what the host did. */
    if (src[src_off + y * src_step + x] == 0.0f) return;
    for (uint index = 0u; index < angles; ++index) {
        int distance = int(floor(float(x) * table_cos[index] + float(y) * table_sin[index] + 0.5f));
        distance += int(centre);
        if (distance < 0 || distance >= int(distances)) continue;
        device atomic_uint *cell = &accumulator[(index + 1u) * width + uint(distance) + 1u];
        atomic_fetch_add_explicit(cell, 1u, memory_order_relaxed);
    }
}

/* The votes are counted as integers and read back as numbers, and a buffer of
 * one read as the other is a pile of denormals. */
/* Whether a pixel beats its eight neighbours, asked the same way twice: once
 * to count the survivors and once to place them. */
inline bool corner_wins(device const float* response, device const float* mask,
                        uint id, uint rows, uint cols, uint r_off, uint r_step,
                        uint m_off, uint m_step, uint use_mask, float floor_value) {
    if (id >= rows * cols) return false;
    uint y = id / cols;
    uint x = id - y * cols;
    if (y == 0u || x == 0u || y + 1u >= rows || x + 1u >= cols) return false;
    float here = response[r_off + y * r_step + x];
    if (here < floor_value) return false;
    if (use_mask != 0u && mask[m_off + y * m_step + x] == 0.0f) return false;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            if (dy == 0 && dx == 0) continue;
            if (response[r_off + uint(int(y) + dy) * r_step + uint(int(x) + dx)] > here) {
                return false;
            }
        }
    }
    return true;
}

/* How many each threadgroup found. */
/* How many corners fall in each slice of the response range, so the host can
 * raise the floor to about the number of candidates it will actually look at
 * rather than ranking the whole frame.
 *
 * The slices are cut on the float's bit pattern, not on its value. For a
 * positive float the two are ordered the same way, so a slice boundary is
 * still an exact threshold, and the bits crowd towards the small end -- which
 * is where a corner response piles up, so the slices divide the candidates
 * more evenly than equal steps in value would. */
kernel void corner_bucket(device const float* response [[buffer(0)]],
                          device const float* mask [[buffer(1)]],
                          device atomic_uint* counts [[buffer(2)]],
                          constant uint& rows [[buffer(3)]],
                          constant uint& cols [[buffer(4)]],
                          constant uint& r_off [[buffer(5)]],
                          constant uint& r_step [[buffer(6)]],
                          constant uint& m_off [[buffer(7)]],
                          constant uint& m_step [[buffer(8)]],
                          constant uint& use_mask [[buffer(9)]],
                          constant uint& floor_bits [[buffer(10)]],
                          constant uint& slice [[buffer(11)]],
                          constant uint& buckets [[buffer(12)]],
                          uint id [[thread_position_in_grid]]) {
    if (!corner_wins(response, mask, id, rows, cols, r_off, r_step, m_off,
                     m_step, use_mask, as_type<float>(floor_bits))) {
        return;
    }
    uint y = id / cols;
    uint x = id - y * cols;
    uint here = as_type<uint>(response[r_off + y * r_step + x]);
    uint at = (here - floor_bits) / slice;
    if (at >= buckets) at = buckets - 1u;
    atomic_fetch_add_explicit(&counts[at], 1u, memory_order_relaxed);
}

kernel void corner_count(device const float* response [[buffer(0)]],
                         device const float* mask [[buffer(1)]],
                         device uint* tallies [[buffer(2)]],
                         constant uint& rows [[buffer(3)]],
                         constant uint& cols [[buffer(4)]],
                         constant uint& r_off [[buffer(5)]],
                         constant uint& r_step [[buffer(6)]],
                         constant uint& m_off [[buffer(7)]],
                         constant uint& m_step [[buffer(8)]],
                         constant uint& use_mask [[buffer(9)]],
                         constant uint& floor_bits [[buffer(10)]],
                         uint id [[thread_position_in_grid]],
                         uint lid [[thread_index_in_threadgroup]],
                         uint wid [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint warp [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint lanes[32];
    bool wins = corner_wins(response, mask, id, rows, cols, r_off, r_step,
                            m_off, m_step, use_mask, as_type<float>(floor_bits));
    if (lid < 32u) lanes[lid] = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint total = simd_sum(wins ? 1u : 0u);
    if (lane == 0u) lanes[warp] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid != 0u) return;
    uint sum = 0u;
    for (uint j = 0u; j < 32u; j++) sum += lanes[j];
    tallies[wid] = sum;
}

/* Where each threadgroup's finds begin, which is everything the groups
 * before it found. One thread walks the list, because there are a few
 * thousand of them and the walk is over before a second dispatch would have
 * started. */
/* Where each group's corners start, which is the running total of the groups
 * before it.
 *
 * One thread walking the tallies is 8000-odd dependent reads on a 1080p
 * frame, each waiting on device memory, and measured about as long as the
 * whole rest of the search. A threadgroup reads them 256 at a time instead
 * and carries the running total from block to block. */
/* Held to `CORNER_GROUP` on the host, which is what the scan is dispatched
 * with. */
#define CORNER_SCAN_GROUP 256u
#define CORNER_SCAN_WARPS 8u

kernel void corner_scan(device const uint* tallies [[buffer(0)]],
                        device uint* bases [[buffer(1)]],
                        device float* total [[buffer(2)]],
                        constant uint& groups [[buffer(3)]],
                        uint lid [[thread_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint warp [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint lanes[32];
    threadgroup uint carry;
    if (lid == 0u) carry = 0u;
    if (lid < 32u) lanes[lid] = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint base = 0u; base < groups; base += CORNER_SCAN_GROUP) {
        uint at = base + lid;
        uint mine = at < groups ? tallies[at] : 0u;
        uint before = simd_prefix_exclusive_sum(mine);
        uint whole = simd_sum(mine);
        if (lane == 0u) lanes[warp] = whole;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint ahead = 0u;
        for (uint w = 0u; w < warp; w++) ahead += lanes[w];
        uint block = 0u;
        for (uint w = 0u; w < CORNER_SCAN_WARPS; w++) block += lanes[w];
        if (at < groups) bases[at] = carry + ahead + before;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (lid == 0u) carry += block;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0u) total[0] = float(carry);
}

/* The finds written where they belong: group by group, and inside a group in
 * the order the pixels come.
 *
 * An atomic counter would be shorter but hands them back in whatever order
 * the threads reached it, and the sort that follows is stable -- so the same
 * frame would answer differently twice, and equal-strength corners would be
 * separated on a coin toss rather than by which came first. */
kernel void corner_emit(device const float* response [[buffer(0)]],
                        device const float* mask [[buffer(1)]],
                        device const uint* bases [[buffer(2)]],
                        device float* spots [[buffer(3)]],
                        device float* scores [[buffer(4)]],
                        constant uint& rows [[buffer(5)]],
                        constant uint& cols [[buffer(6)]],
                        constant uint& r_off [[buffer(7)]],
                        constant uint& r_step [[buffer(8)]],
                        constant uint& m_off [[buffer(9)]],
                        constant uint& m_step [[buffer(10)]],
                        constant uint& use_mask [[buffer(11)]],
                        constant uint& floor_bits [[buffer(12)]],
                        constant uint& limit [[buffer(13)]],
                        uint id [[thread_position_in_grid]],
                        uint lid [[thread_index_in_threadgroup]],
                        uint wid [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint warp [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint lanes[32];
    threadgroup uint warp_base[32];
    bool wins = corner_wins(response, mask, id, rows, cols, r_off, r_step,
                            m_off, m_step, use_mask, as_type<float>(floor_bits));
    uint rank = simd_prefix_exclusive_sum(wins ? 1u : 0u);
    uint total = simd_sum(wins ? 1u : 0u);
    if (lid < 32u) lanes[lid] = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) lanes[warp] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0u) {
        uint running = 0u;
        for (uint j = 0u; j < 32u; j++) {
            warp_base[j] = running;
            running += lanes[j];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!wins) return;
    uint slot = bases[wid] + warp_base[warp] + rank;
    if (slot >= limit) return;
    uint y = id / cols;
    uint x = id - y * cols;
    spots[slot * 2u] = float(x);
    spots[slot * 2u + 1u] = float(y);
    scores[slot] = response[r_off + y * r_step + x];
}

/* The strongest response anywhere, and how many corners above zero fall in
 * each slice of the float bit pattern, in one pass -- so the host learns the
 * floor and where to cut from a single read back instead of a reduction and
 * then a count against it.
 *
 * A slice is the top sixteen bits of a positive float: 128 to an octave, the
 * same grain as the thousand slices the count used between floor and peak.
 * The strongest is kept as an order-preserving key, which for a positive
 * float is its bits with the sign bit set and for a negative one the
 * complement, so an unsigned maximum is the float maximum. A NaN is skipped,
 * as the reduction it replaces skips it, and the tests are on the bits because
 * fast math may fold a float comparison with a NaN either way. */
kernel void corner_survey(device const float* response [[buffer(0)]],
                          device const float* mask [[buffer(1)]],
                          device atomic_uint* top [[buffer(2)]],
                          device atomic_uint* counts [[buffer(3)]],
                          constant uint& rows [[buffer(4)]],
                          constant uint& cols [[buffer(5)]],
                          constant uint& r_off [[buffer(6)]],
                          constant uint& r_step [[buffer(7)]],
                          constant uint& m_off [[buffer(8)]],
                          constant uint& m_step [[buffer(9)]],
                          constant uint& use_mask [[buffer(10)]],
                          uint id [[thread_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
    uint key = 0u;
    if (id < rows * cols) {
        uint y = id / cols;
        uint x = id - y * cols;
        uint bits = as_type<uint>(response[r_off + y * r_step + x]);
        if ((bits & 0x7FFFFFFFu) <= 0x7F800000u) {
            key = (bits & 0x80000000u) != 0u ? ~bits : (bits | 0x80000000u);
        }
    }
    uint best = simd_max(key);
    if (lane == 0u) atomic_fetch_max_explicit(top, best, memory_order_relaxed);
    if (!corner_wins(response, mask, id, rows, cols, r_off, r_step, m_off,
                     m_step, use_mask, 0.0f)) {
        return;
    }
    uint y = id / cols;
    uint x = id - y * cols;
    /* Only a positive response is counted: zero, a negative and a NaN of
     * either sign all fall outside 1 to 0x7F800000, which keeps the slice
     * inside the 32768 counts. */
    uint here = as_type<uint>(response[r_off + y * r_step + x]);
    if (here - 1u >= 0x7F800000u) return;
    atomic_fetch_add_explicit(&counts[here >> 16], 1u, memory_order_relaxed);
}

/* The survey's counts as floats, and its strongest decoded, at the end. A key
 * no pixel raised -- an empty frame, or one of NaNs -- reads as zero, which
 * is no corner at all. */
kernel void corner_survey_read(device const uint* top [[buffer(0)]],
                               device const uint* counts [[buffer(1)]],
                               device float* out [[buffer(2)]],
                               constant uint& slices [[buffer(3)]],
                               uint id [[thread_position_in_grid]]) {
    if (id < slices) {
        out[id] = float(counts[id]);
        return;
    }
    if (id != slices) return;
    uint key = top[0];
    uint bits = key == 0u ? 0u : (key & 0x80000000u) != 0u ? (key & 0x7FFFFFFFu) : ~key;
    out[slices] = as_type<float>(bits);
}

kernel void hough_collect(device const uint* votes [[buffer(0)]],
                          device float* out [[buffer(1)]],
                          constant uint& count [[buffer(2)]],
                          uint id [[thread_position_in_grid]]) {
    if (id >= count) return;
    out[id] = float(votes[id]);
}
/* Every template-matching method is one of six reductions over the same three
 * sums, so one kernel computes all three and the choice is made at the end. */
kernel void feature_match(device const float* image [[buffer(0)]],
                          device const float* templ [[buffer(1)]],
                          device float* dst [[buffer(2)]],
                          device const float* t_stats [[buffer(3)]],
                          constant uint& count [[buffer(4)]],
                          constant uint& out_cols [[buffer(5)]],
                          constant uint& cn [[buffer(6)]],
                          constant uint& img_off [[buffer(7)]],
                          constant uint& img_step [[buffer(8)]],
                          constant uint& t_rows [[buffer(9)]],
                          constant uint& t_cols [[buffer(10)]],
                          constant uint& t_off [[buffer(11)]],
                          constant uint& t_step [[buffer(12)]],
                          constant uint& dst_off [[buffer(13)]],
                          constant uint& dst_step [[buffer(14)]],
                          constant uint& method [[buffer(15)]],
                          uint id [[thread_position_in_grid]]) {
    if (id >= count) return;
    uint oy = id / out_cols;
    uint ox = id - oy * out_cols;

    /* `t_stats` holds one sum per channel, then the template's total sum of
     * squares, then the norm the two centred methods divide by. Keeping the
     * per-channel sums apart is what makes a colour template's mean come out
     * the way OpenCV computes it: one mean per channel, not one overall. */
    float cross = 0.0f;
    float squared = 0.0f;
    float window_energy = 0.0f;
    float window[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint ty = 0; ty < t_rows; ++ty) {
        for (uint tx = 0; tx < t_cols; ++tx) {
            for (uint c = 0; c < cn; ++c) {
                float a = image[img_off + (oy + ty) * img_step + (ox + tx) * cn + c];
                float b = templ[t_off + ty * t_step + tx * cn + c];
                cross += a * b;
                window_energy += a * a;
                window[c] += a;
                float gap = a - b;
                squared += gap * gap;
            }
        }
    }

    float area = float(t_rows * t_cols);
    float t_energy = t_stats[4];
    float t_norm = t_stats[5];

    float result = 0.0f;
    if (method == 0u) {
        result = squared;
    } else if (method == 1u) {
        float below = sqrt(t_energy * window_energy);
        result = below > 0.0f ? squared / below : 0.0f;
    } else if (method == 2u) {
        result = cross;
    } else if (method == 3u) {
        float below = sqrt(t_energy * window_energy);
        result = below > 0.0f ? cross / below : 0.0f;
    } else {
        float centred = cross;
        float window_squares = 0.0f;
        for (uint c = 0; c < cn; ++c) {
            centred -= t_stats[c] / area * window[c];
            window_squares += window[c] * window[c];
        }
        if (method == 4u) {
            result = centred;
        } else {
            float spread = window_energy - window_squares / area;
            if (spread < 0.0f) spread = 0.0f;
            float below = sqrt(spread) * t_norm;
            result = below > 0.0f ? centred / below : 0.0f;
        }
    }
    dst[dst_off + oy * dst_step + ox] = result;
}

/* The three entries of the structure tensor, before they are summed over a
 * window: dx*dx, dx*dy, dy*dy. */
kernel void feature_covariance(device const float* dx [[buffer(0)]],
                               device const float* dy [[buffer(1)]],
                               device float* dst [[buffer(2)]],
                               constant uint& count [[buffer(3)]],
                               constant uint& cols [[buffer(4)]],
                               constant uint& dx_off [[buffer(5)]],
                               constant uint& dx_step [[buffer(6)]],
                               constant uint& dy_off [[buffer(7)]],
                               constant uint& dy_step [[buffer(8)]],
                               constant uint& dst_off [[buffer(9)]],
                               constant uint& dst_step [[buffer(10)]],
                               uint id [[thread_position_in_grid]]) {
    if (id >= count) return;
    uint y = id / cols;
    uint x = id - y * cols;
    float gx = dx[dx_off + y * dx_step + x];
    float gy = dy[dy_off + y * dy_step + x];
    uint base = dst_off + y * dst_step + x * 3u;
    dst[base] = gx * gx;
    dst[base + 1] = gx * gy;
    dst[base + 2] = gy * gy;
}

kernel void feature_harris(device const float* cov [[buffer(0)]],
                           device float* dst [[buffer(1)]],
                           constant uint& count [[buffer(2)]],
                           constant uint& cols [[buffer(3)]],
                           constant uint& cov_off [[buffer(4)]],
                           constant uint& cov_step [[buffer(5)]],
                           constant uint& dst_off [[buffer(6)]],
                           constant uint& dst_step [[buffer(7)]],
                           constant uint& k_bits [[buffer(8)]],
                           uint id [[thread_position_in_grid]]) {
    if (id >= count) return;
    uint y = id / cols;
    uint x = id - y * cols;
    uint base = cov_off + y * cov_step + x * 3u;
    float a = cov[base];
    float b = cov[base + 1];
    float c = cov[base + 2];
    float k = as_type<float>(k_bits);
    dst[dst_off + y * dst_step + x] = a * c - b * b - k * (a + c) * (a + c);
}

kernel void feature_min_eigen(device const float* cov [[buffer(0)]],
                              device float* dst [[buffer(1)]],
                              constant uint& count [[buffer(2)]],
                              constant uint& cols [[buffer(3)]],
                              constant uint& cov_off [[buffer(4)]],
                              constant uint& cov_step [[buffer(5)]],
                              constant uint& dst_off [[buffer(6)]],
                              constant uint& dst_step [[buffer(7)]],
                              uint id [[thread_position_in_grid]]) {
    if (id >= count) return;
    uint y = id / cols;
    uint x = id - y * cols;
    uint base = cov_off + y * cov_step + x * 3u;
    float a = cov[base] * 0.5f;
    float b = cov[base + 1];
    float c = cov[base + 2] * 0.5f;
    dst[dst_off + y * dst_step + x] = (a + c) - sqrt((a - c) * (a - c) + b * b);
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
