from ..array import PRELUDE

pub let SOURCE = PRELUDE + """

/* Philox 4x32-10, bit for bit the Random123 generator: this reproduces all
 * three of its published known-answer vectors, and `test_random.jai` pins the
 * first of them through the uniform kernel so a change here cannot quietly
 * become a different generator.
 *
 * The 128-bit counter carries (index, spare, stream, call) and the key is the
 * 64-bit seed, so two draws differ exactly when one of those words does. The
 * spare word stays zero: a dispatch is capped at 2^31 threads, so one word of
 * index is already more than an array can hold.
 *
 * The round is two 32x32->64 multiplies whose halves are crossed into the
 * other lanes. Written through `ulong` rather than `mulhi` because the same
 * source has to build wherever `std.gpu` builds, and `ulong` is what
 * `fill_uniform` already relies on. */
constant uint NR_M0 = 0xD2511F53u;
constant uint NR_M1 = 0xCD9E8D57u;
constant uint NR_W0 = 0x9E3779B9u;
constant uint NR_W1 = 0xBB67AE85u;

/* Threads' worth of CDF the weighted search stages in threadgroup memory.
 * Every thread of a group bisects the same table, so the overlap is total and
 * a 4 KB tile removes log2(n) device round trips per draw. */
constant uint NR_TILE = 1024u;

/* The two distribution selectors, twins of the Jaithon constants above. */
constant uint NR_UNIFORM = 0u;
constant uint NR_NORMAL = 1u;
constant uint NR_LOGNORMAL = 2u;
constant uint NR_EXPONENTIAL = 3u;
constant uint NR_RAYLEIGH = 4u;
constant uint NR_WEIBULL = 5u;
constant uint NR_PARETO = 6u;
constant uint NR_LOGISTIC = 7u;
constant uint NR_INTEGERS = 9u;

constant uint NR_GAMMA = 0u;
constant uint NR_BETA = 1u;
constant uint NR_CHISQUARE = 2u;
constant uint NR_STUDENT_T = 3u;
constant uint NR_POISSON = 4u;

/* log(k!) minus its Stirling estimate, for k below ten where the asymptotic
 * series has not converged. Both discrete samplers need this and neither MSL
 * nor Metal ships an `lgamma`. */
constant float nr_tail_table[10] = {
    0.08106147f, 0.04134070f, 0.02767793f, 0.02079067f, 0.01664469f,
    0.01387613f, 0.01189671f, 0.01041127f, 0.00925546f, 0.00833056f
};

inline uint4 nr_philox(uint4 ctr, uint2 key) {
    for (uint round = 0u; round < 10u; round++) {
        ulong wide0 = (ulong)NR_M0 * (ulong)ctr.x;
        ulong wide1 = (ulong)NR_M1 * (ulong)ctr.z;
        ctr = uint4(uint(wide1 >> 32) ^ ctr.y ^ key.x,
                    uint(wide1 & 0xFFFFFFFFul),
                    uint(wide0 >> 32) ^ ctr.w ^ key.y,
                    uint(wide0 & 0xFFFFFFFFul));
        key.x += NR_W0;
        key.y += NR_W1;
    }
    return ctr;
}

/* The top 24 bits of a word, which is exactly a float32 mantissa: every
 * representable multiple of 2^-24 in the interval is equally likely and no
 * value repeats twice as often as its neighbour, which is what taking the low
 * bits would do. */
inline float nr_unit(uint word) { return float(word >> 8) * 5.9604645e-8f; }

/* The same draw pushed half a step off both ends, for the transforms that
 * take a logarithm or a reciprocal of it. */
inline float nr_open(uint word) { return (float(word >> 8) + 0.5f) * 5.9604645e-8f; }

inline float4 nr_unit4(uint4 w) {
    return float4(nr_unit(w.x), nr_unit(w.y), nr_unit(w.z), nr_unit(w.w));
}

inline float4 nr_open4(uint4 w) {
    return float4(nr_open(w.x), nr_open(w.y), nr_open(w.z), nr_open(w.w));
}

/* Box-Muller: two words in, two independent normals out. The polar method
 * rejects a fifth of its draws and would put a loop where there is none;
 * a sine and a cosine are cheaper than divergence. */
inline float2 nr_gauss(uint a, uint b) {
    float radius = sqrt(-2.0f * log(nr_open(a)));
    float angle = 6.28318531f * nr_unit(b);
    return float2(radius * cos(angle), radius * sin(angle));
}

inline float4 nr_gauss4(uint4 w) {
    float2 low = nr_gauss(w.x, w.y);
    float2 high = nr_gauss(w.z, w.w);
    return float4(low.x, low.y, high.x, high.y);
}

/* A private stream for one output element, for the samplers whose draw count
 * is not known in advance.
 *
 * The element's coordinates are folded through one Philox call into a key,
 * and the counter then starts at zero. A rejection loop can spend 2^32 blocks
 * without reaching what the next element was given, which a shared counter
 * incremented per element could not promise. */
struct nr_state {
    uint2 key;
    uint4 ctr;
    uint4 buf;
    uint pos;
};

inline nr_state nr_begin(uint2 key, uint stream, uint call, uint index) {
    uint4 folded = nr_philox(uint4(index, stream, call, 0x243F6A88u), key);
    nr_state s;
    s.key = uint2(folded.x, folded.y);
    s.ctr = uint4(0u, folded.z, folded.w, 0u);
    s.buf = uint4(0u, 0u, 0u, 0u);
    s.pos = 4u;
    return s;
}

/* A chain of comparisons and not `s.buf[at]`: a dynamic index into a vector
 * forces the whole block to memory, and this is the innermost call of every
 * rejection loop below. */
inline uint nr_word(thread nr_state& s) {
    if (s.pos >= 4u) {
        s.buf = nr_philox(s.ctr, s.key);
        s.ctr.x += 1u;
        s.pos = 0u;
    }
    uint at = s.pos;
    s.pos = at + 1u;
    if (at == 0u) return s.buf.x;
    if (at == 1u) return s.buf.y;
    if (at == 2u) return s.buf.z;
    return s.buf.w;
}

inline float nr_next_unit(thread nr_state& s) { return nr_unit(nr_word(s)); }

inline float nr_next_open(thread nr_state& s) { return nr_open(nr_word(s)); }

/* One normal costs two words and throws the second of the pair away. Every
 * caller is inside a rejection loop that already dwarfs a Philox block. */
inline float nr_next_normal(thread nr_state& s) {
    uint first = nr_word(s);
    return nr_gauss(first, nr_word(s)).x;
}

inline float nr_tail(float k) {
    if (k < 10.0f) return nr_tail_table[int(clamp(k, 0.0f, 9.0f))];
    float square = (k + 1.0f) * (k + 1.0f);
    return (0.083333333f - (0.0027777778f - 0.00079365079f / square) / square) / (k + 1.0f);
}

/* log(k!) for a whole k >= 0, as the Stirling series in (k+1) plus the table
 * above. Exact to a float32 ulp at k = 0 and k = 1, which the two rejection
 * bounds lean on hardest. */
inline float nr_log_factorial(float k) {
    return (k + 0.5f) * log(k + 1.0f) - (k + 1.0f) + 0.91893853f + nr_tail(k);
}

/* Marsaglia-Tsang. Accepts on the squeeze more than 98% of the time, so the
 * loop is one iteration in the overwhelming majority of threads and the
 * divergence it costs a simdgroup is small.
 *
 * A shape below one has no mode to squeeze against, so it is drawn at
 * shape+1 and pulled back by U^(1/shape) -- Marsaglia's own boost, and the
 * reason there is only one loop here rather than two algorithms.
 *
 * The 128 cap is not a correctness knob: at a 0.98 acceptance rate reaching
 * it has probability around 1e-220. It is there so a shape that arrives as a
 * NaN cannot hang a dispatch. */
inline float nr_gamma(thread nr_state& s, float shape) {
    if (!(shape > 0.0f)) return 0.0f;
    float boost = 1.0f;
    float a = shape;
    if (a < 1.0f) {
        boost = pow(nr_next_open(s), 1.0f / a);
        a += 1.0f;
    }
    float d = a - 0.333333333f;
    float c = 1.0f / sqrt(9.0f * d);
    for (uint tries = 0u; tries < 128u; tries++) {
        float x = nr_next_normal(s);
        float v = 1.0f + c * x;
        if (v <= 0.0f) continue;
        v = v * v * v;
        float u = nr_next_open(s);
        float xx = x * x;
        if (u < 1.0f - 0.0331f * xx * xx) return boost * d * v;
        if (log(u) < 0.5f * xx + d * (1.0f - v + log(v))) return boost * d * v;
    }
    return boost * d;
}

/* Knuth's product of uniforms, which needs rate+1 draws on average. That is
 * why it stops at ten and the transformed rejection takes over. */
inline float nr_poisson_small(thread nr_state& s, float rate) {
    float limit = exp(-rate);
    float product = nr_next_open(s);
    float k = 0.0f;
    while (product > limit && k < 512.0f) {
        product *= nr_next_open(s);
        k += 1.0f;
    }
    return k;
}

/* Hoermann's PTRS. Constant expected work in the rate, which the product
 * above is not, and the crossover is where its setup -- a log, a sqrt and
 * two divides -- stops costing more than the draws it saves. */
inline float nr_poisson_large(thread nr_state& s, float rate) {
    float log_rate = log(rate);
    float b = 0.931f + 2.53f * sqrt(rate);
    float a = -0.059f + 0.02483f * b;
    float inv_alpha = 1.1239f + 1.1328f / (b - 3.4f);
    float v_r = 0.9277f - 3.6224f / (b - 2.0f);
    for (uint tries = 0u; tries < 256u; tries++) {
        float u = nr_next_unit(s) - 0.5f;
        float v = nr_next_open(s);
        float us = 0.5f - fabs(u);
        if (us <= 0.0f) continue;
        float k = floor((2.0f * a / us + b) * u + rate + 0.43f);
        if (us >= 0.07f && v <= v_r) return k;
        if (k < 0.0f) continue;
        if (us < 0.013f && v > us) continue;
        float log_v = log(v * inv_alpha / (a / (us * us) + b));
        if (log_v <= -rate + k * log_rate - nr_log_factorial(k)) return k;
    }
    return floor(rate);
}

inline float nr_poisson(thread nr_state& s, float rate) {
    if (!(rate > 0.0f)) return 0.0f;
    return rate < 10.0f ? nr_poisson_small(s, rate) : nr_poisson_large(s, rate);
}

/* Inversion, walking the pmf up from k = 0. Expected n*p+1 steps, which is
 * why the caller only sends it work below n*p = 10.
 *
 * The series and not `log(1 - p)`: at p below 6e-8, which n*p < 10 reaches
 * for any n past 1.6e8, one minus p rounds to one in float32 and the whole
 * distribution collapses onto zero. MSL ships no `log1p`, so `nr_log1m` is
 * the four-term expansion below a hundredth and the library call above it,
 * where the two agree to better than a float32 ulp. */
inline float nr_log1m(float p) {
    if (p < 0.01f) return -p * (1.0f + p * (0.5f + p * (0.333333333f + 0.25f * p)));
    return log(1.0f - p);
}

inline float nr_binomial_small(thread nr_state& s, float n, float p) {
    float ratio = p / (1.0f - p);
    float term = exp(n * nr_log1m(p));
    float u = nr_next_unit(s);
    float k = 0.0f;
    while (u > term && k < n) {
        u -= term;
        k += 1.0f;
        term *= ratio * (n - k + 1.0f) / k;
    }
    return k;
}

/* Hoermann's BTRS, the binomial twin of PTRS: a scaled Cauchy proposal, a
 * cheap squeeze for the body, and a log-pmf bound built out of Stirling
 * tails for the rest. Constant expected work in n. */
inline float nr_binomial_large(thread nr_state& s, float n, float p) {
    float spq = sqrt(n * p * (1.0f - p));
    float b = 1.15f + 2.53f * spq;
    float a = -0.0873f + 0.0248f * b + 0.01f * p;
    float c = n * p + 0.5f;
    float v_r = 0.92f - 4.2f / b;
    float alpha = (2.83f + 5.1f / b) * spq;
    float ratio = p / (1.0f - p);
    float m = floor((n + 1.0f) * p);
    float anchor = (m + 0.5f) * log((m + 1.0f) / (ratio * (n - m + 1.0f)))
                 + nr_tail(m) + nr_tail(n - m);
    for (uint tries = 0u; tries < 256u; tries++) {
        float u = nr_next_unit(s) - 0.5f;
        float v = nr_next_open(s);
        float us = 0.5f - fabs(u);
        if (us <= 0.0f) continue;
        float k = floor((2.0f * a / us + b) * u + c);
        if (k < 0.0f || k > n) continue;
        if (us >= 0.07f && v <= v_r) return k;
        float log_v = log(v * alpha / (a / (us * us) + b));
        float bound = anchor
                    + (n + 1.0f) * log((n - m + 1.0f) / (n - k + 1.0f))
                    + (k + 0.5f) * log(ratio * (n - k + 1.0f) / (k + 1.0f))
                    - nr_tail(k) - nr_tail(n - k);
        if (log_v <= bound) return k;
    }
    return m;
}

/* Reflected through p -> 1-p so the two samplers only ever see the short
 * tail, which is what keeps BINV's step count bounded and BTRS's proposal
 * centred. */
inline float nr_binomial(thread nr_state& s, float n, float p) {
    if (!(n > 0.0f) || !(p > 0.0f)) return 0.0f;
    if (p >= 1.0f) return n;
    float q = min(p, 1.0f - p);
    float draw = n * q < 10.0f ? nr_binomial_small(s, n, q) : nr_binomial_large(s, n, q);
    return p > 0.5f ? n - draw : draw;
}

/* The closed-form distributions, four samples from one Philox block.
 *
 * Both unit forms are computed for every code. That is four shifts and four
 * multiply-adds spent unconditionally to keep the selector out of the vector
 * path; the alternative is a branch per lane in a kernel that is already
 * bound by the store. */
inline float4 nr_closed(uint4 w, uint dist, uint p0, uint p1) {
    float a = as_type<float>(p0);
    float b = as_type<float>(p1);
    if (dist == NR_INTEGERS) {
        /* Multiply-shift rather than a modulo: the device has no integer
         * divide, and the residual bias is span/2^32, which for any span an
         * exact float32 can name is below one part in 256. */
        int low = as_type<int>(p0);
        ulong span = (ulong)p1;
        return float4(
            float(low + int((ulong(w.x) * span) >> 32)),
            float(low + int((ulong(w.y) * span) >> 32)),
            float(low + int((ulong(w.z) * span) >> 32)),
            float(low + int((ulong(w.w) * span) >> 32)));
    }
    if (dist == NR_NORMAL) return a + b * nr_gauss4(w);
    if (dist == NR_LOGNORMAL) return exp(a + b * nr_gauss4(w));
    float4 unit = nr_unit4(w);
    float4 open = nr_open4(w);
    if (dist == NR_UNIFORM) return a + (b - a) * unit;
    if (dist == NR_EXPONENTIAL) return -a * log(open);
    if (dist == NR_RAYLEIGH) return a * sqrt(-2.0f * log(open));
    if (dist == NR_WEIBULL) return pow(-log(open), float4(1.0f / a));
    if (dist == NR_PARETO) return pow(open, float4(-1.0f / a)) - 1.0f;
    if (dist == NR_LOGISTIC) return a + b * log(open / (1.0f - open));
    /* Laplace, folded about the median so the two branches numpy writes
     * become one sign and one logarithm. */
    float4 side = open - 0.5f;
    return a - b * sign(side) * log(1.0f - 2.0f * fabs(side));
}

kernel void nrand_closed(device float* dst [[buffer(0)]],
                         constant uint& count [[buffer(1)]],
                         constant uint& quads [[buffer(2)]],
                         constant uint& dist [[buffer(3)]],
                         constant uint& seed_lo [[buffer(4)]],
                         constant uint& seed_hi [[buffer(5)]],
                         constant uint& stream [[buffer(6)]],
                         constant uint& call [[buffer(7)]],
                         constant uint& p0 [[buffer(8)]],
                         constant uint& p1 [[buffer(9)]],
                         uint id [[thread_position_in_grid]]) {
    if (id >= quads) return;
    uint4 w = nr_philox(uint4(id, 0u, stream, call), uint2(seed_lo, seed_hi));
    float4 value = nr_closed(w, dist, p0, p1);
    uint base = id * 4u;
    /* The destination is always a fresh allocation at slot zero, so a quad
     * boundary is a 16-byte boundary and the wide store is legal. Only the
     * last quad of a count that does not divide by four goes scalar. */
    if (base + 4u <= count) {
        *((device float4*)(dst + base)) = value;
        return;
    }
    if (base < count) dst[base] = value.x;
    if (base + 1u < count) dst[base + 1u] = value.y;
    if (base + 2u < count) dst[base + 2u] = value.z;
    if (base + 3u < count) dst[base + 3u] = value.w;
}

/* One sample per thread for the samplers that draw until they accept. */
kernel void nrand_reject(device float* dst [[buffer(0)]],
                         constant uint& count [[buffer(1)]],
                         constant uint& dist [[buffer(2)]],
                         constant uint& seed_lo [[buffer(3)]],
                         constant uint& seed_hi [[buffer(4)]],
                         constant uint& stream [[buffer(5)]],
                         constant uint& call [[buffer(6)]],
                         constant uint& p0 [[buffer(7)]],
                         constant uint& p1 [[buffer(8)]],
                         uint id [[thread_position_in_grid]]) {
    if (id >= count) return;
    nr_state s = nr_begin(uint2(seed_lo, seed_hi), stream, call, id);
    float a = as_type<float>(p0);
    float b = as_type<float>(p1);
    float value = 0.0f;
    if (dist == NR_GAMMA) {
        value = b * nr_gamma(s, a);
    } else if (dist == NR_BETA) {
        float x = nr_gamma(s, a);
        float y = nr_gamma(s, b);
        float total = x + y;
        value = total > 0.0f ? x / total : 0.5f;
    } else if (dist == NR_CHISQUARE) {
        value = 2.0f * nr_gamma(s, 0.5f * a);
    } else if (dist == NR_STUDENT_T) {
        float z = nr_next_normal(s);
        value = z / sqrt(2.0f * nr_gamma(s, 0.5f * a) / a);
    } else if (dist == NR_POISSON) {
        value = nr_poisson(s, a);
    } else {
        value = nr_binomial(s, a, b);
    }
    dst[id] = value;
}

/* One row of counts per thread, by the conditional-binomial factorisation:
 * category j is binomial over what is left of the trials with what is left of
 * the mass. Sequential in the categories, which is the whole point -- the k
 * counts of a row are not independent and cannot be drawn in parallel.
 *
 * The row total is summed here rather than passed in so that the host never
 * has to read the weights back to normalise them. */
kernel void nrand_multinomial(device float* dst [[buffer(0)]],
                              device const float* probs [[buffer(1)]],
                              constant uint& rows [[buffer(2)]],
                              constant uint& classes [[buffer(3)]],
                              constant uint& trials [[buffer(4)]],
                              constant uint& seed_lo [[buffer(5)]],
                              constant uint& seed_hi [[buffer(6)]],
                              constant uint& stream [[buffer(7)]],
                              constant uint& call [[buffer(8)]],
                              uint id [[thread_position_in_grid]]) {
    if (id >= rows) return;
    nr_state s = nr_begin(uint2(seed_lo, seed_hi), stream, call, id);
    float left = 0.0f;
    for (uint j = 0u; j < classes; j++) left += probs[j];
    float remaining = float(trials);
    uint base = id * classes;
    for (uint j = 0u; j + 1u < classes; j++) {
        float share = probs[j];
        float take = 0.0f;
        if (remaining > 0.0f && left > 0.0f) {
            take = nr_binomial(s, remaining, min(share / left, 1.0f));
        }
        dst[base + j] = take;
        remaining -= take;
        left -= share;
    }
    if (classes > 0u) dst[base + classes - 1u] = remaining;
}

/* Weighted choice: bisect a cumulative sum for the first entry at or above
 * a uniform draw scaled by the total, which is the inverse-CDF method with
 * the normalisation folded into the scale. */
inline uint nr_bisect_device(device const float* cdf, uint n, float target) {
    uint low = 0u;
    uint high = n - 1u;
    while (low < high) {
        uint mid = (low + high) >> 1;
        if (cdf[mid] < target) low = mid + 1u; else high = mid;
    }
    return low;
}

kernel void nrand_search(device float* dst [[buffer(0)]],
                         device const float* cdf [[buffer(1)]],
                         constant uint& count [[buffer(2)]],
                         constant uint& n [[buffer(3)]],
                         constant uint& seed_lo [[buffer(4)]],
                         constant uint& seed_hi [[buffer(5)]],
                         constant uint& stream [[buffer(6)]],
                         constant uint& call [[buffer(7)]],
                         uint id [[thread_position_in_grid]]) {
    if (id >= count) return;
    uint4 w = nr_philox(uint4(id, 0u, stream, call), uint2(seed_lo, seed_hi));
    dst[id] = float(nr_bisect_device(cdf, n, nr_unit(w.x) * cdf[n - 1u]));
}

/* The same search with the table staged in threadgroup memory. Every thread
 * of the group walks the same log2(n) entries of it, so the tile is read
 * 256 * log2(n) times for the one coalesced pass that filled it. */
kernel void nrand_search_tiled(device float* dst [[buffer(0)]],
                               device const float* cdf [[buffer(1)]],
                               constant uint& count [[buffer(2)]],
                               constant uint& n [[buffer(3)]],
                               constant uint& seed_lo [[buffer(4)]],
                               constant uint& seed_hi [[buffer(5)]],
                               constant uint& stream [[buffer(6)]],
                               constant uint& call [[buffer(7)]],
                               uint id [[thread_position_in_grid]],
                               uint lid [[thread_index_in_threadgroup]]) {
    threadgroup float table[NR_TILE];
    for (uint at = lid; at < n; at += ND_GROUP) table[at] = cdf[at];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (id >= count) return;
    uint4 w = nr_philox(uint4(id, 0u, stream, call), uint2(seed_lo, seed_hi));
    float target = nr_unit(w.x) * table[n - 1u];
    uint low = 0u;
    uint high = n - 1u;
    while (low < high) {
        uint mid = (low + high) >> 1;
        if (table[mid] < target) low = mid + 1u; else high = mid;
    }
    dst[id] = float(low);
}

/* Efraimidis-Spirakis keys: -log(u) / w. The `size` smallest of these are a
 * weighted sample without replacement, which is why the weighted and the
 * unweighted draw are the same one sort and differ only by this kernel.
 *
 * A zero weight gets a key no finite draw can reach, so it sorts last and is
 * never taken -- the sampling equivalent of excluding it. */
kernel void nrand_reservoir(device float* dst [[buffer(0)]],
                            device const float* weight [[buffer(1)]],
                            constant uint& count [[buffer(2)]],
                            constant uint& seed_lo [[buffer(3)]],
                            constant uint& seed_hi [[buffer(4)]],
                            constant uint& stream [[buffer(5)]],
                            constant uint& call [[buffer(6)]],
                            uint id [[thread_position_in_grid]]) {
    if (id >= count) return;
    uint4 w = nr_philox(uint4(id, 0u, stream, call), uint2(seed_lo, seed_hi));
    float mass = weight[id];
    dst[id] = mass > 0.0f ? -log(nr_open(w.x)) / mass : 3.0e38f;
}

/* dst[row] = src[index[row]], whole rows. One division to find the row and a
 * multiply-subtract for the column, because the device has no integer divide
 * and two of them would cost more than the copy. */
kernel void nrand_rows(device float* dst [[buffer(0)]],
                       device const float* src [[buffer(1)]],
                       device const float* index [[buffer(2)]],
                       constant uint& count [[buffer(3)]],
                       constant uint& width [[buffer(4)]],
                       uint id [[thread_position_in_grid]]) {
    if (id >= count) return;
    uint row = id / width;
    uint col = id - row * width;
    dst[id] = src[uint(index[row]) * width + col];
}

/* The same gather where the row length divides by four. Rows are contiguous
 * and both sides start at slot zero, so a row boundary is a quad boundary. */
kernel void nrand_rows4(device float4* dst [[buffer(0)]],
                        device const float4* src [[buffer(1)]],
                        device const float* index [[buffer(2)]],
                        constant uint& count [[buffer(3)]],
                        constant uint& quads [[buffer(4)]],
                        uint id [[thread_position_in_grid]]) {
    if (id >= count) return;
    uint row = id / quads;
    uint col = id - row * quads;
    dst[id] = src[uint(index[row]) * quads + col];
}

/* dst[row, i] = src[row, order[row, i]] -- one independent permutation per
 * row, which is what `permuted` asks of `argsort`'s output. */
kernel void nrand_take_last(device float* dst [[buffer(0)]],
                            device const float* src [[buffer(1)]],
                            device const float* order [[buffer(2)]],
                            constant uint& count [[buffer(3)]],
                            constant uint& width [[buffer(4)]],
                            uint id [[thread_position_in_grid]]) {
    if (id >= count) return;
    uint row = id / width;
    dst[id] = src[row * width + uint(order[id])];
}
"""
