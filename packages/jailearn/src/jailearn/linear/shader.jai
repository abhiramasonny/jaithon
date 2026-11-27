from std.gpu import Kernel
from ..base import cached_kernel

let SOURCE = """#include <metal_stdlib>
using namespace metal;

/* A scaler's fitted state from the column moments, in place: the mean
 * becomes the offset `mean_` records (zero when not centring) and the
 * variance becomes the reciprocal deviation `scale_` records (one for a
 * column that does not vary, or when not scaling). Precise square root and
 * division, so the state matches the double-precision host arithmetic this
 * replaced to the last bit float32 can hold. */
kernel void lin_scaler_state(device float* mean [[buffer(0)]],
                             device float* variance [[buffer(1)]],
                             constant uint& width [[buffer(2)]],
                             constant uint& with_mean [[buffer(3)]],
                             constant uint& with_std [[buffer(4)]],
                             uint id [[thread_position_in_grid]]) {
    if (id >= width) return;
    float deviation = precise::sqrt(variance[id]);
    bool usable = with_std != 0u && deviation > 1.0e-12f;
    variance[id] = usable ? precise::divide(1.0f, deviation) : 1.0f;
    if (with_mean == 0u) mean[id] = 0.0f;
}

/* `X` copied into a design `padded` columns wide: its own columns, a column
 * of ones (the intercept, and the row that sums everything else in a
 * product), then zeros to a multiple of four so the products below take the
 * GEMM's fast route. Zero columns add nothing to any product. */
kernel void lin_augment(device const float* x [[buffer(0)]],
                        device float* design [[buffer(1)]],
                        constant uint& rows [[buffer(2)]],
                        constant uint& width [[buffer(3)]],
                        constant uint& padded [[buffer(4)]],
                        uint id [[thread_position_in_grid]]) {
    if (id >= rows * padded) return;
    uint row = id / padded;
    uint column = id - row * padded;
    design[id] = column < width ? x[row * width + column] : (column == width ? 1.0f : 0.0f);
}

/* One Newton step's right-hand side for a binary logistic loss, a row at a
 * time: `p = sigmoid(z)`, then the row of `[s * design | p - t | loss | 0..]`
 * with `s = p (1 - p)`, so one product `designT . this` holds the weighted
 * Hessian, the gradient and -- in the ones row -- the total loss together.
 * Both `p` and `1 - p` come from `exp(-|z|)`, which never overflows and never
 * loses `1 - p` to cancellation when `p` is near one. */
kernel void lin_logit_rows(device const float* design [[buffer(0)]],
                           device const float* z [[buffer(1)]],
                           device const float* t [[buffer(2)]],
                           device float* out [[buffer(3)]],
                           constant uint& rows [[buffer(4)]],
                           constant uint& padded [[buffer(5)]],
                           constant uint& stride [[buffer(6)]],
                           uint id [[thread_position_in_grid]]) {
    if (id >= rows * stride) return;
    uint row = id / stride;
    uint column = id - row * stride;
    float margin = z[row];
    float e = exp(-fabs(margin));
    float near = 1.0f / (1.0f + e);
    float far = e / (1.0f + e);
    float p = margin >= 0.0f ? near : far;
    float q = margin >= 0.0f ? far : near;
    float value = 0.0f;
    if (column < padded) {
        value = p * q * design[row * padded + column];
    } else if (column == padded) {
        value = t[row] > 0.5f ? -q : p;
    } else if (column == padded + 1u) {
        float signed_margin = t[row] > 0.5f ? margin : -margin;
        value = max(-signed_margin, 0.0f) + log(1.0f + exp(-fabs(signed_margin)));
    }
    out[id] = value;
}

/* `lin_logit_rows` with the margin taken here, one thread a row: the row's
 * dot product with `theta`, then its whole output row. Saves the product
 * that would otherwise write the margins and its dispatch. */
kernel void lin_logit_rows_fused(device const float* design [[buffer(0)]],
                                 device const float* theta [[buffer(1)]],
                                 device const float* t [[buffer(2)]],
                                 device float* out [[buffer(3)]],
                                 constant uint& rows [[buffer(4)]],
                                 constant uint& padded [[buffer(5)]],
                                 constant uint& stride [[buffer(6)]],
                                 uint row [[thread_position_in_grid]]) {
    if (row >= rows) return;
    device const float4* line = (device const float4*)(design + ulong(row) * padded);
    device const float4* weights = (device const float4*)theta;
    float4 acc = 0.0f;
    for (uint j = 0u; j < padded / 4u; ++j) acc += line[j] * weights[j];
    float margin = acc.x + acc.y + acc.z + acc.w;
    float e = exp(-fabs(margin));
    float near = 1.0f / (1.0f + e);
    float far = e / (1.0f + e);
    float p = margin >= 0.0f ? near : far;
    float q = margin >= 0.0f ? far : near;
    float s = p * q;
    device float4* target = (device float4*)(out + ulong(row) * stride);
    for (uint j = 0u; j < padded / 4u; ++j) target[j] = s * line[j];
    bool positive = t[row] > 0.5f;
    float signed_margin = positive ? margin : -margin;
    float loss = max(-signed_margin, 0.0f) + log(1.0f + exp(-fabs(signed_margin)));
    target[padded / 4u] = float4(positive ? -q : p, loss, 0.0f, 0.0f);
    for (uint j = padded / 4u + 1u; j < stride / 4u; ++j) target[j] = 0.0f;
}

/* One row of a two-class logistic loss from its margin `z`: `[p - t | loss
 * | 0 | 0]` into `out`, four wide. `outT . design` is then the gradient in
 * its first row and, through the design's ones column, the total loss in
 * the second -- everything L-BFGS needs, and no Hessian. */
kernel void lin_logit_residual(device const float* z [[buffer(0)]],
                               device const float* t [[buffer(1)]],
                               device float4* out [[buffer(2)]],
                               constant uint& rows [[buffer(3)]],
                               uint row [[thread_position_in_grid]]) {
    if (row >= rows) return;
    float margin = z[row];
    float e = exp(-fabs(margin));
    float near = 1.0f / (1.0f + e);
    float far = e / (1.0f + e);
    float p = margin >= 0.0f ? near : far;
    float q = margin >= 0.0f ? far : near;
    bool positive = t[row] > 0.5f;
    float signed_margin = positive ? margin : -margin;
    float loss = max(-signed_margin, 0.0f) + log(1.0f + exp(-fabs(signed_margin)));
    out[row] = float4(positive ? -q : p, loss, 0.0f, 0.0f);
}

/* One row of a multinomial logistic loss: from the scores `z` (`zstride`
 * wide, `classes` used) the softmax `p`, then `[p - onehot(t) | loss | 0..]`
 * into `out` (`stride` wide). `outT . design` is then the gradient in its
 * first `classes` rows and, through the design's ones column, the total
 * loss in the next. Shifted by the row maximum, so no score overflows. */
kernel void lin_softmax_rows(device const float* z [[buffer(0)]],
                             device const float* t [[buffer(1)]],
                             device float* out [[buffer(2)]],
                             constant uint& rows [[buffer(3)]],
                             constant uint& classes [[buffer(4)]],
                             constant uint& zstride [[buffer(5)]],
                             constant uint& stride [[buffer(6)]],
                             uint row [[thread_position_in_grid]]) {
    if (row >= rows) return;
    device const float* scores = z + ulong(row) * zstride;
    device float* target = out + ulong(row) * stride;
    float peak = scores[0];
    for (uint k = 1u; k < classes; ++k) peak = max(peak, scores[k]);
    float total = 0.0f;
    for (uint k = 0u; k < classes; ++k) total += exp(scores[k] - peak);
    float lse = peak + log(total);
    uint label = uint(t[row] + 0.5f);
    for (uint k = 0u; k < classes; ++k) {
        target[k] = exp(scores[k] - lse) - (k == label ? 1.0f : 0.0f);
    }
    target[classes] = lse - scores[min(label, classes - 1u)];
    for (uint k = classes + 1u; k < stride; ++k) target[k] = 0.0f;
}

/* Softmax across each row of `[rows, classes]` scores, in place. */
kernel void lin_softmax(device float* m [[buffer(0)]],
                        constant uint& rows [[buffer(1)]],
                        constant uint& classes [[buffer(2)]],
                        uint row [[thread_position_in_grid]]) {
    if (row >= rows) return;
    device float* line = m + ulong(row) * classes;
    float peak = line[0];
    for (uint k = 1u; k < classes; ++k) peak = max(peak, line[k]);
    float total = 0.0f;
    for (uint k = 0u; k < classes; ++k) total += exp(line[k] - peak);
    for (uint k = 0u; k < classes; ++k) line[k] = exp(line[k] - peak) / total;
}

/* The normal equations' operand for a ridge fit, `stride` columns a row:
 * the row less the column means, then the target less its mean, then zeros
 * to a multiple of four, so that ONE product `thisT . this` holds `XcT Xc`
 * and `XcT yc` together and takes the GEMM's fast route whatever the width.
 * `centre` 0 leaves both uncentred (no intercept). */
kernel void lin_ridge_pack(device const float* x [[buffer(0)]],
                           device const float* y [[buffer(1)]],
                           device const float* mean [[buffer(2)]],
                           device const float* target_mean [[buffer(3)]],
                           device float* out [[buffer(4)]],
                           constant uint& rows [[buffer(5)]],
                           constant uint& width [[buffer(6)]],
                           constant uint& stride [[buffer(7)]],
                           constant uint& centre [[buffer(8)]],
                           uint id [[thread_position_in_grid]]) {
    if (id >= rows * stride) return;
    uint row = id / stride;
    uint column = id - row * stride;
    float value = 0.0f;
    if (column < width) {
        value = x[row * width + column] - (centre != 0u ? mean[column] : 0.0f);
    } else if (column == width) {
        value = y[row] - (centre != 0u ? target_mean[0] : 0.0f);
    }
    out[id] = value;
}

/* `sigmoid(z)`, stably, as the probability of the second class beside the
 * first's. */
kernel void lin_logit_proba(device const float* z [[buffer(0)]],
                            device float* out [[buffer(1)]],
                            constant uint& rows [[buffer(2)]],
                            uint id [[thread_position_in_grid]]) {
    if (id >= rows) return;
    float margin = z[id];
    float e = exp(-fabs(margin));
    float near = 1.0f / (1.0f + e);
    float far = e / (1.0f + e);
    float p = margin >= 0.0f ? near : far;
    out[id * 2u] = margin >= 0.0f ? far : near;
    out[id * 2u + 1u] = p;
}

kernel void lin_threshold(device const float* z [[buffer(0)]],
                          device float* out [[buffer(1)]],
                          constant uint& rows [[buffer(2)]],
                          uint id [[thread_position_in_grid]]) {
    if (id < rows) out[id] = z[id] > 0.0f ? 1.0f : 0.0f;
}

/* `-mean * scale`, the offset `affine_columns` adds after it multiplies. */
kernel void lin_scaler_shift(device const float* mean [[buffer(0)]],
                             device const float* scale [[buffer(1)]],
                             device float* shift [[buffer(2)]],
                             constant uint& width [[buffer(3)]],
                             uint id [[thread_position_in_grid]]) {
    if (id >= width) return;
    shift[id] = -mean[id] * scale[id];
}
"""

pub fn linear_kernel(entry: str) -> Kernel { return cached_kernel(SOURCE, entry) }
