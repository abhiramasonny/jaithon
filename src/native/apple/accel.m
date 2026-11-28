// CPU kernels over shared GPU buffers, backed by Accelerate (BLAS on the AMX units, vDSP and vForce), and LAPACK for host matrices.
// Every read waits for queued GPU work that writes the buffer and every write waits for queued work that touches it.

#ifdef __APPLE__

#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>

#include "native/apple/gpu_internal.h"
#include "runtime/parallel.h"

bool jaiHostAvailable(void) { return true; }

bool jaiGpuBufferSettled(JaiGpuBuffer *b) {
    if (b == NULL || gQueue == nil) return true;
    if (externalPending(b)) return false;
    @synchronized(gQueue) {
        if (gMlpSide != 0 || gMlpAccSide != 0 || gMlp3Side != 0) return false;
        return b->lastBatch <= doneBatch();
    }
}

static const float *readable(JaiGpuBuffer *b, size_t offset, size_t count) {
    return jaiGpuMapRead(b, offset, count);
}

static float *writable(JaiGpuBuffer *b, size_t offset, size_t count) {
    return jaiGpuMapWrite(b, offset, count);
}

static void activateRange(float *values, size_t count, uint32_t activation) {
    const int n = (int)count;
    if (activation == 1) {
        const float zero = 0.0f;
        vDSP_vthr(values, 1, &zero, values, 1, count);
    } else if (activation == 2) {
        const float minusOne = -1.0f, one = 1.0f;
        vDSP_vsmul(values, 1, &minusOne, values, 1, count);
        vvexpf(values, values, &n);
        vDSP_vsadd(values, 1, &one, values, 1, count);
        vvrecf(values, values, &n);
    } else if (activation == 3) {
        vvtanhf(values, values, &n);
    } else if (activation == 4) {
        for (size_t i = 0; i < count; i++) {
            const float x = values[i];
            values[i] = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
        }
    }
}

typedef struct {
    float   *values;
    uint32_t activation;
} JaiActivationWork;

static void activationChunk(void *context, size_t start, size_t end) {
    const JaiActivationWork *work = (const JaiActivationWork *)context;
    activateRange(work->values + start, end - start, work->activation);
}

static void applyActivation(float *values, size_t count, uint32_t activation) {
    if (activation == 1) {
        activateRange(values, count, activation);
        return;
    }
    JaiActivationWork work = {values, activation};
    jaiParallelChunks(count, 16384, activationChunk, &work);
}

bool jaiHostGemm(JaiGpuBuffer *a, size_t aOff, JaiGpuBuffer *b, size_t bOff,
                 JaiGpuBuffer *out, size_t outOff, JaiGpuBuffer *bias, size_t biasOff,
                 uint32_t m, uint32_t k, uint32_t n, bool transA, bool transB,
                 uint32_t epilogue, bool accumulate) {
    if (epilogue > 6) return false;
    if (m == 0 || n == 0) return true;
    const size_t outCount = (size_t)m * n;
    const float *left = k == 0 ? NULL : readable(a, aOff, (size_t)m * k);
    const float *right = k == 0 ? NULL : readable(b, bOff, (size_t)k * n);
    if (k != 0 && (left == NULL || right == NULL)) return false;
    const float *shift = NULL;
    if (epilogue != 0) {
        shift = readable(bias, biasOff, epilogue == 6 ? outCount : n);
        if (shift == NULL) return false;
    }
    float *dest = writable(out, outOff, outCount);
    if (dest == NULL) return false;
    const bool aliased = epilogue != 0 && shift >= dest && shift < dest + outCount;
    if (aliased && epilogue != 6) return false;
    if (epilogue == 6 && !aliased) {
        memcpy(dest, shift, outCount * sizeof(float));
    } else if (epilogue != 0 && epilogue != 6) {
        for (uint32_t r = 0; r < m; r++) memcpy(dest + (size_t)r * n, shift, n * sizeof(float));
    }
    const float beta = (epilogue != 0 || accumulate) ? 1.0f : 0.0f;
    if (k == 0) {
        if (beta == 0.0f) memset(dest, 0, outCount * sizeof(float));
    } else {
        cblas_sgemm(CblasRowMajor, transA ? CblasTrans : CblasNoTrans,
                    transB ? CblasTrans : CblasNoTrans, (int)m, (int)n, (int)k, 1.0f,
                    left, transA ? (int)m : (int)k, right, transB ? (int)k : (int)n,
                    beta, dest, (int)n);
    }
    if (epilogue >= 2 && epilogue <= 5) applyActivation(dest, outCount, epilogue - 1);
    return true;
}

static bool denseGrads(const float *input, const float *weights, const float *grad,
                       JaiGpuBuffer *dw, size_t dwOff, JaiGpuBuffer *db, size_t dbOff,
                       JaiGpuBuffer *dx, size_t dxOff, uint32_t rows, uint32_t inputs,
                       uint32_t outputs) {
    if (dw != NULL) {
        float *dest = writable(dw, dwOff, (size_t)inputs * outputs);
        if (dest == NULL) return false;
        cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int)inputs, (int)outputs,
                    (int)rows, 1.0f, input, (int)inputs, grad, (int)outputs, 0.0f, dest,
                    (int)outputs);
    }
    if (db != NULL) {
        float *dest = writable(db, dbOff, outputs);
        if (dest == NULL) return false;
        memcpy(dest, grad, outputs * sizeof(float));
        for (uint32_t r = 1; r < rows; r++) {
            vDSP_vadd(dest, 1, grad + (size_t)r * outputs, 1, dest, 1, outputs);
        }
    }
    if (dx != NULL) {
        float *dest = writable(dx, dxOff, (size_t)rows * inputs);
        if (dest == NULL) return false;
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)rows, (int)inputs,
                    (int)outputs, 1.0f, grad, (int)outputs, weights, (int)outputs, 0.0f, dest,
                    (int)inputs);
    }
    return true;
}

bool jaiHostDenseBackward(JaiGpuBuffer *x, size_t xOff, JaiGpuBuffer *w, size_t wOff,
                          JaiGpuBuffer *y, size_t yOff, JaiGpuBuffer *up, size_t upOff,
                          JaiGpuBuffer *dw, size_t dwOff, JaiGpuBuffer *db, size_t dbOff,
                          JaiGpuBuffer *dx, size_t dxOff, uint32_t rows, uint32_t inputs,
                          uint32_t outputs, uint32_t activation) {
    if (activation > 3 || rows == 0 || inputs == 0 || outputs == 0) return false;
    const size_t yCount = (size_t)rows * outputs;
    const float *upstream = readable(up, upOff, yCount);
    const float *input = readable(x, xOff, (size_t)rows * inputs);
    const float *weights = readable(w, wOff, (size_t)inputs * outputs);
    if (upstream == NULL || input == NULL || weights == NULL) return false;
    const float *grad = upstream;
    float *work = NULL;
    if (activation != 0) {
        const float *saved = readable(y, yOff, yCount);
        if (saved == NULL) return false;
        work = malloc(yCount * sizeof(float));
        if (work == NULL) return false;
        if (activation == 1) {
            for (size_t i = 0; i < yCount; i++) work[i] = saved[i] > 0.0f ? upstream[i] : 0.0f;
        } else if (activation == 2) {
            for (size_t i = 0; i < yCount; i++) {
                work[i] = upstream[i] * saved[i] * (1.0f - saved[i]);
            }
        } else {
            for (size_t i = 0; i < yCount; i++) {
                work[i] = upstream[i] * (1.0f - saved[i] * saved[i]);
            }
        }
        grad = work;
    }
    const bool ok = denseGrads(input, weights, grad, dw, dwOff, db, dbOff, dx, dxOff, rows,
                               inputs, outputs);
    free(work);
    return ok;
}

bool jaiHostSparseCe(JaiGpuBuffer *logits, size_t logitsOff, JaiGpuBuffer *labels,
                     size_t labelsOff, JaiGpuBuffer *grad, size_t gradOff, uint32_t rows,
                     uint32_t classes, double *lossSum, uint32_t *correct) {
    if (rows == 0 || classes == 0) return false;
    const size_t count = (size_t)rows * classes;
    const float *x = readable(logits, logitsOff, count);
    const float *answers = readable(labels, labelsOff, rows);
    if (x == NULL || answers == NULL) return false;
    float *g = NULL;
    if (grad != NULL) {
        g = writable(grad, gradOff, count);
        if (g == NULL) return false;
    }
    const float scale = 1.0f / (float)rows;
    double total = 0.0;
    uint32_t hits = 0;
    for (uint32_t r = 0; r < rows; r++) {
        const float *row = x + (size_t)r * classes;
        float peak = row[0];
        uint32_t best = 0;
        for (uint32_t c = 1; c < classes; c++) {
            if (row[c] > peak) {
                peak = row[c];
                best = c;
            }
        }
        float sum = 0.0f;
        for (uint32_t c = 0; c < classes; c++) sum += expf(row[c] - peak);
        const uint32_t answer = (uint32_t)answers[r];
        if (answer >= classes) return false;
        if (answer == best) hits++;
        total += (double)(logf(sum) + peak - row[answer]);
        if (g != NULL) {
            float *out = g + (size_t)r * classes;
            const float inverse = 1.0f / sum;
            for (uint32_t c = 0; c < classes; c++) {
                const float p = expf(row[c] - peak) * inverse;
                out[c] = (p - (c == answer ? 1.0f : 0.0f)) * scale;
            }
        }
    }
    *lossSum = total;
    *correct = hits;
    return true;
}

typedef struct {
    float       *w;
    const float *g;
    float       *m, *v;
    uint32_t     kind;
    float        rate, s1, s2, s3, decay, firstCorrection, secondCorrection;
} JaiAdamWork;

static void adamChunk(void *context, size_t start, size_t end) {
    const JaiAdamWork *work = (const JaiAdamWork *)context;
    float *w = work->w, *m = work->m, *v = work->v;
    const float *g = work->g;
    const float s1 = work->s1, s2 = work->s2, rate = work->rate, decay = work->decay;
    for (size_t i = start; i < end; i++) {
        float gi = g[i];
        if (work->kind == 3) gi += decay * w[i];
        const float mi = s1 * m[i] + (1.0f - s1) * gi;
        const float vi = s2 * v[i] + (1.0f - s2) * gi * gi;
        m[i] = mi;
        v[i] = vi;
        float wi = w[i];
        if (work->kind == 4) wi *= 1.0f - rate * decay;
        w[i] = wi - rate * (mi / work->firstCorrection) /
                        (sqrtf(vi / work->secondCorrection) + work->s3);
    }
}

bool jaiHostParamUpdate(JaiGpuBuffer *value, size_t valueOff, JaiGpuBuffer *grad,
                        size_t gradOff, JaiGpuBuffer *first, size_t firstOff,
                        JaiGpuBuffer *second, size_t secondOff, uint32_t count,
                        uint32_t kind, uint32_t step, float rate, float s1, float s2,
                        float s3, float decay) {
    if (count == 0) return true;
    if (kind > 4) return false;
    const float *g = readable(grad, gradOff, count);
    if (g == NULL) return false;
    float *w = writable(value, valueOff, count);
    if (w == NULL) return false;
    const bool descent = kind == 0 || kind == 2;
    if (descent && s1 == 0.0f) {
        for (uint32_t i = 0; i < count; i++) {
            float gi = g[i];
            if (kind == 2) gi += decay * w[i];
            w[i] -= rate * gi;
        }
        return true;
    }
    float *m = writable(first, firstOff, count);
    if (m == NULL) return false;
    if (descent) {
        for (uint32_t i = 0; i < count; i++) {
            float gi = g[i];
            if (kind == 2) gi += decay * w[i];
            const float velocity = s1 * m[i] + gi;
            m[i] = velocity;
            const float update = s2 > 0.5f ? s1 * velocity + gi : velocity;
            w[i] -= rate * update;
        }
        return true;
    }
    float *v = writable(second, secondOff, count);
    if (v == NULL) return false;
    JaiAdamWork work = {w, g, m, v, kind, rate, s1, s2, s3, decay,
                        1.0f - powf(s1, (float)step), 1.0f - powf(s2, (float)step)};
    jaiParallelChunks(count, 16384, adamChunk, &work);
    return true;
}

bool jaiHostGatherRows(JaiGpuBuffer *table, size_t tableOff, JaiGpuBuffer *indices,
                       size_t indicesOff, JaiGpuBuffer *out, size_t outOff, uint32_t count,
                       uint32_t dim, uint32_t vocab) {
    if (count == 0 || dim == 0) return true;
    const float *rows = readable(table, tableOff, (size_t)vocab * dim);
    const float *picks = readable(indices, indicesOff, count);
    if (rows == NULL || picks == NULL) return false;
    float *dest = writable(out, outOff, (size_t)count * dim);
    if (dest == NULL) return false;
    for (uint32_t i = 0; i < count; i++) {
        const float pick = picks[i];
        if (!(pick >= 0.0f) || pick >= (float)vocab) return false;
        memcpy(dest + (size_t)i * dim, rows + (size_t)(uint32_t)pick * dim, dim * sizeof(float));
    }
    return true;
}

bool jaiHostScatterAddRows(JaiGpuBuffer *upstream, size_t upstreamOff, JaiGpuBuffer *indices,
                           size_t indicesOff, JaiGpuBuffer *grad, size_t gradOff,
                           uint32_t count, uint32_t dim, uint32_t vocab) {
    if (dim == 0 || vocab == 0) return true;
    const float *rows = count == 0 ? NULL : readable(upstream, upstreamOff, (size_t)count * dim);
    const float *picks = count == 0 ? NULL : readable(indices, indicesOff, count);
    if (count != 0 && (rows == NULL || picks == NULL)) return false;
    float *dest = writable(grad, gradOff, (size_t)vocab * dim);
    if (dest == NULL) return false;
    memset(dest, 0, (size_t)vocab * dim * sizeof(float));
    for (uint32_t i = 0; i < count; i++) {
        const float pick = picks[i];
        if (!(pick >= 0.0f) || pick >= (float)vocab) return false;
        float *target = dest + (size_t)(uint32_t)pick * dim;
        vDSP_vadd(target, 1, rows + (size_t)i * dim, 1, target, 1, dim);
    }
    return true;
}

bool jaiHostReduce(JaiGpuBuffer *x, size_t xOff, uint32_t count, uint32_t op,
                   JaiGpuBuffer *out, size_t outOff) {
    if (count == 0 || op > 2) return false;
    const float *values = readable(x, xOff, count);
    if (values == NULL) return false;
    float *dest = writable(out, outOff, 1);
    if (dest == NULL) return false;
    if (op == 0) {
        vDSP_sve(values, 1, dest, count);
        return true;
    }
    float best = values[0];
    for (uint32_t i = 0; i < count; i++) {
        const float value = values[i];
        if (value != value) {
            best = value;
            break;
        }
        if (op == 1 ? value < best : value > best) best = value;
    }
    *dest = best;
    return true;
}

bool jaiHostSoftmaxRows(JaiGpuBuffer *x, size_t xOff, JaiGpuBuffer *out, size_t outOff,
                        uint32_t rows, uint32_t columns) {
    if (rows == 0 || columns == 0) return true;
    const size_t count = (size_t)rows * columns;
    const float *source = readable(x, xOff, count);
    if (source == NULL) return false;
    float *dest = writable(out, outOff, count);
    if (dest == NULL) return false;
    const int n = (int)columns;
    for (uint32_t r = 0; r < rows; r++) {
        const float *row = source + (size_t)r * columns;
        float *target = dest + (size_t)r * columns;
        float peak = 0.0f;
        vDSP_maxv(row, 1, &peak, columns);
        const float shift = -peak;
        vDSP_vsadd(row, 1, &shift, target, 1, columns);
        vvexpf(target, target, &n);
        float total = 0.0f;
        vDSP_sve(target, 1, &total, columns);
        const float inverse = 1.0f / total;
        vDSP_vsmul(target, 1, &inverse, target, 1, columns);
    }
    return true;
}

bool jaiHostArgmaxRows(JaiGpuBuffer *x, size_t xOff, uint32_t rows, uint32_t columns,
                       int64_t *out) {
    if (rows == 0 || columns == 0) return true;
    const float *source = readable(x, xOff, (size_t)rows * columns);
    if (source == NULL) return false;
    for (uint32_t r = 0; r < rows; r++) {
        const float *row = source + (size_t)r * columns;
        uint32_t best = 0;
        for (uint32_t c = 1; c < columns; c++) {
            if (row[c] > row[best]) best = c;
        }
        out[r] = best;
    }
    return true;
}

static void toColumnMajor(const double *rowMajor, double *columnMajor, int n) {
    for (int r = 0; r < n; r++) {
        for (int c = 0; c < n; c++) columnMajor[(size_t)c * n + r] = rowMajor[(size_t)r * n + c];
    }
}

static void toRowMajor(const double *columnMajor, double *rowMajor, int n) {
    for (int r = 0; r < n; r++) {
        for (int c = 0; c < n; c++) rowMajor[(size_t)r * n + c] = columnMajor[(size_t)c * n + r];
    }
}

static void rowsToColumns(const double *rowMajor, double *columnMajor, int rows, int columns,
                          int lead) {
    for (int r = 0; r < rows; r++) {
        for (int c = 0; c < columns; c++) {
            columnMajor[(size_t)c * lead + r] = rowMajor[(size_t)r * columns + c];
        }
    }
}

static void columnsToRows(const double *columnMajor, double *rowMajor, int rows, int columns,
                          int lead) {
    for (int r = 0; r < rows; r++) {
        for (int c = 0; c < columns; c++) {
            rowMajor[(size_t)r * columns + c] = columnMajor[(size_t)c * lead + r];
        }
    }
}

static bool allFinite(const double *values, size_t count) {
    for (size_t i = 0; i < count; i++) {
        if (!isfinite(values[i])) return false;
    }
    return true;
}

int jaiHostSvd(const double *a, int m, int n, bool full, bool vectors, double *u, double *s,
               double *vt) {
    if (m <= 0 || n <= 0) return -1;
    if (!allFinite(a, (size_t)m * n)) return -1;
    const int k = m < n ? m : n;
    const int ucols = full ? m : k, vrows = full ? n : k;
    double *work = malloc((size_t)m * n * sizeof(double));
    double *uc = vectors ? malloc((size_t)m * ucols * sizeof(double)) : NULL;
    double *vc = vectors ? malloc((size_t)vrows * n * sizeof(double)) : NULL;
    __LAPACK_int *iwork = malloc((size_t)8 * k * sizeof(__LAPACK_int));
    int result = -1;
    if (work == NULL || iwork == NULL || (vectors && (uc == NULL || vc == NULL))) goto done;
    rowsToColumns(a, work, m, n, m);
    char job = !vectors ? 'N' : (full ? 'A' : 'S');
    __LAPACK_int rows = m, cols = n, lda = m, ldu = vectors ? m : 1, ldvt = vectors ? vrows : 1;
    __LAPACK_int lwork = -1, info = 0;
    double query = 0.0, dummy = 0.0;
    dgesdd_(&job, &rows, &cols, work, &lda, s, vectors ? uc : &dummy, &ldu,
            vectors ? vc : &dummy, &ldvt, &query, &lwork, iwork, &info);
    if (info != 0) goto done;
    lwork = (__LAPACK_int)query;
    double *scratch = malloc((size_t)(lwork > 1 ? lwork : 1) * sizeof(double));
    if (scratch == NULL) goto done;
    dgesdd_(&job, &rows, &cols, work, &lda, s, vectors ? uc : &dummy, &ldu,
            vectors ? vc : &dummy, &ldvt, scratch, &lwork, iwork, &info);
    free(scratch);
    if (info != 0) goto done;
    const double noise = s[0] * DBL_EPSILON * (double)(m > n ? m : n);
    for (int i = 0; i < k; i++) {
        if (s[i] < noise) s[i] = 0.0;
    }
    if (vectors) {
        columnsToRows(uc, u, m, ucols, m);
        columnsToRows(vc, vt, vrows, n, vrows);
    }
    result = 0;
done:
    free(work);
    free(uc);
    free(vc);
    free(iwork);
    return result;
}

int jaiHostQr(const double *a, int m, int n, bool complete, double *q, double *r) {
    if (m <= 0 || n <= 0) return -1;
    if (!allFinite(a, (size_t)m * n)) return -1;
    const int k = m < n ? m : n;
    const int wide = complete ? m : k;
    const int held = n > wide ? n : wide;
    double *work = calloc((size_t)m * held, sizeof(double));
    double *tau = malloc((size_t)k * sizeof(double));
    int result = -1;
    double *scratch = NULL;
    if (work == NULL || tau == NULL) goto done;
    rowsToColumns(a, work, m, n, m);
    __LAPACK_int rows = m, cols = n, lda = m, lwork = -1, info = 0, steps = k, qcols = wide;
    double query = 0.0, query2 = 0.0;
    dgeqrf_(&rows, &cols, work, &lda, tau, &query, &lwork, &info);
    if (info != 0) goto done;
    dorgqr_(&rows, &qcols, &steps, work, &lda, tau, &query2, &lwork, &info);
    if (info != 0) goto done;
    lwork = (__LAPACK_int)(query > query2 ? query : query2);
    if (lwork < 1) lwork = 1;
    scratch = malloc((size_t)lwork * sizeof(double));
    if (scratch == NULL) goto done;
    dgeqrf_(&rows, &cols, work, &lda, tau, scratch, &lwork, &info);
    if (info != 0) goto done;
    for (int row = 0; row < wide; row++) {
        for (int column = 0; column < n; column++) {
            r[(size_t)row * n + column] =
                column >= row && row < k ? work[(size_t)column * m + row] : 0.0;
        }
    }
    dorgqr_(&rows, &qcols, &steps, work, &lda, tau, scratch, &lwork, &info);
    if (info != 0) goto done;
    columnsToRows(work, q, m, wide, m);
    result = 0;
done:
    free(work);
    free(tau);
    free(scratch);
    return result;
}

int jaiHostEigh(const double *a, int n, bool vectors, double *w, double *v) {
    if (n <= 0) return -1;
    if (!allFinite(a, (size_t)n * n)) return -1;
    double *work = malloc((size_t)n * n * sizeof(double));
    int result = -1;
    double *scratch = NULL;
    __LAPACK_int *iscratch = NULL;
    if (work == NULL) goto done;
    memcpy(work, a, (size_t)n * n * sizeof(double));
    char job = vectors ? 'V' : 'N', uplo = 'U';
    __LAPACK_int size = n, lda = n, lwork = -1, liwork = -1, info = 0, iquery = 0;
    double query = 0.0;
    dsyevd_(&job, &uplo, &size, work, &lda, w, &query, &lwork, &iquery, &liwork, &info);
    if (info != 0) goto done;
    lwork = (__LAPACK_int)query;
    liwork = iquery;
    if (lwork < 1) lwork = 1;
    if (liwork < 1) liwork = 1;
    scratch = malloc((size_t)lwork * sizeof(double));
    iscratch = malloc((size_t)liwork * sizeof(__LAPACK_int));
    if (scratch == NULL || iscratch == NULL) goto done;
    dsyevd_(&job, &uplo, &size, work, &lda, w, scratch, &lwork, iscratch, &liwork, &info);
    if (info != 0) goto done;
    if (vectors) columnsToRows(work, v, n, n, n);
    result = 0;
done:
    free(work);
    free(scratch);
    free(iscratch);
    return result;
}

int jaiHostEig(const double *a, int n, bool vectors, double *w, double *v) {
    if (n <= 0) return -1;
    if (!allFinite(a, (size_t)n * n)) return -1;
    double *work = malloc((size_t)n * n * sizeof(double));
    double *imaginary = malloc((size_t)n * sizeof(double));
    double *right = vectors ? malloc((size_t)n * n * sizeof(double)) : NULL;
    int result = -1;
    double *scratch = NULL;
    if (work == NULL || imaginary == NULL || (vectors && right == NULL)) goto done;
    rowsToColumns(a, work, n, n, n);
    char left = 'N', job = vectors ? 'V' : 'N';
    __LAPACK_int size = n, lda = n, one = 1, ldvr = vectors ? n : 1, lwork = -1, info = 0;
    double query = 0.0, dummy = 0.0;
    dgeev_(&left, &job, &size, work, &lda, w, imaginary, &dummy, &one,
           vectors ? right : &dummy, &ldvr, &query, &lwork, &info);
    if (info != 0) goto done;
    lwork = (__LAPACK_int)query;
    if (lwork < 1) lwork = 1;
    scratch = malloc((size_t)lwork * sizeof(double));
    if (scratch == NULL) goto done;
    dgeev_(&left, &job, &size, work, &lda, w, imaginary, &dummy, &one,
           vectors ? right : &dummy, &ldvr, scratch, &lwork, &info);
    if (info != 0) goto done;
    for (int i = 0; i < n; i++) {
        if (imaginary[i] != 0.0) {
            result = 1;
            goto done;
        }
    }
    if (vectors) columnsToRows(right, v, n, n, n);
    result = 0;
done:
    free(work);
    free(imaginary);
    free(right);
    free(scratch);
    return result;
}

int jaiHostLuFactor(double *a, int n, int *pivots) {
    if (n <= 0) return 0;
    double *work = malloc((size_t)n * n * sizeof(double));
    __LAPACK_int *ipiv = malloc((size_t)n * sizeof(__LAPACK_int));
    if (work == NULL || ipiv == NULL) {
        free(work);
        free(ipiv);
        return -1;
    }
    toColumnMajor(a, work, n);
    __LAPACK_int size = n, lead = n, info = 0;
    dgetrf_(&size, &size, work, &lead, ipiv, &info);
    toRowMajor(work, a, n);
    for (int i = 0; i < n; i++) pivots[i] = (int)ipiv[i] - 1;
    free(work);
    free(ipiv);
    return info < 0 ? -1 : (int)info;
}

void jaiHostLuSolve(const double *lu, const int *pivots, int n, double *b, int wide) {
    if (n <= 0 || wide <= 0) return;
    for (int row = 0; row < n; row++) {
        const int other = pivots[row];
        if (other == row || other < 0 || other >= n) continue;
        double *here = b + (size_t)row * wide, *there = b + (size_t)other * wide;
        for (int column = 0; column < wide; column++) {
            const double held = here[column];
            here[column] = there[column];
            there[column] = held;
        }
    }
    cblas_dtrsm(CblasRowMajor, CblasLeft, CblasLower, CblasNoTrans, CblasUnit, n, wide, 1.0,
                lu, n, b, wide);
    cblas_dtrsm(CblasRowMajor, CblasLeft, CblasUpper, CblasNoTrans, CblasNonUnit, n, wide, 1.0,
                lu, n, b, wide);
}

int jaiHostCholesky(double *a, int n) {
    if (n <= 0) return 0;
    char lower = 'U';
    __LAPACK_int size = n, lead = n, info = 0;
    dpotrf_(&lower, &size, a, &lead, &info);
    if (info != 0) return info < 0 ? -1 : (int)info;
    for (int r = 0; r < n; r++) {
        for (int c = r + 1; c < n; c++) a[(size_t)r * n + c] = 0.0;
    }
    return 0;
}

#endif
