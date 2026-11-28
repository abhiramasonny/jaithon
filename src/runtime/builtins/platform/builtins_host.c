// __prim__.gpu_host_* primitives behind std.gpu.host: Accelerate CPU kernels over shared device buffers, and LAPACK on host lists.

#include "runtime/builtins/platform/builtins_gpu.h"
#include "runtime/runtime.h"
#include "runtime/handles.h"

#include <limits.h>

#include "native/native.h"
#include "vm/gc.h"

static bool sized(Value v, int index, const char *fnName, int64_t need, bool optional,
                  JaiGpuBuffer **buffer, size_t *origin) {
    if (optional && IS_NULL(v)) {
        *buffer = NULL;
        *origin = 0;
        return true;
    }
    GpuBuffer *held;
    if (!requireBuffer(v, index, fnName, &held)) return false;
    if (need < 0 || need > held->count)
        return jaiThrow(vm.cValueError,
                        "%s() argument %d: needs %lld floats, the buffer holds %lld", fnName,
                        index, (long long)need, (long long)held->count);
    *buffer = held->buffer;
    *origin = (size_t)held->origin;
    return true;
}

static bool extent(Value v, int index, const char *fnName, uint32_t *out) {
    int64_t value;
    if (!jaiArgInt(v, index, fnName, &value)) return false;
    if (value < 0 || value > UINT32_MAX)
        return jaiThrow(vm.cValueError, "%s() argument %d: %lld is out of range", fnName,
                        index, (long long)value);
    *out = (uint32_t)value;
    return true;
}

static bool failed(const char *fnName) {
    const char *why = jaiGpuTakeError();
    if (why != NULL && why[0] != '\0') return jaiThrowGpuFailure(fnName);
    return jaiThrow(vm.cRuntimeError, "%s(): the host kernel could not run", fnName);
}

static bool nHostAvailable(int argc, Value *args, Value *out) {
    (void)argc;
    (void)args;
    *out = BOOL_VAL(jaiGpuAvailable() && jaiHostAvailable());
    return true;
}

static bool nGpuBufferSettled(int argc, Value *args, Value *out) {
    (void)argc;
    GpuBuffer *held;
    if (!requireBuffer(args[0], 1, "gpu_buffer_settled", &held)) return false;
    *out = BOOL_VAL(jaiGpuBufferSettled(held->buffer));
    return true;
}

static bool nGpuBufferPending(int argc, Value *args, Value *out) {
    (void)argc;
    GpuBuffer *held;
    if (!requireBuffer(args[0], 1, "gpu_buffer_pending", &held)) return false;
    *out = BOOL_VAL(jaiGpuBufferPending(held->buffer));
    return true;
}

static bool nHostGemm(int argc, Value *args, Value *out) {
    (void)argc;
    const char *name = "gpu_host_gemm";
    uint32_t m, k, n, epilogue;
    bool transA, transB, accumulate;
    if (!extent(args[4], 5, name, &m) || !extent(args[5], 6, name, &k) ||
        !extent(args[6], 7, name, &n))
        return false;
    if (!jaiArgBool(args[7], 8, name, &transA) || !jaiArgBool(args[8], 9, name, &transB))
        return false;
    if (!extent(args[9], 10, name, &epilogue)) return false;
    if (!jaiArgBool(args[10], 11, name, &accumulate)) return false;
    if (epilogue > 6) return jaiThrow(vm.cValueError, "gpu_host_gemm(): epilogue must be 0..6");
    const int64_t mk = (int64_t)m * k, kn = (int64_t)k * n, mn = (int64_t)m * n;
    JaiGpuBuffer *a, *b, *c, *bias;
    size_t ao, bo, co, biasO;
    if (!sized(args[0], 1, name, mk, false, &a, &ao)) return false;
    if (!sized(args[1], 2, name, kn, false, &b, &bo)) return false;
    if (!sized(args[2], 3, name, mn, false, &c, &co)) return false;
    const int64_t biasNeed = epilogue == 0 ? 0 : (epilogue == 6 ? mn : (int64_t)n);
    if (!sized(args[3], 4, name, biasNeed, true, &bias, &biasO)) return false;
    if (epilogue != 0 && bias == NULL)
        return jaiThrow(vm.cValueError, "gpu_host_gemm(): an epilogue needs a bias buffer");
    if (!jaiHostGemm(a, ao, b, bo, c, co, bias, biasO, m, k, n, transA, transB, epilogue,
                     accumulate))
        return failed(name);
    *out = NULL_VAL;
    return true;
}

static bool nHostDenseBackward(int argc, Value *args, Value *out) {
    (void)argc;
    const char *name = "gpu_host_dense_backward";
    uint32_t rows, inputs, outputs, activation;
    if (!extent(args[7], 8, name, &rows) || !extent(args[8], 9, name, &inputs) ||
        !extent(args[9], 10, name, &outputs) || !extent(args[10], 11, name, &activation))
        return false;
    if (activation > 3)
        return jaiThrow(vm.cValueError, "gpu_host_dense_backward(): activation must be 0..3");
    const int64_t xs = (int64_t)rows * inputs, ws = (int64_t)inputs * outputs,
                  ys = (int64_t)rows * outputs;
    JaiGpuBuffer *x, *w, *y, *up, *dw, *db, *dx;
    size_t xo, wo, yo, upo, dwo, dbo, dxo;
    if (!sized(args[0], 1, name, xs, false, &x, &xo)) return false;
    if (!sized(args[1], 2, name, ws, false, &w, &wo)) return false;
    if (!sized(args[2], 3, name, ys, false, &y, &yo)) return false;
    if (!sized(args[3], 4, name, ys, false, &up, &upo)) return false;
    if (!sized(args[4], 5, name, ws, true, &dw, &dwo)) return false;
    if (!sized(args[5], 6, name, outputs, true, &db, &dbo)) return false;
    if (!sized(args[6], 7, name, xs, true, &dx, &dxo)) return false;
    if (rows == 0 || inputs == 0 || outputs == 0)
        return jaiThrow(vm.cValueError, "gpu_host_dense_backward(): extents must be positive");
    if (!jaiHostDenseBackward(x, xo, w, wo, y, yo, up, upo, dw, dwo, db, dbo, dx, dxo, rows,
                              inputs, outputs, activation))
        return failed(name);
    *out = NULL_VAL;
    return true;
}

static bool nHostSparseCe(int argc, Value *args, Value *out) {
    (void)argc;
    const char *name = "gpu_host_sparse_ce";
    uint32_t rows, classes;
    if (!extent(args[3], 4, name, &rows) || !extent(args[4], 5, name, &classes)) return false;
    if (rows == 0 || classes == 0)
        return jaiThrow(vm.cValueError, "gpu_host_sparse_ce(): extents must be positive");
    const int64_t count = (int64_t)rows * classes;
    JaiGpuBuffer *logits, *labels, *grad;
    size_t lo, lbo, go;
    if (!sized(args[0], 1, name, count, false, &logits, &lo)) return false;
    if (!sized(args[1], 2, name, rows, false, &labels, &lbo)) return false;
    if (!sized(args[2], 3, name, count, true, &grad, &go)) return false;
    double loss = 0.0;
    uint32_t correct = 0;
    if (!jaiHostSparseCe(logits, lo, labels, lbo, grad, go, rows, classes, &loss, &correct))
        return jaiThrow(vm.cValueError,
                        "gpu_host_sparse_ce(): a label is outside the %u classes, or the "
                        "buffers could not be read", classes);
    ObjList *list = jaiListNew(2);
    if (list == NULL || !jaiListReserveExact(list, 2))
        return jaiThrow(vm.cRuntimeError, "gpu_host_sparse_ce(): out of memory");
    jaiListPut(list, 0, FLOAT_VAL(loss));
    jaiListPut(list, 1, INT_VAL((int64_t)correct));
    list->count = 2;
    list->version++;
    *out = OBJ_VAL(list);
    return true;
}

static bool nHostParamUpdate(int argc, Value *args, Value *out) {
    (void)argc;
    const char *name = "gpu_host_param_update";
    uint32_t count, kind, step;
    if (!extent(args[4], 5, name, &count) || !extent(args[5], 6, name, &kind) ||
        !extent(args[6], 7, name, &step))
        return false;
    if (kind > 4) return jaiThrow(vm.cValueError, "gpu_host_param_update(): kind must be 0..4");
    double settings[5];
    for (int i = 0; i < 5; i++) {
        if (!jaiArgNumber(args[7 + i], 8 + i, name, &settings[i])) return false;
    }
    JaiGpuBuffer *value, *grad, *first, *second;
    size_t vo, go, fo, so;
    if (!sized(args[0], 1, name, count, false, &value, &vo)) return false;
    if (!sized(args[1], 2, name, count, false, &grad, &go)) return false;
    if (!sized(args[2], 3, name, count, true, &first, &fo)) return false;
    if (!sized(args[3], 4, name, count, true, &second, &so)) return false;
    const bool moments = !((kind == 0 || kind == 2) && settings[1] == 0.0);
    const bool adam = kind == 1 || kind == 3 || kind == 4;
    if ((moments && first == NULL) || (adam && second == NULL))
        return jaiThrow(vm.cValueError, "gpu_host_param_update(): this kind needs its moment buffers");
    if (!jaiHostParamUpdate(value, vo, grad, go, first, fo, second, so, count, kind, step,
                            (float)settings[0], (float)settings[1], (float)settings[2],
                            (float)settings[3], (float)settings[4]))
        return failed(name);
    *out = NULL_VAL;
    return true;
}

static bool nHostGatherRows(int argc, Value *args, Value *out) {
    (void)argc;
    const char *name = "gpu_host_gather_rows";
    uint32_t count, dim, vocab;
    if (!extent(args[3], 4, name, &count) || !extent(args[4], 5, name, &dim) ||
        !extent(args[5], 6, name, &vocab))
        return false;
    JaiGpuBuffer *table, *indices, *dest;
    size_t to, io, oo;
    if (!sized(args[0], 1, name, (int64_t)vocab * dim, false, &table, &to)) return false;
    if (!sized(args[1], 2, name, count, false, &indices, &io)) return false;
    if (!sized(args[2], 3, name, (int64_t)count * dim, false, &dest, &oo)) return false;
    if (!jaiHostGatherRows(table, to, indices, io, dest, oo, count, dim, vocab))
        return jaiThrow(vm.cValueError,
                        "gpu_host_gather_rows(): an index is outside the %u rows, or the "
                        "buffers could not be read", vocab);
    *out = NULL_VAL;
    return true;
}

static bool nHostScatterAddRows(int argc, Value *args, Value *out) {
    (void)argc;
    const char *name = "gpu_host_scatter_add_rows";
    uint32_t count, dim, vocab;
    if (!extent(args[3], 4, name, &count) || !extent(args[4], 5, name, &dim) ||
        !extent(args[5], 6, name, &vocab))
        return false;
    JaiGpuBuffer *upstream, *indices, *grad;
    size_t uo, io, go;
    if (!sized(args[0], 1, name, (int64_t)count * dim, false, &upstream, &uo)) return false;
    if (!sized(args[1], 2, name, count, false, &indices, &io)) return false;
    if (!sized(args[2], 3, name, (int64_t)vocab * dim, false, &grad, &go)) return false;
    if (!jaiHostScatterAddRows(upstream, uo, indices, io, grad, go, count, dim, vocab))
        return jaiThrow(vm.cValueError,
                        "gpu_host_scatter_add_rows(): an index is outside the %u rows, or the "
                        "buffers could not be read", vocab);
    *out = NULL_VAL;
    return true;
}

static bool nHostReduce(int argc, Value *args, Value *out) {
    (void)argc;
    const char *name = "gpu_host_reduce";
    uint32_t count, op;
    if (!extent(args[2], 3, name, &count) || !extent(args[3], 4, name, &op)) return false;
    if (count == 0 || op > 2)
        return jaiThrow(vm.cValueError, "gpu_host_reduce(): needs values and an op of 0..2");
    JaiGpuBuffer *x, *dest;
    size_t xo, oo;
    if (!sized(args[0], 1, name, count, false, &x, &xo)) return false;
    if (!sized(args[1], 2, name, 1, false, &dest, &oo)) return false;
    if (!jaiHostReduce(x, xo, count, op, dest, oo)) return failed(name);
    *out = NULL_VAL;
    return true;
}

static bool nHostSoftmaxRows(int argc, Value *args, Value *out) {
    (void)argc;
    const char *name = "gpu_host_softmax_rows";
    uint32_t rows, columns;
    if (!extent(args[2], 3, name, &rows) || !extent(args[3], 4, name, &columns)) return false;
    const int64_t count = (int64_t)rows * columns;
    JaiGpuBuffer *x, *dest;
    size_t xo, oo;
    if (!sized(args[0], 1, name, count, false, &x, &xo)) return false;
    if (!sized(args[1], 2, name, count, false, &dest, &oo)) return false;
    if (!jaiHostSoftmaxRows(x, xo, dest, oo, rows, columns)) return failed(name);
    *out = NULL_VAL;
    return true;
}

static bool nHostArgmaxRows(int argc, Value *args, Value *out) {
    (void)argc;
    const char *name = "gpu_host_argmax_rows";
    uint32_t rows, columns;
    if (!extent(args[1], 2, name, &rows) || !extent(args[2], 3, name, &columns)) return false;
    if (rows > INT_MAX) return jaiThrow(vm.cValueError, "gpu_host_argmax_rows(): too many rows");
    JaiGpuBuffer *x;
    size_t xo;
    if (!sized(args[0], 1, name, (int64_t)rows * columns, false, &x, &xo)) return false;
    int64_t *picks = JAI_ALLOC(int64_t, rows == 0 ? 1 : rows);
    if (!jaiHostArgmaxRows(x, xo, rows, columns, picks)) {
        JAI_FREE_ARRAY(int64_t, picks, rows == 0 ? 1 : rows);
        return failed(name);
    }
    ObjList *list = jaiListNew((int)rows);
    if (list != NULL && jaiListReserveExact(list, (int)rows)) {
        for (uint32_t i = 0; i < rows; i++) jaiListPut(list, i, INT_VAL(picks[i]));
        list->count = (int)rows;
        list->version++;
    }
    JAI_FREE_ARRAY(int64_t, picks, rows == 0 ? 1 : rows);
    *out = OBJ_VAL(list);
    return true;
}

static double *squareOf(Value v, int index, const char *fnName, int64_t n) {
    ObjList *list;
    if (!jaiArgList(v, index, fnName, &list)) return NULL;
    if ((int64_t)list->count != n * n) {
        (void)jaiThrow(vm.cValueError, "%s(): %d values do not make a %lld-wide square",
                       fnName, list->count, (long long)n);
        return NULL;
    }
    double *values = JAI_ALLOC(double, n * n);
    for (int64_t i = 0; i < n * n; i++) {
        double number;
        if (!jaiArgNumber(jaiListGet(list, (int)i), index, fnName, &number)) {
            JAI_FREE_ARRAY(double, values, n * n);
            return NULL;
        }
        values[i] = number;
    }
    return values;
}

static ObjList *floatList(const double *values, int64_t count) {
    ObjList *list = jaiListNew((int)count);
    if (list == NULL || !jaiListReserveExact(list, (int)count)) return list;
    for (int64_t i = 0; i < count; i++) jaiListPut(list, i, FLOAT_VAL(values[i]));
    list->count = (int)count;
    list->version++;
    return list;
}

static bool squareExtent(Value v, const char *fnName, int64_t *n) {
    if (!jaiArgInt(v, 2, fnName, n)) return false;
    if (*n <= 0 || *n > 46340)
        return jaiThrow(vm.cValueError, "%s(): side %lld is out of range", fnName,
                        (long long)*n);
    return true;
}

static bool nHostLuFactor(int argc, Value *args, Value *out) {
    (void)argc;
    const char *name = "gpu_host_lu_factor";
    int64_t n;
    if (!squareExtent(args[1], name, &n)) return false;
    double *values = squareOf(args[0], 1, name, n);
    if (values == NULL) return false;
    int *pivots = JAI_ALLOC(int, n);
    const int info = jaiHostLuFactor(values, (int)n, pivots);
    if (info < 0) {
        JAI_FREE_ARRAY(double, values, n * n);
        JAI_FREE_ARRAY(int, pivots, n);
        return jaiThrow(vm.cRuntimeError, "gpu_host_lu_factor(): LAPACK refused the matrix");
    }
    ObjList *factors = floatList(values, n * n);
    jaiPushRoot(OBJ_VAL(factors));
    ObjList *rows = jaiListNew((int)n);
    jaiPushRoot(OBJ_VAL(rows));
    if (rows != NULL && jaiListReserveExact(rows, (int)n)) {
        for (int64_t i = 0; i < n; i++) jaiListPut(rows, i, INT_VAL(pivots[i]));
        rows->count = (int)n;
        rows->version++;
    }
    ObjList *pair = jaiListNew(2);
    if (pair != NULL && jaiListReserveExact(pair, 2)) {
        jaiListPut(pair, 0, OBJ_VAL(factors));
        jaiListPut(pair, 1, OBJ_VAL(rows));
        pair->count = 2;
        pair->version++;
    }
    jaiPopRoot();
    jaiPopRoot();
    JAI_FREE_ARRAY(double, values, n * n);
    JAI_FREE_ARRAY(int, pivots, n);
    *out = OBJ_VAL(pair);
    return true;
}

static bool nHostLuSolve(int argc, Value *args, Value *out) {
    (void)argc;
    const char *name = "gpu_host_lu_solve";
    int64_t n, wide;
    if (!squareExtent(args[2], name, &n)) return false;
    if (!jaiArgInt(args[4], 5, name, &wide)) return false;
    if (wide <= 0 || wide > INT_MAX / n)
        return jaiThrow(vm.cValueError, "gpu_host_lu_solve(): %lld columns is out of range",
                        (long long)wide);
    ObjList *rows;
    if (!jaiArgList(args[1], 2, name, &rows)) return false;
    if ((int64_t)rows->count != n)
        return jaiThrow(vm.cValueError, "gpu_host_lu_solve(): %d pivots for a %lld-wide matrix",
                        rows->count, (long long)n);
    ObjList *rhs;
    if (!jaiArgList(args[3], 4, name, &rhs)) return false;
    if ((int64_t)rhs->count != n * wide)
        return jaiThrow(vm.cValueError, "gpu_host_lu_solve(): %d values are not %lld rows of %lld",
                        rhs->count, (long long)n, (long long)wide);
    int *pivots = JAI_ALLOC(int, n);
    for (int64_t i = 0; i < n; i++) {
        int64_t row;
        if (!jaiArgInt(jaiListGet(rows, (int)i), 2, name, &row)) {
            JAI_FREE_ARRAY(int, pivots, n);
            return false;
        }
        pivots[i] = (int)row;
    }
    double *factors = squareOf(args[0], 1, name, n);
    if (factors == NULL) {
        JAI_FREE_ARRAY(int, pivots, n);
        return false;
    }
    double *values = JAI_ALLOC(double, n * wide);
    bool ok = true;
    for (int64_t i = 0; i < n * wide && ok; i++) {
        ok = jaiArgNumber(jaiListGet(rhs, (int)i), 4, name, &values[i]);
    }
    if (ok) jaiHostLuSolve(factors, pivots, (int)n, values, (int)wide);
    ObjList *result = ok ? floatList(values, n * wide) : NULL;
    JAI_FREE_ARRAY(double, factors, n * n);
    JAI_FREE_ARRAY(double, values, n * wide);
    JAI_FREE_ARRAY(int, pivots, n);
    if (!ok) return false;
    *out = OBJ_VAL(result);
    return true;
}

static bool nHostCholesky(int argc, Value *args, Value *out) {
    (void)argc;
    const char *name = "gpu_host_cholesky";
    int64_t n;
    if (!squareExtent(args[1], name, &n)) return false;
    double *values = squareOf(args[0], 1, name, n);
    if (values == NULL) return false;
    const int info = jaiHostCholesky(values, (int)n);
    if (info < 0) {
        JAI_FREE_ARRAY(double, values, n * n);
        return jaiThrow(vm.cRuntimeError, "gpu_host_cholesky(): LAPACK refused the matrix");
    }
    ObjList *factor = floatList(values, info > 0 ? 0 : n * n);
    JAI_FREE_ARRAY(double, values, n * n);
    jaiPushRoot(OBJ_VAL(factor));
    ObjList *pair = jaiListNew(2);
    if (pair != NULL && jaiListReserveExact(pair, 2)) {
        jaiListPut(pair, 0, OBJ_VAL(factor));
        jaiListPut(pair, 1, INT_VAL(info - 1));
        pair->count = 2;
        pair->version++;
    }
    jaiPopRoot();
    *out = OBJ_VAL(pair);
    return true;
}

static double *matrixOf(Value v, int index, const char *fnName, int64_t count) {
    ObjList *list;
    if (!jaiArgList(v, index, fnName, &list)) return NULL;
    if ((int64_t)list->count != count) {
        (void)jaiThrow(vm.cValueError, "%s(): %d values where %lld were expected", fnName,
                       list->count, (long long)count);
        return NULL;
    }
    double *values = JAI_ALLOC(double, count == 0 ? 1 : count);
    for (int64_t i = 0; i < count; i++) {
        if (!jaiArgNumber(jaiListGet(list, (int)i), index, fnName, &values[i])) {
            JAI_FREE_ARRAY(double, values, count == 0 ? 1 : count);
            return NULL;
        }
    }
    return values;
}

static bool sides(Value rowsV, Value columnsV, const char *fnName, int64_t *m, int64_t *n) {
    if (!jaiArgInt(rowsV, 2, fnName, m) || !jaiArgInt(columnsV, 3, fnName, n)) return false;
    if (*m <= 0 || *n <= 0 || *m > INT_MAX / *n || *m * *m > INT_MAX || *n * *n > INT_MAX)
        return jaiThrow(vm.cValueError, "%s(): a %lld x %lld matrix is out of range", fnName,
                        (long long)*m, (long long)*n);
    return true;
}

static Value listsOf(double **parts, const int64_t *counts, int many) {
    ObjList *result = jaiListNew(many);
    jaiPushRoot(OBJ_VAL(result));
    if (result != NULL && jaiListReserveExact(result, many)) {
        for (int i = 0; i < many; i++) {
            ObjList *part = floatList(parts[i], counts[i]);
            jaiListPut(result, i, OBJ_VAL(part));
            result->count = i + 1;
        }
        result->version++;
    }
    jaiPopRoot();
    return OBJ_VAL(result);
}

static bool nHostSvd(int argc, Value *args, Value *out) {
    (void)argc;
    const char *name = "gpu_host_svd";
    int64_t m, n;
    bool full, vectors;
    if (!sides(args[1], args[2], name, &m, &n)) return false;
    if (!jaiArgBool(args[3], 4, name, &full) || !jaiArgBool(args[4], 5, name, &vectors))
        return false;
    double *values = matrixOf(args[0], 1, name, m * n);
    if (values == NULL) return false;
    const int64_t k = m < n ? m : n;
    const int64_t uCount = vectors ? m * (full ? m : k) : 0;
    const int64_t vCount = vectors ? (full ? n : k) * n : 0;
    double *u = JAI_ALLOC(double, uCount + 1), *s = JAI_ALLOC(double, k),
           *vt = JAI_ALLOC(double, vCount + 1);
    const int info = jaiHostSvd(values, (int)m, (int)n, full, vectors, u, s, vt);
    double *parts[3] = {u, s, vt};
    const int64_t counts[3] = {uCount, k, vCount};
    *out = info == 0 ? listsOf(parts, counts, 3) : NULL_VAL;
    JAI_FREE_ARRAY(double, values, m * n);
    JAI_FREE_ARRAY(double, u, uCount + 1);
    JAI_FREE_ARRAY(double, s, k);
    JAI_FREE_ARRAY(double, vt, vCount + 1);
    return true;
}

static bool nHostQr(int argc, Value *args, Value *out) {
    (void)argc;
    const char *name = "gpu_host_qr";
    int64_t m, n;
    bool complete;
    if (!sides(args[1], args[2], name, &m, &n)) return false;
    if (!jaiArgBool(args[3], 4, name, &complete)) return false;
    double *values = matrixOf(args[0], 1, name, m * n);
    if (values == NULL) return false;
    const int64_t wide = complete ? m : (m < n ? m : n);
    double *q = JAI_ALLOC(double, m * wide), *r = JAI_ALLOC(double, wide * n);
    const int info = jaiHostQr(values, (int)m, (int)n, complete, q, r);
    double *parts[2] = {q, r};
    const int64_t counts[2] = {m * wide, wide * n};
    *out = info == 0 ? listsOf(parts, counts, 2) : NULL_VAL;
    JAI_FREE_ARRAY(double, values, m * n);
    JAI_FREE_ARRAY(double, q, m * wide);
    JAI_FREE_ARRAY(double, r, wide * n);
    return true;
}

static bool hostEigen(Value *args, Value *out, const char *name, bool symmetric) {
    int64_t n;
    bool vectors;
    if (!squareExtent(args[1], name, &n)) return false;
    if (!jaiArgBool(args[2], 3, name, &vectors)) return false;
    double *values = squareOf(args[0], 1, name, n);
    if (values == NULL) return false;
    const int64_t vCount = vectors ? n * n : 0;
    double *w = JAI_ALLOC(double, n), *v = JAI_ALLOC(double, vCount + 1);
    const int info = symmetric ? jaiHostEigh(values, (int)n, vectors, w, v)
                               : jaiHostEig(values, (int)n, vectors, w, v);
    double *parts[2] = {w, v};
    const int64_t counts[2] = {n, vCount};
    *out = info == 0 ? listsOf(parts, counts, 2) : NULL_VAL;
    JAI_FREE_ARRAY(double, values, n * n);
    JAI_FREE_ARRAY(double, w, n);
    JAI_FREE_ARRAY(double, v, vCount + 1);
    return true;
}

static bool nHostEigh(int argc, Value *args, Value *out) {
    (void)argc;
    return hostEigen(args, out, "gpu_host_eigh", true);
}

static bool nHostEig(int argc, Value *args, Value *out) {
    (void)argc;
    return hostEigen(args, out, "gpu_host_eig", false);
}

void jaiRegisterHostPrimitives(void) {
    jaiDefineNative("__prim__.gpu_host_available",      nHostAvailable,     0, 0);
    jaiDefineNative("__prim__.gpu_buffer_settled",  nGpuBufferSettled,  1, 1);
    jaiDefineNative("__prim__.gpu_buffer_pending",  nGpuBufferPending,  1, 1);
    jaiDefineNative("__prim__.gpu_host_gemm",           nHostGemm,          11, 11);
    jaiDefineNative("__prim__.gpu_host_dense_backward", nHostDenseBackward, 11, 11);
    jaiDefineNative("__prim__.gpu_host_sparse_ce",      nHostSparseCe,      5, 5);
    jaiDefineNative("__prim__.gpu_host_param_update",   nHostParamUpdate,   12, 12);
    jaiDefineNative("__prim__.gpu_host_gather_rows",    nHostGatherRows,    6, 6);
    jaiDefineNative("__prim__.gpu_host_scatter_add_rows", nHostScatterAddRows, 6, 6);
    jaiDefineNative("__prim__.gpu_host_reduce",         nHostReduce,        4, 4);
    jaiDefineNative("__prim__.gpu_host_svd",            nHostSvd,           5, 5);
    jaiDefineNative("__prim__.gpu_host_qr",             nHostQr,            4, 4);
    jaiDefineNative("__prim__.gpu_host_eigh",           nHostEigh,          3, 3);
    jaiDefineNative("__prim__.gpu_host_eig",            nHostEig,           3, 3);
    jaiDefineNative("__prim__.gpu_host_softmax_rows",   nHostSoftmaxRows,   4, 4);
    jaiDefineNative("__prim__.gpu_host_argmax_rows",    nHostArgmaxRows,    3, 3);
    jaiDefineNative("__prim__.gpu_host_lu_factor",      nHostLuFactor,      2, 2);
    jaiDefineNative("__prim__.gpu_host_lu_solve",       nHostLuSolve,       5, 5);
    jaiDefineNative("__prim__.gpu_host_cholesky",       nHostCholesky,      2, 2);
}
