// Stand-ins for the windowing and GPU surface on platforms that lack it.
// Also the fallback when the Apple code is a separate image (JAI_NATIVE_SPLIT).

#if defined(JAI_NATIVE_SPLIT) && !defined(JAI_NATIVE_STUB_PROBE)
#include "gen/native_rename.h"
#endif

#include "native/native.h"

typedef int JaiNativeStubsUnit;

#if !defined(__APPLE__) || defined(JAI_NATIVE_SPLIT) || defined(JAI_NATIVE_STUB_PROBE)

#include <math.h>

bool jaiGuiAvailable(void) {
    return false;
}

JaiWindow *jaiWindowOpen(int width, int height, const char *title, int targetFPS) {
    (void)width;
    (void)height;
    (void)title;
    (void)targetFPS;
    return NULL;
}

void jaiWindowClose(JaiWindow *w) {
    (void)w;
}

uint32_t *jaiWindowPixels(JaiWindow *w, int *outWidth, int *outHeight) {
    (void)w;
    if (outWidth != NULL) *outWidth = 0;
    if (outHeight != NULL) *outHeight = 0;
    return NULL;
}

void jaiWindowPresent(JaiWindow *w) {
    (void)w;
}

bool jaiWindowPoll(JaiWindow *w) {
    (void)w;
    return false;
}

double jaiWindowDeltaTime(JaiWindow *w) {
    (void)w;
    return 0.0;
}

double jaiWindowFPS(JaiWindow *w) {
    (void)w;
    return 0.0;
}

void jaiWindowMousePos(JaiWindow *w, double *x, double *y) {
    (void)w;
    if (x != NULL) *x = 0.0;
    if (y != NULL) *y = 0.0;
}

bool jaiWindowMouseDown(JaiWindow *w, int button) {
    (void)w;
    (void)button;
    return false;
}

bool jaiWindowKeyDown(JaiWindow *w, int hidCode) {
    (void)w;
    (void)hidCode;
    return false;
}

int jaiWindowKeyFromPlatform(int platformCode) {
    (void)platformCode;
    return 0;
}

JaiWindow *jaiWindowTestWindow(void) {
    return NULL;
}

void jaiWindowTestInjectKey(int platformCode, bool down, bool repeat) {
    (void)platformCode;
    (void)down;
    (void)repeat;
}

int jaiWindowDrainEvents(JaiWindow *w, JaiWindowEvent *out, int max) {
    (void)w;
    (void)out;
    (void)max;
    return 0;
}

void jaiWindowSetTitle(JaiWindow *w, const char *title) {
    (void)w;
    (void)title;
}

bool jaiGpuAvailable(void) {
    return false;
}

const char *jaiGpuDeviceName(void) {
    return "none";
}

int jaiGpuDeviceCount(void) {
    return 0;
}

bool jaiGpuSetDevice(int index) {
    (void)index;
    return false;
}

void jaiGpuSetMixedPrecision(bool enabled) {
    (void)enabled;
}

bool jaiGpuMixedPrecision(void) {
    return false;
}

JaiGpuBuffer *jaiGpuAlloc(size_t bytes) {
    (void)bytes;
    return NULL;
}

void jaiGpuFree(JaiGpuBuffer *b) {
    (void)b;
}

bool jaiGpuUpload(JaiGpuBuffer *b, const void *src, size_t bytes, size_t offset) {
    (void)b;
    (void)src;
    (void)bytes;
    (void)offset;
    return false;
}

bool jaiGpuUploadU8(JaiGpuBuffer *b, const uint8_t *src, size_t count,
                    size_t offset, float scale) {
    (void)b;
    (void)src;
    (void)count;
    (void)offset;
    (void)scale;
    return false;
}

const float *jaiGpuMapRead(JaiGpuBuffer *b, size_t elementOffset, size_t count) {
    (void)b; (void)elementOffset; (void)count; return NULL;
}

bool jaiGpuDownloadU8(JaiGpuBuffer *b, uint8_t *dst, size_t count,
                      size_t offset, float scale) {
    (void)b;
    (void)dst;
    (void)count;
    (void)offset;
    (void)scale;
    return false;
}

bool jaiGpuFillUniform(JaiGpuBuffer *b, size_t elementOffset, size_t count,
                       float low, float high, uint64_t seed) {
    (void)b;
    (void)elementOffset;
    (void)count;
    (void)low;
    (void)high;
    (void)seed;
    return false;
}

bool jaiGpuFillZero(JaiGpuBuffer *b, size_t elementOffset, size_t count) {
    (void)b;
    (void)elementOffset;
    (void)count;
    return false;
}

JaiGpuKernel *jaiGpuCompile(const char *source, const char *entryPoint,
                            char *errBuf, size_t errBufSize) {
    (void)source;
    (void)entryPoint;
    if (errBuf != NULL && errBufSize > 0) {
        snprintf(errBuf, errBufSize, "no GPU device is available on this platform");
    }
    return NULL;
}

void jaiGpuKernelFree(JaiGpuKernel *k) {
    (void)k;
}

int jaiGpuMaxThreadsPerGroup(JaiGpuKernel *k) {
    (void)k;
    return 0;
}

void *jaiGpuArrayNew(size_t bytes, void **contents) {
    (void)bytes;
    (void)contents;
    return NULL;
}

void jaiGpuArrayFree(void *buffer) {
    (void)buffer;
}

JaiGpuKernel *jaiGpuCompileSafe(const char *source, const char *entryPoint,
                                char *errBuf, size_t errBufSize) {
    return jaiGpuCompile(source, entryPoint, errBuf, errBufSize);
}

int jaiGpuLaunch(JaiGpuKernel *k, void *const *buffers, int count, const void *params,
                 size_t paramBytes, const uint32_t *dims, int dimCount,
                 const uint32_t *group, int groupCount, char *errBuf, size_t errBufSize) {
    (void)k;
    (void)buffers;
    (void)count;
    (void)params;
    (void)paramBytes;
    (void)dims;
    (void)dimCount;
    (void)group;
    (void)groupCount;
    if (errBuf != NULL && errBufSize > 0) {
        snprintf(errBuf, errBufSize, "no GPU device is available on this platform");
    }
    return -1;
}

bool jaiGpuLaunchWait(int slot, uint32_t *words, char *errBuf, size_t errBufSize) {
    (void)slot;
    (void)words;
    if (errBuf != NULL && errBufSize > 0) {
        snprintf(errBuf, errBufSize, "no GPU device is available on this platform");
    }
    return false;
}

int jaiGpuLaunchDone(int slot) {
    (void)slot;
    return -1;
}

bool jaiGpuDispatch(JaiGpuKernel *k, JaiGpuBuffer **buffers, int count,
                    const uint32_t *scalars, int scalarCount,
                    int threads, int groupSize, const size_t *byteOffsets) {
    (void)k;
    (void)buffers;
    (void)count;
    (void)scalars;
    (void)scalarCount;
    (void)threads;
    (void)groupSize;
    (void)byteOffsets;
    return false;
}

bool jaiGpuDispatchAsync(JaiGpuKernel *k, JaiGpuBuffer **buffers, int count,
                         const uint32_t *scalars, int scalarCount,
                         int threads, int groupSize, const size_t *byteOffsets) {
    return jaiGpuDispatch(k, buffers, count, scalars, scalarCount, threads,
                          groupSize, byteOffsets);
}

bool jaiGpuDispatchTableAsync(JaiGpuKernel *k, JaiGpuBuffer **buffers,
                              const size_t *byteOffsets, int count,
                              JaiGpuBuffer **table, const size_t *tableOffsets,
                              int tableCount, const uint32_t *words, int wordCount,
                              int threads, int groupSize) {
    (void)k; (void)buffers; (void)byteOffsets; (void)count; (void)table;
    (void)tableOffsets; (void)tableCount; (void)words; (void)wordCount;
    (void)threads; (void)groupSize;
    return false;
}

bool jaiGpuFlush(void) {
    return true;
}

bool jaiGpuSynchronize(void) {
    return false;
}

const char *jaiGpuTakeError(void) {
    return "";
}

float *jaiGpuMapWrite(JaiGpuBuffer *b, size_t elementOffset, size_t count) {
    (void)b;
    (void)elementOffset;
    (void)count;
    return NULL;
}

bool jaiGpuWaitFor(JaiGpuBuffer *b) {
    (void)b;
    return false;
}

void jaiGpuBufferMark(JaiGpuBuffer *b) {
    (void)b;
}

void *jaiGpuTensorDataAt(JaiGpuBuffer *b, size_t offset, void *shape) {
    (void)b;
    (void)offset;
    (void)shape;
    return NULL;
}

bool jaiGpuMatMulBuffers(JaiGpuBuffer *a, size_t aOffset, JaiGpuBuffer *b,
                         size_t bOffset, JaiGpuBuffer *out, size_t outOffset,
                         uint32_t m, uint32_t k, uint32_t n, bool transA,
                         bool transB, bool useHalf) {
    (void)useHalf;
    (void)a;
    (void)aOffset;
    (void)b;
    (void)bOffset;
    (void)out;
    (void)outOffset;
    (void)m;
    (void)k;
    (void)n;
    (void)transA;
    (void)transB;
    return false;
}

bool jaiGpuMhaPacked(JaiGpuBuffer *q, size_t qOff, JaiGpuBuffer *k, size_t kOff,
                     JaiGpuBuffer *v, size_t vOff, JaiGpuBuffer *out, size_t outOff,
                     uint32_t seq, uint32_t kvSeq, uint32_t heads, uint32_t hd, float scale,
                     bool causal) {
    (void)kvSeq;
    (void)causal;
    (void)q;
    (void)qOff;
    (void)k;
    (void)kOff;
    (void)v;
    (void)vOff;
    (void)out;
    (void)outOff;
    (void)seq;
    (void)heads;
    (void)hd;
    (void)scale;
    return false;
}

bool jaiGpuConv2dBuffers(JaiGpuBuffer *input, size_t inputOffset,
                         JaiGpuBuffer *weights, size_t weightsOffset,
                         JaiGpuBuffer *bias, size_t biasOffset,
                         JaiGpuBuffer *out, size_t outOffset,
                         uint32_t n, uint32_t h, uint32_t w, uint32_t cin,
                         uint32_t cout, uint32_t kh, uint32_t kw,
                         uint32_t sh, uint32_t sw, uint32_t ph, uint32_t pw,
                         uint32_t activation, uint32_t layout) {
    (void)layout;
    (void)input;
    (void)inputOffset;
    (void)weights;
    (void)weightsOffset;
    (void)bias;
    (void)biasOffset;
    (void)out;
    (void)outOffset;
    (void)n;
    (void)h;
    (void)w;
    (void)cin;
    (void)cout;
    (void)kh;
    (void)kw;
    (void)sh;
    (void)sw;
    (void)ph;
    (void)pw;
    (void)activation;
    return false;
}

static bool stubConvGradient(JaiGpuBuffer *grad, size_t gradOffset,
                             JaiGpuBuffer *other, size_t otherOffset,
                             JaiGpuBuffer *out, size_t outOffset,
                             uint32_t n, uint32_t h, uint32_t w, uint32_t cin,
                             uint32_t cout, uint32_t kh, uint32_t kw,
                             uint32_t sh, uint32_t sw, uint32_t ph, uint32_t pw) {
    (void)grad;
    (void)gradOffset;
    (void)other;
    (void)otherOffset;
    (void)out;
    (void)outOffset;
    (void)n;
    (void)h;
    (void)w;
    (void)cin;
    (void)cout;
    (void)kh;
    (void)kw;
    (void)sh;
    (void)sw;
    (void)ph;
    (void)pw;
    return false;
}

bool jaiGpuConv2dDataGradBuffers(JaiGpuBuffer *grad, size_t gradOffset,
                                 JaiGpuBuffer *weights, size_t weightsOffset,
                                 JaiGpuBuffer *out, size_t outOffset,
                                 uint32_t n, uint32_t h, uint32_t w, uint32_t cin,
                                 uint32_t cout, uint32_t kh, uint32_t kw,
                                 uint32_t sh, uint32_t sw, uint32_t ph, uint32_t pw) {
    return stubConvGradient(grad, gradOffset, weights, weightsOffset, out, outOffset,
                            n, h, w, cin, cout, kh, kw, sh, sw, ph, pw);
}

bool jaiGpuConv2dWeightsGradBuffers(JaiGpuBuffer *grad, size_t gradOffset,
                                    JaiGpuBuffer *input, size_t inputOffset,
                                    JaiGpuBuffer *out, size_t outOffset,
                                    uint32_t n, uint32_t h, uint32_t w, uint32_t cin,
                                    uint32_t cout, uint32_t kh, uint32_t kw,
                                    uint32_t sh, uint32_t sw, uint32_t ph, uint32_t pw) {
    return stubConvGradient(grad, gradOffset, input, inputOffset, out, outOffset,
                            n, h, w, cin, cout, kh, kw, sh, sw, ph, pw);
}

bool jaiGpuMlpSgdStep(JaiGpuBuffer *x, size_t xOff, JaiGpuBuffer *w1, size_t w1Off,
                      JaiGpuBuffer *b1, size_t b1Off, JaiGpuBuffer *w2, size_t w2Off,
                      JaiGpuBuffer *b2, size_t b2Off, JaiGpuBuffer *labels, size_t labOff,
                      JaiGpuBuffer *lossAcc, size_t lossOff, JaiGpuBuffer *correctAcc,
                      size_t correctOff, uint32_t batch, uint32_t inputs, uint32_t hidden,
                      uint32_t classes, float lr) {
    (void)x;
    (void)xOff;
    (void)w1;
    (void)w1Off;
    (void)b1;
    (void)b1Off;
    (void)w2;
    (void)w2Off;
    (void)b2;
    (void)b2Off;
    (void)labels;
    (void)labOff;
    (void)lossAcc;
    (void)lossOff;
    (void)correctAcc;
    (void)correctOff;
    (void)batch;
    (void)inputs;
    (void)hidden;
    (void)classes;
    (void)lr;
    return false;
}

bool jaiGpuMlpBwdStep(JaiGpuBuffer *x, size_t xOff, JaiGpuBuffer *w1, size_t w1Off,
                      JaiGpuBuffer *b1, size_t b1Off, JaiGpuBuffer *w2, size_t w2Off,
                      JaiGpuBuffer *b2, size_t b2Off, JaiGpuBuffer *labels, size_t labOff,
                      JaiGpuBuffer *gW1, size_t gW1Off, JaiGpuBuffer *gB1, size_t gB1Off,
                      JaiGpuBuffer *gW2, size_t gW2Off, JaiGpuBuffer *gB2, size_t gB2Off,
                      JaiGpuBuffer *lossAcc, size_t lossOff, JaiGpuBuffer *correctAcc,
                      size_t correctOff, uint32_t batch, uint32_t inputs, uint32_t hidden,
                      uint32_t classes) {
    (void)x;
    (void)xOff;
    (void)w1;
    (void)w1Off;
    (void)b1;
    (void)b1Off;
    (void)w2;
    (void)w2Off;
    (void)b2;
    (void)b2Off;
    (void)labels;
    (void)labOff;
    (void)gW1;
    (void)gW1Off;
    (void)gB1;
    (void)gB1Off;
    (void)gW2;
    (void)gW2Off;
    (void)gB2;
    (void)gB2Off;
    (void)lossAcc;
    (void)lossOff;
    (void)correctAcc;
    (void)correctOff;
    (void)batch;
    (void)inputs;
    (void)hidden;
    (void)classes;
    return false;
}

bool jaiGpuMlpSgdEpoch(JaiGpuBuffer *x, size_t xOff, JaiGpuBuffer *w1, size_t w1Off,
                       JaiGpuBuffer *b1, size_t b1Off, JaiGpuBuffer *w2, size_t w2Off,
                       JaiGpuBuffer *b2, size_t b2Off, JaiGpuBuffer *labels, size_t labOff,
                       JaiGpuBuffer *lossAcc, size_t lossOff, JaiGpuBuffer *correctAcc,
                       size_t correctOff, uint32_t samples, uint32_t batch,
                       uint32_t inputs, uint32_t hidden, uint32_t classes, float lr,
                       uint32_t flushEvery, uint32_t *processed) {
    (void)x; (void)xOff; (void)w1; (void)w1Off; (void)b1; (void)b1Off;
    (void)w2; (void)w2Off; (void)b2; (void)b2Off; (void)labels; (void)labOff;
    (void)lossAcc; (void)lossOff; (void)correctAcc; (void)correctOff;
    (void)samples; (void)batch; (void)inputs; (void)hidden; (void)classes;
    (void)lr; (void)flushEvery;
    if (processed != NULL) *processed = 0;
    return false;
}

bool jaiGpuMlp3SgdStep(JaiGpuBuffer *x, size_t xOff, JaiGpuBuffer *w1, size_t w1Off,
                       JaiGpuBuffer *b1, size_t b1Off, JaiGpuBuffer *w2, size_t w2Off,
                       JaiGpuBuffer *b2, size_t b2Off, JaiGpuBuffer *w3, size_t w3Off,
                       JaiGpuBuffer *b3, size_t b3Off, JaiGpuBuffer *w4, size_t w4Off,
                       JaiGpuBuffer *b4, size_t b4Off, JaiGpuBuffer *labels, size_t labOff,
                       JaiGpuBuffer *lossAcc, size_t lossOff, JaiGpuBuffer *correctAcc,
                       size_t correctOff,                        uint32_t batch, uint32_t inputs, uint32_t hidden1,
                       uint32_t hidden2, uint32_t hidden3, uint32_t classes, float lr) {
    (void)x; (void)xOff; (void)w1; (void)w1Off; (void)b1; (void)b1Off;
    (void)w2; (void)w2Off; (void)b2; (void)b2Off; (void)w3; (void)w3Off;
    (void)b3; (void)b3Off; (void)w4; (void)w4Off; (void)b4; (void)b4Off;
    (void)labels; (void)labOff; (void)lossAcc; (void)lossOff; (void)correctAcc;
    (void)correctOff; (void)batch; (void)inputs; (void)hidden1; (void)hidden2;
    (void)hidden3; (void)classes; (void)lr;
    return false;
}

bool jaiGpuMlp3SgdEpoch(JaiGpuBuffer *x, size_t xOff, JaiGpuBuffer *w1, size_t w1Off,
                        JaiGpuBuffer *b1, size_t b1Off, JaiGpuBuffer *w2, size_t w2Off,
                        JaiGpuBuffer *b2, size_t b2Off, JaiGpuBuffer *w3, size_t w3Off,
                        JaiGpuBuffer *b3, size_t b3Off, JaiGpuBuffer *w4, size_t w4Off,
                        JaiGpuBuffer *b4, size_t b4Off, JaiGpuBuffer *labels, size_t labOff,
                        JaiGpuBuffer *lossAcc, size_t lossOff, JaiGpuBuffer *correctAcc,
                        size_t correctOff, uint32_t samples, uint32_t batch,
                        uint32_t inputs, uint32_t hidden1, uint32_t hidden2,
                        uint32_t hidden3, uint32_t classes, float lr,
                        uint32_t flushEvery, uint32_t *processed) {
    (void)x; (void)xOff; (void)w1; (void)w1Off; (void)b1; (void)b1Off;
    (void)w2; (void)w2Off; (void)b2; (void)b2Off; (void)w3; (void)w3Off;
    (void)b3; (void)b3Off; (void)w4; (void)w4Off; (void)b4; (void)b4Off;
    (void)labels; (void)labOff; (void)lossAcc; (void)lossOff; (void)correctAcc;
    (void)correctOff; (void)samples; (void)batch; (void)inputs; (void)hidden1;
    (void)hidden2; (void)hidden3; (void)classes; (void)lr; (void)flushEvery;
    if (processed != NULL) *processed = 0;
    return false;
}

bool jaiGpuMlp3BwdStep(JaiGpuBuffer *x, size_t xOff, JaiGpuBuffer *w1, size_t w1Off,
                       JaiGpuBuffer *b1, size_t b1Off, JaiGpuBuffer *w2, size_t w2Off,
                       JaiGpuBuffer *b2, size_t b2Off, JaiGpuBuffer *w3, size_t w3Off,
                       JaiGpuBuffer *b3, size_t b3Off, JaiGpuBuffer *w4, size_t w4Off,
                       JaiGpuBuffer *b4, size_t b4Off, JaiGpuBuffer *labels, size_t labOff,
                       JaiGpuBuffer *gW1, size_t gW1Off, JaiGpuBuffer *gB1, size_t gB1Off,
                       JaiGpuBuffer *gW2, size_t gW2Off, JaiGpuBuffer *gB2, size_t gB2Off,
                       JaiGpuBuffer *gW3, size_t gW3Off, JaiGpuBuffer *gB3, size_t gB3Off,
                       JaiGpuBuffer *gW4, size_t gW4Off, JaiGpuBuffer *gB4, size_t gB4Off,
                       JaiGpuBuffer *lossAcc, size_t lossOff, JaiGpuBuffer *correctAcc,
                       size_t correctOff, uint32_t batch, uint32_t inputs, uint32_t hidden1,
                       uint32_t hidden2, uint32_t hidden3, uint32_t classes) {
    (void)x; (void)xOff; (void)w1; (void)w1Off; (void)b1; (void)b1Off;
    (void)w2; (void)w2Off; (void)b2; (void)b2Off; (void)w3; (void)w3Off;
    (void)b3; (void)b3Off; (void)w4; (void)w4Off; (void)b4; (void)b4Off;
    (void)labels; (void)labOff; (void)gW1; (void)gW1Off; (void)gB1; (void)gB1Off;
    (void)gW2; (void)gW2Off; (void)gB2; (void)gB2Off; (void)gW3; (void)gW3Off;
    (void)gB3; (void)gB3Off; (void)gW4; (void)gW4Off; (void)gB4; (void)gB4Off;
    (void)lossAcc; (void)lossOff; (void)correctAcc; (void)correctOff;
    (void)batch; (void)inputs; (void)hidden1; (void)hidden2; (void)hidden3; (void)classes;
    return false;
}

bool jaiGpuLabelsValid(JaiGpuBuffer *labels, size_t offset, uint32_t count,
                       uint32_t classes) {
    (void)labels;
    (void)offset;
    (void)count;
    (void)classes;
    return false;
}

static double compensatedSum(const double *values, size_t n) {
    double total = 0.0;
    double correction = 0.0;
    for (size_t i = 0; i < n; i++) {
        double value = values[i];
        double next = total + value;
        if (fabs(total) >= fabs(value)) {
            correction += (total - next) + value;
        } else {
            correction += (value - next) + total;
        }
        total = next;
    }
    return total + correction;
}

bool jaiHostAvailable(void) {
    return false;
}

bool jaiGpuBufferPending(JaiGpuBuffer *b) {
    (void)b;
    return false;
}

bool jaiGpuBufferSettled(JaiGpuBuffer *b) {
    (void)b;
    return true;
}

bool jaiHostGemm(JaiGpuBuffer *a, size_t aOff, JaiGpuBuffer *b, size_t bOff,
                 JaiGpuBuffer *out, size_t outOff, JaiGpuBuffer *bias, size_t biasOff,
                 uint32_t m, uint32_t k, uint32_t n, bool transA, bool transB,
                 uint32_t epilogue, bool accumulate) {
    (void)a; (void)aOff; (void)b; (void)bOff; (void)out; (void)outOff;
    (void)bias; (void)biasOff; (void)m; (void)k; (void)n; (void)transA;
    (void)transB; (void)epilogue; (void)accumulate;
    return false;
}

bool jaiHostDenseBackward(JaiGpuBuffer *x, size_t xOff, JaiGpuBuffer *w, size_t wOff,
                          JaiGpuBuffer *y, size_t yOff, JaiGpuBuffer *up, size_t upOff,
                          JaiGpuBuffer *dw, size_t dwOff, JaiGpuBuffer *db, size_t dbOff,
                          JaiGpuBuffer *dx, size_t dxOff, uint32_t rows, uint32_t inputs,
                          uint32_t outputs, uint32_t activation) {
    (void)x; (void)xOff; (void)w; (void)wOff; (void)y; (void)yOff; (void)up;
    (void)upOff; (void)dw; (void)dwOff; (void)db; (void)dbOff; (void)dx; (void)dxOff;
    (void)rows; (void)inputs; (void)outputs; (void)activation;
    return false;
}

bool jaiHostSparseCe(JaiGpuBuffer *logits, size_t logitsOff, JaiGpuBuffer *labels,
                     size_t labelsOff, JaiGpuBuffer *grad, size_t gradOff, uint32_t rows,
                     uint32_t classes, double *lossSum, uint32_t *correct) {
    (void)logits; (void)logitsOff; (void)labels; (void)labelsOff; (void)grad;
    (void)gradOff; (void)rows; (void)classes; (void)lossSum; (void)correct;
    return false;
}

bool jaiHostParamUpdate(JaiGpuBuffer *value, size_t valueOff, JaiGpuBuffer *grad,
                        size_t gradOff, JaiGpuBuffer *first, size_t firstOff,
                        JaiGpuBuffer *second, size_t secondOff, uint32_t count,
                        uint32_t kind, uint32_t step, float rate, float s1, float s2,
                        float s3, float decay) {
    (void)value; (void)valueOff; (void)grad; (void)gradOff; (void)first;
    (void)firstOff; (void)second; (void)secondOff; (void)count; (void)kind;
    (void)step; (void)rate; (void)s1; (void)s2; (void)s3; (void)decay;
    return false;
}

bool jaiHostGatherRows(JaiGpuBuffer *table, size_t tableOff, JaiGpuBuffer *indices,
                       size_t indicesOff, JaiGpuBuffer *out, size_t outOff, uint32_t count,
                       uint32_t dim, uint32_t vocab) {
    (void)table; (void)tableOff; (void)indices; (void)indicesOff; (void)out;
    (void)outOff; (void)count; (void)dim; (void)vocab;
    return false;
}

bool jaiHostSoftmaxRows(JaiGpuBuffer *x, size_t xOff, JaiGpuBuffer *out, size_t outOff,
                        uint32_t rows, uint32_t columns) {
    (void)x; (void)xOff; (void)out; (void)outOff; (void)rows; (void)columns;
    return false;
}

bool jaiHostArgmaxRows(JaiGpuBuffer *x, size_t xOff, uint32_t rows, uint32_t columns,
                       int64_t *out) {
    (void)x; (void)xOff; (void)rows; (void)columns; (void)out;
    return false;
}

bool jaiHostScatterAddRows(JaiGpuBuffer *upstream, size_t upstreamOff, JaiGpuBuffer *indices,
                           size_t indicesOff, JaiGpuBuffer *grad, size_t gradOff,
                           uint32_t count, uint32_t dim, uint32_t vocab) {
    (void)upstream; (void)upstreamOff; (void)indices; (void)indicesOff; (void)grad;
    (void)gradOff; (void)count; (void)dim; (void)vocab;
    return false;
}

bool jaiHostReduce(JaiGpuBuffer *x, size_t xOff, uint32_t count, uint32_t op,
                   JaiGpuBuffer *out, size_t outOff) {
    (void)x; (void)xOff; (void)count; (void)op; (void)out; (void)outOff;
    return false;
}

int jaiHostSvd(const double *a, int m, int n, bool full, bool vectors, double *u, double *s,
               double *vt) {
    (void)a; (void)m; (void)n; (void)full; (void)vectors; (void)u; (void)s; (void)vt;
    return -1;
}

int jaiHostQr(const double *a, int m, int n, bool complete, double *q, double *r) {
    (void)a; (void)m; (void)n; (void)complete; (void)q; (void)r;
    return -1;
}

int jaiHostEigh(const double *a, int n, bool vectors, double *w, double *v) {
    (void)a; (void)n; (void)vectors; (void)w; (void)v;
    return -1;
}

int jaiHostEig(const double *a, int n, bool vectors, double *w, double *v) {
    (void)a; (void)n; (void)vectors; (void)w; (void)v;
    return -1;
}

int jaiHostLuFactor(double *a, int n, int *pivots) {
    (void)a; (void)n; (void)pivots;
    return -1;
}

void jaiHostLuSolve(const double *lu, const int *pivots, int n, double *b, int wide) {
    (void)lu; (void)pivots; (void)n; (void)b; (void)wide;
}

int jaiHostCholesky(double *a, int n) {
    (void)a; (void)n;
    return -1;
}

bool jaiGpuVectorAdd(const double *a, const double *b, double *out, size_t n) {
    if (a == NULL || b == NULL || out == NULL) return false;
    for (size_t i = 0; i < n; i++) out[i] = a[i] + b[i];
    return true;
}

bool jaiGpuVectorMul(const double *a, const double *b, double *out, size_t n) {
    if (a == NULL || b == NULL || out == NULL) return false;
    for (size_t i = 0; i < n; i++) out[i] = a[i] * b[i];
    return true;
}

bool jaiGpuMatMul(const double *a, const double *b, double *out,
                  size_t m, size_t k, size_t n) {
    if (a == NULL || b == NULL || out == NULL) return false;
    if (m == 0 || n == 0) return true;
    if (k != 0 && (m > SIZE_MAX / k || n > SIZE_MAX / k)) return false;
    if (m > SIZE_MAX / n) return false;

    memset(out, 0, m * n * sizeof(double));
    for (size_t row = 0; row < m; row++) {
        double *outRow = out + row * n;
        const double *aRow = a + row * k;
        for (size_t i = 0; i < k; i++) {
            double factor = aRow[i];
            if (factor == 0.0) continue;
            const double *bRow = b + i * n;
            for (size_t column = 0; column < n; column++) {
                outRow[column] += factor * bRow[column];
            }
        }
    }
    return true;
}

int jaiCameraPermission(void) {
    return -2;
}

int jaiCameraDeviceCount(void) {
    return 0;
}

bool jaiCameraDeviceName(int index, char *buffer, size_t capacity) {
    (void)index;
    (void)buffer;
    (void)capacity;
    return false;
}

JaiCamera *jaiCameraOpen(int index, int width, int height, double fps) {
    (void)index;
    (void)width;
    (void)height;
    (void)fps;
    return NULL;
}

void jaiCameraClose(JaiCamera *camera) {
    (void)camera;
}

bool jaiCameraSize(JaiCamera *camera, int *width, int *height) {
    (void)camera;
    (void)width;
    (void)height;
    return false;
}

bool jaiCameraRead(JaiCamera *camera, uint8_t *destination, size_t capacity,
                   int *width, int *height, double timeoutSeconds) {
    (void)camera;
    (void)destination;
    (void)capacity;
    (void)width;
    (void)height;
    (void)timeoutSeconds;
    return false;
}

bool jaiGpuReduceSum(const double *a, size_t n, double *out) {
    if (a == NULL || out == NULL) return false;
    *out = compensatedSum(a, n);
    return true;
}

JaiCoreMLModel *jaiCoreMLOpen(const char *path, int units, char *errBuf, size_t errSize) {
    (void)path; (void)units;
    if (errBuf != NULL && errSize > 0) errBuf[0] = '\0';
    return NULL;
}
void jaiCoreMLClose(JaiCoreMLModel *model) { (void)model; }
int jaiCoreMLCount(JaiCoreMLModel *model, int outputs) { (void)model; (void)outputs; return -1; }
const char *jaiCoreMLName(JaiCoreMLModel *model, int outputs, int index) {
    (void)model; (void)outputs; (void)index; return NULL;
}
int jaiCoreMLShape(JaiCoreMLModel *model, int outputs, int index, int64_t *dims, int room) {
    (void)model; (void)outputs; (void)index; (void)dims; (void)room; return -1;
}
JaiCoreMLTicket *jaiCoreMLStart(JaiCoreMLModel *model,
                                JaiGpuBuffer **ins, const size_t *inOffsets,
                                const int64_t *inShapes, const int *inRanks,
                                JaiGpuBuffer **outs, const size_t *outOffsets,
                                const int64_t *outShapes, const int *outRanks,
                                char *errBuf, size_t errSize) {
    (void)model; (void)ins; (void)inOffsets; (void)inShapes; (void)inRanks;
    (void)outs; (void)outOffsets; (void)outShapes; (void)outRanks;
    if (errBuf != NULL && errSize > 0) errBuf[0] = '\0';
    return NULL;
}
bool jaiCoreMLWait(JaiCoreMLTicket *ticket, char *errBuf, size_t errSize) {
    (void)ticket;
    if (errBuf != NULL && errSize > 0) errBuf[0] = '\0';
    return false;
}
bool jaiCoreMLTicketReady(JaiCoreMLTicket *ticket) { (void)ticket; return true; }
void jaiCoreMLTicketDrop(JaiCoreMLTicket *ticket) { (void)ticket; }
void jaiCoreMLDebugFail(int count) { (void)count; }
void jaiCoreMLDebugHold(int ms) { (void)ms; }
bool jaiDeviceBacklog(int device, double *out, int count) {
    (void)device;
    if (out == NULL) return false;
    for (int i = 0; i < count; i++) out[i] = 0.0;
    return count >= 4;
}
bool jaiDeviceWaitAll(void) { return true; }
bool jaiCoreMLRun(JaiCoreMLModel *model,
                  JaiGpuBuffer **ins, const size_t *inOffsets,
                  const int64_t *inShapes, const int *inRanks,
                  JaiGpuBuffer **outs, const size_t *outOffsets,
                  const int64_t *outShapes, const int *outRanks,
                  char *errBuf, size_t errSize) {
    (void)model; (void)ins; (void)inOffsets; (void)inShapes; (void)inRanks;
    (void)outs; (void)outOffsets; (void)outShapes; (void)outRanks;
    if (errBuf != NULL && errSize > 0) errBuf[0] = '\0';
    return false;
}

JaiGraphBuilder *jaiGraphNew(void) { return NULL; }
void jaiGraphFree(JaiGraphBuilder *b) { (void)b; }
int jaiGraphInput(JaiGraphBuilder *b, const int64_t *dims, int rank) {
    (void)b; (void)dims; (void)rank; return -1;
}
int jaiGraphConstant(JaiGraphBuilder *b, const float *values, const int64_t *dims, int rank) {
    (void)b; (void)values; (void)dims; (void)rank; return -1;
}
int jaiGraphCast(JaiGraphBuilder *b, int x, int half) {
    (void)b;
    (void)x;
    (void)half;
    return -1;
}

int jaiGraphUnary(JaiGraphBuilder *b, int x, int op) { (void)b; (void)x; (void)op; return -1; }
int jaiGraphClamp(JaiGraphBuilder *b, int x, float lo, float hi) {
    (void)b; (void)x; (void)lo; (void)hi; return -1;
}
int jaiGraphLeakyRelu(JaiGraphBuilder *b, int x, float slope) {
    (void)b; (void)x; (void)slope; return -1;
}
int jaiGraphBinary(JaiGraphBuilder *b, int l, int r, int op) {
    (void)b; (void)l; (void)r; (void)op; return -1;
}
int jaiGraphConv(JaiGraphBuilder *b, int x, int w, int bias, const int32_t *p) {
    (void)b; (void)x; (void)w; (void)bias; (void)p; return -1;
}
int jaiGraphConvTranspose(JaiGraphBuilder *b, int x, int w, int bias,
                          const int32_t *p, const int64_t *shape) {
    (void)b; (void)x; (void)w; (void)bias; (void)p; (void)shape; return -1;
}
int jaiGraphPool(JaiGraphBuilder *b, int x, const int32_t *p, int kind) {
    (void)b; (void)x; (void)p; (void)kind; return -1;
}
int jaiGraphSelect(JaiGraphBuilder *b, int p, int a, int c) {
    (void)b; (void)p; (void)a; (void)c; return -1;
}
int jaiGraphConcat(JaiGraphBuilder *b, const int *ids, int count, int axis) {
    (void)b; (void)ids; (void)count; (void)axis; return -1;
}
int jaiGraphReshape(JaiGraphBuilder *b, int x, const int64_t *dims, int rank) {
    (void)b; (void)x; (void)dims; (void)rank; return -1;
}
int jaiGraphTranspose(JaiGraphBuilder *b, int x, const int32_t *perm, int rank) {
    (void)b; (void)x; (void)perm; (void)rank; return -1;
}
int jaiGraphSlice(JaiGraphBuilder *b, int x, const int32_t *s, const int32_t *e,
                  const int32_t *t, int rank) {
    (void)b; (void)x; (void)s; (void)e; (void)t; (void)rank; return -1;
}
int jaiGraphPad(JaiGraphBuilder *b, int x, const int32_t *before, const int32_t *after,
                int rank, int mode, float value) {
    (void)b; (void)x; (void)before; (void)after; (void)rank; (void)mode; (void)value;
    return -1;
}
int jaiGraphArgExtreme(JaiGraphBuilder *b, int x, int axis, int largest) {
    (void)b; (void)x; (void)axis; (void)largest; return -1;
}
int jaiGraphSoftmax(JaiGraphBuilder *b, int x, int axis) { (void)b; (void)x; (void)axis; return -1; }
int jaiGraphResize(JaiGraphBuilder *b, int x, int h, int w, int r, int c, int a, int bi) {
    (void)b; (void)x; (void)h; (void)w; (void)r; (void)c; (void)a; (void)bi; return -1;
}
int jaiGraphGather(JaiGraphBuilder *b, int d, int i, int axis) {
    (void)b; (void)d; (void)i; (void)axis; return -1;
}
int jaiGraphMatmul(JaiGraphBuilder *b, int l, int r) { (void)b; (void)l; (void)r; return -1; }
int jaiGraphReduce(JaiGraphBuilder *b, int x, const int32_t *axes, int count, int kind) {
    (void)b; (void)x; (void)axes; (void)count; (void)kind; return -1;
}
int jaiGraphLayerNorm(JaiGraphBuilder *b, int x, int gamma, int beta,
                      const int32_t *axes, int count, float epsilon) {
    (void)b; (void)x; (void)gamma; (void)beta; (void)axes; (void)count; (void)epsilon;
    return -1;
}
int jaiGraphGemm(JaiGraphBuilder *b, int l, int r, int c, int tl, int tr,
                 float alpha, float beta) {
    (void)b; (void)l; (void)r; (void)c; (void)tl; (void)tr; (void)alpha; (void)beta;
    return -1;
}
bool jaiGraphLstm(JaiGraphBuilder *b, int s, int r, int w, int bias,
                  int state, int cell, int reverse, int *out) {
    (void)b; (void)s; (void)r; (void)w; (void)bias; (void)state; (void)cell;
    (void)reverse; (void)out;
    return false;
}
int jaiGraphGru(JaiGraphBuilder *b, int s, int r, int w, int bias, int state, int reverse,
                int resetAfter, int resetBias) {
    (void)b; (void)s; (void)r; (void)w; (void)bias; (void)state; (void)reverse;
    (void)resetAfter; (void)resetBias; return -1;
}
int jaiGraphOneHot(JaiGraphBuilder *b, int indices, int depth) {
    (void)b; (void)indices; (void)depth; return -1;
}
int jaiGraphSoftmaxCrossEntropy(JaiGraphBuilder *b, int logits, int labels, int axis,
                                int reduction) {
    (void)b; (void)logits; (void)labels; (void)axis; (void)reduction; return -1;
}
bool jaiGraphGradients(JaiGraphBuilder *b, int loss, const int *wants, int count,
                       int *out) {
    (void)b; (void)loss; (void)wants; (void)count; (void)out; return false;
}
JaiGraphPlan *jaiGraphCompile(JaiGraphBuilder *b, const int *in, int inCount,
                              const int *out, int outCount, int policy) {
    (void)b; (void)in; (void)inCount; (void)out; (void)outCount; (void)policy; return NULL;
}
int jaiGraphPlanOutputRank(JaiGraphPlan *plan, int index) { (void)plan; (void)index; return -1; }
bool jaiGraphPlanOutputShape(JaiGraphPlan *plan, int index, int64_t *dims, int rank) {
    (void)plan; (void)index; (void)dims; (void)rank; return false;
}
bool jaiGraphRun(JaiGraphPlan *plan, JaiGpuBuffer **ins, const size_t *inOff,
                 JaiGpuBuffer **outs, const size_t *outOff) {
    (void)plan; (void)ins; (void)inOff; (void)outs; (void)outOff; return false;
}
void jaiGraphPlanFree(JaiGraphPlan *plan) { (void)plan; }

bool jaiGpuRecordBegin(void) { return false; }
bool jaiGpuRecordOverlap(void) { return false; }
JaiGpuProgram *jaiGpuRecordEnd(JaiGpuBuffer **slots, const size_t *slotOffsets, int slotCount,
                               const char **why) {
    (void)slots; (void)slotOffsets; (void)slotCount;
    if (why != NULL) *why = "there is no device to record for";
    return NULL;
}
bool jaiGpuProgramRun(JaiGpuProgram *program, JaiGpuBuffer **slots, const size_t *slotOffsets,
                      int slotCount) {
    (void)program; (void)slots; (void)slotOffsets; (void)slotCount; return false;
}
int jaiGpuProgramLength(JaiGpuProgram *program) { (void)program; return 0; }
void jaiGpuProgramFree(JaiGpuProgram *program) { (void)program; }

JaiMilProgram *jaiMilTake(JaiGraphBuilder *b, const int *inputs, int inputCount,
                          const int *outputs, int outputCount) {
    (void)b; (void)inputs; (void)inputCount; (void)outputs; (void)outputCount;
    return NULL;
}
const char *jaiMilRefusal(JaiMilProgram *program) { (void)program; return "no Core ML"; }
bool jaiMilDigest(JaiMilProgram *program, int half, char *out, size_t size,
                  char *errBuf, size_t errSize) {
    (void)program; (void)half; (void)out; (void)size;
    if (errBuf != NULL && errSize > 0) errBuf[0] = '\0';
    return false;
}
bool jaiMilCompile(JaiMilProgram *program, int half, char *pathOut, size_t pathSize,
                   char *errBuf, size_t errSize) {
    (void)program; (void)half; (void)pathOut; (void)pathSize;
    if (errBuf != NULL && errSize > 0) errBuf[0] = '\0';
    return false;
}
int jaiMilCompileCount(void) { return 0; }
int jaiMilCachePruneNow(void) { return 0; }
void jaiMilFree(JaiMilProgram *program) { (void)program; }
JaiCoreMLJob *jaiCoreMLPrepare(JaiMilProgram *program, int half, int units) {
    (void)program; (void)half; (void)units; return NULL;
}
bool jaiCoreMLJobReady(JaiCoreMLJob *job) { (void)job; return true; }
JaiCoreMLModel *jaiCoreMLJobTake(JaiCoreMLJob *job, char *pathOut, size_t pathSize,
                                 double *seconds, char *errBuf, size_t errSize) {
    (void)job; (void)seconds;
    if (pathOut != NULL && pathSize > 0) pathOut[0] = '\0';
    if (errBuf != NULL && errSize > 0) errBuf[0] = '\0';
    return NULL;
}
void jaiCoreMLJobDrop(JaiCoreMLJob *job) { (void)job; }
void jaiCoreMLProgramRelease(JaiMilProgram *program) { (void)program; }
bool jaiCoreMLDevices(const char *path, int units, double *out, char *errBuf, size_t errSize) {
    (void)path; (void)units; (void)out;
    if (errBuf != NULL && errSize > 0) errBuf[0] = '\0';
    return false;
}

bool jaiRenderAvailable(void) { return false; }
bool jaiRenderRaytracing(void) { return false; }
const char *jaiRenderError(void) { return "rendering needs Metal, which this platform does not have"; }
void jaiRenderSetCacheDir(const char *dir) { (void)dir; }
void jaiRenderCacheStats(int64_t *out, int count) {
    for (int i = 0; i < count; i++) out[i] = 0;
}
void *jaiRenderMeshNew(const float *vertices, uint32_t vertexCount, const uint32_t *indices,
                       uint32_t indexCount, int primitive) {
    (void)vertices; (void)vertexCount; (void)indices; (void)indexCount; (void)primitive;
    return NULL;
}
void jaiRenderMeshFree(void *mesh) { (void)mesh; }
void *jaiRenderTextureNew(const void *data, size_t length, int flags) {
    (void)data; (void)length; (void)flags;
    return NULL;
}
void *jaiRenderTextureHdr(const void *data, size_t length, float clipSun, float *info) {
    (void)data; (void)length; (void)clipSun; (void)info;
    return NULL;
}
bool jaiRenderTextureProcedural(int kind, int size, uint32_t seed, const float *params, void **out) {
    (void)kind; (void)size; (void)seed; (void)params; (void)out;
    return false;
}
void jaiRenderTextureFree(void *texture) { (void)texture; }
#if !defined(__APPLE__)
bool jaiPosixJpegEncode(const uint8_t *pixels, int width, int height, int channels, int bgr, double quality,
                        uint8_t *out, size_t capacity, size_t *written);
bool jaiPosixJpegSize(const uint8_t *data, size_t length, int *width, int *height, int *channels);
bool jaiPosixJpegDecode(const uint8_t *data, size_t length, int channels, int bgr, uint8_t *out, size_t capacity);
bool jaiPosixPngEncode(const uint8_t *pixels, int width, int height, int channels, int bgr, int level,
                       uint8_t *out, size_t capacity, size_t *written);
bool jaiPosixPngSize(const uint8_t *data, size_t length, int *width, int *height, int *channels);
bool jaiPosixPngDecode(const uint8_t *data, size_t length, int channels, int bgr, uint8_t *out, size_t capacity);
static bool isPng(const uint8_t *data, size_t length) {
    return length >= 8 && data[0] == 0x89 && data[1] == 0x50 && data[2] == 0x4E && data[3] == 0x47;
}
bool jaiImageEncode(const uint8_t *pixels, int width, int height, int channels, int bgr, int format,
                    double quality, uint8_t *out, size_t capacity, size_t *written) {
    if (format == 1) return jaiPosixPngEncode(pixels, width, height, channels, bgr, (int)quality, out, capacity, written);
    if (format != 0) return false;
    return jaiPosixJpegEncode(pixels, width, height, channels, bgr, quality, out, capacity, written);
}
bool jaiImageDecodeSize(const uint8_t *data, size_t length, int *width, int *height, int *channels) {
    if (isPng(data, length)) return jaiPosixPngSize(data, length, width, height, channels);
    return jaiPosixJpegSize(data, length, width, height, channels);
}
bool jaiImageDecode(const uint8_t *data, size_t length, int channels, int bgr, uint8_t *out, size_t capacity) {
    if (isPng(data, length)) return jaiPosixPngDecode(data, length, channels, bgr, out, capacity);
    return jaiPosixJpegDecode(data, length, channels, bgr, out, capacity);
}
#else
bool jaiImageEncode(const uint8_t *pixels, int width, int height, int channels, int bgr, int format,
                    double quality, uint8_t *out, size_t capacity, size_t *written) {
    (void)pixels; (void)width; (void)height; (void)channels; (void)bgr; (void)format; (void)quality;
    (void)out; (void)capacity; (void)written;
    return false;
}
bool jaiImageDecodeSize(const uint8_t *data, size_t length, int *width, int *height, int *channels) {
    (void)data; (void)length; (void)width; (void)height; (void)channels;
    return false;
}
bool jaiImageDecode(const uint8_t *data, size_t length, int channels, int bgr, uint8_t *out, size_t capacity) {
    (void)data; (void)length; (void)channels; (void)bgr; (void)out; (void)capacity;
    return false;
}
#endif
void *jaiRenderSceneNew(void) { return NULL; }
void jaiRenderSceneFree(void *scene) { (void)scene; }
int jaiRenderNodeAdd(void *scene, void *mesh) {
    (void)scene; (void)mesh;
    return -1;
}
bool jaiRenderNodeMatrix(void *scene, int node, const float *rowMajor16) {
    (void)scene; (void)node; (void)rowMajor16;
    return false;
}
bool jaiRenderNodeMaterial(void *scene, int node, const JaiRenderMaterial *m,
                           void *const *textures) {
    (void)scene; (void)node; (void)m; (void)textures;
    return false;
}
bool jaiRenderNodeIds(void *scene, int node, uint32_t instanceId, uint32_t classId,
                      bool perInstance) {
    (void)scene; (void)node; (void)instanceId; (void)classId; (void)perInstance;
    return false;
}
bool jaiRenderNodeVisible(void *scene, int node, bool visible) {
    (void)scene; (void)node; (void)visible;
    return false;
}
bool jaiRenderNodeInstances(void *scene, int node, void *buffer, uint32_t count, int format,
                            void *colors) {
    (void)scene; (void)node; (void)buffer; (void)count; (void)format; (void)colors;
    return false;
}
bool jaiRenderNodePoints(void *scene, int node, void *buffer, uint32_t count, uint32_t stride,
                         void *colors, uint32_t colorStride) {
    (void)scene; (void)node; (void)buffer; (void)count; (void)stride; (void)colors;
    (void)colorStride;
    return false;
}
bool jaiRenderNodeRemove(void *scene, int node) {
    (void)scene; (void)node;
    return false;
}
void jaiRenderSceneLights(void *scene, const float *lights, int count) {
    (void)scene; (void)lights; (void)count;
}
void jaiRenderSceneTime(void *scene, float seconds) { (void)scene; (void)seconds; }
void jaiRenderSceneEnv(void *scene, const JaiRenderEnv *env, void *map) {
    (void)scene; (void)env; (void)map;
}
void *jaiRenderTargetLayer(void *layer) {
    (void)layer;
    return NULL;
}
void *jaiRenderTargetTexture(int width, int height, int samples) {
    (void)width; (void)height; (void)samples;
    return NULL;
}
void jaiRenderTargetFree(void *target) { (void)target; }
void jaiRenderTargetSize(void *target, int *width, int *height) {
    (void)target;
    *width = 0;
    *height = 0;
}
void jaiRenderTargetSettings(void *target, const JaiRenderSettings *settings) {
    (void)target; (void)settings;
}
void jaiRenderTargetReset(void *target) { (void)target; }
int jaiRenderTargetSamples(void *target) {
    (void)target;
    return 0;
}
bool jaiRenderFrameBegin(void *target) {
    (void)target;
    return false;
}
bool jaiRenderPassShadow(void *target, void *scene, const JaiRenderView *view) {
    (void)target; (void)scene; (void)view;
    return false;
}
bool jaiRenderPassMain(void *target, void *scene, const JaiRenderView *view) {
    (void)target; (void)scene; (void)view;
    return false;
}
bool jaiRenderPassPost(void *target, float exposure) {
    (void)target; (void)exposure;
    return false;
}
bool jaiRenderPassOverlay(void *target, const uint32_t *argb, int width, int height, int x,
                          int y) {
    (void)target; (void)argb; (void)width; (void)height; (void)x; (void)y;
    return false;
}
bool jaiRenderFrameEnd(void *target, bool wait, double *gpuMs) {
    (void)target; (void)wait;
    if (gpuMs != NULL) *gpuMs = 0.0;
    return false;
}
void jaiRenderSourceIntrinsics(const JaiRenderView *view, float *out) {
    (void)view;
    for (int i = 0; i < 6; i++) out[i] = 0.0f;
}
int jaiRenderBatch(void *scene, const JaiRenderView *view, void *cameraPoses, int cameraFormat, void *bodyPoses,
                   uint32_t bodies, uint32_t worlds, void *const outs[6], const float *options, void *seeds,
                   void *paramsOut, void *const *pool, int poolCount) {
    (void)scene; (void)view; (void)cameraPoses; (void)cameraFormat; (void)bodyPoses; (void)bodies; (void)worlds;
    (void)outs; (void)options; (void)seeds; (void)paramsOut; (void)pool; (void)poolCount;
    return -1;
}
bool jaiRenderMeshBounds(void *mesh, float out[6]) {
    (void)mesh; (void)out;
    return false;
}
bool jaiRenderNodeBody(void *scene, int node, int body, bool randomTexture) {
    (void)scene; (void)node; (void)body; (void)randomTexture;
    return false;
}
int jaiRenderCopyBytes(void *src, void *dst, size_t offset, size_t bytes) {
    (void)src; (void)dst; (void)offset; (void)bytes;
    return -1;
}
int jaiRenderTargetRemap(void *target, const JaiRenderView *view, void *rgb) {
    (void)target; (void)view; (void)rgb;
    return -1;
}
int jaiRenderCapture(void *target, void *buffer, size_t bytes) {
    (void)target; (void)buffer; (void)bytes;
    return -1;
}
int jaiRenderCamera(void *scene, const JaiRenderView *view, void *rgb, void *depth,
                    void *instances, void *classes) {
    (void)scene; (void)view; (void)rgb; (void)depth; (void)instances; (void)classes;
    return -1;
}
int jaiRenderLidarScan(void *scene, const JaiRenderLidar *lidar, void *ranges,
                       void *intensities, void *points) {
    (void)scene; (void)lidar; (void)ranges; (void)intensities; (void)points;
    return -1;
}
const char *jaiVideoError(void) { return "hardware video encoding needs VideoToolbox, which this platform does not have"; }
void *jaiVideoOpen(const char *path, int width, int height, double fps, int codec, double quality,
                   int64_t bitrate) {
    (void)path; (void)width; (void)height; (void)fps; (void)codec; (void)quality; (void)bitrate;
    return NULL;
}
bool jaiVideoWriteTarget(void *writer, void *target, double seconds) {
    (void)writer; (void)target; (void)seconds;
    return false;
}
bool jaiVideoWritePixels(void *writer, const uint32_t *rgba, int width, int height, double seconds) {
    (void)writer; (void)rgba; (void)width; (void)height; (void)seconds;
    return false;
}
int64_t jaiVideoClose(void *writer) {
    (void)writer;
    return -1;
}
void jaiVideoDrop(void *writer) { (void)writer; }
bool jaiVideoInfo(const char *path, double *out) {
    (void)path; (void)out;
    return false;
}
bool jaiVideoFrame(const char *path, double seconds, int width, int height, uint32_t *dst,
                   int dstWidth, int dstHeight, int x, int y) {
    (void)path; (void)seconds; (void)width; (void)height; (void)dst; (void)dstWidth;
    (void)dstHeight; (void)x; (void)y;
    return false;
}
void *jaiWindowMetalLayer(JaiWindow *w) {
    (void)w;
    return NULL;
}

#endif
