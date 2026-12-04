// Platform subsystems behind a C ABI. Stubs return false where a platform lacks one.

#ifndef JAI_NATIVE_H
#define JAI_NATIVE_H

#include "common/common.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct JaiWindow JaiWindow;
typedef struct JaiCamera JaiCamera;

int         jaiCameraPermission(void);
int         jaiCameraDeviceCount(void);
bool        jaiCameraDeviceName(int index, char *buffer, size_t capacity);
JaiCamera  *jaiCameraOpen(int index, int width, int height, double fps);
void        jaiCameraClose(JaiCamera *camera);
bool        jaiCameraSize(JaiCamera *camera, int *width, int *height);
bool        jaiCameraRead(JaiCamera *camera, uint8_t *destination, size_t capacity,
                          int *width, int *height, double timeoutSeconds);

bool        jaiGuiAvailable(void);
JaiWindow  *jaiWindowOpen(int width, int height, const char *title, int targetFPS);
void        jaiWindowClose(JaiWindow *w);
uint32_t   *jaiWindowPixels(JaiWindow *w, int *outWidth, int *outHeight);
void        jaiWindowPresent(JaiWindow *w);
bool        jaiWindowPoll(JaiWindow *w);
double      jaiWindowDeltaTime(JaiWindow *w);
double      jaiWindowFPS(JaiWindow *w);
void        jaiWindowMousePos(JaiWindow *w, double *x, double *y);
bool        jaiWindowMouseDown(JaiWindow *w, int button);
bool        jaiWindowKeyDown(JaiWindow *w, int hidCode);
void        jaiWindowSetTitle(JaiWindow *w, const char *title);

int         jaiWindowKeyFromPlatform(int platformCode);

JaiWindow  *jaiWindowTestWindow(void);
void        jaiWindowTestInjectKey(int platformCode, bool down, bool repeat);

typedef enum {
    JAI_EVENT_CLOSE = 0,
    JAI_EVENT_KEY_DOWN,
    JAI_EVENT_KEY_UP,
    JAI_EVENT_TEXT,
    JAI_EVENT_MOUSE_MOVE,
    JAI_EVENT_MOUSE_DOWN,
    JAI_EVENT_MOUSE_UP,
    JAI_EVENT_WHEEL,
    JAI_EVENT_RESIZE,
    JAI_EVENT_FOCUS,
} JaiWindowEventTag;

typedef struct {
    int    tag;
    int    i0, i1, i2;
    double d0, d1;
    char   text[32];
} JaiWindowEvent;

int         jaiWindowDrainEvents(JaiWindow *w, JaiWindowEvent *out, int max);

typedef struct JaiGpuBuffer JaiGpuBuffer;
typedef struct JaiGpuKernel JaiGpuKernel;

bool          jaiGpuAvailable(void);
const char   *jaiGpuDeviceName(void);
int           jaiGpuDeviceCount(void);
bool          jaiGpuSetDevice(int index);
void          jaiGpuSetMixedPrecision(bool enabled);
bool          jaiGpuMixedPrecision(void);
JaiGpuBuffer *jaiGpuAlloc(size_t bytes);
void          jaiGpuFree(JaiGpuBuffer *b);
bool          jaiGpuUpload(JaiGpuBuffer *b, const void *src, size_t bytes,
                           size_t offset);
bool          jaiGpuUploadU8(JaiGpuBuffer *b, const uint8_t *src, size_t count,
                             size_t offset, float scale);
bool          jaiGpuFillUniform(JaiGpuBuffer *b, size_t elementOffset, size_t count,
                                float low, float high, uint64_t seed);
bool          jaiGpuFillZero(JaiGpuBuffer *b, size_t elementOffset, size_t count);
const float  *jaiGpuMapRead(JaiGpuBuffer *b, size_t elementOffset, size_t count);
float        *jaiGpuMapWrite(JaiGpuBuffer *b, size_t elementOffset, size_t count);
bool          jaiGpuDownloadU8(JaiGpuBuffer *b, uint8_t *dst, size_t count,
                               size_t offset, float scale);
#ifdef __OBJC__
@protocol MTLDevice;
@protocol MTLCommandQueue;
id<MTLDevice>       jaiGpuMetalDevice(void);
id<MTLCommandQueue> jaiGpuMetalQueue(void);
#endif
void               *jaiGpuBufferHandle(JaiGpuBuffer *b);
void               *jaiGpuTensorDataAt(JaiGpuBuffer *b, size_t offset, void *shape);
bool                jaiGpuEncodeExecutable(void *executable, void *inputs, void *results);

typedef struct JaiCoreMLModel JaiCoreMLModel;
typedef struct JaiCoreMLTicket JaiCoreMLTicket;

JaiCoreMLModel *jaiCoreMLOpen(const char *path, int units, char *errBuf, size_t errSize);
void            jaiCoreMLClose(JaiCoreMLModel *model);
int             jaiCoreMLCount(JaiCoreMLModel *model, int outputs);
const char     *jaiCoreMLName(JaiCoreMLModel *model, int outputs, int index);
int             jaiCoreMLShape(JaiCoreMLModel *model, int outputs, int index,
                               int64_t *dims, int room);
JaiCoreMLTicket *jaiCoreMLStart(JaiCoreMLModel *model,
                                JaiGpuBuffer **ins, const size_t *inOffsets,
                                const int64_t *inShapes, const int *inRanks,
                                JaiGpuBuffer **outs, const size_t *outOffsets,
                                const int64_t *outShapes, const int *outRanks,
                                char *errBuf, size_t errSize);
bool            jaiCoreMLWait(JaiCoreMLTicket *ticket, char *errBuf, size_t errSize);
bool            jaiCoreMLTicketReady(JaiCoreMLTicket *ticket);
void            jaiCoreMLTicketDrop(JaiCoreMLTicket *ticket);
void            jaiCoreMLDebugFail(int count);
void            jaiCoreMLDebugHold(int ms);
typedef struct JaiCoreMLJob JaiCoreMLJob;
bool            jaiDeviceBacklog(int device, double *out, int count);
bool            jaiDeviceWaitAll(void);
bool            jaiCoreMLRun(JaiCoreMLModel *model,
                             JaiGpuBuffer **ins, const size_t *inOffsets,
                             const int64_t *inShapes, const int *inRanks,
                             JaiGpuBuffer **outs, const size_t *outOffsets,
                             const int64_t *outShapes, const int *outRanks,
                             char *errBuf, size_t errSize);

typedef struct JaiGraphBuilder JaiGraphBuilder;
typedef struct JaiGraphPlan JaiGraphPlan;

JaiGraphBuilder *jaiGraphNew(void);
void             jaiGraphFree(JaiGraphBuilder *b);
int              jaiGraphInput(JaiGraphBuilder *b, const int64_t *dims, int rank);
int              jaiGraphConstant(JaiGraphBuilder *b, const float *values,
                                  const int64_t *dims, int rank);
int              jaiGraphCast(JaiGraphBuilder *b, int x, int half);
int              jaiGraphUnary(JaiGraphBuilder *b, int x, int op);
int              jaiGraphClamp(JaiGraphBuilder *b, int x, float low, float high);
int              jaiGraphLeakyRelu(JaiGraphBuilder *b, int x, float slope);
int              jaiGraphBinary(JaiGraphBuilder *b, int left, int right, int op);
int              jaiGraphConv(JaiGraphBuilder *b, int x, int w, int bias,
                              const int32_t *p);
int              jaiGraphConvTranspose(JaiGraphBuilder *b, int x, int w, int bias,
                                       const int32_t *p, const int64_t *shape);
int              jaiGraphPool(JaiGraphBuilder *b, int x, const int32_t *p, int kind);
int              jaiGraphSelect(JaiGraphBuilder *b, int predicate, int whenTrue, int whenFalse);
int              jaiGraphConcat(JaiGraphBuilder *b, const int *ids, int count, int axis);
int              jaiGraphReshape(JaiGraphBuilder *b, int x, const int64_t *dims, int rank);
int              jaiGraphTranspose(JaiGraphBuilder *b, int x, const int32_t *perm, int rank);
int              jaiGraphSlice(JaiGraphBuilder *b, int x, const int32_t *starts,
                               const int32_t *ends, const int32_t *steps, int rank);
int              jaiGraphPad(JaiGraphBuilder *b, int x, const int32_t *before,
                             const int32_t *after, int rank, int mode, float value);
int              jaiGraphArgExtreme(JaiGraphBuilder *b, int x, int axis, int largest);
int              jaiGraphSoftmax(JaiGraphBuilder *b, int x, int axis);
int              jaiGraphResize(JaiGraphBuilder *b, int x, int height, int width,
                                int rounding, int center, int corners, int bilinear);
int              jaiGraphGather(JaiGraphBuilder *b, int data, int indices, int axis);
int              jaiGraphMatmul(JaiGraphBuilder *b, int left, int right);
int              jaiGraphReduce(JaiGraphBuilder *b, int x, const int32_t *axes,
                                int count, int kind);
int              jaiGraphLayerNorm(JaiGraphBuilder *b, int x, int gamma, int beta,
                                   const int32_t *axes, int count, float epsilon);
int              jaiGraphGemm(JaiGraphBuilder *b, int left, int right, int c,
                              int transposeLeft, int transposeRight,
                              float alpha, float beta);
bool             jaiGraphLstm(JaiGraphBuilder *b, int source, int recurrentWeight,
                              int inputWeight, int bias, int initState, int initCell,
                              int reverse, int *out);
int              jaiGraphGru(JaiGraphBuilder *b, int source, int recurrentWeight,
                             int inputWeight, int bias, int initState, int reverse,
                             int resetAfter, int resetBias);
int              jaiGraphOneHot(JaiGraphBuilder *b, int indices, int depth);
int              jaiGraphSoftmaxCrossEntropy(JaiGraphBuilder *b, int logits, int labels,
                                             int axis, int reduction);
bool             jaiGraphGradients(JaiGraphBuilder *b, int loss, const int *wants,
                                   int count, int *out);
enum { JAI_GRAPH_POLICY_DEFAULT = -1, JAI_GRAPH_POLICY_LATENCY = 0,
       JAI_GRAPH_POLICY_THROUGHPUT = 1 };
JaiGraphPlan    *jaiGraphCompile(JaiGraphBuilder *b, const int *inputs, int inputCount,
                                 const int *outputs, int outputCount, int policy);
int              jaiGraphEncodedLevel(void);
int              jaiGraphPlanOutputRank(JaiGraphPlan *plan, int index);
bool             jaiGraphPlanOutputShape(JaiGraphPlan *plan, int index,
                                         int64_t *dims, int rank);
bool             jaiGraphRun(JaiGraphPlan *plan, JaiGpuBuffer **ins, const size_t *inOffsets,
                             JaiGpuBuffer **outs, const size_t *outOffsets);
void             jaiGraphPlanFree(JaiGraphPlan *plan);

typedef struct JaiGpuProgram JaiGpuProgram;
bool             jaiGpuRecordBegin(void);
bool             jaiGpuRecordOverlap(void);
JaiGpuProgram   *jaiGpuRecordEnd(JaiGpuBuffer **slots, const size_t *slotOffsets, int slotCount,
                                 const char **why);
bool             jaiGpuProgramRun(JaiGpuProgram *program, JaiGpuBuffer **slots,
                                  const size_t *slotOffsets, int slotCount);
int              jaiGpuProgramLength(JaiGpuProgram *program);
void             jaiGpuProgramFree(JaiGpuProgram *program);

typedef struct JaiMilProgram JaiMilProgram;
JaiMilProgram   *jaiMilTake(JaiGraphBuilder *b, const int *inputs, int inputCount,
                            const int *outputs, int outputCount);
const char      *jaiMilRefusal(JaiMilProgram *program);
bool             jaiMilDigest(JaiMilProgram *program, int half, char *out, size_t size,
                              char *errBuf, size_t errSize);
bool             jaiMilCompile(JaiMilProgram *program, int half, char *pathOut, size_t pathSize,
                               char *errBuf, size_t errSize);
int              jaiMilCompileCount(void);
int              jaiMilCachePruneNow(void);
void             jaiMilFree(JaiMilProgram *program);
JaiCoreMLJob    *jaiCoreMLPrepare(JaiMilProgram *program, int half, int units);
bool             jaiCoreMLJobReady(JaiCoreMLJob *job);
JaiCoreMLModel  *jaiCoreMLJobTake(JaiCoreMLJob *job, char *pathOut, size_t pathSize,
                                  double *seconds, char *errBuf, size_t errSize);
void             jaiCoreMLJobDrop(JaiCoreMLJob *job);
void             jaiCoreMLProgramRelease(JaiMilProgram *program);
bool             jaiCoreMLDevices(const char *path, int units, double *out,
                                  char *errBuf, size_t errSize);

JaiGpuKernel *jaiGpuCompile(const char *source, const char *entryPoint,
                            char *errBuf, size_t errBufSize);
void          jaiGpuKernelFree(JaiGpuKernel *k);
int           jaiGpuMaxThreadsPerGroup(JaiGpuKernel *k);
void         *jaiGpuArrayNew(size_t bytes, void **contents);
void          jaiGpuArrayFree(void *buffer);
JaiGpuKernel *jaiGpuCompileSafe(const char *source, const char *entryPoint,
                                char *errBuf, size_t errBufSize);
int           jaiGpuLaunch(JaiGpuKernel *k, void *const *buffers, int count, const void *params,
                           size_t paramBytes, const uint32_t *dims, int dimCount,
                           const uint32_t *group, int groupCount, char *errBuf, size_t errBufSize);
bool          jaiGpuLaunchWait(int slot, uint32_t *words, char *errBuf, size_t errBufSize);
int           jaiGpuLaunchDone(int slot);
bool          jaiGpuDispatch(JaiGpuKernel *k, JaiGpuBuffer **buffers, int count,
                             const uint32_t *scalars, int scalarCount,
                             int threads, int groupSize, const size_t *byteOffsets);
bool          jaiGpuDispatchAsync(JaiGpuKernel *k, JaiGpuBuffer **buffers, int count,
                                  const uint32_t *scalars, int scalarCount,
                                  int threads, int groupSize, const size_t *byteOffsets);
bool          jaiGpuDispatchTableAsync(JaiGpuKernel *k, JaiGpuBuffer **buffers,
                                       const size_t *byteOffsets, int count,
                                       JaiGpuBuffer **table, const size_t *tableOffsets,
                                       int tableCount, const uint32_t *words,
                                       int wordCount, int threads, int groupSize);
bool          jaiGpuFlush(void);
bool          jaiGpuSynchronize(void);
const char   *jaiGpuTakeError(void);
bool          jaiGpuWaitFor(JaiGpuBuffer *b);
void          jaiGpuBufferMark(JaiGpuBuffer *b);
bool          jaiGpuMatMulBuffers(JaiGpuBuffer *a, size_t aOffset,
                                  JaiGpuBuffer *b, size_t bOffset,
                                  JaiGpuBuffer *out, size_t outOffset,
                                  uint32_t m, uint32_t k, uint32_t n,
                                  bool transA, bool transB, bool useHalf);
bool          jaiGpuMhaPacked(JaiGpuBuffer *q, size_t qOff,
                              JaiGpuBuffer *k, size_t kOff,
                              JaiGpuBuffer *v, size_t vOff,
                              JaiGpuBuffer *out, size_t outOff,
                              uint32_t seq, uint32_t kvSeq, uint32_t heads,
                              uint32_t hd, float scale, bool causal);
bool          jaiGpuConv2dBuffers(JaiGpuBuffer *input, size_t inputOffset,
                                  JaiGpuBuffer *weights, size_t weightsOffset,
                                  JaiGpuBuffer *bias, size_t biasOffset,
                                  JaiGpuBuffer *out, size_t outOffset,
                                  uint32_t n, uint32_t h, uint32_t w, uint32_t cin,
                                  uint32_t cout, uint32_t kh, uint32_t kw,
                                  uint32_t sh, uint32_t sw, uint32_t ph, uint32_t pw,
                                  uint32_t activation, uint32_t layout);
bool          jaiGpuConv2dDataGradBuffers(JaiGpuBuffer *grad, size_t gradOffset,
                                  JaiGpuBuffer *weights, size_t weightsOffset,
                                  JaiGpuBuffer *out, size_t outOffset,
                                  uint32_t n, uint32_t h, uint32_t w, uint32_t cin,
                                  uint32_t cout, uint32_t kh, uint32_t kw,
                                  uint32_t sh, uint32_t sw, uint32_t ph, uint32_t pw);
bool          jaiGpuConv2dWeightsGradBuffers(JaiGpuBuffer *grad, size_t gradOffset,
                                  JaiGpuBuffer *input, size_t inputOffset,
                                  JaiGpuBuffer *out, size_t outOffset,
                                  uint32_t n, uint32_t h, uint32_t w, uint32_t cin,
                                  uint32_t cout, uint32_t kh, uint32_t kw,
                                  uint32_t sh, uint32_t sw, uint32_t ph, uint32_t pw);
bool          jaiGpuMlpSgdStep(JaiGpuBuffer *x, size_t xOff,
                               JaiGpuBuffer *w1, size_t w1Off,
                               JaiGpuBuffer *b1, size_t b1Off,
                               JaiGpuBuffer *w2, size_t w2Off,
                               JaiGpuBuffer *b2, size_t b2Off,
                               JaiGpuBuffer *labels, size_t labOff,
                               JaiGpuBuffer *lossAcc, size_t lossOff,
                               JaiGpuBuffer *correctAcc, size_t correctOff,
                               uint32_t batch, uint32_t inputs, uint32_t hidden,
                               uint32_t classes, float lr);
bool          jaiGpuMlpSgdEpoch(JaiGpuBuffer *x, size_t xOff,
                                JaiGpuBuffer *w1, size_t w1Off,
                                JaiGpuBuffer *b1, size_t b1Off,
                                JaiGpuBuffer *w2, size_t w2Off,
                                JaiGpuBuffer *b2, size_t b2Off,
                                JaiGpuBuffer *labels, size_t labOff,
                                JaiGpuBuffer *lossAcc, size_t lossOff,
                                JaiGpuBuffer *correctAcc, size_t correctOff,
                                uint32_t samples, uint32_t batch, uint32_t inputs,
                                uint32_t hidden, uint32_t classes, float lr,
                                uint32_t flushEvery, uint32_t *processed);
bool          jaiGpuMlpBwdStep(JaiGpuBuffer *x, size_t xOff,
                               JaiGpuBuffer *w1, size_t w1Off,
                               JaiGpuBuffer *b1, size_t b1Off,
                               JaiGpuBuffer *w2, size_t w2Off,
                               JaiGpuBuffer *b2, size_t b2Off,
                               JaiGpuBuffer *labels, size_t labOff,
                               JaiGpuBuffer *gW1, size_t gW1Off,
                               JaiGpuBuffer *gB1, size_t gB1Off,
                               JaiGpuBuffer *gW2, size_t gW2Off,
                               JaiGpuBuffer *gB2, size_t gB2Off,
                               JaiGpuBuffer *lossAcc, size_t lossOff,
                               JaiGpuBuffer *correctAcc, size_t correctOff,
                               uint32_t batch, uint32_t inputs, uint32_t hidden,
                               uint32_t classes);
bool          jaiGpuMlp3SgdStep(JaiGpuBuffer *x, size_t xOff,
                                JaiGpuBuffer *w1, size_t w1Off,
                                JaiGpuBuffer *b1, size_t b1Off,
                                JaiGpuBuffer *w2, size_t w2Off,
                                JaiGpuBuffer *b2, size_t b2Off,
                                JaiGpuBuffer *w3, size_t w3Off,
                                JaiGpuBuffer *b3, size_t b3Off,
                                JaiGpuBuffer *w4, size_t w4Off,
                                JaiGpuBuffer *b4, size_t b4Off,
                                JaiGpuBuffer *labels, size_t labOff,
                                JaiGpuBuffer *lossAcc, size_t lossOff,
                                JaiGpuBuffer *correctAcc, size_t correctOff,
                                uint32_t batch, uint32_t inputs,
                                uint32_t hidden1, uint32_t hidden2, uint32_t hidden3,
                                uint32_t classes, float lr);
bool          jaiGpuMlp3SgdEpoch(JaiGpuBuffer *x, size_t xOff,
                                 JaiGpuBuffer *w1, size_t w1Off,
                                 JaiGpuBuffer *b1, size_t b1Off,
                                 JaiGpuBuffer *w2, size_t w2Off,
                                 JaiGpuBuffer *b2, size_t b2Off,
                                 JaiGpuBuffer *w3, size_t w3Off,
                                 JaiGpuBuffer *b3, size_t b3Off,
                                 JaiGpuBuffer *w4, size_t w4Off,
                                 JaiGpuBuffer *b4, size_t b4Off,
                                 JaiGpuBuffer *labels, size_t labOff,
                                 JaiGpuBuffer *lossAcc, size_t lossOff,
                                 JaiGpuBuffer *correctAcc, size_t correctOff,
                                 uint32_t samples, uint32_t batch, uint32_t inputs,
                                 uint32_t hidden1, uint32_t hidden2, uint32_t hidden3,
                                 uint32_t classes, float lr, uint32_t flushEvery,
                                 uint32_t *processed);
bool          jaiGpuMlp3BwdStep(JaiGpuBuffer *x, size_t xOff,
                                JaiGpuBuffer *w1, size_t w1Off,
                                JaiGpuBuffer *b1, size_t b1Off,
                                JaiGpuBuffer *w2, size_t w2Off,
                                JaiGpuBuffer *b2, size_t b2Off,
                                JaiGpuBuffer *w3, size_t w3Off,
                                JaiGpuBuffer *b3, size_t b3Off,
                                JaiGpuBuffer *w4, size_t w4Off,
                                JaiGpuBuffer *b4, size_t b4Off,
                                JaiGpuBuffer *labels, size_t labOff,
                                JaiGpuBuffer *gW1, size_t gW1Off,
                                JaiGpuBuffer *gB1, size_t gB1Off,
                                JaiGpuBuffer *gW2, size_t gW2Off,
                                JaiGpuBuffer *gB2, size_t gB2Off,
                                JaiGpuBuffer *gW3, size_t gW3Off,
                                JaiGpuBuffer *gB3, size_t gB3Off,
                                JaiGpuBuffer *gW4, size_t gW4Off,
                                JaiGpuBuffer *gB4, size_t gB4Off,
                                JaiGpuBuffer *lossAcc, size_t lossOff,
                                JaiGpuBuffer *correctAcc, size_t correctOff,
                                uint32_t batch, uint32_t inputs,
                                uint32_t hidden1, uint32_t hidden2, uint32_t hidden3,
                                uint32_t classes);
bool          jaiGpuLabelsValid(JaiGpuBuffer *labels, size_t offset,
                                uint32_t count, uint32_t classes);
bool          jaiHostAvailable(void);
bool          jaiGpuBufferSettled(JaiGpuBuffer *b);
bool          jaiGpuBufferPending(JaiGpuBuffer *b);
bool          jaiHostGemm(JaiGpuBuffer *a, size_t aOff, JaiGpuBuffer *b, size_t bOff,
                          JaiGpuBuffer *out, size_t outOff, JaiGpuBuffer *bias, size_t biasOff,
                          uint32_t m, uint32_t k, uint32_t n, bool transA, bool transB,
                          uint32_t epilogue, bool accumulate);
bool          jaiHostDenseBackward(JaiGpuBuffer *x, size_t xOff, JaiGpuBuffer *w, size_t wOff,
                                   JaiGpuBuffer *y, size_t yOff, JaiGpuBuffer *up, size_t upOff,
                                   JaiGpuBuffer *dw, size_t dwOff, JaiGpuBuffer *db, size_t dbOff,
                                   JaiGpuBuffer *dx, size_t dxOff, uint32_t rows,
                                   uint32_t inputs, uint32_t outputs, uint32_t activation);
bool          jaiHostSparseCe(JaiGpuBuffer *logits, size_t logitsOff, JaiGpuBuffer *labels,
                              size_t labelsOff, JaiGpuBuffer *grad, size_t gradOff,
                              uint32_t rows, uint32_t classes, double *lossSum,
                              uint32_t *correct);
bool          jaiHostParamUpdate(JaiGpuBuffer *value, size_t valueOff, JaiGpuBuffer *grad,
                                 size_t gradOff, JaiGpuBuffer *first, size_t firstOff,
                                 JaiGpuBuffer *second, size_t secondOff, uint32_t count,
                                 uint32_t kind, uint32_t step, float rate, float s1, float s2,
                                 float s3, float decay);
bool          jaiHostGatherRows(JaiGpuBuffer *table, size_t tableOff, JaiGpuBuffer *indices,
                                size_t indicesOff, JaiGpuBuffer *out, size_t outOff,
                                uint32_t count, uint32_t dim, uint32_t vocab);
bool          jaiHostSoftmaxRows(JaiGpuBuffer *x, size_t xOff, JaiGpuBuffer *out, size_t outOff,
                                 uint32_t rows, uint32_t columns);
bool          jaiHostArgmaxRows(JaiGpuBuffer *x, size_t xOff, uint32_t rows, uint32_t columns,
                                int64_t *out);
bool          jaiHostScatterAddRows(JaiGpuBuffer *upstream, size_t upstreamOff,
                                    JaiGpuBuffer *indices, size_t indicesOff,
                                    JaiGpuBuffer *grad, size_t gradOff, uint32_t count,
                                    uint32_t dim, uint32_t vocab);
bool          jaiHostReduce(JaiGpuBuffer *x, size_t xOff, uint32_t count, uint32_t op,
                            JaiGpuBuffer *out, size_t outOff);
int           jaiHostSvd(const double *a, int m, int n, bool full, bool vectors, double *u,
                         double *s, double *vt);
int           jaiHostQr(const double *a, int m, int n, bool complete, double *q, double *r);
int           jaiHostEigh(const double *a, int n, bool vectors, double *w, double *v);
int           jaiHostEig(const double *a, int n, bool vectors, double *w, double *v);
int           jaiHostLuFactor(double *a, int n, int *pivots);
int           jaiHostCholesky(double *a, int n);
void          jaiHostLuSolve(const double *lu, const int *pivots, int n, double *b, int wide);
bool jaiGpuVectorAdd(const double *a, const double *b, double *out, size_t n);
bool jaiGpuVectorMul(const double *a, const double *b, double *out, size_t n);
bool jaiGpuMatMul(const double *a, const double *b, double *out,
                  size_t m, size_t k, size_t n);
bool jaiGpuReduceSum(const double *a, size_t n, double *out);

typedef struct JaiThread JaiThread;
typedef struct JaiMutex  JaiMutex;
typedef struct JaiCond   JaiCond;

int         jaiCpuCount(void);
JaiThread  *jaiThreadSpawn(void *(*fn)(void *), void *arg);
bool        jaiThreadJoin(JaiThread *t, void **outResult);
void        jaiThreadDetach(JaiThread *t);
JaiMutex   *jaiMutexNew(void);
void        jaiMutexFree(JaiMutex *m);
void        jaiMutexLock(JaiMutex *m);
bool        jaiMutexTryLock(JaiMutex *m);
void        jaiMutexUnlock(JaiMutex *m);
JaiCond    *jaiCondNew(void);
void        jaiCondFree(JaiCond *c);
void        jaiCondWait(JaiCond *c, JaiMutex *m);
void        jaiCondSignal(JaiCond *c);
void        jaiCondBroadcast(JaiCond *c);
int64_t     jaiAtomicAddI64(volatile int64_t *p, int64_t delta);
bool        jaiAtomicCasI64(volatile int64_t *p, int64_t expect, int64_t desired);

typedef struct {
    int    pid;
    int    exitCode;
    int    stdinFd, stdoutFd, stderrFd;
    char  *out;  size_t outLen;
    char  *err;  size_t errLen;
} JaiSpawnResult;

typedef enum {
    JAI_SPAWN_OK = 0,
    JAI_SPAWN_SETUP,
    JAI_SPAWN_EXEC,
    JAI_SPAWN_IO,
} JaiSpawnStatus;

JaiSpawnStatus jaiProcessSpawn(const char *const *argv, const char *cwd,
                               const char *const *envp,
                               const char *stdinText, size_t stdinLen,
                               bool stream, JaiSpawnResult *result,
                               int *outErrno);

bool jaiProcessWait(int pid, bool block, int *outExit);

bool jaiProcessWaitAny(int *outPid, int *outExit);

int jaiProcessForkTo(const char *outPath, const char *errPath);

extern bool jaiProcessIsForkedChild;
#define JAI_EXIT_NEEDS_EXEC 75

int jaiProcessSpawnTo(const char *const *argv, const char *outPath,
                      const char *errPath, int *outErrno);

bool jaiProcessSignal(int pid, int sig);
char **jaiListDir(const char *path, int *outCount);
const char *jaiExecutablePath(void);

typedef struct {
    float pose[16];
    float fx, fy, cx, cy;
    float nearZ, farZ, orthoHeight, exposure;
    float k1, k2, k3, p1, p2;
    int   width, height, ortho, samples;
} JaiRenderView;

typedef struct {
    float base[4];
    float emissive[3];
    float metallic, roughness, pointSize, retro;
    int   unlit, castShadows;
    float normalScale, occlusion, alphaCutoff;
    int   alphaMode, doubleSided;
    float clearcoat, clearcoatRoughness, transmission, ior, specular;
    float uv[4];
    float detail, translucency, wind, fade;
    float canopy[4];
} JaiRenderMaterial;

typedef struct {
    float sunDir[3];
    float sunColor[3];
    float zenith[3], horizon[3], ground[3];
    float ambient, shadowDistance, shadowBias;
    int   cascades;
    int   model;
    float intensity, rotation, turbidity, sunRadius, blur, background;
    float groundAlbedo[3];
    float fog;
    float wind[2], gust, fogHeight;
} JaiRenderEnv;

typedef struct {
    int   mode, taa, bloom, motionBlur, ao, rtShadows, rtReflections, autoExposure, accumulate, denoise;
    int   maxBounces, sppPerFrame, tonemap;
    float bloomStrength, motionBlurScale, aoRadius, aoStrength, exposureComp, vignette, grain, clampRadiance;
    float aperture, focusDistance, sharpen;
    float noiseShot, noiseRead, noiseSeed;
} JaiRenderSettings;

typedef struct {
    float pose[16];
    float hmin, hmax, vmin, vmax;
    float rangeMin, rangeMax, noise;
    int   channels, samples;
    uint32_t seed, frame;
    const float *elevations;
} JaiRenderLidar;

bool        jaiRenderAvailable(void);
bool        jaiRenderRaytracing(void);
const char *jaiRenderError(void);
void        jaiRenderSetCacheDir(const char *dir);
void        jaiRenderCacheStats(int64_t *out, int count);
void       *jaiRenderMeshNew(const float *vertices, uint32_t vertexCount,
                             const uint32_t *indices, uint32_t indexCount, int primitive);
void        jaiRenderMeshFree(void *mesh);
void       *jaiRenderTextureNew(const void *data, size_t length, int flags);
void       *jaiRenderTextureHdr(const void *data, size_t length, float clipSun, float *info);
bool        jaiRenderTextureProcedural(int kind, int size, uint32_t seed, const float *params,
                                       void **out);
void        jaiRenderTextureFree(void *texture);
bool        jaiImageEncode(const uint8_t *pixels, int width, int height, int channels, int bgr, int format,
                           double quality, uint8_t *out, size_t capacity, size_t *written);
bool        jaiImageDecodeSize(const uint8_t *data, size_t length, int *width, int *height, int *channels);
bool        jaiImageDecode(const uint8_t *data, size_t length, int channels, int bgr, uint8_t *out, size_t capacity);
void       *jaiRenderSceneNew(void);
void        jaiRenderSceneFree(void *scene);
int         jaiRenderNodeAdd(void *scene, void *mesh);
bool        jaiRenderNodeMatrix(void *scene, int node, const float *rowMajor16);
bool        jaiRenderNodeMaterial(void *scene, int node, const JaiRenderMaterial *m,
                                  void *const *textures);
bool        jaiRenderNodeIds(void *scene, int node, uint32_t instanceId, uint32_t classId,
                             bool perInstance);
bool        jaiRenderNodeVisible(void *scene, int node, bool visible);
bool        jaiRenderNodeInstances(void *scene, int node, void *buffer, uint32_t count,
                                   int format, void *colors);
bool        jaiRenderNodePoints(void *scene, int node, void *buffer, uint32_t count,
                                uint32_t stride, void *colors, uint32_t colorStride);
bool        jaiRenderNodeRemove(void *scene, int node);
void        jaiRenderSceneLights(void *scene, const float *lights, int count);
void        jaiRenderSceneEnv(void *scene, const JaiRenderEnv *env, void *map);
void        jaiRenderSceneTime(void *scene, float seconds);
void       *jaiRenderTargetLayer(void *layer);
void       *jaiRenderTargetTexture(int width, int height, int samples);
void        jaiRenderTargetFree(void *target);
void        jaiRenderTargetSize(void *target, int *width, int *height);
void        jaiRenderTargetSettings(void *target, const JaiRenderSettings *settings);
void        jaiRenderTargetReset(void *target);
int         jaiRenderTargetSamples(void *target);
bool        jaiRenderFrameBegin(void *target);
bool        jaiRenderPassShadow(void *target, void *scene, const JaiRenderView *view);
bool        jaiRenderPassMain(void *target, void *scene, const JaiRenderView *view);
bool        jaiRenderPassPost(void *target, float exposure);
bool        jaiRenderPassOverlay(void *target, const uint32_t *argb, int width, int height,
                                 int x, int y);
bool        jaiRenderFrameEnd(void *target, bool wait, double *gpuMs);
int         jaiRenderCapture(void *target, void *buffer, size_t bytes);
void        jaiRenderSourceIntrinsics(const JaiRenderView *view, float *out);
int         jaiRenderTargetRemap(void *target, const JaiRenderView *view, void *rgb);
int         jaiRenderCopyBytes(void *src, void *dst, size_t offset, size_t bytes);
#define JAI_RENDER_BATCH_OPTIONS 24
int         jaiRenderBatch(void *scene, const JaiRenderView *view, void *cameraPoses, int cameraFormat,
                           void *bodyPoses, uint32_t bodies, uint32_t worlds, void *const outs[6],
                           const float *options, void *seeds, void *paramsOut, void *const *pool, int poolCount);
bool        jaiRenderNodeBody(void *scene, int node, int body, bool randomTexture);
bool        jaiRenderMeshBounds(void *mesh, float out[6]);
int         jaiRenderCamera(void *scene, const JaiRenderView *view, void *rgb, void *depth,
                            void *instances, void *classes);
int         jaiRenderLidarScan(void *scene, const JaiRenderLidar *lidar, void *ranges,
                               void *intensities, void *points);
const char *jaiVideoError(void);
void       *jaiVideoOpen(const char *path, int width, int height, double fps, int codec,
                         double quality, int64_t bitrate);
bool        jaiVideoWriteTarget(void *writer, void *target, double seconds);
bool        jaiVideoWritePixels(void *writer, const uint32_t *rgba, int width, int height,
                                double seconds);
int64_t     jaiVideoClose(void *writer);
void        jaiVideoDrop(void *writer);
bool        jaiVideoInfo(const char *path, double *out);
bool        jaiVideoFrame(const char *path, double seconds, int width, int height,
                          uint32_t *dst, int dstWidth, int dstHeight, int x, int y);
void       *jaiWindowMetalLayer(JaiWindow *w);

#ifdef __cplusplus
}
#endif

#endif
