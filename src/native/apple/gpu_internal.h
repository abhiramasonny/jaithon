// Shared declarations for the Apple GPU backend: shader constants, buffer types and the functions that cross file boundaries.
// Functions named *Locked expect the caller to already hold @synchronized(gQueue).
#ifndef JAI_GPU_INTERNAL_H
#define JAI_GPU_INTERNAL_H

#ifdef __APPLE__

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "native/native.h"

#define JAI_GPU_MIN_WORK 4096

// The reduction kernel's threadgroup scratch is this width, so the host must dispatch with exactly this group size.
#define JAI_REDUCE_GROUP 256
#define JAI_REDUCE_LOADS 2
#define JAI_MATMUL_TILE 16
#define JAI_VECTOR_LANES 4
#define JAI_DEFAULT_GROUP 256

typedef struct JaiDeviceWork JaiDeviceWork;

struct JaiGpuBuffer {
    void  *buffer;
    size_t bytes;
    bool   recycled;
    uint64_t lastBatch;
    bool   untouched;
    bool   externalWrites;
    JaiDeviceWork *external;
    uint64_t markSeq;
};

struct JaiGpuKernel {
    void *pipeline;
};

extern id<MTLDevice>       gDevice;
extern id<MTLCommandQueue> gQueue;
extern bool                gMixedPrecision;
extern bool                gNonUniformThreadgroups;
extern size_t              gMaxBufferLength;

extern id<MTLComputePipelineState> gVectorAdd;
extern id<MTLComputePipelineState> gVectorMul;
extern id<MTLComputePipelineState> gMatMul;
extern id<MTLComputePipelineState> gReduceSum;
extern id<MTLComputePipelineState> gExpandU8;
extern id<MTLComputePipelineState> gFlashAttn32;
extern id<MTLComputePipelineState> gFlashAttn64;
extern id<MTLComputePipelineState> gFlashPack;

void   dispatchTraceTick(int isGraph);
double meterNow(void);
int    meterOn(void);
void   meterNote(id<MTLCommandBuffer> done, uint32_t dispatches);
void   meterNoteMpsSwap(void);
void   meterHostWait(uint64_t ns);
enum {
    JAI_METER_COMMITS, JAI_METER_BLOCKS, JAI_METER_SYNCS, JAI_METER_COMPUTE_ENCODERS,
    JAI_METER_BLIT_ENCODERS, JAI_METER_GRAPH_ENCODES, JAI_METER_KERNELS,
    JAI_METER_PIPELINES, JAI_METER_ALLOCS, JAI_METER_POOL_HITS, JAI_METER_KINDS
};
void   meterCount(int kind);
bool   ensureDevice(void);
bool   ensureBuiltins(void);
bool   ensureFlashAttn(void);

extern id<MTLCommandBuffer>         gAsyncCommands;
extern id<MTLComputeCommandEncoder> gAsyncEncoder;

enum { JAI_EXTERNAL_READ, JAI_EXTERNAL_WRITE, JAI_EXTERNAL_ENCODE };
void             recordGpuFailure(const char *message);
bool             gpuBacklog(double *out);
dispatch_queue_t deviceLaneQueue(int lane);
JaiDeviceWork   *deviceWorkNew(int lane);
void             deviceWorkRetain(JaiDeviceWork *work);
void             deviceWorkRelease(JaiDeviceWork *work);
void             deviceWorkBegin(JaiDeviceWork *work);
void             deviceWorkFinish(JaiDeviceWork *work, bool ok, const char *trouble);
bool             deviceWorkWait(JaiDeviceWork *work, char *errBuf, size_t errSize);
bool             deviceWorkReady(JaiDeviceWork *work);
void             externalAttach(JaiDeviceWork *work, JaiGpuBuffer *b, bool writes);
bool             externalPending(JaiGpuBuffer *b);
bool             externalWait(JaiGpuBuffer *b, int mode);

uint64_t doneBatch(void);
void     noteHostSync(JaiGpuBuffer *b);
void     noteDone(uint64_t batch);
void     beginBatchLocked(void);
void     markLocked(JaiGpuBuffer *b);
void     mark(JaiGpuBuffer *b);
bool     flushAsyncLocked(id<MTLCommandBuffer> *oldestOut, uint64_t *oldestBatch);
bool     ensureAsyncCommandBuffer(void);
id<MTLCommandBuffer> newAsyncCommandBuffer(void);
void     noteGraphEncodeLocked(void);
void     afterGraphEncodeLocked(void);
uint64_t encodeNanFillLocked(id<MTLBuffer> buffer, size_t bytes);
void     encodeDispatch(id<MTLComputeCommandEncoder> encoder,
                        id<MTLComputePipelineState> pipeline,
                        NSUInteger threads, NSUInteger groupSize);

int  adoptCommands(id<MTLCommandBuffer> commands);
id<MTLTexture> renderTargetOutput(void *target);

bool replayCapturing(void);
bool replayRecordLocked(id<MTLComputePipelineState> pipeline, JaiGpuBuffer **buffers, int count,
                        const size_t *offsets, const uint32_t *scalars, int scalarCount,
                        int threads, int groupSize);
void replaySpoilLocked(const char *why);
bool encodeKernelRun(JaiGpuBuffer **touched, int touchedCount, uint32_t dispatches, bool concurrent,
                     void (^body)(id<MTLComputeCommandEncoder> encoder));

MPSGraphTensorData *graphData(JaiGpuBuffer *b, size_t offset,
                              NSArray<NSNumber *> *shape);
MPSGraphTensorData *graphDataMTL(id<MTLBuffer> buf, NSArray<NSNumber *> *shape);
MPSGraphShapedType *mlpShapedType(NSArray<NSNumber *> *shape);
MPSGraphTensor     *ampMatMul(MPSGraph *graph, MPSGraphTensor *a, MPSGraphTensor *b,
                              NSString *name);
MPSGraphExecutable *compiledGraph(MPSGraph *graph,
                                  NSArray<MPSGraphTensor *> *feeds,
                                  NSArray<NSArray<NSNumber *> *> *shapes,
                                  NSArray<MPSGraphTensor *> *targets);
id<MTLBuffer> growScratch(id<MTLBuffer> existing, size_t *cap, size_t bytes);
bool blitMany(__unsafe_unretained id<MTLBuffer> *srcs, JaiGpuBuffer **dsts,
              const size_t *offs, const size_t *bytes, int count);
bool prefetchBatchFeeds(JaiGpuBuffer *x, size_t xOff, size_t xStride, size_t xBytes,
                        MPSNDArrayDescriptor *xDesc, NSArray<NSNumber *> *xShape,
                        JaiGpuBuffer *labels, size_t labOff, size_t labStride,
                        size_t labBytes, MPSNDArrayDescriptor *yDesc,
                        NSArray<NSNumber *> *yShape, uint32_t steps,
                        NSMutableArray<MPSGraphTensorData *> *batchX,
                        NSMutableArray<MPSGraphTensorData *> *batchY);
bool encodeGraphOnAsync(MPSGraph *graph,
                        NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds,
                        NSMutableDictionary<MPSGraphTensor *, MPSGraphTensorData *> *results);
bool encodeMlpExecutableOnAsync(
    MPSGraphExecutable *exec,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feedMap,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *resultMap);
bool encodeEpochBatch(
    MPSGraphExecutable *exec,
    MPSGraph *graph,
    NSMutableDictionary *feeds,
    NSMutableDictionary *results,
    MPSGraphTensor *xTensor,
    MPSGraphTensor *yTensor,
    MPSGraphTensorData *dx,
    MPSGraphTensorData *dy,
    NSMutableArray<MPSGraphTensorData *> *__strong *inputsCache,
    NSArray<MPSGraphTensorData *> *__strong *resultsCache);

extern id<MTLBuffer>  gMlpScratchAcc, gMlpScratchCorrect;
extern size_t         gMlpCapAcc, gMlpCapCorrect;
extern int            gMlpSide;
extern int            gMlpAccSide;
extern JaiGpuBuffer  *gMlpLiveAcc;
extern size_t         gMlpLiveAccOff;

bool commitMlpAccLocked(void);
bool commitMlpWeightsLocked(void);

extern int gMlp3Side;

bool commitMlp3WeightsLocked(void);

#endif
#endif
