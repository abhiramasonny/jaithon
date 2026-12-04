// Shared declarations for the builtins_gpu translation units.
#ifndef JAI_BUILTINS_GPU_H
#define JAI_BUILTINS_GPU_H

#include "runtime/runtime.h"

#include "native/native.h"

typedef struct {
    JaiGpuBuffer *buffer;
    int64_t       count;
    int64_t       origin;
    bool          owned;
} GpuBuffer;

bool requireGpu(const char *fnName);

void jaiRegisterRenderGroundPrimitives(void);

void *jaiGpuArrayBufferOf(const ObjList *list);

bool jaiGuiWindowArg(Value v, int index, const char *fnName, JaiWindow **out);

bool requireBuffer(Value v, int index, const char *fnName, GpuBuffer **out);

bool nGpuCompile(int argc, Value *args, Value *out);
bool nGpuMaxThreadsPerGroup(int argc, Value *args, Value *out);
bool nGpuDispatch(int argc, Value *args, Value *out);
bool nGpuDispatchAsync(int argc, Value *args, Value *out);
bool nGpuDispatchTableAsync(int argc, Value *args, Value *out);
bool nGpuFlush(int argc, Value *args, Value *out);
bool nGpuSynchronize(int argc, Value *args, Value *out);
bool nGpuKernelFree(int argc, Value *args, Value *out);
bool nGpuVectorAdd(int argc, Value *args, Value *out);
bool nGpuVectorMul(int argc, Value *args, Value *out);
bool nGpuMatMul(int argc, Value *args, Value *out);
bool nGpuMatMulBuffers(int argc, Value *args, Value *out);
bool nGpuMhaBuffers(int argc, Value *args, Value *out);
bool nGpuConv2dBuffers(int argc, Value *args, Value *out);
bool nGpuConv2dDataGrad(int argc, Value *args, Value *out);
bool nGpuConv2dWeightsGrad(int argc, Value *args, Value *out);
bool nGpuReduceSum(int argc, Value *args, Value *out);

bool nGpuMlpSgdStep(int argc, Value *args, Value *out);
bool nGpuMlpSgdEpoch(int argc, Value *args, Value *out);
bool nGpuMlpBwdStep(int argc, Value *args, Value *out);
bool nGpuMlp3SgdStep(int argc, Value *args, Value *out);
bool nGpuMlp3SgdEpoch(int argc, Value *args, Value *out);
bool nGpuMlp3BwdStep(int argc, Value *args, Value *out);
bool nGpuLabelsValid(int argc, Value *args, Value *out);

#endif
