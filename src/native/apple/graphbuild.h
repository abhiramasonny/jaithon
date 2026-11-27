/* graphbuild.h — what graphbuild.m and graphplan.m share. */
#ifndef JAI_NATIVE_GRAPHBUILD_H
#define JAI_NATIVE_GRAPHBUILD_H

#import <Metal/Metal.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include "native/native.h"

/* Defined in gpu.m: the one device and queue everything shares. */
id<MTLDevice> jaiGpuMetalDevice(void);
id<MTLCommandQueue> jaiGpuMetalQueue(void);
void *jaiGpuBufferHandle(JaiGpuBuffer *b);
void  jaiGpuBufferMark(JaiGpuBuffer *b);

struct JaiGraphBuilder {
    void *graph;    /* MPSGraph *, +1 */
    void *tensors;  /* NSMutableArray<MPSGraphTensor *> *, +1 */
    void *held;     /* NSMutableArray<NSData *> *, +1 -- constants' backing */
};

MPSGraphTensor *tensorAt(JaiGraphBuilder *b, int id);

#endif /* JAI_NATIVE_GRAPHBUILD_H */
