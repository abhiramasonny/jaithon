// graphbuild.h: the graph builder struct and the Metal helpers that graphbuild.m and graphplan.m share.

#ifndef JAI_NATIVE_GRAPHBUILD_H
#define JAI_NATIVE_GRAPHBUILD_H

#import <Metal/Metal.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include "native/native.h"

id<MTLDevice> jaiGpuMetalDevice(void);
id<MTLCommandQueue> jaiGpuMetalQueue(void);
void *jaiGpuBufferHandle(JaiGpuBuffer *b);
void  jaiGpuBufferMark(JaiGpuBuffer *b);

struct JaiGraphBuilder {
    void *graph;
    void *tensors;
    void *held;
    void *mil;
};

MPSGraphTensor *tensorAt(JaiGraphBuilder *b, int id);

#endif
