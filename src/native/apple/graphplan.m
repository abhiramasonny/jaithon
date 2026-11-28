// Compiles a graphbuild.m builder into a plan and runs it by whichever route is faster.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <string.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "native/apple/gpu_internal.h"
#include "native/apple/graphbuild.h"

struct JaiGraphPlan {
    void *executable;
    void *inputShapes;
    void *outputShapes;
    void *feedOrder;
    int   inputCount;
    int   outputCount;
    int   route;
    int   policy;
    void *boundKeys[2];
    void *boundFeeds[2];
    void *boundResults[2];
    int   boundNext;
};

typedef struct {
    void  *buffer;
    size_t offset;
} BoundKey;

// A step ping-pongs between two sets of buffers, so the last two sets of tensor data are kept.
static int boundSlotFor(JaiGraphPlan *plan, const BoundKey *key, size_t bytes) {
    for (int slot = 0; slot < 2; slot++) {
        NSData *held = (__bridge NSData *)plan->boundKeys[slot];
        if (held != nil && held.length == bytes && memcmp(held.bytes, key, bytes) == 0) return slot;
    }
    return -1;
}

static void forgetBound(JaiGraphPlan *plan, int slot) {
    if (plan->boundKeys[slot] != NULL) CFBridgingRelease(plan->boundKeys[slot]);
    if (plan->boundFeeds[slot] != NULL) CFBridgingRelease(plan->boundFeeds[slot]);
    if (plan->boundResults[slot] != NULL) CFBridgingRelease(plan->boundResults[slot]);
    plan->boundKeys[slot] = plan->boundFeeds[slot] = plan->boundResults[slot] = NULL;
}

enum { ROUTE_UNDECIDED = 0, ROUTE_ENCODE = 1, ROUTE_RUN = 2 };

#define JAI_GRAPH_RUN_MUST_BEAT 0.85

static int forcedRoute(void) {
    const char *setting = getenv("JAITHON_GRAPH_ROUTE");
    if (setting == NULL) return ROUTE_UNDECIDED;
    if (strcmp(setting, "encode") == 0) return ROUTE_ENCODE;
    if (strcmp(setting, "run") == 0) return ROUTE_RUN;
    return ROUTE_UNDECIDED;
}

static int defaultPolicy(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_GRAPH_ROUTE_POLICY");
        cached = (v != NULL && strcmp(v, "throughput") == 0) ? JAI_GRAPH_POLICY_THROUGHPUT
                                                             : JAI_GRAPH_POLICY_LATENCY;
    }
    return cached;
}

static int forcedLevel(void) {
    static int cached = -2;
    if (cached == -2) {
        const char *v = getenv("JAITHON_GRAPH_OPT_LEVEL");
        cached = (v != NULL && strcmp(v, "0") == 0)   ? 0
                 : (v != NULL && strcmp(v, "1") == 0) ? 1
                                                      : -1;
    }
    return cached;
}

// Level one's placement can only help a run, so graphs that are only encoded stay at level zero.
int jaiGraphEncodedLevel(void) {
    const int forced = forcedLevel();
    if (forced >= 0) return forced;
    return 0;
}

static MPSGraphOptimization planLevel(int policy) {
    const int forced = forcedLevel();
    if (forced >= 0) return forced == 0 ? MPSGraphOptimizationLevel0 : MPSGraphOptimizationLevel1;
    return policy == JAI_GRAPH_POLICY_THROUGHPUT ? (MPSGraphOptimization)jaiGraphEncodedLevel()
                                                 : MPSGraphOptimizationLevel1;
}

JaiGraphPlan *jaiGraphCompile(JaiGraphBuilder *b, const int *inputs, int inputCount,
                              const int *outputs, int outputCount, int policy) {
    if (b == NULL || inputs == NULL || outputs == NULL) return NULL;
    if (inputCount < 0 || outputCount <= 0) return NULL;
    if (policy != JAI_GRAPH_POLICY_LATENCY && policy != JAI_GRAPH_POLICY_THROUGHPUT) {
        policy = defaultPolicy();
    }
    @autoreleasepool {
        MPSGraph *graph = (__bridge MPSGraph *)b->graph;
        NSMutableDictionary<MPSGraphTensor *, MPSGraphShapedType *> *feeds = [NSMutableDictionary new];
        NSMutableArray *inShapes = [NSMutableArray new];
        for (int i = 0; i < inputCount; i++) {
            MPSGraphTensor *tensor = tensorAt(b, inputs[i]);
            if (tensor == nil) return NULL;
            feeds[tensor] = [[MPSGraphShapedType alloc] initWithShape:tensor.shape
                                                             dataType:MPSDataTypeFloat32];
            [inShapes addObject:tensor.shape];
        }
        NSMutableArray<MPSGraphTensor *> *targets = [NSMutableArray new];
        NSMutableArray *outShapes = [NSMutableArray new];
        for (int i = 0; i < outputCount; i++) {
            MPSGraphTensor *tensor = tensorAt(b, outputs[i]);
            if (tensor == nil) return NULL;
            [targets addObject:tensor];
            [outShapes addObject:(tensor.shape != nil ? tensor.shape : @[])];
        }

        MPSGraphCompilationDescriptor *descriptor = nil;
        if (@available(macOS 12.3, *)) {
            descriptor = [MPSGraphCompilationDescriptor new];
            descriptor.optimizationLevel = planLevel(policy);
        }
        MPSGraphExecutable *executable = [graph compileWithDevice:nil
                                                            feeds:feeds
                                                    targetTensors:targets
                                                 targetOperations:nil
                                            compilationDescriptor:descriptor];
        if (executable == nil) return NULL;

        NSArray<MPSGraphTensor *> *feedTensors = executable.feedTensors;
        NSMutableArray<NSNumber *> *feedOrder = nil;
        if (feedTensors != nil && (int)feedTensors.count == inputCount) {
            for (NSUInteger at = 0; at < feedTensors.count; at++) {
                int source = -1;
                for (int i = 0; i < inputCount; i++) {
                    if (tensorAt(b, inputs[i]) == feedTensors[at]) {
                        source = i;
                        break;
                    }
                }
                if (source < 0) return NULL;
                if (feedOrder == nil && source != (int)at) {
                    feedOrder = [NSMutableArray arrayWithCapacity:feedTensors.count];
                    for (NSUInteger before = 0; before < at; before++) {
                        [feedOrder addObject:@(before)];
                    }
                }
                if (feedOrder != nil) [feedOrder addObject:@(source)];
            }
        } else if (inputCount > 0) {
            return NULL;
        }

        bool open = false;
        for (NSArray<NSNumber *> *shape in outShapes) {
            for (NSNumber *dim in shape) {
                if (dim.longLongValue < 0) open = true;
            }
        }
        if (open) {
            if (@available(macOS 14.0, *)) {
                NSMutableArray<MPSGraphShapedType *> *types =
                    [NSMutableArray arrayWithCapacity:feedTensors.count];
                for (MPSGraphTensor *tensor in feedTensors) [types addObject:feeds[tensor]];
                MPSGraphDevice *device =
                    [MPSGraphDevice deviceWithMTLDevice:jaiGpuMetalDevice()];
                NSArray<MPSGraphShapedType *> *settled =
                    [executable getOutputTypesWithDevice:device
                                              inputTypes:types
                                   compilationDescriptor:descriptor];
                if (settled == nil || settled.count != (NSUInteger)outputCount) return NULL;
                for (int i = 0; i < outputCount; i++) {
                    NSArray<NSNumber *> *shape = settled[(NSUInteger)i].shape;
                    if (shape == nil) return NULL;
                    outShapes[(NSUInteger)i] = shape;
                }
            } else {
                return NULL;
            }
            for (NSArray<NSNumber *> *shape in outShapes) {
                for (NSNumber *dim in shape) {
                    if (dim.longLongValue < 0) return NULL;
                }
            }
        }

        JaiGraphPlan *plan = JAI_ALLOC_ZEROED(JaiGraphPlan, 1);
        plan->executable = (__bridge_retained void *)executable;
        plan->inputShapes = (__bridge_retained void *)[inShapes copy];
        plan->outputShapes = (__bridge_retained void *)[outShapes copy];
        plan->feedOrder = feedOrder != nil ? (__bridge_retained void *)[feedOrder copy] : NULL;
        plan->inputCount = inputCount;
        plan->outputCount = outputCount;
        plan->route = forcedRoute();
        plan->policy = policy;
        return plan;
    }
}

int jaiGraphPlanOutputRank(JaiGraphPlan *plan, int index) {
    if (plan == NULL || index < 0 || index >= plan->outputCount) return -1;
    NSArray *shapes = (__bridge NSArray *)plan->outputShapes;
    return (int)[shapes[(NSUInteger)index] count];
}

bool jaiGraphPlanOutputShape(JaiGraphPlan *plan, int index, int64_t *dims, int rank) {
    if (plan == NULL || dims == NULL || index < 0 || index >= plan->outputCount) return false;
    NSArray<NSArray<NSNumber *> *> *shapes = (__bridge NSArray *)plan->outputShapes;
    NSArray<NSNumber *> *shape = shapes[(NSUInteger)index];
    if ((int)shape.count != rank) return false;
    for (int i = 0; i < rank; i++) dims[i] = shape[(NSUInteger)i].longLongValue;
    return true;
}

static MPSGraphExecutableExecutionDescriptor *blockingRun(void) {
    static MPSGraphExecutableExecutionDescriptor *descriptor;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        descriptor = [MPSGraphExecutableExecutionDescriptor new];
        descriptor.waitUntilCompleted = YES;
    });
    return descriptor;
}

#define JAI_GRAPH_RUN_MUST_BEAT_PIPELINED 0.90

static double medianOfThree(const double v[3]) {
    double a = v[0], b = v[1], c = v[2];
    if (a > b) { double t = a; a = b; b = t; }
    if (b > c) { double t = b; b = c; c = t; }
    if (a > b) { double t = a; a = b; b = t; }
    return b;
}

static void chooseRouteThroughput(JaiGraphPlan *plan, NSArray *feeds, NSArray *results,
                                  id<MTLCommandQueue> queue) {
    MPSGraphExecutable *executable = (__bridge MPSGraphExecutable *)plan->executable;
    const int WARM = 6;
    const int BATCH = 8;
    const int ROUNDS = 3;
    double encoded[3], ran[3];

    for (int i = 0; i < WARM; i++) {
        jaiGpuEncodeExecutable((__bridge void *)executable, (__bridge void *)feeds,
                               (__bridge void *)results);
        jaiGpuSynchronize();
        [executable runWithMTLCommandQueue:queue inputsArray:feeds resultsArray:results
                       executionDescriptor:blockingRun()];
    }
    for (int round = 0; round < ROUNDS; round++) {
        NSDate *startedEncode = [NSDate date];
        for (int i = 0; i < BATCH; i++) {
            jaiGpuEncodeExecutable((__bridge void *)executable, (__bridge void *)feeds,
                                   (__bridge void *)results);
        }
        jaiGpuSynchronize();
        encoded[round] = -[startedEncode timeIntervalSinceNow];

        NSDate *startedRun = [NSDate date];
        for (int i = 0; i < BATCH; i++) {
            [executable runWithMTLCommandQueue:queue inputsArray:feeds resultsArray:results
                           executionDescriptor:blockingRun()];
        }
        ran[round] = -[startedRun timeIntervalSinceNow];
    }
    const double encodedMid = medianOfThree(encoded) / BATCH;
    const double ranMid = medianOfThree(ran) / BATCH;
    plan->route = ranMid < encodedMid * JAI_GRAPH_RUN_MUST_BEAT_PIPELINED ? ROUTE_RUN
                                                                          : ROUTE_ENCODE;
    if (getenv("JAITHON_GRAPH_ROUTE_REPORT") != NULL) {
        fprintf(stderr, "[graph] throughput: encode %.2fms  run %.2fms per call  taking %s\n",
                encodedMid * 1000.0, ranMid * 1000.0,
                plan->route == ROUTE_RUN ? "run" : "encode");
    }
}

static void chooseRoute(JaiGraphPlan *plan, NSArray *feeds, NSArray *results,
                        id<MTLCommandQueue> queue) {
    MPSGraphExecutable *executable = (__bridge MPSGraphExecutable *)plan->executable;
    if (plan->policy == JAI_GRAPH_POLICY_THROUGHPUT) {
        chooseRouteThroughput(plan, feeds, results, queue);
        return;
    }

    const int WARM = 6;
    const int PROBES = 6;
    double encoded = INFINITY;
    double ran = INFINITY;

    for (int i = 0; i < WARM; i++) {
        jaiGpuEncodeExecutable((__bridge void *)executable, (__bridge void *)feeds,
                               (__bridge void *)results);
        jaiGpuSynchronize();
        [executable runWithMTLCommandQueue:queue inputsArray:feeds resultsArray:results
                       executionDescriptor:blockingRun()];
    }
    for (int i = 0; i < PROBES; i++) {
        NSDate *startedEncode = [NSDate date];
        jaiGpuEncodeExecutable((__bridge void *)executable, (__bridge void *)feeds,
                               (__bridge void *)results);
        jaiGpuSynchronize();
        const double tookEncode = -[startedEncode timeIntervalSinceNow];
        if (tookEncode < encoded) encoded = tookEncode;

        NSDate *startedRun = [NSDate date];
        [executable runWithMTLCommandQueue:queue inputsArray:feeds resultsArray:results
                       executionDescriptor:blockingRun()];
        const double tookRun = -[startedRun timeIntervalSinceNow];
        if (tookRun < ran) ran = tookRun;
    }

    plan->route = ran < encoded * JAI_GRAPH_RUN_MUST_BEAT ? ROUTE_RUN : ROUTE_ENCODE;
    if (getenv("JAITHON_GRAPH_ROUTE_REPORT") != NULL) {
        fprintf(stderr, "[graph] encode %.2fms  run %.2fms  taking %s\n",
                encoded * 1000.0, ran * 1000.0,
                plan->route == ROUTE_RUN ? "run" : "encode");
    }
}

// Bind the window at the caller's offset, not the start of the buffer.
static NSArray<MPSGraphTensorData *> *boundFeedsFor(JaiGraphPlan *plan, JaiGpuBuffer **ins,
                                                    const size_t *inOffsets) {
    NSArray<NSArray<NSNumber *> *> *inShapes = (__bridge NSArray *)plan->inputShapes;
    NSMutableArray<MPSGraphTensorData *> *feeds = [NSMutableArray new];
    for (int i = 0; i < plan->inputCount; i++) {
        MPSGraphTensorData *data = (__bridge_transfer MPSGraphTensorData *)
            jaiGpuTensorDataAt(ins[i], inOffsets[i], (__bridge void *)inShapes[(NSUInteger)i]);
        if (data == nil) return nil;
        [feeds addObject:data];
    }
    if (plan->feedOrder == NULL) return feeds;
    NSArray<NSNumber *> *order = (__bridge NSArray *)plan->feedOrder;
    NSMutableArray<MPSGraphTensorData *> *ordered = [NSMutableArray arrayWithCapacity:feeds.count];
    for (NSNumber *source in order) [ordered addObject:feeds[source.unsignedIntegerValue]];
    return ordered;
}

static NSArray<MPSGraphTensorData *> *boundResultsFor(JaiGraphPlan *plan, JaiGpuBuffer **outs,
                                                      const size_t *outOffsets) {
    NSArray<NSArray<NSNumber *> *> *outShapes = (__bridge NSArray *)plan->outputShapes;
    NSMutableArray<MPSGraphTensorData *> *results = [NSMutableArray new];
    for (int i = 0; i < plan->outputCount; i++) {
        MPSGraphTensorData *data = (__bridge_transfer MPSGraphTensorData *)
            jaiGpuTensorDataAt(outs[i], outOffsets[i], (__bridge void *)outShapes[(NSUInteger)i]);
        if (data == nil) return nil;
        [results addObject:data];
    }
    return results;
}

static bool runBound(JaiGraphPlan *plan, JaiGpuBuffer **ins, JaiGpuBuffer **outs,
                     NSArray<MPSGraphTensorData *> *feeds, NSArray<MPSGraphTensorData *> *results,
                     id<MTLCommandQueue> queue) {
    for (int i = 0; i < plan->inputCount; i++) externalWait(ins[i], JAI_EXTERNAL_ENCODE);
    for (int i = 0; i < plan->outputCount; i++) externalWait(outs[i], JAI_EXTERNAL_ENCODE);
    if (plan->route == ROUTE_UNDECIDED) chooseRoute(plan, feeds, results, queue);
    MPSGraphExecutable *executable = (__bridge MPSGraphExecutable *)plan->executable;
    if (plan->route == ROUTE_ENCODE) {
        for (int i = 0; i < plan->inputCount; i++) jaiGpuBufferMark(ins[i]);
        for (int i = 0; i < plan->outputCount; i++) jaiGpuBufferMark(outs[i]);
        return jaiGpuEncodeExecutable((__bridge void *)executable, (__bridge void *)feeds,
                                      (__bridge void *)results);
    }
    if (!jaiGpuFlush()) return false;
    [executable runWithMTLCommandQueue:queue
                          inputsArray:feeds
                         resultsArray:results
                  executionDescriptor:blockingRun()];
    return true;
}

bool jaiGraphRun(JaiGraphPlan *plan, JaiGpuBuffer **ins, const size_t *inOffsets,
                 JaiGpuBuffer **outs, const size_t *outOffsets) {
    if (plan == NULL || outs == NULL || outOffsets == NULL) return false;
    if (plan->inputCount > 0 && (ins == NULL || inOffsets == NULL)) return false;
    id<MTLCommandQueue> queue = jaiGpuMetalQueue();
    if (queue == nil) return false;

    @autoreleasepool {
        const int bound = plan->inputCount + plan->outputCount;
        BoundKey key[bound];
        for (int i = 0; i < plan->inputCount; i++) {
            key[i].buffer = jaiGpuBufferHandle(ins[i]);
            key[i].offset = inOffsets[i];
        }
        for (int i = 0; i < plan->outputCount; i++) {
            key[plan->inputCount + i].buffer = jaiGpuBufferHandle(outs[i]);
            key[plan->inputCount + i].offset = outOffsets[i];
        }
        const size_t keyBytes = sizeof(BoundKey) * (size_t)bound;
        const int hit = boundSlotFor(plan, key, keyBytes);
        NSArray<MPSGraphTensorData *> *feeds = nil;
        NSArray<MPSGraphTensorData *> *results = nil;
        if (hit >= 0) {
            feeds = (__bridge NSArray *)plan->boundFeeds[hit];
            results = (__bridge NSArray *)plan->boundResults[hit];
            for (int i = 0; i < plan->inputCount; i++) ins[i]->untouched = false;
            for (int i = 0; i < plan->outputCount; i++) outs[i]->untouched = false;
        } else {
            feeds = boundFeedsFor(plan, ins, inOffsets);
            results = boundResultsFor(plan, outs, outOffsets);
            if (feeds == nil || results == nil) return false;
            const int slot = plan->boundNext;
            plan->boundNext ^= 1;
            forgetBound(plan, slot);
            plan->boundKeys[slot] =
                (__bridge_retained void *)[NSData dataWithBytes:key length:keyBytes];
            plan->boundFeeds[slot] = (__bridge_retained void *)feeds;
            plan->boundResults[slot] = (__bridge_retained void *)results;
        }
        return runBound(plan, ins, outs, feeds, results, queue);
    }
}


void jaiGraphPlanFree(JaiGraphPlan *plan) {
    if (plan == NULL) return;
    @autoreleasepool {
        CFBridgingRelease(plan->executable);
        CFBridgingRelease(plan->inputShapes);
        CFBridgingRelease(plan->outputShapes);
        if (plan->feedOrder != NULL) CFBridgingRelease(plan->feedOrder);
        forgetBound(plan, 0);
        forgetBound(plan, 1);
    }
    JAI_FREE(JaiGraphPlan, plan);
}
