/* graphplan.m — compiling a graphbuild.m builder into a plan, and running it
 * by whichever route is faster. */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <string.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "native/apple/graphbuild.h"

struct JaiGraphPlan {
    void *executable;   /* MPSGraphExecutable *, +1 */
    void *inputShapes;  /* NSArray<NSArray<NSNumber *> *> *, +1 */
    void *outputShapes; /* NSArray<NSArray<NSNumber *> *> *, +1 */
    /* NSArray<NSNumber *> *, +1, or NULL when the executable takes its inputs
     * in the caller's order: for each of the executable's inputs, which of
     * the caller's it is. */
    void *feedOrder;
    int   inputCount;
    int   outputCount;
    /* Which way this plan reaches the hardware: 0 not decided yet, 1 encoded
     * into the shared command buffer, 2 run by MPSGraph itself. */
    int   route;
    /* How the route is chosen: JAI_GRAPH_POLICY_LATENCY or _THROUGHPUT. */
    int   policy;
};

/* Encoding puts every operation into a Metal command buffer, which is a
 * promise the GPU executes all of it, and it batches with whatever else is
 * queued. Running hands the executable to MPSGraph, which schedules its own
 * work and is free to place parts of it on the Neural Engine or the CPU -- but
 * pays a submission of its own, and cannot batch.
 *
 * Which of those wins depends on the graph, so a plan tries both once and
 * keeps the faster. `JAITHON_GRAPH_ROUTE` set to `encode` or `run` decides it
 * instead, which is how the two are compared. */
enum { ROUTE_UNDECIDED = 0, ROUTE_ENCODE = 1, ROUTE_RUN = 2 };

/* How much quicker running has to be before it is worth losing the overlap
 * that encoding allows. See chooseRoute. */
#define JAI_GRAPH_RUN_MUST_BEAT 0.85

static int forcedRoute(void) {
    const char *setting = getenv("JAITHON_GRAPH_ROUTE");
    if (setting == NULL) return ROUTE_UNDECIDED;
    if (strcmp(setting, "encode") == 0) return ROUTE_ENCODE;
    if (strcmp(setting, "run") == 0) return ROUTE_RUN;
    return ROUTE_UNDECIDED;
}

/* The policy a plan gets when its caller names none.
 * `JAITHON_GRAPH_ROUTE_POLICY=throughput` makes every such plan a throughput
 * one, which is how the policy is tried on a caller before the caller asks for
 * it. Read once. */
static int defaultPolicy(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_GRAPH_ROUTE_POLICY");
        cached = (v != NULL && strcmp(v, "throughput") == 0) ? JAI_GRAPH_POLICY_THROUGHPUT
                                                             : JAI_GRAPH_POLICY_LATENCY;
    }
    return cached;
}

/* `JAITHON_GRAPH_OPT_LEVEL=0` or `=1` puts every graph this runtime compiles
 * at that MPSGraph optimisation level, which is the one-binary A/B for the
 * level choice below. Unset (or anything else), each site picks its own.
 * Read once. */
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

/* The optimisation level for a graph that is only ever encoded into a command
 * buffer, never run by MPSGraph itself.
 *
 * Level one's placement pass is free to put work on the Neural Engine or the
 * CPU, which is the only thing it adds -- and for an encoded graph that is
 * nothing worth having. It tried the Neural Engine for every graph with a
 * half-precision cast in it, printed "error: Incompatible element type for
 * ANE" to stderr once per compile, and on macOS 27 it did place an fp16 NCHW
 * convolution stack there even through encodeToCommandBuffer, where it ran 15%
 * slower than the GPU. Compile and encode cost measured the same at both
 * levels. gpu_graph.m's two compile sites take this too. */
int jaiGraphEncodedLevel(void) {
    const int forced = forcedLevel();
    if (forced >= 0) return forced;
    return 0;
}

/* The level for a plan: a throughput plan is expected to be encoded, a
 * latency one may well be run, and running is where placement can pay. */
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
            /* Level one's placement pass may put parts of the graph on the
             * Neural Engine or the CPU rather than the GPU, which only a run
             * can use; see planLevel. */
            descriptor.optimizationLevel = planLevel(policy);
        }
        MPSGraphExecutable *executable = [graph compileWithDevice:nil
                                                            feeds:feeds
                                                    targetTensors:targets
                                                 targetOperations:nil
                                            compilationDescriptor:descriptor];
        if (executable == nil) return NULL;

        /* The executable takes its inputs in its own order, not the caller's.
         * Every caller so far created its placeholders in the order it lists
         * them, and MPSGraph happens to keep that order, but nothing promises
         * it -- so the plan records where each of the executable's inputs
         * comes from, and a run hands them over in that order. */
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

        /* A shape the builder could not settle is asked of the executable,
         * which knows the input shapes it was compiled for and so can say
         * what comes out. Shape inference on a sizeTensor resize is the case
         * that needs it today, when the resize's batch or channels were not
         * known either. An output that is still open after that has no
         * buffer that could be sized for it, so there is no plan. */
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

        JaiGraphPlan *plan = JAI_ALLOC(JaiGraphPlan, 1);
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

/* One execution by each route, timed, so the plan can keep the faster. Both
 * wait for the work to land, which is the only way the numbers mean anything;
 * it costs two submissions once in a plan's life. */
/* Running hands the work to the queue and, left to itself, returns before it
 * is done -- the results are not in the buffers yet.
 *
 * That went unnoticed for as long as every read of a device buffer drained
 * the whole queue, because the graph submits to the same queue as everything
 * else and draining it swept the graph's own work up too. Once a read waited
 * only for the work that wrote the buffer it was reading, an Add over two fed
 * tensors started coming back with whatever the buffer held before.
 *
 * Waiting here rather than tracking the graph's command buffer keeps the
 * contract of this route what its name says: when it returns, the answer is
 * there. The route that does not wait is the encoding one, and a caller who
 * wants the overlap takes that. */
static MPSGraphExecutableExecutionDescriptor *blockingRun(void) {
    static MPSGraphExecutableExecutionDescriptor *descriptor;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        descriptor = [MPSGraphExecutableExecutionDescriptor new];
        descriptor.waitUntilCompleted = YES;
    });
    return descriptor;
}

/* How much quicker running has to be, over a pipelined batch, before a
 * throughput plan gives up encoding. */
#define JAI_GRAPH_RUN_MUST_BEAT_PIPELINED 0.90

static double medianOfThree(const double v[3]) {
    double a = v[0], b = v[1], c = v[2];
    if (a > b) { double t = a; a = b; b = t; }
    if (b > c) { double t = b; b = c; c = t; }
    if (a > b) { double t = a; a = b; b = t; }
    return b;
}

/* The route for a plan that will be called back to back -- a training step,
 * a batch over a dataset -- where what matters is how many calls a second go
 * through, not how long one takes.
 *
 * The latency probe below times one call at a time, encode-and-wait against a
 * blocking run, and that is the wrong question for a loop: encoding returns
 * at once and lets the next call's host work overlap this one's GPU work,
 * while running blocks on every call. Measured on a [784-512-512-10]
 * compiled training step the two were within noise one call at a time, so the
 * probe picked by coin toss -- and the step then read 273 ms in one process
 * and 176-186 ms in three, with run at 302 ms and encode at 202 ms when each
 * was forced. So each route is timed over a batch of calls in flight, the two
 * batches alternated, three times, and the medians compared. Running has to
 * be clearly faster to win, because the cost of guessing wrong is lopsided:
 * encode at worst matches run, and run at worst loses all the overlap. */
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

    /* Best of several, warmed first and taken in turns.
     *
     * Warmed because the GPU does not run at its working speed until it has
     * been busy for a while: the first few executions of either route measure
     * the clock coming up rather than the route. In turns because the two are
     * usually within a few per cent of each other, so a ramp part way through
     * a run of one route and not the other decides the answer -- one encode
     * probe that came out at 4.55 ms against its usual 3.18 handed a live loop
     * to the blocking route and cost it twenty frames a second. Alternating
     * puts both routes under whatever the clock is doing at the time. */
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

    /* Encoding wins ties, and then some.
     *
     * The two are not interchangeable at equal speed: running submits to the
     * queue and blocks until the answer is there, while encoding leaves the
     * work queued and returns, so the caller can do something else while the
     * GPU gets on with it. A live loop that hands over one frame's network and
     * then draws the frame before it costs the slower of the two halves when
     * the route encodes and their sum when it runs.
     *
     * Measured on YOLOv8n the two came out at 3.18 and 3.24 ms, close enough
     * that the probe picked differently from one run to the next and the loop
     * around it ran at either 128 or 105 frames a second depending. Running
     * has to be clearly quicker, not incidentally quicker, to be worth giving
     * that up for. */
    plan->route = ran < encoded * JAI_GRAPH_RUN_MUST_BEAT ? ROUTE_RUN : ROUTE_ENCODE;
    if (getenv("JAITHON_GRAPH_ROUTE_REPORT") != NULL) {
        fprintf(stderr, "[graph] encode %.2fms  run %.2fms  taking %s\n",
                encoded * 1000.0, ran * 1000.0,
                plan->route == ROUTE_RUN ? "run" : "encode");
    }
}

bool jaiGraphRun(JaiGraphPlan *plan, JaiGpuBuffer **ins, const size_t *inOffsets,
                 JaiGpuBuffer **outs, const size_t *outOffsets) {
    if (plan == NULL || outs == NULL || outOffsets == NULL) return false;
    if (plan->inputCount > 0 && (ins == NULL || inOffsets == NULL)) return false;
    id<MTLCommandQueue> queue = jaiGpuMetalQueue();
    if (queue == nil) return false;

    @autoreleasepool {
        NSArray<NSArray<NSNumber *> *> *inShapes = (__bridge NSArray *)plan->inputShapes;
        NSArray<NSArray<NSNumber *> *> *outShapes = (__bridge NSArray *)plan->outputShapes;
        /* Through the window the caller asked for, not from the start of the
         * buffer. A sliced batch is a view with an origin, and binding the
         * whole buffer instead feeds the first batch every time -- training
         * that reports a falling loss while it fits one batch over and over. */
        NSMutableArray<MPSGraphTensorData *> *feeds = [NSMutableArray new];
        for (int i = 0; i < plan->inputCount; i++) {
            MPSGraphTensorData *data = (__bridge_transfer MPSGraphTensorData *)
                jaiGpuTensorDataAt(ins[i], inOffsets[i],
                                   (__bridge void *)inShapes[(NSUInteger)i]);
            if (data == nil) return false;
            [feeds addObject:data];
        }
        if (plan->feedOrder != NULL) {
            NSArray<NSNumber *> *order = (__bridge NSArray *)plan->feedOrder;
            NSMutableArray<MPSGraphTensorData *> *ordered =
                [NSMutableArray arrayWithCapacity:feeds.count];
            for (NSNumber *source in order) [ordered addObject:feeds[source.unsignedIntegerValue]];
            feeds = ordered;
        }
        NSMutableArray<MPSGraphTensorData *> *results = [NSMutableArray new];
        for (int i = 0; i < plan->outputCount; i++) {
            MPSGraphTensorData *data = (__bridge_transfer MPSGraphTensorData *)
                jaiGpuTensorDataAt(outs[i], outOffsets[i],
                                   (__bridge void *)outShapes[(NSUInteger)i]);
            if (data == nil) return false;
            [results addObject:data];
        }

        if (plan->route == ROUTE_UNDECIDED) chooseRoute(plan, feeds, results, queue);

        MPSGraphExecutable *executable = (__bridge MPSGraphExecutable *)plan->executable;
        if (plan->route == ROUTE_ENCODE) {
            /* Marked here and not a line earlier. The work goes into whatever
             * batch is open at the moment it is encoded, and choosing the
             * route drains the queue several times over on the way to a
             * decision -- a mark taken before that names a batch that has
             * been and gone, and a later read of the output waits for
             * nothing and sees whatever the buffer held before. */
            for (int i = 0; i < plan->inputCount; i++) jaiGpuBufferMark(ins[i]);
            for (int i = 0; i < plan->outputCount; i++) jaiGpuBufferMark(outs[i]);
            return jaiGpuEncodeExecutable((__bridge void *)executable,
                                          (__bridge void *)feeds,
                                          (__bridge void *)results);
        }
        /* Running submits straight to the queue, so anything already encoded
         * and not yet committed has to go first or it would land after. */
        if (!jaiGpuFlush()) return false;
        [executable runWithMTLCommandQueue:queue
                              inputsArray:feeds
                             resultsArray:results
                      executionDescriptor:blockingRun()];
        return true;
    }
}

void jaiGraphPlanFree(JaiGraphPlan *plan) {
    if (plan == NULL) return;
    @autoreleasepool {
        CFBridgingRelease(plan->executable);
        CFBridgingRelease(plan->inputShapes);
        CFBridgingRelease(plan->outputShapes);
        if (plan->feedOrder != NULL) CFBridgingRelease(plan->feedOrder);
    }
    JAI_FREE(JaiGraphPlan, plan);
}
