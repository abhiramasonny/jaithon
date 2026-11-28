// gpu_queue.m: the one open Metal command buffer, its batch numbers, in-flight backpressure, flush and sync, and the kernels encoded into it.

#ifdef __APPLE__

#include "native/apple/gpu_internal.h"

#include <errno.h>
#include <pthread.h>

id<MTLCommandBuffer> gAsyncCommands;
id<MTLComputeCommandEncoder> gAsyncEncoder;
static NSMutableArray<id<MTLCommandBuffer>> *gInFlight;

static NSMutableDictionary<NSString *, id<MTLLibrary>> *gSourceLibraries;

#define JAI_GPU_MAX_IN_FLIGHT 16
#define JAI_GPU_TABLE_BYTES 4096
#define JAI_GPU_AUTO_COMMIT 0
#define JAI_GPU_KERNEL_COMMIT 64
#define JAI_GPU_IDLE_KICK 8
#define JAI_GPU_IDLE_DEPTH 2
#define JAI_GPU_BATCH_UNITS 4096
#define JAI_GPU_FIRST_BATCH_UNITS 512
#define JAI_GPU_BATCH_MS 250
#define JAI_GPU_WAIT_SECONDS 120.0

static uint64_t gBatchCounter;
static uint64_t gMarkSeq;
static uint64_t gSyncedSeq;
static uint64_t gOpenBatch;
static unsigned gOpenEncoded;
static unsigned gOpenGraphs;
static bool gOpenHasGraph;
static int gAutoCommit = -1;
static int gKernelCommit = -1;
static int gIdleKick = -1;
static uint64_t gLastCommitted;
static int gBatchUnits = -1;
static double gBatchSeconds = -1.0;
static double gWaitSeconds = -1.0;
static int gEncoderStatus = -1;
static _Atomic double gUnitSeconds;
static double gFirstGraphAt;
static _Atomic double gLastEnd;
static _Atomic int64_t gQueuedUnits;

static double uptimeNow(void) {
    return (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-9;
}
static _Atomic uint64_t gDoneBatch;
static NSMutableArray<NSNumber *> *gInFlightBatch;
static int gFineSync;

uint64_t doneBatch(void) {
    return atomic_load_explicit(&gDoneBatch, memory_order_acquire);
}

void noteDone(uint64_t batch) {
    uint64_t seen = atomic_load_explicit(&gDoneBatch, memory_order_relaxed);
    while (seen < batch) {
        if (atomic_compare_exchange_weak_explicit(&gDoneBatch, &seen, batch,
                                                  memory_order_release,
                                                  memory_order_relaxed)) {
            return;
        }
    }
}

static bool fineSyncEnabled(void) {
    if (gFineSync == 0) {
        const char *setting = getenv("JAITHON_GPU_FINE_SYNC");
        gFineSync = (setting != NULL && strcmp(setting, "0") == 0) ? 2 : 1;
    }
    return gFineSync == 1;
}

static void commitOpenLocked(void);
static uint64_t takeFrontLocked(void);
static void ensureInFlight(void);

static pthread_mutex_t gErrorLock = PTHREAD_MUTEX_INITIALIZER;
static char gLastError[1024];
static char gLastErrorCopy[1024];
static atomic_bool gErrorPending;

static void recordGpuError(const char *fmt, ...) JAI_PRINTF(1, 2);
static void recordGpuError(const char *fmt, ...) {
    pthread_mutex_lock(&gErrorLock);
    if (!atomic_load(&gErrorPending)) {
        va_list args;
        va_start(args, fmt);
        vsnprintf(gLastError, sizeof gLastError, fmt, args);
        va_end(args);
        atomic_store(&gErrorPending, true);
    }
    pthread_mutex_unlock(&gErrorLock);
}

void recordGpuFailure(const char *message) {
    recordGpuError("%s", message != NULL ? message : "work on another device failed");
}

static bool failurePending(void) {
    return atomic_load(&gErrorPending);
}

const char *jaiGpuTakeError(void) {
    pthread_mutex_lock(&gErrorLock);
    if (atomic_load(&gErrorPending)) {
        memcpy(gLastErrorCopy, gLastError, sizeof gLastErrorCopy);
    } else {
        gLastErrorCopy[0] = '\0';
    }
    gLastError[0] = '\0';
    atomic_store(&gErrorPending, false);
    pthread_mutex_unlock(&gErrorLock);
    return gLastErrorCopy;
}

static bool encoderStatusOn(void) {
    if (gEncoderStatus < 0) {
        const char *setting = getenv("JAITHON_GPU_ENCODER_STATUS");
        gEncoderStatus = setting != NULL && strcmp(setting, "0") != 0 ? 1 : 0;
    }
    return gEncoderStatus == 1;
}

id<MTLCommandBuffer> newAsyncCommandBuffer(void) {
    if (gQueue == nil) return nil;
    if (!encoderStatusOn()) return [gQueue commandBuffer];
    MTLCommandBufferDescriptor *desc = [MTLCommandBufferDescriptor new];
    desc.errorOptions = MTLCommandBufferErrorOptionEncoderExecutionStatus;
    return [gQueue commandBufferWithDescriptor:desc];
}

static const char *commandErrorName(NSInteger code) {
    switch (code) {
    case MTLCommandBufferErrorInternal:        return "internal error";
    case MTLCommandBufferErrorTimeout:         return "timeout";
    case MTLCommandBufferErrorPageFault:       return "page fault";
    case MTLCommandBufferErrorAccessRevoked:   return "access revoked";
    case MTLCommandBufferErrorNotPermitted:    return "not permitted";
    case MTLCommandBufferErrorOutOfMemory:     return "out of memory";
    case MTLCommandBufferErrorInvalidResource: return "invalid resource";
    case MTLCommandBufferErrorMemoryless:      return "memoryless";
    case MTLCommandBufferErrorDeviceRemoved:   return "device removed";
    case MTLCommandBufferErrorStackOverflow:   return "stack overflow";
    default:                                   return "unrecognised code";
    }
}

static const char *encoderStateName(MTLCommandEncoderErrorState state) {
    switch (state) {
    case MTLCommandEncoderErrorStateCompleted: return "completed";
    case MTLCommandEncoderErrorStateAffected:  return "affected";
    case MTLCommandEncoderErrorStatePending:   return "pending";
    case MTLCommandEncoderErrorStateFaulted:   return "faulted";
    default:                                   return "unknown";
    }
}

static const char *utf8Or(NSString *text, const char *fallback) {
    const char *raw = text != nil ? [text UTF8String] : NULL;
    return raw != NULL ? raw : fallback;
}

static void recordCommandError(id<MTLCommandBuffer> done, uint64_t batch) {
    @autoreleasepool {
        NSError *error = done.error;
        NSMutableString *encoders = nil;
        id infos = error.userInfo[MTLCommandBufferEncoderInfoErrorKey];
        if ([infos isKindOfClass:[NSArray class]] && [(NSArray *)infos count] > 0) {
            encoders = [NSMutableString string];
            for (id<MTLCommandBufferEncoderInfo> info in (NSArray *)infos) {
                [encoders appendFormat:@"%@%@ %s", encoders.length > 0 ? @", " : @"",
                                       info.label.length > 0 ? info.label : @"(unlabelled)",
                                       encoderStateName(info.errorState)];
            }
        }
        char which[48];
        if (batch != 0) {
            snprintf(which, sizeof which, "for batch %llu", (unsigned long long)batch);
        } else {
            snprintf(which, sizeof which, "of a synchronous dispatch");
        }
        recordGpuError("the Metal command buffer %s failed: %s code %ld (%s): %s%s%s",
                       which,
                       error != nil ? utf8Or(error.domain, "?") : "no NSError",
                       error != nil ? (long)error.code : 0L,
                       error != nil ? commandErrorName(error.code) : "status error",
                       error != nil ? utf8Or(error.localizedDescription, "") : "",
                       encoders != nil ? "; encoders: "
                                       : (encoderStatusOn() ? ""
                                          : "; JAITHON_GPU_ENCODER_STATUS=1 adds which encoder failed"),
                       encoders != nil ? utf8Or(encoders, "") : "");
    }
}

static double waitTimeoutSeconds(void) {
    if (gWaitSeconds < 0.0) {
        const char *setting = getenv("JAITHON_GPU_WAIT_TIMEOUT");
        gWaitSeconds = setting != NULL ? atof(setting) : JAI_GPU_WAIT_SECONDS;
        if (!(gWaitSeconds >= 0.0)) gWaitSeconds = JAI_GPU_WAIT_SECONDS;
    }
    return gWaitSeconds;
}

static pthread_mutex_t gDoneLock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  gDoneCond = PTHREAD_COND_INITIALIZER;

static void signalDone(void) {
    pthread_mutex_lock(&gDoneLock);
    pthread_cond_broadcast(&gDoneCond);
    pthread_mutex_unlock(&gDoneLock);
}

static int gDebugStall = -1;
static id<MTLSharedEvent> gStallEvent;

static void injectStallLocked(id<MTLCommandBuffer> commands) {
    if (gDebugStall < 0) {
        const char *setting = getenv("JAITHON_GPU_DEBUG_STALL");
        gDebugStall = setting != NULL && strcmp(setting, "0") != 0 ? 1 : 0;
    }
    if (gDebugStall != 1 || gStallEvent != nil) return;
    gStallEvent = [gDevice newSharedEvent];
    if (gStallEvent == nil) return;
    [commands encodeWaitForEvent:gStallEvent value:1];
}

static void releaseStall(void) {
    if (gStallEvent != nil) gStallEvent.signaledValue = 1;
}

static bool waitBatch(id<MTLCommandBuffer> commands, uint64_t batch) {
    if (commands == nil) return true;
    if (doneBatch() < batch) {
        meterCount(JAI_METER_BLOCKS);
        const double limit = waitTimeoutSeconds();
        bool timedOut = false;
        pthread_mutex_lock(&gDoneLock);
        if (limit <= 0.0) {
            while (doneBatch() < batch) pthread_cond_wait(&gDoneCond, &gDoneLock);
        } else {
            const double deadline = uptimeNow() + limit;
            while (doneBatch() < batch) {
                const double left = deadline - uptimeNow();
                if (left <= 0.0) {
                    timedOut = true;
                    break;
                }
                const double whole = floor(left);
                struct timespec span = {
                    .tv_sec = (time_t)whole,
                    .tv_nsec = (long)((left - whole) * 1e9),
                };
                pthread_cond_timedwait_relative_np(&gDoneCond, &gDoneLock, &span);
            }
        }
        pthread_mutex_unlock(&gDoneLock);
        if (timedOut) {
            const MTLCommandBufferStatus status = [commands status];
            recordGpuError("GPU work queued in batch %llu did not finish within %g s "
                           "(command buffer status %ld); the device is hung or heavily "
                           "contended. JAITHON_GPU_WAIT_TIMEOUT sets the limit in seconds",
                           (unsigned long long)batch, limit, (long)status);
            releaseStall();
            return false;
        }
    }
    [commands waitUntilCompleted];
    return true;
}

static void requeueLocked(NSArray<id<MTLCommandBuffer>> *commands,
                          NSArray<NSNumber *> *batches, NSUInteger from) {
    if (from >= commands.count) return;
    ensureInFlight();
    const NSRange rest = NSMakeRange(from, commands.count - from);
    NSIndexSet *front = [NSIndexSet indexSetWithIndexesInRange:NSMakeRange(0, rest.length)];
    [gInFlight insertObjects:[commands subarrayWithRange:rest] atIndexes:front];
    [gInFlightBatch insertObjects:[batches subarrayWithRange:rest] atIndexes:front];
}

static void requeueOneLocked(id<MTLCommandBuffer> commands, uint64_t batch) {
    ensureInFlight();
    [gInFlight insertObject:commands atIndex:0];
    [gInFlightBatch insertObject:@(batch) atIndex:0];
}

static bool waitOldest(id<MTLCommandBuffer> oldest, uint64_t batch) {
    if (oldest == nil) return !failurePending();
    if (!waitBatch(oldest, batch)) {
        @synchronized(gQueue) {
            requeueOneLocked(oldest, batch);
        }
        return false;
    }
    noteDone(batch);
    return !failurePending();
}

static int autoCommitThreshold(void) {
    if (gAutoCommit < 0) {
        const char *setting = getenv("JAITHON_GPU_AUTO_COMMIT");
        gAutoCommit = setting != NULL ? atoi(setting) : JAI_GPU_AUTO_COMMIT;
        if (gAutoCommit < 0) gAutoCommit = 0;
    }
    return gAutoCommit;
}

static int kernelCommitThreshold(void) {
    if (gKernelCommit < 0) {
        const char *setting = getenv("JAITHON_GPU_KERNEL_COMMIT");
        gKernelCommit = setting != NULL ? atoi(setting) : JAI_GPU_KERNEL_COMMIT;
        if (gKernelCommit < 0) gKernelCommit = 0;
    }
    return gKernelCommit;
}

static int idleKickThreshold(void) {
    if (gIdleKick < 0) {
        const char *setting = getenv("JAITHON_GPU_IDLE_KICK");
        gIdleKick = setting != NULL ? atoi(setting) : JAI_GPU_IDLE_KICK;
        if (gIdleKick < 0) gIdleKick = 0;
    }
    return gIdleKick;
}

static int batchCapUnits(void) {
    if (gBatchUnits < 0) {
        const char *setting = getenv("JAITHON_GPU_BATCH_CAP");
        gBatchUnits = setting != NULL ? atoi(setting) : JAI_GPU_BATCH_UNITS;
        if (gBatchUnits < 0) gBatchUnits = 0;
    }
    return gBatchUnits;
}

static double batchCapSeconds(void) {
    if (gBatchSeconds < 0.0) {
        const char *setting = getenv("JAITHON_GPU_BATCH_MS");
        gBatchSeconds = (setting != NULL ? atof(setting) : (double)JAI_GPU_BATCH_MS) / 1000.0;
        if (!(gBatchSeconds >= 0.0)) gBatchSeconds = 0.0;
    }
    return gBatchSeconds;
}

static bool shouldCommitLocked(bool afterGraph) {
    if (gAsyncCommands == nil) return false;
    if (!afterGraph) {
        const int global = autoCommitThreshold();
        if (global > 0 && gOpenEncoded >= (unsigned)global) return true;
        const int kernels = kernelCommitThreshold();
        if (kernels > 0 && !gOpenHasGraph && gOpenEncoded >= (unsigned)kernels) return true;
        const int kick = idleKickThreshold();
        if (kernels > 0 && kick > 0 && !gOpenHasGraph && gOpenEncoded >= (unsigned)kick &&
            gLastCommitted < doneBatch() + JAI_GPU_IDLE_DEPTH) {
            return true;
        }
    }
    const unsigned units = gOpenEncoded + gOpenGraphs;
    const int cap = batchCapUnits();
    if (cap <= 0) return false;
    const double perUnit = atomic_load_explicit(&gUnitSeconds, memory_order_relaxed);
    const unsigned most = perUnit > 0.0 || cap < JAI_GPU_FIRST_BATCH_UNITS
        ? (unsigned)cap : JAI_GPU_FIRST_BATCH_UNITS;
    if (units >= most) return true;
    const double capSeconds = batchCapSeconds();
    if (capSeconds > 0.0 && perUnit > 0.0 && perUnit * (double)units >= capSeconds) return true;
    return false;
}

static void ensureInFlight(void) {
    if (gInFlight == nil) gInFlight = [[NSMutableArray alloc] init];
    if (gInFlightBatch == nil) gInFlightBatch = [[NSMutableArray alloc] init];
}

void beginBatchLocked(void) {
    gOpenBatch = ++gBatchCounter;
}

void markLocked(JaiGpuBuffer *b) {
    if (b == NULL || gQueue == nil) return;
<<<<<<< HEAD
    if (b->external != NULL) externalWait(b, JAI_EXTERNAL_ENCODE);
||||||| adc48475
=======
    if (replayCapturing()) replaySpoilLocked("work that is not a kernel dispatch");
>>>>>>> main
    b->untouched = false;
    b->markSeq = ++gMarkSeq;
    if (gOpenBatch == 0) {
        if (gAsyncCommands == nil) {
            gAsyncCommands = newAsyncCommandBuffer();
            if (gAsyncCommands == nil) return;
        }
        beginBatchLocked();
    }
    b->lastBatch = gOpenBatch;
}

bool jaiGpuWaitFor(JaiGpuBuffer *b);

void mark(JaiGpuBuffer *b) {
    if (b == NULL || gQueue == nil) return;
    @synchronized(gQueue) {
        markLocked(b);
    }
}

void jaiGpuBufferMark(JaiGpuBuffer *b) { mark(b); }

static void writeError(char *buf, size_t size, const char *fmt, ...) JAI_PRINTF(3, 4);

static void writeError(char *buf, size_t size, const char *fmt, ...) {
    if (buf == NULL || size == 0) return;
    va_list args;
    va_start(args, fmt);
    int written = vsnprintf(buf, size, fmt, args);
    va_end(args);
    if (written < 0) buf[0] = '\0';
}

JaiGpuKernel *jaiGpuCompile(const char *source, const char *entryPoint,
                            char *errBuf, size_t errBufSize) {
    if (errBuf != NULL && errBufSize > 0) errBuf[0] = '\0';

    if (source == NULL || entryPoint == NULL || entryPoint[0] == '\0') {
        writeError(errBuf, errBufSize, "kernel source and entry point are required");
        return NULL;
    }
    if (!ensureDevice()) {
        writeError(errBuf, errBufSize, "no Metal device is available");
        return NULL;
    }

    @autoreleasepool {
        NSString *text = [NSString stringWithUTF8String:source];
        NSString *entry = [NSString stringWithUTF8String:entryPoint];
        if (text == nil || entry == nil) {
            writeError(errBuf, errBufSize, "kernel source is not valid UTF-8");
            return NULL;
        }

        NSError *error = nil;
        id<MTLLibrary> library = nil;
        @synchronized(gQueue) {
            if (gSourceLibraries == nil) {
                gSourceLibraries = [[NSMutableDictionary alloc] init];
            }
            library = gSourceLibraries[text];
            if (library == nil) {
                library = [gDevice newLibraryWithSource:text options:nil error:&error];
                if (library != nil) gSourceLibraries[text] = library;
            }
        }
        if (library == nil) {
            const char *text8 = error != nil ? [[error localizedDescription] UTF8String] : NULL;
            writeError(errBuf, errBufSize, "%s",
                       text8 != NULL ? text8 : "Metal shader compilation failed");
            return NULL;
        }

        id<MTLFunction> function = [library newFunctionWithName:entry];
        if (function == nil) {
            writeError(errBuf, errBufSize, "no kernel function named '%s' in this source",
                       entryPoint);
            return NULL;
        }
        if ([function functionType] != MTLFunctionTypeKernel) {
            writeError(errBuf, errBufSize, "'%s' is not a kernel function", entryPoint);
            return NULL;
        }

        id<MTLComputePipelineState> pipeline =
            [gDevice newComputePipelineStateWithFunction:function error:&error];
        meterCount(JAI_METER_PIPELINES);
        if (pipeline == nil) {
            const char *text8 = error != nil ? [[error localizedDescription] UTF8String] : NULL;
            writeError(errBuf, errBufSize, "%s",
                       text8 != NULL ? text8 : "could not build a compute pipeline");
            return NULL;
        }

        JaiGpuKernel *k = JAI_ALLOC_ZEROED(JaiGpuKernel, 1);
        k->pipeline = (__bridge_retained void *)pipeline;
        return k;
    }
}

void encodeDispatch(id<MTLComputeCommandEncoder> encoder,
                           id<MTLComputePipelineState> pipeline,
                           NSUInteger threads, NSUInteger groupSize) {
    if (threads == 0) return;

    const NSUInteger maxGroup = [pipeline maxTotalThreadsPerThreadgroup];
    const NSUInteger width = [pipeline threadExecutionWidth];

    if (groupSize == 0) {
        groupSize = maxGroup < JAI_DEFAULT_GROUP ? maxGroup : JAI_DEFAULT_GROUP;

        if (width > 1 && groupSize > width) {
            groupSize -= groupSize % width;
        }

        if (groupSize == 0)
            groupSize = width != 0 ? width : 1;
    } else if (groupSize > maxGroup) {
        groupSize = maxGroup;
    }

    if (groupSize > threads)
        groupSize = threads;

    if (groupSize == 0)
        groupSize = 1;

    const MTLSize group = MTLSizeMake(groupSize, 1, 1);

    if (gNonUniformThreadgroups) {
        [encoder dispatchThreads:MTLSizeMake(threads, 1, 1)
           threadsPerThreadgroup:group];
    } else {
        const NSUInteger groups = (threads + groupSize - 1) / groupSize;
        [encoder dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                threadsPerThreadgroup:group];
    }
}

void jaiGpuKernelFree(JaiGpuKernel *k) {
    if (k == NULL) return;
    @autoreleasepool {
        CFBridgingRelease(k->pipeline);
        k->pipeline = NULL;
    }
    JAI_FREE(JaiGpuKernel, k);
}

int jaiGpuMaxThreadsPerGroup(JaiGpuKernel *k) {
    if (k == NULL || k->pipeline == NULL) return 0;
    id<MTLComputePipelineState> pipeline =
        (__bridge id<MTLComputePipelineState>)k->pipeline;
    return (int)[pipeline maxTotalThreadsPerThreadgroup];
}

static bool dispatchKernel(JaiGpuKernel *k, JaiGpuBuffer **buffers, int count,
                           const uint32_t *scalars, int scalarCount,
                           int threads, int groupSize, const size_t *byteOffsets,
                           bool wait) {
    if (k == NULL || k->pipeline == NULL || threads <= 0) return false;
    if (count < 0 || (count > 0 && buffers == NULL)) return false;
    dispatchTraceTick(0);
    if (scalarCount < 0 || (scalarCount > 0 && scalars == NULL)) return false;
    if (groupSize < 0) return false;
    if (!ensureDevice()) return false;
    for (int i = 0; i < count; i++) {
        if (buffers[i] == NULL || buffers[i]->buffer == NULL) return false;
    }

    @autoreleasepool {
        id<MTLComputePipelineState> pipeline =
            (__bridge id<MTLComputePipelineState>)k->pipeline;
        if (!wait) {
            id<MTLCommandBuffer> oldest = nil;
            uint64_t oldestBatch = 0;
            @synchronized(gQueue) {
                if (replayCapturing()) {
                    return replayRecordLocked(pipeline, buffers, count, byteOffsets, scalars,
                                              scalarCount, threads, groupSize);
                }
                if (gAsyncCommands == nil) {
                    gAsyncCommands = newAsyncCommandBuffer();
                    if (gAsyncCommands == nil) return false;
                    beginBatchLocked();
                }
                if (gAsyncEncoder == nil) {
                    gAsyncEncoder = [gAsyncCommands computeCommandEncoder];
                    if (gAsyncEncoder == nil) {
                        gAsyncCommands = nil;
                        return false;
                    }
                    meterCount(JAI_METER_COMPUTE_ENCODERS);
                }
                meterCount(JAI_METER_KERNELS);

                [gAsyncEncoder setComputePipelineState:pipeline];
                for (int i = 0; i < count; i++) markLocked(buffers[i]);
                for (int i = 0; i < count; i++)
                    [gAsyncEncoder setBuffer:(__bridge id<MTLBuffer>)buffers[i]->buffer
                                      offset:byteOffsets != NULL ? byteOffsets[i] : 0
                                     atIndex:(NSUInteger)i];
                for (int i = 0; i < scalarCount; i++)
                    [gAsyncEncoder setBytes:&scalars[i]
                                     length:sizeof scalars[i]
                                    atIndex:(NSUInteger)(count + i)];
                encodeDispatch(gAsyncEncoder, pipeline, (NSUInteger)threads,
                               (NSUInteger)groupSize);
                gOpenEncoded++;
                if (shouldCommitLocked(false)) {
                    commitOpenLocked();
                    if (gInFlight != nil && gInFlight.count > JAI_GPU_MAX_IN_FLIGHT) {
                        oldest = gInFlight[0];
                        oldestBatch = takeFrontLocked();
                    }
                }
            }
            if (oldest != nil) return waitOldest(oldest, oldestBatch);
            return true;
        }

        if (replayCapturing()) {
            @synchronized(gQueue) { replaySpoilLocked("a dispatch that waits for its result"); }
        }
        if (!jaiGpuSynchronize()) return false;
        id<MTLCommandBuffer> commands = [gQueue commandBufferWithUnretainedReferences];
        if (commands == nil) return false;
        id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
        if (encoder == nil) return false;

        [encoder setComputePipelineState:pipeline];
        for (int i = 0; i < count; i++) {
            [encoder setBuffer:(__bridge id<MTLBuffer>)buffers[i]->buffer
                        offset:byteOffsets != NULL ? byteOffsets[i] : 0
                       atIndex:(NSUInteger)i];
        }
        for (int i = 0; i < scalarCount; i++) {
            [encoder setBytes:&scalars[i]
                       length:sizeof scalars[i]
                      atIndex:(NSUInteger)(count + i)];
        }

        encodeDispatch(encoder, pipeline, (NSUInteger)threads,
                       (NSUInteger)groupSize);
        [encoder endEncoding];
        NSMutableArray<id<MTLBuffer>> *held = [NSMutableArray arrayWithCapacity:(NSUInteger)count];
        for (int i = 0; i < count; i++) [held addObject:(__bridge id<MTLBuffer>)buffers[i]->buffer];
        dispatch_semaphore_t finished = dispatch_semaphore_create(0);
        [commands addCompletedHandler:^(id<MTLCommandBuffer> done) {
            (void)done;
            (void)held;
            dispatch_semaphore_signal(finished);
        }];
        meterCount(JAI_METER_COMMITS);
        meterCount(JAI_METER_COMPUTE_ENCODERS);
        meterCount(JAI_METER_KERNELS);
        meterCount(JAI_METER_BLOCKS);
        [commands commit];
        const double limit = waitTimeoutSeconds();
        const dispatch_time_t until = limit > 0.0
            ? dispatch_time(DISPATCH_TIME_NOW, (int64_t)(limit * 1e9))
            : DISPATCH_TIME_FOREVER;
        if (dispatch_semaphore_wait(finished, until) != 0) {
            recordGpuError("a synchronous dispatch did not finish within %g s; the "
                           "device is hung or heavily contended", limit);
            return false;
        }
        [commands waitUntilCompleted];
        meterNote(commands, 1u);
        if ([commands status] == MTLCommandBufferStatusCompleted) return true;
        recordCommandError(commands, 0);
        return false;
    }
}

bool jaiGpuDispatch(JaiGpuKernel *k, JaiGpuBuffer **buffers, int count,
                    const uint32_t *scalars, int scalarCount,
                    int threads, int groupSize, const size_t *byteOffsets) {
    return dispatchKernel(k, buffers, count, scalars, scalarCount,
                          threads, groupSize, byteOffsets, true);
}

bool jaiGpuDispatchAsync(JaiGpuKernel *k, JaiGpuBuffer **buffers, int count,
                         const uint32_t *scalars, int scalarCount,
                         int threads, int groupSize, const size_t *byteOffsets) {
    return dispatchKernel(k, buffers, count, scalars, scalarCount,
                          threads, groupSize, byteOffsets, false);
}

bool jaiGpuDispatchTableAsync(JaiGpuKernel *k, JaiGpuBuffer **buffers,
                              const size_t *byteOffsets, int count,
                              JaiGpuBuffer **table, const size_t *tableOffsets,
                              int tableCount, const uint32_t *words, int wordCount,
                              int threads, int groupSize) {
    if (k == NULL || k->pipeline == NULL || threads <= 0 || groupSize < 0) return false;
    if (count < 0 || (count > 0 && buffers == NULL)) return false;
    if (tableCount <= 0 || table == NULL || tableOffsets == NULL) return false;
    if ((size_t)tableCount * sizeof(uint64_t) > JAI_GPU_TABLE_BYTES) return false;
    if (wordCount <= 0 || words == NULL) return false;
    if ((size_t)wordCount * sizeof(uint32_t) > JAI_GPU_TABLE_BYTES) return false;
    dispatchTraceTick(0);
    if (!ensureDevice()) return false;
    for (int i = 0; i < count; i++) {
        if (buffers[i] == NULL || buffers[i]->buffer == NULL) return false;
    }
    for (int i = 0; i < tableCount; i++) {
        if (table[i] == NULL || table[i]->buffer == NULL) return false;
    }

    @autoreleasepool {
        id<MTLComputePipelineState> pipeline =
            (__bridge id<MTLComputePipelineState>)k->pipeline;
        uint64_t addresses[JAI_GPU_TABLE_BYTES / sizeof(uint64_t)];
        __unsafe_unretained id<MTLResource> used[JAI_GPU_TABLE_BYTES / sizeof(uint64_t)];
        NSMutableArray<id<MTLBuffer>> *held =
            [NSMutableArray arrayWithCapacity:(NSUInteger)tableCount];
        id<MTLCommandBuffer> oldest = nil;
        uint64_t oldestBatch = 0;
        @synchronized(gQueue) {
            if (replayCapturing()) replaySpoilLocked("a dispatch through a pointer table");
            if (gAsyncCommands == nil) {
                gAsyncCommands = newAsyncCommandBuffer();
                if (gAsyncCommands == nil) return false;
                beginBatchLocked();
            }
            if (gAsyncEncoder == nil) {
                gAsyncEncoder = [gAsyncCommands computeCommandEncoder];
                if (gAsyncEncoder == nil) {
                    gAsyncCommands = nil;
                    return false;
                }
                meterCount(JAI_METER_COMPUTE_ENCODERS);
            }
            meterCount(JAI_METER_KERNELS);

            for (int i = 0; i < tableCount; i++) {
                id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)table[i]->buffer;
                addresses[i] = buffer.gpuAddress + (uint64_t)tableOffsets[i];
                used[i] = buffer;
                [held addObject:buffer];
                markLocked(table[i]);
            }
            for (int i = 0; i < count; i++) markLocked(buffers[i]);
            [gAsyncEncoder setComputePipelineState:pipeline];
            for (int i = 0; i < count; i++)
                [gAsyncEncoder setBuffer:(__bridge id<MTLBuffer>)buffers[i]->buffer
                                  offset:byteOffsets != NULL ? byteOffsets[i] : 0
                                 atIndex:(NSUInteger)i];
            [gAsyncEncoder setBytes:addresses
                             length:(NSUInteger)tableCount * sizeof(uint64_t)
                            atIndex:(NSUInteger)count];
            [gAsyncEncoder setBytes:words
                             length:(NSUInteger)wordCount * sizeof(uint32_t)
                            atIndex:(NSUInteger)count + 1];
            [gAsyncEncoder useResources:used
                                  count:(NSUInteger)tableCount
                                  usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            [gAsyncCommands addCompletedHandler:^(id<MTLCommandBuffer> done) {
                (void)done;
                (void)held;
            }];
            encodeDispatch(gAsyncEncoder, pipeline, (NSUInteger)threads,
                           (NSUInteger)groupSize);
            gOpenEncoded++;
            if (shouldCommitLocked(false)) {
                commitOpenLocked();
                if (gInFlight != nil && gInFlight.count > JAI_GPU_MAX_IN_FLIGHT) {
                    oldest = gInFlight[0];
                    oldestBatch = takeFrontLocked();
                }
            }
        }
        if (oldest != nil) return waitOldest(oldest, oldestBatch);
        return true;
    }
}

bool encodeKernelRun(JaiGpuBuffer **touched, int touchedCount, uint32_t dispatches,
                     bool concurrent, void (^body)(id<MTLComputeCommandEncoder> encoder)) {
    if (!ensureDevice()) return false;
    id<MTLCommandBuffer> oldest = nil;
    uint64_t oldestBatch = 0;
    @synchronized(gQueue) {
        if (replayCapturing()) return false;
        if (gAsyncCommands == nil) {
            gAsyncCommands = newAsyncCommandBuffer();
            if (gAsyncCommands == nil) return false;
            beginBatchLocked();
        }
        if (concurrent && gAsyncEncoder != nil) {
            [gAsyncEncoder endEncoding];
            gAsyncEncoder = nil;
        }
        if (gAsyncEncoder == nil) {
            gAsyncEncoder = concurrent
                ? [gAsyncCommands computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
                : [gAsyncCommands computeCommandEncoder];
            if (gAsyncEncoder == nil) {
                gAsyncCommands = nil;
                return false;
            }
            meterCount(JAI_METER_COMPUTE_ENCODERS);
        }
        for (int i = 0; i < touchedCount; i++) markLocked(touched[i]);
        body(gAsyncEncoder);
        if (concurrent) {
            [gAsyncEncoder endEncoding];
            gAsyncEncoder = nil;
        }
        for (uint32_t i = 0; i < dispatches; i++) {
            dispatchTraceTick(0);
            meterCount(JAI_METER_KERNELS);
        }
        gOpenEncoded += dispatches;
        if (shouldCommitLocked(false)) {
            commitOpenLocked();
            if (gInFlight != nil && gInFlight.count > JAI_GPU_MAX_IN_FLIGHT) {
                oldest = gInFlight[0];
                oldestBatch = takeFrontLocked();
            }
        }
    }
    if (oldest != nil) return waitOldest(oldest, oldestBatch);
    return true;
}

static void commitOpenLocked(void) {
    if (gAsyncCommands == nil) return;
    [gAsyncEncoder endEncoding];
    injectStallLocked(gAsyncCommands);
    const uint64_t mine = gOpenBatch;
    const uint32_t encoded = gOpenEncoded;
    const uint32_t units = gOpenEncoded + gOpenGraphs;
    const double startedBy = gOpenHasGraph ? gFirstGraphAt : uptimeNow();
    [gAsyncCommands addCompletedHandler:^(id<MTLCommandBuffer> done) {
        meterNote(done, encoded);
        atomic_fetch_sub_explicit(&gQueuedUnits, (int64_t)units, memory_order_relaxed);
        const double ended = done.GPUEndTime;
        const double previous = atomic_load_explicit(&gLastEnd, memory_order_relaxed);
        if (ended > previous) atomic_store_explicit(&gLastEnd, ended, memory_order_relaxed);
        if ([done status] == MTLCommandBufferStatusError) {
            recordCommandError(done, mine);
        } else if (units > 0 && ended > 0.0) {
            const double took = ended - (previous > startedBy ? previous : startedBy);
            if (took > 0.0) {
                const double perUnit = took / (double)units;
                const double seen = atomic_load_explicit(&gUnitSeconds, memory_order_relaxed);
                atomic_store_explicit(&gUnitSeconds,
                                      seen > 0.0 ? 0.75 * seen + 0.25 * perUnit : perUnit,
                                      memory_order_relaxed);
            }
        }
        noteDone(mine);
        signalDone();
    }];
    atomic_fetch_add_explicit(&gQueuedUnits, (int64_t)units, memory_order_relaxed);
    [gAsyncCommands commit];
    meterCount(JAI_METER_COMMITS);
    gLastCommitted = mine;
    ensureInFlight();
    const uint64_t settled = doneBatch();
    NSUInteger finished = 0;
    while (finished < gInFlightBatch.count &&
           gInFlightBatch[finished].unsignedLongLongValue <= settled) {
        finished++;
    }
    if (finished > 0) {
        [gInFlight removeObjectsInRange:NSMakeRange(0, finished)];
        [gInFlightBatch removeObjectsInRange:NSMakeRange(0, finished)];
    }
    [gInFlight addObject:gAsyncCommands];
    [gInFlightBatch addObject:@(gOpenBatch)];
    gAsyncEncoder = nil;
    gAsyncCommands = nil;
    gOpenBatch = 0;
    gOpenEncoded = 0;
    gOpenGraphs = 0;
    gOpenHasGraph = false;
}

void noteGraphEncodeLocked(void) {
    if (!gOpenHasGraph) gFirstGraphAt = uptimeNow();
    gOpenHasGraph = true;
    gOpenGraphs++;
}

void afterGraphEncodeLocked(void) {
    if (!shouldCommitLocked(true)) return;
    commitOpenLocked();
    if (gInFlight != nil && gInFlight.count > JAI_GPU_MAX_IN_FLIGHT) {
        id<MTLCommandBuffer> oldest = gInFlight[0];
        const uint64_t batch = takeFrontLocked();
        if (waitBatch(oldest, batch)) {
            noteDone(batch);
        } else {
            requeueOneLocked(oldest, batch);
        }
    }
}

static uint64_t takeFrontLocked(void) {
    const uint64_t batch = gInFlightBatch[0].unsignedLongLongValue;
    [gInFlight removeObjectAtIndex:0];
    [gInFlightBatch removeObjectAtIndex:0];
    return batch;
}

bool flushAsyncLocked(id<MTLCommandBuffer> *oldestOut, uint64_t *oldestBatch) {
    if (oldestOut != NULL) *oldestOut = nil;
    if (oldestBatch != NULL) *oldestBatch = 0;
    commitOpenLocked();
    if (gInFlight != nil && gInFlight.count > JAI_GPU_MAX_IN_FLIGHT) {
        if (oldestOut != NULL) {
            *oldestOut = gInFlight[0];
            const uint64_t batch = takeFrontLocked();
            if (oldestBatch != NULL) *oldestBatch = batch;
        }
    }
    return true;
}

bool jaiGpuFlush(void) {
    if (!ensureDevice()) {
        recordGpuError("no Metal device is available");
        return false;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> oldest = nil;
        uint64_t oldestBatch = 0;
        @synchronized(gQueue) {
            if (!commitMlpAccLocked()) {
                recordGpuError("the fused MLP's staged accumulators could not be committed");
                return false;
            }
            commitOpenLocked();
            if (gInFlight != nil && gInFlight.count > JAI_GPU_MAX_IN_FLIGHT) {
                oldest = gInFlight[0];
                oldestBatch = takeFrontLocked();
            }
        }
        if (oldest == nil) return true;
        return waitOldest(oldest, oldestBatch);
    }
}

bool jaiGpuSynchronize(void) {
    meterCount(JAI_METER_SYNCS);
    @autoreleasepool {
        @synchronized(gQueue) {
            bool staged = commitMlpAccLocked() && commitMlpWeightsLocked();
            if (staged && gMlp3Side != 0) staged = commitMlp3WeightsLocked();
            if (!staged) {
                recordGpuError("the fused MLP's staged weights could not be committed");
                return false;
            }
        }
    }
    if (!jaiGpuFlush()) return false;
    @autoreleasepool {
        NSArray<id<MTLCommandBuffer>> *pending = nil;
        NSArray<NSNumber *> *batches = nil;
        @synchronized(gQueue) {
            if (gInFlight != nil && gInFlight.count > 0) {
                pending = [gInFlight copy];
                batches = [gInFlightBatch copy];
                [gInFlight removeAllObjects];
                [gInFlightBatch removeAllObjects];
            }
        }
        for (NSUInteger i = 0; i < pending.count; i++) {
            const uint64_t batch = batches[i].unsignedLongLongValue;
            if (!waitBatch(pending[i], batch)) {
                @synchronized(gQueue) {
                    requeueLocked(pending, batches, i);
                }
                return false;
            }
            noteDone(batch);
        }
        return !failurePending();
    }
}

void noteHostSync(JaiGpuBuffer *b) {
    if (b == NULL || gQueue == nil) return;
    @synchronized(gQueue) {
        if (b->markSeq > gSyncedSeq) gSyncedSeq = b->markSeq;
    }
}

bool jaiGpuBufferPending(JaiGpuBuffer *b) {
    if (b == NULL || gQueue == nil) return false;
    @synchronized(gQueue) {
        return b->markSeq > gSyncedSeq;
    }
}

static bool waitForQueue(JaiGpuBuffer *b) {
    const double waitFrom = meterOn() ? meterNow() : 0.0;
    if (!fineSyncEnabled() || gQueue == nil) {
        const bool ok = jaiGpuSynchronize();
        if (waitFrom != 0.0) {
            meterHostWait((uint64_t)((meterNow() - waitFrom) * 1e9));
        }
        return ok;
    }

    uint64_t want = 0;
    @synchronized(gQueue) {
        if (gMlpSide != 0 || gMlpAccSide != 0 || gMlp3Side != 0) want = UINT64_MAX;
        else if (b->lastBatch > doneBatch()) want = b->lastBatch;
    }
    if (want == UINT64_MAX) {
        const bool ok = jaiGpuSynchronize();
        if (waitFrom != 0.0) meterHostWait((uint64_t)((meterNow() - waitFrom) * 1e9));
        return ok;
    }
    if (want == 0) return !failurePending();

    @autoreleasepool {
        NSArray<id<MTLCommandBuffer>> *pending = nil;
        NSArray<NSNumber *> *batches = nil;
        uint64_t reached = 0;
        @synchronized(gQueue) {
            if (gOpenBatch != 0 && gOpenBatch <= want) commitOpenLocked();
            NSUInteger take = 0;
            for (NSUInteger i = 0; i < gInFlightBatch.count; i++) {
                take = i + 1;
                if (gInFlightBatch[i].unsignedLongLongValue >= want) break;
            }
            if (take > 0) {
                pending = [gInFlight subarrayWithRange:NSMakeRange(0, take)];
                batches = [gInFlightBatch subarrayWithRange:NSMakeRange(0, take)];
                reached = gInFlightBatch[take - 1].unsignedLongLongValue;
                [gInFlight removeObjectsInRange:NSMakeRange(0, take)];
                [gInFlightBatch removeObjectsInRange:NSMakeRange(0, take)];
            }
        }
        for (NSUInteger i = 0; i < pending.count; i++) {
            if (!waitBatch(pending[i], batches[i].unsignedLongLongValue)) {
                @synchronized(gQueue) {
                    requeueLocked(pending, batches, i);
                }
                if (waitFrom != 0.0) {
                    meterHostWait((uint64_t)((meterNow() - waitFrom) * 1e9));
                }
                return false;
            }
        }
        if (reached != 0) noteDone(reached);
    }
    if (waitFrom != 0.0) meterHostWait((uint64_t)((meterNow() - waitFrom) * 1e9));
    return !failurePending();
}

bool jaiGpuWaitFor(JaiGpuBuffer *b) {
    if (b == NULL) return true;
    if (b->external != NULL && !externalWait(b, JAI_EXTERNAL_READ)) return false;
    noteHostSync(b);
    return waitForQueue(b);
}

bool gpuBacklog(double *out) {
    const double perUnit = atomic_load_explicit(&gUnitSeconds, memory_order_relaxed);
    int64_t units = atomic_load_explicit(&gQueuedUnits, memory_order_relaxed);
    if (units < 0) units = 0;
    uint64_t committed = 0;
    unsigned open = 0;
    if (gQueue != nil) {
        @synchronized(gQueue) {
            committed = gLastCommitted;
            open = gOpenEncoded + gOpenGraphs;
        }
    }
    const uint64_t done = doneBatch();
    out[0] = perUnit * (double)((uint64_t)units + open);
    out[1] = committed > done ? (double)(committed - done) : 0.0;
    out[2] = perUnit;
    out[3] = (double)((uint64_t)units + open);
    return true;
}

uint64_t encodeNanFillLocked(id<MTLBuffer> buffer, size_t bytes) {
    const size_t span = bytes & ~(size_t)3;
    if (buffer == nil || span == 0) return 0;
    if (!ensureAsyncCommandBuffer()) return 0;
    if (gOpenBatch == 0) beginBatchLocked();
    id<MTLBlitCommandEncoder> blit = [gAsyncCommands blitCommandEncoder];
    if (blit == nil) return 0;
    meterCount(JAI_METER_BLIT_ENCODERS);
    [blit fillBuffer:buffer range:NSMakeRange(0, span) value:0xFF];
    [blit endEncoding];
    return gOpenBatch;
}

bool ensureAsyncCommandBuffer(void) {
    if (replayCapturing()) replaySpoilLocked("work that is not a kernel dispatch");
    if (gAsyncEncoder != nil) {
        [gAsyncEncoder endEncoding];
        gAsyncEncoder = nil;
    }
    if (gAsyncCommands == nil) {
        gAsyncCommands = newAsyncCommandBuffer();
        if (gAsyncCommands == nil) return false;
        beginBatchLocked();
    }
    return true;
}

#endif
