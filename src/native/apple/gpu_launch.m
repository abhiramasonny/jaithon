// Kernel launches for Jaithon-compiled kernels: shared-storage arrays, safe-math compiles and
// one command buffer per launch with an error-word buffer, waited on by slot.

#include "gpu_internal.h"

#define LAUNCH_SLOTS 4096

typedef struct {
    void *commands;
    void *errors;
    bool  used;
} LaunchSlot;

static LaunchSlot gSlots[LAUNCH_SLOTS];
static int gFree[LAUNCH_SLOTS];
static int gFreeCount = -1;
static NSMutableArray<id<MTLBuffer>> *gErrorPool;
static NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *gSafePipelines;

static void launchError(char *buf, size_t size, const char *fmt, ...) {
    if (buf == NULL || size == 0) return;
    va_list args;
    va_start(args, fmt);
    int written = vsnprintf(buf, size, fmt, args);
    va_end(args);
    if (written < 0) buf[0] = '\0';
}

void *jaiGpuArrayNew(size_t bytes, void **contents) {
    if (!ensureDevice()) return NULL;
    @autoreleasepool {
        id<MTLBuffer> buffer = [gDevice newBufferWithLength:bytes
                                                    options:MTLResourceStorageModeShared];
        if (buffer == nil) return NULL;
        memset([buffer contents], 0, bytes);
        *contents = [buffer contents];
        return (__bridge_retained void *)buffer;
    }
}

void jaiGpuArrayFree(void *buffer) {
    if (buffer == NULL) return;
    @autoreleasepool {
        CFBridgingRelease(buffer);
    }
}

JaiGpuKernel *jaiGpuCompileSafe(const char *source, const char *entryPoint, char *errBuf,
                                size_t errBufSize) {
    if (errBuf != NULL && errBufSize > 0) errBuf[0] = '\0';
    if (!ensureDevice()) {
        launchError(errBuf, errBufSize, "no Metal device is available");
        return NULL;
    }
    @autoreleasepool {
        NSString *text = [NSString stringWithUTF8String:source];
        NSString *entry = [NSString stringWithUTF8String:entryPoint];
        if (text == nil || entry == nil) {
            launchError(errBuf, errBufSize, "kernel source is not valid UTF-8");
            return NULL;
        }
        NSString *key = [NSString stringWithFormat:@"%@\n%lu\n%@", entry,
                                                   (unsigned long)[text hash], text];
        id<MTLComputePipelineState> pipeline = nil;
        @synchronized(gQueue) {
            if (gSafePipelines == nil) gSafePipelines = [[NSMutableDictionary alloc] init];
            pipeline = gSafePipelines[key];
        }
        if (pipeline == nil) {
            MTLCompileOptions *options = [[MTLCompileOptions alloc] init];
            if (@available(macOS 15.0, *)) {
                options.mathMode = MTLMathModeSafe;
                options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
            } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                options.fastMathEnabled = NO;
#pragma clang diagnostic pop
            }
            NSError *error = nil;
            id<MTLLibrary> library = [gDevice newLibraryWithSource:text options:options error:&error];
            if (library == nil) {
                const char *why = error != nil ? [[error localizedDescription] UTF8String] : NULL;
                launchError(errBuf, errBufSize, "%s", why != NULL ? why : "Metal shader compilation failed");
                return NULL;
            }
            id<MTLFunction> function = [library newFunctionWithName:entry];
            if (function == nil || [function functionType] != MTLFunctionTypeKernel) {
                launchError(errBuf, errBufSize, "no kernel function named '%s' in this source",
                            entryPoint);
                return NULL;
            }
            pipeline = [gDevice newComputePipelineStateWithFunction:function error:&error];
            meterCount(JAI_METER_PIPELINES);
            if (pipeline == nil) {
                const char *why = error != nil ? [[error localizedDescription] UTF8String] : NULL;
                launchError(errBuf, errBufSize, "%s", why != NULL ? why : "could not build a compute pipeline");
                return NULL;
            }
            @synchronized(gQueue) {
                gSafePipelines[key] = pipeline;
            }
        }
        JaiGpuKernel *k = JAI_ALLOC_ZEROED(JaiGpuKernel, 1);
        k->pipeline = (__bridge_retained void *)pipeline;
        return k;
    }
}

static NSUInteger clipTo(NSUInteger want, NSUInteger cap) { return want < cap ? want : cap; }

static MTLSize pickGroup(id<MTLComputePipelineState> pipeline, int dims, const uint32_t *group,
                         int groupCount) {
    NSUInteger maxTotal = [pipeline maxTotalThreadsPerThreadgroup];
    if (groupCount > 0) {
        NSUInteger x = group[0], y = groupCount > 1 ? group[1] : 1, z = groupCount > 2 ? group[2] : 1;
        return MTLSizeMake(x ? x : 1, y ? y : 1, z ? z : 1);
    }
    if (dims <= 1) return MTLSizeMake(clipTo(256, maxTotal), 1, 1);
    if (dims == 2) {
        NSUInteger side = 16;
        while (side > 1 && side * side > maxTotal) side /= 2;
        return MTLSizeMake(side, side, 1);
    }
    NSUInteger x = 8, y = 8, z = 4;
    while (x * y * z > maxTotal) {
        if (z > 1) z /= 2;
        else if (y > 1) y /= 2;
        else x /= 2;
    }
    return MTLSizeMake(x, y, z);
}

static int takeSlot(void) {
    if (gFreeCount < 0) {
        gFreeCount = 0;
        for (int i = LAUNCH_SLOTS - 1; i >= 0; i--) gFree[gFreeCount++] = i;
    }
    if (gFreeCount == 0) return -1;
    return gFree[--gFreeCount];
}

static void dropSlot(int slot) {
    LaunchSlot *s = &gSlots[slot];
    id<MTLBuffer> errors = CFBridgingRelease(s->errors);
    CFBridgingRelease(s->commands);
    s->commands = NULL;
    s->errors = NULL;
    s->used = false;
    if (gErrorPool == nil) gErrorPool = [[NSMutableArray alloc] init];
    if (gErrorPool.count < 64) [gErrorPool addObject:errors];
    gFree[gFreeCount++] = slot;
}

int jaiGpuLaunch(JaiGpuKernel *k, void *const *buffers, int count, const void *params,
                 size_t paramBytes, const uint32_t *dims, int dimCount, const uint32_t *group,
                 int groupCount, char *errBuf, size_t errBufSize) {
    if (errBuf != NULL && errBufSize > 0) errBuf[0] = '\0';
    if (k == NULL || k->pipeline == NULL || !ensureDevice()) {
        launchError(errBuf, errBufSize, "no Metal device is available");
        return -1;
    }
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)k->pipeline;
        bool pendingOld = false;
        @synchronized(gQueue) {
            pendingOld = gAsyncCommands != nil;
        }
        if (pendingOld && !jaiGpuFlush()) {
            launchError(errBuf, errBufSize, "earlier queued GPU work could not be committed");
            return -1;
        }
        int slot;
        id<MTLBuffer> errors = nil;
        @synchronized(gQueue) {
            slot = takeSlot();
            if (slot >= 0 && gErrorPool.count > 0) {
                errors = [gErrorPool lastObject];
                [gErrorPool removeLastObject];
            }
        }
        if (slot < 0) {
            launchError(errBuf, errBufSize, "too many launches in flight");
            return -1;
        }
        if (errors == nil) {
            errors = [gDevice newBufferWithLength:16 options:MTLResourceStorageModeShared];
        }
        memset([errors contents], 0, 16);
        id<MTLCommandBuffer> commands = [gQueue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        for (int i = 0; i < count; i++) {
            [encoder setBuffer:(__bridge id<MTLBuffer>)buffers[i] offset:0 atIndex:(NSUInteger)i];
        }
        if (paramBytes <= 4096) {
            static const uint32_t zero[4];
            [encoder setBytes:paramBytes > 0 ? params : zero
                       length:paramBytes > 0 ? paramBytes : 16
                      atIndex:(NSUInteger)count];
        } else {
            id<MTLBuffer> temp = [gDevice newBufferWithBytes:params
                                                      length:paramBytes
                                                     options:MTLResourceStorageModeShared];
            [encoder setBuffer:temp offset:0 atIndex:(NSUInteger)count];
        }
        [encoder setBuffer:errors offset:0 atIndex:(NSUInteger)count + 1];
        MTLSize grid = MTLSizeMake(dimCount > 0 ? dims[0] : 1, dimCount > 1 ? dims[1] : 1,
                                   dimCount > 2 ? dims[2] : 1);
        MTLSize tg = pickGroup(pipeline, dimCount, group, groupCount);
        if (gNonUniformThreadgroups) {
            [encoder dispatchThreads:grid threadsPerThreadgroup:tg];
        } else {
            MTLSize groups = MTLSizeMake((grid.width + tg.width - 1) / tg.width,
                                         (grid.height + tg.height - 1) / tg.height,
                                         (grid.depth + tg.depth - 1) / tg.depth);
            [encoder dispatchThreadgroups:groups threadsPerThreadgroup:tg];
        }
        [encoder endEncoding];
        [commands commit];
        meterCount(JAI_METER_KERNELS);
        @synchronized(gQueue) {
            gSlots[slot].commands = (__bridge_retained void *)commands;
            gSlots[slot].errors = (__bridge_retained void *)errors;
            gSlots[slot].used = true;
        }
        return slot;
    }
}

int adoptCommands(id<MTLCommandBuffer> commands) {
    int slot;
    id<MTLBuffer> errors = nil;
    @synchronized(gQueue) {
        slot = takeSlot();
        if (slot >= 0 && gErrorPool.count > 0) {
            errors = [gErrorPool lastObject];
            [gErrorPool removeLastObject];
        }
    }
    if (slot < 0) {
        [commands waitUntilCompleted];
        return -2;
    }
    if (errors == nil) errors = [gDevice newBufferWithLength:16 options:MTLResourceStorageModeShared];
    memset([errors contents], 0, 16);
    @synchronized(gQueue) {
        gSlots[slot].commands = (__bridge_retained void *)commands;
        gSlots[slot].errors = (__bridge_retained void *)errors;
        gSlots[slot].used = true;
    }
    return slot;
}

bool jaiGpuLaunchWait(int slot, uint32_t *words, char *errBuf, size_t errBufSize) {
    if (errBuf != NULL && errBufSize > 0) errBuf[0] = '\0';
    if (slot < 0 || slot >= LAUNCH_SLOTS || !gSlots[slot].used) {
        launchError(errBuf, errBufSize, "not a launch in flight");
        return false;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> commands = (__bridge id<MTLCommandBuffer>)gSlots[slot].commands;
        id<MTLBuffer> errors = (__bridge id<MTLBuffer>)gSlots[slot].errors;
        [commands waitUntilCompleted];
        bool ok = [commands status] == MTLCommandBufferStatusCompleted;
        if (!ok) {
            NSError *error = [commands error];
            const char *why = error != nil ? [[error localizedDescription] UTF8String] : NULL;
            launchError(errBuf, errBufSize, "%s", why != NULL ? why : "the command buffer failed");
        }
        memcpy(words, [errors contents], 16);
        @synchronized(gQueue) {
            dropSlot(slot);
        }
        return ok;
    }
}

int jaiGpuLaunchDone(int slot) {
    if (slot < 0 || slot >= LAUNCH_SLOTS || !gSlots[slot].used) return -1;
    id<MTLCommandBuffer> commands = (__bridge id<MTLCommandBuffer>)gSlots[slot].commands;
    MTLCommandBufferStatus status = [commands status];
    return status == MTLCommandBufferStatusCompleted || status == MTLCommandBufferStatusError ? 1 : 0;
}
