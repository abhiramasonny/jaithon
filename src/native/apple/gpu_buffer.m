// Recycling pool, lifetime, and host and device transfers for GPU buffers.

#ifdef __APPLE__

#include "native/apple/gpu_internal.h"
#include "runtime/parallel.h"

#define JAI_GPU_MIN_BYTES 256

#define JAI_POOL_MAX_ENTRIES 512
#define JAI_POOL_MAX_BYTES   (1536u * 1024u * 1024u)
#define JAI_POOL_SLOTS       1024u

typedef struct {
    size_t   bytes;
    void    *buffer;
    uint64_t lastBatch;
    int      older, newer;
    int      sizeOlder, sizeNewer;
} JaiPooledBuffer;

typedef struct {
    size_t bytes;
    int    oldest, newest;
} JaiPoolClass;

static JaiPooledBuffer gPool[JAI_POOL_MAX_ENTRIES];
static JaiPoolClass    gClasses[JAI_POOL_SLOTS];
static int             gPoolFree = -1;
static int             gPoolOldest = -1;
static int             gPoolNewest = -1;
static bool            gPoolReady;
static int             gPoolCount;
static size_t          gPoolBytes;
static int             gPoolMode;
static int             gPoolPoison;
static int             gPoolSwap;

static bool poolEnabled(void) {
    if (gPoolMode == 0) {
        const char *setting = getenv("JAITHON_GPU_POOL");
        gPoolMode = (setting != NULL && strcmp(setting, "0") == 0) ? 2 : 1;
    }
    return gPoolMode == 1;
}

static bool poolPoisons(void) {
    if (gPoolPoison == 0) {
        const char *setting = getenv("JAITHON_GPU_POISON");
        gPoolPoison = (setting != NULL && strcmp(setting, "0") != 0) ? 1 : 2;
    }
    return gPoolPoison == 1;
}

static bool poolSwaps(void) {
    if (gPoolSwap == 0) {
        const char *setting = getenv("JAITHON_GPU_POOL_SWAP");
        gPoolSwap = (setting != NULL && strcmp(setting, "0") == 0) ? 2 : 1;
    }
    return gPoolSwap == 1;
}

#define JAI_POOL_WAIT_RATHER_THAN_ALLOCATE (1u * 1024u * 1024u)

static void poolInit(void) {
    if (gPoolReady) return;
    for (int i = 0; i < JAI_POOL_MAX_ENTRIES; i++) {
        gPool[i].newer = i + 1 < JAI_POOL_MAX_ENTRIES ? i + 1 : -1;
    }
    gPoolFree = 0;
    gPoolReady = true;
}

static unsigned classHome(size_t bytes) {
    uint64_t h = (uint64_t)bytes * 0x9E3779B97F4A7C15ull;
    return (unsigned)(h >> 40) & (JAI_POOL_SLOTS - 1u);
}

static int classFind(size_t bytes) {
    for (unsigned i = classHome(bytes), n = 0; n < JAI_POOL_SLOTS;
         i = (i + 1u) & (JAI_POOL_SLOTS - 1u), n++) {
        if (gClasses[i].bytes == bytes) return (int)i;
        if (gClasses[i].bytes == 0) return -1;
    }
    return -1;
}

static int classAdd(size_t bytes) {
    unsigned i = classHome(bytes);
    while (gClasses[i].bytes != 0) {
        if (gClasses[i].bytes == bytes) return (int)i;
        i = (i + 1u) & (JAI_POOL_SLOTS - 1u);
    }
    gClasses[i].bytes = bytes;
    gClasses[i].oldest = -1;
    gClasses[i].newest = -1;
    return (int)i;
}

static void classRemove(int slot) {
    unsigned hole = (unsigned)slot;
    unsigned j = hole;
    for (;;) {
        j = (j + 1u) & (JAI_POOL_SLOTS - 1u);
        if (gClasses[j].bytes == 0) break;
        const unsigned home = classHome(gClasses[j].bytes);
        const bool stays = hole <= j ? (hole < home && home <= j)
                                     : (hole < home || home <= j);
        if (stays) continue;
        gClasses[hole] = gClasses[j];
        hole = j;
    }
    gClasses[hole].bytes = 0;
}

static void poolUnlink(int e, int slot) {
    JaiPooledBuffer *p = &gPool[e];
    if (p->older >= 0) gPool[p->older].newer = p->newer; else gPoolOldest = p->newer;
    if (p->newer >= 0) gPool[p->newer].older = p->older; else gPoolNewest = p->older;
    JaiPoolClass *c = &gClasses[slot];
    if (p->sizeOlder >= 0) gPool[p->sizeOlder].sizeNewer = p->sizeNewer; else c->oldest = p->sizeNewer;
    if (p->sizeNewer >= 0) gPool[p->sizeNewer].sizeOlder = p->sizeOlder; else c->newest = p->sizeOlder;
    if (c->oldest < 0) classRemove(slot);
    gPoolCount--;
    gPoolBytes -= p->bytes;
    p->buffer = NULL;
    p->newer = gPoolFree;
    gPoolFree = e;
}

static id<MTLBuffer> poolTake(size_t bytes, uint64_t *lastBatch) {
    const int slot = classFind(bytes);
    if (slot < 0) return nil;
    const uint64_t settled = doneBatch();
    const JaiPoolClass *c = &gClasses[slot];
    int e = c->newest;
    if (gPool[e].lastBatch > settled) {
        if (gPool[c->oldest].lastBatch <= settled) {
            e = c->oldest;
        } else if (bytes < JAI_POOL_WAIT_RATHER_THAN_ALLOCATE && !poolSwaps()) {
            return nil;
        }
    }
    id<MTLBuffer> buffer = (__bridge_transfer id<MTLBuffer>)gPool[e].buffer;
    if (lastBatch != NULL) *lastBatch = gPool[e].lastBatch;
    poolUnlink(e, slot);
    return buffer;
}

static bool poolGive(void *buffer, size_t bytes, uint64_t lastBatch) {
    if (bytes > JAI_POOL_MAX_BYTES) return false;
    poolInit();
    while (gPoolCount > 0 &&
           (gPoolCount >= JAI_POOL_MAX_ENTRIES ||
            gPoolBytes + bytes > JAI_POOL_MAX_BYTES)) {
        const int e = gPoolOldest;
        void *evicted = gPool[e].buffer;
        poolUnlink(e, classFind(gPool[e].bytes));
        CFBridgingRelease(evicted);
    }
    if (gPoolFree < 0) return false;
    const int e = gPoolFree;
    gPoolFree = gPool[e].newer;
    const int slot = classAdd(bytes);
    JaiPooledBuffer *p = &gPool[e];
    p->bytes = bytes;
    p->buffer = buffer;
    p->lastBatch = lastBatch;
    p->older = gPoolNewest;
    p->newer = -1;
    if (gPoolNewest >= 0) gPool[gPoolNewest].newer = e; else gPoolOldest = e;
    gPoolNewest = e;
    JaiPoolClass *c = &gClasses[slot];
    p->sizeOlder = c->newest;
    p->sizeNewer = -1;
    if (c->newest >= 0) gPool[c->newest].sizeNewer = e; else c->oldest = e;
    c->newest = e;
    gPoolCount++;
    gPoolBytes += bytes;
    return true;
}

void *jaiGpuBufferHandle(JaiGpuBuffer *b) {
    if (b == NULL) return NULL;
    b->untouched = false;
    return b->buffer;
}

static void poisonFromHost(id<MTLBuffer> buffer, size_t bytes) {
    float *slots = (float *)[buffer contents];
    const size_t count = bytes / sizeof(float);
    for (size_t i = 0; i < count; i++) slots[i] = NAN;
}

static uint64_t poisonRecycled(id<MTLBuffer> buffer, size_t bytes, uint64_t carried) {
    if (carried <= doneBatch()) {
        poisonFromHost(buffer, bytes);
        return carried;
    }
    uint64_t batch = 0;
    @synchronized(gQueue) {
        batch = encodeNanFillLocked(buffer, bytes);
    }
    if (batch != 0) return batch;
    jaiGpuSynchronize();
    poisonFromHost(buffer, bytes);
    return carried;
}

JaiGpuBuffer *jaiGpuAlloc(size_t bytes) {
    if (bytes == 0 || !ensureDevice()) return NULL;
    if (bytes > gMaxBufferLength) return NULL;

    @autoreleasepool {
        id<MTLBuffer> buffer = nil;
        bool reused = false;
        uint64_t carried = 0;
        if (poolEnabled()) {
            @synchronized(gQueue) {
                buffer = poolTake(bytes, &carried);
            }
            reused = buffer != nil;
            if (reused && poolPoisons()) carried = poisonRecycled(buffer, bytes, carried);
        }
        if (buffer == nil) {
            const size_t least = bytes < JAI_GPU_MIN_BYTES ? JAI_GPU_MIN_BYTES : bytes;
            buffer = [gDevice newBufferWithLength:least
                                          options:MTLResourceStorageModeShared];
            meterCount(JAI_METER_ALLOCS);
        } else {
            meterCount(JAI_METER_POOL_HITS);
        }
        if (buffer == nil) return NULL;

        JaiGpuBuffer *b = JAI_ALLOC(JaiGpuBuffer, 1);
        b->buffer = (__bridge_retained void *)buffer;
        b->bytes = bytes;
        b->recycled = reused;
        b->lastBatch = reused ? carried : 0;
        b->untouched = reused;
        b->external = NULL;
        b->externalWrites = false;
        b->markSeq = 0;
        return b;
    }
}

static bool swapForFresh(JaiGpuBuffer *b) {
    const size_t least = b->bytes < JAI_GPU_MIN_BYTES ? JAI_GPU_MIN_BYTES : b->bytes;
    id<MTLBuffer> fresh = [gDevice newBufferWithLength:least
                                               options:MTLResourceStorageModeShared];
    if (fresh == nil) return false;
    meterCount(JAI_METER_ALLOCS);
    if (poolPoisons()) poisonFromHost(fresh, b->bytes);
    void *busy = b->buffer;
    const uint64_t busyBatch = b->lastBatch;
    b->buffer = (__bridge_retained void *)fresh;
    b->lastBatch = 0;
    bool parked = false;
    @synchronized(gQueue) {
        parked = poolGive(busy, b->bytes, busyBatch);
    }
    if (!parked) CFBridgingRelease(busy);
    return true;
}

static bool hostWriteBarrier(JaiGpuBuffer *b) {
    if (b == NULL) return true;
    if (b->external != NULL) externalWait(b, JAI_EXTERNAL_WRITE);
    noteHostSync(b);
    b->markSeq = 0;
    if (!b->recycled && b->lastBatch == 0) return true;
    const bool tradable = b->recycled && b->untouched;
    if (tradable && b->bytes < JAI_POOL_WAIT_RATHER_THAN_ALLOCATE && poolSwaps() &&
        b->lastBatch > doneBatch()) {
        @autoreleasepool {
            if (swapForFresh(b)) {
                b->recycled = false;
                b->untouched = false;
                return true;
            }
        }
    }
    if (!jaiGpuWaitFor(b)) return false;
    b->recycled = false;
    b->untouched = false;
    return true;
}

void jaiGpuFree(JaiGpuBuffer *b) {
    if (b == NULL) return;
    if (b->external != NULL) externalWait(b, JAI_EXTERNAL_WRITE);

    @autoreleasepool {
        bool parked = false;
        if (poolEnabled() && b->buffer != NULL && gQueue != nil) {
            @synchronized(gQueue) {
                parked = poolGive(b->buffer, b->bytes, b->lastBatch);
            }
        }
        if (!parked) CFBridgingRelease(b->buffer);
    }

    JAI_FREE(JaiGpuBuffer, b);
}

bool jaiGpuUpload(JaiGpuBuffer *b, const void *src, size_t bytes, size_t offset) {
    if (b == NULL || b->buffer == NULL || src == NULL) return false;
    if (bytes == 0) return true;
    if (offset > b->bytes || bytes > b->bytes - offset) return false;
    if (!hostWriteBarrier(b)) return false;

    id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)b->buffer;
    memcpy((uint8_t *)[buffer contents] + offset, src, bytes);
    return true;
}

bool jaiGpuUploadU8(JaiGpuBuffer *b, const uint8_t *src, size_t count,
                    size_t offset, float scale) {
    if (b == NULL || b->buffer == NULL || src == NULL) return false;
    if (count == 0) return true;
    const size_t start = offset * sizeof(float);
    const size_t bytes = count * sizeof(float);
    if (start > b->bytes || bytes > b->bytes - start) return false;
    if (!hostWriteBarrier(b)) return false;
    if (count < JAI_GPU_MIN_WORK || count > UINT32_MAX || !ensureDevice() ||
        !ensureBuiltins() || gExpandU8 == nil) {
        float *destination =
            (float *)((__bridge id<MTLBuffer>)b->buffer).contents + offset;
        for (size_t i = 0; i < count; i++) destination[i] = (float)src[i] * scale;
        return true;
    }

    @autoreleasepool {
        id<MTLBuffer> dest = (__bridge id<MTLBuffer>)b->buffer;
        id<MTLBuffer> staging = [gDevice newBufferWithBytes:src
                                                     length:count
                                                    options:MTLResourceStorageModeShared];
        meterCount(JAI_METER_ALLOCS);
        if (staging == nil) {
            float *destination = (float *)[dest contents] + offset;
            for (size_t i = 0; i < count; i++) destination[i] = (float)src[i] * scale;
            return true;
        }
        uint32_t n = (uint32_t)count;
        float scaleValue = scale;
        @synchronized(gQueue) {
            if (gAsyncCommands == nil) {
                gAsyncCommands = newAsyncCommandBuffer();
                beginBatchLocked();
                if (gAsyncCommands == nil) {
                    float *destination = (float *)[dest contents] + offset;
                    for (size_t i = 0; i < count; i++) {
                        destination[i] = (float)src[i] * scale;
                    }
                    return true;
                }
            }
            if (gAsyncEncoder == nil) {
                gAsyncEncoder = [gAsyncCommands computeCommandEncoder];
                if (gAsyncEncoder == nil) {
                    float *destination = (float *)[dest contents] + offset;
                    for (size_t i = 0; i < count; i++) {
                        destination[i] = (float)src[i] * scale;
                    }
                    return true;
                }
                meterCount(JAI_METER_COMPUTE_ENCODERS);
            }
            markLocked(b);
            [gAsyncEncoder setComputePipelineState:gExpandU8];
            [gAsyncEncoder setBuffer:staging offset:0 atIndex:0];
            [gAsyncEncoder setBuffer:dest offset:start atIndex:1];
            [gAsyncEncoder setBytes:&n length:sizeof(n) atIndex:2];
            [gAsyncEncoder setBytes:&scaleValue length:sizeof(scaleValue) atIndex:3];
            encodeDispatch(gAsyncEncoder, gExpandU8, (NSUInteger)count, 256);
        }
    }
    return true;
}

bool jaiGpuFillUniform(JaiGpuBuffer *b, size_t elementOffset, size_t count,
                       float low, float high, uint64_t seed) {
    if (b == NULL || b->buffer == NULL) return false;
    if (count == 0) return true;
    const size_t start = elementOffset * sizeof(float);
    const size_t bytes = count * sizeof(float);
    if (start > b->bytes || bytes > b->bytes - start) return false;
    if (!hostWriteBarrier(b)) return false;
    float *destination =
        (float *)((__bridge id<MTLBuffer>)b->buffer).contents + elementOffset;
    uint64_t state = seed != 0 ? seed : 0x9E3779B97F4A7C15ull;
    const float scale = (high - low) * (1.0f / 16777216.0f);
    for (size_t i = 0; i < count; i++) {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        destination[i] = low + scale * (float)((uint32_t)(state >> 40));
    }
    return true;
}

bool jaiGpuFillZero(JaiGpuBuffer *b, size_t elementOffset, size_t count) {
    if (b == NULL || b->buffer == NULL) return false;
    if (count == 0) return true;
    const size_t start = elementOffset * sizeof(float);
    const size_t bytes = count * sizeof(float);
    if (start > b->bytes || bytes > b->bytes - start) return false;
    if (!hostWriteBarrier(b)) return false;
    memset((uint8_t *)((__bridge id<MTLBuffer>)b->buffer).contents + start, 0, bytes);
    return true;
}

typedef struct {
    const float *source;
    uint8_t     *dst;
    float        factor;
} JaiNarrowWork;

static void narrowRange(void *context, size_t start, size_t end) {
    const JaiNarrowWork *work = (const JaiNarrowWork *)context;
    for (size_t i = start; i < end; i++) {
        const float value = work->source[i] * work->factor;
        if (!(value > 0.0f)) {
            work->dst[i] = 0u;
            continue;
        }
        const float rounded = value + 0.5f;
        work->dst[i] = rounded > 255.0f ? 255u : (uint8_t)rounded;
    }
}

static void jaiParallelNarrow(const float *source, uint8_t *dst, size_t count,
                              float factor) {
    JaiNarrowWork work = {source, dst, factor};
    jaiParallelChunks(count, 32768, narrowRange, &work);
}

bool jaiGpuDownloadU8(JaiGpuBuffer *b, uint8_t *dst, size_t count,
                      size_t offset, float scale) {
    if (b == NULL || b->buffer == NULL || dst == NULL) return false;
    if (count == 0) return true;
    const size_t start = offset * sizeof(float);
    const size_t bytes = count * sizeof(float);
    if (start > b->bytes || bytes > b->bytes - start) return false;
    if (!jaiGpuWaitFor(b)) return false;

    id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)b->buffer;
    const float *source = (const float *)[buffer contents] + offset;
    const float factor = scale != 0.0f ? 1.0f / scale : 1.0f;
    jaiParallelNarrow(source, dst, count, factor);
    return true;
}

const float *jaiGpuMapRead(JaiGpuBuffer *b, size_t elementOffset, size_t count) {
    if (b == NULL || b->buffer == NULL) return NULL;
    const size_t start = elementOffset * sizeof(float);
    const size_t bytes = count * sizeof(float);
    if (start > b->bytes || bytes > b->bytes - start) return NULL;
    if (!jaiGpuWaitFor(b)) return NULL;
    b->untouched = false;
    id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)b->buffer;
    return (const float *)[buffer contents] + elementOffset;
}

float *jaiGpuMapWrite(JaiGpuBuffer *b, size_t elementOffset, size_t count) {
    if (b == NULL || b->buffer == NULL) return NULL;
    const size_t start = elementOffset * sizeof(float);
    const size_t bytes = count * sizeof(float);
    if (start > b->bytes || bytes > b->bytes - start) return NULL;
    if (!hostWriteBarrier(b)) return NULL;
    id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)b->buffer;
    return (float *)[buffer contents] + elementOffset;
}

#endif
