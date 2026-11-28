// Records a run of kernel dispatches once and encodes the whole run again per call, rebinding its buffers.

#ifdef __APPLE__

#include "native/apple/gpu_internal.h"

#include <pthread.h>

#define REPLAY_MAX_BINDINGS 31

typedef struct {
    JaiGpuBuffer *buffer;
    size_t        offset;
} RecordedBinding;

typedef struct {
    void    *pipeline;
    int      bindingCount;
    int      scalarCount;
    int      firstBinding;
    int      firstScalar;
    uint32_t threads;
    uint32_t groupSize;
    bool     waits;
} ReplayDispatch;

typedef struct {
    int    slot;
    size_t offset;
} ReplayBinding;

struct JaiGpuProgram {
    ReplayDispatch *dispatches;
    int             dispatchCount;
    ReplayBinding  *bindings;
    int             bindingCount;
    uint32_t       *scalars;
    int             scalarCount;
    int             slotCount;
    bool            overlaps;
};

static bool gReplayRecording = false;
static pthread_t gReplayThread;
static bool gRecOverlapNext;
static const char *gReplaySpoiled;
static ReplayDispatch *gRecDispatches;
static int gRecDispatchCount, gRecDispatchCap;
static RecordedBinding *gRecBindings;
static int gRecBindingCount, gRecBindingCap;
static uint32_t *gRecScalars;
static int gRecScalarCount, gRecScalarCap;

static void *growArray(void *items, int *cap, int need, size_t size) {
    if (need <= *cap) return items;
    int next = *cap > 0 ? *cap * 2 : 64;
    while (next < need) next *= 2;
    void *grown = realloc(items, (size_t)next * size);
    if (grown == NULL) return NULL;
    *cap = next;
    return grown;
}

static void releaseRecordedPipelines(ReplayDispatch *dispatches, int count) {
    for (int i = 0; i < count; i++) {
        if (dispatches[i].pipeline != NULL) CFRelease(dispatches[i].pipeline);
    }
}

static void clearRecording(void) {
    releaseRecordedPipelines(gRecDispatches, gRecDispatchCount);
    gRecDispatchCount = 0;
    gRecBindingCount = 0;
    gRecScalarCount = 0;
    gRecOverlapNext = false;
    gReplaySpoiled = NULL;
}

bool replayCapturing(void) {
    return gReplayRecording && pthread_equal(gReplayThread, pthread_self());
}

void replaySpoilLocked(const char *why) {
    if (gReplaySpoiled == NULL) gReplaySpoiled = why;
}

bool replayRecordLocked(id<MTLComputePipelineState> pipeline, JaiGpuBuffer **buffers, int count,
                        const size_t *offsets, const uint32_t *scalars, int scalarCount,
                        int threads, int groupSize) {
    if (count + scalarCount > REPLAY_MAX_BINDINGS) {
        replaySpoilLocked("a dispatch with more arguments than a replay binds");
        return true;
    }
    ReplayDispatch *dispatches = growArray(gRecDispatches, &gRecDispatchCap,
                                           gRecDispatchCount + 1, sizeof *gRecDispatches);
    RecordedBinding *bindings = growArray(gRecBindings, &gRecBindingCap,
                                          gRecBindingCount + count, sizeof *gRecBindings);
    if (dispatches != NULL) gRecDispatches = dispatches;
    if (bindings != NULL) gRecBindings = bindings;
    uint32_t *values = growArray(gRecScalars, &gRecScalarCap, gRecScalarCount + scalarCount,
                                 sizeof *gRecScalars);
    if (values != NULL) gRecScalars = values;
    if (dispatches == NULL || bindings == NULL || values == NULL) {
        replaySpoilLocked("memory for the recording");
        return true;
    }
    ReplayDispatch *entry = &gRecDispatches[gRecDispatchCount++];
    entry->pipeline = (__bridge_retained void *)pipeline;
    entry->bindingCount = count;
    entry->scalarCount = scalarCount;
    entry->firstBinding = gRecBindingCount;
    entry->firstScalar = gRecScalarCount;
    entry->threads = (uint32_t)threads;
    entry->groupSize = (uint32_t)groupSize;
    entry->waits = !gRecOverlapNext;
    gRecOverlapNext = false;
    for (int i = 0; i < count; i++) {
        gRecBindings[gRecBindingCount].buffer = buffers[i];
        gRecBindings[gRecBindingCount].offset = offsets != NULL ? offsets[i] : 0;
        gRecBindingCount++;
    }
    for (int i = 0; i < scalarCount; i++) gRecScalars[gRecScalarCount++] = scalars[i];
    return true;
}

bool jaiGpuRecordOverlap(void) {
    if (gQueue == nil) return false;
    @synchronized(gQueue) {
        if (!replayCapturing()) return false;
        gRecOverlapNext = true;
    }
    return true;
}

bool jaiGpuRecordBegin(void) {
    if (!ensureDevice()) return false;
    @synchronized(gQueue) {
        if (gReplayRecording) return false;
        clearRecording();
        gReplayRecording = true;
        gReplayThread = pthread_self();
    }
    return true;
}

JaiGpuProgram *jaiGpuRecordEnd(JaiGpuBuffer **slots, const size_t *slotOffsets, int slotCount,
                               const char **why) {
    if (why != NULL) *why = NULL;
    if (gQueue == nil) return NULL;
    @synchronized(gQueue) {
        if (!replayCapturing()) {
            if (why != NULL) *why = "nothing was being recorded";
            return NULL;
        }
        gReplayRecording = false;
        const char *trouble = gReplaySpoiled;
        if (trouble == NULL && gRecDispatchCount == 0) trouble = "nothing was dispatched";
        ReplayBinding *bindings = NULL;
        if (trouble == NULL && gRecBindingCount > 0) {
            bindings = JAI_ALLOC(ReplayBinding, (size_t)gRecBindingCount);
            for (int i = 0; i < gRecBindingCount && trouble == NULL; i++) {
                const RecordedBinding seen = gRecBindings[i];
                int found = -1;
                for (int s = 0; s < slotCount; s++) {
                    if (slots[s] != seen.buffer || seen.offset < slotOffsets[s]) continue;
                    if (found < 0 || slotOffsets[s] > slotOffsets[found]) found = s;
                }
                if (found < 0) {
                    trouble = "a dispatch read a buffer the step does not own";
                } else {
                    bindings[i].slot = found;
                    bindings[i].offset = seen.offset - slotOffsets[found];
                }
            }
        }
        if (trouble != NULL) {
            if (bindings != NULL) JAI_FREE_ARRAY(ReplayBinding, bindings, (size_t)gRecBindingCount);
            if (why != NULL) *why = trouble;
            clearRecording();
            return NULL;
        }
        JaiGpuProgram *program = JAI_ALLOC_ZEROED(JaiGpuProgram, 1);
        program->dispatchCount = gRecDispatchCount;
        program->dispatches = JAI_ALLOC(ReplayDispatch, (size_t)gRecDispatchCount);
        memcpy(program->dispatches, gRecDispatches,
               (size_t)gRecDispatchCount * sizeof *gRecDispatches);
        program->bindings = bindings;
        program->bindingCount = gRecBindingCount;
        program->scalarCount = gRecScalarCount;
        if (gRecScalarCount > 0) {
            program->scalars = JAI_ALLOC(uint32_t, (size_t)gRecScalarCount);
            memcpy(program->scalars, gRecScalars, (size_t)gRecScalarCount * sizeof *gRecScalars);
        }
        program->slotCount = slotCount;
        for (int d = 1; d < gRecDispatchCount; d++) {
            if (!gRecDispatches[d].waits) program->overlaps = true;
        }
        gRecDispatchCount = 0;
        gRecBindingCount = 0;
        gRecScalarCount = 0;
        return program;
    }
}

bool jaiGpuProgramRun(JaiGpuProgram *program, JaiGpuBuffer **slots, const size_t *slotOffsets,
                      int slotCount) {
    if (program == NULL || slots == NULL || slotOffsets == NULL) return false;
    if (slotCount != program->slotCount) return false;
    for (int i = 0; i < slotCount; i++) {
        if (slots[i] == NULL || slots[i]->buffer == NULL) return false;
    }
    const ReplayDispatch *dispatches = program->dispatches;
    const ReplayBinding *bindings = program->bindings;
    const uint32_t *scalars = program->scalars;
    const int count = program->dispatchCount;
    const bool concurrent = program->overlaps;
    return encodeKernelRun(slots, slotCount, (uint32_t)count, concurrent,
                           ^(id<MTLComputeCommandEncoder> encoder) {
        __unsafe_unretained id<MTLComputePipelineState> bound = nil;
        for (int d = 0; d < count; d++) {
            const ReplayDispatch *entry = &dispatches[d];
            if (concurrent && d > 0 && entry->waits) {
                [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            __unsafe_unretained id<MTLComputePipelineState> pipeline =
                (__bridge id<MTLComputePipelineState>)entry->pipeline;
            if (pipeline != bound) {
                [encoder setComputePipelineState:pipeline];
                bound = pipeline;
            }
            for (int b = 0; b < entry->bindingCount; b++) {
                const ReplayBinding binding = bindings[entry->firstBinding + b];
                [encoder setBuffer:(__bridge id<MTLBuffer>)slots[binding.slot]->buffer
                            offset:slotOffsets[binding.slot] + binding.offset
                           atIndex:(NSUInteger)b];
            }
            for (int s = 0; s < entry->scalarCount; s++) {
                [encoder setBytes:&scalars[entry->firstScalar + s]
                           length:sizeof(uint32_t)
                          atIndex:(NSUInteger)(entry->bindingCount + s)];
            }
            encodeDispatch(encoder, pipeline, entry->threads, entry->groupSize);
        }
    });
}

int jaiGpuProgramLength(JaiGpuProgram *program) {
    return program != NULL ? program->dispatchCount : 0;
}

void jaiGpuProgramFree(JaiGpuProgram *program) {
    if (program == NULL) return;
    @autoreleasepool {
        releaseRecordedPipelines(program->dispatches, program->dispatchCount);
    }
    JAI_FREE_ARRAY(ReplayDispatch, program->dispatches, (size_t)program->dispatchCount);
    if (program->bindings != NULL) {
        JAI_FREE_ARRAY(ReplayBinding, program->bindings, (size_t)program->bindingCount);
    }
    if (program->scalars != NULL) {
        JAI_FREE_ARRAY(uint32_t, program->scalars, (size_t)program->scalarCount);
    }
    JAI_FREE(JaiGpuProgram, program);
}

#endif
