// Loads and runs CoreML models on the neural accelerator, alongside the GPU.
#import <Foundation/Foundation.h>
#import <CoreML/CoreML.h>
#import <Metal/Metal.h>

#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <unistd.h>

#include "native/apple/gpu_internal.h"

struct JaiCoreMLModel {
    void *model;
    void *inputs;
    void *outputs;
    int   units;
};

static _Atomic int gFailNext;

static _Atomic int gHoldNextMs;

void jaiCoreMLDebugFail(int count) { atomic_store(&gFailNext, count); }
void jaiCoreMLDebugHold(int ms) { atomic_store(&gHoldNextMs, ms); }

static int laneFor(int units) {
    if (units == 0) return 1;
    if (units == 1) return 2;
    return 0;
}

static NSArray<NSString *> *sortedNames(NSDictionary *descriptions) {
    return [[descriptions allKeys] sortedArrayUsingSelector:@selector(compare:)];
}

JaiCoreMLModel *jaiCoreMLOpen(const char *path, int units, char *errBuf, size_t errSize) {
    if (errBuf != NULL && errSize > 0) errBuf[0] = '\0';
    if (path == NULL) return NULL;
    if (units < 0 || units > 3) return NULL;

    @autoreleasepool {
        NSString *text = [NSString stringWithUTF8String:path];
        if (text == nil) return NULL;
        NSURL *url = [NSURL fileURLWithPath:text];
        NSError *error = nil;

        NSURL *compiled = url;
        if (![text hasSuffix:@".mlmodelc"]) {
            compiled = [MLModel compileModelAtURL:url error:&error];
            if (compiled == nil) {
                if (errBuf != NULL && errSize > 0) {
                    snprintf(errBuf, errSize, "%s",
                             error != nil ? [[error localizedDescription] UTF8String]
                                          : "the model could not be compiled");
                }
                return NULL;
            }
        }

        MLModelConfiguration *configuration = [MLModelConfiguration new];
        configuration.computeUnits = (MLComputeUnits)units;
        MLModel *model = nil;
        @try {
            model = [MLModel modelWithContentsOfURL:compiled configuration:configuration error:&error];
        } @catch (NSException *exception) {
            model = nil;
            error = [NSError errorWithDomain:@"jaithon.coreml" code:1
                                    userInfo:@{NSLocalizedDescriptionKey : exception.reason ?: exception.name}];
        }
        if (model == nil) {
            if (errBuf != NULL && errSize > 0) {
                snprintf(errBuf, errSize, "%s",
                         error != nil ? [[error localizedDescription] UTF8String]
                                      : "the model could not be loaded");
            }
            return NULL;
        }

        JaiCoreMLModel *held = calloc(1, sizeof *held);
        if (held == NULL) return NULL;
        held->model = (__bridge_retained void *)model;
        held->inputs = (__bridge_retained void *)sortedNames(model.modelDescription.inputDescriptionsByName);
        held->outputs = (__bridge_retained void *)sortedNames(model.modelDescription.outputDescriptionsByName);
        held->units = units;
        return held;
    }
}

void jaiCoreMLClose(JaiCoreMLModel *model) {
    if (model == NULL) return;
    @autoreleasepool {
        CFBridgingRelease(model->model);
        CFBridgingRelease(model->inputs);
        CFBridgingRelease(model->outputs);
    }
    free(model);
}

int jaiCoreMLCount(JaiCoreMLModel *model, int outputs) {
    if (model == NULL) return -1;
    NSArray *names = (__bridge NSArray *)(outputs ? model->outputs : model->inputs);
    return (int)names.count;
}

const char *jaiCoreMLName(JaiCoreMLModel *model, int outputs, int index) {
    if (model == NULL || index < 0) return NULL;
    NSArray<NSString *> *names = (__bridge NSArray *)(outputs ? model->outputs : model->inputs);
    if ((NSUInteger)index >= names.count) return NULL;
    return [names[(NSUInteger)index] UTF8String];
}

int jaiCoreMLShape(JaiCoreMLModel *model, int outputs, int index, int64_t *dims, int room) {
    if (model == NULL || dims == NULL || index < 0) return -1;
    @autoreleasepool {
        MLModel *held = (__bridge MLModel *)model->model;
        NSArray<NSString *> *names = (__bridge NSArray *)(outputs ? model->outputs : model->inputs);
        if ((NSUInteger)index >= names.count) return -1;
        NSDictionary<NSString *, MLFeatureDescription *> *all =
            outputs ? held.modelDescription.outputDescriptionsByName
                    : held.modelDescription.inputDescriptionsByName;
        MLFeatureDescription *description = all[names[(NSUInteger)index]];
        if (description == nil || description.multiArrayConstraint == nil) return -1;
        NSArray<NSNumber *> *shape = description.multiArrayConstraint.shape;
        if ((int)shape.count > room) return -1;
        for (NSUInteger i = 0; i < shape.count; i++) dims[i] = shape[i].longLongValue;
        return (int)shape.count;
    }
}

static MLMultiArray *wrap(JaiGpuBuffer *buffer, size_t elementOffset, NSArray<NSNumber *> *shape,
                          bool writing) {
    if (buffer == NULL) return nil;
    NSUInteger count = 1;
    for (NSNumber *dimension in shape) count *= dimension.unsignedIntegerValue;
    void *base = NULL;
    if (writing) {
        id<MTLBuffer> held = (__bridge id<MTLBuffer>)jaiGpuBufferHandle(buffer);
        if (held == nil) return nil;
        externalWait(buffer, JAI_EXTERNAL_WRITE);
        if (!jaiGpuWaitFor(buffer)) return nil;
        base = (float *)[held contents] + elementOffset;
    } else {
        base = (void *)jaiGpuMapRead(buffer, elementOffset, count);
    }
    if (base == NULL) return nil;

    NSMutableArray<NSNumber *> *strides = [NSMutableArray arrayWithCapacity:shape.count];
    NSUInteger step = 1;
    for (NSUInteger i = shape.count; i > 0; i--) {
        [strides insertObject:@(step) atIndex:0];
        step *= shape[i - 1].unsignedIntegerValue;
    }
    NSError *error = nil;
    return [[MLMultiArray alloc] initWithDataPointer:base
                                               shape:shape
                                            dataType:MLMultiArrayDataTypeFloat32
                                             strides:strides
                                         deallocator:^(void *bytes) { (void)bytes; }
                                               error:&error];
}

static NSArray<NSNumber *> *shapeFrom(const int64_t *dims, int rank) {
    NSMutableArray *shape = [NSMutableArray arrayWithCapacity:(NSUInteger)rank];
    for (int i = 0; i < rank; i++) [shape addObject:@(dims[i])];
    return shape;
}

struct JaiCoreMLTicket {
    JaiDeviceWork *work;
};

typedef struct {
    id<MLFeatureProvider> provider;
    NSArray<NSString *> *names;
    float **destinations;
    size_t *counts;
    int     count;
} JaiCoreMLCall;

static bool prepare(JaiCoreMLModel *model,
                    JaiGpuBuffer **ins, const size_t *inOffsets,
                    const int64_t *inShapes, const int *inRanks,
                    JaiGpuBuffer **outs, const size_t *outOffsets,
                    const int64_t *outShapes, const int *outRanks,
                    JaiCoreMLCall *call, char *errBuf, size_t errSize) {
    NSArray<NSString *> *inNames = (__bridge NSArray *)model->inputs;
    NSArray<NSString *> *outNames = (__bridge NSArray *)model->outputs;

    NSMutableDictionary<NSString *, id> *feed = [NSMutableDictionary new];
    const int64_t *walk = inShapes;
    for (NSUInteger i = 0; i < inNames.count; i++) {
        MLMultiArray *array = wrap(ins[i], inOffsets[i], shapeFrom(walk, inRanks[i]), false);
        if (array == nil) return false;
        feed[inNames[i]] = array;
        walk += inRanks[i];
    }
    NSError *error = nil;
    call->provider = [[MLDictionaryFeatureProvider alloc] initWithDictionary:feed error:&error];
    if (call->provider == nil) {
        if (errBuf != NULL && errSize > 0) {
            snprintf(errBuf, errSize, "%s",
                     error != nil ? [[error localizedDescription] UTF8String]
                                  : "the inputs were refused");
        }
        return false;
    }

    call->names = outNames;
    call->count = (int)outNames.count;
    call->destinations = call->count > 0 ? calloc((size_t)call->count, sizeof(float *)) : NULL;
    call->counts = call->count > 0 ? calloc((size_t)call->count, sizeof(size_t)) : NULL;
    if (call->count > 0 && (call->destinations == NULL || call->counts == NULL)) return false;
    walk = outShapes;
    for (int i = 0; i < call->count; i++) {
        id<MTLBuffer> target = (__bridge id<MTLBuffer>)jaiGpuBufferHandle(outs[i]);
        if (target == nil) return false;
        size_t wanted = 1;
        for (int d = 0; d < outRanks[i]; d++) wanted *= (size_t)walk[d];
        call->destinations[i] = (float *)[target contents] + outOffsets[i];
        call->counts[i] = wanted;
        walk += outRanks[i];
    }
    for (int i = 0; i < call->count; i++) {
        externalWait(outs[i], JAI_EXTERNAL_WRITE);
        if (!jaiGpuWaitFor(outs[i])) return false;
    }
    return true;
}

static void releaseCall(JaiCoreMLCall *call) {
    free(call->destinations);
    free(call->counts);
    call->destinations = NULL;
    call->counts = NULL;
}

static float elementAt(const void *source, size_t at, MLMultiArrayDataType type) {
    if (type == MLMultiArrayDataTypeFloat16) {
        _Float16 h;
        memcpy(&h, (const uint8_t *)source + at * 2, 2);
        return (float)h;
    }
    if (type == MLMultiArrayDataTypeDouble) return (float)((const double *)source)[at];
    return ((const float *)source)[at];
}

static void unpack(float *destination, const void *source, NSArray<NSNumber *> *shape,
                   NSArray<NSNumber *> *strides, MLMultiArrayDataType type) {
    const NSUInteger rank = shape.count;
    if (rank == 0) {
        destination[0] = elementAt(source, 0, type);
        return;
    }
    size_t index[16] = {0};
    if (rank > 16) return;
    size_t written = 0;
    const size_t inner = (size_t)shape[rank - 1].integerValue;
    const size_t innerStride = (size_t)strides[rank - 1].integerValue;
    for (;;) {
        size_t base = 0;
        for (NSUInteger d = 0; d + 1 < rank; d++) base += index[d] * (size_t)strides[d].integerValue;
        for (size_t k = 0; k < inner; k++) destination[written++] = elementAt(source, base + k * innerStride, type);
        NSInteger d = (NSInteger)rank - 2;
        while (d >= 0) {
            if (++index[d] < (size_t)shape[(NSUInteger)d].integerValue) break;
            index[d] = 0;
            d--;
        }
        if (d < 0) return;
    }
}

static bool finish(MLModel *held, JaiCoreMLCall *call, char *errBuf, size_t errSize) {
    NSError *error = nil;
    id<MLFeatureProvider> produced = nil;
    @try {
        produced = [held predictionFromFeatures:call->provider error:&error];
    } @catch (NSException *exception) {
        if (errBuf != NULL && errSize > 0) {
            snprintf(errBuf, errSize, "%s", exception.reason != nil ? exception.reason.UTF8String : "Core ML raised");
        }
        return false;
    }
    if (produced == nil) {
        if (errBuf != NULL && errSize > 0) {
            snprintf(errBuf, errSize, "%s",
                     error != nil ? [[error localizedDescription] UTF8String]
                                  : "the model did not run");
        }
        return false;
    }
    for (int i = 0; i < call->count; i++) {
        MLFeatureValue *value = [produced featureValueForName:call->names[(NSUInteger)i]];
        if (value == nil || value.multiArrayValue == nil) return false;
        MLMultiArray *array = value.multiArrayValue;
        if ((size_t)array.count != call->counts[i]) return false;
        float *destination = call->destinations[i];
        const size_t bytes = call->counts[i] * sizeof(float);
        NSArray<NSNumber *> *shape = array.shape;
        NSArray<NSNumber *> *strides = array.strides;
        const MLMultiArrayDataType type = array.dataType;
        bool packed = type == MLMultiArrayDataTypeFloat32;
        NSInteger step = 1;
        for (NSUInteger d = shape.count; packed && d > 0; d--) {
            if (shape[d - 1].integerValue > 1 && strides[d - 1].integerValue != step) packed = false;
            step *= shape[d - 1].integerValue;
        }
        if (packed) {
            [array getBytesWithHandler:^(const void *source, NSInteger length) {
                memcpy(destination, source, (size_t)length < bytes ? (size_t)length : bytes);
            }];
        } else {
            if (type != MLMultiArrayDataTypeFloat32 && type != MLMultiArrayDataTypeFloat16 &&
                type != MLMultiArrayDataTypeDouble) {
                return false;
            }
            [array getBytesWithHandler:^(const void *source, NSInteger length) {
                (void)length;
                unpack(destination, source, shape, strides, type);
            }];
        }
    }
    return true;
}

JaiCoreMLTicket *jaiCoreMLStart(JaiCoreMLModel *model,
                                JaiGpuBuffer **ins, const size_t *inOffsets,
                                const int64_t *inShapes, const int *inRanks,
                                JaiGpuBuffer **outs, const size_t *outOffsets,
                                const int64_t *outShapes, const int *outRanks,
                                char *errBuf, size_t errSize) {
    if (errBuf != NULL && errSize > 0) errBuf[0] = '\0';
    if (model == NULL) return NULL;
    @autoreleasepool {
        JaiCoreMLCall call = {0};
        if (!prepare(model, ins, inOffsets, inShapes, inRanks,
                     outs, outOffsets, outShapes, outRanks, &call, errBuf, errSize)) {
            releaseCall(&call);
            return NULL;
        }
        const int lane = laneFor(model->units);
        JaiDeviceWork *work = deviceWorkNew(lane);
        JaiCoreMLTicket *ticket = calloc(1, sizeof *ticket);
        if (work == NULL || ticket == NULL) {
            if (work != NULL) deviceWorkFinish(work, false, "out of memory");
            deviceWorkRelease(work);
            free(ticket);
            releaseCall(&call);
            if (errBuf != NULL && errSize > 0) snprintf(errBuf, errSize, "out of memory");
            return NULL;
        }
        ticket->work = work;
        NSArray<NSString *> *inNames = (__bridge NSArray *)model->inputs;
        for (NSUInteger i = 0; i < inNames.count; i++) externalAttach(work, ins[i], false);
        for (int i = 0; i < call.count; i++) externalAttach(work, outs[i], true);

        const bool failing = atomic_load(&gFailNext) > 0 && atomic_fetch_sub(&gFailNext, 1) > 0;
        const int holdMs = atomic_exchange(&gHoldNextMs, 0);
        MLModel *held = (__bridge MLModel *)model->model;
        __block JaiCoreMLCall running = call;
        deviceWorkRetain(work);
        dispatch_async(deviceLaneQueue(lane), ^{
            @autoreleasepool {
                char trouble[512] = "";
                deviceWorkBegin(work);
                if (holdMs > 0) usleep((useconds_t)holdMs * 1000u);
                bool ok = false;
                if (failing) {
                    snprintf(trouble, sizeof trouble, "a failure injected for testing");
                } else {
                    ok = finish(held, &running, trouble, sizeof trouble);
                }
                releaseCall(&running);
                deviceWorkFinish(work, ok, trouble);
                deviceWorkRelease(work);
            }
        });
        return ticket;
    }
}

bool jaiCoreMLWait(JaiCoreMLTicket *ticket, char *errBuf, size_t errSize) {
    if (errBuf != NULL && errSize > 0) errBuf[0] = '\0';
    if (ticket == NULL) return false;
    const bool ok = deviceWorkWait(ticket->work, errBuf, errSize);
    deviceWorkRelease(ticket->work);
    free(ticket);
    return ok;
}

bool jaiCoreMLTicketReady(JaiCoreMLTicket *ticket) {
    return ticket == NULL || deviceWorkReady(ticket->work);
}

void jaiCoreMLTicketDrop(JaiCoreMLTicket *ticket) {
    if (ticket == NULL) return;
    deviceWorkRelease(ticket->work);
    free(ticket);
}

bool jaiCoreMLRun(JaiCoreMLModel *model,
                  JaiGpuBuffer **ins, const size_t *inOffsets,
                  const int64_t *inShapes, const int *inRanks,
                  JaiGpuBuffer **outs, const size_t *outOffsets,
                  const int64_t *outShapes, const int *outRanks,
                  char *errBuf, size_t errSize) {
    if (errBuf != NULL && errSize > 0) errBuf[0] = '\0';
    if (model == NULL) return false;
    @autoreleasepool {
        JaiCoreMLCall call = {0};
        if (!prepare(model, ins, inOffsets, inShapes, inRanks,
                     outs, outOffsets, outShapes, outRanks, &call, errBuf, errSize)) {
            releaseCall(&call);
            return false;
        }
        const bool ok = finish((__bridge MLModel *)model->model, &call, errBuf, errSize);
        releaseCall(&call);
        return ok;
    }
}

struct JaiCoreMLJob {
    _Atomic int     refs;
    bool            done;
    bool            ok;
    bool            dropped;
    JaiMilProgram  *program;
    JaiCoreMLModel *model;
    double          seconds;
    char            path[4096];
    char            trouble[1024];
};

#define JAI_HELD_PROGRAMS 64

typedef struct {
    JaiMilProgram *program;
    int            jobs;
    bool           freeing;
} JaiHeldProgram;

static pthread_mutex_t gJobLock = PTHREAD_MUTEX_INITIALIZER;
static JaiHeldProgram  gHeld[JAI_HELD_PROGRAMS];

static dispatch_queue_t prepareQueue(void) {
    static dispatch_once_t once;
    static dispatch_queue_t queue;
    dispatch_once(&once, ^{
        dispatch_queue_attr_t attr = dispatch_queue_attr_make_with_qos_class(
            DISPATCH_QUEUE_SERIAL, QOS_CLASS_UTILITY, 0);
        queue = dispatch_queue_create("jaithon.coreml-prepare", attr);
    });
    return queue;
}

static JaiHeldProgram *heldLocked(JaiMilProgram *program, bool make) {
    JaiHeldProgram *empty = NULL;
    for (int i = 0; i < JAI_HELD_PROGRAMS; i++) {
        if (gHeld[i].program == program) return &gHeld[i];
        if (empty == NULL && gHeld[i].program == NULL) empty = &gHeld[i];
    }
    if (!make || empty == NULL) return NULL;
    empty->program = program;
    empty->jobs = 0;
    empty->freeing = false;
    return empty;
}

void jaiCoreMLDrainPrograms(void) {
    JaiMilProgram *ready[JAI_HELD_PROGRAMS];
    int count = 0;
    pthread_mutex_lock(&gJobLock);
    for (int i = 0; i < JAI_HELD_PROGRAMS; i++) {
        if (gHeld[i].program != NULL && gHeld[i].jobs == 0 && gHeld[i].freeing) {
            ready[count++] = gHeld[i].program;
            gHeld[i].program = NULL;
        } else if (gHeld[i].program != NULL && gHeld[i].jobs == 0) {
            gHeld[i].program = NULL;
        }
    }
    pthread_mutex_unlock(&gJobLock);
    for (int i = 0; i < count; i++) jaiMilFree(ready[i]);
}

void jaiCoreMLProgramRelease(JaiMilProgram *program) {
    if (program == NULL) return;
    pthread_mutex_lock(&gJobLock);
    JaiHeldProgram *held = heldLocked(program, false);
    const bool busy = held != NULL && held->jobs > 0;
    if (busy) held->freeing = true;
    pthread_mutex_unlock(&gJobLock);
    if (!busy) jaiMilFree(program);
    jaiCoreMLDrainPrograms();
}

static void warmModel(JaiCoreMLModel *model) {
    @autoreleasepool {
        MLModel *held = (__bridge MLModel *)model->model;
        NSMutableDictionary<NSString *, id> *feed = [NSMutableDictionary new];
        for (NSString *name in (__bridge NSArray *)model->inputs) {
            MLFeatureDescription *description = held.modelDescription.inputDescriptionsByName[name];
            if (description.multiArrayConstraint == nil) return;
            NSError *error = nil;
            MLMultiArray *zeros = [[MLMultiArray alloc] initWithShape:description.multiArrayConstraint.shape
                                                             dataType:MLMultiArrayDataTypeFloat32
                                                                error:&error];
            if (zeros == nil) return;
            [zeros getMutableBytesWithHandler:^(void *bytes, NSInteger size, NSArray<NSNumber *> *strides) {
                (void)strides;
                memset(bytes, 0, (size_t)size);
            }];
            feed[name] = zeros;
        }
        NSError *error = nil;
        MLDictionaryFeatureProvider *provider = [[MLDictionaryFeatureProvider alloc] initWithDictionary:feed error:&error];
        if (provider == nil) return;
        @try {
            (void)[held predictionFromFeatures:provider error:&error];
        } @catch (NSException *exception) {
            (void)exception;
        }
    }
}

static void jobRelease(JaiCoreMLJob *job) {
    if (atomic_fetch_sub(&job->refs, 1) != 1) return;
    if (job->model != NULL) jaiCoreMLClose(job->model);
    free(job);
}

JaiCoreMLJob *jaiCoreMLPrepare(JaiMilProgram *program, int half, int units) {
    if (program == NULL || units < 0 || units > 3) return NULL;
    JaiCoreMLJob *job = calloc(1, sizeof *job);
    if (job == NULL) return NULL;
    pthread_mutex_lock(&gJobLock);
    JaiHeldProgram *held = heldLocked(program, true);
    if (held == NULL) {
        pthread_mutex_unlock(&gJobLock);
        free(job);
        return NULL;
    }
    held->jobs++;
    pthread_mutex_unlock(&gJobLock);
    atomic_store(&job->refs, 2);
    job->program = program;
    dispatch_async(prepareQueue(), ^{
        @autoreleasepool {
            const double started = (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-9;
            char trouble[1024] = "";
            char path[4096] = "";
            bool ok = jaiMilCompile(program, half, path, sizeof path, trouble, sizeof trouble);
            JaiCoreMLModel *model = NULL;
            if (ok) {
                model = jaiCoreMLOpen(path, units, trouble, sizeof trouble);
                ok = model != NULL;
                if (ok) warmModel(model);
                if (!ok && trouble[0] == '\0') snprintf(trouble, sizeof trouble, "the compiled program would not load");
            } else if (trouble[0] == '\0') {
                snprintf(trouble, sizeof trouble, "the program would not compile");
            }
            const double took = (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-9 - started;
            pthread_mutex_lock(&gJobLock);
            JaiHeldProgram *mine = heldLocked(program, false);
            if (mine != NULL) mine->jobs--;
            job->ok = ok;
            job->model = model;
            job->seconds = took;
            snprintf(job->path, sizeof job->path, "%s", path);
            snprintf(job->trouble, sizeof job->trouble, "%s", trouble);
            job->done = true;
            pthread_mutex_unlock(&gJobLock);
            jobRelease(job);
        }
    });
    return job;
}

bool jaiCoreMLJobReady(JaiCoreMLJob *job) {
    if (job == NULL) return true;
    pthread_mutex_lock(&gJobLock);
    const bool done = job->done;
    pthread_mutex_unlock(&gJobLock);
    if (done) jaiCoreMLDrainPrograms();
    return done;
}

JaiCoreMLModel *jaiCoreMLJobTake(JaiCoreMLJob *job, char *pathOut, size_t pathSize, double *seconds,
                                 char *errBuf, size_t errSize) {
    if (errBuf != NULL && errSize > 0) errBuf[0] = '\0';
    if (job == NULL) return NULL;
    pthread_mutex_lock(&gJobLock);
    while (!job->done) {
        pthread_mutex_unlock(&gJobLock);
        usleep(200);
        pthread_mutex_lock(&gJobLock);
    }
    JaiCoreMLModel *model = job->model;
    job->model = NULL;
    const bool ok = job->ok;
    if (pathOut != NULL && pathSize > 0) snprintf(pathOut, pathSize, "%s", job->path);
    if (seconds != NULL) *seconds = job->seconds;
    if (!ok && errBuf != NULL && errSize > 0) snprintf(errBuf, errSize, "%s", job->trouble);
    pthread_mutex_unlock(&gJobLock);
    jobRelease(job);
    jaiCoreMLDrainPrograms();
    return ok ? model : NULL;
}

void jaiCoreMLJobDrop(JaiCoreMLJob *job) {
    if (job == NULL) return;
    jobRelease(job);
    jaiCoreMLDrainPrograms();
}
