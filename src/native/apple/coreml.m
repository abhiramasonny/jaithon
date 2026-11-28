// Loads and runs CoreML models on the neural accelerator, alongside the GPU.
#import <Foundation/Foundation.h>
#import <CoreML/CoreML.h>
#import <Metal/Metal.h>

#include <stdlib.h>
#include <string.h>

#include "native/native.h"

const float *jaiGpuMapRead(JaiGpuBuffer *b, size_t elementOffset, size_t count);
void        *jaiGpuBufferHandle(JaiGpuBuffer *b);
bool         jaiGpuSynchronize(void);
bool         jaiGpuWaitFor(JaiGpuBuffer *b);

struct JaiCoreMLModel {
    void *model;
    void *inputs;
    void *outputs;
};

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

        JaiCoreMLModel *held = JAI_ALLOC(JaiCoreMLModel, 1);
        held->model = (__bridge_retained void *)model;
        held->inputs = (__bridge_retained void *)sortedNames(model.modelDescription.inputDescriptionsByName);
        held->outputs = (__bridge_retained void *)sortedNames(model.modelDescription.outputDescriptionsByName);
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
    JAI_FREE(JaiCoreMLModel, model);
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
    void   *done;
    bool    ok;
    char    trouble[512];
    float **destinations;
    size_t *counts;
    int     count;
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
    call->destinations = call->count > 0 ? JAI_ALLOC(float *, (size_t)call->count) : NULL;
    call->counts = call->count > 0 ? JAI_ALLOC(size_t, (size_t)call->count) : NULL;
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
        if (!jaiGpuWaitFor(outs[i])) return false;
    }
    return true;
}

static void releaseCall(JaiCoreMLCall *call) {
    if (call->destinations != NULL) JAI_FREE_ARRAY(float *, call->destinations, (size_t)call->count);
    if (call->counts != NULL) JAI_FREE_ARRAY(size_t, call->counts, (size_t)call->count);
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
        JaiCoreMLTicket *ticket = JAI_ALLOC(JaiCoreMLTicket, 1);
        ticket->done = (__bridge_retained void *)dispatch_semaphore_create(0);
        ticket->ok = false;
        ticket->trouble[0] = '\0';
        ticket->destinations = call.destinations;
        ticket->counts = call.counts;
        ticket->count = call.count;

        MLModel *held = (__bridge MLModel *)model->model;
        __block JaiCoreMLCall running = call;
        dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
            @autoreleasepool {
                ticket->ok = finish(held, &running, ticket->trouble, sizeof(ticket->trouble));
                dispatch_semaphore_signal((__bridge dispatch_semaphore_t)ticket->done);
            }
        });
        return ticket;
    }
}

bool jaiCoreMLWait(JaiCoreMLTicket *ticket, char *errBuf, size_t errSize) {
    if (errBuf != NULL && errSize > 0) errBuf[0] = '\0';
    if (ticket == NULL) return false;
    dispatch_semaphore_wait((__bridge dispatch_semaphore_t)ticket->done, DISPATCH_TIME_FOREVER);
    const bool ok = ticket->ok;
    if (!ok && errBuf != NULL && errSize > 0) snprintf(errBuf, errSize, "%s", ticket->trouble);
    JaiCoreMLCall arrays = {.destinations = ticket->destinations, .counts = ticket->counts, .count = ticket->count};
    releaseCall(&arrays);
    CFBridgingRelease(ticket->done);
    JAI_FREE(JaiCoreMLTicket, ticket);
    return ok;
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
