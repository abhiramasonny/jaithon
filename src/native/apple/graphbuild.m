// Builds a whole network as one MPSGraph instead of dispatching its operators one at a time.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <string.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "native/apple/graphbuild.h"
#include "native/apple/coreml_mil.h"

static NSArray<NSNumber *> *shapeOf(const int64_t *dims, int rank) {
    NSMutableArray *shape = [NSMutableArray arrayWithCapacity:(NSUInteger)rank];
    for (int i = 0; i < rank; i++) [shape addObject:@(dims[i])];
    return shape;
}

MPSGraphTensor *tensorAt(JaiGraphBuilder *b, int id) {
    if (b == NULL || id < 0) return nil;
    NSMutableArray *tensors = (__bridge NSMutableArray *)b->tensors;
    if ((NSUInteger)id >= tensors.count) return nil;
    return tensors[(NSUInteger)id];
}

static int record(JaiGraphBuilder *b, MPSGraphTensor *tensor) {
    if (tensor == nil) {
        jaiMilRecorded(b, -1, nil);
        return -1;
    }
    NSMutableArray *tensors = (__bridge NSMutableArray *)b->tensors;
    [tensors addObject:tensor];
    jaiMilRecorded(b, (int)(tensors.count - 1), tensor);
    return (int)(tensors.count - 1);
}

JaiGraphBuilder *jaiGraphNew(void) {
    if (jaiGpuMetalDevice() == nil) return NULL;
    @autoreleasepool {
        MPSGraph *graph = [MPSGraph new];
        if (graph == nil) return NULL;
        graph.options = MPSGraphOptionsNone;
        JaiGraphBuilder *b = JAI_ALLOC(JaiGraphBuilder, 1);
        b->graph = (__bridge_retained void *)graph;
        b->tensors = (__bridge_retained void *)[NSMutableArray new];
        b->held = (__bridge_retained void *)[NSMutableArray new];
        b->mil = NULL;
        return b;
    }
}

void jaiGraphFree(JaiGraphBuilder *b) {
    if (b == NULL) return;
    @autoreleasepool {
        jaiMilForget(b);
        CFBridgingRelease(b->graph);
        CFBridgingRelease(b->tensors);
        CFBridgingRelease(b->held);
    }
    JAI_FREE(JaiGraphBuilder, b);
}

int jaiGraphInput(JaiGraphBuilder *b, const int64_t *dims, int rank) {
    if (b == NULL || dims == NULL || rank <= 0) return -1;
    @autoreleasepool {
        MPSGraph *graph = (__bridge MPSGraph *)b->graph;
        jaiMilPending(b, MIL_INPUT, 0, NULL, 0, NULL, 0, NULL, 0, nil);
        return record(b, [graph placeholderWithShape:shapeOf(dims, rank)
                                            dataType:MPSDataTypeFloat32
                                                name:nil]);
    }
}

int jaiGraphConstant(JaiGraphBuilder *b, const float *values,
                     const int64_t *dims, int rank) {
    if (b == NULL || values == NULL || dims == NULL || rank <= 0) return -1;
    size_t count = 1;
    for (int i = 0; i < rank; i++) {
        if (dims[i] < 0) return -1;
        count *= (size_t)dims[i];
    }
    @autoreleasepool {
        NSData *data = [NSData dataWithBytes:values length:count * sizeof(float)];
        [(__bridge NSMutableArray *)b->held addObject:data];
        MPSGraph *graph = (__bridge MPSGraph *)b->graph;
        jaiMilPending(b, MIL_CONST, 0, NULL, 0, NULL, 0, NULL, 0, data);
        return record(b, [graph constantWithData:data
                                           shape:shapeOf(dims, rank)
                                        dataType:MPSDataTypeFloat32]);
    }
}

int jaiGraphCast(JaiGraphBuilder *b, int x, int half) {
    MPSGraphTensor *in = tensorAt(b, x);
    if (in == nil) return -1;
    @autoreleasepool {
        MPSGraph *g = (__bridge MPSGraph *)b->graph;
        MPSDataType want = half == 2 ? MPSDataTypeBFloat16 : half ? MPSDataTypeFloat16 : MPSDataTypeFloat32;
        if (in.dataType == want) return x;
        jaiMilPending(b, MIL_CAST, half, &x, 1, NULL, 0, NULL, 0, nil);
        return record(b, [g castTensor:in toType:want name:nil]);
    }
}

int jaiGraphUnary(JaiGraphBuilder *b, int x, int op) {
    MPSGraphTensor *in = tensorAt(b, x);
    if (in == nil) return -1;
    @autoreleasepool {
        MPSGraph *g = (__bridge MPSGraph *)b->graph;
        MPSGraphTensor *out = nil;
        switch (op) {
            case 0:  out = [g reLUWithTensor:in name:nil]; break;
            case 1:  out = [g sigmoidWithTensor:in name:nil]; break;
            case 2:  out = [g tanhWithTensor:in name:nil]; break;
            case 3:  out = [g exponentWithTensor:in name:nil]; break;
            case 4:  out = [g logarithmWithTensor:in name:nil]; break;
            case 5:  out = [g squareRootWithTensor:in name:nil]; break;
            case 6:  out = [g negativeWithTensor:in name:nil]; break;
            case 7:  out = [g absoluteWithTensor:in name:nil]; break;
            case 8:  out = [g erfWithTensor:in name:nil]; break;
            case 9:  out = [g multiplicationWithPrimaryTensor:in
                                             secondaryTensor:[g sigmoidWithTensor:in name:nil]
                                                        name:nil]; break;
            case 10: out = [g floorWithTensor:in name:nil]; break;
            case 11: out = [g ceilWithTensor:in name:nil]; break;
            case 12: out = [g reciprocalWithTensor:in name:nil]; break;
            case 13: out = [g squareWithTensor:in name:nil]; break;
            case 14: {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                out = [g reverseSquareRootWithTensor:in name:nil];
#pragma clang diagnostic pop
                break;
            }
            case 15: out = [g truncateWithTensor:in name:nil]; break;
            case 16: {
                MPSGraphTensor *flag =
                    [g notEqualWithPrimaryTensor:in
                                 secondaryTensor:[g constantWithScalar:0.0
                                                              dataType:in.dataType]
                                            name:nil];
                out = [g castTensor:flag toType:MPSDataTypeFloat32 name:nil];
                break;
            }
            default: return -1;
        }
        jaiMilPending(b, MIL_UNARY, op, &x, 1, NULL, 0, NULL, 0, nil);
        return record(b, out);
    }
}

int jaiGraphClamp(JaiGraphBuilder *b, int x, float low, float high) {
    MPSGraphTensor *in = tensorAt(b, x);
    if (in == nil || !(low <= high)) return -1;
    @autoreleasepool {
        MPSGraph *g = (__bridge MPSGraph *)b->graph;
        MPSGraphTensor *out =
            [g maximumWithPrimaryTensor:in
                        secondaryTensor:[g constantWithScalar:(double)low dataType:in.dataType]
                                   name:nil];
        out = [g minimumWithPrimaryTensor:out
                          secondaryTensor:[g constantWithScalar:(double)high dataType:in.dataType]
                                     name:nil];
        jaiMilPending(b, MIL_CLAMP, 0, &x, 1, NULL, 0, (const float[]){low, high}, 2, nil);
        return record(b, out);
    }
}

int jaiGraphLeakyRelu(JaiGraphBuilder *b, int x, float slope) {
    MPSGraphTensor *in = tensorAt(b, x);
    if (in == nil) return -1;
    @autoreleasepool {
        MPSGraph *g = (__bridge MPSGraph *)b->graph;
        jaiMilPending(b, MIL_LEAKY, 0, &x, 1, NULL, 0, &slope, 1, nil);
        return record(b, [g leakyReLUWithTensor:in alpha:(double)slope name:nil]);
    }
}

int jaiGraphBinary(JaiGraphBuilder *b, int left, int right, int op) {
    MPSGraphTensor *a = tensorAt(b, left);
    MPSGraphTensor *c = tensorAt(b, right);
    if (a == nil || c == nil) return -1;
    @autoreleasepool {
        MPSGraph *g = (__bridge MPSGraph *)b->graph;
        MPSGraphTensor *out = nil;
        switch (op) {
            case 0: out = [g additionWithPrimaryTensor:a secondaryTensor:c name:nil]; break;
            case 1: out = [g subtractionWithPrimaryTensor:a secondaryTensor:c name:nil]; break;
            case 2: out = [g multiplicationWithPrimaryTensor:a secondaryTensor:c name:nil]; break;
            case 3: out = [g divisionWithPrimaryTensor:a secondaryTensor:c name:nil]; break;
            case 4: out = [g maximumWithPrimaryTensor:a secondaryTensor:c name:nil]; break;
            case 5: out = [g minimumWithPrimaryTensor:a secondaryTensor:c name:nil]; break;
            case 6: out = [g powerWithPrimaryTensor:a secondaryTensor:c name:nil]; break;
            case 7:  out = [g equalWithPrimaryTensor:a secondaryTensor:c name:nil]; break;
            case 8:  out = [g greaterThanWithPrimaryTensor:a secondaryTensor:c name:nil]; break;
            case 9:  out = [g lessThanWithPrimaryTensor:a secondaryTensor:c name:nil]; break;
            case 10: out = [g logicalANDWithPrimaryTensor:a secondaryTensor:c name:nil]; break;
            case 11: out = [g logicalORWithPrimaryTensor:a secondaryTensor:c name:nil]; break;
            default: return -1;
        }
        if (op >= 7 && op <= 11 && out.dataType != MPSDataTypeFloat32) {
            out = [g castTensor:out toType:MPSDataTypeFloat32 name:nil];
        }
        jaiMilPending(b, MIL_BINARY, op, (const int[]){left, right}, 2, NULL, 0, NULL, 0, nil);
        return record(b, out);
    }
}

int jaiGraphSelect(JaiGraphBuilder *b, int predicate, int whenTrue, int whenFalse) {
    MPSGraphTensor *p = tensorAt(b, predicate);
    MPSGraphTensor *yes = tensorAt(b, whenTrue);
    MPSGraphTensor *no = tensorAt(b, whenFalse);
    if (p == nil || yes == nil || no == nil) return -1;
    @autoreleasepool {
        MPSGraph *g = (__bridge MPSGraph *)b->graph;
        MPSGraphTensor *flag =
            [g notEqualWithPrimaryTensor:p
                         secondaryTensor:[g constantWithScalar:0.0 dataType:p.dataType]
                                    name:nil];
        jaiMilPending(b, MIL_SELECT, 0, (const int[]){predicate, whenTrue, whenFalse}, 3, NULL, 0,
                      NULL, 0, nil);
        return record(b, [g selectWithPredicateTensor:flag
                                  truePredicateTensor:yes
                                 falsePredicateTensor:no
                                                 name:nil]);
    }
}

int jaiGraphConv(JaiGraphBuilder *b, int x, int w, int bias, const int32_t *p) {
    MPSGraphTensor *in = tensorAt(b, x);
    MPSGraphTensor *filt = tensorAt(b, w);
    if (in == nil || filt == nil || p == NULL) return -1;
    @autoreleasepool {
        MPSGraph *g = (__bridge MPSGraph *)b->graph;
        MPSGraphConvolution2DOpDescriptor *d =
            [MPSGraphConvolution2DOpDescriptor
                descriptorWithStrideInX:(NSUInteger)p[1]
                              strideInY:(NSUInteger)p[0]
                        dilationRateInX:(NSUInteger)p[7]
                        dilationRateInY:(NSUInteger)p[6]
                                 groups:(NSUInteger)p[8]
                            paddingLeft:(NSUInteger)p[4]
                           paddingRight:(NSUInteger)p[5]
                             paddingTop:(NSUInteger)p[2]
                          paddingBottom:(NSUInteger)p[3]
                           paddingStyle:MPSGraphPaddingStyleExplicit
                             dataLayout:(p[9] != 0 ? MPSGraphTensorNamedDataLayoutNHWC
                                                   : MPSGraphTensorNamedDataLayoutNCHW)
                          weightsLayout:(p[10] != 0 ? MPSGraphTensorNamedDataLayoutHWIO
                                                    : MPSGraphTensorNamedDataLayoutOIHW)];
        if (d == nil) return -1;
        MPSGraphTensor *out = [g convolution2DWithSourceTensor:in
                                                 weightsTensor:filt
                                                    descriptor:d
                                                          name:nil];
        MPSGraphTensor *shift = tensorAt(b, bias);
        if (shift != nil) {
            if (shift.shape.count == 1) {
                NSArray *widened = p[9] != 0
                    ? @[ @1, @1, @1, shift.shape[0] ]
                    : @[ @1, shift.shape[0], @1, @1 ];
                shift = [g reshapeTensor:shift withShape:widened name:nil];
            }
            out = [g additionWithPrimaryTensor:out secondaryTensor:shift name:nil];
        }
        milPending32(b, MIL_CONV, 0, (const int[]){x, w, bias}, 3, p, 11, NULL, 0);
        return record(b, out);
    }
}

int jaiGraphConvTranspose(JaiGraphBuilder *b, int x, int w, int bias,
                          const int32_t *p, const int64_t *shape) {
    MPSGraphTensor *in = tensorAt(b, x);
    MPSGraphTensor *filt = tensorAt(b, w);
    if (in == nil || filt == nil || p == NULL || shape == NULL) return -1;
    @autoreleasepool {
        MPSGraph *g = (__bridge MPSGraph *)b->graph;
        MPSGraphConvolution2DOpDescriptor *d =
            [MPSGraphConvolution2DOpDescriptor
                descriptorWithStrideInX:(NSUInteger)p[1]
                              strideInY:(NSUInteger)p[0]
                        dilationRateInX:(NSUInteger)p[7]
                        dilationRateInY:(NSUInteger)p[6]
                                 groups:(NSUInteger)p[8]
                            paddingLeft:(NSUInteger)p[4]
                           paddingRight:(NSUInteger)p[5]
                             paddingTop:(NSUInteger)p[2]
                          paddingBottom:(NSUInteger)p[3]
                           paddingStyle:MPSGraphPaddingStyleExplicit
                             dataLayout:MPSGraphTensorNamedDataLayoutNCHW
                          weightsLayout:MPSGraphTensorNamedDataLayoutOIHW];
        if (d == nil) return -1;
        MPSGraphTensor *out =
            [g convolutionTranspose2DWithSourceTensor:in
                                        weightsTensor:filt
                                          outputShape:shapeOf(shape, 4)
                                           descriptor:d
                                                 name:nil];
        if (out == nil) return -1;
        MPSGraphTensor *shift = tensorAt(b, bias);
        if (shift != nil) {
            if (shift.shape.count == 1) {
                shift = [g reshapeTensor:shift
                               withShape:@[ @1, shift.shape[0], @1, @1 ]
                                    name:nil];
            }
            out = [g additionWithPrimaryTensor:out secondaryTensor:shift name:nil];
        }
        int32_t settings[15] = {0};
        for (int i = 0; i < 9; i++) settings[i] = p[i];
        for (int i = 0; i < 4; i++) settings[11 + i] = (int32_t)shape[i];
        milPending32(b, MIL_CONVT, 0, (const int[]){x, w, bias}, 3, settings, 15, NULL, 0);
        return record(b, out);
    }
}

int jaiGraphPool(JaiGraphBuilder *b, int x, const int32_t *p, int kind) {
    MPSGraphTensor *in = tensorAt(b, x);
    if (in == nil || p == NULL) return -1;
    @autoreleasepool {
        MPSGraph *g = (__bridge MPSGraph *)b->graph;
        MPSGraphPooling2DOpDescriptor *d =
            [MPSGraphPooling2DOpDescriptor descriptorWithKernelWidth:(NSUInteger)p[1]
                                                        kernelHeight:(NSUInteger)p[0]
                                                           strideInX:(NSUInteger)p[3]
                                                           strideInY:(NSUInteger)p[2]
                                                     dilationRateInX:1
                                                     dilationRateInY:1
                                                         paddingLeft:(NSUInteger)p[6]
                                                        paddingRight:(NSUInteger)p[7]
                                                          paddingTop:(NSUInteger)p[4]
                                                       paddingBottom:(NSUInteger)p[5]
                                                        paddingStyle:MPSGraphPaddingStyleExplicit
                                                          dataLayout:(p[10] != 0
                                                              ? MPSGraphTensorNamedDataLayoutNHWC
                                                              : MPSGraphTensorNamedDataLayoutNCHW)];
        if (d == nil) return -1;
        if (@available(macOS 12.0, *)) {
            d.ceilMode = p[8] != 0;
            d.includeZeroPadToAverage = p[9] != 0;
        } else if (p[8] != 0) {
            return -1;
        }
        MPSGraphTensor *out = kind == 0
            ? [g maxPooling2DWithSourceTensor:in descriptor:d name:nil]
            : [g avgPooling2DWithSourceTensor:in descriptor:d name:nil];
        milPending32(b, MIL_POOL, kind, &x, 1, p, 11, NULL, 0);
        return record(b, out);
    }
}

int jaiGraphConcat(JaiGraphBuilder *b, const int *ids, int count, int axis) {
    if (b == NULL || ids == NULL || count <= 0) return -1;
    @autoreleasepool {
        NSMutableArray<MPSGraphTensor *> *parts = [NSMutableArray arrayWithCapacity:(NSUInteger)count];
        for (int i = 0; i < count; i++) {
            MPSGraphTensor *part = tensorAt(b, ids[i]);
            if (part == nil) return -1;
            [parts addObject:part];
        }
        MPSGraph *g = (__bridge MPSGraph *)b->graph;
        jaiMilPending(b, MIL_CONCAT, 0, ids, count, (const int64_t[]){axis}, 1, NULL, 0, nil);
        return record(b, [g concatTensors:parts dimension:axis name:nil]);
    }
}

int jaiGraphReshape(JaiGraphBuilder *b, int x, const int64_t *dims, int rank) {
    MPSGraphTensor *in = tensorAt(b, x);
    if (in == nil || dims == NULL || rank <= 0) return -1;
    @autoreleasepool {
        MPSGraph *g = (__bridge MPSGraph *)b->graph;
        jaiMilPending(b, MIL_RESHAPE, 0, &x, 1, dims, rank, NULL, 0, nil);
        return record(b, [g reshapeTensor:in withShape:shapeOf(dims, rank) name:nil]);
    }
}

int jaiGraphTranspose(JaiGraphBuilder *b, int x, const int32_t *perm, int rank) {
    MPSGraphTensor *in = tensorAt(b, x);
    if (in == nil || perm == NULL || rank <= 0) return -1;
    @autoreleasepool {
        NSMutableArray *order = [NSMutableArray arrayWithCapacity:(NSUInteger)rank];
        for (int i = 0; i < rank; i++) [order addObject:@(perm[i])];
        MPSGraph *g = (__bridge MPSGraph *)b->graph;
        milPending32(b, MIL_TRANSPOSE, 0, &x, 1, perm, rank, NULL, 0);
        return record(b, [g transposeTensor:in permutation:order name:nil]);
    }
}

int jaiGraphSlice(JaiGraphBuilder *b, int x, const int32_t *starts,
                  const int32_t *ends, const int32_t *steps, int rank) {
    MPSGraphTensor *in = tensorAt(b, x);
    if (in == nil || starts == NULL || ends == NULL || steps == NULL || rank <= 0) return -1;
    @autoreleasepool {
        NSMutableArray *from = [NSMutableArray arrayWithCapacity:(NSUInteger)rank];
        NSMutableArray *to = [NSMutableArray arrayWithCapacity:(NSUInteger)rank];
        NSMutableArray *by = [NSMutableArray arrayWithCapacity:(NSUInteger)rank];
        for (int i = 0; i < rank; i++) {
            [from addObject:@(starts[i])];
            [to addObject:@(ends[i])];
            [by addObject:@(steps[i])];
        }
        MPSGraph *g = (__bridge MPSGraph *)b->graph;
        int32_t bounds[48];
        const int kept = rank <= 16 ? rank : 0;
        for (int i = 0; i < kept; i++) {
            bounds[i] = starts[i];
            bounds[kept + i] = ends[i];
            bounds[2 * kept + i] = steps[i];
        }
        milPending32(b, kept > 0 ? MIL_SLICE : MIL_UNSUPPORTED, 0, &x, 1, bounds, 3 * kept,
                     NULL, 0);
        return record(b, [g sliceTensor:in starts:from ends:to strides:by name:nil]);
    }
}

int jaiGraphPad(JaiGraphBuilder *b, int x, const int32_t *before, const int32_t *after,
                int rank, int mode, float value) {
    MPSGraphTensor *in = tensorAt(b, x);
    if (in == nil || before == NULL || after == NULL || rank <= 0) return -1;
    if (mode < 0 || mode > 3) return -1;
    @autoreleasepool {
        NSMutableArray *left = [NSMutableArray arrayWithCapacity:(NSUInteger)rank];
        NSMutableArray *right = [NSMutableArray arrayWithCapacity:(NSUInteger)rank];
        for (int i = 0; i < rank; i++) {
            if (before[i] < 0 || after[i] < 0) return -1;
            [left addObject:@(before[i])];
            [right addObject:@(after[i])];
        }
        MPSGraph *g = (__bridge MPSGraph *)b->graph;
        int32_t widths[64];
        const int kept = rank <= 32 ? rank : 0;
        for (int i = 0; i < kept; i++) {
            widths[i] = before[i];
            widths[kept + i] = after[i];
        }
        milPending32(b, kept > 0 ? MIL_PAD : MIL_UNSUPPORTED, mode, &x, 1, widths, 2 * kept,
                     &value, 1);
        return record(b, [g padTensor:in
                      withPaddingMode:(MPSGraphPaddingMode)mode
                          leftPadding:left
                         rightPadding:right
                        constantValue:(double)value
                                 name:nil]);
    }
}

int jaiGraphArgExtreme(JaiGraphBuilder *b, int x, int axis, int largest) {
    MPSGraphTensor *in = tensorAt(b, x);
    if (in == nil) return -1;
    @autoreleasepool {
        MPSGraph *g = (__bridge MPSGraph *)b->graph;
        if (@available(macOS 12.0, *)) {
            MPSGraphTensor *out = largest != 0
                ? [g reductionArgMaximumWithTensor:in axis:axis name:nil]
                : [g reductionArgMinimumWithTensor:in axis:axis name:nil];
            if (out == nil) return -1;
            if (out.dataType != MPSDataTypeFloat32) {
                out = [g castTensor:out toType:MPSDataTypeFloat32 name:nil];
            }
            jaiMilPending(b, MIL_ARGEXT, largest, &x, 1, (const int64_t[]){axis}, 1, NULL, 0, nil);
            return record(b, out);
        }
        return -1;
    }
}

int jaiGraphSoftmax(JaiGraphBuilder *b, int x, int axis) {
    MPSGraphTensor *in = tensorAt(b, x);
    if (in == nil) return -1;
    @autoreleasepool {
        MPSGraph *g = (__bridge MPSGraph *)b->graph;
        jaiMilPending(b, MIL_SOFTMAX, 0, &x, 1, (const int64_t[]){axis}, 1, NULL, 0, nil);
        return record(b, [g softMaxWithTensor:in axis:axis name:nil]);
    }
}

int jaiGraphResize(JaiGraphBuilder *b, int x, int height, int width,
                   int rounding, int center, int corners, int bilinear) {
    MPSGraphTensor *in = tensorAt(b, x);
    if (in == nil || height <= 0 || width <= 0) return -1;
    if (!bilinear && (rounding < 0 || rounding > 3)) return -1;
    @autoreleasepool {
        MPSGraph *g = (__bridge MPSGraph *)b->graph;
        if (@available(macOS 13.0, *)) {
            const int32_t wanted[2] = {(int32_t)height, (int32_t)width};
            NSData *data = [NSData dataWithBytes:wanted length:sizeof(wanted)];
            [(__bridge NSMutableArray *)b->held addObject:data];
            MPSGraphTensor *size = [g constantWithData:data
                                                 shape:@[ @2 ]
                                              dataType:MPSDataTypeInt32];
            MPSGraphTensor *resized = nil;
            if (bilinear) {
                resized = [g resizeBilinearWithTensor:in
                                           sizeTensor:size
                                         centerResult:center != 0
                                         alignCorners:corners != 0
                                               layout:MPSGraphTensorNamedDataLayoutNCHW
                                                 name:nil];
            } else {
                resized = [g resizeNearestWithTensor:in
                                          sizeTensor:size
                                 nearestRoundingMode:(MPSGraphResizeNearestRoundingMode)rounding
                                        centerResult:center != 0
                                        alignCorners:corners != 0
                                              layout:MPSGraphTensorNamedDataLayoutNCHW
                                                name:nil];
            }
            if (resized == nil) return -1;
            // macOS 27 shape inference does not read sizeTensor, so the result is reshaped to the requested size.
            NSArray<NSNumber *> *from = in.shape;
            if (from != nil && from.count == 4 && from[0].longLongValue >= 0 &&
                from[1].longLongValue >= 0) {
                resized = [g reshapeTensor:resized
                                 withShape:@[ from[0], from[1], @(height), @(width) ]
                                      name:nil];
            }
            jaiMilPending(b, MIL_RESIZE, 0, &x, 1,
                          (const int64_t[]){height, width, rounding, center, corners, bilinear}, 6,
                          NULL, 0, nil);
            return record(b, resized);
        }
        return -1;
    }
}

int jaiGraphGather(JaiGraphBuilder *b, int data, int indices, int axis) {
    MPSGraphTensor *values = tensorAt(b, data);
    MPSGraphTensor *at = tensorAt(b, indices);
    if (values == nil || at == nil || axis < 0) return -1;
    @autoreleasepool {
        MPSGraph *g = (__bridge MPSGraph *)b->graph;
        if (at.dataType != MPSDataTypeInt32) {
            at = [g castTensor:at toType:MPSDataTypeInt32 name:nil];
        }
        jaiMilPending(b, MIL_GATHER, 0, (const int[]){data, indices}, 2, (const int64_t[]){axis}, 1,
                      NULL, 0, nil);
        return record(b, [g gatherWithUpdatesTensor:values
                                      indicesTensor:at
                                               axis:(NSUInteger)axis
                                    batchDimensions:0
                                               name:nil]);
    }
}

int jaiGraphMatmul(JaiGraphBuilder *b, int left, int right) {
    MPSGraphTensor *a = tensorAt(b, left);
    MPSGraphTensor *c = tensorAt(b, right);
    if (a == nil || c == nil) return -1;
    @autoreleasepool {
        MPSGraph *g = (__bridge MPSGraph *)b->graph;
        jaiMilPending(b, MIL_MATMUL, 0, (const int[]){left, right}, 2, NULL, 0, NULL, 0, nil);
        return record(b, [g matrixMultiplicationWithPrimaryTensor:a secondaryTensor:c name:nil]);
    }
}

int jaiGraphReduce(JaiGraphBuilder *b, int x, const int32_t *axes, int count, int kind) {
    MPSGraphTensor *in = tensorAt(b, x);
    if (in == nil || axes == NULL || count <= 0) return -1;
    @autoreleasepool {
        NSMutableArray *over = [NSMutableArray arrayWithCapacity:(NSUInteger)count];
        for (int i = 0; i < count; i++) [over addObject:@(axes[i])];
        MPSGraph *g = (__bridge MPSGraph *)b->graph;
        MPSGraphTensor *out = nil;
        switch (kind) {
            case 0: out = [g reductionSumWithTensor:in axes:over name:nil]; break;
            case 1: out = [g meanOfTensor:in axes:over name:nil]; break;
            case 2: out = [g reductionMaximumWithTensor:in axes:over name:nil]; break;
            case 3: out = [g reductionMinimumWithTensor:in axes:over name:nil]; break;
            default: return -1;
        }
        milPending32(b, MIL_REDUCE, kind, &x, 1, axes, count, NULL, 0);
        return record(b, out);
    }
}

int jaiGraphLayerNorm(JaiGraphBuilder *b, int x, int gamma, int beta,
                      const int32_t *axes, int count, float epsilon) {
    MPSGraphTensor *in = tensorAt(b, x);
    if (in == nil || axes == NULL || count <= 0) return -1;
    @autoreleasepool {
        MPSGraph *g = (__bridge MPSGraph *)b->graph;
        NSMutableArray *over = [NSMutableArray arrayWithCapacity:(NSUInteger)count];
        for (int i = 0; i < count; i++) [over addObject:@(axes[i])];
        MPSGraphTensor *mean = [g meanOfTensor:in axes:over name:nil];
        MPSGraphTensor *variance = [g varianceOfTensor:in meanTensor:mean axes:over name:nil];
        milPending32(b, MIL_LNORM, 0, (const int[]){x, gamma, beta}, 3, axes, count, &epsilon, 1);
        return record(b, [g normalizationWithTensor:in
                                         meanTensor:mean
                                     varianceTensor:variance
                                        gammaTensor:tensorAt(b, gamma)
                                         betaTensor:tensorAt(b, beta)
                                            epsilon:epsilon
                                               name:nil]);
    }
}

int jaiGraphGemm(JaiGraphBuilder *b, int left, int right, int c,
                 int transposeLeft, int transposeRight, float alpha, float beta) {
    MPSGraphTensor *a = tensorAt(b, left);
    MPSGraphTensor *w = tensorAt(b, right);
    if (a == nil || w == nil) return -1;
    @autoreleasepool {
        MPSGraph *g = (__bridge MPSGraph *)b->graph;
        if (transposeLeft) a = [g transposeTensor:a dimension:0 withDimension:1 name:nil];
        if (transposeRight) w = [g transposeTensor:w dimension:0 withDimension:1 name:nil];
        MPSGraphTensor *out = [g matrixMultiplicationWithPrimaryTensor:a secondaryTensor:w name:nil];
        if (alpha != 1.0f) {
            MPSGraphTensor *scale = [g constantWithScalar:(double)alpha dataType:MPSDataTypeFloat32];
            out = [g multiplicationWithPrimaryTensor:out secondaryTensor:scale name:nil];
        }
        MPSGraphTensor *shift = tensorAt(b, c);
        if (shift != nil) {
            if (beta != 1.0f) {
                MPSGraphTensor *scale = [g constantWithScalar:(double)beta dataType:MPSDataTypeFloat32];
                shift = [g multiplicationWithPrimaryTensor:shift secondaryTensor:scale name:nil];
            }
            out = [g additionWithPrimaryTensor:out secondaryTensor:shift name:nil];
        }
        jaiMilPending(b, MIL_GEMM, 0, (const int[]){left, right, c}, 3,
                      (const int64_t[]){transposeLeft, transposeRight}, 2,
                      (const float[]){alpha, beta}, 2, nil);
        return record(b, out);
    }
}

bool jaiGraphLstm(JaiGraphBuilder *b, int source, int recurrentWeight, int inputWeight,
                  int bias, int initState, int initCell, int reverse, int *out) {
    MPSGraphTensor *x = tensorAt(b, source);
    MPSGraphTensor *r = tensorAt(b, recurrentWeight);
    MPSGraphTensor *w = tensorAt(b, inputWeight);
    if (x == nil || r == nil || w == nil || out == NULL) return false;
    if (@available(macOS 13.0, *)) {
        @autoreleasepool {
            MPSGraph *g = (__bridge MPSGraph *)b->graph;
            MPSGraphLSTMDescriptor *d = [MPSGraphLSTMDescriptor descriptor];
            if (d == nil) return false;
            d.reverse = reverse != 0;
            d.bidirectional = NO;
            d.produceCell = YES;
            d.training = NO;
            NSArray<MPSGraphTensor *> *made =
                [g LSTMWithSourceTensor:x
                        recurrentWeight:r
                            inputWeight:w
                                   bias:tensorAt(b, bias)
                              initState:tensorAt(b, initState)
                               initCell:tensorAt(b, initCell)
                             descriptor:d
                                   name:nil];
            if (made == nil || made.count < 2) return false;
            out[0] = record(b, made[0]);
            out[1] = record(b, made[1]);
            return out[0] >= 0 && out[1] >= 0;
        }
    }
    return false;
}

int jaiGraphGru(JaiGraphBuilder *b, int source, int recurrentWeight, int inputWeight,
                int bias, int initState, int reverse, int resetAfter, int resetBias) {
    MPSGraphTensor *x = tensorAt(b, source);
    MPSGraphTensor *r = tensorAt(b, recurrentWeight);
    MPSGraphTensor *w = tensorAt(b, inputWeight);
    if (x == nil || r == nil || w == nil) return -1;
    if (@available(macOS 13.0, *)) {
        @autoreleasepool {
            MPSGraph *g = (__bridge MPSGraph *)b->graph;
            MPSGraphGRUDescriptor *d = [MPSGraphGRUDescriptor descriptor];
            if (d == nil) return -1;
            d.reverse = reverse != 0;
            d.bidirectional = NO;
            d.training = NO;
            d.resetGateFirst = NO;
            d.resetAfter = resetAfter != 0;
            // flipZ reads as if ONNX wants it on, but the onnxruntime tests say it must stay off.
            d.flipZ = NO;
            NSArray<MPSGraphTensor *> *made =
                [g GRUWithSourceTensor:x
                       recurrentWeight:r
                           inputWeight:w
                                  bias:tensorAt(b, bias)
                             initState:tensorAt(b, initState)
                                  mask:nil
                         secondaryBias:tensorAt(b, resetBias)
                            descriptor:d
                                  name:nil];
            if (made == nil || made.count < 1) return -1;
            return record(b, made[0]);
        }
    }
    return -1;
}

int jaiGraphOneHot(JaiGraphBuilder *b, int indices, int depth) {
    MPSGraphTensor *in = tensorAt(b, indices);
    if (in == nil || depth <= 0) return -1;
    @autoreleasepool {
        MPSGraph *g = (__bridge MPSGraph *)b->graph;
        return record(b, [g oneHotWithIndicesTensor:in
                                              depth:(NSUInteger)depth
                                           dataType:MPSDataTypeFloat32
                                            onValue:1.0
                                           offValue:0.0
                                               name:nil]);
    }
}

int jaiGraphSoftmaxCrossEntropy(JaiGraphBuilder *b, int logits, int labels, int axis,
                                int reduction) {
    MPSGraphTensor *source = tensorAt(b, logits);
    MPSGraphTensor *target = tensorAt(b, labels);
    if (source == nil || target == nil) return -1;
    if (reduction < 0 || reduction > 2) return -1;
    @autoreleasepool {
        MPSGraph *g = (__bridge MPSGraph *)b->graph;
        return record(b, [g softMaxCrossEntropyWithSourceTensor:source
                                                   labelsTensor:target
                                                           axis:axis
                                                  reductionType:(MPSGraphLossReductionType)reduction
                                                           name:nil]);
    }
}

bool jaiGraphGradients(JaiGraphBuilder *b, int loss, const int *wants, int count,
                       int *out) {
    if (b == NULL || wants == NULL || out == NULL || count <= 0) return false;
    MPSGraphTensor *target = tensorAt(b, loss);
    if (target == nil) return false;
    @autoreleasepool {
        MPSGraph *graph = (__bridge MPSGraph *)b->graph;
        NSMutableArray<MPSGraphTensor *> *against = [NSMutableArray new];
        for (int i = 0; i < count; i++) {
            MPSGraphTensor *want = tensorAt(b, wants[i]);
            if (want == nil) return false;
            [against addObject:want];
        }
        // Every tensor in wants must be one the loss depends on, or MPSGraph aborts the process.
        NSDictionary<MPSGraphTensor *, MPSGraphTensor *> *found =
            [graph gradientForPrimaryTensor:target withTensors:against name:nil];
        if (found == nil) return false;
        for (int i = 0; i < count; i++) {
            MPSGraphTensor *want = tensorAt(b, wants[i]);
            MPSGraphTensor *grad = found[want];
            out[i] = grad == nil ? -1 : record(b, grad);
        }
        return true;
    }
}
