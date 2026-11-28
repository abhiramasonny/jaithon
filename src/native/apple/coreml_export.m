// Writes a recorded graph as a Core ML program, compiles it once and caches the result on disk.
#import <Foundation/Foundation.h>
#import <CoreML/CoreML.h>
#import <CommonCrypto/CommonDigest.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <stdio.h>
#include <string.h>
#include <unistd.h>

#include "native/apple/coreml_mil.h"

@interface JaiMilNode : NSObject
@property(nonatomic) int kind;
@property(nonatomic) int sub;
@property(nonatomic, copy) NSArray<NSNumber *> *ins;
@property(nonatomic, copy) NSArray<NSNumber *> *ints;
@property(nonatomic, copy) NSArray<NSNumber *> *floats;
@property(nonatomic, copy) NSArray<NSNumber *> *shape;
@property(nonatomic, strong) NSData *data;
@end

@implementation JaiMilNode
@end

@interface JaiMilRecorder : NSObject
@property(nonatomic, strong) NSMutableArray *nodes;
@property(nonatomic, strong) JaiMilNode *pending;
@end

@implementation JaiMilRecorder
@end

static JaiMilRecorder *recorderOf(JaiGraphBuilder *b) {
    if (b->mil == NULL) {
        JaiMilRecorder *made = [JaiMilRecorder new];
        made.nodes = [NSMutableArray new];
        b->mil = (__bridge_retained void *)made;
    }
    return (__bridge JaiMilRecorder *)b->mil;
}

static NSArray<NSNumber *> *numbers64(const int64_t *values, int count) {
    NSMutableArray *out = [NSMutableArray arrayWithCapacity:(NSUInteger)(count > 0 ? count : 0)];
    for (int i = 0; i < count; i++) [out addObject:@(values[i])];
    return out;
}

void jaiMilPending(JaiGraphBuilder *b, int kind, int sub, const int *ins, int nIns,
                   const int64_t *ints, int nInts, const float *floats, int nFloats, NSData *data) {
    if (b == NULL) return;
    JaiMilNode *node = [JaiMilNode new];
    node.kind = kind;
    node.sub = sub;
    NSMutableArray *inputs = [NSMutableArray arrayWithCapacity:(NSUInteger)(nIns > 0 ? nIns : 0)];
    for (int i = 0; i < nIns; i++) [inputs addObject:@(ins[i])];
    node.ins = inputs;
    node.ints = numbers64(ints, nInts);
    NSMutableArray *reals = [NSMutableArray arrayWithCapacity:(NSUInteger)(nFloats > 0 ? nFloats : 0)];
    for (int i = 0; i < nFloats; i++) [reals addObject:@(floats[i])];
    node.floats = reals;
    node.data = data;
    recorderOf(b).pending = node;
}

void jaiMilRecorded(JaiGraphBuilder *b, int id, MPSGraphTensor *tensor) {
    if (b == NULL) return;
    JaiMilRecorder *recorder = recorderOf(b);
    JaiMilNode *node = recorder.pending;
    recorder.pending = nil;
    if (id < 0 || tensor == nil) return;
    if (node == nil) {
        node = [JaiMilNode new];
        node.kind = MIL_UNSUPPORTED;
    }
    if (tensor.dataType != MPSDataTypeFloat32 && tensor.dataType != MPSDataTypeFloat16) {
        node.kind = MIL_UNSUPPORTED;
    }
    node.shape = tensor.shape != nil ? tensor.shape : @[];
    NSMutableArray *nodes = recorder.nodes;
    while ((int)nodes.count < id) [nodes addObject:[NSNull null]];
    if ((int)nodes.count == id) [nodes addObject:node];
    else nodes[(NSUInteger)id] = node;
}

void jaiMilForget(JaiGraphBuilder *b) {
    if (b == NULL || b->mil == NULL) return;
    CFBridgingRelease(b->mil);
    b->mil = NULL;
}

struct JaiMilProgram {
    void *nodes;
    void *inputs;
    void *outputs;
    void *refusal;
};

static NSString *kindName(int kind) {
    switch (kind) {
        case MIL_INPUT: return @"input";
        case MIL_CONST: return @"constant";
        case MIL_CAST: return @"cast";
        case MIL_UNARY: return @"unary";
        case MIL_CLAMP: return @"clamp";
        case MIL_LEAKY: return @"leaky relu";
        case MIL_BINARY: return @"binary";
        case MIL_SELECT: return @"select";
        case MIL_CONV: return @"convolution";
        case MIL_CONVT: return @"transposed convolution";
        case MIL_POOL: return @"pool";
        case MIL_CONCAT: return @"concat";
        case MIL_RESHAPE: return @"reshape";
        case MIL_TRANSPOSE: return @"transpose";
        case MIL_SLICE: return @"slice";
        case MIL_PAD: return @"pad";
        case MIL_ARGEXT: return @"arg extreme";
        case MIL_SOFTMAX: return @"softmax";
        case MIL_RESIZE: return @"resize";
        case MIL_GATHER: return @"gather";
        case MIL_MATMUL: return @"matmul";
        case MIL_REDUCE: return @"reduce";
        case MIL_LNORM: return @"normalization";
        case MIL_GEMM: return @"gemm";
        default: return @"an operation the exporter does not cover";
    }
}

static JaiMilNode *nodeAt(NSArray *nodes, int at) {
    if (at < 0 || (NSUInteger)at >= nodes.count) return nil;
    NSObject *found = nodes[(NSUInteger)at];
    return [found isKindOfClass:[JaiMilNode class]] ? (JaiMilNode *)found : nil;
}

static NSString *refusalFor(NSArray *nodes, NSArray<NSNumber *> *inputs, NSArray<NSNumber *> *outputs) {
    NSMutableIndexSet *live = [NSMutableIndexSet new];
    NSMutableArray<NSNumber *> *work = [outputs mutableCopy];
    NSSet *fed = [NSSet setWithArray:inputs];
    while (work.count > 0) {
        int id = work.lastObject.intValue;
        [work removeLastObject];
        if (id < 0 || [live containsIndex:(NSUInteger)id]) continue;
        [live addIndex:(NSUInteger)id];
        JaiMilNode *node = nodeAt(nodes, id);
        if (node == nil) return [NSString stringWithFormat:@"value %d was made by an operation the exporter never saw", id];
        if (node.kind == MIL_UNSUPPORTED)
            return [NSString stringWithFormat:@"value %d comes from %@", id, kindName(node.kind)];
        if (node.kind == MIL_INPUT && ![fed containsObject:@(id)])
            return [NSString stringWithFormat:@"value %d is an input the program is not fed", id];
        for (NSNumber *dim in node.shape) {
            if (dim.longLongValue < 0)
                return [NSString stringWithFormat:@"value %d (%@) has an open dimension", id, kindName(node.kind)];
        }
        for (NSNumber *in in node.ins) {
            if (in.intValue >= 0) [work addObject:in];
        }
    }
    for (NSNumber *id in inputs) {
        JaiMilNode *node = nodeAt(nodes, id.intValue);
        if (node == nil || node.kind != MIL_INPUT)
            return [NSString stringWithFormat:@"value %d is fed but is not an input", id.intValue];
        if (node.shape.count == 0) return @"an input has no dimensions";
    }
    for (NSNumber *id in outputs) {
        JaiMilNode *node = nodeAt(nodes, id.intValue);
        if (node == nil || node.shape.count == 0) return @"an output has no dimensions";
    }
    return nil;
}

JaiMilProgram *jaiMilTake(JaiGraphBuilder *b, const int *inputs, int inputCount,
                          const int *outputs, int outputCount) {
    if (b == NULL || outputCount <= 0 || (inputCount > 0 && inputs == NULL) || outputs == NULL)
        return NULL;
    @autoreleasepool {
        NSArray *nodes = b->mil != NULL ? [recorderOf(b).nodes copy] : @[];
        NSMutableArray *ins = [NSMutableArray new];
        for (int i = 0; i < inputCount; i++) [ins addObject:@(inputs[i])];
        NSMutableArray *outs = [NSMutableArray new];
        for (int i = 0; i < outputCount; i++) [outs addObject:@(outputs[i])];
        NSString *refusal = refusalFor(nodes, ins, outs);
        JaiMilProgram *program = JAI_ALLOC(JaiMilProgram, 1);
        program->nodes = (__bridge_retained void *)nodes;
        program->inputs = (__bridge_retained void *)ins;
        program->outputs = (__bridge_retained void *)outs;
        program->refusal = refusal != nil ? (__bridge_retained void *)[refusal copy] : NULL;
        return program;
    }
}

const char *jaiMilRefusal(JaiMilProgram *program) {
    if (program == NULL) return "there is no program";
    if (program->refusal == NULL) return NULL;
    return [(__bridge NSString *)program->refusal UTF8String];
}

void jaiMilFree(JaiMilProgram *program) {
    if (program == NULL) return;
    @autoreleasepool {
        CFBridgingRelease(program->nodes);
        CFBridgingRelease(program->inputs);
        CFBridgingRelease(program->outputs);
        if (program->refusal != NULL) CFBridgingRelease(program->refusal);
    }
    JAI_FREE(JaiMilProgram, program);
}

enum { DT_BOOL = 1, DT_STRING = 2, DT_FP16 = 10, DT_FP32 = 11, DT_INT32 = 23 };

static void pbVarint(NSMutableData *d, uint64_t v) {
    uint8_t buf[10];
    int n = 0;
    do {
        uint8_t byte = (uint8_t)(v & 0x7f);
        v >>= 7;
        if (v != 0) byte |= 0x80;
        buf[n++] = byte;
    } while (v != 0);
    [d appendBytes:buf length:(NSUInteger)n];
}

static void pbKey(NSMutableData *d, int field, int wire) {
    pbVarint(d, ((uint64_t)field << 3) | (uint64_t)wire);
}

static void pbUInt(NSMutableData *d, int field, uint64_t v) {
    pbKey(d, field, 0);
    pbVarint(d, v);
}

static void pbLen(NSMutableData *d, int field, NSData *sub) {
    pbKey(d, field, 2);
    pbVarint(d, sub.length);
    [d appendData:sub];
}

static void pbStr(NSMutableData *d, int field, NSString *s) {
    pbLen(d, field, [s dataUsingEncoding:NSUTF8StringEncoding]);
}

static NSData *tensorType(int dtype, NSArray<NSNumber *> *shape) {
    NSMutableData *d = [NSMutableData new];
    pbUInt(d, 1, (uint64_t)dtype);
    pbUInt(d, 2, shape.count);
    for (NSNumber *dim in shape) {
        NSMutableData *constant = [NSMutableData new];
        pbUInt(constant, 1, (uint64_t)dim.longLongValue);
        NSMutableData *dimension = [NSMutableData new];
        pbLen(dimension, 1, constant);
        pbLen(d, 3, dimension);
    }
    return d;
}

static NSData *valueType(int dtype, NSArray<NSNumber *> *shape) {
    NSMutableData *d = [NSMutableData new];
    pbLen(d, 1, tensorType(dtype, shape));
    return d;
}

static NSData *namedValueType(NSString *name, int dtype, NSArray<NSNumber *> *shape) {
    NSMutableData *d = [NSMutableData new];
    pbStr(d, 1, name);
    pbLen(d, 2, valueType(dtype, shape));
    return d;
}

static NSData *immediateValue(int dtype, NSArray<NSNumber *> *shape, int variant, NSData *payload) {
    NSMutableData *repeated = [NSMutableData new];
    if (variant == 4) [repeated appendData:payload];
    else pbLen(repeated, 1, payload);
    NSMutableData *tensorValue = [NSMutableData new];
    pbLen(tensorValue, variant, repeated);
    NSMutableData *immediate = [NSMutableData new];
    pbLen(immediate, 1, tensorValue);
    NSMutableData *value = [NSMutableData new];
    pbLen(value, 2, valueType(dtype, shape));
    pbLen(value, 3, immediate);
    return value;
}

static NSData *stringValue(NSString *s) {
    NSMutableData *strings = [NSMutableData new];
    pbStr(strings, 1, s);
    return immediateValue(DT_STRING, @[], 4, strings);
}

static uint16_t halfOf(float value) {
    _Float16 h = (_Float16)value;
    uint16_t bits;
    memcpy(&bits, &h, sizeof(bits));
    return bits;
}

@interface JaiMilWriter : NSObject
@property(nonatomic) int dtype;
@property(nonatomic, strong) NSArray *nodes;
@property(nonatomic, strong) NSMutableArray<NSDictionary *> *ops;
@property(nonatomic, strong) NSMutableData *blob;
@property(nonatomic) uint32_t blobCount;
@property(nonatomic) int counter;
@property(nonatomic, strong) NSMutableDictionary<NSNumber *, NSString *> *names;
@property(nonatomic, strong) NSMutableDictionary<NSString *, NSString *> *channelsFirst;
@property(nonatomic, strong) NSMutableDictionary<NSString *, NSArray *> *shapes;
@property(nonatomic, strong) NSMutableDictionary<NSNumber *, NSString *> *wide;
@property(nonatomic, copy) NSString *trouble;
@end

@implementation JaiMilWriter

- (NSString *)fresh:(NSString *)hint {
    self.counter += 1;
    return [NSString stringWithFormat:@"%@_%d", hint, self.counter];
}

- (void)fail:(NSString *)why {
    if (self.trouble == nil) self.trouble = why;
}

- (NSString *)op:(NSString *)type
          inputs:(NSArray<NSArray *> *)inputs
           dtype:(int)dtype
           shape:(NSArray<NSNumber *> *)shape
            name:(NSString *)wanted
           attrs:(NSDictionary<NSString *, NSData *> *)attrs {
    NSString *name = wanted != nil ? wanted : [self fresh:type];
    NSMutableData *op = [NSMutableData new];
    pbStr(op, 1, type);
    NSMutableArray<NSString *> *reads = [NSMutableArray new];
    for (NSArray *pair in inputs) {
        NSString *key = pair[0];
        NSArray *bound = [pair[1] isKindOfClass:[NSArray class]] ? pair[1] : @[ pair[1] ];
        NSMutableData *argument = [NSMutableData new];
        for (NSString *ref in bound) {
            NSMutableData *binding = [NSMutableData new];
            pbStr(binding, 1, ref);
            pbLen(argument, 1, binding);
            [reads addObject:ref];
        }
        NSMutableData *entry = [NSMutableData new];
        pbStr(entry, 1, key);
        pbLen(entry, 2, argument);
        pbLen(op, 2, entry);
    }
    pbLen(op, 3, namedValueType(name, dtype, shape));
    NSMutableDictionary *all = [NSMutableDictionary dictionaryWithDictionary:attrs ?: @{}];
    all[@"name"] = stringValue(name);
    for (NSString *key in [[all allKeys] sortedArrayUsingSelector:@selector(compare:)]) {
        NSMutableData *entry = [NSMutableData new];
        pbStr(entry, 1, key);
        pbLen(entry, 2, all[key]);
        pbLen(op, 5, entry);
    }
    [self.ops addObject:@{@"name" : name, @"reads" : reads, @"bytes" : op}];
    self.shapes[name] = shape;
    return name;
}

- (NSString *)op:(NSString *)type inputs:(NSArray<NSArray *> *)inputs shape:(NSArray *)shape {
    return [self op:type inputs:inputs dtype:self.dtype shape:shape name:nil attrs:nil];
}

- (NSString *)constant:(NSData *)value dtype:(int)dtype shape:(NSArray *)shape {
    return [self op:@"const" inputs:@[] dtype:dtype shape:shape name:[self fresh:@"c"]
              attrs:@{@"val" : value}];
}

- (NSString *)ints:(NSArray<NSNumber *> *)values scalar:(BOOL)scalar {
    NSMutableData *packed = [NSMutableData new];
    for (NSNumber *v in values) pbVarint(packed, (uint64_t)(int64_t)v.intValue);
    NSArray *shape = scalar ? @[] : @[ @(values.count) ];
    return [self constant:immediateValue(DT_INT32, shape, 2, packed) dtype:DT_INT32 shape:shape];
}

- (NSString *)int1:(long long)value {
    return [self ints:@[ @(value) ] scalar:YES];
}

- (NSString *)flag:(BOOL)value {
    NSMutableData *packed = [NSMutableData new];
    pbVarint(packed, value ? 1 : 0);
    return [self constant:immediateValue(DT_BOOL, @[], 3, packed) dtype:DT_BOOL shape:@[]];
}

- (NSString *)text:(NSString *)value {
    return [self constant:stringValue(value) dtype:DT_STRING shape:@[]];
}

- (NSData *)blobValue:(const float *)values count:(size_t)count shape:(NSArray *)shape {
    NSMutableData *blob = self.blob;
    while (blob.length % 64 != 0) [blob appendBytes:"\0" length:1];
    const uint64_t at = blob.length;
    const BOOL half = self.dtype == DT_FP16;
    const uint64_t size = count * (half ? 2 : 4);
    uint8_t meta[64] = {0};
    const uint32_t sentinel = 0xDEADBEEF;
    const uint32_t kind = half ? 1 : 2;
    const uint64_t dataAt = at + 64;
    memcpy(meta, &sentinel, 4);
    memcpy(meta + 4, &kind, 4);
    memcpy(meta + 8, &size, 8);
    memcpy(meta + 16, &dataAt, 8);
    [blob appendBytes:meta length:64];
    if (half) {
        NSMutableData *packed = [NSMutableData dataWithLength:(NSUInteger)size];
        uint16_t *dst = packed.mutableBytes;
        for (size_t i = 0; i < count; i++) dst[i] = halfOf(values[i]);
        [blob appendData:packed];
    } else {
        [blob appendBytes:values length:(NSUInteger)size];
    }
    self.blobCount += 1;
    NSMutableData *file = [NSMutableData new];
    pbStr(file, 1, @"@model_path/weights/weight.bin");
    pbUInt(file, 2, at);
    NSMutableData *value = [NSMutableData new];
    pbLen(value, 2, valueType(self.dtype, shape));
    pbLen(value, 5, file);
    return value;
}

- (NSString *)tensor:(const float *)values count:(size_t)count shape:(NSArray *)shape {
    NSData *value = nil;
    if (count > 16) {
        value = [self blobValue:values count:count shape:shape];
    } else if (self.dtype == DT_FP16) {
        NSMutableData *packed = [NSMutableData dataWithLength:count * 2];
        uint16_t *dst = packed.mutableBytes;
        for (size_t i = 0; i < count; i++) dst[i] = halfOf(values[i]);
        value = immediateValue(DT_FP16, shape, 7, packed);
    } else {
        value = immediateValue(DT_FP32, shape, 1, [NSData dataWithBytes:values length:count * 4]);
    }
    return [self constant:value dtype:self.dtype shape:shape];
}

- (NSString *)real:(float)value {
    return [self tensor:&value count:1 shape:@[]];
}

- (JaiMilNode *)node:(int)id {
    return nodeAt(self.nodes, id);
}

- (JaiMilNode *)constantNode:(int)id {
    JaiMilNode *node = [self node:id];
    while (node != nil && node.kind == MIL_CAST) node = [self node:node.ins[0].intValue];
    return node != nil && node.kind == MIL_CONST && node.data != nil ? node : nil;
}

- (NSString *)nameOf:(int)id {
    NSString *held = self.names[@(id)];
    if (held != nil) return held;
    JaiMilNode *node = [self node:id];
    if (node != nil && node.kind == MIL_CONST && node.data != nil) {
        NSString *made = [self tensor:node.data.bytes count:node.data.length / 4 shape:node.shape];
        self.names[@(id)] = made;
        return made;
    }
    [self fail:[NSString stringWithFormat:@"value %d was used before it was written", id]];
    return @"missing";
}

- (NSArray *)shapeOf:(int)id {
    JaiMilNode *node = [self node:id];
    return node != nil ? node.shape : @[];
}

- (NSString *)transpose:(NSString *)x perm:(NSArray<NSNumber *> *)perm {
    NSArray *from = self.shapes[x];
    NSMutableArray *to = [NSMutableArray new];
    for (NSNumber *p in perm) [to addObject:from[(NSUInteger)p.intValue]];
    return [self op:@"transpose" inputs:@[ @[ @"x", x ], @[ @"perm", [self ints:perm scalar:NO] ] ]
              shape:to];
}

- (NSString *)toChannelsFirst:(NSString *)x {
    NSString *held = self.channelsFirst[x];
    if (held != nil) return held;
    NSString *made = [self transpose:x perm:@[ @0, @3, @1, @2 ]];
    self.channelsFirst[x] = made;
    return made;
}

- (NSString *)fromChannelsFirst:(NSString *)x {
    NSString *made = [self transpose:x perm:@[ @0, @2, @3, @1 ]];
    self.channelsFirst[made] = x;
    return made;
}

static NSArray *permuted(NSArray *shape, NSArray<NSNumber *> *perm) {
    NSMutableArray *out = [NSMutableArray new];
    for (NSNumber *p in perm) [out addObject:shape[(NSUInteger)p.intValue]];
    return out;
}

static long long product(NSArray<NSNumber *> *shape) {
    long long n = 1;
    for (NSNumber *d in shape) n *= d.longLongValue;
    return n;
}

static int axisOf(long long axis, NSUInteger rank) {
    return (int)(axis < 0 ? axis + (long long)rank : axis);
}

- (NSString *)castBool:(NSString *)x toType:(int)dtype shape:(NSArray *)shape {
    return [self op:@"cast"
             inputs:@[ @[ @"x", x ], @[ @"dtype", [self text:dtype == DT_FP16 ? @"fp16" : @"fp32"] ] ]
              dtype:dtype
              shape:shape
               name:nil
              attrs:nil];
}

- (NSString *)nonZero:(NSString *)x shape:(NSArray *)shape {
    return [self op:@"not_equal"
             inputs:@[ @[ @"x", x ], @[ @"y", [self real:0.0f] ] ]
              dtype:DT_BOOL
              shape:shape
               name:nil
              attrs:nil];
}

- (NSString *)unary:(int)code of:(NSString *)x shape:(NSArray *)shape {
    switch (code) {
        case 0: return [self op:@"relu" inputs:@[ @[ @"x", x ] ] shape:shape];
        case 1: return [self op:@"sigmoid" inputs:@[ @[ @"x", x ] ] shape:shape];
        case 2: return [self op:@"tanh" inputs:@[ @[ @"x", x ] ] shape:shape];
        case 3: return [self op:@"exp" inputs:@[ @[ @"x", x ] ] shape:shape];
        case 4: return [self op:@"log" inputs:@[ @[ @"x", x ] ] shape:shape];
        case 5: return [self op:@"sqrt" inputs:@[ @[ @"x", x ] ] shape:shape];
        case 6: return [self op:@"mul" inputs:@[ @[ @"x", x ], @[ @"y", [self real:-1.0f] ] ] shape:shape];
        case 7: return [self op:@"abs" inputs:@[ @[ @"x", x ] ] shape:shape];
        case 8: return [self op:@"erf" inputs:@[ @[ @"x", x ] ] shape:shape];
        case 9: return [self op:@"silu" inputs:@[ @[ @"x", x ] ] shape:shape];
        case 10: return [self op:@"floor" inputs:@[ @[ @"x", x ] ] shape:shape];
        case 11: return [self op:@"ceil" inputs:@[ @[ @"x", x ] ] shape:shape];
        case 12:
            return [self op:@"inverse" inputs:@[ @[ @"x", x ], @[ @"epsilon", [self real:0.0f] ] ]
                      shape:shape];
        case 13: return [self op:@"square" inputs:@[ @[ @"x", x ] ] shape:shape];
        case 14:
            return [self op:@"rsqrt" inputs:@[ @[ @"x", x ], @[ @"epsilon", [self real:0.0f] ] ]
                      shape:shape];
        case 15: {
            NSString *sign = [self op:@"sign" inputs:@[ @[ @"x", x ] ] shape:shape];
            NSString *whole = [self op:@"floor"
                                inputs:@[ @[ @"x", [self op:@"abs" inputs:@[ @[ @"x", x ] ] shape:shape] ] ]
                                 shape:shape];
            return [self op:@"mul" inputs:@[ @[ @"x", sign ], @[ @"y", whole ] ] shape:shape];
        }
        case 16: return [self castBool:[self nonZero:x shape:shape] toType:self.dtype shape:shape];
        default:
            [self fail:[NSString stringWithFormat:@"unary operation %d", code]];
            return @"missing";
    }
}

static NSString *binaryName(int code) {
    switch (code) {
        case 0: return @"add";
        case 1: return @"sub";
        case 2: return @"mul";
        case 3: return @"real_div";
        case 4: return @"maximum";
        case 5: return @"minimum";
        case 6: return @"pow";
        case 7: return @"equal";
        case 8: return @"greater";
        case 9: return @"less";
        default: return nil;
    }
}

- (NSString *)binary:(int)code left:(NSString *)a right:(NSString *)c shape:(NSArray *)shape {
    if (code <= 6) {
        return [self op:binaryName(code) inputs:@[ @[ @"x", a ], @[ @"y", c ] ] shape:shape];
    }
    if (code <= 9) {
        NSString *flag = [self op:binaryName(code) inputs:@[ @[ @"x", a ], @[ @"y", c ] ]
                            dtype:DT_BOOL shape:shape name:nil attrs:nil];
        return [self castBool:flag toType:self.dtype shape:shape];
    }
    if (code <= 11) {
        NSString *left = [self nonZero:a shape:self.shapes[a]];
        NSString *right = [self nonZero:c shape:self.shapes[c]];
        NSString *joined = [self op:code == 10 ? @"logical_and" : @"logical_or"
                             inputs:@[ @[ @"x", left ], @[ @"y", right ] ]
                              dtype:DT_BOOL shape:shape name:nil attrs:nil];
        return [self castBool:joined toType:self.dtype shape:shape];
    }
    [self fail:[NSString stringWithFormat:@"binary operation %d", code]];
    return @"missing";
}

- (NSString *)channelVector:(JaiMilNode *)node count:(long long)channels {
    if (node == nil || (long long)(node.data.length / 4) != channels) return nil;
    return [self tensor:node.data.bytes count:(size_t)channels shape:@[ @(channels), @1, @1 ]];
}

- (void)followChannelsFirst:(int)id output:(NSString *)nhwc {
    JaiMilNode *node = [self node:id];
    if (node.shape.count != 4) return;
    NSArray *firstShape = permuted(node.shape, @[ @0, @3, @1, @2 ]);
    long long channels = node.shape[3].longLongValue;
    if (node.kind == MIL_UNARY || node.kind == MIL_CLAMP || node.kind == MIL_LEAKY) {
        NSString *source = self.channelsFirst[[self nameOf:node.ins[0].intValue]];
        if (source == nil) return;
        NSString *made = nil;
        if (node.kind == MIL_UNARY) made = [self unary:node.sub of:source shape:firstShape];
        else if (node.kind == MIL_CLAMP)
            made = [self op:@"clip"
                     inputs:@[ @[ @"x", source ], @[ @"alpha", [self real:node.floats[0].floatValue] ],
                               @[ @"beta", [self real:node.floats[1].floatValue] ] ]
                      shape:firstShape];
        else
            made = [self op:@"leaky_relu"
                     inputs:@[ @[ @"x", source ], @[ @"alpha", [self real:node.floats[0].floatValue] ] ]
                      shape:firstShape];
        self.channelsFirst[nhwc] = made;
        return;
    }
    if (node.kind == MIL_BINARY && node.sub <= 6) {
        BOOL anyFirst = NO;
        for (NSNumber *in in node.ins) {
            if (self.channelsFirst[[self nameOf:in.intValue]] != nil) anyFirst = YES;
        }
        if (!anyFirst) return;
        NSMutableArray *sides = [NSMutableArray new];
        for (NSNumber *in in node.ins) {
            NSString *name = [self nameOf:in.intValue];
            NSString *first = self.channelsFirst[name];
            JaiMilNode *fixed = [self constantNode:in.intValue];
            if (first != nil) {
                [sides addObject:first];
            } else if (product([self shapeOf:in.intValue]) == 1) {
                [sides addObject:name];
            } else if (fixed != nil && [fixed.shape.lastObject longLongValue] == channels &&
                       product(fixed.shape) == channels) {
                [sides addObject:[self channelVector:fixed count:channels]];
            } else {
                return;
            }
        }
        self.channelsFirst[nhwc] = [self binary:node.sub left:sides[0] right:sides[1] shape:firstShape];
    }
}

- (NSString *)convolution:(JaiMilNode *)node transposed:(BOOL)transposed {
    NSArray<NSNumber *> *p = node.ints;
    JaiMilNode *weight = [self constantNode:node.ins[1].intValue];
    if (weight == nil || weight.shape.count != 4) {
        [self fail:@"a convolution whose kernel is not a constant"];
        return @"missing";
    }
    const BOOL channelsLast = !transposed && p[9].intValue != 0;
    const BOOL kernelLast = !transposed && p[10].intValue != 0;
    NSString *x = [self nameOf:node.ins[0].intValue];
    if (channelsLast) x = [self toChannelsFirst:x];
    NSArray *ws = weight.shape;
    const float *w = weight.data.bytes;
    NSString *kernel = nil;
    NSArray *kshape = ws;
    if (kernelLast) {
        long long kh = [ws[0] longLongValue], kw = [ws[1] longLongValue];
        long long ci = [ws[2] longLongValue], co = [ws[3] longLongValue];
        NSMutableData *moved = [NSMutableData dataWithLength:(NSUInteger)(kh * kw * ci * co * 4)];
        float *dst = moved.mutableBytes;
        for (long long a = 0; a < kh; a++)
            for (long long b = 0; b < kw; b++)
                for (long long c = 0; c < ci; c++)
                    for (long long o = 0; o < co; o++)
                        dst[((o * ci + c) * kh + a) * kw + b] = w[((a * kw + b) * ci + c) * co + o];
        kshape = @[ @(co), @(ci), @(kh), @(kw) ];
        kernel = [self tensor:dst count:(size_t)(kh * kw * ci * co) shape:kshape];
    } else {
        kernel = [self tensor:w count:(size_t)product(ws) shape:ws];
    }
    NSArray *outShape = channelsLast ? permuted(node.shape, @[ @0, @3, @1, @2 ]) : node.shape;
    long long channels = [outShape[1] longLongValue];
    NSMutableArray *inputs = [NSMutableArray arrayWithArray:@[
        @[ @"x", x ], @[ @"weight", kernel ],
        @[ @"strides", [self ints:@[ p[0], p[1] ] scalar:NO] ],
        @[ @"pad_type", [self text:@"custom"] ],
        @[ @"pad", [self ints:@[ p[2], p[3], p[4], p[5] ] scalar:NO] ],
        @[ @"dilations", [self ints:@[ p[6], p[7] ] scalar:NO] ],
        @[ @"groups", [self int1:p[8].longLongValue] ],
    ]];
    int biasId = node.ins[2].intValue;
    JaiMilNode *bias = biasId >= 0 ? [self constantNode:biasId] : nil;
    BOOL biasLater = biasId >= 0;
    if (bias != nil && (long long)(bias.data.length / 4) == channels) {
        [inputs addObject:@[ @"bias", [self tensor:bias.data.bytes count:(size_t)channels
                                              shape:@[ @(channels) ]] ]];
        biasLater = NO;
    }
    if (transposed) {
        [inputs addObject:@[ @"output_shape", [self ints:@[ p[11], p[12], p[13], p[14] ] scalar:NO] ]];
    }
    NSString *out = [self op:transposed ? @"conv_transpose" : @"conv" inputs:inputs shape:outShape];
    if (biasLater) {
        NSString *shift = [self nameOf:biasId];
        if ([self shapeOf:biasId].count == 1) {
            shift = [self op:@"reshape"
                      inputs:@[ @[ @"x", shift ], @[ @"shape", [self ints:@[ @1, @(channels), @1, @1 ] scalar:NO] ] ]
                       shape:@[ @1, @(channels), @1, @1 ]];
        } else if (channelsLast) {
            shift = [self toChannelsFirst:shift];
        }
        out = [self op:@"add" inputs:@[ @[ @"x", out ], @[ @"y", shift ] ] shape:outShape];
    }
    return channelsLast ? [self fromChannelsFirst:out] : out;
}

- (NSString *)pool:(JaiMilNode *)node {
    NSArray<NSNumber *> *p = node.ints;
    const BOOL channelsLast = p[10].intValue != 0;
    NSString *x = [self nameOf:node.ins[0].intValue];
    if (channelsLast) x = [self toChannelsFirst:x];
    NSArray *outShape = channelsLast ? permuted(node.shape, @[ @0, @3, @1, @2 ]) : node.shape;
    NSMutableArray *inputs = [NSMutableArray arrayWithArray:@[
        @[ @"x", x ], @[ @"kernel_sizes", [self ints:@[ p[0], p[1] ] scalar:NO] ],
        @[ @"strides", [self ints:@[ p[2], p[3] ] scalar:NO] ],
        @[ @"pad_type", [self text:@"custom"] ],
        @[ @"pad", [self ints:@[ p[4], p[5], p[6], p[7] ] scalar:NO] ],
        @[ @"ceil_mode", [self flag:p[8].intValue != 0] ],
    ]];
    if (node.sub != 0) {
        [inputs addObject:@[ @"exclude_padding_from_average", [self flag:p[9].intValue == 0] ]];
    }
    NSString *out = [self op:node.sub == 0 ? @"max_pool" : @"avg_pool" inputs:inputs shape:outShape];
    return channelsLast ? [self fromChannelsFirst:out] : out;
}

- (NSString *)linear:(NSString *)x weight:(const float *)w rows:(long long)k cols:(long long)n
          transposed:(BOOL)alreadyNK scale:(float)alpha bias:(NSString *)bias shape:(NSArray *)shape {
    NSMutableData *moved = [NSMutableData dataWithLength:(NSUInteger)(k * n * 4)];
    float *dst = moved.mutableBytes;
    for (long long i = 0; i < k; i++)
        for (long long j = 0; j < n; j++)
            dst[j * k + i] = alpha * (alreadyNK ? w[j * k + i] : w[i * n + j]);
    NSMutableArray *inputs = [NSMutableArray arrayWithArray:@[
        @[ @"x", x ], @[ @"weight", [self tensor:dst count:(size_t)(k * n) shape:@[ @(n), @(k) ]] ]
    ]];
    if (bias != nil) [inputs addObject:@[ @"bias", bias ]];
    return [self op:@"linear" inputs:inputs shape:shape];
}

- (NSString *)normalization:(JaiMilNode *)node {
    NSString *x = [self nameOf:node.ins[0].intValue];
    NSArray *xs = [self shapeOf:node.ins[0].intValue];
    NSUInteger rank = xs.count;
    NSMutableArray<NSNumber *> *axes = [NSMutableArray new];
    for (NSNumber *a in node.ints) [axes addObject:@(axisOf(a.longLongValue, rank))];
    float eps = node.floats[0].floatValue;
    int gammaId = node.ins[1].intValue, betaId = node.ins[2].intValue;
    JaiMilNode *gamma = gammaId >= 0 ? [self constantNode:gammaId] : nil;
    JaiMilNode *beta = betaId >= 0 ? [self constantNode:betaId] : nil;

    BOOL trailing = axes.count > 0;
    NSMutableArray *normal = [NSMutableArray new];
    for (NSUInteger i = 0; i < axes.count; i++) {
        if (axes[i].intValue != (int)(rank - axes.count + i)) trailing = NO;
    }
    if (trailing) {
        for (NSUInteger i = rank - axes.count; i < rank; i++) [normal addObject:xs[i]];
    }
    long long width = product(normal);
    BOOL fits = trailing && (gammaId < 0 || (gamma != nil && (long long)(gamma.data.length / 4) == width)) &&
                (betaId < 0 || (beta != nil && (long long)(beta.data.length / 4) == width));
    if (fits) {
        NSMutableArray *inputs = [NSMutableArray arrayWithArray:@[
            @[ @"x", x ], @[ @"axes", [self ints:axes scalar:NO] ], @[ @"epsilon", [self real:eps] ]
        ]];
        if (gamma != nil) [inputs addObject:@[ @"gamma", [self tensor:gamma.data.bytes count:(size_t)width shape:normal] ]];
        if (beta != nil) [inputs addObject:@[ @"beta", [self tensor:beta.data.bytes count:(size_t)width shape:normal] ]];
        return [self op:@"layer_norm" inputs:inputs shape:node.shape];
    }

    BOOL batchLike = rank == 4 && axes.count == 3 && [axes containsObject:@0] && [axes containsObject:@1] &&
                     [axes containsObject:@2];
    long long channels = rank == 4 ? [xs[3] longLongValue] : 0;
    NSString *first = batchLike ? self.channelsFirst[x] : nil;
    NSString *g = nil, *bta = nil;
    NSArray *reduced = nil;
    NSString *source = x;
    NSArray *workShape = xs;
    NSArray *over = axes;
    if (first != nil && (gammaId < 0 || gamma != nil) && (betaId < 0 || beta != nil)) {
        g = gamma != nil ? [self channelVector:gamma count:channels] : nil;
        bta = beta != nil ? [self channelVector:beta count:channels] : nil;
        if ((gamma == nil || g != nil) && (beta == nil || bta != nil)) {
            source = first;
            workShape = self.shapes[first];
            over = @[ @0, @2, @3 ];
        } else {
            g = nil;
            bta = nil;
        }
    }
    if (source == x) {
        g = gammaId >= 0 ? [self nameOf:gammaId] : nil;
        bta = betaId >= 0 ? [self nameOf:betaId] : nil;
    }
    NSMutableArray *kept = [workShape mutableCopy];
    for (NSNumber *a in over) kept[(NSUInteger)a.intValue] = @1;
    reduced = kept;
    NSString *mean = [self op:@"reduce_mean"
                       inputs:@[ @[ @"x", source ], @[ @"axes", [self ints:over scalar:NO] ],
                                 @[ @"keep_dims", [self flag:YES] ] ]
                        shape:reduced];
    NSString *centred = [self op:@"sub" inputs:@[ @[ @"x", source ], @[ @"y", mean ] ] shape:workShape];
    NSString *squared = [self op:@"mul" inputs:@[ @[ @"x", centred ], @[ @"y", centred ] ] shape:workShape];
    NSString *variance = [self op:@"reduce_mean"
                           inputs:@[ @[ @"x", squared ], @[ @"axes", [self ints:over scalar:NO] ],
                                     @[ @"keep_dims", [self flag:YES] ] ]
                            shape:reduced];
    NSString *scale = [self op:@"rsqrt" inputs:@[ @[ @"x", variance ], @[ @"epsilon", [self real:eps] ] ]
                         shape:reduced];
    NSString *out = [self op:@"mul" inputs:@[ @[ @"x", centred ], @[ @"y", scale ] ] shape:workShape];
    if (g != nil) out = [self op:@"mul" inputs:@[ @[ @"x", out ], @[ @"y", g ] ] shape:workShape];
    if (bta != nil) out = [self op:@"add" inputs:@[ @[ @"x", out ], @[ @"y", bta ] ] shape:workShape];
    if (source != x) return [self fromChannelsFirst:out];
    return out;
}

- (NSString *)emit:(int)id {
    JaiMilNode *node = [self node:id];
    NSArray *shape = node.shape;
    NSArray<NSNumber *> *ins = node.ins;
    switch (node.kind) {
        case MIL_CAST: return [self nameOf:ins[0].intValue];
        case MIL_UNARY: return [self unary:node.sub of:[self nameOf:ins[0].intValue] shape:shape];
        case MIL_CLAMP:
            return [self op:@"clip"
                     inputs:@[ @[ @"x", [self nameOf:ins[0].intValue] ],
                               @[ @"alpha", [self real:node.floats[0].floatValue] ],
                               @[ @"beta", [self real:node.floats[1].floatValue] ] ]
                      shape:shape];
        case MIL_LEAKY:
            return [self op:@"leaky_relu"
                     inputs:@[ @[ @"x", [self nameOf:ins[0].intValue] ],
                               @[ @"alpha", [self real:node.floats[0].floatValue] ] ]
                      shape:shape];
        case MIL_BINARY:
            return [self binary:node.sub left:[self nameOf:ins[0].intValue]
                          right:[self nameOf:ins[1].intValue] shape:shape];
        case MIL_SELECT: {
            NSString *p = [self nameOf:ins[0].intValue];
            return [self op:@"select"
                     inputs:@[ @[ @"cond", [self nonZero:p shape:self.shapes[p]] ],
                               @[ @"a", [self nameOf:ins[1].intValue] ],
                               @[ @"b", [self nameOf:ins[2].intValue] ] ]
                      shape:shape];
        }
        case MIL_CONV: return [self convolution:node transposed:NO];
        case MIL_CONVT: return [self convolution:node transposed:YES];
        case MIL_POOL: return [self pool:node];
        case MIL_CONCAT: {
            NSMutableArray *parts = [NSMutableArray new];
            for (NSNumber *in in ins) [parts addObject:[self nameOf:in.intValue]];
            return [self op:@"concat"
                     inputs:@[ @[ @"values", parts ],
                               @[ @"axis", [self int1:axisOf(node.ints[0].longLongValue, shape.count)] ],
                               @[ @"interleave", [self flag:NO] ] ]
                      shape:shape];
        }
        case MIL_RESHAPE:
            return [self op:@"reshape"
                     inputs:@[ @[ @"x", [self nameOf:ins[0].intValue] ],
                               @[ @"shape", [self ints:shape scalar:NO] ] ]
                      shape:shape];
        case MIL_TRANSPOSE:
            return [self transpose:[self nameOf:ins[0].intValue] perm:node.ints];
        case MIL_SLICE: {
            NSArray *xs = [self shapeOf:ins[0].intValue];
            NSUInteger rank = xs.count;
            if (node.ints.count != 3 * rank || shape.count != rank) {
                [self fail:@"a slice whose rank changed"];
                return @"missing";
            }
            NSMutableArray *from = [NSMutableArray new], *to = [NSMutableArray new], *by = [NSMutableArray new];
            for (NSUInteger i = 0; i < rank; i++) {
                long long dim = [xs[i] longLongValue];
                long long s = node.ints[i].longLongValue, e = node.ints[rank + i].longLongValue;
                long long step = node.ints[2 * rank + i].longLongValue;
                if (step <= 0) {
                    [self fail:@"a slice with a step that is not positive"];
                    return @"missing";
                }
                if (s < 0) s += dim;
                if (e < 0) e += dim;
                s = s < 0 ? 0 : (s > dim ? dim : s);
                e = e < 0 ? 0 : (e > dim ? dim : e);
                long long length = e > s ? (e - s + step - 1) / step : 0;
                if (length != [shape[i] longLongValue]) {
                    [self fail:@"a slice whose bounds do not give its recorded shape"];
                    return @"missing";
                }
                [from addObject:@(s)];
                [to addObject:@(e)];
                [by addObject:@(step)];
            }
            return [self op:@"slice_by_index"
                     inputs:@[ @[ @"x", [self nameOf:ins[0].intValue] ],
                               @[ @"begin", [self ints:from scalar:NO] ],
                               @[ @"end", [self ints:to scalar:NO] ],
                               @[ @"stride", [self ints:by scalar:NO] ] ]
                      shape:shape];
        }
        case MIL_PAD: {
            NSString *mode = node.sub == 0 ? @"constant" : node.sub == 1 ? @"reflect" : node.sub == 3 ? @"replicate" : nil;
            if (mode == nil) {
                [self fail:@"a symmetric pad"];
                return @"missing";
            }
            NSUInteger rank = node.ints.count / 2;
            NSMutableArray *widths = [NSMutableArray new];
            for (NSUInteger i = 0; i < rank; i++) {
                [widths addObject:node.ints[i]];
                [widths addObject:node.ints[rank + i]];
            }
            return [self op:@"pad"
                     inputs:@[ @[ @"x", [self nameOf:ins[0].intValue] ],
                               @[ @"pad", [self ints:widths scalar:NO] ], @[ @"mode", [self text:mode] ],
                               @[ @"constant_val", [self real:node.floats[0].floatValue] ] ]
                      shape:shape];
        }
        case MIL_ARGEXT: {
            NSArray *xs = [self shapeOf:ins[0].intValue];
            int axis = axisOf(node.ints[0].longLongValue, xs.count);
            if (self.dtype == DT_FP16 && [xs[(NSUInteger)axis] longLongValue] > 2048) {
                [self fail:@"an arg-extreme over more places than half precision can count"];
                return @"missing";
            }
            NSString *found = [self op:node.sub != 0 ? @"reduce_argmax" : @"reduce_argmin"
                                inputs:@[ @[ @"x", [self nameOf:ins[0].intValue] ], @[ @"axis", [self int1:axis] ],
                                          @[ @"keep_dims", [self flag:shape.count == xs.count] ] ]
                                 dtype:DT_INT32 shape:shape name:nil attrs:nil];
            return [self op:@"cast" inputs:@[ @[ @"x", found ], @[ @"dtype", [self text:self.dtype == DT_FP16 ? @"fp16" : @"fp32"] ] ]
                      shape:shape];
        }
        case MIL_SOFTMAX:
            return [self op:@"softmax"
                     inputs:@[ @[ @"x", [self nameOf:ins[0].intValue] ],
                               @[ @"axis", [self int1:axisOf(node.ints[0].longLongValue, shape.count)] ] ]
                      shape:shape];
        case MIL_RESIZE: {
            NSArray *xs = [self shapeOf:ins[0].intValue];
            if (xs.count != 4) {
                [self fail:@"a resize of something that is not a batch of images"];
                return @"missing";
            }
            long long h = node.ints[0].longLongValue, w = node.ints[1].longLongValue;
            BOOL center = node.ints[3].intValue != 0, corners = node.ints[4].intValue != 0;
            NSString *x = [self nameOf:ins[0].intValue];
            if (node.ints[5].intValue != 0) {
                NSString *mode = corners ? @"STRICT_ALIGN_CORNERS" : center ? @"UNALIGN_CORNERS" : @"DEFAULT";
                return [self op:@"resize_bilinear"
                         inputs:@[ @[ @"x", x ], @[ @"target_size_height", [self int1:h] ],
                                   @[ @"target_size_width", [self int1:w] ], @[ @"sampling_mode", [self text:mode] ] ]
                          shape:shape];
            }
            long long ih = [xs[2] longLongValue], iw = [xs[3] longLongValue];
            if (ih <= 0 || iw <= 0 || h % ih != 0 || w % iw != 0 || corners) {
                [self fail:@"a nearest resize that is not a whole-number enlargement"];
                return @"missing";
            }
            return [self op:@"upsample_nearest_neighbor"
                     inputs:@[ @[ @"x", x ], @[ @"scale_factor_height", [self int1:h / ih] ],
                               @[ @"scale_factor_width", [self int1:w / iw] ] ]
                      shape:shape];
        }
        case MIL_GATHER: {
            NSArray *xs = [self shapeOf:ins[0].intValue];
            int axis = axisOf(node.ints[0].longLongValue, xs.count);
            long long dim = [xs[(NSUInteger)axis] longLongValue];
            JaiMilNode *fixed = [self constantNode:ins[1].intValue];
            NSString *indices = nil;
            if (fixed != nil) {
                const float *v = fixed.data.bytes;
                NSUInteger n = fixed.data.length / 4;
                NSMutableData *packed = [NSMutableData new];
                for (NSUInteger i = 0; i < n; i++) {
                    long long at = (long long)v[i];
                    if (at < 0) at += dim;
                    pbVarint(packed, (uint64_t)at);
                }
                indices = [self constant:immediateValue(DT_INT32, fixed.shape, 2, packed) dtype:DT_INT32
                                   shape:fixed.shape];
            } else if (self.wide[ins[1]] != nil) {
                indices = [self op:@"cast"
                            inputs:@[ @[ @"x", self.wide[ins[1]] ], @[ @"dtype", [self text:@"int32"] ] ]
                             dtype:DT_INT32 shape:[self shapeOf:ins[1].intValue] name:nil attrs:nil];
            } else {
                if (self.dtype == DT_FP16 && dim > 2048) {
                    [self fail:@"a gather by computed indices past what half precision counts"];
                    return @"missing";
                }
                indices = [self op:@"cast"
                            inputs:@[ @[ @"x", [self nameOf:ins[1].intValue] ], @[ @"dtype", [self text:@"int32"] ] ]
                             dtype:DT_INT32 shape:[self shapeOf:ins[1].intValue] name:nil attrs:nil];
            }
            return [self op:@"gather"
                     inputs:@[ @[ @"x", [self nameOf:ins[0].intValue] ], @[ @"indices", indices ],
                               @[ @"axis", [self int1:axis] ] ]
                      shape:shape];
        }
        case MIL_MATMUL: {
            JaiMilNode *right = [self constantNode:ins[1].intValue];
            NSArray *ls = [self shapeOf:ins[0].intValue];
            if (right != nil && right.shape.count == 2 && ls.count >= 1) {
                return [self linear:[self nameOf:ins[0].intValue] weight:right.data.bytes
                               rows:[right.shape[0] longLongValue] cols:[right.shape[1] longLongValue]
                         transposed:NO scale:1.0f bias:nil shape:shape];
            }
            return [self op:@"matmul"
                     inputs:@[ @[ @"x", [self nameOf:ins[0].intValue] ], @[ @"y", [self nameOf:ins[1].intValue] ],
                               @[ @"transpose_x", [self flag:NO] ], @[ @"transpose_y", [self flag:NO] ] ]
                      shape:shape];
        }
        case MIL_REDUCE: {
            static NSString *const names[] = {@"reduce_sum", @"reduce_mean", @"reduce_max", @"reduce_min"};
            if (node.sub < 0 || node.sub > 3) {
                [self fail:@"a reduction of an unknown kind"];
                return @"missing";
            }
            NSArray *xs = [self shapeOf:ins[0].intValue];
            NSMutableArray *axes = [NSMutableArray new];
            for (NSNumber *a in node.ints) [axes addObject:@(axisOf(a.longLongValue, xs.count))];
            return [self op:names[node.sub]
                     inputs:@[ @[ @"x", [self nameOf:ins[0].intValue] ], @[ @"axes", [self ints:axes scalar:NO] ],
                               @[ @"keep_dims", [self flag:shape.count == xs.count] ] ]
                      shape:shape];
        }
        case MIL_LNORM: return [self normalization:node];
        case MIL_GEMM: {
            BOOL ta = node.ints[0].intValue != 0, tb = node.ints[1].intValue != 0;
            float alpha = node.floats[0].floatValue, beta = node.floats[1].floatValue;
            NSString *x = [self nameOf:ins[0].intValue];
            NSArray *ls = [self shapeOf:ins[0].intValue];
            if (ta) x = [self transpose:x perm:@[ @1, @0 ]];
            JaiMilNode *right = [self constantNode:ins[1].intValue];
            int cId = ins[2].intValue;
            long long n = [shape.lastObject longLongValue];
            NSString *out = nil;
            BOOL biasDone = cId < 0;
            if (right != nil && right.shape.count == 2) {
                NSString *bias = nil;
                JaiMilNode *c = cId >= 0 ? [self constantNode:cId] : nil;
                if (c != nil && (long long)(c.data.length / 4) == n) {
                    NSMutableData *scaled = [NSMutableData dataWithLength:(NSUInteger)(n * 4)];
                    float *dst = scaled.mutableBytes;
                    const float *src = c.data.bytes;
                    for (long long i = 0; i < n; i++) dst[i] = beta * src[i];
                    bias = [self tensor:dst count:(size_t)n shape:@[ @(n) ]];
                    biasDone = YES;
                }
                long long k = tb ? [right.shape[1] longLongValue] : [right.shape[0] longLongValue];
                out = [self linear:x weight:right.data.bytes rows:k cols:n transposed:tb scale:alpha
                              bias:bias shape:shape];
            } else {
                (void)ls;
                out = [self op:@"matmul"
                        inputs:@[ @[ @"x", x ], @[ @"y", [self nameOf:ins[1].intValue] ],
                                  @[ @"transpose_x", [self flag:NO] ], @[ @"transpose_y", [self flag:tb] ] ]
                         shape:shape];
                if (alpha != 1.0f)
                    out = [self op:@"mul" inputs:@[ @[ @"x", out ], @[ @"y", [self real:alpha] ] ] shape:shape];
            }
            if (!biasDone) {
                NSString *c = [self nameOf:cId];
                if (beta != 1.0f)
                    c = [self op:@"mul" inputs:@[ @[ @"x", c ], @[ @"y", [self real:beta] ] ] shape:[self shapeOf:cId]];
                out = [self op:@"add" inputs:@[ @[ @"x", out ], @[ @"y", c ] ] shape:shape];
            }
            return out;
        }
        default:
            [self fail:[NSString stringWithFormat:@"value %d comes from %@", id, kindName(node.kind)]];
            return @"missing";
    }
}

@end

static NSData *featureDescription(NSString *name, NSArray<NSNumber *> *shape) {
    NSMutableData *array = [NSMutableData new];
    NSMutableData *packed = [NSMutableData new];
    for (NSNumber *d in shape) pbVarint(packed, (uint64_t)d.longLongValue);
    pbLen(array, 1, packed);
    pbUInt(array, 2, 65568);
    NSMutableData *type = [NSMutableData new];
    pbLen(type, 5, array);
    NSMutableData *d = [NSMutableData new];
    pbStr(d, 1, name);
    pbLen(d, 3, type);
    return d;
}

static NSString *featureName(const char *side, NSUInteger index) {
    return [NSString stringWithFormat:@"%s%03lu", side, (unsigned long)index];
}

static bool serialize(JaiMilProgram *program, int half, NSData **modelOut, NSData **weightsOut,
                      NSString **trouble) {
    NSArray *nodes = (__bridge NSArray *)program->nodes;
    NSArray<NSNumber *> *inputs = (__bridge NSArray *)program->inputs;
    NSArray<NSNumber *> *outputs = (__bridge NSArray *)program->outputs;
    if (program->refusal != NULL) {
        *trouble = (__bridge NSString *)program->refusal;
        return false;
    }
    JaiMilWriter *w = [JaiMilWriter new];
    w.dtype = half ? DT_FP16 : DT_FP32;
    w.nodes = nodes;
    w.ops = [NSMutableArray new];
    w.blob = [NSMutableData dataWithLength:64];
    w.names = [NSMutableDictionary new];
    w.channelsFirst = [NSMutableDictionary new];
    w.shapes = [NSMutableDictionary new];
    w.wide = [NSMutableDictionary new];

    NSMutableData *function = [NSMutableData new];
    NSMutableData *description = [NSMutableData new];
    for (NSUInteger i = 0; i < inputs.count; i++) {
        int id = inputs[i].intValue;
        NSArray *shape = nodeAt(nodes, id).shape;
        NSString *name = featureName("in", i);
        pbLen(function, 1, namedValueType(name, DT_FP32, shape));
        pbLen(description, 1, featureDescription(name, shape));
        w.shapes[name] = shape;
        if (half) w.wide[@(id)] = name;
        w.names[@(id)] = half ? [w op:@"cast" inputs:@[ @[ @"x", name ], @[ @"dtype", [w text:@"fp16"] ] ] shape:shape]
                              : name;
    }

    NSMutableIndexSet *live = [NSMutableIndexSet new];
    NSMutableArray<NSNumber *> *work = [outputs mutableCopy];
    while (work.count > 0) {
        int id = work.lastObject.intValue;
        [work removeLastObject];
        if (id < 0 || [live containsIndex:(NSUInteger)id]) continue;
        [live addIndex:(NSUInteger)id];
        for (NSNumber *in in nodeAt(nodes, id).ins) [work addObject:in];
    }
    __block NSString *failed = nil;
    [live enumerateIndexesUsingBlock:^(NSUInteger index, BOOL *stop) {
        int id = (int)index;
        JaiMilNode *node = nodeAt(nodes, id);
        if (node == nil || node.kind == MIL_INPUT || node.kind == MIL_CONST) return;
        NSString *made = [w emit:id];
        if (w.trouble != nil) {
            failed = w.trouble;
            *stop = YES;
            return;
        }
        w.names[@(id)] = made;
        [w followChannelsFirst:id output:made];
    }];
    if (failed != nil) {
        *trouble = failed;
        return false;
    }

    NSMutableArray<NSString *> *finals = [NSMutableArray new];
    for (NSUInteger i = 0; i < outputs.count; i++) {
        int id = outputs[i].intValue;
        NSArray *shape = nodeAt(nodes, id).shape;
        NSString *source = [w nameOf:id];
        NSString *name = featureName("out", i);
        if (half) {
            [w op:@"cast" inputs:@[ @[ @"x", source ], @[ @"dtype", [w text:@"fp32"] ] ] dtype:DT_FP32
                shape:shape name:name attrs:nil];
        } else {
            [w op:@"identity" inputs:@[ @[ @"x", source ] ] dtype:DT_FP32 shape:shape name:name attrs:nil];
        }
        [finals addObject:name];
        pbLen(description, 10, featureDescription(name, shape));
    }
    if (w.trouble != nil) {
        *trouble = w.trouble;
        return false;
    }

    NSMutableSet<NSString *> *needed = [NSMutableSet setWithArray:finals];
    NSMutableArray<NSData *> *kept = [NSMutableArray new];
    for (NSDictionary *op in [w.ops reverseObjectEnumerator]) {
        if (![needed containsObject:op[@"name"]]) continue;
        [kept addObject:op[@"bytes"]];
        [needed addObjectsFromArray:op[@"reads"]];
    }

    NSMutableData *block = [NSMutableData new];
    for (NSString *name in finals) pbStr(block, 2, name);
    for (NSData *op in [kept reverseObjectEnumerator]) pbLen(block, 3, op);

    NSString *opset = @"CoreML6";
    pbStr(function, 2, opset);
    NSMutableData *specialization = [NSMutableData new];
    pbStr(specialization, 1, opset);
    pbLen(specialization, 2, block);
    pbLen(function, 3, specialization);

    NSMutableData *programMsg = [NSMutableData new];
    pbUInt(programMsg, 1, 1);
    NSMutableData *entry = [NSMutableData new];
    pbStr(entry, 1, @"main");
    pbLen(entry, 2, function);
    pbLen(programMsg, 2, entry);

    NSMutableData *model = [NSMutableData new];
    pbUInt(model, 1, 7);
    pbLen(model, 2, description);
    pbLen(model, 502, programMsg);

    uint32_t count = w.blobCount;
    uint32_t version = 2;
    [w.blob replaceBytesInRange:NSMakeRange(0, 4) withBytes:&count];
    [w.blob replaceBytesInRange:NSMakeRange(4, 4) withBytes:&version];
    *modelOut = model;
    *weightsOut = w.blob;
    return true;
}

static bool serializeSafely(JaiMilProgram *program, int half, NSData **modelOut,
                            NSData **weightsOut, NSString **trouble) {
    @try {
        return serialize(program, half, modelOut, weightsOut, trouble);
    } @catch (NSException *exception) {
        *trouble = [NSString stringWithFormat:@"the exporter stopped on %@: %@", exception.name,
                                              exception.reason ?: @""];
        return false;
    }
}

#define MIL_FORMAT_TAG "jaithon-mil-1"

static NSString *digestOf(NSData *model, NSData *weights) {
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    CC_SHA256_Update(&ctx, MIL_FORMAT_TAG, (CC_LONG)strlen(MIL_FORMAT_TAG));
    CC_SHA256_Update(&ctx, model.bytes, (CC_LONG)model.length);
    CC_SHA256_Update(&ctx, weights.bytes, (CC_LONG)weights.length);
    unsigned char sum[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(sum, &ctx);
    NSMutableString *hex = [NSMutableString new];
    for (int i = 0; i < 16; i++) [hex appendFormat:@"%02x", sum[i]];
    return hex;
}

static NSString *cacheDirectory(void) {
    const char *forced = getenv("JAITHON_COREML_CACHE");
    if (forced != NULL && forced[0] != '\0') return [NSString stringWithUTF8String:forced];
    return [NSHomeDirectory() stringByAppendingPathComponent:@".cache/jaithon/coreml"];
}

static void say(char *buf, size_t size, NSString *text) {
    if (buf != NULL && size > 0) snprintf(buf, size, "%s", text != nil ? text.UTF8String : "");
}

bool jaiMilDigest(JaiMilProgram *program, int half, char *out, size_t size, char *errBuf,
                  size_t errSize) {
    say(errBuf, errSize, @"");
    if (program == NULL) return false;
    @autoreleasepool {
        NSData *model = nil, *weights = nil;
        NSString *trouble = nil;
        if (!serializeSafely(program, half, &model, &weights, &trouble)) {
            say(errBuf, errSize, trouble);
            return false;
        }
        say(out, size, digestOf(model, weights));
        return true;
    }
}

static int compiled = 0;

int jaiMilCompileCount(void) { return compiled; }

static double cacheLimitBytes(void) {
    const char *text = getenv("JAITHON_COREML_CACHE_MB");
    double mb = text != NULL && text[0] != '\0' ? atof(text) : 2048.0;
    return mb < 0.0 ? 0.0 : mb * 1024.0 * 1024.0;
}

static unsigned long long treeBytes(NSFileManager *files, NSString *path) {
    unsigned long long total = 0;
    NSDirectoryEnumerator *walk = [files enumeratorAtPath:path];
    for (NSString *inner in walk) {
        NSDictionary *attrs = walk.fileAttributes;
        if ([attrs[NSFileType] isEqual:NSFileTypeRegular]) total += [attrs[NSFileSize] unsignedLongLongValue];
        (void)inner;
    }
    return total;
}

static void touchEntry(NSString *path) {
    [[NSFileManager defaultManager] setAttributes:@{NSFileModificationDate : [NSDate date]} ofItemAtPath:path
                                            error:nil];
}

static int pruneCache(NSString *keep) {
    @autoreleasepool {
        NSFileManager *files = [NSFileManager defaultManager];
        NSString *dir = cacheDirectory();
        NSArray<NSString *> *names = [files contentsOfDirectoryAtPath:dir error:nil];
        NSMutableArray<NSDictionary *> *entries = [NSMutableArray new];
        double total = 0.0;
        NSDate *stale = [NSDate dateWithTimeIntervalSinceNow:-3600.0];
        int removed = 0;
        for (NSString *name in names) {
            NSString *path = [dir stringByAppendingPathComponent:name];
            NSDate *used = [files attributesOfItemAtPath:path error:nil][NSFileModificationDate];
            if (used == nil) continue;
            BOOL partial = [name hasSuffix:@".mlpackage"] || [name hasSuffix:@".staged"];
            if (partial && [used compare:stale] == NSOrderedAscending) {
                if ([files removeItemAtPath:path error:nil]) removed += 1;
                continue;
            }
            if (![name hasSuffix:@".mlmodelc"]) continue;
            double bytes = (double)treeBytes(files, path);
            total += bytes;
            if (keep != nil && [path isEqualToString:keep]) continue;
            [entries addObject:@{@"path" : path, @"used" : used, @"bytes" : @(bytes)}];
        }
        double limit = cacheLimitBytes();
        if (total <= limit) return removed;
        [entries sortUsingComparator:^NSComparisonResult(NSDictionary *a, NSDictionary *b) {
            return [a[@"used"] compare:b[@"used"]];
        }];
        for (NSDictionary *entry in entries) {
            if (total <= limit) break;
            if ([files removeItemAtPath:entry[@"path"] error:nil]) {
                total -= [entry[@"bytes"] doubleValue];
                removed += 1;
            }
        }
        return removed;
    }
}

int jaiMilCachePruneNow(void) { return pruneCache(nil); }

static NSString *manifest(void) {
    NSString *spec = [[NSUUID UUID] UUIDString];
    NSString *weights = [[NSUUID UUID] UUIDString];
    return [NSString stringWithFormat:
        @"{\n    \"fileFormatVersion\": \"1.0.0\",\n    \"itemInfoEntries\": {\n"
         "        \"%@\": {\n            \"author\": \"com.apple.CoreML\",\n"
         "            \"description\": \"CoreML Model Specification\",\n"
         "            \"name\": \"model.mlmodel\",\n            \"path\": \"com.apple.CoreML/model.mlmodel\"\n        },\n"
         "        \"%@\": {\n            \"author\": \"com.apple.CoreML\",\n"
         "            \"description\": \"CoreML Model Weights\",\n"
         "            \"name\": \"weights\",\n            \"path\": \"com.apple.CoreML/weights\"\n        }\n"
         "    },\n    \"rootModelIdentifier\": \"%@\"\n}\n",
        spec, weights, spec];
}

bool jaiMilCompile(JaiMilProgram *program, int half, char *pathOut, size_t pathSize, char *errBuf,
                   size_t errSize) {
    say(errBuf, errSize, @"");
    say(pathOut, pathSize, @"");
    if (program == NULL) return false;
    @autoreleasepool {
        NSData *model = nil, *weights = nil;
        NSString *trouble = nil;
        if (!serializeSafely(program, half, &model, &weights, &trouble)) {
            say(errBuf, errSize, trouble);
            return false;
        }
        NSString *digest = digestOf(model, weights);
        NSFileManager *files = [NSFileManager defaultManager];
        NSString *dir = cacheDirectory();
        NSError *error = nil;
        if (![files createDirectoryAtPath:dir withIntermediateDirectories:YES attributes:nil error:&error]) {
            say(errBuf, errSize, error.localizedDescription);
            return false;
        }
        NSString *final = [dir stringByAppendingPathComponent:[digest stringByAppendingString:@".mlmodelc"]];
        NSString *marker = [final stringByAppendingPathComponent:@"coremldata.bin"];
        if ([files fileExistsAtPath:marker]) {
            touchEntry(final);
            say(pathOut, pathSize, final);
            return true;
        }
        NSString *package = [dir stringByAppendingPathComponent:
            [NSString stringWithFormat:@"%@.%d.mlpackage", digest, (int)getpid()]];
        NSString *data = [package stringByAppendingPathComponent:@"Data/com.apple.CoreML"];
        NSString *weightDir = [data stringByAppendingPathComponent:@"weights"];
        [files removeItemAtPath:package error:nil];
        BOOL wrote = [files createDirectoryAtPath:weightDir withIntermediateDirectories:YES attributes:nil error:&error] &&
                     [model writeToFile:[data stringByAppendingPathComponent:@"model.mlmodel"] options:0 error:&error] &&
                     [weights writeToFile:[weightDir stringByAppendingPathComponent:@"weight.bin"] options:0 error:&error] &&
                     [manifest() writeToFile:[package stringByAppendingPathComponent:@"Manifest.json"] atomically:NO
                                    encoding:NSUTF8StringEncoding error:&error];
        if (!wrote) {
            [files removeItemAtPath:package error:nil];
            say(errBuf, errSize, error.localizedDescription);
            return false;
        }
        NSURL *made = nil;
        @try {
            made = [MLModel compileModelAtURL:[NSURL fileURLWithPath:package] error:&error];
        } @catch (NSException *exception) {
            made = nil;
            error = [NSError errorWithDomain:@"jaithon.coreml" code:1
                                    userInfo:@{NSLocalizedDescriptionKey : exception.reason ?: exception.name}];
        }
        [files removeItemAtPath:package error:nil];
        if (made == nil) {
            say(errBuf, errSize, error != nil ? error.localizedDescription : @"Core ML would not compile the program");
            return false;
        }
        NSString *staged = [dir stringByAppendingPathComponent:
            [NSString stringWithFormat:@"%@.%d.staged", digest, (int)getpid()]];
        [files removeItemAtPath:staged error:nil];
        if (![files moveItemAtPath:made.path toPath:staged error:&error]) {
            say(errBuf, errSize, error.localizedDescription);
            return false;
        }
        if (rename(staged.fileSystemRepresentation, final.fileSystemRepresentation) != 0) {
            [files removeItemAtPath:staged error:nil];
            if (![files fileExistsAtPath:marker]) {
                say(errBuf, errSize, @"the compiled program could not be put in the cache");
                return false;
            }
        }
        compiled += 1;
        touchEntry(final);
        pruneCache(final);
        say(pathOut, pathSize, final);
        return true;
    }
}

bool jaiCoreMLDevices(const char *path, int units, double *out, char *errBuf, size_t errSize) {
    say(errBuf, errSize, @"");
    if (path == NULL || out == NULL || units < 0 || units > 3) return false;
    for (int i = 0; i < 6; i++) out[i] = 0.0;
    if (@available(macOS 14.4, *)) {
        @autoreleasepool {
            MLModelConfiguration *configuration = [MLModelConfiguration new];
            configuration.computeUnits = (MLComputeUnits)units;
            dispatch_semaphore_t done = dispatch_semaphore_create(0);
            __block MLComputePlan *found = nil;
            __block NSError *failure = nil;
            [MLComputePlan loadContentsOfURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:path]]
                               configuration:configuration
                           completionHandler:^(MLComputePlan *plan, NSError *error) {
                               found = plan;
                               failure = error;
                               dispatch_semaphore_signal(done);
                           }];
            dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
            if (found == nil) {
                say(errBuf, errSize, failure != nil ? failure.localizedDescription : @"no compute plan");
                return false;
            }
            MLModelStructureProgramFunction *main = found.modelStructure.program.functions[@"main"];
            for (MLModelStructureProgramOperation *op in main.block.operations) {
                if ([op.operatorName isEqualToString:@"const"]) continue;
                MLComputePlanDeviceUsage *usage = [found computeDeviceUsageForMLProgramOperation:op];
                id device = usage.preferredComputeDevice;
                int slot = [device isKindOfClass:[MLNeuralEngineComputeDevice class]] ? 2
                           : [device isKindOfClass:[MLGPUComputeDevice class]]       ? 1
                                                                                      : 0;
                out[slot] += 1.0;
                out[3 + slot] += [found estimatedCostOfMLProgramOperation:op].weight;
            }
            return true;
        }
    }
    say(errBuf, errSize, @"compute plans need macOS 14.4");
    return false;
}
