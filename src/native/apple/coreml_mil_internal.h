// coreml_mil_internal.h: the recorded node and program types the exporter and the MIL writer share.

#ifndef JAI_NATIVE_COREML_MIL_INTERNAL_H
#define JAI_NATIVE_COREML_MIL_INTERNAL_H

#import <Foundation/Foundation.h>

#include "native/native.h"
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

struct JaiMilProgram {
    void *nodes;
    void *inputs;
    void *outputs;
    void *refusal;
};

static inline NSString *kindName(int kind) {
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

static inline JaiMilNode *nodeAt(NSArray *nodes, int at) {
    if (at < 0 || (NSUInteger)at >= nodes.count) return nil;
    NSObject *found = nodes[(NSUInteger)at];
    return [found isKindOfClass:[JaiMilNode class]] ? (JaiMilNode *)found : nil;
}

bool jaiMilSerialize(JaiMilProgram *program, int half, NSData **modelOut, NSData **weightsOut,
                     NSString **trouble);

#endif
