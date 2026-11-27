// coreml_mil.h: what graphbuild.m tells the Core ML exporter about each operation it records.

#ifndef JAI_NATIVE_COREML_MIL_H
#define JAI_NATIVE_COREML_MIL_H

#import <Foundation/Foundation.h>

#include "native/apple/graphbuild.h"

enum {
    MIL_UNSUPPORTED = 0,
    MIL_INPUT,
    MIL_CONST,
    MIL_CAST,
    MIL_UNARY,
    MIL_CLAMP,
    MIL_LEAKY,
    MIL_BINARY,
    MIL_SELECT,
    MIL_CONV,
    MIL_CONVT,
    MIL_POOL,
    MIL_CONCAT,
    MIL_RESHAPE,
    MIL_TRANSPOSE,
    MIL_SLICE,
    MIL_PAD,
    MIL_ARGEXT,
    MIL_SOFTMAX,
    MIL_RESIZE,
    MIL_GATHER,
    MIL_MATMUL,
    MIL_REDUCE,
    MIL_LNORM,
    MIL_GEMM,
};

void jaiMilPending(JaiGraphBuilder *b, int kind, int sub, const int *ins, int nIns,
                   const int64_t *ints, int nInts, const float *floats, int nFloats, NSData *data);
void jaiMilRecorded(JaiGraphBuilder *b, int id, MPSGraphTensor *tensor);
void jaiMilForget(JaiGraphBuilder *b);

static inline void milPending32(JaiGraphBuilder *b, int kind, int sub, const int *ins, int nIns,
                                const int32_t *ints, int nInts, const float *floats, int nFloats) {
    int64_t wide[64];
    int n = nInts < 64 ? nInts : 64;
    for (int i = 0; i < n; i++) wide[i] = ints[i];
    jaiMilPending(b, nInts <= 64 ? kind : MIL_UNSUPPORTED, sub, ins, nIns, wide, n, floats,
                  nFloats, nil);
}

#endif
