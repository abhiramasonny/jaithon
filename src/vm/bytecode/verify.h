// Interface of the bytecode verifier: chunk checks, stack depth table and control-flow graph.

#ifndef JAI_VM_VERIFY_H
#define JAI_VM_VERIFY_H

#include "vm/object/object.h"

bool jaiVerifyChunk(const ObjFunction *fn, char *errBuf, size_t errBufSize);

bool jaiChunkStackDepths(const ObjFunction *fn, int *out);

int jaiOpBranchOperandAt(uint8_t op);

bool jaiOpFallsThrough(uint8_t op);

int jaiOpSlotOperands(uint8_t op, int *out);


typedef struct {
    uint32_t start, end;
    uint32_t succ[2];
    uint8_t  nsucc;
    uint32_t predFirst, predCount;
    uint32_t rpoIndex;
} JaiBlock;

#define JAI_BLOCK_UNREACHED UINT32_MAX

typedef struct {
    JaiBlock *blocks;
    uint32_t  blockCount;
    uint32_t *preds;
    uint32_t  predCount;
    uint32_t *rpo;
    uint32_t  rpoCount;
    uint32_t  rpoCapacity;
    uint32_t *blockAt;
    uint32_t  codeCount;
} JaiChunkCfg;

JaiChunkCfg *jaiChunkCfg(const ObjFunction *fn);

void jaiChunkCfgFree(JaiChunkCfg *cfg);

#endif
