/* jit_codegen_internal.h -- frames, branches, deopt sites and constants, the compile driver,
 * decline reporting, map kernels and the entry paths. */
#ifndef JAI_VM_JIT_CODEGEN_INTERNAL_H
#define JAI_VM_JIT_CODEGEN_INTERNAL_H

#include "vm/jit/jit_model_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

/* Defined in jit_frame.c. */
void emitConst64(Emit *e, unsigned rd, int64_t value);
bool jitLitPoolOn(void);
void emitConstCmp(Emit *e, unsigned rd, int64_t value);
void emitChainHeadAddr(Emit *e, unsigned rd);
/* Lays out the constants emitConst64 pooled, after everything else, and
 * points each load at its constant. False if the code buffer filled. */
bool emitLiteralPool(Emit *e);
void emitSaveRestore(Emit *e, bool save);
void emitFrameEnter(Emit *e);
void emitFpSaveRestore(Emit *e, bool save);
void emitEpilogue(Emit *e, unsigned bailed);
void emitEpilogueKeepX1(Emit *e);
bool jitSplitStress(void);
bool jitBorrowGuardsOn(void);
unsigned deoptFpSource(const Emit *e, unsigned k, unsigned valueIdx);
unsigned jitJoinMode(void);
void branchTo(Emit *e, uint32_t targetOffset, bool conditional,
                     unsigned cond);
void branchToDepth(Emit *e, uint32_t targetOffset, unsigned cond,
                          int64_t depthOverride);
bool jitModuleCalls(void);
bool jitClassCalls(void);
bool jitModuleNativeCalls(void);
bool jitNullableFbOn(void);
bool jitMaybeObjStackOn(void);
bool jitMaybeObjOn(void);
bool jitMatchArm(void);
bool jitKeepRetryNeeds(void);
bool jitDynamicReturn(void);
bool jitStaticMethodOn(void);
bool jitPairListOn(void);
bool modelAgreesWithChunk(const Emit *e, uint32_t off);
bool deoptRecordAt(Emit *e, uint32_t ip, bool lastFromDesc,
                          unsigned *out);
void branchOnDeoptAt(Emit *e, unsigned cond, uint32_t ip,
                            bool lastFromDesc);
void branchOnDeopt(Emit *e, unsigned cond);
void branchOnDeoptInstStart(Emit *e, unsigned cond);
void nanToDeopt(Emit *e);
bool isOrdering(uint8_t op);
bool stringOperand(const Emit *e, unsigned at);
bool oneBytePair(const Emit *e, unsigned a, unsigned b);
void emitOneByteString(Emit *e, unsigned at, unsigned reg, unsigned dst);
bool jitStrCmpOn(void);
bool jitStrCmpEqOn(void);
bool jitConstAscii(void);
bool jitOneByteLocalK(void);
bool preferLeafEquality(const Emit *e, unsigned da, unsigned db);
void emitStringOrder(Emit *e);
bool emitProtectedThrew(Emit *e, unsigned skipCond, uint32_t callOff);
int deoptRecordNow(Emit *e);
bool jitDeoptStressOn(void);

/* Defined in jit_compile.c. */
uint8_t *arenaEmit(JaiCodeArena *arena, const uint32_t *code,
                          unsigned count);
bool compileFuncOnce(ObjClosure *closure, Value *slotBase,
                     const bool *dynamic, bool *needDynamic,
                     const bool *nullable, bool *needNullable,
                     bool noInline);
bool eligible(ObjFunction *fn);

/* Defined in jit_why.c. */
const char *declineReason(Emit *e);
const char *unarmedDetail(const ObjFunction *fn, uint8_t op,
                                 uint32_t at);
bool jitChainOn(void);
void reportChain(const Emit *proto, Emit *first, ObjClosure *closure,
                        ObjFunction *fn);
bool jitCollectClashes(void);
bool subWhy(Emit *e, const char *fmt, ...);
const char *kindClash(Emit *e, unsigned slot);

/* Defined in jit_early_return.c. */
bool emitEarlyReturnArm(Emit *e, const Emit *body, ObjFunction *fn,
                        unsigned realArgs);

/* Defined in jit_map_kernel.c. */
/* What a map kernel loops over: `src` and `dst` are the two lists' element
 * arrays, both eight bytes wide, and the kernel runs `i` up to `n` in a
 * register, writing it back here before each element so that every way out
 * leaves it naming the element it stopped on. One run at a time -- the VM runs one
 * Jaithon thread, and a kernel calls nothing. */
typedef struct {
    const void *src;
    void       *dst;
    int64_t     i;
    int64_t     n;
    /* A filter kernel's count of elements kept, in a register as `i` is and
     * written back beside it. */
    int64_t     j;
} JitMapRun;
extern JitMapRun gJitMapRun;
void emitMapKernelNext(Emit *e, SlotKind k);
extern bool    gMapKernel;
extern uint8_t gMapKernelKind;
extern uint8_t *gMapKernelEntry;

/* Defined in jit_entry.c. */
/* Parameters of `fn` the whole-function tier should bind unpinned -- an
 * instance of no class in particular -- because its pinned form kept
 * declining calls that passed another class there (jit_entry.c). Bit i is
 * slot i. */
uint32_t jitPolyParamMask(const ObjFunction *fn);
JAI_NOINLINE bool callFn1Rerun(Value *base, Value *out);

#endif /* __aarch64__ || __arm64__ */

#endif /* JAI_VM_JIT_CODEGEN_INTERNAL_H */
