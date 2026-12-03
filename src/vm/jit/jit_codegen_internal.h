// Internal declarations for the arm64 JIT code generator: frames, branches, deopt sites, the compile driver and entry paths.
#ifndef JAI_VM_JIT_CODEGEN_INTERNAL_H
#define JAI_VM_JIT_CODEGEN_INTERNAL_H

#include "vm/jit/jit_model_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

void emitConst64(Emit *e, unsigned rd, int64_t value);
void emitGCBarrier(Emit *e, unsigned rBase, unsigned off, unsigned rFlag);
bool jitLitPoolOn(void);
void emitConstCmp(Emit *e, unsigned rd, int64_t value);
void emitChainHeadAddr(Emit *e, unsigned rd);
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
bool deoptResumeIp(Emit *e, uint32_t *ip);
void jitRepinRoot(const ObjFunction *fn);
bool jitRepinNoteDeopt(const ObjFunction *fn, int64_t ip);
bool repinInstanceAt(Emit *e, unsigned idx, ObjClass *cls);
ObjClass *exemplarClassAt(const Emit *e, unsigned idx);
bool guardInstanceClasses(Emit *e, unsigned idx, ObjClass *const *want,
                          unsigned n, bool takesNull);
bool jitDeoptStressOn(void);

uint8_t *arenaEmit(JaiCodeArena *arena, const uint32_t *code,
                          unsigned count);
bool compileFuncOnce(ObjClosure *closure, Value *slotBase,
                     const bool *dynamic, bool *needDynamic,
                     const bool *nullable, bool *needNullable,
                     bool noInline);
bool eligible(ObjFunction *fn);

const char *declineReason(Emit *e);
const char *unarmedDetail(const ObjFunction *fn, uint8_t op,
                                 uint32_t at);
bool jitChainOn(void);
void reportChain(const Emit *proto, Emit *first, ObjClosure *closure,
                        ObjFunction *fn);
bool jitCollectClashes(void);
bool subWhy(Emit *e, const char *fmt, ...);
const char *kindClash(Emit *e, unsigned slot);

bool emitEarlyReturnArm(Emit *e, const Emit *body, ObjFunction *fn,
                        unsigned realArgs);

typedef struct {
    const void *src;
    void       *dst;
    int64_t     i;
    int64_t     n;
    int64_t     j;
} JitMapRun;
extern _Thread_local JitMapRun gJitMapRun;
void emitMapKernelNext(Emit *e, SlotKind k);
extern _Thread_local bool    gMapKernel;
extern _Thread_local uint8_t gMapKernelKind;
extern _Thread_local uint8_t *gMapKernelEntry;

uint32_t jitPolyParamMask(const ObjFunction *fn);
JAI_NOINLINE bool callFn1Rerun(Value *base, Value *out);

#endif

#endif
