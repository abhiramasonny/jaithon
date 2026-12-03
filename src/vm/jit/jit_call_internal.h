// Internal declarations shared by the jit_call_*.c emitters.
#ifndef JAI_VM_JIT_CALL_INTERNAL_H
#define JAI_VM_JIT_CALL_INTERNAL_H

#include "vm/jit/jit_field_read.h"
#include "vm/jit/jit_hoist_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

unsigned jitShapeLimit(void);
bool jitSimpleInitClass(ObjClass *cls, unsigned argc);
bool jitGlobalEnum(void);
bool jitOsrGlobalSoft(void);
bool jitDeclaredFieldKindEnabled(void);
bool isClassCallee(const Emit *e, unsigned argc);
bool concatOperands(const Emit *e, Value *sample);
bool emitStringConcat(Emit *e, Value sample);
bool nullLiteralPair(const Emit *e, uint8_t op, SlotKind ka, SlotKind kb);
DiscardKind discardedAfter(const uint8_t *code, int at, int count);
bool emitFusedReturnNull(Emit *e, ObjFunction *fn);
bool jitStrIter(void);
bool jitIterStorage(void);
bool jitStringHead(void);
bool jitCompAcc(void);
bool jitBuiltinClass(void);
bool jitInvokeSoftRecv(void);
bool jitInvokeSoftCold(void);
bool pushLocalAsValue(Emit *e, unsigned slot);
bool jitConcatLocals(void);
bool emitFieldRead(Emit *e, const JaiJitFieldRead *fr, Value nativeVal,
                          unsigned ridx, unsigned argc, uint32_t afterIp);
bool emitCallOut(Emit *e, unsigned argc);
typedef enum { JIT_ARM_REFUSED = 0, JIT_ARM_OK = 1, JIT_ARM_UNARMED = 2 }
    JitArmResult;
bool jitSimpleInitSlots(ObjClass *cls, unsigned argc, uint16_t *slots);

void jitNoCollectRecord(const uint8_t *code, bool noCollect);
void jitNoCollectRelease(void);
void jitMapKernelsRelease(void);
void jitBranchTargetsRelease(void);
bool jitCallSkipsRoots(const Emit *e, const ObjFunction *cfn, bool hasSelfSlow);
bool emitRootFill(Emit *e, unsigned d, unsigned *nrootsOut);
void emitChainLink(Emit *e, unsigned nroots);
void emitChainUnlink(Emit *e);
bool emitDescriptorStatus(Emit *e, Value calleeVal, unsigned first,
                                 unsigned nargs, void *helper, bool ownStatus,
                                 int calleeReg);
bool emitDescriptor(Emit *e, Value calleeVal, unsigned first,
                           unsigned nargs, void *helper);
bool emitDescriptorFull(Emit *e, Value calleeVal, unsigned first,
                        unsigned nargs, void *helper, bool ownStatus,
                        int calleeReg, bool noRoots, uint32_t protOff,
                        bool protThrow);
bool emitDescriptorAt(Emit *e, Value calleeVal, unsigned first,
                             unsigned nargs, void *helper, uint32_t callOff,
                             bool protThrow);

bool finishDropsAnArgument(const ObjFunction *cfn, unsigned nargs);
bool directCallArgsMatch(Emit *e, const ObjFunction *cfn,
                                unsigned firstIdx, unsigned argc);
void emitMaybeInstResult(Emit *e, unsigned dst, unsigned rat,
                                uint32_t rshape, uint32_t deoptIp);
void emitMaybeObjResult(Emit *e, unsigned dst, unsigned rat,
                        uint32_t deoptIp);
bool emitCallOutResult(Emit *e, SlotKind rk, uint32_t rshape,
                       ObjClass *rcls, uint32_t after, uint8_t robj);
bool jitAnyGuard(void);
bool jitReturnKnownOn(void);
bool jitFdivGuard(void);
bool emitDirectCall(Emit *e, ObjFunction *caller, ObjFunction *cfn,
                           Value calleeVal, int calleeReg, unsigned cidx,
                           unsigned argc, uint32_t callOff, uint32_t after,
                           bool method);

bool jitSoftField(void);
bool jitSoftAnyField(void);
bool jitMembership(void);
bool jitTuple(void);
bool jitNegate(void);
bool jitWrapArith(void);
bool jitListResult(void);
int emitNativeResultCall(Emit *e, Value cv, const char *nm,
                                unsigned argc, uint32_t afterIp);

bool emitGlobalCall(Emit *e, ObjFunction *caller, unsigned argc,
                           uint32_t callOff, uint32_t after);
bool emitModuleCall(Emit *e, ObjModule *m, Value calleeVal,
                           unsigned ridx, unsigned argc, uint32_t after);
bool primInvokePairFits(const Emit *e, const Chunk *chunk, uint32_t off);
bool emitModuleNativeCall(Emit *e, const Chunk *chunk, ObjModule *m,
                          Value calleeVal, unsigned ridx, unsigned argc,
                          uint32_t after);
bool emitClassCall(Emit *e, ObjClass *klass, JaiEntry *slot,
                          Value calleeVal, unsigned ridx, unsigned argc,
                          uint32_t after);

bool jitPicEnabled(void);
bool emitInvokePic1(Emit *e, ObjFunction *fn, unsigned ridx,
                           unsigned argc, uint32_t callOff, uint32_t after,
                           int siteCache, bool havePrediction, SlotKind rkind,
                           int *toEnd);

void emitSelfSlowStubs(Emit *e, ObjClosure *closure);
void emitGrowStubs(Emit *e);

extern _Thread_local bool gInlineFailed;
static inline unsigned jitFrameWindow(const ObjFunction *fn) {
    unsigned declared = 1u + (unsigned)fn->arity;
    if (fn->flags & FN_VARIADIC) declared++;
    if (fn->flags & FN_KWREST) declared++;
    unsigned w = (unsigned)fn->maxSlots;
    return w > declared ? w : declared;
}
bool inlineMethodCall(Emit *e, ObjFunction *caller, ObjClosure *method,
                      unsigned argc, uint32_t callOff);
bool inlineGlobalCall(Emit *e, ObjFunction *caller, ObjClosure *callee,
                             unsigned argc, uint32_t callOff, int calleeReg);
bool inlineMethod(Emit *e, ObjClosure *closure, uint32_t nameIdx,
                         unsigned argc, int callOff);

enum { JIT_LOOP_REFUSED_MAX = 4 };
extern _Thread_local bool gLoopInlineFailed;
extern _Thread_local const ObjFunction *gLoopInlineRefused[JIT_LOOP_REFUSED_MAX];
extern _Thread_local unsigned gLoopInlineRefusedCount;
void jitLoopInlineSeedRefusals(const ObjFunction *fn);
bool jitLoopInlineNoteDeopt(const ObjFunction *fn, int64_t ip);
bool inlineLoopReturn(Emit *e, bool last);
bool inlineLoopCall(Emit *e, ObjFunction *caller, ObjClosure *callee,
                    unsigned argc, uint32_t callOff, bool method);

#endif /* __aarch64__ || __arm64__ */

#endif /* JAI_VM_JIT_CALL_INTERNAL_H */
