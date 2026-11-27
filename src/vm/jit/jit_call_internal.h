/* jit_call_internal.h -- call descriptors, direct, native and polymorphic calls, and inlining. */
#ifndef JAI_VM_JIT_CALL_INTERNAL_H
#define JAI_VM_JIT_CALL_INTERNAL_H

#include "vm/jit/jit_field_read.h"
#include "vm/jit/jit_hoist_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

/* Defined in jit_call.c. */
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
/* An arm's three outcomes. REFUSED is zero and OK is one so that an arm body's
 * own `return false` and `return subWhy(...)` still mean "declined". */
typedef enum { JIT_ARM_REFUSED = 0, JIT_ARM_OK = 1, JIT_ARM_UNARMED = 2 }
    JitArmResult;
bool jitSimpleInitSlots(ObjClass *cls, unsigned argc, uint16_t *slots);

/* Defined in jit_call_desc.c. */
void jitNoCollectRecord(const uint8_t *code, bool noCollect);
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
/* Like emitDescriptor, but a raise unwinds to the in-function handler at
 * `callOff` when `protThrow` (an OSR loop inside a `try`); see
 * emitProtectedThrew. */
bool emitDescriptorAt(Emit *e, Value calleeVal, unsigned first,
                             unsigned nargs, void *helper, uint32_t callOff,
                             bool protThrow);

/* Defined in jit_call_direct.c. */
bool finishDropsAnArgument(const ObjFunction *cfn, unsigned nargs);
bool directCallArgsMatch(Emit *e, const ObjFunction *cfn,
                                unsigned firstIdx, unsigned argc);
void emitMaybeInstResult(Emit *e, unsigned dst, unsigned rat,
                                uint32_t rshape, uint32_t deoptIp);
bool jitAnyGuard(void);
bool jitReturnKnownOn(void);
/* The float divide-by-zero guard in emitAddSubDiv. ON by default -- it is a
 * correctness fix, not an optimisation. JAITHON_JIT_FDIV_GUARD=0 exists only so
 * its cost (one fcmp and one not-taken branch per compiled float division) can
 * be A/B'd inside one binary, which is the only honest way to price it. */
bool jitFdivGuard(void);
bool emitDirectCall(Emit *e, ObjFunction *caller, ObjFunction *cfn,
                           Value calleeVal, int calleeReg, unsigned cidx,
                           unsigned argc, uint32_t callOff, uint32_t after,
                           bool method);

/* Defined in jit_call_native.c. */
bool jitSoftField(void);
bool jitSoftAnyField(void);
bool jitMembership(void);
bool jitTuple(void);
bool jitNegate(void);
bool jitWrapArith(void);
bool jitListResult(void);
int emitNativeResultCall(Emit *e, Value cv, const char *nm,
                                unsigned argc, uint32_t afterIp);

/* Defined in jit_call_callee.c. */
bool emitGlobalCall(Emit *e, ObjFunction *caller, unsigned argc,
                           uint32_t callOff, uint32_t after);
bool emitModuleCall(Emit *e, ObjModule *m, Value calleeVal,
                           unsigned ridx, unsigned argc, uint32_t after);
bool primInvokePairFits(const Emit *e, const Chunk *chunk, uint32_t off);
bool emitModuleNativeCall(Emit *e, ObjModule *m, Value calleeVal,
                                 unsigned ridx, unsigned argc, uint32_t after);
bool emitClassCall(Emit *e, ObjClass *klass, JaiEntry *slot,
                          Value calleeVal, unsigned ridx, unsigned argc,
                          uint32_t after);

/* Defined in jit_call_pic.c. */
bool jitPicEnabled(void);
bool emitInvokePic1(Emit *e, ObjFunction *fn, unsigned ridx,
                           unsigned argc, uint32_t callOff, uint32_t after,
                           int siteCache, bool havePrediction, SlotKind rkind,
                           int *toEnd);

/* Defined in jit_call_stubs.c. */
void emitSelfSlowStubs(Emit *e, ObjClosure *closure);
void emitGrowStubs(Emit *e);

/* Defined in jit_call_inline.c. */
extern bool gInlineFailed;
/* The interpreter frame's slot window, as frameWindowSize (vm_call.c) sizes it: every slot
 * the function itself names is below it, so the slots an inline renumbers its
 * callee's locals into (Emit::inlHomes) start here. */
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

/* Defined in jit_call_inline_loop.c. */
/* A loop-bearing inline (inlineLoopCall) failed part-way through its walk.
 * Its callee is added to gLoopInlineRefused and the body is compiled again
 * with that callee behind a real call and every other inline kept; a full
 * list refuses every loop inline. Reset per compileFuncOnce and per
 * jaiJitCompileFunc respectively. */
enum { JIT_LOOP_REFUSED_MAX = 4 };
extern bool gLoopInlineFailed;
extern const ObjFunction *gLoopInlineRefused[JIT_LOOP_REFUSED_MAX];
extern unsigned gLoopInlineRefusedCount;
/* Seeds gLoopInlineRefused with the callees retired from `fn` because their
 * inline kept deoptimising (jitLoopInlineNoteDeopt). */
void jitLoopInlineSeedRefusals(const ObjFunction *fn);
/* A deopt of `fn` resumed at `ip`: true when that is a loop inline's call
 * site that has now deoptimised often enough to be compiled without it. */
bool jitLoopInlineNoteDeopt(const ObjFunction *fn, int64_t ip);
bool inlineLoopReturn(Emit *e, bool last);
bool inlineLoopCall(Emit *e, ObjFunction *caller, ObjClosure *callee,
                    unsigned argc, uint32_t callOff, bool method);

#endif /* __aarch64__ || __arm64__ */

#endif /* JAI_VM_JIT_CALL_INTERNAL_H */
