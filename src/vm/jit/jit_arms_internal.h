// Declarations for the arm64 JIT's opcode-walk arms, one group per jit_body_*.c file.

#ifndef JAI_VM_JIT_ARMS_INTERNAL_H
#define JAI_VM_JIT_ARMS_INTERNAL_H

#include "vm/jit/jit_osr_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

bool compileBody(Emit *e, ObjClosure *closure);

bool emitMul(Emit *e, ObjFunction *fn, const uint8_t *code, int *offp,
             int stop);
bool emitBitOp(Emit *e, ObjFunction *fn, uint8_t op, int prevOff, int *offp);
bool emitAddSubDiv(Emit *e, ObjFunction *fn, uint8_t op, const uint8_t *code,
                   int *offp, int stop);
bool emitNegate(Emit *e, int *offp);
bool emitPow(Emit *e, int *offp);
bool emitMathIntrinsic(Emit *e, const ObjFunction *cfn, const char *nm,
                       unsigned argc);
bool emitFloatMinMax(Emit *e, bool isMax);
bool emitMod(Emit *e, ObjFunction *fn, int prevOff, int *offp);
bool emitFloorDiv(Emit *e, ObjFunction *fn, int prevOff, int *offp);
JitArmResult emitNot(Emit *e, int *offp);
JitArmResult emitBitNot(Emit *e, int *offp);
JitArmResult emitWrapArith(Emit *e, uint8_t op, int *offp);
JitArmResult emitUnaryPlus(Emit *e, int *offp);

typedef struct {
    int         hit;
    JaiFmtSite *site;
} FmtMemoFix;
void emitFmtMemoProbe(Emit *e, unsigned rPre, unsigned rN, unsigned rPost,
                      FmtMemoFix *fix);
void emitFmtMemoCall(Emit *e, const FmtMemoFix *fix);
void fmtMemoHitHere(Emit *e, int at);
int emitFmtMemoFillTest(Emit *e, const FmtMemoFix *fix);
void emitFmtMemoFillStub(Emit *e, int test, int answered,
                         const FmtMemoFix *fix, unsigned rPre, unsigned rN,
                         unsigned rPost);
bool emitBuildList(Emit *e, const uint8_t *code, int *offp);
JitArmResult emitBuildDictSet(Emit *e, const uint8_t *code, int *offp);
JitArmResult emitBuildTuple(Emit *e, const uint8_t *code, int *offp);
JitArmResult emitElemKind(Emit *e, const uint8_t *code, int *offp);
bool emitFormat(Emit *e, ObjClosure *closure, const uint8_t *code, int *offp);

bool emitCall(Emit *e, ObjFunction *fn, const uint8_t *code, int *offp);
bool emitTailCall(Emit *e, ObjFunction *fn, const uint8_t *code, int *offp,
                  int count);

bool jitTryIfConvert(Emit *e, ObjFunction *fn, int *offp);
bool emitCompare(Emit *e, uint8_t op, int *offp);
bool emitIsTest(Emit *e, uint8_t op, int *offp);
bool emitJumpIfCmpFalse(Emit *e, const uint8_t *code, int *offp);
bool emitJumpIfCmpLocalK(Emit *e, ObjFunction *fn, const uint8_t *code,
                         int *offp);
JitArmResult emitMembership(Emit *e, const uint8_t *code, int *offp);

typedef struct {
    int      slow[2];
    unsigned cond[2];
    int      done;
    bool     on;
} LeafFix;
void emitDictLeafGet(Emit *e, unsigned rDict, unsigned rKey, SlotKind keyKind,
                     int defIdx, SlotKind defKind, bool absentSlow,
                     LeafFix *fx);
void emitDictLeafHas(Emit *e, unsigned rDict, unsigned rKey, SlotKind keyKind,
                     bool negate, LeafFix *fx);
bool dictLeafKeyAt(const Emit *e, unsigned idx);
bool emitDictAddFused(Emit *e, const Chunk *chunk, int off, int count,
                      unsigned ridx);
bool emitDictAugAddFused(Emit *e, const uint8_t *code, int off, int count);
bool leafRegOk(unsigned r);
bool jitLeafInReg(void);
void leafSlowHere(Emit *e, LeafFix *fx);
void leafDoneHere(Emit *e, LeafFix *fx);
void emitDictLeafSet(Emit *e, unsigned rDict, unsigned rKey,
                     SlotKind keyKind, unsigned rVal, SlotKind vk,
                     LeafFix *fx);

bool emitTypeGuard(Emit *e, ObjFunction *fn, const uint8_t *code, int *offp);
JitArmResult emitGetFieldLocal(Emit *e, ObjFunction *fn, const uint8_t *code,
                               int *offp, int stop);
bool emitSetField(Emit *e, ObjFunction *fn, const uint8_t *code, int *offp);

bool emitAddLocals(Emit *e, const uint8_t *code, int *offp);
bool emitAddBind(Emit *e, const uint8_t *code, int *offp);
bool emitCmpLocalConstLt(Emit *e, const uint8_t *code, int *offp);
bool emitAddIntConst(Emit *e, const ObjFunction *fn, const uint8_t *code, int *offp);
bool emitSubIntConst(Emit *e, const ObjFunction *fn, const uint8_t *code, int *offp);
bool emitMulIntConst(Emit *e, const uint8_t *code, int *offp);
bool emitMulBind(Emit *e, const uint8_t *code, int *offp);
bool emitSubBind(Emit *e, const uint8_t *code, int *offp);
bool emitIncLocal(Emit *e, const ObjFunction *fn, const uint8_t *code, int *offp);
bool emitModIntConst(Emit *e, const uint8_t *code, int *offp);

bool emitGetField(Emit *e, ObjFunction *fn, const uint8_t *code, int *offp,
                  int stop);

bool emitGetGlobal(Emit *e, ObjFunction *fn, ObjClosure *closure,
                   const uint8_t *code, int *offp, int stop);
bool emitSetGlobal(Emit *e, ObjClosure *closure, const uint8_t *code,
                   int *offp);

bool emitGetIndex(Emit *e, const uint8_t *code, int *offp, int stop);
bool emitSetIndex(Emit *e, int *offp);

bool jitInlineBorrow(void);
bool inlineFieldRead(Emit *e, ObjFunction *fn, const uint8_t *code,
                     int off, int stop);
bool inlineIntConstOp(Emit *e, const uint8_t *code, int off);
bool inlineLocalOp(Emit *e, const uint8_t *code, int off);
bool pushDupOfEntry(Emit *e, unsigned idx);
unsigned valueIndexOf(const Emit *e, unsigned idx);

JitArmResult emitInvoke(Emit *e, ObjFunction *fn, ObjClosure *closure,
                        const uint8_t *code, int *offp, int count,
                        bool *afterUncondp);
JitArmResult emitClassMethodCall(Emit *e, ObjFunction *fn, Value method,
                                 ObjClass *rcls, ObjString *mname,
                                 unsigned ridx, unsigned argc,
                                 const uint8_t *code, int count,
                                 uint32_t callOff, uint32_t after,
                                 bool mayDiscard,
                                 unsigned startCount, unsigned startDepth,
                                 int *nextp, bool *afterUncondp);
bool operatorCallsMethod(const Emit *e, const uint8_t *code, int off);
JitArmResult emitOperatorCall(Emit *e, ObjFunction *fn, const uint8_t *code,
                              int *offp, int count, bool *afterUncondp);

bool jitListHeadSample(const ObjList *src, int at, Value *sample, bool *mixed);
bool emitGetIter(Emit *e, int *offp);
bool emitGetIterItems(Emit *e, const uint8_t *code, int *offp, int stop);
bool emitForIterBind(Emit *e, const uint8_t *code, int *offp);

bool emitForIterPair(Emit *e, const uint8_t *code, int *offp);

bool closUpHoisted(const Emit *e, ObjClosure *closure, unsigned index);
bool emitGetLocal(Emit *e, const uint8_t *code, int *offp, int stop);
bool emitGetLocal2(Emit *e, const uint8_t *code, int *offp, int stop);
bool emitSetLocal(Emit *e, const uint8_t *code, int *offp);
bool emitBind(Emit *e, const uint8_t *code, int *offp);
bool emitGetUpvalue(Emit *e, ObjFunction *fn, ObjClosure *closure,
                    const uint8_t *code, int *offp);

bool fpWorthLoading(const Emit *e, const uint8_t *code, int next, int stop);
bool deferSurvives(uint8_t op);
bool foldsIntLiteral(uint8_t op);
bool fpBorrowSurvives(uint8_t op);
bool fpFastOp(uint8_t op);

extern _Thread_local bool gMatchUsed;
extern _Thread_local bool gNoMatchArm;
bool popSkipTarget(const Emit *e, uint32_t at);
JitArmResult emitMatchTypePop(Emit *e, ObjClosure *closure,
                              const uint8_t *code, int *offp);
JitArmResult emitEnumTag(Emit *e, int *offp);
JitArmResult emitSwapPop(Emit *e, int *offp);
JitArmResult emitMatchConstPop(Emit *e, ObjFunction *fn, const uint8_t *code,
                               int *offp, bool *afterUncondp);

bool emitIterRange(Emit *e, const uint8_t *code, int *offp);
bool emitForRangeBind(Emit *e, const uint8_t *code, int *offp);
bool emitBuildRange(Emit *e, const uint8_t *code, int *offp, int count);

void emitReturnLeave(Emit *e, SlotKind k);
bool mergeReturnKind(Emit *e, SlotKind k, uint32_t shape);
bool emitReturn(Emit *e, int *offp);
bool emitReturnNull(Emit *e, ObjFunction *fn, int *offp);
bool emitPopReturnNull(Emit *e, ObjFunction *fn, int *offp);

bool emitGetSlice(Emit *e, const uint8_t *code, int *offp);

bool emitUnarmedDeopt(Emit *e, const Chunk *c, int *off, int stop);
void reconcileAfterUncond(Emit *e, uint32_t off);
bool builtinTypeNameShadowed(const ObjFunction *fn, const char *tn);
typedef struct {
    unsigned count, depth, valueDepth, fixups, deopts;
    uint32_t deferred, fp;
    bool     cold, waited, retry;
    SlotKind stack[JIT_MAX_STACK];
    bool     needDynamic[JIT_MAX_SLOTS + 1];
    bool     needNullable[JIT_MAX_SLOTS + 1];
} ArmMark;
bool dynamicFallbackOp(uint8_t op);
bool chunkTailCalls(const Chunk *c);
JitArmResult emitToFloat(Emit *e, int *offp);
void armMark(const Emit *e, ArmMark *m);
bool armFallback(Emit *e, const ArmMark *m, ObjFunction *fn,
                 ObjClosure *closure, const uint8_t *code, int at, int *offp,
                 int stop);
bool dynamicTouches(const Emit *e, const uint8_t *code, int off);
JitArmResult emitDynamicOp(Emit *e, ObjFunction *fn, ObjClosure *closure,
                           const uint8_t *code, int *offp, int stop);
bool pushDynamicResult(Emit *e);
JitArmResult emitDynamicInvoke(Emit *e, ObjFunction *fn, uint32_t nameIdx,
                               unsigned argc);
bool dynamicMethodWanted(const Emit *e, const ObjFunction *fn,
                         const ObjFunction *mfn);
bool dynamicCallWanted(const Emit *e, const ObjFunction *fn,
                       const ObjFunction *cfn);
JitArmResult emitDynamicMethod(Emit *e, Value method, unsigned ridx,
                               unsigned argc);

#endif

#endif
