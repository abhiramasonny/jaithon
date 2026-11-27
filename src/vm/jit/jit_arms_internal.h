/* jit_arms_internal.h -- the arms of the opcode walk, one group per jit_body_*.c file. */
#ifndef JAI_VM_JIT_ARMS_INTERNAL_H
#define JAI_VM_JIT_ARMS_INTERNAL_H

#include "vm/jit/jit_osr_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

/* Defined in jit_body.c. */
bool compileBody(Emit *e, ObjClosure *closure);

/* Defined in jit_body_arith.c. */
bool emitMul(Emit *e, ObjFunction *fn, const uint8_t *code, int *offp,
             int stop);
bool emitBitOp(Emit *e, ObjFunction *fn, uint8_t op, int prevOff, int *offp);
bool emitAddSubDiv(Emit *e, ObjFunction *fn, uint8_t op, const uint8_t *code,
                   int *offp, int stop);
bool emitNegate(Emit *e, int *offp);
bool emitPow(Emit *e, int *offp);
bool emitMod(Emit *e, ObjFunction *fn, int prevOff, int *offp);
bool emitFloorDiv(Emit *e, ObjFunction *fn, int prevOff, int *offp);
JitArmResult emitNot(Emit *e, int *offp);
JitArmResult emitBitNot(Emit *e, int *offp);
JitArmResult emitWrapArith(Emit *e, uint8_t op, int *offp);
JitArmResult emitUnaryPlus(Emit *e, int *offp);

/* Defined in jit_body_build.c. */
/* Defined in jit_body_build.c: the inline probe of a site's f-string memo.
 * `hit` is the probe's b.eq, -1 when the site has no memo. */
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

/* Defined in jit_body_call.c. */
bool emitCall(Emit *e, ObjFunction *fn, const uint8_t *code, int *offp);
bool emitTailCall(Emit *e, ObjFunction *fn, const uint8_t *code, int *offp,
                  int count);

/* Defined in jit_body_cmp.c. */
/* An `if`/`elif` chain of int assignments at *offp emitted as csel; see
 * jit_body_cmp.c. False, having emitted nothing, when it does not apply. */
bool jitTryIfConvert(Emit *e, ObjFunction *fn, int *offp);
bool emitCompare(Emit *e, uint8_t op, int *offp);
bool emitIsTest(Emit *e, uint8_t op, int *offp);
bool emitJumpIfCmpFalse(Emit *e, const uint8_t *code, int *offp);
bool emitJumpIfCmpLocalK(Emit *e, ObjFunction *fn, const uint8_t *code,
                         int *offp);
JitArmResult emitMembership(Emit *e, const uint8_t *code, int *offp);

/* Defined in jit_body_dict_leaf.c. */
typedef struct {
    int      slow[2];   /* the branches to the descriptor path, or -1 */
    unsigned cond[2];   /* the condition each of them branches on */
    int      done;      /* the branch over it */
    bool     on;        /* a leaf was emitted at all */
} LeafFix;
void emitDictLeafGet(Emit *e, unsigned rDict, unsigned rKey, SlotKind keyKind,
                     int defIdx, SlotKind defKind, bool absentSlow,
                     LeafFix *fx);
void emitDictLeafHas(Emit *e, unsigned rDict, unsigned rKey, SlotKind keyKind,
                     bool negate, LeafFix *fx);
/* Whether the dict leaves take the key at a stack entry: an int, or an object
 * not seen to be anything but a string. */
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

/* Defined in jit_body_field.c. */
bool emitTypeGuard(Emit *e, ObjFunction *fn, const uint8_t *code, int *offp);
JitArmResult emitGetFieldLocal(Emit *e, ObjFunction *fn, const uint8_t *code,
                               int *offp, int stop);
bool emitSetField(Emit *e, ObjFunction *fn, const uint8_t *code, int *offp);

/* Defined in jit_body_fused.c. */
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

/* Defined in jit_body_get_field.c. */
bool emitGetField(Emit *e, ObjFunction *fn, const uint8_t *code, int *offp,
                  int stop);

/* Defined in jit_body_global.c. */
bool emitGetGlobal(Emit *e, ObjFunction *fn, ObjClosure *closure,
                   const uint8_t *code, int *offp, int stop);
bool emitSetGlobal(Emit *e, ObjClosure *closure, const uint8_t *code,
                   int *offp);

/* Defined in jit_body_index.c. */
bool emitGetIndex(Emit *e, const uint8_t *code, int *offp, int stop);
bool emitSetIndex(Emit *e, int *offp);

/* Defined in jit_body_inline.c. */
bool jitInlineBorrow(void);
bool inlineFieldRead(Emit *e, ObjFunction *fn, const uint8_t *code,
                     int off, int stop);
bool inlineIntConstOp(Emit *e, const uint8_t *code, int off);
bool inlineLocalOp(Emit *e, const uint8_t *code, int off);
bool pushDupOfEntry(Emit *e, unsigned idx);
unsigned valueIndexOf(const Emit *e, unsigned idx);

/* Defined in jit_body_invoke.c. */
JitArmResult emitInvoke(Emit *e, ObjFunction *fn, ObjClosure *closure,
                        const uint8_t *code, int *offp, int count,
                        bool *afterUncondp);

/* Defined in jit_body_iter.c. */
/* The element a list head is about to bind, from `src[at]`, and whether the
 * list's first 1024 elements hold instances of more than one class. Answers
 * false when nulls are dense enough -- past one in 64 -- that a form pinned to
 * the sampled class would bail once per null; see the table in
 * jaiJitEnterOsr. Shared by the list head, the enumerate head and the
 * function tier's enumerate arm, so all three refuse on the same data. */
bool jitListHeadSample(const ObjList *src, int at, Value *sample, bool *mixed);
bool emitGetIter(Emit *e, int *offp);
bool emitGetIterItems(Emit *e, const uint8_t *code, int *offp, int stop);
bool emitForIterBind(Emit *e, const uint8_t *code, int *offp);

/* Defined in jit_body_iter_pair.c. */
bool emitForIterPair(Emit *e, const uint8_t *code, int *offp);

/* Defined in jit_body_local.c. */
bool closUpHoisted(const Emit *e, ObjClosure *closure, unsigned index);
bool emitGetLocal(Emit *e, const uint8_t *code, int *offp, int stop);
bool emitGetLocal2(Emit *e, const uint8_t *code, int *offp, int stop);
bool emitSetLocal(Emit *e, const uint8_t *code, int *offp);
bool emitBind(Emit *e, const uint8_t *code, int *offp);
bool emitGetUpvalue(Emit *e, ObjFunction *fn, ObjClosure *closure,
                    const uint8_t *code, int *offp);

/* Defined in jit_body_lookahead.c. */
bool fpWorthLoading(const Emit *e, const uint8_t *code, int next, int stop);
bool deferSurvives(uint8_t op);
bool foldsIntLiteral(uint8_t op);
bool fpBorrowSurvives(uint8_t op);
bool fpFastOp(uint8_t op);

/* Defined in jit_body_match.c. */
extern bool gMatchUsed;
extern bool gNoMatchArm;
bool popSkipTarget(const Emit *e, uint32_t at);
JitArmResult emitMatchTypePop(Emit *e, ObjClosure *closure,
                              const uint8_t *code, int *offp);
JitArmResult emitEnumTag(Emit *e, int *offp);
JitArmResult emitSwapPop(Emit *e, int *offp);
JitArmResult emitMatchConstPop(Emit *e, ObjFunction *fn, const uint8_t *code,
                               int *offp, bool *afterUncondp);

/* Defined in jit_body_range.c. */
bool emitIterRange(Emit *e, const uint8_t *code, int *offp);
bool emitForRangeBind(Emit *e, const uint8_t *code, int *offp);
bool emitBuildRange(Emit *e, const uint8_t *code, int *offp, int count);

/* Defined in jit_body_return.c. */
void emitReturnLeave(Emit *e, SlotKind k);
bool mergeReturnKind(Emit *e, SlotKind k, uint32_t shape);
bool emitReturn(Emit *e, int *offp);
bool emitReturnNull(Emit *e, ObjFunction *fn, int *offp);
bool emitPopReturnNull(Emit *e, ObjFunction *fn, int *offp);

/* Defined in jit_body_slice.c. */
bool emitGetSlice(Emit *e, const uint8_t *code, int *offp);

/* Defined in jit_body_unarmed.c. */
bool emitUnarmedDeopt(Emit *e, const Chunk *c, int *off, int stop);
void reconcileAfterUncond(Emit *e, uint32_t off);

#endif /* __aarch64__ || __arm64__ */

#endif /* JAI_VM_JIT_ARMS_INTERNAL_H */
