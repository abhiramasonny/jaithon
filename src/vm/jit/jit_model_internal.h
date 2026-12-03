// The compile-time model: emitting words, locals and their homes, the operand stack,
// slot planning, literals, exemplars and globals.
#ifndef JAI_VM_JIT_MODEL_INTERNAL_H
#define JAI_VM_JIT_MODEL_INTERNAL_H

#include "vm/jit/jit_runtime_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

const char *slotKindName(SlotKind k);
void emit(Emit *e, uint32_t word);
unsigned osrReserved(const Emit *e);
unsigned osrAccReg(const Emit *e);
void emitTagFor(Emit *e, SlotKind kind, unsigned payloadReg,
                       unsigned tagReg, unsigned spare);
uint8_t localStgOf(const Emit *e, unsigned slot);
unsigned localFrameOff(const Emit *e, unsigned slot);
bool localTagInFrame(const Emit *e, unsigned slot);
bool localRootedByTag(const Emit *e, unsigned slot);
unsigned localTagFor(const Emit *e, unsigned slot);
unsigned closureReg(const Emit *e);
bool elemDeclOn(void);
bool holdsRegister(SlotKind k);
unsigned localIn(Emit *e, unsigned slot, unsigned scratch);
unsigned localDest(const Emit *e, unsigned slot);
void forgetFieldKinds(Emit *e);
void jitEmitReset(Emit *e);
void noteIndexSpan(Emit *e, int slot, bool shaped, int32_t off,
                          uint8_t base);
void noteSlotIndexed(Emit *e, int slot);
void localOut(Emit *e, unsigned slot, unsigned src);
void localInFp(Emit *e, unsigned slot, unsigned dst);
void localOutFp(Emit *e, unsigned slot, unsigned src);
bool localInRange(Emit *e, unsigned slot);
Value seenLocal(Emit *e, unsigned slot);
unsigned localHomeX(const Emit *e, unsigned slot);
void noteLocalBorrowed(Emit *e, unsigned slot);
void xBorrowLocal(Emit *e, unsigned idx, unsigned reg);
void kPendLocal(Emit *e, unsigned idx, int64_t k);
void noteSlotStored(Emit *e, int slot);
void noteSlotCost(Emit *e, unsigned slot, unsigned saveX,
                  unsigned saveFp);
unsigned regBase(const Emit *e);

unsigned valueBankReg(const Emit *e, unsigned idx);
unsigned fpRegAt(const Emit *e, unsigned idx);
unsigned valueXReg(const Emit *e, unsigned idx);
unsigned pushReg(const Emit *e);
unsigned valueBankRoom(const Emit *e);
unsigned fpHeldIn(const Emit *e, unsigned idx);
void fpSyncOne(Emit *e, unsigned idx);
void fpReleaseHome(Emit *e, unsigned reg);
void fpReleaseAll(Emit *e);
void fpSyncAll(Emit *e);
unsigned fpOperand(Emit *e, unsigned idx);
bool jitFTwo(void);
void fpSrcNote(Emit *e, unsigned idx, unsigned slot);
unsigned fpOperandReread(Emit *e, unsigned idx);
void fpClaim(Emit *e, unsigned idx);
void fpBorrowLocal(Emit *e, unsigned idx, unsigned reg);
unsigned fpBindDest(Emit *e, unsigned slot, unsigned bank);
unsigned fpBindLookahead(Emit *e, const uint8_t *code, int next,
                                int stop, const ObjFunction *fn,
                                uint32_t *bindOffOut);
bool anyDeferred(const Emit *e);
void settleAll(Emit *e);
unsigned xHeldIn(Emit *e, unsigned idx);
bool pendingImm12(const Emit *e, unsigned idx, int64_t *out);
void emitCmpImm(Emit *e, unsigned rn, int64_t k);
void emitAddSubImm(Emit *e, unsigned rd, unsigned rn, int64_t k,
                          bool subtract);
bool pushValue3(Emit *e, SlotKind kind, uint32_t shape, ObjClass *klass,
                       Value seen, int fromLocal);
bool pushValue(Emit *e, SlotKind kind, uint32_t shape, ObjClass *klass);
SlotKind knownFieldKind(const Emit *e, int local, uint16_t field);
void recordFieldStore(Emit *e, int local, uint16_t field, SlotKind kind);
void recordFieldRead(Emit *e, int local, uint16_t field, SlotKind kind);
bool stackLocalCurrent(const Emit *e, unsigned depthIdx);
bool jitFieldReadMemoOn(void);
bool pushSelf(Emit *e);
unsigned dynHome(const Emit *e, unsigned idx);
bool pushDynamic(Emit *e);
bool dropTop(Emit *e);
bool localValueHome(const Emit *e, unsigned slot, unsigned *base,
                    unsigned *off);
void localOutValue(Emit *e, unsigned slot, unsigned srcBase, unsigned srcOff);
void clearStackProofs(Emit *e);
bool anyStackProof(const Emit *e);
bool popValueRaw(Emit *e, unsigned *reg, SlotKind *kind);
bool popValue(Emit *e, unsigned *reg, SlotKind *kind);
void dropCalleeEntry(Emit *e);
int64_t stackSignatureAt(const Emit *e, unsigned depth);
int64_t stackSignature(const Emit *e);
void recordJoinFacts(const Emit *e, Fixup *f);
void forgetDisagreeingJoins(Emit *e, uint32_t off);
unsigned jitCarryLimit(void);

void planSlotRegisters(Emit *e, const Emit *m, unsigned availX,
                              const bool *skip, unsigned *strandedOut);
bool adoptLocalKindSeen(Emit *e, unsigned slot, SlotKind kind,
                               uint32_t shape, ObjClass *klass, Value seen);
bool adoptLocalKind(Emit *e, unsigned slot, SlotKind kind,
                           uint32_t shape, ObjClass *klass);
bool seedLocals(Emit *e, Value *slotBase, uint32_t unpin);

void jitFree(int *map, int64_t *depths, int *chunkDepth, int count);
int *chunkDepthTable(const ObjFunction *fn);

void jitBranchTargetsReset(void);
bool offsetIsBranchTarget(const Chunk *c, uint32_t off);
bool literalIntOperand(const ObjFunction *fn, int prevOff, int off,
                              int64_t *out);
void emitFloorFixup(Emit *e, unsigned rrem, unsigned rd,
                           bool signKnown, int64_t divisor, uint32_t fixup);
bool powerOfTwoShift(int64_t k, unsigned *shift);
bool emitColdFixup(Emit *e, unsigned rrem, uint32_t insn);
bool jitBoundsColdOn(void);
bool jitDispatchColdOn(void);

bool exemplarKind(Value elem, SlotKind *kind, unsigned *tag,
                         ObjClass **cls, uint32_t *shape);
bool buildListExemplar(const Emit *e, unsigned first, unsigned n,
                              Value *out);
bool dictUniformValue(ObjDict *dict, Value *out);

extern _Thread_local bool gNullableFbUsed;
extern _Thread_local bool gNoNullableFb;
ObjClass *globalClass(ObjClosure *closure, uint32_t nameIdx);
bool firstLiveEntry(const JaiTable *t, Value *key, Value *value);
ObjFunction *globalFunction(ObjClosure *closure, uint32_t nameIdx,
                                   Value *out);
ObjNative *globalNative(ObjClosure *closure, uint32_t nameIdx,
                               Value *out);
ObjModule *globalNamespace(ObjClosure *closure, uint32_t nameIdx);
bool globalIsSelf(ObjClosure *closure, uint32_t nameIdx);
JaiEntry *globalSlot(Emit *e, ObjClosure *closure, uint32_t nameIdx,
                            Value *out);
void emitGlobalsGuard(Emit *e);
bool jitStaticFieldEnabled(void);
JaiEntry *staticFieldSlot(Emit *e, ObjClass *klass, ObjString *name);
JaiEntry *moduleMemberSlot(Emit *e, ObjModule *m, ObjString *name);
void emitModuleGuard(Emit *e);
bool listProbeOn(void);
bool moduleFieldOn(void);
void emitStaticsGuard(Emit *e);
void emitVersionBump(Emit *e, ObjModule *m);
const char *jaiFeedbackName(uint8_t fb);
bool feedbackSlotKind(uint8_t fb, SlotKind *k, unsigned *tag,
                             uint8_t *objType);
bool emitListStore(Emit *e, SlotKind vk, unsigned rList, unsigned rVal,
                          int slot, int target);
bool siteInvokeResultKind(const Chunk *chunk, uint16_t cacheIdx,
                                 SlotKind *k, unsigned *tag);
bool rawObjValue(Value v);
uint8_t feedbackObjType(uint8_t fb);
bool objResultKind(uint8_t fb, SlotKind *k, uint8_t *objType);
bool observedReturnKind(const ObjFunction *cfn, SlotKind *k,
                               uint32_t *shape, uint8_t *objType);
bool globalKind(Value v, SlotKind *k, uint32_t *shape, ObjClass **kls);
bool declaredScalarFieldKind(uint32_t typeId, SlotKind *k, unsigned *tag);
bool retObjTypeOn(void);
ObjEnum *globalEnum(ObjClosure *closure, uint32_t nameIdx);

#endif

#endif
