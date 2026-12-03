// List element access and the loop-level work around it: hoists, the measuring pass's records,
// range proofs and vector heads.
#ifndef JAI_VM_JIT_HOIST_INTERNAL_H
#define JAI_VM_JIT_HOIST_INTERNAL_H

#include "vm/jit/jit_codegen_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

void emitListBoxedGuard(Emit *e, unsigned rList, unsigned scratch);
uint8_t listAltFor(SlotKind vk);
ListAccess listAccessFor(Emit *e, unsigned rList, int slot,
                                SlotKind vk, unsigned scratch);
int listDispatchBegin(Emit *e, const ListAccess *a, unsigned rList,
                             unsigned scratch);
int listDispatchElse(Emit *e, int skip);
void listDispatchEnd(Emit *e, int join);
unsigned listStgShift(uint8_t stg);
SlotKind listStgKind(uint8_t stg);
void emitElemStoreAt(Emit *e, uint8_t stg, unsigned rItems,
                            unsigned rIdx, unsigned vtag, unsigned rVal);
void emitListHeader(Emit *e, unsigned rList, unsigned rItems,
                           unsigned rCount);
void emitBoundsNormalise(Emit *e, unsigned rIdx, unsigned rCount,
                                unsigned rOut, bool countW);
void branchOnOverflow(Emit *e, unsigned which, unsigned cond);
unsigned ovfDest(const Emit *e, unsigned home);
bool raiseExitAllowed(Emit *e, const char *what);
bool negatedCondition(uint8_t cmp, unsigned *out);
void emitListElemStore(Emit *e, uint8_t stg, unsigned vtag,
                              unsigned rVal);

bool regionCalls(const Emit *e, uint32_t lo, uint32_t hi);
void planHoists(Emit *e, ObjFunction *fn, const SlotKind *kinds);
int hoistFor(const Emit *e, int slot);
int pushHoistFor(const Emit *e, int slot);
int iterHoistAt(const Emit *e, uint32_t top);
int hoistForStr(const Emit *e, int slot);
void planStrFacts(Emit *e, ObjFunction *fn);
bool strFactAscii(const Emit *e, int slot);
bool strFactInterned(const Emit *e, int slot);
void noteSlotStrEq(Emit *e, int slot);
bool boundsCoveredAtHead(const Emit *e, int slot, unsigned vidx,
                                int32_t *offOut, uint8_t *baseOut);
void emitHoistsAt(Emit *e, uint32_t off);
unsigned hoistListReg(const Emit *e, unsigned slot);
uint32_t loopBodyEnd(const Chunk *c, uint32_t top);
bool onlyBackEdgesEnter(const Chunk *c, uint32_t top, uint32_t end);
bool runsEveryPass(const Chunk *c, uint32_t top, uint32_t end,
                   uint32_t at);

bool jitGrowKeeps(void);
bool jitHoistPinOn(void);
bool jitSplitHoistsOn(void);
bool jitHoistPartialOn(void);
bool jitIndexedLoadOn(void);
void notePushTarget(Emit *e, int slot);
void noteStorageStamp(Emit *e);
bool regionStamps(const Emit *e, uint32_t lo, uint32_t hi);
void noteScratchClobber(Emit *e);

int closHoistFor(const Emit *e, int slot, uint32_t at, const ObjFunction *fn);
void noteGlobalAccess(Emit *e, JaiEntry *slot, SlotKind kind, bool write);
bool globalTagProven(const Emit *e, JaiEntry *slot, SlotKind kind);
int globalPromotedReg(const Emit *e, JaiEntry *slot, SlotKind kind);
void emitPromotedReload(Emit *e);
void noteClosureSite(Emit *e, int slot, uint32_t off, ObjClosure *sample);
void planClosureHoists(Emit *e, ObjFunction *fn, const SlotKind *kinds,
                       uint32_t regionLo, uint32_t regionHi);
void planGuardHoists(Emit *e, ObjFunction *fn, uint32_t regionLo,
                     uint32_t regionHi);
void planTagProofs(Emit *e, ObjFunction *fn);

bool jitSlotAddSafe(const Emit *e, const ObjFunction *fn, uint32_t q,
                    unsigned slot, int64_t k);
void jitRangeReset(void);
bool jitOpWritesSlot(const Chunk *c, int off, unsigned slot);

void emitVectorHead(Emit *e, ObjFunction *fn, uint32_t off);
extern _Thread_local bool gVectorUsed;
extern _Thread_local bool gNoVector;

#endif /* __aarch64__ || __arm64__ */

#endif /* JAI_VM_JIT_HOIST_INTERNAL_H */
