/* jit_hoist_internal.h -- list element access and the loop-level work around it: hoists, the
 * measuring pass's records, range proofs and vector heads. */
#ifndef JAI_VM_JIT_HOIST_INTERNAL_H
#define JAI_VM_JIT_HOIST_INTERNAL_H

#include "vm/jit/jit_codegen_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

/* Defined in jit_list.c. */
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

/* Defined in jit_hoist.c. */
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

/* Defined in jit_hoist_record.c. */
bool jitGrowKeeps(void);
bool jitHoistPinOn(void);
bool jitSplitHoistsOn(void);
bool jitHoistPartialOn(void);
bool jitIndexedLoadOn(void);
void notePushTarget(Emit *e, int slot);
void noteStorageStamp(Emit *e);
bool regionStamps(const Emit *e, uint32_t lo, uint32_t hi);
void noteScratchClobber(Emit *e);

/* Defined in jit_hoist_global.c. */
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

/* Defined in jit_range.c. */
/* jit_range.c: whether a comparison every path to offset `q` made proves
 * `slot + k` cannot overflow there. */
bool jitSlotAddSafe(const Emit *e, const ObjFunction *fn, uint32_t q,
                    unsigned slot, int64_t k);
/* Forget the control-flow graph jit_range.c keeps for the compile in
 * progress; called as each compile starts. */
void jitRangeReset(void);
/* jit_range.c: whether the instruction at `off` may write local `slot`. */
bool jitOpWritesSlot(const Chunk *c, int off, unsigned slot);

/* Defined in jit_vector.c. */
/* jit_vector.c: a two-lane NEON run of a `for j in a..b` whose body is one
 * float store, emitted at the loop head on entry only (JAITHON_JIT_VECTOR). */
void emitVectorHead(Emit *e, ObjFunction *fn, uint32_t off);
/* Set when the real pass emitted a vector block. The measuring pass never
 * emits one, so it cannot price them: a real pass that then fails is tried
 * once more with gNoVector set, and compiles exactly as without the
 * vectoriser. Both tiers reset gVectorUsed as each attempt starts. */
extern bool gVectorUsed;
extern bool gNoVector;

#endif /* __aarch64__ || __arm64__ */

#endif /* JAI_VM_JIT_HOIST_INTERNAL_H */
