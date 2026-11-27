/* jit_osr_internal.h -- the on-stack-replacement tier: bytecode scans, the OSR entry
 * policy, allocation sinking and loop entry. */
#ifndef JAI_VM_JIT_OSR_INTERNAL_H
#define JAI_VM_JIT_OSR_INTERNAL_H

#include "vm/jit/jit_call_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

/* Defined in jit_osr.c. */
#ifdef JAI_ALLOC_CENSUS
void jaiDeoptHitEmit(Emit *e, const char *fn, uint32_t top, unsigned ord,
                     uint32_t ip);
#endif
bool compileOsrAny(ObjClosure *closure, uint32_t top, Value *slots,
                   uint8_t iterKind, Value elemSample, bool elemMixed,
                   uint8_t elemStg);
unsigned osrFormCap(void);
int osrNo(ObjFunction *fn, uint32_t top, const char *why);
int osrNoSlot(ObjFunction *fn, uint32_t top, unsigned slot,
              SlotKind want, Value held);

/* Defined in jit_osr_scan.c. */
int instructionLength(const Chunk *c, int off);
/* Filled by loopDepthTable, which lives with the OSR entry below. */
const uint8_t *loopDepthFor(const Chunk *c, unsigned *count);
bool chunkByRefCaptures(const Chunk *c, bool *byRef, unsigned nslots);
bool findComprehensionAcc(const ObjFunction *fn, const int *chunkDepth,
                          uint32_t top, uint32_t end, unsigned locals,
                          int *slotOut);
uint32_t findLoopEnd(const Chunk *c, uint32_t top, bool wholeBody);
#define JIT_MAX_DEPTH_MAP 8192
extern uint8_t gLoopDepth[JIT_MAX_DEPTH_MAP];
bool isInstructionStart(const Chunk *c, uint32_t top);
unsigned loopDepthTable(const Chunk *c);

/* Defined in jit_osr_enter.c. */
/* An OSR compile's polymorphic site took `ways` of the ways its cache holds,
 * short because a way's callee had not compiled yet (or its class was not on
 * record). jit_osr.c attaches the note to the form it installs, and
 * re-compiles that form once more of the site's ways have become usable.
 * JAITHON_JIT_PIC_UPGRADE=0 turns the re-compile off. */
void jitOsrPicShort(int siteCache, unsigned ways, SlotKind rkind);
/* An OSR compile met a call to `cfn`, which has no compiled form yet but is
 * being called and will reach the threshold soon. True means: decline this
 * compile and look again on a later tick, rather than build a form that calls
 * it the slow way for the rest of the run (jit_osr.c). */
bool jitOsrColdWait(Emit *e, const ObjFunction *cfn);
bool jitPicUpgradeOn(void);
void osrShortAttach(const uint8_t *code);
extern bool     sColdWaited;
extern unsigned sPendingCount;

/* Defined in jit_sink.c. */
/* jit_sink.c */
bool jitSinkOn(void);
void planSinks(Emit *e, const ObjFunction *fn, uint32_t top, uint32_t end,
               const Value *slots, const bool *byRef);
bool sinkPushRef(Emit *e, unsigned slot);
bool sinkFieldRead(Emit *e, unsigned sink, const ObjFunction *fn,
                   uint32_t nameIdx, const uint8_t *code, int next, int stop);
int  sinkConstructs(Emit *e, const uint8_t *code, int off);
int  sinkConstructInline(Emit *e, unsigned argc);
unsigned sinkBindAfter(const Emit *e, const ObjFunction *caller,
                       uint32_t callOff);
bool sinkBindResult(Emit *e, unsigned slot);
bool sinkHasEntryLive(const Emit *e);
bool sinkFpFast(const Emit *e, const uint8_t *code, int off, uint8_t op);
void sinkPlanFpHomes(Emit *e);
JitArmResult sinkInvoke(Emit *e, ObjFunction *fn, const uint8_t *code,
                        int *offp);
void sinkEmitSync(Emit *e);
void sinkEmitEntry(Emit *e);

#endif /* __aarch64__ || __arm64__ */

#endif /* JAI_VM_JIT_OSR_INTERNAL_H */
