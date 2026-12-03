// Interface for the JIT tier: entry points, thresholds, sampling hooks and the executable code arena.
#ifndef JAI_VM_JIT_H
#define JAI_VM_JIT_H

#include "vm/bytecode/chunk.h"
#include "vm/object/object.h"

#define JAI_JIT_THRESHOLD 64
#define JAI_JIT_TRACE_THRESHOLD 8

extern uint32_t jaiJitThresholdOverride;

#define JAI_JIT_RECOMPILES 2
#define JAI_JIT_COLD_RETRIES 16
extern _Thread_local bool gJitColdDecline;
bool jaiJitColdRetryOn(void);

static inline uint32_t jaiJitThreshold(const ObjFunction *fn) {
    if (jaiJitThresholdOverride != 0) return jaiJitThresholdOverride;
    if (fn != NULL && (fn->flags & FN_TRACE) != 0) return JAI_JIT_TRACE_THRESHOLD;
    return JAI_JIT_THRESHOLD;
}

_Static_assert(JAI_IC_OBS_BUDGET <= JAI_JIT_THRESHOLD,
               "an inline cache must settle before the tier reads it");
_Static_assert(JAI_IC_OBS_BUDGET_TRACE <= JAI_JIT_TRACE_THRESHOLD,
               "a traced function's caches must settle before it compiles");

typedef enum {
    JAI_JIT_DECLINED,
    JAI_JIT_DONE,
    JAI_JIT_ERROR,
    JAI_JIT_DEOPT
} JaiJitOutcome;

JaiJitOutcome jaiJitEnter(ObjClosure *closure, Value *slotBase);

bool jaiJitCompileFunc(ObjClosure *closure, Value *slotBase);
uint8_t *jaiJitCompileMapKernel(ObjClosure *closure, Value *slotBase,
                                uint8_t kind);
bool jaiJitMapKernelOn(void);
int jaiReduceIntRun(Value combine, ObjList *src, int from, Value *acc,
                    bool *ok);

bool jaiJitApplyDeopt(ObjClosure *closure, Value *slotBase);

int64_t jaiJitTakeThrowIp(void);

bool jaiJitFinishDeopt(ObjClosure *closure, Value *out);

void jaiJitMarkFrames(void);
void jaiJitExemplarsReset(void);

int jaiJitEnterOsr(ObjClosure *closure, uint32_t top, uint32_t *resumeAt);
JaiJitOutcome jaiJitEnterFunc(ObjClosure *closure, Value *slotBase);
extern bool gJitLeanEntry;
void jitLeanEntryInit(void);

#define JAI_JIT_TICK_EDGES 2048
void jaiJitStartSampling(void);
void jaiJitMainStarted(void);
bool jaiJitTickDue(void);

bool jaiJitSample(ObjClosure *closure, uint32_t offset);

bool jaiJitOsrWanted(const ObjFunction *fn, uint32_t top);
void jaiJitWantEnclosing(const ObjFunction *fn, uint32_t top);
void jaiJitWantLoop(const ObjFunction *fn, uint32_t top);

bool jaiJitEnterLoop(ObjClosure *closure, uint32_t targetOffset);

bool jaiJitEnabled(void);

typedef struct {
    uint8_t *code;
    size_t   capacity;
    size_t   used;
    size_t   windowFrom;
    size_t   dirtyFrom;
    bool     sealed;
} JaiCodeArena;

bool jaiCodeArenaInit(JaiCodeArena *arena, size_t capacity);
uint8_t *jaiCodeArenaWrite(JaiCodeArena *arena, const void *bytes, size_t length);
bool jaiCodeArenaSeal(JaiCodeArena *arena);
bool jaiCodeArenaUnseal(JaiCodeArena *arena);
void jaiCodeArenaFree(JaiCodeArena *arena);

JaiCodeArena *jaiJitArena(void);
void jaiJitArenaRelease(void);
void jaiJitReleaseIsolate(void);
void jitDepthRelease(void);
void jitScratchRelease(void);

const char *jitFnLabel(const ObjFunction *fn);
void jitPerfMapNote(const void *entry, unsigned words, const ObjFunction *fn,
                    long top);

size_t jaiCodeArenaDefaultCapacity(void);

#endif
