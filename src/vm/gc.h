// Garbage collector state, its entry points, and the page space declarations.

#ifndef JAI_GC_H
#define JAI_GC_H

#include "vm/value.h"

typedef struct { const Value *values; int count; } JaiGCRootRange;
typedef struct { Obj *obj; void *table; int from; } JaiGCPartial;

#define JAI_GC_IDLE  0u
#define JAI_GC_MARK  1u
#define JAI_GC_SWEEP 2u
#define JAI_GC_HIST  1024

typedef struct GCState {
    Obj      *objects;
    Obj     **grayStack;
    int       grayCount;
    int       grayCapacity;

    size_t    nextGC;
    double    growFactor;
    size_t    minHeap;

    Value    *tempRoots;
    int       tempRootCount;
    int       tempRootCapacity;

    JaiGCRootRange *rootRanges;
    int       rootRangeCount;
    int       rootRangeCapacity;

    Value    *permanentRoots;
    int       permanentRootCount;
    int       permanentRootCapacity;

    bool      enabled;
    bool      stress;
    bool      verbose;
    unsigned  stressEvery;
    unsigned  stressTick;

    uint64_t  collections;
    uint64_t  totalFreed;
    double    totalPauseSeconds;

    uint64_t  budgetNs;
    unsigned  stressSlice;
    unsigned  stressGap;
    unsigned  stressGapTick;
    uint8_t   phase;
    size_t    sliceBytes;
    size_t    sliceAt;
    size_t    hardLimit;
    size_t    cycleBefore;
    Obj     **sweepLink;
    JaiGCPartial *partial;
    int       partialCount;
    int       partialCapacity;
    int       grayHighWater;
    int       internPurgeAt;
    int       internPurgeOrder;
    void     *internPurgeEntries;
    bool      internPurged;
    uint64_t  pauses;
    uint64_t  slices;
    uint64_t  incCycles;
    uint64_t  overruns;
    uint64_t  maxPauseNs;
    uint64_t  maxPauseCpuNs;
    uint64_t  pauseCpuStart;
    uint64_t  totalPauseNs;
    uint32_t  pauseHist[JAI_GC_HIST];
} GCState;

void jaiGCInit(GCState *gc);
void jaiGCFree(GCState *gc);

void jaiGCMaybeCollect(void);
void jaiGCCollect(void);
void jaiGCEnable(bool enabled);
void jaiGCCredit(size_t permanentBytes);


static inline bool jaiGCWanted(void) {
    return jaiHeapBytes > jaiGCLimit;
}

void jaiGCSyncLimit(void);
void jaiGCTrackObject(Obj *obj);

void jaiGCSetBudget(uint64_t budgetNs);
void jaiGCIdle(int64_t availableNs);
uint64_t jaiGCPauseQuantile(const GCState *g, double q);
void jaiGCNoAllocBegin(void);
bool jaiGCNoAllocEnd(bool raise);
bool jaiGCNoAllocRaise(void);
void jaiGCNoAllocResume(uint8_t saved);

JAI_INLINE uint8_t jaiGCNoAllocSuspend(void) {
    uint8_t saved = jaiNoAlloc;
    jaiNoAlloc = 0;
    return saved;
}


JAI_INLINE bool jaiGCIsMarked(const Obj *obj) {
    return obj->isMarked == jaiGCEpoch;
}

void jaiGCMarkValue(Value v);
void jaiGCMarkObject(Obj *obj);
void jaiGCMarkArray(const ValueArray *a);

#ifdef JAI_GC_VERIFY
extern _Thread_local bool jaiGCVerifying;
void jaiGCVerifyVisit(Obj *obj);
#endif

JAI_INLINE void jaiGCMark(Obj *obj) {
#ifdef JAI_GC_VERIFY
    if (JAI_UNLIKELY(jaiGCVerifying)) {
        if (obj != NULL) jaiGCVerifyVisit(obj);
        return;
    }
#endif
    if (obj != NULL && obj->isMarked != jaiGCEpoch) jaiGCMarkObject(obj);
}

extern uint32_t jaiGCMarkers;

void jaiGCShadeSlow(Value old);
__attribute__((cold)) void jaiGCBarrierSlow(Value old);
__attribute__((cold)) void jaiGCBarrierRefSlow(const void *old);
__attribute__((cold)) ObjString *jaiGCShadeHit(ObjString *s);
__attribute__((cold)) void jaiGCBarrierObjSlow(Obj *obj);

JAI_INLINE bool jaiGCAnyMarking(void) {
    return __atomic_load_n(&jaiGCMarkers, __ATOMIC_RELAXED) != 0;
}

JAI_INLINE void jaiGCBarrier(Value old) {
    if (JAI_UNLIKELY(jaiGCAnyMarking())) jaiGCBarrierSlow(old);
}

JAI_INLINE void jaiGCBarrierRef(const void *old) {
    if (JAI_UNLIKELY(jaiGCAnyMarking())) jaiGCBarrierRefSlow(old);
}

JAI_INLINE void jaiGCBarrierObj(const void *obj) {
    if (JAI_UNLIKELY(jaiGCAnyMarking())) jaiGCBarrierObjSlow((Obj *)(void *)obj);
}

#define JAI_PAGE_SHIFT  16u
#define JAI_PAGE_BYTES  ((size_t)1 << JAI_PAGE_SHIFT)
#define JAI_PAGE_GRAINS (JAI_PAGE_BYTES >> 4)
#define JAI_PAGE_WORDS  (JAI_PAGE_GRAINS / 64u)

typedef struct JaiPage {
    uint64_t        mark[JAI_PAGE_WORDS];
    uint64_t        live[JAI_PAGE_WORDS];
    uint64_t        inuse[JAI_PAGE_WORDS];
    struct JaiPage *next;
    uint32_t        cls;
    uint32_t        liveBlocks;
    uint32_t        fin;
    uint32_t        gen;
} JaiPage;

#define JAI_PAGE_PLAIN 1u
#define JAI_PAGE_FIN   2u
extern uint8_t   jaiPageKind[OBJ_TYPE_COUNT];

void *jaiPageRefill(JaiPageCursor *pc);

JAI_INLINE bool jaiInPageSpace(const void *p) {
    return (uintptr_t)p - jaiPageBase < jaiPageSpan;
}

JAI_INLINE void *jaiPageNewAt(JaiPageCursor *pc) {
    uint64_t m = pc->freeMask;
    if (JAI_LIKELY(m != 0)) {
        pc->freeMask = m & (m - 1);
        return pc->wordBase + ((size_t)__builtin_ctzll(m) << 4);
    }
    return jaiPageRefill(pc);
}

JAI_INLINE void *jaiPageNew(unsigned cls) {
    return jaiPageNewAt(&jaiPageCursor[cls]);
}

JAI_INLINE void jaiPageMark(const Obj *obj) {
    uintptr_t a = (uintptr_t)obj;
    JaiPage *pg = (JaiPage *)(a & ~(uintptr_t)(JAI_PAGE_BYTES - 1));
    unsigned g = (unsigned)((a >> 4) & (JAI_PAGE_GRAINS - 1));
    pg->mark[g >> 6] |= (uint64_t)1 << (g & 63u);
}

uint64_t jaiPageUnpopped(void);

void jaiObjFinalize(Obj *obj);

void jaiPageSpaceInit(void);
void jaiPageSpaceRelease(void);
void jaiPageCollectBegin(void);
size_t jaiPageCollectEnd(void);
size_t jaiPageSpaceReset(void);
void jaiPageMarkEnd(void);
void jaiPageSweepBegin(void);
bool jaiPageSweepStep(unsigned pages, size_t *freed);
void jaiPageNoAllocSwap(bool enter);
void jaiPageNoAllocRearm(void);

JAI_INLINE void jaiGCMarkVal(Value v) {
    if (IS_OBJ(v)) jaiGCMark(AS_OBJ(v));
}

void jaiGCPushRoot(Value v);
void jaiGCPopRoots(int n);
void jaiGCPushRootRange(const Value *values, int count);
void jaiGCPopRootRange(void);
void jaiGCPopRoot(void);

void jaiGCAddPermanentRoot(Value v);

void jaiGCPrintStats(FILE *out);

#endif
