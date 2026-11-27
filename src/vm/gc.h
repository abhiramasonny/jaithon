// Garbage collector state, its entry points, and the page space declarations.

#ifndef JAI_GC_H
#define JAI_GC_H

#include "vm/value.h"

typedef struct { const Value *values; int count; } JaiGCRootRange;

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
} GCState;

void jaiGCInit(GCState *gc);
void jaiGCFree(GCState *gc);

void jaiGCMaybeCollect(void);
void jaiGCCollect(void);
void jaiGCEnable(bool enabled);
void jaiGCCredit(size_t permanentBytes);

extern GCState *jaiGCActive;
extern bool     jaiGCInCollect;
extern size_t jaiGCLimit;

static inline bool jaiGCWanted(void) {
    return jaiHeapBytes > jaiGCLimit;
}

void jaiGCSyncLimit(void);
void jaiGCTrackObject(Obj *obj);

extern bool jaiGCEpoch;

JAI_INLINE bool jaiGCIsMarked(const Obj *obj) {
    return obj->isMarked == jaiGCEpoch;
}

void jaiGCMarkValue(Value v);
void jaiGCMarkObject(Obj *obj);
void jaiGCMarkArray(const ValueArray *a);

JAI_INLINE void jaiGCMark(Obj *obj) {
    if (obj != NULL && obj->isMarked != jaiGCEpoch) jaiGCMarkObject(obj);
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
} JaiPage;

typedef struct {
    uint64_t freeMask;
    char    *wordBase;
    uint64_t epochHi;
    JaiPage *page;
    JaiPage *nextPage;
    JaiPage *pages;
    uint64_t handedOut;
    uint64_t stash;
    uint32_t word;
    uint16_t cls;
    uint16_t fin;
} JaiPageCursor;

extern JaiPageCursor jaiPageCursor[JAI_SMALL_CLASSES + 1];
extern JaiPageCursor jaiPageCursorFin[JAI_SMALL_CLASSES + 1];
#define JAI_PAGE_PLAIN 1u
#define JAI_PAGE_FIN   2u
extern uint8_t   jaiPageKind[OBJ_TYPE_COUNT];
extern uintptr_t jaiPageBase;
extern uintptr_t jaiPageSpan;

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
void jaiPageCollectBegin(void);
size_t jaiPageCollectEnd(void);
size_t jaiPageSpaceReset(void);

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
