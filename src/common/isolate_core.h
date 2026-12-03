// Per-isolate state the allocator and collector touch on every allocation, reached through the thread pointer.
#ifndef JAI_ISOLATE_CORE_H
#define JAI_ISOLATE_CORE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

struct JaiPage;
struct GCState;

typedef struct {
    uint64_t        freeMask;
    char           *wordBase;
    uint64_t        epochHi;
    struct JaiPage *page;
    struct JaiPage *nextPage;
    struct JaiPage *pages;
    uint64_t        handedOut;
    uint64_t        stash;
    uint32_t        word;
    uint16_t        cls;
    uint16_t        fin;
} JaiPageCursor;

typedef struct JaiIsoCore {
    size_t          heapBytes;
    size_t          gcLimit;
    struct GCState *gcActive;
    bool            gcInCollect;
    bool            gcEpoch;
    bool            gcMarking;
    uint8_t         noAlloc;
    uint32_t        pageSweepGen;
    uintptr_t       pageBase;
    uintptr_t       pageSpan;
    char           *slabNext;
    size_t          slabLeft;
    void           *smallBin[JAI_SMALL_CLASSES + 1];
    char           *pageCarve;
    char           *pageEnd;
    struct JaiPage *pagePool;
    size_t          pageLiveBytes;
    size_t          pageInUseAtBegin;
    JaiPageCursor   pageCursor[JAI_SMALL_CLASSES + 1];
    JaiPageCursor   pageCursorFin[JAI_SMALL_CLASSES + 1];
    char           *slabChain;
    char           *pageRaw;
    size_t          pageRawBytes;
} JaiIsoCore;

#if defined(__APPLE__) && defined(__aarch64__)
extern unsigned long jaiIsoKey;
__attribute__((const, always_inline)) static inline JaiIsoCore *jaiIsoCore(void) {
    uintptr_t tp;
    __asm__("mrs %0, tpidrro_el0" : "=r"(tp));
    return ((JaiIsoCore **)(tp & ~(uintptr_t)7))[jaiIsoKey];
}
#else
extern __thread JaiIsoCore *jaiIsoCur __attribute__((tls_model("initial-exec")));
__attribute__((const, always_inline)) static inline JaiIsoCore *jaiIsoCore(void) {
    return jaiIsoCur;
}
#endif

void jaiIsoBindThread(JaiIsoCore *core);

#define jaiHeapBytes     (jaiIsoCore()->heapBytes)
#define jaiGCLimit       (jaiIsoCore()->gcLimit)
#define jaiGCActive      (jaiIsoCore()->gcActive)
#define jaiGCInCollect   (jaiIsoCore()->gcInCollect)
#define jaiGCEpoch       (jaiIsoCore()->gcEpoch)
#define jaiGCMarking     (jaiIsoCore()->gcMarking)
#define jaiNoAlloc       (jaiIsoCore()->noAlloc)
#define jaiPageBase      (jaiIsoCore()->pageBase)
#define jaiPageSpan      (jaiIsoCore()->pageSpan)
#define jaiSlabNext      (jaiIsoCore()->slabNext)
#define jaiSlabLeft      (jaiIsoCore()->slabLeft)
#define jaiSmallBin      (jaiIsoCore()->smallBin)
#define jaiPageCursor    (jaiIsoCore()->pageCursor)
#define jaiPageCursorFin (jaiIsoCore()->pageCursorFin)

#endif
