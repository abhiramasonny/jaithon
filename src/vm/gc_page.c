// Page space for small GC objects: bitmap-carved pages, per-class cursors and page sweeping.

#include <pthread.h>
#include <stdlib.h>
#include <sys/mman.h>

#include "vm/gc.h"
#include "vm/object/object.h"
#include "vm/vm.h"

#define gCarve           (jaiIsoCore()->pageCarve)
#define gEnd             (jaiIsoCore()->pageEnd)
#define gPool            (jaiIsoCore()->pagePool)
#define gLiveBytes       (jaiIsoCore()->pageLiveBytes)
#define gInUseAtBegin    (jaiIsoCore()->pageInUseAtBegin)

#if defined(__APPLE__)
#define JAI_PAGE_RESERVE_DEFAULT ((size_t)32 << 30)
#else
#define JAI_PAGE_RESERVE_DEFAULT ((size_t)8 << 30)
#endif

#define JAI_PAGE_HEADER_GRAINS                                                  \
    ((unsigned)(((sizeof(JaiPage) + 127u) & ~(size_t)127u) >> 4))

uint8_t       jaiPageKind[OBJ_TYPE_COUNT];

static bool     gPoison;
static unsigned gPrefetch;
static bool     gPagesOff;
static size_t   gReserve;

static uint64_t gPattern[JAI_SMALL_CLASSES + 1][JAI_PAGE_WORDS];
static uint32_t gCapacity[JAI_SMALL_CLASSES + 1];

static pthread_once_t gSpaceOnce = PTHREAD_ONCE_INIT;

static void buildPattern(unsigned cls) {
    unsigned n = 0;
    for (unsigned g = JAI_PAGE_HEADER_GRAINS; g + cls <= JAI_PAGE_GRAINS; g += cls) {
        gPattern[cls][g >> 6] |= (uint64_t)1 << (g & 63u);
        n++;
    }
    gCapacity[cls] = n;
}

static size_t reserveBytes(void) {
    const char *r = getenv("JAITHON_HEAP_RESERVE");
    if (r == NULL || r[0] == '\0') return JAI_PAGE_RESERVE_DEFAULT;
    unsigned long long n = strtoull(r, NULL, 10);
    size_t floor = (size_t)64 * JAI_PAGE_BYTES;
    if (n < floor) return floor;
    return (size_t)n & ~(size_t)(JAI_PAGE_BYTES - 1);
}

static void spaceOnce(void) {
    const char *e = getenv("JAITHON_GC_PAGES");
    gPagesOff = (e != NULL && e[0] == '0') ||
                getenv("JAITHON_SNAPSHOT_AUDIT") != NULL;
    if (gPagesOff) return;
    gPoison = getenv("JAITHON_GC_POISON") != NULL;
    {
        const char *pf = getenv("JAITHON_GC_PREFETCH");
        gPrefetch = pf != NULL ? (unsigned)atoi(pf) : 2u;
    }
    gReserve = reserveBytes();
    for (unsigned c = 1; c <= JAI_SMALL_CLASSES; c++) buildPattern(c);

    jaiPageKind[OBJ_STRING] = JAI_PAGE_PLAIN;
    jaiPageKind[OBJ_STRBUF] = JAI_PAGE_PLAIN;
    jaiPageKind[OBJ_BYTES] = JAI_PAGE_PLAIN;
    jaiPageKind[OBJ_TUPLE] = JAI_PAGE_PLAIN;
    jaiPageKind[OBJ_INSTANCE] = JAI_PAGE_PLAIN;
    jaiPageKind[OBJ_ENUM_VAL] = JAI_PAGE_PLAIN;
    jaiPageKind[OBJ_RANGE] = JAI_PAGE_PLAIN;
    jaiPageKind[OBJ_UPVALUE] = JAI_PAGE_PLAIN;
    jaiPageKind[OBJ_NATIVE] = JAI_PAGE_PLAIN;
    jaiPageKind[OBJ_BOUND] = JAI_PAGE_PLAIN;
    jaiPageKind[OBJ_ITER] = JAI_PAGE_PLAIN;
    jaiPageKind[OBJ_ENUM_CTOR] = JAI_PAGE_PLAIN;

    const char *f = getenv("JAITHON_GC_FIN_PAGES");
    if (!(f != NULL && f[0] == '0')) {
        jaiPageKind[OBJ_LIST] = JAI_PAGE_FIN;
        jaiPageKind[OBJ_DICT] = JAI_PAGE_FIN;
        jaiPageKind[OBJ_SET] = JAI_PAGE_FIN;
        jaiPageKind[OBJ_CLOSURE] = JAI_PAGE_FIN;
    }
}

void jaiPageSpaceInit(void) {
    static _Thread_local bool done;
    if (done) return;
    done = true;

    (void)pthread_once(&gSpaceOnce, spaceOnce);
    if (gPagesOff) return;

    size_t want = gReserve + JAI_PAGE_BYTES;
    void *raw = mmap(NULL, want, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANON | MAP_NORESERVE, -1, 0);
    if (raw == MAP_FAILED) return;
    jaiIsoCore()->pageRaw = (char *)raw;
    jaiIsoCore()->pageRawBytes = want;

    uintptr_t base = ((uintptr_t)raw + JAI_PAGE_BYTES - 1) &
                     ~(uintptr_t)(JAI_PAGE_BYTES - 1);
    gCarve = (char *)base;
    gEnd = (char *)base + gReserve;
    jaiPageBase = base;
    jaiPageSpan = gReserve;

    for (unsigned c = 0; c <= JAI_SMALL_CLASSES; c++) {
        jaiPageCursor[c].cls = (uint16_t)c;
        jaiPageCursorFin[c].cls = (uint16_t)c;
        jaiPageCursorFin[c].fin = 1;
    }
}

void jaiPageSpaceRelease(void) {
    JaiIsoCore *core = jaiIsoCore();
    if (core->pageRaw != NULL) munmap(core->pageRaw, core->pageRawBytes);
    core->pageRaw = NULL;
    core->pageRawBytes = 0;
    gCarve = NULL;
    gEnd = NULL;
    gPool = NULL;
    jaiPageBase = 0;
    jaiPageSpan = 0;
}

#define FOR_EACH_CURSOR(pc)                                                     \
    for (unsigned fi_ = 0; fi_ < 2u; fi_++)                                     \
        for (unsigned c_ = 1; c_ <= JAI_SMALL_CLASSES; c_++)                    \
            for (JaiPageCursor *pc = fi_ ? &jaiPageCursorFin[c_]                \
                                         : &jaiPageCursor[c_];                  \
                 pc != NULL; pc = NULL)

static JaiPage *newPage(JaiPageCursor *pc) {
    const unsigned cls = pc->cls;
    JaiPage *pg = gPool;
    if (pg != NULL) {
        gPool = pg->next;
    } else {
        if (gCarve == NULL || (size_t)(gEnd - gCarve) < JAI_PAGE_BYTES) return NULL;
        pg = (JaiPage *)(void *)gCarve;
        gCarve += JAI_PAGE_BYTES;
    }
    pg->cls = cls;
    pg->liveBlocks = 0;
    pg->fin = pc->fin;
    pg->gen = jaiIsoCore()->pageSweepGen;
    pg->next = pc->pages;
    pc->pages = pg;
    return pg;
}

static void finalizeDead(JaiPage *pg);
static void poisonFree(JaiPage *pg, unsigned cls);

static _Thread_local size_t sSweptLive;

static uint32_t sweepPage(JaiPage *pg) {
    if (pg->fin) finalizeDead(pg);
    uint32_t n = 0;
    for (unsigned w = 0; w < JAI_PAGE_WORDS; w++) {
        uint64_t m = pg->mark[w];
        pg->live[w] = m;
        pg->mark[w] = 0;
        n += (uint32_t)__builtin_popcountll(m);
    }
    pg->liveBlocks = n;
    pg->gen = jaiIsoCore()->pageSweepGen;
    sSweptLive += (size_t)n * pg->cls * 16u;
    if (gPoison) poisonFree(pg, pg->cls);
    return n;
}

static inline void sweepIfStale(JaiPage *pg) {
    if (JAI_UNLIKELY(pg->gen != jaiIsoCore()->pageSweepGen)) (void)sweepPage(pg);
}

static void *handOut(JaiPageCursor *pc, uint64_t m) {
    const unsigned cls = pc->cls;
    uint64_t take = m;
    pc->stash = 0;
    if (JAI_UNLIKELY(jaiGCLimit == 0)) {
        take = m & (~m + 1u);
        pc->stash = m & (m - 1u);
    }
    if (pc->fin) pc->page->inuse[pc->word] |= take;
    if (JAI_UNLIKELY(jaiGCMarking)) pc->page->mark[pc->word] |= take;
    unsigned n = (unsigned)__builtin_popcountll(take);
    pc->handedOut += n;
    jaiHeapBytes += (size_t)n * cls * 16u;
    vm.allocCount += n;
    pc->freeMask = take & (take - 1u);
    return pc->wordBase + ((size_t)__builtin_ctzll(take) << 4);
}

void *jaiPageRefill(JaiPageCursor *pc) {
    if (jaiPageSpan == 0 || jaiGCInCollect) return NULL;

    const unsigned cls = pc->cls;
    if (pc->stash != 0) return handOut(pc, pc->stash);
    const uint64_t *pat = gPattern[cls];
    JaiPage *pg = pc->page;
    unsigned w = pc->word + 1u;

    for (;;) {
        if (pg != NULL) {
            for (; w < JAI_PAGE_WORDS; w++) {
                uint64_t m = pat[w] & ~pg->live[w];
                if (m != 0) {
                    pc->page = pg;
                    pc->word = w;
                    pc->wordBase = (char *)pg + ((size_t)w << 10);
                    if (gPrefetch != 0 && w + gPrefetch < JAI_PAGE_WORDS) {
                        const char *ahead = pc->wordBase + ((size_t)gPrefetch << 10);
                        for (unsigned l = 0; l < 1024u; l += 128u)
                            __builtin_prefetch(ahead + l, 1, 3);
                    }
                    return handOut(pc, m);
                }
            }
        }
        pg = pc->nextPage;
        while (pg != NULL && (sweepIfStale(pg), pg->liveBlocks >= gCapacity[cls]))
            pg = pg->next;
        pc->nextPage = pg != NULL ? pg->next : NULL;
        if (pg == NULL) {
            pg = newPage(pc);
            if (pg == NULL) {
                pc->page = NULL;
                return NULL;
            }
        }
        w = 0;
    }
}

uint64_t jaiPageUnpopped(void) {
    uint64_t n = 0;
    if (jaiPageSpan == 0) return 0;
    FOR_EACH_CURSOR(pc) n += (uint64_t)__builtin_popcountll(pc->freeMask);
    return n;
}

static void resetCursor(JaiPageCursor *pc) {
    pc->freeMask = 0;
    pc->epochHi = (uint64_t)jaiGCEpoch << 32;
    pc->stash = 0;
    pc->wordBase = NULL;
    pc->page = NULL;
    pc->nextPage = pc->pages;
    pc->handedOut = 0;
    pc->word = 0;
}

static size_t retireCursors(bool keepCount) {
    size_t inUse = 0;
    const uint64_t epochHi = (uint64_t)jaiGCEpoch << 32;
    FOR_EACH_CURSOR(pc) {
        const unsigned cls = pc->cls;
        uint64_t unused = (uint64_t)__builtin_popcountll(pc->freeMask);
        if (pc->page != NULL) {
            if (pc->fin) pc->page->inuse[pc->word] &= ~pc->freeMask;
            pc->page->mark[pc->word] &= ~pc->freeMask;
        }
        uint64_t used = pc->handedOut - unused;
        inUse += (size_t)used * cls * 16u;
        jaiHeapAccountFreed((size_t)unused * cls * 16u);
        vm.allocCount -= unused;
        pc->freeMask = 0;
        pc->stash = 0;
        pc->handedOut = keepCount ? used : 0;
        pc->epochHi = epochHi;
    }
    return inUse;
}

void jaiPageCollectBegin(void) {
    if (jaiPageSpan == 0) return;
    gInUseAtBegin = gLiveBytes + retireCursors(false);
}

void jaiPageMarkEnd(void) {
    if (jaiPageSpan == 0) return;
    gInUseAtBegin += retireCursors(false);
}

static void poisonFree(JaiPage *pg, unsigned cls) {
    const uint64_t *pat = gPattern[cls];
    for (unsigned w = 0; w < JAI_PAGE_WORDS; w++) {
        uint64_t m = pat[w] & ~pg->live[w];
        while (m != 0) {
            unsigned g = (w << 6) + (unsigned)__builtin_ctzll(m);
            m &= m - 1;
            memset((char *)pg + ((size_t)g << 4), 0xDB, (size_t)cls << 4);
        }
    }
}

static void finalizeDead(JaiPage *pg) {
    for (unsigned w = 0; w < JAI_PAGE_WORDS; w++) {
        uint64_t dead = pg->inuse[w] & ~pg->mark[w];
        pg->inuse[w] = pg->mark[w];
        while (dead != 0) {
            unsigned g = (w << 6) + (unsigned)__builtin_ctzll(dead);
            dead &= dead - 1;
            jaiObjFinalize((Obj *)(void *)((char *)pg + ((size_t)g << 4)));
        }
    }
}

size_t jaiPageCollectEnd(void) {
    if (jaiPageSpan == 0) return 0;
    size_t liveBytes = 0;
    JaiPage *emptied = NULL;
    JaiPage **emptiedTail = &emptied;
    FOR_EACH_CURSOR(pc) {
        const unsigned cls = pc->cls;
        JaiPage **link = &pc->pages;
        while (*link != NULL) {
            JaiPage *pg = *link;
            if (pg->fin) finalizeDead(pg);
            uint32_t n = 0;
            for (unsigned w = 0; w < JAI_PAGE_WORDS; w++) {
                uint64_t m = pg->mark[w];
                pg->live[w] = m;
                pg->mark[w] = 0;
                n += (uint32_t)__builtin_popcountll(m);
            }
            pg->gen = jaiIsoCore()->pageSweepGen;
            if (n == 0) {
                *link = pg->next;
                if (gPoison) poisonFree(pg, cls);
                pg->cls = 0;
                pg->liveBlocks = 0;
                pg->fin = 0;
                pg->next = NULL;
                *emptiedTail = pg;
                emptiedTail = &pg->next;
                continue;
            }
            pg->liveBlocks = n;
            liveBytes += (size_t)n * cls * 16u;
            if (gPoison) poisonFree(pg, cls);
            link = &pg->next;
        }
        resetCursor(pc);
    }
    if (emptied != NULL) {
        *emptiedTail = gPool;
        gPool = emptied;
    }
    gLiveBytes = liveBytes;
    return gInUseAtBegin > liveBytes ? gInUseAtBegin - liveBytes : 0;
}

size_t jaiPageSpaceReset(void) {
    if (jaiPageSpan == 0) return 0;
    jaiPageCollectBegin();
    size_t inUse = gInUseAtBegin;
    FOR_EACH_CURSOR(pc) {
        JaiPage *pg = pc->pages;
        while (pg != NULL) {
            JaiPage *next = pg->next;
            memset(pg->mark, 0, sizeof pg->mark);
            if (pg->fin) finalizeDead(pg);
            memset(pg->live, 0, sizeof pg->live);
            memset(pg->inuse, 0, sizeof pg->inuse);
            pg->cls = 0;
            pg->fin = 0;
            pg->liveBlocks = 0;
            pg->next = gPool;
            gPool = pg;
            pg = next;
        }
        pc->pages = NULL;
        resetCursor(pc);
    }
    gLiveBytes = 0;
    gInUseAtBegin = 0;
    return inUse;
}

static _Thread_local unsigned sSweepFin, sSweepCls;
static _Thread_local JaiPage **sSweepLink;

void jaiPageSweepBegin(void) {
    if (jaiPageSpan == 0) return;
    jaiIsoCore()->pageSweepGen++;
    FOR_EACH_CURSOR(pc) resetCursor(pc);
    sSweptLive = 0;
    sSweepFin = 0;
    sSweepCls = 1;
    sSweepLink = &jaiPageCursor[1].pages;
}

bool jaiPageSweepStep(unsigned pages, size_t *freed) {
    if (jaiPageSpan == 0) return true;
    const uint32_t gen = jaiIsoCore()->pageSweepGen;
    while (sSweepFin < 2u) {
        JaiPageCursor *pc = sSweepFin ? &jaiPageCursorFin[sSweepCls] : &jaiPageCursor[sSweepCls];
        while (*sSweepLink != NULL) {
            JaiPage *pg = *sSweepLink;
            if (pg->gen == gen) {
                sSweepLink = &pg->next;
                continue;
            }
            if (sweepPage(pg) == 0 && pg != pc->page) {
                if (pc->nextPage == pg) pc->nextPage = pg->next;
                *sSweepLink = pg->next;
                pg->cls = 0;
                pg->fin = 0;
                pg->next = gPool;
                gPool = pg;
            } else {
                sSweepLink = &pg->next;
            }
            if (--pages == 0) return false;
        }
        if (++sSweepCls > JAI_SMALL_CLASSES) {
            sSweepCls = 1;
            sSweepFin++;
        }
        if (sSweepFin < 2u)
            sSweepLink = sSweepFin ? &jaiPageCursorFin[sSweepCls].pages
                                   : &jaiPageCursor[sSweepCls].pages;
    }
    gLiveBytes = sSweptLive;
    *freed = gInUseAtBegin > sSweptLive ? gInUseAtBegin - sSweptLive : 0;
    return true;
}

static _Thread_local void *sSavedBin[JAI_SMALL_CLASSES + 1];
static _Thread_local char *sSavedSlabNext;
static _Thread_local size_t sSavedSlabLeft;

void jaiPageNoAllocSwap(bool enter) {
    if (enter) {
        if (jaiPageSpan != 0) (void)retireCursors(true);
        memcpy(sSavedBin, jaiSmallBin, sizeof sSavedBin);
        memset(jaiSmallBin, 0, sizeof sSavedBin);
        sSavedSlabNext = jaiSlabNext;
        sSavedSlabLeft = jaiSlabLeft;
        jaiSlabLeft = 0;
        return;
    }
    for (unsigned c = 0; c <= JAI_SMALL_CLASSES; c++) {
        void *saved = sSavedBin[c];
        if (saved == NULL) continue;
        void **tail = &jaiSmallBin[c];
        while (*tail != NULL) tail = (void **)*tail;
        *tail = saved;
    }
    if (jaiSlabNext == sSavedSlabNext && jaiSlabLeft == 0) jaiSlabLeft = sSavedSlabLeft;
}

void jaiPageNoAllocRearm(void) {
    if (jaiPageSpan != 0) (void)retireCursors(true);
    for (unsigned c = 0; c <= JAI_SMALL_CLASSES; c++) {
        if (jaiSmallBin[c] == NULL) continue;
        void **tail = &jaiSmallBin[c];
        while (*tail != NULL) tail = (void **)*tail;
        *tail = sSavedBin[c];
        sSavedBin[c] = jaiSmallBin[c];
        jaiSmallBin[c] = NULL;
    }
    jaiSlabLeft = 0;
}
