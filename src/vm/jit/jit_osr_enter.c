/* jit_osr_enter.c -- entering an OSR form from a running frame: choosing or
 * compiling the head's form, waiting out cold and short sites, and resuming. */
#include "vm/jit/jit.h"

#include "vm/jit/jit_arm64.h"
#include "vm/jit/jit_field_read.h"
#include "vm/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <string.h>
#include "vm/jit/jit_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

typedef int64_t (*OsrFn)(Value *slots);
typedef int64_t (*OsrFnIter)(Value *slots, ObjIter *iter);

/* ---- A form compiled before its polymorphic site was ready ----------------
 *
 * The loop tier compiles on a timer tick, and a polymorphic site's inline
 * cache can only offer a way whose callee has compiled (emitInvokePic1). The
 * callees compile by CALL COUNT, so whether the tick lands before or after
 * them is a race: on tests/bench/poly_dispatch the same program compiled its
 * loop with 8 ways in some runs and 1 or 0 in others, and since a head's form
 * is kept for the rest of the run, those runs paid the descriptor on 7 calls
 * in 8 -- 400-490M cycles against 120-155M.
 *
 * So a form whose site came up short for a reason time can mend (a callee not
 * compiled, a class not yet on record) is remembered here, keyed by its entry
 * address -- unique for the life of the process, since the code arena is never
 * freed -- and re-compiled in place on a later entry, once more of the site's
 * ways have become usable. The check runs on loop ENTRY, not per iteration,
 * and only while some form is still short. Bounded: a form is re-compiled at
 * most OSR_UPGRADE_RETRIES times, so a site whose stragglers never compile
 * costs one count per entry and then nothing. */
#define OSR_UPGRADE_SITES   4
#define OSR_UPGRADE_FORMS   32
#define OSR_UPGRADE_RETRIES 3

typedef struct {
    int      site;      /* index of the InlineCache in the body's chunk */
    uint8_t  ways;      /* ways the form took */
    uint8_t  rkind;     /* the result kind every way had to return */
} OsrShortSite;

typedef struct {
    const uint8_t *code;   /* NULL: free */
    uint8_t        retries;
    uint8_t        nsites;
    uint16_t       entries;   /* entries checked since the form was compiled */
    OsrShortSite   sites[OSR_UPGRADE_SITES];
} OsrShortForm;

/* Entries after which a gain is taken even though the site's cache still
 * holds ways that are not usable (a callee the function tier refuses can stay
 * uncompiled for ever), and after which a record that never gained is let go
 * so that a stable form stops paying for the look. */
#define OSR_UPGRADE_PATIENCE 64
#define OSR_UPGRADE_GIVE_UP  4096

static OsrShortForm sShortForms[OSR_UPGRADE_FORMS];
static unsigned     sShortCount;     /* live entries, for the free fast path */
/* What the compile in progress has noted; attached to the form it installs. */
static OsrShortSite sPending[OSR_UPGRADE_SITES];
unsigned            sPendingCount;
static uint8_t      sPendingRetries;

bool jitPicUpgradeOn(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("JAITHON_JIT_PIC_UPGRADE");
        on = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return on != 0;
}

void jitOsrPicShort(int siteCache, unsigned ways, SlotKind rkind) {
    if (!jitPicUpgradeOn()) return;
    /* The measuring pass and the real one both get here; the last word wins. */
    for (unsigned i = 0; i < sPendingCount; i++) {
        if (sPending[i].site == siteCache) {
            sPending[i].ways  = (uint8_t)ways;
            sPending[i].rkind = (uint8_t)rkind;
            return;
        }
    }
    if (sPendingCount >= OSR_UPGRADE_SITES) return;
    sPending[sPendingCount].site  = siteCache;
    sPending[sPendingCount].ways  = (uint8_t)ways;
    sPending[sPendingCount].rkind = (uint8_t)rkind;
    sPendingCount++;
}

void osrShortAttach(const uint8_t *code) {
    if (sPendingCount == 0 || sPendingRetries >= OSR_UPGRADE_RETRIES) return;
    for (unsigned i = 0; i < OSR_UPGRADE_FORMS; i++) {
        if (sShortForms[i].code != NULL) continue;
        sShortForms[i].code    = code;
        sShortForms[i].entries = 0;
        sShortForms[i].retries = sPendingRetries;
        sShortForms[i].nsites  = (uint8_t)sPendingCount;
        memcpy(sShortForms[i].sites, sPending,
               sizeof sPending[0] * sPendingCount);
        sShortCount++;
        return;
    }
}

static OsrShortForm *osrShortFind(const uint8_t *code) {
    for (unsigned i = 0; i < OSR_UPGRADE_FORMS; i++) {
        if (sShortForms[i].code == code) return &sShortForms[i];
    }
    return NULL;
}

static void osrShortDrop(OsrShortForm *s) {
    s->code = NULL;
    sShortCount--;
}

/* ---- A callee that is about to compile --------------------------------------
 *
 * The same race from the other side. A loop whose tick lands in its first few
 * dozen iterations meets callees that are being called every iteration and
 * have not yet reached the function tier's threshold. The form compiled then
 * reaches them the slow way -- a method through jitInvokeMethod and C glue, a
 * global by interpreting from the call onward every iteration -- and keeps
 * doing so for the rest of the run, because a loop that never exits is never
 * entered again to be replaced. Measured: object_dispatch 918M cycles under
 * JAITHON_JIT_TICK_US=50 against ~450M, and a probe loop calling one method
 * and one global 1.20G against 0.32G, the slow outcome in about one default
 * run in ten as well.
 *
 * So the compile waits instead: it declines, and the interpreter runs the loop
 * until the next tick, by which time a callee called every iteration has
 * compiled. Only a callee that is plainly on its way -- called at least once,
 * below its threshold, not refused -- is waited for, a head waits at most
 * OSR_COLD_WAITS times, and a wait is not charged to the head's compile
 * attempts. JAITHON_JIT_OSR_COLD_WAIT=0 compiles the slow form at once. */
#define OSR_COLD_WAITS 24
#define OSR_COLD_HEADS 32

typedef struct {
    const ObjFunction *fn;       /* identity only, never dereferenced */
    uint32_t           top;
    uint8_t            waits;
    const ObjFunction *callee;   /* what the last wait was for: identity only */
    uint16_t           lastCount;   /* its entryCount then */
} OsrColdHead;

static OsrColdHead sColdHeads[OSR_COLD_HEADS];
static unsigned    sColdNext;
/* Set by an arm that chose to wait; read by the compile driver. */
bool               sColdWaited;
/* The head the compile in progress belongs to, for the arm to consult. */
static OsrColdHead *sColdCur;
/* Cleared for an attempt whose head has spent its waits. */
static bool        sColdMayWait;

static bool osrColdWaitOn(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("JAITHON_JIT_OSR_COLD_WAIT");
        on = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return on != 0;
}

/* JAITHON_JIT_OSR_BACKOFF=0 retries a failed loop head on every tick until
 * its budget is spent, as before. See jaiJitEnterOsr. */
static bool osrBackoffOn(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("JAITHON_JIT_OSR_BACKOFF");
        on = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return on != 0;
}

bool jitOsrColdWait(Emit *e, const ObjFunction *cfn) {
    if (!e->osr || e->inlining || !sColdMayWait || cfn == NULL) return false;
    if (cfn->jitFunc != NULL || cfn->jitRefused) return false;
    /* The compile is attempted on the call AFTER the count reaches the
     * threshold, so a count at the threshold with no attempt yet is the
     * closest a callee gets to compiling, not a sign it never will. */
    if (cfn->entryCount == 0) return false;
    uint32_t thr = jaiJitThreshold(cfn);
    if (cfn->entryCount >= thr && cfn->jitAttempts != 0) {
        return false;
    }
    /* A wait is a whole compile attempt thrown away, so it is only worth
     * paying while the callee is plainly about to cross its threshold: after
     * the first two waits -- free, because the first iterations of a loop
     * are slow while its callees' caches fill and they compile, so two ticks
     * can land inside one -- the calls it made since the last look have to
     * cover what is left in about two more ticks. A callee called once per iteration of a loop
     * whose iterations are slow -- dict_iter's, each summing a dict -- would
     * otherwise be waited for tick after tick while the loop runs
     * interpreted. */
    OsrColdHead *h = sColdCur;
    if (h != NULL) {
        if (h->waits >= 2 && h->callee == cfn) {
            unsigned now  = cfn->entryCount;
            unsigned made = now > h->lastCount ? now - h->lastCount : 0;
            unsigned left = thr > now ? thr - now : 0;
            if (left > 2u * made + 2u) {
                if (getenv("JAI_JIT_WHY")) {
                    fprintf(stderr, "[jit] osr: not waiting for %s: %u calls "
                            "since the last look, %u to go\n",
                            cfn->name ? cfn->name->chars : "?", made, left);
                }
                return false;
            }
        }
        h->callee = cfn;
        h->lastCount = cfn->entryCount;
    }
    sColdWaited = true;
    e->whyNot = "a callee still on its way to compiling";
    return true;
}

/* A head that has already waited for a callee and may wait again: the next
 * look at it is likely another wait, which is not a failure. Looks only; a
 * head with no record has never waited. */
static bool osrColdWaiting(const ObjFunction *fn, uint32_t top) {
    if (!osrColdWaitOn()) return false;
    for (unsigned i = 0; i < OSR_COLD_HEADS; i++) {
        if (sColdHeads[i].fn == fn && sColdHeads[i].top == top) {
            return sColdHeads[i].waits > 0 &&
                   sColdHeads[i].waits < OSR_COLD_WAITS;
        }
    }
    return false;
}

static OsrColdHead *osrColdHead(const ObjFunction *fn, uint32_t top) {
    for (unsigned i = 0; i < OSR_COLD_HEADS; i++) {
        if (sColdHeads[i].fn == fn && sColdHeads[i].top == top) {
            return &sColdHeads[i];
        }
    }
    OsrColdHead *h = &sColdHeads[sColdNext++ % OSR_COLD_HEADS];
    h->fn = fn;
    h->top = top;
    h->waits = 0;
    h->callee = NULL;
    h->lastCount = 0;
    return h;
}

/* How many of a site's ways a compile could take NOW: the cheap half of
 * emitInvokePic1's filter, the half that changes with time. A way that passes
 * this and then fails jitPic1Admissible costs one wasted compile, which the
 * retry bound caps. */
static unsigned osrSiteUsableWays(const ObjFunction *fn, const OsrShortSite *s,
                                  unsigned *recorded) {
    *recorded = 0;
    if (fn->chunk.caches == NULL || s->site < 0 || s->site >= fn->chunk.cacheCount) {
        return 0;
    }
    const InlineCache *ic = &fn->chunk.caches[s->site];
    *recorded = (unsigned)ic->count;
    unsigned n = 0;
    for (int w = 0; w < ic->count && w < JAI_IC_WAYS; w++) {
        if (ic->payload[w] != 0) continue;
        Value cv = ic->cached[w];
        if (!IS_CLOSURE(cv)) continue;
        ObjFunction *cf = AS_CLOSURE(cv)->fn;
        if (cf->jitFunc == NULL) continue;
        if (cf->jitReturnKind != s->rkind || cf->jitReturnShape != 0) continue;
        ObjClass *cc = NULL;
        if (!jaiClassForShape(ic->shapeId[w], &cc) || cc == NULL) continue;
        n++;
    }
    return n;
}

/* The record for `form` if it is short and worth compiling again now; NULL
 * otherwise. A site that has gained ways is taken at once when every way its
 * cache records is usable -- the cache filled and its callees caught up --
 * and otherwise only after OSR_UPGRADE_PATIENCE entries, so a warm-up that
 * lands the stragglers one at a time costs one re-compile, not one each. */
static OsrShortForm *osrShortReady(const ObjFunction *fn, const JaiOsrForm *form) {
    if (sShortCount == 0) return NULL;
    OsrShortForm *s = osrShortFind(form->code);
    if (s == NULL) return NULL;
    if (s->entries < UINT16_MAX) s->entries++;
    bool gained = false, settled = true;
    for (unsigned i = 0; i < s->nsites; i++) {
        unsigned recorded = 0;
        unsigned usable = osrSiteUsableWays(fn, &s->sites[i], &recorded);
        if (usable > s->sites[i].ways) gained = true;
        if (usable < recorded) settled = false;
    }
    if (gained && (settled || s->entries >= OSR_UPGRADE_PATIENCE)) return s;
    if (s->entries >= OSR_UPGRADE_GIVE_UP) osrShortDrop(s);
    return NULL;
}

/* Whether this form's PINNED STORAGES describe the lists in hand.
 *
 * Storage takes part in choosing a form, not merely in admitting one. A form
 * pinned to F64 is not WRONG for a boxed list -- it simply does not apply --
 * and rejecting it after it has already been selected leaves the head with
 * nothing, for ever: the search below breaks on the first (top, iterKind)
 * match, so a second form for the other storage is never compiled. One
 * jaiListBox -- a sort, a slice assignment, an int put into a `list[float]` --
 * then cost that loop its compiled form for the rest of the program. Skipping
 * the form here instead lets the head compile another one. */
static bool osrFormStorageFits(const JaiOsrForm *form, const Value *slots,
                               uint8_t iterKind, uint8_t elemStg) {
    if ((iterKind == 2 || iterKind == 5) && form->iterStg != LIST_STG_ANY &&
        form->iterStg != elemStg) {
        return false;
    }
    for (unsigned i = 0; i < form->slots; i++) {
        uint8_t want = (uint8_t)(form->kinds[i] >> 4);
        if (want == LIST_STG_ANY) continue;
        if ((SlotKind)(form->kinds[i] & 0x0Fu) != SLOT_LIST) continue;
        if (!IS_LIST(slots[i])) return false;
        if (AS_LIST(slots[i])->stg != want) return false;
        /* A form compiled over a long boxed list, entered with a short one:
         * the region's appends through an alias could unbox it under the
         * pin (see compileOsrOnce). */
        if (want == LIST_STORE_BOXED && jitListShapeable(slots[i])) {
            return false;
        }
    }
    return true;
}

/* The objects an OSR form kept as fields only (jit_sink.c), built now that
 * everything the form handed back is in the frame and on the stack, where the
 * collector can see it. A sink's fields are ints and floats, so the record
 * holds nothing it has to. Called only for a form that returned
 * JIT_OSR_SUNK_RET, and out of line, so no other loop pays for it. */
__attribute__((noinline))
static void osrMaterializeSinks(Value *slots, Value *stack, unsigned nstack) {
    int64_t n = gDeopt.sinkCount;
    gDeopt.sinkCount = 0;
    for (int64_t j = 0; j < n && j < (int64_t)JIT_MAX_SINK; j++) {
        if (gDeopt.sinks[j].live == 0) continue;
        ObjInstance *inst = jaiInstanceNew(gDeopt.sinks[j].cls);
        for (int64_t f = 0; f < gDeopt.sinks[j].nfields &&
                            f < (int64_t)inst->fieldCount; f++) {
            inst->fields[f] = gDeopt.sinks[j].fields[f];
        }
        slots[gDeopt.sinks[j].local] = OBJ_VAL(inst);
    }
    uint64_t mask = (uint64_t)gDeopt.sinkStackMask;
    gDeopt.sinkStackMask = 0;
    if (stack == NULL) return;
    for (unsigned i = 0; i < nstack && i < 32u; i++) {
        for (unsigned j = 0; j < JIT_MAX_SINK; j++) {
            if ((mask >> (i + 32u * j)) & 1u) {
                stack[i] = slots[gDeopt.sinks[j].local];
            }
        }
    }
}

int jaiJitEnterOsr(ObjClosure *closure, uint32_t top, uint32_t *resumeAt) {
    ObjFunction *fn = closure->fn;
    CallFrame *frame = &vm.frames[vm.frameCount - 1];
    /* A for-loop head keeps its iterator on the stack. Only a range from zero
     * in unit steps is taken, because that is what makes the yielded value the
     * index and lets the body run against a plain counter. */
    bool pairTop = top < (uint32_t)fn->chunk.count &&
                   fn->chunk.code[top] == OP_FOR_ITER_PAIR;
    bool hasIter = pairTop ||
                   (top < (uint32_t)fn->chunk.count &&
                    fn->chunk.code[top] == OP_FOR_ITER_BIND);
    ObjIter *iter = NULL;
    uint8_t iterKind = 0;
    Value elemSample = NULL_VAL;
    bool  elemMixed = false;
    uint8_t elemStg = (uint8_t)LIST_STORE_BOXED;
    if (hasIter) {
        if (vm.stackTop <= frame->slots)
            return osrNo(fn, top, "a for-loop head with an empty stack");
        Value it = vm.stackTop[-1];
        if (!IS_ITER(it))
            return osrNo(fn, top, "a for-loop head whose stack top is not an iterator");
        iter = AS_ITER(it);
        if (pairTop) {
            if (iter->kind == ITER_LIST_ENUM && IS_LIST(iter->source) &&
                jaiLazyEnumerateOn()) {
                ObjList *esrc = AS_LIST(iter->source);
                int eat = (int)iter->index;
                if (eat < 0 || eat >= esrc->count) {
                    return osrNo(fn, top,
                                 "an enumerate loop already past its last "
                                 "element");
                }
                if (esrc->stg != LIST_STORE_BOXED) {
                    return osrNo(fn, top,
                                 "an enumerate snapshot that is not boxed");
                }
                if (!jitListHeadSample(esrc, eat, &elemSample, &elemMixed)) {
                    return osrNo(fn, top,
                                 "an enumerate loop whose elements are too "
                                 "often null");
                }
                elemStg = (uint8_t)LIST_STORE_BOXED;
                iterKind = 5;
            } else if (iter->kind == ITER_DICT_ITEMS && IS_DICT(iter->source)) {
                elemSample = iter->source;
                iterKind = 3;
            } else if (jitPairListOn() && iter->kind == ITER_LIST &&
                       IS_LIST(iter->source)) {
                ObjList *psrc = AS_LIST(iter->source);
                int pat = (int)iter->index;
                if (pat < 0 || pat >= psrc->count) {
                    return osrNo(fn, top,
                                 "a pair loop already past its last element");
                }
                Value pel = jaiListGet(psrc, pat);
                if (!IS_TUPLE(pel) || AS_TUPLE(pel)->count != 2) {
                    return osrNo(fn, top,
                                 "a pair loop over a list of something other "
                                 "than 2-tuples");
                }
                {
                    const ObjTuple *st = AS_TUPLE(pel);
                    if (IS_NULL(st->items[0]) || IS_NULL(st->items[1])) {
                        return osrNo(fn, top,
                                     "a pair loop whose sampled tuple holds "
                                     "a null component");
                    }
                    int scan = psrc->count < 1024 ? psrc->count : 1024;
                    int pnulls = 0, pother = 0;
                    for (int i = 0; i < scan; i++) {
                        Value v = jaiListGet(psrc, i);
                        if (!IS_TUPLE(v) || AS_TUPLE(v)->count != 2) {
                            pother++;
                            continue;
                        }
                        for (unsigned c = 0; c < 2; c++) {
                            Value w = AS_TUPLE(v)->items[c];
                            if (IS_NULL(w)) pnulls++;
                            else if (w.type != st->items[c].type) pother++;
                        }
                    }
                    if (pnulls * 64 > scan) {
                        return osrNo(fn, top,
                                     "a pair loop whose tuple components are "
                                     "too often null");
                    }
                    if (pother * 64 > scan) {
                        return osrNo(fn, top,
                                     "a pair loop whose tuple components too "
                                     "often change kind");
                    }
                }
                elemSample = pel;
                elemStg = psrc->stg;
                iterKind = 4;
            } else {
                return osrNo(fn, top,
                             iter->kind == ITER_LIST_ENUM
                                 ? "a pair loop over an enumerate snapshot, "
                                   "with the lazy enumerate switched off"
                             : iter->kind == ITER_LIST
                                 ? "a pair loop over a list, with the list "
                                   "pair head switched off"
                             : (iter->kind == ITER_USER ||
                                iter->kind == ITER_TRAIT)
                                 ? "a pair loop over a user iterator"
                                 : "a pair loop over something other than a "
                                   "live dict view or a list of 2-tuples");
            }
        } else if (iter->kind == ITER_RANGE && IS_RANGE(iter->source)) {
            /* Unit steps only -- that is what makes the yielded value start
             * plus the index. The start need not be 0; it is loaded at entry. */
            if (AS_RANGE(iter->source)->step != 1)
                return osrNo(fn, top, "a range with a step other than 1");
            /* Compiled head runs on `start + index` in one register, so the limit is biased by the start too (see
             * osrReserved). `limit` saturates at INT64_MAX for a range spanning the whole type, and a biased limit that wrapped would compare the wrong way round -- such a loop is left to the interpreter. */
            {
                int64_t biased;
                if (__builtin_add_overflow(AS_RANGE(iter->source)->start,
                                           iter->limit, &biased)) {
                    return osrNo(fn, top,
                                 "a range whose start-biased limit overflows");
                }
            }
            iterKind = 1;
        } else if (iter->kind == ITER_LIST && IS_LIST(iter->source)) {
            ObjList *src = AS_LIST(iter->source);
            /* Element the loop is about to bind, taken from the list itself: reading the loop variable's slot
             * instead gives whatever the previous iteration left there (nothing on the first entry), aiming the kind guard at the wrong type -- what crashed the first attempt at this. */
            int at = (int)iter->index;
            if (at < 0 || at >= src->count)
                return osrNo(fn, top, "a list loop already past its last element");
            elemStg = src->stg;
            iterKind = 2;
            /* Whether the list holds one class or several (jitListHeadSample,
             * which the enumerate head and the function tier's enumerate arm
             * share) -- and whether a `list[T?]` holds nulls beside its
             * instances. The element guard this form emits is a tag check
             * against VAL_OBJ, so a null bails out of the compiled loop -- and
             * the loop is re-entered on the next element, so the bail is paid
             * per null and not once.
             *
             * Refusing on PRESENCE is the obvious answer and it is the wrong
             * one; the question is DENSITY. Same probe throughout -- a 2M
             * list[Node?], twenty passes of
             * `for x in xs { if x is null { t += 1 } }`, whole process, best
             * of three alternating runs under scripts/gpu_lock.sh:
             *
             *                    no nulls   1 in 3    1 in 1000
             *   declined            635       661        661
             *   no refusal          223     11604        296
             *   refuse on presence  219       661        661
             *   refuse past 1/64    223       662        280
             *
             * One null in three costs 17.6x with no refusal at all, which is
             * why a refusal has to exist. One null in a thousand is 2.36x
             * FASTER pinned than interpreted, which is what refusing on
             * presence throws away. The threshold keeps both ends.
             *
             * The proper fix is to widen the element to SLOT_MAYBE_INST so
             * the guard accepts a null and no bail happens at all, which
             * would retire this whole test. Until then, this. */
            if (!jitListHeadSample(src, at, &elemSample, &elemMixed)) {
                return osrNo(fn, top, "a list loop whose elements are too often null");
            }
        } else if (iter->kind == ITER_STRING && IS_STRING(iter->source) &&
                   jitStringHead()) {
            /* The head steps ASCII inline and DEOPTS on a byte >= 0x80, so the
             * question a new head owes is density, not presence
             * (a-new-loop-head-needs-a-density-census): a bail leaves the
             * compiled loop and re-enters it, so a string that is mostly
             * multi-byte would pay that per character and come out slower than
             * refusing outright.
             *
             * Same 1-in-64 threshold the list head uses for nulls, and for the
             * same reason: source text, identifiers, JSON keys and log lines
             * are ASCII with the occasional accent, while text that is mostly
             * non-ASCII is better left to the interpreter's decoder. Sampled
             * from the CURRENT index forward, because that is the part the
             * compiled loop will actually walk. */
            ObjString *src = AS_STRING(iter->source);
            int64_t at = iter->index;
            if (at < 0 || at >= (int64_t)src->length)
                return osrNo(fn, top, "a string loop already past its last byte");
            int64_t scan = (int64_t)src->length - at;
            if (scan > 4096) scan = 4096;
            int64_t wide = 0;
            for (int64_t i = 0; i < scan; i++)
                if ((unsigned char)src->chars[at + i] >= 0x80u) wide++;
            if (wide * 64 > scan)
                return osrNo(fn, top, "a string loop that is mostly non-ASCII");
            {
                ObjString *empty = jaiStringIntern("", 0);
                if (empty == NULL)
                    return osrNo(fn, top, "no interned empty string to sample");
                elemSample = OBJ_VAL((Obj *)empty);
            }
            iterKind = 6;
        } else {
            return osrNo(fn, top, "an iterator kind with no loop-head arm");
        }
    }

    JaiOsrForm *form = NULL;
    for (unsigned i = 0; i < fn->osrCount; i++) {
        /* Kind as well as offset: a form compiled for a range head, entered with a list iterator, would read
          * ObjRange::start out of an ObjList -- `for x in cond ? xs : 0..n` is enough to arrange it. */
        if (fn->osrForms[i].top == top &&
            fn->osrForms[i].iterKind == iterKind &&
            osrFormStorageFits(&fn->osrForms[i], frame->slots, iterKind,
                               elemStg)) {
            form = &fn->osrForms[i];
            break;
        }
    }
    if (form == NULL) {
        if (fn->osrRefused)
            return osrNo(fn, top, "the tier has given up on this body's loops");
        if (fn->osrCount >= osrFormCap())
            return osrNo(fn, top, "no room left to record another loop form");
        /* This head's own share of the budget. See ObjFunction::osrMissTop for
         * why the count cannot be per function: the first loop to run spends
         * it, and every later loop in the same body is then refused a look. */
        unsigned miss = fn->osrMissCount;
        for (unsigned i = 0; i < fn->osrMissCount; i++) {
            if (fn->osrMissTop[i] == top) { miss = i; break; }
        }
        if (miss < osrFormCap() && fn->osrMissAttempts[miss] >= 5 * osrFormCap()) {
            /* This head is spent; other heads in the same body are not. */
            return osrNo(fn, top, "this loop head is out of compile attempts");
        }
        /* The whole body first, then just the part before the first
         * `continue`.
         *
         * A body that reaches past a `continue` is the one worth having --
         * without it the tail runs interpreted and a loop whose `continue`
         * rarely fires is twenty times slower than the same loop written with
         * an `if`. But the tail can also hold something the tier will not
         * compile, an uncompiled callee most often, and then the whole loop
         * declines and NOTHING is compiled. tests/bench's contour follower is
         * exactly that shape. So the prefix stays as the fallback: some of the
         * loop compiled beats none of it.
         *
         * A head that has failed is retried only after 1, 2, 4, 8, 16 and 32
         * failures, and every tick in between is charged as a failure without
         * the walk -- so the head retires on the same tick it always did, and
         * a late fact still gets a look within twice the wait. Each attempt
         * is up to four variants of three retries; the retries skipped were
         * 31ms of the tier's ~86ms on `check --no-cache lib/jaithon`. It is a
         * trade, not free: a head that would have compiled on a skipped tick
         * waits for the next power of two, and if its loop is gone by then it
         * is never compiled -- a few heads per run on the compiler workloads,
         * inside their run-to-run OSR noise. A head that has waited for a
         * cold callee and has waits left is not backed off: a wait is never
         * charged, so charging the tick it would have waited on would retire
         * it early. */
        bool built = false;
        bool backedOff = false;
        if (miss < fn->osrMissCount && osrBackoffOn()) {
            unsigned failed = fn->osrMissAttempts[miss];
            backedOff = failed != 0 && (failed & (failed - 1u)) != 0 &&
                        !osrColdWaiting(fn, top);
        }
        if (backedOff) {
            (void)osrNo(fn, top, "backing off: retried after 1, 2, 4, 8... "
                                 "failures");
        } else {
            sPendingRetries = 0;
            OsrColdHead *cold = osrColdWaitOn() ? osrColdHead(fn, top) : NULL;
            sColdMayWait = cold != NULL && cold->waits < OSR_COLD_WAITS;
            sColdCur = cold;
            built = compileOsrAny(closure, top, frame->slots, iterKind,
                                  elemSample, elemMixed, elemStg);
            bool waited = !built && sColdWaited;
            sColdMayWait = false;
            sColdCur = NULL;
            sColdWaited = false;
            if (waited) {
                cold->waits++;
                return osrNo(fn, top, "waiting for a callee to compile");
            }
        }
        if (!built) {
            /* Inlining widens live ranges; a loop that will not fit with it
             * may fit without, and a compiled call beats no compile at all. */
            if (miss == fn->osrMissCount && miss < osrFormCap()) {
                fn->osrMissTop[miss]      = top;
                fn->osrMissAttempts[miss] = 0;
                fn->osrMissCount++;
            }
            if (miss < osrFormCap()) fn->osrMissAttempts[miss]++;
            /* The whole-function backstop, for a body with more uncompilable
             * heads than the table holds: without it those heads share the
             * untracked path and would be retried for the life of the run. */
            if (++fn->osrAttempts >= 5 * osrFormCap() * osrFormCap()) {
                fn->osrRefused = true;
            } else if (fn->osrMissCount >= osrFormCap()) {
                bool allSpent = true;
                for (unsigned i = 0; i < osrFormCap(); i++) {
                    if (fn->osrMissAttempts[i] < 5 * osrFormCap()) {
                        allSpent = false;
                        break;
                    }
                }
                if (allSpent) fn->osrRefused = true;
            }
            /* The compile printed its own reason on the way out. What it could
             * not know is whether that was the attempt that retired the body,
             * which is the difference between a loop that will be tried again
             * and one nothing will look at for the rest of the run. */
            if (fn->osrRefused) {
                return osrNo(fn, top,
                             "that attempt retired this body's loops for good");
            }
            return 0;
        }
        form = &fn->osrForms[fn->osrCount - 1];
    } else {
        OsrShortForm *shortf = osrShortReady(fn, form);
        if (shortf != NULL) {
            /* Re-compile in place: the new form takes the old one's index, so
             * a caller holding `form` (the back edge in vm.c) still names
             * this head's form, and on failure the old one is put back
             * exactly as it was. Either way the old record is spent. */
            uint8_t tries = shortf->retries;
            osrShortDrop(shortf);
            unsigned idx  = (unsigned)(form - fn->osrForms);
            unsigned last = (unsigned)fn->osrCount - 1u;
            JaiOsrForm old = *form;
            if (idx != last) fn->osrForms[idx] = fn->osrForms[last];
            fn->osrCount--;
            sPendingRetries = (uint8_t)(tries + 1u);
            sColdMayWait = false;
            bool ok = compileOsrAny(closure, top, frame->slots, iterKind,
                                    elemSample, elemMixed, elemStg);
            sPendingRetries = 0;
            if (ok) {
                JaiOsrForm fresh = fn->osrForms[last];
                if (idx != last) fn->osrForms[last] = fn->osrForms[idx];
                fn->osrForms[idx] = fresh;
            } else {
                if (idx != last) fn->osrForms[last] = fn->osrForms[idx];
                fn->osrForms[idx] = old;
                fn->osrCount++;
            }
            if (getenv("JAI_JIT_WHY")) {
                fprintf(stderr, "[jit] osr %s at %u re-compiled for a site that "
                        "gained ways: %s\n", jitFnLabel(fn), top,
                        ok ? "replaced" : "kept the old form");
            }
            form = &fn->osrForms[idx];
        }
    }
    if (fn->module == NULL || fn->module->version != fn->jitOsrModuleVersion)
        return osrNo(fn, top, "the form was compiled against an older module");

    /* Every slot must still hold what it held when this was compiled. */
    for (unsigned i = 0; i < form->slots; i++) {
        Value v = frame->slots[i];
        SlotKind want = (SlotKind)(form->kinds[i] & 0x0Fu);
        if (want == SLOT_MAYBE_INST) {
            if (!IS_NULL(v) && !IS_INSTANCE(v))
                return osrNoSlot(fn, top, i, want, v);
            continue;
        }
        /* The same check without the class. `default` used to admit this kind
         * on the premise that an unnamed slot is never read, which is false
         * here: the prologue loads every slot with a register home eight bytes
         * wide. A slot compiled as object-or-null and entered holding an int
         * would put that int in the home, `== null` would compare it against
         * zero and call 7 non-null, and the first tag written off that payload
         * says VAL_OBJ for a pointer of 7. Exactly what the SLOT_OBJ arm below
         * records having been fixed once for the neighbouring kind. */
        if (want == SLOT_MAYBE_OBJ) {
            if (!IS_NULL(v) && !IS_OBJ(v))
                return osrNoSlot(fn, top, i, want, v);
            continue;
        }
        switch (want) {
        case SLOT_INT:   if (!IS_INT(v))   return osrNoSlot(fn, top, i, want, v); break;
        case SLOT_FLOAT: if (!IS_FLOAT(v)) return osrNoSlot(fn, top, i, want, v); break;
        case SLOT_BOOL:  if (!IS_BOOL(v))  return osrNoSlot(fn, top, i, want, v); break;
        /* Storage is settled by osrFormStorageFits, which ran as part of
         * choosing this form: a body compiled against a boxed list reads a
         * Value every sixteen bytes, and the same body entered holding a
         * `list[int]` would read two elements as one tagged pair. */
        case SLOT_LIST:  if (!IS_LIST(v))  return osrNoSlot(fn, top, i, want, v); break;
        case SLOT_INST:  if (!IS_INSTANCE(v)) return osrNoSlot(fn, top, i, want, v); break;
        /* jitArgIn (function tier) has always checked this; the loop tier let it through via `default`, so a
         * slot compiled as "some object" could be entered holding an int and have its payload read as a pointer. Unexercised until something emitted a load off such a slot (the invoke arm's receiver guard, below). */
        case SLOT_OBJ:   if (!IS_OBJ(v))   return osrNoSlot(fn, top, i, want, v); break;
        default: break;   /* opaque: never read */
        }
    }

    /* And it must be the same CLASS, not merely an instance. The kind check
     * above passes any instance; the compiled code reads fields at slot indices
     * baked in from one particular class. */
    for (unsigned i = 0; i < form->shapeCount; i++) {
        Value v = frame->slots[form->shapeSlot[i]];
        if (IS_NULL(v)) continue;    /* SLOT_MAYBE_INST, and it is the null */
        if (!IS_INSTANCE(v))
            return osrNo(fn, top, "a slot pinned to a class no longer holds an instance");
        ObjClass *klass = AS_INSTANCE(v)->klass;
        if (klass == NULL || klass->shapeId != form->shapeId[i])
            return osrNo(fn, top, "a slot pinned to a class now holds a different one");
    }

    gDeopt.nstack = 0;
    gDeopt.base = 0;
    /* Cleared on every entry: a protected call's throw-ip trampoline sets it
     * on the raise path, and the -2 branch below reads it. Any other exit
     * leaves it clear so vmThrow falls back to the faulting instruction. */
    gJitThrowIp = -1;
    /* An OSR form's locals ARE the frame slots and its stub writes none, so
     * nothing here fills the mask -- clear it rather than leave the last
     * function-tier stub's behind for whoever reads the record next. */
    gDeopt.skipLocals = 0;
    int64_t at = ((OsrFnIter)(uintptr_t)form->code)(frame->slots, iter);
    /* One compare for all three rare cases: -1, -2, and a form that sank a
     * local (JIT_OSR_SUNK_RET on whatever it returns). A loop that sinks
     * nothing pays nothing more per exit than it did before sinking existed;
     * a clear of the record before every entry and a scan after every exit
     * had cost such a loop ~36 instructions an exit, and one that leaves its
     * region every iteration pays that millions of times. */
    bool sunk = false;
    if (JAI_UNLIKELY((uint64_t)at > (uint64_t)UINT32_MAX)) {
        if (at > 0) {
            sunk = true;
            at -= JIT_OSR_SUNK_RET;
        }
        if (at == -1 || at == -2) {
            if (sunk) osrMaterializeSinks(frame->slots, NULL, 0);
            if (at == -1)
                return osrNo(fn, top, "the compiled loop bailed out at entry");
            /* A protected call raised: throw from the call's own offset so
             * the unwinder finds the in-function handler. Any other raise
             * leaves the loop-head ip, which correctly propagates out of
             * the frame. */
            if (gJitThrowIp >= 0 && gJitThrowIp < fn->chunk.count)
                frame->ip = fn->chunk.code + gJitThrowIp;
            return 2;                    /* an exception is pending */
        }
    }
    if (gDeopt.base != 0) vm.stackTop--;   /* the exhausted iterator */
    Value *pushed = vm.stackTop;
    for (int64_t i = 0; i < gDeopt.nstack; i++) *vm.stackTop++ = gDeopt.stack[i];
    if (JAI_UNLIKELY(sunk))
        osrMaterializeSinks(frame->slots, pushed, (unsigned)gDeopt.nstack);
    *resumeAt = (uint32_t)at;
    return 1;
}

#else

/* 0 is "declined", so the interpreter runs the loop itself. */
int jaiJitEnterOsr(ObjClosure *closure, uint32_t top, uint32_t *resumeAt) {
    (void)closure; (void)top; (void)resumeAt; return 0;
}

#endif /* __aarch64__ || __arm64__ */
