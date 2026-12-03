// Entering an OSR form from a running frame: choosing or compiling the head's form,
// waiting out cold and short sites, and resuming.
#include "vm/jit/jit.h"

#include "vm/jit/jit_arm64.h"
#include "vm/jit/jit_field_read.h"
#include "vm/bytecode/verify.h"
#include "vm/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <string.h>
#include "vm/jit/jit_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

typedef int64_t (*OsrFn)(Value *slots);
typedef int64_t (*OsrFnIter)(Value *slots, ObjIter *iter);

#define OSR_UPGRADE_SITES   4
#define OSR_UPGRADE_FORMS   32
#define OSR_UPGRADE_RETRIES 3

typedef struct {
    int      site;
    uint8_t  ways;
    uint8_t  rkind;
} OsrShortSite;

typedef struct {
    const uint8_t *code;
    uint8_t        retries;
    uint8_t        nsites;
    uint16_t       entries;
    OsrShortSite   sites[OSR_UPGRADE_SITES];
} OsrShortForm;

#define OSR_UPGRADE_PATIENCE 64
#define OSR_UPGRADE_GIVE_UP  4096

static _Thread_local OsrShortForm sShortForms[OSR_UPGRADE_FORMS];
static _Thread_local unsigned     sShortCount;
static _Thread_local OsrShortSite sPending[OSR_UPGRADE_SITES];
_Thread_local unsigned            sPendingCount;
static _Thread_local uint8_t      sPendingRetries;

bool jitPicUpgradeOn(void) {
    return true;
}

void jitOsrPicShort(int siteCache, unsigned ways, SlotKind rkind) {
    if (!jitPicUpgradeOn()) return;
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

#define OSR_COLD_WAITS 24
#define OSR_COLD_HEADS 32

typedef struct {
    const ObjFunction *fn;
    uint32_t           top;
    uint8_t            waits;
    const ObjFunction *callee;
    uint16_t           lastCount;
    bool               waitedLast;
} OsrColdHead;

static _Thread_local OsrColdHead sColdHeads[OSR_COLD_HEADS];
static _Thread_local unsigned    sColdNext;
_Thread_local bool               sColdWaited;
static _Thread_local OsrColdHead *sColdCur;
static _Thread_local bool        sColdMayWait;

static bool osrColdWaitOn(void) {
    return true;
}

static bool osrBackoffOn(void) {
    return true;
}

bool jitOsrColdWait(Emit *e, const ObjFunction *cfn) {
    if (!e->osr || e->inlining || !sColdMayWait || cfn == NULL) return false;
    if (cfn->jitFunc != NULL || cfn->jitRefused) return false;
    if (cfn->entryCount == 0) return false;
    uint32_t thr = jaiJitThreshold(cfn);
    if (cfn->entryCount >= thr && cfn->jitAttempts != 0) {
        return false;
    }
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
        if (!e->measuring) {
            h->callee = cfn;
            h->lastCount = cfn->entryCount;
        }
    }
    sColdWaited = true;
    e->whyNot = "a callee still on its way to compiling";
    return true;
}

static bool osrColdWaiting(const ObjFunction *fn, uint32_t top) {
    if (!osrColdWaitOn()) return false;
    for (unsigned i = 0; i < OSR_COLD_HEADS; i++) {
        if (sColdHeads[i].fn == fn && sColdHeads[i].top == top) {
            return sColdHeads[i].waits > 0 &&
                   sColdHeads[i].waits < OSR_COLD_WAITS &&
                   sColdHeads[i].waitedLast;
        }
    }
    return false;
}

static void osrColdNoteOutcome(OsrColdHead *h, bool waited) {
    if (h != NULL) h->waitedLast = waited;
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
    h->waitedLast = false;
    return h;
}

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

static uint64_t slotBit(uint16_t s) {
    return s < 64u ? (uint64_t)1 << s : 0;
}

static bool osrOpSlots(const uint8_t *code, uint32_t at, uint64_t *use,
                       uint64_t *def, uint64_t *edgeDef) {
    const uint8_t *a = code + at + 1;
    *use = *def = *edgeDef = 0;
    switch (code[at]) {
    case OP_CLOSURE:
    case OP_PUSH_DEFER:
        return false;
    case OP_SET_LOCAL:
    case OP_BIND:
        *def = slotBit(jaiReadU16(a));
        return true;
    case OP_FOR_ITER_BIND:
        *edgeDef = slotBit(jaiReadU16(a + 2));
        return true;
    case OP_FOR_ITER_PAIR:
        *edgeDef = slotBit(jaiReadU16(a + 2)) | slotBit(jaiReadU16(a + 4));
        return true;
    case OP_FOR_RANGE_BIND:
        *use = slotBit(jaiReadU16(a + 4)) | slotBit(jaiReadU16(a + 6));
        *edgeDef = slotBit(jaiReadU16(a + 2));
        return true;
    default: {
        int at2[3];
        int n = jaiOpSlotOperands(code[at], at2);
        for (int i = 0; i < n; i++) *use |= slotBit(jaiReadU16(a + at2[i]));
        return true;
    }
    }
}

static uint64_t osrDeadAtTop(const ObjFunction *fn, uint32_t top) {
    const Chunk *c = &fn->chunk;
    if (fn->exceptionCount != 0 || top >= (uint32_t)c->count) return 0;
    JaiChunkCfg *cfg = jaiChunkCfg(fn);
    if (cfg == NULL) return 0;
    uint32_t nb = cfg->blockCount;
    if (nb == 0) { jaiChunkCfgFree(cfg); return 0; }
    size_t cells = (size_t)nb * 5u;
    uint64_t *gen  = JAI_ALLOC(uint64_t, cells);
    uint64_t *kill = gen + nb, *edge = kill + nb, *in = edge + nb,
             *ftBlock = in + nb;
    bool ok = true;
    for (uint32_t b = 0; b < nb && ok; b++) {
        gen[b] = kill[b] = edge[b] = in[b] = 0;
        ftBlock[b] = UINT32_MAX;
        uint32_t at = cfg->blocks[b].start;
        while (at < cfg->blocks[b].end) {
            uint64_t u, d, ed;
            if (!osrOpSlots(c->code, at, &u, &d, &ed)) { ok = false; break; }
            gen[b] |= u & ~kill[b];
            kill[b] |= d;
            int len = instructionLength(c, (int)at);
            if (len <= 0) { ok = false; break; }
            uint32_t next = at + (uint32_t)len;
            if (next >= cfg->blocks[b].end) {
                edge[b] = ed;
                if (next < (uint32_t)c->count) ftBlock[b] = cfg->blockAt[next];
            } else if (ed != 0) {
                ok = false;
                break;
            }
            at = next;
        }
    }
    uint64_t live = ~(uint64_t)0;
    if (ok) {
        bool changed = true;
        while (changed) {
            changed = false;
            for (uint32_t r = nb; r-- > 0;) {
                const JaiBlock *blk = &cfg->blocks[r];
                uint64_t out = 0;
                for (uint8_t k = 0; k < blk->nsucc; k++) {
                    uint64_t sIn = in[blk->succ[k]];
                    if (blk->nsucc == 2 && blk->succ[k] == ftBlock[r]) {
                        sIn &= ~edge[r];
                    }
                    out |= sIn;
                }
                uint64_t now = gen[r] | (out & ~kill[r]);
                if (now != in[r]) { in[r] = now; changed = true; }
            }
        }
        uint32_t b = cfg->blockAt[top];
        if (cfg->blocks[b].start == top) live = in[b];
    }
    JAI_FREE_ARRAY(uint64_t, gen, cells);
    jaiChunkCfgFree(cfg);
    return ~live & ~(uint64_t)1;
}

static bool osrDeadSlotFits(Value *slot, SlotKind want) {
    switch (want) {
    case SLOT_INT:   *slot = INT_VAL(0);      return true;
    case SLOT_FLOAT: *slot = FLOAT_VAL(0.0);  return true;
    case SLOT_BOOL:  *slot = BOOL_VAL(false); return true;
    default:
        return false;
    }
}

static bool osrCompileDeadCleared(ObjClosure *closure, uint32_t top,
                                  Value *slots, uint8_t iterKind,
                                  Value elemSample, bool elemMixed,
                                  uint8_t elemStg) {
    ObjFunction *fn = closure->fn;
    uint64_t dead = osrDeadAtTop(fn, top);
    unsigned n = fn->maxSlots < 64 ? (unsigned)fn->maxSlots : 64u;
    bool any = false;
    for (unsigned i = 0; i < n; i++) {
        if ((dead & ((uint64_t)1 << i)) != 0 && !IS_NULL(slots[i])) {
            slots[i] = NULL_VAL;
            any = true;
        }
    }
    return any && compileOsrAny(closure, top, slots, iterKind, elemSample,
                                elemMixed, elemStg);
}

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
        if (want == LIST_STORE_BOXED && jitListShapeable(slots[i])) {
            return false;
        }
    }
    return true;
}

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

static const char *osrSampleElements(const ObjList *src, int at,
                                     const char *srcWhy, const ObjList *psrc,
                                     Value *sample, bool *mixed) {
    if (src != NULL) {
        return jitListHeadSample(src, at, sample, mixed) ? NULL : srcWhy;
    }
    if (psrc == NULL) return NULL;
    const ObjTuple *st = AS_TUPLE(*sample);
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
        return "a pair loop whose tuple components are too often null";
    }
    if (pother * 64 > scan) {
        return "a pair loop whose tuple components too often change kind";
    }
    return NULL;
}

int jaiJitEnterOsr(ObjClosure *closure, uint32_t top, uint32_t *resumeAt) {
    ObjFunction *fn = closure->fn;
    CallFrame *frame = &vm.frames[vm.frameCount - 1];
    bool pairTop = top < (uint32_t)fn->chunk.count &&
                   fn->chunk.code[top] == OP_FOR_ITER_PAIR;
    bool hasIter = pairTop ||
                   (top < (uint32_t)fn->chunk.count &&
                    fn->chunk.code[top] == OP_FOR_ITER_BIND);
    ObjIter *iter = NULL;
    uint8_t iterKind = 0;
    Value elemSample = NULL_VAL;
    bool  elemMixed = false;
    const ObjList *sampleSrc = NULL;
    int sampleAt = 0;
    const char *sampleWhy = NULL;
    const ObjList *pairSrc = NULL;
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
                sampleSrc = esrc;
                sampleAt = eat;
                sampleWhy = "an enumerate loop whose elements are too often "
                            "null";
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
                    pairSrc = psrc;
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
            if (AS_RANGE(iter->source)->step != 1)
                return osrNo(fn, top, "a range with a step other than 1");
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
            int at = (int)iter->index;
            if (at < 0 || at >= src->count)
                return osrNo(fn, top, "a list loop already past its last element");
            if (IS_NULL(jaiListGet(src, at)))
                return osrNo(fn, top, "a list loop whose next element is null");
            elemStg = src->stg;
            iterKind = 2;
            sampleSrc = src;
            sampleAt = at;
            sampleWhy = "a list loop whose elements are too often null";
        } else if (iter->kind == ITER_STRING && IS_STRING(iter->source) &&
                   jitStringHead()) {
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
        if (fn->osrForms[i].top == top &&
            fn->osrForms[i].iterKind == iterKind &&
            osrFormStorageFits(&fn->osrForms[i], frame->slots, iterKind,
                               elemStg)) {
            form = &fn->osrForms[i];
            break;
        }
    }
    if (form == NULL) {
        const char *why = osrSampleElements(sampleSrc, sampleAt, sampleWhy,
                                            pairSrc, &elemSample, &elemMixed);
        if (why != NULL) return osrNo(fn, top, why);
        if (fn->osrRefused)
            return osrNo(fn, top, "the tier has given up on this body's loops");
        if (fn->osrCount >= osrFormCap())
            return osrNo(fn, top, "no room left to record another loop form");
        unsigned miss = fn->osrMissCount;
        for (unsigned i = 0; i < fn->osrMissCount; i++) {
            if (fn->osrMissTop[i] == top) { miss = i; break; }
        }
        if (miss < osrFormCap() && fn->osrMissAttempts[miss] >= 5 * osrFormCap()) {
            return osrNo(fn, top, "this loop head is out of compile attempts");
        }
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
            osrColdNoteOutcome(cold, waited);
            sColdMayWait = false;
            sColdCur = NULL;
            sColdWaited = false;
            if (!built && !waited) {
                built = osrCompileDeadCleared(closure, top, frame->slots,
                                              iterKind, elemSample, elemMixed,
                                              elemStg);
            }
            if (waited) {
                cold->waits++;
                return osrNo(fn, top, "waiting for a callee to compile");
            }
        }
        if (!built) {
            if (miss == fn->osrMissCount && miss < osrFormCap()) {
                fn->osrMissTop[miss]      = top;
                fn->osrMissAttempts[miss] = 0;
                fn->osrMissCount++;
            }
            if (miss < osrFormCap()) fn->osrMissAttempts[miss]++;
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
            const char *why = osrSampleElements(sampleSrc, sampleAt, sampleWhy,
                                                pairSrc, &elemSample,
                                                &elemMixed);
            if (why != NULL) return osrNo(fn, top, why);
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

    if (!form->deadKnown) {
        form->deadAtTop = osrDeadAtTop(fn, top);
        form->deadKnown = true;
    }
    for (unsigned i = 0; i < form->slots; i++) {
        Value v = frame->slots[i];
        SlotKind want = (SlotKind)(form->kinds[i] & 0x0Fu);
        bool fits;
        switch (want) {
        case SLOT_MAYBE_INST: fits = IS_NULL(v) || IS_INSTANCE(v); break;
        case SLOT_MAYBE_OBJ:  fits = IS_NULL(v) || IS_OBJ(v); break;
        case SLOT_INT:        fits = IS_INT(v); break;
        case SLOT_FLOAT:      fits = IS_FLOAT(v); break;
        case SLOT_BOOL:       fits = IS_BOOL(v); break;
        case SLOT_LIST:       fits = IS_LIST(v); break;
        case SLOT_INST:       fits = IS_INSTANCE(v); break;
        case SLOT_OBJ:        fits = IS_OBJ(v); break;
        default:              fits = true; break;
        }
        if (fits) continue;
        if (i < 64u && (form->deadAtTop & ((uint64_t)1 << i)) != 0 &&
            osrDeadSlotFits(&frame->slots[i], want)) {
            continue;
        }
        return osrNoSlot(fn, top, i, want, v);
    }

    for (unsigned i = 0; i < form->shapeCount; i++) {
        unsigned slot = form->shapeSlot[i];
        Value v = frame->slots[slot];
        if (IS_NULL(v)) continue;
        if (!IS_INSTANCE(v))
            return osrNo(fn, top, "a slot pinned to a class no longer holds an instance");
        ObjClass *klass = AS_INSTANCE(v)->klass;
        if (klass != NULL && klass->shapeId == form->shapeId[i]) continue;
        if (slot < 64u && (form->deadAtTop & ((uint64_t)1 << slot)) != 0) {
            continue;
        }
        return osrNo(fn, top, "a slot pinned to a class now holds a different one");
    }

    gDeopt.nstack = 0;
    gDeopt.base = 0;
    gJitThrowIp = -1;
    gDeopt.skipLocals = 0;
    int64_t at = ((OsrFnIter)(uintptr_t)form->code)(frame->slots, iter);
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
            if (gJitThrowIp >= 0 && gJitThrowIp < fn->chunk.count)
                frame->ip = fn->chunk.code + gJitThrowIp;
            return 2;
        }
    }
    if (JAI_UNLIKELY(jitRepinNoteDeopt(fn, at))) {
        unsigned idx = (unsigned)(form - fn->osrForms);
        fn->osrForms[idx] = fn->osrForms[fn->osrCount - 1];
        fn->osrCount--;
        jaiJitWantLoop(fn, top);
    }
    if (gDeopt.base != 0) vm.stackTop--;
    Value *pushed = vm.stackTop;
    for (int64_t i = 0; i < gDeopt.nstack; i++) *vm.stackTop++ = gDeopt.stack[i];
    if (JAI_UNLIKELY(sunk))
        osrMaterializeSinks(frame->slots, pushed, (unsigned)gDeopt.nstack);
    *resumeAt = (uint32_t)at;
    return 1;
}

#else

int jaiJitEnterOsr(ObjClosure *closure, uint32_t top, uint32_t *resumeAt) {
    (void)closure; (void)top; (void)resumeAt; return 0;
}

#endif
