// The loop-invariant hoist planner and the code it emits at a loop head: list
// headers, append targets, iterator indices and string facts.

#include "vm/jit/jit_arm64.h"
#include "vm/jit/jit_field_read.h"
#include "vm/bytecode/verify.h"

#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <string.h>
#include "vm/jit/jit_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

uint32_t loopBodyEnd(const Chunk *c, uint32_t top) {
    uint32_t last = 0;
    for (int off = (int)top; off < c->count;) {
        int len = instructionLength(c, off);
        if (len <= 0) return 0;
        if (c->code[off] == OP_LOOP) {
            int16_t jump = jaiReadI16(c->code + off + 1);
            if ((uint32_t)((int32_t)(off + 3) + jump) == top) {
                last = (uint32_t)(off + 3);
            }
        }
        off += len;
    }
    return last;
}

bool regionCalls(const Emit *e, uint32_t lo, uint32_t hi) {
    if (e->clobberSpill) return true;
    for (unsigned i = 0; i < e->clobberCount; i++) {
        if (e->clobberOff[i] >= lo && e->clobberOff[i] < hi) return true;
    }
    return false;
}

static bool jitHoistLean(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_HOIST_LEAN");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

int hoistFor(const Emit *e, int slot) {
    if (slot < 0 || e->inlining) return -1;
    for (unsigned i = 0; i < e->hoistCount; i++) {
        if (e->hoist[i].str) continue;
        if (e->hoist[i].slot != (uint8_t)slot) continue;
        if (e->curOffset < e->hoist[i].top) continue;
        if (e->curOffset >= e->hoist[i].end) continue;
        return (int)i;
    }
    return -1;
}

int hoistForStr(const Emit *e, int slot) {
    if (slot < 0 || e->inlining) return -1;
    for (unsigned i = 0; i < e->hoistCount; i++) {
        if (!e->hoist[i].str) continue;
        if (e->hoist[i].slot != (uint8_t)slot) continue;
        if (e->curOffset < e->hoist[i].top) continue;
        if (e->curOffset >= e->hoist[i].end) continue;
        return (int)i;
    }
    return -1;
}

static bool jitStrFacts(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_STR_FACTS");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

void noteSlotStrEq(Emit *e, int slot) {
    if (!e->measuring || e->inlining || slot < 0 || slot > (int)JIT_MAX_SLOTS) {
        return;
    }
    unsigned w = 1u;
    if (e->loopDepth != NULL && e->curOffset < e->loopDepthCount) {
        unsigned d = e->loopDepth[e->curOffset];
        if (d > 6u) d = 6u;
        w = 1u << (2u * d);
    }
    e->slotEqUse[slot] += w;
    if (e->curOffset < e->slotEqLo[slot]) e->slotEqLo[slot] = e->curOffset;
    if (e->curOffset > e->slotEqHi[slot]) e->slotEqHi[slot] = e->curOffset;
}

static int strFactFor(const Emit *e, int slot) {
    if (slot < 0 || e->inlining || e->measuring) return -1;
    for (unsigned i = 0; i < e->strFactCount; i++) {
        if (e->strFact[i].slot != (uint8_t)slot) continue;
        if (e->curOffset < e->strFact[i].top) continue;
        if (e->curOffset >= e->strFact[i].end) continue;
        return (int)i;
    }
    return -1;
}

bool strFactAscii(const Emit *e, int slot) {
    int f = strFactFor(e, slot);
    return f >= 0 && e->strFact[f].ascii;
}

bool strFactInterned(const Emit *e, int slot) {
    int f = strFactFor(e, slot);
    return f >= 0 && e->strFact[f].interned;
}

void planStrFacts(Emit *e, ObjFunction *fn) {
    if (e->measuring || !e->osr || !jitStrFacts()) return;
    const Chunk *c = &fn->chunk;
    for (unsigned s = 0; s < e->locals && s <= JIT_MAX_SLOTS; s++) {
        if (e->strFactCount >= JIT_MAX_STR_FACTS) break;
        if (e->localKind[s] != SLOT_OBJ) continue;
        if (e->slotXReg[s] == 0) continue;
        Value sv = seenLocal(e, s);
        if (!IS_STRING(sv)) continue;
        ObjString *ss = AS_STRING(sv);
        bool wantAscii = e->slotIndexUse[s] != 0 &&
                         ss->scalars == ss->length;
        bool wantInterned = e->slotEqUse[s] != 0 && JAI_STR_INTERNED(ss);
        if (!wantAscii && !wantInterned) continue;
        uint32_t lo = UINT32_MAX, hi = 0;
        if (wantAscii) {
            if (e->slotIndexLo[s] < lo) lo = e->slotIndexLo[s];
            if (e->slotIndexHi[s] > hi) hi = e->slotIndexHi[s];
        }
        if (wantInterned) {
            if (e->slotEqLo[s] < lo) lo = e->slotEqLo[s];
            if (e->slotEqHi[s] > hi) hi = e->slotEqHi[s];
        }
        uint32_t bestTop = 0, bestEnd = 0;
        for (int at = (int)e->osrTop; at < (int)e->osrEnd;) {
            int len = instructionLength(c, at);
            if (len <= 0) break;
            uint32_t lt = (uint32_t)at;
            uint32_t le = loopBodyEnd(c, lt);
            at += len;
            if (le == 0 || le <= lt || le > e->osrEnd) continue;
            if (lo < lt || hi >= le) continue;
            if (e->slotWriteHi[s] >= lt && e->slotWriteLo[s] < le) continue;
            if (!onlyBackEdgesEnter(c, lt, le)) continue;
            if (bestEnd == 0 || le - lt > bestEnd - bestTop) {
                bestTop = lt; bestEnd = le;
            }
        }
        if (bestEnd == 0) continue;
        if (wantAscii) {
            for (unsigned h = 0; h < e->hoistCount; h++) {
                if (e->hoist[h].str && e->hoist[h].slot == (uint8_t)s &&
                    e->hoist[h].top <= bestTop && e->hoist[h].end >= bestEnd) {
                    wantAscii = false;
                }
            }
        }
        if (!wantAscii && !wantInterned) continue;
        unsigned k = e->strFactCount++;
        e->strFact[k].top      = bestTop;
        e->strFact[k].end      = bestEnd;
        e->strFact[k].slot     = (uint8_t)s;
        e->strFact[k].ascii    = wantAscii;
        e->strFact[k].interned = wantInterned;
    }
}

static bool jitStrHoist(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_STR_HOIST");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

bool onlyBackEdgesEnter(const Chunk *c, uint32_t top, uint32_t end) {
    for (int at = 0; at < c->count;) {
        int len = instructionLength(c, at);
        if (len <= 0) return false;
        if ((uint32_t)at >= top && (uint32_t)at < end) { at += len; continue; }
        int rel = jaiOpBranchOperandAt(c->code[at]);
        if (rel >= 0) {
            int32_t to = (int32_t)(at + len) +
                         jaiReadI16(c->code + at + 1 + rel);
            if (to >= (int32_t)top && to < (int32_t)end) return false;
        }
        at += len;
    }
    return true;
}

bool runsEveryPass(const Chunk *c, uint32_t top, uint32_t end,
                   uint32_t at) {
    if (at < top || at >= end) return false;
    for (int off = (int)top; off < (int)at;) {
        int len = instructionLength(c, off);
        if (len <= 0) return false;
        int rel = jaiOpBranchOperandAt(c->code[off]);
        if (rel >= 0) {
            int32_t to = (int32_t)(off + len) +
                         jaiReadI16(c->code + off + 1 + rel);
            if (to > (int32_t)at && to < (int32_t)end) return false;
            if (to == (int32_t)top) return false;
        }
        off += len;
    }
    return true;
}

static bool hoistAliasSet(const Emit *e, const SlotKind *kinds,
                          unsigned slot, uint32_t lt,
                          uint32_t le, uint8_t *out, uint8_t *nOut) {
    unsigned n = 0;
    if (e->pushSpill) return false;
    for (unsigned i = 0; i < e->pushCount; i++) {
        if (e->pushOff[i] < lt || e->pushOff[i] >= le) continue;
        int p = e->pushSlot[i];
        if (p == JIT_PUSH_FRESH) continue;
        if (p < 0 || p > (int)JIT_MAX_SLOTS) return false;
        if ((unsigned)p == slot) return false;
        if (e->slotWriteHi[p] >= lt && e->slotWriteLo[p] < le) return false;
        if (kinds[p] != SLOT_LIST) return false;
        bool seen = false;
        for (unsigned k = 0; k < n; k++) {
            if (out[k] == (uint8_t)p) { seen = true; break; }
        }
        if (seen) continue;
        if (n >= JIT_MAX_HOIST_ALIAS) return false;
        out[n++] = (uint8_t)p;
    }
    *nOut = (uint8_t)n;
    return true;
}

unsigned hoistListReg(const Emit *e, unsigned slot) {
    if (slot > JIT_MAX_SLOTS || e->dynamicLocal[slot]) return 0;
    if (e->osr || e->spilled) return e->slotXReg[slot];
    return localHomeX(e, slot);
}

static bool jitPushReg(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_PUSH_REG");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

static void planPushHoists(Emit *e, const Chunk *c, const SlotKind *kinds,
                           uint32_t regionLo, uint32_t regionHi) {
    e->pushHoistCount = 0;
    if (!jitPushReg() || !jitGrowKeeps() || e->pushSpill) return;
    for (unsigned p = 0; p < e->pushCount && e->pushHoistCount < 2u; p++) {
        int s = e->pushSlot[p];
        if (s < 0 || s > (int)JIT_MAX_SLOTS) continue;
        if (kinds[s] != SLOT_LIST || hoistListReg(e, (unsigned)s) == 0) continue;
        uint32_t at = e->pushOff[p];
        uint32_t bestTop = 0, bestEnd = 0;
        for (int off = (int)regionLo; off < (int)regionHi;) {
            int len = instructionLength(c, off);
            if (len <= 0) break;
            uint32_t lt = (uint32_t)off;
            uint32_t le = loopBodyEnd(c, lt);
            off += len;
            if (le == 0 || le <= lt || le > regionHi) continue;
            if (at < lt || at >= le) continue;
            if (e->slotWriteHi[s] >= lt && e->slotWriteLo[s] < le) continue;
            if (regionCalls(e, lt, le)) continue;
            if (!onlyBackEdgesEnter(c, lt, le)) continue;
            unsigned inside = 0;
            for (unsigned q = 0; q < e->pushCount; q++) {
                if (e->pushOff[q] >= lt && e->pushOff[q] < le) inside++;
            }
            if (inside != 1) continue;
            if (bestEnd == 0 || le - lt > bestEnd - bestTop) {
                bestTop = lt; bestEnd = le;
            }
        }
        if (bestEnd == 0) continue;
        if (e->hoistPoolCount - e->hoistTaken < 2u) return;
        unsigned rc = e->hoistPool[e->hoistTaken++];
        unsigned rv = e->hoistPool[e->hoistTaken++];
        if (rc < e->scratchRoom) e->scratchRoom = rc;
        if (rv < e->scratchRoom) e->scratchRoom = rv;
        unsigned k = e->pushHoistCount++;
        e->pushHoist[k].top = bestTop;
        e->pushHoist[k].end = bestEnd;
        e->pushHoist[k].slot = (uint8_t)s;
        e->pushHoist[k].countReg = (uint8_t)rc;
        e->pushHoist[k].verReg = (uint8_t)rv;
    }
}

static bool jitIterIdxReg(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_ITER_IDX_REG");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

static void planIterHoists(Emit *e, const Chunk *c, uint32_t regionLo,
                           uint32_t regionHi) {
    e->iterHoistCount = 0;
    if (!jitIterIdxReg() || !jitGrowKeeps()) return;
    for (int off = (int)regionLo; off < (int)regionHi;) {
        int len = instructionLength(c, off);
        if (len <= 0) return;
        uint32_t lt = (uint32_t)off;
        off += len;
        if (c->code[lt] != OP_FOR_ITER_BIND) continue;
        if (e->osr && lt == e->osrTop) continue;
        uint32_t le = loopBodyEnd(c, lt);
        if (le == 0 || le <= lt || le > regionHi) continue;
        if (regionCalls(e, lt, le)) continue;
        if (!onlyBackEdgesEnter(c, lt, le)) continue;
        if (e->iterHoistCount >= 2u) return;
        if (e->hoistPoolCount - e->hoistTaken < 1u) return;
        unsigned r = e->hoistPool[e->hoistTaken++];
        if (r < e->scratchRoom) e->scratchRoom = r;
        unsigned k = e->iterHoistCount++;
        e->iterHoist[k].top  = lt;
        e->iterHoist[k].end  = le;
        e->iterHoist[k].reg  = (uint8_t)r;
        e->iterHoist[k].live = false;
    }
}

int iterHoistAt(const Emit *e, uint32_t top) {
    if (e->measuring || e->inlining) return -1;
    for (unsigned i = 0; i < e->iterHoistCount; i++) {
        if (e->iterHoist[i].top == top && e->iterHoist[i].live) return (int)i;
    }
    return -1;
}

int pushHoistFor(const Emit *e, int slot) {
    if (slot < 0 || e->measuring) return -1;
    uint32_t at = e->inlining ? e->inlIp : e->curOffset;
    for (unsigned i = 0; i < e->pushHoistCount; i++) {
        if (e->pushHoist[i].slot != (uint8_t)slot) continue;
        if (at < e->pushHoist[i].top || at >= e->pushHoist[i].end) continue;
        return (int)i;
    }
    return -1;
}

void planHoists(Emit *e, ObjFunction *fn, const SlotKind *kinds) {
    if (e->measuring) return;
    const Chunk *c = &fn->chunk;
    uint32_t regionLo = e->osr ? e->osrTop : 0u;
    uint32_t regionHi = e->osr ? e->osrEnd : (uint32_t)c->count;

    struct {
        uint32_t top, end, use; uint8_t slot; bool str;
        uint8_t aliasCount; uint8_t alias[JIT_MAX_HOIST_ALIAS];
        bool inside;
    } cand[JIT_MAX_SLOTS + 1];
    unsigned ncand = 0;

    for (unsigned s = 0; s < e->base + e->locals && s <= JIT_MAX_SLOTS; s++) {
        if (e->inlHomeLo != 0 && s >= e->inlHomeLo) break;
        bool str = false;
        if (kinds[s] == SLOT_OBJ) {
            if (!e->osr) continue;
            Value sv = seenLocal(e, s);
            if (!jitStrHoist() || !IS_STRING(sv)) continue;
            ObjString *ss = AS_STRING(sv);
            if (ss->scalars != ss->length) continue;
            str = true;
        } else if (kinds[s] != SLOT_LIST) {
            continue;
        }
        if (hoistListReg(e, s) == 0) continue;
        if (e->slotIndexUse[s] == 0) continue;
        uint32_t bestTop = 0, bestEnd = 0;
        uint8_t bestAlias[JIT_MAX_HOIST_ALIAS];
        uint8_t bestAliasCount = 0;
        bool bestCovers = false;
        bool bestInside = false;
        for (int at = (int)regionLo; at < (int)regionHi;) {
            int len = instructionLength(c, at);
            if (len <= 0) break;
            uint32_t lt = (uint32_t)at;
            uint32_t le = loopBodyEnd(c, lt);
            at += len;
            if (le == 0 || le <= lt || le > regionHi) continue;
            bool inside = e->slotIndexLo[s] >= lt && e->slotIndexHi[s] < le;
            if (!inside) {
                if (!jitHoistPartialOn()) continue;
                if (e->slotIndexHi[s] < lt || e->slotIndexLo[s] >= le) continue;
            }
            if (e->slotWriteHi[s] >= lt && e->slotWriteLo[s] < le) continue;
            if (regionCalls(e, lt, le)) continue;
            uint8_t alias[JIT_MAX_HOIST_ALIAS];
            uint8_t aliasCount = 0;
            if (!hoistAliasSet(e, kinds, s, lt, le, alias, &aliasCount)) {
                continue;
            }
            if (!onlyBackEdgesEnter(c, lt, le)) continue;
            bool covers =jitGrowKeeps() && inside &&
                          lt + 9u <= (uint32_t)c->count &&
                          c->code[lt] == OP_FOR_RANGE_BIND &&
                          e->spanSeen[s] && e->spanOk[s] &&
                          e->spanLo[s] <= e->spanHi[s] &&
                          e->spanBase[s] == jaiReadU16(c->code + lt + 3);
            if (bestEnd == 0 || (covers && !bestCovers) ||
                (covers == bestCovers && le - lt > bestEnd - bestTop)) {
                bestTop = lt; bestEnd = le;
                bestCovers = covers;
                bestInside = inside;
                bestAliasCount = aliasCount;
                memcpy(bestAlias, alias, sizeof alias);
            }
        }
        if (bestEnd == 0) continue;
        cand[ncand].top  = bestTop;
        cand[ncand].end  = bestEnd;
        cand[ncand].use  = e->slotIndexUse[s];
        cand[ncand].slot = (uint8_t)s;
        cand[ncand].str  = str;
        cand[ncand].aliasCount = bestAliasCount;
        memcpy(cand[ncand].alias, bestAlias, sizeof bestAlias);
        cand[ncand].inside = bestInside;
        ncand++;
    }

    bool lean = jitHoistLean();
    unsigned need = lean ? 1u : 2u;
    while (e->hoistCount < JIT_MAX_HOIST &&
           e->hoistPoolCount - e->hoistTaken >= need) {
        unsigned pick = ncand, bestUse = 0;
        for (unsigned i = 0; i < ncand; i++) {
            if (cand[i].use > bestUse) { bestUse = cand[i].use; pick = i; }
        }
        if (pick == ncand) break;
        cand[pick].use = 0;
        bool wantCount = !lean || cand[pick].str;
        if (wantCount && e->hoistPoolCount - e->hoistTaken < 2u) continue;
        unsigned rI = e->hoistPool[e->hoistTaken++];
        unsigned rC = 0;
        if (wantCount) rC = e->hoistPool[e->hoistTaken++];
        if (rI < e->scratchRoom) e->scratchRoom = rI;
        if (wantCount && rC < e->scratchRoom) e->scratchRoom = rC;
        e->hoist[e->hoistCount].hasCount = wantCount;
        e->hoist[e->hoistCount].hasVer   = false;
        e->hoist[e->hoistCount].verReg   = 0;
        e->hoist[e->hoistCount].top      = cand[pick].top;
        e->hoist[e->hoistCount].end      = cand[pick].end;
        e->hoist[e->hoistCount].slot     = cand[pick].slot;
        e->hoist[e->hoistCount].itemsReg = (uint8_t)rI;
        e->hoist[e->hoistCount].countReg = (uint8_t)rC;
        e->hoist[e->hoistCount].rangeOk  = false;
        e->hoist[e->hoistCount].str      = cand[pick].str;
        e->hoist[e->hoistCount].inside   = cand[pick].inside;
        e->hoist[e->hoistCount].aliasCount = cand[pick].aliasCount;
        memcpy(e->hoist[e->hoistCount].aliasSlot, cand[pick].alias,
               sizeof cand[pick].alias);
        e->hoist[e->hoistCount].stgPin = false;
        e->hoist[e->hoistCount].stg = (uint8_t)LIST_STORE_BOXED;
        if (e->osr && !cand[pick].str) {
            unsigned hs = cand[pick].slot;
            if (jitHoistPinOn() && !e->localStgPin[hs] &&
                e->observed != NULL && IS_LIST(e->observed[hs]) &&
                !regionStamps(e, cand[pick].top, cand[pick].end)) {
                e->hoist[e->hoistCount].stgPin = true;
                e->hoist[e->hoistCount].stg = AS_LIST(e->observed[hs])->stg;
            }
        }
        uint32_t ht = cand[pick].top;
        if (ht + 9u <= (uint32_t)c->count && c->code[ht] == OP_FOR_RANGE_BIND) {
            e->hoist[e->hoistCount].rangeOk = true;
            e->hoist[e->hoistCount].rVar = jaiReadU16(c->code + ht + 3);
            e->hoist[e->hoistCount].rCur = jaiReadU16(c->code + ht + 5);
            e->hoist[e->hoistCount].rEnd = jaiReadU16(c->code + ht + 7);
        }
        e->hoistCount++;
    }
    planPushHoists(e, c, kinds, regionLo, regionHi);
    planIterHoists(e, c, regionLo, regionHi);
    planClosureHoists(e, fn, kinds, regionLo, regionHi);
    planGuardHoists(e, fn, regionLo, regionHi);
    planTagProofs(e, fn);
    if (!lean) return;
    for (unsigned h = 0; h < e->hoistCount; h++) {
        if (e->hoistPoolCount - e->hoistTaken < 1u) break;
        unsigned sl = e->hoist[h].slot;
        if (e->hoist[h].str) continue;
        if (e->slotStoreLo[sl] > e->slotStoreHi[sl]) continue;
        if (e->slotStoreLo[sl] < e->hoist[h].top) continue;
        if (e->slotStoreHi[sl] >= e->hoist[h].end) continue;
        unsigned rV = e->hoistPool[e->hoistTaken++];
        if (rV < e->scratchRoom) e->scratchRoom = rV;
        e->hoist[h].hasVer = true;
        e->hoist[h].verReg = (uint8_t)rV;
    }
    for (;;) {
        if (e->hoistPoolCount - e->hoistTaken < 1u) break;
        int pick = -1;
        unsigned bestUse = 0;
        for (unsigned h = 0; h < e->hoistCount; h++) {
            if (e->hoist[h].hasCount) continue;
            unsigned use = e->slotIndexUse[e->hoist[h].slot];
            if (pick < 0 || use > bestUse) { pick = (int)h; bestUse = use; }
        }
        if (pick < 0) break;
        unsigned rC = e->hoistPool[e->hoistTaken++];
        if (rC < e->scratchRoom) e->scratchRoom = rC;
        e->hoist[pick].countReg = (uint8_t)rC;
        e->hoist[pick].hasCount = true;
    }
}

bool boundsCoveredAtHead(const Emit *e, int slot, unsigned vidx,
                                int32_t *offOut, uint8_t *baseOut) {
    if (slot < 0 || slot > (int)JIT_MAX_SLOTS) return false;
    if ((e->idxKnown & (1u << vidx)) == 0) return false;
    unsigned base = e->idxBase[vidx];
    if (base > JIT_MAX_SLOTS) return false;
    if (e->slotWriteLo[base] != e->slotWriteHi[base]) return false;
    uint32_t bindAt = e->slotWriteLo[base];
    if (bindAt >= (uint32_t)e->chunkDepthCount) return false;
    *offOut  = e->idxOff[vidx];
    *baseOut = (uint8_t)base;
    if (e->measuring) return true;
    if (!e->spanOk[slot] || e->spanLo[slot] > e->spanHi[slot]) return false;
    int h = hoistFor(e, slot);
    if (h < 0 || !e->hoist[h].rangeOk || !e->hoist[h].inside) return false;
    if (e->hoist[h].rVar != base) return false;
    if (*offOut < e->spanLo[slot] || *offOut > e->spanHi[slot]) return false;
    return true;
}

void emitHoistsAt(Emit *e, uint32_t off) {
    if (e->inlining) return;
    for (unsigned i = 0; i < e->strFactCount; i++) {
        if (e->strFact[i].top != off) continue;
        unsigned rs = e->slotXReg[e->strFact[i].slot];
        emit(e, jaiA64LdrW(JIT_SCRATCH_A, rs, (unsigned)offsetof(Obj, type)));
        emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, OBJ_STRING));
        branchOnDeoptAt(e, JAI_A64_NE, off, false);
        if (e->strFact[i].ascii) {
            emit(e, jaiA64LdrW(JIT_SCRATCH_A, rs,
                               (unsigned)offsetof(ObjString, length)));
            emit(e, jaiA64LdrW(JIT_SCRATCH_B, rs,
                               (unsigned)offsetof(ObjString, scalars)));
            emit(e, jaiA64SubsXReg(31, JIT_SCRATCH_A, JIT_SCRATCH_B));
            branchOnDeoptAt(e, JAI_A64_NE, off, false);
        }
        if (e->strFact[i].interned) {
            emit(e, jaiA64LdrByte(JIT_SCRATCH_A, rs,
                                  (unsigned)offsetof(Obj, subFlag)));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, 0));
            branchOnDeoptAt(e, JAI_A64_EQ, off, false);
        }
    }
    for (unsigned i = 0; i < e->iterHoistCount; i++) {
        if (e->iterHoist[i].top != off) continue;
        if (e->depth == 0 || e->stack[e->depth - 1] != SLOT_ITER ||
            e->stackShape[e->depth - 1] != 1u) {
            continue;
        }
        unsigned rIt = pushReg(e) - 1;
        emit(e, jaiA64LdrX(e->iterHoist[i].reg, rIt,
                           (unsigned)offsetof(ObjIter, index)));
        e->iterHoist[i].live = true;
    }
    for (unsigned i = 0; i < e->guardHoistCount; i++) {
        if (e->guardHoist[i].top != off) continue;
        uint32_t kv = e->globalsKeyVersion;
        emitConst64(e, JIT_SCRATCH_D,
                    (int64_t)(uintptr_t)&e->globalsTable->keyVersion);
        emit(e, jaiA64LdrW(JIT_SCRATCH_C, JIT_SCRATCH_D, 0));
        if (kv <= 0xfffu) {
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_C, kv));
        } else {
            emitConst64(e, JIT_SCRATCH_B, (int64_t)kv);
            emit(e, jaiA64SubsX(31, JIT_SCRATCH_C, JIT_SCRATCH_B));
        }
        branchOnDeoptAt(e, JAI_A64_NE, off, false);
        for (unsigned t = 0; t < e->tagProofCount; t++) {
            if (e->tagProof[t].top != off) continue;
            SlotKind tk = (SlotKind)e->tagProof[t].kind;
            unsigned tag = tk == SLOT_INT ? VAL_INT
                         : tk == SLOT_FLOAT ? VAL_FLOAT : VAL_BOOL;
            emitConst64(e, JIT_SCRATCH_D,
                        (int64_t)(uintptr_t)e->tagProof[t].slot);
            emit(e, jaiA64LdrW(JIT_SCRATCH_C, JIT_SCRATCH_D,
                               (unsigned)offsetof(JaiEntry, value)));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_C, tag));
            branchOnDeoptAt(e, JAI_A64_NE, off, false);
            unsigned pr = e->tagProof[t].reg;
            if (pr != 0) {
                if (tk == SLOT_BOOL) {
                    emit(e, jaiA64LdrByte(pr, JIT_SCRATCH_D,
                                          (unsigned)offsetof(JaiEntry, value) + 8u));
                } else {
                    emit(e, jaiA64LdrX(pr, JIT_SCRATCH_D,
                                       (unsigned)offsetof(JaiEntry, value) + 8u));
                }
            }
        }
    }
    for (unsigned i = 0; i < e->closHoistCount; i++) {
        if (e->closHoist[i].top != off) continue;
        unsigned rf =hoistListReg(e, e->closHoist[i].slot);
        emit(e, jaiA64SubsXImm(31, rf, 0));
        branchOnDeoptAt(e, JAI_A64_EQ, off, false);
        emit(e, jaiA64LdrW(JIT_SCRATCH_A, rf, (unsigned)offsetof(Obj, type)));
        emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, OBJ_CLOSURE));
        branchOnDeoptAt(e, JAI_A64_NE, off, false);
        emit(e, jaiA64LdrX(JIT_SCRATCH_A, rf,
                           (unsigned)offsetof(ObjClosure, fn)));
        emitConstCmp(e, JIT_SCRATCH_B,
                     (int64_t)(uintptr_t)e->closHoist[i].fn);
        emit(e, jaiA64SubsXReg(31, JIT_SCRATCH_A, JIT_SCRATCH_B));
        branchOnDeoptAt(e, JAI_A64_NE, off, false);
        for (unsigned u = 0; u < e->closHoist[i].upCount; u++) {
            SlotKind uk = (SlotKind)e->closHoist[i].upKind[u];
            unsigned tag = uk == SLOT_INT ? VAL_INT
                         : uk == SLOT_FLOAT ? VAL_FLOAT : VAL_BOOL;
            unsigned r = e->closHoist[i].upReg[u];
            emit(e, jaiA64LdrX(JIT_SCRATCH_A, rf,
                               (unsigned)offsetof(ObjClosure, upvalues)));
            emit(e, jaiA64LdrX(JIT_SCRATCH_A, JIT_SCRATCH_A,
                               e->closHoist[i].upIdx[u] * 8u));
            emit(e, jaiA64LdrX(JIT_SCRATCH_A, JIT_SCRATCH_A,
                               (unsigned)offsetof(ObjUpvalue, location)));
            emit(e, jaiA64LdrW(JIT_SCRATCH_B, JIT_SCRATCH_A, 0));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_B, tag));
            branchOnDeoptAt(e, JAI_A64_NE, off, false);
            if (uk == SLOT_BOOL) {
                emit(e, jaiA64LdrByte(r, JIT_SCRATCH_A, 8));
            } else {
                emit(e, jaiA64LdrX(r, JIT_SCRATCH_A, 8));
            }
        }
    }
    for (unsigned i = 0; i < e->pushHoistCount; i++) {
        if (e->pushHoist[i].top != off) continue;
        unsigned pl = hoistListReg(e, e->pushHoist[i].slot);
        emit(e, jaiA64LdrW(e->pushHoist[i].countReg, pl,
                           (unsigned)offsetof(ObjList, count)));
        emit(e, jaiA64LdrW(e->pushHoist[i].verReg, pl,
                           (unsigned)offsetof(ObjList, version)));
        emit(e, jaiA64AddXImm(e->pushHoist[i].verReg,
                              e->pushHoist[i].verReg, 1));
    }
    for (unsigned i = 0; i < e->hoistCount; i++) {
        if (e->hoist[i].top != off) continue;
        if (e->hoist[i].str) {
            unsigned rs = e->slotXReg[e->hoist[i].slot];
            emit(e, jaiA64LdrW(JIT_SCRATCH_A, rs,
                               (unsigned)offsetof(Obj, type)));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, OBJ_STRING));
            branchOnDeoptAt(e, JAI_A64_NE, off, false);
            emit(e, jaiA64LdrW(e->hoist[i].countReg, rs,
                               (unsigned)offsetof(ObjString, length)));
            emit(e, jaiA64LdrW(JIT_SCRATCH_B, rs,
                               (unsigned)offsetof(ObjString, scalars)));
            emit(e, jaiA64SubsXReg(31, e->hoist[i].countReg, JIT_SCRATCH_B));
            branchOnDeoptAt(e, JAI_A64_NE, off, false);
            emit(e, jaiA64LdrX(e->hoist[i].itemsReg, rs,
                               (unsigned)offsetof(ObjString, chars)));
            continue;
        }
        unsigned hList = hoistListReg(e, e->hoist[i].slot);
        for (unsigned a = 0; a < e->hoist[i].aliasCount; a++) {
            unsigned other = localIn(e, e->hoist[i].aliasSlot[a],
                                     JIT_SCRATCH_B);
            emit(e, jaiA64SubsXReg(31, hList, other));
            branchOnDeoptAt(e, JAI_A64_EQ, off, false);
        }
        if (e->hoist[i].stgPin) {
            emit(e, jaiA64LdrByte(JIT_SCRATCH_A, hList,
                                  (unsigned)offsetof(ObjList, stg)));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, e->hoist[i].stg));
            branchOnDeoptAt(e, JAI_A64_NE, off, false);
        }
        unsigned hCount = e->hoist[i].hasCount ? e->hoist[i].countReg
                                               : JIT_SCRATCH_D;
        emitListHeader(e, hList, e->hoist[i].itemsReg, hCount);
        if (e->hoist[i].hasVer) {
            unsigned rv = e->hoist[i].verReg;
            emit(e, jaiA64LdrW(rv, hList, (unsigned)offsetof(ObjList, version)));
            emit(e, jaiA64AddXImm(rv, rv, 1));
        }

        unsigned sl = e->hoist[i].slot;
        if (!e->hoist[i].rangeOk || !e->hoist[i].inside) continue;
        if (!e->spanOk[sl] || e->spanLo[sl] > e->spanHi[sl]) continue;
        if (!e->spanSeen[sl] || e->spanBase[sl] != e->hoist[i].rVar) continue;
        unsigned rCur = localIn(e, e->hoist[i].rCur, JIT_SCRATCH_B);
        unsigned rEnd = localIn(e, e->hoist[i].rEnd, JIT_SCRATCH_C);

        emit(e, jaiA64SubsXReg(31, rCur, rEnd));
        unsigned empty = e->count;
        emit(e, jaiA64BCond(JAI_A64_GE, 0));

        emitAddSubImm(e, JIT_SCRATCH_A, rCur, (int64_t)e->spanLo[sl], false);
        emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, 0));
        branchOnDeoptAt(e, JAI_A64_LT, off, false);

        emitAddSubImm(e, JIT_SCRATCH_A, rEnd, (int64_t)e->spanHi[sl] - 1,
                      false);
        emit(e, jaiA64SubsXUxtw(31, JIT_SCRATCH_A, hCount));
        branchOnDeoptAt(e, JAI_A64_HS, off, false);

        if (empty < e->count && e->count <= JIT_MAX_INSTS) {
            e->code[empty] = jaiA64BCond(JAI_A64_GE,
                                         (int32_t)(e->count - empty));
        }
    }
}

#endif /* __aarch64__ || __arm64__ */
