// Hoists of values from outside a loop: closure reads, module-global guards, promoted globals and tag proofs.

#include "vm/jit/jit_arm64.h"
#include "vm/jit/jit_field_read.h"
#include "vm/bytecode/verify.h"

#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <string.h>
#include "vm/jit/jit_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

static bool jitClosureHoist(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_CLOSURE_HOIST");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

void noteClosureSite(Emit *e, int slot, uint32_t off, ObjClosure *sample) {
    if (!e->measuring || e->inlining || sample == NULL) return;
    if (slot < 0 || slot > (int)JIT_MAX_SLOTS) return;
    if (e->closSiteCount >= JIT_MAX_CLOS_SITES) return;
    e->closSite[e->closSiteCount].off = off;
    e->closSite[e->closSiteCount].slot = (uint8_t)slot;
    e->closSite[e->closSiteCount].sample = sample;
    e->closSiteCount++;
}

int closHoistFor(const Emit *e, int slot, uint32_t at, const ObjFunction *fn) {
    if (e->measuring || slot < 0) return -1;
    for (unsigned i = 0; i < e->closHoistCount; i++) {
        if (e->closHoist[i].slot != (uint8_t)slot) continue;
        if (e->closHoist[i].fn != fn) continue;
        if (at < e->closHoist[i].top || at >= e->closHoist[i].end) continue;
        return (int)i;
    }
    return -1;
}

static bool loopWritesCapturedLocal(const Emit *e, const Chunk *c,
                                    uint32_t lo, uint32_t hi) {
    for (int off = 0; off < c->count;) {
        int len = instructionLength(c, off);
        if (len <= 0) return true;
        if (c->code[off] == OP_CLOSURE) {
            for (int u = off + 4; u + 3 <= off + len; u += 3) {
                uint8_t how = c->code[u];
                if ((how & 1u) == 0 || (how & 2u) != 0) continue;
                unsigned slot = jaiReadU16(c->code + u + 1);
                if (slot > JIT_MAX_SLOTS) return true;
                if (e->slotWriteHi[slot] >= lo && e->slotWriteLo[slot] < hi) {
                    return true;
                }
            }
        }
        off += len;
    }
    return false;
}

void planClosureHoists(Emit *e, ObjFunction *fn, const SlotKind *kinds,
                       uint32_t regionLo, uint32_t regionHi) {
    e->closHoistCount = 0;
    if (!jitClosureHoist() || e->noInline) return;
    const Chunk *c = &fn->chunk;
    for (unsigned i = 0; i < e->closSiteCount; i++) {
        if (e->closHoistCount >= JIT_MAX_CLOS_HOIST) return;
        unsigned s = e->closSite[i].slot;
        ObjClosure *sample = e->closSite[i].sample;
        ObjFunction *cfn = sample->fn;
        uint32_t at = e->closSite[i].off;
        if (s > JIT_MAX_SLOTS || kinds[s] != SLOT_OBJ) continue;
        if (hoistListReg(e, s) == 0) continue;
        if (closHoistFor(e, (int)s, at, cfn) >= 0) continue;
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
            if (!runsEveryPass(c, lt, le, at)) continue;
            if (bestEnd == 0 || le - lt > bestEnd - bestTop) {
                bestTop = lt; bestEnd = le;
            }
        }
        if (bestEnd == 0) continue;
        bool clash = false;
        for (unsigned h = 0; h < e->closHoistCount; h++) {
            if (e->closHoist[h].slot == (uint8_t)s &&
                e->closHoist[h].top < bestEnd && bestTop < e->closHoist[h].end) {
                clash = true;
            }
        }
        if (clash) continue;
        unsigned k = e->closHoistCount;
        e->closHoist[k].top = bestTop;
        e->closHoist[k].end = bestEnd;
        e->closHoist[k].slot = (uint8_t)s;
        e->closHoist[k].fn = cfn;
        e->closHoist[k].upCount = 0;
        bool upOk = !loopWritesCapturedLocal(e, c, bestTop, bestEnd);
        const Chunk *cc = &cfn->chunk;
        for (int o = 0; upOk && o < cc->count;) {
            int len = instructionLength(cc, o);
            if (len <= 0) break;
            if (cc->code[o] == OP_GET_UPVALUE) {
                unsigned idx = cc->code[o + 1];
                bool dup = false;
                for (unsigned u = 0; u < e->closHoist[k].upCount; u++) {
                    if (e->closHoist[k].upIdx[u] == idx) dup = true;
                }
                Value seen = NULL_VAL;
                if (idx < (unsigned)sample->upvalueCount &&
                    sample->upvalues[idx] != NULL) {
                    seen = *sample->upvalues[idx]->location;
                }
                SlotKind uk = IS_INT(seen) ? SLOT_INT
                            : IS_FLOAT(seen) ? SLOT_FLOAT
                            : IS_BOOL(seen) ? SLOT_BOOL : SLOT_OPAQUE;
                if (!dup && uk != SLOT_OPAQUE &&
                    e->closHoist[k].upCount < JIT_MAX_CLOS_UP &&
                    e->hoistPoolCount - e->hoistTaken >= 1u) {
                    unsigned r = e->hoistPool[e->hoistTaken++];
                    if (r < e->scratchRoom) e->scratchRoom = r;
                    unsigned u = e->closHoist[k].upCount++;
                    e->closHoist[k].upIdx[u] = (uint8_t)idx;
                    e->closHoist[k].upReg[u] = (uint8_t)r;
                    e->closHoist[k].upKind[u] = (uint8_t)uk;
                }
            }
            o += len;
        }
        e->closHoistCount++;
    }
}

static bool jitGlobalGuardHoist(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_GLOBAL_GUARD_HOIST");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

static bool regionRebinds(const Emit *e, uint32_t lo, uint32_t hi) {
    if (e->clobberSpill) return true;
    for (unsigned i = 0; i < e->clobberCount; i++) {
        if (e->clobberOff[i] < lo || e->clobberOff[i] >= hi) continue;
        if (!e->clobberAlloc[i]) return true;
    }
    return false;
}

void planGuardHoists(Emit *e, ObjFunction *fn, uint32_t regionLo,
                     uint32_t regionHi) {
    e->guardHoistCount = 0;
    if (!jitGlobalGuardHoist() || e->globalsTable == NULL) return;
    if (e->globalSiteSpill) return;
    const Chunk *c = &fn->chunk;
    for (unsigned i = 0; i < e->globalSiteCount; i++) {
        uint32_t at = e->globalOff[i];
        bool covered = false;
        for (unsigned h = 0; h < e->guardHoistCount; h++) {
            if (at >= e->guardHoist[h].top && at < e->guardHoist[h].end) {
                covered = true;
            }
        }
        if (covered) continue;
        uint32_t bestTop = 0, bestEnd = 0;
        for (int off = (int)regionLo; off < (int)regionHi;) {
            int len = instructionLength(c, off);
            if (len <= 0) break;
            uint32_t lt = (uint32_t)off;
            uint32_t le = loopBodyEnd(c, lt);
            off += len;
            if (le == 0 || le <= lt || le > regionHi) continue;
            if (at < lt || at >= le) continue;
            if (regionRebinds(e, lt, le)) continue;
            if (!onlyBackEdgesEnter(c, lt, le)) continue;
            if (!runsEveryPass(c, lt, le, at)) continue;
            if (bestEnd == 0 || le - lt > bestEnd - bestTop) {
                bestTop = lt; bestEnd = le;
            }
        }
        if (bestEnd == 0) continue;
        unsigned k = 0;
        for (unsigned h = 0; h < e->guardHoistCount; h++) {
            if (e->guardHoist[h].top >= bestTop &&
                e->guardHoist[h].end <= bestEnd) {
                continue;
            }
            e->guardHoist[k++] = e->guardHoist[h];
        }
        e->guardHoistCount = k;
        if (e->guardHoistCount >= JIT_MAX_GUARD_HOIST) return;
        e->guardHoist[e->guardHoistCount].top = bestTop;
        e->guardHoist[e->guardHoistCount].end = bestEnd;
        e->guardHoistCount++;
    }
}

static bool jitGlobalPromote(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_GLOBAL_PROMOTE");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

int globalPromotedReg(const Emit *e, JaiEntry *slot, SlotKind kind) {
    if (e->measuring) return -1;
    uint32_t at = e->inlining ? e->inlIp : e->curOffset;
    for (unsigned i = 0; i < e->tagProofCount; i++) {
        if (e->tagProof[i].slot != slot) continue;
        if (at < e->tagProof[i].top || at >= e->tagProof[i].end) continue;
        if ((SlotKind)e->tagProof[i].kind != kind) return -1;
        return e->tagProof[i].reg != 0 ? (int)e->tagProof[i].reg : -1;
    }
    return -1;
}

void emitPromotedReload(Emit *e) {
    if (e->measuring) return;
    uint32_t at = e->inlining ? e->inlIp : e->curOffset;
    for (unsigned i = 0; i < e->tagProofCount; i++) {
        if (e->tagProof[i].reg == 0) continue;
        if (at < e->tagProof[i].top || at >= e->tagProof[i].end) continue;
        emitConst64(e, JIT_SCRATCH_D, (int64_t)(uintptr_t)e->tagProof[i].slot);
        if ((SlotKind)e->tagProof[i].kind == SLOT_BOOL) {
            emit(e, jaiA64LdrByte(e->tagProof[i].reg, JIT_SCRATCH_D,
                                  (unsigned)offsetof(JaiEntry, value) + 8u));
        } else {
            emit(e, jaiA64LdrX(e->tagProof[i].reg, JIT_SCRATCH_D,
                               (unsigned)offsetof(JaiEntry, value) + 8u));
        }
    }
}

static bool jitGlobalTagProof(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_GLOBAL_TAG_PROOF");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

void noteGlobalAccess(Emit *e, JaiEntry *slot, SlotKind kind, bool write) {
    if (!e->measuring) return;
    if (e->globalAccCount >= JIT_MAX_GLOBAL_ACC) {
        e->globalAccSpill = true;
        return;
    }
    unsigned i = e->globalAccCount++;
    e->globalAcc[i].off = e->inlining ? e->inlIp : e->curOffset;
    e->globalAcc[i].slot = slot;
    e->globalAcc[i].kind = (uint8_t)kind;
    e->globalAcc[i].write = write;
}

bool globalTagProven(const Emit *e, JaiEntry *slot, SlotKind kind) {
    if (e->measuring) return false;
    uint32_t at = e->inlining ? e->inlIp : e->curOffset;
    for (unsigned i = 0; i < e->tagProofCount; i++) {
        if (e->tagProof[i].slot != slot) continue;
        if (at < e->tagProof[i].top || at >= e->tagProof[i].end) continue;
        return (SlotKind)e->tagProof[i].kind == kind;
    }
    return false;
}

void planTagProofs(Emit *e, ObjFunction *fn) {
    const Chunk *c = &fn->chunk;
    e->tagProofCount = 0;
    if (!jitGlobalTagProof() || e->globalAccSpill) return;
    for (unsigned h = 0; h < e->guardHoistCount; h++) {
        uint32_t lt = e->guardHoist[h].top, le = e->guardHoist[h].end;
        for (unsigned i = 0; i < e->globalAccCount; i++) {
            if (e->globalAcc[i].off < lt || e->globalAcc[i].off >= le) continue;
            JaiEntry *slot = e->globalAcc[i].slot;
            SlotKind k = (SlotKind)e->globalAcc[i].kind;
            if (k != SLOT_INT && k != SLOT_FLOAT && k != SLOT_BOOL) continue;
            bool seen = false, ok = true;
            for (unsigned t = 0; t < e->tagProofCount; t++) {
                if (e->tagProof[t].slot == slot && e->tagProof[t].top == lt) {
                    seen = true;
                }
            }
            if (seen) continue;
            for (unsigned j = 0; j < e->globalAccCount; j++) {
                if (e->globalAcc[j].slot != slot) continue;
                if (e->globalAcc[j].off < lt || e->globalAcc[j].off >= le) continue;
                if ((SlotKind)e->globalAcc[j].kind != k) ok = false;
            }
            if (!ok) continue;
            bool anchored = false;
            for (unsigned j = 0; j < e->globalAccCount && !anchored; j++) {
                uint32_t ro = e->globalAcc[j].off;
                if (e->globalAcc[j].slot != slot || e->globalAcc[j].write) continue;
                if (!runsEveryPass(c, lt, le, ro)) continue;
                bool stored = false;
                for (unsigned w = 0; w < e->globalAccCount; w++) {
                    if (e->globalAcc[w].slot == slot && e->globalAcc[w].write &&
                        e->globalAcc[w].off >= lt && e->globalAcc[w].off < ro) {
                        stored = true;
                    }
                }
                if (!stored) anchored = true;
            }
            if (!anchored) continue;
            if (e->tagProofCount >= JIT_MAX_TAG_PROOF) return;
            e->tagProof[e->tagProofCount].top = lt;
            e->tagProof[e->tagProofCount].end = le;
            e->tagProof[e->tagProofCount].slot = slot;
            e->tagProof[e->tagProofCount].kind = (uint8_t)k;
            e->tagProof[e->tagProofCount].reg = 0;
            e->tagProof[e->tagProofCount].allocs = false;
            if (jitGlobalPromote()) {
                bool calls = regionCalls(e, lt, le);
                for (unsigned q = e->hoistTaken; q < e->hoistPoolCount; q++) {
                    unsigned r = e->hoistPool[q];
                    if (calls && (r < JIT_FREE_FIRST ||
                                  r >= JIT_FREE_FIRST + JIT_FREE_COUNT)) {
                        continue;
                    }
                    e->hoistPool[q] = e->hoistPool[e->hoistTaken];
                    e->hoistPool[e->hoistTaken++] = (uint8_t)r;
                    if (r < e->scratchRoom) e->scratchRoom = r;
                    e->tagProof[e->tagProofCount].reg = (uint8_t)r;
                    e->tagProof[e->tagProofCount].allocs = calls;
                    break;
                }
            }
            e->tagProofCount++;
        }
    }
}

#endif /* __aarch64__ || __arm64__ */
