// What the measuring pass records for the hoist planner: append targets,
// storage stamps, clobber sites and the hoist switches.

#include "vm/jit/jit_arm64.h"
#include "vm/jit/jit_field_read.h"

#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <string.h>
#include "vm/jit/jit_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

bool jitSplitHoistsOn(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("JAITHON_JIT_SPLIT_HOISTS");
        on = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return on != 0;
}

bool jitHoistPartialOn(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("JAITHON_JIT_HOIST_PARTIAL");
        on = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return on != 0;
}

bool jitIndexedLoadOn(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("JAITHON_JIT_INDEXED_LOAD");
        on = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return on != 0;
}

bool jitGrowKeeps(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("JAITHON_JIT_GROW_KEEPS");
        on = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return on != 0;
}

bool jitHoistPinOn(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("JAITHON_JIT_HOIST_PIN");
        on = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return on != 0;
}

void notePushTarget(Emit *e, int slot) {
    if (!e->measuring) return;
    if (e->pushCount >= JIT_MAX_PUSHREC) { e->pushSpill = true; return; }
    if (e->inlining) slot = JIT_PUSH_UNKNOWN;
    e->pushOff[e->pushCount]  = e->inlining ? e->inlIp : e->curOffset;
    e->pushSlot[e->pushCount] = (int16_t)slot;
    e->pushCount++;
}

void noteStorageStamp(Emit *e) {
    if (!e->measuring) return;
    if (e->stampCount >= JIT_MAX_PUSHREC) { e->stampSpill = true; return; }
    e->stampOff[e->stampCount++] = e->inlining ? e->inlIp : e->curOffset;
}

bool regionStamps(const Emit *e, uint32_t lo, uint32_t hi) {
    if (e->stampSpill) return true;
    for (unsigned i = 0; i < e->stampCount; i++) {
        if (e->stampOff[i] >= lo && e->stampOff[i] < hi) return true;
    }
    return false;
}

void noteScratchClobber(Emit *e) {
    e->clobbersScratch = true;
    if (e->inlHomes) {
        e->whyNot = "a call inside an inlined loop";
        e->failed = true;
    }
    if (sinkHasEntryLive(e)) {
        e->whyNot = "a call out in a loop whose sunk local entered holding an object";
        e->failed = true;
    }
    forgetFieldKinds(e);
    e->dynGuarded = 0;
    if (e->measuring) {
        uint32_t at = e->inlining ? e->inlIp : e->curOffset;
        if (e->clobberCount < JIT_MAX_CLOBBER) {
            e->clobberAlloc[e->clobberCount] = e->allocOnlyCall;
            e->clobberOff[e->clobberCount++] = at;
        } else {
            e->clobberSpill = true;
        }
        if (e->valueDepth > e->clobberDepth) e->clobberDepth = e->valueDepth;
    }
    if (e->scratchValues) {
        e->whyNot = "a call reached a body whose values are in scratch";
        e->failed = true;
    }
    if (!e->measuring && e->hoistCount > 0) {
        uint32_t at = e->inlining ? e->inlIp : e->curOffset;
        for (unsigned i = 0; i < e->hoistCount; i++) {
            if (at < e->hoist[i].top || at >= e->hoist[i].end) continue;
            e->whyNot = "a call reached a loop a header was hoisted out of";
            e->failed = true;
            return;
        }
    }
    if (!e->measuring &&
        (e->closHoistCount > 0 || e->guardHoistCount > 0 ||
         e->tagProofCount > 0)) {
        uint32_t at = e->inlining ? e->inlIp : e->curOffset;
        for (unsigned i = 0; i < e->closHoistCount; i++) {
            if (at < e->closHoist[i].top || at >= e->closHoist[i].end) continue;
            e->whyNot = "a call reached a loop a closure was hoisted over";
            e->failed = true;
            return;
        }
        for (unsigned i = 0; i < e->tagProofCount; i++) {
            if (e->tagProof[i].reg == 0) continue;
            if (at < e->tagProof[i].top || at >= e->tagProof[i].end) continue;
            if (e->allocOnlyCall && e->tagProof[i].allocs) continue;
            e->whyNot = "a call reached a loop a global was promoted over";
            e->failed = true;
            return;
        }
        for (unsigned i = 0; !e->allocOnlyCall && i < e->guardHoistCount; i++) {
            if (at < e->guardHoist[i].top || at >= e->guardHoist[i].end) continue;
            e->whyNot = "a call reached a loop a globals guard was hoisted over";
            e->failed = true;
            return;
        }
    }
    if (!e->measuring && e->pushHoistCount > 0) {
        uint32_t at = e->inlining ? e->inlIp : e->curOffset;
        for (unsigned i = 0; i < e->pushHoistCount; i++) {
            if (at < e->pushHoist[i].top || at >= e->pushHoist[i].end) continue;
            e->whyNot = "a call reached a loop a push count was hoisted over";
            e->failed = true;
            return;
        }
    }
    if (!e->measuring && e->iterHoistCount > 0) {
        uint32_t at = e->inlining ? e->inlIp : e->curOffset;
        for (unsigned i = 0; i < e->iterHoistCount; i++) {
            if (at < e->iterHoist[i].top || at >= e->iterHoist[i].end) continue;
            e->whyNot = "a call reached a loop an iterator index was hoisted over";
            e->failed = true;
            return;
        }
    }
    if (!e->measuring && e->splitAt != 0 && e->valueDepth > e->splitAt) {
        e->whyNot = "a call stood deeper than the split bank allows";
        e->failed = true;
    }
}

#endif /* __aarch64__ || __arm64__ */
