/* jit_hoist_record.c -- what the measuring pass records for the hoist planner:
 * append targets, storage stamps and clobber sites, and the hoist switches. */

#include "vm/jit/jit_arm64.h"
/* For jaiJitFieldReadFor: which builtins are one load from their receiver. */
#include "vm/jit/jit_field_read.h"

#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <string.h>
#include "vm/jit/jit_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

/* JAITHON_JIT_SPLIT_HOISTS=0 keeps a split body's hoists to x13..x17. On by
 * default; see the pool in compileOsr. */
bool jitSplitHoistsOn(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("JAITHON_JIT_SPLIT_HOISTS");
        on = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return on != 0;
}

/* JAITHON_JIT_HOIST_PARTIAL=0 hoists a list header only out of a loop that
 * holds every subscript of its slot. On by default; see planHoists. */
bool jitHoistPartialOn(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("JAITHON_JIT_HOIST_PARTIAL");
        on = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return on != 0;
}

/* JAITHON_JIT_INDEXED_LOAD=0 reads a bounds-proved unboxed element with the
 * add-then-load pair. On by default; see OP_GET_INDEX. */
bool jitIndexedLoadOn(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("JAITHON_JIT_INDEXED_LOAD");
        on = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return on != 0;
}

/* JAITHON_JIT_GROW_KEEPS=0 puts the list-grow stub back to an ordinary call
 * out. On by default.
 *
 * An append whose list is full branches to a stub that calls jitListGrow and
 * comes back. That call made every loop holding a `push` a CALLING loop to the
 * rest of the tier: no hoisted header (regionCalls), no pinned storage, and an
 * operand stack pushed out of x0..x8 -- so a loop that reads three rows and
 * builds a fourth paid the full dispatching price on every read, for the sake
 * of a call that runs a few dozen times in a million appends. With the switch
 * on the stub saves every caller-saved register a body can hold a value in
 * around the call, and the append stops being a clobber; what it still does --
 * move ONE list's items and count -- is recorded separately (notePushTarget)
 * and is the only thing a hoist over it has to answer to. */
bool jitGrowKeeps(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("JAITHON_JIT_GROW_KEEPS");
        on = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return on != 0;
}

/* JAITHON_JIT_HOIST_PIN=0 leaves a hoisted header's element accesses
 * dispatching on the list's storage. On by default.
 *
 * A storage pin is proved once, at OSR entry, and only for a slot the whole
 * region never writes. The rows of a stencil are written by the OUTER loop
 * (`let up = board[r - 1]`), so they were never pinned, and every one of a
 * cell's eight reads paid a load, a compare and a branch to learn a storage
 * that cannot change for the length of the inner loop: nothing in it writes
 * the slot, calls out, or stamps a storage (planHoists and regionStamps say
 * so). The hoist already runs once per entry to that loop, so it proves the
 * storage there -- the one the slot held when the form was compiled -- and
 * deoptimises to the loop head if a later entry brings another. */
bool jitHoistPinOn(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("JAITHON_JIT_HOIST_PIN");
        on = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return on != 0;
}

/* An append to the list held in local `slot` (or JIT_PUSH_UNKNOWN /
 * JIT_PUSH_FRESH) is about to be emitted. See Emit::pushOff. */
void notePushTarget(Emit *e, int slot) {
    if (!e->measuring) return;
    if (e->pushCount >= JIT_MAX_PUSHREC) { e->pushSpill = true; return; }
    /* An inlined body's offsets are the callee's; the caller's own call site
     * is the offset every loop range here is measured in. And its locals are
     * the callee's too, so a slot number means nothing to the caller. */
    if (e->inlining) slot = JIT_PUSH_UNKNOWN;
    e->pushOff[e->pushCount]  = e->inlining ? e->inlIp : e->curOffset;
    e->pushSlot[e->pushCount] = (int16_t)slot;
    e->pushCount++;
}

/* An OP_ELEM_KIND that may change an empty list's storage. See
 * Emit::stampOff. */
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

/* Something about to be emitted can destroy x0..x8 with the body still live:
 * a call out, or one of the two stubs that call and then branch back in. The
 * measuring pass records it so the real pass can choose a bank; the real pass
 * declines if it happens anyway, so a missed site costs a decline and never a
 * value read out of a register a helper overwrote. */

void noteScratchClobber(Emit *e) {
    e->clobbersScratch = true;
    /* A loop-bearing inline's homes are rooted nowhere and its guards re-run
     * the whole call, so nothing inside one may call, allocate or collect.
     * The whitelist admits nothing that does; this makes it a fact. */
    if (e->inlHomes) {
        e->whyNot = "a call inside an inlined loop";
        e->failed = true;
    }
    /* An entry-live sink's homes are a copy of an object something else may
     * still reach, and a call could write it (jit_sink.c). */
    if (sinkHasEntryLive(e)) {
        e->whyNot = "a call out in a loop whose sunk local entered holding an object";
        e->failed = true;
    }
    /* The one place every call out passes through, which makes it the one
     * place a field-kind memo can be retired at all of them; see
     * forgetFieldKinds. The sites that reach here without running user code
     * (a list grow, an instance allocation) only over-retire, which costs the
     * tag guard the read would have emitted anyway. */
    forgetFieldKinds(e);
    e->dynGuarded = 0;
    if (e->measuring) {
        /* An inlined body's offsets are the CALLEE's, so they say nothing
         * about where in the caller this sits; `inlIp` is the caller's own
         * OP_CALL, which is the offset every range in this file is measured
         * in. An inlined body is not supposed to reach here at all (see
         * inlineGlobalCall) -- but "not supposed to" is not "cannot", and a
         * callee offset landing inside a caller loop by coincidence would
         * over-report, not under-report, which is the safe direction. */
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
    /* Same ratchet one granularity down. A hoisted header sits in a
     * caller-saved register for the length of a loop the measuring pass called
     * call-free; a call turning up inside that loop in the real pass means the
     * two walks disagreed, and the header would be read out of a register the
     * helper had overwritten. It cannot happen -- both walk the same bytecode
     * with the same inlining -- so this costs a compile, never an answer. */
    if (!e->measuring && e->hoistCount > 0) {
        uint32_t at = e->inlining ? e->inlIp : e->curOffset;
        for (unsigned i = 0; i < e->hoistCount; i++) {
            if (at < e->hoist[i].top || at >= e->hoist[i].end) continue;
            e->whyNot = "a call reached a loop a header was hoisted out of";
            e->failed = true;
            return;
        }
    }
    /* The same ratchet for the closure hoists (their upvalues sit in hoist
     * registers) and, for any call that could run Jaithon code, the loops
     * whose globals guard was proved at the head. */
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
    /* And the ratchet the split bank rests on. `splitAt` was chosen as the
     * deepest the measuring pass ever saw the stack at one of these, so a real
     * pass standing deeper means the two walks disagreed and an entry in
     * x0..x8 is about to be run over by the helper. Costs a compile. */
    if (!e->measuring && e->splitAt != 0 && e->valueDepth > e->splitAt) {
        e->whyNot = "a call stood deeper than the split bank allows";
        e->failed = true;
    }
}

#endif /* __aarch64__ || __arm64__ */
