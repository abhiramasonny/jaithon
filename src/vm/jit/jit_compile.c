/* jit_compile.c -- the compile driver: eligibility, running the two passes, and
 * assembling them into a code arena. */
#include "vm/jit/jit.h"

#include "vm/jit/jit_arm64.h"
/* For jaiJitFieldReadFor: which builtins are one load from their receiver. */
#include "vm/jit/jit_field_read.h"
/* For jaiBuiltinMethod: resolving `xs.len()` to a native needs the runtime's name table. */
/* For jaiOpBranchOperandAt: says which opcodes carry a branch target. */
#include "vm/bytecode/verify.h"
#include "vm/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <string.h>
#include "vm/jit/jit_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

#include <pthread.h>

/* JAITHON_JIT_RECOMPILE=0 stops a partial body from recording the callee that
 * truncated it, which is the whole mechanism: with nothing recorded,
 * ObjFunction::jitBlockedOn is NULL for every body and jaiJitEnterFunc's check
 * is the one load it always was. Gated here rather than on the entry path so
 * the "off" side really does no work, and so the A/B is inside one binary --
 * see the warning at the end of the README about the alternative. */
static bool jitRecompileOn(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_RECOMPILE");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

/* ------------------------------------------------------------------ */
/* Run-time state shared with compiled code                             */
/* ------------------------------------------------------------------ */

/* Derived from the thread's real bounds, not the compiling frame's sp -- that would bail on
 * every entry for a function compiled near the top of stack and called later from deep in the interpreter. */
static uintptr_t stackLimit(void) {
    pthread_t self = pthread_self();
    void  *top  = pthread_get_stackaddr_np(self);
    size_t size = pthread_get_stacksize_np(self);
    if (top == NULL || size == 0) return 0;
    /* Margin covers the deepest compiled frame plus what the interpreter needs to unwind and report the error. */
    return (uintptr_t)top - size + (256u * 1024u);
}

bool eligible(ObjFunction *fn) {
    const char *why = NULL;
    /* Arity 0 is allowed: a method whose only parameter is the receiver has
     * arity 0, and getters are the commonest shape there is. A plain function
     * with no arguments reaches here too and declines on its opcodes. */
    if (fn->arity > JIT_MAX_ARITY) why = "arity";
    else if (fn->maxSlots < 1 || (unsigned)fn->maxSlots > JIT_MAX_SLOTS) why = "maxSlots";
    /* Defaults used to make a function categorically ineligible, which ruled
     * out most library code -- an API designed with optional arguments was
     * uncompilable by construction. It is safe because every entry already
     * requires the arguments to have been supplied in full: callClosure and
     * the one-argument path both test `argc == fn->arity`, and OP_TAIL_CALL
     * reuses its window only for a callee with no defaults at all. A call that
     * omits one therefore never reaches compiled code; it fills the defaults
     * and runs interpreted, exactly as before. */
    else if (fn->flags & (FN_VARIADIC | FN_KWREST)) why = "flags";

    else if (fn->module == NULL) why = "no module";
    else if (fn->chunk.count <= 0) why = "empty";
    if (why != NULL) {
        if (getenv("JAI_JIT_WHY")) {
            fprintf(stderr, "[jit] %s ineligible: %s (arity=%d maxSlots=%d)\n",
                    jitFnLabel(fn), why, (int)fn->arity,
                    (int)fn->maxSlots);
        }
        return false;
    }
    return true;
}

/* JAITHON_JIT_FN_FP_HOMES: let a function-tier body whose locals all fit in
 * x19.. still plan its registers, when that gives a float local a d home. */
static bool jitFnFpHomes(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_FN_FP_HOMES");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

/* Some float local the measuring pass `m` scored as saving more in a d
 * register than in an X one. Only those: an int, a bool or an object has no
 * reason to leave the one-register-per-slot layout. */
static bool fpHomeWanted(const Emit *m, unsigned base, unsigned locals) {
    unsigned top = base + locals;
    if (top > JIT_MAX_SLOTS + 1u) top = JIT_MAX_SLOTS + 1u;
    for (unsigned slot = base; slot < top; slot++) {
        if (m->dynamicLocal[slot]) continue;
        if (m->localKind[slot] != SLOT_FLOAT) continue;
        if (m->slotSaveFp[slot] > m->slotSaveX[slot]) return true;
    }
    return false;
}

/* JAITHON_JIT_FN_HOIST: hoist loop-invariant list headers in the
 * function tier as well as the loop tier. */
static bool jitFnHoist(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_FN_HOIST");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

/* Writes a body into the arena and seals it again, or seals and reports
 * failure.
 *
 * The sealing is the point. `jaiCodeArenaUnseal` turns the WHOLE arena back to
 * read-write, which takes the execute bit off every function already compiled
 * into it -- so an early return between the unseal and the seal leaves the
 * tier's entire back catalogue unexecutable, and the next call into any of it
 * dies with KERN_PROTECTION_FAILURE inside `callClosure`. That is not
 * hypothetical: the write fails exactly when the 1 MB arena is full, which a
 * long enough run reaches, and it produced an intermittent SIGBUS in the test
 * suite that moved around as unrelated changes altered how much got compiled.
 * Every exit from here re-seals. */
uint8_t *arenaEmit(JaiCodeArena *arena, const uint32_t *code,
                          unsigned count) {
    static unsigned alignMask;
    if (alignMask == 0) {
        const char *v = getenv("JAITHON_JIT_ALIGN");
        unsigned a = v != NULL ? (unsigned)atoi(v) : 32u;
        if (a < 32u || (a & (a - 1u)) != 0 || a > 4096u) a = 32u;
        alignMask = a - 1u;
    }
    while ((arena->used & alignMask) != 0) {
        uint32_t pad = jaiA64Nop();
        if (jaiCodeArenaWrite(arena, &pad, sizeof pad) == NULL) {
            jaiCodeArenaSeal(arena);
            return NULL;
        }
    }
    uint8_t *entry = jaiCodeArenaWrite(arena, code, count * sizeof code[0]);
    if (entry == NULL) {
        jaiCodeArenaSeal(arena);
        return NULL;
    }
    if (!jaiCodeArenaSeal(arena)) return NULL;
    return entry;
}

bool jaiJitCompileFunc(ObjClosure *closure, Value *slotBase) {
    ObjFunction *fn = closure->fn;
    if (!eligible(fn)) return false;
    jitLoopInlineSeedRefusals(fn);

    /* Up to a few attempts: each one may discover another slot that two paths
     * disagree about, and the next begins knowing it. */
    bool dynamic[JIT_MAX_SLOTS + 1];
    bool need[JIT_MAX_SLOTS + 1];
    bool nullable[JIT_MAX_SLOTS + 1];
    bool needNull[JIT_MAX_SLOTS + 1];
    memset(dynamic, 0, sizeof dynamic);
    memset(nullable, 0, sizeof nullable);
    for (int attempt = 0; attempt < 4; attempt++) {
        memset(need, 0, sizeof need);
        memset(needNull, 0, sizeof needNull);
        if (compileFuncOnce(closure, slotBase, dynamic, need, nullable,
                            needNull, false)) {
            return true;
        }
        /* What the full attempt learned about clashing locals, kept across
         * the fallback attempts below. Each of them writes `need` afresh, and
         * one that stops EARLIER than the full attempt -- the arms-off retry
         * stops at the first `match` -- reports none of the clashes the full
         * walk found, so the widening step saw nothing to grow and declined a
         * body that had only asked to be compiled again with one slot wider. */
        bool firstNeed[JIT_MAX_SLOTS + 1];
        bool firstNeedNull[JIT_MAX_SLOTS + 1];
        memcpy(firstNeed, need, sizeof firstNeed);
        memcpy(firstNeedNull, needNull, sizeof firstNeedNull);
        /* A loop inline that failed part-way is refused by callee and the
         * body tried again with every other inline kept. Each retry that
         * fails the same way refuses one more callee; a full list refuses
         * them all, so this ends. */
        for (unsigned r = 0; gLoopInlineFailed && r <= JIT_LOOP_REFUSED_MAX;
             r++) {
            if (compileFuncOnce(closure, slotBase, dynamic, need, nullable,
                                needNull, false)) {
                return true;
            }
        }
        /* An inlined body that could not be emitted is not a decline: the
         * same call through the descriptor still compiles, and a compiled
         * form with a real call in it beats none at all. */
        if (gInlineFailed &&
            compileFuncOnce(closure, slotBase, dynamic, need, nullable,
                            needNull, true)) {
            return true;
        }
        /* And the same bargain for the enum-`match` arms: a body that compiled
         * a prefix before they existed has to compile it still. See
         * gMatchUsed. */
        if (gMatchUsed && !gNoMatchArm) {
            gNoMatchArm = true;
            bool ok = compileFuncOnce(closure, slotBase, dynamic, need,
                                      nullable, needNull, false);
            gNoMatchArm = false;
            if (ok) return true;
        }
        /* And again for the nullable return-feedback band. */
        if (gNullableFbUsed && !gNoNullableFb) {
            gNoNullableFb = true;
            bool ok = compileFuncOnce(closure, slotBase, dynamic, need,
                                      nullable, needNull, false);
            gNoNullableFb = false;
            if (ok) return true;
        }
        /* And for the vector blocks, which only the real pass emits: one
         * that outgrew the buffer must not cost the body its scalar form. */
        if (gVectorUsed && !gNoVector) {
            gNoVector = true;
            bool ok = compileFuncOnce(closure, slotBase, dynamic, need,
                                      nullable, needNull, false);
            gNoVector = false;
            if (ok) return true;
        }
        if (jitKeepRetryNeeds()) {
            for (unsigned i = 0; i <= JIT_MAX_SLOTS; i++) {
                need[i]     = need[i] || firstNeed[i];
                needNull[i] = needNull[i] || firstNeedNull[i];
            }
        }
        bool grew = false;
        for (unsigned i = 0; i <= JIT_MAX_SLOTS; i++) {
            if (need[i] && !dynamic[i]) { dynamic[i] = true; grew = true; }
            /* Dynamic wins: it is the more general representation, and a slot
             * that wants both is one the nullable form cannot describe. */
            if (needNull[i] && !dynamic[i] && !nullable[i]) {
                nullable[i] = true; grew = true;
            }
        }
        if (!grew) return false;
    }
    return false;
}

bool gJitColdDecline;

/* JAITHON_JIT_EARLY_UNARMED=0 installs a body whose walk stopped on the
 * straight-line path from its entry, as the tier always did. */
static bool jitEarlyUnarmed(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_EARLY_UNARMED");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

/* A body whose walk stopped -- emitUnarmedDeopt -- before its first branch
 * deoptimises on EVERY call: there is no path through it that avoids the
 * stop. Compiled, each call enters the body, runs a few instructions, writes
 * a deopt record and has the interpreter rebuild the frame and run the rest;
 * not compiled, the interpreter just runs it. With a short prefix the second
 * is far cheaper. `check --no-cache parser.jai` was making about 110,000 such
 * deopts, ten thousand apiece in the expression-precedence chain:
 * `_peek_compare_op` stopped at `_compare_op` 13 bytes in and never recompiled
 * because that callee never compiled either.
 *
 * Declined as a COLD decline when the stop is a call to a function with no
 * compiled form yet, so the attempt budget is not spent waiting for it; any
 * other stop declines as usual. Only straight-line prefixes of fewer than
 * EARLY_UNARMED_MAX instructions are refused -- past that, the compiled prefix
 * is worth the deopt. */
enum { EARLY_UNARMED_MAX = 24 };

static bool earlyUnarmedDecline(Emit *e, ObjFunction *fn, ObjClosure *closure) {
    if (!jitEarlyUnarmed() || !e->haveFirstUnarmed) return false;
    const Chunk *c = &fn->chunk;
    uint32_t stopAt = e->firstUnarmedAt;
    unsigned n = 0;
    for (int at = 0; at < (int)stopAt;) {
        int len = instructionLength(c, at);
        if (len <= 0) return false;
        if (jaiOpBranchOperandAt(c->code[at]) >= 0) return false;
        if (at > 0 && offsetIsBranchTarget(c, (uint32_t)at)) return false;
        if (++n >= EARLY_UNARMED_MAX) return false;
        at += len;
    }
    if (stopAt > 0 && offsetIsBranchTarget(c, stopAt)) return false;
    if (fn->exceptionCount != 0) return false;   /* a `try` anywhere: leave it be */
    bool cold = false;
    if (c->code[stopAt] == OP_GET_GLOBAL &&
        (size_t)stopAt + 4 <= (size_t)c->count) {
        Value gv;
        ObjFunction *gfn =
            globalFunction(closure, jaiReadU24(c->code + stopAt + 1), &gv);
        cold = gfn != NULL && gfn != fn && gfn->jitFunc == NULL;
    }
    gJitColdDecline = cold;
    if (getenv("JAI_JIT_WHY")) {
        fprintf(stderr, "[jit] %s stopped: the walk stops at %u, %u "
                "instructions in and before any branch -- every call would "
                "deopt there\n", jitFnLabel(fn), stopAt, n);
    }
    return true;
}

bool compileFuncOnce(ObjClosure *closure, Value *slotBase,
                     const bool *dynamic, bool *needDynamic,
                     const bool *nullable, bool *needNullable,
                     bool noInline) {
    ObjFunction *fn = closure->fn;
    jitBranchTargetsReset();
    gInlineFailed   = false;
    gLoopInlineFailed = false;
    gMatchUsed      = false;
    gNullableFbUsed = false;
    gVectorUsed     = false;
    gJitColdDecline = false;

    if (getenv("JAI_JIT_WHY")) {
        fprintf(stderr, "[jit] considering %s\n",
                jitFnLabel(fn));
    }

    JaiCodeArena *arena = jaiJitArena();
    if (arena == NULL) return false;

    int *map = JAI_ALLOC(int, fn->chunk.count + 1);
    int64_t *depths = JAI_ALLOC(int64_t, fn->chunk.count + 1);
    int *chunkDepth = chunkDepthTable(fn);
    for (int i = 0; i <= fn->chunk.count; i++) { map[i] = -1; depths[i] = -1; }


    /* Static, not automatic: at this size two of them would be a large stack
     * frame, and compilation is not reentrant -- nothing it calls compiles
     * anything. */
    jitRangeReset();
    static Emit e;
    jitEmitReset(&e);
    memcpy(e.dynamicLocal, dynamic, sizeof e.dynamicLocal);
    memcpy(e.nullableLocal, nullable, sizeof e.nullableLocal);
    e.arity        = fn->arity;
    e.inlHomeLo    = jitFrameWindow(fn);
    e.noInline     = noInline;
    e.offsetToInst  = map;
    e.offsetToDepth = depths;
    e.chunkDepth = chunkDepth;
    e.chunkDepthCount = fn->chunk.count + 1;
    e.limitLiteral = -1;
    e.bailBlock    = -1;
    e.litPool      = jitLitPoolOn();

    /* The prologue can't be emitted first: its save set depends on how deep the operand stack gets,
     * which only the body knows. So the body goes into the buffer at a fixed offset and the prologue is written in front of it afterwards, with every instruction index shifted by the same amount. */
    static Emit body;
    jitEmitReset(&body);
    memcpy(body.dynamicLocal, dynamic, sizeof body.dynamicLocal);
    memcpy(body.nullableLocal, nullable, sizeof body.nullableLocal);
    body.arity        = fn->arity;
    body.inlHomeLo    = jitFrameWindow(fn);
    body.noInline     = noInline;
    /* The measuring pass runs with slot 0 available, purely to find out
     * whether the body reads it; the real pass then drops it if not. */
    body.base         = 0;
    body.locals       = (unsigned)fn->maxSlots;
    body.usesUpvalues = fn->upvalueCount > 0;
    body.callsOut     = !gMapKernel;   /* the measuring pass may emit one */
    body.mapKernel    = gMapKernel;
    body.mapKernelKind = gMapKernelKind;
    e.mapKernel       = gMapKernel;
    e.mapKernelKind   = gMapKernelKind;
    body.measuring    = true;
    body.litPool      = jitLitPoolOn();
    body.descOffset   = 16u;
    body.offsetToInst = map;
    body.offsetToDepth = depths;
    body.chunkDepth = chunkDepth;
    body.chunkDepthCount = fn->chunk.count + 1;
    /* So the per-slot charges the accessors record are weighted by how deeply
     * nested the site is. Without it every site in the function counts the
     * same and `n`, read once to set the loop up, outranks nothing. */
    body.loopDepth = loopDepthFor(&fn->chunk, &body.loopDepthCount);
    /* "Never" for every range the hoist planner reads; a zeroed Emit would
     * claim every slot was written and subscripted at offset 0. OSR's probe
     * starts the same way. */
    for (unsigned i = 0; i <= JIT_MAX_SLOTS; i++) {
        body.slotWriteLo[i] = UINT32_MAX;
        body.slotIndexLo[i] = UINT32_MAX;
        body.slotStoreLo[i] = UINT32_MAX;
        body.slotEqLo[i]    = UINT32_MAX;
        body.spanLo[i]   = INT32_MAX;
        body.spanHi[i]   = INT32_MIN;
        body.spanOk[i]   = true;
        body.spanSeen[i] = false;
    }
    if (!seedLocals(&body, slotBase, jitPolyParamMask(fn))) {
        if (getenv("JAI_JIT_WHY")) {
            fprintf(stderr, "[jit] %s stopped: %s\n",
                    jitFnLabel(fn),
                    body.whyNot ? body.whyNot : "its arguments");
        }
        jitFree(map, depths, chunkDepth, fn->chunk.count + 1);
        return false;
    }

    /* A first pass with a provisional frame, only to learn maxValue. The
     * emitted words are thrown away: frameBytes appears in the epilogue, so
     * they would be wrong. */
    body.savedCount = JIT_MAX_SAVED;
    body.frameBytes = 16 + 8 * JIT_MAX_SAVED + 8;   /* 16-aligned below */
    body.frameBytes = (body.frameBytes + 15u) & ~15u;
    /* Snapshot before the walk, so the chain diagnostic can re-run it. */
    static Emit chainProto;
    if (jitChainOn()) memcpy(&chainProto, &body, sizeof body);
    if (!compileBody(&body, closure) || body.pendingRetry) {
        memcpy(needDynamic, body.needDynamic, sizeof body.needDynamic);
        memcpy(needNullable, body.needNullable, sizeof body.needNullable);
        gJitColdDecline = body.coldCallee && !body.pendingRetry;
        if (getenv("JAI_JIT_WHY")) {
            /* A RETRY IS NOT A REFUSAL, and printing it as one cost a whole
             * session of analysis. This exit is `!compileBody(...) ||
             * body.pendingRetry`: on the retry arm the walk SUCCEEDED and is
             * only asking to run again with a clashing local widened, so
             * nothing ever set a reason -- and declineReason then falls back
             * to the name of whatever opcode happened to be last. `_fuse_at`,
             * the largest single body on the compiler workload, was read as
             * "declining at OP_RETURN" for exactly that reason. It declines
             * nowhere near there. See Emit::pendingRetry. */
            if (body.pendingRetry) {
                fprintf(stderr,
                        "[jit] %s asked to retry (measuring): a local wants a "
                        "wider kind\n",
                        jitFnLabel(fn));
            } else {
                fprintf(stderr, "[jit] %s stopped (measuring): %s\n",
                        jitFnLabel(fn),
                        declineReason(&body));
            }
        }
        /* Chasing a chain from a retry walks a body that has not refused. */
        if (jitChainOn() && !body.pendingRetry) {
            reportChain(&chainProto, &body, closure, fn);
        }
        jitFree(map, depths, chunkDepth, fn->chunk.count + 1);
        return false;
    }

    /* A self-call cannot reproduce slot 0: no register holds the callee. A
     * body that both recurses and reads slot 0 is not compiled. */
    if (body.usesSlot0 && body.hasSelfCall) {
        if (getenv("JAI_JIT_WHY")) {
            fprintf(stderr, "[jit] %s stopped: a body that both recurses and reads slot 0\n",
                    jitFnLabel(fn));
        }
        jitFree(map, depths, chunkDepth, fn->chunk.count + 1);
        return false;
    }
    /* A kernel takes one element in x0 and stores one kind of result. */
    if (gMapKernel &&
        (body.usesSlot0 || !body.sawReturn ||
         body.returnKind != (SlotKind)gMapKernelKind ||
         body.hasSelfCall || body.unarmedOp != 0)) {
        jitFree(map, depths, chunkDepth, fn->chunk.count + 1);
        return false;
    }
    e.base         = body.usesSlot0 ? 0u : 1u;
    /* The measuring pass has walked every return this pass will: if they
     * disagreed there, every return site here carries its own tag in x1.
     * Decided before the first site is emitted, because x1's meaning has to
     * be one thing for the whole body. */
    e.dynamicReturn = body.returnKind == SLOT_DYNAMIC;
    /* Only as far as the body reaches, never the whole window. */
    unsigned highest = body.maxSlotUsed;
    if (highest < fn->arity) highest = fn->arity;
    e.locals       = highest + 1u - e.base;
    e.usesUpvalues = fn->upvalueCount > 0;

    unsigned argCount = fn->arity + 1u - e.base;
    unsigned closureArg = argCount;
    if (e.usesUpvalues) argCount++;
    if (argCount > JIT_MAX_ARITY) {
        e.whyNot = "more incoming arguments than argument registers";
    }

    unsigned extra = e.usesUpvalues ? 1u : 0u;
    unsigned saved = e.locals + extra + body.maxValue;
    for (unsigned i = 0; i <= JIT_MAX_SLOTS; i++) {
        /* A tag only has somewhere to live in the frame. One dynamic slot used
         * to send every local to the frame with it; now it sends only itself,
         * because the plan below is per slot. */
        if (e.dynamicLocal[i]) { saved = JIT_MAX_SAVED + 1; break; }
    }
    /* Everything fits in x19.., but a float local that the measuring pass
     * says is cheaper in a d register would pay a cross-register-file `fmov`
     * on every read and write there -- and for a loop-carried value both sit
     * on the dependency chain, so `p = p * x` costs fmov+fmul+fmov instead of
     * one fmul. The plan below is the only mode with d homes, so take it. */
    bool fpPlan = saved <= JIT_MAX_SAVED && jitFnFpHomes() &&
                  fpHomeWanted(&body, e.base, e.locals);
    if (saved > JIT_MAX_SAVED || fpPlan) {
        /* Too many to keep in registers, so the operand stack takes the
         * registers first -- that is expression depth, not the number of
         * variables a function happens to declare -- and whatever is left over
         * goes to the slots that earn it. What does not earn one lives in the
         * frame. */
        e.spilled = true;
        saved = extra + body.maxValue;
        if (saved > JIT_MAX_SAVED) {
            e.whyNot = "the operand stack alone exceeds the registers";
        } else {
            planSlotRegisters(&e, &body, JIT_MAX_SAVED - saved, NULL, NULL);
            saved += e.xLocals;
        }
    }
    if (e.whyNot != NULL) {
        if (getenv("JAI_JIT_WHY")) {
            fprintf(stderr, "[jit] %s stopped: %s (%u locals, %u stack)\n",
                    jitFnLabel(fn), e.whyNot, e.locals,
                    body.maxValue);
        }
        jitFree(map, depths, chunkDepth, fn->chunk.count + 1);
        return false;
    }

    /* A kernel keeps its index, its bound and &gJitMapRun in the three
     * callee-saved registers above everything the body was planned into. */
    if (gMapKernel) {
        unsigned want = gMapKernelKind == (uint8_t)SLOT_BOOL ? 4u : 3u;
        if (saved + want > JIT_MAX_SAVED) {
            jitFree(map, depths, chunkDepth, fn->chunk.count + 1);
            return false;
        }
        e.mapKernelReg = JIT_FIRST_SAVED + saved;
        saved += want;
    }
    e.savedCount = saved;
    e.callsOut   = body.callsOut;
    /* The real pass must ask growKeepsHere the measuring pass's question: a
     * push inside a loop keeps its registers there, so a body planned with a
     * header hoisted over that push saw no call -- and a real pass without the
     * table reads the same push as a call and refuses the compile at the
     * hoist ratchet. That turned every function that pushes in a loop into a
     * refusal once the function tier planned hoists (2.6x slower). OSR sets
     * both passes the same way. */
    e.loopDepth      = body.loopDepth;
    e.loopDepthCount = body.loopDepthCount;
    unsigned frame = 16u + 8u * saved;
    if (e.spilled) {
        e.localsFrameOffset = frame;
        frame += 16u * e.locals;
        frame = (frame + 15u) & ~15u;
    }
    if (e.callsOut) {
        e.descOffset = frame;
        frame += (unsigned)sizeof(JitCallDesc);
    }
    if (e.fpLocals > 0) {
        /* v8..v15 are callee-saved in their low 64 bits, which is exactly a
         * double, so str d / ldr d is the whole protocol -- but this tier is
         * itself a callee, so the ones it takes have to be put back. */
        e.fpSaveOffset = (frame + 7u) & ~7u;
        frame = e.fpSaveOffset + 8u * e.fpLocals;
    }
    e.frameBytes = (frame + 15u) & ~15u;
    if (e.frameBytes > 4095u) {
        if (getenv("JAI_JIT_WHY")) {
            fprintf(stderr, "[jit] %s stopped: frame of %u bytes\n",
                    jitFnLabel(fn), e.frameBytes);
        }
        jitFree(map, depths, chunkDepth, fn->chunk.count + 1);
        return false;
    }

    /* An early-return arm tested on the argument registers, before the frame
     * exists. See emitEarlyReturnArm. */
    {
        unsigned early = e.usesUpvalues ? argCount - 1u : argCount;
        if (emitEarlyReturnArm(&e, &body, fn, early) && getenv("JAI_JIT_WHY")) {
            fprintf(stderr, "[jit] %s returns early before its frame\n",
                    jitFnLabel(fn));
        }
    }

    /* Prologue. */
    emitFrameEnter(&e);
    emitSaveRestore(&e, true);
    emitFpSaveRestore(&e, true);
    /* A kernel checks the stack once, then loops from here: element `i` into
     * x0, where a call would have put its argument, and on into the same
     * argument moves and local zeroing a call runs. */
    int guardLoad = -1;
    unsigned guardBranch = 0;
    if (gMapKernel) {
        guardLoad = (int)e.count;
        emit(&e, jaiA64LdrLit(JIT_SCRATCH_A, 0));      /* patched below */
        emit(&e, jaiA64CmpSpX(JIT_SCRATCH_A));
        guardBranch = e.count;
        emit(&e, jaiA64BCond(JAI_A64_LO, 0));          /* patched below */
        unsigned rI = e.mapKernelReg, rN = rI + 1u, rG = rI + 2u;
        emitConst64(&e, rG, (int64_t)(uintptr_t)&gJitMapRun);
        emit(&e, jaiA64LdrX(rI, rG, (unsigned)offsetof(JitMapRun, i)));
        emit(&e, jaiA64LdrX(rN, rG, (unsigned)offsetof(JitMapRun, n)));
        bool filter = gMapKernelKind == (uint8_t)SLOT_BOOL;
        if (filter) {
            emit(&e, jaiA64LdrX(rI + 3u, rG,
                                (unsigned)offsetof(JitMapRun, j)));
        }
        e.mapKernelHead = (int)e.count;
        emit(&e, jaiA64SubsX(31, rI, rN));
        e.mapKernelExit = (int)e.count;
        emit(&e, jaiA64BCond(JAI_A64_GE, 0));          /* patched below */
        /* Where every way out but the last says which element it was on. */
        emit(&e, jaiA64StrX(rI, rG, (unsigned)offsetof(JitMapRun, i)));
        if (filter) {
            emit(&e, jaiA64StrX(rI + 3u, rG,
                                (unsigned)offsetof(JitMapRun, j)));
        }
        emit(&e, jaiA64LdrX(JIT_SCRATCH_C, rG,
                            (unsigned)offsetof(JitMapRun, src)));
        emit(&e, jaiA64LdrXRegLsl3(0, JIT_SCRATCH_C, rI));
    }
    /* Real arguments land in local registers in order; the closure (if any) lives just past the locals,
     * where closureReg expects it. Placing it by argument index instead once put it three registers low, and the first upvalue read dereferenced whatever was there. */
    unsigned realArgs = e.usesUpvalues ? argCount - 1u : argCount;
    for (unsigned i = 0; i < realArgs; i++) {
        unsigned slot = e.base + i;
        if (!e.spilled) {
            emit(&e, jaiA64MovX(JIT_FIRST_SAVED + i, i));
        } else if (e.slotXReg[slot] != 0) {
            /* Arguments arrive in x0..x7 and homes start at x19, so no
             * destination here can be a later argument's source. */
            emit(&e, jaiA64MovX(e.slotXReg[slot], i));
        } else if (e.slotFpReg[slot] != 0) {
            emit(&e, jaiA64FmovDX(e.slotFpReg[slot], i));
        } else {
            /* Spilled local is a whole Value: tag first, payload 8 bytes on. Writing the payload at the tag's
             * offset instead leaves the payload word untouched -- the first read then gets whatever garbage the frame held, often a small int that reads as a pointer, crashing somewhere else entirely. */
            /* From the measuring pass: `e`'s own kinds are seeded after this
             * point, so reading them here would take whatever the struct was
             * zeroed to. */
            if (localTagInFrame(&e, slot)) {
                unsigned tag = localTagFor(&body, slot);
                /* Payload-dependent for every object-ish kind, exactly as
                 * localOut writes one: a null argument arrives as a zero
                 * payload (jitArgIn's SLOT_MAYBE_INST arm), and a constant
                 * VAL_OBJ over it would leave the frame claiming an object at
                 * address zero -- which localIn's guard would then trust as
                 * far as `Obj.type`, and which a deopt copies out verbatim as
                 * OBJ_VAL(NULL) for the interpreter to trip over. The other
                 * VAL_OBJ kinds cannot be null (jitArgIn refuses), so for
                 * them the csel below only ever picks the same VAL_OBJ. */
                if (tag == VAL_OBJ) {
                    emitTagFor(&e, SLOT_MAYBE_INST, i, JIT_SCRATCH_D,
                               JIT_SCRATCH_C);
                } else {
                    emit(&e, jaiA64MovzX(JIT_SCRATCH_D, tag, 0));
                }
                emit(&e, jaiA64StrW(JIT_SCRATCH_D, 31, localFrameOff(&e, slot)));
            }
            emit(&e, jaiA64StrX(i, 31, localFrameOff(&e, slot) + 8));
        }
    }
    if (e.usesUpvalues) {
        emit(&e, jaiA64MovX(closureReg(&e), realArgs));
    }
    /* A local the interpreter would have left as NULL_VAL starts at zero here.
     * The checker guarantees definite assignment before any read, so this is
     * belt and braces -- but a register holding the last call's value would be
     * a bug that only shows up under recursion. */
    for (unsigned i = realArgs; i < e.locals; i++) {
        unsigned slot = e.base + i;
        /* An inline's home is written before it is read, and no deopt record
         * or root fill names it, so a stale value there is never seen. */
        if (e.inlHomeLo != 0 && slot >= e.inlHomeLo) continue;
        if (!e.spilled) {
            emit(&e, jaiA64MovzX(JIT_FIRST_SAVED + i, 0, 0));
        } else if (e.slotXReg[slot] != 0) {
            emit(&e, jaiA64MovzX(e.slotXReg[slot], 0, 0));
        } else if (e.slotFpReg[slot] != 0) {
            emit(&e, jaiA64MovzX(JIT_SCRATCH_C, 0, 0));
            emit(&e, jaiA64FmovDX(e.slotFpReg[slot], JIT_SCRATCH_C));
        } else {
            emit(&e, jaiA64MovzX(JIT_SCRATCH_C, 0, 0));
            if (localTagInFrame(&e, slot)) {
                emit(&e, jaiA64MovzX(JIT_SCRATCH_D, VAL_NULL, 0));
                emit(&e, jaiA64StrW(JIT_SCRATCH_D, 31, localFrameOff(&e, slot)));
            }
            emit(&e, jaiA64StrX(JIT_SCRATCH_C, 31, localFrameOff(&e, slot) + 8));
        }
    }
    /* Stack guard: bail rather than run off the end of the thread's stack,
     * so that runaway recursion still becomes a RecursionError. */
    if (!gMapKernel) {
        guardLoad = (int)e.count;
        emit(&e, jaiA64LdrLit(JIT_SCRATCH_A, 0));     /* patched below */
        emit(&e, jaiA64CmpSpX(JIT_SCRATCH_A));        /* every call pays it */
        guardBranch = e.count;
        emit(&e, jaiA64BCond(JAI_A64_LO, 0));         /* patched below */
    }

    unsigned prologue = e.count;

    for (int i = 0; i <= fn->chunk.count; i++) { map[i] = -1; depths[i] = -1; }
    e.offsetToInst  = map;
    e.offsetToDepth = depths;
    e.chunkDepth = chunkDepth;
    e.chunkDepthCount = fn->chunk.count + 1;
    if (!seedLocals(&e, slotBase, jitPolyParamMask(fn))) {
        if (getenv("JAI_JIT_WHY")) {
            fprintf(stderr, "[jit] %s stopped: its locals could not be seeded on the real pass\n",
                    jitFnLabel(fn));
        }
        jitFree(map, depths, chunkDepth, fn->chunk.count + 1);
        return false;
    }
    /* Loop-invariant list headers, as the loop tier hoists them -- see
     * planHoists. What the planner reads is what the measuring pass recorded,
     * carried over the way compileOsr carries its probe's; the pool is
     * x13..x17 alone, since this tier never lends the operand bank out. */
    if (jitFnHoist()) {
        for (unsigned i = 0; i <= JIT_MAX_SLOTS; i++) {
            e.slotWriteLo[i]  = body.slotWriteLo[i];
            e.slotWriteHi[i]  = body.slotWriteHi[i];
            e.slotIndexLo[i]  = body.slotIndexLo[i];
            e.slotIndexHi[i]  = body.slotIndexHi[i];
            e.slotIndexUse[i] = body.slotIndexUse[i];
            e.slotStoreLo[i]  = body.slotStoreLo[i];
            e.slotStoreHi[i]  = body.slotStoreHi[i];
            e.spanLo[i]       = body.spanLo[i];
            e.spanHi[i]       = body.spanHi[i];
            e.spanOk[i]       = body.spanOk[i];
            e.spanBase[i]     = body.spanBase[i];
            e.spanSeen[i]     = body.spanSeen[i];
        }
        e.clobberCount = body.clobberCount;
        e.clobberSpill = body.clobberSpill;
        e.pushCount = body.pushCount;
        e.pushSpill = body.pushSpill;
        for (unsigned i = 0; i < body.pushCount; i++) {
            e.pushOff[i]  = body.pushOff[i];
            e.pushSlot[i] = body.pushSlot[i];
        }
        for (unsigned i = 0; i < body.clobberCount; i++) {
            e.clobberOff[i] = body.clobberOff[i];
        }
        memcpy(e.clobberAlloc, body.clobberAlloc, sizeof e.clobberAlloc);
        e.globalSiteCount = body.globalSiteCount;
        e.globalSiteSpill = body.globalSiteSpill;
        e.globalAccCount = body.globalAccCount;
        e.globalAccSpill = body.globalAccSpill;
        memcpy(e.globalAcc, body.globalAcc, sizeof e.globalAcc);
        memcpy(e.globalOff, body.globalOff, sizeof e.globalOff);
        /* The table the guards will name, so the head can name it before
         * the walk reaches the first access. Both passes resolve the same
         * names against the same table, so the walk agrees. */
        if (e.globalsTable == NULL) {
            e.globalsTable = body.globalsTable;
            e.globalsKeyVersion = body.globalsKeyVersion;
        }
        e.closSiteCount = body.closSiteCount;
        memcpy(e.closSite, body.closSite, sizeof e.closSite);
        e.hoistPoolCount = 0;
        for (unsigned r = 0; r < JIT_FREE_COUNT; r++) {
            e.hoistPool[e.hoistPoolCount++] = (uint8_t)(JIT_FREE_FIRST + r);
        }
        e.scratchRoom = JIT_SCRATCH_BANK_COUNT;
        planHoists(&e, fn, body.localKind);
        if (getenv("JAI_JIT_WHY")) {
            for (unsigned i = 0; i < e.hoistCount; i++) {
                fprintf(stderr,
                        "[jit] %s hoists slot %u's header out of %u..%u into "
                        "x%u%s%s\n",
                        jitFnLabel(fn), e.hoist[i].slot, e.hoist[i].top,
                        e.hoist[i].end, e.hoist[i].itemsReg,
                        e.hoist[i].hasCount ? " with a count" : "",
                        e.hoist[i].hasVer ? " and a version" : "");
            }
            for (unsigned i = 0; i < e.pushHoistCount; i++) {
                fprintf(stderr, "[jit] %s keeps slot %u's push count over "
                        "%u..%u in x%u\n", jitFnLabel(fn), e.pushHoist[i].slot,
                        e.pushHoist[i].top, e.pushHoist[i].end,
                        e.pushHoist[i].countReg);
            }
            for (unsigned i = 0; i < e.iterHoistCount; i++) {
                fprintf(stderr, "[jit] %s keeps the iterator index of %u..%u "
                        "in x%u\n", jitFnLabel(fn), e.iterHoist[i].top,
                        e.iterHoist[i].end, e.iterHoist[i].reg);
            }
            for (unsigned i = 0; i < e.guardHoistCount; i++) {
                fprintf(stderr, "[jit] %s proves the globals guard over "
                        "%u..%u at the head\n", jitFnLabel(fn),
                        e.guardHoist[i].top, e.guardHoist[i].end);
            }
            for (unsigned i = 0; i < e.tagProofCount; i++) {
                fprintf(stderr, "[jit] %s proves a global's tag over %u..%u%s\n",
                        jitFnLabel(fn), e.tagProof[i].top, e.tagProof[i].end,
                        e.tagProof[i].reg ? " and keeps it in a register" : "");
            }
            for (unsigned i = 0; i < e.closHoistCount; i++) {
                fprintf(stderr, "[jit] %s proves slot %u's closure over "
                        "%u..%u at the head, %u upvalue(s) in registers\n",
                        jitFnLabel(fn), e.closHoist[i].slot,
                        e.closHoist[i].top, e.closHoist[i].end,
                        e.closHoist[i].upCount);
            }
        }
    }
    /* declineReason, not e.whyNot: an arm that noted only a whySub used to
     * print "an unsupported operand form", which is how math.sqrt's own body
     * managed to stop on a named refusal and report nothing. */
    if (!compileBody(&e, closure) && getenv("JAI_JIT_WHY")) {
        fprintf(stderr, "[jit] %s stopped: %s\n", jitFnLabel(fn),
                declineReason(&e));
    }
    if (e.failed || e.whyNot != NULL) {
        gJitColdDecline = e.coldCallee && !e.failed;
        jitFree(map, depths, chunkDepth, fn->chunk.count + 1);
        return false;
    }
    /* Everything that assumes one entry per call, or could let the body
     * reach either list -- see jaiJitCompileMapKernel. */
    if (gMapKernel &&
        (e.base != 1u || argCount != 1u || e.usesUpvalues ||
         e.clobbersScratch || e.callsOut || e.unarmedOp != 0 ||
         e.hoistCount != 0 || e.pushHoistCount != 0 ||
         e.iterHoistCount != 0 || e.selfSlowCount != 0 || e.hasSelfCall ||
         e.growCount != 0 || e.coldCount != 0 || e.wroteHeap ||
         e.dynamicReturn || !e.sawReturn ||
         e.returnKind != (SlotKind)gMapKernelKind)) {
        jitFree(map, depths, chunkDepth, fn->chunk.count + 1);
        return false;
    }
    if (!gMapKernel && earlyUnarmedDecline(&e, fn, closure)) {
        jitFree(map, depths, chunkDepth, fn->chunk.count + 1);
        return false;
    }
    if (e.failed) {
        if (getenv("JAI_JIT_WHY")) {
            fprintf(stderr, "[jit] %s stopped: %s\n",
                    jitFnLabel(fn),
                    e.whyNot ? e.whyNot : "the emitter ran out of room");
        }
        jitFree(map, depths, chunkDepth, fn->chunk.count + 1);
        return false;
    }
    (void)prologue;

    /* The kernel's way out once every element is done: a zero verdict, and
     * `i` already equal to `n`. */
    if (gMapKernel) {
        int done = (int)e.count;
        e.code[e.mapKernelExit] =
            jaiA64BCond(JAI_A64_GE, done - e.mapKernelExit);
        emit(&e, jaiA64StrX(e.mapKernelReg, e.mapKernelReg + 2u,
                            (unsigned)offsetof(JitMapRun, i)));
        if (gMapKernelKind == (uint8_t)SLOT_BOOL) {
            emit(&e, jaiA64StrX(e.mapKernelReg + 3u, e.mapKernelReg + 2u,
                                (unsigned)offsetof(JitMapRun, j)));
        }
        emit(&e, jaiA64MovzX(0, 0, 0));
        emitEpilogue(&e, 0);
    }

    /* The bail block: say so, return anything, and let the caller throw the
     * whole computation away. */
    e.bailBlock = (int)e.count;
    emit(&e, jaiA64MovzX(0, 0, 0));
    emitEpilogue(&e, 1);

    /* The callee raised. The interpreter owns the exception and must not run
     * this call again, so this is a third answer, not a bail. */
    e.exceptionExit = (int)e.count;
    emit(&e, jaiA64MovzX(0, 0, 0));
    emitEpilogue(&e, 2);

    emitSelfSlowStubs(&e, closure);

    emitGrowStubs(&e);

    /* One stub per guard, out of line. Each writes the record the interpreter
     * resumes from: the locals, the operand stack as it stood at that
     * instruction, and the offset of the instruction itself. */
    for (unsigned k = 0; k < e.deoptCount; k++) {
        e.deopt[k].stub = (int)e.count;
#ifdef JAI_ALLOC_CENSUS
        /* Same counter the OSR tier's stubs carry (jit_osr.c): a guard whose
         * fired count tracks a loop's iteration count is an armed path that
         * never sticks, which reads as healthy in every other diagnostic. */
        jaiDeoptHitEmit(&e, closure->fn->name ? closure->fn->name->chars : "?",
                        0, k, (uint32_t)e.deopt[k].ip);
#endif
        emitConst64(&e, JIT_SCRATCH_A, (int64_t)(uintptr_t)&gDeopt);

        uint64_t skipLocals = 0;
        for (unsigned i = 0; i < (e.osr ? 0u : e.locals); i++) {
            unsigned slot = e.base + i;
            SlotKind kind = e.localKind[slot];
            /* An opaque slot is one the compiled body never reads, so the tier
             * never learned what is in it -- and jitArgIn passed a raw 0 for
             * it. The interpreter this record hands over to DOES read it, and
             * bindCallArgs has already put the caller's real argument in the
             * frame, so the record must say "not mine" rather than null.
             * See JitDeoptRecord::skipLocals. */
            if (kind == SLOT_OPAQUE) {
                skipLocals |= (uint64_t)1 << i;
                continue;
            }
            /* A loop-bearing inline's home: every guard inside that inline
             * resumes at the caller's OP_CALL, where the callee has not
             * started, and none outside it can see one. Above the caller's
             * maxSlots, so the interpreter's frame has no slot for it. */
            if (e.inlHomeLo != 0 && slot >= e.inlHomeLo) {
                skipLocals |= (uint64_t)1 << i;
                continue;
            }
            /* Only an opaque slot is null; everything else non-scalar is an object. Listing object kinds
             * explicitly instead once wrote a SLOT_OBJ local (string/dict/closure) out as null on every deopt -- invisible until a body holding one could compile and then actually deopt. */
            unsigned tag = kind == SLOT_INT    ? VAL_INT
                         : kind == SLOT_FLOAT  ? VAL_FLOAT
                         : kind == SLOT_BOOL   ? VAL_BOOL
                         : kind == SLOT_OPAQUE ? VAL_NULL
                         : kind == SLOT_NULL   ? VAL_NULL
                                               : VAL_OBJ;
            unsigned at = (unsigned)offsetof(JitDeoptRecord, locals) +
                          i * (unsigned)sizeof(Value);

            /* Nothing to read: the payload is a defined zero either way. */
            if (tag == VAL_NULL) {
                emit(&e, jaiA64MovzX(JIT_SCRATCH_B, tag, 0));
                emit(&e, jaiA64StrW(JIT_SCRATCH_B, JIT_SCRATCH_A, at));
                emit(&e, jaiA64MovzX(JIT_SCRATCH_B, 0, 0));
                emit(&e, jaiA64StrX(JIT_SCRATCH_B, JIT_SCRATCH_A, at + 8));
                continue;
            }

            /* Must describe every local correctly whichever of the three homes it came from -- the one place a
             * register-plan mistake becomes a wrong answer, not a crash. A dynamic slot is the only one whose tag isn't a compile-time fact and the only one the plan never gives a register, so it's the only case that copies a tag through. */
            if (e.spilled && e.slotXReg[slot] == 0 && e.slotFpReg[slot] == 0 &&
                localTagInFrame(&e, slot)) {
                emit(&e, jaiA64LdrW(JIT_SCRATCH_C, 31, localFrameOff(&e, slot)));
                emit(&e, jaiA64StrW(JIT_SCRATCH_C, JIT_SCRATCH_A, at));
                emit(&e, jaiA64LdrX(JIT_SCRATCH_C, 31,
                                    localFrameOff(&e, slot) + 8));
                emit(&e, jaiA64StrX(JIT_SCRATCH_C, JIT_SCRATCH_A, at + 8));
                continue;
            }

            unsigned pr;
            if (!e.spilled) {
                pr = JIT_FIRST_SAVED + i;
            } else if (e.slotXReg[slot] != 0) {
                pr = e.slotXReg[slot];
            } else if (e.slotFpReg[slot] != 0) {
                emit(&e, jaiA64FmovXD(JIT_SCRATCH_C, e.slotFpReg[slot]));
                pr = JIT_SCRATCH_C;
            } else {
                emit(&e, jaiA64LdrX(JIT_SCRATCH_C, 31,
                                    localFrameOff(&e, slot) + 8));
                pr = JIT_SCRATCH_C;
            }
            /* Every object kind, not just maybe-instance. The prologue zeroes
             * the REGISTER home of each local past the arity, and a register
             * carries no tag -- so a deopt taken before the local is assigned
             * pairs that zero with whatever tag `kind` implies. An
             * unconditional VAL_OBJ there manufactures {VAL_OBJ, obj = NULL},
             * which jaiJitEnterOsr's slot scan dereferences: IS_INSTANCE is
             * tag-only in its first half, so it loads Obj.type off address 0.
             * Reading the tag off the payload makes the zero say VAL_NULL,
             * which is what the prologue's own argument arm already does. */
            if (tag == VAL_OBJ) {
                /* Not JIT_SCRATCH_C when C is holding the payload, which it is
                 * whenever the slot came from the frame or an FP home. */
                unsigned spare = pr == JIT_SCRATCH_C ? JIT_SCRATCH_D
                                                     : JIT_SCRATCH_C;
                /* SLOT_MAYBE_INST, not `kind`: emitTagFor only emits the
                 * payload-dependent csel for that kind, and a plain SLOT_INST
                 * would go straight back to an unconditional VAL_OBJ. A local
                 * that HAS been assigned is never null, so the csel picks the
                 * same VAL_OBJ for it. */
                emitTagFor(&e, SLOT_MAYBE_INST, pr, JIT_SCRATCH_B, spare);
            } else {
                emit(&e, jaiA64MovzX(JIT_SCRATCH_B, tag, 0));
            }
            emit(&e, jaiA64StrW(JIT_SCRATCH_B, JIT_SCRATCH_A, at));
            emit(&e, jaiA64StrX(pr, JIT_SCRATCH_A, at + 8));
        }
        /* Written unconditionally, including the zero: gDeopt is one global and
         * a mask left over from another function's stub would silently drop a
         * local this one does describe. */
        emitConst64(&e, JIT_SCRATCH_B, (int64_t)skipLocals);
        emit(&e, jaiA64StrX(JIT_SCRATCH_B, JIT_SCRATCH_A,
                            (unsigned)offsetof(JitDeoptRecord, skipLocals)));

        unsigned valueSeen = 0;
        for (unsigned i = 0; i < e.deopt[k].depth; i++) {
            SlotKind kind = e.deopt[k].kinds[i];
            unsigned at = (unsigned)offsetof(JitDeoptRecord, stack) +
                          i * (unsigned)sizeof(Value);
            if (kind == SLOT_CLASS || kind == SLOT_SELF ||
                kind == SLOT_FUNC || kind == SLOT_NATIVE) {
                /* Neither holds a register; both are compile-time constants. */
                uintptr_t p = kind != SLOT_SELF
                                  ? (uintptr_t)e.deopt[k].classes[i]
                                  : (uintptr_t)closure;
                emit(&e, jaiA64MovzX(JIT_SCRATCH_B, VAL_OBJ, 0));
                emit(&e, jaiA64StrW(JIT_SCRATCH_B, JIT_SCRATCH_A, at));
                emitConst64(&e, JIT_SCRATCH_B, (int64_t)p);
                emit(&e, jaiA64StrX(JIT_SCRATCH_B, JIT_SCRATCH_A, at + 8));
                continue;
            }
            bool fromDesc = e.deopt[k].lastFromDesc &&
                            i + 1 == e.deopt[k].depth;
            if (fromDesc) {
                /* The result of a call that has already happened: it is in the
                 * descriptor, not in a register, and its tag is whatever the
                 * callee actually returned. */
                unsigned rat = e.descOffset +
                               (unsigned)offsetof(JitCallDesc, result);
                emit(&e, jaiA64LdrW(JIT_SCRATCH_B, 31, rat));
                emit(&e, jaiA64StrW(JIT_SCRATCH_B, JIT_SCRATCH_A, at));
                emit(&e, jaiA64LdrX(JIT_SCRATCH_B, 31, rat + 8));
                emit(&e, jaiA64StrX(JIT_SCRATCH_B, JIT_SCRATCH_A, at + 8));
                valueSeen++;
                continue;
            }
            unsigned reg0 = valueBankReg(&e, valueSeen);
            /* The stub is reached by a branch from the guard, so the FP bank
             * still holds whatever it held there. Moving it here rather than
             * before the guard is what keeps the hot path free of it. */
            if (e.deopt[k].fpLive & (1u << valueSeen)) {
                emit(&e, jaiA64FmovXD(reg0, deoptFpSource(&e, k, valueSeen)));
            }
            /* Both nullable kinds, not just the instance one. The ladder
             * below hands anything it does not name an unconditional VAL_OBJ,
             * and for a kind whose payload may be zero that writes
             * {VAL_OBJ, obj = NULL} into the frame for the collector to
             * trace -- the same shape that made an OSR entry segfault. */
            if (kind == SLOT_MAYBE_INST || kind == SLOT_MAYBE_OBJ) {
                emitTagFor(&e, kind, reg0, JIT_SCRATCH_B, JIT_SCRATCH_C);
                emit(&e, jaiA64StrW(JIT_SCRATCH_B, JIT_SCRATCH_A, at));
                emit(&e, jaiA64StrX(reg0, JIT_SCRATCH_A, at + 8));
                valueSeen++;
                continue;
            }
            /* SLOT_NULL is a void call's result entry: register payload zero, tag NOT VAL_OBJ. Reaching this
             * chain through the default arm once wrote a null pointer out tagged as an object. */
            unsigned tag = kind == SLOT_INT   ? VAL_INT
                         : kind == SLOT_FLOAT ? VAL_FLOAT
                         : kind == SLOT_BOOL  ? VAL_BOOL
                         : kind == SLOT_NULL  ? VAL_NULL
                                              : VAL_OBJ;
            unsigned reg = valueBankReg(&e, valueSeen);
            valueSeen++;
            emit(&e, jaiA64MovzX(JIT_SCRATCH_B, tag, 0));
            emit(&e, jaiA64StrW(JIT_SCRATCH_B, JIT_SCRATCH_A, at));
            emit(&e, jaiA64StrX(reg, JIT_SCRATCH_A, at + 8));
        }

        emitConst64(&e, JIT_SCRATCH_B, (int64_t)e.deopt[k].ip);
        emit(&e, jaiA64StrX(JIT_SCRATCH_B, JIT_SCRATCH_A,
                            (unsigned)offsetof(JitDeoptRecord, ip)));
        emit(&e, jaiA64MovzX(JIT_SCRATCH_B, e.base, 0));
        emit(&e, jaiA64StrX(JIT_SCRATCH_B, JIT_SCRATCH_A,
                            (unsigned)offsetof(JitDeoptRecord, base)));
        emit(&e, jaiA64MovzX(JIT_SCRATCH_B, e.locals, 0));
        emit(&e, jaiA64StrX(JIT_SCRATCH_B, JIT_SCRATCH_A,
                            (unsigned)offsetof(JitDeoptRecord, nlocals)));
        emit(&e, jaiA64MovzX(JIT_SCRATCH_B, e.deopt[k].depth, 0));
        emit(&e, jaiA64StrX(JIT_SCRATCH_B, JIT_SCRATCH_A,
                            (unsigned)offsetof(JitDeoptRecord, nstack)));

        emit(&e, jaiA64MovzX(0, 0, 0));
        emitEpilogue(&e, 4);
    }

    /* One throwing stub per operator, out of line: the hot path keeps the same
     * single not-taken b.vs it always had. */
    for (unsigned i = 0; i < 3; i++) {
        if (!e.overflowUsed[i]) { e.overflowStub[i] = -1; continue; }
        e.overflowStub[i] = (int)e.count;
        emit(&e, jaiA64MovzX(0, i, 0));
        emitConst64(&e, JIT_SCRATCH_A, (int64_t)(uintptr_t)&jitThrowOverflow);
        /* Collects only to raise: see jitCallSkipsRoots. */
        e.callExempt = true;
        emit(&e, jaiA64Blr(JIT_SCRATCH_A));
        emit(&e, jaiA64MovzX(0, 0, 0));
        emitEpilogue(&e, 2);
    }

    /* Literal pool, 8-byte aligned so the 64-bit loads are aligned. */
    if ((e.count & 1u) != 0) emit(&e, jaiA64Nop());
    e.limitLiteral = (int)e.count;
    uintptr_t limit = stackLimit();
    if (limit == 0) {
        if (getenv("JAI_JIT_WHY")) {
            fprintf(stderr, "[jit] %s stopped: no stack bound available\n",
                    jitFnLabel(fn));
        }
        jitFree(map, depths, chunkDepth, fn->chunk.count + 1);
        return false;
    }
    emit(&e, (uint32_t)(uint64_t)limit);
    emit(&e, (uint32_t)((uint64_t)limit >> 32));

    if (e.failed) {
        if (getenv("JAI_JIT_WHY")) {
            fprintf(stderr, "[jit] %s stopped: %s\n",
                    jitFnLabel(fn),
                    e.whyNot ? e.whyNot : "the emitter ran out of room");
        }
        jitFree(map, depths, chunkDepth, fn->chunk.count + 1);
        return false;
    }

    e.code[guardLoad] = jaiA64LdrLit(JIT_SCRATCH_A, e.limitLiteral - guardLoad);
    e.code[guardBranch] =
        jaiA64BCond(JAI_A64_LO, e.bailBlock - (int)guardBranch);

    for (unsigned i = 0; i < e.fixupCount; i++) {
        const Fixup *f = &e.fixups[i];
        int target;
        if (f->targetOffset == FIXUP_BAIL) {
            target = e.bailBlock;
        } else if (f->targetOffset == FIXUP_THREW) {
            target = e.exceptionExit;
        } else if (f->targetOffset <= FIXUP_EXIT &&
                   f->targetOffset > FIXUP_EXIT - JIT_MAX_EXIT) {
            target = e.exitStub[FIXUP_EXIT - f->targetOffset];
            if (target < 0) {
                if (getenv("JAI_JIT_WHY")) {
                    fprintf(stderr, "[jit] %s stopped: a stub it branches to "
                                    "was never emitted\n",
                            jitFnLabel(fn));
                }
                jitFree(map, depths, chunkDepth, fn->chunk.count + 1);
                return false;
            }
        } else if (f->targetOffset <= FIXUP_SELFSLOW &&
                   f->targetOffset > FIXUP_SELFSLOW - JIT_MAX_SELF_SLOW) {
            target = e.selfSlow[FIXUP_SELFSLOW - f->targetOffset].stub;
            if (target < 0) {
                if (getenv("JAI_JIT_WHY")) {
                    fprintf(stderr, "[jit] %s stopped: a self-call block was "
                                    "never emitted\n",
                            jitFnLabel(fn));
                }
                jitFree(map, depths, chunkDepth, fn->chunk.count + 1);
                return false;
            }
        } else if (f->targetOffset <= FIXUP_DEOPT &&
                   f->targetOffset > FIXUP_DEOPT - JIT_MAX_DEOPT) {
            target = e.deopt[FIXUP_DEOPT - f->targetOffset].stub;
            if (target < 0) {
                if (getenv("JAI_JIT_WHY")) {
                    fprintf(stderr, "[jit] %s stopped: a stub it branches to "
                                    "was never emitted\n",
                            jitFnLabel(fn));
                }
                jitFree(map, depths, chunkDepth, fn->chunk.count + 1);
                return false;
            }
        } else if (f->targetOffset <= FIXUP_COLD &&
                   f->targetOffset > FIXUP_COLD - JIT_MAX_COLD) {
            target = e.cold[FIXUP_COLD - f->targetOffset].stub;
            if (target < 0) {
                jitFree(map, depths, chunkDepth, fn->chunk.count + 1);
                return false;
            }
        } else if (f->targetOffset <= FIXUP_GROW &&
                   f->targetOffset > FIXUP_GROW - JIT_MAX_GROW) {
            target = e.grow[FIXUP_GROW - f->targetOffset].stub;
            if (target < 0) {
                if (getenv("JAI_JIT_WHY")) {
                    fprintf(stderr, "[jit] %s stopped: a list-growth block was "
                                    "never emitted\n",
                            jitFnLabel(fn));
                }
                jitFree(map, depths, chunkDepth, fn->chunk.count + 1);
                return false;
            }
        } else if (f->targetOffset <= FIXUP_OVF &&
                   f->targetOffset >= FIXUP_OVF - 2u) {
            target = e.overflowStub[FIXUP_OVF - f->targetOffset];
            if (target < 0) {
                if (getenv("JAI_JIT_WHY")) {
                    fprintf(stderr, "[jit] %s stopped: a stub it branches to "
                                    "was never emitted\n",
                            jitFnLabel(fn));
                }
                jitFree(map, depths, chunkDepth, fn->chunk.count + 1);
                return false;
            }
        } else if (f->targetOffset == FIXUP_ENTRY) {
            /* A kernel's entry is not a call's: it runs once. */
            if (gMapKernel) {
                jitFree(map, depths, chunkDepth, fn->chunk.count + 1);
                return false;
            }
            target = 0;
        } else {
            if (f->targetOffset > (uint32_t)fn->chunk.count) {
                if (getenv("JAI_JIT_WHY")) {
                    fprintf(stderr, "[jit] %s stopped: a branch target past the end of the chunk\n",
                            jitFnLabel(fn));
                }
                jitFree(map, depths, chunkDepth, fn->chunk.count + 1);
                return false;
            }
            target = map[f->targetOffset];
            if (target < 0) {
                if (getenv("JAI_JIT_WHY")) {
                    if (e.unarmedOp != 0) {
                        fprintf(stderr, "[jit] %s stopped: %s at %u ended the "
                                "walk, so the branch to offset %u (%s) has "
                                "nowhere to land\n",
                                jitFnLabel(fn),
                                jaiOpName((OpCode)e.unarmedOp), e.unarmedAt,
                                f->targetOffset,
                                f->targetOffset < (uint32_t)fn->chunk.count
                                    ? jaiOpName((OpCode)fn->chunk.code[f->targetOffset])
                                    : "past the end");
                    } else {
                        fprintf(stderr, "[jit] %s stopped: a branch to offset "
                                "%u, which this walk never emitted (%s)\n",
                                jitFnLabel(fn),
                                f->targetOffset,
                                f->targetOffset < (uint32_t)fn->chunk.count
                                    ? jaiOpName((OpCode)fn->chunk.code[f->targetOffset])
                                    : "past the end");
                    }
                }
                jitFree(map, depths, chunkDepth, fn->chunk.count + 1);
                return false;
            }
            /* Registers are assigned from the operand-stack depth at each point, so a join reached at two
             * different depths would read a value out of a register holding something else. The linear bytecode walk can't see that, so it's checked here and declined rather than mis-compiled. */
            if (f->depth >= 0 && depths[f->targetOffset] != f->depth) {
                if (getenv("JAI_JIT_WHY")) {
                    fprintf(stderr, "[jit] %s stopped: offset %u is reached "
                                    "with two different operand stacks\n",
                            jitFnLabel(fn),
                            f->targetOffset);
                }
                jitFree(map, depths, chunkDepth, fn->chunk.count + 1);
                return false;
            }
        }
        int rel = target - f->instIndex;
        uint32_t word = e.code[f->instIndex];
        if ((word & 0xfc000000u) == 0x94000000u) {
            e.code[f->instIndex] = jaiA64Bl(rel);
        } else if (f->conditional && jaiA64IsCbz(word)) {
            e.code[f->instIndex] = jaiA64CbzRetarget(word, rel);
        } else if (f->conditional) {
            e.code[f->instIndex] = jaiA64BCond(word & 0xfu, rel);
        } else {
            e.code[f->instIndex] = jaiA64B(rel);
        }
    }
    /* After every branch is patched and before anything reads the words --
     * the dump below included, so what it shows is what runs. */
    if (!emitLiteralPool(&e)) {
        if (getenv("JAI_JIT_WHY")) {
            fprintf(stderr, "[jit] %s stopped: no room for its constants\n",
                    jitFnLabel(fn));
        }
        jitFree(map, depths, chunkDepth, fn->chunk.count + 1);
        return false;
    }
    /* JAI_JIT_DUMP=<function> writes that function's words to jit_<function>.bin and prints the
     * bytecode-offset-to-instruction map, so the code can be read back with `llvm-mc --disassemble --triple=aarch64` on the file's bytes. Reading the code is how the register plan gets checked at all -- three of this tier's bugs were found no other way. */
    {
        const char *dump = getenv("JAI_JIT_DUMP");
        if (dump != NULL && fn->name != NULL &&
            strcmp(dump, fn->name->chars) == 0) {
            char path[256];
            snprintf(path, sizeof path, "jit_%s.bin", fn->name->chars);
            FILE *fp = fopen(path, "wb");
            if (fp != NULL) {
                fwrite(e.code, sizeof e.code[0], e.count, fp);
                fclose(fp);
                fprintf(stderr, "[jit] %u words to %s\n", e.count, path);
                for (unsigned i = 0; i <= (unsigned)fn->chunk.count; i++) {
                    if (map[i] >= 0) {
                        fprintf(stderr, "[jit] bc %u is inst %d\n", i, map[i]);
                    }
                }
            }
        }
    }
    jitFree(map, depths, chunkDepth, fn->chunk.count + 1);

    /* A `bl` at instruction i must reach instruction 0 of this function, so
     * the recursive-call fixups above are relative to the function's own
     * start, which is where the arena is about to place it. */
    if (!jaiCodeArenaUnseal(arena)) return false;
    /* The entry is 32-aligned, which is two things at once.
     *
     * The literal pool's alignment is what it looks, as the 8-align this
     * replaced already gave. And every body now starts at a fixed offset
     * modulo the fetch block, so a size change ANYWHERE upstream stops
     * relabelling where every later body lands. That relabelling was the
     * suite's largest source of false A/B results: sweeping 0-7 padding nops
     * moved bitops +/-13% and loop_sum +/-7% with byte-identical loop bodies,
     * and matrix_mul +/-18.9% and list_ops +/-15.4% were both observed between
     * binaries with identical dynamic instruction counts. The cost is at most
     * 28 wasted bytes per compiled body in a 1 MB arena. */
    uint8_t *entry = arenaEmit(arena, e.code, e.count);
    if (entry == NULL) {
        /* The one silent decline a body could reach AFTER `[jit] considering`:
         * everything upstream names its reason, so a full arena looked exactly
         * like a walk that stopped for no reason at all. It is also the only
         * decline that says nothing about the body -- a one-instruction
         * `fn init(self) {}` reaches it the same as a thousand-instruction
         * loop, and which one you get depends only on how much code the
         * process has already compiled.
         *
         * Worth naming twice over, because the decline is not the end of it:
         * jaiJitEnter falls through to compileReturnNull and compileAccessor,
         * which write into a DIFFERENT arena and so still succeed. A full
         * arena therefore does not stop compiling, it silently changes which
         * tier compiles -- and that is what exposed compileReturnNull
         * returning null from an initializer (see jit.c). */
        e.whyNot = "the code arena is full";
        if (getenv("JAI_JIT_WHY")) {
            fprintf(stderr, "[jit] %s stopped: %s\n",
                    jitFnLabel(fn), e.whyNot);
        }
        return false;
    }
    jitPerfMapNote(entry, e.count, fn, -1);
    /* Nothing about the function itself changes: the kernel is the run's. */
    if (gMapKernel) {
        gMapKernelEntry = entry;
        return true;
    }

    if (e.whyNot != NULL && getenv("JAI_JIT_WHY")) {
        fprintf(stderr, "[jit] %s stopped: %s\n",
                jitFnLabel(fn), e.whyNot);
    }
    if (e.dynamicReturn) {
        /* A self-call reads x1 as a bare verdict (`subs x1, #0`) and takes x0
         * as the kind mergeReturnKind had settled on when the call was
         * emitted. With a tag in x1 and a different kind on every edge, both
         * of those are wrong, so a body that recurses stays interpreted. */
        if (e.hasSelfCall || e.selfSlowCount > 0) {
            if (getenv("JAI_JIT_WHY")) {
                fprintf(stderr, "[jit] %s stopped: a body returning dynamic "
                                "that also calls itself\n",
                        jitFnLabel(fn));
            }
            return false;
        }
        /* Every site this pass emitted carries its tag, and jitResultOut reads
         * the tag rather than the kind -- so the kind the walk happened to
         * settle on is not what the entry point should believe, even if this
         * pass met fewer returns than the measuring one. */
        if (e.sawReturn) { e.returnKind = SLOT_DYNAMIC; e.returnShape = 0; }
    }
    if (e.assumedIntReturn && e.returnKind != SLOT_INT) {
        if (getenv("JAI_JIT_WHY")) {
            fprintf(stderr, "[jit] %s stopped: a self-call had to guess the "
                            "return kind and guessed wrong\n",
                    jitFnLabel(fn));
        }
        /* A self-call before the first return had to guess, and guessed
         * wrong. */
        return false;
    }
    for (unsigned i = 0; i < argCount; i++) {
        if (e.usesUpvalues && i == closureArg) {
            fn->jitParamKind[i]  = (uint8_t)SLOT_CLOSURE;
            fn->jitParamShape[i] = 0;
            continue;
        }
        fn->jitParamKind[i]  = (uint8_t)e.localKind[i + e.base];
        fn->jitParamShape[i] = e.localShape[i + e.base];
    }
    fn->jitReturnKind = (uint8_t)e.returnKind;
    fn->jitReturnKnown = e.sawReturn;
    fn->jitReturnShape = e.returnShape;
    if (e.returnKind == SLOT_INST && e.returnShape != 0) {
        ObjClass *rc = NULL;
        for (unsigned i = 0; i < e.base + e.locals; i++) {
            if (e.localClass[i] != NULL &&
                e.localClass[i]->shapeId == e.returnShape) {
                rc = e.localClass[i];
                break;
            }
        }
        jaiClassRememberShape(rc);
    }
    fn->jitArgBase    = (uint8_t)e.base;
    fn->jitArgCount   = (uint8_t)argCount;
    fn->jitFuncNoWrite = !e.wroteHeap;

    if (getenv("JAI_JIT_WHY")) {
        fprintf(stderr,
                "[jit] compiled %s  arity=%u locals=%u insts=%u saved=%u "
                "spill=%d xloc=%u fploc=%u fix=%u deopt=%u maxval=%u base=%u\n",
                jitFnLabel(fn), e.arity, e.locals,
                e.count, e.savedCount, (int)e.spilled, e.xLocals, e.fpLocals,
                e.fixupCount, e.deoptCount, body.maxValue, e.base);
        /* A partial compile used to be entirely silent: emitUnarmedDeopt
         * interprets from an unsupported opcode ONWARD rather than declining
         * the body, so "compiled" was printed for a body of which two
         * instructions were compiled and forty were not. That is how OP_NEG
         * stayed hidden long enough to cost 9x, and it was only ever visible
         * when a forward branch happened to dangle past the stopping point.
         *
         * Naming it here turns "which opcode should I arm next" from a manual
         * audit into a grep. */
        if (e.unarmedOp != 0) {
            fprintf(stderr,
                    "[jit] %s walked only to %s%s at %u -- the rest of the body "
                    "is interpreted\n",
                    jitFnLabel(fn),
                    jaiOpName((OpCode)e.unarmedOp),
                    unarmedDetail(fn, e.unarmedOp, e.unarmedAt), e.unarmedAt);
        }
    }

    /* WHICH callee left this body truncated, so the entry path can look again
     * once it compiles. Recorded here rather than at the refusal because a
     * partial compile is a SUCCESS -- emitUnarmedDeopt keeps the prefix and
     * interprets from the unarmed opcode onward -- so the refusal never
     * reaches a decline path and no budget in this tier sees it.
     *
     * Recomputed from (fn, e.unarmedAt) exactly as unarmedDetail prints the
     * name, so there is no new plumbing through the walk to keep in step. It
     * is the LAST unarmed stop, not the first: emitUnarmedDeopt may fire more
     * than once in one body, and this is the one the ceiling was measured on.
     *
     * Cleared on every successful compile, so a body that goes on to compile
     * fully stops being asked about. */
    fn->jitBlockedOn = NULL;
    if (jitRecompileOn() && e.unarmedOp == OP_GET_GLOBAL &&
        (size_t)e.unarmedAt + 4 <= (size_t)fn->chunk.count) {
        Value gv;
        ObjFunction *gfn =
            globalFunction(closure, jaiReadU24(fn->chunk.code + e.unarmedAt + 1),
                           &gv);
        /* Not itself: a body still being compiled has no form to wait for. */
        if (gfn != NULL && gfn != fn) fn->jitBlockedOn = gfn;
    }

    fn->jitFunc = entry;
    jitNoCollectRecord(entry, !e.mayCollect);
    return true;
}

#else

bool jaiJitCompileFunc(ObjClosure *closure, Value *slotBase) {
    (void)closure; (void)slotBase; return false;
}

#endif
