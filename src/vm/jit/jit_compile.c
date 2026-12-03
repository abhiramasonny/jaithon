/* jit_compile.c -- the compile driver: eligibility, running the two passes, and
 * assembling them into a code arena. */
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

#include <pthread.h>
#include "common/thread_stack.h"

#define JIT_SCRATCH_SLOTS 8

static _Thread_local Emit **sScratchSlots[JIT_SCRATCH_SLOTS];
static _Thread_local int    sScratchCount;

Emit *jitEmitScratch(Emit **slot) {
    if (*slot == NULL) {
        *slot = calloc(1, sizeof(Emit));
        if (*slot == NULL) JAI_PANIC("out of memory for a JIT compile buffer");
        if (sScratchCount < JIT_SCRATCH_SLOTS) sScratchSlots[sScratchCount++] = slot;
    }
    return *slot;
}

void jitScratchRelease(void) {
    for (int i = 0; i < sScratchCount; i++) {
        free(*sScratchSlots[i]);
        *sScratchSlots[i] = NULL;
    }
    sScratchCount = 0;
    jitNoCollectRelease();
    jitMapKernelsRelease();
    jitBranchTargetsRelease();
    jitRangeReset();
}

static bool jitRecompileOn(void) {
    return true;
}

static uintptr_t stackLimit(void) {
    uintptr_t top;
    size_t size;
    jaiThreadStack(&top, &size);
    if (top == 0 || size == 0) return 0;
    return top - size + (256u * 1024u);
}

bool eligible(ObjFunction *fn) {
    const char *why = NULL;
    if (fn->arity >= JIT_MAX_PARAMS) why = "arity";
    else if (fn->maxSlots < 1 || (unsigned)fn->maxSlots > JIT_MAX_SLOTS) why = "maxSlots";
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

static unsigned incomingStackArg(const Emit *e, unsigned i) {
    return e->frameBytes + 8u * (i - JIT_MAX_ARITY);
}

static bool jitFnFpHomes(void) {
    return true;
}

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

static bool jitFnHoist(void) {
    return true;
}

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

static bool compileFunc(ObjClosure *closure, Value *slotBase);

bool jaiJitCompileFunc(ObjClosure *closure, Value *slotBase) {
    uint8_t noAlloc = jaiGCNoAllocSuspend();
    bool ok = compileFunc(closure, slotBase);
    jaiGCNoAllocResume(noAlloc);
    return ok;
}

static bool compileFunc(ObjClosure *closure, Value *slotBase) {
    ObjFunction *fn = closure->fn;
    if (!eligible(fn)) return false;
    jitLoopInlineSeedRefusals(fn);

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
        bool firstNeed[JIT_MAX_SLOTS + 1];
        bool firstNeedNull[JIT_MAX_SLOTS + 1];
        memcpy(firstNeed, need, sizeof firstNeed);
        memcpy(firstNeedNull, needNull, sizeof firstNeedNull);
        for (unsigned r = 0; gLoopInlineFailed && r <= JIT_LOOP_REFUSED_MAX;
             r++) {
            if (compileFuncOnce(closure, slotBase, dynamic, need, nullable,
                                needNull, false)) {
                return true;
            }
        }
        if (gInlineFailed &&
            compileFuncOnce(closure, slotBase, dynamic, need, nullable,
                            needNull, true)) {
            return true;
        }
        if (gMatchUsed && !gNoMatchArm) {
            gNoMatchArm = true;
            bool ok = compileFuncOnce(closure, slotBase, dynamic, need,
                                      nullable, needNull, false);
            gNoMatchArm = false;
            if (ok) return true;
        }
        bool willWiden = false;
        for (unsigned i = 0; i <= JIT_MAX_SLOTS && attempt < 3; i++) {
            if (!dynamic[i] && (firstNeed[i] || (firstNeedNull[i] && !nullable[i]))) {
                willWiden = true;
            }
        }
        if (gNullableFbUsed && !gNoNullableFb && !willWiden) {
            gNoNullableFb = true;
            bool ok = compileFuncOnce(closure, slotBase, dynamic, need,
                                      nullable, needNull, false);
            gNoNullableFb = false;
            if (ok) return true;
        }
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
            if (needNull[i] && !dynamic[i] && !nullable[i]) {
                nullable[i] = true; grew = true;
            }
        }
        if (!grew) return false;
    }
    return false;
}

_Thread_local bool gJitColdDecline;

static bool jitEarlyUnarmed(void) {
    return true;
}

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
    if (fn->exceptionCount != 0) return false;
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
    jitRepinRoot(gMapKernel ? NULL : fn);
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

    jitRangeReset();
    static _Thread_local Emit *eSlot;
    Emit *const e = jitEmitScratch(&eSlot);
    jitEmitReset(e);
    memcpy(e->dynamicLocal, dynamic, sizeof e->dynamicLocal);
    memcpy(e->nullableLocal, nullable, sizeof e->nullableLocal);
    e->arity        = fn->arity;
    e->inlHomeLo    = jitFrameWindow(fn);
    e->noInline     = noInline;
    e->offsetToInst  = map;
    e->offsetToDepth = depths;
    e->chunkDepth = chunkDepth;
    e->chunkDepthCount = fn->chunk.count + 1;
    e->limitLiteral = -1;
    e->bailBlock    = -1;
    e->litPool      = jitLitPoolOn();

    static _Thread_local Emit *bodySlot;
    Emit *const body = jitEmitScratch(&bodySlot);
    jitEmitReset(body);
    memcpy(body->dynamicLocal, dynamic, sizeof body->dynamicLocal);
    memcpy(body->nullableLocal, nullable, sizeof body->nullableLocal);
    body->arity        = fn->arity;
    body->inlHomeLo    = jitFrameWindow(fn);
    body->noInline     = noInline;
    body->base         = 0;
    body->locals       = (unsigned)fn->maxSlots;
    body->usesUpvalues = fn->upvalueCount > 0;
    body->callsOut     = !gMapKernel;
    body->mapKernel    = gMapKernel;
    body->mapKernelKind = gMapKernelKind;
    e->mapKernel       = gMapKernel;
    e->mapKernelKind   = gMapKernelKind;
    body->measuring    = true;
    body->litPool      = jitLitPoolOn();
    body->descOffset   = 16u;
    body->dynOffset    = 16u;
    body->tailCalls    = chunkTailCalls(&fn->chunk);
    e->tailCalls       = body->tailCalls;
    body->offsetToInst = map;
    body->offsetToDepth = depths;
    body->chunkDepth = chunkDepth;
    body->chunkDepthCount = fn->chunk.count + 1;
    body->loopDepth = loopDepthFor(&fn->chunk, &body->loopDepthCount);
    for (unsigned i = 0; i <= JIT_MAX_SLOTS; i++) {
        body->slotWriteLo[i] = UINT32_MAX;
        body->slotIndexLo[i] = UINT32_MAX;
        body->slotStoreLo[i] = UINT32_MAX;
        body->slotEqLo[i]    = UINT32_MAX;
        body->spanLo[i]   = INT32_MAX;
        body->spanHi[i]   = INT32_MIN;
        body->spanOk[i]   = true;
        body->spanSeen[i] = false;
    }
    if (!seedLocals(body, slotBase, jitPolyParamMask(fn))) {
        if (getenv("JAI_JIT_WHY")) {
            fprintf(stderr, "[jit] %s stopped: %s\n",
                    jitFnLabel(fn),
                    body->whyNot ? body->whyNot : "its arguments");
        }
        jitFree(map, depths, chunkDepth, fn->chunk.count + 1);
        return false;
    }

    body->savedCount = JIT_MAX_SAVED;
    body->frameBytes = 16 + 8 * JIT_MAX_SAVED + 8;
    body->frameBytes = (body->frameBytes + 15u) & ~15u;
    static _Thread_local Emit *chainProtoSlot;
    Emit *const chainProto = jitEmitScratch(&chainProtoSlot);
    if (jitChainOn()) memcpy(chainProto, body, sizeof *body);
    if (!compileBody(body, closure) || body->pendingRetry) {
        memcpy(needDynamic, body->needDynamic, sizeof body->needDynamic);
        memcpy(needNullable, body->needNullable, sizeof body->needNullable);
        gJitColdDecline = body->coldCallee && !body->pendingRetry;
        if (getenv("JAI_JIT_WHY")) {
            if (body->pendingRetry) {
                fprintf(stderr,
                        "[jit] %s asked to retry (measuring): a local wants a "
                        "wider kind\n",
                        jitFnLabel(fn));
            } else {
                fprintf(stderr, "[jit] %s stopped (measuring): %s\n",
                        jitFnLabel(fn),
                        declineReason(body));
            }
        }
        if (jitChainOn() && !body->pendingRetry) {
            reportChain(chainProto, body, closure, fn);
        }
        jitFree(map, depths, chunkDepth, fn->chunk.count + 1);
        return false;
    }

    if (body->usesSlot0 && body->hasSelfCall) {
        if (getenv("JAI_JIT_WHY")) {
            fprintf(stderr, "[jit] %s stopped: a body that both recurses and reads slot 0\n",
                    jitFnLabel(fn));
        }
        jitFree(map, depths, chunkDepth, fn->chunk.count + 1);
        return false;
    }
    if (gMapKernel &&
        (body->usesSlot0 || !body->sawReturn ||
         body->returnKind != (SlotKind)gMapKernelKind ||
         body->hasSelfCall || body->unarmedOp != 0)) {
        jitFree(map, depths, chunkDepth, fn->chunk.count + 1);
        return false;
    }
    e->base         = body->usesSlot0 ? 0u : 1u;
    e->dynamicReturn = body->returnKind == SLOT_DYNAMIC;
    e->dynWritten    = body->dynWritten;
    unsigned highest = body->maxSlotUsed;
    if (highest < fn->arity) highest = fn->arity;
    e->locals       = highest + 1u - e->base;
    e->usesUpvalues = fn->upvalueCount > 0;

    unsigned argCount = fn->arity + 1u - e->base;
    unsigned closureArg = argCount;
    if (e->usesUpvalues) argCount++;
    if (argCount > JIT_MAX_PARAMS) {
        e->whyNot = "more incoming arguments than the entry passes";
    }

    unsigned extra = e->usesUpvalues ? 1u : 0u;
    unsigned saved = e->locals + extra + body->maxValue;
    for (unsigned i = 0; i <= JIT_MAX_SLOTS; i++) {
        if (e->dynamicLocal[i]) { saved = JIT_MAX_SAVED + 1; break; }
    }
    bool fpPlan = saved <= JIT_MAX_SAVED && jitFnFpHomes() &&
                  fpHomeWanted(body, e->base, e->locals);
    if (saved > JIT_MAX_SAVED || fpPlan) {
        e->spilled = true;
        saved = extra + body->maxValue;
        if (saved > JIT_MAX_SAVED) {
            e->whyNot = "the operand stack alone exceeds the registers";
        } else {
            planSlotRegisters(e, body, JIT_MAX_SAVED - saved, NULL, NULL);
            saved += e->xLocals;
        }
    }
    if (e->whyNot != NULL) {
        if (getenv("JAI_JIT_WHY")) {
            fprintf(stderr, "[jit] %s stopped: %s (%u locals, %u stack)\n",
                    jitFnLabel(fn), e->whyNot, e->locals,
                    body->maxValue);
        }
        jitFree(map, depths, chunkDepth, fn->chunk.count + 1);
        return false;
    }

    if (gMapKernel) {
        unsigned want = gMapKernelKind == (uint8_t)SLOT_BOOL ? 4u : 3u;
        if (saved + want > JIT_MAX_SAVED) {
            jitFree(map, depths, chunkDepth, fn->chunk.count + 1);
            return false;
        }
        e->mapKernelReg = JIT_FIRST_SAVED + saved;
        saved += want;
    }
    e->savedCount = saved;
    e->callsOut   = body->callsOut;
    e->loopDepth      = body->loopDepth;
    e->loopDepthCount = body->loopDepthCount;
    unsigned frame = 16u + 8u * saved;
    if (e->spilled) {
        e->localsFrameOffset = frame;
        frame += 16u * e->locals;
        frame = (frame + 15u) & ~15u;
    }
    if (e->callsOut) {
        e->descOffset = frame;
        frame += (unsigned)sizeof(JitCallDesc);
    }
    if (e->fpLocals > 0) {
        e->fpSaveOffset = (frame + 7u) & ~7u;
        frame = e->fpSaveOffset + 8u * e->fpLocals;
    }
    if (body->usesDyn) {
        e->dynOffset = (frame + 15u) & ~15u;
        frame = e->dynOffset + 16u * JIT_MAX_STACK;
    }
    e->frameBytes = (frame + 15u) & ~15u;
    if (e->frameBytes > 4095u) {
        if (getenv("JAI_JIT_WHY")) {
            fprintf(stderr, "[jit] %s stopped: frame of %u bytes\n",
                    jitFnLabel(fn), e->frameBytes);
        }
        jitFree(map, depths, chunkDepth, fn->chunk.count + 1);
        return false;
    }

    {
        unsigned early = e->usesUpvalues ? argCount - 1u : argCount;
        if (early > JIT_MAX_ARITY) early = JIT_MAX_ARITY;
        if (emitEarlyReturnArm(e, body, fn, early) && getenv("JAI_JIT_WHY")) {
            fprintf(stderr, "[jit] %s returns early before its frame\n",
                    jitFnLabel(fn));
        }
    }

    emitFrameEnter(e);
    emitSaveRestore(e, true);
    emitFpSaveRestore(e, true);
    int guardLoad = -1;
    unsigned guardBranch = 0;
    if (gMapKernel) {
        guardLoad = (int)e->count;
        emit(e, jaiA64LdrLit(JIT_SCRATCH_A, 0));
        emit(e, jaiA64CmpSpX(JIT_SCRATCH_A));
        guardBranch = e->count;
        emit(e, jaiA64BCond(JAI_A64_LO, 0));
        unsigned rI = e->mapKernelReg, rN = rI + 1u, rG = rI + 2u;
        emitConst64(e, rG, (int64_t)(uintptr_t)&gJitMapRun);
        emit(e, jaiA64LdrX(rI, rG, (unsigned)offsetof(JitMapRun, i)));
        emit(e, jaiA64LdrX(rN, rG, (unsigned)offsetof(JitMapRun, n)));
        bool filter = gMapKernelKind == (uint8_t)SLOT_BOOL;
        if (filter) {
            emit(e, jaiA64LdrX(rI + 3u, rG,
                                (unsigned)offsetof(JitMapRun, j)));
        }
        e->mapKernelHead = (int)e->count;
        emit(e, jaiA64SubsX(31, rI, rN));
        e->mapKernelExit = (int)e->count;
        emit(e, jaiA64BCond(JAI_A64_GE, 0));
        emit(e, jaiA64StrX(rI, rG, (unsigned)offsetof(JitMapRun, i)));
        if (filter) {
            emit(e, jaiA64StrX(rI + 3u, rG,
                                (unsigned)offsetof(JitMapRun, j)));
        }
        emit(e, jaiA64LdrX(JIT_SCRATCH_C, rG,
                            (unsigned)offsetof(JitMapRun, src)));
        emit(e, jaiA64LdrXRegLsl3(0, JIT_SCRATCH_C, rI));
    }
    unsigned realArgs = e->usesUpvalues ? argCount - 1u : argCount;
    for (unsigned i = 0; i < realArgs; i++) {
        unsigned slot = e->base + i;
        if (i >= JIT_MAX_ARITY) {
            unsigned to = !e->spilled ? JIT_FIRST_SAVED + i
                        : e->slotXReg[slot] != 0 ? e->slotXReg[slot]
                                                : JIT_SCRATCH_A;
            emit(e, jaiA64LdrX(to, 31, incomingStackArg(e, i)));
            if (to != JIT_SCRATCH_A) continue;
            if (e->slotFpReg[slot] != 0) {
                emit(e, jaiA64FmovDX(e->slotFpReg[slot], JIT_SCRATCH_A));
                continue;
            }
            if (localTagInFrame(e, slot)) {
                unsigned tag = localTagFor(body, slot);
                if (tag == VAL_OBJ) {
                    emitTagFor(e, SLOT_MAYBE_INST, JIT_SCRATCH_A,
                               JIT_SCRATCH_D, JIT_SCRATCH_C);
                } else {
                    emit(e, jaiA64MovzX(JIT_SCRATCH_D, tag, 0));
                }
                emit(e, jaiA64StrW(JIT_SCRATCH_D, 31, localFrameOff(e, slot)));
            }
            emit(e, jaiA64StrX(JIT_SCRATCH_A, 31, localFrameOff(e, slot) + 8));
            continue;
        }
        if (!e->spilled) {
            emit(e, jaiA64MovX(JIT_FIRST_SAVED + i, i));
        } else if (e->slotXReg[slot] != 0) {
            emit(e, jaiA64MovX(e->slotXReg[slot], i));
        } else if (e->slotFpReg[slot] != 0) {
            emit(e, jaiA64FmovDX(e->slotFpReg[slot], i));
        } else {
            if (localTagInFrame(e, slot)) {
                unsigned tag = localTagFor(body, slot);
                if (tag == VAL_OBJ) {
                    emitTagFor(e, SLOT_MAYBE_INST, i, JIT_SCRATCH_D,
                               JIT_SCRATCH_C);
                } else {
                    emit(e, jaiA64MovzX(JIT_SCRATCH_D, tag, 0));
                }
                emit(e, jaiA64StrW(JIT_SCRATCH_D, 31, localFrameOff(e, slot)));
            }
            emit(e, jaiA64StrX(i, 31, localFrameOff(e, slot) + 8));
        }
    }
    if (e->usesUpvalues && realArgs >= JIT_MAX_ARITY) {
        emit(e, jaiA64LdrX(closureReg(e), 31, incomingStackArg(e, realArgs)));
    } else if (e->usesUpvalues) {
        emit(e, jaiA64MovX(closureReg(e), realArgs));
    }
    for (unsigned i = realArgs; i < e->locals; i++) {
        unsigned slot = e->base + i;
        if (e->inlHomeLo != 0 && slot >= e->inlHomeLo) continue;
        if (!e->spilled) {
            emit(e, jaiA64MovzX(JIT_FIRST_SAVED + i, 0, 0));
        } else if (e->slotXReg[slot] != 0) {
            emit(e, jaiA64MovzX(e->slotXReg[slot], 0, 0));
        } else if (e->slotFpReg[slot] != 0) {
            emit(e, jaiA64MovzX(JIT_SCRATCH_C, 0, 0));
            emit(e, jaiA64FmovDX(e->slotFpReg[slot], JIT_SCRATCH_C));
        } else {
            emit(e, jaiA64MovzX(JIT_SCRATCH_C, 0, 0));
            if (localTagInFrame(e, slot)) {
                emit(e, jaiA64MovzX(JIT_SCRATCH_D, VAL_NULL, 0));
                emit(e, jaiA64StrW(JIT_SCRATCH_D, 31, localFrameOff(e, slot)));
            }
            emit(e, jaiA64StrX(JIT_SCRATCH_C, 31, localFrameOff(e, slot) + 8));
        }
    }
    if (!gMapKernel) {
        guardLoad = (int)e->count;
        emit(e, jaiA64LdrLit(JIT_SCRATCH_A, 0));
        emit(e, jaiA64CmpSpX(JIT_SCRATCH_A));
        guardBranch = e->count;
        emit(e, jaiA64BCond(JAI_A64_LO, 0));
    }

    unsigned prologue = e->count;

    for (int i = 0; i <= fn->chunk.count; i++) { map[i] = -1; depths[i] = -1; }
    e->offsetToInst  = map;
    e->offsetToDepth = depths;
    e->chunkDepth = chunkDepth;
    e->chunkDepthCount = fn->chunk.count + 1;
    if (!seedLocals(e, slotBase, jitPolyParamMask(fn))) {
        if (getenv("JAI_JIT_WHY")) {
            fprintf(stderr, "[jit] %s stopped: its locals could not be seeded on the real pass\n",
                    jitFnLabel(fn));
        }
        jitFree(map, depths, chunkDepth, fn->chunk.count + 1);
        return false;
    }
    if (jitFnHoist()) {
        for (unsigned i = 0; i <= JIT_MAX_SLOTS; i++) {
            e->slotWriteLo[i]  = body->slotWriteLo[i];
            e->slotWriteHi[i]  = body->slotWriteHi[i];
            e->slotIndexLo[i]  = body->slotIndexLo[i];
            e->slotIndexHi[i]  = body->slotIndexHi[i];
            e->slotIndexUse[i] = body->slotIndexUse[i];
            e->slotStoreLo[i]  = body->slotStoreLo[i];
            e->slotStoreHi[i]  = body->slotStoreHi[i];
            e->spanLo[i]       = body->spanLo[i];
            e->spanHi[i]       = body->spanHi[i];
            e->spanOk[i]       = body->spanOk[i];
            e->spanBase[i]     = body->spanBase[i];
            e->spanSeen[i]     = body->spanSeen[i];
        }
        e->clobberCount = body->clobberCount;
        e->clobberSpill = body->clobberSpill;
        e->pushCount = body->pushCount;
        e->pushSpill = body->pushSpill;
        for (unsigned i = 0; i < body->pushCount; i++) {
            e->pushOff[i]  = body->pushOff[i];
            e->pushSlot[i] = body->pushSlot[i];
        }
        for (unsigned i = 0; i < body->clobberCount; i++) {
            e->clobberOff[i] = body->clobberOff[i];
        }
        memcpy(e->clobberAlloc, body->clobberAlloc, sizeof e->clobberAlloc);
        e->globalSiteCount = body->globalSiteCount;
        e->globalSiteSpill = body->globalSiteSpill;
        e->globalAccCount = body->globalAccCount;
        e->globalAccSpill = body->globalAccSpill;
        memcpy(e->globalAcc, body->globalAcc, sizeof e->globalAcc);
        memcpy(e->globalOff, body->globalOff, sizeof e->globalOff);
        if (e->globalsTable == NULL) {
            e->globalsTable = body->globalsTable;
            e->globalsKeyVersion = body->globalsKeyVersion;
        }
        e->closSiteCount = body->closSiteCount;
        memcpy(e->closSite, body->closSite, sizeof e->closSite);
        e->hoistPoolCount = 0;
        for (unsigned r = 0; r < JIT_FREE_COUNT; r++) {
            e->hoistPool[e->hoistPoolCount++] = (uint8_t)(JIT_FREE_FIRST + r);
        }
        e->scratchRoom = JIT_SCRATCH_BANK_COUNT;
        planHoists(e, fn, body->localKind);
        if (getenv("JAI_JIT_WHY")) {
            for (unsigned i = 0; i < e->hoistCount; i++) {
                fprintf(stderr,
                        "[jit] %s hoists slot %u's header out of %u..%u into "
                        "x%u%s%s\n",
                        jitFnLabel(fn), e->hoist[i].slot, e->hoist[i].top,
                        e->hoist[i].end, e->hoist[i].itemsReg,
                        e->hoist[i].hasCount ? " with a count" : "",
                        e->hoist[i].hasVer ? " and a version" : "");
            }
            for (unsigned i = 0; i < e->pushHoistCount; i++) {
                fprintf(stderr, "[jit] %s keeps slot %u's push count over "
                        "%u..%u in x%u\n", jitFnLabel(fn), e->pushHoist[i].slot,
                        e->pushHoist[i].top, e->pushHoist[i].end,
                        e->pushHoist[i].countReg);
            }
            for (unsigned i = 0; i < e->iterHoistCount; i++) {
                fprintf(stderr, "[jit] %s keeps the iterator index of %u..%u "
                        "in x%u\n", jitFnLabel(fn), e->iterHoist[i].top,
                        e->iterHoist[i].end, e->iterHoist[i].reg);
            }
            for (unsigned i = 0; i < e->guardHoistCount; i++) {
                fprintf(stderr, "[jit] %s proves the globals guard over "
                        "%u..%u at the head\n", jitFnLabel(fn),
                        e->guardHoist[i].top, e->guardHoist[i].end);
            }
            for (unsigned i = 0; i < e->tagProofCount; i++) {
                fprintf(stderr, "[jit] %s proves a global's tag over %u..%u%s\n",
                        jitFnLabel(fn), e->tagProof[i].top, e->tagProof[i].end,
                        e->tagProof[i].reg ? " and keeps it in a register" : "");
            }
            for (unsigned i = 0; i < e->closHoistCount; i++) {
                fprintf(stderr, "[jit] %s proves slot %u's closure over "
                        "%u..%u at the head, %u upvalue(s) in registers\n",
                        jitFnLabel(fn), e->closHoist[i].slot,
                        e->closHoist[i].top, e->closHoist[i].end,
                        e->closHoist[i].upCount);
            }
        }
    }
    const bool bodyOk = compileBody(e, closure);
    if (!bodyOk && getenv("JAI_JIT_WHY")) {
        fprintf(stderr, "[jit] %s stopped: %s\n", jitFnLabel(fn),
                declineReason(e));
    }
    if (!bodyOk || e->failed || e->whyNot != NULL) {
        gJitColdDecline = e->coldCallee && !e->failed;
        jitFree(map, depths, chunkDepth, fn->chunk.count + 1);
        return false;
    }
    if (e->tailCalls && e->usesDyn && e->unarmedOp != 0) {
        if (getenv("JAI_JIT_WHY")) {
            fprintf(stderr, "[jit] %s stopped: a partly compiled body with "
                            "dynamic values and tail calls that must keep "
                            "their frame\n", jitFnLabel(fn));
        }
        jitFree(map, depths, chunkDepth, fn->chunk.count + 1);
        return false;
    }
    if (gMapKernel &&
        (e->base != 1u || argCount != 1u || e->usesUpvalues ||
         e->clobbersScratch || e->callsOut || e->unarmedOp != 0 ||
         e->hoistCount != 0 || e->pushHoistCount != 0 ||
         e->iterHoistCount != 0 || e->selfSlowCount != 0 || e->hasSelfCall ||
         e->growCount != 0 || e->coldCount != 0 || e->wroteHeap ||
         e->dynamicReturn || !e->sawReturn ||
         e->returnKind != (SlotKind)gMapKernelKind)) {
        jitFree(map, depths, chunkDepth, fn->chunk.count + 1);
        return false;
    }
    if (!gMapKernel && earlyUnarmedDecline(e, fn, closure)) {
        jitFree(map, depths, chunkDepth, fn->chunk.count + 1);
        return false;
    }
    if (e->failed) {
        if (getenv("JAI_JIT_WHY")) {
            fprintf(stderr, "[jit] %s stopped: %s\n",
                    jitFnLabel(fn),
                    e->whyNot ? e->whyNot : "the emitter ran out of room");
        }
        jitFree(map, depths, chunkDepth, fn->chunk.count + 1);
        return false;
    }
    (void)prologue;

    if (gMapKernel) {
        int done = (int)e->count;
        e->code[e->mapKernelExit] =
            jaiA64BCond(JAI_A64_GE, done - e->mapKernelExit);
        emit(e, jaiA64StrX(e->mapKernelReg, e->mapKernelReg + 2u,
                            (unsigned)offsetof(JitMapRun, i)));
        if (gMapKernelKind == (uint8_t)SLOT_BOOL) {
            emit(e, jaiA64StrX(e->mapKernelReg + 3u, e->mapKernelReg + 2u,
                                (unsigned)offsetof(JitMapRun, j)));
        }
        emit(e, jaiA64MovzX(0, 0, 0));
        emitEpilogue(e, 0);
    }

    e->bailBlock = (int)e->count;
    emit(e, jaiA64MovzX(0, 0, 0));
    emitEpilogue(e, 1);

    e->exceptionExit = (int)e->count;
    emit(e, jaiA64MovzX(0, 0, 0));
    emitEpilogue(e, 2);

    emitSelfSlowStubs(e, closure);

    emitGrowStubs(e);

    for (unsigned k = 0; k < e->deoptCount; k++) {
        e->deopt[k].stub = (int)e->count;
#ifdef JAI_ALLOC_CENSUS
        jaiDeoptHitEmit(e, closure->fn->name ? closure->fn->name->chars : "?",
                        0, k, (uint32_t)e->deopt[k].ip);
#endif
        emitConst64(e, JIT_SCRATCH_A, (int64_t)(uintptr_t)&gDeopt);

        uint64_t skipLocals = 0;
        for (unsigned i = 0; i < (e->osr ? 0u : e->locals); i++) {
            unsigned slot = e->base + i;
            SlotKind kind = e->localKind[slot];
            if (e->inlHomeLo != 0 && slot >= e->inlHomeLo) {
                skipLocals |= (uint64_t)1 << i;
                continue;
            }
            unsigned at = (unsigned)offsetof(JitDeoptRecord, locals) +
                          i * (unsigned)sizeof(Value);
            // a frame-tagged home holds the whole Value, whatever kind the walk ended on
            if (e->spilled && e->slotXReg[slot] == 0 && e->slotFpReg[slot] == 0 &&
                localTagInFrame(e, slot)) {
                emit(e, jaiA64LdrW(JIT_SCRATCH_C, 31, localFrameOff(e, slot)));
                emit(e, jaiA64StrW(JIT_SCRATCH_C, JIT_SCRATCH_A, at));
                emit(e, jaiA64LdrX(JIT_SCRATCH_C, 31,
                                    localFrameOff(e, slot) + 8));
                emit(e, jaiA64StrX(JIT_SCRATCH_C, JIT_SCRATCH_A, at + 8));
                continue;
            }
            if (kind == SLOT_OPAQUE) {
                skipLocals |= (uint64_t)1 << i;
                continue;
            }
            unsigned tag = kind == SLOT_INT    ? VAL_INT
                         : kind == SLOT_FLOAT  ? VAL_FLOAT
                         : kind == SLOT_BOOL   ? VAL_BOOL
                         : kind == SLOT_OPAQUE ? VAL_NULL
                         : kind == SLOT_NULL   ? VAL_NULL
                                               : VAL_OBJ;

            if (tag == VAL_NULL) {
                emit(e, jaiA64MovzX(JIT_SCRATCH_B, tag, 0));
                emit(e, jaiA64StrW(JIT_SCRATCH_B, JIT_SCRATCH_A, at));
                emit(e, jaiA64MovzX(JIT_SCRATCH_B, 0, 0));
                emit(e, jaiA64StrX(JIT_SCRATCH_B, JIT_SCRATCH_A, at + 8));
                continue;
            }

            unsigned pr;
            if (!e->spilled) {
                pr = JIT_FIRST_SAVED + i;
            } else if (e->slotXReg[slot] != 0) {
                pr = e->slotXReg[slot];
            } else if (e->slotFpReg[slot] != 0) {
                emit(e, jaiA64FmovXD(JIT_SCRATCH_C, e->slotFpReg[slot]));
                pr = JIT_SCRATCH_C;
            } else {
                emit(e, jaiA64LdrX(JIT_SCRATCH_C, 31,
                                    localFrameOff(e, slot) + 8));
                pr = JIT_SCRATCH_C;
            }
            if (tag == VAL_OBJ) {
                unsigned spare = pr == JIT_SCRATCH_C ? JIT_SCRATCH_D
                                                     : JIT_SCRATCH_C;
                emitTagFor(e, SLOT_MAYBE_INST, pr, JIT_SCRATCH_B, spare);
            } else {
                emit(e, jaiA64MovzX(JIT_SCRATCH_B, tag, 0));
            }
            emit(e, jaiA64StrW(JIT_SCRATCH_B, JIT_SCRATCH_A, at));
            emit(e, jaiA64StrX(pr, JIT_SCRATCH_A, at + 8));
        }
        const unsigned bound = e->deopt[k].bindLocal;
        const unsigned nstack = e->deopt[k].depth - (bound != 0 ? 1u : 0u);
        if (bound != 0) skipLocals &= ~((uint64_t)1 << (bound - 1u - e->base));
        emitConst64(e, JIT_SCRATCH_B, (int64_t)skipLocals);
        emit(e, jaiA64StrX(JIT_SCRATCH_B, JIT_SCRATCH_A,
                            (unsigned)offsetof(JitDeoptRecord, skipLocals)));

        unsigned valueSeen = 0;
        for (unsigned i = 0; i < e->deopt[k].depth; i++) {
            SlotKind kind = e->deopt[k].kinds[i];
            unsigned at = i < nstack
                ? (unsigned)offsetof(JitDeoptRecord, stack) +
                      i * (unsigned)sizeof(Value)
                : (unsigned)offsetof(JitDeoptRecord, locals) +
                      (bound - 1u - e->base) * (unsigned)sizeof(Value);
            if (kind == SLOT_CLASS || kind == SLOT_SELF ||
                kind == SLOT_FUNC || kind == SLOT_NATIVE) {
                uintptr_t p = kind != SLOT_SELF
                                  ? (uintptr_t)e->deopt[k].classes[i]
                                  : (uintptr_t)closure;
                emit(e, jaiA64MovzX(JIT_SCRATCH_B, VAL_OBJ, 0));
                emit(e, jaiA64StrW(JIT_SCRATCH_B, JIT_SCRATCH_A, at));
                emitConst64(e, JIT_SCRATCH_B, (int64_t)p);
                emit(e, jaiA64StrX(JIT_SCRATCH_B, JIT_SCRATCH_A, at + 8));
                continue;
            }
            if (kind == SLOT_DYNAMIC) {
                unsigned h = dynHome(e, i);
                emit(e, jaiA64LdrX(JIT_SCRATCH_B, 31, h));
                emit(e, jaiA64StrX(JIT_SCRATCH_B, JIT_SCRATCH_A, at));
                emit(e, jaiA64LdrX(JIT_SCRATCH_B, 31, h + 8u));
                emit(e, jaiA64StrX(JIT_SCRATCH_B, JIT_SCRATCH_A, at + 8u));
                continue;
            }
            bool fromDesc = e->deopt[k].lastFromDesc &&
                            i + 1 == e->deopt[k].depth;
            if (fromDesc) {
                unsigned rat = e->descOffset +
                               (unsigned)offsetof(JitCallDesc, result);
                emit(e, jaiA64LdrW(JIT_SCRATCH_B, 31, rat));
                emit(e, jaiA64StrW(JIT_SCRATCH_B, JIT_SCRATCH_A, at));
                emit(e, jaiA64LdrX(JIT_SCRATCH_B, 31, rat + 8));
                emit(e, jaiA64StrX(JIT_SCRATCH_B, JIT_SCRATCH_A, at + 8));
                valueSeen++;
                continue;
            }
            unsigned reg0 = valueBankReg(e, valueSeen);
            if (e->deopt[k].fpLive & (1u << valueSeen)) {
                emit(e, jaiA64FmovXD(reg0, deoptFpSource(e, k, valueSeen)));
            }
            if (kind == SLOT_MAYBE_INST || kind == SLOT_MAYBE_OBJ) {
                emitTagFor(e, kind, reg0, JIT_SCRATCH_B, JIT_SCRATCH_C);
                emit(e, jaiA64StrW(JIT_SCRATCH_B, JIT_SCRATCH_A, at));
                emit(e, jaiA64StrX(reg0, JIT_SCRATCH_A, at + 8));
                valueSeen++;
                continue;
            }
            unsigned tag = kind == SLOT_INT   ? VAL_INT
                         : kind == SLOT_FLOAT ? VAL_FLOAT
                         : kind == SLOT_BOOL  ? VAL_BOOL
                         : kind == SLOT_NULL  ? VAL_NULL
                                              : VAL_OBJ;
            unsigned reg = valueBankReg(e, valueSeen);
            valueSeen++;
            emit(e, jaiA64MovzX(JIT_SCRATCH_B, tag, 0));
            emit(e, jaiA64StrW(JIT_SCRATCH_B, JIT_SCRATCH_A, at));
            emit(e, jaiA64StrX(reg, JIT_SCRATCH_A, at + 8));
        }

        emitConst64(e, JIT_SCRATCH_B, (int64_t)e->deopt[k].ip);
        emit(e, jaiA64StrX(JIT_SCRATCH_B, JIT_SCRATCH_A,
                            (unsigned)offsetof(JitDeoptRecord, ip)));
        emit(e, jaiA64MovzX(JIT_SCRATCH_B, e->base, 0));
        emit(e, jaiA64StrX(JIT_SCRATCH_B, JIT_SCRATCH_A,
                            (unsigned)offsetof(JitDeoptRecord, base)));
        emit(e, jaiA64MovzX(JIT_SCRATCH_B, e->locals, 0));
        emit(e, jaiA64StrX(JIT_SCRATCH_B, JIT_SCRATCH_A,
                            (unsigned)offsetof(JitDeoptRecord, nlocals)));
        emit(e, jaiA64MovzX(JIT_SCRATCH_B, nstack, 0));
        emit(e, jaiA64StrX(JIT_SCRATCH_B, JIT_SCRATCH_A,
                            (unsigned)offsetof(JitDeoptRecord, nstack)));

        emit(e, jaiA64MovzX(0, 0, 0));
        emitEpilogue(e, 4);
    }

    for (unsigned i = 0; i < 3; i++) {
        if (!e->overflowUsed[i]) { e->overflowStub[i] = -1; continue; }
        e->overflowStub[i] = (int)e->count;
        emit(e, jaiA64MovzX(0, i, 0));
        emitConst64(e, JIT_SCRATCH_A, (int64_t)(uintptr_t)&jitThrowOverflow);
        e->callExempt = true;
        emit(e, jaiA64Blr(JIT_SCRATCH_A));
        emit(e, jaiA64MovzX(0, 0, 0));
        emitEpilogue(e, 2);
    }

    if ((e->count & 1u) != 0) emit(e, jaiA64Nop());
    e->limitLiteral = (int)e->count;
    uintptr_t limit = stackLimit();
    if (limit == 0) {
        if (getenv("JAI_JIT_WHY")) {
            fprintf(stderr, "[jit] %s stopped: no stack bound available\n",
                    jitFnLabel(fn));
        }
        jitFree(map, depths, chunkDepth, fn->chunk.count + 1);
        return false;
    }
    emit(e, (uint32_t)(uint64_t)limit);
    emit(e, (uint32_t)((uint64_t)limit >> 32));

    if (e->failed) {
        if (getenv("JAI_JIT_WHY")) {
            fprintf(stderr, "[jit] %s stopped: %s\n",
                    jitFnLabel(fn),
                    e->whyNot ? e->whyNot : "the emitter ran out of room");
        }
        jitFree(map, depths, chunkDepth, fn->chunk.count + 1);
        return false;
    }

    e->code[guardLoad] = jaiA64LdrLit(JIT_SCRATCH_A, e->limitLiteral - guardLoad);
    e->code[guardBranch] =
        jaiA64BCond(JAI_A64_LO, e->bailBlock - (int)guardBranch);

    for (unsigned i = 0; i < e->fixupCount; i++) {
        const Fixup *f = &e->fixups[i];
        int target;
        if (f->targetOffset == FIXUP_BAIL) {
            target = e->bailBlock;
        } else if (f->targetOffset == FIXUP_THREW) {
            target = e->exceptionExit;
        } else if (f->targetOffset <= FIXUP_EXIT &&
                   f->targetOffset > FIXUP_EXIT - JIT_MAX_EXIT) {
            target = e->exitStub[FIXUP_EXIT - f->targetOffset];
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
            target = e->selfSlow[FIXUP_SELFSLOW - f->targetOffset].stub;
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
            target = e->deopt[FIXUP_DEOPT - f->targetOffset].stub;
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
            target = e->cold[FIXUP_COLD - f->targetOffset].stub;
            if (target < 0) {
                jitFree(map, depths, chunkDepth, fn->chunk.count + 1);
                return false;
            }
        } else if (f->targetOffset <= FIXUP_GROW &&
                   f->targetOffset > FIXUP_GROW - JIT_MAX_GROW) {
            target = e->grow[FIXUP_GROW - f->targetOffset].stub;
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
            target = e->overflowStub[FIXUP_OVF - f->targetOffset];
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
                    if (e->unarmedOp != 0) {
                        fprintf(stderr, "[jit] %s stopped: %s at %u ended the "
                                "walk, so the branch to offset %u (%s) has "
                                "nowhere to land\n",
                                jitFnLabel(fn),
                                jaiOpName((OpCode)e->unarmedOp), e->unarmedAt,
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
        uint32_t word = e->code[f->instIndex];
        if ((word & 0xfc000000u) == 0x94000000u) {
            e->code[f->instIndex] = jaiA64Bl(rel);
        } else if (f->conditional && jaiA64IsCbz(word)) {
            e->code[f->instIndex] = jaiA64CbzRetarget(word, rel);
        } else if (f->conditional) {
            e->code[f->instIndex] = jaiA64BCond(word & 0xfu, rel);
        } else {
            e->code[f->instIndex] = jaiA64B(rel);
        }
    }
    if (!emitLiteralPool(e)) {
        if (getenv("JAI_JIT_WHY")) {
            fprintf(stderr, "[jit] %s stopped: no room for its constants\n",
                    jitFnLabel(fn));
        }
        jitFree(map, depths, chunkDepth, fn->chunk.count + 1);
        return false;
    }
    {
        const char *dump = getenv("JAI_JIT_DUMP");
        if (dump != NULL && fn->name != NULL &&
            strcmp(dump, fn->name->chars) == 0) {
            char path[256];
            snprintf(path, sizeof path, "jit_%s.bin", fn->name->chars);
            FILE *fp = fopen(path, "wb");
            if (fp != NULL) {
                fwrite(e->code, sizeof e->code[0], e->count, fp);
                fclose(fp);
                fprintf(stderr, "[jit] %u words to %s\n", e->count, path);
                for (unsigned i = 0; i <= (unsigned)fn->chunk.count; i++) {
                    if (map[i] >= 0) {
                        fprintf(stderr, "[jit] bc %u is inst %d\n", i, map[i]);
                    }
                }
            }
        }
    }
    jitFree(map, depths, chunkDepth, fn->chunk.count + 1);

    if (!jaiCodeArenaUnseal(arena)) return false;
    uint8_t *entry = arenaEmit(arena, e->code, e->count);
    if (entry == NULL) {
        e->whyNot = "the code arena is full";
        if (getenv("JAI_JIT_WHY")) {
            fprintf(stderr, "[jit] %s stopped: %s\n",
                    jitFnLabel(fn), e->whyNot);
        }
        return false;
    }
    jitPerfMapNote(entry, e->count, fn, -1);
    if (gMapKernel) {
        gMapKernelEntry = entry;
        return true;
    }

    if (e->whyNot != NULL && getenv("JAI_JIT_WHY")) {
        fprintf(stderr, "[jit] %s stopped: %s\n",
                jitFnLabel(fn), e->whyNot);
    }
    if (e->dynamicReturn) {
        if (e->hasSelfCall || e->selfSlowCount > 0) {
            if (getenv("JAI_JIT_WHY")) {
                fprintf(stderr, "[jit] %s stopped: a body returning dynamic "
                                "that also calls itself\n",
                        jitFnLabel(fn));
            }
            return false;
        }
        if (e->sawReturn) { e->returnKind = SLOT_DYNAMIC; e->returnShape = 0; }
    }
    if (e->assumedIntReturn && e->returnKind != SLOT_INT) {
        if (getenv("JAI_JIT_WHY")) {
            fprintf(stderr, "[jit] %s stopped: a self-call had to guess the "
                            "return kind and guessed wrong\n",
                    jitFnLabel(fn));
        }
        return false;
    }
    for (unsigned i = 0; i < argCount; i++) {
        if (e->usesUpvalues && i == closureArg) {
            fn->jitParamKind[i]  = (uint8_t)SLOT_CLOSURE;
            fn->jitParamShape[i] = 0;
            continue;
        }
        fn->jitParamKind[i]  = (uint8_t)e->localKind[i + e->base];
        fn->jitParamShape[i] = e->localShape[i + e->base];
    }
    fn->jitReturnKind = (uint8_t)e->returnKind;
    fn->jitReturnKnown = e->sawReturn;
    fn->jitReturnShape = e->returnShape;
    if ((e->returnKind == SLOT_INST || e->returnKind == SLOT_MAYBE_INST) &&
        e->returnShape != 0) {
        ObjClass *rc = NULL;
        for (unsigned i = 0; i < e->base + e->locals; i++) {
            if (e->localClass[i] != NULL &&
                e->localClass[i]->shapeId == e->returnShape) {
                rc = e->localClass[i];
                break;
            }
        }
        jaiClassRememberShape(rc);
    }
    fn->jitArgBase    = (uint8_t)e->base;
    fn->jitArgCount   = (uint8_t)argCount;
    fn->jitFuncNoWrite = !e->wroteHeap;

    if (getenv("JAI_JIT_WHY")) {
        fprintf(stderr,
                "[jit] compiled %s  arity=%u locals=%u insts=%u saved=%u "
                "spill=%d xloc=%u fploc=%u fix=%u deopt=%u maxval=%u base=%u\n",
                jitFnLabel(fn), e->arity, e->locals,
                e->count, e->savedCount, (int)e->spilled, e->xLocals, e->fpLocals,
                e->fixupCount, e->deoptCount, body->maxValue, e->base);
        if (e->unarmedOp != 0) {
            fprintf(stderr,
                    "[jit] %s walked only to %s%s at %u -- the rest of the body "
                    "is interpreted\n",
                    jitFnLabel(fn),
                    jaiOpName((OpCode)e->unarmedOp),
                    unarmedDetail(fn, e->unarmedOp, e->unarmedAt), e->unarmedAt);
        }
    }

    jaiGCBarrierRef(fn->jitBlockedOn);

    fn->jitBlockedOn = NULL;
    if (jitRecompileOn() && e->unarmedOp == OP_GET_GLOBAL &&
        (size_t)e->unarmedAt + 4 <= (size_t)fn->chunk.count) {
        Value gv;
        ObjFunction *gfn =
            globalFunction(closure, jaiReadU24(fn->chunk.code + e->unarmedAt + 1),
                           &gv);
        if (gfn != NULL && gfn != fn) fn->jitBlockedOn = gfn;
    }

    fn->jitFunc = entry;
    jitNoCollectRecord(entry, !e->mayCollect);
    return true;
}

#else

bool jaiJitCompileFunc(ObjClosure *closure, Value *slotBase) {
    (void)closure; (void)slotBase; return false;
}

void jitScratchRelease(void) {}

#endif
