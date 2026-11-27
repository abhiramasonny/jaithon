// Arm64 JIT frame code: constant loads, prologue and epilogue, branches and
// their deopt fixups, deopt sites, and the one-byte string ordering arm.

#include "vm/jit/jit_arm64.h"
#include "vm/jit/jit_field_read.h"

#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <string.h>
#include "vm/jit/jit_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

bool jitLitPoolOn(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("JAITHON_JIT_LIT_POOL");
        on = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return on != 0;
}

static bool poolConst64(Emit *e, unsigned rd, uint64_t bits) {
    if (!e->litPool || e->litUseCount >= JIT_MAX_LIT_USES) return false;
    unsigned idx = e->litCount;
    for (unsigned i = 0; i < e->litCount; i++) {
        if (e->litVal[i] == bits) { idx = i; break; }
    }
    if (idx == e->litCount) {
        if (e->litCount >= JIT_MAX_LITS) return false;
        e->litVal[e->litCount++] = bits;
    }
    e->litUseInst[e->litUseCount] = (int)e->count;
    e->litUseIdx[e->litUseCount]  = (uint8_t)idx;
    e->litUseCount++;
    emit(e, jaiA64LdrLit(rd, 0));
    return true;
}

void emitConstCmp(Emit *e, unsigned rd, int64_t value) {
    uint64_t bits = (uint64_t)value;
    unsigned words = 0;
    for (unsigned shift = 0; shift < 4; shift++) {
        if (((bits >> (16 * shift)) & 0xffffu) != 0) words++;
    }
    if (words >= 3 && rd != 31 && poolConst64(e, rd, bits)) return;
    emitConst64(e, rd, value);
}

static bool jitPoolChain(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("JAITHON_JIT_POOL_CHAIN");
        on = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return on != 0;
}

void emitChainHeadAddr(Emit *e, unsigned rd) {
    uint64_t bits = (uint64_t)(uintptr_t)&gJitFrames;
    if (jitPoolChain() && poolConst64(e, rd, bits)) return;
    emitConst64(e, rd, (int64_t)bits);
}

bool emitLiteralPool(Emit *e) {
    if (e->litUseCount == 0) return !e->failed;
    if ((e->count & 1u) != 0) emit(e, jaiA64Nop());
    int at[JIT_MAX_LITS];
    for (unsigned i = 0; i < e->litCount; i++) {
        at[i] = (int)e->count;
        emit(e, (uint32_t)e->litVal[i]);
        emit(e, (uint32_t)(e->litVal[i] >> 32));
    }
    if (e->failed || e->count > JIT_MAX_INSTS) return false;
    for (unsigned u = 0; u < e->litUseCount; u++) {
        int inst = e->litUseInst[u];
        if (inst < 0 || (unsigned)inst >= e->count) return false;
        unsigned rt = e->code[inst] & 0x1fu;
        e->code[inst] = jaiA64LdrLit(rt, at[e->litUseIdx[u]] - inst);
    }
    return true;
}

void emitConst64(Emit *e, unsigned rd, int64_t value) {
    if (value >= 0 && value <= 0xffff) {
        emit(e, jaiA64MovzX(rd, (unsigned)value, 0));
        return;
    }
    if (value < 0 && value >= -0x10000) {
        emit(e, jaiA64MovnX(rd, (unsigned)(~(uint64_t)value & 0xffffu)));
        return;
    }
    uint64_t bits = (uint64_t)value;
    unsigned first = 0;
    while (first < 3 && ((bits >> (16 * first)) & 0xffffu) == 0) first++;

    emit(e, jaiA64MovzX(rd, (unsigned)((bits >> (16 * first)) & 0xffffu), first));
    for (unsigned shift = first + 1; shift < 4; shift++) {
        unsigned part = (unsigned)((bits >> (16 * shift)) & 0xffffu);
        if (part != 0) emit(e, jaiA64MovkX(rd, part, shift));
    }
}

void emitSaveRestore(Emit *e, bool save) {
    for (unsigned i = 0; i < e->savedCount; i += 2) {
        unsigned r1 = JIT_FIRST_SAVED + i;
        int32_t at = (int32_t)(16 + 8 * i);
        if (i + 1 < e->savedCount) {
            emit(e, save ? jaiA64StpOff(r1, r1 + 1, 31, at)
                         : jaiA64LdpOff(r1, r1 + 1, 31, at));
        } else {
            emit(e, save ? jaiA64StrX(r1, 31, (unsigned)at)
                         : jaiA64LdrX(r1, 31, (unsigned)at));
        }
    }
}

static bool framePairFits(const Emit *e) { return e->frameBytes <= 504u; }

void emitFrameEnter(Emit *e) {
    if (framePairFits(e)) {
        emit(e, jaiA64StpPre(29, 30, 31, -(int32_t)e->frameBytes));
        return;
    }
    emit(e, jaiA64SubXImm(31, 31, e->frameBytes));
    emit(e, jaiA64StpOff(29, 30, 31, 0));
}

static void emitFrameLeave(Emit *e) {
    if (framePairFits(e)) {
        emit(e, jaiA64LdpPost(29, 30, 31, (int32_t)e->frameBytes));
        return;
    }
    emit(e, jaiA64LdpOff(29, 30, 31, 0));
    emit(e, jaiA64AddXImm(31, 31, e->frameBytes));
}

void emitFpSaveRestore(Emit *e, bool save) {
    for (unsigned i = 0; i < e->fpLocals; i++) {
        unsigned r = JIT_FP_FIRST_SAVED + i;
        unsigned at = e->fpSaveOffset + 8u * i;
        emit(e, save ? jaiA64StrD(r, 31, at) : jaiA64LdrD(r, 31, at));
    }
}

void emitEpilogue(Emit *e, unsigned bailed) {
    emit(e, jaiA64MovzX(1, bailed, 0));
    emitEpilogueKeepX1(e);
}

void emitEpilogueKeepX1(Emit *e) {
    emitFpSaveRestore(e, false);
    emitSaveRestore(e, false);
    emitFrameLeave(e);
    emit(e, jaiA64Ret());
}

static uint32_t exitTargetFor(Emit *e, uint32_t target) {
    for (unsigned i = 0; i < e->exitCount; i++) {
        if (e->exitOffset[i] == target) return FIXUP_EXIT - i;
    }
    if (e->exitCount >= JIT_MAX_EXIT) { e->whyNot = "too many ways out of the loop"; e->failed = true; return FIXUP_EXIT; }
    e->exitOffset[e->exitCount] = target;
    return FIXUP_EXIT - e->exitCount++;
}

static uint32_t osrExitFor(Emit *e, uint32_t target, int keep) {
    if (e->inlining) return exitTargetFor(e, target);
    bool dropsHead = e->hasIter && target == e->iterExit;
    int want = -1;
    if (e->chunkDepth != NULL && (int)target < e->chunkDepthCount &&
        (int)e->osrTop < e->chunkDepthCount) {
        int at = e->chunkDepth[target], head = e->chunkDepth[e->osrTop];
        if (at >= 0 && head >= 0) want = at - head + (dropsHead ? 1 : 0);
    }
    if (want == 0 || (want < 0 && keep == 0)) return exitTargetFor(e, target);
    if (keep < 0 || want != keep || dropsHead) {
        e->whyNot = "a way out of the loop holding a stack the bytecode does "
                    "not vouch for";
        e->failed = true;
        return FIXUP_EXIT;
    }
    unsigned k;
    if (!deoptRecordAt(e, target, false, &k)) return FIXUP_EXIT;
    if ((unsigned)keep > e->deopt[k].depth) {
        e->whyNot = "a way out of the loop deeper than its model";
        e->failed = true;
        return FIXUP_EXIT;
    }
    unsigned seen = 0;
    for (unsigned i = 0; i < (unsigned)keep; i++) {
        if (holdsRegister(e->stack[i])) seen++;
    }
    e->deopt[k].depth = (unsigned)keep;
    e->deopt[k].valueDepth = seen;
    return FIXUP_DEOPT - k;
}

static int depthOfSignature(const Emit *e, int64_t sig) {
    for (int d = (int)e->depth; d >= 0; d--) {
        if (stackSignatureAt(e, (unsigned)d) == sig) return d;
    }
    return -1;
}

void branchTo(Emit *e, uint32_t targetOffset, bool conditional,
                     unsigned cond) {
    if (e->fixupCount >= JIT_MAX_FIXUPS) { e->failed = true; return; }
    fpSyncAll(e);
    settleAll(e);
    if (e->osr && targetOffset < UINT32_MAX - 64u &&
        (targetOffset < e->osrTop || targetOffset >= e->osrEnd)) {
        targetOffset = osrExitFor(e, targetOffset, (int)e->depth);
        if (e->failed) return;
    }
    e->fixups[e->fixupCount].instIndex    = (int)e->count;
    e->fixups[e->fixupCount].targetOffset = targetOffset;
    e->fixups[e->fixupCount].conditional  = conditional;
    e->fixups[e->fixupCount].depth        = stackSignature(e);
    e->fixupCount++;
    emit(e, conditional ? jaiA64BCond(cond, 0) : jaiA64B(0));
}

void branchToDepth(Emit *e, uint32_t targetOffset, unsigned cond,
                          int64_t depthOverride) {
    if (e->fixupCount >= JIT_MAX_FIXUPS) { e->failed = true; return; }
    settleAll(e);
    if (e->osr && targetOffset < UINT32_MAX - 64u &&
        (targetOffset < e->osrTop || targetOffset >= e->osrEnd)) {
        int keep = e->inlining ? 0 : depthOfSignature(e, depthOverride);
        targetOffset = osrExitFor(e, targetOffset, keep);
        if (e->failed) return;
    }
    e->fixups[e->fixupCount].instIndex    = (int)e->count;
    e->fixups[e->fixupCount].targetOffset = targetOffset;
    e->fixups[e->fixupCount].conditional  = true;
    e->fixups[e->fixupCount].depth        = depthOverride;
    e->fixupCount++;
    emit(e, jaiA64BCond(cond, 0));
}

static bool jitDeoptStress(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_DEOPT_STRESS");
        cached = (v != NULL && v[0] != '\0' && strcmp(v, "0") != 0) ? 1 : 0;
    }
    return cached != 0;
}

bool jitModuleCalls(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_MODULE_CALLS");
        cached = (v != NULL && strcmp(v, "0") == 0) ? 0 : 1;
    }
    return cached != 0;
}

unsigned jitJoinMode(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_JOIN");
        cached = 1;
        if (v != NULL) {
            if (strcmp(v, "0") == 0) cached = 0;
            else if (strcmp(v, "2") == 0) cached = 2;
        }
    }
    return (unsigned)cached;
}

bool jitNullableFbOn(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_NULLABLE_FB");
        cached = (v != NULL && strcmp(v, "0") == 0) ? 0 : 1;
    }
    return cached != 0;
}

bool jitMaybeObjStackOn(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_MAYBE_OBJ_STACK");
        cached = (v != NULL && strcmp(v, "1") == 0) ? 1 : 0;
    }
    return cached != 0;
}

bool jitMaybeObjOn(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_MAYBE_OBJ");
        cached = (v != NULL && strcmp(v, "0") == 0) ? 0 : 1;
    }
    return cached != 0;
}

bool jitMatchArm(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_MATCH");
        cached = (v != NULL && strcmp(v, "0") == 0) ? 0 : 1;
    }
    return cached != 0;
}

bool jitKeepRetryNeeds(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_KEEP_RETRY_NEEDS");
        cached = (v != NULL && strcmp(v, "0") == 0) ? 0 : 1;
    }
    return cached != 0;
}

bool jitStaticMethodOn(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_STATIC_METHOD");
        cached = (v != NULL && strcmp(v, "0") == 0) ? 0 : 1;
    }
    return cached != 0;
}

bool jaiJitColdRetryOn(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_COLD_RETRY");
        cached = (v != NULL && strcmp(v, "0") == 0) ? 0 : 1;
    }
    return cached != 0;
}

bool jitDynamicReturn(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_DYNAMIC_RETURN");
        cached = (v != NULL && strcmp(v, "0") == 0) ? 0 : 1;
    }
    return cached != 0;
}

bool jitPairListOn(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_PAIR_LIST");
        cached = (v != NULL && strcmp(v, "0") == 0) ? 0 : 1;
    }
    return cached != 0;
}

bool jitClassCalls(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_CLASS_CALLS");
        cached = (v != NULL && strcmp(v, "0") == 0) ? 0 : 1;
    }
    return cached != 0;
}

bool jitModuleNativeCalls(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_MODULE_NATIVE");
        cached = (v != NULL && strcmp(v, "0") == 0) ? 0 : 1;
    }
    return cached != 0;
}

bool jitSplitStress(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_SPLIT_STRESS");
        cached = (v != NULL && v[0] != '\0' && strcmp(v, "0") != 0) ? 1 : 0;
    }
    return cached != 0;
}

static void noteDeoptBorrows(Emit *e, unsigned k);

static bool deoptSite(Emit *e, uint32_t ip, uint32_t *ipOut,
                      unsigned *depthOut, unsigned *valueDepthOut) {
    if (e->inlining) {
        *ipOut = e->inlIp;
        *depthOut = e->inlDepth;
        unsigned seen = 0;
        for (unsigned i = 0; i < e->inlDepth; i++) {
            if (holdsRegister(e->stack[i])) seen++;
        }
        *valueDepthOut = seen;
        return true;
    }
    *ipOut = ip;
    *depthOut = e->depth;
    *valueDepthOut = e->valueDepth;
    if (ip != e->curOffset) return true;
    if (e->pendingRange) {
        *ipOut = e->rangeBuildIp;
        *depthOut = e->instDepth;
        unsigned nseen = 0;
        for (unsigned i = 0; i < e->instDepth; i++) {
            if (holdsRegister(e->stack[i])) nseen++;
        }
        *valueDepthOut = nseen;
        return true;
    }
    if (e->depth < e->instDepth) {
        e->whyNot = "a guard resumes an instruction whose operands it has "
                    "already consumed";
        return false;
    }
    if (e->depth == e->instDepth) return true;
    unsigned seen = 0;
    for (unsigned i = 0; i < e->instDepth; i++) {
        if (holdsRegister(e->stack[i])) seen++;
    }
    *depthOut = e->instDepth;
    *valueDepthOut = seen;
    return true;
}

bool modelAgreesWithChunk(const Emit *e, uint32_t off) {
    if (e->osr || e->inlining || e->chunkDepth == NULL) return true;
    if (off >= (uint32_t)e->chunkDepthCount) return true;
    int want = e->chunkDepth[off];
    return want < 0 || want == (int)e->depth;
}

static const char *borrowWhyFor(const Emit *e) {
    static char why[80];
    snprintf(why, sizeof why, "a float borrow reached %s's guard",
             jaiOpName((OpCode)e->lastOp));
    return why;
}

bool deoptRecordAt(Emit *e, uint32_t ip, bool lastFromDesc,
                          unsigned *out) {
    if (e->fpBorrow != 0 && !jitBorrowGuardsOn()) {
        static char borrowWhy[80];
        snprintf(borrowWhy, sizeof borrowWhy, "a float borrow reached %s's guard",
                 jaiOpName((OpCode)e->lastOp));
        e->whyNot = borrowWhy;
        e->failed = true;
        return false;
    }
    if (anyDeferred(e)) {
        e->whyNot = "a deferred value reached a guard";
        e->failed = true;
        return false;
    }
    if (e->deoptCount >= JIT_MAX_DEOPT) {
        e->whyNot = "too many guards to record";
        e->failed = true;
        return false;
    }
    unsigned k = e->deoptCount++;
    if (!deoptSite(e, ip, &e->deopt[k].ip, &e->deopt[k].depth,
                   &e->deopt[k].valueDepth)) {
        e->failed = true;
        return false;
    }
    if (lastFromDesc && !e->inlining && e->deopt[k].depth != e->depth) {
        e->whyNot = "a call's result guard resumes before the call";
        e->failed = true;
        return false;
    }
    e->deopt[k].lastFromDesc = lastFromDesc;
    e->deopt[k].fpLive       = e->fpLive;
    noteDeoptBorrows(e, k);
    for (unsigned i = 0; i < e->deopt[k].depth; i++) {
        e->deopt[k].kinds[i]   = e->stack[i];
        e->deopt[k].sunk[i]    = e->stack[i] == SLOT_VREF ? e->stackSunk[i] : 0;
        e->deopt[k].classes[i] = e->stackClass[i];
    }
    *out = k;
    return true;
}

void branchOnDeoptAt(Emit *e, unsigned cond, uint32_t ip,
                            bool lastFromDesc) {
    if (e->fixupCount >= JIT_MAX_FIXUPS) { e->failed = true; return; }
    unsigned k;
    if (!deoptRecordAt(e, ip, lastFromDesc, &k)) return;
    bool always = jitDeoptStress();
    e->fixups[e->fixupCount].instIndex    = (int)e->count;
    e->fixups[e->fixupCount].targetOffset = FIXUP_DEOPT - k;
    e->fixups[e->fixupCount].conditional  = !always;
    e->fixups[e->fixupCount].depth        = -1;
    e->fixupCount++;
    emit(e, always ? jaiA64B(0) : jaiA64BCond(cond, 0));
}

bool emitProtectedThrew(Emit *e, unsigned skipCond, uint32_t callOff) {
    unsigned skipPos = e->count;
    emit(e, jaiA64BCond(skipCond, 0));
    uint32_t ip = e->inlining ? e->inlIp : callOff;
    emitConst64(e, JIT_SCRATCH_A, (int64_t)(uintptr_t)&gJitThrowIp);
    emitConst64(e, JIT_SCRATCH_B, (int64_t)ip);
    emit(e, jaiA64StrX(JIT_SCRATCH_B, JIT_SCRATCH_A, 0));
    if (e->fixupCount >= JIT_MAX_FIXUPS) { e->failed = true; return false; }
    e->fixups[e->fixupCount].instIndex    = (int)e->count;
    e->fixups[e->fixupCount].targetOffset = FIXUP_THREW;
    e->fixups[e->fixupCount].conditional  = false;
    e->fixupCount++;
    emit(e, jaiA64B(0));
    if (e->failed || e->count > JIT_MAX_INSTS) { e->failed = true; return false; }
    e->code[skipPos] = jaiA64BCond(skipCond, (int32_t)(e->count - skipPos));
    return true;
}

bool jitDeoptStressOn(void) {
    return jitDeoptStress();
}

int deoptRecordNow(Emit *e) {
    if ((e->fpBorrow != 0 && !jitBorrowGuardsOn()) || anyDeferred(e)) {
        return -1;
    }
    if (e->deoptCount >= JIT_MAX_DEOPT) return -1;
    unsigned k = e->deoptCount;
    if (!deoptSite(e, e->curOffset, &e->deopt[k].ip, &e->deopt[k].depth,
                   &e->deopt[k].valueDepth)) {
        return -1;
    }
    e->deoptCount++;
    e->deopt[k].lastFromDesc = false;
    e->deopt[k].fpLive     = e->fpLive;
    noteDeoptBorrows(e, k);
    for (unsigned i = 0; i < e->deopt[k].depth; i++) {
        e->deopt[k].kinds[i]   = e->stack[i];
        e->deopt[k].sunk[i]    = e->stack[i] == SLOT_VREF ? e->stackSunk[i] : 0;
        e->deopt[k].classes[i] = e->stackClass[i];
    }
    return (int)k;
}

void branchOnDeopt(Emit *e, unsigned cond) {
    if (e->fixupCount >= JIT_MAX_FIXUPS) { e->failed = true; return; }
    if (e->fpBorrow != 0 && !jitBorrowGuardsOn()) {
        e->whyNot = borrowWhyFor(e);
        e->failed = true;
        return;
    }
    if (anyDeferred(e)) {
        e->whyNot = "a deferred value reached a guard";
        e->failed = true;
        return;
    }
    if (e->deoptCount >= JIT_MAX_DEOPT) {
        e->whyNot = "too many guards to record";
        e->failed = true;
        return;
    }
    unsigned k = e->deoptCount++;
    if (!deoptSite(e, e->curOffset, &e->deopt[k].ip, &e->deopt[k].depth,
                   &e->deopt[k].valueDepth)) {
        e->failed = true;
        return;
    }
    e->deopt[k].lastFromDesc = false;
    e->deopt[k].fpLive     = e->fpLive;
    noteDeoptBorrows(e, k);
    for (unsigned i = 0; i < e->deopt[k].depth; i++) {
        e->deopt[k].kinds[i]   = e->stack[i];
        e->deopt[k].sunk[i]    = e->stack[i] == SLOT_VREF ? e->stackSunk[i] : 0;
        e->deopt[k].classes[i] = e->stackClass[i];
    }
    e->fixups[e->fixupCount].instIndex    = (int)e->count;
    e->fixups[e->fixupCount].targetOffset = FIXUP_DEOPT - k;
    bool always = jitDeoptStress();
    e->fixups[e->fixupCount].conditional  = !always;
    e->fixups[e->fixupCount].depth        = -1;
    e->fixupCount++;
    emit(e, always ? jaiA64B(0) : jaiA64BCond(cond, 0));
}

void branchOnDeoptInstStart(Emit *e, unsigned cond) {
    if (e->fixupCount >= JIT_MAX_FIXUPS) { e->failed = true; return; }
    if (e->fpBorrow != 0) {
        e->whyNot = borrowWhyFor(e);
        e->failed = true;
        return;
    }
    if (anyDeferred(e)) {
        e->whyNot = "a deferred value reached a guard";
        e->failed = true;
        return;
    }
    if (e->deoptCount >= JIT_MAX_DEOPT) {
        e->whyNot = "too many guards to record";
        e->failed = true;
        return;
    }
    if (!e->instClean && !e->inlining) {
        e->whyNot = "a raise resumes an instruction whose operands were borrowed";
        e->failed = true;
        return;
    }
    unsigned k = e->deoptCount++;
    if (e->inlining) {
        if (!deoptSite(e, e->curOffset, &e->deopt[k].ip, &e->deopt[k].depth,
                       &e->deopt[k].valueDepth)) {
            e->failed = true;
            return;
        }
    } else {
        e->deopt[k].ip         = e->curOffset;
        e->deopt[k].depth      = e->instDepth;
        e->deopt[k].valueDepth = e->instValueDepth;
    }
    e->deopt[k].lastFromDesc = false;
    e->deopt[k].fpLive       = e->fpLive;
    e->deopt[k].fpBorrow     = 0;
    for (unsigned i = 0; i < e->deopt[k].depth; i++) {
        e->deopt[k].kinds[i]   = e->stack[i];
        e->deopt[k].sunk[i]    = e->stack[i] == SLOT_VREF ? e->stackSunk[i] : 0;
        e->deopt[k].classes[i] = e->stackClass[i];
    }
    bool always = jitDeoptStress();
    e->fixups[e->fixupCount].instIndex    = (int)e->count;
    e->fixups[e->fixupCount].targetOffset = FIXUP_DEOPT - k;
    e->fixups[e->fixupCount].conditional  = !always;
    e->fixups[e->fixupCount].depth        = -1;
    e->fixupCount++;
    emit(e, always ? jaiA64B(0) : jaiA64BCond(cond, 0));
}

void nanToDeopt(Emit *e) { branchOnDeopt(e, JAI_A64_VS); }

bool jitBorrowGuardsOn(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("JAITHON_JIT_BORROW_GUARDS");
        on = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return on != 0;
}

static void noteDeoptBorrows(Emit *e, unsigned k) {
    e->deopt[k].fpBorrow = e->fpBorrow & e->fpLive;
    if (e->deopt[k].fpBorrow != 0) {
        memcpy(e->deopt[k].fpBorrowReg, e->fpBorrowReg,
               sizeof e->deopt[k].fpBorrowReg);
    }
}

unsigned deoptFpSource(const Emit *e, unsigned k, unsigned valueIdx) {
    if (valueIdx < 32u && (e->deopt[k].fpBorrow & (1u << valueIdx))) {
        return e->deopt[k].fpBorrowReg[valueIdx];
    }
    return fpRegAt(e, valueIdx);
}

bool isOrdering(uint8_t op) {
    return op == OP_LT || op == OP_LE || op == OP_GT || op == OP_GE;
}

bool stringOperand(const Emit *e, unsigned at) {
    return e->stackAscii[at] || IS_STRING(e->stackSeen[at]);
}

static bool knownOneByte(const Emit *e, unsigned at) {
    Value v = e->stackSeen[at];
    return e->stackAscii[at] || (IS_STRING(v) && AS_STRING(v)->length == 1);
}

bool oneBytePair(const Emit *e, unsigned a, unsigned b) {
    return stringOperand(e, a) && stringOperand(e, b) &&
           (knownOneByte(e, a) || knownOneByte(e, b));
}

void emitOneByteString(Emit *e, unsigned at, unsigned reg, unsigned dst) {
    if (!e->stackAscii[at]) {
        emit(e, jaiA64LdrW(JIT_SCRATCH_A, reg, (unsigned)offsetof(Obj, type)));
        emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, OBJ_STRING));
        branchOnDeopt(e, JAI_A64_NE);
        emit(e, jaiA64LdrW(JIT_SCRATCH_A, reg,
                           (unsigned)offsetof(ObjString, length)));
        emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, 1));
        branchOnDeopt(e, JAI_A64_NE);
    }
    emit(e, jaiA64LdrX(dst, reg, (unsigned)offsetof(ObjString, chars)));
    emit(e, jaiA64LdrByte(dst, dst, 0));
}

bool jitStrCmpOn(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("JAITHON_JIT_STRCMP");
        on = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return on != 0;
}

bool jitStrCmpEqOn(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("JAITHON_JIT_STRCMP_EQ");
        on = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return on != 0;
}

bool jitOneByteLocalK(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("JAITHON_JIT_ONE_BYTE_LOCAL_K");
        on = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return on != 0;
}

bool jitConstAscii(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("JAITHON_JIT_CONST_ASCII");
        on = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return on != 0;
}

static bool knownInternedString(const Emit *e, unsigned at) {
    if (e->stackAscii[at]) return true;
    Value v = e->stackSeen[at];
    return IS_STRING(v) && JAI_STR_INTERNED(AS_STRING(v));
}

bool preferLeafEquality(const Emit *e, unsigned da, unsigned db) {
    if (!jitStrCmpEqOn() || !jitStrCmpOn() || e->inlining) return false;
    return !(knownInternedString(e, da) && knownInternedString(e, db));
}

void emitStringOrder(Emit *e) {
    unsigned da = e->depth - 2, db = e->depth - 1;
    settleAll(e);
    fpSyncAll(e);
    unsigned ra = valueXReg(e, e->valueDepth - 2);
    unsigned rb = valueXReg(e, e->valueDepth - 1);

    for (unsigned side = 0; side < 2; side++) {
        if (e->stackAscii[side == 0 ? da : db]) continue;
        unsigned r = side == 0 ? ra : rb;
        emit(e, jaiA64LdrW(JIT_SCRATCH_A, r, (unsigned)offsetof(Obj, type)));
        emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, OBJ_STRING));
        branchOnDeopt(e, JAI_A64_NE);
    }

    if (rb == 0) {
        emit(e, jaiA64MovX(JIT_SCRATCH_C, rb));
        rb = JIT_SCRATCH_C;
    }
    if (ra != 0) emit(e, jaiA64MovX(0, ra));
    if (rb != 1) emit(e, jaiA64MovX(1, rb));
    emitConst64(e, JIT_SCRATCH_A, (int64_t)(uintptr_t)&jaiStringOrder);
    noteScratchClobber(e);
    emit(e, jaiA64Blr(JIT_SCRATCH_A));
    emit(e, jaiA64SubsXImm(31, 0, 0));
}

#else

#endif
