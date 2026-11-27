/* jit_osr.c -- the on-stack-replacement tier: compiling a hot loop out of a frame
 * that is already running. */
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

/* Returns the bytecode offset the interpreter should continue from. */
#ifdef JAI_ALLOC_CENSUS
#define JAI_DEOPT_HIT_MAX 512
uint64_t    jaiDeoptHits[JAI_DEOPT_HIT_MAX];
const char *jaiDeoptHitName[JAI_DEOPT_HIT_MAX];
uint32_t    jaiDeoptHitTop[JAI_DEOPT_HIT_MAX];
uint32_t    jaiDeoptHitIp[JAI_DEOPT_HIT_MAX];
unsigned    jaiDeoptHitOrd[JAI_DEOPT_HIT_MAX];
unsigned    jaiDeoptHitCount;
static void jaiDeoptHitReport(void) {
    for (unsigned i = 0; i < jaiDeoptHitCount; i++)
        fprintf(stderr, "[hit] %s@%u guard#%u ip=%u fired=%llu\n",
                jaiDeoptHitName[i], jaiDeoptHitTop[i], jaiDeoptHitOrd[i],
                jaiDeoptHitIp[i], (unsigned long long)jaiDeoptHits[i]);
}
void jaiDeoptHitEmit(Emit *e, const char *fn, uint32_t top, unsigned ord,
                     uint32_t ip) {
    static bool armed = false;
    if (!armed) { armed = true; atexit(jaiDeoptHitReport); }
    if (jaiDeoptHitCount >= JAI_DEOPT_HIT_MAX) return;
    unsigned slot = jaiDeoptHitCount++;
    jaiDeoptHitName[slot] = fn;
    jaiDeoptHitTop[slot]  = top;
    jaiDeoptHitIp[slot]   = ip;
    jaiDeoptHitOrd[slot]  = ord;
    emitConst64(e, JIT_SCRATCH_A, (int64_t)(uintptr_t)&jaiDeoptHits[slot]);
    emit(e, jaiA64LdrX(JIT_SCRATCH_B, JIT_SCRATCH_A, 0));
    emit(e, jaiA64AddXImm(JIT_SCRATCH_B, JIT_SCRATCH_B, 1));
    emit(e, jaiA64StrX(JIT_SCRATCH_B, JIT_SCRATCH_A, 0));
}
#endif

int osrNo(ObjFunction *fn, uint32_t top, const char *why) {
    if (getenv("JAI_JIT_WHY")) {
        fprintf(stderr, "[jit] osr %s at %u stopped: %s\n",
                jitFnLabel(fn), top, why);
    }
    return 0;
}

int osrNoSlot(ObjFunction *fn, uint32_t top, unsigned slot,
              SlotKind want, Value held) {
    if (getenv("JAI_JIT_WHY")) {
        fprintf(stderr,
                "[jit] osr %s at %u stopped: slot %u holds %s, but the form "
                "was compiled for %s\n",
                jitFnLabel(fn), top, slot,
                jaiTypeNameStatic(held), slotKindName(want));
    }
    return 0;
}

unsigned osrFormCap(void) {
    static unsigned cap;
    if (cap == 0) {
        const char *e = getenv("JAITHON_JIT_OSR_FORMS");
        unsigned want = (e != NULL) ? (unsigned)atoi(e) : JAI_OSR_MAX;
        cap = (want >= 1 && want <= JAI_OSR_MAX) ? want : JAI_OSR_MAX;
    }
    return cap;
}

static unsigned osrSlotCap(void) {
    static unsigned cap;
    if (cap == 0) {
        const char *e = getenv("JAITHON_JIT_OSR_SLOTS");
        unsigned want = (e != NULL) ? (unsigned)atoi(e) : JAI_OSR_SLOTS;
        cap = (want >= 1 && want <= JAI_OSR_SLOTS) ? want : JAI_OSR_SLOTS;
    }
    return cap;
}

static bool osrNoB(ObjFunction *fn, uint32_t top, const char *why) {
    (void)osrNo(fn, top, why);
    return false;
}

static bool compileOsrOnce(ObjClosure *closure, uint32_t top, Value *slots,
                           uint8_t iterKind, Value elemSample, bool elemMixed,
                           uint8_t elemStg,
                           bool wholeBody, bool noInline,
                           const bool *nullable, bool *needNullable,
                           const bool *dynamic, bool *needDynamic);

/* Whether this attempt may sink allocations, and whether the last one did
 * plan a sink (jit_sink.c). Compilation is not reentrant. */
static bool sSinkAllowed;
static bool sSinkPlanned;

static bool compileOsr(ObjClosure *closure, uint32_t top, Value *slots,
                       uint8_t iterKind, Value elemSample, bool elemMixed,
                       uint8_t elemStg,
                       bool wholeBody, bool noInline) {
    bool nullable[JIT_MAX_SLOTS + 1];
    bool needNullable[JIT_MAX_SLOTS + 1];

    bool dynamic[JIT_MAX_SLOTS + 1];
    bool needDynamic[JIT_MAX_SLOTS + 1];
    memset(nullable, 0, sizeof nullable);
    memset(dynamic, 0, sizeof dynamic);
    for (int attempt = 0; attempt < 3; attempt++) {
        memset(needNullable, 0, sizeof needNullable);
        memset(needDynamic, 0, sizeof needDynamic);
        if (compileOsrOnce(closure, top, slots, iterKind, elemSample, elemMixed,
                           elemStg, wholeBody, noInline, nullable,
                           needNullable, dynamic, needDynamic)) {
            return true;
        }
        /* A real pass with a vector block in it that failed: once more
         * without, keeping what the first attempt learned. See gVectorUsed. */
        if (gVectorUsed && !gNoVector) {
            bool keepNull[JIT_MAX_SLOTS + 1], keepDyn[JIT_MAX_SLOTS + 1];
            memcpy(keepNull, needNullable, sizeof keepNull);
            memcpy(keepDyn, needDynamic, sizeof keepDyn);
            gNoVector = true;
            bool ok = compileOsrOnce(closure, top, slots, iterKind, elemSample,
                                     elemMixed, elemStg, wholeBody, noInline,
                                     nullable, needNullable, dynamic,
                                     needDynamic);
            gNoVector = false;
            if (ok) return true;
            for (unsigned i = 0; i <= JIT_MAX_SLOTS; i++) {
                needNullable[i] = needNullable[i] || keepNull[i];
                needDynamic[i] = needDynamic[i] || keepDyn[i];
            }
        }
        bool grew = false;
        for (unsigned i = 0; i <= JIT_MAX_SLOTS; i++) {
            if (needNullable[i] && !nullable[i]) { nullable[i] = true; grew = true; }
            if (needDynamic[i] && !dynamic[i]) { dynamic[i] = true; grew = true; }
        }
        if (!grew) return false;
    }
    return false;
}

/* The whole body first, then just the part before the first `continue`,
 * each with inlining and then without -- see jaiJitEnterOsr for why. */
bool compileOsrAny(ObjClosure *closure, uint32_t top, Value *slots,
                   uint8_t iterKind, Value elemSample, bool elemMixed,
                   uint8_t elemStg) {
    /* A wait ends the attempt: every other variant would meet the same
     * callee, and the point is to come back once it has compiled. */
    sColdWaited = false;
    for (int v = 0; v < 4; v++) {
        /* With sinking first; a form that planned a sink and failed is tried
         * again without, so a site the plan could not foresee costs a
         * compile rather than the loop (see jit_sink.c). */
        sSinkAllowed = jitSinkOn();
        bool ok = compileOsr(closure, top, slots, iterKind, elemSample,
                             elemMixed, elemStg, v < 2, (v & 1) != 0);
        if (!ok && sSinkPlanned && !sColdWaited) {
            sSinkAllowed = false;
            ok = compileOsr(closure, top, slots, iterKind, elemSample,
                            elemMixed, elemStg, v < 2, (v & 1) != 0);
        }
        sSinkAllowed = false;
        sSinkPlanned = false;
        if (ok) return true;
        if (sColdWaited) return false;
    }
    return false;
}

static bool compileOsrOnce(ObjClosure *closure, uint32_t top, Value *slots,
                           uint8_t iterKind, Value elemSample, bool elemMixed,
                           uint8_t elemStg,
                           bool wholeBody, bool noInline,
                           const bool *nullable, bool *needNullable,
                           const bool *dynamic, bool *needDynamic) {
    bool hasIter = iterKind != 0;
    ObjFunction *fn = closure->fn;
    jitBranchTargetsReset();
    sPendingCount = 0;   /* notes belong to the attempt that installs a form */
    gVectorUsed = false;
    if (!isInstructionStart(&fn->chunk, top))
        return osrNoB(fn, top, "the loop head is not an instruction boundary");
    uint32_t end = findLoopEnd(&fn->chunk, top, wholeBody);
    if (end == 0 || end <= top)
        return osrNoB(fn, top, "no loop body could be found from this head");
    if (fn->maxSlots < 1 || (unsigned)fn->maxSlots > osrSlotCap()) {
        char said[96];
        snprintf(said, sizeof said,
                 "the body declares %u slots and an entry record holds %u",
                 (unsigned)fn->maxSlots, osrSlotCap());
        return osrNoB(fn, top, said);
    }

    JaiCodeArena *arena = jaiJitArena();
    if (arena == NULL) return false;

    int *map = JAI_ALLOC(int, fn->chunk.count + 1);
    int64_t *depths = JAI_ALLOC(int64_t, fn->chunk.count + 1);
    int *chunkDepth = chunkDepthTable(fn);
    for (int i = 0; i <= fn->chunk.count; i++) { map[i] = -1; depths[i] = -1; }

    jitRangeReset();
    static Emit e;
    jitEmitReset(&e);
    e.osr = true;
    e.litPool = jitLitPoolOn();
    e.loopDepth = gLoopDepth;
    e.loopDepthCount = loopDepthTable(&fn->chunk);
    e.hasIter = hasIter;
    e.iterKind = iterKind;
    e.elemSample = elemSample;
    e.elemMixed  = elemMixed;
    e.elemStg    = elemStg;
    if (top + 9u <= (uint32_t)fn->chunk.count &&
        fn->chunk.code[top] == OP_FOR_RANGE_BIND) {
        e.rangeHead = true;
        e.rangeVar  = jaiReadU16(fn->chunk.code + top + 3);
        e.rangeCur  = jaiReadU16(fn->chunk.code + top + 5);
        e.rangeEnd  = jaiReadU16(fn->chunk.code + top + 7);
    }
    e.osrTop = top;
    e.osrEnd = end;
    e.base = 0;
    e.locals = (unsigned)fn->maxSlots;
    e.limitLiteral = -1;
    e.bailBlock = -1;
    e.exceptionExit = -1;
    e.callsOut = true;
    e.scratchRoom = JIT_SCRATCH_BANK_COUNT;
    e.noInline = noInline;
    e.observed = slots;
    e.offsetToInst = map;
    e.offsetToDepth = depths;
    e.chunkDepth = chunkDepth;
    e.chunkDepthCount = fn->chunk.count + 1;
    {
        int accSlot = 0;
        if (jitCompAcc() &&
            findComprehensionAcc(fn, chunkDepth, top, end, e.locals, &accSlot)) {
            e.accSlot = accSlot;
            e.accWanted = true;
        }
    }
    e.savedCount = JIT_MAX_SAVED;
    memcpy(e.nullableLocal, nullable, sizeof e.nullableLocal);
    memcpy(e.dynamicLocal, dynamic, sizeof e.dynamicLocal);
    for (unsigned i = 0; i < e.locals; i++) {
        Value v = slots[i];
        e.localTyped[i] = true;
        if (IS_OBJ(v) && AS_OBJ(v) == NULL) {
            e.localKind[i] = SLOT_OPAQUE;
            e.localTyped[i] = false;
            continue;
        }
        if (IS_INT(v))        e.localKind[i] = SLOT_INT;
        else if (IS_FLOAT(v)) e.localKind[i] = SLOT_FLOAT;
        else if (IS_BOOL(v))  e.localKind[i] = SLOT_BOOL;
        else if (IS_LIST(v))  e.localKind[i] = SLOT_LIST;
        else if (IS_INSTANCE(v) && AS_INSTANCE(v)->klass != NULL) {
            e.localKind[i]  = nullable[i] ? SLOT_MAYBE_INST : SLOT_INST;
            e.localClass[i] = AS_INSTANCE(v)->klass;
            e.localShape[i] = AS_INSTANCE(v)->klass->shapeId;
        } else if (IS_OBJ(v)) {
            e.localKind[i] = SLOT_OBJ;
        } else {
            e.localKind[i] = SLOT_OPAQUE;
            e.localTyped[i] = false;
        }
    }

    /* Allocation sinking (jit_sink.c): a sunk local has no value of its own
     * in this form, so nothing loads, checks, roots or writes it back. */
    if (sSinkAllowed && !noInline) {
        bool sinkByRef[JIT_MAX_SLOTS + 1];
        bool decoded = chunkByRefCaptures(&fn->chunk, sinkByRef, e.locals);
        planSinks(&e, fn, top, end, slots, decoded ? sinkByRef : NULL);
        for (unsigned j = 0; j < e.sinkCount; j++) {
            e.localKind[e.sink[j].local]  = SLOT_OPAQUE;
            e.localTyped[e.sink[j].local] = false;
            e.localClass[e.sink[j].local] = NULL;
        }
    }
    sSinkPlanned = e.sinkCount != 0;

    unsigned probeMaxValue = 0;
    unsigned probeMaxValueAll = 0;
    unsigned probeStranded = 0;
    unsigned probeClobberDepth = 0;
    bool probeRan = false;
    {
        static Emit probe;
        jitEmitReset(&probe);
        probe.litPool = jitLitPoolOn();
        probe.osr = true; probe.measuring = true; probe.hasIter = hasIter;
        probe.iterKind = iterKind; probe.elemSample = elemSample;
        probe.elemMixed = elemMixed;
        probe.elemStg = elemStg;
        probe.rangeHead = e.rangeHead;
        probe.rangeVar  = e.rangeVar;
        probe.rangeCur  = e.rangeCur;
        probe.rangeEnd  = e.rangeEnd;
        probe.osrTop = top; probe.osrEnd = end; probe.base = 0;
        probe.noInline = noInline;
        probe.locals = e.locals; probe.callsOut = true; probe.observed = slots;
        probe.accSlot = e.accSlot; probe.accWanted = e.accWanted;
        probe.scratchRoom = JIT_SCRATCH_BANK_COUNT;
        probe.offsetToInst = map; probe.offsetToDepth = depths;
        probe.chunkDepth = chunkDepth; probe.chunkDepthCount = fn->chunk.count + 1;
        probe.limitLiteral = -1; probe.bailBlock = -1; probe.exceptionExit = -1;
        probe.loopDepth = gLoopDepth;
        probe.loopDepthCount = e.loopDepthCount;
        for (unsigned i = 0; i <= JIT_MAX_SLOTS; i++) {
            probe.slotWriteLo[i] = UINT32_MAX;
            probe.slotIndexLo[i] = UINT32_MAX;
            probe.slotEqLo[i] = UINT32_MAX;
            probe.slotStoreLo[i] = UINT32_MAX;
            probe.spanLo[i]   = INT32_MAX;
            probe.spanHi[i]   = INT32_MIN;
            probe.spanOk[i]   = true;
            probe.spanSeen[i] = false;
        }
        memcpy(probe.nullableLocal, nullable, sizeof probe.nullableLocal);
        memcpy(probe.dynamicLocal, dynamic, sizeof probe.dynamicLocal);
        probe.sinkCount = e.sinkCount;
        memcpy(probe.sinkOf, e.sinkOf, sizeof probe.sinkOf);
        memcpy(probe.sink, e.sink, sizeof probe.sink);
        for (unsigned i = 0; i < e.locals; i++) {
            probe.localKind[i]  = e.localKind[i];
            probe.localShape[i] = e.localShape[i];
            probe.localClass[i] = e.localClass[i];
            probe.localTyped[i] = e.localTyped[i];
            probe.localSeen[i]  = e.localSeen[i];
        }
        if (compileBody(&probe, closure) && !probe.failed) {
            unsigned used = probe.maxSlotUsed + 1u;
            if (used < e.locals) e.locals = used;
            probeMaxValue = probe.maxValue;
            probeMaxValueAll = probe.maxValueAll;
            probeClobberDepth = probe.clobberDepth;
            probeRan = true;
            e.scratchValues = !probe.clobbersScratch &&
                              probe.maxValueAll <= JIT_INL_COUNT;
            if (jitSplitStress()) e.scratchValues = false;
            unsigned wantSplit = probe.clobberDepth;
            if (jitSplitStress() && wantSplit == 0) wantSplit = 1;
            /* Every call sits at depth zero: no value is ever live across one,
             * so all of them could go in x0..x8 -- but a split at zero is
             * "no split", which sends them ALL to the callee-saved bank. One
             * entry there is the nearest the encoding can say. Reached far
             * more often once an append stops counting as a call, since a
             * loop's remaining call is then often a `[]` built at depth zero
             * (matrix_mul's outer loop lost two local homes to this). */
            if (jitGrowKeeps() && wantSplit == 0 && probe.clobbersScratch) {
                wantSplit = 1;
            }
            if (!e.scratchValues && !probe.inlined &&
                (probe.clobbersScratch || jitSplitStress()) &&
                probe.maxValue > wantSplit &&
                probe.maxValue - wantSplit <= JIT_SCRATCH_BANK_COUNT) {
                e.splitAt = wantSplit;
            }
            unsigned overhead = osrReserved(&e) +
                                (e.scratchValues ? 0u
                                 : e.splitAt != 0 ? e.splitAt
                                                  : probe.maxValue);
            unsigned availX = overhead < JIT_MAX_SAVED
                                  ? JIT_MAX_SAVED - overhead : 0u;

            bool byRef[JIT_MAX_SLOTS + 1];
            bool decoded = chunkByRefCaptures(&fn->chunk, byRef, e.locals);
            bool skip[JIT_MAX_SLOTS + 1];
            for (unsigned i = 0; i <= JIT_MAX_SLOTS; i++) {
                skip[i] = !decoded || i >= e.locals || byRef[i] ||
                          probe.dynamicLocal[i] || probe.slotUse[i] == 0;
            }
            planSlotRegisters(&e, &probe, availX, skip, &probeStranded);

            e.bodyCalls = probe.clobbersScratch;
            for (unsigned i = 0; i <= JIT_MAX_SLOTS; i++) {
                e.slotWriteLo[i]  = probe.slotWriteLo[i];
                e.slotWriteHi[i]  = probe.slotWriteHi[i];
                e.slotIndexLo[i]  = probe.slotIndexLo[i];
                e.slotIndexHi[i]  = probe.slotIndexHi[i];
                e.slotStoreLo[i]  = probe.slotStoreLo[i];
                e.slotStoreHi[i]  = probe.slotStoreHi[i];
                e.slotIndexUse[i] = probe.slotIndexUse[i];
                e.slotEqLo[i]     = probe.slotEqLo[i];
                e.slotEqHi[i]     = probe.slotEqHi[i];
                e.slotEqUse[i]    = probe.slotEqUse[i];
                e.spanLo[i]       = probe.spanLo[i];
                e.spanHi[i]       = probe.spanHi[i];
                e.spanOk[i]       = probe.spanOk[i];
                e.spanBase[i]     = probe.spanBase[i];
                e.spanSeen[i]     = probe.spanSeen[i];
            }
            e.clobberCount = probe.clobberCount;
            e.clobberSpill = probe.clobberSpill;
            for (unsigned i = 0; i < probe.clobberCount; i++) {
                e.clobberOff[i] = probe.clobberOff[i];
            }
            e.pushCount = probe.pushCount;
            e.pushSpill = probe.pushSpill;
            for (unsigned i = 0; i < probe.pushCount; i++) {
                e.pushOff[i]  = probe.pushOff[i];
                e.pushSlot[i] = probe.pushSlot[i];
            }
            memcpy(e.clobberAlloc, probe.clobberAlloc, sizeof e.clobberAlloc);
            e.globalSiteCount = probe.globalSiteCount;
            e.globalSiteSpill = probe.globalSiteSpill;
            e.globalAccCount = probe.globalAccCount;
            e.globalAccSpill = probe.globalAccSpill;
            memcpy(e.globalAcc, probe.globalAcc, sizeof e.globalAcc);
            memcpy(e.globalOff, probe.globalOff, sizeof e.globalOff);
            if (e.globalsTable == NULL) {
                e.globalsTable = probe.globalsTable;
                e.globalsKeyVersion = probe.globalsKeyVersion;
            }
            e.closSiteCount = probe.closSiteCount;
            memcpy(e.closSite, probe.closSite, sizeof e.closSite);
            e.stampCount = probe.stampCount;
            e.stampSpill = probe.stampSpill;
            for (unsigned i = 0; i < probe.stampCount; i++) {
                e.stampOff[i] = probe.stampOff[i];
            }

            /* A storage pin is proved once, at entry, so the region must hold
             * nothing that could change a list's `stg` after it: a call out
             * (anything may box a list), or an OP_ELEM_KIND stamping an empty
             * one. An append is neither for a list that is past
             * JAI_LIST_SHAPE_AT or already unboxed -- a compiled append stores
             * at the storage it finds or deoptimises, and jitListGrow keeps
             * the width such a list has -- which is why a keeping grow stub
             * no longer costs a loop its pins. A small boxed one is the
             * exception: a dispatching append through another name can
             * unbox it at its next growth (jaiListShapeOnGrow), so it is not
             * pinned here, and osrFormStorageFits turns away an entry that
             * brings one to a form that pinned it BOXED. */
            bool bodyCallsOut = regionCalls(&e, top, end) ||
                                (jitGrowKeeps() && regionStamps(&e, top, end));
            for (unsigned i = 0; i <= JIT_MAX_SLOTS; i++) {
                e.localStgPin[i] =
                    !bodyCallsOut &&
                    !(e.slotWriteHi[i] >= top && e.slotWriteLo[i] < end) &&
                    !(i < e.locals && jitListShapeable(slots[i]));
            }
            e.elemStgPin = !bodyCallsOut;
            for (unsigned r = 0; r < JIT_FREE_COUNT; r++) {
                e.hoistPool[e.hoistPoolCount++] = (uint8_t)(JIT_FREE_FIRST + r);
            }
            if (e.scratchValues) {
                for (unsigned r = probe.maxValueAll;
                     r < JIT_SCRATCH_BANK_COUNT; r++) {
                    e.hoistPool[e.hoistPoolCount++] =
                        (uint8_t)(JIT_INL_BANK + r);
                }
            } else if (e.splitAt != 0 && jitSplitHoistsOn() &&
                       probe.maxValue >= e.splitAt) {
                /* A split bank holds entries `splitAt` and up in x0.., so the
                 * top of the scratch bank is as free as it is under
                 * scratchValues -- nothing is inlined (a split is never chosen
                 * for a body that inlines), and a hoist only ever lives in a
                 * loop with no call to clobber it. valueBankRoom honours the
                 * scratchRoom the hoists lower, for the reason it does in the
                 * scratchValues case. A stencil's outer loop calls (it builds
                 * a row), which is exactly what makes it split -- and it is
                 * where three rows want hoisting and x13..x17 holds two. */
                for (unsigned r = probe.maxValue - e.splitAt;
                     r < JIT_SCRATCH_BANK_COUNT; r++) {
                    e.hoistPool[e.hoistPoolCount++] =
                        (uint8_t)(JIT_INL_BANK + r);
                }
            }
        } else {
            memcpy(needNullable, probe.needNullable, sizeof probe.needNullable);
            memcpy(needDynamic, probe.needDynamic, sizeof probe.needDynamic);
        }
        for (int i = 0; i <= fn->chunk.count; i++) { map[i] = -1; depths[i] = -1; }
    }

    sinkPlanFpHomes(&e);
    unsigned frame = 16u + 8u * JIT_MAX_SAVED + (unsigned)sizeof(JitCallDesc);
    e.descOffset = 16u + 8u * JIT_MAX_SAVED;
    e.iterFrameOffset = (frame + 7u) & ~7u;
    frame = e.iterFrameOffset + 16u;
    e.fpSaveOffset = frame;
    frame += 8u * JIT_FP_MAX_SAVED;
    for (unsigned j = 0; j < e.sinkCount; j++) {
        e.sink[j].homeOff = frame;
        frame += 8u * (e.sink[j].nfields + 1u);
    }
    e.frameBytes = (frame + 15u) & ~15u;

    emitFrameEnter(&e);
    emitSaveRestore(&e, true);
    emitFpSaveRestore(&e, true);
    emit(&e, jaiA64MovX(JIT_SLOTS_REG, 0));
    for (unsigned i = 0; i < e.locals; i++) {
        if (e.slotXReg[i] != 0 && e.localKind[i] == SLOT_BOOL) {
            emit(&e, jaiA64LdrByte(e.slotXReg[i], JIT_SLOTS_REG, i * 16u + 8u));
        } else if (e.slotXReg[i] != 0) {
            emit(&e, jaiA64LdrX(e.slotXReg[i], JIT_SLOTS_REG, i * 16u + 8u));
        } else if (e.slotFpReg[i] != 0) {
            emit(&e, jaiA64LdrD(e.slotFpReg[i], JIT_SLOTS_REG, i * 16u + 8u));
        }
    }
    if (hasIter && (iterKind == 3 || iterKind == 4)) {
        emit(&e, jaiA64MovX(JIT_PAIR_ITER_REG, 1));
    } else if (hasIter) {
        unsigned rIter = iterKind == 1 ? 1u : JIT_ITER_REG;
        if (iterKind == 1) {
            emit(&e, jaiA64StrX(1, 31, e.iterFrameOffset));
        } else {
            emit(&e, jaiA64MovX(JIT_ITER_REG, 1));
        }
        emit(&e, jaiA64LdrX(JIT_IDX_REG, rIter,
                            (unsigned)offsetof(ObjIter, index)));
        emit(&e, jaiA64LdrX(JIT_LIM_REG, rIter,
                            (unsigned)offsetof(ObjIter, limit)));
        if (iterKind == 1) {
            emit(&e, jaiA64LdrX(JIT_SCRATCH_A, rIter,
                                (unsigned)offsetof(ObjIter, source) + 8));
            emit(&e, jaiA64LdrX(JIT_SCRATCH_A, JIT_SCRATCH_A,
                                (unsigned)offsetof(ObjRange, start)));
            emit(&e, jaiA64AddX(JIT_IDX_REG, JIT_IDX_REG, JIT_SCRATCH_A));
            emit(&e, jaiA64AddX(JIT_LIM_REG, JIT_LIM_REG, JIT_SCRATCH_A));
        } else {
            emit(&e, jaiA64LdrX(JIT_START_REG, rIter,
                                (unsigned)offsetof(ObjIter, source) + 8));
        }
    }

    sinkEmitEntry(&e);
    planHoists(&e, fn, e.localKind);
    planStrFacts(&e, fn);
    if (getenv("JAI_JIT_WHY")) {
        if (probeRan) fprintf(stderr,
                "[jit] osr %s at %u registers: %u reserved, %u stack "
                "(%u incl. inlined), %u deep at a call, %u x-locals, "
                "%u fp-locals, %u stranded, bank %s, of %u; %s\n",
                jitFnLabel(fn), top,
                osrReserved(&e), probeMaxValue, probeMaxValueAll,
                probeClobberDepth, e.xLocals, e.fpLocals, probeStranded,
                e.scratchValues ? "x0"
                                : e.splitAt != 0 ? "split" : "callee-saved",
                JIT_MAX_SAVED, e.bodyCalls ? "calls" : "call-free");
        for (unsigned i = 0; i < e.hoistCount; i++) {
            char cnt[8] = "-", ver[16] = "";
            if (e.hoist[i].hasCount) {
                snprintf(cnt, sizeof cnt, "x%u", e.hoist[i].countReg);
            }
            if (e.hoist[i].hasVer) {
                snprintf(ver, sizeof ver, ", version x%u", e.hoist[i].verReg);
            }
            fprintf(stderr,
                    "[jit] osr at %u hoists slot %u's header out of %u..%u "
                    "into x%u/%s%s%s\n",
                    top, e.hoist[i].slot, e.hoist[i].top, e.hoist[i].end,
                    e.hoist[i].itemsReg, cnt, ver,
                    e.hoist[i].stgPin ? ", storage pinned" : "");
        }
        for (unsigned i = 0; i < e.closHoistCount; i++) {
            fprintf(stderr, "[jit] osr at %u proves slot %u's closure over "
                    "%u..%u at the head, %u upvalue(s) in registers\n", top,
                    e.closHoist[i].slot, e.closHoist[i].top,
                    e.closHoist[i].end, e.closHoist[i].upCount);
        }
        for (unsigned i = 0; i < e.guardHoistCount; i++) {
            fprintf(stderr, "[jit] osr at %u proves the globals guard over "
                    "%u..%u at the head\n", top, e.guardHoist[i].top,
                    e.guardHoist[i].end);
        }
        for (unsigned i = 0; i < e.tagProofCount; i++) {
            fprintf(stderr, "[jit] osr at %u proves a global's tag over %u..%u%s\n",
                    top, e.tagProof[i].top, e.tagProof[i].end,
                    e.tagProof[i].reg ? " and keeps it in a register" : "");
        }
        for (unsigned i = 0; i < e.pushHoistCount; i++) {
            fprintf(stderr, "[jit] osr at %u keeps slot %u's push count over "
                    "%u..%u in x%u\n", top, e.pushHoist[i].slot,
                    e.pushHoist[i].top, e.pushHoist[i].end,
                    e.pushHoist[i].countReg);
        }
        for (unsigned i = 0; i < e.iterHoistCount; i++) {
            fprintf(stderr, "[jit] osr at %u keeps the iterator index of "
                    "%u..%u in x%u\n", top, e.iterHoist[i].top,
                    e.iterHoist[i].end, e.iterHoist[i].reg);
        }
        for (unsigned i = 0; i < e.strFactCount; i++) {
            fprintf(stderr,
                    "[jit] osr at %u proves slot %u a%s%s string over %u..%u\n",
                    top, e.strFact[i].slot,
                    e.strFact[i].ascii ? " one-byte" : "",
                    e.strFact[i].interned ? " interned" : "",
                    e.strFact[i].top, e.strFact[i].end);
        }
    }

    if (!compileBody(&e, closure) || e.failed) {
        for (unsigned i = 0; i <= JIT_MAX_SLOTS; i++) {
            if (e.needNullable[i]) needNullable[i] = true;
            if (e.needDynamic[i])  needDynamic[i]  = true;
        }
        if (getenv("JAI_JIT_WHY")) {
            fprintf(stderr, "[jit] osr %s at %u stopped: %s\n",
                    jitFnLabel(fn), top,
                    declineReason(&e));
        }
        jitFree(map, depths, chunkDepth, fn->chunk.count + 1);
        return false;
    }

    /* Falling off the end of the compiled range is the loop exiting there. */
    if (e.exitCount >= JIT_MAX_EXIT) { jitFree(map, depths, chunkDepth, fn->chunk.count + 1); return false; }

/* Every way out writes back what the loop was holding: the iterator's index,
 * and the locals if they were living in registers. Miss one and the
 * interpreter carries on from stale values. */
#define OSR_SYNC_ITER()                                                        \
    do {                                                                       \
        /* A pair head (3 and 4) keeps nothing in a register but the pointer,  \
         * and the step has already stored the index it advanced -- so every   \
         * way out of one finds the ObjIter already current. The enumerate     \
         * head (5) is not one of those: its index rides in JIT_IDX_REG and    \
         * comes back here, as a list head's does. */                          \
        if (hasIter && iterKind != 3 && iterKind != 4) {                       \
            /* A range head left the iterator in the frame rather than in a    \
             * register, so it comes back here. Every stub this expands into   \
             * is a way out of the loop, so the load is off the hot path and   \
             * JIT_SCRATCH_A is dead at the top of all of them. */             \
            unsigned rIt = JIT_ITER_REG;                                       \
            unsigned rIx = JIT_IDX_REG;                                        \
            if (iterKind == 1) {                                               \
                rIt = JIT_SCRATCH_A;                                           \
                emit(&e, jaiA64LdrX(rIt, 31, e.iterFrameOffset));              \
                /* The index register carries the yielded value, not the       \
                 * index; ObjIter::index is zero-based, so the start comes      \
                 * back off. Two loads and a subtract, once per way out. */    \
                emit(&e, jaiA64LdrX(JIT_SCRATCH_B, rIt,                        \
                                    (unsigned)offsetof(ObjIter, source) + 8)); \
                emit(&e, jaiA64LdrX(JIT_SCRATCH_B, JIT_SCRATCH_B,              \
                                    (unsigned)offsetof(ObjRange, start)));     \
                emit(&e, jaiA64SubsXReg(JIT_SCRATCH_B, JIT_IDX_REG,            \
                                        JIT_SCRATCH_B));                       \
                rIx = JIT_SCRATCH_B;                                           \
            }                                                                  \
            emit(&e, jaiA64StrX(rIx, rIt,                                      \
                                (unsigned)offsetof(ObjIter, index)));          \
        }                                                                      \
        for (unsigned li = 0; li < e.locals; li++) {                           \
            /* Slots still in the frame were written through as they went. */  \
            unsigned lx = e.slotXReg[li], lf = e.slotFpReg[li];                \
            if (lx == 0 && lf == 0) continue;                                  \
            SlotKind lk = e.localKind[li];                                     \
            unsigned lt = lk == SLOT_INT   ? VAL_INT                           \
                        : lk == SLOT_FLOAT ? VAL_FLOAT                         \
                        : lk == SLOT_BOOL  ? VAL_BOOL                          \
                        : lk == SLOT_OPAQUE ? VAL_NULL                         \
                                           : VAL_OBJ;                          \
            /* A d-resident slot the walk decided was not a float after all:   \
             * the home is bit-exact either way, so it only has to come back   \
             * through an X register to be tagged. */                          \
            unsigned rp = lx;                                                  \
            if (lf != 0 && (lk == SLOT_MAYBE_INST ||                           \
                            lk == SLOT_MAYBE_OBJ || lt != VAL_FLOAT)) {        \
                rp = JIT_SCRATCH_B;                                            \
                emit(&e, jaiA64FmovXD(rp, lf));                                \
                lf = 0;                                                        \
            }                                                                  \
            if (lk == SLOT_MAYBE_INST || lk == SLOT_MAYBE_OBJ) {               \
                emitTagFor(&e, lk, rp, JIT_SCRATCH_D, JIT_SCRATCH_C);          \
                emit(&e, jaiA64StrW(JIT_SCRATCH_D, JIT_SLOTS_REG, li * 16u));  \
                emit(&e, jaiA64StrX(rp, JIT_SLOTS_REG, li * 16u + 8u));        \
                continue;                                                      \
            }                                                                  \
            if (lt == VAL_NULL) continue;                                      \
            emit(&e, jaiA64MovzX(JIT_SCRATCH_D, lt, 0));                       \
            emit(&e, jaiA64StrW(JIT_SCRATCH_D, JIT_SLOTS_REG, li * 16u));      \
            if (lf != 0) {                                                     \
                emit(&e, jaiA64StrD(lf, JIT_SLOTS_REG, li * 16u + 8u));        \
            } else {                                                           \
                emit(&e, jaiA64StrX(rp, JIT_SLOTS_REG, li * 16u + 8u));        \
            }                                                                  \
        }                                                                      \
        sinkEmitSync(&e);                                                      \
    } while (0)

    /* Every value the form returns carries this when it sank a local, so
     * jaiJitEnterOsr builds the objects without asking gDeopt. */
    const int64_t sunkRet = e.sinkCount != 0 ? JIT_OSR_SUNK_RET : 0;

    e.bailBlock = (int)e.count;
    OSR_SYNC_ITER();
    emitConst64(&e, 0, (int64_t)-1 + sunkRet);   /* -1: could not continue */
    emitEpilogue(&e, 0);
    e.exceptionExit = (int)e.count;
    OSR_SYNC_ITER();
    emitConst64(&e, 0, (int64_t)-2 + sunkRet);   /* -2: an exception is pending */
    emitEpilogue(&e, 0);

    for (unsigned i = 0; i < 3; i++) {
        if (!e.overflowUsed[i]) { e.overflowStub[i] = -1; continue; }
        e.overflowStub[i] = (int)e.count;
        OSR_SYNC_ITER();
        emit(&e, jaiA64MovzX(0, i, 0));
        emitConst64(&e, JIT_SCRATCH_A, (int64_t)(uintptr_t)&jitThrowOverflow);
        emit(&e, jaiA64Blr(JIT_SCRATCH_A));
        emitConst64(&e, 0, (int64_t)-2 + sunkRet);
        emitEpilogue(&e, 0);
    }

    for (unsigned i = 0; i < e.exitCount; i++) {
        e.exitStub[i] = (int)e.count;
        OSR_SYNC_ITER();
        emitConst64(&e, JIT_SCRATCH_A,
                    (int64_t)(uintptr_t)&gDeopt.nstack);
        emitConst64(&e, JIT_SCRATCH_B, 0);
        emit(&e, jaiA64StrX(JIT_SCRATCH_B, JIT_SCRATCH_A, 0));
        /* Leaving by the iterator's own exit means it is exhausted, and the
         * interpreter drops it there; any other way out leaves it in place. */
        emitConst64(&e, JIT_SCRATCH_A,
                    (int64_t)(uintptr_t)&gDeopt.base);
        emitConst64(&e, JIT_SCRATCH_B,
                    (e.hasIter && e.exitOffset[i] == e.iterExit) ? 1 : 0);
        emit(&e, jaiA64StrX(JIT_SCRATCH_B, JIT_SCRATCH_A, 0));
        emitConst64(&e, 0, (int64_t)e.exitOffset[i] + sunkRet);
        emitEpilogue(&e, 0);
    }

    emitSelfSlowStubs(&e, closure);

    emitGrowStubs(&e);

    for (unsigned k = 0; k < e.deoptCount; k++) {
        e.deopt[k].stub = (int)e.count;
        OSR_SYNC_ITER();
        emitConst64(&e, JIT_SCRATCH_A, (int64_t)(uintptr_t)&gDeopt);
        unsigned valueSeen = 0;
        uint64_t sinkMask = 0;
        for (unsigned i = 0; i < e.deopt[k].depth; i++) {
            SlotKind kind = e.deopt[k].kinds[i];
            unsigned at = (unsigned)offsetof(JitDeoptRecord, stack) +
                          i * (unsigned)sizeof(Value);
            /* A sunk instance: no register, and no object yet. A null here,
             * and a bit saying which sink jaiJitEnterOsr puts in its place
             * once it has built the object (jit_sink.c). */
            if (kind == SLOT_VREF) {
                emit(&e, jaiA64MovzX(JIT_SCRATCH_B, VAL_NULL, 0));
                emit(&e, jaiA64StrW(JIT_SCRATCH_B, JIT_SCRATCH_A, at));
                emit(&e, jaiA64MovzX(JIT_SCRATCH_B, 0, 0));
                emit(&e, jaiA64StrX(JIT_SCRATCH_B, JIT_SCRATCH_A, at + 8));
                sinkMask |= (uint64_t)1
                            << (i + 32u * (e.deopt[k].sunk[i] - 1u));
                continue;
            }
            if (kind == SLOT_CLASS || kind == SLOT_SELF ||
                kind == SLOT_FUNC || kind == SLOT_NATIVE) {
                uintptr_t pv = kind != SLOT_SELF
                                   ? (uintptr_t)e.deopt[k].classes[i]
                                   : (uintptr_t)closure;
                emit(&e, jaiA64MovzX(JIT_SCRATCH_B, VAL_OBJ, 0));
                emit(&e, jaiA64StrW(JIT_SCRATCH_B, JIT_SCRATCH_A, at));
                emitConst64(&e, JIT_SCRATCH_B, (int64_t)pv);
                emit(&e, jaiA64StrX(JIT_SCRATCH_B, JIT_SCRATCH_A, at + 8));
                continue;
            }
            if (e.deopt[k].lastFromDesc && i + 1 == e.deopt[k].depth) {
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
            if (e.deopt[k].fpLive & (1u << valueSeen)) {
                emit(&e, jaiA64FmovXD(reg0, deoptFpSource(&e, k, valueSeen)));
            }
            /* Both nullable kinds. The function tier's twin of this ladder
             * (jit_compile.c) already reads both; this one named only the
             * instance, which is how a fix lands in one tier and not the
             * other -- and the tiers are complements, so a bug that survives
             * in one is a bug that ships. */
            if (kind == SLOT_MAYBE_INST || kind == SLOT_MAYBE_OBJ) {
                emitTagFor(&e, kind, reg0, JIT_SCRATCH_B, JIT_SCRATCH_C);
                emit(&e, jaiA64StrW(JIT_SCRATCH_B, JIT_SCRATCH_A, at));
                emit(&e, jaiA64StrX(reg0, JIT_SCRATCH_A, at + 8));
                valueSeen++;
                continue;
            }
            /* Same SLOT_NULL hazard as the function tier's stub -- see there. */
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
        emit(&e, jaiA64MovzX(JIT_SCRATCH_B, e.deopt[k].depth, 0));
        emit(&e, jaiA64StrX(JIT_SCRATCH_B, JIT_SCRATCH_A,
                            (unsigned)offsetof(JitDeoptRecord, nstack)));
        emit(&e, jaiA64MovzX(JIT_SCRATCH_B, 0, 0));
        emit(&e, jaiA64StrX(JIT_SCRATCH_B, JIT_SCRATCH_A,
                            (unsigned)offsetof(JitDeoptRecord, base)));
        if (sinkMask != 0) {
            emitConst64(&e, JIT_SCRATCH_B, (int64_t)sinkMask);
            emit(&e, jaiA64StrX(JIT_SCRATCH_B, JIT_SCRATCH_A,
                                (unsigned)offsetof(JitDeoptRecord,
                                                   sinkStackMask)));
        }
#ifdef JAI_ALLOC_CENSUS
        /* Which guard actually fires. A stub that resumes at the same ip as
         * three others says nothing on its own; this makes each one countable,
         * which is the difference between "the nested for-in arm deopts" and
         * knowing WHICH of its four guards is the one that never holds. */
        jaiDeoptHitEmit(&e, closure->fn->name ? closure->fn->name->chars : "?",
                        top, k, (uint32_t)e.deopt[k].ip);
#endif
        emitConst64(&e, 0, (int64_t)e.deopt[k].ip + sunkRet);
        emitEpilogue(&e, 0);
    }
#undef OSR_SYNC_ITER

    if (e.failed) { jitFree(map, depths, chunkDepth, fn->chunk.count + 1); return false; }

    for (unsigned i = 0; i < e.fixupCount; i++) {
        const Fixup *f = &e.fixups[i];
        int target;
        if (f->targetOffset == FIXUP_BAIL) target = e.bailBlock;
        else if (f->targetOffset == FIXUP_THREW) target = e.exceptionExit;
        else if (f->targetOffset <= FIXUP_EXIT &&
                 f->targetOffset > FIXUP_EXIT - JIT_MAX_EXIT)
            target = e.exitStub[FIXUP_EXIT - f->targetOffset];
        else if (f->targetOffset <= FIXUP_SELFSLOW &&
                 f->targetOffset > FIXUP_SELFSLOW - JIT_MAX_SELF_SLOW)
            target = e.selfSlow[FIXUP_SELFSLOW - f->targetOffset].stub;
        else if (f->targetOffset <= FIXUP_DEOPT &&
                 f->targetOffset > FIXUP_DEOPT - JIT_MAX_DEOPT)
            target = e.deopt[FIXUP_DEOPT - f->targetOffset].stub;
        else if (f->targetOffset <= FIXUP_GROW &&
                 f->targetOffset > FIXUP_GROW - JIT_MAX_GROW)
            target = e.grow[FIXUP_GROW - f->targetOffset].stub;
        else if (f->targetOffset <= FIXUP_COLD &&
                 f->targetOffset > FIXUP_COLD - JIT_MAX_COLD)
            target = e.cold[FIXUP_COLD - f->targetOffset].stub;
        else if (f->targetOffset <= FIXUP_OVF && f->targetOffset >= FIXUP_OVF - 2u)
            target = e.overflowStub[FIXUP_OVF - f->targetOffset];
        else {
            if (f->targetOffset > (uint32_t)fn->chunk.count) { jitFree(map, depths, chunkDepth, fn->chunk.count + 1); return false; }
            target = map[f->targetOffset];
            if (target < 0 && getenv("JAI_JIT_WHY")) {
                fprintf(stderr, "[jit] %s stopped: a branch to %u, which is "
                                "not an instruction this compiled\n",
                        jitFnLabel(fn), f->targetOffset);
            }
            if (target < 0 ||
                (f->depth >= 0 && depths[f->targetOffset] != f->depth)) {
                jitFree(map, depths, chunkDepth, fn->chunk.count + 1);
                return false;
            }
        }
        if (target < 0) { jitFree(map, depths, chunkDepth, fn->chunk.count + 1); return false; }
        int rel = target - f->instIndex;
        uint32_t word = e.code[f->instIndex];
        if ((word & 0xfc000000u) == 0x94000000u) e.code[f->instIndex] = jaiA64Bl(rel);
        else if (f->conditional && jaiA64IsCbz(word))
            e.code[f->instIndex] = jaiA64CbzRetarget(word, rel);
        else if (f->conditional) e.code[f->instIndex] = jaiA64BCond(word & 0xfu, rel);
        else e.code[f->instIndex] = jaiA64B(rel);
    }
    jitFree(map, depths, chunkDepth, fn->chunk.count + 1);

    if (!emitLiteralPool(&e)) return false;
    if (!jaiCodeArenaUnseal(arena)) return false;
    /* Same 32-alignment as the function tier above, for the same two reasons. */
    uint8_t *entry = arenaEmit(arena, e.code, e.count);
    if (entry == NULL) return false;
    jitPerfMapNote(entry, e.count, fn, (long)top);

    if (fn->osrCount >= osrFormCap()) return false;
    /* First form this function has ever recorded: fewer than 2% of functions
     * ever get one, so the table is allocated here rather than inline on
     * ObjFunction. Sized JAI_OSR_MAX regardless of osrFormCap()'s runtime cap
     * -- the cap only restricts how many of these entries get used, the same
     * as it did when the array was inline and fixed at this width. */
    if (fn->osrForms == NULL)
        fn->osrForms = JAI_ALLOC_ZEROED(JaiOsrForm, JAI_OSR_MAX);
    JaiOsrForm *form = &fn->osrForms[fn->osrCount];
    /* Start from a clean record. The in-place re-compile in jaiJitEnterOsr
     * compiles into a slot another head's form just vacated, and a field left
     * over from it -- `declines` at JAI_OSR_GIVE_UP above all -- made the new
     * form one the back edge would never enter again: poly_dispatch's inner
     * loop ran interpreted for the rest of the run once it was "replaced". */
    *form = (JaiOsrForm){0};
    form->code  = entry;
    form->top   = top;
    form->slots = (uint8_t)e.locals;
    form->iterKind = iterKind;
    /* Kind in the low nibble, ListStore in the high one. See JaiOsrForm::kinds:
     * a list slot's storage was pinned when its element loads were emitted, so
     * the entry guard has to prove it the same way it proves a class. */
    for (unsigned i = 0; i < e.locals; i++) {
        /* Only a slot the emission actually believed needs proving. An
         * unpinned one was compiled at the boxed stride behind a guard of its
         * own, and demanding a storage of it here would refuse entry to a loop
         * the body would have run correctly. */
        uint8_t stg = e.localKind[i] == SLOT_LIST && e.localStgPin[i]
                          ? localStgOf(&e, i)
                          : (uint8_t)LIST_STG_ANY;
        form->kinds[i] = (uint8_t)((unsigned)e.localKind[i] | ((unsigned)stg << 4));
    }
    form->iterStg = e.elemStgPin ? e.elemStg : (uint8_t)LIST_STG_ANY;

    /* Pin the class of every instance slot the compile specialised on. Without
     * this the entry guard checks only IS_INSTANCE, and a loop compiled for one
     * class entered holding another reads a field at the wrong slot index --
     * see JaiOsrForm's note for the probe. Refuse rather than compile
     * unguarded if the pairs do not fit. */
    form->shapeCount = 0;
    for (unsigned i = 0; i < e.locals; i++) {
        SlotKind k = e.localKind[i];
        if (k != SLOT_INST && k != SLOT_MAYBE_INST) continue;
        if (e.localShape[i] == 0) continue;   /* no class pinned to this slot */
        if (form->shapeCount >= jitShapeLimit()) {
            if (getenv("JAI_JIT_WHY")) {
                fprintf(stderr, "[jit] osr %s at %u stopped: more than %u "
                        "instance slots to pin\n",
                        jitFnLabel(fn), top,
                        jitShapeLimit());
            }
            return false;
        }
        form->shapeSlot[form->shapeCount] = (uint8_t)i;
        form->shapeId[form->shapeCount]   = e.localShape[i];
        form->shapeCount++;
    }

    fn->osrCount++;
    osrShortAttach(entry);
    fn->osrHot = true;
    fn->jitOsrModuleVersion = fn->module != NULL ? fn->module->version : 0;
    if (getenv("JAI_JIT_WHY")) {
        fprintf(stderr, "[jit] osr %s at %u: %u instructions iter=%u\n",
                jitFnLabel(fn), top, e.count,
                (unsigned)iterKind);
        /* Counted by tests/fuzz/pic_rate.py --sink: the plan line alone
         * says nothing, since a plan that fails is compiled again without. */
        if (e.sinkCount != 0) {
            fprintf(stderr, "[jit] osr %s at %u keeps %u local%s sunk\n",
                    jitFnLabel(fn), top, e.sinkCount,
                    e.sinkCount == 1 ? "" : "s");
        }
        /* Same reason as the function tier's line: a loop that walked two
         * instructions and interpreted the other forty reported success. */
        if (e.unarmedOp != 0) {
            fprintf(stderr,
                    "[jit] osr %s at %u walked only to %s%s at %u -- the rest of "
                    "the loop is interpreted\n",
                    jitFnLabel(fn), top,
                    jaiOpName((OpCode)e.unarmedOp),
                    unarmedDetail(fn, e.unarmedOp, e.unarmedAt), e.unarmedAt);
        }
    }
    /* The same dump the whole-function tier has. A compiled loop is where most
     * of the time goes, so it is the code most worth reading, and until now it
     * was the only tier that could not be read at all. */
    {
        const char *dump = getenv("JAI_JIT_DUMP");
        if (dump != NULL && fn->name != NULL &&
            strcmp(dump, fn->name->chars) == 0) {
            char path[256];
            snprintf(path, sizeof path, "jit_osr_%s_%u.bin",
                     fn->name->chars, top);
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
    return true;
}

#endif /* __aarch64__ || __arm64__ */
