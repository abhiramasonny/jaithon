// Arm64 JIT emitters for the iterator opcodes: GET_ITER, the items() pair head and FOR_ITER_BIND.

#include "vm/jit/jit_arm64.h"
#include "vm/jit/jit_field_read.h"

#include <stddef.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdlib.h>
#include "vm/jit/jit_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

static bool jitPolyLoopOn(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("JAITHON_JIT_POLY_LOOP");
        on = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return on != 0;
}

static bool listHoldsSeveralClasses(const ObjList *xs) {
    if (!jitPolyLoopOn() || xs->count < 2) return false;
    Value first = jaiListGet(xs, 0);
    if (!IS_INSTANCE(first) || AS_INSTANCE(first)->klass == NULL) return false;
    const ObjClass *k0 = AS_INSTANCE(first)->klass;
    int scan = xs->count < 1024 ? xs->count : 1024;
    for (int i = 1; i < scan; i++) {
        Value v = jaiListGet(xs, i);
        if (IS_INSTANCE(v) && AS_INSTANCE(v)->klass != k0) return true;
    }
    return false;
}

static bool jitDictKeysIterOn(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_DICT_KEYS_ITER");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

bool emitGetIter(Emit *e, int *offp) {
    int off = *offp;
    do {
        if (!e->pendingRange) {
            if (e->depth == 0) return false;
            Value itSeen = e->stackSeen[e->depth - 1];
            const bool strIter = jitStrIter() &&
                                 e->stack[e->depth - 1] == SLOT_OBJ &&
                                 IS_STRING(itSeen);
            if (jitDictKeysIterOn() && e->callsOut &&
                e->stack[e->depth - 1] == SLOT_OBJ && IS_DICT(itSeen)) {
                Value fk, fv;
                if (!firstLiveEntry(&AS_DICT(itSeen)->table, &fk, &fv)) {
                    e->whyNot = "iterating a dict with nothing to look at";
                    return false;
                }
                emit(e, jaiA64LdrW(JIT_SCRATCH_A,
                                   valueXReg(e, e->valueDepth - 1),
                                   (unsigned)offsetof(Obj, type)));
                emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, OBJ_DICT));
                branchOnDeopt(e, JAI_A64_NE);
                if (!emitDescriptor(e, NULL_VAL, e->depth - 1, 1,
                                    (void *)&jitMakeDictKeysIter)) {
                    return false;
                }
                unsigned kdrop;
                if (!popValue(e, &kdrop, NULL)) return false;
                if (!pushValue3(e, SLOT_ITER, 6u, NULL, fk, -1)) return false;
                emit(e, jaiA64LdrX(pushReg(e) - 1, 31,
                                   e->descOffset +
                                       (unsigned)offsetof(JitCallDesc,
                                                          result) + 8));
                e->wroteHeap = true;
                off += 1;
                break;
            }
            if (e->stack[e->depth - 1] != SLOT_LIST && !strIter) {
                return subWhy(e, "iterating a %s, not a list or a range",
                              IS_OBJ(itSeen)
                                  ? jaiTypeNameStatic(itSeen)
                                  : slotKindName(e->stack[e->depth - 1]));
            }
            if (!e->callsOut) return false;
            Value srcv = itSeen;
            Value sample = NULL_VAL;
            if (IS_LIST(srcv) && AS_LIST(srcv)->count > 0) {
                sample = jaiListGet(AS_LIST(srcv), 0);
            }
            if (strIter) {
                emit(e, jaiA64LdrW(JIT_SCRATCH_A,
                                   valueXReg(e, e->valueDepth - 1),
                                   (unsigned)offsetof(Obj, type)));
                emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, OBJ_STRING));
                branchOnDeopt(e, JAI_A64_NE);
                ObjString *empty = jaiStringIntern("", 0);
                if (empty == NULL) return false;
                sample = OBJ_VAL((Obj *)empty);
            }
            if (IS_NULL(sample)) sample = e->stackElem[e->depth - 1];
            if (IS_NULL(sample)) {
                e->whyNot = "iterating a list with nothing to look at";
                if (jitIterSoft() && !e->osr && !e->inlining) {
                    e->iterUnarmed = true;
                }
                return false;
            }
            unsigned skipSlow = 0;
            bool fastIter = jitIterAllocOn() && !e->inlining;
            if (fastIter) {
                unsigned rsrc = xHeldIn(e, e->valueDepth - 1);
                if (rsrc != 0) emit(e, jaiA64MovX(0, rsrc));
                emitConst64(e, JIT_SCRATCH_A,
                            (int64_t)(uintptr_t)&jitIterAlloc);
                noteScratchClobber(e);
                emit(e, jaiA64Blr(JIT_SCRATCH_A));
                emit(e, jaiA64MovX(JIT_SCRATCH_C, 0));
                emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_C, 0));
                skipSlow = e->count;
                emit(e, jaiA64BCond(JAI_A64_NE, 0));
            }
            if (!emitDescriptor(e, NULL_VAL, e->depth - 1, 1,
                                (void *)&jitMakeIter)) {
                return false;
            }
            emit(e, jaiA64LdrX(JIT_SCRATCH_C, 31,
                               e->descOffset +
                                   (unsigned)offsetof(JitCallDesc, result) + 8));
            if (fastIter && skipSlow < e->count && e->count <= JIT_MAX_INSTS) {
                e->code[skipSlow] =
                    jaiA64BCond(JAI_A64_NE, (int32_t)(e->count - skipSlow));
            }
            unsigned rdrop;
            if (!popValue(e, &rdrop, NULL)) return false;
            if (!pushValue3(e, SLOT_ITER, strIter ? 5u : 1u, NULL, sample, -1))
                return false;
            e->stackMixed[e->depth - 1] =
                !strIter && IS_LIST(srcv) && listHoldsSeveralClasses(AS_LIST(srcv));
            emit(e, jaiA64MovX(pushReg(e) - 1, JIT_SCRATCH_C));
            e->wroteHeap = true;
            off += 1;
            break;
        }
        if (!e->callsOut) return false;
        if (!pushValue(e, SLOT_INT, 0, NULL)) return false;
        emitConst64(e, pushReg(e) - 1, e->rangeInclusive ? 1 : 0);
        if (!emitDescriptor(e, NULL_VAL, e->depth - 3, 3,
                            (void *)&jitMakeRangeIter)) {
            return false;
        }
        for (unsigned i = 0; i < 3; i++) {
            unsigned r;
            if (!popValue(e, &r, NULL)) return false;
        }
        if (!pushValue3(e, SLOT_ITER, e->rangeStartKnown ? 3u : 2u, NULL,
                        e->rangeStartKnown ? INT_VAL(e->rangeStartVal)
                                           : NULL_VAL,
                        -1)) {
            return false;
        }
        emit(e, jaiA64LdrX(pushReg(e) - 1, 31,
                           e->descOffset +
                               (unsigned)offsetof(JitCallDesc, result) + 8));
        e->wroteHeap = true;
        e->pendingRange = false;
        off += 1;
        break;
    } while (0);
    *offp = off;
    return true;
}

bool emitGetIterItems(Emit *e, const uint8_t *code, int *offp, int stop) {
    int off = *offp;
    do {
        if (e->depth == 0) return false;
        unsigned sidx = e->depth - 1;
        if (e->stack[sidx] != SLOT_OBJ || !IS_DICT(e->stackSeen[sidx])) {
            e->whyNot = "items() on something that is not a dict";
            return false;
        }
        if (!e->callsOut) return false;
        Value    itemsDict = e->stackSeen[sidx];
        int16_t  ijump = jaiReadI16(code + off + 1);
        int32_t  after = (int32_t)(off + 3) + ijump;
        if (after != off + 11 || after >= stop ||
            code[off + 3] != OP_INVOKE || code[off + 10] != OP_GET_ITER ||
            code[after] != OP_FOR_ITER_PAIR) {
            e->whyNot = "an items() head this tier does not recognise";
            return false;
        }

        emit(e, jaiA64LdrW(JIT_SCRATCH_A, pushReg(e) - 1,
                           (unsigned)offsetof(Obj, type)));
        emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, OBJ_DICT));
        branchOnDeopt(e, JAI_A64_NE);

        if (!emitDescriptor(e, NULL_VAL, sidx, 1,
                            (void *)&jitMakeItemsIter)) {
            return false;
        }
        unsigned rdrop;
        if (!popValue(e, &rdrop, NULL)) return false;
        if (!pushValue3(e, SLOT_ITER, 4, NULL, itemsDict, -1)) {
            return false;
        }
        emit(e, jaiA64LdrX(pushReg(e) - 1, 31,
                           e->descOffset +
                               (unsigned)offsetof(JitCallDesc, result) + 8));
        e->wroteHeap = true;
        off = after;
        break;
    } while (0);
    *offp = off;
    return true;
}

bool emitForIterBind(Emit *e, const uint8_t *code, int *offp) {
    int off = *offp;
    do {
        if (!e->osr || !e->hasIter || (uint32_t)off != e->osrTop) {
            if (e->depth == 0 || e->stack[e->depth - 1] != SLOT_ITER) {
                return false;
            }
            int16_t  fjump = jaiReadI16(code + off + 1);
            unsigned fslot = jaiReadU16(code + off + 3);
            if (!localInRange(e, fslot)) return false;
            unsigned rIt = pushReg(e) - 1;

            uint32_t iterShape = e->stackShape[e->depth - 1];
            if (iterShape == 4) {
                e->whyNot = "a non-destructuring loop over dict items";
                return false;
            }
            if (iterShape == 6) {
                Value ksample = e->stackSeen[e->depth - 1];
                SlotKind kk;
                unsigned ktag;
                if (IS_INT(ksample))        { kk = SLOT_INT;   ktag = VAL_INT; }
                else if (IS_FLOAT(ksample)) { kk = SLOT_FLOAT; ktag = VAL_FLOAT; }
                else if (IS_BOOL(ksample))  { kk = SLOT_BOOL;  ktag = VAL_BOOL; }
                else if (IS_OBJ(ksample) && AS_OBJ(ksample) != NULL) {
                    kk = SLOT_OBJ; ktag = VAL_OBJ;
                } else {
                    e->whyNot = "a dict key of a kind the tier cannot hold";
                    return false;
                }
                if (!adoptLocalKindSeen(e, fslot, kk, 0, NULL, ksample)) {
                    return subWhy(e, "loop variable in local %u has kind "
                                     "%s, not %s", fslot,
                                  slotKindName(e->localKind[fslot]),
                                  slotKindName(kk));
                }
                _Static_assert(sizeof(JaiEntry) == 48,
                               "the dict-keys step scales the order index by "
                               "hand: slot * 16 * 3");
                const unsigned tOff = (unsigned)offsetof(ObjDict, table);

                emit(e, jaiA64LdrW(JIT_SCRATCH_A, rIt,
                                   (unsigned)offsetof(ObjIter, kind)));
                emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, ITER_DICT_KEYS));
                branchOnDeopt(e, JAI_A64_NE);
                emit(e, jaiA64LdrX(JIT_SCRATCH_B, rIt,
                                   (unsigned)offsetof(ObjIter, source) + 8));
                emit(e, jaiA64LdrW(JIT_SCRATCH_A, JIT_SCRATCH_B,
                                   (unsigned)offsetof(Obj, type)));
                emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, OBJ_DICT));
                branchOnDeopt(e, JAI_A64_NE);
                emit(e, jaiA64LdrW(JIT_SCRATCH_A, JIT_SCRATCH_B,
                                   tOff + (unsigned)offsetof(JaiTable,
                                                             version)));
                emit(e, jaiA64LdrW(JIT_SCRATCH_C, rIt,
                                   (unsigned)offsetof(ObjIter, version)));
                emit(e, jaiA64SubsXReg(31, JIT_SCRATCH_A, JIT_SCRATCH_C));
                branchOnDeopt(e, JAI_A64_NE);

                emit(e, jaiA64LdrX(JIT_SCRATCH_C, rIt,
                                   (unsigned)offsetof(ObjIter, index)));
                emit(e, jaiA64LdrW(JIT_SCRATCH_D, JIT_SCRATCH_B,
                                   tOff + (unsigned)offsetof(JaiTable,
                                                             orderCount)));
                unsigned scanTop = e->count;
                emit(e, jaiA64SubsXReg(31, JIT_SCRATCH_C, JIT_SCRATCH_D));
                branchToDepth(e, (uint32_t)((int32_t)(off + 5) + fjump),
                              JAI_A64_GE,
                              (int)stackSignatureAt(e, e->depth - 1));
                emit(e, jaiA64LdrX(JIT_SCRATCH_A, JIT_SCRATCH_B,
                                   tOff + (unsigned)offsetof(JaiTable, order)));
                emit(e, jaiA64AddXLsl(JIT_SCRATCH_A, JIT_SCRATCH_A,
                                      JIT_SCRATCH_C, 2));
                emit(e, jaiA64LdrW(JIT_SCRATCH_A, JIT_SCRATCH_A, 0));
                emit(e, jaiA64AddXImm(JIT_SCRATCH_C, JIT_SCRATCH_C, 1));
                emit(e, jaiA64Tbnz(JIT_SCRATCH_A, 31,
                                   (int32_t)scanTop - (int32_t)e->count));
                emit(e, jaiA64LdrX(JIT_SCRATCH_D, JIT_SCRATCH_B,
                                   tOff + (unsigned)offsetof(JaiTable,
                                                             entries)));
                emit(e, jaiA64LslX(JIT_SCRATCH_A, JIT_SCRATCH_A, 4));
                emit(e, jaiA64AddXLsl(JIT_SCRATCH_A, JIT_SCRATCH_A,
                                      JIT_SCRATCH_A, 1));
                emit(e, jaiA64AddX(JIT_SCRATCH_B, JIT_SCRATCH_D,
                                   JIT_SCRATCH_A));
                emit(e, jaiA64LdrW(JIT_SCRATCH_A, JIT_SCRATCH_B,
                                   (unsigned)offsetof(JaiEntry, key)));
                emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, ktag));
                branchOnDeopt(e, JAI_A64_NE);

                emit(e, jaiA64StrX(JIT_SCRATCH_C, rIt,
                                   (unsigned)offsetof(ObjIter, index)));
                if (kk == SLOT_BOOL) {
                    emit(e, jaiA64LdrByte(JIT_SCRATCH_A, JIT_SCRATCH_B,
                                          (unsigned)offsetof(JaiEntry, key) +
                                              8u));
                } else {
                    emit(e, jaiA64LdrX(JIT_SCRATCH_A, JIT_SCRATCH_B,
                                       (unsigned)offsetof(JaiEntry, key) +
                                           8u));
                }
                localOut(e, fslot, JIT_SCRATCH_A);
                e->wroteHeap = true;
                off += 5;
                break;
            }
            if (iterShape == 5) {
                Value sample = e->stackSeen[e->depth - 1];
                if (!IS_STRING(sample)) {
                    e->whyNot = "a string loop with no string to look at";
                    return false;
                }
                if (!adoptLocalKindSeen(e, fslot, SLOT_OBJ, 0, NULL, sample)) {
                    return subWhy(e, "loop variable in local %u has kind "
                                     "%s, not a string", fslot,
                                  slotKindName(e->localKind[fslot]));
                }

                emit(e, jaiA64LdrW(JIT_SCRATCH_A, rIt,
                                   (unsigned)offsetof(ObjIter, kind)));
                emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, ITER_STRING));
                branchOnDeopt(e, JAI_A64_NE);

                emit(e, jaiA64LdrX(JIT_SCRATCH_C, rIt,
                                   (unsigned)offsetof(ObjIter, source) + 8));

                emit(e, jaiA64LdrX(JIT_SCRATCH_A, rIt,
                                   (unsigned)offsetof(ObjIter, index)));
                emit(e, jaiA64LdrX(JIT_SCRATCH_B, rIt,
                                   (unsigned)offsetof(ObjIter, limit)));
                emit(e, jaiA64SubsXReg(31, JIT_SCRATCH_A, JIT_SCRATCH_B));
                branchToDepth(e, (uint32_t)((int32_t)(off + 5) + fjump),
                              JAI_A64_GE,
                              (int)stackSignatureAt(e, e->depth - 1));

                emit(e, jaiA64LdrX(JIT_SCRATCH_C, JIT_SCRATCH_C,
                                   (unsigned)offsetof(ObjString, chars)));
                emit(e, jaiA64LdrByteReg(JIT_SCRATCH_B, JIT_SCRATCH_C,
                                         JIT_SCRATCH_A));
                emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_B, 128));
                branchOnDeopt(e, JAI_A64_HS);

                emit(e, jaiA64AddXImm(JIT_SCRATCH_C, JIT_SCRATCH_A, 1));
                emit(e, jaiA64StrX(JIT_SCRATCH_C, rIt,
                                   (unsigned)offsetof(ObjIter, index)));

                emitConst64(e, JIT_SCRATCH_C,
                            (int64_t)(uintptr_t)jaiAsciiCharTable());
                emit(e, jaiA64LdrXRegLsl3(JIT_SCRATCH_A, JIT_SCRATCH_C,
                                          JIT_SCRATCH_B));
                localOut(e, fslot, JIT_SCRATCH_A);
                e->wroteHeap = true;
                off += 5;
                break;
            }

            if (iterShape != 0 && iterShape != 2 && iterShape != 3) {
                Value sample = e->stackSeen[e->depth - 1];
                SlotKind ek; unsigned etag; uint32_t esh = 0;
                ObjClass *ecl = NULL;
                if (IS_INT(sample))        { ek = SLOT_INT;   etag = VAL_INT; }
                else if (IS_FLOAT(sample)) { ek = SLOT_FLOAT; etag = VAL_FLOAT; }
                else if (IS_BOOL(sample))  { ek = SLOT_BOOL;  etag = VAL_BOOL; }
                else if (IS_LIST(sample))  { ek = SLOT_LIST;  etag = VAL_OBJ; }
                else if (rawObjValue(sample)) { ek = SLOT_OBJ; etag = VAL_OBJ; }
                else if (IS_INSTANCE(sample) && AS_INSTANCE(sample)->klass) {
                    ek = SLOT_INST; etag = VAL_OBJ;
                    ecl = AS_INSTANCE(sample)->klass;
                    esh = ecl->shapeId;
                } else { e->whyNot = "element kind unknown"; return false; }

                if (ek == SLOT_INST && e->stackMixed[e->depth - 1] &&
                    !e->localTyped[fslot] && !e->dynamicLocal[fslot]) {
                    esh = 0;
                    ecl = NULL;
                }

                if (!adoptLocalKindSeen(e, fslot, ek, esh, ecl, sample)) {
                    return subWhy(e, "loop variable in local %u has kind "
                                     "%s, not %s", fslot,
                                  slotKindName(e->localKind[fslot]),
                                  slotKindName(ek));
                }

                emit(e, jaiA64LdrW(JIT_SCRATCH_A, rIt,
                                   (unsigned)offsetof(ObjIter, kind)));
                emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, ITER_LIST));
                branchOnDeopt(e, JAI_A64_NE);

                emit(e, jaiA64LdrX(JIT_SCRATCH_C, rIt,
                                   (unsigned)offsetof(ObjIter, source) + 8));
                ListAccess nAcc;
                if (jitIterStorage()) {
                    nAcc = listAccessFor(e, JIT_SCRATCH_C, -1, ek,
                                         JIT_SCRATCH_A);
                } else {
                    nAcc.stg = (uint8_t)LIST_STORE_BOXED;
                    nAcc.alt = (uint8_t)LIST_STORE_BOXED;
                    nAcc.dynamic = false;
                    emitListBoxedGuard(e, JIT_SCRATCH_C, JIT_SCRATCH_A);
                }

                emit(e, jaiA64LdrW(JIT_SCRATCH_A, JIT_SCRATCH_C,
                                   (unsigned)offsetof(ObjList, version)));
                emit(e, jaiA64LdrW(JIT_SCRATCH_B, rIt,
                                   (unsigned)offsetof(ObjIter, version)));
                emit(e, jaiA64SubsXReg(31, JIT_SCRATCH_A, JIT_SCRATCH_B));
                branchOnDeopt(e, JAI_A64_NE);

                int ih = iterHoistAt(e, (uint32_t)off);
                if (ih >= 0) {
                    emit(e, jaiA64MovX(JIT_SCRATCH_A, e->iterHoist[ih].reg));
                } else {
                    emit(e, jaiA64LdrX(JIT_SCRATCH_A, rIt,
                                       (unsigned)offsetof(ObjIter, index)));
                }
                emit(e, jaiA64LdrX(JIT_SCRATCH_B, rIt,
                                   (unsigned)offsetof(ObjIter, limit)));
                emit(e, jaiA64SubsXReg(31, JIT_SCRATCH_A, JIT_SCRATCH_B));
                if (jitIterRecycle()) {
                    settleAll(e);
                    unsigned live = e->count;
                    emit(e, jaiA64BCond(JAI_A64_LT, 0));
                    emitConst64(e, JIT_SCRATCH_B,
                                (int64_t)(uintptr_t)&gJitIterSpare);
                    emit(e, jaiA64StrX(rIt, JIT_SCRATCH_B, 0));
                    emit(e, jaiA64StrW(31, rIt,
                                       (unsigned)offsetof(ObjIter, source)));
                    emit(e, jaiA64StrX(31, rIt,
                                       (unsigned)offsetof(ObjIter, source) + 8));
                    branchToDepth(e, (uint32_t)((int32_t)(off + 5) + fjump),
                                  14u ,
                                  (int)stackSignatureAt(e, e->depth - 1));
                    if (live < e->count && e->count <= JIT_MAX_INSTS) {
                        e->code[live] = jaiA64BCond(JAI_A64_LT,
                                                    (int32_t)(e->count - live));
                    }
                } else {
                    branchToDepth(e, (uint32_t)((int32_t)(off + 5) + fjump),
                                  JAI_A64_GE,
                                  (int)stackSignatureAt(e, e->depth - 1));
                }

                bool nCold = false;
                if (nAcc.dynamic && nAcc.stg == LIST_STORE_BOXED &&
                    (ek == SLOT_INT || ek == SLOT_FLOAT || ek == SLOT_BOOL) &&
                    jitDispatchColdOn() && e->coldCount < JIT_MAX_COLD &&
                    e->fixupCount < JIT_MAX_FIXUPS) {
                    int dk = deoptRecordNow(e);
                    if (dk >= 0) {
                        emit(e, jaiA64LdrByte(JIT_SCRATCH_D, JIT_SCRATCH_C,
                                              (unsigned)offsetof(ObjList, stg)));
                        emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_D, nAcc.alt));
                        unsigned ci = e->coldCount++;
                        e->fixups[e->fixupCount].instIndex    = (int)e->count;
                        e->fixups[e->fixupCount].targetOffset = FIXUP_COLD - ci;
                        e->fixups[e->fixupCount].conditional  = true;
                        e->fixups[e->fixupCount].depth        = -1;
                        e->fixupCount++;
                        emit(e, jaiA64BCond(JAI_A64_NE, 0));
                        emit(e, jaiA64LdrX(JIT_SCRATCH_C, JIT_SCRATCH_C,
                                           (unsigned)offsetof(ObjList, items)));
                        emit(e, jaiA64AddXLsl(JIT_SCRATCH_C, JIT_SCRATCH_C,
                                              JIT_SCRATCH_A,
                                              listStgShift(nAcc.alt)));
                        e->cold[ci].stub     = -1;
                        e->cold[ci].returnTo = (int)e->count;
                        e->cold[ci].insn     = 0;
                        e->cold[ci].kind     = 4;
                        e->cold[ci].deoptK   = dk;
                        e->cold[ci].tag      = etag;
                        nCold = true;
                    }
                }
                if (!nCold) {
                int nSkip = listDispatchBegin(e, &nAcc, JIT_SCRATCH_C,
                                              JIT_SCRATCH_D);
                unsigned nBase = JIT_SCRATCH_C;
                emit(e, jaiA64LdrX(JIT_SCRATCH_C, nBase,
                                   (unsigned)offsetof(ObjList, items)));
                emit(e, jaiA64AddXLsl(JIT_SCRATCH_C, JIT_SCRATCH_C,
                                      JIT_SCRATCH_A, listStgShift(nAcc.stg)));

                emit(e, jaiA64LdrW(JIT_SCRATCH_B, JIT_SCRATCH_C, 0));
                emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_B, etag));
                branchOnDeopt(e, JAI_A64_NE);

                if (ek == SLOT_INST) {
                    emit(e, jaiA64LdrX(JIT_SCRATCH_B, JIT_SCRATCH_C, 8));
                    emit(e, jaiA64LdrW(JIT_SCRATCH_D, JIT_SCRATCH_B,
                                       (unsigned)offsetof(Obj, type)));
                    emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_D, OBJ_INSTANCE));
                    branchOnDeopt(e, JAI_A64_NE);
                    if (esh != 0) {
                        emit(e, jaiA64LdrX(JIT_SCRATCH_B, JIT_SCRATCH_B,
                                           (unsigned)offsetof(ObjInstance, klass)));
                        emit(e, jaiA64LdrW(JIT_SCRATCH_B, JIT_SCRATCH_B,
                                           (unsigned)offsetof(ObjClass, shapeId)));
                        emitConst64(e, JIT_SCRATCH_D, (int64_t)esh);
                        emit(e, jaiA64SubsXReg(31, JIT_SCRATCH_B, JIT_SCRATCH_D));
                        branchOnDeopt(e, JAI_A64_NE);
                    }
                } else if (ek == SLOT_LIST) {
                    emit(e, jaiA64LdrX(JIT_SCRATCH_B, JIT_SCRATCH_C, 8));
                    emit(e, jaiA64LdrW(JIT_SCRATCH_D, JIT_SCRATCH_B,
                                       (unsigned)offsetof(Obj, type)));
                    emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_D, OBJ_LIST));
                    branchOnDeopt(e, JAI_A64_NE);
                }

                emit(e, jaiA64AddXImm(JIT_SCRATCH_C, JIT_SCRATCH_C, 8));
                if (nSkip >= 0) {
                    int nJoin = listDispatchElse(e, nSkip);
                    emit(e, jaiA64LdrX(JIT_SCRATCH_C, rIt,
                                       (unsigned)offsetof(ObjIter, source) + 8));
                    emit(e, jaiA64LdrX(JIT_SCRATCH_C, JIT_SCRATCH_C,
                                       (unsigned)offsetof(ObjList, items)));
                    emit(e, jaiA64AddXLsl(JIT_SCRATCH_C, JIT_SCRATCH_C,
                                          JIT_SCRATCH_A,
                                          listStgShift(nAcc.alt)));
                    listDispatchEnd(e, nJoin);
                }
                }

                if (ih >= 0) {
                    unsigned ri = e->iterHoist[ih].reg;
                    emit(e, jaiA64AddXImm(ri, ri, 1));
                    emit(e, jaiA64StrX(ri, rIt,
                                       (unsigned)offsetof(ObjIter, index)));
                } else {
                    emit(e, jaiA64AddXImm(JIT_SCRATCH_B, JIT_SCRATCH_A, 1));
                    emit(e, jaiA64StrX(JIT_SCRATCH_B, rIt,
                                       (unsigned)offsetof(ObjIter, index)));
                }
                if (ek == SLOT_BOOL) {
                    emit(e, jaiA64LdrByte(JIT_SCRATCH_A, JIT_SCRATCH_C, 0));
                } else {
                    emit(e, jaiA64LdrX(JIT_SCRATCH_A, JIT_SCRATCH_C, 0));
                }
                localOut(e, fslot, JIT_SCRATCH_A);
                e->wroteHeap = true;
                off += 5;
                break;
            }

            emit(e, jaiA64LdrX(JIT_SCRATCH_A, rIt,
                               (unsigned)offsetof(ObjIter, index)));
            emit(e, jaiA64LdrX(JIT_SCRATCH_B, rIt,
                               (unsigned)offsetof(ObjIter, limit)));
            if (!adoptLocalKind(e, fslot, SLOT_INT, 0, NULL)) return false;
            emit(e, jaiA64SubsXReg(31, JIT_SCRATCH_A, JIT_SCRATCH_B));
            branchToDepth(e, (uint32_t)((int32_t)(off + 5) + fjump),
                          JAI_A64_GE,
                          (int)stackSignatureAt(e, e->depth - 1));
            emit(e, jaiA64MovX(JIT_SCRATCH_B, JIT_SCRATCH_A));
            if (iterShape == 3 && !IS_INT(e->stackSeen[e->depth - 1])) {
                iterShape = 2;
            }
            if (iterShape == 3) {
                int64_t k = AS_INT(e->stackSeen[e->depth - 1]);
                if (k > 0 && k <= 4095) {
                    emit(e, jaiA64AddXImm(JIT_SCRATCH_A, JIT_SCRATCH_A,
                                          (unsigned)k));
                } else if (k < 0 && k >= -4095) {
                    emit(e, jaiA64SubXImm(JIT_SCRATCH_A, JIT_SCRATCH_A,
                                          (unsigned)(-k)));
                } else if (k != 0) {
                    emitConst64(e, JIT_SCRATCH_D, k);
                    emit(e, jaiA64AddX(JIT_SCRATCH_A, JIT_SCRATCH_D,
                                       JIT_SCRATCH_A));
                }
            } else {
                emit(e, jaiA64LdrX(JIT_SCRATCH_C, rIt,
                                   (unsigned)offsetof(ObjIter, source) + 8));
                if (iterShape != 2) {
                    emit(e, jaiA64LdrX(JIT_SCRATCH_D, JIT_SCRATCH_C,
                                       (unsigned)offsetof(ObjRange, step)));
                    emit(e, jaiA64MulX(JIT_SCRATCH_A, JIT_SCRATCH_A,
                                       JIT_SCRATCH_D));
                }
                emit(e, jaiA64LdrX(JIT_SCRATCH_D, JIT_SCRATCH_C,
                                   (unsigned)offsetof(ObjRange, start)));
                emit(e, jaiA64AddX(JIT_SCRATCH_A, JIT_SCRATCH_D,
                                   JIT_SCRATCH_A));
            }
            localOut(e, fslot, JIT_SCRATCH_A);
            emit(e, jaiA64AddXImm(JIT_SCRATCH_B, JIT_SCRATCH_B, 1));
            emit(e, jaiA64StrX(JIT_SCRATCH_B, rIt,
                               (unsigned)offsetof(ObjIter, index)));
            off += 5;
            break;
        }
        if (!e->osr || !e->hasIter) return false;
        if ((uint32_t)off != e->osrTop) return false;
        int16_t  jump = jaiReadI16(code + off + 1);
        unsigned slot = jaiReadU16(code + off + 3);
        if (!localInRange(e, slot)) return false;

        if (e->iterKind == 6) {
            Value sample = e->elemSample;
            if (!IS_STRING(sample)) {
                return subWhy(e, "a string head with no string to look at");
            }
            if (!adoptLocalKindSeen(e, slot, SLOT_OBJ, 0, NULL, sample)) {
                return subWhy(e, "loop variable in local %u has kind %s, "
                                 "not a string", slot,
                              slotKindName(e->localKind[slot]));
            }
            e->iterSlot = slot;
            e->iterExit = (uint32_t)((int32_t)(off + 5) + jump);

            emit(e, jaiA64SubsXReg(31, JIT_IDX_REG, JIT_LIM_REG));
            branchTo(e, e->iterExit, true, JAI_A64_GE);

            emit(e, jaiA64LdrX(JIT_SCRATCH_C, JIT_START_REG,
                               (unsigned)offsetof(ObjString, chars)));
            emit(e, jaiA64LdrByteReg(JIT_SCRATCH_B, JIT_SCRATCH_C,
                                     JIT_IDX_REG));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_B, 128));
            branchOnDeopt(e, JAI_A64_HS);

            emitConst64(e, JIT_SCRATCH_C,
                        (int64_t)(uintptr_t)jaiAsciiCharTable());
            emit(e, jaiA64LdrXRegLsl3(JIT_SCRATCH_A, JIT_SCRATCH_C,
                                      JIT_SCRATCH_B));
            localOut(e, slot, JIT_SCRATCH_A);
            emit(e, jaiA64AddXImm(JIT_IDX_REG, JIT_IDX_REG, 1));
            off += 5;
            break;
        }

        if (e->iterKind == 2) {
            Value sample = e->elemSample;
            SlotKind ek;
            unsigned etag;
            uint32_t esh = 0;
            ObjClass *ecl = NULL;
            if (IS_INT(sample))        { ek = SLOT_INT;   etag = VAL_INT; }
            else if (IS_FLOAT(sample)) { ek = SLOT_FLOAT; etag = VAL_FLOAT; }
            else if (IS_BOOL(sample))  { ek = SLOT_BOOL;  etag = VAL_BOOL; }
            else if (IS_LIST(sample))  { ek = SLOT_LIST;  etag = VAL_OBJ; }
            else if (rawObjValue(sample)) { ek = SLOT_OBJ; etag = VAL_OBJ; }
            else if (IS_INSTANCE(sample) &&
                     AS_INSTANCE(sample)->klass != NULL) {
                ek = SLOT_INST; etag = VAL_OBJ;
                ecl = AS_INSTANCE(sample)->klass;
                esh = ecl->shapeId;
            } else {
                e->whyNot = "list element kind unknown";
                return false;
            }
            if (ek == SLOT_INST && e->elemMixed) {
                esh = 0;
                ecl = NULL;
                e->localTyped[slot] = false;
            }
            if (!adoptLocalKindSeen(e, slot, ek, esh, ecl, sample)) {
                return subWhy(e, "loop variable in local %u has kind %s, "
                                 "not %s", slot,
                              slotKindName(e->localKind[slot]),
                              slotKindName(ek));
            }
            e->iterSlot = slot;
            e->iterExit = (uint32_t)((int32_t)(off + 5) + jump);

            ListAccess iAcc;
            iAcc.stg = e->elemStgPin ? e->elemStg
                                     : (uint8_t)LIST_STORE_BOXED;
            iAcc.alt = e->elemStgPin ? iAcc.stg : listAltFor(ek);
            iAcc.dynamic = !e->elemStgPin && iAcc.alt != LIST_STORE_BOXED;
            uint8_t iStg = iAcc.stg;
            if (iStg != LIST_STORE_BOXED && ek != listStgKind(iStg)) {
                return subWhy(e, "element kind %d is not storage %u's",
                              (int)ek, iStg);
            }

            emit(e, jaiA64LdrW(JIT_SCRATCH_A, JIT_START_REG,
                               (unsigned)offsetof(ObjList, version)));
            emit(e, jaiA64LdrW(JIT_SCRATCH_B, JIT_ITER_REG,
                               (unsigned)offsetof(ObjIter, version)));
            emit(e, jaiA64SubsXReg(31, JIT_SCRATCH_A, JIT_SCRATCH_B));
            branchOnDeopt(e, JAI_A64_NE);

            emit(e, jaiA64SubsXReg(31, JIT_IDX_REG, JIT_LIM_REG));
            branchTo(e, e->iterExit, true, JAI_A64_GE);

            int iSkip = listDispatchBegin(e, &iAcc, JIT_START_REG,
                                          JIT_SCRATCH_A);
            emit(e, jaiA64LdrX(JIT_SCRATCH_C, JIT_START_REG,
                               (unsigned)offsetof(ObjList, items)));
            emit(e, jaiA64AddXLsl(JIT_SCRATCH_C, JIT_SCRATCH_C,
                                  JIT_IDX_REG, listStgShift(iStg)));

            if (iStg == LIST_STORE_BOXED) {
            emit(e, jaiA64LdrW(JIT_SCRATCH_A, JIT_SCRATCH_C, 0));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, etag));
            branchOnDeopt(e, JAI_A64_NE);

            if (ek == SLOT_INST) {
                emit(e, jaiA64LdrX(JIT_SCRATCH_D, JIT_SCRATCH_C, 8));
                emit(e, jaiA64LdrW(JIT_SCRATCH_A, JIT_SCRATCH_D,
                                   (unsigned)offsetof(Obj, type)));
                emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, OBJ_INSTANCE));
                branchOnDeopt(e, JAI_A64_NE);
                if (esh != 0) {
                    emit(e, jaiA64LdrX(JIT_SCRATCH_D, JIT_SCRATCH_D,
                                       (unsigned)offsetof(ObjInstance, klass)));
                    emit(e, jaiA64LdrW(JIT_SCRATCH_D, JIT_SCRATCH_D,
                                       (unsigned)offsetof(ObjClass, shapeId)));
                    emitConst64(e, JIT_SCRATCH_A, (int64_t)esh);
                    emit(e, jaiA64SubsXReg(31, JIT_SCRATCH_D, JIT_SCRATCH_A));
                    branchOnDeopt(e, JAI_A64_NE);
                }
            } else if (ek == SLOT_LIST) {
                emit(e, jaiA64LdrX(JIT_SCRATCH_D, JIT_SCRATCH_C, 8));
                emit(e, jaiA64LdrW(JIT_SCRATCH_A, JIT_SCRATCH_D,
                                   (unsigned)offsetof(Obj, type)));
                emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, OBJ_LIST));
                branchOnDeopt(e, JAI_A64_NE);
            }
            }

            if (iStg == LIST_STORE_BOXED) {
                emit(e, jaiA64AddXImm(JIT_SCRATCH_C, JIT_SCRATCH_C, 8));
            }
            if (iSkip >= 0) {
                int iJoin = listDispatchElse(e, iSkip);
                emit(e, jaiA64LdrX(JIT_SCRATCH_C, JIT_START_REG,
                                   (unsigned)offsetof(ObjList, items)));
                emit(e, jaiA64AddXLsl(JIT_SCRATCH_C, JIT_SCRATCH_C,
                                      JIT_IDX_REG,
                                      listStgShift(iAcc.alt)));
                listDispatchEnd(e, iJoin);
            }

            unsigned eAt = 0;
            if (ek == SLOT_BOOL) {
                emit(e, jaiA64LdrByte(JIT_SCRATCH_A, JIT_SCRATCH_C, eAt));
            } else {
                emit(e, jaiA64LdrX(JIT_SCRATCH_A, JIT_SCRATCH_C, eAt));
            }
            localOut(e, slot, JIT_SCRATCH_A);
            emit(e, jaiA64AddXImm(JIT_IDX_REG, JIT_IDX_REG, 1));
            off += 5;
            break;
        }

        if (!adoptLocalKind(e, slot, SLOT_INT, 0, NULL)) return false;
        e->iterSlot = slot;
        e->iterExit = (uint32_t)((int32_t)(off + 5) + jump);

        emit(e, jaiA64SubsXReg(31, JIT_IDX_REG, JIT_LIM_REG));
        branchTo(e, e->iterExit, true, JAI_A64_GE);
        localOut(e, slot, JIT_IDX_REG);
        emit(e, jaiA64AddXImm(JIT_IDX_REG, JIT_IDX_REG, 1));
        off += 5;
        break;
    } while (0);
    *offp = off;
    return true;
}

bool jitListHeadSample(const ObjList *src, int at, Value *sample, bool *mixed) {
    *sample = jaiListGet(src, at);
    *mixed = false;
    if (!IS_INSTANCE(*sample)) {
        int scan = src->count < 1024 ? src->count : 1024;
        int nulls = 0;
        for (int i = 0; i < scan; i++) {
            if (IS_NULL(jaiListGet(src, i))) nulls++;
        }
        return nulls * 64 <= scan;
    }
    const ObjClass *first = AS_INSTANCE(*sample)->klass;
    int scan = src->count < 1024 ? src->count : 1024;
    int nulls = 0;
    for (int i = 0; i < scan; i++) {
        Value v = jaiListGet(src, i);
        if (IS_NULL(v)) { nulls++; continue; }
        if (!IS_INSTANCE(v)) continue;
        if (AS_INSTANCE(v)->klass != first) *mixed = true;
    }
    return nulls * 64 <= scan;
}

#endif
