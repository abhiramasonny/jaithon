// Inline arm64 JIT steps for `for (a, b)` loops over pair lists, dict items and enumerate.

#include "vm/jit/jit_arm64.h"
#include "vm/jit/jit_field_read.h"

#include <stddef.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdlib.h>
#include "vm/jit/jit_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

static bool emitForIterPairEnum(Emit *e, unsigned pslotA, unsigned pslotB,
                                int16_t pjump, int off, bool head) {
    Value sample = head ? e->elemSample : e->stackSeen[e->depth - 1];
    SlotKind ek;
    unsigned etag;
    uint32_t esh = 0;
    ObjClass *ecl = NULL;
    if (IS_INT(sample))        { ek = SLOT_INT;   etag = VAL_INT; }
    else if (IS_FLOAT(sample)) { ek = SLOT_FLOAT; etag = VAL_FLOAT; }
    else if (IS_BOOL(sample))  { ek = SLOT_BOOL;  etag = VAL_BOOL; }
    else if (IS_LIST(sample))  { ek = SLOT_LIST;  etag = VAL_OBJ; }
    else if (rawObjValue(sample)) { ek = SLOT_OBJ; etag = VAL_OBJ; }
    else if (IS_INSTANCE(sample) && AS_INSTANCE(sample)->klass != NULL) {
        ek = SLOT_INST; etag = VAL_OBJ;
        ecl = AS_INSTANCE(sample)->klass;
        esh = ecl->shapeId;
    } else {
        e->whyNot = "enumerating an element of a kind with no slot";
        return false;
    }
    if (ek == SLOT_INST && head && e->elemMixed) {
        esh = 0;
        ecl = NULL;
        e->localTyped[pslotB] = false;
    }
    if (!adoptLocalKindSeen(e, pslotA, SLOT_INT, 0, NULL, INT_VAL(0)) ||
        !adoptLocalKindSeen(e, pslotB, ek, esh, ecl, sample)) {
        return subWhy(e, "an enumerate loop's variables (locals %u and %u) "
                         "have kinds %s and %s", pslotA, pslotB,
                      slotKindName(e->localKind[pslotA]),
                      slotKindName(e->localKind[pslotB]));
    }
    uint32_t exit = (uint32_t)((int32_t)(off + 7) + pjump);

    if (head) {
        e->iterSlot = pslotB;
        e->iterExit = exit;
        emit(e, jaiA64SubsXReg(31, JIT_IDX_REG, JIT_LIM_REG));
        branchTo(e, exit, true, JAI_A64_GE);
        emit(e, jaiA64LdrX(JIT_SCRATCH_C, JIT_START_REG,
                           (unsigned)offsetof(ObjList, items)));
        emit(e, jaiA64AddXLsl(JIT_SCRATCH_C, JIT_SCRATCH_C, JIT_IDX_REG, 4));
    } else {
        unsigned rIter = pushReg(e) - 1;
        int exitDepth = (int)stackSignatureAt(e, e->depth - 1);
        emit(e, jaiA64LdrW(JIT_SCRATCH_A, rIter,
                           (unsigned)offsetof(ObjIter, kind)));
        emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, ITER_LIST_ENUM));
        branchOnDeopt(e, JAI_A64_NE);
        emit(e, jaiA64LdrX(JIT_SCRATCH_B, rIter,
                           (unsigned)offsetof(ObjIter, source) + 8));
        emit(e, jaiA64LdrW(JIT_SCRATCH_A, JIT_SCRATCH_B,
                           (unsigned)offsetof(Obj, type)));
        emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, OBJ_LIST));
        branchOnDeopt(e, JAI_A64_NE);
        emit(e, jaiA64LdrX(JIT_SCRATCH_C, rIter,
                           (unsigned)offsetof(ObjIter, index)));
        emit(e, jaiA64LdrX(JIT_SCRATCH_D, rIter,
                           (unsigned)offsetof(ObjIter, limit)));
        emit(e, jaiA64SubsXReg(31, JIT_SCRATCH_C, JIT_SCRATCH_D));
        branchToDepth(e, exit, JAI_A64_GE, exitDepth);
        emitListBoxedGuard(e, JIT_SCRATCH_B, JIT_SCRATCH_A);
        emit(e, jaiA64LdrX(JIT_SCRATCH_B, JIT_SCRATCH_B,
                           (unsigned)offsetof(ObjList, items)));
        emit(e, jaiA64AddXLsl(JIT_SCRATCH_C, JIT_SCRATCH_B, JIT_SCRATCH_C, 4));
    }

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

    if (!head) {
        unsigned rIter = pushReg(e) - 1;
        emit(e, jaiA64LdrX(JIT_SCRATCH_B, rIter,
                           (unsigned)offsetof(ObjIter, index)));
        emit(e, jaiA64AddXImm(JIT_SCRATCH_D, JIT_SCRATCH_B, 1));
        emit(e, jaiA64StrX(JIT_SCRATCH_D, rIter,
                           (unsigned)offsetof(ObjIter, index)));
    }
    if (ek == SLOT_BOOL) {
        emit(e, jaiA64LdrByte(JIT_SCRATCH_A, JIT_SCRATCH_C, 8));
    } else {
        emit(e, jaiA64LdrX(JIT_SCRATCH_A, JIT_SCRATCH_C, 8));
    }
    localOut(e, pslotB, JIT_SCRATCH_A);
    if (head) {
        localOut(e, pslotA, JIT_IDX_REG);
        emit(e, jaiA64AddXImm(JIT_IDX_REG, JIT_IDX_REG, 1));
    } else {
        localOut(e, pslotA, JIT_SCRATCH_B);
        e->wroteHeap = true;
    }
    return true;
}

bool emitForIterPair(Emit *e, const uint8_t *code, int *offp) {
    int off = *offp;
    do {
        bool pairHead = e->osr && e->hasIter &&
                        (e->iterKind == 3 || e->iterKind == 4) &&
                        (uint32_t)off == e->osrTop;
        bool enumHead = e->osr && e->hasIter && e->iterKind == 5 &&
                        (uint32_t)off == e->osrTop;
        if (!pairHead && !enumHead &&
            (e->depth == 0 || e->stack[e->depth - 1] != SLOT_ITER)) {
            return false;
        }
        if (!pairHead && !enumHead && e->stackShape[e->depth - 1] == 0) {
            e->whyNot = "destructuring what a range yields";
            return false;
        }
        int16_t  pjump = jaiReadI16(code + off + 1);
        unsigned pslotA = jaiReadU16(code + off + 3);
        unsigned pslotB = jaiReadU16(code + off + 5);
        if (!localInRange(e, pslotA) || !localInRange(e, pslotB)) {
            return false;
        }
        if (pslotA == pslotB) {
            e->whyNot = "a pair loop binding one slot twice";
            return false;
        }
        if (enumHead || (!pairHead && e->stackShape[e->depth - 1] == 5)) {
            if (!emitForIterPairEnum(e, pslotA, pslotB, pjump, off,
                                     enumHead)) {
                return false;
            }
            off += 7;
            break;
        }

        bool pairIsDict = pairHead ? e->iterKind == 3
                                   : e->stackShape[e->depth - 1] == 4;
        Value psample = pairHead ? e->elemSample : e->stackSeen[e->depth - 1];
        SlotKind pk[2];
        unsigned ptag[2];
        Value pseen[2];
        ObjClass *pcls[2] = {NULL, NULL};
        uint32_t pshape[2] = {0, 0};
        if (pairIsDict) {
            if (!IS_DICT(psample) ||
                !firstLiveEntry(&AS_DICT(psample)->table,
                                &pseen[0], &pseen[1])) {
                e->whyNot = "iterating a dict with nothing to look at";
                if (jitIterSoft() && !e->osr && !e->inlining) {
                    e->iterUnarmed = true;
                }
                return false;
            }
        } else {
            if (!IS_TUPLE(psample) || AS_TUPLE(psample)->count != 2) {
                e->whyNot = "pair element is not a 2-tuple";
                return false;
            }
            pseen[0] = AS_TUPLE(psample)->items[0];
            pseen[1] = AS_TUPLE(psample)->items[1];
        }
        for (unsigned i = 0; i < 2; i++) {
            Value v = pseen[i];
            if (IS_INT(v))        { pk[i] = SLOT_INT;   ptag[i] = VAL_INT; }
            else if (IS_FLOAT(v)) { pk[i] = SLOT_FLOAT; ptag[i] = VAL_FLOAT; }
            else if (IS_BOOL(v))  { pk[i] = SLOT_BOOL;  ptag[i] = VAL_BOOL; }
            else if (pairIsDict && jitPairInstance() && IS_INSTANCE(v) &&
                     AS_INSTANCE(v)->klass != NULL) {
                pk[i] = SLOT_INST; ptag[i] = VAL_OBJ;
                pcls[i] = AS_INSTANCE(v)->klass;
                pshape[i] = pcls[i]->shapeId;
            }
            else if (IS_OBJ(v) && AS_OBJ(v) != NULL) {
                pk[i] = SLOT_OBJ; ptag[i] = VAL_OBJ;
            } else {
                e->whyNot = "pair component kind unknown";
                return false;
            }
        }
        if (!adoptLocalKindSeen(e, pslotA, pk[0], pshape[0], pcls[0],
                                pseen[0]) ||
            !adoptLocalKindSeen(e, pslotB, pk[1], pshape[1], pcls[1],
                                pseen[1])) {
            return subWhy(e, "a pair's loop variables (locals %u and %u) "
                             "have kinds %s and %s", pslotA, pslotB,
                          slotKindName(e->localKind[pslotA]),
                          slotKindName(e->localKind[pslotB]));
        }

        unsigned rIter = pairHead ? JIT_PAIR_ITER_REG : pushReg(e) - 1;
        uint32_t pairExit = (uint32_t)((int32_t)(off + 7) + pjump);
        int pairExitDepth = pairHead
                                ? (int)stackSignature(e)
                                : (int)stackSignatureAt(e, e->depth - 1);
        if (pairHead) e->iterExit = pairExit;

        if (pairIsDict) {
            _Static_assert(sizeof(JaiEntry) == 48,
                           "the dict-items step scales the order index by "
                           "hand: slot * 16 * 3");
            const unsigned tOff = (unsigned)offsetof(ObjDict, table);

            emit(e, jaiA64LdrW(JIT_SCRATCH_A, rIter,
                               (unsigned)offsetof(ObjIter, kind)));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, ITER_DICT_ITEMS));
            branchOnDeopt(e, JAI_A64_NE);
            emit(e, jaiA64LdrX(JIT_SCRATCH_B, rIter,
                               (unsigned)offsetof(ObjIter, source) + 8));
            emit(e, jaiA64LdrW(JIT_SCRATCH_A, JIT_SCRATCH_B,
                               (unsigned)offsetof(Obj, type)));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, OBJ_DICT));
            branchOnDeopt(e, JAI_A64_NE);

            emit(e, jaiA64LdrW(JIT_SCRATCH_A, JIT_SCRATCH_B,
                               tOff + (unsigned)offsetof(JaiTable, version)));
            emit(e, jaiA64LdrW(JIT_SCRATCH_C, rIter,
                               (unsigned)offsetof(ObjIter, version)));
            emit(e, jaiA64SubsXReg(31, JIT_SCRATCH_A, JIT_SCRATCH_C));
            branchOnDeopt(e, JAI_A64_NE);

            emit(e, jaiA64LdrX(JIT_SCRATCH_C, rIter,
                               (unsigned)offsetof(ObjIter, index)));
            emit(e, jaiA64LdrW(JIT_SCRATCH_D, JIT_SCRATCH_B,
                               tOff +
                                   (unsigned)offsetof(JaiTable, orderCount)));

            unsigned scanTop = e->count;
            emit(e, jaiA64SubsXReg(31, JIT_SCRATCH_C, JIT_SCRATCH_D));
            branchToDepth(e, pairExit, JAI_A64_GE, pairExitDepth);
            emit(e, jaiA64LdrX(JIT_SCRATCH_A, JIT_SCRATCH_B,
                               tOff + (unsigned)offsetof(JaiTable, order)));
            emit(e, jaiA64AddXLsl(JIT_SCRATCH_A, JIT_SCRATCH_A,
                                  JIT_SCRATCH_C, 2));
            emit(e, jaiA64LdrW(JIT_SCRATCH_A, JIT_SCRATCH_A, 0));
            emit(e, jaiA64AddXImm(JIT_SCRATCH_C, JIT_SCRATCH_C, 1));
            emit(e, jaiA64Tbnz(JIT_SCRATCH_A, 31,
                               (int32_t)scanTop - (int32_t)e->count));

            emit(e, jaiA64LdrX(JIT_SCRATCH_D, JIT_SCRATCH_B,
                               tOff + (unsigned)offsetof(JaiTable, entries)));
            emit(e, jaiA64LslX(JIT_SCRATCH_A, JIT_SCRATCH_A, 4));
            emit(e, jaiA64AddXLsl(JIT_SCRATCH_A, JIT_SCRATCH_A,
                                  JIT_SCRATCH_A, 1));
            emit(e, jaiA64AddX(JIT_SCRATCH_B, JIT_SCRATCH_D, JIT_SCRATCH_A));

            for (unsigned i = 0; i < 2; i++) {
                unsigned at = i == 0 ? (unsigned)offsetof(JaiEntry, key)
                                     : (unsigned)offsetof(JaiEntry, value);
                emit(e, jaiA64LdrW(JIT_SCRATCH_A, JIT_SCRATCH_B, at));
                emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, ptag[i]));
                branchOnDeopt(e, JAI_A64_NE);
                if (pk[i] == SLOT_INST) {
                    emit(e, jaiA64LdrX(JIT_SCRATCH_A, JIT_SCRATCH_B, at + 8u));
                    emit(e, jaiA64LdrW(JIT_SCRATCH_D, JIT_SCRATCH_A,
                                       (unsigned)offsetof(Obj, type)));
                    emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_D, OBJ_INSTANCE));
                    branchOnDeopt(e, JAI_A64_NE);
                    emit(e, jaiA64LdrX(JIT_SCRATCH_D, JIT_SCRATCH_A,
                                       (unsigned)offsetof(ObjInstance, klass)));
                    emit(e, jaiA64LdrW(JIT_SCRATCH_D, JIT_SCRATCH_D,
                                       (unsigned)offsetof(ObjClass, shapeId)));
                    emitConst64(e, JIT_SCRATCH_A, (int64_t)pshape[i]);
                    emit(e, jaiA64SubsXReg(31, JIT_SCRATCH_D, JIT_SCRATCH_A));
                    branchOnDeopt(e, JAI_A64_NE);
                }
            }

            emit(e, jaiA64StrX(JIT_SCRATCH_C, rIter,
                               (unsigned)offsetof(ObjIter, index)));
            for (unsigned i = 0; i < 2; i++) {
                unsigned at = (i == 0 ? (unsigned)offsetof(JaiEntry, key)
                                      : (unsigned)offsetof(JaiEntry, value))
                              + 8u;
                if (pk[i] == SLOT_BOOL) {
                    emit(e, jaiA64LdrByte(JIT_SCRATCH_A, JIT_SCRATCH_B, at));
                } else {
                    emit(e, jaiA64LdrX(JIT_SCRATCH_A, JIT_SCRATCH_B, at));
                }
                localOut(e, i == 0 ? pslotA : pslotB, JIT_SCRATCH_A);
            }
            e->wroteHeap = true;
            off += 7;
            break;
        }

        emit(e, jaiA64LdrW(JIT_SCRATCH_A, rIter,
                           (unsigned)offsetof(ObjIter, kind)));
        emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, ITER_LIST));
        branchOnDeopt(e, JAI_A64_NE);
        emit(e, jaiA64LdrX(JIT_SCRATCH_B, rIter,
                           (unsigned)offsetof(ObjIter, source) + 8));
        emit(e, jaiA64LdrW(JIT_SCRATCH_A, JIT_SCRATCH_B,
                           (unsigned)offsetof(Obj, type)));
        emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, OBJ_LIST));
        branchOnDeopt(e, JAI_A64_NE);

        emit(e, jaiA64LdrW(JIT_SCRATCH_A, JIT_SCRATCH_B,
                           (unsigned)offsetof(ObjList, version)));
        emit(e, jaiA64LdrW(JIT_SCRATCH_C, rIter,
                           (unsigned)offsetof(ObjIter, version)));
        emit(e, jaiA64SubsXReg(31, JIT_SCRATCH_A, JIT_SCRATCH_C));
        branchOnDeopt(e, JAI_A64_NE);

        emit(e, jaiA64LdrX(JIT_SCRATCH_C, rIter,
                           (unsigned)offsetof(ObjIter, index)));
        emit(e, jaiA64LdrX(JIT_SCRATCH_D, rIter,
                           (unsigned)offsetof(ObjIter, limit)));
        emit(e, jaiA64SubsXReg(31, JIT_SCRATCH_C, JIT_SCRATCH_D));
        branchToDepth(e, pairExit, JAI_A64_GE, pairExitDepth);

        emitListBoxedGuard(e, JIT_SCRATCH_B, JIT_SCRATCH_A);
        emit(e, jaiA64LdrX(JIT_SCRATCH_B, JIT_SCRATCH_B,
                           (unsigned)offsetof(ObjList, items)));
        emit(e, jaiA64AddXLsl(JIT_SCRATCH_B, JIT_SCRATCH_B,
                              JIT_SCRATCH_C, 4));

        emit(e, jaiA64LdrW(JIT_SCRATCH_A, JIT_SCRATCH_B, 0));
        emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, VAL_OBJ));
        branchOnDeopt(e, JAI_A64_NE);
        emit(e, jaiA64LdrX(JIT_SCRATCH_B, JIT_SCRATCH_B, 8));
        emit(e, jaiA64LdrW(JIT_SCRATCH_A, JIT_SCRATCH_B,
                           (unsigned)offsetof(Obj, type)));
        emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, OBJ_TUPLE));
        branchOnDeopt(e, JAI_A64_NE);
        emit(e, jaiA64LdrW(JIT_SCRATCH_A, JIT_SCRATCH_B,
                           (unsigned)offsetof(ObjTuple, count)));
        emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, 2));
        branchOnDeopt(e, JAI_A64_NE);
        for (unsigned i = 0; i < 2; i++) {
            unsigned at = (unsigned)offsetof(ObjTuple, items) +
                          i * (unsigned)sizeof(Value);
            emit(e, jaiA64LdrW(JIT_SCRATCH_A, JIT_SCRATCH_B, at));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, ptag[i]));
            branchOnDeopt(e, JAI_A64_NE);
        }

        emit(e, jaiA64AddXImm(JIT_SCRATCH_C, JIT_SCRATCH_C, 1));
        emit(e, jaiA64StrX(JIT_SCRATCH_C, rIter,
                           (unsigned)offsetof(ObjIter, index)));
        for (unsigned i = 0; i < 2; i++) {
            unsigned at = (unsigned)offsetof(ObjTuple, items) +
                          i * (unsigned)sizeof(Value) + 8u;
            if (pk[i] == SLOT_BOOL) {
                emit(e, jaiA64LdrByte(JIT_SCRATCH_A, JIT_SCRATCH_B, at));
            } else {
                emit(e, jaiA64LdrX(JIT_SCRATCH_A, JIT_SCRATCH_B, at));
            }
            localOut(e, i == 0 ? pslotA : pslotB, JIT_SCRATCH_A);
        }
        e->wroteHeap = true;
        off += 7;
        break;
    } while (0);
    *offp = off;
    return true;
}

#endif
