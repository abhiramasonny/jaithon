// Subscript arms of the JIT opcode walk: string, bytes, list and dict reads and writes.

#include "vm/jit/jit_arm64.h"
#include "vm/jit/jit_field_read.h"

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include "vm/jit/jit_internal.h"

static bool jitListElemReuse(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("JAITHON_JIT_LIST_ELEM_REUSE");
        on = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return on != 0;
}

static bool jitHoistFreshCount(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_HOIST_FRESH_COUNT");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

#if (defined(__aarch64__) || defined(__arm64__))

bool emitGetIndex(Emit *e, const uint8_t *code, int *offp, int stop) {
    int off = *offp;
    do {
        if (e->depth >= 2 && e->stack[e->depth - 1] == SLOT_INT &&
            e->stack[e->depth - 2] == SLOT_OBJ &&
            IS_STRING(e->stackSeen[e->depth - 2])) {
            unsigned rIdx = pushReg(e) - 1;
            unsigned rStr = valueXReg(e, e->valueDepth - 2);
            int sSlot = e->stackLocal[e->depth - 2];
            noteSlotIndexed(e, sSlot);
            int sh = hoistForStr(e, sSlot);

            if (sh >= 0) {
                emitBoundsNormalise(e, rIdx, e->hoist[sh].countReg,
                                    JIT_SCRATCH_B, false);
                emit(e, jaiA64LdrByteReg(JIT_SCRATCH_A, e->hoist[sh].itemsReg,
                                         JIT_SCRATCH_B));
            } else if (strFactAscii(e, sSlot)) {
            emit(e, jaiA64LdrW(JIT_SCRATCH_A, rStr,
                               (unsigned)offsetof(ObjString, length)));
            emitBoundsNormalise(e, rIdx, JIT_SCRATCH_A, JIT_SCRATCH_B,
                                false);
            emit(e, jaiA64LdrX(JIT_SCRATCH_C, rStr,
                               (unsigned)offsetof(ObjString, chars)));
            emit(e, jaiA64LdrByteReg(JIT_SCRATCH_A, JIT_SCRATCH_C,
                                     JIT_SCRATCH_B));
            } else {
            emit(e, jaiA64LdrW(JIT_SCRATCH_A, rStr,
                               (unsigned)offsetof(Obj, type)));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, OBJ_STRING));
            branchOnDeopt(e, JAI_A64_NE);

            emit(e, jaiA64LdrW(JIT_SCRATCH_A, rStr,
                               (unsigned)offsetof(ObjString, length)));
            emit(e, jaiA64LdrW(JIT_SCRATCH_B, rStr,
                               (unsigned)offsetof(ObjString, scalars)));
            emit(e, jaiA64SubsXReg(31, JIT_SCRATCH_A, JIT_SCRATCH_B));
            branchOnDeopt(e, JAI_A64_NE);

            emitBoundsNormalise(e, rIdx, JIT_SCRATCH_A, JIT_SCRATCH_B,
                                false);

            emit(e, jaiA64LdrX(JIT_SCRATCH_C, rStr,
                               (unsigned)offsetof(ObjString, chars)));
            emit(e, jaiA64LdrByteReg(JIT_SCRATCH_A, JIT_SCRATCH_C,
                                     JIT_SCRATCH_B));
            }
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, 128));
            branchOnDeopt(e, JAI_A64_HS);

            emitConst64(e, JIT_SCRATCH_C,
                        (int64_t)(uintptr_t)jaiAsciiCharTable());

            Value strSample = e->stackSeen[e->depth - 2];
            unsigned d1, d2;
            if (!popValue(e, &d1, NULL)) return false;
            if (!popValue(e, &d2, NULL)) return false;
            if (!pushValue3(e, SLOT_OBJ, 0, NULL, strSample, -1)) {
                return false;
            }
            e->stackAscii[e->depth - 1] = true;
            emit(e, jaiA64LdrXRegLsl3(pushReg(e) - 1, JIT_SCRATCH_C,
                                      JIT_SCRATCH_A));
            off += 1;
            break;
        }
        if (e->depth >= 2 && e->stack[e->depth - 1] == SLOT_INT &&
            e->stack[e->depth - 2] == SLOT_OBJ &&
            IS_BYTES(e->stackSeen[e->depth - 2])) {
            unsigned rIdx = pushReg(e) - 1;
            unsigned rBuf = valueXReg(e, e->valueDepth - 2);

            emit(e, jaiA64LdrW(JIT_SCRATCH_A, rBuf,
                               (unsigned)offsetof(Obj, type)));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, OBJ_BYTES));
            branchOnDeopt(e, JAI_A64_NE);

            emit(e, jaiA64LdrW(JIT_SCRATCH_A, rBuf,
                               (unsigned)offsetof(ObjBytes, length)));
            emitBoundsNormalise(e, rIdx, JIT_SCRATCH_A, JIT_SCRATCH_B,
                                false);

            emit(e, jaiA64AddX(JIT_SCRATCH_C, rBuf, JIT_SCRATCH_B));
            emit(e, jaiA64LdrByte(JIT_SCRATCH_A, JIT_SCRATCH_C,
                                  (unsigned)offsetof(ObjBytes, data)));

            unsigned dByte1, dByte2;
            if (!popValue(e, &dByte1, NULL)) return false;
            if (!popValue(e, &dByte2, NULL)) return false;
            if (!pushValue(e, SLOT_INT, 0, NULL)) return false;
            emit(e, jaiA64MovX(pushReg(e) - 1, JIT_SCRATCH_A));
            off += 1;
            break;
        }
        if (e->depth < 2) return subWhy(e, "the model is only %u deep", e->depth);
        if (e->stack[e->depth - 2] == SLOT_OBJ &&
            IS_DICT(e->stackSeen[e->depth - 2])) {
            unsigned dsidx = e->depth - 2;
            Value dsample;
            if (!dictUniformValue(AS_DICT(e->stackSeen[dsidx]), &dsample)) {
                return subWhy(e, "the live dict is empty or holds more than "
                                 "one kind of value");
            }
            SlotKind dkind;
            unsigned dtag;
            ObjClass *dcls;
            uint32_t dshape;
            if (!exemplarKind(dsample, &dkind, &dtag, &dcls, &dshape)) {
                return subWhy(e, "a dict value of a kind the tier cannot hold");
            }
            fpSyncAll(e);
            emit(e, jaiA64LdrW(JIT_SCRATCH_A,
                               valueXReg(e, e->valueDepth - 2),
                               (unsigned)offsetof(Obj, type)));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, OBJ_DICT));
            branchOnDeopt(e, JAI_A64_NE);

            LeafFix gfx;
            gfx.on = false;
            if (dictLeafKeyAt(e, e->depth - 1)) {
                emitDictLeafGet(e, valueXReg(e, e->valueDepth - 2),
                                valueXReg(e, e->valueDepth - 1),
                                e->stack[e->depth - 1], -1, SLOT_NULL, true,
                                &gfx);
            }
            leafSlowHere(e, &gfx);
            if (!emitDescriptor(e, NULL_VAL, dsidx, 2,
                                (void *)&jitGetIndexDict)) {
                return false;
            }
            leafDoneHere(e, &gfx);
            for (unsigned i = 0; i < 2; i++) {
                unsigned drop;
                if (!popValue(e, &drop, NULL)) return false;
            }
            if (!pushValue3(e, dkind, dshape, dcls, dsample, -1)) {
                return false;
            }

            unsigned drat = e->descOffset +
                            (unsigned)offsetof(JitCallDesc, result);
            emit(e, jaiA64LdrW(JIT_SCRATCH_A, 31, drat));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, dtag));
            branchOnDeoptAt(e, JAI_A64_NE, (uint32_t)(off + 1), true);
            unsigned drd = pushReg(e) - 1;
            if (dkind == SLOT_BOOL) {
                emit(e, jaiA64LdrByte(drd, 31, drat + 8));
            } else {
                emit(e, jaiA64LdrX(drd, 31, drat + 8));
            }
            if (dkind == SLOT_INST) {
                emit(e, jaiA64LdrW(JIT_SCRATCH_A, drd,
                                   (unsigned)offsetof(Obj, type)));
                emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, OBJ_INSTANCE));
                branchOnDeoptAt(e, JAI_A64_NE, (uint32_t)(off + 1), true);
                emit(e, jaiA64LdrX(JIT_SCRATCH_A, drd,
                                   (unsigned)offsetof(ObjInstance, klass)));
                emit(e, jaiA64LdrW(JIT_SCRATCH_A, JIT_SCRATCH_A,
                                   (unsigned)offsetof(ObjClass, shapeId)));
                emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, dshape));
                branchOnDeoptAt(e, JAI_A64_NE, (uint32_t)(off + 1), false);
            }
            e->wroteHeap = true;
            off += 1;
            break;
        }
        if (e->stack[e->depth - 2] != SLOT_LIST) {
            return subWhy(e, "the container has kind %s, not list",
                          slotKindName(e->stack[e->depth - 2]));
        }
        if (e->stack[e->depth - 1] != SLOT_INT) {
            return subWhy(e, "the subscript is kind %d, not an int",
                          (int)e->stack[e->depth - 1]);
        }
        unsigned rIdx = pushReg(e) - 1;
        unsigned rList = valueXReg(e, e->valueDepth - 2);
        bool gHoisted = false;

        Value seenList = e->stackSeen[e->depth - 2];
        SlotKind kind = SLOT_OPAQUE;
        unsigned tag = VAL_OBJ;
        ObjClass *elemClass = NULL;
        uint32_t  elemShape = 0;
        Value elem = NULL_VAL;
        if (!IS_LIST(seenList) && elemDeclOn()) {
            SlotKind dk = SLOT_OPAQUE;
            switch ((unsigned)e->stackElemDecl[e->depth - 2]) {
            case FIELD_KIND_INT   + 1u: dk = SLOT_INT;   tag = VAL_INT;   break;
            case FIELD_KIND_FLOAT + 1u: dk = SLOT_FLOAT; tag = VAL_FLOAT; break;
            case FIELD_KIND_BOOL  + 1u: dk = SLOT_BOOL;  tag = VAL_BOOL;  break;
            default: break;
            }
            if (dk != SLOT_OPAQUE) {
                kind = dk;
                goto haveElemKind;
            }
        }
        if (!IS_LIST(seenList)) {
            return subWhy(e, "no live list to read an element kind off");
        }
        {
        ObjList *sl = AS_LIST(seenList);
        if (sl->count <= 0) {
            return subWhy(e, "the live list is empty, so there is no exemplar");
        }
        elem = jaiListGet(sl, 0);
        if (IS_INT(elem))        { kind = SLOT_INT;   tag = VAL_INT; }
        else if (IS_FLOAT(elem)) { kind = SLOT_FLOAT; tag = VAL_FLOAT; }
        else if (IS_BOOL(elem))  { kind = SLOT_BOOL;  tag = VAL_BOOL; }
        else if (IS_LIST(elem)) {
            kind = SLOT_LIST;
            tag = VAL_OBJ;
        }
        else if (rawObjValue(elem)) {
            kind = SLOT_OBJ;
            tag = VAL_OBJ;
        }
        else if (IS_INSTANCE(elem) && AS_INSTANCE(elem)->klass != NULL) {
            kind = SLOT_INST;
            tag = VAL_OBJ;
            elemClass = AS_INSTANCE(elem)->klass;
            elemShape = elemClass->shapeId;
        } else return false;
        }
    haveElemKind:

        noteSlotIndexed(e, e->stackLocal[e->depth - 2]);
        {
            int32_t gOff = 0;
            uint8_t gBase = 0;
            bool gShaped = boundsCoveredAtHead(e, e->stackLocal[e->depth - 2],
                                               e->valueDepth - 1, &gOff,
                                               &gBase);
            noteIndexSpan(e, e->stackLocal[e->depth - 2], gShaped, gOff,
                          gBase);
            gHoisted = gShaped;
        }
        ListAccess gAcc = listAccessFor(e, rList,
                                        e->stackLocal[e->depth - 2],
                                        kind, JIT_SCRATCH_D);
        if (!gAcc.dynamic && gAcc.stg != LIST_STORE_BOXED &&
            kind != listStgKind(gAcc.stg)) {
            return subWhy(e, "element kind %d is not storage %u's",
                          (int)kind, gAcc.stg);
        }
        unsigned gItems = JIT_SCRATCH_C, gCount = JIT_SCRATCH_A;
        int gh = hoistFor(e, e->stackLocal[e->depth - 2]);
        if (gh >= 0 && (e->hoist[gh].hasCount || gHoisted)) {
            gItems = e->hoist[gh].itemsReg;
            gCount = e->hoist[gh].hasCount ? e->hoist[gh].countReg
                                           : JIT_SCRATCH_A;
        } else if (gh >= 0 && jitHoistFreshCount()) {
            gItems = e->hoist[gh].itemsReg;
            emit(e, jaiA64LdrW(gCount, rList,
                               (unsigned)offsetof(ObjList, count)));
            gh = -1;
        } else {
            emitListHeader(e, rList, gItems, gCount);
            gh = -1;
        }
        if (!gAcc.dynamic && gAcc.stg != LIST_STORE_BOXED &&
            jitIndexedLoadOn()) {
            unsigned rI = rIdx;
            if (!(gHoisted && gh >= 0)) {
                emitBoundsNormalise(e, rIdx, gCount, JIT_SCRATCH_B, true);
                rI = JIT_SCRATCH_B;
            }
            unsigned dg1, dg2;
            if (!popValue(e, &dg1, NULL)) return false;
            if (!popValue(e, &dg2, NULL)) return false;
            if (!pushValue3(e, kind, elemShape, elemClass, elem, -1)) {
                return false;
            }
            if (kind == SLOT_BOOL) {
                emit(e, jaiA64LdrByteIdx(pushReg(e) - 1, gItems, rI));
            } else if (kind == SLOT_FLOAT &&
                       fpWorthLoading(e, code, off + 1, stop)) {
                unsigned idx = e->valueDepth - 1;
                emit(e, jaiA64LdrDIdx(fpRegAt(e, idx), gItems, rI));
                fpClaim(e, idx);
            } else {
                emit(e, jaiA64LdrXIdx(pushReg(e) - 1, gItems, rI));
            }
            off += 1;
            break;
        }
        if (gHoisted) {
            emit(e, jaiA64MovX(JIT_SCRATCH_B, rIdx));
        } else {
            emitBoundsNormalise(e, rIdx, gCount, JIT_SCRATCH_B, true);
        }

        bool gColdDone = false;
        bool gListInD = false;
        if (gAcc.dynamic && gAcc.stg == LIST_STORE_BOXED &&
            (kind == SLOT_INT || kind == SLOT_FLOAT || kind == SLOT_BOOL) &&
            jitDispatchColdOn() && e->coldCount < JIT_MAX_COLD &&
            e->fixupCount < JIT_MAX_FIXUPS) {
            int dk = deoptRecordNow(e);
            if (dk >= 0) {
                emit(e, jaiA64LdrByte(JIT_SCRATCH_D, rList,
                                      (unsigned)offsetof(ObjList, stg)));
                emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_D, gAcc.alt));
                unsigned ci = e->coldCount++;
                e->fixups[e->fixupCount].instIndex    = (int)e->count;
                e->fixups[e->fixupCount].targetOffset = FIXUP_COLD - ci;
                e->fixups[e->fixupCount].conditional  = true;
                e->fixups[e->fixupCount].depth        = -1;
                e->fixupCount++;
                emit(e, jaiA64BCond(JAI_A64_NE, 0));
                emit(e, jaiA64AddXLsl(JIT_SCRATCH_C, gItems, JIT_SCRATCH_B,
                                      listStgShift(gAcc.alt)));
                e->cold[ci].stub     = -1;
                e->cold[ci].returnTo = (int)e->count;
                e->cold[ci].insn     = 0;
                e->cold[ci].kind     = 2;
                e->cold[ci].deoptK   = dk;
                e->cold[ci].rItems   = (uint8_t)gItems;
                e->cold[ci].tag      = tag;
                gColdDone = true;
            }
        }
        if (!gColdDone) {
        int gSkip = listDispatchBegin(e, &gAcc, rList, JIT_SCRATCH_D);

        emit(e, jaiA64AddXLsl(JIT_SCRATCH_C, gItems,
                              JIT_SCRATCH_B, listStgShift(gAcc.stg)));
        if (gAcc.stg == LIST_STORE_BOXED) {
        emit(e, jaiA64LdrW(JIT_SCRATCH_A, JIT_SCRATCH_C, 0));
        emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, tag));
        branchOnDeopt(e, JAI_A64_NE);
        if (kind == SLOT_LIST && gSkip < 0 && jitListElemReuse()) {
            emit(e, jaiA64LdrX(JIT_SCRATCH_D, JIT_SCRATCH_C, 8));
            emit(e, jaiA64LdrW(JIT_SCRATCH_A, JIT_SCRATCH_D,
                               (unsigned)offsetof(Obj, type)));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, OBJ_LIST));
            branchOnDeopt(e, JAI_A64_NE);
            gListInD = true;
        } else {
        emit(e, jaiA64AddXImm(JIT_SCRATCH_C, JIT_SCRATCH_C, 8));
        if (kind == SLOT_INST) {
            emit(e, jaiA64LdrX(JIT_SCRATCH_D, JIT_SCRATCH_C, 0));
            emit(e, jaiA64LdrW(JIT_SCRATCH_A, JIT_SCRATCH_D,
                               (unsigned)offsetof(Obj, type)));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, OBJ_INSTANCE));
            branchOnDeopt(e, JAI_A64_NE);
            emit(e, jaiA64LdrX(JIT_SCRATCH_D, JIT_SCRATCH_D,
                               (unsigned)offsetof(ObjInstance, klass)));
            emit(e, jaiA64LdrW(JIT_SCRATCH_D, JIT_SCRATCH_D,
                               (unsigned)offsetof(ObjClass, shapeId)));
            emitConst64(e, JIT_SCRATCH_A, (int64_t)elemShape);
            emit(e, jaiA64SubsXReg(31, JIT_SCRATCH_D, JIT_SCRATCH_A));
            branchOnDeopt(e, JAI_A64_NE);
        } else if (kind == SLOT_LIST) {
            emit(e, jaiA64LdrX(JIT_SCRATCH_D, JIT_SCRATCH_C, 0));
            emit(e, jaiA64LdrW(JIT_SCRATCH_A, JIT_SCRATCH_D,
                               (unsigned)offsetof(Obj, type)));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, OBJ_LIST));
            branchOnDeopt(e, JAI_A64_NE);
        }
        }
        }
        if (gSkip >= 0) {
            int gJoin = listDispatchElse(e, gSkip);
            emit(e, jaiA64AddXLsl(JIT_SCRATCH_C, gItems, JIT_SCRATCH_B,
                                  listStgShift(gAcc.alt)));
            listDispatchEnd(e, gJoin);
        }
        }

        unsigned d1, d2;
        if (!popValue(e, &d1, NULL)) return false;
        if (!popValue(e, &d2, NULL)) return false;
        if (!pushValue3(e, kind, elemShape, elemClass, elem, -1)) return false;
        if (gListInD) {
            emit(e, jaiA64MovX(pushReg(e) - 1, JIT_SCRATCH_D));
        } else if (kind == SLOT_BOOL) {
            emit(e, jaiA64LdrByte(pushReg(e) - 1, JIT_SCRATCH_C, 0));
        } else if (kind == SLOT_FLOAT &&
                   fpWorthLoading(e, code, off + 1, stop)) {
            unsigned idx = e->valueDepth - 1;
            emit(e, jaiA64LdrD(fpRegAt(e, idx), JIT_SCRATCH_C, 0));
            fpClaim(e, idx);
        } else {
            emit(e, jaiA64LdrX(pushReg(e) - 1, JIT_SCRATCH_C, 0));
        }
        off += 1;
        break;
    } while (0);
    *offp = off;
    return true;
}

bool emitSetIndex(Emit *e, int *offp) {
    int off = *offp;
    do {
        if (e->depth < 3) return false;
        if (e->stack[e->depth - 3] == SLOT_OBJ) {
            unsigned sidx = e->depth - 3;
            if (!JIT_SEEN_OR_PREDICTED_DICT(e, sidx)) {
                e->whyNot = "an index store into an object that is not a dict";
                return false;
            }
            emit(e, jaiA64LdrW(JIT_SCRATCH_A, valueXReg(e, e->valueDepth - 3),
                               (unsigned)offsetof(Obj, type)));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, OBJ_DICT));
            branchOnDeopt(e, JAI_A64_NE);
            LeafFix sfx;
            sfx.on = false;
            if (dictLeafKeyAt(e, e->depth - 2) &&
                holdsRegister(e->stack[e->depth - 1])) {
                emitDictLeafSet(e, valueXReg(e, e->valueDepth - 3),
                                valueXReg(e, e->valueDepth - 2),
                                e->stack[e->depth - 2],
                                valueXReg(e, e->valueDepth - 1),
                                e->stack[e->depth - 1], &sfx);
            }
            leafSlowHere(e, &sfx);
            if (!emitDescriptor(e, NULL_VAL, sidx, 3,
                                (void *)&jitSetIndexDict)) {
                return false;
            }
            leafDoneHere(e, &sfx);
            for (unsigned i = 0; i < 3; i++) {
                unsigned r;
                if (!popValue(e, &r, NULL)) return false;
            }
            e->wroteHeap = true;
            off += 1;
            break;
        }
        if (e->stack[e->depth - 3] != SLOT_LIST) return false;
        if (e->stack[e->depth - 2] != SLOT_INT) return false;
        SlotKind vk = e->stack[e->depth - 1];
        unsigned vtag = vk == SLOT_INT   ? VAL_INT
                      : vk == SLOT_FLOAT ? VAL_FLOAT
                      : vk == SLOT_BOOL  ? VAL_BOOL
                      : (vk == SLOT_INST || vk == SLOT_LIST ||
                         vk == SLOT_OBJ)  ? VAL_OBJ
                                          : 0xffffffffu;
        if (vtag == 0xffffffffu) return false;
        unsigned rVal = pushReg(e) - 1;
        unsigned rIdx = valueXReg(e, e->valueDepth - 2);
        unsigned rList = valueXReg(e, e->valueDepth - 3);

        noteSlotIndexed(e, e->stackLocal[e->depth - 3]);
        noteSlotStored(e, e->stackLocal[e->depth - 3]);
        bool sHoisted;
        {
            int32_t sOff = 0;
            uint8_t sBase = 0;
            sHoisted = boundsCoveredAtHead(e, e->stackLocal[e->depth - 3],
                                           e->valueDepth - 2, &sOff,
                                           &sBase);
            noteIndexSpan(e, e->stackLocal[e->depth - 3], sHoisted, sOff,
                          sBase);
        }
        ListAccess sAcc = listAccessFor(e, rList, e->stackLocal[e->depth - 3],
                                        vk, JIT_SCRATCH_D);
        if (!sAcc.dynamic && sAcc.stg != LIST_STORE_BOXED &&
            vk != listStgKind(sAcc.stg)) {
            return subWhy(e, "storing kind %d into storage %u",
                          (int)vk, sAcc.stg);
        }
        unsigned sItems = JIT_SCRATCH_C, sCount = JIT_SCRATCH_A;
        int sh = hoistFor(e, e->stackLocal[e->depth - 3]);
        if (sh >= 0 && (e->hoist[sh].hasCount || sHoisted)) {
            sItems = e->hoist[sh].itemsReg;
            sCount = e->hoist[sh].hasCount ? e->hoist[sh].countReg
                                           : JIT_SCRATCH_A;
        } else if (sh >= 0 && jitHoistFreshCount()) {
            sItems = e->hoist[sh].itemsReg;
            emit(e, jaiA64LdrW(sCount, rList,
                               (unsigned)offsetof(ObjList, count)));
            sh = -1;
        } else {
            emitListHeader(e, rList, sItems, sCount);
            sh = -1;
        }
        if (!sAcc.dynamic && sAcc.stg != LIST_STORE_BOXED &&
            jitIndexedLoadOn()) {
            unsigned rI = rIdx;
            if (!(sHoisted && sh >= 0)) {
                emitBoundsNormalise(e, rIdx, sCount, JIT_SCRATCH_B, true);
                rI = JIT_SCRATCH_B;
            }
            if (sAcc.stg == LIST_STORE_U8) {
                emit(e, jaiA64StrByteIdx(rVal, sItems, rI));
            } else {
                emit(e, jaiA64StrXIdx(rVal, sItems, rI));
            }
        } else {
        if (sHoisted) {
            emit(e, jaiA64MovX(JIT_SCRATCH_B, rIdx));
        } else {
            emitBoundsNormalise(e, rIdx, sCount, JIT_SCRATCH_B, true);
        }

        int sSkip = listDispatchBegin(e, &sAcc, rList, JIT_SCRATCH_A);
        emitElemStoreAt(e, sAcc.stg, sItems, JIT_SCRATCH_B, vtag, rVal);
        if (sSkip >= 0) {
            int sJoin = listDispatchElse(e, sSkip);
            emitElemStoreAt(e, sAcc.alt, sItems, JIT_SCRATCH_B, vtag, rVal);
            listDispatchEnd(e, sJoin);
        }
        }
        if (sh >= 0 && e->hoist[sh].hasVer) {
            emit(e, jaiA64StrW(e->hoist[sh].verReg, rList,
                               (unsigned)offsetof(ObjList, version)));
        } else {
            emit(e, jaiA64LdrW(JIT_SCRATCH_A, rList,
                               (unsigned)offsetof(ObjList, version)));
            emit(e, jaiA64AddXImm(JIT_SCRATCH_A, JIT_SCRATCH_A, 1));
            emit(e, jaiA64StrW(JIT_SCRATCH_A, rList,
                               (unsigned)offsetof(ObjList, version)));
        }
        e->wroteHeap = true;

        unsigned d1, d2, d3;
        if (!popValue(e, &d1, NULL)) return false;
        if (!popValue(e, &d2, NULL)) return false;
        if (!popValue(e, &d3, NULL)) return false;
        off += 1;
        break;
    } while (0);
    *offp = off;
    return true;
}

#endif
