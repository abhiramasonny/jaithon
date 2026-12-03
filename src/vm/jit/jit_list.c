// List element access for the arm64 JIT: storage dispatch, bounds normalisation and overflow exits.

#include "vm/jit/jit_arm64.h"
#include "vm/jit/jit_field_read.h"
#include "vm/bytecode/verify.h"

#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <string.h>
#include "vm/jit/jit_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

void emitListBoxedGuard(Emit *e, unsigned rList, unsigned scratch) {
    emit(e, jaiA64LdrByte(scratch, rList, (unsigned)offsetof(ObjList, stg)));
    emit(e, jaiA64SubsXImm(31, scratch, LIST_STORE_BOXED));
    branchOnDeopt(e, JAI_A64_NE);
}


uint8_t listAltFor(SlotKind vk) {
    switch (vk) {
    case SLOT_INT:   return (uint8_t)LIST_STORE_I64;
    case SLOT_FLOAT: return (uint8_t)LIST_STORE_F64;
    case SLOT_BOOL:  return (uint8_t)LIST_STORE_U8;
    default:         return (uint8_t)LIST_STORE_BOXED;
    }
}

ListAccess listAccessFor(Emit *e, unsigned rList, int slot,
                                SlotKind vk, unsigned scratch) {
    ListAccess a;
    if (e->osr && slot >= 0 && slot <= (int)JIT_MAX_SLOTS &&
        e->localStgPin[slot]) {
        a.stg = localStgOf(e, slot);
        a.alt = a.stg;
        a.dynamic = false;
        return a;
    }
    if (e->inlHomes && slot >= 0 && slot <= (int)JIT_MAX_SLOTS &&
        e->homeStgPin[slot] &&
        (e->homeStg[slot] == LIST_STORE_BOXED ||
         listStgKind(e->homeStg[slot]) == vk)) {
        a.stg = e->homeStg[slot];
        a.alt = a.stg;
        a.dynamic = false;
        return a;
    }
    {
        int h = hoistFor(e, slot);
        if (h >= 0 && e->hoist[h].stgPin) {
            a.stg = e->hoist[h].stg;
            a.alt = a.stg;
            a.dynamic = false;
            return a;
        }
    }
    a.alt = listAltFor(vk);
    a.stg = (uint8_t)LIST_STORE_BOXED;
    a.dynamic = a.alt != LIST_STORE_BOXED;
    if (!a.dynamic) emitListBoxedGuard(e, rList, scratch);
    return a;
}

int listDispatchBegin(Emit *e, const ListAccess *a, unsigned rList,
                             unsigned scratch) {
    if (!a->dynamic) return -1;
    emit(e, jaiA64LdrByte(scratch, rList, (unsigned)offsetof(ObjList, stg)));
    emit(e, jaiA64SubsXImm(31, scratch, a->alt));
    int skip = (int)e->count;
    emit(e, jaiA64BCond(JAI_A64_EQ, 0));
    emit(e, jaiA64SubsXImm(31, scratch, LIST_STORE_BOXED));
    branchOnDeopt(e, JAI_A64_NE);
    return skip;
}

int listDispatchElse(Emit *e, int skip) {
    int join = (int)e->count;
    emit(e, jaiA64B(0));
    e->code[skip] = jaiA64BCond(JAI_A64_EQ, (int32_t)((int)e->count - skip));
    return join;
}

void listDispatchEnd(Emit *e, int join) {
    e->code[join] = jaiA64B((int32_t)((int)e->count - join));
}


unsigned listStgShift(uint8_t stg) {
    switch ((ListStore)stg) {
    case LIST_STORE_I64:
    case LIST_STORE_F64: return 3;
    case LIST_STORE_U8:  return 0;
    case LIST_STORE_F32:
    case LIST_STORE_I32: return 2;
    case LIST_STORE_BOXED: break;
    }
    return 4;
}

SlotKind listStgKind(uint8_t stg) {
    switch ((ListStore)stg) {
    case LIST_STORE_I64: return SLOT_INT;
    case LIST_STORE_F64: return SLOT_FLOAT;
    case LIST_STORE_U8:  return SLOT_BOOL;
    case LIST_STORE_F32:
    case LIST_STORE_I32:
    case LIST_STORE_BOXED: break;
    }
    return SLOT_OPAQUE;
}

void emitGCBarrier(Emit *e, unsigned rBase, unsigned off, unsigned rFlag) {
    emitConstCmp(e, rFlag, (int64_t)(uintptr_t)&jaiGCMarkers);
    emit(e, jaiA64LdrW(rFlag, rFlag, 0));
    unsigned skip = e->count;
    emit(e, jaiA64CbzX(rFlag, 0));
    emit(e, jaiA64StpPre(0, 30, 31, -16));
    if (off <= 0xfffu) {
        emit(e, off != 0 ? jaiA64AddXImm(0, rBase, off) : jaiA64MovX(0, rBase));
    } else {
        emitConst64(e, 30, (int64_t)off);
        emit(e, jaiA64AddX(0, rBase, 30));
    }
    emitConst64(e, 30, (int64_t)(uintptr_t)&jitGCBarrierStub);
    emit(e, jaiA64Blr(30));
    emit(e, jaiA64LdpPost(0, 30, 31, 16));
    if (skip < e->count && e->count <= JIT_MAX_INSTS)
        e->code[skip] = jaiA64CbzX(rFlag, (int32_t)(e->count - skip));
}

void emitElemStoreAt(Emit *e, uint8_t stg, unsigned rItems,
                            unsigned rIdx, unsigned vtag, unsigned rVal) {
    emit(e, jaiA64AddXLsl(JIT_SCRATCH_C, rItems, rIdx, listStgShift(stg)));
    if (stg == LIST_STORE_BOXED) {
        emitGCBarrier(e, JIT_SCRATCH_C, 0, JIT_SCRATCH_A);
        emit(e, jaiA64MovzX(JIT_SCRATCH_A, vtag, 0));
        emit(e, jaiA64StrW(JIT_SCRATCH_A, JIT_SCRATCH_C, 0));
        emit(e, jaiA64StrX(rVal, JIT_SCRATCH_C, 8));
    } else if (stg == LIST_STORE_U8) {
        emit(e, jaiA64StrByte(rVal, JIT_SCRATCH_C, 0));
    } else {
        emit(e, jaiA64StrX(rVal, JIT_SCRATCH_C, 0));
    }
}

void emitListElemStore(Emit *e, uint8_t stg, unsigned vtag,
                              unsigned rVal) {
    emit(e, jaiA64AddXLsl(JIT_SCRATCH_C, JIT_SCRATCH_C, JIT_SCRATCH_A,
                          listStgShift(stg)));
    if (stg == LIST_STORE_BOXED) {
        emit(e, jaiA64MovzX(JIT_SCRATCH_D, vtag, 0));
        emit(e, jaiA64StrW(JIT_SCRATCH_D, JIT_SCRATCH_C, 0));
        emit(e, jaiA64StrX(rVal, JIT_SCRATCH_C, 8));
    } else if (stg == LIST_STORE_U8) {
        emit(e, jaiA64StrByte(rVal, JIT_SCRATCH_C, 0));
    } else {
        emit(e, jaiA64StrX(rVal, JIT_SCRATCH_C, 0));
    }
}


void emitListHeader(Emit *e, unsigned rList, unsigned rItems,
                           unsigned rCount) {
    _Static_assert(offsetof(ObjList, count) == offsetof(ObjList, items) + 8,
                   "ObjList.count must follow items for the ldp");
    _Static_assert(offsetof(ObjList, capacity) == offsetof(ObjList, count) + 4,
                   "ObjList.capacity must share the count's doubleword");
    emit(e, jaiA64LdpOff(rItems, rCount, rList,
                         (int32_t)offsetof(ObjList, items)));
}

void emitBoundsNormalise(Emit *e, unsigned rIdx, unsigned rCount,
                                unsigned rOut, bool countW) {
    emit(e, jaiA64MovX(rOut, rIdx));
    emit(e, countW ? jaiA64SubsXUxtw(31, rOut, rCount)
                   : jaiA64SubsXReg(31, rOut, rCount));
    if (jitBoundsColdOn() && e->coldCount < JIT_MAX_COLD &&
        e->fixupCount < JIT_MAX_FIXUPS) {
        int k = deoptRecordNow(e);
        if (k >= 0) {
            unsigned ci = e->coldCount++;
            e->fixups[e->fixupCount].instIndex    = (int)e->count;
            e->fixups[e->fixupCount].targetOffset = FIXUP_COLD - ci;
            e->fixups[e->fixupCount].conditional  = true;
            e->fixups[e->fixupCount].depth        = -1;
            e->fixupCount++;
            emit(e, jaiA64BCond(JAI_A64_HS, 0));
            e->cold[ci].stub     = -1;
            e->cold[ci].returnTo = (int)e->count;
            e->cold[ci].insn     = 0;
            e->cold[ci].kind     = 1;
            e->cold[ci].rOut     = (uint8_t)rOut;
            e->cold[ci].rCount   = (uint8_t)rCount;
            e->cold[ci].countW   = countW;
            e->cold[ci].deoptK   = k;
            return;
        }
    }
    unsigned skip = e->count;
    emit(e, jaiA64BCond(JAI_A64_LO, 0));
    emit(e, countW ? jaiA64AddXUxtw(rOut, rOut, rCount)
                   : jaiA64AddX(rOut, rOut, rCount));
    emit(e, countW ? jaiA64SubsXUxtw(31, rOut, rCount)
                   : jaiA64SubsXReg(31, rOut, rCount));
    branchOnDeopt(e, JAI_A64_HS);
    if (skip < e->count && e->count <= JIT_MAX_INSTS) {
        e->code[skip] = jaiA64BCond(JAI_A64_LO, (int32_t)(e->count - skip));
    }
}

void branchOnOverflow(Emit *e, unsigned which, unsigned cond) {
    if (e->fixupCount >= JIT_MAX_FIXUPS) { e->failed = true; return; }
    if (e->inProtected) {
        fpSyncAll(e);
        branchOnDeoptInstStart(e, cond);
        return;
    }
    e->overflowUsed[which] = true;
    e->fixups[e->fixupCount].instIndex    = (int)e->count;
    e->fixups[e->fixupCount].targetOffset = FIXUP_OVF - which;
    e->fixups[e->fixupCount].conditional  = true;
    e->fixups[e->fixupCount].depth        = -1;
    e->fixupCount++;
    emit(e, jaiA64BCond(cond, 0));
}

unsigned ovfDest(const Emit *e, unsigned home) {
    return e->inProtected ? JIT_SCRATCH_B : home;
}

bool raiseExitAllowed(Emit *e, const char *what) {
    if (!e->inProtected) return true;
    e->whyNot = what;
    e->failed = true;
    return false;
}

bool negatedCondition(uint8_t cmp, unsigned *out) {
    switch (cmp) {
    case OP_EQ: *out = JAI_A64_NE; return true;
    case OP_NE: *out = JAI_A64_EQ; return true;
    case OP_LT: *out = JAI_A64_GE; return true;
    case OP_LE: *out = JAI_A64_GT; return true;
    case OP_GT: *out = JAI_A64_LE; return true;
    case OP_GE: *out = JAI_A64_LT; return true;
    default: return false;
    }
}

#else

#endif
