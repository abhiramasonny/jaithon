// jit_body_slice.c -- the slice arm of the opcode walk, and its string and list leaves.

#include "vm/jit/jit_arm64.h"
#include "vm/jit/jit_field_read.h"

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include "vm/jit/jit_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

static bool jitSliceLeaf(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_SLICE_LEAF");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

static bool jitListSliceLeaf(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_LIST_SLICE_LEAF");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

static void emitSliceLeaf(Emit *e, unsigned flags, unsigned nargs,
                          LeafFix *fx, void *leaf) {
    fx->on = false;
    fx->slow[0] = fx->slow[1] = fx->done = -1;
    if (e->inlining) return;
    unsigned first = e->depth - nargs;
    for (unsigned i = 1; i < nargs; i++) {
        if (e->stack[first + i] != SLOT_INT) return;
    }
    unsigned vfirst = e->valueDepth - nargs;
    for (unsigned i = 0; i < nargs; i++) {
        if (!leafRegOk(valueXReg(e, vfirst + i))) return;
    }
    unsigned rat = e->descOffset + (unsigned)offsetof(JitCallDesc, result);
    fpSyncAll(e);
    settleAll(e);

    unsigned at = 1;
    emit(e, jaiA64MovX(0, valueXReg(e, vfirst)));
    if ((flags & 1u) != 0) {
        emit(e, jaiA64MovX(1, valueXReg(e, vfirst + at)));
        at++;
    } else {
        emit(e, jaiA64MovzX(1, 0, 0));
    }
    if ((flags & 2u) != 0) {
        emit(e, jaiA64MovX(2, valueXReg(e, vfirst + at)));
    } else {
        emit(e, jaiA64MovzX(2, 0, 0));
    }
    emit(e, jaiA64MovzX(3, flags & 3u, 0));
    emitConst64(e, JIT_SCRATCH_A, (int64_t)(uintptr_t)leaf);
    noteScratchClobber(e);
    emit(e, jaiA64Blr(JIT_SCRATCH_A));
    emit(e, jaiA64SubsXImm(31, 0, 0));
    fx->slow[0] = (int)e->count;
    fx->cond[0] = JAI_A64_EQ;
    emit(e, jaiA64BCond(JAI_A64_EQ, 0));
    if (jitLeafInReg()) {
        emit(e, jaiA64MovX(valueXReg(e, vfirst), 0));
    } else {
        emit(e, jaiA64MovzX(JIT_SCRATCH_A, VAL_OBJ, 0));
        emit(e, jaiA64StrW(JIT_SCRATCH_A, 31, rat));
        emit(e, jaiA64StrX(0, 31, rat + 8));
    }
    fx->done = (int)e->count;
    emit(e, jaiA64B(0));
    fx->on = true;
}

bool emitGetSlice(Emit *e, const uint8_t *code, int *offp) {
    int off = *offp;
    do {
        unsigned flags = code[off + 1];
        unsigned nops  = ((flags & 1u) != 0) + ((flags & 2u) != 0) +
                         ((flags & 4u) != 0);
        unsigned nargs = 1u + nops;
        if (e->depth < nargs) return false;
        unsigned cidx = e->depth - nargs;
        Value cseen = e->stackSeen[cidx];
        unsigned cType;
        SlotKind sliceKind;
        if (e->stack[cidx] == SLOT_LIST) {
            cType = OBJ_LIST; sliceKind = SLOT_LIST;
        } else if (e->stack[cidx] == SLOT_OBJ && IS_STRING(cseen)) {
            cType = OBJ_STRING; sliceKind = SLOT_OBJ;
        } else if (e->stack[cidx] == SLOT_OBJ && IS_TUPLE(cseen)) {
            cType = OBJ_TUPLE; sliceKind = SLOT_OBJ;
        } else {
            e->whyNot = "slicing a container this tier does not model";
            return false;
        }

        emit(e, jaiA64LdrW(JIT_SCRATCH_A, pushReg(e) - nargs,
                           (unsigned)offsetof(Obj, type)));
        emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, cType));
        branchOnDeopt(e, JAI_A64_NE);

        LeafFix lfx;
        lfx.on = false;
        if (cType == OBJ_STRING && (flags & 4u) == 0 && jitSliceLeaf()) {
            emitSliceLeaf(e, flags, nargs, &lfx, (void *)&jaiStringSliceLeaf);
        } else if (cType == OBJ_LIST && (flags & 4u) == 0 &&
                   jitListSliceLeaf()) {
            emitSliceLeaf(e, flags, nargs, &lfx, (void *)&jaiListSliceLeaf);
        }
        leafSlowHere(e, &lfx);
        emit(e, jaiA64MovzX(JIT_SCRATCH_A, flags, 0));
        emit(e, jaiA64StrX(JIT_SCRATCH_A, 31,
                           e->descOffset +
                               (unsigned)offsetof(JitCallDesc, aux)));
        if (!emitDescriptorStatus(e, NULL_VAL, cidx, nargs,
                                  (void *)&jitGetSlice, false, -1)) {
            return false;
        }
        if (!jitLeafInReg()) leafDoneHere(e, &lfx);
        for (unsigned i = 0; i < nargs; i++) {
            unsigned r;
            if (!popValue(e, &r, NULL)) return false;
        }
        if (!pushValue3(e, sliceKind, 0, NULL, cseen, -1)) return false;
        emit(e, jaiA64LdrX(pushReg(e) - 1, 31,
                           e->descOffset +
                               (unsigned)offsetof(JitCallDesc, result) + 8));
        if (jitLeafInReg()) leafDoneHere(e, &lfx);
        off += 2;
        break;
    } while (0);
    *offp = off;
    return true;
}

#endif
