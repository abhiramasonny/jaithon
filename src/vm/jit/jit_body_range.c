// jit_body_range.c -- the range arms of the opcode walk: building a range,
// iterating one, and binding its loop variable.

#include "vm/jit/jit_arm64.h"
#include "vm/jit/jit_field_read.h"

#include <stddef.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdlib.h>
#include "vm/jit/jit_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

bool emitIterRange(Emit *e, const uint8_t *code, int *offp) {
    int off = *offp;
    do {
        bool     inclusive = code[off + 1] != 0;
        unsigned curSlot   = jaiReadU16(code + off + 2);
        unsigned endSlot   = jaiReadU16(code + off + 4);
        if (e->depth < 2) return false;
        if (e->stack[e->depth - 1] != SLOT_INT) return false;
        if (e->stack[e->depth - 2] != SLOT_INT) return false;
        if (!localInRange(e, curSlot) || !localInRange(e, endSlot)) {
            return false;
        }
        if (!adoptLocalKind(e, curSlot, SLOT_INT, 0, NULL)) return false;
        if (!adoptLocalKind(e, endSlot, SLOT_INT, 0, NULL)) return false;
        if (curSlot == 0 || endSlot == 0) e->usesSlot0 = true;

        unsigned rHi, rLo;
        if (!popValue(e, &rHi, NULL)) return false;
        if (!popValue(e, &rLo, NULL)) return false;
        if (inclusive) {
            emit(e, jaiA64AddXImm(JIT_SCRATCH_A, rHi, 1));
        } else {
            emit(e, jaiA64MovX(JIT_SCRATCH_A, rHi));
        }
        emit(e, jaiA64SubsXReg(31, rHi, rLo));
        emit(e, jaiA64CselX(JIT_SCRATCH_B, rLo, JIT_SCRATCH_A, JAI_A64_LT));
        localOut(e, endSlot, JIT_SCRATCH_B);
        localOut(e, curSlot, rLo);
        off += 6;
        break;
    } while (0);
    *offp = off;
    return true;
}

bool emitForRangeBind(Emit *e, const uint8_t *code, int *offp) {
    int off = *offp;
    do {
        int16_t  jump    = jaiReadI16(code + off + 1);
        unsigned slot    = jaiReadU16(code + off + 3);
        unsigned curSlot = jaiReadU16(code + off + 5);
        unsigned endSlot = jaiReadU16(code + off + 7);
        if (!localInRange(e, slot)) return false;
        if (!localInRange(e, curSlot) || !localInRange(e, endSlot)) {
            return false;
        }
        if (e->localKind[curSlot] != SLOT_INT ||
            e->localKind[endSlot] != SLOT_INT) {
            return false;
        }
        if (!adoptLocalKind(e, slot, SLOT_INT, 0, NULL)) {
            return subWhy(e, "loop variable in local %u has kind %s, "
                             "not int", slot,
                          slotKindName(e->localKind[slot]));
        }
        if (slot == 0) e->usesSlot0 = true;

        unsigned rCur = localIn(e, curSlot, JIT_SCRATCH_A);
        unsigned rEnd = localIn(e, endSlot, JIT_SCRATCH_B);
        emit(e, jaiA64SubsXReg(31, rCur, rEnd));
        branchTo(e, (uint32_t)((int32_t)(off + 9) + jump), true,
                 JAI_A64_EQ);
        localOut(e, slot, rCur);
        {
            unsigned dst = localDest(e, curSlot);
            emit(e, jaiA64AddXImm(dst, rCur, 1));
            localOut(e, curSlot, dst);
        }
        off += 9;
        break;
    } while (0);
    *offp = off;
    return true;
}

bool emitBuildRange(Emit *e, const uint8_t *code, int *offp, int count) {
    int off = *offp;
    do {
        if (e->depth < 2) return false;
        if (e->stack[e->depth - 1] != SLOT_INT) return false;
        if (e->stack[e->depth - 2] != SLOT_INT) return false;
        if (off + 2 >= count || code[off + 2] != OP_GET_ITER) {
            e->whyNot = "a range that is not immediately iterated";
            return false;
        }
        e->rangeInclusive = code[off + 1] != 0;
        e->pendingRange = true;
        e->rangeBuildIp = (uint32_t)off;
        {
            unsigned lo = e->valueDepth - 2;
            e->rangeStartKnown = (e->kKnown & (1u << lo)) != 0;
            e->rangeStartVal   = e->rangeStartKnown ? e->kKnownVal[lo] : 0;
        }
        off += 2;
        break;
    } while (0);
    *offp = off;
    return true;
}

#endif
