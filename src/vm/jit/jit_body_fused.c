// Fused local-arithmetic arms of the JIT opcode walk, for arm64.

#include "vm/jit/jit_arm64.h"
#include "vm/jit/jit_field_read.h"

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include "vm/jit/jit_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

bool emitAddLocals(Emit *e, const uint8_t *code, int *offp) {
    int off = *offp;
    do {
        unsigned a = jaiReadU16(code + off + 1);
        unsigned b = jaiReadU16(code + off + 3);
        if (!localInRange(e, a) || !localInRange(e, b)) {
            return subWhy(e, "a fused add of a local the model does not "
                          "cover");
        }
        SlotKind ka2 = e->localKind[a];
        if (ka2 != e->localKind[b]) {
            return subWhy(e, "a fused add of a %s and a %s",
                          slotKindName(ka2), slotKindName(e->localKind[b]));
        }
        if (ka2 == SLOT_OBJ && jitConcatLocals() && e->callsOut &&
            !e->inlining) {
            Value sa = seenLocal(e, a);
            Value sb = seenLocal(e, b);
            if (IS_STRING(sa) && IS_STRING(sb)) {
                if (a == 0 || b == 0) e->usesSlot0 = true;
                if (!pushLocalAsValue(e, a)) return false;
                if (!pushLocalAsValue(e, b)) return false;
                if (!emitStringConcat(e, sa)) return false;
                off += 5;
                break;
            }
        }
        if (ka2 != SLOT_INT && ka2 != SLOT_FLOAT) {
            return subWhy(e, "a fused add of two %ss", slotKindName(ka2));
        }
        if (a == 0 || b == 0) e->usesSlot0 = true;
        if (!pushValue(e, ka2, 0, NULL)) return false;
        if (ka2 == SLOT_FLOAT && !e->dynamicLocal[a] &&
            !e->dynamicLocal[b] && !e->fpOff) {
            unsigned idx = e->valueDepth - 1;
            unsigned da, db;
            if (e->slotFpReg[a] != 0) {
                da = e->slotFpReg[a];
            } else {
                localInFp(e, a, fpRegAt(e, idx));
                da = fpRegAt(e, idx);
            }
            if (e->slotFpReg[b] != 0) {
                db = e->slotFpReg[b];
            } else {
                localInFp(e, b, JIT_FP_BANK + JIT_MAX_SAVED);
                db = JIT_FP_BANK + JIT_MAX_SAVED;
            }
            emit(e, jaiA64FaddD(fpRegAt(e, idx), da, db));
            fpClaim(e, idx);
            off += 5;
            break;
        }
        {
            unsigned ra2 = localIn(e, a, JIT_SCRATCH_C);
            unsigned rb2 = localIn(e, b, JIT_SCRATCH_D);
            if (ka2 == SLOT_FLOAT) {
                emit(e, jaiA64FmovDX(JIT_FSCRATCH_A, ra2));
                emit(e, jaiA64FmovDX(JIT_FSCRATCH_B, rb2));
                emit(e, jaiA64FaddD(JIT_FSCRATCH_A, JIT_FSCRATCH_A,
                                    JIT_FSCRATCH_B));
                emit(e, jaiA64FmovXD(pushReg(e) - 1, JIT_FSCRATCH_A));
            } else {
                emit(e, jaiA64AddsX(pushReg(e) - 1, ra2, rb2));
                branchOnOverflow(e, 0u, JAI_A64_VS);
            }
        }
        off += 5;
        break;
    } while (0);
    *offp = off;
    return true;
}

bool emitAddBind(Emit *e, const uint8_t *code, int *offp) {
    int off = *offp;
    do {
        unsigned slot = jaiReadU16(code + off + 1);
        if (!localInRange(e, slot)) return false;
        if (slot == 0) e->usesSlot0 = true;
        if (!e->fpOff && e->depth >= 2 && !e->dynamicLocal[slot] &&
            e->stack[e->depth - 1] == SLOT_FLOAT &&
            e->stack[e->depth - 2] == SLOT_FLOAT) {
            if (!adoptLocalKind(e, slot, SLOT_FLOAT, 0, NULL)) {
                e->whyNot = kindClash(e, slot);
                return false;
            }
            unsigned ib = e->valueDepth - 1, ia = e->valueDepth - 2;
            unsigned db = fpOperandReread(e, ib), da = fpOperandReread(e, ia);
            unsigned rx; SlotKind kx;
            if (!popValueRaw(e, &rx, &kx)) return false;
            if (!popValueRaw(e, &rx, &kx)) return false;
            unsigned dd = fpBindDest(e, slot, fpRegAt(e, ia));
            emit(e, jaiA64FaddD(dd, da, db));
            localOutFp(e, slot, dd);
            off += 3;
            break;
        }
        {
            Value csample;
            if (concatOperands(e, &csample)) {
                if (!emitStringConcat(e, csample)) return false;
                if (!adoptLocalKindSeen(e, slot, SLOT_OBJ, 0, NULL,
                                        csample)) {
                    e->whyNot = kindClash(e, slot);
                    return false;
                }
                unsigned rc;
                if (!popValue(e, &rc, NULL)) return false;
                localOut(e, slot, rc);
                off += 3;
                break;
            }
        }
        unsigned rb, ra;
        SlotKind kb, ka;
        if (!popValue(e, &rb, &kb)) return false;
        if (!popValue(e, &ra, &ka)) return false;
        if (ka != kb) return false;
        if (!adoptLocalKind(e, slot, ka, 0, NULL)) {
            e->whyNot = kindClash(e, slot);
            return false;
        }
        unsigned rd = localDest(e, slot);
        if (ka == SLOT_FLOAT) {
            emit(e, jaiA64FmovDX(JIT_FSCRATCH_A, ra));
            emit(e, jaiA64FmovDX(JIT_FSCRATCH_B, rb));
            emit(e, jaiA64FaddD(JIT_FSCRATCH_A, JIT_FSCRATCH_A,
                                JIT_FSCRATCH_B));
            emit(e, jaiA64FmovXD(rd, JIT_FSCRATCH_A));
        } else if (ka == SLOT_INT) {
            rd = ovfDest(e, rd);
            emit(e, jaiA64AddsX(rd, ra, rb));
            branchOnOverflow(e, 0u, JAI_A64_VS);
        } else {
            e->whyNot = "add-bind of a kind that is neither int nor float";
            return false;
        }
        localOut(e, slot, rd);
        off += 3;
        break;
    } while (0);
    *offp = off;
    return true;
}

bool emitCmpLocalConstLt(Emit *e, const uint8_t *code, int *offp) {
    int off = *offp;
    do {
        unsigned slot = jaiReadU16(code + off + 1);
        int16_t  imm  = jaiReadI16(code + off + 3);
        if (!localInRange(e, slot)) return false;
        if (e->localKind[slot] != SLOT_INT) return false;
        if (slot == 0) e->usesSlot0 = true;

        if (imm >= -4095 && imm <= 4095) {
            emitCmpImm(e, localIn(e, slot, JIT_SCRATCH_C), imm);
        } else {
            emitConst64(e, JIT_SCRATCH_A, imm);
            emit(e, jaiA64SubsXReg(31, localIn(e, slot, JIT_SCRATCH_C),
                                   JIT_SCRATCH_A));
        }
        if (!pushValue(e, SLOT_BOOL, 0, NULL)) return false;
        emit(e, jaiA64CsetX(pushReg(e) - 1, JAI_A64_LT));
        off += 5;
        break;
    } while (0);
    *offp = off;
    return true;
}

static bool fusedShapeOn(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("JAITHON_JIT_FUSED_SHAPE");
        on = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return on != 0;
}

static void noteFusedIndexShape(Emit *e, unsigned slot, int32_t off) {
    if (!fusedShapeOn()) return;
    if (slot > UINT8_MAX || off < -4096 || off > 4096) return;
    unsigned at = e->valueDepth - 1;
    e->idxKnown |= 1u << at;
    e->idxBase[at] = (uint8_t)slot;
    e->idxOff[at]  = off;
}

bool emitAddIntConst(Emit *e, const ObjFunction *fn, const uint8_t *code,
                     int *offp) {
    int off = *offp;
    do {
        unsigned slot = jaiReadU16(code + off + 1);
        int16_t  imm  = jaiReadI16(code + off + 3);
        if (!localInRange(e, slot)) return false;
        if (e->localKind[slot] != SLOT_INT) return false;
        if (slot == 0) e->usesSlot0 = true;
        if (!pushValue(e, SLOT_INT, 0, NULL)) return false;
        noteFusedIndexShape(e, slot, imm);
        {
            unsigned dst = pushReg(e) - 1;
            unsigned cur = localIn(e, slot, JIT_SCRATCH_C);
            if (imm >= 0 && imm <= 4095) {
                emit(e, jaiA64AddsXImm(dst, cur, (unsigned)imm));
            } else if (imm < 0 && imm >= -4095) {
                emit(e, jaiA64SubsXImm(dst, cur, (unsigned)(-(int)imm)));
            } else {
                emitConst64(e, JIT_SCRATCH_A, imm);
                emit(e, jaiA64AddsX(dst, cur, JIT_SCRATCH_A));
            }
        }
        if (!jitSlotAddSafe(e, fn, (uint32_t)off, slot, imm)) {
            branchOnOverflow(e, 0u, JAI_A64_VS);
        }
        off += 5;
        break;
    } while (0);
    *offp = off;
    return true;
}

bool emitSubIntConst(Emit *e, const ObjFunction *fn, const uint8_t *code,
                     int *offp) {
    int off = *offp;
    do {
        unsigned slot = jaiReadU16(code + off + 1);
        int16_t  imm  = jaiReadI16(code + off + 3);
        if (!localInRange(e, slot)) return false;
        if (e->localKind[slot] != SLOT_INT) return false;
        if (slot == 0) e->usesSlot0 = true;
        if (!pushValue(e, SLOT_INT, 0, NULL)) return false;
        noteFusedIndexShape(e, slot, -(int32_t)imm);
        {
            unsigned dst = pushReg(e) - 1;
            unsigned cur = localIn(e, slot, JIT_SCRATCH_C);
            if (imm >= 0 && imm <= 4095) {
                emit(e, jaiA64SubsXImm(dst, cur, (unsigned)imm));
            } else if (imm < 0 && imm >= -4095) {
                emit(e, jaiA64AddsXImm(dst, cur, (unsigned)(-(int)imm)));
            } else {
                emitConst64(e, JIT_SCRATCH_A, imm);
                emit(e, jaiA64SubsXReg(dst, cur, JIT_SCRATCH_A));
            }
        }
        if (!jitSlotAddSafe(e, fn, (uint32_t)off, slot, -(int64_t)imm)) {
            branchOnOverflow(e, 1u, JAI_A64_VS);
        }
        off += 5;
        break;
    } while (0);
    *offp = off;
    return true;
}

bool emitMulIntConst(Emit *e, const uint8_t *code, int *offp) {
    int off = *offp;
    do {
        unsigned slot = jaiReadU16(code + off + 1);
        int16_t  imm  = jaiReadI16(code + off + 3);
        if (!localInRange(e, slot)) return false;
        if (e->localKind[slot] != SLOT_INT) return false;
        if (slot == 0) e->usesSlot0 = true;
        if (!pushValue(e, SLOT_INT, 0, NULL)) return false;
        unsigned dst = pushReg(e) - 1;
        unsigned cur = localIn(e, slot, JIT_SCRATCH_C);
        unsigned rt = ovfDest(e, dst);
        emitConst64(e, JIT_SCRATCH_D, imm);
        emit(e, jaiA64SmulhX(JIT_SCRATCH_A, cur, JIT_SCRATCH_D));
        emit(e, jaiA64MulX(rt, cur, JIT_SCRATCH_D));
        emit(e, jaiA64SubsXAsr(31, JIT_SCRATCH_A, rt, 63));
        branchOnOverflow(e, 2u, JAI_A64_NE);
        if (rt != dst) emit(e, jaiA64MovX(dst, rt));
        off += 5;
        break;
    } while (0);
    *offp = off;
    return true;
}

bool emitMulBind(Emit *e, const uint8_t *code, int *offp) {
    int off = *offp;
    do {
        unsigned slot = jaiReadU16(code + off + 1);
        if (!localInRange(e, slot)) return false;
        if (slot == 0) e->usesSlot0 = true;
        if (!e->fpOff && e->depth >= 2 && !e->dynamicLocal[slot] &&
            e->stack[e->depth - 1] == SLOT_FLOAT &&
            e->stack[e->depth - 2] == SLOT_FLOAT) {
            if (!adoptLocalKind(e, slot, SLOT_FLOAT, 0, NULL)) {
                e->whyNot = kindClash(e, slot);
                return false;
            }
            unsigned ib = e->valueDepth - 1, ia = e->valueDepth - 2;
            unsigned db = fpOperandReread(e, ib), da = fpOperandReread(e, ia);
            unsigned rx; SlotKind kx;
            if (!popValueRaw(e, &rx, &kx)) return false;
            if (!popValueRaw(e, &rx, &kx)) return false;
            unsigned dd = fpBindDest(e, slot, fpRegAt(e, ia));
            emit(e, jaiA64FmulD(dd, da, db));
            localOutFp(e, slot, dd);
            off += 3;
            break;
        }
        unsigned rb, ra;
        SlotKind kb, ka;
        if (!popValue(e, &rb, &kb)) return false;
        if (!popValue(e, &ra, &ka)) return false;
        if (ka != kb) return false;
        if (!adoptLocalKind(e, slot, ka, 0, NULL)) {
            e->whyNot = kindClash(e, slot);
            return false;
        }
        unsigned rd = localDest(e, slot);
        if (ka == SLOT_FLOAT) {
            emit(e, jaiA64FmovDX(JIT_FSCRATCH_A, ra));
            emit(e, jaiA64FmovDX(JIT_FSCRATCH_B, rb));
            emit(e, jaiA64FmulD(JIT_FSCRATCH_A, JIT_FSCRATCH_A,
                                JIT_FSCRATCH_B));
            emit(e, jaiA64FmovXD(rd, JIT_FSCRATCH_A));
        } else if (ka == SLOT_INT) {
            rd = ovfDest(e, rd);
            emit(e, jaiA64SmulhX(JIT_SCRATCH_A, ra, rb));
            emit(e, jaiA64MulX(rd, ra, rb));
            emit(e, jaiA64SubsXAsr(31, JIT_SCRATCH_A, rd, 63));
            branchOnOverflow(e, 2u, JAI_A64_NE);
        } else {
            return subWhy(e, "arithmetic on a %s", slotKindName(ka));
        }
        localOut(e, slot, rd);
        off += 3;
        break;
    } while (0);
    *offp = off;
    return true;
}

bool emitSubBind(Emit *e, const uint8_t *code, int *offp) {
    int off = *offp;
    do {
        unsigned slot = jaiReadU16(code + off + 1);
        if (!localInRange(e, slot)) return false;
        if (slot == 0) e->usesSlot0 = true;
        if (!e->fpOff && e->depth >= 2 && !e->dynamicLocal[slot] &&
            e->stack[e->depth - 1] == SLOT_FLOAT &&
            e->stack[e->depth - 2] == SLOT_FLOAT) {
            if (!adoptLocalKind(e, slot, SLOT_FLOAT, 0, NULL)) {
                e->whyNot = kindClash(e, slot);
                return false;
            }
            unsigned ib = e->valueDepth - 1, ia = e->valueDepth - 2;
            unsigned db = fpOperandReread(e, ib), da = fpOperandReread(e, ia);
            unsigned rx; SlotKind kx;
            if (!popValueRaw(e, &rx, &kx)) return false;
            if (!popValueRaw(e, &rx, &kx)) return false;
            unsigned dd = fpBindDest(e, slot, fpRegAt(e, ia));
            emit(e, jaiA64FsubD(dd, da, db));
            localOutFp(e, slot, dd);
            off += 3;
            break;
        }
        unsigned rb, ra;
        SlotKind kb, ka;
        if (!popValue(e, &rb, &kb)) return false;
        if (!popValue(e, &ra, &ka)) return false;
        if (ka != kb) return false;
        if (!adoptLocalKind(e, slot, ka, 0, NULL)) {
            e->whyNot = kindClash(e, slot);
            return false;
        }
        unsigned rd = localDest(e, slot);
        if (ka == SLOT_FLOAT) {
            emit(e, jaiA64FmovDX(JIT_FSCRATCH_A, ra));
            emit(e, jaiA64FmovDX(JIT_FSCRATCH_B, rb));
            emit(e, jaiA64FsubD(JIT_FSCRATCH_A, JIT_FSCRATCH_A,
                                JIT_FSCRATCH_B));
            emit(e, jaiA64FmovXD(rd, JIT_FSCRATCH_A));
        } else if (ka == SLOT_INT) {
            rd = ovfDest(e, rd);
            emit(e, jaiA64SubsXReg(rd, ra, rb));
            branchOnOverflow(e, 1u, JAI_A64_VS);
        } else {
            return subWhy(e, "arithmetic on a %s", slotKindName(ka));
        }
        localOut(e, slot, rd);
        off += 3;
        break;
    } while (0);
    *offp = off;
    return true;
}

bool emitIncLocal(Emit *e, const ObjFunction *fn, const uint8_t *code,
                  int *offp) {
    int off = *offp;
    do {
        unsigned slot = jaiReadU16(code + off + 1);
        int8_t   imm  = (int8_t)code[off + 3];
        if (!localInRange(e, slot)) return false;
        if (e->localKind[slot] != SLOT_INT) return false;
        if (slot == 0) e->usesSlot0 = true;
        {
            unsigned cur = localIn(e, slot, JIT_SCRATCH_C);
            unsigned dst = ovfDest(e, localDest(e, slot));
            if (imm >= 0) {
                emit(e, jaiA64AddsXImm(dst, cur, (unsigned)imm));
            } else {
                emit(e, jaiA64SubsXImm(dst, cur, (unsigned)(-(int)imm)));
            }
            if (!jitSlotAddSafe(e, fn, (uint32_t)off, slot, imm)) {
                branchOnOverflow(e, 0u, JAI_A64_VS);
            }
            localOut(e, slot, dst);
        }
        off += 4;
        break;
    } while (0);
    *offp = off;
    return true;
}

bool emitModIntConst(Emit *e, const uint8_t *code, int *offp) {
    int off = *offp;
    do {
        int16_t imm = jaiReadI16(code + off + 1);
        if (imm == 0 || imm == -1) return false;
        if (e->depth == 0 || e->stack[e->depth - 1] != SLOT_INT) return false;
        unsigned rx = pushReg(e) - 1;

        unsigned kshift;
        if (powerOfTwoShift(imm, &kshift)) {
            if (kshift == 0) emitConst64(e, rx, 0);
            else emit(e, jaiA64AndXOnes(rx, rx, kshift));
            off += 3;
            break;
        }

        emitConst64(e, JIT_SCRATCH_A, imm);
        emit(e, jaiA64SdivX(JIT_SCRATCH_B, rx, JIT_SCRATCH_A));
        emit(e, jaiA64MsubX(rx, JIT_SCRATCH_B, JIT_SCRATCH_A, rx));
        if (imm < 0 ||
            !emitColdFixup(e, rx, jaiA64AddX(rx, rx, JIT_SCRATCH_A))) {
            emitFloorFixup(e, rx, JIT_SCRATCH_A, true, imm,
                           jaiA64AddX(rx, rx, JIT_SCRATCH_A));
        }
        off += 3;
        break;
    } while (0);
    *offp = off;
    return true;
}

#endif
