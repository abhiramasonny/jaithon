// Arm64 JIT arms for arithmetic, bitwise, negation, power, modulus and unary opcodes.

#include "vm/jit/jit_arm64.h"
#include "vm/jit/jit_field_read.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include "vm/jit/jit_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

bool emitMul(Emit *e, ObjFunction *fn, const uint8_t *code, int *offp,
             int stop) {
    int off = *offp;
    do {
        unsigned rb, ra;
        SlotKind kb, ka;
        if (e->depth >= 2 && e->stack[e->depth - 1] == SLOT_FLOAT &&
            e->stack[e->depth - 2] == SLOT_FLOAT) {
            unsigned ib = e->valueDepth - 1, ia = e->valueDepth - 2;
            bool twoA = (e->fTwo & (1u << ia)) != 0;
            bool twoB = !twoA && (e->fTwo & (1u << ib)) != 0;
            unsigned db = 0, da = 0;
            if (twoA) {
                db = fpOperandReread(e, ib);
            } else if (twoB) {
                da = fpOperandReread(e, ia);
            } else {
                db = fpOperandReread(e, ib);
                da = fpOperandReread(e, ia);
            }
            if (!popValueRaw(e, &rb, &kb)) return false;
            if (!popValueRaw(e, &ra, &ka)) return false;
            if (!pushValue(e, SLOT_FLOAT, 0, NULL)) return false;
            unsigned dm = fpRegAt(e, ia);
            uint32_t bindOffM = 0;
            unsigned homeM = fpBindLookahead(e, code, off + 1, stop, fn,
                                             &bindOffM);
            if (homeM != 0) {
                fpReleaseHome(e, homeM);
                dm = homeM;
            }
            if (twoA) {
                emit(e, jaiA64FaddD(dm, db, db));
            } else if (twoB) {
                emit(e, jaiA64FaddD(dm, da, da));
            } else {
                emit(e, jaiA64FmulD(dm, da, db));
            }
            if (homeM != 0) {
                fpBorrowLocal(e, ia, homeM);
                e->homeEarly[e->homeEarlyCount++] = bindOffM;
            } else {
                fpClaim(e, ia);
            }
            off += 1;
            break;
        }
        if (!popValue(e, &rb, &kb)) return false;
        if (!popValue(e, &ra, &ka)) return false;
        if (ka != kb) return false;
        if (ka != SLOT_INT) return false;
        if (!pushValue(e, SLOT_INT, 0, NULL)) return false;
        unsigned rd = pushReg(e) - 1;
        unsigned rt = ovfDest(e, rd);
        emit(e, jaiA64SmulhX(JIT_SCRATCH_A, ra, rb));
        emit(e, jaiA64MulX(rt, ra, rb));
        emit(e, jaiA64SubsXAsr(31, JIT_SCRATCH_A, rt, 63));
        branchOnOverflow(e, 2u, JAI_A64_NE);
        if (rt != rd) emit(e, jaiA64MovX(rd, rt));
        off += 1;
        break;
    } while (0);
    *offp = off;
    return true;
}

bool emitBitOp(Emit *e, ObjFunction *fn, uint8_t op, int prevOff, int *offp)
{
    int off = *offp;
    do {
        unsigned rb, ra;
        SlotKind kb, ka;
        if (e->depth < 2) return false;
        if (e->stack[e->depth - 1] != SLOT_INT) return false;
        if (e->stack[e->depth - 2] != SLOT_INT) return false;

        int64_t kcount;
        bool kcountUsable =
            (op == OP_SHL || op == OP_SHR) &&
            literalIntOperand(fn, prevOff, off, &kcount) &&
            kcount >= 0 && kcount <= 63;

        if ((op == OP_SHL || op == OP_SHR) && !kcountUsable) {
            settleAll(e);
        }
        if (kcountUsable) e->kPend &= ~(1u << (e->valueDepth - 1));

        if ((op == OP_SHL || op == OP_SHR) && !kcountUsable) {
            unsigned rCount = pushReg(e) - 1;
            emit(e, jaiA64SubsXImm(31, rCount, 0));
            branchOnDeopt(e, JAI_A64_LT);
            emitConst64(e, JIT_SCRATCH_A, 64);
            emit(e, jaiA64SubsXReg(31, rCount, JIT_SCRATCH_A));
            branchOnDeopt(e, JAI_A64_GE);
        }

        if (!popValue(e, &rb, &kb)) return false;
        if (!popValue(e, &ra, &ka)) return false;
        if (!pushValue(e, SLOT_INT, 0, NULL)) return false;
        unsigned rd = pushReg(e) - 1;
        if (kcountUsable) {
            emit(e, op == OP_SHL ? jaiA64LslX(rd, ra, (unsigned)kcount)
                                 : jaiA64AsrX(rd, ra, (unsigned)kcount));
            off += 1;
            break;
        }
        emit(e, op == OP_BAND ? jaiA64AndX(rd, ra, rb)
              : op == OP_BOR  ? jaiA64OrrX(rd, ra, rb)
              : op == OP_BXOR ? jaiA64EorX(rd, ra, rb)
              : op == OP_SHL  ? jaiA64LslvX(rd, ra, rb)
                              : jaiA64AsrvX(rd, ra, rb));
        off += 1;
        break;
    } while (0);
    *offp = off;
    return true;
}

bool emitAddSubDiv(Emit *e, ObjFunction *fn, uint8_t op, const uint8_t *code,
                   int *offp, int stop) {
    int off = *offp;
    do {
        unsigned rb, ra;
        SlotKind kb, ka;
        if (op == OP_ADD) {
            Value csample;
            if (concatOperands(e, &csample)) {
                if (!emitStringConcat(e, csample)) return false;
                off += 1;
                break;
            }
        }
        if (e->depth >= 2 && e->stack[e->depth - 1] == SLOT_FLOAT &&
            e->stack[e->depth - 2] == SLOT_FLOAT) {
            unsigned ib = e->valueDepth - 1, ia = e->valueDepth - 2;
            if (op == OP_DIV && jitFdivGuard()) {
                settleAll(e);
                fpReleaseAll(e);
                emit(e, jaiA64FcmpDZero(fpOperand(e, ib)));
                branchOnDeopt(e, JAI_A64_EQ);
            }
            unsigned db = fpOperandReread(e, ib), da = fpOperandReread(e, ia);
            if (!popValueRaw(e, &rb, &kb)) return false;
            if (!popValueRaw(e, &ra, &ka)) return false;
            if (!pushValue(e, SLOT_FLOAT, 0, NULL)) return false;
            unsigned dd = fpRegAt(e, ia);
            uint32_t bindOff = 0;
            unsigned home = fpBindLookahead(e, code, off + 1, stop, fn,
                                            &bindOff);
            if (home != 0) {
                fpReleaseHome(e, home);
                dd = home;
            }
            emit(e, op == OP_ADD ? jaiA64FaddD(dd, da, db)
                 : op == OP_SUB  ? jaiA64FsubD(dd, da, db)
                                 : jaiA64FdivD(dd, da, db));
            if (home != 0) {
                fpBorrowLocal(e, ia, home);
                e->homeEarly[e->homeEarlyCount++] = bindOff;
            } else {
                fpClaim(e, ia);
            }
            off += 1;
            break;
        }
        int64_t kimm = 0;
        bool foldK = op != OP_DIV && e->depth >= 2 &&
                     e->stack[e->depth - 1] == SLOT_INT &&
                     e->stack[e->depth - 2] == SLOT_INT &&
                     pendingImm12(e, e->valueDepth - 1, &kimm);
        if (foldK) e->kPend &= ~(1u << (e->valueDepth - 1));

        bool    idxCarry     = false;
        uint8_t idxCarryBase = 0;
        int32_t idxCarryOff  = 0;
        bool provedNoOverflow = false;
        if (foldK && e->valueDepth >= 2 &&
            (e->idxKnown & (1u << (e->valueDepth - 2))) != 0 &&
            e->idxOff[e->valueDepth - 2] == 0) {
            provedNoOverflow = jitSlotAddSafe(
                e, fn, (uint32_t)off, e->idxBase[e->valueDepth - 2],
                op == OP_SUB ? -kimm : kimm);
        }
        if (foldK && e->valueDepth >= 2 &&
            (e->idxKnown & (1u << (e->valueDepth - 2))) != 0 &&
            kimm >= -4096 && kimm <= 4096) {
            unsigned at = e->valueDepth - 2;
            int64_t sum = (int64_t)e->idxOff[at] +
                          (op == OP_SUB ? -kimm : kimm);
            if (sum >= -4096 && sum <= 4096) {
                idxCarry     = true;
                idxCarryBase = e->idxBase[at];
                idxCarryOff  = (int32_t)sum;
            }
        }

        if (!popValue(e, &rb, &kb)) return false;
        if (!popValue(e, &ra, &ka)) return false;
        if (ka != kb) return false;

        if (ka != SLOT_INT || op == OP_DIV) return false;
        if (!pushValue(e, SLOT_INT, 0, NULL)) return false;
        if (idxCarry) {
            unsigned at = e->valueDepth - 1;
            e->idxKnown |= 1u << at;
            e->idxBase[at] = idxCarryBase;
            e->idxOff[at]  = idxCarryOff;
        }
        unsigned rd = pushReg(e) - 1;
        unsigned rt = ovfDest(e, rd);
        if (foldK) emitAddSubImm(e, rt, ra, kimm, op == OP_SUB);
        else emit(e, op == OP_ADD ? jaiA64AddsX(rt, ra, rb)
                                  : jaiA64SubsXReg(rt, ra, rb));
        if (!provedNoOverflow) {
            branchOnOverflow(e, op == OP_ADD ? 0u : 1u, JAI_A64_VS);
        }
        if (rt != rd) emit(e, jaiA64MovX(rd, rt));
        off += 1;
        break;
    } while (0);
    *offp = off;
    return true;
}

bool emitNegate(Emit *e, int *offp) {
    int off = *offp;
    do {
        if (!jitNegate()) {
            return subWhy(e, "the negate arm is switched off");
        }
        if (e->depth < 1) return subWhy(e, "nothing to negate");
        SlotKind nk = e->stack[e->depth - 1];
        if (nk == SLOT_INT) {
            unsigned nr = pushReg(e) - 1;
            emit(e, jaiA64SubsX(JIT_SCRATCH_A, JAI_A64_XZR, nr));
            branchOnDeoptInstStart(e, JAI_A64_VS);
            emit(e, jaiA64MovX(nr, JIT_SCRATCH_A));
            off += 1;
            break;
        }
        if (nk == SLOT_FLOAT) {
            unsigned nd = fpOperand(e, e->valueDepth - 1);
            unsigned drop;
            if (!popValueRaw(e, &drop, NULL)) return false;
            if (!pushValue(e, SLOT_FLOAT, 0, NULL)) return false;
            unsigned nidx = e->valueDepth - 1;
            emit(e, jaiA64FnegD(fpRegAt(e, nidx), nd));
            fpClaim(e, nidx);
            off += 1;
            break;
        }
        return subWhy(e, "negating a %s", slotKindName(nk));
    } while (0);
    *offp = off;
    return true;
}

static bool emitPowCall(Emit *e) {
    unsigned ia = e->valueDepth - 2, ib = e->valueDepth - 1;
    if (e->inlining || !leafRegOk(valueXReg(e, ia)) ||
        !leafRegOk(valueXReg(e, ib))) {
        e->whyNot = "an exponent other than 0.5 outside the saved registers";
        return false;
    }
    fpSyncAll(e);
    settleAll(e);
    emit(e, jaiA64FmovDX(0, valueXReg(e, ia)));
    emit(e, jaiA64FmovDX(1, valueXReg(e, ib)));
    emitConst64(e, JIT_SCRATCH_A, (int64_t)(uintptr_t)&pow);
    noteScratchClobber(e);
    emit(e, jaiA64Blr(JIT_SCRATCH_A));
    unsigned dp1, dp2;
    if (!popValueRaw(e, &dp1, NULL)) return false;
    if (!popValueRaw(e, &dp2, NULL)) return false;
    if (!pushValue(e, SLOT_FLOAT, 0, NULL)) return false;
    emit(e, jaiA64FmovXD(pushReg(e) - 1, 0));
    return true;
}

bool emitPow(Emit *e, int *offp) {
    int off = *offp;
    do {
        if (e->depth < 2) return false;
        if (e->stack[e->depth - 1] != SLOT_FLOAT) return false;
        if (e->stack[e->depth - 2] != SLOT_FLOAT) return false;
        Value expv = e->stackSeen[e->depth - 1];
        if (!IS_FLOAT(expv) || AS_FLOAT(expv) != 0.5) {
            if (!emitPowCall(e)) return false;
            off += 1;
            break;
        }
        unsigned ia = e->valueDepth - 2;
        unsigned da = fpOperand(e, ia);
        emit(e, jaiA64FmovXD(JIT_SCRATCH_A, da));
        emit(e, jaiA64LsrX(JIT_SCRATCH_A, JIT_SCRATCH_A, 63));
        emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, 0));
        branchOnDeopt(e, JAI_A64_NE);

        unsigned dp1, dp2;
        if (!popValueRaw(e, &dp1, NULL)) return false;
        if (!popValueRaw(e, &dp2, NULL)) return false;
        if (!pushValue(e, SLOT_FLOAT, 0, NULL)) return false;
        {
            unsigned idx = e->valueDepth - 1;
            emit(e, jaiA64FsqrtD(fpRegAt(e, idx), da));
            fpClaim(e, idx);
        }
        off += 1;
        break;
    } while (0);
    *offp = off;
    return true;
}

bool emitMod(Emit *e, ObjFunction *fn, int prevOff, int *offp) {
    int off = *offp;
    do {
        if (e->depth < 2) return false;
        if (e->stack[e->depth - 1] != SLOT_INT) return false;
        if (e->stack[e->depth - 2] != SLOT_INT) return false;
        unsigned ry = pushReg(e) - 1, rx = valueXReg(e, e->valueDepth - 2);

        int64_t kmod = 0;
        bool kmodKnown = literalIntOperand(fn, prevOff, off, &kmod) &&
                         kmod != 0 && kmod != -1;
        unsigned mshift;
        if (kmodKnown && powerOfTwoShift(kmod, &mshift)) {
            unsigned q1, q2;
            if (!popValue(e, &q1, NULL)) return false;
            if (!popValue(e, &q2, NULL)) return false;
            if (!pushValue(e, SLOT_INT, 0, NULL)) return false;
            unsigned rd = pushReg(e) - 1;
            if (mshift == 0) emitConst64(e, rd, 0);
            else emit(e, jaiA64AndXOnes(rd, rx, mshift));
            off += 1;
            break;
        }

        if (!kmodKnown) {
            emit(e, jaiA64SubsXImm(31, ry, 0));
            branchOnDeopt(e, JAI_A64_EQ);
            emit(e, jaiA64AddXImm(JIT_SCRATCH_A, ry, 1));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, 0));
            branchOnDeopt(e, JAI_A64_EQ);
        }

        emit(e, jaiA64SdivX(JIT_SCRATCH_B, rx, ry));
        emit(e, jaiA64MsubX(rx, JIT_SCRATCH_B, ry, rx));
        if (!kmodKnown || kmod < 0 ||
            !emitColdFixup(e, rx, jaiA64AddX(rx, rx, ry))) {
            emitFloorFixup(e, rx, ry, kmodKnown, kmod,
                           jaiA64AddX(rx, rx, ry));
        }

        unsigned dm1, dm2;
        if (!popValue(e, &dm1, NULL)) return false;
        if (!popValue(e, &dm2, NULL)) return false;
        if (!pushValue(e, SLOT_INT, 0, NULL)) return false;
        off += 1;
        break;
    } while (0);
    *offp = off;
    return true;
}

bool emitFloorDiv(Emit *e, ObjFunction *fn, int prevOff, int *offp) {
    int off = *offp;
    do {
        unsigned rb, ra;
        SlotKind kb, ka;
        if (e->depth < 2) return false;
        ka = e->stack[e->depth - 2]; kb = e->stack[e->depth - 1];
        if (ka != SLOT_INT || kb != SLOT_INT) return false;

        int64_t kdiv = 0;
        bool kdivKnown = literalIntOperand(fn, prevOff, off, &kdiv) &&
                         kdiv != 0 && kdiv != -1;
        unsigned dshift;
        if (kdivKnown && powerOfTwoShift(kdiv, &dshift)) {
            unsigned p1, p2;
            if (!popValueRaw(e, &p1, NULL)) return false;
            if (!popValue(e, &p2, NULL)) return false;
            if (!pushValue(e, SLOT_INT, 0, NULL)) return false;
            emit(e, jaiA64AsrX(pushReg(e) - 1, p2, dshift));
            off += 1;
            break;
        }
        settleAll(e);
        rb = pushReg(e) - 1; ra = valueXReg(e, e->valueDepth - 2);

        if (!kdivKnown) {
            emit(e, jaiA64SubsXImm(31, rb, 0));
            branchOnDeopt(e, JAI_A64_EQ);
            emit(e, jaiA64AddXImm(JIT_SCRATCH_A, rb, 1));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, 0));
            branchOnDeopt(e, JAI_A64_EQ);
        }

        unsigned d1, d2;
        if (!popValue(e, &d1, NULL)) return false;
        if (!popValue(e, &d2, NULL)) return false;
        if (!pushValue(e, SLOT_INT, 0, NULL)) return false;
        unsigned rq = pushReg(e) - 1;

        emit(e, jaiA64MovX(JIT_SCRATCH_C, ra));

        emit(e, jaiA64SdivX(rq, JIT_SCRATCH_C, rb));
        emit(e, jaiA64MsubX(JIT_SCRATCH_A, rq, rb, JIT_SCRATCH_C));
        if (!kdivKnown || kdiv < 0 ||
            !emitColdFixup(e, JIT_SCRATCH_A, jaiA64SubXImm(rq, rq, 1))) {
            emitFloorFixup(e, JIT_SCRATCH_A, rb, kdivKnown, kdiv,
                           jaiA64SubXImm(rq, rq, 1));
        }
        off += 1;
        break;
    } while (0);
    *offp = off;
    return true;
}

JitArmResult emitNot(Emit *e, int *offp) {
    int off = *offp;
    do {
        if (!jitNegate() || e->depth < 1 ||
            e->stack[e->depth - 1] != SLOT_BOOL) {
            goto unarmedOpcode;
        }
        {
            unsigned nr = pushReg(e) - 1;
            emitConst64(e, JIT_SCRATCH_A, 1);
            emit(e, jaiA64EorX(nr, nr, JIT_SCRATCH_A));
        }
        off += 1;
        break;
    } while (0);
    *offp = off;
    return JIT_ARM_OK;
unarmedOpcode:
    *offp = off;
    return JIT_ARM_UNARMED;
}

JitArmResult emitBitNot(Emit *e, int *offp) {
    int off = *offp;
    do {
        if (!jitNegate() || e->depth < 1 ||
            e->stack[e->depth - 1] != SLOT_INT) {
            goto unarmedOpcode;
        }
        {
            unsigned nr = pushReg(e) - 1;
            emitConst64(e, JIT_SCRATCH_A, -1);
            emit(e, jaiA64EorX(nr, nr, JIT_SCRATCH_A));
        }
        off += 1;
        break;
    } while (0);
    *offp = off;
    return JIT_ARM_OK;
unarmedOpcode:
    *offp = off;
    return JIT_ARM_UNARMED;
}

JitArmResult emitUnaryPlus(Emit *e, int *offp) {
    int off = *offp;
    do {
        if (!jitNegate() || e->depth < 1 ||
            (e->stack[e->depth - 1] != SLOT_INT &&
             e->stack[e->depth - 1] != SLOT_FLOAT)) {
            goto unarmedOpcode;
        }
        off += 1;
        break;
    } while (0);
    *offp = off;
    return JIT_ARM_OK;
unarmedOpcode:
    *offp = off;
    return JIT_ARM_UNARMED;
}

JitArmResult emitWrapArith(Emit *e, uint8_t op, int *offp) {
    int off = *offp;
    do {
        if (!jitWrapArith() || e->depth < 2 ||
            e->stack[e->depth - 1] != SLOT_INT ||
            e->stack[e->depth - 2] != SLOT_INT) {
            goto unarmedOpcode;
        }
        {
            unsigned rbw, raw;
            SlotKind kbw, kaw;
            if (!popValue(e, &rbw, &kbw)) { *offp = off; return JIT_ARM_REFUSED; }
            if (!popValue(e, &raw, &kaw)) { *offp = off; return JIT_ARM_REFUSED; }
            if (!pushValue(e, SLOT_INT, 0, NULL)) { *offp = off; return JIT_ARM_REFUSED; }
            unsigned rdw = pushReg(e) - 1;
            emit(e, op == OP_ADD_WRAP ? jaiA64AddX(rdw, raw, rbw)
                 : op == OP_SUB_WRAP  ? jaiA64SubX(rdw, raw, rbw)
                                      : jaiA64MulX(rdw, raw, rbw));
        }
        off += 1;
        break;
    } while (0);
    *offp = off;
    return JIT_ARM_OK;
unarmedOpcode:
    *offp = off;
    return JIT_ARM_UNARMED;
}

#endif
