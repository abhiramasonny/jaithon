// The comparison and membership arms of the JIT opcode walk.

#include "vm/jit/jit_arm64.h"
#include "vm/jit/jit_field_read.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "vm/bytecode/verify.h"
#include "vm/jit/jit_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

static bool maybeObjEquality(uint8_t op, SlotKind ka, SlotKind kb) {
    if (op != OP_EQ && op != OP_NE) return false;
    if (ka != SLOT_MAYBE_OBJ && kb != SLOT_MAYBE_OBJ) return false;
    return (ka == SLOT_OBJ || ka == SLOT_MAYBE_OBJ) &&
           (kb == SLOT_OBJ || kb == SLOT_MAYBE_OBJ);
}

static bool instanceSide(const Emit *e, unsigned idx) {
    SlotKind k = e->stack[idx];
    return (k == SLOT_INST || k == SLOT_MAYBE_INST) && !e->stackNullLit[idx];
}

static bool instanceOperands(const Emit *e) {
    return instanceSide(e, e->depth - 2) || instanceSide(e, e->depth - 1);
}

static void guardNoEqMethod(Emit *e, unsigned idx) {
    unsigned r = valueXReg(e, valueIndexOf(e, idx));
    unsigned skips[2];
    unsigned nskip = 0;
    if (e->stack[idx] == SLOT_MAYBE_INST) {
        emit(e, jaiA64SubsXImm(31, r, 0));
        skips[nskip++] = e->count;
        emit(e, jaiA64BCond(JAI_A64_EQ, 0));
    }
    emit(e, jaiA64LdrX(JIT_SCRATCH_A, r, (unsigned)offsetof(ObjInstance, klass)));
    emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, 0));
    skips[nskip++] = e->count;
    emit(e, jaiA64BCond(JAI_A64_EQ, 0));
    emit(e, jaiA64LdrW(JIT_SCRATCH_A, JIT_SCRATCH_A,
                       (unsigned)offsetof(ObjClass, dunderEq)));
    emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, VAL_NULL));
    branchOnDeopt(e, JAI_A64_NE);
    if (e->failed || e->count > JIT_MAX_INSTS) {
        e->failed = true;
        return;
    }
    for (unsigned i = 0; i < nskip; i++) {
        e->code[skips[i]] =
            jaiA64BCond(JAI_A64_EQ, (int32_t)(e->count - skips[i]));
    }
}

static bool instanceCompareCalls(Emit *e, uint8_t op) {
    if (isOrdering(op)) return true;
    bool unknown = false;
    for (unsigned idx = e->depth - 2; idx < e->depth; idx++) {
        if (!instanceSide(e, idx)) continue;
        const ObjClass *klass = e->stackClass[idx];
        if (klass == NULL) unknown = true;
        else if (!IS_NULL(klass->dunderEq)) return true;
    }
    if (!unknown) return false;
    fpReleaseAll(e);
    settleAll(e);
    for (unsigned idx = e->depth - 2; idx < e->depth; idx++) {
        if (instanceSide(e, idx) && e->stackClass[idx] == NULL) {
            guardNoEqMethod(e, idx);
        }
    }
    return false;
}

static bool emitInstanceCompareCall(Emit *e, uint8_t op) {
    if (!e->callsOut || e->inlining) {
        return subWhy(e, "a compare that calls `%s` where the region may not "
                         "call out", isOrdering(op) ? "__lt__" : "__eq__");
    }
    fpReleaseAll(e);
    fpSyncAll(e);
    settleAll(e);
    void *helper = (void *)&jitValuesEqual;
    if (isOrdering(op)) {
        emitConst64(e, JIT_SCRATCH_A, (int64_t)op);
        emit(e, jaiA64StrX(JIT_SCRATCH_A, 31,
                           e->descOffset +
                               (unsigned)offsetof(JitCallDesc, aux)));
        helper = (void *)&jitCompareOrder;
    }
    if (!emitDescriptor(e, NULL_VAL, e->depth - 2, 2, helper)) return false;
    emit(e, jaiA64LdrByte(JIT_SCRATCH_A, 31,
                          e->descOffset +
                              (unsigned)offsetof(JitCallDesc, result) + 8));
    emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, 1));
    e->wroteHeap = true;
    return true;
}

bool emitCompare(Emit *e, uint8_t op, int *offp) {
    int off = *offp;
    do {
        if (e->depth < 2) return subWhy(e, "a compare with nothing under it");
        SlotKind ka = e->stack[e->depth - 2], kb = e->stack[e->depth - 1];
        bool maybeObjEq = maybeObjEquality(op, ka, kb);
        if (ka != kb && !maybeObjEq) {
            bool mixable =
                (ka == SLOT_INST && kb == SLOT_MAYBE_INST) ||
                (ka == SLOT_MAYBE_INST && kb == SLOT_INST) ||
                nullLiteralPair(e, op, ka, kb);
            if (!mixable) {
                return subWhy(e, "a compare of a %s with a %s",
                              slotKindName(ka), slotKindName(kb));
            }
            ka = kb = SLOT_MAYBE_INST;
        }
        if (!holdsRegister(ka)) {
            return subWhy(e, "a compare of two %ss, which hold no register",
                          slotKindName(ka));
        }
        int64_t kcmp = 0;
        bool foldCmp = ka == SLOT_INT &&
                       pendingImm12(e, e->valueDepth - 1, &kcmp);
        unsigned cond;
        switch (op) {
        case OP_EQ: cond = JAI_A64_EQ; break;
        case OP_NE: cond = JAI_A64_NE; break;
        case OP_LT: cond = ka == SLOT_FLOAT ? JAI_A64_MI : JAI_A64_LT; break;
        case OP_LE: cond = ka == SLOT_FLOAT ? JAI_A64_LS : JAI_A64_LE; break;
        case OP_GT: cond = JAI_A64_GT; break;
        default:    cond = ka == SLOT_FLOAT ? JAI_A64_GE : JAI_A64_GE; break;
        }
        bool instCall = instanceOperands(e) && instanceCompareCalls(e, op);
        if (e->failed) return false;
        if (instCall) {
            if (!emitInstanceCompareCall(e, op)) return false;
            cond = op == OP_NE ? JAI_A64_NE : JAI_A64_EQ;
        } else if (ka == SLOT_FLOAT) {
            fpReleaseAll(e);
            unsigned db = fpOperand(e, e->valueDepth - 1);
            unsigned da = fpOperand(e, e->valueDepth - 2);
            settleAll(e);
            emit(e, jaiA64FcmpD(da, db));
            nanToDeopt(e);
        } else if (!maybeObjEq &&
                   (ka == SLOT_INT || ka == SLOT_MAYBE_INST ||
                    ka == SLOT_BOOL || ka == SLOT_INST)) {
            unsigned ra = xHeldIn(e, e->valueDepth - 2);
            if (foldCmp) {
                e->kPend &= ~(1u << (e->valueDepth - 1));
                emitCmpImm(e, ra, kcmp);
            } else {
                emit(e, jaiA64SubsXReg(31, ra,
                                       xHeldIn(e, e->valueDepth - 1)));
            }
        } else if ((op == OP_EQ || op == OP_NE) && ka == SLOT_OBJ &&
                   (e->stackUnit[e->depth - 2] ||
                    e->stackUnit[e->depth - 1])) {
            unsigned rb = xHeldIn(e, e->valueDepth - 1);
            unsigned ra = xHeldIn(e, e->valueDepth - 2);
            emit(e, jaiA64SubsXReg(31, ra, rb));
        } else if ((op == OP_EQ || op == OP_NE) && ka == SLOT_OBJ &&
                   IS_STRING(e->stackSeen[e->depth - 2]) &&
                   IS_STRING(e->stackSeen[e->depth - 1]) &&
                   !preferLeafEquality(e, e->depth - 2, e->depth - 1)) {
            settleAll(e);
            unsigned rb = valueXReg(e, e->valueDepth - 1);
            unsigned ra = valueXReg(e, e->valueDepth - 2);
            for (unsigned side = 0; side < 2; side++) {
                unsigned r = side == 0 ? ra : rb;
                unsigned at = e->depth - (side == 0 ? 2u : 1u);
                if (e->stackAscii[at]) continue;
                noteSlotStrEq(e, e->stackLocal[at]);
                if (strFactInterned(e, e->stackLocal[at])) continue;
                emit(e, jaiA64LdrW(JIT_SCRATCH_A, r,
                                   (unsigned)offsetof(Obj, type)));
                emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, OBJ_STRING));
                branchOnDeopt(e, JAI_A64_NE);
                emit(e, jaiA64LdrByte(JIT_SCRATCH_A, r,
                                      (unsigned)offsetof(Obj, subFlag)));
                emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, 0));
                branchOnDeopt(e, JAI_A64_EQ);
            }
            emit(e, jaiA64SubsXReg(31, ra, rb));
        } else if (isOrdering(op) && ka == SLOT_OBJ &&
                   oneBytePair(e, e->depth - 2, e->depth - 1)) {
            settleAll(e);
            unsigned rb = valueXReg(e, e->valueDepth - 1);
            unsigned ra = valueXReg(e, e->valueDepth - 2);
            emitOneByteString(e, e->depth - 2, ra, JIT_SCRATCH_C);
            emitOneByteString(e, e->depth - 1, rb, JIT_SCRATCH_D);
            emit(e, jaiA64SubsXReg(31, JIT_SCRATCH_C, JIT_SCRATCH_D));
        } else if (jitStrCmpOn() && ka == SLOT_OBJ && !e->inlining &&
                   stringOperand(e, e->depth - 2) &&
                   stringOperand(e, e->depth - 1)) {
            emitStringOrder(e);
        } else if ((op == OP_EQ || op == OP_NE) &&
                   (ka == SLOT_OBJ || maybeObjEq) &&
                   jitObjEquality() && e->callsOut && !e->inlining) {
            settleAll(e);
            if (!emitDescriptor(e, NULL_VAL, e->depth - 2, 2,
                                (void *)&jitValuesEqual)) {
                return false;
            }
            emit(e, jaiA64LdrByte(JIT_SCRATCH_A, 31,
                                  e->descOffset +
                                      (unsigned)offsetof(JitCallDesc,
                                                         result) + 8));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, 1));
            e->wroteHeap = true;
        } else {
            return subWhy(e, "a comparison of %s with %s",
                          slotKindName(e->stack[e->depth - 2]),
                          slotKindName(e->stack[e->depth - 1]));
        }
        unsigned dropA, dropB;
        if (!popValueRaw(e, &dropB, NULL)) return false;
        if (!popValueRaw(e, &dropA, NULL)) return false;
        if (!pushValue(e, SLOT_BOOL, 0, NULL)) return false;
        emit(e, jaiA64CsetX(pushReg(e) - 1, cond));
        off += 1;
        break;
    } while (0);
    *offp = off;
    return true;
}

static bool identityKind(SlotKind k) {
    return k == SLOT_INST || k == SLOT_MAYBE_INST || k == SLOT_LIST;
}

static bool emitIdentityTest(Emit *e, uint8_t op) {
    SlotKind tk = e->stack[e->depth - 1], sk = e->stack[e->depth - 2];
    if (!identityKind(tk) || e->stackNullLit[e->depth - 1]) return false;
    if (!identityKind(sk) && sk != SLOT_OBJ && sk != SLOT_MAYBE_OBJ) {
        return false;
    }
    unsigned rt = xHeldIn(e, e->valueDepth - 1);
    unsigned rs = xHeldIn(e, e->valueDepth - 2);
    emit(e, jaiA64SubsXReg(31, rs, rt));
    unsigned dropTarget, dropSubject;
    if (!popValueRaw(e, &dropTarget, NULL)) return false;
    if (!popValueRaw(e, &dropSubject, NULL)) return false;
    if (!pushValue(e, SLOT_BOOL, 0, NULL)) return false;
    emit(e, jaiA64CsetX(pushReg(e) - 1, op == OP_IS ? JAI_A64_EQ : JAI_A64_NE));
    return true;
}

bool emitIsTest(Emit *e, uint8_t op, int *offp) {
    int off = *offp;
    do {
        if (e->depth < 2) return false;
        if (emitIdentityTest(e, op)) {
            off += 1;
            break;
        }
        if (e->stack[e->depth - 1] != SLOT_NULL &&
            !(e->stack[e->depth - 1] == SLOT_MAYBE_INST &&
              e->stackNullLit[e->depth - 1])) {
            e->whyNot = "an `is` against something other than null";
            return false;
        }
        SlotKind sk = e->stack[e->depth - 2];
        bool wantNull = (op == OP_IS);
        unsigned dropNull, dropSubject;

        if (sk == SLOT_MAYBE_INST || sk == SLOT_MAYBE_OBJ) {
            unsigned rs = xHeldIn(e, e->valueDepth - 2);
            emit(e, jaiA64SubsXImm(31, rs, 0));
            if (!popValueRaw(e, &dropNull, NULL)) return false;
            if (!popValueRaw(e, &dropSubject, NULL)) return false;
            if (!pushValue(e, SLOT_BOOL, 0, NULL)) return false;
            emit(e, jaiA64CsetX(pushReg(e) - 1,
                                wantNull ? JAI_A64_EQ : JAI_A64_NE));
        } else if (sk == SLOT_INT || sk == SLOT_FLOAT || sk == SLOT_BOOL ||
                   sk == SLOT_INST || sk == SLOT_LIST || sk == SLOT_OBJ) {
            if (!popValueRaw(e, &dropNull, NULL)) return false;
            if (!popValueRaw(e, &dropSubject, NULL)) return false;
            if (!pushValue(e, SLOT_BOOL, 0, NULL)) return false;
            emit(e, jaiA64MovzX(pushReg(e) - 1, wantNull ? 0u : 1u, 0));
        } else if (sk == SLOT_NULL) {
            if (!popValueRaw(e, &dropNull, NULL)) return false;
            if (!popValueRaw(e, &dropSubject, NULL)) return false;
            if (!pushValue(e, SLOT_BOOL, 0, NULL)) return false;
            emit(e, jaiA64MovzX(pushReg(e) - 1, wantNull ? 1u : 0u, 0));
        } else {
            e->whyNot = "an `is null` on a kind with no null representation";
            return false;
        }
        off += 1;
        break;
    } while (0);
    *offp = off;
    return true;
}

bool emitJumpIfCmpFalse(Emit *e, const uint8_t *code, int *offp) {
    int off = *offp;
    do {
        uint8_t  cmp  = code[off + 1];
        int16_t  jump = jaiReadI16(code + off + 2);
        if (e->depth < 2) return subWhy(e, "a compare with nothing under it");
        SlotKind ka = e->stack[e->depth - 2], kb = e->stack[e->depth - 1];
        bool maybeObjEq = maybeObjEquality(cmp, ka, kb);
        if (ka != kb && !maybeObjEq) {
            bool mixable =
                (ka == SLOT_INST && kb == SLOT_MAYBE_INST) ||
                (ka == SLOT_MAYBE_INST && kb == SLOT_INST) ||
                nullLiteralPair(e, cmp, ka, kb);
            if (!mixable) {
                return subWhy(e, "a compare of a %s with a %s",
                              slotKindName(ka), slotKindName(kb));
            }
            ka = kb = SLOT_MAYBE_INST;
        }
        if (!holdsRegister(ka)) {
            return subWhy(e, "a compare of two %ss, which hold no register",
                          slotKindName(ka));
        }
        int64_t kcmp2 = 0;
        bool foldCmp2 = ka == SLOT_INT &&
                        pendingImm12(e, e->valueDepth - 1, &kcmp2);
        unsigned cond;
        if (!negatedCondition(cmp, &cond)) {
            return subWhy(e, "a fused compare whose condition has no "
                          "negation");
        }
        bool instCall = instanceOperands(e) && instanceCompareCalls(e, cmp);
        if (e->failed) return false;
        if (instCall) {
            if (!emitInstanceCompareCall(e, cmp)) return false;
            cond = cmp == OP_NE ? JAI_A64_EQ : JAI_A64_NE;
        } else if (ka == SLOT_FLOAT) {
            switch (cmp) {
            case OP_LT: cond = JAI_A64_GE; break;
            case OP_LE: cond = JAI_A64_GT; break;
            case OP_GT: cond = JAI_A64_LS; break;
            case OP_GE: cond = JAI_A64_MI; break;
            case OP_EQ: cond = JAI_A64_NE; break;
            case OP_NE: cond = JAI_A64_EQ; break;
            default: return false;
            }
            fpReleaseAll(e);
            unsigned db = fpOperand(e, e->valueDepth - 1);
            unsigned da = fpOperand(e, e->valueDepth - 2);
            settleAll(e);
            emit(e, jaiA64FcmpD(da, db));
            nanToDeopt(e);
        } else if (!maybeObjEq &&
                   (ka == SLOT_INT || ka == SLOT_MAYBE_INST ||
                    ka == SLOT_BOOL || ka == SLOT_INST)) {
            unsigned ra = xHeldIn(e, e->valueDepth - 2);
            if (foldCmp2) {
                e->kPend &= ~(1u << (e->valueDepth - 1));
                emitCmpImm(e, ra, kcmp2);
            } else {
                emit(e, jaiA64SubsXReg(31, ra,
                                       xHeldIn(e, e->valueDepth - 1)));
            }
        } else if ((cmp == OP_EQ || cmp == OP_NE) && ka == SLOT_OBJ &&
                   (e->stackUnit[e->depth - 2] ||
                    e->stackUnit[e->depth - 1])) {
            unsigned rb = xHeldIn(e, e->valueDepth - 1);
            unsigned ra = xHeldIn(e, e->valueDepth - 2);
            emit(e, jaiA64SubsXReg(31, ra, rb));
        } else if ((cmp == OP_EQ || cmp == OP_NE) && ka == SLOT_OBJ &&
                   IS_STRING(e->stackSeen[e->depth - 2]) &&
                   IS_STRING(e->stackSeen[e->depth - 1]) &&
                   !preferLeafEquality(e, e->depth - 2, e->depth - 1)) {
            settleAll(e);
            unsigned rb = valueXReg(e, e->valueDepth - 1);
            unsigned ra = valueXReg(e, e->valueDepth - 2);
            for (unsigned side = 0; side < 2; side++) {
                unsigned r = side == 0 ? ra : rb;
                unsigned at = e->depth - (side == 0 ? 2u : 1u);
                if (e->stackAscii[at]) continue;
                noteSlotStrEq(e, e->stackLocal[at]);
                if (strFactInterned(e, e->stackLocal[at])) continue;
                emit(e, jaiA64LdrW(JIT_SCRATCH_A, r,
                                   (unsigned)offsetof(Obj, type)));
                emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, OBJ_STRING));
                branchOnDeopt(e, JAI_A64_NE);
                emit(e, jaiA64LdrByte(JIT_SCRATCH_A, r,
                                      (unsigned)offsetof(Obj, subFlag)));
                emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, 0));
                branchOnDeopt(e, JAI_A64_EQ);
            }
            emit(e, jaiA64SubsXReg(31, ra, rb));
        } else if (isOrdering(cmp) && ka == SLOT_OBJ &&
                   oneBytePair(e, e->depth - 2, e->depth - 1)) {
            settleAll(e);
            unsigned rb = valueXReg(e, e->valueDepth - 1);
            unsigned ra = valueXReg(e, e->valueDepth - 2);
            emitOneByteString(e, e->depth - 2, ra, JIT_SCRATCH_C);
            emitOneByteString(e, e->depth - 1, rb, JIT_SCRATCH_D);
            emit(e, jaiA64SubsXReg(31, JIT_SCRATCH_C, JIT_SCRATCH_D));
        } else if (jitStrCmpOn() && ka == SLOT_OBJ && !e->inlining &&
                   stringOperand(e, e->depth - 2) &&
                   stringOperand(e, e->depth - 1)) {
            emitStringOrder(e);
        } else if ((cmp == OP_EQ || cmp == OP_NE) &&
                   (ka == SLOT_OBJ || maybeObjEq) &&
                   jitObjEquality() && e->callsOut && !e->inlining) {
            settleAll(e);
            if (!emitDescriptor(e, NULL_VAL, e->depth - 2, 2,
                                (void *)&jitValuesEqual)) {
                return false;
            }
            emit(e, jaiA64LdrByte(JIT_SCRATCH_A, 31,
                                  e->descOffset +
                                      (unsigned)offsetof(JitCallDesc,
                                                         result) + 8));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, 1));
            e->wroteHeap = true;
        } else {
            return subWhy(e, "a comparison of %s with %s",
                          slotKindName(e->stack[e->depth - 2]),
                          slotKindName(e->stack[e->depth - 1]));
        }
        unsigned dropA2, dropB2;
        if (!popValue(e, &dropB2, NULL)) return false;
        if (!popValue(e, &dropA2, NULL)) return false;
        branchTo(e, (uint32_t)((int32_t)(off + 4) + jump), true, cond);
        off += 4;
        break;
    } while (0);
    *offp = off;
    return true;
}

#define IFCONV_MAX_LINKS 4

typedef struct {
    bool     uncond;
    uint8_t  cmp;
    unsigned nslot;
    bool     twoLocals;
    unsigned bslot;
    int64_t  k;
    uint8_t  vop;
    int64_t  vimm;
    unsigned va, vb;
} IfLink;

static bool jitIfConvOn(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("JAITHON_JIT_IFCONV");
        on = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return on != 0;
}

static bool branchesInto(const Chunk *c, int lo, int hi) {
    for (int at = 0; at < c->count;) {
        int len = instructionLength(c, at);
        if (len <= 0) return true;
        int rel = jaiOpBranchOperandAt(c->code[at]);
        if (rel >= 0 && (at < lo || at >= hi)) {
            int32_t to = (int32_t)(at + len) +
                         jaiReadI16(c->code + at + 1 + rel);
            if (to > lo && to < hi) return true;
        }
        at += len;
    }
    return false;
}

static bool parseIfChain(ObjFunction *fn, int off, int stop, IfLink *links,
                         unsigned *nOut, unsigned *slotOut, int *joinOut) {
    const Chunk *c = &fn->chunk;
    const uint8_t *code = c->code;
    int at = off, join = -1;
    unsigned n = 0;
    int slot = -1;
    for (;;) {
        if (n >= IFCONV_MAX_LINKS || at + 9 > c->count) return false;
        IfLink *L = &links[n];
        int p;
        int falseTo = -1;
        if (code[at] == OP_GET_LOCAL2 && code[at + 5] == OP_JUMP_IF_CMP_FALSE) {
            L->uncond = false;
            L->twoLocals = true;
            L->nslot = jaiReadU16(code + at + 1);
            L->bslot = jaiReadU16(code + at + 3);
            L->cmp = code[at + 6];
            L->k = 0;
            p = at + 9;
            falseTo = p + jaiReadI16(code + at + 7);
        } else if (code[at] == OP_JUMP_IF_CMP_LOCAL_K) {
            L->uncond = false;
            L->twoLocals = false;
            L->cmp = code[at + 1];
            L->nslot = jaiReadU16(code + at + 2);
            uint32_t kIdx = jaiReadU24(code + at + 4);
            if (kIdx >= (uint32_t)c->constants.count) return false;
            Value kv = c->constants.data[kIdx];
            if (!IS_INT(kv) || AS_INT(kv) < -4095 || AS_INT(kv) > 4095) {
                return false;
            }
            L->k = AS_INT(kv);
            p = at + 9;
            falseTo = p + jaiReadI16(code + at + 7);
        } else if (n > 0 && join >= 0) {
            L->uncond = true;
            p = at;
        } else {
            return false;
        }
        if (p + 6 > c->count) return false;
        switch (code[p]) {
        case OP_INT:
            L->vop = OP_INT;
            L->vimm = jaiReadI16(code + p + 1);
            p += 3;
            break;
        case OP_GET_LOCAL:
            L->vop = OP_GET_LOCAL;
            L->va = jaiReadU16(code + p + 1);
            p += 3;
            break;
        case OP_GET_LOCAL2:
            if (code[p + 5] != OP_GET_INDEX) return false;
            L->vop = OP_GET_INDEX;
            L->va = jaiReadU16(code + p + 1);
            L->vb = jaiReadU16(code + p + 3);
            p += 6;
            break;
        default:
            return false;
        }
        if (p + 3 > c->count || code[p] != OP_BIND) return false;
        unsigned s = jaiReadU16(code + p + 1);
        p += 3;
        if (slot < 0) slot = (int)s;
        else if ((unsigned)slot != s) return false;
        n++;
        if (L->uncond) {
            if (p != join) return false;
            break;
        }
        if (p == falseTo) {
            if (join >= 0 && join != p) return false;
            join = p;
            break;
        }
        if (p + 3 > c->count || code[p] != OP_JUMP) return false;
        int j = p + 3 + jaiReadI16(code + p + 1);
        if (join >= 0 && j != join) return false;
        join = j;
        p += 3;
        if (p != falseTo) return false;
        at = p;
    }
    if (join <= off || join > stop || join > c->count) return false;
    if (branchesInto(c, off, join)) return false;
    *nOut = n;
    *slotOut = (unsigned)slot;
    *joinOut = join;
    return true;
}

static bool ifIntLocal(const Emit *e, unsigned slot) {
    return slot != 0 && localInRange((Emit *)e, slot) &&
           e->localKind[slot] == SLOT_INT && !e->dynamicLocal[slot];
}

static int ifCoveredHoist(const Emit *e, unsigned va, unsigned vb) {
    int h = hoistFor(e, (int)va);
    if (h < 0 || !e->hoist[h].rangeOk || !e->hoist[h].inside) return -1;
    if (e->hoist[h].rVar != vb) return -1;
    if (e->slotWriteLo[vb] != e->slotWriteHi[vb]) return -1;
    if (!e->spanOk[va] || e->spanLo[va] > 0 || e->spanHi[va] < 0) return -1;
    return h;
}

static bool ifValueOk(const Emit *e, const IfLink *L) {
    switch (L->vop) {
    case OP_INT:
        return true;
    case OP_GET_LOCAL:
        return ifIntLocal(e, L->va);
    case OP_GET_INDEX: {
        if (L->va == 0 || !localInRange((Emit *)e, L->va) ||
            e->localKind[L->va] != SLOT_LIST || e->dynamicLocal[L->va]) {
            return false;
        }
        if (!ifIntLocal(e, L->vb)) return false;
        Value seen = seenLocal((Emit *)e, L->va);
        if (!IS_LIST(seen) || AS_LIST(seen)->stg != (uint8_t)LIST_STORE_I64) {
            return false;
        }
        return ifCoveredHoist(e, L->va, L->vb) >= 0;
    }
    default:
        return false;
    }
}

static void ifEmitValue(Emit *e, const IfLink *L, unsigned rd) {
    switch (L->vop) {
    case OP_INT:
        emitConst64(e, rd, L->vimm);
        return;
    case OP_GET_LOCAL: {
        unsigned r = localIn(e, L->va, rd);
        if (r != rd) emit(e, jaiA64MovX(rd, r));
        return;
    }
    default: {
        int h = ifCoveredHoist(e, L->va, L->vb);
        bool pinned = (e->hoist[h].stgPin &&
                       e->hoist[h].stg == (uint8_t)LIST_STORE_I64) ||
                      (e->osr && e->localStgPin[L->va] &&
                       localStgOf(e, L->va) == (uint8_t)LIST_STORE_I64);
        if (!pinned) {
            unsigned rl = localIn(e, L->va, JIT_SCRATCH_A);
            emit(e, jaiA64LdrByte(JIT_SCRATCH_D, rl,
                                  (unsigned)offsetof(ObjList, stg)));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_D, LIST_STORE_I64));
            branchOnDeopt(e, JAI_A64_NE);
        }
        unsigned ri = localIn(e, L->vb, JIT_SCRATCH_D);
        emit(e, jaiA64LdrXIdx(rd, e->hoist[h].itemsReg, ri));
        return;
    }
    }
}

static bool ifLinkReduces(const IfLink *L, unsigned s) {
    if (L->uncond) return false;
    if (L->cmp != OP_LT && L->cmp != OP_LE && L->cmp != OP_GT &&
        L->cmp != OP_GE) {
        return false;
    }
    if (L->twoLocals) {
        unsigned other;
        if (L->nslot == s) other = L->bslot;
        else if (L->bslot == s) other = L->nslot;
        else return false;
        return L->vop == OP_GET_LOCAL && L->va == other;
    }
    return L->nslot == s && L->vop == OP_INT && L->vimm == L->k;
}

static bool ifCarried(const Chunk *c, int off, int join, unsigned s) {
    int head = -1;
    for (int at = 0; at < c->count;) {
        int len = instructionLength(c, at);
        if (len <= 0) return false;
        int rel = jaiOpBranchOperandAt(c->code[at]);
        if (rel >= 0 && at >= join) {
            int32_t to = (int32_t)(at + len) +
                         jaiReadI16(c->code + at + 1 + rel);
            if (to <= off && to > head) head = to;
        }
        at += len;
    }
    if (head < 0) return false;
    for (int at = head; at < off;) {
        int len = instructionLength(c, at);
        if (len <= 0 || jitOpWritesSlot(c, at, s)) return false;
        at += len;
    }
    return true;
}

bool jitTryIfConvert(Emit *e, ObjFunction *fn, int *offp) {
    if (e->measuring || e->inlining || e->inProtected || !jitIfConvOn()) {
        return false;
    }
    int off = *offp;
    int stop = e->osr ? (int)e->osrEnd : fn->chunk.count;
    IfLink links[IFCONV_MAX_LINKS];
    unsigned n = 0, s = 0;
    int join = -1;
    if (!parseIfChain(fn, off, stop, links, &n, &s, &join)) return false;
    if (!ifIntLocal(e, s)) return false;
    for (unsigned i = 0; i < e->hoistCount; i++) {
        if (e->hoist[i].rVar == s) return false;
    }
    for (unsigned i = 0; i < n; i++) {
        unsigned cond;
        if (!links[i].uncond &&
            (!negatedCondition(links[i].cmp, &cond) ||
             !ifIntLocal(e, links[i].nslot) ||
             (links[i].twoLocals && !ifIntLocal(e, links[i].bslot)))) {
            return false;
        }
        if (!ifValueOk(e, &links[i])) return false;
    }
    for (unsigned i = 0; i < n; i++) {
        if (ifLinkReduces(&links[i], s) && ifCarried(&fn->chunk, off, join, s)) {
            if (getenv("JAI_JIT_WHY")) {
                fprintf(stderr, "[jit] %s keeps the branch of a running "
                        "min/max at %d\n", jitFnLabel(fn), off);
            }
            return false;
        }
    }

    settleAll(e);
    if (e->fpBorrow != 0) fpReleaseAll(e);
    unsigned rT = JIT_SCRATCH_B, rV = JIT_SCRATCH_C;
    unsigned last = n - 1;
    if (links[last].uncond) {
        ifEmitValue(e, &links[last], rT);
    } else {
        unsigned rs = localIn(e, s, rT);
        if (rs != rT) emit(e, jaiA64MovX(rT, rs));
        last = n;
    }
    for (unsigned i = last; i-- > 0;) {
        unsigned cond;
        (void)negatedCondition(links[i].cmp, &cond);
        ifEmitValue(e, &links[i], rV);
        unsigned rn = localIn(e, links[i].nslot, JIT_SCRATCH_A);
        if (links[i].twoLocals) {
            unsigned rb = localIn(e, links[i].bslot, JIT_SCRATCH_D);
            emit(e, jaiA64SubsXReg(31, rn, rb));
        } else {
            emitCmpImm(e, rn, links[i].k);
        }
        emit(e, jaiA64CselX(rT, rV, rT, cond ^ 1u));
    }
    localOut(e, s, rT);
    if (getenv("JAI_JIT_WHY")) {
        fprintf(stderr, "[jit] %s if-converts %u links at %d\n",
                jitFnLabel(fn), n, off);
    }
    *offp = join;
    return true;
}

bool emitJumpIfCmpLocalK(Emit *e, ObjFunction *fn, const uint8_t *code,
                         int *offp) {
    int off = *offp;
    do {
        uint8_t  cmp  = code[off + 1];
        unsigned slot = jaiReadU16(code + off + 2);
        uint32_t kIdx = jaiReadU24(code + off + 4);
        int16_t  jump = jaiReadI16(code + off + 7);
        uint32_t next = (uint32_t)(off + 9);

        unsigned cond;
        if (!negatedCondition(cmp, &cond)) return false;
        if (!localInRange(e, slot)) return false;
        if (kIdx >= (uint32_t)fn->chunk.constants.count) return false;
        Value k = fn->chunk.constants.data[kIdx];

        if ((cmp == OP_EQ || cmp == OP_NE) && jitOneByteLocalK() &&
            !e->inlining && IS_STRING(k) && AS_STRING(k)->length == 1 &&
            e->localKind[slot] == SLOT_OBJ &&
            IS_STRING(seenLocal(e, slot))) {
            if (slot == 0) e->usesSlot0 = true;
            settleAll(e);
            unsigned rs = localIn(e, slot, JIT_SCRATCH_C);
            emit(e, jaiA64LdrW(JIT_SCRATCH_A, rs,
                               (unsigned)offsetof(Obj, type)));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, OBJ_STRING));
            branchOnDeopt(e, JAI_A64_NE);
            uint32_t target = (uint32_t)((int32_t)next + jump);
            emit(e, jaiA64LdrW(JIT_SCRATCH_A, rs,
                               (unsigned)offsetof(ObjString, length)));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, 1));
            unsigned skip = 0;
            if (cmp == OP_EQ) {
                branchTo(e, target, true, JAI_A64_NE);
            } else {
                skip = e->count;
                emit(e, jaiA64BCond(JAI_A64_NE, 0));
            }
            emit(e, jaiA64LdrX(JIT_SCRATCH_A, rs,
                               (unsigned)offsetof(ObjString, chars)));
            emit(e, jaiA64LdrByte(JIT_SCRATCH_A, JIT_SCRATCH_A, 0));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A,
                                   (unsigned char)AS_STRING(k)->chars[0]));
            branchTo(e, target, true, cond);
            if (cmp == OP_NE && skip < e->count && e->count <= JIT_MAX_INSTS) {
                e->code[skip] = jaiA64BCond(JAI_A64_NE,
                                            (int32_t)(e->count - skip));
            }
            off += 9;
            break;
        }

        Value kLocalSeen = seenLocal(e, slot);
        bool kSeenString = IS_STRING(kLocalSeen);
        bool kLocalInterned = kSeenString &&
                              JAI_STR_INTERNED(AS_STRING(kLocalSeen));
        if ((cmp == OP_EQ || cmp == OP_NE) &&
            e->localKind[slot] == SLOT_OBJ && IS_STRING(k) &&
            JAI_STR_INTERNED(AS_STRING(k)) &&
            kSeenString &&
            !(jitStrCmpEqOn() && jitStrCmpOn() && !e->inlining &&
              !kLocalInterned)) {
            if (slot == 0) e->usesSlot0 = true;
            settleAll(e);
            unsigned rs = localIn(e, slot, JIT_SCRATCH_C);
            noteSlotStrEq(e, (int)slot);
            if (!strFactInterned(e, (int)slot)) {
            emit(e, jaiA64LdrW(JIT_SCRATCH_A, rs,
                               (unsigned)offsetof(Obj, type)));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, OBJ_STRING));
            branchOnDeopt(e, JAI_A64_NE);
            emit(e, jaiA64LdrByte(JIT_SCRATCH_A, rs,
                                  (unsigned)offsetof(Obj, subFlag)));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, 0));
            branchOnDeopt(e, JAI_A64_EQ);
            }
            emitConstCmp(e, JIT_SCRATCH_B, (int64_t)(uintptr_t)AS_OBJ(k));
            emit(e, jaiA64SubsXReg(31, rs, JIT_SCRATCH_B));
            branchTo(e, (uint32_t)((int32_t)next + jump), true, cond);
            off += 9;
            break;
        }

        if (isOrdering(cmp) && jitOneByteLocalK() && !e->inlining &&
            IS_STRING(k) && AS_STRING(k)->length == 1 &&
            e->localKind[slot] == SLOT_OBJ &&
            IS_STRING(seenLocal(e, slot))) {
            if (slot == 0) e->usesSlot0 = true;
            settleAll(e);
            unsigned rs = localIn(e, slot, JIT_SCRATCH_C);
            emit(e, jaiA64LdrW(JIT_SCRATCH_A, rs,
                               (unsigned)offsetof(Obj, type)));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, OBJ_STRING));
            branchOnDeopt(e, JAI_A64_NE);
            emit(e, jaiA64LdrW(JIT_SCRATCH_A, rs,
                               (unsigned)offsetof(ObjString, length)));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, 1));
            branchOnDeopt(e, JAI_A64_NE);
            emit(e, jaiA64LdrX(JIT_SCRATCH_A, rs,
                               (unsigned)offsetof(ObjString, chars)));
            emit(e, jaiA64LdrByte(JIT_SCRATCH_A, JIT_SCRATCH_A, 0));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A,
                                   (unsigned char)AS_STRING(k)->chars[0]));
            branchTo(e, (uint32_t)((int32_t)next + jump), true, cond);
            off += 9;
            break;
        }

        if (jitStrCmpOn() && !e->inlining && IS_STRING(k) &&
            e->localKind[slot] == SLOT_OBJ &&
            IS_STRING(seenLocal(e, slot))) {
            if (slot == 0) e->usesSlot0 = true;
            settleAll(e);
            fpSyncAll(e);
            unsigned rs = localIn(e, slot, JIT_SCRATCH_C);
            emit(e, jaiA64LdrW(JIT_SCRATCH_A, rs,
                               (unsigned)offsetof(Obj, type)));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, OBJ_STRING));
            branchOnDeopt(e, JAI_A64_NE);
            if (rs != 0) emit(e, jaiA64MovX(0, rs));
            emitConst64(e, 1, (int64_t)(uintptr_t)AS_OBJ(k));
            emitConst64(e, JIT_SCRATCH_A,
                        (int64_t)(uintptr_t)&jaiStringOrder);
            noteScratchClobber(e);
            emit(e, jaiA64Blr(JIT_SCRATCH_A));
            emit(e, jaiA64SubsXImm(31, 0, 0));
            branchTo(e, (uint32_t)((int32_t)next + jump), true, cond);
            off += 9;
            break;
        }

        if (e->localKind[slot] == SLOT_FLOAT && IS_FLOAT(k) &&
            AS_FLOAT(k) == AS_FLOAT(k)) {
            switch (cmp) {
            case OP_LT: cond = JAI_A64_GE; break;
            case OP_LE: cond = JAI_A64_GT; break;
            case OP_GT: cond = JAI_A64_LS; break;
            case OP_GE: cond = JAI_A64_MI; break;
            case OP_EQ: cond = JAI_A64_NE; break;
            case OP_NE: cond = JAI_A64_EQ; break;
            default: return false;
            }
            if (slot == 0) e->usesSlot0 = true;
            settleAll(e);
            fpReleaseAll(e);
            localInFp(e, slot, JIT_FSCRATCH_A);
            if (AS_FLOAT(k) == 0.0) {
                emit(e, jaiA64FcmpDZero(JIT_FSCRATCH_A));
            } else {
                int64_t bits;
                double kd = AS_FLOAT(k);
                memcpy(&bits, &kd, sizeof bits);
                emitConst64(e, JIT_SCRATCH_A, bits);
                emit(e, jaiA64FmovDX(JIT_FSCRATCH_B, JIT_SCRATCH_A));
                emit(e, jaiA64FcmpD(JIT_FSCRATCH_A, JIT_FSCRATCH_B));
            }
            nanToDeopt(e);
            branchTo(e, (uint32_t)((int32_t)next + jump), true, cond);
            off += 9;
            break;
        }

        if (e->localKind[slot] != SLOT_INT) {
            return subWhy(e, "a local-against-constant compare on a local "
                             "of kind %d", (int)e->localKind[slot]);
        }
        if (slot == 0) e->usesSlot0 = true;
        if (!IS_INT(k)) {
            return subWhy(e, "an int local compared against a constant "
                             "that is not an int");
        }
        if (jitTryIfConvert(e, fn, &off)) break;

        int64_t kv = AS_INT(k);
        if (kv >= -4095 && kv <= 4095) {
            emitCmpImm(e, localIn(e, slot, JIT_SCRATCH_C), kv);
        } else {
            emitConst64(e, JIT_SCRATCH_A, kv);
            emit(e, jaiA64SubsXReg(31, localIn(e, slot, JIT_SCRATCH_C),
                                   JIT_SCRATCH_A));
        }
        branchTo(e, (uint32_t)((int32_t)next + jump), true, cond);
        off += 9;
        break;
    } while (0);
    *offp = off;
    return true;
}

JitArmResult emitMembership(Emit *e, const uint8_t *code, int *offp) {
    int off = *offp;
    do {
        if (!jitMembership() || !e->callsOut || e->depth < 2) {
            goto unarmedOpcode;
        }
        LeafFix mfx;
        mfx.on = false;
        if (e->stack[e->depth - 1] == SLOT_OBJ &&
            dictLeafKeyAt(e, e->depth - 2) &&
            JIT_SEEN_OR_PREDICTED_DICT(e, e->depth - 1)) {
            emitDictLeafHas(e, valueXReg(e, e->valueDepth - 1),
                            valueXReg(e, e->valueDepth - 2),
                            e->stack[e->depth - 2], code[off] == OP_NOT_IN,
                            &mfx);
        }
        leafSlowHere(e, &mfx);
        if (!emitDescriptor(e, NULL_VAL, e->depth - 2, 2,
                            code[off] == OP_IN ? (void *)&jitContains
                                               : (void *)&jitNotContains)) {
            return false;
        }
        leafDoneHere(e, &mfx);
        for (unsigned i = 0; i < 2; i++) {
            unsigned r;
            if (!popValue(e, &r, NULL)) return false;
        }
        if (!pushValue(e, SLOT_BOOL, 0, NULL)) return false;
        emit(e, jaiA64LdrByte(pushReg(e) - 1, 31,
                              e->descOffset +
                                  (unsigned)offsetof(JitCallDesc, result) +
                                  8));
        e->wroteHeap = true;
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
