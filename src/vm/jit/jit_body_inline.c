// Operand-stack copies and fused operand reads for inlined bodies (arm64).

#include "vm/jit/jit_arm64.h"
#include "vm/jit/jit_field_read.h"
#include "vm/bytecode/verify.h"

#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <string.h>
#include "vm/jit/jit_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

unsigned valueIndexOf(const Emit *e, unsigned idx) {
    unsigned seen = 0;
    for (unsigned i = 0; i < idx; i++) {
        if (holdsRegister(e->stack[i])) seen++;
    }
    return seen;
}

bool jitInlineBorrow(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_INLINE_BORROW");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

static bool pushCopyOfEntryAs(Emit *e, unsigned idx, bool mayBorrow) {
    if (idx >= e->depth || !holdsRegister(e->stack[idx])) return false;
    unsigned vi = valueIndexOf(e, idx);
    fpSyncOne(e, vi);
    unsigned src = xHeldIn(e, vi);
    if (!pushValue3(e, e->stack[idx], e->stackShape[idx], e->stackClass[idx],
                    e->stackSeen[idx], -1)) {
        return false;
    }
    if (mayBorrow && e->inlining && jitInlineBorrow()) {
        xBorrowLocal(e, e->valueDepth - 1, src);
        return true;
    }
    unsigned dst = pushReg(e) - 1;
    if (dst != src) emit(e, jaiA64MovX(dst, src));
    return true;
}

static bool pushCopyOfEntry(Emit *e, unsigned idx) {
    return pushCopyOfEntryAs(e, idx, false);
}

bool inlineFieldRead(Emit *e, ObjFunction *fn, const uint8_t *code,
                     int off, int stop) {
    uint8_t synth[160];
    int len = instructionLength(&fn->chunk, off);
    if (len <= 0) return false;
    int rest = stop - (off + len);
    if (rest < 0 || 6 + rest > (int)sizeof synth) {
        e->whyNot = "an inlined field read in a body too long to re-read";
        return false;
    }
    synth[0] = OP_GET_FIELD;
    if (code[off] == OP_GET_FIELD_LOCAL) {
        unsigned a = jaiReadU16(code + off + 1);
        if (a > JIT_MAX_SLOTS || e->inlSlot[a] < 0) {
            e->whyNot = "an inlined body reading a local it never bound";
            return false;
        }
        if ((unsigned)e->inlSlot[a] < e->depth &&
            e->stack[e->inlSlot[a]] == SLOT_VREF) {
            return sinkFieldRead(e, e->stackSunk[e->inlSlot[a]] - 1u, fn,
                                 jaiReadU24(code + off + 3), code, off + len,
                                 stop);
        }
        if (!pushCopyOfEntry(e, (unsigned)e->inlSlot[a])) return false;
        memcpy(synth + 1, code + off + 3, 5);
    } else {
        memcpy(synth + 1, code + off + 1, 5);
    }
    memcpy(synth + 6, code + off + len, (size_t)rest);
    unsigned top = e->depth - 1;
    if (e->depth == 0 || e->stack[top] != SLOT_INST ||
        e->stackClass[top] == NULL) {
        e->whyNot = "an inlined field read off something not a pinned instance";
        return false;
    }
    Value seen = e->stackSeen[top];
    if (IS_INSTANCE(seen) && AS_INSTANCE(seen)->klass != e->stackClass[top]) {
        e->stackSeen[top] = NULL_VAL;
    }
    int soff = 0;
    if (!emitGetField(e, fn, synth, &soff, 6 + rest)) return false;
    return soff == 6;
}

bool inlineIntConstOp(Emit *e, const uint8_t *code, int off) {
    uint8_t op = code[off];
    unsigned a = jaiReadU16(code + off + 1);
    int16_t k = jaiReadI16(code + off + 3);
    if (a > JIT_MAX_SLOTS || e->inlSlot[a] < 0) {
        e->whyNot = "an inlined body reading a local it never bound";
        return false;
    }
    unsigned src = (unsigned)e->inlSlot[a];
    if (src >= e->depth || e->stack[src] != SLOT_INT) {
        e->whyNot = "an inlined fused constant op on a local that is not an int";
        return false;
    }
    if (!holdsRegister(e->stack[src])) return false;
    unsigned svi = valueIndexOf(e, src);
    fpSyncOne(e, svi);
    unsigned rs = xHeldIn(e, svi);
    if (!pushValue3(e, e->stack[src], e->stackShape[src], e->stackClass[src],
                    NULL_VAL, -1)) {
        return false;
    }
    unsigned rd = pushReg(e) - 1;
    if (op == OP_MUL_INT_CONST) {
        emitConst64(e, JIT_SCRATCH_D, k);
        emit(e, jaiA64SmulhX(JIT_SCRATCH_A, rs, JIT_SCRATCH_D));
        emit(e, jaiA64MulX(rd, rs, JIT_SCRATCH_D));
        emit(e, jaiA64SubsXAsr(31, JIT_SCRATCH_A, rd, 63));
        branchOnOverflow(e, 2u, JAI_A64_NE);
        return true;
    }
    int64_t addend = op == OP_SUB_INT_CONST ? -(int64_t)k : (int64_t)k;
    if (addend >= 0 && addend <= 4095) {
        emit(e, jaiA64AddsXImm(rd, rs, (unsigned)addend));
    } else if (addend < 0 && addend >= -4095) {
        emit(e, jaiA64SubsXImm(rd, rs, (unsigned)(-addend)));
    } else {
        emitConst64(e, JIT_SCRATCH_A, addend);
        emit(e, jaiA64AddsX(rd, rs, JIT_SCRATCH_A));
    }
    branchOnOverflow(e, op == OP_SUB_INT_CONST ? 1u : 0u, JAI_A64_VS);
    return true;
}

bool pushDupOfEntry(Emit *e, unsigned idx) {
    if (idx >= e->depth || !holdsRegister(e->stack[idx])) return false;
    unsigned src = valueXReg(e, valueIndexOf(e, idx));
    if (!pushValue3(e, e->stack[idx], e->stackShape[idx], e->stackClass[idx],
                    e->stackSeen[idx], e->stackLocal[idx])) {
        return false;
    }
    unsigned top = e->depth - 1;
    e->stackObjType[top]  = e->stackObjType[idx];
    e->stackElem[top]     = e->stackElem[idx];
    e->stackElemDecl[top] = e->stackElemDecl[idx];
    e->stackAscii[top]    = e->stackAscii[idx];
    e->stackUnit[top]     = e->stackUnit[idx];
    e->stackPinned[top]   = e->stackPinned[idx];
    e->stackNullLit[top]  = e->stackNullLit[idx];
    unsigned dst = pushReg(e) - 1;
    if (dst != src) emit(e, jaiA64MovX(dst, src));
    return true;
}

bool inlineLocalOp(Emit *e, const uint8_t *code, int off) {
    uint8_t op = code[off];
    unsigned a = jaiReadU16(code + off + 1);
    if (a > JIT_MAX_SLOTS) return false;

    if (op == OP_BIND) {
        if (e->inlSlot[a] >= 0) {
            e->whyNot = "an inlined body binding a local twice";
            return false;
        }
        if (e->depth != e->inlDepth + e->inlPinned + 1u) {
            e->whyNot = "an inlined body binding with an expression under it";
            return false;
        }
        if (!holdsRegister(e->stack[e->depth - 1])) return false;
        fpSyncOne(e, e->valueDepth - 1);
        e->inlSlot[a] = (int)(e->depth - 1);
        e->inlPinned++;
        return true;
    }

    if (e->inlSlot[a] < 0) {
        e->whyNot = "an inlined body reading a local it never bound";
        return false;
    }
    if (op == OP_GET_LOCAL) {
        return pushCopyOfEntryAs(e, (unsigned)e->inlSlot[a], true);
    }

    unsigned b = jaiReadU16(code + off + 3);
    if (b > JIT_MAX_SLOTS || e->inlSlot[b] < 0) {
        e->whyNot = "an inlined body reading a local it never bound";
        return false;
    }
    if (op == OP_GET_LOCAL2) {
        return pushCopyOfEntryAs(e, (unsigned)e->inlSlot[a], true) &&
               pushCopyOfEntryAs(e, (unsigned)e->inlSlot[b], true);
    }

    unsigned ia = (unsigned)e->inlSlot[a], ib = (unsigned)e->inlSlot[b];
    SlotKind k = e->stack[ia];
    if (k != e->stack[ib] || (k != SLOT_INT && k != SLOT_FLOAT)) return false;
    unsigned via = valueIndexOf(e, ia), vib = valueIndexOf(e, ib);
    fpSyncOne(e, via);
    fpSyncOne(e, vib);
    unsigned ra = valueXReg(e, via), rb = valueXReg(e, vib);
    if (!pushValue(e, k, 0, NULL)) return false;
    unsigned rd = pushReg(e) - 1;
    if (k == SLOT_FLOAT) {
        emit(e, jaiA64FmovDX(JIT_FSCRATCH_A, ra));
        emit(e, jaiA64FmovDX(JIT_FSCRATCH_B, rb));
        emit(e, jaiA64FaddD(JIT_FSCRATCH_A, JIT_FSCRATCH_A, JIT_FSCRATCH_B));
        emit(e, jaiA64FmovXD(rd, JIT_FSCRATCH_A));
    } else {
        emit(e, jaiA64AddsX(rd, ra, rb));
        branchOnOverflow(e, 0u, JAI_A64_VS);
    }
    return true;
}

#endif
