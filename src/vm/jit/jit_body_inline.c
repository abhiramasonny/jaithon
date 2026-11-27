/* jit_body_inline.c -- copies of operand-stack entries, and the fused operand
 * reads of an inlined body. */

#include "vm/jit/jit_arm64.h"
/* For jaiJitFieldReadFor: which builtins are one load from their receiver. */
#include "vm/jit/jit_field_read.h"
/* For jaiOpBranchOperandAt: says which opcodes carry a branch target. */
#include "vm/bytecode/verify.h"

#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <string.h>
#include "vm/jit/jit_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

/* Counted rather than subtracted from the top: a no-register entry (class/function/builtin/self) can
 * sit in the middle of the stack -- exactly the shape an inlined call site has. */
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
    /* Borrowed rather than copied: an inlined body admits no store to a
     * local, so the entry it reads cannot change while the borrow lives, and
     * the settle at the next instruction that cannot read a borrow emits the
     * same `mov` this would have. `|x| x + step` paid a copy of `x` on the
     * caller's accumulator chain. JAITHON_JIT_INLINE_BORROW=0 copies. */
    if (mayBorrow && e->inlining && jitInlineBorrow()) {
        xBorrowLocal(e, e->valueDepth - 1, src);
        return true;
    }
    unsigned dst = pushReg(e) - 1;
    if (dst != src) emit(e, jaiA64MovX(dst, src));
    return true;
}

/* A copy in the entry's own register, for the arms that go on to write it
 * in place (inlineIntConstOp) or hand it to an arm written against a
 * materialised receiver (inlineFieldRead). */
static bool pushCopyOfEntry(Emit *e, unsigned idx) {
    return pushCopyOfEntryAs(e, idx, false);
}

/* A field read inside an inlined body. OP_GET_FIELD_LOCAL names a callee
 * slot, which is a CALLER entry here (inlSlot), so it becomes a copy of that
 * entry plus an OP_GET_FIELD -- the arm written for a receiver on the operand
 * stack, fed a synthetic instruction with the same name and the callee's code
 * after it, so its look-ahead (fpWorthLoading) still sees what follows.
 * inlineFieldsReadable proved every read resolvable before the inline began;
 * the refusals below are its backstop. */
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
        /* A parameter bound to a sunk instance (jit_sink.c). */
        if ((unsigned)e->inlSlot[a] < e->depth &&
            e->stack[e->inlSlot[a]] == SLOT_VREF) {
            return sinkFieldRead(e, e->stackSunk[e->inlSlot[a]] - 1u, fn,
                                 jaiReadU24(code + off + 3), code, off + len,
                                 stop);
        }
        if (!pushCopyOfEntry(e, (unsigned)e->inlSlot[a])) return false;
        memcpy(synth + 1, code + off + 3, 5);   /* u24 name, u16 cache */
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
    /* The arm classifies the field off the entry's sample. A sample of some
     * other class -- what a polymorphic site's receiver carries into each of
     * its ways -- would describe a different field, so the declaration speaks
     * instead. */
    Value seen = e->stackSeen[top];
    if (IS_INSTANCE(seen) && AS_INSTANCE(seen)->klass != e->stackClass[top]) {
        e->stackSeen[top] = NULL_VAL;
    }
    int soff = 0;
    if (!emitGetField(e, fn, synth, &soff, 6 + rest)) return false;
    return soff == 6;
}

/* `x + k`, `x - k` and `x * k` fused with the read of local `x`, inside an
 * inlined body: a copy of the slot's entry, then the operation on that copy
 * in place, with the same overflow test the out-of-line arms make. */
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
    /* Read straight out of the entry's register into the new one, not
     * copied there first and operated on in place: on a loop that inlines
     * the body, the copy was a second `mov` on the caller's accumulator
     * chain right after the argument's own, and a chain of eliminated movs
     * is not free on this core -- `|x| x + 7` under a hoisted closure guard
     * ran 15% slower than with the guard per-site. The entry itself is never
     * written. */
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
    /* `x - k` is `x + (-k)` in value; the operator is kept so the overflow
     * stub names the right one. */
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

/* OP_DUP's and OP_DUP2's copy of an entry: the same kind and the same facts
 * about it, in the next register. The facts travel because they are facts
 * about the VALUE, which both entries hold -- the predicted object type, the
 * ASCII-table string, the element exemplar, the pinned constant -- and the
 * local it was read from goes too, since the copy is that local's value as
 * much as the original is. The caller has settled every deferred entry and
 * synced the FP bank, so the value is in its own X register. */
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

/* Answered against the inlined body's own frame -- the CALLER's operand stack: a parameter is the
 * argument entry already sitting there, a bind pins whatever's on top. Reading these through the main switch would read the CALLER's local of the same number, a different variable entirely. */
bool inlineLocalOp(Emit *e, const uint8_t *code, int off) {
    uint8_t op = code[off];
    unsigned a = jaiReadU16(code + off + 1);
    if (a > JIT_MAX_SLOTS) return false;

    if (op == OP_BIND) {
        if (e->inlSlot[a] >= 0) {
            /* Straight-line code binds each `let` once. A second bind would
             * have to move the value into the pinned entry's register, and
             * that register may sit below something live. */
            e->whyNot = "an inlined body binding a local twice";
            return false;
        }
        /* Sound only when the bound value is the ONLY thing above the already-pinned region (`let x = expr`
     * as a statement) -- `let a, b = ..` would leave this entry the top for both binds, aliasing two slots to one register. Caught by measuring depth, not by trusting the shape. */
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
    /* A plain read: the next instruction either reads it through xHeldIn
     * or settles it at its top, as for any borrowed local. */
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

#endif /* __aarch64__ || __arm64__ */
