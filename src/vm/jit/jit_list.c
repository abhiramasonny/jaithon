/* jit_list.c -- list element access: storage dispatch, bounds normalisation and
 * the overflow exits. */

#include "vm/jit/jit_arm64.h"
/* For jaiJitFieldReadFor: which builtins are one load from their receiver. */
#include "vm/jit/jit_field_read.h"
/* For jaiBuiltinMethod: resolving `xs.len()` to a native needs the runtime's name table. */
/* For jaiOpBranchOperandAt: says which opcodes carry a branch target. */
#include "vm/bytecode/verify.h"

#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <string.h>
#include "vm/jit/jit_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

/* Proves the list in `rList` is still the boxed Value[] every element access
 * below is emitted against. An unboxed `list[int]` packs its elements eight
 * bytes apart with no tag, so a body compiled for the boxed layout would read
 * two of them as one tagged pair -- and the storage is a property of the LIST,
 * not of the slot, so nothing the walk knows can rule it out.
 *
 * Two instructions, on the boxed path as well. The loop tier pins the storage
 * per slot instead and jaiJitEnterOsr proves it once at entry (JaiOsrForm::
 * kinds), so the sites that can name their slot skip this entirely; this is
 * for the ones that cannot -- a nested iterator's source, a list reached
 * through a field, anything the function tier subscripts. */
void emitListBoxedGuard(Emit *e, unsigned rList, unsigned scratch) {
    emit(e, jaiA64LdrByte(scratch, rList, (unsigned)offsetof(ObjList, stg)));
    emit(e, jaiA64SubsXImm(31, scratch, LIST_STORE_BOXED));
    branchOnDeopt(e, JAI_A64_NE);
}


/* The ListStore a site may emit its element accesses against, and whatever
 * guard makes that true.
 *
 * A slot the loop tier pinned needs no runtime check at all -- jaiJitEnterOsr
 * proved it at entry, the same way it proves an instance slot's class, so the
 * stride below is right before the body starts. Anything the walk cannot name
 * a slot for -- a list reached through a field, a temporary, anything the
 * function tier subscripts -- is proved here instead, and BOXED is the only
 * answer those two instructions accept. */
/* The one unboxed storage a list holding a `vk` could have. BOXED means there
 * is no other possibility: a list of instances, strings or lists is boxed and
 * nothing else, so those sites need no second arm. */
uint8_t listAltFor(SlotKind vk) {
    switch (vk) {
    case SLOT_INT:   return (uint8_t)LIST_STORE_I64;
    case SLOT_FLOAT: return (uint8_t)LIST_STORE_F64;
    case SLOT_BOOL:  return (uint8_t)LIST_STORE_U8;
    default:         return (uint8_t)LIST_STORE_BOXED;
    }
}

/* Decides between the three ways a site can know its storage, and emits
 * whatever guard the chosen one owes.
 *
 * PINNED. The loop tier sampled the storage from the live frame and
 * jaiJitEnterOsr proves it at entry, the way it proves an instance slot's
 * class. One arm, no test, no tag check: this is the whole point of the
 * unboxing, and it is where the 1.3-1.5x lives.
 *
 * PROVED. Nothing pinned it, and no unboxed storage could hold a `vk` anyway
 * (a list of instances). Two instructions say BOXED or deoptimise. BOXED is
 * nearly a fact that stays true -- `stg` moves towards boxed, except for an
 * untyped list of one scalar kind growing past its first eight
 * (jaiListShapeOnGrow), and a list that long being handed an object is rare
 * enough to leave to the deopt.
 *
 * DISPATCHED. Nothing pinned it and two storages are possible. Emitting the
 * boxed arm behind a deopt guard is what the first version did, and it is
 * ruinous rather than merely slower: the guard fails on EVERY access, and each
 * failure leaves the compiled loop and re-enters it. `var f: list[bool] = []`
 * at the top of a loop body is enough to arrange it -- the slot is written, so
 * nothing pins it -- and building a 300k sieve thirty times went from 80ms to
 * 300ms. Two arms and one compare cost four instructions and never leave. */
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
    /* PINNED AT AN INLINE'S ENTRY: a list parameter of a loop-bearing
     * inline, whose storage the entry checked (inlineLoopCall). Only for the
     * kind that storage holds, so the arm's own kind check cannot refuse. */
    if (e->inlHomes && slot >= 0 && slot <= (int)JIT_MAX_SLOTS &&
        e->homeStgPin[slot] &&
        (e->homeStg[slot] == LIST_STORE_BOXED ||
         listStgKind(e->homeStg[slot]) == vk)) {
        a.stg = e->homeStg[slot];
        a.alt = a.stg;
        a.dynamic = false;
        return a;
    }
    /* PINNED AT THE HOIST. Not proved at entry, but at the head of the loop
     * this access sits in, by emitHoistsAt -- see jitHoistPinOn. */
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

/* Opens the runtime test. Returns the index of the placeholder branch, or -1
 * when the access is static and no second arm follows.
 *
 * Tests for `alt` EXACTLY, not merely for "not boxed". `alt` is the storage a
 * list holding a `vk` would have -- it is a prediction, not a reading, and the
 * list is free to have a third one. `xs[i] = 3` on a `list[bool]` predicts I64
 * from the value's kind while the array is one byte per element, and an
 * eight-byte store at `i << 3` then runs off the end of it. So the third case
 * deoptimises: the interpreter's jaiListPut de-specialises or raises, which is
 * an answer this cannot emit inline. */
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

/* Closes the first arm and opens the second. Returns the join placeholder. */
int listDispatchElse(Emit *e, int skip) {
    int join = (int)e->count;
    emit(e, jaiA64B(0));
    e->code[skip] = jaiA64BCond(JAI_A64_EQ, (int32_t)((int)e->count - skip));
    return join;
}

void listDispatchEnd(Emit *e, int join) {
    e->code[join] = jaiA64B((int32_t)((int)e->count - join));
}


/* log2 of the element stride: a boxed Value is sixteen bytes, an int or a
 * double eight, a bool one. */
unsigned listStgShift(uint8_t stg) {
    switch ((ListStore)stg) {
    case LIST_STORE_I64:
    case LIST_STORE_F64: return 3;
    case LIST_STORE_U8:  return 0;
    case LIST_STORE_BOXED: break;
    }
    return 4;
}

/* The SlotKind every element of an unboxed store has. The storage IS the type,
 * which is most of what the unboxing buys: the boxed path spends a load, a
 * compare and a branch per element proving what this knows statically. */
SlotKind listStgKind(uint8_t stg) {
    switch ((ListStore)stg) {
    case LIST_STORE_I64: return SLOT_INT;
    case LIST_STORE_F64: return SLOT_FLOAT;
    case LIST_STORE_U8:  return SLOT_BOOL;
    case LIST_STORE_BOXED: break;
    }
    return SLOT_OPAQUE;
}

/* The same store with the base and index named, for the subscript arm, whose
 * items pointer may be a hoisted register rather than JIT_SCRATCH_C. */
void emitElemStoreAt(Emit *e, uint8_t stg, unsigned rItems,
                            unsigned rIdx, unsigned vtag, unsigned rVal) {
    emit(e, jaiA64AddXLsl(JIT_SCRATCH_C, rItems, rIdx, listStgShift(stg)));
    if (stg == LIST_STORE_BOXED) {
        emit(e, jaiA64MovzX(JIT_SCRATCH_A, vtag, 0));
        emit(e, jaiA64StrW(JIT_SCRATCH_A, JIT_SCRATCH_C, 0));
        emit(e, jaiA64StrX(rVal, JIT_SCRATCH_C, 8));
    } else if (stg == LIST_STORE_U8) {
        emit(e, jaiA64StrByte(rVal, JIT_SCRATCH_C, 0));
    } else {
        emit(e, jaiA64StrX(rVal, JIT_SCRATCH_C, 0));
    }
}

/* One element store, at whatever width `stg` says, from JIT_SCRATCH_C (items)
 * and JIT_SCRATCH_A (index). Leaves JIT_SCRATCH_C pointing at the element. */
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
        /* A double's bits and an int's are both the whole register: the tier
         * keeps a SLOT_FLOAT payload in an X register exactly as the boxed
         * store did. */
        emit(e, jaiA64StrX(rVal, JIT_SCRATCH_C, 0));
    }
}


/* items+count via one ldp: rCount comes back as `count | capacity << 32` (the two int32s share the
 * pair's second doubleword), so every reader must use the uxtw forms. Layout is asserted below, not assumed -- a field reordered in object.h would load a pointer as a count and index off the end of the array. */
void emitListHeader(Emit *e, unsigned rList, unsigned rItems,
                           unsigned rCount) {
    _Static_assert(offsetof(ObjList, count) == offsetof(ObjList, items) + 8,
                   "ObjList.count must follow items for the ldp");
    _Static_assert(offsetof(ObjList, capacity) == offsetof(ObjList, count) + 4,
                   "ObjList.capacity must share the count's doubleword");
    emit(e, jaiA64LdpOff(rItems, rCount, rList,
                         (int32_t)offsetof(ObjList, items)));
}

/* Normalises the index and bounds-checks it in one unsigned compare: a negative index is a huge
 * unsigned value and fails the same test as one past the end. `countW` means rCount's low half only, as an ObjList header `ldp` leaves it (`count | capacity << 32`) -- every read goes through uxtw; an ObjString length (no capacity above it) passes false and uses the plain register form instead. */
void emitBoundsNormalise(Emit *e, unsigned rIdx, unsigned rCount,
                                unsigned rOut, bool countW) {
    emit(e, jaiA64MovX(rOut, rIdx));
    emit(e, countW ? jaiA64SubsXUxtw(31, rOut, rCount)
                   : jaiA64SubsXReg(31, rOut, rCount));
    /* In range is the common case, and below it was a TAKEN branch -- the
     * `b.lo` over the negative-index arm -- on every list access the loop
     * head had not proved. Out of line instead (jitBoundsColdOn): in range
     * falls through, and only a negative or out-of-range index leaves for the
     * arm, which adds the count, checks again, and comes back or deoptimises
     * from the record taken here. */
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
    /* Skip length used to be hand-counted (four instructions) -- branchOnDeopt may itself emit an FP-
     * borrow release, and one extra instruction inside the span turned the skip into a jump onto the bail branch (same matrix_mul `sum`-from-nothing bug as deoptRecordAt). Measured with `e->count`, so it can't rot. */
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

/* An overflow stub reads no operand-stack entry -- it raises -- so the entries
 * do NOT have to be in their X homes to branch to one. The fpSyncAll it used
 * to do was pure hot-path cost: in a float expression carrying an int guard
 * through it (a stencil's `mid[j-1]`), each one wrote every live float out and
 * the next use read it back, four cross-bank fmovs sitting in the middle of the
 * accumulate chain. A join (branchTo) and a deopt record are different and
 * still settle -- the first because the other edge must agree, the second
 * because the record is read.
 *
 * There used to be a `branchOnCondition` here that took a body to its BAIL
 * block on a condition, and one arm used it: an indirect call whose callee
 * came back with a non-zero verdict. That arm takes a deopt at the call offset
 * now (see it for why a bail was unsound in the OSR tier), which leaves the
 * entry stack-limit guard as the only thing that can reach the bail block --
 * and that fires before a single body instruction runs. So a bail can no
 * longer follow a write of any kind, and the `bailAfterWrite` decline that
 * guarded against it went with the function. */

/* `cond` isn't always VS: adds/subs set the overflow flag, but the multiply test compares the
 * product's high half against the low half's replicated sign, so its answer is NE -- routing multiply through VS meant its overflow was never detected (4 * 2^62 silently came back as 0). */
void branchOnOverflow(Emit *e, unsigned which, unsigned cond) {
    if (e->fixupCount >= JIT_MAX_FIXUPS) { e->failed = true; return; }
    /* Inside a `try` the overflow stub's raise would unwind past the region
     * that should have caught it (see Emit::inProtected). Resume at this
     * instruction instead: the interpreter re-executes it, overflows too, and
     * raises with a frame and an ip that name the right handler. The deopt
     * record IS read, so that path settles the FP bank; the overflow stub is
     * not, which is why the unconditional fpSyncAll above it is gone. */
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

/* Where an integer arm that can overflow computes its result.
 *
 * Inside a `try` the overflow guard resumes at the instruction (see
 * branchOnOverflow), so the result must not have reached its home yet -- the
 * interpreter would otherwise apply the operation a second time on top of the
 * wrapped value, and `total += x` inside a caught `try` would come back wrong.
 * A scratch keeps every canonical register untouched until the guard is past;
 * the copy out is a `mov`, which §5 of the roadmap prices at zero on this core,
 * and it only appears inside a protected region at all. */
unsigned ovfDest(const Emit *e, unsigned home) {
    return e->inProtected ? JIT_SCRATCH_B : home;
}

/* Whether a raise that leaves compiled code with the exception pending can be
 * emitted here. It cannot inside a `try`: the effects already happened, so the
 * site cannot resume at its instruction the way an overflow can, and the
 * unwinder would consult an offset outside the protected region. Declines --
 * which is exactly what the whole function did before OP_GET_EXC had a deopt,
 * so no shape that used to compile stops. */
bool raiseExitAllowed(Emit *e, const char *what) {
    if (!e->inProtected) return true;
    e->whyNot = what;
    e->failed = true;
    return false;
}

/* The condition to branch on when the comparison is FALSE: the opcode jumps
 * over the taken side, `if (!taken) ip += offset`. */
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
