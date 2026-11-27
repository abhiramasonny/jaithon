/* jit_stack.c -- the operand-stack model: value and FP register banks, deferred
 * literals, and pushing, popping and signing stack entries. */

#include "vm/jit/jit_arm64.h"
/* For jaiJitFieldReadFor: which builtins are one load from their receiver. */
#include "vm/jit/jit_field_read.h"

#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <string.h>
#include "vm/jit/jit_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

/* Where entry 0 of the ordinary operand stack sits. Two answers, one rule: it
 * is x0 when the body proved nothing can clobber a caller-saved register while
 * it runs (see Emit::scratchValues), and otherwise the register just past the
 * locals, where it has always been. Every site that used to spell this sum out
 * by hand goes through here, so the two banks cannot disagree. */
static unsigned valueBankBase(const Emit *e) {
    if (e->scratchValues) return JIT_INL_BANK;
    return JIT_FIRST_SAVED + regBase(e) + (e->usesUpvalues ? 1u : 0u);
}

/* How many entries the operand stack may hold. The scratch bank is a fixed
 * nine; the callee-saved one is whatever the locals and the reserved registers
 * left behind. */
unsigned valueBankRoom(const Emit *e) {
    if (e->scratchValues) return e->scratchRoom;
    unsigned taken = regBase(e) + (e->usesUpvalues ? 1u : 0u);
    unsigned saved = taken < JIT_MAX_SAVED ? JIT_MAX_SAVED - taken : 0u;
    /* Split: `splitAt` entries in what is left of the callee-saved bank and
     * nine more above them. If the callee-saved half does not itself fit --
     * which the plan sized it not to, but `usesUpvalues` is decided later --
     * the answer is that smaller number, so the push declines rather than
     * running off the end of the bank. */
    if (e->splitAt != 0) {
        /* Less, in the loop tier, by whatever the hoists took off the top of
         * the scratch bank (see jitSplitHoistsOn). */
        unsigned room = JIT_SCRATCH_BANK_COUNT;
        if (e->osr && e->scratchRoom < room) room = e->scratchRoom;
        return saved < e->splitAt ? saved : e->splitAt + room;
    }
    return saved;
}

/* An inlined body needs its own bank only when the caller's is somewhere else.
 * Once the caller's operand stack is already x0..x8 the two are the SAME bank,
 * and restarting at x0 would overwrite the entries the call site is standing
 * on -- so the inlined entries simply continue the caller's numbering, which
 * `scratchValues` has already proved fits (probe.maxValueAll <= the bank). */
static bool inlineOwnBank(const Emit *e) {
    return e->inlining && !e->scratchValues && !e->inlShared;
}

/* Where entry `idx` of the ordinary (non-inlined) operand stack lives. One run
 * of registers unless the bank is split, in which case the entries at and above
 * `splitAt` continue in x0.. instead. Every site that used to write
 * `valueBankBase(e) + idx` says this now, so the split cannot be half-applied:
 * with splitAt == 0 the two are the same expression. */
unsigned valueBankReg(const Emit *e, unsigned idx) {
    if (e->splitAt != 0 && idx >= e->splitAt) {
        return JIT_INL_BANK + (idx - e->splitAt);
    }
    return valueBankBase(e) + idx;
}

unsigned valueXReg(const Emit *e, unsigned idx) {
    if (inlineOwnBank(e) && idx >= e->inlValueBase) {
        return JIT_INL_BANK + (idx - e->inlValueBase);
    }
    return valueBankReg(e, idx);
}

/* One past the top entry's register. Expressing it this way (not from the bottom) is what keeps
 * `pushReg(e) - 1` == "the entry just pushed" true across both register banks.
 *
 * Subtracting TWO or more from it is not safe under a split bank -- the entry
 * below the top may be in the other half -- so those sites name the entry they
 * mean, as `valueXReg(e, e->valueDepth - n)`. */
unsigned pushReg(const Emit *e) {
    if (e->valueDepth == 0) return valueXReg(e, 0);
    return valueXReg(e, e->valueDepth - 1) + 1;
}

unsigned fpRegAt(const Emit *e, unsigned idx) {
    if (inlineOwnBank(e) && idx >= e->inlValueBase) {
        return JIT_INL_FP_BANK + (idx - e->inlValueBase);
    }
    return JIT_FP_BANK + idx;
}

/* The d register entry `idx` is actually in: its own, or a borrowed local's. Every READ of a live FP
 * entry goes through this; writes keep naming fpRegAt, which is what a borrow releases back into. */
unsigned fpHeldIn(const Emit *e, unsigned idx) {
    if (e->fpBorrow & (1u << idx)) return e->fpBorrowReg[idx];
    return fpRegAt(e, idx);
}

void fpSyncOne(Emit *e, unsigned idx) {
    if (!(e->fpLive & (1u << idx))) return;
    unsigned d = fpHeldIn(e, idx);
    e->fpLive   &= ~(1u << idx);
    e->fpBorrow &= ~(1u << idx);
    emit(e, jaiA64FmovXD(valueXReg(e, idx), d));
}

/* A local's d register is about to be written, so every entry borrowing it
 * takes a copy of its own first. */
void fpReleaseHome(Emit *e, unsigned reg) {
    e->localEpoch++;        /* a home is about to change: see fpOperandReread */
    if (e->fpBorrow == 0 || reg == 0) return;
    for (unsigned i = 0; i < 32u; i++) {
        if ((e->fpBorrow & (1u << i)) == 0) continue;
        if (e->fpBorrowReg[i] != reg) continue;
        e->fpBorrow &= ~(1u << i);
        emit(e, jaiA64FmovDD(fpRegAt(e, i), reg));
    }
}

/* ...and the same for all of them, before anything records where the
 * interpreter should resume: the stub writes entries out of fpRegAt. */
void fpReleaseAll(Emit *e) {
    if (e->fpBorrow == 0) return;
    for (unsigned i = 0; i < 32u; i++) {
        if ((e->fpBorrow & (1u << i)) == 0) continue;
        e->fpBorrow &= ~(1u << i);
        emit(e, jaiA64FmovDD(fpRegAt(e, i), e->fpBorrowReg[i]));
    }
}

void fpSyncAll(Emit *e) {
    if (e->fpLive == 0) return;
    for (unsigned i = 0; i < 32u; i++) fpSyncOne(e, i);
}


unsigned fpOperand(Emit *e, unsigned idx) {
    if (e->fpBorrow & (1u << idx)) return e->fpBorrowReg[idx];
    unsigned d = fpRegAt(e, idx);
    if (!(e->fpLive & (1u << idx))) {
        /* xHeldIn, not valueXReg: a float entry that's a plain read of an X-resident local lives in THAT
         * register; reading its own would read whatever the bank last held. */
        emit(e, jaiA64FmovDX(d, xHeldIn(e, idx)));
    }
    return d;
}

/* JAITHON_JIT_FN_BIND_EARLY: the function tier's planned (spilled) frame has
 * d homes too, so a float operator feeding OP_BIND may write the home
 * directly there as well -- `dx = bi.x - bj.x` was an `fsub` into the bank
 * and an `fmov` out of it, five times an nbody pair. */
static bool earlyBindTier(const Emit *e) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_FN_BIND_EARLY");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return e->osr || (e->spilled && cached != 0);
}

/* JAITHON_JIT_WIDE_CARRY: the per-walk limits on carried and early-written
 * offsets (see JIT_MAX_CARRY), or the sixty-four and thirty-two they were. */
static bool jitWideCarry(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_WIDE_CARRY");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

unsigned jitCarryLimit(void) {
    return jitWideCarry() ? JIT_MAX_CARRY : 64u;
}

static unsigned jitHomeEarlyLimit(void) {
    return jitWideCarry() ? JIT_MAX_HOME_EARLY : 32u;
}

/* JAITHON_JIT_FP_REREAD: a float operator reads a still-current float local
 * from its d home rather than through the X copy OP_GET_LOCAL took. See
 * Emit::fpSrc. */
/* JAITHON_JIT_FTWO: `2.0 * x` as `x + x`. See Emit::fTwo. */
bool jitFTwo(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_FTWO");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

static bool jitFpReread(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_FP_REREAD");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

/* Entry `idx` was just pushed as an X copy of float local `slot`. */
void fpSrcNote(Emit *e, unsigned idx, unsigned slot) {
    if (idx >= 32u || slot > JIT_MAX_SLOTS || !jitFpReread()) return;
    e->fpSrc |= 1u << idx;
    e->fpSrcSlot[idx]  = (uint8_t)slot;
    e->fpSrcEpoch[idx] = e->localEpoch;
}

/* fpOperand for a float operator's operand. An entry that is still an
 * untouched copy of a float local is answered with the local's d home, so the
 * operator never waits on an `fmov d,x` of a value the home already holds.
 *
 * Why it is worth an arm: the copy is taken when the local is PUSHED, which for
 * an accumulator is before everything on the right-hand side -- `sum += f(i) *
 * v[j]` pushes `sum`, then the call, then the subscript. Anything there outside
 * the FP whitelist moves the bank to X, so the add read `sum` back through
 * `fmov d,x` and wrote it out through `fmov x,d`: two cross-register-file moves
 * on the loop-carried chain, about ten cycles against the add's three on this
 * machine. Reading the home here makes the chain the add alone.
 *
 * Sound because nothing but localOut/localOutFp (via noteSlotWrite) and
 * fpReleaseHome writes a d home, and each bumps localEpoch; a join clears
 * fpSrc outright (compileBody), and so does anything that rewrites an entry in
 * place. In the measuring pass the read is credited to the FP ledger -- the
 * bank this saves in -- so the plan gives the local a d home at all. */
unsigned fpOperandReread(Emit *e, unsigned idx) {
    if (idx < 32u && (e->fpSrc & (1u << idx)) != 0 &&
        (e->fpLive & (1u << idx)) == 0 && !e->fpOff &&
        e->fpSrcEpoch[idx] == e->localEpoch) {
        unsigned slot = e->fpSrcSlot[idx];
        if (slot <= JIT_MAX_SLOTS && e->localKind[slot] == SLOT_FLOAT &&
            !e->dynamicLocal[slot]) {
            noteSlotCost(e, slot, 0u, 3u);
            unsigned home = (e->osr || e->spilled) ? e->slotFpReg[slot] : 0u;
            if (home != 0) return home;
        }
    }
    return fpOperand(e, idx);
}

/* Entry `idx` has just been computed into v(16 + idx); its X register is now
 * stale until something asks for it. */
void fpClaim(Emit *e, unsigned idx) {
    e->fpLive |= 1u << idx;
    e->fpBorrow &= ~(1u << idx);
    e->fpSrc &= ~(1u << idx);
    e->fTwo &= ~(1u << idx);
}

void fpBorrowLocal(Emit *e, unsigned idx, unsigned reg) {
    e->fpLive |= 1u << idx;
    e->fpBorrow |= 1u << idx;
    e->fpBorrowReg[idx] = (uint8_t)reg;
}

/* Float op writing straight to a local's home instead of the bank + fmov (saves the trailing `fmov`
 * on every `*_BIND`). Safe only because the borrow release happens HERE, before the operator, not after in localOutFp -- a borrower wants the pre-operator value, and since arm64 reads sources before writing its destination, `sum += x` naming the home among its own sources is fine once the borrow is already released. No FP register on the local: bank returned unchanged, so callers see one shape either way. */
unsigned fpBindDest(Emit *e, unsigned slot, unsigned bank) {
    if (!earlyBindTier(e) || e->slotFpReg[slot] == 0) return bank;
    fpReleaseHome(e, e->slotFpReg[slot]);
    return e->slotFpReg[slot];
}

/* Fuses an OP_ADD/OP_SUB immediately followed by OP_BIND to a float local, by aiming the operator's
 * result straight at the local's home register instead of the bank + fmov. Only safe when nothing between them can deopt/branch into the gap (tracked via homeEarly, checked against fixups post-walk) and fpBindDest already gave the local sole ownership of the register. Returns 0 (ordinary path) otherwise. */
unsigned fpBindLookahead(Emit *e, const uint8_t *code, int next,
                                int stop, const ObjFunction *fn,
                                uint32_t *bindOffOut) {
    if (!earlyBindTier(e) || e->fpOff || e->inlining) return 0;
    if (e->homeEarlyCount >= jitHomeEarlyLimit()) return 0;
    if (next < stop && code[next] == OP_TYPE_GUARD) {
        /* Only the settled form: a guard that widens an int emits `scvtf` (making the entry an int, so this
         * arm is never reached); a guard naming any other type declines below. */
        if (next + 4 > stop) return 0;
        uint32_t idx = jaiReadU24(code + next + 1);
        if (idx >= (uint32_t)fn->chunk.constants.count) return 0;
        Value t = fn->chunk.constants.data[idx];
        if (!IS_STRING(t) || strcmp(AS_STRING(t)->chars, "float") != 0) return 0;
        next += 4;
    }
    if (next + 3 > stop || code[next] != OP_BIND) return 0;
    unsigned slot = jaiReadU16(code + next + 1);
    /* Deliberately NOT localInRange: that one counts a use for the register
     * allocator, and a slot merely peeked at has not been used. The bound it
     * would apply is applied here instead. */
    if (slot > JIT_MAX_SLOTS || slot >= e->locals) return 0;
    if (e->dynamicLocal[slot] || e->slotFpReg[slot] == 0) return 0;
    *bindOffOut = (uint32_t)next;
    return e->slotFpReg[slot];
}

/* ------------------------------------------------------------------ */
/* Deferred X entries: pending constants and borrowed locals            */
/* ------------------------------------------------------------------ */


bool anyDeferred(const Emit *e) {
    return (e->kPend | e->xBorrow) != 0;
}

/* Puts entry `idx` in its own register. Both forms are one instruction and neither touches NZCV
 * (movz/movk, or `orr xd,xzr,xs`), so this stays safe between a compare and the branch reading its flags. */
static void settleEntry(Emit *e, unsigned idx) {
    if (e->kPend & (1u << idx)) {
        e->kPend &= ~(1u << idx);
        emitConst64(e, valueXReg(e, idx), e->kPendVal[idx]);
        return;
    }
    if (e->xBorrow & (1u << idx)) {
        unsigned src = e->xBorrowReg[idx];
        e->xBorrow &= ~(1u << idx);
        emit(e, jaiA64MovX(valueXReg(e, idx), src));
    }
}

void settleAll(Emit *e) {
    if (!anyDeferred(e)) return;
    for (unsigned i = 0; i < 32u; i++) settleEntry(e, i);
}

/* Register entry `idx` may be READ from. A borrow answers with the local's own register for free; a
 * pending constant must first be materialised -- exactly the instruction deferral was avoiding -- so an arm that can fold checks kPend before calling this. */
unsigned xHeldIn(Emit *e, unsigned idx) {
    if (e->xBorrow & (1u << idx)) return e->xBorrowReg[idx];
    if (e->kPend & (1u << idx)) settleEntry(e, idx);
    return valueXReg(e, idx);
}

/* The pending literal on top, when it fits the imm12 both `adds` and `subs`
 * take. Reports it without consuming it: the caller folds only once it knows
 * the rest of the shape allows it. */
bool pendingImm12(const Emit *e, unsigned idx, int64_t *out) {
    if ((e->kPend & (1u << idx)) == 0) return false;
    int64_t k = e->kPendVal[idx];
    if (k < -4095 || k > 4095) return false;
    *out = k;
    return true;
}

/* `rn - k`, flags only, in one instruction. A negative `k` becomes `cmn`,
 * which subtracts it just as exactly -- the same trick OP_INC_LOCAL uses for a
 * negative step, and for the same reason: both forms set V for the operation
 * actually performed. */
void emitCmpImm(Emit *e, unsigned rn, int64_t k) {
    if (k >= 0) emit(e, jaiA64SubsXImm(31, rn, (unsigned)k));
    else        emit(e, jaiA64AddsXImm(31, rn, (unsigned)(-k)));
}

/* `rd = rn + k` for OP_ADD, `rd = rn - k` for OP_SUB, with V set for the sum
 * or difference that was actually asked for. */
void emitAddSubImm(Emit *e, unsigned rd, unsigned rn, int64_t k,
                          bool subtract) {
    bool down = subtract ? (k >= 0) : (k < 0);
    unsigned m = (unsigned)(k >= 0 ? k : -k);
    if (down) emit(e, jaiA64SubsXImm(rd, rn, m));
    else      emit(e, jaiA64AddsXImm(rd, rn, m));
}

bool pushValue3(Emit *e, SlotKind kind, uint32_t shape, ObjClass *klass,
                       Value seen, int fromLocal) {
    if (e->depth >= JIT_MAX_STACK) {
        e->whyNot = "the operand stack is deeper than the model allows";
        return false;
    }
    /* SLOT_MAYBE_OBJ lives only between a merge of two returns and the entry
     * point that rebuilds a Value from it. Keeping it off the operand stack is
     * what makes it a small change: every site that reads an entry's kind --
     * the field reads, the invokes, the arm that treats SLOT_MAYBE_INST as an
     * instance once it has compared against null -- is then unreachable for it
     * by construction, rather than by ninety separate arguments. Enforced here
     * so a future producer gets a refusal and not a miscompile. */
    if (kind == SLOT_MAYBE_OBJ && !jitMaybeObjStackOn()) {
        e->whyNot = "an object-or-null on the operand stack";
        return false;
    }
    /* SLOT_DYNAMIC is a return kind and nothing else. It does not fit the
     * four bits a stack signature packs a kind into, no ladder in either tier
     * has an arm for it, and its tag lives in x1 rather than anywhere a stack
     * entry's does. Refused here so it can never be pushed by any producer. */
    if (kind == SLOT_DYNAMIC) {
        e->whyNot = "a dynamic return kind on the operand stack";
        return false;
    }
    if (!e->measuring && inlineOwnBank(e) &&
        e->valueDepth + 1u - e->inlValueBase > JIT_SCRATCH_BANK_COUNT) {
        e->whyNot = "an inlined body wants more registers than a call leaves free";
        return false;
    }
    if (!e->measuring && !inlineOwnBank(e) &&
        e->valueDepth + 1 > valueBankRoom(e)) {
        e->whyNot = "more live values than there are callee-saved registers";
        return false;
    }
    e->stackShape[e->depth] = shape;
    e->stackClass[e->depth] = klass;
    e->stackSeen[e->depth]  = seen;
    e->stackLocal[e->depth] = fromLocal;
    e->stackLocalEpoch[e->depth] = e->localEpoch;
    e->stackAscii[e->depth] = false;
    e->stackNullLit[e->depth] = false;
    e->stackUnit[e->depth]  = false;
    e->stackPinned[e->depth] = false;
    e->stackMixed[e->depth] = false;   /* OP_GET_ITER sets it after the push */
    e->stackObjType[e->depth] = 0;
    e->stackElem[e->depth] = NULL_VAL;
    e->stackElemDecl[e->depth] =
        (fromLocal >= 0 && fromLocal <= (int)JIT_MAX_SLOTS)
            ? e->localElemDecl[fromLocal] : 0;
    e->stackObjType[e->depth] =
        (fromLocal >= 0 && fromLocal <= (int)JIT_MAX_SLOTS)
            ? e->localObjType[fromLocal] : 0;
    e->stack[e->depth++] = kind;
    e->fpLive   &= ~(1u << e->valueDepth);
    e->fpBorrow &= ~(1u << e->valueDepth);
    e->fpSrc    &= ~(1u << e->valueDepth);
    e->kPend    &= ~(1u << e->valueDepth);
    e->kKnown   &= ~(1u << e->valueDepth);
    e->fTwo     &= ~(1u << e->valueDepth);
    e->xBorrow  &= ~(1u << e->valueDepth);
    e->idxKnown &= ~(1u << e->valueDepth);
    e->valueDepth++;
    /* An inlined body's entries are not in the caller's bank, so they do not
     * widen its save set -- which is the whole reason they fit. */
    if (e->valueDepth > e->maxValue &&
        !(e->inlining && !e->inlShared && e->valueDepth > e->inlValueBase)) {
        e->maxValue = e->valueDepth;
    }
    /* The same number counted the other way: how wide the stack gets when the
     * inlined entries are NOT given a bank of their own. That is the question
     * "may this body's values live in x0..x8" asks, and maxValue cannot answer
     * it -- it deliberately stops counting at the inline boundary. */
    if (e->valueDepth > e->maxValueAll) e->maxValueAll = e->valueDepth;
    return true;
}

bool pushValue(Emit *e, SlotKind kind, uint32_t shape, ObjClass *klass) {
    return pushValue3(e, kind, shape, klass, NULL_VAL, -1);
}

/* The kind a field is known to hold, or SLOT_SELF for "not known". Trusting an
 * answer here is skipping a tag guard, so what makes it safe is not this
 * lookup but the four things that retire an entry: recordFieldStore below,
 * plus forgetFieldKinds (a call, a branch target) and forgetFieldKindsOfLocal
 * (a write to the local named). */
SlotKind knownFieldKind(const Emit *e, int local, uint16_t field) {
    if (local < 0) return SLOT_SELF;
    for (unsigned i = 0; i < e->knownCount; i++) {
        if (e->known[i].local == local && e->known[i].field == field) {
            return e->known[i].kind;
        }
    }
    return SLOT_SELF;
}

/* Records a store and drops what any OTHER receiver claimed about the same field: two locals can
 * alias the same object, so a store through one must retire the other's knowledge of it. */
void recordFieldStore(Emit *e, int local, uint16_t field, SlotKind kind) {
    unsigned out = 0;
    for (unsigned i = 0; i < e->knownCount; i++) {
        if (e->known[i].field == field) continue;
        e->known[out++] = e->known[i];
    }
    e->knownCount = out;
    if (local < 0) return;
    if (e->knownCount >= 16) return;
    e->known[e->knownCount].local = local;
    e->known[e->knownCount].field = field;
    e->known[e->knownCount].kind  = kind;
    e->knownCount++;
}

/* JAITHON_JIT_FIELD_READ_MEMO: a field read whose tag guard passed is
 * remembered like a store, so the next read of it through the same local
 * along the same edge skips the guard -- and a store of the same kind there
 * skips writing a tag the field already has. */
bool jitFieldReadMemoOn(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_FIELD_READ_MEMO");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

/* Entry `depthIdx` was read from a local that has not been written since, so
 * the object in its register is the one the local holds. A memo keyed on the
 * local is only true of that object: `b.x += (if c { b = o; 1.0 } else {..})`
 * stores through the OLD `b`, and remembering the store against `b` would let
 * a later `b.x` skip the guard on `o`. */
bool stackLocalCurrent(const Emit *e, unsigned depthIdx) {
    if (depthIdx >= e->depth || e->stackLocal[depthIdx] < 0) return false;
    return e->stackLocalEpoch[depthIdx] == e->localEpoch;
}

/* A read is a fact about the object, not a change to it, so unlike a store it
 * retires nothing another receiver claimed: an alias read the same memory and
 * saw the same tag. Scalars only -- the kinds a later read can replay with no
 * sample behind them (see recordFieldStore's caller for why OBJ is not). The
 * retirement rules are the store's: a store of this field through anything,
 * a write of the local, a call out, a join. */
void recordFieldRead(Emit *e, int local, uint16_t field, SlotKind kind) {
    if (local < 0 || !jitFieldReadMemoOn()) return;
    if (kind != SLOT_INT && kind != SLOT_FLOAT && kind != SLOT_BOOL) return;
    for (unsigned i = 0; i < e->knownCount; i++) {
        if (e->known[i].local == local && e->known[i].field == field) {
            e->known[i].kind = kind;
            return;
        }
    }
    if (e->knownCount >= 16) return;
    e->known[e->knownCount].local = local;
    e->known[e->knownCount].field = field;
    e->known[e->knownCount].kind  = kind;
    e->knownCount++;
}

bool pushSelf(Emit *e) {
    if (e->depth >= JIT_MAX_STACK) return false;
    e->stackAscii[e->depth] = false;
    e->stackNullLit[e->depth] = false;
    e->stackUnit[e->depth]  = false;
    e->stackPinned[e->depth] = false;
    e->stackMixed[e->depth] = false;   /* OP_GET_ITER sets it after the push */
    e->stackObjType[e->depth] = 0;
    e->stackElem[e->depth] = NULL_VAL;
    e->stackElemDecl[e->depth] = 0;
    e->stack[e->depth++] = SLOT_SELF;
    return true;
}

/* Retire every proof about an operand-stack entry -- "came out of the ASCII
 * table", "is a variant's shared unit value" and "is the null literal" alike.
 * See Emit::stackAscii. */
void clearStackProofs(Emit *e) {
    for (unsigned i = 0; i < JIT_MAX_STACK; i++) {
        e->stackAscii[i]   = false;
        e->stackUnit[i]    = false;
        e->stackNullLit[i] = false;
    }
}

bool anyStackProof(const Emit *e) {
    for (unsigned i = 0; i < e->depth; i++) {
        if (e->stackAscii[i] || e->stackUnit[i] || e->stackNullLit[i]) {
            return true;
        }
    }
    return false;
}

/* Pop an entry that has already been read out of its FP register, or that was
 * never in one. Only the float paths may call this; everything else goes
 * through popValue, which materialises first. */
bool popValueRaw(Emit *e, unsigned *reg, SlotKind *kind) {
    if (e->depth == 0 || !holdsRegister(e->stack[e->depth - 1])) return false;
    e->depth--;
    e->valueDepth--;
    e->fpLive   &= ~(1u << e->valueDepth);
    e->fpBorrow &= ~(1u << e->valueDepth);
    e->fpSrc    &= ~(1u << e->valueDepth);
    e->kPend    &= ~(1u << e->valueDepth);
    e->kKnown   &= ~(1u << e->valueDepth);
    e->fTwo     &= ~(1u << e->valueDepth);
    e->xBorrow  &= ~(1u << e->valueDepth);
    e->idxKnown &= ~(1u << e->valueDepth);
    if (kind != NULL) *kind = e->stack[e->depth];
    *reg = valueXReg(e, e->valueDepth);
    return true;
}

/* Pops, reporting the register the value is ACTUALLY in -- a borrowed entry reports the local's own
 * register, removing the copy, since every arm reads one register and writes `pushReg(e)-1`. No arm writes back into a popped register; the whitelist is what keeps that true. */
bool popValue(Emit *e, unsigned *reg, SlotKind *kind) {
    if (e->depth == 0 || !holdsRegister(e->stack[e->depth - 1])) return false;
    fpSyncOne(e, e->valueDepth - 1);
    unsigned held = xHeldIn(e, e->valueDepth - 1);
    if (!popValueRaw(e, reg, kind)) return false;
    *reg = held;
    return true;
}

/* Removes the callee entry a builtin leaves under its result. That entry holds
 * no register, so copying the result's entry down over it and shortening the
 * stack leaves the result on top, still in the register it was computed into. */
void dropCalleeEntry(Emit *e) {
    /* Every caller has just rewritten the top entry in place (a builtin's
     * result in its argument's register), so it no longer copies a local. */
    if (e->valueDepth > 0) {
        e->fpSrc &= ~(1u << (e->valueDepth - 1));
        e->fTwo  &= ~(1u << (e->valueDepth - 1));
    }
    e->stack[e->depth - 2]      = e->stack[e->depth - 1];
    e->stackShape[e->depth - 2] = 0;
    e->stackClass[e->depth - 2] = NULL;
    e->stackSeen[e->depth - 2]  = NULL_VAL;
    e->stackLocal[e->depth - 2] = -1;
    /* The proofs travel down with the entry they are about. Leaving them
     * behind would let a claim made about the callee slot be read as one
     * about the result that replaced it. */
    e->stackAscii[e->depth - 2] = e->stackAscii[e->depth - 1];
    e->stackUnit[e->depth - 2]  = e->stackUnit[e->depth - 1];
    e->stackObjType[e->depth - 2] = e->stackObjType[e->depth - 1];
    e->stackElem[e->depth - 2] = e->stackElem[e->depth - 1];
    e->stackElemDecl[e->depth - 2] = e->stackElemDecl[e->depth - 1];
    e->depth--;
}

/* Depth and the kind of every entry, in one word. Registers are assigned from
 * the depth and instructions are chosen from the kinds, so a join reached with
 * either one different is a join this tier cannot compile. */
int64_t stackSignatureAt(const Emit *e, unsigned depth) {
    unsigned mode = jitJoinMode();
    if (mode == 0) {
        int64_t sig = (int64_t)(depth & 0xfu);
        for (unsigned i = 0; i < depth && i < 9; i++) {
            sig |= (int64_t)((uint32_t)e->stack[i] & 3u) << (4 + 2 * i);
        }
        return sig;
    }
    /* depth 5 bits, valueDepth 5 bits, then the WHOLE kind of each of the
     * first thirteen entries in 4 bits each -- 62 bits, and positive. */
    int64_t sig = (int64_t)(depth & 0x1fu);
    if (mode >= 2) {
        unsigned seen = 0;
        for (unsigned i = 0; i < depth; i++) {
            if (holdsRegister(e->stack[i])) seen++;
        }
        sig |= (int64_t)(seen & 0x1fu) << 5;
    }
    for (unsigned i = 0; i < depth && i < 13; i++) {
        sig |= (int64_t)((uint32_t)e->stack[i] & 0xfu) << (10 + 4 * i);
    }
    return sig;
}

int64_t stackSignature(const Emit *e) {
    return stackSignatureAt(e, e->depth);
}

#endif /* __aarch64__ || __arm64__ */
