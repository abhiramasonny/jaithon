/* jit_func.c -- the local-slot model: emitting words, where each local lives,
 * reading and writing locals through their X and FP homes, and what is known
 * about each local's kind and contents. */

#include "vm/jit/jit_arm64.h"
/* For jaiJitFieldReadFor: which builtins are one load from their receiver. */
#include "vm/jit/jit_field_read.h"
/* For jaiBuiltinMethod: resolving `xs.len()` to a native needs the runtime's name table. */
/* For jaiOpBranchOperandAt: says which opcodes carry a branch target. */

#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <string.h>
#include "vm/jit/jit_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

/* Off puts the refusal back, so the declared-element route can be measured
 * against the sample-only one in the same binary. */
bool elemDeclOn(void) {
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("JAITHON_JIT_ELEM_DECL");
        on = (e != NULL && e[0] == '0') ? 0 : 1;
    }
    return on != 0;
}

/* A SlotKind's name, for JAI_JIT_WHY. Several refusals used to print the raw
 * enumerator ("the container is kind 13, not a list"), which names the one
 * thing a reader of the message cannot look up. */
const char *slotKindName(SlotKind k) {
    switch (k) {
    case SLOT_INT:        return "int";
    case SLOT_FLOAT:      return "float";
    case SLOT_INST:       return "instance";
    case SLOT_MAYBE_INST: return "instance-or-null";
    case SLOT_MAYBE_OBJ:  return "object-or-null";
    case SLOT_SELF:       return "self";
    case SLOT_OPAQUE:     return "opaque";
    case SLOT_CLOSURE:    return "closure";
    case SLOT_CLASS:      return "class";
    case SLOT_FUNC:       return "function";
    case SLOT_NATIVE:     return "builtin";
    case SLOT_ITER:       return "iterator";
    case SLOT_BOOL:       return "bool";
    case SLOT_NULL:       return "null";
    case SLOT_OBJ:        return "object";
    case SLOT_LIST:       return "list";
    case SLOT_VREF:       return "sunk instance";
    case SLOT_DYNAMIC:    return "dynamic";
    }
    return "an unnamed kind";
}

bool holdsRegister(SlotKind k) {
    return k != SLOT_SELF && k != SLOT_CLASS && k != SLOT_FUNC &&
           k != SLOT_NATIVE && k != SLOT_VREF;
}

void emit(Emit *e, uint32_t word) {
    if (e->count >= JIT_MAX_INSTS) {
        /* Named, because it said nothing at all: with no reason set,
         * declineReason falls back to the bare name of the last opcode, so a
         * body that outgrew the buffer was reported as refusing at whatever
         * instruction it happened to be on. */
        e->whyNot = "the body needs more instructions than the buffer holds";
        e->failed = true;
        return;
    }
    /* BLR Xn or BL: a call out of the body. */
    if ((word & 0xfffffc1fu) == 0xd63f0000u ||
        (word & 0xfc000000u) == 0x94000000u) {
        if (e->callExempt) e->callExempt = false;
        else e->mayCollect = true;
    }
    e->code[e->count++] = word;
}

/* OSR reserves only the slots pointer plus (for a range loop) the iterator's index and limit --
 * not the ObjIter or the start, which are folded in via a prologue bias. Bias is sound only while start+limit fits int64; jaiJitEnterOsr refuses entry otherwise since that's a property of the iterator, not the code. */
unsigned osrReserved(const Emit *e) {
    unsigned acc = e->accWanted ? 1u : 0u;
    if (!e->hasIter) return 1u + acc;
    if (e->iterKind == 1) return 3u + acc;
    /* A pair head -- dict items (3) or a list of 2-tuples (4) -- keeps the
     * ObjIter and nothing else. The enumerate head (5) is a pair head too but
     * not one of these: it walks its snapshot off the same iterator, index,
     * limit and list registers a plain list head uses, so it falls through to
     * the same reservation. */
    if (e->iterKind == 3 || e->iterKind == 4) return 2u + acc;
    return 5u + acc;
}

/* The comprehension accumulator's register: the LAST of the reserved block, so
 * the named ones (JIT_SLOTS_REG and friends) keep their fixed offsets whatever
 * the head kind reserves. Only meaningful when e->accWanted. */
unsigned osrAccReg(const Emit *e) {
    return JIT_FIRST_SAVED + osrReserved(e) - 1u;
}

unsigned regBase(const Emit *e) {
    if (e->osr) return osrReserved(e) + e->xLocals;
    return e->spilled ? e->xLocals : e->locals;
}

static unsigned localReg(const Emit *e, unsigned slot) {
    if (e->osr || e->spilled) return e->slotXReg[slot];
    return JIT_FIRST_SAVED + (slot - e->base);
}

/* Sixteen bytes per slot, not eight: the tag travels with the value so a local whose kind varies can
 * be read behind a guard. Every slot keeps a frame home even with a register too -- dense layout costs one multiply instead of a table, and the wasted words are nothing against the 4095-byte frame limit. */
unsigned localFrameOff(const Emit *e, unsigned slot) {
    return e->localsFrameOffset + (slot - e->base) * 16u;
}

/* A frame home only needs a stored tag when something will READ it: a fixed-kind slot's tag is
 * rebuildable by the deopt stub from the kind, cutting a spilled write from three instructions to one. Only a dynamic slot (kind disagrees across paths) has a runtime tag, and only its reads check it. */
bool localTagInFrame(const Emit *e, unsigned slot) {
    return e->dynamicLocal[slot];
}

/* Per-access instruction savings from giving `slot` a register instead of a frame home, accumulated
 * by the accessors during the measuring pass and weighted by loop nesting. Zero-saving slots are excluded outright, not just ranked last -- otherwise a tie-break could hand a register to a slot the loop never touches, paying a prologue write for nothing.
 *
 * Both tiers feed this, but with their OWN instruction counts, which is why the
 * numbers at the call sites differ rather than the mechanism. A function-tier
 * frame home is a bare payload word for every slot the plan will consider (only
 * a dynamic slot stores a tag, and a dynamic slot never gets a register), so a
 * write costs one `str` there and makes a weak case for a register -- weak
 * enough that a float write makes none at all, see localOutFp. An OSR home is
 * the INTERPRETER's own Value slot, so the same write stores tag and payload
 * both and costs three; in OSR a write is worth as much as two reads. Ranking
 * OSR on the function tier's numbers would therefore under-rank exactly the
 * write-heavy loop variables OSR exists to speed up. */
void noteSlotCost(Emit *e, unsigned slot, unsigned saveX,
                  unsigned saveFp) {
    /* A loop-bearing inline's homes are real slots competing for the same
     * registers; inlineLoopCall swaps in the callee's loop depths. */
    if (!e->measuring || (e->inlining && !e->inlHomes)) return;
    if (slot > JIT_MAX_SLOTS) return;
    unsigned w = 1u;
    if (e->loopDepth != NULL && e->curOffset < e->loopDepthCount) {
        unsigned d = e->loopDepth[e->curOffset];
        if (d > 6u) d = 6u;
        w = 1u << (2u * d);
    }
    e->slotSaveX[slot]  += w * saveX;
    e->slotSaveFp[slot] += w * saveFp;
}


/* Every kind but the two nullable ones has a tag fixed at compile time; those read it off the payload (null vs non-null). */
void emitTagFor(Emit *e, SlotKind kind, unsigned payloadReg,
                       unsigned tagReg, unsigned spare) {
    if (kind != SLOT_MAYBE_INST && kind != SLOT_MAYBE_OBJ) {
        unsigned tag = kind == SLOT_INT    ? VAL_INT
                     : kind == SLOT_FLOAT  ? VAL_FLOAT
                     : kind == SLOT_BOOL   ? VAL_BOOL
                     : kind == SLOT_OPAQUE ? VAL_NULL
                     : kind == SLOT_NULL   ? VAL_NULL
                                           : VAL_OBJ;
        emit(e, jaiA64MovzX(tagReg, tag, 0));
        return;
    }
    emit(e, jaiA64SubsXImm(31, payloadReg, 0));
    emit(e, jaiA64MovzX(tagReg, VAL_OBJ, 0));
    emit(e, jaiA64MovzX(spare, VAL_NULL, 0));
    emit(e, jaiA64CselX(tagReg, spare, tagReg, JAI_A64_EQ));
}

unsigned localTagFor(const Emit *e, unsigned slot) {
    SlotKind k = e->localKind[slot];
    return k == SLOT_INT    ? VAL_INT
         : k == SLOT_FLOAT  ? VAL_FLOAT
         : k == SLOT_BOOL   ? VAL_BOOL
         : k == SLOT_OPAQUE ? VAL_NULL
         : k == SLOT_NULL   ? VAL_NULL
                            : VAL_OBJ;
}

/* The read side of the dynamic-local contract stated at localTagInFrame: a
 * slot two paths disagreed about carries a run-time tag, and the kind this
 * read was compiled for is a speculation until that tag confirms it. Both
 * tiers guard; only the address of the frame home differs, so it is passed
 * in rather than recomputed here. */
/* JAITHON_JIT_DYN_MEMO: guard a dynamic local once per straight line rather
 * than at every read. See Emit::dynGuarded. */
static bool jitDynMemo(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_DYN_MEMO");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

static void localGuardDynamic(Emit *e, unsigned slot, unsigned scratch,
                              unsigned base, unsigned off) {
    /* Already proved on this edge, and nothing since could have changed what
     * the frame home holds: a write would have retired the bit (noteSlotWrite),
     * and so would a call out (noteScratchClobber) -- the one way code that is
     * not this body could reach an interpreter slot, through an upvalue -- and a
     * join (compileBody), where another edge arrives with no proof at all. An
     * object's class never changes, so its shape is as proved as its tag. */
    if (slot < 64u && (e->dynGuarded & (1ull << slot)) != 0) return;
    /* Every exit below is a deopt, and a deopt record describes each stack entry
     * by its own register -- so nothing may still be a pending constant or a
     * borrow of a local's, and settling is what makes the guard legal at all.
     * What settling must not do is park an entry in the register the tag load
     * below is about to clobber; that one case keeps the older answer and hands
     * the body back, which is what every guard did here before it settled. */
    for (unsigned i = 0; i < 32u; i++) {
        if (((e->kPend | e->xBorrow) & (1u << i)) == 0) continue;
        if (valueXReg(e, i) != scratch) continue;
        e->whyNot = "a deferred value is in the register a local's guard needs";
        e->failed = true;
        return;
    }
    settleAll(e);
    /* Into `scratch`, not JIT_SCRATCH_A, since the caller may already be holding an operand there: this
     * exact mistake once loaded the tag over the constant on a dynamic slot, so `for j in i + 1..n` silently ran from i+2 and every nested loop was one iteration short. */
    emit(e, jaiA64LdrW(scratch, base, off));
    emit(e, jaiA64SubsXImm(31, scratch, localTagFor(e, slot)));
    branchOnDeopt(e, JAI_A64_NE);

    /* VAL_OBJ is shared by SLOT_LIST, SLOT_OBJ and SLOT_INST alike (see
     * localTagFor), so the tag check above cannot tell a list from a dict
     * a sibling write left in this slot -- confirmed the same way
     * OP_GET_INDEX's own SLOT_LIST arm does, once, before a consumer
     * trusts it with no check of its own. Chained through `scratch`
     * alone (no second register): the payload is reloaded fresh into it,
     * then `Obj.type` is loaded from that address back into the same
     * register -- valid on this encoder elsewhere (e.g. the
     * OP_GET_INDEX/OP_SET_INDEX list arms chain JIT_SCRATCH_C the same
     * way), and it never needs the pointer again afterward, since the
     * unconditional reload below re-reads it from the frame regardless. */
    if (e->localKind[slot] == SLOT_LIST) {
        emit(e, jaiA64LdrX(scratch, base, off + 8));
        emit(e, jaiA64LdrW(scratch, scratch, (unsigned)offsetof(Obj, type)));
        emit(e, jaiA64SubsXImm(31, scratch, OBJ_LIST));
        branchOnDeopt(e, JAI_A64_NE);
    } else if (e->localKind[slot] == SLOT_INST ||
               e->localKind[slot] == SLOT_MAYBE_INST) {
        /* Same hazard, for a slot that took two different classes: a tag
         * of VAL_OBJ says "an instance", not "an instance of THIS class",
         * so the object type and its class shape are both confirmed here
         * before a consumer reads a field at an offset only this class
         * has. JIT_SCRATCH_D is free at every call site that can carry an
         * instance-kinded dynamic local through this helper (audited:
         * OP_GET_LOCAL, OP_GET_LOCAL2, OP_GET_FIELD_LOCAL's two reads of
         * its receiver, the init-returns-self arms of
         * OP_RETURN_NULL/OP_POP_RETURN_NULL, emitRootFill's root loop --
         * every other site names a scalar kind and cannot reach here).
         * `scratch` keeps the instance pointer as the base throughout --
         * loading FROM it doesn't clobber it -- until it is chained into
         * the class pointer and then the shapeId, since nothing after
         * this needs the original pointer back (the unconditional reload
         * below restores it for the return regardless).
         *
         * SLOT_MAYBE_INST shares the arm rather than going unchecked: it
         * is a kind a dynamic slot really does take, both from the
         * nullable-parameter seed and from any OP_BIND of a nullable
         * instance field, and its tag is the same VAL_OBJ, so without
         * this a `Bird` left in the slot by a sibling write was read at
         * `Dog`'s field offsets. What it does NOT share is the pointer
         * being known non-null. A null cannot be chased and cannot be
         * jumped over either -- every branch this file emits leaves the
         * block for a stub -- so it deopts, and the interpreter finishes
         * the instruction. That costs one deopt on a value the tier could
         * in principle have carried, which is the price of not letting a
         * guard load off address zero. (The prologue's own tag write is
         * payload-dependent for the same reason, so a null argument is
         * usually already stopped by the tag check above.) */
        emit(e, jaiA64LdrX(scratch, base, off + 8));
        if (e->localKind[slot] == SLOT_MAYBE_INST) {
            emit(e, jaiA64SubsXImm(31, scratch, 0));
            branchOnDeopt(e, JAI_A64_EQ);
        }
        emit(e, jaiA64LdrW(JIT_SCRATCH_D, scratch, (unsigned)offsetof(Obj, type)));
        emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_D, OBJ_INSTANCE));
        branchOnDeopt(e, JAI_A64_NE);
        emit(e, jaiA64LdrX(scratch, scratch, (unsigned)offsetof(ObjInstance, klass)));
        emit(e, jaiA64LdrW(scratch, scratch, (unsigned)offsetof(ObjClass, shapeId)));
        emitConst64(e, JIT_SCRATCH_D, (int64_t)e->localShape[slot]);
        emit(e, jaiA64SubsXReg(31, scratch, JIT_SCRATCH_D));
        branchOnDeopt(e, JAI_A64_NE);
    }
    if (slot < 64u && !e->failed && jitDynMemo()) {
        e->dynGuarded |= 1ull << slot;
    }
}

/* Register mode: the local's own register, `scratch` unused. Memory mode: loaded into `scratch`.
 * Only the payload moves -- a fixed-kind local's tag is rebuildable from the kind, so it is never
 * restored. A dynamic local's kind is a speculation instead, so both tiers guard before the load. */
unsigned localIn(Emit *e, unsigned slot, unsigned scratch) {
    if (e->osr) {
        /* An X home answers with no instruction at all, an FP home costs the
         * `fmov` below and memory costs the `ldr` -- so an X register saves
         * one here and an FP register saves nothing, exactly as in the
         * function tier's arm. */
        noteSlotCost(e, slot, 1u, 0u);
        if (e->slotXReg[slot] != 0) return e->slotXReg[slot];
        if (e->slotFpReg[slot] != 0) {
            emit(e, jaiA64FmovXD(scratch, e->slotFpReg[slot]));
            return scratch;
        }
        /* The interpreter's own Value slot is the frame home here, so the tag
         * to check is the one already sitting beside the payload. */
        if (e->dynamicLocal[slot]) {
            localGuardDynamic(e, slot, scratch, JIT_SLOTS_REG, slot * 16u);
        }
        /* One byte for a bool. The slot is the interpreter's, and BOOL_VAL is a
         * `strb`, so the seven bytes above it are whatever the slot held
         * before. See the OSR prologue for the same load and what it cost. */
        if (e->localKind[slot] == SLOT_BOOL) {
            emit(e, jaiA64LdrByte(scratch, JIT_SLOTS_REG, slot * 16u + 8u));
        } else {
            emit(e, jaiA64LdrX(scratch, JIT_SLOTS_REG, slot * 16u + 8u));
        }
        return scratch;
    }
    noteSlotCost(e, slot, 1u, 0u);
    if (!e->spilled) return localReg(e, slot);
    if (e->slotXReg[slot] != 0) return e->slotXReg[slot];
    if (e->slotFpReg[slot] != 0) {
        emit(e, jaiA64FmovXD(scratch, e->slotFpReg[slot]));
        return scratch;
    }
    if (e->dynamicLocal[slot]) {
        localGuardDynamic(e, slot, scratch, 31, localFrameOff(e, slot));
    }
    emit(e, jaiA64LdrX(scratch, 31, localFrameOff(e, slot) + 8));
    return scratch;
}

/* Only register-resident locals can be written in place. In OSR mode `localReg` would name a register
 * already holding something else (the loop counter) -- once let a float add land in x21, turning the induction variable into a bit pattern, so the loop finished early or never finished. */
unsigned localDest(const Emit *e, unsigned slot) {
    if (e->osr) {
        return e->slotXReg[slot] != 0 ? e->slotXReg[slot] : JIT_SCRATCH_C;
    }
    if (e->spilled) {
        return e->slotXReg[slot] != 0 ? e->slotXReg[slot] : JIT_SCRATCH_C;
    }
    return localReg(e, slot);
}

/* A local's X register is about to be written, so nothing may still be borrowing it. Can't just copy
 * the borrow out here (same reason as deoptRecordAt: the write can sit inside a span an earlier branch skips) -- declines instead. Can't fire from the whitelist as it stands: no whitelisted opcode writes a local. */
static void xHomeWritten(Emit *e, unsigned reg) {
    if (e->xBorrow == 0 || reg == 0) return;
    for (unsigned i = 0; i < 32u; i++) {
        if ((e->xBorrow & (1u << i)) == 0) continue;
        if (e->xBorrowReg[i] != reg) continue;
        e->whyNot = "a local was written under a borrow of its register";
        e->failed = true;
        return;
    }
}

/* Retires every field-kind memo (Emit::known, written by recordFieldStore and
 * read by knownFieldKind). An entry says "a store THIS body emitted put kind K
 * in that field, and nothing since has put another kind there" -- which holds
 * only while this walk is the only thing that can have run, and only along the
 * fall-through edge that made it. Two things end that, and neither is a store
 * the walk can see:
 *
 *   * a call. The callee reaches the same object through the argument it was
 *     handed, through a global or upvalue, or as the receiver it was invoked
 *     on, and `o.v = "s"` in there leaves the memo claiming SLOT_INT -- so the
 *     read after the call skips its tag guard and hands a consumer an
 *     ObjString pointer as an integer, or an integer as a pointer to
 *     dereference. Hooked in noteScratchClobber, which every call out passes
 *     through.
 *
 *   * an offset something other than fall-through can reach. The store may sit
 *     on the arm a branch skipped (`if c { o.v = 7 }` then a read), and a back
 *     edge re-enters above stores further down the body (a read at a loop top
 *     whose second iteration meets the kind the bottom of the body stored).
 *     Hooked in the walk, on the same offsetIsBranchTarget test the ASCII
 *     proofs above it use, and for the same reason.
 *
 * Clearing all of them rather than one is deliberate: a call can write any
 * field of any object it can reach, so there is nothing narrower to say. */
void forgetFieldKinds(Emit *e) { e->knownCount = 0; }

/* JAITHON_JIT_LEAN_RESET=0 zeroes the whole Emit again before every walk. */
static bool jitLeanReset(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_LEAN_RESET");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

/* An Emit is 280KB, and every compile zeroed two of them -- the measuring
 * pass's and the real one's, per attempt -- which was 4% of a `check` run in
 * __bzero alone. 224KB of it is the instruction buffer and the fixup list,
 * and both are only ever read below their counts (`count`, `fixupCount`),
 * which the zeroing of everything else resets: every index into them is one
 * this walk wrote first. So those two are left as they are and the rest --
 * every flag, table and record the walk reads before writing -- is cleared
 * exactly as before. */
void jitEmitReset(Emit *e) {
    _Static_assert(offsetof(Emit, code) == 0,
                   "jitEmitReset skips the instruction buffer at offset 0");
    if (!jitLeanReset()) {
        memset(e, 0, sizeof *e);
        return;
    }
    const size_t codeEnd = sizeof e->code;
    const size_t fixStart = offsetof(Emit, fixups);
    const size_t fixEnd = fixStart + sizeof e->fixups;
    memset((char *)e + codeEnd, 0, fixStart - codeEnd);
    memset((char *)e + fixEnd, 0, sizeof *e - fixEnd);
}

/* The narrower one: an entry names a LOCAL, so writing that local retires it.
 * The slot may now hold a different object entirely -- `b.v = 7; b = c; b.v`
 * read c's field at b's recorded kind before this existed. */
static void forgetFieldKindsOfLocal(Emit *e, unsigned slot) {
    unsigned out = 0;
    for (unsigned i = 0; i < e->knownCount; i++) {
        if (e->known[i].local == (int)slot) continue;
        e->known[out++] = e->known[i];
    }
    e->knownCount = out;
}

/* Every write to a local goes through localOut or localOutFp, so recording it
 * in those two places is what makes "this slot does not change inside that
 * loop" a fact about the emitter rather than a re-reading of the bytecode. */
static void noteSlotWrite(Emit *e, unsigned slot) {
    /* Any local written retires every fpSrc entry's claim to still equal its
     * local -- see fpOperandReread. Coarser than per slot, and that is the
     * point: nothing has to prove which home a write reached. */
    e->localEpoch++;
    if (slot < 64u) e->dynGuarded &= ~(1ull << slot);
    /* Above the range check on purpose: the memo is keyed on the same slot
     * numbers, so a slot too high to record is still one to retire. */
    if (e->knownCount != 0) forgetFieldKindsOfLocal(e, slot);
    if (slot > JIT_MAX_SLOTS) return;
    if (!e->measuring) {
        /* The real pass writing a slot the measuring pass said this loop never
         * touches means the two walks disagreed, and a hoisted header would
         * then be stale. It cannot happen -- both walk the same bytecode with
         * the same inlining -- so this is a ratchet, not a path: it costs a
         * compile, never a wrong answer. */
        for (unsigned i = 0; i < e->hoistCount; i++) {
            if (e->hoist[i].slot != (uint8_t)slot) continue;
            if (e->curOffset < e->hoist[i].top) continue;
            if (e->curOffset >= e->hoist[i].end) continue;
            e->whyNot = "a hoisted list header's local was written after all";
            e->failed = true;
        }
        for (unsigned i = 0; i < e->pushHoistCount; i++) {
            if (e->pushHoist[i].slot != (uint8_t)slot) continue;
            if (e->curOffset < e->pushHoist[i].top) continue;
            if (e->curOffset >= e->pushHoist[i].end) continue;
            e->whyNot = "a pushed list's local was written after all";
            e->failed = true;
        }
        for (unsigned i = 0; i < e->closHoistCount; i++) {
            if (e->closHoist[i].slot != (uint8_t)slot) continue;
            if (e->curOffset < e->closHoist[i].top) continue;
            if (e->curOffset >= e->closHoist[i].end) continue;
            e->whyNot = "a hoisted closure's local was written after all";
            e->failed = true;
        }
        return;
    }
    if (e->inlining) return;
    if (e->curOffset < e->slotWriteLo[slot]) e->slotWriteLo[slot] = e->curOffset;
    if (e->curOffset > e->slotWriteHi[slot]) e->slotWriteHi[slot] = e->curOffset;
}

/* Twin of noteSlotWrite for the other half of the question: where a local is
 * used as the base of a subscript, and how hot those sites are. Weighted by
 * loop nesting for the same reason slotUse is -- a header read once per row
 * must not outrank one read every iteration. */
/* Records that `slot` was subscripted at the loop counter plus `off`, or --
 * when `shaped` is false -- that one of its subscripts is not a shape the loop
 * head can guard. One unshaped site does not spoil the others: they still skip
 * their checks and it still emits its own. What it DOES spoil is nothing, so
 * `spanOk` exists only to record that a slot was seen at all. */
void noteIndexSpan(Emit *e, int slot, bool shaped, int32_t off,
                          uint8_t base) {
    if (!e->measuring || e->inlining) return;
    if (slot < 0 || slot > (int)JIT_MAX_SLOTS) return;
    if (!shaped) return;
    if (!e->spanSeen[slot]) {
        e->spanSeen[slot] = true;
        e->spanBase[slot] = base;
    } else if (e->spanBase[slot] != base) {
        e->spanOk[slot] = false;
        return;
    }
    if (off < e->spanLo[slot]) e->spanLo[slot] = off;
    if (off > e->spanHi[slot]) e->spanHi[slot] = off;
}

void noteSlotIndexed(Emit *e, int slot) {
    if (!e->measuring || e->inlining || slot < 0 || slot > (int)JIT_MAX_SLOTS) {
        return;
    }
    unsigned w = 1u;
    if (e->loopDepth != NULL && e->curOffset < e->loopDepthCount) {
        unsigned d = e->loopDepth[e->curOffset];
        if (d > 6u) d = 6u;
        w = 1u << (2u * d);
    }
    e->slotIndexUse[slot] += w;
    if (e->curOffset < e->slotIndexLo[slot]) e->slotIndexLo[slot] = e->curOffset;
    if (e->curOffset > e->slotIndexHi[slot]) e->slotIndexHi[slot] = e->curOffset;
}

void noteSlotStored(Emit *e, int slot) {
    if (!e->measuring || e->inlining || slot < 0 || slot > (int)JIT_MAX_SLOTS) {
        return;
    }
    if (e->curOffset < e->slotStoreLo[slot]) e->slotStoreLo[slot] = e->curOffset;
    if (e->curOffset > e->slotStoreHi[slot]) e->slotStoreHi[slot] = e->curOffset;
}

void localOut(Emit *e, unsigned slot, unsigned src) {
    noteSlotWrite(e, slot);
    /* A spilled body borrows only an inline's homes (localHomeX). */
    xHomeWritten(e, e->osr ? e->slotXReg[slot]
                           : (e->spilled
                                  ? (e->inlHomeLo != 0 && slot >= e->inlHomeLo
                                         ? e->slotXReg[slot] : 0u)
                                  : localReg(e, slot)));
    if (e->osr) {
        /* The memory arm below is three instructions -- the tag built, the tag
         * stored, the payload stored -- against one `mov` into an X home or one
         * `fmov` into an FP home. Two saved either way, so a write votes for a
         * register without voting for a bank; the reads pick the bank. */
        noteSlotCost(e, slot, 2u, 2u);
        if (e->slotFpReg[slot] != 0) fpReleaseHome(e, e->slotFpReg[slot]);
        if (e->slotXReg[slot] != 0) {
            if (src != e->slotXReg[slot]) {
                emit(e, jaiA64MovX(e->slotXReg[slot], src));
            }
            return;
        }
        if (e->slotFpReg[slot] != 0) {
            emit(e, jaiA64FmovDX(e->slotFpReg[slot], src));
            return;
        }
        /* Tag as well as payload, written straight through -- what makes a deopt here free; the kind is fixed for the whole compile. */
        SlotKind k = e->localKind[slot];
        emitTagFor(e, k, src, JIT_SCRATCH_D, JIT_SCRATCH_C);
        emit(e, jaiA64StrW(JIT_SCRATCH_D, JIT_SLOTS_REG, slot * 16u));
        emit(e, jaiA64StrX(src, JIT_SLOTS_REG, slot * 16u + 8u));
        return;
    }
    noteSlotCost(e, slot, 1u, 0u);
    if (!e->spilled) {
        if (src != localReg(e, slot)) emit(e, jaiA64MovX(localReg(e, slot), src));
        return;
    }
    if (e->slotFpReg[slot] != 0) fpReleaseHome(e, e->slotFpReg[slot]);
    if (e->slotXReg[slot] != 0) {
        if (src != e->slotXReg[slot]) emit(e, jaiA64MovX(e->slotXReg[slot], src));
        return;
    }
    if (e->slotFpReg[slot] != 0) {
        emit(e, jaiA64FmovDX(e->slotFpReg[slot], src));
        return;
    }
    if (localTagInFrame(e, slot)) {
        emitTagFor(e, e->localKind[slot], src, JIT_SCRATCH_D, JIT_SCRATCH_C);
        emit(e, jaiA64StrW(JIT_SCRATCH_D, 31, localFrameOff(e, slot)));
    }
    emit(e, jaiA64StrX(src, 31, localFrameOff(e, slot) + 8));
}

/* Float half of localIn/localOut: an FP-bank local never visits an X register at all (memory mode
 * collapses `ldr x; fmov d,x` to one `ldr d`, and the store side likewise) -- only for a fixed-kind local; a dynamic one has a tag to check and goes the ordinary (X) way. */
void localInFp(Emit *e, unsigned slot, unsigned dst) {
    if (e->osr) {
        /* Mirrors the function tier's charge for the same read: the FP home is
         * the one that pays, and an X home is worth no more than the load. */
        noteSlotCost(e, slot, 0u, 1u);
        if (e->slotFpReg[slot] != 0) {
            /* Both banks, so the numbers never collide: a local's home is
             * v8..v15 and the operand stack's is v16 up. */
            if (dst != e->slotFpReg[slot]) {
                emit(e, jaiA64FmovDD(dst, e->slotFpReg[slot]));
            }
            return;
        }
        if (e->slotXReg[slot] != 0) {
            emit(e, jaiA64FmovDX(dst, e->slotXReg[slot]));
            return;
        }
        emit(e, jaiA64LdrD(dst, JIT_SLOTS_REG, slot * 16u + 8u));
        return;
    }
    noteSlotCost(e, slot, 0u, 1u);
    if (!e->spilled) {
        emit(e, jaiA64FmovDX(dst, localReg(e, slot)));
        return;
    }
    if (e->slotFpReg[slot] != 0) {
        if (dst != e->slotFpReg[slot]) {
            emit(e, jaiA64FmovDD(dst, e->slotFpReg[slot]));
        }
        return;
    }
    if (e->slotXReg[slot] != 0) {
        emit(e, jaiA64FmovDX(dst, e->slotXReg[slot]));
        return;
    }
    emit(e, jaiA64LdrD(dst, 31, localFrameOff(e, slot) + 8));
}

void localOutFp(Emit *e, unsigned slot, unsigned src) {
    noteSlotWrite(e, slot);
    if (e->osr) {
        /* Unlike the function tier's float write just below -- which is one
         * instruction into any of the three homes and so charges nothing --
         * the OSR memory arm here writes the tag as well, so this write really
         * does buy two, the same as localOut's. */
        noteSlotCost(e, slot, 2u, 2u);
        if (e->slotFpReg[slot] != 0) {
            fpReleaseHome(e, e->slotFpReg[slot]);
            if (src != e->slotFpReg[slot]) {
                emit(e, jaiA64FmovDD(e->slotFpReg[slot], src));
            }
            return;
        }
        if (e->slotXReg[slot] != 0) {
            emit(e, jaiA64FmovXD(e->slotXReg[slot], src));
            return;
        }
        emit(e, jaiA64MovzX(JIT_SCRATCH_D, VAL_FLOAT, 0));
        emit(e, jaiA64StrW(JIT_SCRATCH_D, JIT_SLOTS_REG, slot * 16u));
        emit(e, jaiA64StrD(src, JIT_SLOTS_REG, slot * 16u + 8u));
        return;
    }
    /* No noteSlotCost: a float write is one instruction whichever home it has
     * (`fmov d,d`, `fmov x,d` or `str d`), so it makes no case for a register.
     * The reads are what pay. */
    if (!e->spilled) {
        emit(e, jaiA64FmovXD(localReg(e, slot), src));
        return;
    }
    if (e->slotFpReg[slot] != 0) {
        fpReleaseHome(e, e->slotFpReg[slot]);
        if (src != e->slotFpReg[slot]) {
            emit(e, jaiA64FmovDD(e->slotFpReg[slot], src));
        }
        return;
    }
    if (e->slotXReg[slot] != 0) {
        emit(e, jaiA64FmovXD(e->slotXReg[slot], src));
        return;
    }
    if (localTagInFrame(e, slot)) {
        emit(e, jaiA64MovzX(JIT_SCRATCH_D, VAL_FLOAT, 0));
        emit(e, jaiA64StrW(JIT_SCRATCH_D, 31, localFrameOff(e, slot)));
    }
    emit(e, jaiA64StrD(src, 31, localFrameOff(e, slot) + 8));
}

bool localInRange(Emit *e, unsigned slot) {
    if (e->osr) {
        if (slot >= e->locals) return false;
        if (slot > e->maxSlotUsed) e->maxSlotUsed = slot;
        /* Nested-loop sites are worth more: flat counting would give `width`/`height` (read once per row)
         * the same claim as the recurrence variable read every iteration. */
        if (e->measuring && !e->inlining && e->loopDepth != NULL &&
            e->curOffset < e->loopDepthCount && slot <= JIT_MAX_SLOTS) {
            unsigned d = e->loopDepth[e->curOffset];
            if (d > 6u) d = 6u;
            e->slotUse[slot] += 1u << (2u * d);
        }
        return true;
    }
    if (slot < e->base || slot >= e->base + e->locals) return false;
    if (slot > e->maxSlotUsed) e->maxSlotUsed = slot;
    return true;
}

/* The ListStore the frame's slot is backed by, or BOXED for anything else.
 *
 * Read one slot at a time, and only once the walk has decided the slot holds a
 * LIST. Sweeping them all up front is what the first version did, and it
 * segfaulted the COMPILER: an OSR frame's slots run to fn->maxSlots, and the
 * ones the program has not reached yet hold whatever the last frame at that
 * depth left behind -- including a VAL_OBJ tag over a null pointer. IS_LIST
 * dereferences without checking, so the sweep read `Obj::type` off address
 * zero. Once in eight runs of tests/bench/jaiframe/frameops, and never in
 * 3041 tests, because it needs a slot that is both stale and untouched. */
uint8_t localStgOf(const Emit *e, unsigned slot) {
    if (slot > JIT_MAX_SLOTS || e->observed == NULL) return LIST_STORE_BOXED;
    if (e->localKind[slot] != SLOT_LIST) return LIST_STORE_BOXED;
    Value v = e->observed[slot];
    if (!IS_LIST(v)) return LIST_STORE_BOXED;
    return AS_LIST(v)->stg;
}

/* Whether `e->observed[slot]` may be READ, which is not the same question as
 * whether the slot is in the observed window -- there may be no observed frame
 * at all. Eight call sites spell `localObserved(e, slot) ? e->observed[slot]
 * : e->localSeen[slot]`, and every one of them dereferenced a NULL
 * `observed` whenever the walk ran without a live frame.
 *
 * It crashed the COMPILER, not compiled code: EXC_BAD_ACCESS at address 0 in
 * compileBody, reading `e->observed[slot]` for the interned-string compare at
 * OP_JUMP_IF_CMP_LOCAL_K. Reproduced under JAITHON_JIT_DEOPT_STRESS with 32+
 * files in one run; the stress only makes it likely, it is not the cause.
 * `localStgOf` above has always guarded `e->observed == NULL` for the same
 * reason, with its own note about the segfault that taught it.
 *
 * The window test keeps its `maxSlotUsed` side effect: register planning reads
 * it, and a missing observed frame says nothing about which slots the body
 * touches. */
static bool localObserved(Emit *e, unsigned slot) {
    if (e->osr) return slot < e->locals && e->observed != NULL;
    if (slot < e->base || slot > e->arity) return false;
    if (slot > e->maxSlotUsed) e->maxSlotUsed = slot;
    return e->observed != NULL;
}


/* The live value for a slot, or NULL_VAL when there is none.
 *
 * NEVER returns a VAL_OBJ over a null pointer. An OSR frame's slots run to
 * fn->maxSlots and the ones the program has not reached yet hold whatever the
 * last frame at that depth left behind -- a stale tag with a dead pointer
 * among them -- and every IS_STRING / IS_LIST / IS_INSTANCE macro dereferences
 * `Obj::type` to answer. Reading one crashed the COMPILER: EXC_BAD_ACCESS at
 * address 0 inside compileBody, reproducible under JAITHON_JIT_DEOPT_STRESS.
 *
 * Eight sites spelled this ternary out by hand and none of them checked. They
 * all go through here now, so a ninth cannot be written without the check.
 * localStgOf has guarded the same hazard since a sweep read `Obj::type` off
 * address zero once in eight runs. */
Value seenLocal(Emit *e, unsigned slot) {
    Value v = localObserved(e, slot) ? e->observed[slot] : e->localSeen[slot];
    if (IS_OBJ(v) && AS_OBJ(v) == NULL) return NULL_VAL;
    return v;
}

unsigned closureReg(const Emit *e) {
    return JIT_FIRST_SAVED + regBase(e);
}

/* X register a local permanently lives in, or 0 when it lives nowhere a stack entry could borrow
 * (a spilled frame slot, or an OSR slot the register plan left in memory). */
/* JAITHON_JIT_SPILL_BORROW=0: a function-tier body on the per-slot plan
 * (`spilled`) copies every home of a loop-bearing inline it reads, as it does
 * its own locals. On, a home the plan gave an X register is borrowed exactly
 * as the OSR tier borrows its slotXReg homes -- the plan is the same one. The
 * homes are what push the caller onto the per-slot plan, and the inlined loop
 * then paid a `mov` for every local it read. */
static bool jitSpillBorrowOn(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("JAITHON_JIT_SPILL_BORROW");
        on = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return on != 0;
}

unsigned localHomeX(const Emit *e, unsigned slot) {
    if (e->osr) return e->slotXReg[slot];
    if (e->spilled) {
        /* Only an inline's homes: on the caller's own locals the same
         * borrow measured 1.4% MORE instructions on life and nothing on
         * nbody, json_parse or object_dispatch. */
        if (!jitSpillBorrowOn() || slot > JIT_MAX_SLOTS ||
            e->dynamicLocal[slot] || e->inlHomeLo == 0 ||
            slot < e->inlHomeLo) {
            return 0u;
        }
        return e->slotXReg[slot];
    }
    return localReg(e, slot);
}

/* JAITHON_JIT_BORROW_CREDIT: a read of a local that is satisfied by
 * borrowing its register still counts towards the register it borrowed. The
 * function tier's measuring pass runs with every local in a fixed register,
 * so every read there is a borrow -- and none of them was credited: a list
 * subscripted every iteration ranked at zero and was planned into the frame,
 * one `ldr` per access (nbody's `bodies`), and a loop could never hoist it. */
void noteLocalBorrowed(Emit *e, unsigned slot) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_BORROW_CREDIT");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    if (cached) noteSlotCost(e, slot, 1u, 0u);
}

void xBorrowLocal(Emit *e, unsigned idx, unsigned reg) {
    e->xBorrow |= 1u << idx;
    e->xBorrowReg[idx] = (uint8_t)reg;
}

void kPendLocal(Emit *e, unsigned idx, int64_t k) {
    e->kPend |= 1u << idx;
    e->kPendVal[idx] = k;
}

#else

#endif
