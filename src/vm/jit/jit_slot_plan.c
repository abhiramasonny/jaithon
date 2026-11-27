/* jit_slot_plan.c -- seeding the model's local kinds from a live frame and
 * planning which locals get a callee-saved register home. */
#include "vm/jit/jit.h"

#include "vm/jit/jit_arm64.h"
/* For jaiJitFieldReadFor: which builtins are one load from their receiver. */
#include "vm/jit/jit_field_read.h"
/* For jaiOpBranchOperandAt: says which opcodes carry a branch target. */
#include "vm/bytecode/verify.h"
#include "vm/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <string.h>
#include "vm/jit/jit_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

/* ------------------------------------------------------------------ */
/* Assembly                                                             */
/* ------------------------------------------------------------------ */


/* The kinds of the parameters, read off the arguments this call was made with.
 * Everything downstream is specialised to them, and the entry guard re-checks
 * them on every later call. */
bool seedLocals(Emit *e, Value *slotBase, uint32_t unpin) {
    e->observed = slotBase;
    for (unsigned i = 0; i < e->base + e->locals; i++) {
        e->localKind[i]   = SLOT_INT;
        e->localShape[i]  = 0;
        e->localClass[i]  = NULL;
        e->localTyped[i]  = false;
    }
    for (unsigned i = e->base; i <= e->arity; i++) {
        Value v = slotBase[i];
        if (IS_INT(v)) {
            e->localKind[i] = SLOT_INT;
        } else if (IS_FLOAT(v)) {
            e->localKind[i] = SLOT_FLOAT;
        } else if (IS_INSTANCE(v) && AS_INSTANCE(v)->klass != NULL) {
            /* A slot an earlier attempt found sometimes-null holds the pointer or zero; the class still comes
         * from this call's argument -- a maybe-instance is a correct supertype, so widening can't make a field offset wrong. */
            e->localKind[i]  = e->nullableLocal[i] ? SLOT_MAYBE_INST
                                                   : SLOT_INST;
            e->localClass[i] = AS_INSTANCE(v)->klass;
            e->localShape[i] = AS_INSTANCE(v)->klass->shapeId;
            /* A parameter calls pass several classes through: no class, so
             * its methods dispatch through their site's cache and the entry
             * check asks only for an instance (jitPolyParamMask). */
            if (i >= 1 && i < 32 && (unpin & (1u << i)) != 0) {
                e->localClass[i] = NULL;
                e->localShape[i] = 0;
            }
        } else if (IS_LIST(v)) {
            e->localKind[i] = SLOT_LIST;
        } else if (IS_OBJ(v)) {
            e->localKind[i] = SLOT_OBJ;
        } else if (IS_BOOL(v)) {
            e->localKind[i] = SLOT_BOOL;
        } else if (IS_NULL(v)) {
            /* A null argument (a defaulted parameter, mostly): nothing can be done with it, but a body that
             * never reads it compiles, and the entry guard needs no check since an opaque slot is never read. Refusing outright stopped every stdlib function with a defaulted parameter -- most of them. */
            e->localKind[i] = SLOT_OPAQUE;
        } else if (i == 0) {
            /* A plain function's slot 0 is the closure being called. Nothing
             * can be done with it, but the body has no reason to read it. */
            e->localKind[i] = SLOT_OPAQUE;
        } else {
            e->whyNot = "a parameter of a kind the tier has no register for";
            return false;
        }
        e->localTyped[i] = true;
    }
    return true;
}

/* A local that is not a parameter takes the kind of the first thing bound to
 * it; after that it must keep it, because every read of it was compiled to one
 * instruction chosen from that kind. */
bool adoptLocalKindSeen(Emit *e, unsigned slot, SlotKind kind,
                               uint32_t shape, ObjClass *klass, Value seen) {
    /* SLOT_MAYBE_OBJ may cross the operand stack but may not become a LOCAL's
     * kind. A local's tag is written by localTagFor, a ladder of constants,
     * and a constant tag is the one thing a nullable kind cannot have -- a
     * zero payload would be materialised as VAL_OBJ for the collector to
     * trace. Every other consumer of a nullable kind reaches emitTagFor's
     * csel; this one cannot, so the kind stops here. */
    if (kind == SLOT_MAYBE_OBJ) {
        return subWhy(e, "binding an object-or-null to a local");
    }
    if (kind == SLOT_DYNAMIC) {
        return subWhy(e, "binding a dynamic return kind to a local");
    }
    if (!IS_NULL(seen)) e->localSeen[slot] = seen;
    if (!e->localTyped[slot]) {
        /* A slot an earlier attempt asked to be widened takes the wider kind
         * the FIRST time something is bound to it too, not only when it was
         * seeded from a live value. A local declared inside the loop holds
         * nothing at the moment the loop tier looks -- it seeds SLOT_OPAQUE --
         * so without this the retry seeded nothing and found the same clash
         * again, which is exactly what `var at = head` inside the outer loop
         * does. */
        e->localKind[slot]  = (kind == SLOT_INST && e->nullableLocal[slot])
                                  ? SLOT_MAYBE_INST : kind;
        e->localShape[slot] = shape;
        e->localClass[slot] = klass;
        e->localTyped[slot] = true;
        return true;
    }
    if (e->localKind[slot] == kind && e->localShape[slot] == shape) return true;

    /* Two kinds for one slot. Rather than give the function up, note that this
     * slot has to carry its tag and let the caller compile again with that
     * decided from the start -- every read of it then guards, so the two
     * kinds stop being a contradiction.
     *
     * An instance and a nullable instance of the SAME class are not really two
     * kinds, though: the maybe-instance is the supertype, holds the identical
     * pointer-or-zero, and every field offset resolved against the class stays
     * right. So that clash asks for the nullable seed first and only falls to
     * the dynamic one if a second attempt still disagrees -- which matters
     * because dynamic keeps the slot in memory with a run-time tag, and this
     * is the shape every list walk has: `var at = head` then
     * `at = at.next`. */
    /* An instance into a slot already typed maybe-instance is not a clash at
     * all: it is the subtype going into the supertype, the register holds the
     * same bare pointer, and the tag a materialisation computes off that
     * pointer is the right one. The slot keeps the wider kind. Only the other
     * direction has to ask for anything, because a null reaching a slot typed
     * as a plain instance is what lets a later field read dereference zero. */
    if (e->localKind[slot] == SLOT_MAYBE_INST && kind == SLOT_INST &&
        e->localShape[slot] == shape) {
        return true;
    }
    if (e->localKind[slot] == SLOT_INST && kind == SLOT_MAYBE_INST &&
        e->localShape[slot] == shape &&
        !e->nullableLocal[slot] && !e->dynamicLocal[slot]) {
        e->needNullable[slot] = true;
        e->clashKind = kind;
        if (e->measuring && jitCollectClashes()) {
            e->pendingRetry = true;
            e->localKind[slot] = SLOT_MAYBE_INST;
            return true;
        }
        return false;
    }
    if (!e->dynamicLocal[slot]) {
        e->needDynamic[slot] = true;
        e->clashKind = kind;
        if (e->measuring && jitCollectClashes()) {
            e->pendingRetry = true;
            e->localKind[slot]  = kind;
            e->localShape[slot] = shape;
            e->localClass[slot] = klass;
            return true;
        }
        return false;
    }
    e->localKind[slot]  = kind;
    e->localShape[slot] = shape;
    e->localClass[slot] = klass;
    return true;
}

bool adoptLocalKind(Emit *e, unsigned slot, SlotKind kind,
                           uint32_t shape, ObjClass *klass) {
    return adoptLocalKindSeen(e, slot, kind, shape, klass, NULL_VAL);
}


/* Greedy: most instructions-saved first, across BOTH register banks at once (an int slot read 4x in
 * a loop outranks a float slot read 2x, different pools, but comparing them in one order keeps that meaningful when only one pool runs out -- see noteSlotCost). Three exclusions: a zero-saving slot is skipped outright, not just ranked last (else a tie-break could pay a prologue write for nothing); a dynamic slot keeps its frame home, since only the frame has anywhere to put a run-time tag; a wrong guess costs an `fmov`, never a wrong answer, since only fmov/ldr/str ever touch a home. */
/* Both tiers plan through this, on the same ledgers (see noteSlotCost). What is
 * still per-tier is named here rather than duplicated:
 *
 *   `skip`     slots the caller has already ruled out for reasons the ledgers
 *              cannot see -- OSR passes the ones captured by reference by a
 *              closure, which must stay in memory whatever they save, and the
 *              ones its probe found to be dynamic. NULL for the function tier,
 *              whose dynamic slots are in e->dynamicLocal already.
 *   xBase      OSR's callee-saved window opens ABOVE the registers the loop
 *              head reserved for its iterator; the function tier's opens at
 *              x19. Matches regBase, which the operand stack is numbered from.
 *   the FP gate  the function tier lets the two ledgers pick the bank, because
 *              jitArgIn marshals every incoming argument and an FP home there
 *              only ever sees a clean value. OSR's homes are the interpreter's
 *              own slots and its prologue fills an FP home with a full-width
 *              `ldr d`; for a SLOT_BOOL that loads the seven bytes above a
 *              one-byte `strb`, which is the garbage-high-byte bug the OSR
 *              prologue's X arm narrows against. Only a float may take an FP
 *              home there.
 *   `strandedOut`  counted for the OSR census: slots that earned a register and
 *              found none left, which is what a wider bank would buy. */
void planSlotRegisters(Emit *e, const Emit *m, unsigned availX,
                              const bool *skip, unsigned *strandedOut) {
    unsigned availFp = JIT_FP_MAX_SAVED;
    unsigned xBase = e->osr ? osrReserved(e) : 0u;
    unsigned top = e->base + e->locals;
    if (top > JIT_MAX_SLOTS + 1u) top = JIT_MAX_SLOTS + 1u;
    while (availX > 0 || availFp > 0) {
        unsigned bestSlot = 0, bestGain = 0;
        bool bestFp = false;
        for (unsigned slot = e->base; slot < top; slot++) {
            if (e->slotXReg[slot] != 0 || e->slotFpReg[slot] != 0) continue;
            if (e->dynamicLocal[slot]) continue;
            if (skip != NULL && skip[slot]) continue;
            bool fpOk = !e->osr || m->localKind[slot] == SLOT_FLOAT;
            if (availFp > 0 && fpOk && m->slotSaveFp[slot] > bestGain) {
                bestGain = m->slotSaveFp[slot];
                bestSlot = slot;
                bestFp   = true;
            }
            if (availX > 0 && m->slotSaveX[slot] > bestGain) {
                bestGain = m->slotSaveX[slot];
                bestSlot = slot;
                bestFp   = false;
            }
        }
        if (bestGain == 0) break;
        if (bestFp) {
            e->slotFpReg[bestSlot] =
                (uint8_t)(JIT_FP_FIRST_SAVED + e->fpLocals++);
            availFp--;
        } else {
            e->slotXReg[bestSlot] =
                (uint8_t)(JIT_FIRST_SAVED + xBase + e->xLocals++);
            availX--;
        }
    }
    if (strandedOut == NULL) return;
    for (unsigned slot = e->base; slot < top; slot++) {
        if (e->slotXReg[slot] != 0 || e->slotFpReg[slot] != 0) continue;
        if (e->dynamicLocal[slot]) continue;
        if (skip != NULL && skip[slot]) continue;
        if (m->slotSaveX[slot] == 0 && m->slotSaveFp[slot] == 0) continue;
        (*strandedOut)++;
    }
}

#endif /* __aarch64__ || __arm64__ */
