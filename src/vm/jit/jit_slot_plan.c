// jit_slot_plan.c seeds the model's local kinds from a live frame and plans
// which locals get a callee-saved register home.

#include "vm/jit/jit.h"

#include "vm/jit/jit_arm64.h"
#include "vm/jit/jit_field_read.h"
#include "vm/bytecode/verify.h"
#include "vm/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <string.h>
#include "vm/jit/jit_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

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
            e->localKind[i]  = e->nullableLocal[i] ? SLOT_MAYBE_INST
                                                   : SLOT_INST;
            e->localClass[i] = AS_INSTANCE(v)->klass;
            e->localShape[i] = AS_INSTANCE(v)->klass->shapeId;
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
            e->localKind[i] = SLOT_OPAQUE;
        } else if (i == 0) {
            e->localKind[i] = SLOT_OPAQUE;
        } else {
            e->whyNot = "a parameter of a kind the tier has no register for";
            return false;
        }
        e->localTyped[i] = true;
    }
    return true;
}

bool adoptLocalKindSeen(Emit *e, unsigned slot, SlotKind kind,
                               uint32_t shape, ObjClass *klass, Value seen) {
    if (kind == SLOT_MAYBE_OBJ) {
        return subWhy(e, "binding an object-or-null to a local");
    }
    if (kind == SLOT_DYNAMIC) {
        return subWhy(e, "binding a dynamic return kind to a local");
    }
    if (!IS_NULL(seen)) e->localSeen[slot] = seen;
    if (!e->localTyped[slot]) {
        e->localKind[slot]  = (kind == SLOT_INST && e->nullableLocal[slot])
                                  ? SLOT_MAYBE_INST : kind;
        e->localShape[slot] = shape;
        e->localClass[slot] = klass;
        e->localTyped[slot] = true;
        return true;
    }
    if (e->localKind[slot] == kind && e->localShape[slot] == shape) return true;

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

#endif
