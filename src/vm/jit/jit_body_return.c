// jit_body_return.c -- the three ways a compiled body leaves, and the rule that
// merges what they each said it returns.

#include "vm/jit/jit_arm64.h"
#include "vm/jit/jit_field_read.h"

#include <stddef.h>
#include <stdint.h>
#include "vm/jit/jit_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

static bool dynamicReturnKind(SlotKind k) {
    switch (k) {
    case SLOT_INT: case SLOT_FLOAT: case SLOT_BOOL: case SLOT_NULL:
    case SLOT_INST: case SLOT_MAYBE_INST: case SLOT_LIST: case SLOT_OBJ:
    case SLOT_MAYBE_OBJ: case SLOT_DYNAMIC:
        return true;
    default:
        return false;
    }
}

void emitReturnLeave(Emit *e, SlotKind k) {
    if (e->mapKernel && !e->measuring) { emitMapKernelNext(e, k); return; }
    if (!e->dynamicReturn) { emitEpilogue(e, 0); return; }
    emitTagFor(e, k, 0, JIT_SCRATCH_A, JIT_SCRATCH_B);
    emit(e, jaiA64LslX(1, JIT_SCRATCH_A, JIT_RET_TAG_SHIFT));
    emitEpilogueKeepX1(e);
}

bool mergeReturnKind(Emit *e, SlotKind k, uint32_t shape) {
    if (e->returnShapeOpen) {
        e->returnShapeOpen = false;
        if (e->returnKind == SLOT_MAYBE_INST &&
            (k == SLOT_INST || k == SLOT_MAYBE_INST)) {
            e->returnShape = shape;
            return true;
        }
    }
    if (!e->sawReturn) {
        e->sawReturn = true; e->returnKind = k; e->returnShape = shape;
        return true;
    }
    if (e->returnKind == k) {
        if (e->returnShape != shape) e->returnShape = 0;
        return true;
    }
    if (e->returnKind == SLOT_DYNAMIC) {
        if (!dynamicReturnKind(k)) {
            return subWhy(e, "a body returning dynamic and also %s",
                          slotKindName(k));
        }
        return true;
    }
    bool nullable = (e->returnKind == SLOT_INST && k == SLOT_MAYBE_INST) ||
                    (e->returnKind == SLOT_MAYBE_INST && k == SLOT_INST);
    bool widerNullable =
        jitMaybeObjOn() &&
        ((e->returnKind == SLOT_OBJ &&
          (k == SLOT_MAYBE_INST || k == SLOT_NULL || k == SLOT_MAYBE_OBJ)) ||
         (k == SLOT_OBJ &&
          (e->returnKind == SLOT_MAYBE_INST || e->returnKind == SLOT_NULL ||
           e->returnKind == SLOT_MAYBE_OBJ)) ||
         (e->returnKind == SLOT_MAYBE_OBJ &&
          (k == SLOT_INST || k == SLOT_MAYBE_INST || k == SLOT_NULL)) ||
         (k == SLOT_MAYBE_OBJ &&
          (e->returnKind == SLOT_INST || e->returnKind == SLOT_MAYBE_INST ||
           e->returnKind == SLOT_NULL)));
    if (widerNullable) {
        e->returnShape = 0;
        e->returnKind = SLOT_MAYBE_OBJ;
        return true;
    }
    if (!nullable && jitDynamicReturn() && !e->osr &&
        dynamicReturnKind(e->returnKind) && dynamicReturnKind(k)) {
        if (e->hasSelfCall || e->selfSlowCount > 0) {
            return subWhy(e, "a body returning both %s and %s that also "
                             "calls itself",
                          slotKindName(e->returnKind), slotKindName(k));
        }
        if (!e->measuring && !e->dynamicReturn) {
            return subWhy(e, "a body returning both %s and %s, seen only "
                             "in the second pass",
                          slotKindName(e->returnKind), slotKindName(k));
        }
        e->returnShape = 0;
        e->returnKind = SLOT_DYNAMIC;
        return true;
    }
    if (!nullable) {
        return subWhy(e, "a body returning both %s and %s",
                      slotKindName(e->returnKind), slotKindName(k));
    }
    if (e->returnShape != shape) e->returnShape = 0;
    e->returnKind = SLOT_MAYBE_INST;
    return true;
}

static bool mergeReturnNullLit(Emit *e) {
    if (!e->sawReturn) {
        e->sawReturn = true;
        e->returnKind = SLOT_MAYBE_INST;
        e->returnShape = 0;
        e->returnShapeOpen = true;
        return true;
    }
    if (e->returnKind == SLOT_INST || e->returnKind == SLOT_MAYBE_INST) {
        e->returnKind = SLOT_MAYBE_INST;
        return true;
    }
    return mergeReturnKind(e, SLOT_MAYBE_INST, 0);
}

static bool mergeReturnNull(Emit *e) {
    if (e->sawReturn && e->returnKind != SLOT_NULL) {
        if (!jitDynamicReturn()) return false;
        return mergeReturnKind(e, SLOT_NULL, 0);
    }
    e->sawReturn  = true;
    e->returnKind = SLOT_NULL;
    return true;
}

bool emitReturn(Emit *e, int *offp) {
    int off = *offp;
    do {
        if (e->osr) {
            e->whyNot = "a return inside an OSR loop";
            return false;
        }
        uint32_t rsh = e->depth > 0 ? e->stackShape[e->depth - 1] : 0;
        bool nullLit = e->depth > 0 && e->stackNullLit[e->depth - 1];
        unsigned r;
        SlotKind k;
        if (e->depth == 0) return subWhy(e, "a return with an empty stack");
        if (!popValue(e, &r, &k)) {
            return subWhy(e, "returning a %s, which holds no register",
                          slotKindName(e->stack[e->depth - 1]));
        }
        if (nullLit && k == SLOT_MAYBE_INST) {
            if (!mergeReturnNullLit(e)) return false;
        } else if (!mergeReturnKind(e, k, rsh)) {
            return false;
        }
        emit(e, jaiA64MovX(0, r));
        emitReturnLeave(e, k);
        off += 1;
        break;
    } while (0);
    *offp = off;
    return true;
}

bool emitReturnNull(Emit *e, ObjFunction *fn, int *offp) {
    int off = *offp;
    do {
        if (e->osr) {
            e->whyNot = "a return inside an OSR loop";
            return false;
        }
        if ((fn->flags & FN_INIT) == 0) {
            if (!mergeReturnNull(e)) return false;
            emit(e, jaiA64MovzX(0, 0, 0));
            emitReturnLeave(e, SLOT_NULL);
            off += 1;
            break;
        }
        if (!localInRange(e, 0) || e->localKind[0] != SLOT_INST) return false;
        e->usesSlot0 = true;
        if (e->sawReturn && e->returnKind != SLOT_INST) return false;
        e->sawReturn  = true;
        e->returnKind = SLOT_INST;
        e->returnShape = e->localShape[0];
        {
            unsigned src = localIn(e, 0, 0);
            if (src != 0) emit(e, jaiA64MovX(0, src));
        }
        emitReturnLeave(e, SLOT_INST);
        off += 1;
        break;
    } while (0);
    *offp = off;
    return true;
}

bool emitPopReturnNull(Emit *e, ObjFunction *fn, int *offp) {
    int off = *offp;
    do {
        unsigned r;
        if (e->depth > 0 && holdsRegister(e->stack[e->depth - 1]) &&
            e->valueDepth > 0) {
            unsigned idx = e->valueDepth - 1;
            e->kPend   &= ~(1u << idx);
            e->xBorrow &= ~(1u << idx);
        }
        if (!popValue(e, &r, NULL)) return false;

        if (e->osr) {
            e->whyNot = "a return inside an OSR loop";
            return false;
        }
        if ((fn->flags & FN_INIT) == 0) {
            if (!mergeReturnNull(e)) return false;
            emit(e, jaiA64MovzX(0, 0, 0));
            emitReturnLeave(e, SLOT_NULL);
            off += 1;
            break;
        }
        if (!localInRange(e, 0) || e->localKind[0] != SLOT_INST) return false;
        e->usesSlot0 = true;
        if (e->sawReturn && e->returnKind != SLOT_INST) return false;
        e->sawReturn  = true;
        e->returnKind = SLOT_INST;
        e->returnShape = e->localShape[0];
        {
            unsigned src = localIn(e, 0, 0);
            if (src != 0) emit(e, jaiA64MovX(0, src));
        }
        emitReturnLeave(e, SLOT_INST);
        off += 1;
        break;
    } while (0);
    *offp = off;
    return true;
}

#endif
