// Arm64 JIT emitters for local and upvalue access: GET_LOCAL, SET_LOCAL, BIND and GET_UPVALUE.

#include "vm/jit/jit_arm64.h"
#include "vm/jit/jit_field_read.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "vm/jit/jit_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

bool emitGetLocal(Emit *e, const uint8_t *code, int *offp, int stop) {
    int off = *offp;
    do {
        unsigned slot = jaiReadU16(code + off + 1);
        if (slot <= JIT_MAX_SLOTS && e->sinkOf[slot] != 0) {
            if (!sinkPushRef(e, slot)) return false;
            off += 3;
            break;
        }
        if (!localInRange(e, slot)) {
            e->whyNot = "a local outside the compiled window";
            return false;
        }
        if (e->localKind[slot] == SLOT_OPAQUE) {
            e->whyNot = "a local of no known kind";
            return false;
        }
        if (slot == 0) e->usesSlot0 = true;
        if (!pushValue3(e, e->localKind[slot], e->localShape[slot],
                        e->localClass[slot],
                        seenLocal(e, slot),
                        (int)slot)) {
            return false;
        }
        if (e->localKind[slot] == SLOT_INT && slot <= UINT8_MAX) {
            unsigned at = e->valueDepth - 1;
            e->idxKnown |= 1u << at;
            e->idxBase[at] = (uint8_t)slot;
            e->idxOff[at]  = 0;
        }
        if (e->localKind[slot] == SLOT_FLOAT && !e->dynamicLocal[slot] &&
            fpWorthLoading(e, code, off + 3, stop)) {
            unsigned idx = e->valueDepth - 1;
            if (e->slotFpReg[slot] != 0) {
                fpBorrowLocal(e, idx, e->slotFpReg[slot]);
            } else {
                localInFp(e, slot, fpRegAt(e, idx));
                fpClaim(e, idx);
            }
        } else {
            unsigned home = localHomeX(e, slot);
            if (home != 0) {
                xBorrowLocal(e, e->valueDepth - 1, home);
                noteLocalBorrowed(e, slot);
            } else {
                unsigned dst = pushReg(e) - 1;
                unsigned src = localIn(e, slot, dst);
                if (src != dst) emit(e, jaiA64MovX(dst, src));
            }
            if (e->localKind[slot] == SLOT_FLOAT && !e->dynamicLocal[slot]) {
                fpSrcNote(e, e->valueDepth - 1, slot);
            }
        }
        off += 3;
        break;
    } while (0);
    *offp = off;
    return true;
}

bool emitGetLocal2(Emit *e, const uint8_t *code, int *offp, int stop) {
    int off = *offp;
    do {
        unsigned a = jaiReadU16(code + off + 1);
        unsigned b = jaiReadU16(code + off + 3);
        if (e->sinkCount != 0 &&
            ((a <= JIT_MAX_SLOTS && e->sinkOf[a] != 0) ||
             (b <= JIT_MAX_SLOTS && e->sinkOf[b] != 0))) {
            for (unsigned k = 0; k < 2; k++) {
                unsigned slot = k == 0 ? a : b;
                if (slot <= JIT_MAX_SLOTS && e->sinkOf[slot] != 0) {
                    if (!sinkPushRef(e, slot)) return false;
                    continue;
                }
                uint8_t synth[64];
                int rest = stop - (off + 5);
                if (rest < 0) rest = 0;
                if (rest > (int)sizeof synth - 3) rest = (int)sizeof synth - 3;
                synth[0] = OP_GET_LOCAL;
                synth[1] = (uint8_t)(slot & 0xffu);
                synth[2] = (uint8_t)(slot >> 8);
                memcpy(synth + 3, code + off + 5, (size_t)rest);
                int soff = 0;
                if (!emitGetLocal(e, synth, &soff, 3 + rest)) return false;
            }
            off += 5;
            break;
        }
        bool guardFollows = b <= JIT_MAX_SLOTS && e->dynamicLocal[b];
        for (unsigned k = 0; k < 2; k++) {
            unsigned slot = k == 0 ? a : b;
            if (!localInRange(e, slot)) {
                e->whyNot = "a local outside the compiled window";
                return false;
            }
            if (e->localKind[slot] == SLOT_OPAQUE) {
                e->whyNot = "a local of no known kind";
                return false;
            }
            if (slot == 0) e->usesSlot0 = true;
            if (!pushValue3(e, e->localKind[slot], e->localShape[slot],
                            e->localClass[slot],
                            seenLocal(e, slot),
                            (int)slot)) {
                return false;
            }
            if (e->localKind[slot] == SLOT_INT && slot <= UINT8_MAX) {
                unsigned at = e->valueDepth - 1;
                e->idxKnown |= 1u << at;
                e->idxBase[at] = (uint8_t)slot;
                e->idxOff[at]  = 0;
            }
            if (e->localKind[slot] == SLOT_FLOAT &&
                !e->dynamicLocal[slot] &&
                fpWorthLoading(e, code, off + 5, stop)) {
                unsigned idx = e->valueDepth - 1;
                if (e->slotFpReg[slot] != 0 && !(k == 0 && guardFollows)) {
                    fpBorrowLocal(e, idx, e->slotFpReg[slot]);
                } else {
                    localInFp(e, slot, fpRegAt(e, idx));
                    fpClaim(e, idx);
                }
            } else {
                unsigned home = localHomeX(e, slot);
                if (home != 0) {
                    xBorrowLocal(e, e->valueDepth - 1, home);
                    noteLocalBorrowed(e, slot);
                } else {
                    unsigned dst = pushReg(e) - 1;
                    unsigned src = localIn(e, slot, dst);
                    if (src != dst) emit(e, jaiA64MovX(dst, src));
                }
                if (e->localKind[slot] == SLOT_FLOAT &&
                    !e->dynamicLocal[slot]) {
                    fpSrcNote(e, e->valueDepth - 1, slot);
                }
            }
        }
        off += 5;
        break;
    } while (0);
    *offp = off;
    return true;
}

static void repinForLocal(Emit *e, unsigned slot) {
    unsigned top = e->depth - 1;
    if (e->stack[top] != SLOT_INST || e->stackClass[top] != NULL) return;
    if (slot > JIT_MAX_SLOTS || !e->localTyped[slot] || e->dynamicLocal[slot]) {
        return;
    }
    SlotKind lk = e->localKind[slot];
    if (lk != SLOT_INST && lk != SLOT_MAYBE_INST) return;
    if (e->localShape[slot] == 0 || e->localClass[slot] == NULL) return;
    (void)repinInstanceAt(e, top, e->localClass[slot]);
}

bool emitSetLocal(Emit *e, const uint8_t *code, int *offp) {
    int off = *offp;
    do {
        unsigned slot = jaiReadU16(code + off + 1);
        if (!localInRange(e, slot)) return false;
        if (slot == 0) e->usesSlot0 = true;
        if (e->depth == 0 || !holdsRegister(e->stack[e->depth - 1])) return false;
        repinForLocal(e, slot);
        if (!adoptLocalKind(e, slot, e->stack[e->depth - 1],
                            e->stackShape[e->depth - 1],
                            e->stackClass[e->depth - 1])) {
            e->whyNot = kindClash(e, slot);
            return false;
        }
        if (!e->fpOff && !e->dynamicLocal[slot] &&
            e->stack[e->depth - 1] == SLOT_FLOAT &&
            (e->fpLive & (1u << (e->valueDepth - 1)))) {
            localOutFp(e, slot, fpHeldIn(e, e->valueDepth - 1));
        } else {
            localOut(e, slot, xHeldIn(e, e->valueDepth - 1));
        }
        off += 3;
        break;
    } while (0);
    *offp = off;
    return true;
}

bool emitBind(Emit *e, const uint8_t *code, int *offp) {
    int off = *offp;
    do {
        unsigned slot = jaiReadU16(code + off + 1);
        if (slot <= JIT_MAX_SLOTS && e->sinkOf[slot] != 0 && !e->inlining) {
            if (!sinkBindResult(e, slot)) return false;
            off += 3;
            break;
        }
        if (!localInRange(e, slot)) return false;
        if (slot == 0) e->usesSlot0 = true;
        if (e->depth == 0 || !holdsRegister(e->stack[e->depth - 1])) return false;
        repinForLocal(e, slot);
        if (!adoptLocalKindSeen(e, slot, e->stack[e->depth - 1],
                                e->stackShape[e->depth - 1],
                                e->stackClass[e->depth - 1],
                                e->stackSeen[e->depth - 1])) {
            e->whyNot = kindClash(e, slot);
            return false;
        }
        if (e->stackElemDecl[e->depth - 1] != 0) {
            e->localElemDecl[slot] = e->stackElemDecl[e->depth - 1];
        }
        e->localObjType[slot] = e->stackObjType[e->depth - 1];
        if (!e->fpOff && !e->dynamicLocal[slot] &&
            e->stack[e->depth - 1] == SLOT_FLOAT &&
            (e->fpLive & (1u << (e->valueDepth - 1)))) {
            unsigned idx = e->valueDepth - 1;
            unsigned held = fpHeldIn(e, idx);
            unsigned r2; SlotKind k2;
            if (!popValueRaw(e, &r2, &k2)) return false;
            localOutFp(e, slot, held);
            off += 3;
            break;
        }
        unsigned r;
        if (!popValue(e, &r, NULL)) return false;
        localOut(e, slot, r);
        off += 3;
        break;
    } while (0);
    *offp = off;
    return true;
}

static int closUpReg(const Emit *e, ObjClosure *closure, unsigned index,
                     SlotKind *kindOut, Value *seenOut) {
    if (!e->inlining || e->inlClosHoist == 0 ||
        e->inlClosHoist > e->closHoistCount) {
        return -1;
    }
    unsigned h = e->inlClosHoist - 1u;
    Value seen = NULL_VAL;
    if (index < (unsigned)closure->upvalueCount &&
        closure->upvalues[index] != NULL) {
        seen = *closure->upvalues[index]->location;
    }
    SlotKind sk = IS_INT(seen) ? SLOT_INT
                : IS_FLOAT(seen) ? SLOT_FLOAT
                : IS_BOOL(seen) ? SLOT_BOOL : SLOT_OPAQUE;
    for (unsigned u = 0; u < e->closHoist[h].upCount; u++) {
        if (e->closHoist[h].upIdx[u] != index) continue;
        if ((SlotKind)e->closHoist[h].upKind[u] != sk) return -1;
        if (kindOut != NULL) *kindOut = sk;
        if (seenOut != NULL) *seenOut = seen;
        return e->closHoist[h].upReg[u];
    }
    return -1;
}

bool closUpHoisted(const Emit *e, ObjClosure *closure, unsigned index) {
    return jitInlineBorrow() && closUpReg(e, closure, index, NULL, NULL) >= 0;
}

bool emitGetUpvalue(Emit *e, ObjFunction *fn, ObjClosure *closure,
                    const uint8_t *code, int *offp) {
    int off = *offp;
    do {
        unsigned index = code[off + 1];
        if (index >= (unsigned)fn->upvalueCount) return false;
        unsigned creg;
        {
            SlotKind sk;
            Value seen;
            int ur = closUpReg(e, closure, index, &sk, &seen);
            if (ur >= 0) {
                if (!pushValue3(e, sk, 0, NULL, seen, -1)) return false;
                if (jitInlineBorrow()) {
                    xBorrowLocal(e, e->valueDepth - 1, (unsigned)ur);
                } else {
                    emit(e, jaiA64MovX(pushReg(e) - 1, (unsigned)ur));
                }
                *offp = off + 2;
                return true;
            }
        }
        if (e->inlining) {
            if (e->inlClosureReg < 0) return false;
            creg = (unsigned)e->inlClosureReg;
        } else {
            if (!e->usesUpvalues) return false;
            creg = closureReg(e);
        }

        emit(e, jaiA64LdrX(JIT_SCRATCH_A, creg,
                           (unsigned)offsetof(ObjClosure, upvalues)));
        emit(e, jaiA64LdrX(JIT_SCRATCH_A, JIT_SCRATCH_A, index * 8u));
        emit(e, jaiA64LdrX(JIT_SCRATCH_A, JIT_SCRATCH_A,
                           (unsigned)offsetof(ObjUpvalue, location)));
        emit(e, jaiA64LdrW(JIT_SCRATCH_B, JIT_SCRATCH_A, 0));

        Value seen = NULL_VAL;
        ObjClosure *cl = closure;
        if (index < (unsigned)cl->upvalueCount && cl->upvalues[index] != NULL) {
            seen = *cl->upvalues[index]->location;
        }
        SlotKind kind;
        unsigned tag;
        uint32_t seenShape = 0;
        ObjClass *seenClass = NULL;
        if (IS_INT(seen))        { kind = SLOT_INT;   tag = VAL_INT; }
        else if (IS_FLOAT(seen)) { kind = SLOT_FLOAT; tag = VAL_FLOAT; }
        else if (IS_BOOL(seen))  { kind = SLOT_BOOL;  tag = VAL_BOOL; }
        else if (IS_LIST(seen))  { kind = SLOT_LIST;  tag = VAL_OBJ; }
        else if (rawObjValue(seen)) { kind = SLOT_OBJ; tag = VAL_OBJ; }
        else if (IS_INSTANCE(seen) && AS_INSTANCE(seen)->klass != NULL) {
            kind = SLOT_INST; tag = VAL_OBJ;
            seenClass = AS_INSTANCE(seen)->klass;
            seenShape = seenClass->shapeId;
        } else if (IS_CLOSURE(seen) && !e->inlining) {
            kind = SLOT_OBJ; tag = VAL_OBJ;
        } else return false;

        emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_B, tag));
        branchOnDeopt(e, JAI_A64_NE);
        if (kind == SLOT_LIST || IS_CLOSURE(seen)) {
            emit(e, jaiA64LdrX(JIT_SCRATCH_D, JIT_SCRATCH_A, 8));
            emit(e, jaiA64LdrW(JIT_SCRATCH_B, JIT_SCRATCH_D,
                               (unsigned)offsetof(Obj, type)));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_B,
                                   kind == SLOT_LIST ? OBJ_LIST : OBJ_CLOSURE));
            branchOnDeopt(e, JAI_A64_NE);
        } else if (kind == SLOT_INST) {
            emit(e, jaiA64LdrX(JIT_SCRATCH_D, JIT_SCRATCH_A, 8));
            emit(e, jaiA64LdrW(JIT_SCRATCH_B, JIT_SCRATCH_D,
                               (unsigned)offsetof(Obj, type)));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_B, OBJ_INSTANCE));
            branchOnDeopt(e, JAI_A64_NE);
            emit(e, jaiA64LdrX(JIT_SCRATCH_D, JIT_SCRATCH_D,
                               (unsigned)offsetof(ObjInstance, klass)));
            emit(e, jaiA64LdrW(JIT_SCRATCH_D, JIT_SCRATCH_D,
                               (unsigned)offsetof(ObjClass, shapeId)));
            emitConst64(e, JIT_SCRATCH_B, (int64_t)seenShape);
            emit(e, jaiA64SubsXReg(31, JIT_SCRATCH_D, JIT_SCRATCH_B));
            branchOnDeopt(e, JAI_A64_NE);
        }
        if (!pushValue3(e, kind, seenShape, seenClass, seen, -1)) return false;
        if (kind == SLOT_BOOL) {
            emit(e, jaiA64LdrByte(pushReg(e) - 1, JIT_SCRATCH_A, 8));
        } else {
            emit(e, jaiA64LdrX(pushReg(e) - 1, JIT_SCRATCH_A, 8));
        }
        off += 2;
        break;
    } while (0);
    *offp = off;
    return true;
}

#endif
