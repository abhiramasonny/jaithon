// Global read and write arms of the JIT opcode walk.

#include "vm/jit/jit_arm64.h"
#include "vm/jit/jit_field_read.h"
#include "vm/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <string.h>
#include "vm/jit/jit_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

bool emitGetGlobal(Emit *e, ObjFunction *fn, ObjClosure *closure,
                   const uint8_t *code, int *offp, int stop) {
    int off = *offp;
    do {
        uint32_t nameIdx = jaiReadU24(code + off + 1);
        if (globalIsSelf(closure, nameIdx) &&
            !(e->osr && fn->jitFunc != NULL && jitOsrSelfGlobal())) {
            if (!pushSelf(e)) return false;
            off += 6;
            break;
        }
        ObjClass *cls = globalClass(closure, nameIdx);
        if (cls != NULL) {
            if (e->depth >= JIT_MAX_STACK) return false;
            e->stackShape[e->depth] = cls->shapeId;
            e->stackClass[e->depth] = cls;
            e->stackSeen[e->depth]  = NULL_VAL;
            e->stackLocal[e->depth] = -1;
            e->stackAscii[e->depth] = false;
            e->stackNullLit[e->depth] = false;
            e->stackUnit[e->depth]  = false;
            e->stackPinned[e->depth] = false;
            e->stack[e->depth++]    = SLOT_CLASS;
            off += 6;
            break;
        }
        {
            ObjEnum *gen = jitGlobalEnum() ? globalEnum(closure, nameIdx) : NULL;
            if (gen != NULL) {
                if (e->depth >= JIT_MAX_STACK) return false;
                if (!pushValue3(e, SLOT_OBJ, 0, NULL, OBJ_VAL(gen), -1))
                    return false;
                e->stackPinned[e->depth - 1] = true;
                emitConst64(e, pushReg(e) - 1, (int64_t)(uintptr_t)gen);
                off += 6;
                break;
            }
        }

        Value gv;
        ObjFunction *gfn = globalFunction(closure, nameIdx, &gv);
        bool callOut = gfn != NULL && gfn != fn && gfn->jitFunc == NULL &&
                       gfn->jitRefused && gfn->obsReturnKind != JAI_FB_NONE;
        if ((gfn == NULL || gfn->jitFunc == NULL) && !callOut) {
            Value nv;
            ObjNative *nat = globalNative(closure, nameIdx, &nv);
            if (nat == NULL) {
                ObjModule *ns =
                    (jitModuleNativeCalls() &&
                     primInvokePairFits(e, &fn->chunk, (uint32_t)off))
                        ? globalNamespace(closure, nameIdx)
                        : NULL;
                if (ns != NULL) {
                    if (e->depth >= JIT_MAX_STACK) return false;
                    unsigned dst = valueXReg(e, e->valueDepth);
                    if (!pushValue3(e, SLOT_OBJ, 0, NULL,
                                    OBJ_VAL((Obj *)ns), -1)) {
                        return false;
                    }
                    emitConst64(e, dst, (int64_t)(uintptr_t)ns);
                    off += 6;
                    break;
                }
                Value gvv = NULL_VAL;
                JaiEntry *gslot = globalSlot(e, closure, nameIdx, &gvv);
                SlotKind gk = SLOT_OPAQUE;
                uint32_t gshape = 0;
                ObjClass *gcls = NULL;
                if (gslot != NULL && globalKind(gvv, &gk, &gshape, &gcls)) {
                    unsigned dst = valueXReg(e, e->valueDepth);
                    unsigned tag = gk == SLOT_INT   ? VAL_INT
                                 : gk == SLOT_FLOAT ? VAL_FLOAT
                                 : gk == SLOT_BOOL  ? VAL_BOOL
                                                    : VAL_OBJ;
                    emitGlobalsGuard(e);
                    noteGlobalAccess(e, gslot, gk, false);
                    {
                        int pr = globalPromotedReg(e, gslot, gk);
                        if (pr >= 0) {
                            if (!pushValue3(e, gk, gshape, gcls, gvv, -1)) {
                                return false;
                            }
                            xBorrowLocal(e, e->valueDepth - 1, (unsigned)pr);
                            off += 6;
                            break;
                        }
                    }
                    emitConst64(e, JIT_SCRATCH_D,
                                (int64_t)(uintptr_t)gslot);
                    if (!globalTagProven(e, gslot, gk)) {
                        emit(e, jaiA64LdrW(JIT_SCRATCH_C, JIT_SCRATCH_D,
                                           (unsigned)offsetof(JaiEntry, value)));
                        emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_C, tag));
                        branchOnDeopt(e, JAI_A64_NE);
                    }
                    if (gk == SLOT_BOOL) {
                        emit(e, jaiA64LdrByte(JIT_SCRATCH_C, JIT_SCRATCH_D,
                                              (unsigned)offsetof(JaiEntry, value) + 8u));
                    } else {
                        emit(e, jaiA64LdrX(JIT_SCRATCH_C, JIT_SCRATCH_D,
                                           (unsigned)offsetof(JaiEntry, value) + 8u));
                    }
                    if (gk == SLOT_INST || gk == SLOT_LIST) {
                        emit(e, jaiA64LdrByte(JIT_SCRATCH_B, JIT_SCRATCH_C,
                                              (unsigned)offsetof(Obj, type)));
                        emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_B,
                                               gk == SLOT_INST ? OBJ_INSTANCE
                                                               : OBJ_LIST));
                        branchOnDeopt(e, JAI_A64_NE);
                    }
                    if (gk == SLOT_INST) {
                        emit(e, jaiA64LdrX(JIT_SCRATCH_B, JIT_SCRATCH_C,
                                           (unsigned)offsetof(ObjInstance, klass)));
                        emit(e, jaiA64LdrW(JIT_SCRATCH_B, JIT_SCRATCH_B,
                                           (unsigned)offsetof(ObjClass, shapeId)));
                        emitConst64(e, JIT_SCRATCH_A, (int64_t)gshape);
                        emit(e, jaiA64SubsX(31, JIT_SCRATCH_B, JIT_SCRATCH_A));
                        branchOnDeopt(e, JAI_A64_NE);
                    }
                    if (!pushValue3(e, gk, gshape, gcls, gvv, -1)) return false;
                    emit(e, jaiA64MovX(dst, JIT_SCRATCH_C));
                    off += 6;
                    break;
                }
                if (gfn != NULL && jitOsrColdWait(e, gfn)) return false;
                if ((!e->osr || jitOsrGlobalSoft()) &&
                    emitUnarmedDeopt(e, &fn->chunk, &off, stop)) {
                    break;
                }
                if (e->failed) return false;
                Value gNameVal = nameIdx < (uint32_t)fn->chunk.constants.count
                                     ? fn->chunk.constants.data[nameIdx]
                                     : NULL_VAL;
                const char *gName = IS_STRING(gNameVal)
                                        ? AS_STRING(gNameVal)->chars
                                        : "?";
                if (gslot != NULL && !IS_CLOSURE(gvv) && !IS_CLASS(gvv) &&
                    !IS_NATIVE(gvv)) {
                    return subWhy(e, "`%s` is a global of a kind the tier "
                                  "has no slot for", gName);
                }
                return subWhy(e, "`%s` is not a compiled global function",
                              gName);
            }
            if (e->depth >= JIT_MAX_STACK) return false;
            e->stackShape[e->depth] = 0;
            e->stackClass[e->depth] = (ObjClass *)(void *)AS_OBJ(nv);
            e->stackSeen[e->depth]  = nv;
            e->stackLocal[e->depth] = -1;
            e->stackAscii[e->depth] = false;
            e->stackNullLit[e->depth] = false;
            e->stackUnit[e->depth]  = false;
            e->stackPinned[e->depth] = false;
            e->stack[e->depth++]    = SLOT_NATIVE;
            off += 6;
            break;
        }
        if (e->depth >= JIT_MAX_STACK) return false;
        e->stackShape[e->depth] = 0;
        e->stackClass[e->depth] = (ObjClass *)(void *)AS_OBJ(gv);
        e->stackSeen[e->depth]  = gv;
        e->stackLocal[e->depth] = -1;
        e->stackAscii[e->depth] = false;
        e->stackNullLit[e->depth] = false;
        e->stackUnit[e->depth]  = false;
        e->stackPinned[e->depth] = false;
        e->stack[e->depth++]    = SLOT_FUNC;
        off += 6;
        break;
    } while (0);
    *offp = off;
    return true;
}

bool emitSetGlobal(Emit *e, ObjClosure *closure, const uint8_t *code,
                   int *offp) {
    int off = *offp;
    do {
        uint32_t nameIdx = jaiReadU24(code + off + 1);
        Value gvv;
        JaiEntry *gslot = globalSlot(e, closure, nameIdx, &gvv);
        if (gslot == NULL) {
            e->whyNot = "a global with no storage to store into";
            return false;
        }
        if (e->depth == 0 || !holdsRegister(e->stack[e->depth - 1])) {
            e->whyNot = "nothing on the stack to store into a global";
            return false;
        }
        SlotKind sk = e->stack[e->depth - 1];
        if (sk != SLOT_INT && sk != SLOT_FLOAT && sk != SLOT_BOOL &&
            sk != SLOT_LIST && sk != SLOT_INST && sk != SLOT_MAYBE_INST) {
            e->whyNot = "a global store of a kind that has no Value form";
            return false;
        }
        emitGlobalsGuard(e);
        noteGlobalAccess(e, gslot, sk, true);
        if (globalTagProven(e, gslot, sk)) {
            unsigned src = pushReg(e) - 1;
            emitConst64(e, JIT_SCRATCH_D, (int64_t)(uintptr_t)gslot);
            if (sk != SLOT_INT && sk != SLOT_FLOAT && sk != SLOT_BOOL)
                emitGCBarrier(e, JIT_SCRATCH_D, (unsigned)offsetof(JaiEntry, value),
                              JIT_SCRATCH_A);
            emit(e, jaiA64StrX(src, JIT_SCRATCH_D,
                               (unsigned)offsetof(JaiEntry, value) + 8u));
            int pr = globalPromotedReg(e, gslot, sk);
            if (pr >= 0) emit(e, jaiA64MovX((unsigned)pr, src));
        } else {
            unsigned src = pushReg(e) - 1;
            emitConst64(e, JIT_SCRATCH_D, (int64_t)(uintptr_t)gslot);
            unsigned skip[3];
            unsigned nskip = 0;
            emitGCBarrier(e, JIT_SCRATCH_D, (unsigned)offsetof(JaiEntry, value),
                          JIT_SCRATCH_B);
            emit(e, jaiA64LdrW(JIT_SCRATCH_B, JIT_SCRATCH_D,
                               (unsigned)offsetof(JaiEntry, value)));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_B, VAL_OBJ));
            skip[nskip++] = e->count;
            emit(e, jaiA64BCond(JAI_A64_NE, 0));
            emit(e, jaiA64LdrX(JIT_SCRATCH_B, JIT_SCRATCH_D,
                               (unsigned)offsetof(JaiEntry, value) + 8u));
            emit(e, jaiA64LdrByte(JIT_SCRATCH_C, JIT_SCRATCH_B,
                                  (unsigned)offsetof(Obj, type)));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_C, OBJ_INSTANCE));
            skip[nskip++] = e->count;
            emit(e, jaiA64BCond(JAI_A64_EQ, 0));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_C, OBJ_LIST));
            skip[nskip++] = e->count;
            emit(e, jaiA64BCond(JAI_A64_EQ, 0));
            emitVersionBump(e, closure->fn->module);
            for (unsigned si = 0; si < nskip; si++) {
                unsigned at = skip[si];
                if (at < JIT_MAX_INSTS && e->count > at) {
                    e->code[at] = jaiA64BCond(
                        si == 0 ? JAI_A64_NE : JAI_A64_EQ,
                        (int32_t)(e->count - at));
                }
            }
            emitTagFor(e, sk, src, JIT_SCRATCH_B, JIT_SCRATCH_A);
            emit(e, jaiA64StrW(JIT_SCRATCH_B, JIT_SCRATCH_D,
                               (unsigned)offsetof(JaiEntry, value)));
            emit(e, jaiA64StrX(src, JIT_SCRATCH_D,
                               (unsigned)offsetof(JaiEntry, value) + 8u));
        }
        e->wroteHeap = true;
        off += 6;
        break;
    } while (0);
    *offp = off;
    return true;
}

#endif
