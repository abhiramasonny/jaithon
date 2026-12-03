// jit_body_match.c -- the enum-variant `match` arms of the opcode walk.

#include "vm/jit/jit_arm64.h"
#include "vm/jit/jit_field_read.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "vm/jit/jit_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

_Thread_local bool gMatchUsed;
_Thread_local bool gNoMatchArm;

static bool matchArmOn(const Emit *e) {
    return !e->osr && !e->inlining && !gNoMatchArm && jitMatchArm();
}

static ObjEnum *matchEnumType(ObjClosure *closure, uint32_t nameIdx) {
    ObjFunction *fn = closure->fn;
    if (fn->module == NULL) return NULL;
    if (nameIdx >= (uint32_t)fn->chunk.constants.count) return NULL;
    Value k = fn->chunk.constants.data[nameIdx];
    if (!IS_STRING(k)) return NULL;
    ObjString *name = AS_STRING(k);
    if (name->length <= 0) return NULL;
    if (memchr(name->chars, '.', (size_t)name->length) != NULL) return NULL;
    Value bound;
    if (!jaiModuleGet(fn->module, name, &bound)) return NULL;
    return IS_ENUM(bound) ? AS_ENUM(bound) : NULL;
}

static bool matchMissResume(Emit *e, const ObjFunction *fn, int off, int len,
                            int16_t jump, uint32_t *out) {
    if (e->osr || e->inlining) return false;
    if (e->chunkDepth == NULL) return false;
    if (jump <= 0) return false;
    if (e->depth != 1 || e->valueDepth != 1) return false;
    int64_t t = (int64_t)off + len + jump;
    if (t <= 0 || t + 1 >= (int64_t)fn->chunk.count) return false;
    if (t + 1 >= (int64_t)e->chunkDepthCount) return false;
    if (fn->chunk.code[t] != OP_POP) return false;
    if (e->chunkDepth[t] != 1 || e->chunkDepth[t + 1] != 0) return false;
    *out = (uint32_t)(t + 1);
    return true;
}

bool popSkipTarget(const Emit *e, uint32_t at) {
    for (unsigned i = 0; i < e->popSkipCount; i++) {
        if (e->popSkip[i] == at) return true;
    }
    return false;
}

static bool notePopSkip(Emit *e, uint32_t at) {
    if (popSkipTarget(e, at)) return true;
    if (e->popSkipCount >= JIT_MAX_POPSKIP) return false;
    e->popSkip[e->popSkipCount++] = at;
    return true;
}

_Static_assert(offsetof(Obj, type) % 4 == 0,
               "Obj::type is read with a scaled 32-bit load");
_Static_assert(offsetof(ObjEnumVal, type) % 8 == 0,
               "ObjEnumVal::type is read with a scaled 64-bit load");
_Static_assert(offsetof(ObjEnumVal, tag) % 2 == 0,
               "ObjEnumVal::tag is read with a scaled 16-bit load");
_Static_assert(sizeof ((ObjEnumVal *)0)->tag == 2,
               "OP_ENUM_TAG's arm emits a halfword load for the tag");

static void emitEnumTypeGuard(Emit *e, unsigned rSubj, ObjEnum *type,
                              uint32_t miss) {
    emit(e, jaiA64LdrW(JIT_SCRATCH_A, rSubj, (unsigned)offsetof(Obj, type)));
    emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, OBJ_ENUM_VAL));
    branchTo(e, miss, true, JAI_A64_NE);
    emit(e, jaiA64LdrX(JIT_SCRATCH_A, rSubj,
                       (unsigned)offsetof(ObjEnumVal, type)));
    emitConstCmp(e, JIT_SCRATCH_B, (int64_t)(uintptr_t)type);
    emit(e, jaiA64SubsXReg(31, JIT_SCRATCH_A, JIT_SCRATCH_B));
    branchTo(e, miss, true, JAI_A64_NE);
}

static void swapPopEntry(Emit *e) {
    unsigned t = e->depth - 1, u = e->depth - 2;
    e->stack[u]         = e->stack[t];
    e->stackShape[u]    = e->stackShape[t];
    e->stackClass[u]    = e->stackClass[t];
    e->stackSeen[u]     = e->stackSeen[t];
    e->stackLocal[u]    = e->stackLocal[t];
    e->stackLocalEpoch[u] = e->stackLocalEpoch[t];
    e->stackAscii[u]    = e->stackAscii[t];
    e->stackUnit[u]     = e->stackUnit[t];
    e->stackNullLit[u]  = e->stackNullLit[t];
    e->stackObjType[u]  = e->stackObjType[t];
    e->stackElem[u]     = e->stackElem[t];
    e->stackElemDecl[u] = e->stackElemDecl[t];
    e->depth--;
    e->valueDepth--;
    e->fpLive   &= ~(1u << e->valueDepth);
    e->fpBorrow &= ~(1u << e->valueDepth);
    e->fpSrc    &= ~(3u << (e->valueDepth > 0 ? e->valueDepth - 1 : 0));
    e->kPend    &= ~(1u << e->valueDepth);
    e->kKnown   &= ~(1u << e->valueDepth);
    e->fTwo     &= ~(3u << (e->valueDepth > 0 ? e->valueDepth - 1 : 0));
    e->xBorrow  &= ~(1u << e->valueDepth);
    e->idxKnown &= ~(1u << e->valueDepth);
}

JitArmResult emitMatchTypePop(Emit *e, ObjClosure *closure,
                              const uint8_t *code, int *offp) {
    int off = *offp;
    ObjFunction *fn = closure->fn;
    do {
        if (!matchArmOn(e)) goto unarmedOpcode;
        uint32_t nameIdx = jaiReadU24(code + off + 1);
        int16_t  jump    = jaiReadI16(code + off + 4);
        uint32_t miss;
        if (!matchMissResume(e, fn, off, 6, jump, &miss)) goto unarmedOpcode;
        if (e->stack[e->depth - 1] != SLOT_OBJ) goto unarmedOpcode;
        ObjEnum *et = matchEnumType(closure, nameIdx);
        if (et == NULL) goto unarmedOpcode;
        if (!notePopSkip(e, miss)) goto unarmedOpcode;
        unsigned rSubj;
        if (!popValue(e, &rSubj, NULL)) goto unarmedOpcode;
        gMatchUsed = true;
        emitEnumTypeGuard(e, rSubj, et, miss);
        off += 6;
        break;
    } while (0);
    *offp = off;
    return JIT_ARM_OK;
unarmedOpcode:
    *offp = off;
    return JIT_ARM_UNARMED;
}

JitArmResult emitEnumTag(Emit *e, int *offp) {
    int off = *offp;
    do {
        if (!matchArmOn(e)) goto unarmedOpcode;
        if (e->depth == 0) goto unarmedOpcode;
        if (e->stack[e->depth - 1] != SLOT_OBJ) goto unarmedOpcode;
        if (e->depth >= JIT_MAX_STACK) goto unarmedOpcode;
        if (!e->measuring && e->valueDepth + 1 > valueBankRoom(e)) {
            goto unarmedOpcode;
        }
        gMatchUsed = true;
        unsigned rSubj = xHeldIn(e, e->valueDepth - 1);
        emit(e, jaiA64LdrW(JIT_SCRATCH_A, rSubj,
                           (unsigned)offsetof(Obj, type)));
        emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, OBJ_ENUM_VAL));
        branchOnDeopt(e, JAI_A64_NE);
        if (e->failed) return JIT_ARM_REFUSED;
        if (!pushValue(e, SLOT_INT, 0, NULL)) return JIT_ARM_REFUSED;
        emit(e, jaiA64LdrHalf(pushReg(e) - 1, rSubj,
                              (unsigned)offsetof(ObjEnumVal, tag)));
        off += 1;
        break;
    } while (0);
    *offp = off;
    return JIT_ARM_OK;
unarmedOpcode:
    *offp = off;
    return JIT_ARM_UNARMED;
}

JitArmResult emitSwapPop(Emit *e, int *offp) {
    int off = *offp;
    do {
        if (!matchArmOn(e)) goto unarmedOpcode;
        if (e->depth < 2) goto unarmedOpcode;
        if (!holdsRegister(e->stack[e->depth - 1]) ||
            !holdsRegister(e->stack[e->depth - 2])) goto unarmedOpcode;
        if ((e->idxKnown & (3u << (e->valueDepth - 2))) != 0) {
            goto unarmedOpcode;
        }
        gMatchUsed = true;
        fpSyncAll(e);
        settleAll(e);
        unsigned rTop   = valueXReg(e, e->valueDepth - 1);
        unsigned rUnder = valueXReg(e, e->valueDepth - 2);
        if (rTop != rUnder) emit(e, jaiA64MovX(rUnder, rTop));
        swapPopEntry(e);
        off += 1;
        break;
    } while (0);
    *offp = off;
    return JIT_ARM_OK;
unarmedOpcode:
    *offp = off;
    return JIT_ARM_UNARMED;
}

JitArmResult emitMatchConstPop(Emit *e, ObjFunction *fn, const uint8_t *code,
                               int *offp, bool *afterUncondp) {
    int off = *offp;
    do {
        if (!matchArmOn(e)) goto unarmedOpcode;
        uint32_t kIdx = jaiReadU24(code + off + 1);
        int16_t  jump = jaiReadI16(code + off + 4);
        uint32_t miss;
        if (kIdx >= (uint32_t)fn->chunk.constants.count) goto unarmedOpcode;
        Value k = fn->chunk.constants.data[kIdx];
        if (!IS_INT(k)) goto unarmedOpcode;
        if (!matchMissResume(e, fn, off, 6, jump, &miss)) goto unarmedOpcode;
        if (e->stack[e->depth - 1] != SLOT_INT) goto unarmedOpcode;
        int succ = off + 6;
        int64_t armBody = -1;
        if (miss == (uint32_t)(succ + 4) && code[succ] == OP_JUMP) {
            armBody = (int64_t)succ + 3 + jaiReadI16(code + succ + 1);
            if (armBody < 0 || armBody >= fn->chunk.count) {
                goto unarmedOpcode;
            }
        }
        if (!notePopSkip(e, miss)) goto unarmedOpcode;
        unsigned rTag;
        if (!popValue(e, &rTag, NULL)) goto unarmedOpcode;
        gMatchUsed = true;
        int64_t kv = AS_INT(k);
        if (kv >= 0 && kv <= 4095) {
            emitCmpImm(e, rTag, kv);
        } else {
            emitConst64(e, JIT_SCRATCH_A, kv);
            emit(e, jaiA64SubsXReg(31, rTag, JIT_SCRATCH_A));
        }
        branchTo(e, miss, true, JAI_A64_NE);
        if (armBody >= 0) {
            branchTo(e, (uint32_t)armBody, false, 0);
            off = (int)miss;
            *afterUncondp = true;
        } else {
            off = succ;
        }
        break;
    } while (0);
    *offp = off;
    return JIT_ARM_OK;
unarmedOpcode:
    *offp = off;
    return JIT_ARM_UNARMED;
}

#endif
