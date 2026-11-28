// Emitters for descriptor calls, one per kind of callee: a global function, a module member, a module native and a class.

#include "vm/jit/jit_arm64.h"
#include "vm/jit/jit_field_read.h"
#include "vm/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <string.h>
#include "vm/jit/jit_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

bool emitCallOutResult(Emit *e, SlotKind rk, uint32_t rshape,
                       ObjClass *rcls, uint32_t after, uint8_t robj) {
    if (!pushValue(e, rk, rshape, rcls)) return false;
    if (retObjTypeOn() && rk == SLOT_OBJ && e->depth > 0) {
        e->stackObjType[e->depth - 1] = robj;
    }

    unsigned rat = e->descOffset + (unsigned)offsetof(JitCallDesc, result);
    if (rk == SLOT_MAYBE_INST) {
        emitMaybeInstResult(e, pushReg(e) - 1, rat, rshape, after);
        e->wroteHeap = true;
        return true;
    }
    if (rk == SLOT_MAYBE_OBJ) {
        e->stackObjType[e->depth - 1] = robj;
        emitMaybeObjResult(e, pushReg(e) - 1, rat, after);
        e->wroteHeap = true;
        return true;
    }
    unsigned wantTag = rk == SLOT_INT   ? VAL_INT
                     : rk == SLOT_FLOAT ? VAL_FLOAT
                     : rk == SLOT_BOOL  ? VAL_BOOL
                     : rk == SLOT_NULL  ? VAL_NULL
                                        : VAL_OBJ;
    emit(e, jaiA64LdrW(JIT_SCRATCH_A, 31, rat));
    emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, wantTag));
    branchOnDeoptAt(e, JAI_A64_NE, after, true);
    if (rk == SLOT_NULL) emit(e, jaiA64MovzX(pushReg(e) - 1, 0, 0));
    else if (rk == SLOT_BOOL) emit(e, jaiA64LdrByte(pushReg(e) - 1, 31, rat + 8));
    else emit(e, jaiA64LdrX(pushReg(e) - 1, 31, rat + 8));
    if (rk == SLOT_INST) {
        emit(e, jaiA64LdrW(JIT_SCRATCH_A, pushReg(e) - 1,
                           (unsigned)offsetof(Obj, type)));
        emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, OBJ_INSTANCE));
        branchOnDeoptAt(e, JAI_A64_NE, after, true);
    }
    if (rk == SLOT_INST && rshape != 0) {
        emit(e, jaiA64LdrX(JIT_SCRATCH_A, pushReg(e) - 1,
                           (unsigned)offsetof(ObjInstance, klass)));
        emit(e, jaiA64LdrW(JIT_SCRATCH_A, JIT_SCRATCH_A,
                           (unsigned)offsetof(ObjClass, shapeId)));
        emitConst64(e, JIT_SCRATCH_B, (int64_t)rshape);
        emit(e, jaiA64SubsXReg(31, JIT_SCRATCH_A, JIT_SCRATCH_B));
        branchOnDeoptAt(e, JAI_A64_NE, after, true);
    } else if (rk == SLOT_LIST) {
        emit(e, jaiA64LdrW(JIT_SCRATCH_A, pushReg(e) - 1,
                           (unsigned)offsetof(Obj, type)));
        emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, OBJ_LIST));
        branchOnDeoptAt(e, JAI_A64_NE, after, true);
    }
    e->wroteHeap = true;
    return true;
}

bool emitGlobalCall(Emit *e, ObjFunction *caller, unsigned argc,
                           uint32_t callOff, uint32_t after) {
    unsigned cidx = e->depth - argc - 1;
    Value cv = e->stackSeen[cidx];
    if (!IS_CLOSURE(cv)) { e->whyNot = "callee vanished"; return false; }
    ObjFunction *cfn = AS_CLOSURE(cv)->fn;

    if (cfn->jitFunc != NULL) {
        const char *saved = e->whyNot;
        if (emitDirectCall(e, caller, cfn, cv, -1, cidx, argc, callOff,
                           after, false)) {
            return true;
        }
        if (e->failed) return false;
        e->whyNot = saved;
    }

    SlotKind rk = SLOT_NULL;
    uint32_t rshape = 0;
    ObjClass *rcls = NULL;
    uint8_t robj = 0;
    bool haveKind = observedReturnKind(cfn, &rk, &rshape, &robj);
    if (!haveKind && cfn->jitFunc != NULL) {
        rk = (SlotKind)cfn->jitReturnKind;
        rshape = cfn->jitReturnShape;
        haveKind = true;
    }
    if (haveKind && (rk == SLOT_INST || rk == SLOT_MAYBE_INST) &&
        (rshape == 0 || !jaiClassForShape(rshape, &rcls) || rcls == NULL)) {
        rcls = NULL;
        rshape = 0;
    }
    if (!haveKind) {
        if (cfn->obsReturnKind == JAI_FB_NONE) e->coldCallee = true;
        if (!dynamicCallWanted(e, caller, cfn)) {
            if (cfn->obsReturnKind == JAI_FB_NONE) {
                return subWhy(e, "a callee that has not returned yet");
            }
            return subWhy(e, "a callee whose return kind is not on record");
        }
        rk = SLOT_DYNAMIC;
    }
    if (rk != SLOT_INT && rk != SLOT_FLOAT && rk != SLOT_BOOL &&
        rk != SLOT_INST && rk != SLOT_MAYBE_INST && rk != SLOT_LIST &&
        rk != SLOT_OBJ && rk != SLOT_NULL &&
        !(rk == SLOT_MAYBE_OBJ && jitMaybeObjStackOn())) {
        if (!dynamicCallWanted(e, caller, cfn)) {
            return subWhy(e, "a callee returning %s", slotKindName(rk));
        }
        rk = SLOT_DYNAMIC;
    }

    if (!emitDescriptorAt(e, cv, e->depth - argc, argc, (void *)&jitCallOut,
                          callOff, e->osr && e->inProtected)) {
        return false;
    }
    for (unsigned i = 0; i < argc; i++) {
        unsigned r;
        if (!popValue(e, &r, NULL)) return false;
    }
    if (e->depth == 0 || e->stack[e->depth - 1] != SLOT_FUNC) return false;
    e->depth--;
    if (rk == SLOT_DYNAMIC) {
        e->wroteHeap = true;
        return pushDynamicResult(e);
    }
    return emitCallOutResult(e, rk, rshape, rcls, after, robj);
}

bool emitModuleCall(Emit *e, ObjModule *m, Value calleeVal,
                           unsigned ridx, unsigned argc, uint32_t after) {
    ObjFunction *cfn = AS_CLOSURE(calleeVal)->fn;
    if (cfn->jitFunc == NULL) {
        return subWhy(e, "a module member that has not compiled");
    }
    SlotKind rk = SLOT_NULL;
    uint32_t rshape = 0;
    ObjClass *rcls = NULL;
    uint8_t robj = 0;
    if (!observedReturnKind(cfn, &rk, &rshape, &robj)) {
        rk = (SlotKind)cfn->jitReturnKind;
        rshape = cfn->jitReturnShape;
    }
    if (rk != SLOT_INT && rk != SLOT_FLOAT && rk != SLOT_BOOL &&
        rk != SLOT_INST && rk != SLOT_MAYBE_INST && rk != SLOT_LIST &&
        rk != SLOT_OBJ && rk != SLOT_NULL &&
        !(rk == SLOT_MAYBE_OBJ && jitMaybeObjStackOn())) {
        return subWhy(e, "a module member's return kind (%d)", (int)rk);
    }
    if ((rk == SLOT_INST || rk == SLOT_MAYBE_INST) &&
        (rshape == 0 || !jaiClassForShape(rshape, &rcls) || rcls == NULL)) {
        rcls = NULL;
        rshape = 0;
    }
    for (unsigned i = 0; i <= argc; i++) {
        SlotKind k = e->stack[ridx + i];
        if (k != SLOT_INT && k != SLOT_FLOAT && k != SLOT_BOOL &&
            k != SLOT_INST && k != SLOT_LIST && k != SLOT_OBJ &&
            k != SLOT_ITER && k != SLOT_MAYBE_INST) {
            return subWhy(e, "a module call over an entry of kind %d", (int)k);
        }
    }

    settleAll(e);
    unsigned rRecv = valueXReg(e, e->valueDepth - argc - 1);
    emitConst64(e, JIT_SCRATCH_C, (int64_t)(uintptr_t)m);
    emit(e, jaiA64SubsXReg(31, rRecv, JIT_SCRATCH_C));
    branchOnDeopt(e, JAI_A64_NE);

    emitConst64(e, JIT_SCRATCH_D, (int64_t)(uintptr_t)&m->version);
    emit(e, jaiA64LdrW(JIT_SCRATCH_C, JIT_SCRATCH_D, 0));
    emitConst64(e, JIT_SCRATCH_B, (int64_t)(uint32_t)m->version);
    emit(e, jaiA64SubsXReg(31, JIT_SCRATCH_C, JIT_SCRATCH_B));
    branchOnDeopt(e, JAI_A64_NE);

    if (!emitDescriptor(e, calleeVal, ridx + 1, argc, (void *)&jitCallOut)) {
        return false;
    }
    for (unsigned i = 0; i <= argc; i++) {
        unsigned r;
        if (!popValue(e, &r, NULL)) return false;
    }
    return emitCallOutResult(e, rk, rshape, rcls, after, robj);
}

typedef struct {
    const char *name;
    unsigned    argc;
    SlotKind    kind;
} PrimNativeResult;

static const PrimNativeResult kPrimNativeResults[] = {
    { "f64_sqrt",     1, SLOT_FLOAT },
    { "f64_exp",      1, SLOT_FLOAT },
    { "f64_log",      1, SLOT_FLOAT },
    { "f64_log2",     1, SLOT_FLOAT },
    { "f64_log10",    1, SLOT_FLOAT },
    { "f64_sin",      1, SLOT_FLOAT },
    { "f64_cos",      1, SLOT_FLOAT },
    { "f64_tan",      1, SLOT_FLOAT },
    { "f64_asin",     1, SLOT_FLOAT },
    { "f64_acos",     1, SLOT_FLOAT },
    { "f64_atan",     1, SLOT_FLOAT },
    { "f64_atan2",    2, SLOT_FLOAT },
    { "f64_sinh",     1, SLOT_FLOAT },
    { "f64_cosh",     1, SLOT_FLOAT },
    { "f64_tanh",     1, SLOT_FLOAT },
    { "f64_asinh",    1, SLOT_FLOAT },
    { "f64_acosh",    1, SLOT_FLOAT },
    { "f64_atanh",    1, SLOT_FLOAT },
    { "f64_floor",    1, SLOT_FLOAT },
    { "f64_ceil",     1, SLOT_FLOAT },
    { "f64_trunc",    1, SLOT_FLOAT },
    { "f64_round",    1, SLOT_FLOAT },
    { "f64_fmod",     2, SLOT_FLOAT },
    { "f64_pow",      2, SLOT_FLOAT },
    { "f64_hypot",    2, SLOT_FLOAT },
    { "f64_copysign", 2, SLOT_FLOAT },
    { "f64_ldexp",    2, SLOT_FLOAT },
    { "f64_erf",      1, SLOT_FLOAT },
    { "f64_gamma",    1, SLOT_FLOAT },
    { "f64_lgamma",   1, SLOT_FLOAT },
    { "f64_is_nan",    1, SLOT_BOOL },
    { "f64_is_inf",    1, SLOT_BOOL },
    { "f64_is_finite", 1, SLOT_BOOL },
};

static bool primNativeResultKind(const char *nm, unsigned argc, SlotKind *k) {
    for (size_t i = 0; i < sizeof kPrimNativeResults / sizeof kPrimNativeResults[0]; i++) {
        if (kPrimNativeResults[i].argc == argc &&
            strcmp(kPrimNativeResults[i].name, nm) == 0) {
            *k = kPrimNativeResults[i].kind;
            return true;
        }
    }
    return false;
}

static bool primTrailingResultKind(const Chunk *chunk, uint32_t after,
                                   SlotKind *k) {
    if (after >= (uint32_t)chunk->count) return false;
    uint8_t op = chunk->code[after];
    if (op == OP_POP || op == OP_POP_RETURN_NULL) {
        *k = SLOT_OPAQUE;
        return true;
    }
    if (op != OP_TYPE_GUARD || after + 4 > (uint32_t)chunk->count) return false;
    uint32_t idx = jaiReadU24(chunk->code + after + 1);
    if (idx >= (uint32_t)chunk->constants.count) return false;
    Value t = chunk->constants.data[idx];
    if (!IS_STRING(t)) return false;
    const char *tn = AS_STRING(t)->chars;
    if (strcmp(tn, "bool") == 0) *k = SLOT_BOOL;
    else if (strcmp(tn, "int") == 0) *k = SLOT_INT;
    else if (strcmp(tn, "float") == 0) *k = SLOT_FLOAT;
    else return false;
    return true;
}

static bool primResultKind(const Chunk *chunk, const char *nm, unsigned argc,
                           uint32_t after, SlotKind *k) {
    return primNativeResultKind(nm, argc, k) ||
           primTrailingResultKind(chunk, after, k);
}

bool primInvokePairFits(const Emit *e, const Chunk *chunk, uint32_t off) {
    if (e->chunkDepth == NULL || e->osr || e->inlining) return false;
    if (off >= (uint32_t)e->chunkDepthCount) return false;
    const int base = e->chunkDepth[off];
    const uint8_t *code = chunk->code;
    uint32_t p = off + 6;
    while (p < (uint32_t)chunk->count) {
        if (p >= (uint32_t)e->chunkDepthCount) return false;
        if (code[p] == OP_INVOKE) {
            unsigned argc = code[p + 4];
            if (e->chunkDepth[p] - (int)(argc + 1u) == base) {
                if (argc + 1u > (unsigned)JIT_MAX_ARGS_OUT) return false;
                uint32_t nameIdx = jaiReadU24(code + p + 1);
                if (nameIdx >= (uint32_t)chunk->constants.count) return false;
                Value nm = chunk->constants.data[nameIdx];
                if (!IS_STRING(nm)) return false;
                SlotKind rk;
                return primResultKind(chunk, AS_STRING(nm)->chars, argc,
                                      p + 7, &rk);
            }
        }
        unsigned len = instructionLength(chunk, p);
        if (len == 0) return false;
        p += len;
    }
    return false;
}

bool emitModuleNativeCall(Emit *e, const Chunk *chunk, ObjModule *m,
                          Value calleeVal, unsigned ridx, unsigned argc,
                          uint32_t after) {
    ObjNative *nat = AS_NATIVE(calleeVal);
    SlotKind rk;
    if (!primResultKind(chunk, nat->name != NULL ? nat->name->chars : "",
                        argc, after, &rk)) {
        return subWhy(e, "`%s.%s`'s result kind is not on record",
                      m->name != NULL ? m->name->chars : "?",
                      nat->name != NULL ? nat->name->chars : "?");
    }
    for (unsigned i = 0; i <= argc; i++) {
        SlotKind k = e->stack[ridx + i];
        if (k != SLOT_INT && k != SLOT_FLOAT && k != SLOT_BOOL &&
            k != SLOT_INST && k != SLOT_LIST && k != SLOT_OBJ &&
            k != SLOT_ITER && k != SLOT_MAYBE_INST) {
            return subWhy(e, "a module call over an entry of kind %d", (int)k);
        }
    }

    settleAll(e);
    emitConst64(e, JIT_SCRATCH_D, (int64_t)(uintptr_t)&m->version);
    emit(e, jaiA64LdrW(JIT_SCRATCH_C, JIT_SCRATCH_D, 0));
    emitConst64(e, JIT_SCRATCH_B, (int64_t)(uint32_t)m->version);
    emit(e, jaiA64SubsXReg(31, JIT_SCRATCH_C, JIT_SCRATCH_B));
    branchOnDeopt(e, JAI_A64_NE);

    if (!emitDescriptor(e, calleeVal, ridx + 1, argc, (void *)&jitCallOut)) {
        return false;
    }
    for (unsigned i = 0; i <= argc; i++) {
        unsigned r;
        if (!popValue(e, &r, NULL)) return false;
    }
    if (rk == SLOT_OPAQUE) {
        if (!pushValue(e, SLOT_NULL, 0, NULL)) return false;
        emit(e, jaiA64MovzX(pushReg(e) - 1, 0, 0));
        e->wroteHeap = true;
        return true;
    }
    return emitCallOutResult(e, rk, 0, NULL, after, 0);
}

bool emitClassCall(Emit *e, ObjClass *klass, JaiEntry *slot,
                          Value calleeVal, unsigned ridx, unsigned argc,
                          uint32_t after) {
    ObjFunction *cfn = AS_CLOSURE(calleeVal)->fn;
    if (cfn->jitFunc == NULL) {
        return subWhy(e, "a static that has not compiled");
    }
    SlotKind rk = SLOT_NULL;
    uint32_t rshape = 0;
    ObjClass *rcls = NULL;
    uint8_t robj = 0;
    if (!observedReturnKind(cfn, &rk, &rshape, &robj)) {
        rk = (SlotKind)cfn->jitReturnKind;
        rshape = cfn->jitReturnShape;
    }
    if (rk != SLOT_INT && rk != SLOT_FLOAT && rk != SLOT_BOOL &&
        rk != SLOT_INST && rk != SLOT_MAYBE_INST && rk != SLOT_LIST &&
        rk != SLOT_OBJ && rk != SLOT_NULL &&
        !(rk == SLOT_MAYBE_OBJ && jitMaybeObjStackOn())) {
        return subWhy(e, "a static's return kind (%s)", slotKindName(rk));
    }
    if ((rk == SLOT_INST || rk == SLOT_MAYBE_INST) &&
        (rshape == 0 || !jaiClassForShape(rshape, &rcls) || rcls == NULL)) {
        rcls = NULL;
        rshape = 0;
    }
    for (unsigned i = 1; i <= argc; i++) {
        SlotKind k = e->stack[ridx + i];
        if (k != SLOT_INT && k != SLOT_FLOAT && k != SLOT_BOOL &&
            k != SLOT_INST && k != SLOT_LIST && k != SLOT_OBJ &&
            k != SLOT_ITER && k != SLOT_MAYBE_INST) {
            return subWhy(e, "a static call over an argument of kind %s",
                          slotKindName(k));
        }
    }

    settleAll(e);
    emitConst64(e, JIT_SCRATCH_D,
                (int64_t)(uintptr_t)&klass->statics.keyVersion);
    emit(e, jaiA64LdrW(JIT_SCRATCH_C, JIT_SCRATCH_D, 0));
    emitConst64(e, JIT_SCRATCH_B, (int64_t)(uint32_t)klass->statics.keyVersion);
    emit(e, jaiA64SubsXReg(31, JIT_SCRATCH_C, JIT_SCRATCH_B));
    branchOnDeopt(e, JAI_A64_NE);

    emitConst64(e, JIT_SCRATCH_D, (int64_t)(uintptr_t)slot);
    emit(e, jaiA64LdrW(JIT_SCRATCH_C, JIT_SCRATCH_D,
                       (unsigned)offsetof(JaiEntry, value)));
    emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_C, VAL_OBJ));
    branchOnDeopt(e, JAI_A64_NE);
    emit(e, jaiA64LdrX(JIT_SCRATCH_C, JIT_SCRATCH_D,
                       (unsigned)offsetof(JaiEntry, value) + 8u));
    emitConstCmp(e, JIT_SCRATCH_B, (int64_t)(uintptr_t)AS_OBJ(calleeVal));
    emit(e, jaiA64SubsXReg(31, JIT_SCRATCH_C, JIT_SCRATCH_B));
    branchOnDeopt(e, JAI_A64_NE);

    if (!emitDescriptor(e, calleeVal, ridx + 1, argc, (void *)&jitCallOut)) {
        return false;
    }
    for (unsigned i = 0; i < argc; i++) {
        unsigned r;
        if (!popValue(e, &r, NULL)) return false;
    }
    if (e->depth == 0 || e->stack[e->depth - 1] != SLOT_CLASS) return false;
    e->depth--;
    return emitCallOutResult(e, rk, rshape, rcls, after, robj);
}

#endif
