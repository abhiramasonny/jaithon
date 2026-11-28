// jit_body_dynamic.c -- the arms for values of no known kind: each lives as a
// full Value in a memory home and reaches the runtime through generic C paths.

#include "vm/jit/jit_arm64.h"
#include "vm/jit/jit_field_read.h"
#include "vm/vm.h"
#include "vm/bytecode/verify.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "vm/jit/jit_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

static int consumedTop(const Emit *e, const uint8_t *code, int off) {
    switch ((OpCode)code[off]) {
    case OP_GET_LOCAL: case OP_GET_LOCAL2: case OP_INT: case OP_CONST:
    case OP_TRUE: case OP_FALSE: case OP_NULL: case OP_GET_UPVALUE:
    case OP_GET_GLOBAL: case OP_JUMP: case OP_LOOP: case OP_RETURN_NULL:
    case OP_GET_FIELD_LOCAL: case OP_INC_LOCAL: case OP_ADD_LOCALS:
    case OP_CMP_LOCAL_CONST_LT: case OP_JUMP_IF_CMP_LOCAL_K:
    case OP_ADD_INT_CONST: case OP_SUB_INT_CONST: case OP_MUL_INT_CONST:
        return 0;
    case OP_POP: case OP_SET_LOCAL: case OP_BIND: case OP_JUMP_IF_FALSE:
    case OP_JUMP_IF_TRUE: case OP_JUMP_IF_FALSE_KEEP:
    case OP_JUMP_IF_TRUE_KEEP: case OP_RETURN: case OP_POP_RETURN_NULL:
    case OP_NOT: case OP_NEG: case OP_POS: case OP_BNOT: case OP_GET_FIELD:
    case OP_TYPE_GUARD: case OP_MOD_INT_CONST: case OP_DUP: case OP_GET_ITER: case OP_ELEM_KIND:
    case OP_TO_FLOAT:
        return 1;
    case OP_ADD: case OP_SUB: case OP_MUL: case OP_DIV: case OP_MOD:
    case OP_FLOORDIV: case OP_POW: case OP_ADD_WRAP: case OP_SUB_WRAP:
    case OP_MUL_WRAP: case OP_BAND: case OP_BOR: case OP_BXOR: case OP_SHL:
    case OP_SHR: case OP_EQ: case OP_NE: case OP_LT: case OP_LE: case OP_GT:
    case OP_GE: case OP_IS: case OP_IS_NOT: case OP_IN: case OP_NOT_IN:
    case OP_GET_INDEX: case OP_SET_FIELD: case OP_JUMP_IF_CMP_FALSE:
    case OP_DUP2: case OP_SWAP_POP: case OP_ADD_BIND: case OP_SUB_BIND:
    case OP_MUL_BIND:
        return 2;
    case OP_SET_INDEX:
        return 3;
    case OP_INVOKE:
        return code[off + 4] + 1;
    case OP_CALL:
        return code[off + 1] + 1;
    default:
        return (int)e->depth;
    }
}

static bool dynamicLocalAt(const Emit *e, unsigned slot) {
    if (slot > JIT_MAX_SLOTS || slot >= e->base + e->locals) return false;
    if (e->sinkOf[slot] != 0) return false;
    SlotKind k = e->localKind[slot];
    return k == SLOT_DYNAMIC || (k == SLOT_OPAQUE && e->osr);
}

static bool readsDynamicLocal(const Emit *e, const uint8_t *code, int off) {
    switch ((OpCode)code[off]) {
    case OP_GET_LOCAL: case OP_GET_FIELD_LOCAL: case OP_INC_LOCAL:
    case OP_CMP_LOCAL_CONST_LT: case OP_ADD_INT_CONST: case OP_SUB_INT_CONST:
    case OP_MUL_INT_CONST:
        return dynamicLocalAt(e, jaiReadU16(code + off + 1));
    case OP_GET_LOCAL2: case OP_ADD_LOCALS:
        return dynamicLocalAt(e, jaiReadU16(code + off + 1)) ||
               dynamicLocalAt(e, jaiReadU16(code + off + 3));
    case OP_JUMP_IF_CMP_LOCAL_K:
        return dynamicLocalAt(e, jaiReadU16(code + off + 2));
    default:
        return false;
    }
}

bool chunkTailCalls(const Chunk *c) {
    for (int at = 0; at < c->count;) {
        if (c->code[at] == OP_TAIL_CALL) return true;
        int len = instructionLength(c, at);
        if (len <= 0) return true;
        at += len;
    }
    return false;
}

bool dynamicTouches(const Emit *e, const uint8_t *code, int off) {
    if (e->inlining) return false;
    if (readsDynamicLocal(e, code, off)) return true;
    int n = consumedTop(e, code, off);
    if (n > (int)e->depth) n = (int)e->depth;
    for (int i = 0; i < n; i++) {
        if (e->stack[e->depth - 1u - (unsigned)i] == SLOT_DYNAMIC) return true;
    }
    return false;
}

static void copyValue(Emit *e, unsigned fromBase, unsigned fromOff,
                      unsigned toBase, unsigned toOff) {
    emit(e, jaiA64LdrX(JIT_SCRATCH_C, fromBase, fromOff));
    emit(e, jaiA64LdrX(JIT_SCRATCH_D, fromBase, fromOff + 8u));
    emit(e, jaiA64StrX(JIT_SCRATCH_C, toBase, toOff));
    emit(e, jaiA64StrX(JIT_SCRATCH_D, toBase, toOff + 8u));
}

bool pushDynamicResult(Emit *e) {
    if (!pushDynamic(e)) return false;
    copyValue(e, 31, e->descOffset + (unsigned)offsetof(JitCallDesc, result),
              31, dynHome(e, e->depth - 1));
    return true;
}

static bool passable(const Emit *e, unsigned idx) {
    switch (e->stack[idx]) {
    case SLOT_INT: case SLOT_FLOAT: case SLOT_BOOL: case SLOT_INST:
    case SLOT_LIST: case SLOT_OBJ: case SLOT_ITER: case SLOT_MAYBE_INST:
    case SLOT_MAYBE_OBJ: case SLOT_DYNAMIC: case SLOT_NULL:
        return true;
    case SLOT_CLASS:
        return e->stackClass[idx] != NULL;
    default:
        return false;
    }
}

static bool callReady(Emit *e, unsigned first) {
    if (!e->callsOut || e->inProtected) return false;
    for (unsigned i = first; i < e->depth; i++) {
        if (!passable(e, i)) return false;
    }
    fpSyncAll(e);
    settleAll(e);
    return true;
}

static bool accessContextKnown(const Emit *e, const ObjFunction *fn) {
    if (fn->owner != NULL) return true;
    if (e->observed == NULL) return false;
    Value self = e->observed[0];
    return !IS_INSTANCE(self) && !IS_CLASS(self);
}

static void storeAccessOwner(Emit *e, const ObjFunction *fn) {
    emitConst64(e, JIT_SCRATCH_A, (int64_t)(uintptr_t)fn->owner);
    emit(e, jaiA64StrX(JIT_SCRATCH_A, 31, e->descOffset +
                       (unsigned)offsetof(JitCallDesc, aux)));
}

static bool dropN(Emit *e, unsigned n) {
    for (unsigned i = 0; i < n; i++) {
        if (!dropTop(e)) return false;
    }
    return true;
}

static JitArmResult pushLocalDynamic(Emit *e, unsigned slot) {
    if (!localInRange(e, slot)) return JIT_ARM_UNARMED;
    if (!e->dynamicLocal[slot]) {
        e->needDynamic[slot] = true;
        e->clashKind = SLOT_DYNAMIC;
        if (!e->measuring || !jitCollectClashes()) {
            e->whyNot = "a local of no known kind";
            return JIT_ARM_REFUSED;
        }
        e->pendingRetry = true;
    }
    unsigned base, off;
    if (!localValueHome(e, slot, &base, &off)) return JIT_ARM_UNARMED;
    if (slot == 0) e->usesSlot0 = true;
    if (!pushDynamic(e)) return JIT_ARM_UNARMED;
    noteSlotCost(e, slot, 2u, 0u);
    copyValue(e, base, off, 31, dynHome(e, e->depth - 1));
    return JIT_ARM_OK;
}

static JitArmResult storeLocal(Emit *e, unsigned slot, bool pop) {
    if (!localInRange(e, slot)) return JIT_ARM_UNARMED;
    if (slot > JIT_MAX_SLOTS || e->sinkOf[slot] != 0) return JIT_ARM_UNARMED;
    if (!e->osr && slot <= e->arity) return JIT_ARM_UNARMED;
    if (!e->dynamicLocal[slot]) {
        e->needDynamic[slot] = true;
        e->clashKind = SLOT_DYNAMIC;
        if (!e->measuring || !jitCollectClashes()) {
            e->whyNot = kindClash(e, slot);
            return JIT_ARM_REFUSED;
        }
        e->pendingRetry = true;
    }
    localOutValue(e, slot, 31, dynHome(e, e->depth - 1));
    if (e->failed) return JIT_ARM_REFUSED;
    e->localKind[slot]  = SLOT_DYNAMIC;
    e->localShape[slot] = 0;
    e->localClass[slot] = NULL;
    e->localTyped[slot] = true;
    e->localObjType[slot] = 0;
    e->localElemDecl[slot] = 0;
    if (pop && !dropTop(e)) return JIT_ARM_REFUSED;
    return JIT_ARM_OK;
}

static JitArmResult branchOnDynamic(Emit *e, uint8_t op, const uint8_t *code,
                                    int off) {
    bool keep = op == OP_JUMP_IF_FALSE_KEEP || op == OP_JUMP_IF_TRUE_KEEP;
    bool wantTrue = op == OP_JUMP_IF_TRUE || op == OP_JUMP_IF_TRUE_KEEP;
    int16_t jump = jaiReadI16(code + off + 1);
    fpSyncAll(e);
    settleAll(e);
    unsigned h = dynHome(e, e->depth - 1);
    emit(e, jaiA64LdrW(JIT_SCRATCH_A, 31, h));
    emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, VAL_BOOL));
    branchOnDeopt(e, JAI_A64_NE);
    emit(e, jaiA64LdrByte(JIT_SCRATCH_A, 31, h + 8u));
    if (!keep && !dropTop(e)) return JIT_ARM_REFUSED;
    emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, 0));
    branchTo(e, (uint32_t)((int32_t)(off + 3) + jump), true,
             wantTrue ? JAI_A64_NE : JAI_A64_EQ);
    return e->failed ? JIT_ARM_REFUSED : JIT_ARM_OK;
}

static JitArmResult returnDynamic(Emit *e) {
    if (e->osr) {
        e->whyNot = "a return inside an OSR loop";
        return JIT_ARM_REFUSED;
    }
    if (!mergeReturnKind(e, SLOT_DYNAMIC, 0)) return JIT_ARM_REFUSED;
    unsigned h = dynHome(e, e->depth - 1);
    if (!dropTop(e)) return JIT_ARM_REFUSED;
    if (!e->measuring && !e->dynamicReturn) {
        e->whyNot = "a dynamic return the measuring pass did not see";
        return JIT_ARM_REFUSED;
    }
    emit(e, jaiA64LdrX(0, 31, h + 8u));
    if (!e->dynamicReturn) {
        emitEpilogue(e, 0);
        return JIT_ARM_OK;
    }
    emit(e, jaiA64LdrW(JIT_SCRATCH_A, 31, h));
    emit(e, jaiA64LslX(1, JIT_SCRATCH_A, JIT_RET_TAG_SHIFT));
    emitEpilogueKeepX1(e);
    return JIT_ARM_OK;
}

static bool isComparison(uint8_t op) {
    return op == OP_EQ || op == OP_NE || op == OP_LT || op == OP_LE ||
           op == OP_GT || op == OP_GE;
}

static bool binaryCall(Emit *e, uint8_t op) {
    if (e->depth < 2 || !callReady(e, e->depth - 2)) return false;
    emit(e, jaiA64MovzX(JIT_SCRATCH_A, op, 0));
    emit(e, jaiA64StrX(JIT_SCRATCH_A, 31, e->descOffset +
                       (unsigned)offsetof(JitCallDesc, aux)));
    if (!emitDescriptor(e, NULL_VAL, e->depth - 2, 2, (void *)&jitDynBinary)) {
        return false;
    }
    e->wroteHeap = true;
    return dropN(e, 2);
}

static JitArmResult binaryDynamic(Emit *e, uint8_t op) {
    unsigned count = e->count;
    if (!binaryCall(e, op)) {
        return (e->failed || e->count != count) ? JIT_ARM_REFUSED
                                                : JIT_ARM_UNARMED;
    }
    unsigned rat = e->descOffset + (unsigned)offsetof(JitCallDesc, result);
    if (isComparison(op) || op == OP_IN || op == OP_NOT_IN) {
        if (!pushValue(e, SLOT_BOOL, 0, NULL)) return JIT_ARM_REFUSED;
        emit(e, jaiA64LdrByte(pushReg(e) - 1, 31, rat + 8u));
        return JIT_ARM_OK;
    }
    return pushDynamicResult(e) ? JIT_ARM_OK : JIT_ARM_REFUSED;
}

static JitArmResult compareBranchDynamic(Emit *e, const uint8_t *code,
                                         int off) {
    uint8_t cmp = code[off + 1];
    int16_t jump = jaiReadI16(code + off + 2);
    if (!isComparison(cmp)) return JIT_ARM_UNARMED;
    unsigned count = e->count;
    if (!binaryCall(e, cmp)) {
        return (e->failed || e->count != count) ? JIT_ARM_REFUSED
                                                : JIT_ARM_UNARMED;
    }
    unsigned rat = e->descOffset + (unsigned)offsetof(JitCallDesc, result);
    emit(e, jaiA64LdrByte(JIT_SCRATCH_A, 31, rat + 8u));
    emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, 0));
    branchTo(e, (uint32_t)((int32_t)(off + 4) + jump), true, JAI_A64_EQ);
    return e->failed ? JIT_ARM_REFUSED : JIT_ARM_OK;
}

static JitArmResult notDynamic(Emit *e) {
    fpSyncAll(e);
    settleAll(e);
    unsigned h = dynHome(e, e->depth - 1);
    emit(e, jaiA64LdrW(JIT_SCRATCH_A, 31, h));
    emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, VAL_BOOL));
    branchOnDeopt(e, JAI_A64_NE);
    emit(e, jaiA64LdrByte(JIT_SCRATCH_A, 31, h + 8u));
    if (!dropTop(e)) return JIT_ARM_REFUSED;
    if (!pushValue(e, SLOT_BOOL, 0, NULL)) return JIT_ARM_REFUSED;
    emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, 0));
    emit(e, jaiA64CsetX(pushReg(e) - 1, JAI_A64_EQ));
    return e->failed ? JIT_ARM_REFUSED : JIT_ARM_OK;
}

static JitArmResult fieldDynamic(Emit *e, ObjFunction *fn, uint32_t nameIdx) {
    if (nameIdx >= (uint32_t)fn->chunk.constants.count) return JIT_ARM_UNARMED;
    Value name = fn->chunk.constants.data[nameIdx];
    if (!IS_STRING(name)) return JIT_ARM_UNARMED;
    if (!accessContextKnown(e, fn)) return JIT_ARM_UNARMED;
    if (e->depth < 1 || !callReady(e, e->depth - 1)) return JIT_ARM_UNARMED;
    storeAccessOwner(e, fn);
    if (!emitDescriptor(e, name, e->depth - 1, 1, (void *)&jitDynGetField)) {
        return JIT_ARM_REFUSED;
    }
    e->wroteHeap = true;
    if (!dropTop(e)) return JIT_ARM_REFUSED;
    return pushDynamicResult(e) ? JIT_ARM_OK : JIT_ARM_REFUSED;
}

static JitArmResult setFieldDynamic(Emit *e, ObjFunction *fn,
                                    uint32_t nameIdx) {
    if (nameIdx >= (uint32_t)fn->chunk.constants.count) return JIT_ARM_UNARMED;
    Value name = fn->chunk.constants.data[nameIdx];
    if (!IS_STRING(name)) return JIT_ARM_UNARMED;
    if (!accessContextKnown(e, fn)) return JIT_ARM_UNARMED;
    if (e->depth < 2 || !callReady(e, e->depth - 2)) return JIT_ARM_UNARMED;
    storeAccessOwner(e, fn);
    if (!emitDescriptor(e, name, e->depth - 2, 2, (void *)&jitDynSetField)) {
        return JIT_ARM_REFUSED;
    }
    e->wroteHeap = true;
    forgetFieldKinds(e);
    return dropN(e, 2) ? JIT_ARM_OK : JIT_ARM_REFUSED;
}

JitArmResult emitDynamicInvoke(Emit *e, ObjFunction *fn, uint32_t nameIdx,
                               unsigned argc) {
    if (nameIdx >= (uint32_t)fn->chunk.constants.count) return JIT_ARM_UNARMED;
    Value name = fn->chunk.constants.data[nameIdx];
    if (!IS_STRING(name)) return JIT_ARM_UNARMED;
    if (argc + 1u > JIT_MAX_ARGS_OUT || e->depth < argc + 1u) {
        return JIT_ARM_UNARMED;
    }
    if (!accessContextKnown(e, fn)) return JIT_ARM_UNARMED;
    if (!callReady(e, e->depth - argc - 1u)) return JIT_ARM_UNARMED;
    storeAccessOwner(e, fn);
    if (!emitDescriptor(e, name, e->depth - argc - 1u, argc + 1u,
                        (void *)&jitDynInvoke)) {
        return JIT_ARM_REFUSED;
    }
    e->wroteHeap = true;
    if (!dropN(e, argc + 1u)) return JIT_ARM_REFUSED;
    return pushDynamicResult(e) ? JIT_ARM_OK : JIT_ARM_REFUSED;
}

bool dynamicMethodWanted(const Emit *e, const ObjFunction *fn,
                         const ObjFunction *mfn) {
    if (e->inlining || e->mapKernel) return false;
    if (mfn->jitFunc == NULL && jaiFeedbackIsNullable(mfn->obsReturnKind)) {
        return false;
    }
    return dynamicCallWanted(e, fn, mfn);
}

bool dynamicCallWanted(const Emit *e, const ObjFunction *fn,
                       const ObjFunction *cfn) {
    if (e->inlining || e->mapKernel) return false;
    if (cfn->obsReturnKind != JAI_FB_NONE) return true;
    if (e->osr) return false;
    return !jaiJitColdRetryOn() || fn->jitColdRetries >= JAI_JIT_COLD_RETRIES;
}

JitArmResult emitDynamicMethod(Emit *e, Value method, unsigned ridx,
                               unsigned argc) {
    if (argc + 1u > JIT_MAX_ARGS_OUT || ridx + argc + 1u != e->depth) {
        return JIT_ARM_UNARMED;
    }
    if (!callReady(e, ridx)) return JIT_ARM_UNARMED;
    if (!emitDescriptor(e, method, ridx, argc + 1u,
                        (void *)&jitInvokeMethod)) {
        return JIT_ARM_REFUSED;
    }
    e->wroteHeap = true;
    if (!dropN(e, argc + 1u)) return JIT_ARM_REFUSED;
    return pushDynamicResult(e) ? JIT_ARM_OK : JIT_ARM_REFUSED;
}

static bool pushInstanceResult(Emit *e, ObjClass *cls, uint32_t after) {
    if (!pushValue(e, SLOT_INST, cls->shapeId, cls)) return false;
    unsigned dst = pushReg(e) - 1;
    unsigned rat = e->descOffset + (unsigned)offsetof(JitCallDesc, result);
    emit(e, jaiA64LdrW(JIT_SCRATCH_A, 31, rat));
    emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, VAL_OBJ));
    branchOnDeoptAt(e, JAI_A64_NE, after, true);
    emit(e, jaiA64LdrX(dst, 31, rat + 8u));
    emit(e, jaiA64LdrW(JIT_SCRATCH_A, dst, (unsigned)offsetof(Obj, type)));
    emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, OBJ_INSTANCE));
    branchOnDeoptAt(e, JAI_A64_NE, after, true);
    emit(e, jaiA64LdrX(JIT_SCRATCH_A, dst,
                       (unsigned)offsetof(ObjInstance, klass)));
    emitConst64(e, JIT_SCRATCH_B, (int64_t)(uintptr_t)cls);
    emit(e, jaiA64SubsXReg(31, JIT_SCRATCH_A, JIT_SCRATCH_B));
    branchOnDeoptAt(e, JAI_A64_NE, after, true);
    return !e->failed;
}

static JitArmResult emitDynamicCall(Emit *e, ObjClosure *closure,
                                    unsigned argc, uint32_t after) {
    if (argc > JIT_MAX_ARGS_OUT || e->depth < argc + 1u) return JIT_ARM_UNARMED;
    unsigned cidx = e->depth - argc - 1u;
    SlotKind ck = e->stack[cidx];
    Value callee;
    if (ck == SLOT_SELF) {
        callee = OBJ_VAL((Obj *)closure);
    } else if ((ck == SLOT_FUNC || ck == SLOT_NATIVE || ck == SLOT_CLASS) &&
               e->stackClass[cidx] != NULL) {
        callee = OBJ_VAL((Obj *)e->stackClass[cidx]);
    } else {
        return JIT_ARM_UNARMED;
    }
    if (!callReady(e, cidx + 1u)) return JIT_ARM_UNARMED;
    ObjClass *cls = ck == SLOT_CLASS && IS_CLASS(callee)
                        ? (ObjClass *)e->stackClass[cidx] : NULL;
    if (!emitDescriptor(e, callee, cidx + 1u, argc, (void *)&jitCallOut)) {
        return JIT_ARM_REFUSED;
    }
    e->wroteHeap = true;
    if (!dropN(e, argc + 1u)) return JIT_ARM_REFUSED;
    if (cls != NULL) {
        return pushInstanceResult(e, cls, after) ? JIT_ARM_OK : JIT_ARM_REFUSED;
    }
    return pushDynamicResult(e) ? JIT_ARM_OK : JIT_ARM_REFUSED;
}

static void patchBranch(Emit *e, unsigned at, bool conditional,
                        unsigned cond) {
    if (e->failed || at >= e->count) return;
    int32_t rel = (int32_t)(e->count - at);
    e->code[at] = conditional ? jaiA64BCond(cond, rel) : jaiA64B(rel);
}

static JitArmResult refineDynamic(Emit *e, const char *tn) {
    SlotKind kind;
    unsigned tag = VAL_OBJ, objType = 0;
    if (strcmp(tn, "int") == 0)        { kind = SLOT_INT;   tag = VAL_INT; }
    else if (strcmp(tn, "float") == 0) { kind = SLOT_FLOAT; tag = VAL_FLOAT; }
    else if (strcmp(tn, "bool") == 0)  { kind = SLOT_BOOL;  tag = VAL_BOOL; }
    else if (strcmp(tn, "list") == 0)  { kind = SLOT_LIST;  objType = OBJ_LIST; }
    else if (strcmp(tn, "str") == 0)   { kind = SLOT_OBJ;   objType = OBJ_STRING; }
    else if (strcmp(tn, "dict") == 0)  { kind = SLOT_OBJ;   objType = OBJ_DICT; }
    else return JIT_ARM_UNARMED;
    fpSyncAll(e);
    settleAll(e);
    unsigned h = dynHome(e, e->depth - 1);
    emit(e, jaiA64LdrW(JIT_SCRATCH_A, 31, h));
    if (kind == SLOT_FLOAT) {
        emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, VAL_FLOAT));
        unsigned isFloat = e->count;
        emit(e, jaiA64BCond(JAI_A64_EQ, 0));
        emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, VAL_INT));
        branchOnDeopt(e, JAI_A64_NE);
        emit(e, jaiA64LdrX(JIT_SCRATCH_B, 31, h + 8u));
        emit(e, jaiA64ScvtfDX(JIT_FSCRATCH_A, JIT_SCRATCH_B));
        emit(e, jaiA64FmovXD(JIT_SCRATCH_B, JIT_FSCRATCH_A));
        unsigned done = e->count;
        emit(e, jaiA64B(0));
        patchBranch(e, isFloat, true, JAI_A64_EQ);
        emit(e, jaiA64LdrX(JIT_SCRATCH_B, 31, h + 8u));
        patchBranch(e, done, false, 0);
    } else {
        emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, tag));
        branchOnDeopt(e, JAI_A64_NE);
        if (kind == SLOT_BOOL) {
            emit(e, jaiA64LdrByte(JIT_SCRATCH_B, 31, h + 8u));
        } else {
            emit(e, jaiA64LdrX(JIT_SCRATCH_B, 31, h + 8u));
        }
        if (objType != 0) {
            emit(e, jaiA64LdrW(JIT_SCRATCH_A, JIT_SCRATCH_B,
                               (unsigned)offsetof(Obj, type)));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, objType));
            branchOnDeopt(e, JAI_A64_NE);
        }
    }
    if (e->failed || !dropTop(e)) return JIT_ARM_REFUSED;
    if (!pushValue(e, kind, 0, NULL)) return JIT_ARM_REFUSED;
    emit(e, jaiA64MovX(pushReg(e) - 1, JIT_SCRATCH_B));
    if (kind == SLOT_OBJ) e->stackObjType[e->depth - 1] = (uint8_t)(objType + 1);
    return JIT_ARM_OK;
}

static JitArmResult guardDynamic(Emit *e, ObjFunction *fn, uint32_t idx) {
    if (idx >= (uint32_t)fn->chunk.constants.count) return JIT_ARM_UNARMED;
    Value t = fn->chunk.constants.data[idx];
    if (!IS_STRING(t)) return JIT_ARM_UNARMED;
    const char *tn = AS_STRING(t)->chars;
    if (strcmp(tn, "any") == 0) return JIT_ARM_OK;
    if (builtinTypeNameShadowed(fn, tn)) return JIT_ARM_UNARMED;
    return refineDynamic(e, tn);
}

JitArmResult emitToFloat(Emit *e, int *offp) {
    if (e->depth == 0) return JIT_ARM_UNARMED;
    SlotKind k = e->stack[e->depth - 1];
    if (k == SLOT_DYNAMIC) {
        JitArmResult r = refineDynamic(e, "float");
        if (r == JIT_ARM_OK) *offp += 1;
        return r;
    }
    if (k == SLOT_INT) {
        fpSyncAll(e);
        settleAll(e);
        unsigned r = valueXReg(e, e->valueDepth - 1);
        emit(e, jaiA64ScvtfDX(JIT_FSCRATCH_A, r));
        emit(e, jaiA64FmovXD(r, JIT_FSCRATCH_A));
        e->fpSrc &= ~(1u << (e->valueDepth - 1));
        e->kKnown &= ~(1u << (e->valueDepth - 1));
        e->idxKnown &= ~(1u << (e->valueDepth - 1));
        e->stack[e->depth - 1] = SLOT_FLOAT;
        e->stackSeen[e->depth - 1] = NULL_VAL;
        e->stackLocal[e->depth - 1] = -1;
    } else if (k != SLOT_FLOAT) {
        return JIT_ARM_UNARMED;
    }
    *offp += 1;
    return JIT_ARM_OK;
}

static JitArmResult pushLocalPlain(Emit *e, unsigned slot, const uint8_t *code,
                                   int next, int stop) {
    if (slot > JIT_MAX_SLOTS || e->sinkOf[slot] != 0) return JIT_ARM_UNARMED;
    if (e->localKind[slot] == SLOT_OPAQUE) return JIT_ARM_UNARMED;
    uint8_t synth[64];
    int rest = stop - next;
    if (rest < 0) rest = 0;
    if (rest > (int)sizeof synth - 3) rest = (int)sizeof synth - 3;
    synth[0] = OP_GET_LOCAL;
    synth[1] = (uint8_t)(slot & 0xffu);
    synth[2] = (uint8_t)(slot >> 8);
    memcpy(synth + 3, code + next, (size_t)rest);
    int soff = 0;
    return emitGetLocal(e, synth, &soff, 3 + rest) ? JIT_ARM_OK
                                                    : JIT_ARM_REFUSED;
}

static JitArmResult getLocal2(Emit *e, const uint8_t *code, int off, int stop) {
    for (unsigned k = 0; k < 2; k++) {
        unsigned slot = jaiReadU16(code + off + 1 + 2 * k);
        if (dynamicLocalAt(e, slot)) {
            JitArmResult r = pushLocalDynamic(e, slot);
            if (r != JIT_ARM_OK) return r;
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
        if (!emitGetLocal(e, synth, &soff, 3 + rest)) return JIT_ARM_REFUSED;
    }
    return JIT_ARM_OK;
}

static JitArmResult dynamicOp(Emit *e, ObjFunction *fn, ObjClosure *closure,
                              const uint8_t *code, int *offp, int stop,
                              bool forced) {
    int off = *offp;
    uint8_t op = code[off];
    bool topDyn = e->depth > 0 && e->stack[e->depth - 1] == SLOT_DYNAMIC;
    bool generic = topDyn || forced;
    const unsigned depth0 = e->depth;
    JitArmResult r = JIT_ARM_UNARMED;
    int len = 0;
    switch ((OpCode)op) {
    case OP_GET_LOCAL:
        r = pushLocalDynamic(e, jaiReadU16(code + off + 1));
        len = 3;
        break;
    case OP_GET_LOCAL2:
        r = getLocal2(e, code, off, stop);
        len = 5;
        break;
    case OP_GET_FIELD_LOCAL: {
        unsigned slot = jaiReadU16(code + off + 1);
        unsigned count = e->count, depth = e->depth;
        if (dynamicLocalAt(e, slot)) {
            r = pushLocalDynamic(e, slot);
        } else if (forced) {
            r = pushLocalPlain(e, slot, code, off + 8, stop);
        }
        if (r == JIT_ARM_OK) r = fieldDynamic(e, fn, jaiReadU24(code + off + 3));
        if (r == JIT_ARM_UNARMED && (e->count != count || e->depth != depth)) {
            r = JIT_ARM_REFUSED;
        }
        len = 8;
        break;
    }
    case OP_ADD_INT_CONST: case OP_SUB_INT_CONST: case OP_MUL_INT_CONST: {
        unsigned slot = jaiReadU16(code + off + 1);
        if (!dynamicLocalAt(e, slot)) break;
        r = pushLocalDynamic(e, slot);
        if (r != JIT_ARM_OK) break;
        if (!pushValue(e, SLOT_INT, 0, NULL)) return JIT_ARM_REFUSED;
        emitConst64(e, pushReg(e) - 1, jaiReadI16(code + off + 3));
        r = binaryDynamic(e, op == OP_ADD_INT_CONST ? OP_ADD
                           : op == OP_SUB_INT_CONST ? OP_SUB : OP_MUL);
        if (r == JIT_ARM_UNARMED) r = JIT_ARM_REFUSED;
        len = 5;
        break;
    }
    case OP_POP:
        if (topDyn) r = dropTop(e) ? JIT_ARM_OK : JIT_ARM_REFUSED;
        len = 1;
        break;
    case OP_SET_LOCAL:
    case OP_BIND:
        if (topDyn) r = storeLocal(e, jaiReadU16(code + off + 1), op == OP_BIND);
        len = 3;
        break;
    case OP_JUMP_IF_FALSE: case OP_JUMP_IF_TRUE:
    case OP_JUMP_IF_FALSE_KEEP: case OP_JUMP_IF_TRUE_KEEP:
        if (topDyn) r = branchOnDynamic(e, op, code, off);
        len = 3;
        break;
    case OP_RETURN:
        if (topDyn) r = returnDynamic(e);
        len = 1;
        break;
    case OP_POP_RETURN_NULL:
        if (topDyn) {
            if (!dropTop(e)) return JIT_ARM_REFUSED;
            int roff = off;
            if (!emitReturnNull(e, fn, &roff)) return JIT_ARM_REFUSED;
            r = JIT_ARM_OK;
        }
        len = 1;
        break;
    case OP_NOT:
        if (topDyn) r = notDynamic(e);
        len = 1;
        break;
    case OP_GET_FIELD:
        if (generic) r = fieldDynamic(e, fn, jaiReadU24(code + off + 1));
        len = 6;
        break;
    case OP_TYPE_GUARD:
        if (topDyn) r = guardDynamic(e, fn, jaiReadU24(code + off + 1));
        len = 4;
        break;
    case OP_TO_FLOAT: {
        int at = off;
        r = emitToFloat(e, &at);
        len = 1;
        break;
    }
    case OP_ADD: case OP_SUB: case OP_MUL: case OP_DIV: case OP_MOD:
    case OP_FLOORDIV: case OP_POW: case OP_BAND: case OP_BOR: case OP_BXOR:
    case OP_SHL: case OP_SHR: case OP_EQ: case OP_NE: case OP_LT: case OP_LE:
    case OP_GT: case OP_GE: case OP_GET_INDEX: case OP_IN: case OP_NOT_IN:
        r = binaryDynamic(e, op);
        len = 1;
        break;
    case OP_SET_FIELD:
        r = setFieldDynamic(e, fn, jaiReadU24(code + off + 1));
        len = 6;
        break;
    case OP_JUMP_IF_CMP_FALSE:
        r = compareBranchDynamic(e, code, off);
        len = 4;
        break;
    case OP_INVOKE:
        r = emitDynamicInvoke(e, fn, jaiReadU24(code + off + 1), code[off + 4]);
        len = 7;
        break;
    case OP_CALL:
        r = emitDynamicCall(e, closure, code[off + 1], (uint32_t)(off + 2));
        len = 2;
        break;
    case OP_TAIL_CALL:
        e->whyNot = "a tail call over a dynamic value, which must keep its frame";
        return JIT_ARM_REFUSED;
    default:
        break;
    }
    if (r == JIT_ARM_UNARMED && e->depth != depth0) r = JIT_ARM_REFUSED;
    if (r == JIT_ARM_OK) *offp = off + len;
    return r;
}

JitArmResult emitDynamicOp(Emit *e, ObjFunction *fn, ObjClosure *closure,
                           const uint8_t *code, int *offp, int stop) {
    return dynamicOp(e, fn, closure, code, offp, stop, false);
}

bool dynamicFallbackOp(uint8_t op) {
    switch ((OpCode)op) {
    case OP_EQ: case OP_NE: case OP_LT: case OP_LE: case OP_GT: case OP_GE:
    case OP_JUMP_IF_CMP_FALSE: case OP_ADD: case OP_SUB: case OP_MUL:
    case OP_DIV: case OP_MOD: case OP_FLOORDIV: case OP_BAND: case OP_BOR:
    case OP_BXOR: case OP_SHL: case OP_SHR: case OP_GET_FIELD:
    case OP_GET_INDEX: case OP_CALL: case OP_INVOKE: case OP_GET_FIELD_LOCAL:
        return true;
    default:
        return false;
    }
}

void armMark(const Emit *e, ArmMark *m) {
    m->count = e->count;
    m->depth = e->depth;
    m->valueDepth = e->valueDepth;
    m->fixups = e->fixupCount;
    m->deopts = e->deoptCount;
    m->deferred = e->kPend | e->xBorrow;
    m->fp = e->fpLive | e->fpBorrow;
    m->cold = e->coldCallee;
    m->waited = sColdWaited;
    m->retry = e->pendingRetry;
    memcpy(m->stack, e->stack, sizeof m->stack);
    memcpy(m->needDynamic, e->needDynamic, sizeof m->needDynamic);
    memcpy(m->needNullable, e->needNullable, sizeof m->needNullable);
}

static bool armUntouched(const Emit *e, const ArmMark *m) {
    return !e->failed && e->count == m->count && e->depth == m->depth &&
           e->valueDepth == m->valueDepth && e->fixupCount == m->fixups &&
           e->deoptCount == m->deopts &&
           (e->kPend | e->xBorrow) == m->deferred &&
           (e->fpLive | e->fpBorrow) == m->fp && e->coldCallee == m->cold &&
           sColdWaited == m->waited && e->pendingRetry == m->retry &&
           memcmp(m->stack, e->stack, sizeof m->stack) == 0 &&
           memcmp(m->needDynamic, e->needDynamic, sizeof m->needDynamic) == 0 &&
           memcmp(m->needNullable, e->needNullable,
                  sizeof m->needNullable) == 0;
}

bool armFallback(Emit *e, const ArmMark *m, ObjFunction *fn,
                 ObjClosure *closure, const uint8_t *code, int at, int *offp,
                 int stop) {
    if (e->inlining || e->mapKernel || !armUntouched(e, m)) return false;
    const char *why = e->whyNot;
    int off = at;
    JitArmResult r = dynamicOp(e, fn, closure, code, &off, stop, true);
    if (r != JIT_ARM_OK) {
        if (r == JIT_ARM_UNARMED && armUntouched(e, m)) e->whyNot = why;
        return false;
    }
    e->whyNot = NULL;
    e->usesDyn = true;
    *offp = off;
    return true;
}

#endif
