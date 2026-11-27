// The opcode walk's arm for arithmetic on an instance: a call of the operator method its class defines.

#include "vm/jit/jit_arm64.h"
#include "vm/vm.h"

#include <stdint.h>
#include "vm/jit/jit_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

static bool operatorOp(uint8_t op, unsigned *argc, bool *binds) {
    *argc = 1;
    *binds = false;
    switch (op) {
    case OP_ADD: case OP_SUB: case OP_MUL: case OP_DIV: case OP_MOD:
    case OP_POW:
        return true;
    case OP_ADD_BIND: case OP_SUB_BIND: case OP_MUL_BIND:
        *binds = true;
        return true;
    case OP_ADD_LOCALS:
        return true;
    case OP_NEG:
        *argc = 0;
        return true;
    default:
        return false;
    }
}

static Value operatorMethod(const ObjClass *klass, uint8_t op) {
    switch (op) {
    case OP_ADD: case OP_ADD_BIND: case OP_ADD_LOCALS:
        return klass->dunderAdd;
    case OP_SUB: case OP_SUB_BIND: return klass->dunderSub;
    case OP_MUL: case OP_MUL_BIND: return klass->dunderMul;
    case OP_DIV:                   return klass->dunderDiv;
    case OP_MOD:                   return klass->dunderMod;
    case OP_POW:                   return klass->dunderPow;
    case OP_NEG:                   return klass->dunderNeg;
    default:                       return NULL_VAL;
    }
}

static ObjString *operatorName(uint8_t op) {
    switch (op) {
    case OP_ADD: case OP_ADD_BIND: case OP_ADD_LOCALS:
        return vm.strAdd;
    case OP_SUB: case OP_SUB_BIND: return vm.strSub;
    case OP_MUL: case OP_MUL_BIND: return vm.strMul;
    case OP_DIV:                   return vm.strDiv;
    case OP_MOD:                   return vm.strMod;
    case OP_POW:                   return vm.strPow;
    default:                       return vm.strNeg;
    }
}

static bool localCovered(const Emit *e, unsigned slot) {
    return e->osr ? slot < e->locals
                  : slot >= e->base && slot < e->base + e->locals;
}

bool operatorCallsMethod(const Emit *e, const uint8_t *code, int off) {
    unsigned argc;
    bool binds;
    uint8_t op = code[off];
    if (!operatorOp(op, &argc, &binds)) return false;
    if (e->inlining || !e->callsOut) return false;
    SlotKind rk;
    const ObjClass *klass;
    if (op == OP_ADD_LOCALS) {
        unsigned a = jaiReadU16(code + off + 1);
        unsigned b = jaiReadU16(code + off + 3);
        if (!localCovered(e, a) || !localCovered(e, b)) return false;
        if (!holdsRegister(e->localKind[b]) ||
            e->localKind[b] == SLOT_OPAQUE) {
            return false;
        }
        rk = e->localKind[a];
        klass = e->localClass[a];
    } else {
        if (e->depth < argc + 1u) return false;
        unsigned ridx = e->depth - argc - 1u;
        rk = e->stack[ridx];
        klass = e->stackClass[ridx];
    }
    if (rk != SLOT_INST && rk != SLOT_MAYBE_INST) return false;
    return klass != NULL && IS_CLOSURE(operatorMethod(klass, op));
}

JitArmResult emitOperatorCall(Emit *e, ObjFunction *fn, const uint8_t *code,
                              int *offp, int count, bool *afterUncondp) {
    int off = *offp;
    uint8_t op = code[off];
    unsigned argc;
    bool binds;
    (void)operatorOp(op, &argc, &binds);
    uint32_t callOff = (uint32_t)off;
    uint32_t after = callOff + (binds ? 3u : op == OP_ADD_LOCALS ? 5u : 1u);
    if (op == OP_ADD_LOCALS) {
        unsigned a = jaiReadU16(code + off + 1);
        unsigned b = jaiReadU16(code + off + 3);
        if (!localInRange(e, a) || !localInRange(e, b)) {
            return JIT_ARM_REFUSED;
        }
        if (a == 0 || b == 0) e->usesSlot0 = true;
        if (!pushLocalAsValue(e, a) || !pushLocalAsValue(e, b)) {
            return JIT_ARM_REFUSED;
        }
    }
    unsigned ridx = e->depth - argc - 1u;
    ObjClass *klass = e->stackClass[ridx];
    Value method = operatorMethod(klass, op);

    fpReleaseAll(e);
    fpSyncAll(e);
    settleAll(e);
    const unsigned startCount = e->count;
    const unsigned startDepth = e->depth;
    for (unsigned idx = ridx; idx < e->depth; idx++) {
        if (e->stack[idx] != SLOT_MAYBE_INST || e->stackClass[idx] == NULL) {
            continue;
        }
        emit(e, jaiA64SubsXImm(31, valueXReg(e, valueIndexOf(e, idx)), 0));
        branchOnDeopt(e, JAI_A64_EQ);
        e->stack[idx] = SLOT_INST;
    }

    if (!binds) {
        return emitClassMethodCall(e, fn, method, klass, operatorName(op),
                                   ridx, argc, code, count, callOff, after,
                                   true, startCount, startDepth, offp,
                                   afterUncondp);
    }

    unsigned slot = jaiReadU16(code + off + 1);
    if (!e->osr && slot >= e->base && slot - e->base < e->locals &&
        slot - e->base < 64u) {
        int next = off;
        e->bindAfterSlot = slot + 1u;
        e->bindAfterIp = after;
        JitArmResult r = emitClassMethodCall(e, fn, method, klass,
                                             operatorName(op), ridx, argc,
                                             code, count, callOff, after,
                                             false, startCount, startDepth,
                                             &next, afterUncondp);
        e->bindAfterSlot = 0;
        if (r != JIT_ARM_OK) return r;
        return emitBind(e, code, offp) ? JIT_ARM_OK : JIT_ARM_REFUSED;
    }

    ObjClosure *mcl = AS_CLOSURE(method);
    if (!inlineMethodCall(e, fn, mcl, argc, callOff)) {
        if (e->failed) return JIT_ARM_REFUSED;
        ObjFunction *mfn = mcl->fn;
        if (mfn->jitFunc == NULL || !mfn->jitFuncNoWrite) {
            return subWhy(e, "`%s` bound straight to a local in a loop body, "
                             "where its result guard has nowhere to resume",
                          operatorName(op)->chars);
        }
        if (!emitDirectCall(e, fn, mfn, method, -1, ridx, argc, callOff,
                            after, true)) {
            return JIT_ARM_REFUSED;
        }
    }
    return emitBind(e, code, offp) ? JIT_ARM_OK : JIT_ARM_REFUSED;
}

#endif
