// The compiled-code calling convention seen from C: entry function types,
// argument marshalling and result unpacking.
#ifndef JAI_VM_JIT_MARSHAL_INTERNAL_H
#define JAI_VM_JIT_MARSHAL_INTERNAL_H

#include "vm/jit/jit_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

typedef JitResult (*Fn0)(void);
typedef JitResult (*Fn1)(int64_t);
typedef JitResult (*Fn2)(int64_t, int64_t);
typedef JitResult (*Fn3)(int64_t, int64_t, int64_t);
typedef JitResult (*Fn4)(int64_t, int64_t, int64_t, int64_t);
typedef JitResult (*Fn5)(int64_t, int64_t, int64_t, int64_t, int64_t);
typedef JitResult (*Fn6)(int64_t, int64_t, int64_t, int64_t, int64_t, int64_t);
typedef JitResult (*Fn7)(int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t);
typedef JitResult (*Fn8)(int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t);
typedef JitResult (*FnWide)(int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                            int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t);

JAI_INLINE bool jitArgIn(ObjClosure *closure, const Value *slotBase,
                            unsigned i, int64_t *out) {
    const ObjFunction *fn = closure->fn;
    Value v = slotBase[fn->jitArgBase + i];
    {
        switch ((SlotKind)fn->jitParamKind[i]) {
        case SLOT_INT:
            if (!IS_INT(v)) return false;
            *out = AS_INT(v);
            break;
        case SLOT_FLOAT: {
            if (!IS_FLOAT(v)) return false;
            double d = AS_FLOAT(v);
            memcpy(out, &d, sizeof *out);
            break;
        }
        case SLOT_MAYBE_INST: {
            if (IS_NULL(v)) { *out = 0; break; }
            if (!IS_INSTANCE(v)) return false;
            ObjInstance *mi = AS_INSTANCE(v);
            if (mi->klass == NULL ||
                (fn->jitParamShape[i] != 0 &&
                 mi->klass->shapeId != fn->jitParamShape[i])) {
                return false;
            }
            *out = (int64_t)(uintptr_t)mi;
            break;
        }
        case SLOT_INST: {
            if (!IS_INSTANCE(v)) return false;
            ObjInstance *inst = AS_INSTANCE(v);
            if (inst->klass == NULL ||
                (fn->jitParamShape[i] != 0 &&
                 inst->klass->shapeId != fn->jitParamShape[i])) {
                return false;
            }
            *out = (int64_t)(uintptr_t)inst;
            break;
        }
        case SLOT_LIST:
            if (!IS_LIST(v)) return false;
            *out = (int64_t)(uintptr_t)AS_LIST(v);
            break;
        case SLOT_OBJ:
            if (!IS_OBJ(v)) return false;
            *out = (int64_t)(uintptr_t)AS_OBJ(v);
            break;
        case SLOT_BOOL:
            if (!IS_BOOL(v)) return false;
            *out = AS_BOOL(v) ? 1 : 0;
            break;
        case SLOT_OPAQUE:
            *out = 0;
            break;
        case SLOT_CLOSURE:
            *out = (int64_t)(uintptr_t)closure;
            break;
        default:
            return false;
        }
    }
    return true;
}

JAI_INLINE JaiJitOutcome jitResultOut(ObjFunction *fn, JitResult r,
                                         Value *slotBase) {
    int64_t verdict = r.bailed & 0xff;
    if (verdict == 2) return JAI_JIT_ERROR;
    if (verdict == 4) return JAI_JIT_DEOPT;
    if (verdict) {
        fn->jitRefused = true;
        fn->jitFunc = NULL;
        jaiGCBarrierRef(fn->jitBlockedOn);
        fn->jitBlockedOn = NULL;
        return JAI_JIT_DECLINED;
    }

    if ((SlotKind)fn->jitReturnKind == SLOT_DYNAMIC) {
        switch ((r.bailed >> JIT_RET_TAG_SHIFT) & 0xff) {
        case VAL_INT:
            slotBase[0] = INT_VAL(r.value);
            break;
        case VAL_FLOAT: {
            double d;
            memcpy(&d, &r.value, sizeof d);
            slotBase[0] = FLOAT_VAL(d);
            break;
        }
        case VAL_BOOL:
            slotBase[0] = BOOL_VAL((r.value & 0xff) != 0);
            break;
        case VAL_NULL:
            slotBase[0] = NULL_VAL;
            break;
        case VAL_OBJ:
            slotBase[0] = r.value == 0 ? NULL_VAL
                                       : OBJ_VAL((Obj *)(uintptr_t)r.value);
            break;
        default:
            return JAI_JIT_DECLINED;
        }
        vm.stackTop = slotBase + 1;
        return JAI_JIT_DONE;
    }
    if ((SlotKind)fn->jitReturnKind == SLOT_MAYBE_INST ||
        (SlotKind)fn->jitReturnKind == SLOT_MAYBE_OBJ) {
        slotBase[0] = r.value == 0 ? NULL_VAL
                                   : OBJ_VAL((Obj *)(uintptr_t)r.value);
        vm.stackTop = slotBase + 1;
        return JAI_JIT_DONE;
    }
    switch ((SlotKind)fn->jitReturnKind) {
    case SLOT_INT:
        slotBase[0] = INT_VAL(r.value);
        break;
    case SLOT_FLOAT: {
        double d;
        memcpy(&d, &r.value, sizeof d);
        slotBase[0] = FLOAT_VAL(d);
        break;
    }
    case SLOT_INST:
    case SLOT_LIST:
    case SLOT_OBJ:
        slotBase[0] = OBJ_VAL((Obj *)(uintptr_t)r.value);
        break;
    case SLOT_BOOL:
        slotBase[0] = BOOL_VAL(r.value != 0);
        break;
    case SLOT_NULL:
        slotBase[0] = NULL_VAL;
        break;
    default:
        return JAI_JIT_DECLINED;
    }
    vm.stackTop = slotBase + 1;
    return JAI_JIT_DONE;
}

#endif

#endif
