/* jit_marshal_internal.h -- the compiled-code calling convention seen from C: entry
 * function types, argument marshalling and result unpacking. */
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

/* One incoming argument, converted from the Value the interpreter holds to the
 * raw payload the compiled prologue expects, with every check the compiled
 * body was allowed to assume. */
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
            /* The pointer, or zero for null -- the register form. The class is
             * still checked when there is one, because a self-call branches
             * straight to the prologue and this is the only place it is
             * established. */
            if (IS_NULL(v)) { *out = 0; break; }
            if (!IS_INSTANCE(v)) return false;
            ObjInstance *mi = AS_INSTANCE(v);
            /* Shape 0: bound unpinned (jitPolyParamMask), any class. */
            if (mi->klass == NULL ||
                (fn->jitParamShape[i] != 0 &&
                 mi->klass->shapeId != fn->jitParamShape[i])) {
                return false;
            }
            *out = (int64_t)(uintptr_t)mi;
            break;
        }
        case SLOT_INST: {
            /* Class as well as type: every field offset in the body was resolved against this one shape. Holding
             * the raw pointer is safe only because the body can't allocate (no collection can run meanwhile), and the argument slots keep the instance reachable. */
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
            *out = 0;   /* never read; see seedLocals */
            break;
        case SLOT_CLOSURE:
            /* Not a slot at all: the closure the interpreter is calling. Safe
             * to hold raw for the same reason every other pointer here is --
             * the body cannot allocate, and the caller holds this closure. */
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
    /* The verdict is the low byte. A SLOT_DYNAMIC body's return site puts its
     * Value tag in the byte above (JIT_RET_TAG_SHIFT); every other exit --
     * bail, raise, deopt -- writes a bare 1, 2 or 4 with nothing above it. */
    int64_t verdict = r.bailed & 0xff;
    if (verdict == 2) return JAI_JIT_ERROR;
    if (verdict == 4) return JAI_JIT_DEOPT;
    if (verdict) {
        /* Overflow or a low stack: nothing was written (the body cannot write), so handing the call back to
         * the interpreter is enough -- it raises the error with a traceback. Refused permanently so a bailing body isn't re-entered every call only to bail again. */
        fn->jitRefused = true;
        fn->jitFunc = NULL;
        /* Nothing will look at this body again, so the blocked-on callee is
         * held for a retry that cannot happen. */
        fn->jitBlockedOn = NULL;
        return JAI_JIT_DECLINED;
    }

    if ((SlotKind)fn->jitReturnKind == SLOT_DYNAMIC) {
        /* The tag came from the return site -- emitTagFor, off the payload for
         * a nullable kind -- so this is the one place the tier rebuilds a
         * Value from a run-time tag rather than a compile-time kind. */
        switch ((r.bailed >> JIT_RET_TAG_SHIFT) & 0xff) {
        case VAL_INT:
            slotBase[0] = INT_VAL(r.value);
            break;
        case VAL_FLOAT: {
            /* Raw bits: never through a double conversion, which could
             * canonicalise a NaN payload. */
            double d;
            memcpy(&d, &r.value, sizeof d);
            slotBase[0] = FLOAT_VAL(d);
            break;
        }
        case VAL_BOOL:
            /* One byte: BOOL_VAL writes only the union's bool member and a
             * bool register is trusted only that wide. */
            slotBase[0] = BOOL_VAL((r.value & 0xff) != 0);
            break;
        case VAL_NULL:
            slotBase[0] = NULL_VAL;
            break;
        case VAL_OBJ:
            /* emitTagFor already answers VAL_NULL for a zero payload of a
             * nullable kind, and the other object kinds are never zero; the
             * test stays so that {VAL_OBJ, obj = NULL} -- the shipped bug
             * shape -- cannot be built here under any future producer. */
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

#endif /* __aarch64__ || __arm64__ */

#endif /* JAI_VM_JIT_MARSHAL_INTERNAL_H */
