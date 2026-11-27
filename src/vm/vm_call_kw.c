#include "vm/vm_internal.h"
#include "vm/jit/jit.h"
#include "vm/trace/trace.h"
#include "runtime/runtime.h"

/* ------------------------------------------------------------------ */
/* Keyword and spread calls                                             */
/* ------------------------------------------------------------------ */

static bool targetFunctionOf(Value callee, ObjFunction **out) {
    if (IS_CLOSURE(callee)) { *out = AS_CLOSURE(callee)->fn; return true; }
    if (IS_FUNCTION(callee)) { *out = AS_FUNCTION(callee); return true; }
    if (IS_BOUND(callee)) return targetFunctionOf(AS_BOUND(callee)->method, out);
    if (IS_CLASS(callee)) {
        ObjClass *klass = AS_CLASS(callee);
        if (!IS_NULL(klass->initializer)) {
            return targetFunctionOf(klass->initializer, out);
        }
    }
    return false;
}

/* The bound native behind `f(key: v)`, or NULL. Only a native that declares
 * parameter names can be called by keyword; the rest have no names to bind to
 * and say so through the TypeError below. */
static ObjNative *targetNativeOf(Value callee) {
    Value inner = callee;
    while (IS_BOUND(inner)) inner = AS_BOUND(inner)->method;
    if (!IS_NATIVE(inner)) return NULL;
    ObjNative *native = AS_NATIVE(inner);
    /* A variadic native has no fixed parameter list to name positions in. */
    if (native->paramNames == NULL || native->maxArity < 0) return NULL;
    return native;
}

/* Spec §6 lets any callee be called by name, but a Jaithon function and a
 * native reach their arguments differently: the first gets a frame window
 * whose holes are filled by default-value thunks, the second gets a flat
 * argument array whose optional slots read as absent when they are null. This
 * is what a keyword call needs to know about either one. */
typedef struct {
    ObjFunction       *fn;         /* NULL for a native */
    ObjNative         *native;     /* NULL for a Jaithon function */
    const char        *name;
    const char *const *nativeNames; /* args[0..] names; args[0] may be `self` */
    int                selfOffset;  /* 1 when args[0] is a bound receiver */
    int                arity;       /* positional parameters, defaults included */
    int                required;
    bool               variadic;
    bool               kwRest;
} CalleeShape;

/* Index of `name` among the callee's declared parameters, or -1. The array is
 * parallel to the argument positions the call has to end up producing. */
static int parameterIndex(const CalleeShape *shape, ObjString *name) {
    if (shape->fn != NULL) {
        const ObjFunction *fn = shape->fn;
        if (fn->paramNames == NULL) return -1;
        for (uint16_t i = 0; i < fn->paramCount; i++) {
            if (fn->paramNames[i] == name ||
                jaiStringEquals(fn->paramNames[i], name)) {
                return (int)i;
            }
        }
        return -1;
    }
    for (int i = 0; i < shape->arity; i++) {
        const char *declared = shape->nativeNames[i + shape->selfOffset];
        if (declared != NULL && strcmp(declared, name->chars) == 0) return i;
    }
    return -1;
}

static const char *parameterName(const CalleeShape *shape, int index) {
    if (shape->fn != NULL) {
        const ObjFunction *fn = shape->fn;
        if (fn->paramNames == NULL || index >= (int)fn->paramCount) return "?";
        return fn->paramNames[index] != NULL ? fn->paramNames[index]->chars : "?";
    }
    const char *declared = shape->nativeNames[index + shape->selfOffset];
    return declared != NULL ? declared : "?";
}

/* Turn `f(a, b, key: v)` into the flat positional window the frame protocol
 * wants. Missing middle parameters get their defaults here rather than in
 * bindCallArgs, which can only fill a contiguous trailing run.
 *
 * Returns the new argument count, or -1 with an exception pending. */
int prepareKeywordCall(int posCount, ObjTuple *names,
                              ObjDict **outKwRest) {
    int kwCount = (int)names->count;
    int total = posCount + kwCount;
    Value *argBase = vm.stackTop - total;
    Value callee = argBase[-1];
    *outKwRest = NULL;

    CalleeShape shape;
    memset(&shape, 0, sizeof shape);
    ObjFunction *fn = NULL;
    if (targetFunctionOf(callee, &fn)) {
        shape.fn = fn;
        shape.name = fn->name != NULL ? fn->name->chars : "<anonymous>";
        shape.arity = (int)fn->arity;
        shape.required = (int)fn->arity - (int)fn->defaultCount;
        shape.variadic = (fn->flags & FN_VARIADIC) != 0;
        shape.kwRest = (fn->flags & FN_KWREST) != 0;
    } else if ((shape.native = targetNativeOf(callee)) != NULL) {
        ObjNative *native = shape.native;
        shape.name = native->name != NULL ? native->name->chars : "<native>";
        shape.nativeNames = native->paramNames;
        shape.selfOffset = IS_BOUND(callee) ? 1 : 0;
        shape.arity = (int)native->maxArity - shape.selfOffset;
        shape.required = (int)native->minArity - shape.selfOffset;
    } else {
        (void)jaiThrow(vm.cTypeError,
                       "'%s' does not accept keyword arguments",
                       callableName(callee));
        return -1;
    }
    if (shape.arity < 0) shape.arity = 0;
    if (shape.required < 0) shape.required = 0;

    int arity = shape.arity;
    if (posCount > arity && !shape.variadic) {
        (void)jaiThrow(vm.cTypeError,
                       "'%s' takes %d argument%s but %d positional were given",
                       shape.name, arity, arity == 1 ? "" : "s", posCount);
        return -1;
    }

    Value filled[JAI_MAX_ARGS];
    bool  present[JAI_MAX_ARGS];
    int   bound = arity < JAI_MAX_ARGS ? arity : JAI_MAX_ARGS;
    for (int i = 0; i < bound; i++) {
        filled[i] = NULL_VAL;
        present[i] = false;
    }

    int positionalKept = posCount < arity ? posCount : arity;
    for (int i = 0; i < positionalKept; i++) {
        filled[i] = argBase[i];
        present[i] = true;
    }

    ObjDict *kwRest = NULL;
    if (shape.kwRest) {
        kwRest = jaiDictNew();
        jaiGCPushRoot(OBJ_VAL(kwRest));
        argBase = vm.stackTop - total;   /* the allocation may have collected */
    }

    for (int i = 0; i < kwCount; i++) {
        Value nameValue = names->items[i];
        Value argument = argBase[posCount + i];
        if (!IS_STRING(nameValue)) {
            if (kwRest != NULL) jaiGCPopRoot();
            (void)jaiThrow(vm.cTypeError, "keyword argument names must be str");
            return -1;
        }
        ObjString *name = AS_STRING(nameValue);
        int index = parameterIndex(&shape, name);
        if (index < 0 || index >= bound) {
            if (kwRest != NULL) {
                (void)jaiDictSet(kwRest, nameValue, argument);
                continue;
            }
            (void)jaiThrow(vm.cTypeError,
                           "'%s' got an unexpected keyword argument '%s'",
                           shape.name, name->chars);
            return -1;
        }
        if (present[index]) {
            if (kwRest != NULL) jaiGCPopRoot();
            (void)jaiThrow(vm.cTypeError,
                           "'%s' got multiple values for argument '%s'",
                           shape.name, name->chars);
            return -1;
        }
        filled[index] = argument;
        present[index] = true;
    }

    int required = shape.required;
    /* Evaluated defaults are held on the stack as well as in `filled`, since
     * the next thunk can allocate and `filled` is invisible to the collector. */
    int rooted = 0;
    if (!ensureRoom(vm.stackTop, arity + JAI_FRAME_SLACK)) {
        if (kwRest != NULL) jaiGCPopRoot();
        return -1;
    }
    for (int i = 0; i < bound; i++) {
        if (present[i]) continue;
        if (i < required ||
            (shape.fn != NULL && shape.fn->defaultOffsets == NULL)) {
            vm.stackTop -= rooted;
            if (kwRest != NULL) jaiGCPopRoot();
            (void)jaiThrow(vm.cTypeError,
                           "'%s' is missing required argument '%s'",
                           shape.name, parameterName(&shape, i));
            return -1;
        }
        /* A native reads an omitted optional argument as null, so the hole it
         * left is already filled; only a Jaithon function has a thunk to run,
         * and spec §6 says it runs at the call. */
        if (shape.fn == NULL) {
            present[i] = true;
            continue;
        }
        ObjClosure *closure = IS_CLOSURE(callee) ? AS_CLOSURE(callee) : NULL;
        if (closure == NULL) {
            Value inner = callee;
            while (IS_BOUND(inner)) inner = AS_BOUND(inner)->method;
            if (IS_CLASS(inner)) inner = AS_CLASS(inner)->initializer;
            if (IS_CLOSURE(inner)) closure = AS_CLOSURE(inner);
        }
        if (closure == NULL) {
            vm.stackTop -= rooted;
            if (kwRest != NULL) jaiGCPopRoot();
            (void)jaiThrow(vm.cTypeError,
                           "cannot evaluate the default for '%s' on this callee",
                           parameterName(&shape, i));
            return -1;
        }
        Value def;
        if (!evalDefaultThunk(closure, shape.fn->defaultOffsets[i - required],
                              &def)) {
            vm.stackTop -= rooted;
            if (kwRest != NULL) jaiGCPopRoot();
            return -1;
        }
        filled[i] = def;
        present[i] = true;
        *vm.stackTop++ = def;
        rooted++;
    }

    /* Rewrite the window: arity values in declared order, then any variadic
     * overflow that came in positionally. */
    vm.stackTop -= rooted;
    argBase = vm.stackTop - total;
    int extra = posCount > arity ? posCount - arity : 0;
    Value overflow[JAI_MAX_ARGS];
    for (int i = 0; i < extra && i < JAI_MAX_ARGS; i++) {
        overflow[i] = argBase[arity + i];
    }
    for (int i = 0; i < bound; i++) argBase[i] = filled[i];
    for (int i = 0; i < extra && i < JAI_MAX_ARGS; i++) {
        argBase[bound + i] = overflow[i];
    }
    vm.stackTop = argBase + bound + extra;

    if (kwRest != NULL) {
        jaiGCPopRoot();
        *outKwRest = kwRest;
    }
    return bound + extra;
}
