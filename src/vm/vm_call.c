// Call and frame machinery: frame windows, argument binding, and the entry points that call back into the interpreter.
#include "vm/vm_internal.h"
#include "vm/jit/jit.h"
#include "vm/trace/trace.h"
#include "runtime/runtime.h"

bool valueIsCallable(Value v) {
    if (!IS_OBJ(v)) return false;
    switch (OBJ_TYPE(v)) {
    case OBJ_CLOSURE:
    case OBJ_FUNCTION:
    case OBJ_NATIVE:
    case OBJ_BOUND:
    case OBJ_CLASS:
    case OBJ_ENUM_CTOR:
        return true;
    case OBJ_INSTANCE: {
        ObjClass *k = AS_INSTANCE(v)->klass;
        return k != NULL && !IS_NULL(k->dunderCall);
    }
    default:
        return false;
    }
}

const char *callableName(Value v) {
    if (IS_CLOSURE(v)) {
        ObjFunction *fn = AS_CLOSURE(v)->fn;
        if (fn != NULL && fn->name != NULL) return fn->name->chars;
        return "<anonymous>";
    }
    if (IS_FUNCTION(v) && AS_FUNCTION(v)->name != NULL) {
        return AS_FUNCTION(v)->name->chars;
    }
    if (IS_NATIVE(v) && AS_NATIVE(v)->name != NULL) return AS_NATIVE(v)->name->chars;
    if (IS_CLASS(v) && AS_CLASS(v)->name != NULL) return AS_CLASS(v)->name->chars;
    if (IS_BOUND(v)) return callableName(AS_BOUND(v)->method);
    return "<callable>";
}

bool ensureStack(int extra) {
    if (vm.stack == NULL) return false;
    if (vm.stackTop + extra <= vm.stack + JAI_STACK_MAX) return true;
    return jaiThrow(vm.cRuntimeError, "value stack overflow (%d slots)",
                    JAI_STACK_MAX);
}

ObjUpvalue *captureUpvalue(Value *local) {
    ObjUpvalue *prev = NULL;
    ObjUpvalue *upvalue = vm.openUpvalues;
    while (upvalue != NULL && upvalue->location > local) {
        prev = upvalue;
        upvalue = upvalue->next;
    }
    if (upvalue != NULL && upvalue->location == local) return upvalue;

    ObjUpvalue *created = jaiUpvalueNew(local);
    created->next = upvalue;
    if (prev == NULL) {
        vm.openUpvalues = created;
    } else {
        prev->next = created;
    }
    return created;
}

void closeUpvalues(Value *last) {
    while (vm.openUpvalues != NULL && vm.openUpvalues->location >= last) {
        ObjUpvalue *upvalue = vm.openUpvalues;
        upvalue->closed = *upvalue->location;
        upvalue->location = &upvalue->closed;
        vm.openUpvalues = upvalue->next;
    }
}

int frameWindowSize(const ObjFunction *fn) {
    int declared = 1 + (int)fn->arity;
    if (fn->flags & FN_VARIADIC) declared++;
    if (fn->flags & FN_KWREST) declared++;
    return (int)fn->maxSlots > declared ? (int)fn->maxSlots : declared;
}

int kwRestSlotOf(const ObjFunction *fn) {
    return 1 + (int)fn->arity + ((fn->flags & FN_VARIADIC) ? 1 : 0);
}

bool pushFrame(ObjClosure *closure, Value *slotBase) {
    if (vm.frameCount >= vm.frameCapacity) {
        return jaiThrow(vm.cRecursionError,
                        "maximum recursion depth exceeded (%d frames)",
                        vm.frameCapacity);
    }
    CallFrame *frame = &vm.frames[vm.frameCount++];
    frame->closure = closure;
    frame->ip = closure->fn->chunk.code;
    frame->slots = slotBase;
    frame->base = slotBase;
    frame->handlerBase = vm.handlers.count;
    frame->deferBase = vm.defers.count;

    ObjModule *module = closure->fn->module;
    if (module == NULL) {
        CallFrame *caller = vm.frameCount > 1 ? &vm.frames[vm.frameCount - 2] : NULL;
        module = caller != NULL ? caller->module : vm.mainModule;
    }
    frame->module = module != NULL ? module : vm.builtins;
    vm.callCount++;
    return true;
}

bool evalDefaultThunk(ObjClosure *closure, uint32_t codeOffset,
                      Value *out) {
    ObjFunction *fn = closure->fn;
    if (codeOffset >= (uint32_t)fn->chunk.count) {
        return jaiThrow(vm.cRuntimeError,
                        "corrupt default-value thunk in function '%s'",
                        fn->name != NULL ? fn->name->chars : "?");
    }
    int window = frameWindowSize(fn);
    if (!ensureRoom(vm.stackTop, window + JAI_FRAME_SLACK)) return false;

    Value *base = vm.stackTop;
    *vm.stackTop++ = OBJ_VAL(closure);
    for (int i = 1; i < window; i++) *vm.stackTop++ = NULL_VAL;

    int frameBase = vm.frameCount;
    if (!pushFrame(closure, base)) {
        vm.stackTop = base;
        return false;
    }
    vm.frames[vm.frameCount - 1].ip = fn->chunk.code + codeOffset;

    int savedThunkFrame = sThunkFrame;
    sThunkFrame = vm.frameCount - 1;
    JaiRunResult result = run(frameBase);
    sThunkFrame = savedThunkFrame;
    if (result != JAI_RUN_OK) {
        vm.stackTop = base;
        return false;
    }
    *out = *(--vm.stackTop);
    vm.stackTop = base;
    return true;
}

bool bindCallArgsSlow(ObjClosure *closure, int argc, Value *slotBase) {
    ObjFunction *fn = closure->fn;
    int arity = (int)fn->arity;

    bool variadic = (fn->flags & FN_VARIADIC) != 0;
    int required = arity - (int)fn->defaultCount;
    if (required < 0) required = 0;

    if (argc < required || (!variadic && argc > arity)) {
        const char *name = fn->name != NULL ? fn->name->chars : "<anonymous>";
        if (required == arity && !variadic) {
            return jaiThrow(vm.cTypeError,
                            "'%s' takes %d argument%s but %d %s given", name,
                            arity, arity == 1 ? "" : "s", argc,
                            argc == 1 ? "was" : "were");
        }
        if (argc < required) {
            return jaiThrow(vm.cTypeError,
                            "'%s' takes at least %d argument%s but %d %s given",
                            name, required, required == 1 ? "" : "s", argc,
                            argc == 1 ? "was" : "were");
        }
        return jaiThrow(vm.cTypeError,
                        "'%s' takes at most %d argument%s but %d were given",
                        name, arity, arity == 1 ? "" : "s", argc);
    }

    int window = frameWindowSize(fn);
    if (!ensureRoom(slotBase, window + JAI_FRAME_SLACK)) return false;

    ObjList *rest = NULL;
    if (variadic) {
        int extra = argc > arity ? argc - arity : 0;
        rest = jaiListNew(extra);
        for (int i = 0; i < extra; i++) jaiListPut(rest, i, slotBase[1 + arity + i]);
        rest->count = extra;
        if (argc > arity) argc = arity;
    }

    /* Slots must hold real Values before anything can allocate: the collector scans the whole window. */
    for (int i = 1 + argc; i < window; i++) slotBase[i] = NULL_VAL;
    if (rest != NULL) slotBase[arity + 1] = OBJ_VAL(rest);
    vm.stackTop = slotBase + window;

    for (int i = argc; i < arity; i++) {
        int thunk = i - required;
        if (fn->defaultOffsets == NULL || thunk < 0 ||
            thunk >= (int)fn->defaultCount) {
            continue;
        }
        Value def;
        if (!evalDefaultThunk(closure, fn->defaultOffsets[thunk], &def)) {
            return false;
        }
        slotBase[i + 1] = def;
    }

    if (fn->flags & FN_KWREST) {
        slotBase[kwRestSlotOf(fn)] = OBJ_VAL(jaiDictNew());
    }
    vm.stackTop = slotBase + window;
    return true;
}

static JAI_NOINLINE CallOutcome callClosureFull(ObjClosure *closure, int argc);

static JAI_NOINLINE CallOutcome callClosureTier(ObjClosure *closure,
                                                Value *slotBase) {
    JaiJitOutcome outcome = jaiJitEnter(closure, slotBase);
    if (outcome == JAI_JIT_DONE) return CALL_DONE;
    if (outcome == JAI_JIT_ERROR) return CALL_ERROR;
    if (!pushFrame(closure, slotBase)) return CALL_ERROR;
    if (outcome == JAI_JIT_DEOPT && !jaiJitApplyDeopt(closure, slotBase))
        return CALL_ERROR;
    return CALL_FRAME;
}

static JAI_NOINLINE CallOutcome callClosureAfterEntry(ObjClosure *closure,
                                                      int argc, Value *slotBase,
                                                      JaiJitOutcome outcome) {
    if (outcome == JAI_JIT_ERROR) return CALL_ERROR;
    if (outcome == JAI_JIT_DEOPT) {
        if (!bindCallArgs(closure, argc, slotBase)) return CALL_ERROR;
        if (!pushFrame(closure, slotBase)) return CALL_ERROR;
        if (!jaiJitApplyDeopt(closure, slotBase)) return CALL_ERROR;
        return CALL_FRAME;
    }
    ObjFunction *fn = closure->fn;
    if (!bindCallArgs(closure, argc, slotBase)) return CALL_ERROR;
    if (fn->entryCount < jaiJitThreshold(fn)) {
        fn->entryCount++;
    } else if (!fn->jitRefused && jaiJitEnabled()) {
        return callClosureTier(closure, slotBase);
    }
    if (!pushFrame(closure, slotBase)) return CALL_ERROR;
    return CALL_FRAME;
}

CallOutcome callClosure(ObjClosure *closure, int argc) {
    ObjFunction *fn = closure->fn;
    if (!gJitLeanEntry || (fn->flags & FN_TRACE) != 0)
        return callClosureFull(closure, argc);
    Value *slotBase = vm.stackTop - argc - 1;
    if (fn->jitFunc != NULL) {
        if (argc != (int)fn->arity) return callClosureFull(closure, argc);
        JaiJitOutcome outcome = jaiJitEnterFunc(closure, slotBase);
        if (JAI_LIKELY(outcome == JAI_JIT_DONE)) return CALL_DONE;
        return callClosureAfterEntry(closure, argc, slotBase, outcome);
    }
    if (!bindCallArgs(closure, argc, slotBase)) return CALL_ERROR;
    if (fn->entryCount < jaiJitThreshold(fn)) {
        fn->entryCount++;
    } else if (!fn->jitRefused && jaiJitEnabled()) {
        return callClosureTier(closure, slotBase);
    }
    if (!pushFrame(closure, slotBase)) return CALL_ERROR;
    return CALL_FRAME;
}

static JAI_NOINLINE CallOutcome callClosureFull(ObjClosure *closure, int argc) {
    Value *slotBase = vm.stackTop - argc - 1;
    ObjFunction *fn = closure->fn;
    bool traced = (fn->flags & FN_TRACE) != 0;
    if (traced) jaiTraceEnter(fn);

    if (fn->jitFunc != NULL && argc == (int)fn->arity) {
        JaiJitOutcome outcome = jaiJitEnterFunc(closure, slotBase);
        if (outcome == JAI_JIT_DONE) {
            if (traced) jaiTraceLeave(fn);
            return CALL_DONE;
        }
        if (outcome == JAI_JIT_ERROR) {
            if (traced) jaiTraceLeave(fn);
            return CALL_ERROR;
        }
        if (outcome == JAI_JIT_DEOPT) {
            if (!bindCallArgs(closure, argc, slotBase)) {
                if (traced) jaiTraceLeave(fn);
                return CALL_ERROR;
            }
            if (!pushFrame(closure, slotBase)) {
                if (traced) jaiTraceLeave(fn);
                return CALL_ERROR;
            }
            if (!jaiJitApplyDeopt(closure, slotBase)) {
                if (traced) jaiTraceLeave(fn);
                return CALL_ERROR;
            }
            return CALL_FRAME;
        }
    }

    if (!bindCallArgs(closure, argc, slotBase)) {
        if (traced) jaiTraceLeave(fn);
        return CALL_ERROR;
    }
    if (fn->entryCount < jaiJitThreshold(fn)) {
        fn->entryCount++;
    } else if (!fn->jitRefused && jaiJitEnabled()) {
        JaiJitOutcome outcome = jaiJitEnter(closure, slotBase);
        if (outcome == JAI_JIT_DONE) {
            if (traced) jaiTraceLeave(fn);
            return CALL_DONE;
        }
        if (outcome == JAI_JIT_ERROR) {
            if (traced) jaiTraceLeave(fn);
            return CALL_ERROR;
        }
        if (outcome == JAI_JIT_DEOPT) {
            if (!pushFrame(closure, slotBase)) {
                if (traced) jaiTraceLeave(fn);
                return CALL_ERROR;
            }
            if (!jaiJitApplyDeopt(closure, slotBase)) {
                if (traced) jaiTraceLeave(fn);
                return CALL_ERROR;
            }
            return CALL_FRAME;
        }
    }

    if (!pushFrame(closure, slotBase)) {
        if (traced) jaiTraceLeave(fn);
        return CALL_ERROR;
    }
    return CALL_FRAME;
}

bool callNativeAt(ObjNative *native, Value *args, int count,
                         Value *resultSlot) {
    int minArity = native->minArity;
    int maxArity = native->maxArity;
    const char *name = native->name != NULL ? native->name->chars : "<native>";

    if (count < minArity || (maxArity >= 0 && count > maxArity)) {
        if (maxArity == minArity) {
            return jaiThrow(vm.cTypeError,
                            "'%s' takes %d argument%s but %d %s given", name,
                            minArity, minArity == 1 ? "" : "s", count,
                            count == 1 ? "was" : "were");
        }
        return jaiThrow(vm.cTypeError,
                        "'%s' takes %d to %d arguments but %d were given", name,
                        minArity, maxArity, count);
    }

    Value result = NULL_VAL;
    if (!native->fn(count, args, &result)) {
        if (!vm.hasException) {
            (void)jaiThrow(vm.cRuntimeError, "native function '%s' failed", name);
        }
        return false;
    }
    *resultSlot = result;
    return true;
}

CallOutcome invokeCallable(Value callable, int argc) {
    if (!IS_OBJ(callable)) {
        (void)jaiThrow(vm.cTypeError, "'%s' value is not callable",
                       jaiTypeNameStatic(callable));
        return CALL_ERROR;
    }

    Value *slot = vm.stackTop - argc - 1;

    switch (OBJ_TYPE(callable)) {
    case OBJ_CLOSURE:
        return callClosure(AS_CLOSURE(callable), argc);

    case OBJ_FUNCTION: {
        ObjClosure *closure = jaiClosureNew(AS_FUNCTION(callable));
        return callClosure(closure, argc);
    }

    case OBJ_NATIVE: {
        Value result;
        if (!callNativeAt(AS_NATIVE(callable), vm.stackTop - argc, argc,
                          &result)) {
            return CALL_ERROR;
        }
        vm.stackTop = slot;
        *vm.stackTop++ = result;
        return CALL_DONE;
    }

    case OBJ_BOUND: {
        ObjBound *bound = AS_BOUND(callable);
        *slot = bound->receiver;
        if (IS_NATIVE(bound->method)) {
            Value result;
            if (!callNativeAt(AS_NATIVE(bound->method), slot, argc + 1,
                              &result)) {
                return CALL_ERROR;
            }
            vm.stackTop = slot;
            *vm.stackTop++ = result;
            return CALL_DONE;
        }
        return invokeCallable(bound->method, argc);
    }

    case OBJ_CLASS: {
        ObjClass *klass = AS_CLASS(callable);
        if (klass->isAbstract) {
            (void)jaiThrow(vm.cTypeError, "cannot instantiate abstract class '%s'",
                           klass->name != NULL ? klass->name->chars : "?");
            return CALL_ERROR;
        }
        ObjInstance *instance = jaiInstanceNew(klass);
        slot = vm.stackTop - argc - 1;
        *slot = OBJ_VAL(instance);

        if (IS_NULL(klass->initializer)) {
            if (argc != 0) {
                (void)jaiThrow(vm.cTypeError,
                               "class '%s' has no init but %d argument%s given",
                               klass->name != NULL ? klass->name->chars : "?",
                               argc, argc == 1 ? " was" : "s were");
                return CALL_ERROR;
            }
            vm.stackTop = slot + 1;
            return CALL_DONE;
        }
        if (IS_NATIVE(klass->initializer)) {
            Value ignored;
            if (!callNativeAt(AS_NATIVE(klass->initializer), slot, argc + 1,
                              &ignored)) {
                return CALL_ERROR;
            }
            vm.stackTop = slot + 1;
            return CALL_DONE;
        }
        if (IS_CLOSURE(klass->initializer))
            return callClosure(AS_CLOSURE(klass->initializer), argc);
        return invokeCallable(klass->initializer, argc);
    }

    case OBJ_ENUM_CTOR: {
        ObjEnumCtor *ctor = AS_ENUM_CTOR(callable);
        ObjEnum *type = ctor->type;
        EnumVariant *variant = &type->variants[ctor->tag];
        if (argc != (int)variant->arity) {
            (void)jaiThrow(vm.cTypeError,
                           "%s.%s() takes %d argument%s but %d %s given",
                           type->name != NULL ? type->name->chars : "?",
                           variant->name != NULL ? variant->name->chars : "?",
                           (int)variant->arity, variant->arity == 1 ? "" : "s",
                           argc, argc == 1 ? "was" : "were");
            return CALL_ERROR;
        }
        ObjEnumVal *built = jaiEnumValNew(type, ctor->tag, vm.stackTop - argc, argc);
        slot = vm.stackTop - argc - 1;
        vm.stackTop = slot;
        *vm.stackTop++ = OBJ_VAL(built);
        return CALL_DONE;
    }

    case OBJ_INSTANCE: {
        ObjClass *klass = AS_INSTANCE(callable)->klass;
        if (klass == NULL || IS_NULL(klass->dunderCall)) break;
        return invokeCallable(klass->dunderCall, argc);
    }

    default:
        break;
    }

    (void)jaiThrow(vm.cTypeError, "'%s' value is not callable",
                   jaiTypeNameStatic(callable));
    return CALL_ERROR;
}

CallOutcome invokeMethodOnStack(Value callable, int argc) {
    if (IS_CLOSURE(callable)) return callClosure(AS_CLOSURE(callable), argc);
    if (!IS_NATIVE(callable)) return invokeCallable(callable, argc);

    Value *slot = vm.stackTop - argc - 1;
    Value result;
    if (!callNativeAt(AS_NATIVE(callable), slot, argc + 1, &result)) {
        return CALL_ERROR;
    }
    vm.stackTop = slot;
    *vm.stackTop++ = result;
    return CALL_DONE;
}

CallOutcome callValueOnStack(int argc) {
    Value callee = vm.stackTop[-argc - 1];
    return invokeCallable(callee, argc);
}

bool jaiClassFindMethod(ObjClass *klass, ObjString *name, Value *out) {
    return findMethod(klass, name, out);
}

bool jaiCallMethodWithReceiver(Value method, Value *argsWithReceiver, int count,
                               Value *out) {
    if (count < 1) return false;
    if (!ensureStack(count + 1)) return false;

    Value *base = vm.stackTop;
    for (int i = 0; i < count; i++) *vm.stackTop++ = argsWithReceiver[i];

    int frameBase = vm.frameCount;
    CallOutcome outcome = invokeMethodOnStack(method, count - 1);
    if (outcome == CALL_ERROR) { vm.stackTop = base; return false; }
    if (outcome == CALL_FRAME && run(frameBase) != JAI_RUN_OK) {
        vm.stackTop = base;
        return false;
    }
    *out = *(--vm.stackTop);
    vm.stackTop = base;
    return true;
}

bool jaiInvokeNativeWithReceiver(Value native, Value *argsWithReceiver,
                                 int count, Value *out) {
    if (!IS_NATIVE(native)) return false;
    return callNativeAt(AS_NATIVE(native), argsWithReceiver, count, out);
}

bool jaiCallValue(Value callee, int argc, Value *args, Value *out) {
    if (argc < 0) argc = 0;
    if (!ensureStack(argc + 2)) return false;

    Value *base = vm.stackTop;
    *vm.stackTop++ = callee;
    for (int i = 0; i < argc; i++) vm.stackTop[i] = args[i];
    vm.stackTop += argc;

    int frameBase = vm.frameCount;
    CallOutcome outcome = IS_CLOSURE(callee)
                              ? callClosure(AS_CLOSURE(callee), argc)
                              : invokeCallable(callee, argc);
    if (outcome == CALL_ERROR) {
        vm.stackTop = base;
        return false;
    }
    if (outcome == CALL_FRAME && run(frameBase) != JAI_RUN_OK) {
        vm.stackTop = base;
        return false;
    }
    *out = *(--vm.stackTop);
    vm.stackTop = base;
    return true;
}

bool jaiJitFinishDeopt(ObjClosure *closure, Value *out) {
    ObjFunction *fn = closure->fn;
    int window = frameWindowSize(fn);
    if (!ensureRoom(vm.stackTop, window + JAI_FRAME_SLACK)) return false;

    Value *base = vm.stackTop;
    *vm.stackTop++ = OBJ_VAL(closure);
    for (int i = 1; i < window; i++) *vm.stackTop++ = NULL_VAL;

    int frameBase = vm.frameCount;
    if (!pushFrame(closure, base) || !jaiJitApplyDeopt(closure, base) ||
        run(frameBase) != JAI_RUN_OK) {
        vm.stackTop = base;
        return false;
    }
    *out = *(--vm.stackTop);
    vm.stackTop = base;
    return true;
}

bool jaiCallValue1(Value callee, Value arg, Value *out) {
    if (JAI_LIKELY(IS_CLOSURE(callee))) {
        ObjClosure *closure = AS_CLOSURE(callee);
        ObjFunction *fn = closure->fn;
        if (fn->jitFunc != NULL && fn->arity == 1) {
            if (!ensureStack(3)) return false;
            Value *base = vm.stackTop;
            base[0] = callee;
            base[1] = arg;
            vm.stackTop = base + 2;

            int frameBase = vm.frameCount;
            JaiJitOutcome outcome = jaiJitEnterFunc(closure, base);
            if (outcome == JAI_JIT_DONE) {
                *out = base[0];
                vm.stackTop = base;
                return true;
            }
            if (outcome == JAI_JIT_ERROR) {
                vm.stackTop = base;
                return false;
            }
            if (outcome == JAI_JIT_DEOPT) {
                return jaiFinishJitDeopt1(closure, base, frameBase, out);
            }
            vm.stackTop = base;
        }
    }
    return jaiCallValue(callee, 1, &arg, out);
}

bool jaiFinishJitDeopt1(ObjClosure *closure, Value *base, int frameBase,
                        Value *out) {
    vm.stackTop = base + 2;
    if (!bindCallArgs(closure, 1, base) ||
        !pushFrame(closure, base) ||
        !jaiJitApplyDeopt(closure, base) ||
        run(frameBase) != JAI_RUN_OK) {
        vm.stackTop = base;
        return false;
    }
    *out = *(--vm.stackTop);
    vm.stackTop = base;
    return true;
}

bool resolveInvokeTarget(Value receiver, ObjString *name, Value *method,
                                Value *slotZero, bool *isMethod) {
    *slotZero = receiver;
    *isMethod = false;

    if (IS_INSTANCE(receiver)) {
        ObjInstance *inst = AS_INSTANCE(receiver);
        if (findMethod(inst->klass, name, method)) {
            *isMethod = true;
            return methodPermitted(inst->klass, name, true);
        }
        const FieldInfo *info = jaiClassFieldInfo(inst->klass, name);
        if (info != NULL && info->slot < inst->fieldCount) {
            Value field = inst->fields[info->slot];
            if (valueIsCallable(field)) {
                *method = field;
                *slotZero = field;
                return true;
            }
        }
        return false;
    }

    Value member;
    if (IS_CLASS(receiver)) {
        ObjClass *klass = AS_CLASS(receiver);
        if (jaiTableGetInterned(&klass->statics, name, &member) ||
            jaiTableGetInterned(&klass->methods, name, &member)) {
            if (!methodPermitted(klass, name, true)) return false;
            *method = member;
            return true;
        }
        return false;
    }
    if (IS_MODULE(receiver)) {
        if (jaiBuiltinMethod(receiver, name, &member)) {
            *method = member;
            return true;
        }
        return false;
    }
    if (IS_ENUM(receiver) || IS_ENUM_VAL(receiver)) {
        if (getPropertyInto(receiver, name, &member, false, NULL)) {
            *method = member;
            return true;
        }
        return false;
    }

    if (jaiBuiltinMethod(receiver, name, &member)) {
        *method = member;
        return true;
    }
    return false;
}

bool jaiInvokeMethod(Value receiver, ObjString *name, int argc, Value *args,
                     Value *out) {
    if (name == NULL) return false;
    Value method, slotZero;
    bool isMethod;
    if (!resolveInvokeTarget(receiver, name, &method, &slotZero, &isMethod))
        return false;
    if (argc < 0) argc = 0;
    if (!ensureStack(argc + 2)) return false;

    Value *base = vm.stackTop;
    *vm.stackTop++ = slotZero;
    for (int i = 0; i < argc; i++) vm.stackTop[i] = args[i];
    vm.stackTop += argc;

    int frameBase = vm.frameCount;
    CallOutcome outcome = isMethod ? invokeMethodOnStack(method, argc)
                                   : invokeCallable(method, argc);
    if (outcome == CALL_ERROR) {
        vm.stackTop = base;
        return false;
    }
    if (outcome == CALL_FRAME && run(frameBase) != JAI_RUN_OK) {
        vm.stackTop = base;
        return false;
    }
    *out = *(--vm.stackTop);
    vm.stackTop = base;
    return true;
}

bool jaiInvokeMethodByName(ObjString *name, Value *argsWithReceiver, int count,
                           Value *out) {
    if (name == NULL || count < 1) return false;
    const Value receiver = argsWithReceiver[0];

    if (IS_INSTANCE(receiver)) {
        ObjClass *klass = AS_INSTANCE(receiver)->klass;
        if (klass != NULL) {
            MegaEntry *me = &sMegaCache[megaSlot(klass, name)];
            if (me->klass == klass && me->name == name &&
                me->tableVersion == klass->methods.version) {
                vm.icHits++;
                if (me->recheck && !methodPermitted(klass, name, true)) {
                    return false;
                }
                return jaiCallMethodWithReceiver(me->method, argsWithReceiver,
                                                 count, out);
            }
            Value found;
            if (jaiTableGetInterned(&klass->methods, name, &found)) {
                MethodInfo mi;
                vm.icMisses++;
                me->klass        = klass;
                me->name         = name;
                me->method       = found;
                me->tableVersion = klass->methods.version;
                me->recheck      = jaiClassRestrictedMethod(klass, name, &mi);
                if (me->recheck && !methodPermitted(klass, name, true)) {
                    return false;
                }
                return jaiCallMethodWithReceiver(found, argsWithReceiver, count,
                                                 out);
            }
        }
    }

    if (jaiInvokeMethod(receiver, name, count - 1, argsWithReceiver + 1, out)) {
        return true;
    }
    if (vm.hasException) return false;
    return jaiThrow(vm.cAttributeError, "'%s' object has no method '%s'",
                    jaiTypeNameStatic(receiver), name->chars);
}

void jaiInvokeCacheLearn(InlineCache *ic, Value receiver, ObjString *name) {
    if (ic == NULL || name == NULL || !IS_INSTANCE(receiver)) return;
    if (ic->state == IC_MEGA || ic->count >= JAI_IC_WAYS) return;
    ObjClass *klass = AS_INSTANCE(receiver)->klass;
    if (klass == NULL) return;
    jaiClassRememberShape(klass);
    for (int w = 0; w < ic->count; w++) {
        if (ic->shapeId[w] == klass->shapeId) return;
    }
    Value method;
    if (!findMethod(klass, name, &method)) return;
    MethodInfo restricted;
    uint32_t recheck = jaiClassRestrictedMethod(klass, name, &restricted) ? 1u : 0u;
    ic->shapeId[ic->count]    = klass->shapeId;
    ic->payload[ic->count]    = recheck;
    jaiGCBarrier(ic->cached[ic->count]);
    ic->cached[ic->count]     = method;
    ic->resultKind[ic->count] = JAI_FB_NONE;
    ic->count++;
    ic->state = (ic->count == 1) ? IC_MONO : IC_POLY;
}
