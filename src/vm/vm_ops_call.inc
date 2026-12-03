// Opcode handlers for calls, returns and closure creation.

    VM_CASE(OP_CALL): {
        int argc = READ_BYTE();
        SAVE_STATE();
        Value callee = vm.stackTop[-argc - 1];
        CallOutcome outcome = JAI_LIKELY(IS_CLOSURE(callee))
                                  ? callClosure(AS_CLOSURE(callee), argc)
                                  : callValueOnStack(argc);
        if (outcome == CALL_ERROR) goto vmThrow;
        if (outcome == CALL_DONE) { LOAD_STACK_ONLY(); VM_NEXT(); }
        LOAD_STATE();
        VM_NEXT();
    }

    VM_CASE(OP_CALL_KW): {
        int posCount = READ_BYTE();
        Value nameTuple = READ_CONST();
        SAVE_STATE();
        if (!IS_TUPLE(nameTuple)) {
            THROW(vm.cRuntimeError,
                  "CALL_KW expected a tuple of keyword names");
        }
        ObjDict *kwRest = NULL;
        int argc = prepareKeywordCall(posCount, AS_TUPLE(nameTuple), &kwRest);
        if (argc < 0) goto vmThrow;

        Value callee = vm.stackTop[-argc - 1];
        if (kwRest != NULL) jaiGCPushRoot(OBJ_VAL(kwRest));
        CallOutcome outcome = invokeCallable(callee, argc);
        if (outcome == CALL_ERROR) {
            if (kwRest != NULL) jaiGCPopRoot();
            goto vmThrow;
        }
        if (kwRest != NULL) {
            if (outcome == CALL_FRAME) {
                CallFrame *calleeFrame = &vm.frames[vm.frameCount - 1];
                int slot = kwRestSlotOf(calleeFrame->closure->fn);
                calleeFrame->slots[slot] = OBJ_VAL(kwRest);
            }
            jaiGCPopRoot();
        }
        LOAD_STATE();
        VM_NEXT();
    }

    VM_CASE(OP_CALL_SPREAD): {
        int argc = READ_BYTE();
        SAVE_STATE();
        if (argc < 1) THROW(vm.cRuntimeError, "CALL_SPREAD with no arguments");
        Value spread = stackTop[-1];
        if (!IS_LIST(spread)) {
            THROW(vm.cTypeError, "spread argument must be a list, not '%s'",
                  jaiTypeNameStatic(spread));
        }
        ObjList *list = AS_LIST(spread);
        DROP(1);
        SAVE_STATE();
        if (!ensureStack(list->count + 1)) goto vmThrow;
        for (int i = 0; i < list->count; i++) PUSH(jaiListGet(list, i));
        int total = argc - 1 + list->count;
        SAVE_STATE();
        if (callValueOnStack(total) == CALL_ERROR) goto vmThrow;
        LOAD_STATE();
        VM_NEXT();
    }

    VM_CASE(OP_INVOKE): {
        uint32_t nameIdx = READ_U24();
        int argc = READ_BYTE();
        uint16_t cacheIdx = READ_U16();
        Value receiver = stackTop[-argc - 1];
        uint32_t builtinTag = 0;
        InlineCache *fbCache = NULL;
        int fbWay = 0;
        bool fbFromFrame = false;

        if (IS_INSTANCE(receiver)) {
            InlineCache *ic = cacheAt(frameChunk(frame), cacheIdx);
            ObjClass *klass = AS_INSTANCE(receiver)->klass;
            if (ic != NULL && klass != NULL && ic->state != IC_EMPTY &&
                ic->state != IC_MEGA) {
                for (int w = 0; w < ic->count; w++) {
                    if (ic->shapeId[w] != klass->shapeId) continue;
                    vm.icHits++;
                    SAVE_STATE();
                    if (ic->payload[w] != 0 &&
                        !methodPermitted(klass, AS_STRING(constants[nameIdx]),
                                         true)) {
                        goto vmThrow;
                    }
                    bool armed = false;
                    if (JAI_UNLIKELY(ic->obsBudget != 0)) {
                        armInvokeResult(ic, (unsigned)w, frame->ip);
                        armed = true;
                    }
                    CallOutcome outcome = invokeMethodOnStack(ic->cached[w],
                                                              argc);
                    if (outcome == CALL_ERROR) goto vmThrow;
                    if (JAI_UNLIKELY(armed) && outcome == CALL_DONE) {
                        recordInvokeResult(ic, (unsigned)w, vm.stackTop[-1]);
                        sResultSite.ic = NULL;
                    }
                    LOAD_STATE();
                    VM_NEXT();
                }
            } else if (ic != NULL && klass != NULL && ic->state == IC_MEGA) {
                ObjString *mname = AS_STRING(constants[nameIdx]);
                MegaEntry *me = &sMegaCache[megaSlot(klass, mname)];
                Value found;
                if (me->klass == klass && me->name == mname &&
                    me->tableVersion == klass->methods.version) {
                    vm.icHits++;
                    SAVE_STATE();
                    if (me->recheck && !methodPermitted(klass, mname, true)) {
                        goto vmThrow;
                    }
                    if (invokeMethodOnStack(me->method, argc) == CALL_ERROR) {
                        goto vmThrow;
                    }
                    LOAD_STATE();
                    VM_NEXT();
                }
                if (jaiTableGetInterned(&klass->methods, mname, &found)) {
                    MethodInfo mi;
                    vm.icMisses++;
                    SAVE_STATE();
                    me->klass = klass;
                    me->name = mname;
                    me->method = found;
                    me->tableVersion = klass->methods.version;
                    me->recheck = jaiClassRestrictedMethod(klass, mname, &mi);
                    if (me->recheck && !methodPermitted(klass, mname, true)) {
                        goto vmThrow;
                    }
                    if (invokeMethodOnStack(found, argc) == CALL_ERROR) {
                        goto vmThrow;
                    }
                    LOAD_STATE();
                    VM_NEXT();
                }
            }
        } else if ((builtinTag = builtinShapeTag(receiver)) != 0) {
            if (JAI_UNLIKELY(argc == 0 && *ip == OP_GET_ITER) &&
                IS_LIST(receiver) &&
                AS_STRING(constants[nameIdx]) == vm.strEnumerate &&
                jaiLazyEnumerateOn()) {
                SAVE_STATE();
                ObjIter *it = jaiIterNewListEnum(AS_LIST(receiver));
                LOAD_STACK_ONLY();
                stackTop[-1] = OBJ_VAL(it);
                ip += 1;
                VM_NEXT();
            }
            InlineCache *ic = cacheAt(frameChunk(frame), cacheIdx);
            if (ic != NULL && ic->state != IC_EMPTY && ic->state != IC_MEGA) {
                for (int w = 0; w < ic->count; w++) {
                    if (ic->shapeId[w] != builtinTag) continue;
                    vm.icHits++;
                    SAVE_STATE();
                    Value *slot = vm.stackTop - argc - 1;
                    Value result;
                    if (!callNativeAt(AS_NATIVE(ic->cached[w]), slot, argc + 1,
                                      &result)) {
                        goto vmThrow;
                    }
                    vm.stackTop = slot;
                    *vm.stackTop++ = result;
                    if (JAI_UNLIKELY(ic->obsBudget != 0)) {
                        ic->obsBudget--;
                        recordInvokeResult(ic, (unsigned)w, result);
                    }
                    LOAD_STACK_ONLY();
                    VM_NEXT();
                }
            }
        }

        SAVE_STATE();
        ObjString *name = AS_STRING(constants[nameIdx]);

        if (IS_ENUM(receiver)) {
            ObjEnum *enumType = AS_ENUM(receiver);
            int tag = jaiEnumVariantIndex(enumType, name);
            if (tag >= 0 && enumType->variants[tag].arity > 0) {
                if (argc != enumType->variants[tag].arity) {
                    THROW(vm.cTypeError,
                          "%s.%s() takes %d argument%s but %d were given",
                          enumType->name != NULL ? enumType->name->chars : "?",
                          name->chars, (int)enumType->variants[tag].arity,
                          enumType->variants[tag].arity == 1 ? "" : "s", argc);
                }
                ObjEnumVal *built = jaiEnumValNew(enumType, (uint16_t)tag,
                                                  vm.stackTop - argc, argc);
                LOAD_STATE();
                DROP(argc + 1);
                PUSH(OBJ_VAL(built));
                VM_NEXT();
            }
        }

        Value method, slotZero;
        bool isMethod;
        if (!resolveInvokeTarget(receiver, name, &method, &slotZero, &isMethod)) {
            if (vm.hasException) goto vmThrow;
            THROW(vm.cAttributeError, "'%s' object has no method '%s'",
                  jaiTypeNameStatic(receiver), name->chars);
        }
        vm.stackTop[-argc - 1] = slotZero;

        if (IS_INSTANCE(receiver)) {
            vm.icMisses++;
            InlineCache *ic = cacheAt(frameChunk(frame), cacheIdx);
            ObjClass *klass = AS_INSTANCE(receiver)->klass;
            MethodInfo restricted;
            if (ic != NULL && klass != NULL && AS_OBJ(slotZero) == AS_OBJ(receiver) &&
                ic->state != IC_MEGA) {
                uint32_t recheck =
                    jaiClassRestrictedMethod(klass, name, &restricted) ? 1u : 0u;
                if (ic->count < JAI_IC_WAYS) {
                    jaiClassRememberShape(klass);
                    ic->shapeId[ic->count] = klass->shapeId;
                    ic->payload[ic->count] = recheck;
                    jaiGCBarrier(ic->cached[ic->count]);
                    ic->cached[ic->count] = method;
                    ic->resultKind[ic->count] = JAI_FB_NONE;
                    ic->count++;
                    ic->state = (ic->count == 1) ? IC_MONO : IC_POLY;
                    if (ic->obsBudget != 0) {
                        armInvokeResult(ic, (unsigned)(ic->count - 1),
                                        frame->ip);
                        fbCache = ic;
                        fbWay   = ic->count - 1;
                        fbFromFrame = true;
                    }
                } else {
                    ic->state = IC_MEGA;
                }
            }
        } else if (builtinTag != 0 && IS_BOUND(method) &&
                   IS_NATIVE(AS_BOUND(method)->method) &&
                   !enumPayloadNamed(receiver, name)) {
            vm.icMisses++;
            InlineCache *ic = cacheAt(frameChunk(frame), cacheIdx);
            if (ic != NULL && ic->state != IC_MEGA) {
                if (ic->count < JAI_IC_WAYS) {
                    ic->shapeId[ic->count] = builtinTag;
                    ic->payload[ic->count] = 0;
                    jaiGCBarrier(ic->cached[ic->count]);
                    ic->cached[ic->count] = AS_BOUND(method)->method;
                    ic->resultKind[ic->count] = JAI_FB_NONE;
                    ic->count++;
                    ic->state = (ic->count == 1) ? IC_MONO : IC_POLY;
                    if (ic->obsBudget != 0) {
                        ic->obsBudget--;
                        fbCache = ic;
                        fbWay   = ic->count - 1;
                    }
                } else {
                    ic->state = IC_MEGA;
                }
            }
        }
        CallOutcome fillOutcome = isMethod ? invokeMethodOnStack(method, argc)
                                           : invokeCallable(method, argc);
        if (fillOutcome == CALL_ERROR) goto vmThrow;
        if (fbCache != NULL && (!fbFromFrame || fillOutcome == CALL_DONE)) {
            recordInvokeResult(fbCache, (unsigned)fbWay, vm.stackTop[-1]);
            if (fbFromFrame) sResultSite.ic = NULL;
        }
        LOAD_STATE();
        VM_NEXT();
    }

    VM_CASE(OP_SUPER_INVOKE): {
        uint32_t nameIdx = READ_U24();
        int argc = READ_BYTE();
        SAVE_STATE();
        Value receiver = stackTop[-argc - 1];
        ObjString *name = AS_STRING(constants[nameIdx]);

        ObjClass *start = superSearchStart(frame->closure->fn, receiver);
        if (start == NULL || start->superclass == NULL) {
            THROW(vm.cRuntimeError, "'super.%s' has no superclass to dispatch to",
                  name->chars);
        }
        Value method;
        if (!findMethod(start->superclass, name, &method)) {
            THROW(vm.cAttributeError, "superclass '%s' has no method '%s'",
                  start->superclass->name != NULL ? start->superclass->name->chars
                                                  : "?",
                  name->chars);
        }
        if (invokeMethodOnStack(method, argc) == CALL_ERROR) goto vmThrow;
        LOAD_STATE();
        VM_NEXT();
    }

    VM_CASE(OP_TAIL_CALL): {
        int argc = READ_BYTE();
        SAVE_STATE();
        Value callee = stackTop[-argc - 1];
        ObjFunction *fn = frame->closure->fn;

        if (IS_CLOSURE(callee) && AS_CLOSURE(callee)->fn->defaultCount == 0 &&
            !(AS_CLOSURE(callee)->fn->flags & (FN_VARIADIC | FN_KWREST)) &&
            AS_CLOSURE(callee)->fn->arity == argc &&
            !(fn->flags & FN_INIT) &&
            !(fn->flags & FN_TRACE)) {
            ObjClosure *target = AS_CLOSURE(callee);

            ObjFunction *tfn = target->fn;
            Value *tailBase = vm.stackTop - argc - 1;
            if (tfn->jitFunc != NULL) {
                JaiJitOutcome outcome = jaiJitEnterFunc(target, tailBase);
                if (outcome == JAI_JIT_ERROR) goto vmThrow;
                if (outcome == JAI_JIT_DEOPT) {
                    if (!bindCallArgs(target, argc, tailBase)) goto vmThrow;
                    if (!pushFrame(target, tailBase)) goto vmThrow;
                    if (!jaiJitApplyDeopt(target, tailBase)) goto vmThrow;
                    LOAD_STATE();
                    VM_NEXT();
                }
                if (outcome == JAI_JIT_DONE) {
                    retval = tailBase[0];
                    stackTop = vm.stackTop;
                    goto opReturn;
                }
            } else if (tfn->entryCount < jaiJitThreshold(tfn)) {
                tfn->entryCount++;
            } else if (!tfn->jitRefused && jaiJitEnabled()) {
                JaiJitOutcome outcome = jaiJitEnter(target, tailBase);
                if (outcome == JAI_JIT_ERROR) goto vmThrow;
                if (outcome == JAI_JIT_DEOPT) {
                    if (!bindCallArgs(target, argc, tailBase)) goto vmThrow;
                    if (!pushFrame(target, tailBase)) goto vmThrow;
                    if (!jaiJitApplyDeopt(target, tailBase)) goto vmThrow;
                    LOAD_STATE();
                    VM_NEXT();
                }
                if (outcome == JAI_JIT_DONE) {
                    retval = tailBase[0];
                    stackTop = vm.stackTop;
                    goto opReturn;
                }
            }

            if (FRAME_HAS_DEFERS(frame) && !runFrameDefers(frame)) goto vmThrow;
            if (vm.hasException) goto vmThrow;
            closeUpvalues(frame->slots);

            Value *window = frame->slots;
            memmove(window, vm.stackTop - argc - 1,
                    sizeof(Value) * (size_t)(argc + 1));
            vm.stackTop = window + argc + 1;

            int newWindow = frameWindowSize(target->fn);
            for (int i = argc + 1; i < newWindow; i++) window[i] = NULL_VAL;
            vm.stackTop = window + newWindow;

            vm.handlers.count = frame->handlerBase;
            vm.defers.count = frame->deferBase;
            if (vm.finallyPending.count > 0) dropFinallyFrom(vm.frameCount - 1);
            frame->closure = target;
            frame->ip = target->fn->chunk.code;
            if (target->fn->module != NULL) frame->module = target->fn->module;
            vm.callCount++;
            LOAD_STATE();
            VM_NEXT();
        }
        if (callValueOnStack(argc) == CALL_ERROR) goto vmThrow;
        LOAD_STATE();
        VM_NEXT();
    }

    VM_CASE(OP_RETURN):
        retval = POP();
        goto opReturn;

    VM_CASE(OP_RETURN_NULL):
        retval = NULL_VAL;
        goto opReturn;

    VM_CASE(OP_POP_RETURN_NULL):
        DROP(1);
        retval = NULL_VAL;
        goto opReturn;

    opReturn: {
        SAVE_STATE();
        ObjFunction *fn = frame->closure->fn;
        if ((fn->flags & FN_INIT) && vm.frameCount - 1 != sThunkFrame) {
            retval = frame->slots[0];
        }
        if (FRAME_HAS_DEFERS(frame)) (void)runFrameDefers(frame);
        if (vm.hasException) goto vmThrow;

        if (JAI_UNLIKELY(fn->entryCount < jaiJitThreshold(fn))) {
            uint32_t shape = 0;
            if (IS_INSTANCE(retval) && AS_INSTANCE(retval)->klass != NULL) {
                shape = AS_INSTANCE(retval)->klass->shapeId;
                jaiClassRememberShape(AS_INSTANCE(retval)->klass);
            }
            if (!IS_NULL(retval)) {
                uint8_t prevfb = fn->obsReturnKind;
                bool firstReal = prevfb == JAI_FB_NONE || prevfb == JAI_FB_NULL;
                if (firstReal) fn->obsReturnShape = shape;
                else if (fn->obsReturnShape != shape) fn->obsReturnShape = 0;
            }
            fn->obsReturnKind = jaiFeedbackMerge(fn->obsReturnKind,
                                                 jaiFeedbackKind(retval));
        }

        if (JAI_UNLIKELY(sResultSite.ic != NULL) &&
            sResultSite.depth == vm.frameCount && vm.frameCount >= 2 &&
            vm.frames[vm.frameCount - 2].ip == sResultSite.resumeIp) {
            recordInvokeResult(sResultSite.ic, sResultSite.way, retval);
            sResultSite.ic = NULL;
        }

        closeUpvalues(frame->base);
        vm.handlers.count = frame->handlerBase;
        vm.defers.count = frame->deferBase;
        if (vm.finallyPending.count > 0) dropFinallyFrom(vm.frameCount - 1);
        if (fn->flags & FN_TRACE) jaiTraceLeave(fn);
        vm.frameCount--;
        vm.stackTop = frame->base;
        *vm.stackTop++ = retval;

        if (vm.frameCount <= baseFrameCount) return JAI_RUN_OK;
        LOAD_STATE();
        VM_NEXT();
    }

    VM_CASE(OP_CLOSURE): {
        Value fnValue = READ_CONST();
        SAVE_STATE();
        if (!IS_FUNCTION(fnValue)) {
            THROW(vm.cRuntimeError, "CLOSURE operand is not a function");
        }
        ObjFunction *fn = AS_FUNCTION(fnValue);
        ObjClass *lexicalOwner = frame->closure->fn->owner;
        if (lexicalOwner != NULL && fn->owner != lexicalOwner) {
            jaiGCBarrierRef(fn->owner);
            fn->owner = lexicalOwner;
        }
        ObjClosure *closure = jaiClosureNew(fn);
        LOAD_STATE();
        jaiGCPushRoot(OBJ_VAL(closure));
        for (int i = 0; i < closure->upvalueCount; i++) {
            uint8_t how = READ_BYTE();
            uint16_t index = READ_U16();
            bool isLocal = (how & 1u) != 0;
            if ((how & 2u) != 0) {
                Value snapshot = isLocal
                                     ? frame->slots[index]
                                     : *frame->closure->upvalues[index]->location;
                SAVE_STATE();
                closure->upvalues[i] = jaiUpvalueClosed(snapshot);
                LOAD_STATE();
            } else if (isLocal) {
                SAVE_STATE();
                closure->upvalues[i] = captureUpvalue(frame->slots + index);
                LOAD_STATE();
            } else {
                closure->upvalues[i] = frame->closure->upvalues[index];
            }
        }
        jaiGCPopRoot();
        PUSH(OBJ_VAL(closure));
        VM_NEXT();
    }
