    /* --- calls (spec §3.5) --- */

    VM_CASE(OP_CALL): {
        int argc = READ_BYTE();
        SAVE_STATE();
        /* A closure is what almost every call site holds, and reaching
         * callClosure through callValueOnStack costs an out-of-line call and
         * invokeCallable's IS_OBJ test and type switch on the way. A call is
         * 15ns of overhead measured against the same loop written inline, and
         * this is the part of it that buys nothing on the common path.
         *
         * Anything else -- natives, bound methods, classes, functions without a
         * closure -- takes the general path unchanged. */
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
        /* Set when this pass has a way whose result kind is still being
         * observed and the call is one that finishes here (a builtin, or an
         * instance method the compiled tier completed). See
         * InlineCache::resultKind. */
        InlineCache *fbCache = NULL;
        int fbWay = 0;
        /* True when the record is also armed in sResultSite, so the return will
         * make it unless the call turns out to have finished here. */
        bool fbFromFrame = false;

        /* Fast path: the receiver's class is one the cache has already seen,
         * so the method is known without touching a hash table. */
        if (IS_INSTANCE(receiver)) {
            InlineCache *ic = cacheAt(frameChunk(frame), cacheIdx);
            ObjClass *klass = AS_INSTANCE(receiver)->klass;
            if (ic != NULL && klass != NULL && ic->state != IC_EMPTY &&
                ic->state != IC_MEGA) {
                for (int w = 0; w < ic->count; w++) {
                    if (ic->shapeId[w] != klass->shapeId) continue;
                    vm.icHits++;
                    SAVE_STATE();
                    /* The payload marks a way whose method is not public. What
                     * the cache settles is which method a shape resolves to;
                     * whether this frame may call it depends on the *caller*,
                     * which one site can present as two classes, so that half
                     * is re-decided on every hit. */
                    if (ic->payload[w] != 0 &&
                        !methodPermitted(klass, AS_STRING(constants[nameIdx]),
                                         true)) {
                        goto vmThrow;
                    }
                    /* The cache is only filled when slot 0 is the receiver
                     * (see the fill site below), so this is a method call. */
                    bool armed = false;
                    if (JAI_UNLIKELY(ic->obsBudget != 0)) {
                        armInvokeResult(ic, (unsigned)w, frame->ip);
                        armed = true;
                    }
                    CallOutcome outcome = invokeMethodOnStack(ic->cached[w],
                                                              argc);
                    if (outcome == CALL_ERROR) goto vmThrow;
                    /* CALL_DONE means no frame was pushed -- a native method in
                     * the class's table, or a closure the compiled tier ran
                     * outright -- so no OP_RETURN will ever answer the arming,
                     * and the result is on the stack right here instead. */
                    if (JAI_UNLIKELY(armed) && outcome == CALL_DONE) {
                        recordInvokeResult(ic, (unsigned)w, vm.stackTop[-1]);
                        sResultSite.ic = NULL;
                    }
                    LOAD_STATE();
                    VM_NEXT();
                }
            } else if (ic != NULL && klass != NULL && ic->state == IC_MEGA) {
                /* Out of ways: the shared table above answers instead. */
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
            /* `for (i, x) in xs.enumerate()` on a list. The emitter lowers it
             * to `INVOKE enumerate 0; GET_ITER; FOR_ITER_PAIR`, and the native
             * behind that invoke builds N 2-tuples and a list holding them,
             * every one of which the fused pair head then takes straight
             * apart again -- 4M allocations of a 2M-iteration probe. Here the
             * receiver is replaced with an ITER_LIST_ENUM over one boxed copy
             * of its elements and the GET_ITER is skipped, so the pair step
             * yields (index, element) with nothing built per iteration.
             *
             * A snapshot, not a view: `list.enumerate()` copied the elements
             * too, so a loop that pushes to or reassigns `xs` sees exactly
             * what it saw before, where ITER_LIST would raise. The next-opcode
             * test is what confines this to a `for` head: a call whose result
             * is kept -- `xs.enumerate().len()`, or with a start argument --
             * still gets the list the checker typed it as.
             *
             * Same runtime dispatch as OP_GET_ITER_ITEMS, for the same
             * reason: the emitter has no checker types (chunk.h's note on
             * that opcode), so the shape is matched here, where the receiver
             * is in hand. A list has no user methods, so name and argc are
             * the whole identity of the native being replaced. */
            if (JAI_UNLIKELY(argc == 0 && *ip == OP_GET_ITER) &&
                IS_LIST(receiver) &&
                AS_STRING(constants[nameIdx]) == vm.strEnumerate &&
                jaiLazyEnumerateOn()) {
                SAVE_STATE();
                ObjIter *it = jaiIterNewListEnum(AS_LIST(receiver));
                LOAD_STACK_ONLY();
                stackTop[-1] = OBJ_VAL(it);
                ip += 1;                 /* the OP_GET_ITER this stood in for */
                VM_NEXT();
            }
            /* Same idea for `xs.push(v)`. The cached value is the ObjNative
             * itself, not a bound wrapper: the receiver is already sitting in
             * the callee slot, which is exactly where a built-in method wants
             * its args[0], so the call needs no intermediate object at all. */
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
                    /* The result is right here, so a builtin needs none of the
                     * frame machinery an instance method does -- but it does
                     * need the same WINDOW. Recorded only at the fill, this was
                     * a single observation, which roadmap §6 records as an open
                     * bug: `d.get(k)` over a dict holding two kinds predicted
                     * whichever key came first, and every later call deopted. */
                    if (JAI_UNLIKELY(ic->obsBudget != 0)) {
                        ic->obsBudget--;
                        recordInvokeResult(ic, (unsigned)w, result);
                    }
                    /* A built-in method pushes no frame: `xs.push(v)` in a hot
                     * loop reaches here, and LOAD_STATE's constant-pool chase
                     * was the largest thing left in it. */
                    LOAD_STACK_ONLY();
                    VM_NEXT();
                }
            }
        }

        SAVE_STATE();
        ObjString *name = AS_STRING(constants[nameIdx]);

        /* `Shape.Circle(2.0)`: a variant with a payload is not a value, it is
         * a constructor, and this is the only place the arguments and the
         * variant name are both in hand. Zero-arity variants are values and
         * `enumMember` already produced one. */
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
                DROP(argc + 1);            /* the arguments and the enum */
                PUSH(OBJ_VAL(built));
                VM_NEXT();
            }
        }

        Value method, slotZero;
        bool isMethod;
        if (!resolveInvokeTarget(receiver, name, &method, &slotZero, &isMethod)) {
            /* The lookup may already have raised something more precise than
             * "no such method" — E0802 for a module member that exists but is
             * private. Overwriting it would send the reader hunting a typo. */
            if (vm.hasException) goto vmThrow;
            THROW(vm.cAttributeError, "'%s' object has no method '%s'",
                  jaiTypeNameStatic(receiver), name->chars);
        }
        vm.stackTop[-argc - 1] = slotZero;

        if (IS_INSTANCE(receiver)) {
            vm.icMisses++;
            InlineCache *ic = cacheAt(frameChunk(frame), cacheIdx);
            ObjClass *klass = AS_INSTANCE(receiver)->klass;
            /* Only a real method is cacheable: a callable field is per
             * instance, not per shape. A non-public one is cached with the
             * payload set, which tells the fast path above to re-run the
             * visibility test it cannot cache. */
            MethodInfo restricted;
            if (ic != NULL && klass != NULL && AS_OBJ(slotZero) == AS_OBJ(receiver) &&
                ic->state != IC_MEGA) {
                /* Inside the guard, not above it: a site that has gone
                 * megamorphic reaches here on every call and has nothing to
                 * fill, so the walk was pure cost exactly where calls are
                 * dearest. */
                uint32_t recheck =
                    jaiClassRestrictedMethod(klass, name, &restricted) ? 1u : 0u;
                if (ic->count < JAI_IC_WAYS) {
                    /* The compiled tier can only take a way whose shape
                     * resolves to a class (emitInvokePic1), and nothing else
                     * records one for a class whose constructor ran compiled. */
                    jaiClassRememberShape(klass);
                    ic->shapeId[ic->count] = klass->shapeId;
                    ic->payload[ic->count] = recheck;
                    ic->cached[ic->count] = method;
                    ic->resultKind[ic->count] = JAI_FB_NONE;
                    ic->count++;
                    ic->state = (ic->count == 1) ? IC_MONO : IC_POLY;
                    /* The way this pass just filled is the way this call's
                     * result belongs to, and the interpreter is about to make
                     * that call: arm it here rather than waiting for the next
                     * hit, so a site called exactly once is still recorded. */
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
            /* jaiBuiltinMethod hands back a bound native whose receiver is the
             * one we passed; cache the native and drop the wrapper. Anything
             * shaped differently (a module member, a __format__ on a value the
             * tag does not cover) simply is not cached. */
            vm.icMisses++;
            InlineCache *ic = cacheAt(frameChunk(frame), cacheIdx);
            if (ic != NULL && ic->state != IC_MEGA) {
                if (ic->count < JAI_IC_WAYS) {
                    ic->shapeId[ic->count] = builtinTag;
                    ic->payload[ic->count] = 0;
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
        /* Only reached on the way that just filled the cache -- once per site
         * and receiver type, never on the path a loop repeats.
         *
         * A bound native pushed no frame, so its result is on the stack now. An
         * instance method usually did push one, and then the record is already
         * armed and OP_RETURN will make it; CALL_DONE says otherwise and this
         * is the only place that can tell. */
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

        ObjClass *start = NULL;
        if (IS_INSTANCE(receiver)) start = AS_INSTANCE(receiver)->klass;
        else if (IS_CLASS(receiver)) start = AS_CLASS(receiver);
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
        /* Slot 0 is the receiver here whatever the parent's method turns out
         * to be, so `super.f()` reaches a native parent method with `self`. */
        if (invokeMethodOnStack(method, argc) == CALL_ERROR) goto vmThrow;
        LOAD_STATE();
        VM_NEXT();
    }

    VM_CASE(OP_TAIL_CALL): {
        int argc = READ_BYTE();
        SAVE_STATE();
        Value callee = stackTop[-argc - 1];
        ObjFunction *fn = frame->closure->fn;

        /* Reuse the window only for the straightforward shape; anything with
         * defaults, a variadic tail, or a non-closure callee goes through the
         * ordinary path, which is correct if less frugal.
         *
         * `@trace` callers also take the slow path: reusing this frame would
         * skip OP_RETURN's jaiTraceLeave, and leaving before the tail callee
         * runs would drop the session while `return trace.is_replay()` still
         * needs it. */
        if (IS_CLOSURE(callee) && AS_CLOSURE(callee)->fn->defaultCount == 0 &&
            !(AS_CLOSURE(callee)->fn->flags & (FN_VARIADIC | FN_KWREST)) &&
            AS_CLOSURE(callee)->fn->arity == argc &&
            !(fn->flags & FN_INIT) &&
            !(fn->flags & FN_TRACE)) {
            ObjClosure *target = AS_CLOSURE(callee);

            /* A tail call reuses this frame instead of going through
             * callClosure, so without this the compiled tier never saw the
             * callee at all -- not even to count it as hot. `sort` tail-calls
             * `merge`, which is the whole of that benchmark's inner loop, and
             * it was invisible. The compiled form finishes the call outright,
             * and finishing a tail call is returning from this frame. */
            ObjFunction *tfn = target->fn;
            Value *tailBase = vm.stackTop - argc - 1;
            if (tfn->jitFunc != NULL) {
                JaiJitOutcome outcome = jaiJitEnterFunc(target, tailBase);
                if (outcome == JAI_JIT_ERROR) goto vmThrow;
                if (outcome == JAI_JIT_DEOPT) {
                    /* Push a real frame rather than reusing this one: the
                     * callee is resuming part-way through its own body. The
                     * OP_RETURN the compiler puts after a tail call then
                     * returns its result, which is what a tail call means. */
                    if (!bindCallArgs(target, argc, tailBase)) goto vmThrow;
                    if (!pushFrame(target, tailBase)) goto vmThrow;
                    if (!jaiJitApplyDeopt(target, tailBase)) goto vmThrow;
                    LOAD_STATE();
                    VM_NEXT();
                }
                if (outcome == JAI_JIT_DONE) {
                    retval = tailBase[0];
                    stackTop = vm.stackTop;   /* opReturn saves this back */
                    goto opReturn;
                }
            } else if (tfn->entryCount < jaiJitThreshold(tfn)) {
                tfn->entryCount++;
            } else if (!tfn->jitRefused && jaiJitEnabled()) {
                /* Same three-way answer the jitFunc branch above already
                 * handles: on the call that compiles it, the body may run and
                 * then deoptimise, and reusing this frame for the tail call
                 * would re-run the callee from the top. */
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
        /* An initializer yields the object it initialised, whatever its body
         * returned; that is what makes `Point(1, 2)` an expression. A default
         * thunk borrows the same function record, so it is excluded. */
        if (((fn->flags & FN_INIT) || (fn->name != NULL && fn->name == vm.strInit)) &&
            vm.frameCount - 1 != sThunkFrame) {
            retval = frame->slots[0];
        }
        if (FRAME_HAS_DEFERS(frame)) (void)runFrameDefers(frame);
        if (vm.hasException) goto vmThrow;

        /* Record what this function returns, for a compiled caller that cannot
         * ask its compiled form because it has none yet. Costs the steady state
         * one already-hot load and a not-taken branch: entryCount saturates at
         * the compile threshold and never moves again. See
         * ObjFunction::obsReturnKind for why this is per callee, not per site. */
        if (JAI_UNLIKELY(fn->entryCount < jaiJitThreshold(fn))) {
            uint32_t shape = 0;
            if (IS_INSTANCE(retval) && AS_INSTANCE(retval)->klass != NULL) {
                shape = AS_INSTANCE(retval)->klass->shapeId;
                /* A shape is only usable by the tier if the shape->class table
                 * can answer it, and until now the only thing that filled that
                 * table was a function COMPILING with an instance return -- so
                 * a callee that has not compiled recorded a shape nothing could
                 * resolve, which is exactly the callee this record is for. */
                jaiClassRememberShape(AS_INSTANCE(retval)->klass);
            }
            /* A null says nothing about the shape, and must not be allowed
             * to answer for one: the old rule zeroed the shape the moment a
             * nullable-instance function returned its null, so the very case
             * the nullable band exists to record arrived with no class and was
             * refused anyway. The first NON-null return sets it; later ones
             * confirm it or zero it, and that zero stays sticky because
             * `firstReal` can never come back true afterwards. */
            if (!IS_NULL(retval)) {
                uint8_t prevfb = fn->obsReturnKind;
                bool firstReal = prevfb == JAI_FB_NONE || prevfb == JAI_FB_NULL;
                if (firstReal) fn->obsReturnShape = shape;
                else if (fn->obsReturnShape != shape) fn->obsReturnShape = 0;
            }
            fn->obsReturnKind = jaiFeedbackMerge(fn->obsReturnKind,
                                                 jaiFeedbackKind(retval));
        }

        /* And the same question asked per SITE: whichever OP_INVOKE armed
         * itself for this frame gets what that frame returned. The two are not
         * redundant -- a caller that has pinned nothing about its receiver
         * cannot name the callee, so it has no obsReturnKind to read.
         *
         * Two tests, not one. The depth says the return belongs to the frame
         * the arming was for; the resume address says it belongs to the SITE it
         * was for, which is what an intervening unwind and a re-entry at the
         * same depth would otherwise get wrong. Costs the steady state one load
         * and a not-taken branch: every site freezes after JAI_IC_OBS_BUDGET
         * invokes and nothing arms again. */
        if (JAI_UNLIKELY(sResultSite.ic != NULL) &&
            sResultSite.depth == vm.frameCount && vm.frameCount >= 2 &&
            vm.frames[vm.frameCount - 2].ip == sResultSite.resumeIp) {
            recordInvokeResult(sResultSite.ic, sResultSite.way, retval);
            sResultSite.ic = NULL;
        }

        closeUpvalues(frame->base);
        vm.handlers.count = frame->handlerBase;
        vm.defers.count = frame->deferBase;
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
        ObjClosure *closure = jaiClosureNew(fn);
        LOAD_STATE();
        /* Read the upvalue descriptors before pushing: the closure is only
         * reachable from this local until then. */
        jaiGCPushRoot(OBJ_VAL(closure));
        for (int i = 0; i < closure->upvalueCount; i++) {
            uint8_t how = READ_BYTE();
            uint16_t index = READ_U16();
            bool isLocal = (how & 1u) != 0;
            if ((how & 2u) != 0) {
                /* By value (spec §6's `let`): the closure gets the value the
                 * binding holds now, so a loop that builds one closure per
                 * iteration keeps one value per iteration. */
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
