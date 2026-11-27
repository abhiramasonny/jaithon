    /* --- exceptions and defer (spec §3.8) --- */

    VM_CASE(OP_THROW): {
        Value exception = POP();
        SAVE_STATE();
        if (IS_CLASS(exception)) {
            /* `throw SomeError` without a call: construct it here so handlers
             * always see an instance. */
            Value constructed;
            if (!jaiCallValue(exception, 0, NULL, &constructed)) goto vmThrow;
            exception = constructed;
        }
        (void)jaiThrowValue(exception);
        goto vmThrow;
    }

    VM_CASE(OP_RERAISE):
        SAVE_STATE();
        if (IS_NULL(vm.pendingException)) {
            THROW(vm.cRuntimeError, "no exception to re-raise");
        }
        (void)jaiThrowValue(vm.pendingException);
        goto vmThrow;

    VM_CASE(OP_PUSH_HANDLER): {
        int16_t offset = READ_I16();
        uint32_t typeConst = READ_U24();
        ExcHandler handler;
        handler.handlerOffset = (uint32_t)((ip + offset) - frameChunk(frame)->code);
        handler.typeConst = typeConst;
        handler.frameIndex = vm.frameCount - 1;
        handler.stackTop = stackTop;
        SAVE_STATE();
        JAI_VEC_PUSH(ExcHandler, &vm.handlers, handler);
        VM_NEXT();
    }

    VM_CASE(OP_POP_HANDLER):
        if (vm.handlers.count > frame->handlerBase) vm.handlers.count--;
        VM_NEXT();

    VM_CASE(OP_PUSH_FINALLY): {
        int16_t offset = READ_I16();
        ExcHandler handler;
        handler.handlerOffset = (uint32_t)((ip + offset) - frameChunk(frame)->code);
        handler.typeConst = JAI_HANDLER_FINALLY;
        handler.frameIndex = vm.frameCount - 1;
        handler.stackTop = stackTop;
        SAVE_STATE();
        JAI_VEC_PUSH(ExcHandler, &vm.handlers, handler);
        VM_NEXT();
    }

    VM_CASE(OP_END_FINALLY):
        /* Reached either by falling out of the try (nothing to do) or by the
         * unwinder, which recorded that the exception is still in flight. */
        if (sFinallyPending > 0) {
            sFinallyPending--;
            SAVE_STATE();
            (void)jaiThrowValue(vm.pendingException);
            goto vmThrow;
        }
        VM_NEXT();

    VM_CASE(OP_PUSH_DEFER): {
        Value deferred = READ_CONST();
        SAVE_STATE();
        if (IS_FUNCTION(deferred)) {
            ObjClosure *thunk = jaiClosureNew(AS_FUNCTION(deferred));
            /* emitDefer gave the thunk the enclosing function's upvalue count
             * and indices, so the whole array is shared rather than captured. */
            for (int i = 0; i < thunk->upvalueCount &&
                            i < frame->closure->upvalueCount; i++) {
                thunk->upvalues[i] = frame->closure->upvalues[i];
            }
            deferred = OBJ_VAL(thunk);
        } else if (!valueIsCallable(deferred)) {
            /* The constant is a placeholder; the closure was built by a
             * preceding OP_CLOSURE and is on the stack. */
            deferred = vm.stackTop > vm.stack ? vm.stackTop[-1] : NULL_VAL;
        }
        if (!valueIsCallable(deferred)) {
            THROW(vm.cTypeError, "defer requires a callable");
        }
        JAI_VEC_PUSH(Value, &vm.defers, deferred);
        LOAD_STATE();
        VM_NEXT();
    }

    VM_CASE(OP_RUN_DEFERS):
        SAVE_STATE();
        (void)runFrameDefers(frame);
        if (vm.hasException) goto vmThrow;
        LOAD_STATE();
        VM_NEXT();

    VM_CASE(OP_MATCH_EXC): {
        Value typeConstant = READ_CONST();
        PUSH(BOOL_VAL(valueMatchesType(vm.pendingException, typeConstant)));
        VM_NEXT();
    }

    VM_CASE(OP_GET_EXC):
        PUSH(vm.pendingException);
        VM_NEXT();
