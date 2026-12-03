// Opcode handlers for jumps, fused compare-and-branch, loops and iteration.

    VM_CASE(OP_JUMP): {
        int16_t offset = READ_I16();
        ip += offset;
        VM_NEXT();
    }

    VM_CASE(OP_JUMP_IF_FALSE): {
        int16_t offset = READ_I16();
        Value condition = POP();
        REQUIRE_BOOL(condition, "condition");
        if (!AS_BOOL(condition)) ip += offset;
        VM_NEXT_HINT(OP_INC_LOCAL);
    }

    VM_CASE(OP_JUMP_IF_TRUE): {
        int16_t offset = READ_I16();
        Value condition = POP();
        REQUIRE_BOOL(condition, "condition");
        if (AS_BOOL(condition)) ip += offset;
        VM_NEXT();
    }

    VM_CASE(OP_JUMP_IF_FALSE_KEEP): {
        int16_t offset = READ_I16();
        REQUIRE_BOOL(PEEK(0), "operand of 'and'");
        if (!AS_BOOL(PEEK(0))) ip += offset;
        VM_NEXT();
    }

    VM_CASE(OP_JUMP_IF_TRUE_KEEP): {
        int16_t offset = READ_I16();
        REQUIRE_BOOL(PEEK(0), "operand of 'or'");
        if (AS_BOOL(PEEK(0))) ip += offset;
        VM_NEXT();
    }

    VM_CASE(OP_JUMP_IF_NULL): {
        int16_t offset = READ_I16();
        if (IS_NULL(PEEK(0))) ip += offset;
        VM_NEXT();
    }

    VM_CASE(OP_JUMP_IF_CMP_FALSE): {
        uint8_t cmp = READ_BYTE();
        int16_t offset = READ_I16();
        Value a = stackTop[-2], b = stackTop[-1];

        if (JAI_LIKELY(IS_INT(a) && IS_INT(b))) {
            int64_t x = AS_INT(a), y = AS_INT(b);
            bool taken;
            switch (cmp) {
            case OP_EQ: taken = x == y; break;
            case OP_NE: taken = x != y; break;
            case OP_LT: taken = x <  y; break;
            case OP_LE: taken = x <= y; break;
            case OP_GT: taken = x >  y; break;
            case OP_GE: taken = x >= y; break;
            default:
                THROW(vm.cRuntimeError, "JUMP_IF_CMP_FALSE has opcode %u, "
                      "which is not a comparison", (unsigned)cmp);
            }
            stackTop -= 2;
            if (!taken) ip += offset;
            VM_NEXT();
        }

        if (cmp == OP_EQ || cmp == OP_NE) {
            bool fast;
            if (JAI_LIKELY(valuesEqualFast(a, b, &fast))) {
                stackTop -= 2;
                if (fast != (cmp == OP_EQ)) ip += offset;
                VM_NEXT();
            }
        }

        SAVE_STATE();
        bool condition;
        if (cmp == OP_EQ || cmp == OP_NE) {
            bool equal = jaiValuesEqual(a, b);
            if (vm.hasException) goto vmThrow;
            condition = equal == (cmp == OP_EQ);
        } else {
            Value result;
            if (!compareOp((OpCode)cmp, a, b, &result)) goto vmThrow;
            condition = AS_BOOL(result);
        }
        LOAD_STATE();
        stackTop -= 2;
        if (!condition) ip += offset;
        VM_NEXT();
    }

    VM_CASE(OP_JUMP_IF_CMP_LOCAL_K): {
        uint8_t cmp = READ_BYTE();
        Value a = slots[READ_U16()];
        Value b = constants[READ_U24()];
        int16_t offset = READ_I16();

        if (JAI_LIKELY(IS_INT(a) && IS_INT(b))) {
            int64_t x = AS_INT(a), y = AS_INT(b);
            bool taken;
            switch (cmp) {
            case OP_EQ: taken = x == y; break;
            case OP_NE: taken = x != y; break;
            case OP_LT: taken = x <  y; break;
            case OP_LE: taken = x <= y; break;
            case OP_GT: taken = x >  y; break;
            case OP_GE: taken = x >= y; break;
            default:
                THROW(vm.cRuntimeError, "JUMP_IF_CMP_LOCAL_K has opcode %u, "
                      "which is not a comparison", (unsigned)cmp);
            }
            if (!taken) ip += offset;
            VM_NEXT();
        }

        if (cmp == OP_EQ || cmp == OP_NE) {
            bool fast;
            if (JAI_LIKELY(valuesEqualFast(a, b, &fast))) {
                if (fast != (cmp == OP_EQ)) ip += offset;
                VM_NEXT();
            }
        }

        SAVE_STATE();
        bool condition;
        if (cmp == OP_EQ || cmp == OP_NE) {
            bool equal = jaiValuesEqual(a, b);
            if (vm.hasException) goto vmThrow;
            condition = equal == (cmp == OP_EQ);
        } else {
            Value result;
            if (!compareOp((OpCode)cmp, a, b, &result)) goto vmThrow;
            condition = AS_BOOL(result);
        }
        LOAD_STATE();
        if (!condition) ip += offset;
        VM_NEXT();
    }

    VM_CASE(OP_FOR_ITER_BIND): {
        int16_t offset = READ_I16();
        uint16_t slot = READ_U16();
        Value iterator = PEEK(0);
        if (!IS_ITER(iterator)) {
            THROW(vm.cTypeError, "for-loop expected an iterator, not '%s'",
                  jaiTypeNameStatic(iterator));
        }
        Value item;
        IterStep step = iterStepFast(AS_ITER(iterator), &item);
        if (JAI_LIKELY(step == ITER_STEP_VALUE)) {
            slots[slot] = item;
            VM_NEXT();
        }
        if (step == ITER_STEP_DONE) {
            DROP(1);
            ip += offset;
            VM_NEXT();
        }
        SAVE_STATE();
        bool advanced = jaiIterNext(AS_ITER(iterator), &item);
        if (!advanced && vm.hasException) goto vmThrow;
        LOAD_STATE();
        if (!advanced) {
            DROP(1);
            ip += offset;
            VM_NEXT();
        }
        slots[slot] = item;
        VM_NEXT();
    }

    VM_CASE(OP_FOR_ITER_PAIR): {
        int16_t  offset = READ_I16();
        uint16_t slotA  = READ_U16();
        uint16_t slotB  = READ_U16();
        Value iterator = PEEK(0);
        if (!IS_ITER(iterator)) {
            THROW(vm.cTypeError, "for-loop expected an iterator, not '%s'",
                  jaiTypeNameStatic(iterator));
        }
        Value a, b;
        PairStep step = iterStepPairFast(AS_ITER(iterator), &a, &b);
        if (JAI_LIKELY(step == PAIR_STEP_VALUE)) {
            slots[slotA] = a;
            slots[slotB] = b;
            VM_NEXT();
        }
        if (step == PAIR_STEP_DONE) {
            DROP(1);
            ip += offset;
            VM_NEXT();
        }
        if (step == PAIR_STEP_BAD) {
            SAVE_STATE();
            (void)pairSplitFail(a);
            goto vmThrow;
        }
        SAVE_STATE();
        Value item;
        bool advanced = jaiIterNext(AS_ITER(iterator), &item);
        if (!advanced && vm.hasException) goto vmThrow;
        LOAD_STATE();
        if (!advanced) {
            DROP(1);
            ip += offset;
            VM_NEXT();
        }
        if (!pairSplit(item, &a, &b)) {
            SAVE_STATE();
            (void)pairSplitFail(item);
            goto vmThrow;
        }
        slots[slotA] = a;
        slots[slotB] = b;
        VM_NEXT();
    }

    VM_CASE(OP_ITER_RANGE): {
        bool     inclusive = READ_BYTE() != 0;
        uint16_t curSlot   = READ_U16();
        uint16_t endSlot   = READ_U16();
        Value stopValue = PEEK(0), startValue = PEEK(1);
        if (!IS_INT(startValue) || !IS_INT(stopValue)) {
            THROW(vm.cTypeError, "range bounds must be int, not '%s' and '%s'",
                  jaiTypeNameStatic(startValue), jaiTypeNameStatic(stopValue));
        }
        int64_t start = AS_INT(startValue), stop = AS_INT(stopValue);
        int64_t end = stop < start
                          ? start
                          : (inclusive
                                 ? (int64_t)((uint64_t)stop + 1u)
                                 : stop);
        DROP(2);
        slots[curSlot] = INT_VAL(start);
        slots[endSlot] = INT_VAL(end);
        VM_NEXT();
    }

    VM_CASE(OP_FOR_RANGE_BIND): {
        int16_t  offset  = READ_I16();
        uint16_t slot    = READ_U16();
        uint16_t curSlot = READ_U16();
        uint16_t endSlot = READ_U16();
        int64_t cur = AS_INT(slots[curSlot]);
        if (cur == AS_INT(slots[endSlot])) {
            ip += offset;
            VM_NEXT();
        }
        slots[slot]    = INT_VAL(cur);
        slots[curSlot] = INT_VAL((int64_t)((uint64_t)cur + 1u));
        VM_NEXT();
    }

    VM_CASE(OP_FORMAT): {
        uint8_t  count    = READ_BYTE();
        uint32_t litmask  = READ_U24();
        uint32_t nameIdx  = READ_U24();
        uint16_t cacheIdx = READ_U16();

        ObjModule *module = frame->module;
        InlineCache *ic = cacheAt(frameChunk(frame), cacheIdx);
        bool builtin;
        if (JAI_LIKELY(ic != NULL && ic->state == IC_MONO && module != NULL &&
                       ic->shapeId[0] == module->globals.keyVersion &&
                       ic->payload[1] ==
                           (uint32_t)((uintptr_t)module >> 4))) {
            builtin = ic->payload[0] != 0;
        } else {
            ObjString *name = AS_STRING(constants[nameIdx]);
            Value shadow;
            builtin = module == NULL ||
                      !jaiTableGetInterned(&module->globals, name, &shadow);
            if (ic != NULL && module != NULL) {
                ic->state = IC_MONO;
                ic->count = 1;
                ic->shapeId[0] = module->globals.keyVersion;
                ic->payload[1] = (uint32_t)((uintptr_t)module >> 4);
                ic->payload[0] = builtin ? 1u : 0u;
                jaiGCBarrier(ic->cached[0]);
                ic->cached[0] = NULL_VAL;
            }
        }

        SAVE_STATE();
        if (JAI_UNLIKELY(!builtin) &&
            !formatViaUserStr(module, AS_STRING(constants[nameIdx]), count,
                              litmask)) {
            goto vmThrow;
        }
        ObjString *formatted = jaiValueFormat(vm.stackTop - count, count);
        if (formatted == NULL) goto vmThrow;
        LOAD_STATE();
        stackTop -= count;
        PUSH(OBJ_VAL(formatted));
        VM_NEXT_HINT(OP_BIND);
    }

    VM_CASE(OP_LOOP): {
        int16_t offset = READ_I16();
        ip += offset;
        {
            const ObjFunction *lf = frame->closure->fn;
            if (JAI_UNLIKELY(--jaiJitTickEdges <= 0 || jaiInterrupted ||
                             jaiGCWanted() || lf->osrHot)) {
                SAVE_STATE();
                if (!safepoint()) goto vmThrow;
                LOAD_STATE();
            }
        }
        VM_NEXT();
    }

    VM_CASE(OP_GET_ITER): {
        SAVE_STATE();
        Value iterator;
        if (!jaiGetIter(stackTop[-1], &iterator)) goto vmThrow;
        LOAD_STATE();
        stackTop[-1] = iterator;
        VM_NEXT();
    }

    VM_CASE(OP_GET_ITER_ITEMS): {
        int16_t offset = READ_I16();
        Value target = PEEK(0);
        if (IS_DICT(target)) {
            SAVE_STATE();
            ObjIter *it = jaiIterNew(ITER_DICT_ITEMS, target);
            if (it == NULL) goto vmThrow;
            LOAD_STATE();
            stackTop[-1] = OBJ_VAL(it);
            ip += offset;
        }
        VM_NEXT();
    }

    VM_CASE(OP_FOR_ITER): {
        int16_t offset = READ_I16();
        Value iterator = PEEK(0);
        if (!IS_ITER(iterator)) {
            THROW(vm.cTypeError, "for-loop expected an iterator, not '%s'",
                  jaiTypeNameStatic(iterator));
        }
        Value item;
        IterStep step = iterStepFast(AS_ITER(iterator), &item);
        if (JAI_LIKELY(step == ITER_STEP_VALUE)) {
            PUSH(item);
            VM_NEXT();
        }
        if (step == ITER_STEP_DONE) {
            DROP(1);
            ip += offset;
            VM_NEXT();
        }
        SAVE_STATE();
        bool advanced = jaiIterNext(AS_ITER(iterator), &item);
        if (!advanced && vm.hasException) goto vmThrow;
        LOAD_STATE();
        if (!advanced) {
            DROP(1);
            ip += offset;
            VM_NEXT();
        }
        PUSH(item);
        VM_NEXT();
    }
