    /* --- data structures (spec §3.6) --- */

    VM_CASE(OP_BUILD_LIST): {
        int count = READ_U16();
        SAVE_STATE();
        ObjList *list = jaiListNew(count);
        LOAD_STATE();
        for (int i = 0; i < count; i++) jaiListPut(list, i, stackTop[-count + i]);
        list->count = count;
        DROP(count);
        PUSH(OBJ_VAL(list));
        VM_NEXT();
    }

    VM_CASE(OP_BUILD_DICT): {
        int count = READ_U16();
        SAVE_STATE();
        ObjDict *dict = jaiDictNew();
        jaiGCPushRoot(OBJ_VAL(dict));
        for (int i = 0; i < count; i++) {
            Value key = vm.stackTop[-2 * count + 2 * i];
            Value value = vm.stackTop[-2 * count + 2 * i + 1];
            (void)jaiDictSet(dict, key, value);
            if (vm.hasException) { jaiGCPopRoot(); goto vmThrow; }
        }
        jaiGCPopRoot();
        LOAD_STATE();
        DROP(2 * count);
        PUSH(OBJ_VAL(dict));
        VM_NEXT();
    }

    VM_CASE(OP_BUILD_SET): {
        int count = READ_U16();
        SAVE_STATE();
        ObjSet *set = jaiSetNew();
        jaiGCPushRoot(OBJ_VAL(set));
        for (int i = 0; i < count; i++) {
            (void)jaiSetAdd(set, vm.stackTop[-count + i]);
            if (vm.hasException) { jaiGCPopRoot(); goto vmThrow; }
        }
        jaiGCPopRoot();
        LOAD_STATE();
        DROP(count);
        PUSH(OBJ_VAL(set));
        VM_NEXT();
    }

    VM_CASE(OP_BUILD_TUPLE): {
        int count = READ_U16();
        SAVE_STATE();
        ObjTuple *tuple = jaiTupleNew(vm.stackTop - count, count);
        LOAD_STATE();
        DROP(count);
        PUSH(OBJ_VAL(tuple));
        VM_NEXT();
    }

    VM_CASE(OP_BUILD_RANGE): {
        bool inclusive = READ_BYTE() != 0;
        Value stopValue = PEEK(0), startValue = PEEK(1);
        if (!IS_INT(startValue) || !IS_INT(stopValue)) {
            THROW(vm.cTypeError, "range bounds must be int, not '%s' and '%s'",
                  jaiTypeNameStatic(startValue), jaiTypeNameStatic(stopValue));
        }
        SAVE_STATE();
        ObjRange *range = jaiRangeNew(AS_INT(startValue), AS_INT(stopValue), 1,
                                      inclusive);
        LOAD_STATE();
        DROP(2);
        PUSH(OBJ_VAL(range));
        VM_NEXT();
    }

    VM_CASE(OP_LIST_APPEND): {
        int depth = READ_U16();
        /* The operand is the container's peek index outright (spec §3.6). */
        Value target = PEEK(depth);
        if (!IS_LIST(target)) {
            THROW(vm.cTypeError, "comprehension target is not a list");
        }
        SAVE_STATE();
        jaiListPush(AS_LIST(target), PEEK(0));
        if (vm.hasException) goto vmThrow;
        LOAD_STATE();
        DROP(1);
        VM_NEXT();
    }

    VM_CASE(OP_DICT_INSERT): {
        int depth = READ_U16();
        /* The operand is the container's peek index outright (spec §3.6). */
        Value target = PEEK(depth);
        if (!IS_DICT(target)) {
            THROW(vm.cTypeError, "comprehension target is not a dict");
        }
        SAVE_STATE();
        (void)jaiDictSet(AS_DICT(target), PEEK(1), PEEK(0));
        if (vm.hasException) goto vmThrow;
        LOAD_STATE();
        DROP(2);
        VM_NEXT();
    }

    VM_CASE(OP_SET_ADD): {
        int depth = READ_U16();
        /* The operand is the container's peek index outright (spec §3.6). */
        Value target = PEEK(depth);
        if (!IS_SET(target)) {
            THROW(vm.cTypeError, "comprehension target is not a set");
        }
        SAVE_STATE();
        (void)jaiSetAdd(AS_SET(target), PEEK(0));
        if (vm.hasException) goto vmThrow;
        LOAD_STATE();
        DROP(1);
        VM_NEXT();
    }

    VM_CASE(OP_GET_INDEX): {
        Value result;
        if (JAI_LIKELY(indexGetFast(stackTop[-2], stackTop[-1], &result))) {
            DROP(2);
            PUSH(result);
            VM_NEXT();
        }
        SAVE_STATE();
        if (!jaiIndexGet(stackTop[-2], stackTop[-1], &result)) goto vmThrow;
        LOAD_STATE();
        DROP(2);
        PUSH(result);
        VM_NEXT();
    }

    VM_CASE(OP_SET_INDEX): {
        SAVE_STATE();
        if (!indexSet(stackTop[-3], stackTop[-2], stackTop[-1])) goto vmThrow;
        LOAD_STATE();
        DROP(3);
        VM_NEXT_HINT(OP_LOOP);
    }

    VM_CASE(OP_GET_SLICE): {
        uint8_t flags = READ_BYTE();
        bool hasStart = (flags & 1) != 0;
        bool hasStop = (flags & 2) != 0;
        bool hasStep = (flags & 4) != 0;
        int operands = (hasStart ? 1 : 0) + (hasStop ? 1 : 0) + (hasStep ? 1 : 0);

        SAVE_STATE();
        Value *args = stackTop - operands;
        int at = 0;
        Value startValue = hasStart ? args[at++] : NULL_VAL;
        Value stopValue = hasStop ? args[at++] : NULL_VAL;
        Value stepValue = hasStep ? args[at++] : NULL_VAL;
        Value result;
        if (!jaiSliceGet(args[-1], startValue, stopValue, stepValue,
                         hasStart, hasStop, hasStep, &result)) {
            goto vmThrow;
        }
        LOAD_STATE();
        DROP(operands + 1);
        PUSH(result);
        VM_NEXT();
    }

    VM_CASE(OP_SET_SLICE): {
        uint8_t flags = READ_BYTE();
        bool hasStart = (flags & 1) != 0;
        bool hasStop = (flags & 2) != 0;
        bool hasStep = (flags & 4) != 0;
        int operands = (hasStart ? 1 : 0) + (hasStop ? 1 : 0) + (hasStep ? 1 : 0);

        SAVE_STATE();
        Value assigned = stackTop[-1];
        Value *args = stackTop - 1 - operands;
        Value container = args[-1];
        if (!IS_LIST(container)) {
            THROW(vm.cTypeError, "'%s' value does not support slice assignment",
                  jaiTypeNameStatic(container));
        }
        int at = 0;
        Value startValue = hasStart ? args[at++] : NULL_VAL;
        Value stopValue = hasStop ? args[at++] : NULL_VAL;
        Value stepValue = hasStep ? args[at++] : NULL_VAL;

        ObjList *list = AS_LIST(container);
        int64_t start, stop, step;
        if (!sliceBounds(startValue, stopValue, stepValue, hasStart, hasStop,
                         hasStep, list->count, &start, &stop, &step)) {
            goto vmThrow;
        }

        const Value *source = NULL;
        int sourceCount = 0;
        if (IS_LIST(assigned)) {
            source = jaiListBox(AS_LIST(assigned));
            sourceCount = AS_LIST(assigned)->count;
        } else if (IS_TUPLE(assigned)) {
            source = AS_TUPLE(assigned)->items;
            sourceCount = (int)AS_TUPLE(assigned)->count;
        } else {
            THROW(vm.cTypeError,
                  "slice assignment requires a list or tuple, not '%s'",
                  jaiTypeNameStatic(assigned));
        }

        /* Only same-length replacement: resizing through a slice would make
         * the surrounding indices silently wrong. */
        int64_t selected = 0;
        for (int64_t i = start; (step > 0) ? (i < stop) : (i > stop); i += step) {
            if (i < 0 || i >= list->count) break;
            selected++;
        }
        if (selected != sourceCount) {
            THROW(vm.cValueError,
                  "slice assignment needs %" PRId64 " values but %d were given",
                  selected, sourceCount);
        }
        int64_t written = 0;
        for (int64_t i = start; (step > 0) ? (i < stop) : (i > stop); i += step) {
            if (i < 0 || i >= list->count) break;
            jaiListPut(list, i, source[written++]);
        }
        if (written > 0) jaiListTouch(list);
        LOAD_STATE();
        DROP(operands + 2);
        VM_NEXT();
    }

    VM_CASE(OP_UNPACK): {
        int count = READ_BYTE();
        int restIndex = READ_BYTE();
        SAVE_STATE();
        Value source = stackTop[-1];

        const Value *items = NULL;
        int available = 0;
        if (IS_LIST(source)) {
            items = jaiListBox(AS_LIST(source));
            available = AS_LIST(source)->count;
        } else if (IS_TUPLE(source)) {
            items = AS_TUPLE(source)->items;
            available = (int)AS_TUPLE(source)->count;
        } else {
            THROW(vm.cTypeError, "cannot destructure a '%s' value",
                  jaiTypeNameStatic(source));
        }

        bool hasRest = (restIndex != 255);
        int fixed = hasRest ? count - 1 : count;
        if ((hasRest && available < fixed) || (!hasRest && available != count)) {
            THROW(vm.cValueError,
                  "cannot unpack %d value%s into %d target%s", available,
                  available == 1 ? "" : "s", count, count == 1 ? "" : "s");
        }

        Value unpacked[JAI_MAX_ARGS];
        if (count > JAI_MAX_ARGS) {
            THROW(vm.cRuntimeError, "too many destructuring targets");
        }
        int restCount = available - fixed;
        int read = 0;
        for (int i = 0; i < count; i++) {
            if (hasRest && i == restIndex) {
                ObjList *rest = jaiListNew(restCount);
                for (int j = 0; j < restCount; j++) jaiListPut(rest, j, items[read + j]);
                rest->count = restCount;
                read += restCount;
                unpacked[i] = OBJ_VAL(rest);
                /* jaiListNew can collect; re-read the (still rooted) source. */
                items = IS_LIST(source) ? jaiListBox(AS_LIST(source))
                                        : AS_TUPLE(source)->items;
            } else {
                unpacked[i] = items[read++];
            }
        }
        LOAD_STATE();
        DROP(1);
        /* Right to left, so the leftmost target is on top and a run of
         * SET_LOCAL/POP assigns in source order. */
        for (int i = count - 1; i >= 0; i--) PUSH(unpacked[i]);
        VM_NEXT();
    }
