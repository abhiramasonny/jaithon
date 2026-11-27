    /* --- control flow (spec §3.4) --- */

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

    /* <cmp>; JUMP_IF_FALSE fused (spec §3.3). The bool never reaches the stack,
     * and with it goes JUMP_IF_FALSE's REQUIRE_BOOL: every producer this pass
     * accepts is bool by construction, which is the same fact `pushesBool` in
     * optimize.c already relies on to fold OP_NOT into a jump. Only int/int is
     * inlined; float and everything else take the identical slow path the
     * unfused pair would have, so NaN and __lt__ behave exactly as before. */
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

    /* GET_LOCAL S; CONST K; JUMP_IF_CMP_FALSE cmp fused (spec §3.3): a loop
     * guard or a recursion base case in one instruction. Neither operand is
     * ever pushed, so unlike JUMP_IF_CMP_FALSE there is no stack to unwind on
     * either path — but both are still rooted while the slow path runs, the
     * local by the frame it lives in and the constant by the chunk. */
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

    /* FOR_ITER J; BIND S fused (spec §3.3): `for x in xs` in one instruction.
     * The produced item goes straight to its slot instead of being pushed and
     * popped back off. */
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
            DROP(1);            /* exhausted: the iterator goes with the loop */
            ip += offset;
            VM_NEXT();
        }
        /* `slots` is reloaded above: jaiIterNext can re-enter the VM through a
         * user __next__ and grow the value stack, moving every frame window. */
        slots[slot] = item;
        VM_NEXT();
    }

    /* FOR_ITER J; UNPACK 2 255; BIND A; BIND B fused (spec §3.3):
     * `for (a, b) in …` in one instruction and, on a dict, with no pair object
     * built at all. See OP_FOR_ITER_PAIR in chunk.h for what that is worth. */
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
            DROP(1);            /* exhausted: the iterator goes with the loop */
            ip += offset;
            VM_NEXT();
        }
        if (!pairSplit(item, &a, &b)) {
            SAVE_STATE();
            (void)pairSplitFail(item);
            goto vmThrow;
        }
        /* `slots` is reloaded above: jaiIterNext can re-enter the VM through a
         * user __next__ and grow the value stack, moving every frame window. */
        slots[slotA] = a;
        slots[slotB] = b;
        VM_NEXT();
    }

    /* `for x in a..b`, opened (spec §3.4). Where BUILD_RANGE; GET_ITER built an
     * ObjRange and an ObjIter per loop ENTRY, this writes the loop's whole
     * state into two int frame slots and allocates nothing at all.
     *
     * `end` is one past the last value, computed WRAPPING, so the counter test
     * downstream is `!=` rather than `<` and `a..=INT64_MAX` still terminates:
     * the counter wraps to INT64_MIN and meets it there. See OP_ITER_RANGE in
     * chunk.h for the single range where that disagrees with ObjIter's
     * saturating limit, and why it does not matter. */
    VM_CASE(OP_ITER_RANGE): {
        bool     inclusive = READ_BYTE() != 0;
        uint16_t curSlot   = READ_U16();
        uint16_t endSlot   = READ_U16();
        Value stopValue = PEEK(0), startValue = PEEK(1);
        /* The same check, and the same wording, OP_BUILD_RANGE makes: this is a
         * fast path for one loop shape, never a second set of rules. */
        if (!IS_INT(startValue) || !IS_INT(stopValue)) {
            THROW(vm.cTypeError, "range bounds must be int, not '%s' and '%s'",
                  jaiTypeNameStatic(startValue), jaiTypeNameStatic(stopValue));
        }
        int64_t start = AS_INT(startValue), stop = AS_INT(stopValue);
        int64_t end = stop < start
                          ? start          /* empty: end where it begins */
                          : (inclusive
                                 ? (int64_t)((uint64_t)stop + 1u)
                                 : stop);
        DROP(2);
        slots[curSlot] = INT_VAL(start);
        slots[endSlot] = INT_VAL(end);
        VM_NEXT();
    }

    /* One step of that loop (spec §3.4). Both slots were written by the
     * OP_ITER_RANGE above and by this instruction and by nothing else — the
     * emitter hands out fresh temporaries for them — so the payloads are read
     * without re-testing a tag the loop itself is the only writer of. */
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

    /* An f-string, whole (spec §3.6). The parts are on the stack in order and
     * the result replaces them.
     *
     * The lowering this replaces was, per hole, a global lookup of `str`, a
     * native call and an OP_CONCAT: two heap strings, two hashes and two
     * intern probes to interpolate one integer. jaiValueFormat measures the
     * parts and allocates once.
     *
     * The cache answers one question — is `str` still the builtin? — and is
     * keyed on the globals table's KEY version, which moves when a name is
     * added or removed and not when one is merely assigned to. That is exactly
     * the fact being memoised, so a module-scope loop that writes globals no
     * longer throws this cache away on every iteration. */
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
                /* A chunk whose function has no module of its own runs against
                 * the caller's (pushFrame), so one cache slot can be reached
                 * with two ObjModule*. keyVersion is small and dense, so pin
                 * the module too -- no deref, so no rooting question. */
                ic->payload[1] = (uint32_t)((uintptr_t)module >> 4);
                ic->payload[0] = builtin ? 1u : 0u;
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
        /* Both halves of the safepoint are almost always "nothing to do", so
         * only the taken case pays for writing the frame state back: the
         * common back edge is one predictable branch, not a
         * SAVE_STATE/call/LOAD_STATE round trip. */
        {
            const ObjFunction *lf = frame->closure->fn;
            if (JAI_UNLIKELY(jaiInterrupted || jaiGCWanted() ||
                             lf->osrHot)) {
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

    /* `for … in X.items()`. On a dict, iterate the table directly instead of
     * building the whole list of pairs first: jaiDictItems allocates an
     * N-element list of N fresh 2-tuples per call and keeps all N alive at
     * once, so every collection during the loop marks the lot. The lazy form
     * keeps one tuple alive at a time. Measured on tests/bench/dict_iter:
     * peak RSS 37.1 MB -> 30.3 MB, instructions -22%.
     *
     * Anything else is LEFT ALONE and the ordinary `INVOKE items; GET_ITER`
     * that follows handles it, so a user class defining `items()` still has its
     * own method called. Invoking that method from here instead was the first
     * attempt and --gc-stress rejected it: a Jaithon call needs the frame
     * machinery an opcode body does not have. */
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
            DROP(1);            /* exhausted: the iterator goes with the loop */
            ip += offset;
            VM_NEXT();
        }
        PUSH(item);
        VM_NEXT();
    }
