    /* --- peephole-fused forms ---
     *
     * Each is exactly the sequence it replaced (spec §3.3), so the int case is
     * a fast path and never a restriction: the peephole reads bytecode and has
     * no types, so it fuses reads of an `any` local just as readily as of an
     * `int` one. Anything but two ints goes to the same helper the unfused
     * opcode would have called — a float compares, a str concatenates, a class
     * gets its dunder, and the diagnostic on a real mismatch is the one the
     * user would have seen at -O0. */

    VM_CASE(OP_ADD_BIND): {
        /* `ADD; BIND a` fused: the int path stores straight into the slot,
         * skipping the push-then-pop the pair performed. */
        uint16_t slot = READ_U16();
        if (JAI_LIKELY(IS_INT(stackTop[-1]) && IS_INT(stackTop[-2]))) {
            int64_t r;
            if (JAI_LIKELY(!__builtin_add_overflow(AS_INT(stackTop[-2]),
                                                   AS_INT(stackTop[-1]), &r))) {
                DROP(2);
                slots[slot] = INT_VAL(r);
                VM_NEXT();
            }
        }
        SAVE_STATE();
        Value sum;
        if (!arithmetic(OP_ADD, stackTop[-2], stackTop[-1], &sum)) goto vmThrow;
        LOAD_STATE();
        DROP(2);
        slots[slot] = sum;
        VM_NEXT();
    }

    VM_CASE(OP_SUB_BIND): {
        uint16_t slot = READ_U16();
        if (JAI_LIKELY(IS_INT(stackTop[-1]) && IS_INT(stackTop[-2]))) {
            int64_t r;
            if (JAI_LIKELY(!__builtin_sub_overflow(AS_INT(stackTop[-2]),
                                                   AS_INT(stackTop[-1]), &r))) {
                DROP(2);
                slots[slot] = INT_VAL(r);
                VM_NEXT();
            }
        }
        SAVE_STATE();
        Value out;
        if (!arithmetic(OP_SUB, stackTop[-2], stackTop[-1], &out)) goto vmThrow;
        LOAD_STATE();
        DROP(2);
        slots[slot] = out;
        VM_NEXT();
    }

    /* Stamp `list[T]` / `dict[K, V]` onto the container the literal just built,
     * so the mutation guards below have something to check. Peeks rather than
     * pops: the container is still the expression's value. */
    VM_CASE(OP_ELEM_KIND): {
        uint8_t packed = READ_BYTE();
        Value target = PEEK(0);
        if (IS_LIST(target)) {
            AS_LIST(target)->elemKind = (uint8_t)(packed & 0xFu);
            /* The literal is still empty here -- the stamp is emitted the
             * instant it is built -- which is the only moment the backing
             * array can change width for free. */
            jaiListSpecialise(AS_LIST(target), (uint8_t)(packed & 0xFu));
        } else if (IS_DICT(target)) {
            AS_DICT(target)->keyKind = (uint8_t)((packed >> 4) & 0xFu);
            AS_DICT(target)->valKind = (uint8_t)(packed & 0xFu);
        }
        /* Anything else: the annotation named a shape this does not model, and
         * an unstamped container is simply unguarded. */
        VM_NEXT();
    }

    VM_CASE(OP_MUL_BIND): {
        uint16_t slot = READ_U16();
        if (JAI_LIKELY(IS_INT(stackTop[-1]) && IS_INT(stackTop[-2]))) {
            int64_t r;
            if (JAI_LIKELY(!__builtin_mul_overflow(AS_INT(stackTop[-2]),
                                                   AS_INT(stackTop[-1]), &r))) {
                DROP(2);
                slots[slot] = INT_VAL(r);
                VM_NEXT();
            }
        }
        SAVE_STATE();
        Value out;
        if (!arithmetic(OP_MUL, stackTop[-2], stackTop[-1], &out)) goto vmThrow;
        LOAD_STATE();
        DROP(2);
        slots[slot] = out;
        VM_NEXT();
    }

    VM_CASE(OP_MOD_INT_CONST): {
        /* `<int k>; MOD` fused. The same floor-remainder rule as OP_MOD with an
         * immediate divisor; k is known non-zero at fusion time, so only
         * INT64_MIN % -1 has to reach the slow path. */
        int16_t imm = READ_I16();
        if (JAI_LIKELY(IS_INT(stackTop[-1]))) {
            int64_t y = (int64_t)imm, x = AS_INT(stackTop[-1]);
            if (JAI_LIKELY(!(x == INT64_MIN && y == -1))) {
                int64_t r = x % y;
                if (r != 0 && ((r < 0) != (y < 0))) r += y;
                stackTop[-1] = INT_VAL(r);
                VM_NEXT();
            }
        }
        SAVE_STATE();
        Value result;
        if (!arithmetic(OP_MOD, stackTop[-1], INT_VAL(imm), &result)) goto vmThrow;
        LOAD_STATE();
        stackTop[-1] = result;
        VM_NEXT();
    }

    VM_CASE(OP_ADD_INT_CONST): {
        uint16_t slot = READ_U16();
        int16_t imm = READ_I16();
        Value local = slots[slot];
        if (JAI_LIKELY(IS_INT(local))) {
            int64_t r;
            if (JAI_UNLIKELY(__builtin_add_overflow(AS_INT(local), (int64_t)imm, &r))) {
                THROW(vm.cOverflowError, "integer overflow in '+'; use '+%%' to wrap");
            }
            PUSH(INT_VAL(r));
            VM_NEXT();
        }
        SAVE_STATE();
        Value result;
        if (!arithmetic(OP_ADD, local, INT_VAL(imm), &result)) goto vmThrow;
        LOAD_STATE();
        PUSH(result);
        VM_NEXT();
    }

    VM_CASE(OP_SUB_INT_CONST): {
        uint16_t slot = READ_U16();
        int16_t imm = READ_I16();
        Value local = slots[slot];
        if (JAI_LIKELY(IS_INT(local))) {
            int64_t r;
            if (JAI_UNLIKELY(__builtin_sub_overflow(AS_INT(local),
                                                    (int64_t)imm, &r))) {
                THROW(vm.cOverflowError,
                      "integer overflow in '-'; use '-%%' to wrap");
            }
            PUSH(INT_VAL(r));
            VM_NEXT();
        }
        SAVE_STATE();
        Value result;
        if (!arithmetic(OP_SUB, local, INT_VAL(imm), &result)) goto vmThrow;
        LOAD_STATE();
        PUSH(result);
        VM_NEXT();
    }

    VM_CASE(OP_MUL_INT_CONST): {
        uint16_t slot = READ_U16();
        int16_t imm = READ_I16();
        Value local = slots[slot];
        if (JAI_LIKELY(IS_INT(local))) {
            int64_t r;
            if (JAI_UNLIKELY(__builtin_mul_overflow(AS_INT(local), (int64_t)imm, &r))) {
                THROW(vm.cOverflowError, "integer overflow in '*'; use '*%%' to wrap");
            }
            PUSH(INT_VAL(r));
            VM_NEXT();
        }
        SAVE_STATE();
        Value result;
        if (!arithmetic(OP_MUL, local, INT_VAL(imm), &result)) goto vmThrow;
        LOAD_STATE();
        PUSH(result);
        VM_NEXT();
    }

    VM_CASE(OP_INC_LOCAL): {
        uint16_t slot = READ_U16();
        int8_t imm = READ_I8();
        Value local = slots[slot];
        if (JAI_LIKELY(IS_INT(local))) {
            int64_t r;
            if (JAI_UNLIKELY(__builtin_add_overflow(AS_INT(local), (int64_t)imm, &r))) {
                THROW(vm.cOverflowError, "integer overflow in '+'; use '+%%' to wrap");
            }
            slots[slot] = INT_VAL(r);
            VM_NEXT_HINT(OP_LOOP);
        }
        SAVE_STATE();
        Value result;
        if (!arithmetic(OP_ADD, local, INT_VAL(imm), &result)) goto vmThrow;
        LOAD_STATE();
        /* `slots` is reloaded above: the generic path can call into Jaithon and
         * grow the value stack, which moves every frame's window. */
        slots[slot] = result;
        VM_NEXT();
    }

    VM_CASE(OP_CMP_LOCAL_CONST_LT): {
        uint16_t slot = READ_U16();
        int16_t imm = READ_I16();
        Value local = slots[slot];
        if (JAI_LIKELY(IS_INT(local))) {
            PUSH(BOOL_VAL(AS_INT(local) < (int64_t)imm));
            VM_NEXT();
        }
        SAVE_STATE();
        Value result;
        if (!compareOp(OP_LT, local, INT_VAL(imm), &result)) goto vmThrow;
        LOAD_STATE();
        PUSH(result);
        VM_NEXT();
    }

    VM_CASE(OP_GET_LOCAL2): {
        uint16_t a = READ_U16(), b = READ_U16();
        PUSH(slots[a]);
        PUSH(slots[b]);
        VM_NEXT();
    }

    VM_CASE(OP_ADD_LOCALS): {
        uint16_t a = READ_U16(), b = READ_U16();
        Value x = slots[a], y = slots[b];
        if (IS_INT(x) && IS_INT(y)) {
            int64_t r;
            if (JAI_UNLIKELY(__builtin_add_overflow(AS_INT(x), AS_INT(y), &r))) {
                THROW(vm.cOverflowError,
                      "integer overflow in '+'; use '+%%' to wrap");
            }
            PUSH(INT_VAL(r));
            VM_NEXT();
        }
        SAVE_STATE();
        Value result;
        if (!arithmetic(OP_ADD, x, y, &result)) goto vmThrow;
        LOAD_STATE();
        PUSH(result);
        VM_NEXT();
    }
