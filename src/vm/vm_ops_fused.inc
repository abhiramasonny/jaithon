// Opcode handlers for fused superinstructions (arithmetic with bind, int-constant and local ops).

    VM_CASE(OP_ADD_BIND): {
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

    VM_CASE(OP_ELEM_KIND): {
        uint8_t packed = READ_BYTE();
        Value target = PEEK(0);
        if (IS_LIST(target)) {
            AS_LIST(target)->elemKind = (uint8_t)(packed & 0xFu);
            jaiListSpecialise(AS_LIST(target), (uint8_t)(packed & 0xFu));
        } else if (IS_DICT(target)) {
            AS_DICT(target)->keyKind = (uint8_t)((packed >> 4) & 0xFu);
            AS_DICT(target)->valKind = (uint8_t)(packed & 0xFu);
        }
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
