    /* --- arithmetic and logic (spec §3.3) --- */

    VM_CASE(OP_ADD): {
        if (IS_INT(stackTop[-1]) && IS_INT(stackTop[-2])) {
            int64_t r;
            if (JAI_UNLIKELY(__builtin_add_overflow(AS_INT(stackTop[-2]),
                                                    AS_INT(stackTop[-1]), &r))) {
                THROW(vm.cOverflowError,
                      "integer overflow in '+'; use '+%%' to wrap");
            }
            DROP(1);
            stackTop[-1] = INT_VAL(r);
            VM_NEXT();
        }
        if (IS_FLOAT(stackTop[-1]) && IS_FLOAT(stackTop[-2])) {
            double r = AS_FLOAT(stackTop[-2]) + AS_FLOAT(stackTop[-1]);
            DROP(1);
            stackTop[-1] = FLOAT_VAL(r);
            VM_NEXT();
        }
        if (IS_NUMBER(stackTop[-1]) && IS_NUMBER(stackTop[-2])) {
            double x = IS_INT(stackTop[-2]) ? (double)AS_INT(stackTop[-2])
                                            : AS_FLOAT(stackTop[-2]);
            double y = IS_INT(stackTop[-1]) ? (double)AS_INT(stackTop[-1])
                                            : AS_FLOAT(stackTop[-1]);
            DROP(1);
            stackTop[-1] = FLOAT_VAL(x + y);
            VM_NEXT();
        }
        BINARY(arithmetic, OP_ADD);
    }

    VM_CASE(OP_SUB): {
        if (IS_INT(stackTop[-1]) && IS_INT(stackTop[-2])) {
            int64_t r;
            if (JAI_UNLIKELY(__builtin_sub_overflow(AS_INT(stackTop[-2]),
                                                    AS_INT(stackTop[-1]), &r))) {
                THROW(vm.cOverflowError,
                      "integer overflow in '-'; use '-%%' to wrap");
            }
            DROP(1);
            stackTop[-1] = INT_VAL(r);
            VM_NEXT();
        }
        if (IS_FLOAT(stackTop[-1]) && IS_FLOAT(stackTop[-2])) {
            double r = AS_FLOAT(stackTop[-2]) - AS_FLOAT(stackTop[-1]);
            DROP(1);
            stackTop[-1] = FLOAT_VAL(r);
            VM_NEXT();
        }
        if (IS_NUMBER(stackTop[-1]) && IS_NUMBER(stackTop[-2])) {
            double x = IS_INT(stackTop[-2]) ? (double)AS_INT(stackTop[-2])
                                            : AS_FLOAT(stackTop[-2]);
            double y = IS_INT(stackTop[-1]) ? (double)AS_INT(stackTop[-1])
                                            : AS_FLOAT(stackTop[-1]);
            DROP(1);
            stackTop[-1] = FLOAT_VAL(x - y);
            VM_NEXT();
        }
        BINARY(arithmetic, OP_SUB);
    }

    VM_CASE(OP_MUL): {
        if (IS_INT(stackTop[-1]) && IS_INT(stackTop[-2])) {
            int64_t r;
            if (JAI_UNLIKELY(__builtin_mul_overflow(AS_INT(stackTop[-2]),
                                                    AS_INT(stackTop[-1]), &r))) {
                THROW(vm.cOverflowError,
                      "integer overflow in '*'; use '*%%' to wrap");
            }
            DROP(1);
            stackTop[-1] = INT_VAL(r);
            VM_NEXT();
        }
        if (IS_FLOAT(stackTop[-1]) && IS_FLOAT(stackTop[-2])) {
            double r = AS_FLOAT(stackTop[-2]) * AS_FLOAT(stackTop[-1]);
            DROP(1);
            stackTop[-1] = FLOAT_VAL(r);
            VM_NEXT();
        }
        if (IS_NUMBER(stackTop[-1]) && IS_NUMBER(stackTop[-2])) {
            double x = IS_INT(stackTop[-2]) ? (double)AS_INT(stackTop[-2])
                                            : AS_FLOAT(stackTop[-2]);
            double y = IS_INT(stackTop[-1]) ? (double)AS_INT(stackTop[-1])
                                            : AS_FLOAT(stackTop[-1]);
            DROP(1);
            stackTop[-1] = FLOAT_VAL(x * y);
            VM_NEXT();
        }
        BINARY(arithmetic, OP_MUL);
    }

    VM_CASE(OP_DIV): {
        /* int/int answers a float (spec §3.3); everything numeric is inlined
         * so float-heavy `any`-typed code skips the SAVE/LOAD round trip and
         * the dunder probe. Zero divisors take the slow path, which owns the
         * exact division-by-zero diagnostics. */
        if (JAI_LIKELY(IS_NUMBER(stackTop[-1]) && IS_NUMBER(stackTop[-2]))) {
            double y = IS_INT(stackTop[-1]) ? (double)AS_INT(stackTop[-1])
                                            : AS_FLOAT(stackTop[-1]);
            if (JAI_LIKELY(y != 0.0)) {
                double x = IS_INT(stackTop[-2]) ? (double)AS_INT(stackTop[-2])
                                                : AS_FLOAT(stackTop[-2]);
                DROP(1);
                stackTop[-1] = FLOAT_VAL(x / y);
                VM_NEXT();
            }
        }
        BINARY(arithmetic, OP_DIV);
    }
    VM_CASE(OP_FLOORDIV): {
        /* Integer floor division inlined with Python floor semantics (the
         * result takes the divisor's sign). Zero and INT64_MIN // -1 go slow:
         * one reports division-by-zero, the other integer overflow. */
        if (JAI_LIKELY(IS_INT(stackTop[-1]) && IS_INT(stackTop[-2]))) {
            int64_t y = AS_INT(stackTop[-1]), x = AS_INT(stackTop[-2]);
            if (JAI_LIKELY(y != 0 && !(x == INT64_MIN && y == -1))) {
                int64_t q = x / y, r = x % y;
                if (r != 0 && ((r < 0) != (y < 0))) q -= 1;
                DROP(1);
                stackTop[-1] = INT_VAL(q);
                VM_NEXT();
            }
        }
        BINARY(arithmetic, OP_FLOORDIV);
    }

    VM_CASE(OP_MOD): {
        /* Floor remainder, inlined for int %% int: it is 8.3% of loop_sum and
         * reaching it through `arithmetic` cost that benchmark 13% of its run.
         * y == 0 and INT64_MIN %% -1 (C UB) go the slow way, which reports the
         * division-by-zero and computes the 0. */
        if (JAI_LIKELY(IS_INT(stackTop[-1]) && IS_INT(stackTop[-2]))) {
            int64_t y = AS_INT(stackTop[-1]), x = AS_INT(stackTop[-2]);
            if (JAI_LIKELY(y != 0 && !(x == INT64_MIN && y == -1))) {
                int64_t r = x % y;
                if (r != 0 && ((r < 0) != (y < 0))) r += y;
                DROP(1);
                stackTop[-1] = INT_VAL(r);
                VM_NEXT();
            }
        }
        if (IS_NUMBER(stackTop[-1]) && IS_NUMBER(stackTop[-2]) &&
            (IS_FLOAT(stackTop[-1]) || IS_FLOAT(stackTop[-2]))) {
            /* Only when a float is involved: two ints either took the fast
             * path above or are the zero and INT64_MIN %% -1 cases the slow
             * path owns (the latter must stay an int 0, not a float -0.0). */
            double y = IS_INT(stackTop[-1]) ? (double)AS_INT(stackTop[-1])
                                            : AS_FLOAT(stackTop[-1]);
            if (y != 0.0) {
                double x = IS_INT(stackTop[-2]) ? (double)AS_INT(stackTop[-2])
                                                : AS_FLOAT(stackTop[-2]);
                double r = fmod(x, y);
                if (r != 0.0 && ((r < 0.0) != (y < 0.0))) r += y;
                DROP(1);
                stackTop[-1] = FLOAT_VAL(r);
                VM_NEXT();
            }
        }
        BINARY(arithmetic, OP_MOD);
    }

    VM_CASE(OP_POW):       BINARY(arithmetic, OP_POW);
    VM_CASE(OP_ADD_WRAP):  BINARY(arithmetic, OP_ADD_WRAP);
    VM_CASE(OP_SUB_WRAP):  BINARY(arithmetic, OP_SUB_WRAP);
    VM_CASE(OP_MUL_WRAP):  BINARY(arithmetic, OP_MUL_WRAP);
    VM_CASE(OP_CONCAT):    BINARY(arithmetic, OP_CONCAT);
    VM_CASE(OP_BAND):      BINARY(bitwise, OP_BAND);
    VM_CASE(OP_BOR):       BINARY(bitwise, OP_BOR);
    VM_CASE(OP_BXOR):      BINARY(bitwise, OP_BXOR);
    VM_CASE(OP_SHL):       BINARY(bitwise, OP_SHL);
    VM_CASE(OP_SHR):       BINARY(bitwise, OP_SHR);
    VM_CASE(OP_LT): CMP_FAST(<);  BINARY(compareOp, OP_LT);
    VM_CASE(OP_LE): CMP_FAST(<=); BINARY(compareOp, OP_LE);
    VM_CASE(OP_GT): CMP_FAST(>);  BINARY(compareOp, OP_GT);
    VM_CASE(OP_GE): CMP_FAST(>=); BINARY(compareOp, OP_GE);

    VM_CASE(OP_NEG): {
        if (IS_INT(stackTop[-1]) && AS_INT(stackTop[-1]) != INT64_MIN) {
            stackTop[-1] = INT_VAL(-AS_INT(stackTop[-1]));
            VM_NEXT();
        }
        if (IS_FLOAT(stackTop[-1])) {
            stackTop[-1] = FLOAT_VAL(-AS_FLOAT(stackTop[-1]));
            VM_NEXT();
        }
        SAVE_STATE();
        Value result;
        if (!unaryNegate(stackTop[-1], &result)) goto vmThrow;
        LOAD_STATE();
        stackTop[-1] = result;
        VM_NEXT();
    }

    VM_CASE(OP_POS):
        if (!IS_NUMBER(PEEK(0))) {
            THROW(vm.cTypeError, "unary '+' is not supported for '%s'",
                  jaiTypeNameStatic(PEEK(0)));
        }
        VM_NEXT();

    VM_CASE(OP_BNOT):
        if (!IS_INT(PEEK(0))) {
            THROW(vm.cTypeError, "'~' requires an int, not '%s'",
                  jaiTypeNameStatic(PEEK(0)));
        }
        stackTop[-1] = INT_VAL(~AS_INT(stackTop[-1]));
        VM_NEXT();

    VM_CASE(OP_EQ):
    VM_CASE(OP_NE): {
        bool wantEqual = (instStart[0] == OP_EQ);
        bool fast;
        if (JAI_LIKELY(valuesEqualFast(stackTop[-2], stackTop[-1], &fast))) {
            DROP(2);
            PUSH(BOOL_VAL(fast == wantEqual));
            VM_NEXT();
        }
        SAVE_STATE();
        bool equal = jaiValuesEqual(stackTop[-2], stackTop[-1]);
        if (vm.hasException) goto vmThrow;
        LOAD_STATE();
        DROP(2);
        PUSH(BOOL_VAL(equal == wantEqual));
        VM_NEXT();
    }

    VM_CASE(OP_IS): {
        bool same = valueIsTest(stackTop[-2], stackTop[-1]);
        DROP(2);
        PUSH(BOOL_VAL(same));
        VM_NEXT();
    }

    VM_CASE(OP_IS_NOT): {
        bool same = valueIsTest(stackTop[-2], stackTop[-1]);
        DROP(2);
        PUSH(BOOL_VAL(!same));
        VM_NEXT();
    }

    VM_CASE(OP_IN):
    VM_CASE(OP_NOT_IN): {
        bool wantIn = (instStart[0] == OP_IN);
        SAVE_STATE();
        bool contains = false;
        if (!jaiContainsOp(stackTop[-1], stackTop[-2], &contains)) goto vmThrow;
        LOAD_STATE();
        DROP(2);
        PUSH(BOOL_VAL(contains == wantIn));
        VM_NEXT();
    }

    VM_CASE(OP_NOT):
        REQUIRE_BOOL(PEEK(0), "operand of 'not'");
        stackTop[-1] = BOOL_VAL(!AS_BOOL(stackTop[-1]));
        VM_NEXT();

    /* The checker emits this only where it proved the value is an int, so the
     * float case is not a coercion but the harmless identity that keeps a
     * hand-written or optimised chunk from throwing. Above 2^53 the double
     * cannot hold the integer exactly and the low bits are lost, which is what
     * every language with this rule does and what spec §2.5 records. */
    VM_CASE(OP_TO_FLOAT):
        if (IS_INT(PEEK(0))) {
            stackTop[-1] = FLOAT_VAL((double)AS_INT(stackTop[-1]));
        } else if (!IS_FLOAT(PEEK(0))) {
            THROW(vm.cTypeError, "expected 'int' but got '%s'",
                  jaiTypeNameStatic(PEEK(0)));
        }
        VM_NEXT();
