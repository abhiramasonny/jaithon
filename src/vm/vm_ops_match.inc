    /* --- pattern matching (spec §3.9) --- */

    VM_CASE(OP_MATCH_CONST): {
        Value expected = READ_CONST();
        int16_t offset = READ_I16();
        SAVE_STATE();
        bool equal = jaiValuesEqual(PEEK(0), expected);
        if (vm.hasException) goto vmThrow;
        LOAD_STATE();
        if (!equal) ip += offset;
        VM_NEXT();
    }

    VM_CASE(OP_MATCH_CONST_POP): {
        Value expected = READ_CONST();
        int16_t offset = READ_I16();
        SAVE_STATE();
        bool equal = jaiValuesEqual(PEEK(0), expected);
        if (vm.hasException) goto vmThrow;
        LOAD_STATE();
        if (equal) {
            DROP(1);
        } else {
            ip += offset;
        }
        VM_NEXT();
    }

    VM_CASE(OP_MATCH_RANGE): {
        Value low = READ_CONST();
        Value high = READ_CONST();
        bool inclusive = READ_BYTE() != 0;
        int16_t offset = READ_I16();
        Value subject = PEEK(0);

        int cmpLow = 0, cmpHigh = 0;
        SAVE_STATE();
        bool ordered = jaiValueCompare(subject, low, &cmpLow) &&
                       jaiValueCompare(subject, high, &cmpHigh);
        if (vm.hasException) goto vmThrow;
        LOAD_STATE();
        bool inside = ordered && cmpLow >= 0 &&
                      (inclusive ? cmpHigh <= 0 : cmpHigh < 0);
        if (!inside) ip += offset;
        VM_NEXT();
    }

    VM_CASE(OP_MATCH_RANGE_POP): {
        Value low = READ_CONST();
        Value high = READ_CONST();
        bool inclusive = READ_BYTE() != 0;
        int16_t offset = READ_I16();
        Value subject = PEEK(0);

        int cmpLow = 0, cmpHigh = 0;
        SAVE_STATE();
        bool ordered = jaiValueCompare(subject, low, &cmpLow) &&
                       jaiValueCompare(subject, high, &cmpHigh);
        if (vm.hasException) goto vmThrow;
        LOAD_STATE();
        bool inside = ordered && cmpLow >= 0 &&
                      (inclusive ? cmpHigh <= 0 : cmpHigh < 0);
        if (inside) {
            DROP(1);
        } else {
            ip += offset;
        }
        VM_NEXT();
    }

    VM_CASE(OP_MATCH_TYPE): {
        Value typeConstant = READ_CONST();
        int16_t offset = READ_I16();
        if (!valueMatchesType(PEEK(0), typeConstant)) ip += offset;
        VM_NEXT();
    }

    VM_CASE(OP_MATCH_TYPE_POP): {
        Value typeConstant = READ_CONST();
        int16_t offset = READ_I16();
        if (valueMatchesType(PEEK(0), typeConstant)) {
            DROP(1);
        } else {
            ip += offset;
        }
        VM_NEXT();
    }

    VM_CASE(OP_MATCH_SEQ): {
        int count = READ_BYTE();
        bool hasRest = READ_BYTE() != 0;
        int16_t offset = READ_I16();
        Value subject = PEEK(0);

        int length = -1;
        if (IS_LIST(subject))       length = AS_LIST(subject)->count;
        else if (IS_TUPLE(subject)) length = (int)AS_TUPLE(subject)->count;

        bool matched = length >= 0 &&
                       (hasRest ? (length >= count) : (length == count));
        if (!matched) ip += offset;
        VM_NEXT();
    }

    VM_CASE(OP_MATCH_SEQ_POP): {
        int count = READ_BYTE();
        bool hasRest = READ_BYTE() != 0;
        int16_t offset = READ_I16();
        Value subject = PEEK(0);

        int length = -1;
        if (IS_LIST(subject))       length = AS_LIST(subject)->count;
        else if (IS_TUPLE(subject)) length = (int)AS_TUPLE(subject)->count;

        bool matched = length >= 0 &&
                       (hasRest ? (length >= count) : (length == count));
        if (matched) {
            DROP(1);
        } else {
            ip += offset;
        }
        VM_NEXT();
    }

    VM_CASE(OP_MATCH_FIELDS): {
        Value fieldNames = READ_CONST();
        int16_t offset = READ_I16();
        Value subject = PEEK(0);
        SAVE_STATE();

        const Value *names = NULL;
        int count = 0;
        if (IS_TUPLE(fieldNames)) {
            names = AS_TUPLE(fieldNames)->items;
            count = (int)AS_TUPLE(fieldNames)->count;
        } else if (IS_STRING(fieldNames)) {
            names = &fieldNames;
            count = 1;
        }
        if (!IS_INSTANCE(subject) || names == NULL) {
            ip += offset;
            VM_NEXT();
        }

        ObjInstance *instance = AS_INSTANCE(subject);
        Value extracted[JAI_MAX_ARGS];
        if (count > JAI_MAX_ARGS) {
            THROW(vm.cRuntimeError, "too many fields in a class pattern");
        }
        bool ok = true;
        for (int i = 0; i < count && ok; i++) {
            if (!IS_STRING(names[i])) { ok = false; break; }
            const FieldInfo *field = jaiClassFieldInfo(instance->klass,
                                                       AS_STRING(names[i]));
            if (field == NULL || field->slot >= instance->fieldCount) {
                ok = false;
                break;
            }
            extracted[i] = instance->fields[field->slot];
        }
        if (!ok) {
            ip += offset;
            VM_NEXT();
        }
        if (!ensureStack(count)) goto vmThrow;
        LOAD_STATE();
        for (int i = 0; i < count; i++) PUSH(extracted[i]);
        VM_NEXT();
    }

    VM_CASE(OP_BIND): {
        uint16_t slot = READ_U16();
        slots[slot] = POP();
        VM_NEXT();
    }
