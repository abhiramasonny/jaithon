    /* --- constants and stack (spec §3.1) --- */

    VM_CASE(OP_NOP):
        VM_NEXT();

    VM_CASE(OP_CONST):
        PUSH(READ_CONST());
        VM_NEXT();

    VM_CASE(OP_NULL):
        PUSH(NULL_VAL);
        VM_NEXT();

    VM_CASE(OP_TRUE):
        PUSH(BOOL_VAL(true));
        VM_NEXT();

    VM_CASE(OP_FALSE):
        PUSH(BOOL_VAL(false));
        VM_NEXT();

    VM_CASE(OP_INT):
        PUSH(INT_VAL(READ_I16()));
        VM_NEXT();

    VM_CASE(OP_POP):
        DROP(1);
        VM_NEXT_HINT(OP_LOOP);

    VM_CASE(OP_POPN):
        DROP(READ_BYTE());
        VM_NEXT();

    VM_CASE(OP_DUP): {
        Value top = PEEK(0);
        PUSH(top);
        VM_NEXT();
    }

    VM_CASE(OP_DUP2): {
        Value a = PEEK(1), b = PEEK(0);
        PUSH(a);
        PUSH(b);
        VM_NEXT();
    }

    VM_CASE(OP_SWAP): {
        Value top = stackTop[-1];
        stackTop[-1] = stackTop[-2];
        stackTop[-2] = top;
        VM_NEXT();
    }

    VM_CASE(OP_SWAP_POP): {
        stackTop[-2] = stackTop[-1];
        stackTop--;
        VM_NEXT();
    }

    VM_CASE(OP_ROT3): {
        /* a b c -> c a b */
        Value c = stackTop[-1], b = stackTop[-2], a = stackTop[-3];
        stackTop[-3] = c;
        stackTop[-2] = a;
        stackTop[-1] = b;
        VM_NEXT();
    }

    /* --- variables (spec §3.2) --- */

    VM_CASE(OP_GET_LOCAL):
        PUSH(slots[READ_U16()]);
        VM_NEXT();

    VM_CASE(OP_SET_LOCAL): {
        uint16_t slot = READ_U16();
        slots[slot] = PEEK(0);
        VM_NEXT();
    }

    VM_CASE(OP_GET_UPVALUE): {
        uint8_t index = READ_BYTE();
        ObjUpvalue *upvalue = frame->closure->upvalues[index];
        PUSH(upvalue != NULL ? *upvalue->location : NULL_VAL);
        VM_NEXT();
    }

    VM_CASE(OP_SET_UPVALUE): {
        uint8_t index = READ_BYTE();
        ObjUpvalue *upvalue = frame->closure->upvalues[index];
        if (upvalue != NULL) *upvalue->location = PEEK(0);
        VM_NEXT();
    }

    /* Locals live in a slot window, not on the operand stack, so the scope
     * being closed is named by its lowest slot: everything at or above it
     * belongs to that scope. Emitted at each iteration boundary of a loop
     * whose body has a by-reference capture, so the next iteration's
     * OP_CLOSURE allocates a fresh cell (spec §5.2). No SAVE_STATE: closing
     * neither allocates nor throws, and it never reads vm.stackTop. */
    VM_CASE(OP_CLOSE_UPVALUE): {
        uint16_t slot = READ_U16();
        closeUpvalues(frame->slots + slot);
        VM_NEXT();
    }

    VM_CASE(OP_GET_GLOBAL): {
        uint32_t nameIdx = READ_U24();
        uint16_t cacheIdx = READ_U16();
        ObjModule *module = frame->module;
        InlineCache *ic = cacheAt(frameChunk(frame), cacheIdx);

        /* Validated by IDENTITY, not by a version.
         *
         * Global names are interned -- the globals table itself probes by
         * pointer (findEntryInterned) -- so the entry that holds this very
         * ObjString IS this name's binding, whatever has happened to the table
         * since the index was cached. That covers every way the index can go
         * stale at once, with no counter to keep in step:
         *   - a rehash moved things: the slot holds a different key, or none;
         *   - the name was deleted: the key is JAI_TOMBSTONE, VAL_OBJ carrying
         *     a NULL Obj*, which the old `!IS_NULL(entry->key)` test let
         *     through and then returned NULL_VAL instead of raising NameError;
         *   - the chunk is running against a module other than the one it was
         *     cached against (pushFrame falls back to the caller's module for
         *     a function that has none of its own).
         * And, the point of it: assigning to a global that already exists
         * changes JaiEntry::value and nothing else, so it can no longer miss. */
        Value nameVal = constants[nameIdx];
        if (ic != NULL && ic->state == IC_MONO && module != NULL) {
            int index = (int)ic->payload[0];
            if (index >= 0 && index < module->globals.capacity) {
                JaiEntry *entry = &module->globals.entries[index];
                if (IS_OBJ(entry->key) && AS_OBJ(entry->key) == AS_OBJ(nameVal)) {
                    vm.icHits++;
                    PUSH(entry->value);
                    VM_NEXT();
                }
            }
        }

        ObjString *name = AS_STRING(nameVal);
        if (module != NULL) {
            int index = jaiTableFindIndex(&module->globals, OBJ_VAL(name));
            if (index >= 0) {
                vm.icMisses++;
                if (ic != NULL) {
                    ic->state = IC_MONO;
                    ic->count = 1;
                    ic->shapeId[0] = 0;   /* unused: the key check validates */
                    ic->payload[0] = (uint32_t)index;
                    ic->cached[0] = NULL_VAL;
                }
                PUSH(module->globals.entries[index].value);
                VM_NEXT();
            }
        }
        Value value;
        if (vm.builtins != NULL && jaiModuleGet(vm.builtins, name, &value)) {
            PUSH(value);
            VM_NEXT();
        }
        THROW(vm.cNameError, "undefined name '%s'", name->chars);
    }

    VM_CASE(OP_SET_GLOBAL): {
        uint32_t nameIdx = READ_U24();
        (void)READ_U16();                 /* the cache is read-side only */
        ObjString *name = AS_STRING(constants[nameIdx]);
        ObjModule *module = frame->module;
        Value existing;
        if (module == NULL || !jaiModuleGet(module, name, &existing)) {
            THROW(vm.cNameError, "undefined name '%s'", name->chars);
        }
        SAVE_STATE();
        jaiModuleSet(module, name, PEEK(0));
        VM_NEXT();
    }

    VM_CASE(OP_DEF_GLOBAL): {
        ObjString *name = AS_STRING(READ_CONST());
        SAVE_STATE();
        if (frame->module == NULL) {
            THROW(vm.cRuntimeError, "no module in scope to define '%s' in",
                  name->chars);
        }
        jaiModuleSet(frame->module, name, PEEK(0));
        DROP(1);
        VM_NEXT();
    }

    VM_CASE(OP_GET_MODULE): {
        Value moduleRef = READ_CONST();
        ObjString *member = AS_STRING(READ_CONST());
        SAVE_STATE();

        ObjModule *module = NULL;
        if (IS_MODULE(moduleRef)) {
            module = AS_MODULE(moduleRef);
        } else if (IS_STRING(moduleRef)) {
            Value found;
            if (frame->module != NULL &&
                jaiModuleGet(frame->module, AS_STRING(moduleRef), &found) &&
                IS_MODULE(found)) {
                module = AS_MODULE(found);
            } else if (jaiTableGetInterned(&vm.modules, AS_STRING(moduleRef),
                                           &found) && IS_MODULE(found)) {
                module = AS_MODULE(found);
            }
        }
        if (module == NULL) {
            THROW(vm.cNameError, "unknown module in member access '%s'",
                  member->chars);
        }
        Value value;
        if (!getPropertyInto(OBJ_VAL(module), member, &value, true, NULL)) {
            goto vmThrow;
        }
        LOAD_STATE();
        PUSH(value);
        VM_NEXT();
    }
