    /* --- modules and misc (spec §3.10) --- */

    VM_CASE(OP_IMPORT): {
        ObjString *path = AS_STRING(READ_CONST());
        SAVE_STATE();
        char dirBuffer[JAI_MAX_PATH];
        const char *fromDir = NULL;
        if (frame->module != NULL && frame->module->path != NULL &&
            frame->module->path->length > 0) {
            jaiPathDirname(dirBuffer, sizeof dirBuffer,
                           frame->module->path->chars);
            fromDir = dirBuffer;
        }
        ObjModule *imported = jaiImportModule(path->chars, fromDir);
        if (imported == NULL) {
            if (!vm.hasException) {
                (void)jaiThrow(vm.cImportError, "cannot import module '%s'",
                               path->chars);
            }
            goto vmThrow;
        }
        LOAD_STATE();
        PUSH(OBJ_VAL(imported));
        VM_NEXT();
    }

    VM_CASE(OP_IMPORT_FROM): {
        ObjString *name = AS_STRING(READ_CONST());
        SAVE_STATE();
        Value moduleValue = PEEK(0);
        if (!IS_MODULE(moduleValue)) {
            THROW(vm.cImportError, "'from' import expected a module, not '%s'",
                  jaiTypeNameStatic(moduleValue));
        }
        ObjModule *module = AS_MODULE(moduleValue);
        Value member;
        bool hidden = false;
        if (!moduleMember(module, name, &member, &hidden)) {
            /* E0802: the name exists but is not part of the module's surface,
             * or it does not exist at all. */
            THROW(vm.cImportError, "'%s' is not exported by module '%s'",
                  name->chars, module->name != NULL ? module->name->chars : "?");
        }
        LOAD_STATE();
        PUSH(member);
        VM_NEXT();
    }

    VM_CASE(OP_EXPORT): {
        ObjString *name = AS_STRING(READ_CONST());
        SAVE_STATE();
        if (frame->module == NULL) {
            THROW(vm.cRuntimeError, "no module in scope to export '%s' from",
                  name->chars);
        }
        jaiGCPushRoot(OBJ_VAL(frame->module));
        (void)jaiTableSetInterned(&frame->module->exports, name, BOOL_VAL(true));
        jaiGCPopRoot();
        LOAD_STATE();
        VM_NEXT();
    }

    VM_CASE(OP_ASSERT_FAIL): {
        Value message = READ_CONST();
        SAVE_STATE();
        const char *text = "assertion failed";
        if (IS_STRING(message)) {
            text = AS_CSTRING(message);
        } else if (stackTop > slots && IS_STRING(PEEK(0))) {
            text = AS_CSTRING(PEEK(0));
        }
        THROW(vm.cAssertionError, "%s", text);
    }

    VM_CASE(OP_TYPE_GUARD): {
        Value typeConstant = READ_CONST();
        Value subject = PEEK(0);
        if (!valueMatchesType(subject, typeConstant)) {
            /* An int arriving at a float boundary widens (spec §2.2), the same
             * as it would have where the checker could see it. Only the bare
             * `float` guard converts: `x is float` and `match` ask what a value
             * *is*, and an int is not a float, so valueMatchesType above is
             * left alone. */
            if (IS_INT(subject) && IS_STRING(typeConstant) &&
                AS_STRING(typeConstant)->length == 5 &&
                memcmp(AS_STRING(typeConstant)->chars, "float", 5) == 0) {
                stackTop[-1] = FLOAT_VAL((double)AS_INT(subject));
                VM_NEXT();
            }
            THROW(vm.cTypeError, "expected '%s' but got '%s'",
                  typeConstantName(typeConstant), jaiTypeNameStatic(subject));
        }
        VM_NEXT();
    }

    VM_CASE(OP_HALT):
        SAVE_STATE();
        while (vm.frameCount > baseFrameCount) {
            CallFrame *halting = &vm.frames[vm.frameCount - 1];
            closeUpvalues(halting->base);
            vm.stackTop = halting->base;
            vm.frameCount--;
        }
        vm.handlers.count = 0;
        vm.defers.count = 0;
        *vm.stackTop++ = NULL_VAL;
        return JAI_RUN_OK;
