    /* --- objects, classes, traits (spec §3.7) --- */

    VM_CASE(OP_CLASS): {
        Value spec = READ_CONST();
        SAVE_STATE();
        Obj *created = classSpecInstantiate(spec);
        if (created == NULL) goto vmThrow;
        LOAD_STATE();
        PUSH(OBJ_VAL(created));
        VM_NEXT();
    }

    VM_CASE(OP_INHERIT): {
        Value subValue = PEEK(0), superValue = PEEK(1);
        if (!IS_CLASS(superValue)) {
            THROW(vm.cTypeError, "a superclass must be a class, not '%s'",
                  jaiTypeNameStatic(superValue));
        }
        if (!IS_CLASS(subValue)) {
            THROW(vm.cTypeError, "INHERIT expected a class on top of the stack");
        }
        if (jaiClassIsSubclassOf(AS_CLASS(superValue), AS_CLASS(subValue))) {
            THROW(vm.cRuntimeError, "cyclic inheritance involving class '%s'",
                  AS_CLASS(subValue)->name != NULL
                      ? AS_CLASS(subValue)->name->chars : "?");
        }
        SAVE_STATE();
        jaiClassInherit(AS_CLASS(subValue), AS_CLASS(superValue));
        if (vm.hasException) goto vmThrow;
        LOAD_STATE();
        VM_NEXT();
    }

    VM_CASE(OP_IMPL_TRAIT): {
        Value traitRef = READ_CONST();
        SAVE_STATE();
        Value implementor = PEEK(0);
        if (!IS_CLASS(implementor) && !IS_TRAIT(implementor)) {
            THROW(vm.cTypeError,
                  "IMPL_TRAIT expected a class or trait on the stack");
        }
        ObjClass *klass = IS_CLASS(implementor) ? AS_CLASS(implementor) : NULL;

        ObjTrait *trait = NULL;
        if (IS_TRAIT(traitRef)) {
            trait = AS_TRAIT(traitRef);
        } else if (IS_STRING(traitRef)) {
            Value found;
            if ((frame->module != NULL &&
                 jaiModuleGet(frame->module, AS_STRING(traitRef), &found) &&
                 IS_TRAIT(found)) ||
                (vm.builtins != NULL &&
                 jaiModuleGet(vm.builtins, AS_STRING(traitRef), &found) &&
                 IS_TRAIT(found))) {
                trait = AS_TRAIT(found);
            }
        }
        if (trait == NULL) {
            THROW(vm.cTypeError, "unknown trait in `impl` for '%s'",
                  jaiTypeNameStatic(implementor));
        }

        if (klass == NULL) {
            /* `trait Sub: Super` — record the supertrait and inherit both its
             * requirements and its defaults, so a class implementing Sub is
             * checked against, and inherits, the whole chain. */
            ObjTrait *sub = AS_TRAIT(implementor);
            uint16_t oldSupers = sub->superCount;
            sub->supers = JAI_GROW_ARRAY(ObjTrait *, sub->supers, oldSupers,
                                         oldSupers + 1);
            sub->supers[oldSupers] = trait;
            sub->superCount = (uint16_t)(oldSupers + 1);

            int si = 0;
            Value skey, svalue, sexisting;
            while (jaiTableNext(&trait->required, &si, &skey, &svalue)) {
                if (!jaiTableGet(&sub->required, skey, &sexisting))
                    jaiTableSet(&sub->required, skey, svalue);
            }
            si = 0;
            while (jaiTableNext(&trait->defaults, &si, &skey, &svalue)) {
                if (!jaiTableGet(&sub->defaults, skey, &sexisting))
                    jaiTableSet(&sub->defaults, skey, svalue);
            }
            LOAD_STATE();
            VM_NEXT();
        }

        uint16_t oldCount = klass->traitCount;
        klass->traits = JAI_GROW_ARRAY(ObjTrait *, klass->traits, oldCount,
                                       oldCount + 1);
        klass->traits[oldCount] = trait;
        klass->traitCount = (uint16_t)(oldCount + 1);

        /* Copy the trait's default implementations in without overwriting
         * anything the class declares, so the two possible emission orders
         * (methods before or after the impl) both come out right. */
        int i = 0;
        Value key, value;
        while (jaiTableNext(&trait->defaults, &i, &key, &value)) {
            if (!IS_STRING(key)) continue;
            Value existing;
            if (jaiTableGetInterned(&klass->methods, AS_STRING(key), &existing)) {
                continue;
            }
            jaiClassAddMethod(klass, AS_STRING(key), value, VIS_PUBLIC, 0);
        }
        jaiClassRefreshDunders(klass);
        LOAD_STATE();
        VM_NEXT();
    }

    VM_CASE(OP_METHOD): {
        ObjString *name = AS_STRING(READ_CONST());
        uint8_t flags = READ_BYTE();
        uint8_t visByte = READ_BYTE();
        SAVE_STATE();
        Value method = PEEK(0);
        Value owner = PEEK(1);
        /* The flags byte is full of FunctionFlags, so visibility rides in a
         * byte of its own; a value from a corrupt chunk is read as private,
         * which can only ever deny an access. */
        Visibility vis = visByte <= (uint8_t)VIS_PUBLIC ? (Visibility)visByte
                                                        : VIS_PRIVATE;
        /* Record where the function was declared, for the visibility test:
         * "private to the declaring class" is a property of the code, and slot
         * 0 only reports it for a call that came through OP_INVOKE. */
        if (IS_CLASS(owner)) {
            ObjFunction *fn = IS_CLOSURE(method)    ? AS_CLOSURE(method)->fn
                              : IS_FUNCTION(method) ? AS_FUNCTION(method)
                                                    : NULL;
            if (fn != NULL) fn->owner = AS_CLASS(owner);
        }
        if (IS_CLASS(owner)) {
            jaiClassAddMethod(AS_CLASS(owner), name, method, vis, flags);
        } else if (IS_TRAIT(owner)) {
            /* A trait's only bodied methods are its defaults; the requirements
             * travelled in the spec constant. */
            jaiTableSet(&AS_TRAIT(owner)->defaults, OBJ_VAL(name), method);
        } else if (IS_ENUM(owner)) {
            jaiTableSet(&AS_ENUM(owner)->methods, OBJ_VAL(name), method);
            /* A member cache keyed on the old id can no longer be reached, so
             * anything memoised before this method existed is stale by
             * construction. Only runs while the enum is being defined. */
            AS_ENUM(owner)->shapeId = jaiFreshShapeId();
        } else {
            THROW(vm.cTypeError,
                  "METHOD expected a class, trait, or enum under the closure");
        }
        LOAD_STATE();
        DROP(1);
        VM_NEXT();
    }

    VM_CASE(OP_FIELD_DEF): {
        ObjString *name = AS_STRING(READ_CONST());
        uint8_t info = READ_BYTE();
        SAVE_STATE();
        Value classValue = PEEK(0);
        if (!IS_CLASS(classValue)) {
            THROW(vm.cTypeError, "FIELD_DEF expected a class on the stack");
        }
        if (!classDeclareField(AS_CLASS(classValue), name, info)) goto vmThrow;
        LOAD_STATE();
        VM_NEXT();
    }

    VM_CASE(OP_GET_FIELD): {
        uint32_t nameIdx = READ_U24();
        uint16_t cacheIdx = READ_U16();
        Value receiver = PEEK(0);

        if (IS_INSTANCE(receiver)) {
            ObjInstance *instance = AS_INSTANCE(receiver);
            InlineCache *ic = cacheAt(frameChunk(frame), cacheIdx);
            if (ic != NULL && instance->klass != NULL && ic->state != IC_EMPTY) {
                for (int w = 0; w < ic->count; w++) {
                    if (ic->shapeId[w] != instance->klass->shapeId) continue;
                    if (ic->payload[w] >= instance->fieldCount) break;
                    vm.icHits++;
                    stackTop[-1] = instance->fields[ic->payload[w]];
                    VM_NEXT();
                }
            }
            vm.icMisses++;
        }

        if (IS_ENUM(receiver)) {
            InlineCache *ic = cacheAt(frameChunk(frame), cacheIdx);
            if (ic != NULL && ic->state != IC_EMPTY) {
                ObjEnum *en = AS_ENUM(receiver);
                for (int w = 0; w < ic->count; w++) {
                    /* Shape ids are unique across classes and enums alike, so
                     * an instance way can never answer here by accident. */
                    if (ic->shapeId[w] != en->shapeId) continue;
                    vm.icHits++;
                    stackTop[-1] = ic->cached[w];
                    VM_NEXT();
                }
            }
            vm.icMisses++;
        }

        SAVE_STATE();
        ObjString *name = AS_STRING(constants[nameIdx]);
        Value result;
        if (!getPropertyInto(receiver, name, &result, true,
                             cacheAt(frameChunk(frame), cacheIdx))) {
            goto vmThrow;
        }
        LOAD_STATE();
        stackTop[-1] = result;
        VM_NEXT();
    }

    /* GET_LOCAL S; GET_FIELD K,C fused (spec §3.3). The receiver never reaches
     * the stack, which is the point: `self.x` is the single most frequent pair
     * the VM executes. It is still a GC root — a frame's slots are part of the
     * value stack — so the slow path below is as safe as OP_GET_FIELD's. */
    VM_CASE(OP_GET_FIELD_LOCAL): {
        uint16_t slot = READ_U16();
        uint32_t nameIdx = READ_U24();
        uint16_t cacheIdx = READ_U16();
        Value receiver = slots[slot];

        if (IS_INSTANCE(receiver)) {
            ObjInstance *instance = AS_INSTANCE(receiver);
            InlineCache *ic = cacheAt(frameChunk(frame), cacheIdx);
            if (ic != NULL && instance->klass != NULL && ic->state != IC_EMPTY) {
                for (int w = 0; w < ic->count; w++) {
                    if (ic->shapeId[w] != instance->klass->shapeId) continue;
                    if (ic->payload[w] >= instance->fieldCount) break;
                    vm.icHits++;
                    PUSH(instance->fields[ic->payload[w]]);
                    VM_NEXT();
                }
            }
            vm.icMisses++;
        }

        if (IS_ENUM(receiver)) {
            InlineCache *ic = cacheAt(frameChunk(frame), cacheIdx);
            if (ic != NULL && ic->state != IC_EMPTY) {
                ObjEnum *en = AS_ENUM(receiver);
                for (int w = 0; w < ic->count; w++) {
                    /* Shape ids are unique across classes and enums alike, so
                     * an instance way can never answer here by accident. */
                    if (ic->shapeId[w] != en->shapeId) continue;
                    vm.icHits++;
                    PUSH(ic->cached[w]);
                    VM_NEXT();
                }
            }
            vm.icMisses++;
        }

        SAVE_STATE();
        ObjString *name = AS_STRING(constants[nameIdx]);
        Value result;
        if (!getPropertyInto(receiver, name, &result, true,
                             cacheAt(frameChunk(frame), cacheIdx))) {
            goto vmThrow;
        }
        LOAD_STATE();
        PUSH(result);
        VM_NEXT();
    }

    VM_CASE(OP_SET_FIELD): {
        uint32_t nameIdx = READ_U24();
        uint16_t cacheIdx = READ_U16();
        Value receiver = PEEK(1);
        Value value = PEEK(0);

        if (IS_INSTANCE(receiver)) {
            ObjInstance *instance = AS_INSTANCE(receiver);
            InlineCache *ic = cacheAt(frameChunk(frame), cacheIdx);
            if (ic != NULL && instance->klass != NULL && ic->state != IC_EMPTY) {
                for (int w = 0; w < ic->count; w++) {
                    if (ic->shapeId[w] != instance->klass->shapeId) continue;
                    if (ic->payload[w] >= instance->fieldCount) break;
                    /* The kind guard has to be here too, not only in
                     * jaiSetProperty: once a site's cache is warm every later
                     * write takes this path and never reaches it. A field's
                     * slot is its index in klass->fields by construction
                     * (classDeclareField assigns slot = fieldCount as it
                     * appends), so this is one indexed load, not a lookup. */
                    if (ic->payload[w] < instance->klass->fieldCount) {
                        const FieldInfo *fi =
                            &instance->klass->fields[ic->payload[w]];
                        if (!jaiKindAccepts(fi->typeId, value)) {
                            SAVE_STATE();
                            (void)throwFieldKind(fi, value);
                            goto vmThrow;
                        }
                    }
                    vm.icHits++;
                    instance->fields[ic->payload[w]] = value;
                    DROP(2);
                    VM_NEXT();
                }
            }
            vm.icMisses++;
        }

        SAVE_STATE();
        ObjString *name = AS_STRING(constants[nameIdx]);
        if (!jaiSetProperty(receiver, name, value)) goto vmThrow;

        /* Cache only a plain field write: a setter has to keep running. */
        if (IS_INSTANCE(receiver)) {
            ObjInstance *instance = AS_INSTANCE(receiver);
            ObjClass *klass = instance->klass;
            Value setter;
            InlineCache *ic = cacheAt(frameChunk(frame), cacheIdx);
            const FieldInfo *field = jaiClassFieldInfo(klass, name);
            if (ic != NULL && field != NULL && klass != NULL &&
                !jaiTableGetInterned(&klass->setters, name, &setter) &&
                ic->state != IC_MEGA) {
                if (ic->count < JAI_IC_WAYS) {
                    ic->shapeId[ic->count] = klass->shapeId;
                    ic->payload[ic->count] = field->slot;
                    ic->cached[ic->count] = NULL_VAL;
                    ic->count++;
                    ic->state = (ic->count == 1) ? IC_MONO : IC_POLY;
                } else {
                    ic->state = IC_MEGA;
                }
            }
        }
        LOAD_STATE();
        DROP(2);
        VM_NEXT();
    }

    VM_CASE(OP_GET_SUPER): {
        ObjString *name = AS_STRING(READ_CONST());
        SAVE_STATE();
        Value receiver = PEEK(0);
        ObjClass *start = NULL;
        if (IS_INSTANCE(receiver)) start = AS_INSTANCE(receiver)->klass;
        else if (IS_CLASS(receiver)) start = AS_CLASS(receiver);
        if (start == NULL || start->superclass == NULL) {
            THROW(vm.cRuntimeError, "'super.%s' has no superclass", name->chars);
        }
        Value method;
        if (!findMethod(start->superclass, name, &method)) {
            THROW(vm.cAttributeError, "superclass '%s' has no member '%s'",
                  start->superclass->name != NULL ? start->superclass->name->chars
                                                  : "?",
                  name->chars);
        }
        ObjBound *bound = jaiBoundNew(receiver, method);
        LOAD_STATE();
        stackTop[-1] = OBJ_VAL(bound);
        VM_NEXT();
    }

    VM_CASE(OP_NEW): {
        Value classRef = READ_CONST();
        int argc = READ_BYTE();
        SAVE_STATE();

        Value classValue = classRef;
        if (IS_STRING(classRef)) {
            Value found;
            if ((frame->module != NULL &&
                 jaiModuleGet(frame->module, AS_STRING(classRef), &found)) ||
                (vm.builtins != NULL &&
                 jaiModuleGet(vm.builtins, AS_STRING(classRef), &found))) {
                classValue = found;
            } else {
                THROW(vm.cNameError, "undefined class '%s'",
                      AS_CSTRING(classRef));
            }
        }
        if (!IS_CLASS(classValue)) {
            THROW(vm.cTypeError, "NEW operand is not a class");
        }
        /* The arguments are already on the stack but the callee slot is not,
         * so open one below them for the instance. */
        if (!ensureStack(1)) goto vmThrow;
        Value *args = vm.stackTop - argc;
        memmove(args + 1, args, sizeof(Value) * (size_t)argc);
        args[0] = classValue;
        vm.stackTop++;
        if (invokeCallable(classValue, argc) == CALL_ERROR) goto vmThrow;
        LOAD_STATE();
        VM_NEXT();
    }

    VM_CASE(OP_ENUM_NEW): {
        Value enumRef = READ_CONST();
        int tag = READ_BYTE();
        int argc = READ_BYTE();
        SAVE_STATE();

        Value enumValue = enumRef;
        if (IS_STRING(enumRef)) {
            Value found;
            if ((frame->module != NULL &&
                 jaiModuleGet(frame->module, AS_STRING(enumRef), &found)) ||
                (vm.builtins != NULL &&
                 jaiModuleGet(vm.builtins, AS_STRING(enumRef), &found))) {
                enumValue = found;
            }
        }
        if (!IS_ENUM(enumValue)) {
            THROW(vm.cTypeError, "ENUM_NEW operand is not an enum");
        }
        ObjEnum *enumType = AS_ENUM(enumValue);
        if (tag >= (int)enumType->variantCount) {
            THROW(vm.cRuntimeError, "enum '%s' has no variant %d",
                  enumType->name != NULL ? enumType->name->chars : "?", tag);
        }
        /* Share the one value of a payload-less variant, exactly as
         * `enumMember` does: two spellings of `Color.Red` must be the same
         * object or `is` stops meaning identity (spec §4.2). */
        EnumVariant *variant = &enumType->variants[tag];
        ObjEnumVal *value;
        if (variant->arity == 0 && argc == 0) {
            if (variant->unit == NULL) {
                variant->unit = jaiEnumValNew(enumType, (uint16_t)tag, NULL, 0);
            }
            value = variant->unit;
        } else {
            value = jaiEnumValNew(enumType, (uint16_t)tag, vm.stackTop - argc, argc);
        }
        LOAD_STATE();
        DROP(argc);
        PUSH(OBJ_VAL(value));
        VM_NEXT();
    }

    VM_CASE(OP_ENUM_TAG): {
        Value value = PEEK(0);
        if (!IS_ENUM_VAL(value)) {
            THROW(vm.cTypeError, "ENUM_TAG expected an enum value, not '%s'",
                  jaiTypeNameStatic(value));
        }
        PUSH(INT_VAL(AS_ENUM_VAL(value)->tag));
        VM_NEXT();
    }

    VM_CASE(OP_ENUM_FIELD): {
        uint8_t index = READ_BYTE();
        Value value = PEEK(0);
        if (!IS_ENUM_VAL(value) || index >= AS_ENUM_VAL(value)->count) {
            THROW(vm.cIndexError, "enum payload field %u is out of range",
                  (unsigned)index);
        }
        PUSH(AS_ENUM_VAL(value)->payload[index]);
        VM_NEXT();
    }

    VM_CASE(OP_IS_INSTANCE): {
        Value typeConstant = READ_CONST();
        stackTop[-1] = BOOL_VAL(valueMatchesType(stackTop[-1], typeConstant));
        VM_NEXT();
    }
