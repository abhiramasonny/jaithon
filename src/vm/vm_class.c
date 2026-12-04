// The object model as the interpreter sees it: visibility, member lookup, runtime type tests, and building classes, traits and enums from their spec.
#include "vm/vm_internal.h"
#include "runtime/runtime.h"

static _Thread_local JaiAccessScope sAccess;

JaiAccessScope jaiAccessEnter(ObjClass *self) {
    JaiAccessScope prev = sAccess;
    sAccess.self = self;
    sAccess.frames = vm.frameCount;
    sAccess.on = true;
    return prev;
}

void jaiAccessLeave(JaiAccessScope prev) {
    sAccess = prev;
}

static bool accessPermitted(const ObjClass *owner, Visibility vis) {
    if (vis == VIS_PUBLIC) return true;
    ObjClass *selfClass = NULL;
    if (sAccess.on && sAccess.frames == vm.frameCount) {
        selfClass = sAccess.self;
        if (owner == NULL) return false;
    } else {
        CallFrame *frame = topFrame();
        if (frame == NULL || owner == NULL) return false;
        if (frame->closure != NULL && frame->closure->fn != NULL)
            selfClass = frame->closure->fn->owner;
        if (selfClass == NULL) {
            Value self = frame->slots[0];
            if (IS_INSTANCE(self))   selfClass = AS_INSTANCE(self)->klass;
            else if (IS_CLASS(self)) selfClass = AS_CLASS(self);
        }
    }
    if (selfClass == NULL) return false;

    if (vis == VIS_PROTECTED) {
        return jaiClassIsSubclassOf(selfClass, owner) ||
               jaiClassIsSubclassOf(owner, selfClass);
    }
    return jaiClassIsSubclassOf(selfClass, owner);
}

static const ObjClass *fieldOwner(ObjClass *klass, ObjString *name) {
    const ObjClass *owner = klass;
    for (ObjClass *k = klass; k != NULL; k = k->superclass) {
        if (jaiClassFieldInfo(k, name) != NULL) owner = k;
    }
    return owner;
}

bool methodPermitted(ObjClass *klass, ObjString *name, bool raise) {
    MethodInfo mi;
    if (!jaiClassRestrictedMethod(klass, name, &mi)) return true;
    if (accessPermitted(mi.owner, mi.visibility)) return true;
    if (!raise) return false;
    return jaiThrow(vm.cAttributeError, "method '%.*s' of class '%s' is %s",
                    (int)name->length, name->chars,
                    mi.owner != NULL && mi.owner->name != NULL
                        ? mi.owner->name->chars : "?",
                    mi.visibility == VIS_PROTECTED ? "protected" : "private");
}

static bool findTraitDefault(const ObjClass *klass, ObjString *name, Value *out) {
    for (const ObjClass *k = klass; k != NULL; k = k->superclass) {
        for (uint16_t i = 0; i < k->traitCount; i++) {
            ObjTrait *t = k->traits[i];
            if (t == NULL) continue;
            if (jaiTableGetInterned(&t->defaults, name, out)) return true;
            for (uint16_t j = 0; j < t->superCount; j++) {
                if (t->supers[j] != NULL &&
                    jaiTableGetInterned(&t->supers[j]->defaults, name, out)) {
                    return true;
                }
            }
        }
    }
    return false;
}

bool findMethod(ObjClass *klass, ObjString *name, Value *out) {
    if (klass == NULL || name == NULL) return false;
    if (jaiTableGetInterned(&klass->methods, name, out)) return true;
    if (jaiTableGetInterned(&klass->statics, name, out)) return true;
    return findTraitDefault(klass, name, out);
}

int jaiEnumVariantIndex(const ObjEnum *e, const ObjString *name) {
    if (e == NULL || name == NULL) return -1;
    for (uint16_t i = 0; i < e->variantCount; i++) {
        ObjString *have = e->variants[i].name;
        if (have == name || jaiStringEquals(have, name)) return (int)i;
    }
    return -1;
}

bool enumMember(ObjEnum *e, ObjString *name, Value *out) {
    if (jaiTableGetInterned(&e->methods, name, out)) return true;
    for (uint16_t i = 0; i < e->variantCount; i++) {
        EnumVariant *v = &e->variants[i];
        if (v->name != name && !jaiStringEquals(v->name, name)) continue;
        if (v->arity != 0) {
            if (v->ctor == NULL) v->ctor = jaiEnumCtorNew(e, i);
            *out = OBJ_VAL(v->ctor);
            return true;
        }
        if (v->unit == NULL) v->unit = jaiEnumValNew(e, i, NULL, 0);
        *out = OBJ_VAL(v->unit);
        return true;
    }
    return false;
}

bool moduleMember(ObjModule *m, ObjString *name, Value *out,
                         bool *outHidden) {
    *outHidden = false;
    if (!jaiModuleGet(m, name, out)) return false;
    if (m->exports.count > 0 && !jaiModuleIsExported(m, name)) {
        *outHidden = true;
        return false;
    }
    return true;
}

bool getPropertyInto(Value receiver, ObjString *name, Value *out,
                            bool raise, InlineCache *ic) {
    if (name == NULL) return false;
#ifdef JAI_PROP_STATS
    { extern uint64_t jaiPropRecv[]; jaiPropRecv[IS_OBJ(receiver) ? 8 + (int)AS_OBJ(receiver)->type : (int)receiver.type]++; }
#endif

    if (IS_INSTANCE(receiver)) {
        ObjInstance *inst = AS_INSTANCE(receiver);
        ObjClass *klass = inst->klass;

        Value getter;
        if (klass != NULL && jaiTableGetInterned(&klass->getters, name, &getter)) {
            if (JAI_SHARED_ACCESSOR(getter)) return jaiSharedFieldGet(inst, getter, out);
            if (!methodPermitted(klass, name, raise)) return false;
            return jaiCallValue(OBJ_VAL(jaiBoundNew(receiver, getter)), 0, NULL,
                                out);
        }

        const FieldInfo *info = jaiClassFieldInfo(klass, name);
        if (info != NULL) {
            if (info->visibility != VIS_PUBLIC &&
                !accessPermitted(fieldOwner(klass, name), info->visibility)) {
                if (!raise) return false;
                return jaiThrow(vm.cAttributeError,
                                "field '%.*s' of class '%s' is private",
                                (int)name->length, name->chars,
                                klass->name != NULL ? klass->name->chars : "?");
            }
            if (info->slot >= inst->fieldCount) {
                if (!raise) return false;
                return jaiThrow(vm.cAttributeError,
                                "field '%.*s' is not present on this instance",
                                (int)name->length, name->chars);
            }
            if (ic != NULL && klass != NULL) {
                if (ic->state == IC_MEGA) {
                } else if (ic->count < JAI_IC_WAYS) {
                    ic->shapeId[ic->count] = klass->shapeId;
                    ic->payload[ic->count] = info->slot;
                    jaiGCBarrier(ic->cached[ic->count]);
                    ic->cached[ic->count] = NULL_VAL;
                    ic->count++;
                    ic->state = (ic->count == 1) ? IC_MONO : IC_POLY;
                } else {
                    ic->state = IC_MEGA;
                }
            }
            *out = inst->fields[info->slot];
            return true;
        }

        Value method;
        if (findMethod(klass, name, &method)) {
            if (!methodPermitted(klass, name, raise)) return false;
            *out = OBJ_VAL(jaiBoundNew(receiver, method));
            return true;
        }
        if (!raise) return false;
        return jaiThrow(vm.cAttributeError, "'%s' object has no attribute '%.*s'",
                        klass != NULL && klass->name != NULL ? klass->name->chars
                                                             : "instance",
                        (int)name->length, name->chars);
    }

    if (IS_CLASS(receiver)) {
        ObjClass *klass = AS_CLASS(receiver);
        if (jaiTableGetInterned(&klass->statics, name, out) ||
            jaiTableGetInterned(&klass->methods, name, out)) {
            return methodPermitted(klass, name, raise);
        }
        if (!raise) return false;
        return jaiThrow(vm.cAttributeError, "class '%s' has no member '%.*s'",
                        klass->name != NULL ? klass->name->chars : "?",
                        (int)name->length, name->chars);
    }

    if (IS_MODULE(receiver)) {
        ObjModule *m = AS_MODULE(receiver);
        bool hidden = false;
        if (moduleMember(m, name, out, &hidden)) return true;
        if (!raise) return false;
        if (hidden) {
            return jaiThrow(vm.cImportError,
                            "'%.*s' is not exported by module '%s'",
                            (int)name->length, name->chars,
                            m->name != NULL ? m->name->chars : "?");
        }
        if (jaiBuiltinMethod(receiver, name, out)) return true;
        return jaiThrow(vm.cAttributeError, "module '%s' has no member '%.*s'",
                        m->name != NULL ? m->name->chars : "?",
                        (int)name->length, name->chars);
    }

    if (IS_ENUM(receiver)) {
        if (enumMember(AS_ENUM(receiver), name, out)) {
            if (ic != NULL && ic->state != IC_MEGA) {
                if (ic->count < JAI_IC_WAYS) {
                    ic->shapeId[ic->count] = AS_ENUM(receiver)->shapeId;
                    ic->payload[ic->count] = 0;
                    jaiGCBarrier(ic->cached[ic->count]);
                    ic->cached[ic->count] = *out;
                    ic->count++;
                    ic->state = (ic->count == 1) ? IC_MONO : IC_POLY;
                } else {
                    ic->state = IC_MEGA;
                }
            }
            return true;
        }
        if (!raise) return false;
        return jaiThrow(vm.cAttributeError, "enum '%s' has no variant '%.*s'",
                        AS_ENUM(receiver)->name != NULL
                            ? AS_ENUM(receiver)->name->chars : "?",
                        (int)name->length, name->chars);
    }

    if (IS_ENUM_VAL(receiver)) {
        ObjEnumVal *ev = AS_ENUM_VAL(receiver);
        if (ev->type != NULL && ev->tag < ev->type->variantCount) {
            EnumVariant *variant = &ev->type->variants[ev->tag];
            for (uint8_t i = 0; i < variant->arity && i < ev->count; i++) {
                if (variant->fieldNames == NULL) break;
                if (variant->fieldNames[i] == name ||
                    jaiStringEquals(variant->fieldNames[i], name)) {
                    *out = ev->payload[i];
                    return true;
                }
            }
        }
        if (ev->type != NULL && jaiTableGetInterned(&ev->type->methods, name, out)) {
            *out = OBJ_VAL(jaiBoundNew(receiver, *out));
            return true;
        }
        if (jaiBuiltinMethod(receiver, name, out)) return true;
        if (!raise) return false;
        return jaiThrow(vm.cAttributeError, "'%s' has no member '%.*s'",
                        jaiTypeNameStatic(receiver), (int)name->length, name->chars);
    }

    if (jaiBuiltinMethod(receiver, name, out)) return true;
    if (!raise) return false;
    return jaiThrow(vm.cAttributeError, "'%s' object has no attribute '%.*s'",
                    jaiTypeNameStatic(receiver), (int)name->length, name->chars);
}

bool jaiGetProperty(Value receiver, ObjString *name, Value *out) {
    return getPropertyInto(receiver, name, out, true, NULL);
}

bool throwFieldKind(const FieldInfo *info, Value v) {
    return jaiThrow(vm.cTypeError,
                    "cannot assign %s to field '%s' declared %s",
                    jaiTypeNameStatic(v), info->name->chars,
                    jaiFieldKindName(info->typeId));
}

bool jaiSetProperty(Value receiver, ObjString *name, Value value) {
    if (name == NULL) return false;

    if (IS_INSTANCE(receiver)) {
        ObjInstance *inst = AS_INSTANCE(receiver);
        ObjClass *klass = inst->klass;

        Value setter;
        if (klass != NULL && jaiTableGetInterned(&klass->setters, name, &setter)) {
            if (JAI_SHARED_ACCESSOR(setter)) return jaiSharedFieldSet(inst, setter, value);
            if (!methodPermitted(klass, name, true)) return false;
            Value ignored;
            Value arg = value;
            return jaiCallValue(OBJ_VAL(jaiBoundNew(receiver, setter)), 1, &arg,
                                &ignored);
        }

        const FieldInfo *info = jaiClassFieldInfo(klass, name);
        if (info == NULL) {
            return jaiThrow(vm.cAttributeError,
                            "'%s' object has no field '%.*s'; fields must be "
                            "declared in the class body",
                            klass != NULL && klass->name != NULL
                                ? klass->name->chars : "instance",
                            (int)name->length, name->chars);
        }
        if (info->visibility != VIS_PUBLIC &&
                !accessPermitted(fieldOwner(klass, name), info->visibility)) {
            return jaiThrow(vm.cAttributeError,
                            "field '%.*s' of class '%s' is private",
                            (int)name->length, name->chars,
                            klass->name != NULL ? klass->name->chars : "?");
        }
        if (info->slot >= inst->fieldCount) {
            return jaiThrow(vm.cAttributeError,
                            "field '%.*s' is not present on this instance",
                            (int)name->length, name->chars);
        }
        if (!jaiKindAccepts(info->typeId, value)) {
            return throwFieldKind(info, value);
        }
        jaiGCBarrier(inst->fields[info->slot]);
        inst->fields[info->slot] = value;
        return true;
    }

    if (IS_CLASS(receiver)) {
        ObjClass *klass = AS_CLASS(receiver);
        Value existing;
        if (!jaiTableGetInterned(&klass->statics, name, &existing)) {
            return jaiThrow(vm.cAttributeError,
                            "class '%s' has no static member '%.*s'",
                            klass->name != NULL ? klass->name->chars : "?",
                            (int)name->length, name->chars);
        }
        jaiGCPushRoot(receiver);
        jaiGCPushRoot(value);
        (void)jaiTableSetInterned(&klass->statics, name, value);
        jaiGCPopRoots(2);
        return true;
    }

    if (IS_MODULE(receiver)) {
        ObjModule *m = AS_MODULE(receiver);
        Value existing;
        if (!jaiModuleGet(m, name, &existing)) {
            return jaiThrow(vm.cAttributeError, "module '%s' has no member '%.*s'",
                            m->name != NULL ? m->name->chars : "?",
                            (int)name->length, name->chars);
        }
        jaiModuleSet(m, name, value);
        return true;
    }

    return jaiThrow(vm.cAttributeError,
                    "cannot set attribute '%.*s' on a '%s' value",
                    (int)name->length, name->chars,
                    jaiTypeNameStatic(receiver));
}

static bool sameName(const ObjString *have, const ObjString *want) {
    return have != NULL && have->length == want->length &&
           memcmp(have->chars, want->chars, want->length) == 0;
}

static bool traitNamed(const ObjTrait *trait, const ObjString *name, int depth) {
    if (trait == NULL || depth > 32) return false;
    if (sameName(trait->name, name)) return true;
    for (uint16_t i = 0; i < trait->superCount; i++) {
        if (traitNamed(trait->supers[i], name, depth + 1)) return true;
    }
    return false;
}

static bool instanceNamesType(Value value, const ObjString *name) {
    if (!IS_INSTANCE(value)) return false;
    for (const ObjClass *k = AS_INSTANCE(value)->klass; k != NULL; k = k->superclass) {
        if (sameName(k->name, name)) return true;
        for (uint16_t i = 0; i < k->traitCount; i++) {
            if (traitNamed(k->traits[i], name, 0)) return true;
        }
    }
    return false;
}

bool jaiTypeNameBinding(ObjModule *module, ObjString *name, Value *out) {
    if ((module != NULL && jaiModuleGet(module, name, out)) ||
        (vm.builtins != NULL && jaiModuleGet(vm.builtins, name, out))) {
        return true;
    }
    const char *dot = memchr(name->chars, '.', name->length);
    if (module == NULL || dot == NULL) return false;
    Value head;
    ObjString *alias = jaiStringIntern(name->chars, (size_t)(dot - name->chars));
    if (!jaiModuleGet(module, alias, &head) || !IS_MODULE(head)) return false;
    ObjString *rest = jaiStringIntern(dot + 1, name->length - (size_t)(dot - name->chars) - 1);
    return jaiTypeNameBinding(AS_MODULE(head), rest, out);
}

ObjClass *superSearchStart(const ObjFunction *fn, Value receiver) {
    if (fn->owner != NULL) return fn->owner;
    if (IS_INSTANCE(receiver)) return AS_INSTANCE(receiver)->klass;
    if (IS_CLASS(receiver)) return AS_CLASS(receiver);
    return NULL;
}

bool valueMatchesType(Value value, Value typeConstant) {
    if (IS_CLASS(typeConstant)) {
        ObjClass *expected = AS_CLASS(typeConstant);
        if (IS_INSTANCE(value)) {
            return jaiClassIsSubclassOf(AS_INSTANCE(value)->klass, expected);
        }
        return IS_CLASS(value) && jaiClassIsSubclassOf(AS_CLASS(value), expected);
    }
    if (IS_TRAIT(typeConstant)) {
        return IS_INSTANCE(value) &&
               jaiClassImplements(AS_INSTANCE(value)->klass, AS_TRAIT(typeConstant));
    }
    if (IS_ENUM(typeConstant)) {
        return IS_ENUM_VAL(value) && AS_ENUM_VAL(value)->type == AS_ENUM(typeConstant);
    }
    if (IS_STRING(typeConstant)) {
        ObjString *name = AS_STRING(typeConstant);
        if (name->length == 3 && memcmp(name->chars, "any", 3) == 0) return true;
        CallFrame *frame = topFrame();
        ObjModule *module = frame != NULL ? frame->module : NULL;
        Value declared;
        const char *dot = memchr(name->chars, '.', name->length);
        if (dot != NULL && jaiTypeNameBinding(module, name, &declared) &&
            (IS_CLASS(declared) || IS_TRAIT(declared) || IS_ENUM(declared))) {
            return valueMatchesType(value, declared);
        }
        if (dot != NULL) {
            if (!IS_ENUM_VAL(value)) return false;
            ObjEnumVal *ev = AS_ENUM_VAL(value);
            const char *last = dot;
            for (const char *at = dot + 1; at < name->chars + name->length; at++) {
                if (*at == '.') last = at;
            }
            const char *typeStart = name->chars;
            for (const char *at = name->chars; at < last; at++) {
                if (*at == '.') typeStart = at + 1;
            }
            size_t typeLen = (size_t)(last - typeStart);
            if (ev->type == NULL || ev->type->name == NULL ||
                ev->type->name->length != typeLen ||
                memcmp(ev->type->name->chars, typeStart, typeLen) != 0)
                return false;
            const char *want = last + 1;
            size_t wantLen = name->length - (size_t)(last - name->chars) - 1;
            if (ev->tag >= ev->type->variantCount) return false;
            ObjString *have = ev->type->variants[ev->tag].name;
            return have != NULL && have->length == wantLen &&
                   memcmp(have->chars, want, wantLen) == 0;
        }
        if (jaiTypeNameBinding(module, name, &declared)) {
            if (IS_CLASS(declared) || IS_TRAIT(declared) || IS_ENUM(declared)) {
                return valueMatchesType(value, declared);
            }
        } else if (instanceNamesType(value, name)) {
            return true;
        }
        return strcmp(jaiTypeNameStatic(value), name->chars) == 0;
    }
    if (IS_TUPLE(typeConstant)) {
        ObjTuple *members = AS_TUPLE(typeConstant);
        for (uint32_t i = 0; i < members->count; i++) {
            if (valueMatchesType(value, members->items[i])) return true;
        }
        return false;
    }
    if (IS_NULL(typeConstant)) return IS_NULL(value);
    return false;
}

static bool nativeNamesType(ObjNative *native) {
    static const char *const kTypeNames[] = {
        "int", "float", "str", "bool", "bytes",
        "list", "dict", "set", "tuple", "range",
    };
    if (native->name == NULL || vm.builtins == NULL) return false;
    for (size_t i = 0; i < sizeof kTypeNames / sizeof kTypeNames[0]; i++) {
        if (strcmp(native->name->chars, kTypeNames[i]) != 0) continue;
        Value bound;
        return jaiModuleGet(vm.builtins, native->name, &bound) &&
               IS_NATIVE(bound) && AS_NATIVE(bound) == native;
    }
    return false;
}

bool valueIsTest(Value subject, Value target) {
    if (IS_CLASS(target) || IS_TRAIT(target) || IS_ENUM(target)) {
        return valueMatchesType(subject, target);
    }
    if (IS_ENUM_CTOR(target)) {
        ObjEnumCtor *ctor = AS_ENUM_CTOR(target);
        return IS_ENUM_VAL(subject) && AS_ENUM_VAL(subject)->type == ctor->type &&
               AS_ENUM_VAL(subject)->tag == ctor->tag;
    }
    if (IS_NATIVE(target) && nativeNamesType(AS_NATIVE(target))) {
        return valueMatchesType(subject, OBJ_VAL(AS_NATIVE(target)->name));
    }
    return jaiValuesIdentical(subject, target);
}

const char *typeConstantName(Value typeConstant) {
    if (IS_CLASS(typeConstant) && AS_CLASS(typeConstant)->name != NULL) {
        return AS_CLASS(typeConstant)->name->chars;
    }
    if (IS_TRAIT(typeConstant) && AS_TRAIT(typeConstant)->name != NULL) {
        return AS_TRAIT(typeConstant)->name->chars;
    }
    if (IS_ENUM(typeConstant) && AS_ENUM(typeConstant)->name != NULL) {
        return AS_ENUM(typeConstant)->name->chars;
    }
    if (IS_STRING(typeConstant)) return AS_CSTRING(typeConstant);
    return jaiTypeNameStatic(typeConstant);
}

bool classDeclareField(ObjClass *klass, ObjString *name, uint8_t info) {
    if (jaiClassFieldInfo(klass, name) != NULL) return true;
    if (klass->fieldCount == UINT16_MAX) {
        return jaiThrow(vm.cRuntimeError, "class '%s' has too many fields",
                        klass->name != NULL ? klass->name->chars : "?");
    }
    uint16_t oldCount = klass->fieldCount;
    klass->fields = JAI_GROW_ARRAY(FieldInfo, klass->fields, oldCount, oldCount + 1);
    FieldInfo *field = &klass->fields[oldCount];
    field->name = name;
    field->slot = oldCount;
    field->visibility = (Visibility)(info & 0x3);
    field->isStatic = (info & 0x4) != 0;
    field->isLet = (info & 0x8) != 0;
    field->typeId = (uint32_t)((info >> 4) & 0xF);
    klass->fieldCount = (uint16_t)(oldCount + 1);

    if (field->isStatic) {
        jaiGCPushRoot(OBJ_VAL(klass));
        (void)jaiTableSetInterned(&klass->statics, name, NULL_VAL);
        jaiGCPopRoot();
    }
    return true;
}

#define SPEC_KIND_CLASS 0
#define SPEC_KIND_TRAIT 1
#define SPEC_KIND_ENUM  2

static ObjModule *definingModule(void) {
    if (vm.frameCount == 0) return NULL;
    const CallFrame *frame = &vm.frames[vm.frameCount - 1];
    if (frame->module != NULL) return frame->module;
    return frame->closure != NULL ? frame->closure->fn->module : NULL;
}

Obj *classSpecInstantiate(Value spec) {
    if (!IS_TUPLE(spec) || AS_TUPLE(spec)->count != 6) {
        jaiThrow(vm.cRuntimeError, "CLASS operand is not a class spec");
        return NULL;
    }
    const Value *items = AS_TUPLE(spec)->items;
    if (!IS_INT(items[0]) || !IS_STRING(items[1])) {
        jaiThrow(vm.cRuntimeError, "CLASS operand is not a class spec");
        return NULL;
    }
    int64_t kind = AS_INT(items[0]);
    ObjString *name = AS_STRING(items[1]);

    switch (kind) {
    case SPEC_KIND_CLASS: {
        ObjClass *klass = jaiClassNew(name, NULL);
        klass->isAbstract = IS_BOOL(items[3]) && AS_BOOL(items[3]);
        klass->module = definingModule();
        return (Obj *)klass;
    }

    case SPEC_KIND_TRAIT: {
        if (!IS_TUPLE(items[4])) {
            jaiThrow(vm.cRuntimeError, "trait spec has no requirement list");
            return NULL;
        }
        ObjTrait *trait = jaiTraitNew(name);
        jaiGCPushRoot(OBJ_VAL(trait));
        ObjTuple *required = AS_TUPLE(items[4]);
        for (uint32_t i = 0; i + 1 < required->count; i += 2) {
            if (!IS_STRING(required->items[i]) ||
                !IS_INT(required->items[i + 1])) {
                continue;
            }
            jaiTableSet(&trait->required, required->items[i],
                        required->items[i + 1]);
        }
        jaiGCPopRoot();
        return (Obj *)trait;
    }

    case SPEC_KIND_ENUM: {
        if (!IS_TUPLE(items[5])) {
            jaiThrow(vm.cRuntimeError, "enum spec has no variant list");
            return NULL;
        }
        ObjTuple *variants = AS_TUPLE(items[5]);
        uint32_t count = variants->count / 2;
        if (count > UINT16_MAX) {
            jaiThrow(vm.cRuntimeError, "enum '%s' has too many variants",
                     name->chars);
            return NULL;
        }
        ObjEnum *e = jaiEnumNew(name);
        e->module = definingModule();
        jaiGCPushRoot(OBJ_VAL(e));
        e->variants = count > 0 ? JAI_ALLOC(EnumVariant, count) : NULL;
        e->variantCount = (uint16_t)count;
        for (uint32_t i = 0; i < count; i++) {
            EnumVariant *v = &e->variants[i];
            Value vname = variants->items[i * 2];
            Value fields = variants->items[i * 2 + 1];
            v->name = IS_STRING(vname) ? AS_STRING(vname) : name;
            uint32_t arity = IS_TUPLE(fields) ? AS_TUPLE(fields)->count : 0;
            if (arity > 255) arity = 255;
            v->arity = (uint8_t)arity;
            v->unit = NULL;
            v->ctor = NULL;
            v->fieldNames = arity > 0 ? JAI_ALLOC(ObjString *, arity) : NULL;
            for (uint32_t p = 0; p < arity; p++) {
                Value fname = AS_TUPLE(fields)->items[p];
                v->fieldNames[p] = IS_STRING(fname) ? AS_STRING(fname) : NULL;
            }
        }
        jaiGCPopRoot();
        return (Obj *)e;
    }

    default:
        jaiThrow(vm.cRuntimeError, "unknown class-spec kind %lld",
                 (long long)kind);
        return NULL;
    }
}
