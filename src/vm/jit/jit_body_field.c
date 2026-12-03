// The local field read, field write, and type-guard arms of the opcode walk.

#include "vm/jit/jit_arm64.h"
#include "vm/jit/jit_field_read.h"
#include "vm/vm.h"

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "vm/jit/jit_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

static bool jitStrGuard(void) {
    return true;
}

bool builtinTypeNameShadowed(const ObjFunction *fn, const char *tn) {
    static const char *const names[] = {"int", "float", "bool",
                                        "str", "list", "dict"};
    bool builtin = false;
    for (size_t i = 0; i < sizeof names / sizeof names[0]; i++) {
        if (strcmp(tn, names[i]) == 0) builtin = true;
    }
    if (!builtin) return false;
    if (fn->module == NULL) return true;
    ObjString *iname = jaiStringIntern(tn, strlen(tn));
    if (iname == NULL) return true;
    Value bound;
    if (!jaiModuleGet(fn->module, iname, &bound)) return false;
    return IS_CLASS(bound) || IS_TRAIT(bound) || IS_ENUM(bound);
}

static bool guardTypeBound(const ObjFunction *fn, const char *tn, Value *out) {
    ObjString *iname = jaiStringIntern(tn, strlen(tn));
    if (iname == NULL) return false;
    if (!((fn->module != NULL && jaiModuleGet(fn->module, iname, out)) ||
          (vm.builtins != NULL && jaiModuleGet(vm.builtins, iname, out)))) {
        return false;
    }
    return true;
}

static bool classFitsGuard(const ObjClass *cls, Value want) {
    if (IS_CLASS(want)) return jaiClassIsSubclassOf(cls, AS_CLASS(want));
    if (IS_TRAIT(want)) return jaiClassImplements(cls, AS_TRAIT(want));
    return false;
}

static bool unionGuardHolds(Emit *e, ObjFunction *fn, const ObjTuple *names) {
    unsigned sd = e->depth - 1;
    SlotKind k = e->stack[sd];
    const ObjClass *cls = e->stackClass[sd];
    bool takesNull = false, takesClass = false, allBound = true;
    bool fitsBound = false;
    ObjClass *classes[JIT_MAX_GUARD_CLASSES];
    unsigned nclasses = 0;
    for (uint32_t i = 0; i < names->count; i++) {
        if (!IS_STRING(names->items[i])) return false;
        const char *tn = AS_STRING(names->items[i])->chars;
        if (builtinTypeNameShadowed(fn, tn)) return false;
        if (strcmp(tn, "null") == 0) {
            takesNull = true;
            continue;
        }
        if (cls != NULL && cls->name != NULL &&
            strcmp(cls->name->chars, tn) == 0) takesClass = true;
        Value want;
        if (!guardTypeBound(fn, tn, &want) ||
            (!IS_CLASS(want) && !IS_TRAIT(want))) {
            allBound = false;
            continue;
        }
        if (cls != NULL && classFitsGuard(cls, want)) fitsBound = true;
        if (IS_CLASS(want) && nclasses < JIT_MAX_GUARD_CLASSES) {
            classes[nclasses++] = AS_CLASS(want);
        } else {
            allBound = false;
        }
    }
    if (k == SLOT_NULL) return takesNull;
    if (k != SLOT_INST && k != SLOT_MAYBE_INST) return false;
    if (cls != NULL) {
        bool fits = allBound ? fitsBound : takesClass;
        if (!fits) return false;
        return k == SLOT_INST || takesNull;
    }
    if (!allBound || nclasses == 0) return false;
    return guardInstanceClasses(e, sd, classes, nclasses, takesNull);
}

static bool instanceGuardHolds(Emit *e, const ObjFunction *fn, const char *tn) {
    unsigned sd = e->depth - 1;
    ObjClass *have = e->stackClass[sd];
    Value want;
    bool bound = guardTypeBound(fn, tn, &want);
    if (bound && !IS_CLASS(want) && !IS_TRAIT(want)) return false;
    if (have != NULL) {
        bool fits = bound ? classFitsGuard(have, want)
                          : have->name != NULL &&
                            strcmp(have->name->chars, tn) == 0;
        if (!fits) return false;
        if (e->stack[sd] == SLOT_INST) return true;
        e->stackClass[sd] = NULL;
        if (repinInstanceAt(e, sd, have)) return true;
        e->stackClass[sd] = have;
        return false;
    }
    if (!bound) return false;
    ObjClass *pin = exemplarClassAt(e, sd);
    if (pin == NULL || !classFitsGuard(pin, want)) {
        pin = IS_CLASS(want) ? AS_CLASS(want) : NULL;
    }
    if (repinInstanceAt(e, sd, pin)) return true;
    if (e->failed || !IS_CLASS(want)) return false;
    ObjClass *only = AS_CLASS(want);
    return guardInstanceClasses(e, sd, &only, 1, false);
}

bool emitTypeGuard(Emit *e, ObjFunction *fn, const uint8_t *code, int *offp)
{
    int off = *offp;
    do {
        uint32_t idx = jaiReadU24(code + off + 1);
        if (idx >= (uint32_t)fn->chunk.constants.count) return false;
        Value t = fn->chunk.constants.data[idx];
        if (e->depth == 0) return false;
        if (IS_TUPLE(t) && jitAnyGuard()) {
            if (!unionGuardHolds(e, fn, AS_TUPLE(t))) {
                return subWhy(e, "a union type guard on a %s",
                              slotKindName(e->stack[e->depth - 1]));
            }
            off += 4;
            break;
        }
        if (!IS_STRING(t)) return false;
        const char *tn = AS_STRING(t)->chars;
        SlotKind k = e->stack[e->depth - 1];
        if (builtinTypeNameShadowed(fn, tn)) {
            return subWhy(e, "the module binds its own %s", tn);
        }
        if (strcmp(tn, "float") == 0) {
            if (k == SLOT_INT) {
                unsigned r = pushReg(e) - 1;
                emit(e, jaiA64ScvtfDX(JIT_FSCRATCH_A, r));
                emit(e, jaiA64FmovXD(r, JIT_FSCRATCH_A));
                e->fpSrc &= ~(1u << (e->valueDepth - 1));
                e->stack[e->depth - 1]      = SLOT_FLOAT;
                e->stackShape[e->depth - 1] = 0;
                e->stackClass[e->depth - 1] = NULL;
                e->stackSeen[e->depth - 1]  = NULL_VAL;
                e->stackLocal[e->depth - 1] = -1;
                e->stackAscii[e->depth - 1] = false;
                e->stackNullLit[e->depth - 1] = false;
                e->stackUnit[e->depth - 1]  = false;
                e->stackPinned[e->depth - 1] = false;
                e->stackObjType[e->depth - 1] = 0;
                e->stackElem[e->depth - 1] = NULL_VAL;
            } else if (k != SLOT_FLOAT) {
                e->whyNot = "a type guard the kinds cannot settle";
                return false;
            }
        } else if ((strcmp(tn, "int") == 0 && k == SLOT_INT) ||
                   (strcmp(tn, "bool") == 0 && k == SLOT_BOOL)) {
        } else if (jitAnyGuard() && strcmp(tn, "list") == 0 &&
                   k == SLOT_OBJ) {
            unsigned gr = valueXReg(e, e->valueDepth - 1);
            emit(e, jaiA64LdrW(JIT_SCRATCH_A, gr,
                               (unsigned)offsetof(Obj, type)));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, OBJ_LIST));
            branchOnDeopt(e, JAI_A64_NE);
            e->stack[e->depth - 1] = SLOT_LIST;
        } else if (jitAnyGuard() && strcmp(tn, "list") == 0 &&
                   k == SLOT_LIST) {
        } else if (jitAnyGuard() &&
                   (k == SLOT_INST || k == SLOT_MAYBE_INST) &&
                   instanceGuardHolds(e, fn, tn)) {
        } else if (jitStrGuard() && k == SLOT_OBJ &&
                   (strcmp(tn, "str") == 0 || strcmp(tn, "dict") == 0)) {
            const bool isStr = tn[0] == 's';
            const unsigned want = isStr ? OBJ_STRING : OBJ_DICT;
            unsigned sd = e->depth - 1;
            if (!(isStr && e->stackAscii[sd])) {
                unsigned gr = valueXReg(e, e->valueDepth - 1);
                emit(e, jaiA64LdrW(JIT_SCRATCH_A, gr,
                                   (unsigned)offsetof(Obj, type)));
                emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, want));
                branchOnDeopt(e, JAI_A64_NE);
                e->stackObjType[sd] = (uint8_t)(want + 1);
            }
        } else if (jitAnyGuard() && strcmp(tn, "any") == 0) {
        } else {
            return subWhy(e, "a `%s` guard on a %s", tn, slotKindName(k));
        }
        off += 4;
        break;
    } while (0);
    *offp = off;
    return true;
}

JitArmResult emitGetFieldLocal(Emit *e, ObjFunction *fn, const uint8_t *code,
                               int *offp, int stop) {
    int off = *offp;
    do {
        unsigned slot    = jaiReadU16(code + off + 1);
        uint32_t nameIdx = jaiReadU24(code + off + 3);

        if (slot <= JIT_MAX_SLOTS && e->sinkOf[slot] != 0) {
            if (!sinkFieldRead(e, e->sinkOf[slot] - 1u, fn, nameIdx,
                               code, off + 8, stop)) {
                return JIT_ARM_REFUSED;
            }
            off += 8;
            break;
        }

        if (e->localKind[slot] != SLOT_INST &&
            e->localKind[slot] != SLOT_MAYBE_INST) {
            return subWhy(e, "receiver local %u has kind %s, not instance",
                          slot, slotKindName(e->localKind[slot]));
        }
        if (e->localClass[slot] == NULL) {
            return subWhy(e, "receiver local %u has no pinned class", slot);
        }
        if (nameIdx >= (uint32_t)fn->chunk.constants.count) {
            return subWhy(e, "the field name is not in the pool");
        }
        Value nameVal = fn->chunk.constants.data[nameIdx];
        if (!IS_STRING(nameVal)) return subWhy(e, "the field name is not a string");

        const FieldInfo *info =
            jaiClassFieldInfo(e->localClass[slot], AS_STRING(nameVal));
        if (info == NULL) {
            if (!e->osr && jitSoftField()) goto unarmedOpcode;
            return subWhy(e, "`%s` is not a field of %s",
                          AS_STRING(nameVal)->chars,
                          e->localClass[slot]->name
                              ? e->localClass[slot]->name->chars : "?");
        }
        if (e->localKind[slot] == SLOT_MAYBE_INST) {
            unsigned rcv = localIn(e, slot, JIT_SCRATCH_A);
            emit(e, jaiA64SubsXImm(31, rcv, 0));
            branchOnDeopt(e, JAI_A64_EQ);
        }
        if (slot == 0) e->usesSlot0 = true;
        if (info->isStatic) {
            return subWhy(e, "`%s` is a static", AS_STRING(nameVal)->chars);
        }

        Value seen = seenLocal(e, slot);
        if (!IS_INSTANCE(seen)) {
            SlotKind lkind;
            unsigned ltag;
            if (!jitDeclaredFieldKindEnabled() ||
                !declaredScalarFieldKind(info->typeId, &lkind, &ltag)) {
                if (!e->osr && jitSoftAnyField()) goto unarmedOpcode;
                return subWhy(e,
                    "no live receiver to read local %u's field off, and its "
                    "declared kind (%u) is not one this predicts",
                    slot, (unsigned)info->typeId);
            }
            unsigned lbase = (unsigned)offsetof(ObjInstance, fields) +
                             (unsigned)info->slot * (unsigned)sizeof(Value);
            unsigned lrr = localIn(e, slot, JIT_SCRATCH_C);
            emit(e, jaiA64LdrW(JIT_SCRATCH_A, lrr, lbase));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, ltag));
            branchOnDeopt(e, JAI_A64_NE);
            Value lprobe = NULL_VAL;
            if (lkind == SLOT_LIST || info->typeId == FIELD_KIND_STR ||
                info->typeId == FIELD_KIND_DICT) {
                unsigned want = lkind == SLOT_LIST ? (unsigned)OBJ_LIST
                              : info->typeId == FIELD_KIND_DICT
                                    ? (unsigned)OBJ_DICT
                                    : (unsigned)OBJ_STRING;
                emit(e, jaiA64LdrX(JIT_SCRATCH_B, lrr, lbase + 8));
                emit(e, jaiA64LdrW(JIT_SCRATCH_A, JIT_SCRATCH_B,
                                   (unsigned)offsetof(Obj, type)));
                emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, want));
                branchOnDeopt(e, JAI_A64_NE);
                if (want == (unsigned)OBJ_STRING) {
                    ObjString *empty = jaiStringIntern("", 0);
                    if (empty == NULL) return false;
                    lprobe = OBJ_VAL((Obj *)empty);
                } else if (want == (unsigned)OBJ_DICT) {
                    ObjDict *probe = jitDictExemplar();
                    if (probe == NULL) return false;
                    lprobe = OBJ_VAL((Obj *)probe);
                }
            }
            if (!pushValue3(e, lkind, 0, NULL, lprobe, -1)) return false;
            if (!IS_NULL(lprobe)) {
                e->stackObjType[e->depth - 1] =
                    (uint8_t)(OBJ_TYPE(lprobe) + 1);
            }
            if (lkind == SLOT_BOOL) {
                emit(e, jaiA64LdrByte(pushReg(e) - 1, lrr, lbase + 8));
            } else {
                emit(e, jaiA64LdrX(pushReg(e) - 1, lrr, lbase + 8));
            }
            off += 8;
            break;
        }
        ObjInstance *inst = AS_INSTANCE(seen);
        if (info->slot >= inst->fieldCount) {
            return subWhy(e, "field slot %u is past the live receiver's %d",
                          (unsigned)info->slot, inst->fieldCount);
        }
        Value fieldVal = inst->fields[info->slot];

        SlotKind kind;
        unsigned tag;
        ObjClass *fcls = NULL;
        if (IS_INT(fieldVal))        { kind = SLOT_INT;   tag = VAL_INT; }
        else if (IS_FLOAT(fieldVal)) { kind = SLOT_FLOAT; tag = VAL_FLOAT; }
        else if (IS_INSTANCE(fieldVal) || IS_NULL(fieldVal)) {
            kind = SLOT_MAYBE_INST;
            tag  = VAL_OBJ;
            fcls = IS_INSTANCE(fieldVal) ? AS_INSTANCE(fieldVal)->klass
                                         : e->localClass[slot];
            if (fcls == NULL) return false;
        }
        else if (IS_LIST(fieldVal)) { kind = SLOT_LIST; tag = VAL_OBJ; }
        else if (IS_BOOL(fieldVal)) { kind = SLOT_BOOL; tag = VAL_BOOL; }
        else if (rawObjValue(fieldVal)) { kind = SLOT_OBJ; tag = VAL_OBJ; }
        else return false;

        unsigned base = (unsigned)offsetof(ObjInstance, fields) +
                        (unsigned)info->slot * (unsigned)sizeof(Value);
        unsigned recv = localIn(e, slot, JIT_SCRATCH_C);
        SlotKind already = knownFieldKind(e, (int)slot, info->slot);
        if (kind == SLOT_MAYBE_INST) {
            emit(e, jaiA64LdrW(JIT_SCRATCH_A, recv, base));
            emit(e, jaiA64LdrX(JIT_SCRATCH_D, recv, base + 8));
            emit(e, jaiA64MovzX(JIT_SCRATCH_B, 0, 0));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, VAL_OBJ));
            emit(e, jaiA64CselX(JIT_SCRATCH_D, JIT_SCRATCH_D,
                                JIT_SCRATCH_B, JAI_A64_EQ));
            emit(e, jaiA64CselX(JIT_SCRATCH_B, JIT_SCRATCH_B,
                                JIT_SCRATCH_A, JAI_A64_EQ));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_B, 0));
            branchOnDeopt(e, JAI_A64_NE);

            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_D, 0));
            emit(e, jaiA64CselX(JIT_SCRATCH_B, recv, JIT_SCRATCH_D,
                                JAI_A64_EQ));
            emit(e, jaiA64LdrW(JIT_SCRATCH_A, JIT_SCRATCH_B,
                               (unsigned)offsetof(Obj, type)));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, OBJ_INSTANCE));
            branchOnDeopt(e, JAI_A64_NE);

            emit(e, jaiA64LdrX(JIT_SCRATCH_A, JIT_SCRATCH_B,
                               (unsigned)offsetof(ObjInstance, klass)));
            emitConst64(e, JIT_SCRATCH_B, (int64_t)(uintptr_t)fcls);
            if (fcls != e->localClass[slot]) {
                emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_D, 0));
                emit(e, jaiA64CselX(JIT_SCRATCH_A, JIT_SCRATCH_B,
                                    JIT_SCRATCH_A, JAI_A64_EQ));
            }
            emit(e, jaiA64SubsXReg(31, JIT_SCRATCH_A, JIT_SCRATCH_B));
            branchOnDeopt(e, JAI_A64_NE);
        } else if (already != SLOT_SELF) {
            kind = already;
        } else {
            emit(e, jaiA64LdrW(JIT_SCRATCH_A, recv, base));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, tag));
            branchOnDeopt(e, JAI_A64_NE);
            recordFieldRead(e, (int)slot, info->slot, kind);
            if (kind == SLOT_LIST) {
                emit(e, jaiA64LdrX(JIT_SCRATCH_D, recv, base + 8));
                emit(e, jaiA64LdrW(JIT_SCRATCH_A, JIT_SCRATCH_D,
                                   (unsigned)offsetof(Obj, type)));
                emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, OBJ_LIST));
                branchOnDeopt(e, JAI_A64_NE);
            }
        }

        if (kind == SLOT_MAYBE_INST || kind == SLOT_LIST) {
            if (!pushValue3(e, kind,
                            kind == SLOT_MAYBE_INST ? fcls->shapeId : 0,
                            kind == SLOT_MAYBE_INST ? fcls : NULL,
                            kind == SLOT_LIST ? fieldVal
                            : IS_INSTANCE(fieldVal) ? fieldVal : NULL_VAL,
                            -1)) {
                return false;
            }
            emit(e, jaiA64MovX(pushReg(e) - 1, JIT_SCRATCH_D));
        } else {
            if (!pushValue3(e, kind, 0, NULL,
                            kind == SLOT_OBJ && rawObjValue(fieldVal)
                                ? fieldVal : NULL_VAL,
                            -1)) {
                return false;
            }
            if (kind == SLOT_FLOAT &&
                fpWorthLoading(e, code, off + 8, stop)) {
                unsigned idx = e->valueDepth - 1;
                emit(e, jaiA64LdrD(fpRegAt(e, idx), recv, base + 8));
                fpClaim(e, idx);
            } else if (kind == SLOT_BOOL) {
                emit(e, jaiA64LdrByte(pushReg(e) - 1, recv, base + 8));
            } else {
                emit(e, jaiA64LdrX(pushReg(e) - 1, recv, base + 8));
            }
        }
        off += 8;
        break;
    } while (0);
    *offp = off;
    return JIT_ARM_OK;
unarmedOpcode:
    *offp = off;
    return JIT_ARM_UNARMED;
}

bool emitSetField(Emit *e, ObjFunction *fn, const uint8_t *code, int *offp) {
    int off = *offp;
    do {
        uint32_t nameIdx = jaiReadU24(code + off + 1);
        if (e->depth < 2) return false;
        ObjClass *klass = e->stackClass[e->depth - 2];
        int recvLocal = e->stackLocal[e->depth - 2];
        if (!stackLocalCurrent(e, e->depth - 2) &&
            jitFieldReadMemoOn()) {
            recvLocal = -1;
        }

        if (e->stack[e->depth - 2] == SLOT_MAYBE_INST && klass != NULL &&
            e->valueDepth >= 2) {
            emit(e, jaiA64SubsXImm(31, xHeldIn(e, e->valueDepth - 2), 0));
            branchOnDeopt(e, JAI_A64_EQ);
        }
        unsigned rv, rr;
        SlotKind kv, kr;
        bool vIsFp = e->depth >= 1 && e->valueDepth >= 1 &&
                     e->stack[e->depth - 1] == SLOT_FLOAT &&
                     (e->fpLive & (1u << (e->valueDepth - 1))) != 0;
        unsigned dv = vIsFp ? fpHeldIn(e, e->valueDepth - 1) : 0u;
        if (vIsFp) {
            if (!popValueRaw(e, &rv, &kv)) return false;
        } else if (!popValue(e, &rv, &kv)) {
            return false;
        }
        if (!popValue(e, &rr, &kr)) return false;
        if (kr != SLOT_INST && !(kr == SLOT_MAYBE_INST && klass != NULL)) {
            return subWhy(e, "a field store into a %s", slotKindName(kr));
        }
        if (kv != SLOT_INT && kv != SLOT_FLOAT && kv != SLOT_BOOL &&
            kv != SLOT_OBJ && kv != SLOT_LIST && kv != SLOT_INST &&
            kv != SLOT_MAYBE_INST && kv != SLOT_MAYBE_OBJ &&
            kv != SLOT_NULL) {
            e->whyNot = "storing a field kind this tier cannot write";
            return false;
        }
        if (nameIdx >= (uint32_t)fn->chunk.constants.count) return false;
        Value nameVal = fn->chunk.constants.data[nameIdx];
        if (!IS_STRING(nameVal)) return false;

        if (klass == NULL) return subWhy(e, "a field store with no pinned class");
        const FieldInfo *info = jaiClassFieldInfo(klass, AS_STRING(nameVal));
        if (info == NULL || info->isStatic) {
            return subWhy(e, "`%s` is not an instance field of %s",
                          AS_STRING(nameVal)->chars,
                          klass->name != NULL ? klass->name->chars : "?");
        }

        unsigned base = (unsigned)offsetof(ObjInstance, fields) +
                        (unsigned)info->slot * (unsigned)sizeof(Value);
        bool tagHeld = (kv == SLOT_INT || kv == SLOT_FLOAT ||
                        kv == SLOT_BOOL) &&
                       knownFieldKind(e, recvLocal, info->slot) == kv;
        if (!tagHeld) {
            if (info->typeId != FIELD_KIND_INT && info->typeId != FIELD_KIND_FLOAT &&
                info->typeId != FIELD_KIND_BOOL)
                emitGCBarrier(e, rr, base, JIT_SCRATCH_A);
            emitTagFor(e, kv, rv, JIT_SCRATCH_A, JIT_SCRATCH_B);
            emit(e, jaiA64StrW(JIT_SCRATCH_A, rr, base));
        }
        if (vIsFp) emit(e, jaiA64StrD(dv, rr, base + 8));
        else       emit(e, jaiA64StrX(kv == SLOT_NULL ? 31u : rv, rr, base + 8));
        bool replayable = kv == SLOT_INT || kv == SLOT_FLOAT ||
                          kv == SLOT_BOOL || kv == SLOT_OBJ;
        recordFieldStore(e, replayable ? recvLocal : -1, info->slot, kv);
        e->wroteHeap = true;
        off += 6;
        break;
    } while (0);
    *offp = off;
    return true;
}

#endif /* __aarch64__ || __arm64__ */
