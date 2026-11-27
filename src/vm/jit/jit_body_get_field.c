// Field-read arms of the JIT opcode walk, for arm64.

#include "vm/jit/jit_arm64.h"
#include "vm/jit/jit_field_read.h"

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "vm/jit/jit_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

bool emitGetField(Emit *e, ObjFunction *fn, const uint8_t *code, int *offp,
                  int stop) {
    int off = *offp;
    do {
        uint32_t nameIdx = jaiReadU24(code + off + 1);
        if (e->depth == 0) return false;
        if (e->stack[e->depth - 1] == SLOT_VREF) {
            unsigned j = e->stackSunk[e->depth - 1] - 1u;
            e->depth--;
            if (!sinkFieldRead(e, j, fn, nameIdx, code, off + 6, stop)) {
                return false;
            }
            off += 6;
            break;
        }
        ObjClass *klass = e->stackClass[e->depth - 1];
        Value seen = e->stackSeen[e->depth - 1];
        int fromLocal = e->stackLocal[e->depth - 1];

        if (e->stack[e->depth - 1] == SLOT_OBJ &&
            IS_OBJ_TYPE(seen, OBJ_ENUM) &&
            nameIdx < (uint32_t)fn->chunk.constants.count &&
            IS_STRING(fn->chunk.constants.data[nameIdx])) {
            ObjEnum *en = (ObjEnum *)AS_OBJ(seen);
            ObjString *vname = AS_STRING(fn->chunk.constants.data[nameIdx]);
            Value shadow;
            int tag = -1;
            if (!jaiTableGetInterned(&en->methods, vname, &shadow)) {
                for (uint16_t vi = 0; vi < en->variantCount; vi++) {
                    if (en->variants[vi].name == vname ||
                        jaiStringEquals(en->variants[vi].name, vname)) {
                        tag = (int)vi;
                        break;
                    }
                }
            }
            if (tag >= 0 && en->variants[tag].arity == 0 &&
                en->variants[tag].unit != NULL) {
                ObjEnumVal *unit = en->variants[tag].unit;
                if (!e->stackPinned[e->depth - 1]) {
                    settleAll(e);
                    unsigned rcv = valueXReg(e, e->valueDepth - 1);
                    emit(e, jaiA64LdrW(JIT_SCRATCH_A, rcv,
                                       (unsigned)offsetof(Obj, type)));
                    emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, OBJ_ENUM));
                    branchOnDeopt(e, JAI_A64_NE);
                    emit(e, jaiA64LdrW(JIT_SCRATCH_A, rcv,
                                       (unsigned)offsetof(ObjEnum, shapeId)));
                    emitConst64(e, JIT_SCRATCH_B, (int64_t)en->shapeId);
                    emit(e, jaiA64SubsXReg(31, JIT_SCRATCH_A, JIT_SCRATCH_B));
                    branchOnDeopt(e, JAI_A64_NE);
                }
                unsigned droppedEnum;
                if (!popValue(e, &droppedEnum, NULL)) return false;
                if (!pushValue3(e, SLOT_OBJ, 0, NULL, OBJ_VAL(unit), -1)) {
                    return false;
                }
                e->stackUnit[e->depth - 1] = true;
                emitConst64(e, pushReg(e) - 1, (int64_t)(uintptr_t)unit);
                off += 6;
                break;
            }
        }

        if (jitStaticFieldEnabled() && e->stack[e->depth - 1] == SLOT_CLASS) {
            if (klass == NULL) {
                return subWhy(e, "a static receiver with no class pinned");
            }
            if (nameIdx >= (uint32_t)fn->chunk.constants.count) {
                return subWhy(e, "the field name is not in the pool");
            }
            Value sNameVal = fn->chunk.constants.data[nameIdx];
            if (!IS_STRING(sNameVal)) {
                return subWhy(e, "the field name is not a string");
            }
            ObjString *sname = AS_STRING(sNameVal);

            Value smethod;
            if (jitStaticMethodOn() &&
                jaiTableGetInterned(&klass->statics, sname, &smethod) &&
                IS_CLOSURE(smethod)) {
                MethodInfo smi;
                if (jaiClassRestrictedMethod(klass, sname, &smi)) {
                    return subWhy(e, "`%s.%s` is not public",
                                  klass->name ? klass->name->chars : "?",
                                  sname->chars);
                }
                JaiEntry *mslot =
                    jaiTableFindEntryInterned(&klass->statics, sname);
                if (mslot == NULL) {
                    return subWhy(e, "a static with no table entry");
                }
                settleAll(e);
                emitConst64(e, JIT_SCRATCH_D,
                            (int64_t)(uintptr_t)&klass->statics.keyVersion);
                emit(e, jaiA64LdrW(JIT_SCRATCH_C, JIT_SCRATCH_D, 0));
                emitConst64(e, JIT_SCRATCH_B,
                            (int64_t)(uint32_t)klass->statics.keyVersion);
                emit(e, jaiA64SubsXReg(31, JIT_SCRATCH_C, JIT_SCRATCH_B));
                branchOnDeopt(e, JAI_A64_NE);
                emitConst64(e, JIT_SCRATCH_D, (int64_t)(uintptr_t)mslot);
                emit(e, jaiA64LdrW(JIT_SCRATCH_C, JIT_SCRATCH_D,
                                   (unsigned)offsetof(JaiEntry, value)));
                emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_C, VAL_OBJ));
                branchOnDeopt(e, JAI_A64_NE);
                emit(e, jaiA64LdrX(JIT_SCRATCH_C, JIT_SCRATCH_D,
                                   (unsigned)offsetof(JaiEntry, value) + 8u));
                emitConst64(e, JIT_SCRATCH_B,
                            (int64_t)(uintptr_t)AS_OBJ(smethod));
                emit(e, jaiA64SubsXReg(31, JIT_SCRATCH_C, JIT_SCRATCH_B));
                branchOnDeopt(e, JAI_A64_NE);
                if (e->failed) return false;
                e->depth--;
                if (e->depth >= JIT_MAX_STACK) return false;
                e->stackShape[e->depth] = 0;
                e->stackClass[e->depth] = (ObjClass *)(void *)AS_OBJ(smethod);
                e->stackSeen[e->depth]  = smethod;
                e->stackLocal[e->depth] = -1;
                e->stackAscii[e->depth] = false;
                e->stackNullLit[e->depth] = false;
                e->stackUnit[e->depth]  = false;
                e->stackPinned[e->depth] = false;
                e->stack[e->depth++]    = SLOT_FUNC;
                off += 6;
                break;
            }

            const FieldInfo *sinfo = jaiClassFieldInfo(klass, sname);
            if (sinfo == NULL) {
                return subWhy(e, "`%s` is not a field of %s", sname->chars,
                              klass->name ? klass->name->chars : "?");
            }
            if (!sinfo->isStatic) {
                return subWhy(e, "`%s` is an instance field, not a static",
                              sname->chars);
            }

            JaiEntry *sslot = staticFieldSlot(e, klass, sname);
            if (sslot == NULL) {
                return subWhy(e, "`%s` has no static storage, or is a "
                              "second class's statics in one body",
                              sname->chars);
            }
            Value sseen = sslot->value;

            SlotKind sk = SLOT_OPAQUE;
            uint32_t sshape = 0;
            ObjClass *sfcls = NULL;
            if (!globalKind(sseen, &sk, &sshape, &sfcls)) {
                return subWhy(e, "static `%s` is a kind this tier cannot "
                              "hold", sname->chars);
            }

            unsigned dst = valueXReg(e, e->valueDepth);
            unsigned stag = sk == SLOT_INT   ? VAL_INT
                          : sk == SLOT_FLOAT ? VAL_FLOAT
                          : sk == SLOT_BOOL  ? VAL_BOOL
                                             : VAL_OBJ;

            emitStaticsGuard(e);
            emitConst64(e, JIT_SCRATCH_D, (int64_t)(uintptr_t)sslot);
            emit(e, jaiA64LdrW(JIT_SCRATCH_C, JIT_SCRATCH_D,
                               (unsigned)offsetof(JaiEntry, value)));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_C, stag));
            branchOnDeopt(e, JAI_A64_NE);
            emit(e, jaiA64LdrX(JIT_SCRATCH_C, JIT_SCRATCH_D,
                               (unsigned)offsetof(JaiEntry, value) + 8u));
            if (sk == SLOT_INST || sk == SLOT_LIST) {
                emit(e, jaiA64LdrByte(JIT_SCRATCH_B, JIT_SCRATCH_C,
                                      (unsigned)offsetof(Obj, type)));
                emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_B,
                                       sk == SLOT_INST ? OBJ_INSTANCE
                                                        : OBJ_LIST));
                branchOnDeopt(e, JAI_A64_NE);
            }
            if (sk == SLOT_INST) {
                emit(e, jaiA64LdrX(JIT_SCRATCH_B, JIT_SCRATCH_C,
                                   (unsigned)offsetof(ObjInstance, klass)));
                emit(e, jaiA64LdrW(JIT_SCRATCH_B, JIT_SCRATCH_B,
                                   (unsigned)offsetof(ObjClass, shapeId)));
                emitConst64(e, JIT_SCRATCH_A, (int64_t)sshape);
                emit(e, jaiA64SubsX(31, JIT_SCRATCH_B, JIT_SCRATCH_A));
                branchOnDeopt(e, JAI_A64_NE);
            }

            e->depth--;
            if (!pushValue3(e, sk, sshape, sfcls, sseen, -1)) return false;
            emit(e, jaiA64MovX(dst, JIT_SCRATCH_C));
            off += 6;
            break;
        }

        if (moduleFieldOn() && IS_MODULE(seen) &&
            nameIdx < (uint32_t)fn->chunk.constants.count &&
            IS_STRING(fn->chunk.constants.data[nameIdx])) {
            ObjString *mname = AS_STRING(fn->chunk.constants.data[nameIdx]);
            JaiEntry *mslot = moduleMemberSlot(e, AS_MODULE(seen), mname);
            Value held = (mslot != NULL) ? mslot->value : NULL_VAL;
            SlotKind mk = SLOT_OPAQUE;
            unsigned mtag = VAL_OBJ;
            if (mslot != NULL) {
                if (IS_INT(held))        { mk = SLOT_INT;   mtag = VAL_INT; }
                else if (IS_FLOAT(held)) { mk = SLOT_FLOAT; mtag = VAL_FLOAT; }
                else if (IS_BOOL(held))  { mk = SLOT_BOOL;  mtag = VAL_BOOL; }
            }
            if (mk != SLOT_OPAQUE) {
                emitModuleGuard(e);
                unsigned mdrop;
                if (!popValue(e, &mdrop, NULL)) return false;
                if (!pushValue3(e, mk, 0, NULL, held, -1)) return false;
                unsigned mrd = pushReg(e) - 1;
                emitConst64(e, JIT_SCRATCH_D, (int64_t)(uintptr_t)mslot);
                emit(e, jaiA64LdrW(JIT_SCRATCH_A, JIT_SCRATCH_D,
                                   (unsigned)offsetof(JaiEntry, value)));
                emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, mtag));
                branchOnDeopt(e, JAI_A64_NE);
                if (mk == SLOT_BOOL) {
                    emit(e, jaiA64LdrByte(mrd, JIT_SCRATCH_D,
                                          (unsigned)offsetof(JaiEntry, value) + 8u));
                } else {
                    emit(e, jaiA64LdrX(mrd, JIT_SCRATCH_D,
                                       (unsigned)offsetof(JaiEntry, value) + 8u));
                }
                off += 6;
                break;
            }
        }
        if (e->stack[e->depth - 1] != SLOT_INST &&
            e->stack[e->depth - 1] != SLOT_MAYBE_INST) {
            return subWhy(e, "a receiver of kind %s, not an instance",
                          slotKindName(e->stack[e->depth - 1]));
        }
        if (klass == NULL) {
            return subWhy(e, "an instance receiver with no class pinned");
        }
        if (e->stack[e->depth - 1] == SLOT_MAYBE_INST) {
            emit(e, jaiA64SubsXImm(31, valueXReg(e, e->valueDepth - 1), 0));
            branchOnDeopt(e, JAI_A64_EQ);
        }
        if (nameIdx >= (uint32_t)fn->chunk.constants.count) {
            return subWhy(e, "the field name is not in the pool");
        }
        Value nameVal = fn->chunk.constants.data[nameIdx];
        if (!IS_STRING(nameVal)) {
            return subWhy(e, "the field name is not a string");
        }

        const FieldInfo *info = jaiClassFieldInfo(klass, AS_STRING(nameVal));
        if (info == NULL) {
            return subWhy(e, "`%s` is not a field of %s",
                          AS_STRING(nameVal)->chars,
                          klass->name ? klass->name->chars : "that class");
        }
        if (info->isStatic) {
            return subWhy(e, "`%s` is a static, not an instance field",
                          AS_STRING(nameVal)->chars);
        }
        if (!IS_INSTANCE(seen)) {
            SlotKind dkind;
            unsigned dtag;
            if (!jitDeclaredFieldKindEnabled() ||
                !declaredScalarFieldKind(info->typeId, &dkind, &dtag)) {
                return subWhy(e,
                    "no live receiver to read `%s` off, and its declared "
                    "kind (%u) is not one this predicts",
                    AS_STRING(nameVal)->chars, (unsigned)info->typeId);
            }
            unsigned dbase = (unsigned)offsetof(ObjInstance, fields) +
                             (unsigned)info->slot * (unsigned)sizeof(Value);
            unsigned drr = valueXReg(e, e->valueDepth - 1);
            emit(e, jaiA64LdrW(JIT_SCRATCH_A, drr, dbase));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, dtag));
            branchOnDeopt(e, JAI_A64_NE);
            Value dprobe = NULL_VAL;
            if (dkind == SLOT_LIST || info->typeId == FIELD_KIND_STR ||
                info->typeId == FIELD_KIND_DICT) {
                unsigned want = dkind == SLOT_LIST ? (unsigned)OBJ_LIST
                              : info->typeId == FIELD_KIND_DICT
                                    ? (unsigned)OBJ_DICT
                                    : (unsigned)OBJ_STRING;
                emit(e, jaiA64LdrX(JIT_SCRATCH_B, drr, dbase + 8));
                emit(e, jaiA64LdrW(JIT_SCRATCH_A, JIT_SCRATCH_B,
                                   (unsigned)offsetof(Obj, type)));
                emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, want));
                branchOnDeopt(e, JAI_A64_NE);
                if (want == (unsigned)OBJ_STRING) {
                    ObjString *empty = jaiStringIntern("", 0);
                    if (empty == NULL) return false;
                    dprobe = OBJ_VAL((Obj *)empty);
                } else if (want == (unsigned)OBJ_DICT) {
                    ObjDict *probe = jitDictExemplar();
                    if (probe == NULL) return false;
                    dprobe = OBJ_VAL((Obj *)probe);
                }
            }
            unsigned dpopped;
            SlotKind dkr;
            if (!popValue(e, &dpopped, &dkr)) return false;
            if (!pushValue3(e, dkind, 0, NULL, dprobe, -1)) return false;
            if (!IS_NULL(dprobe)) {
                e->stackObjType[e->depth - 1] =
                    (uint8_t)(OBJ_TYPE(dprobe) + 1);
            }
            if (dkind == SLOT_FLOAT &&
                fpWorthLoading(e, code, off + 6, stop)) {
                unsigned idx = e->valueDepth - 1;
                emit(e, jaiA64LdrD(fpRegAt(e, idx), drr, dbase + 8));
                fpClaim(e, idx);
            } else if (dkind == SLOT_BOOL) {
                emit(e, jaiA64LdrByte(pushReg(e) - 1, drr, dbase + 8));
            } else {
                emit(e, jaiA64LdrX(pushReg(e) - 1, drr, dbase + 8));
            }
            off += 6;
            break;
        }
        ObjInstance *inst = AS_INSTANCE(seen);
        if (info->slot >= inst->fieldCount) {
            return subWhy(e, "the sampled instance has fewer fields than "
                             "its class declares");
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
                                         : klass;
            if (fcls == NULL) {
                return subWhy(e, "a nullable field with no class to guard");
            }
        }
        else if (IS_LIST(fieldVal))     { kind = SLOT_LIST; tag = VAL_OBJ; }
        else if (IS_BOOL(fieldVal)) { kind = SLOT_BOOL; tag = VAL_BOOL; }
        else if (rawObjValue(fieldVal)) { kind = SLOT_OBJ;  tag = VAL_OBJ; }
        else {
            return subWhy(e, "a field holding %s, which has no arm",
                          jaiTypeNameStatic(fieldVal));
        }

        unsigned fbase = (unsigned)offsetof(ObjInstance, fields) +
                         (unsigned)info->slot * (unsigned)sizeof(Value);
        unsigned rr = valueXReg(e, e->valueDepth - 1);
        SlotKind already = knownFieldKind(
            e, (stackLocalCurrent(e, e->depth - 1) || !jitFieldReadMemoOn())
                   ? fromLocal : -1,
            info->slot);
        if (kind == SLOT_MAYBE_INST) {
            emit(e, jaiA64LdrW(JIT_SCRATCH_A, rr, fbase));
            emit(e, jaiA64LdrX(JIT_SCRATCH_D, rr, fbase + 8));
            emit(e, jaiA64MovzX(JIT_SCRATCH_B, 0, 0));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, VAL_OBJ));
            emit(e, jaiA64CselX(JIT_SCRATCH_D, JIT_SCRATCH_D,
                                JIT_SCRATCH_B, JAI_A64_EQ));
            emit(e, jaiA64CselX(JIT_SCRATCH_B, JIT_SCRATCH_B,
                                JIT_SCRATCH_A, JAI_A64_EQ));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_B, 0));
            branchOnDeopt(e, JAI_A64_NE);

            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_D, 0));
            emit(e, jaiA64CselX(JIT_SCRATCH_B, rr, JIT_SCRATCH_D,
                                JAI_A64_EQ));
            emit(e, jaiA64LdrW(JIT_SCRATCH_A, JIT_SCRATCH_B,
                               (unsigned)offsetof(Obj, type)));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, OBJ_INSTANCE));
            branchOnDeopt(e, JAI_A64_NE);

            emit(e, jaiA64LdrX(JIT_SCRATCH_A, JIT_SCRATCH_B,
                               (unsigned)offsetof(ObjInstance, klass)));
            emitConst64(e, JIT_SCRATCH_B, (int64_t)(uintptr_t)fcls);
            if (fcls != klass) {
                emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_D, 0));
                emit(e, jaiA64CselX(JIT_SCRATCH_A, JIT_SCRATCH_B,
                                    JIT_SCRATCH_A, JAI_A64_EQ));
            }
            emit(e, jaiA64SubsXReg(31, JIT_SCRATCH_A, JIT_SCRATCH_B));
            branchOnDeopt(e, JAI_A64_NE);
        } else if (already != SLOT_SELF) {
            kind = already;
        } else {
            emit(e, jaiA64LdrW(JIT_SCRATCH_A, rr, fbase));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, tag));
            branchOnDeopt(e, JAI_A64_NE);
            if (stackLocalCurrent(e, e->depth - 1)) {
                recordFieldRead(e, fromLocal, info->slot, kind);
            }
            if (kind == SLOT_LIST) {
                emit(e, jaiA64LdrX(JIT_SCRATCH_D, rr, fbase + 8));
                emit(e, jaiA64LdrW(JIT_SCRATCH_A, JIT_SCRATCH_D,
                                   (unsigned)offsetof(Obj, type)));
                emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, OBJ_LIST));
                branchOnDeopt(e, JAI_A64_NE);
            }
        }
        unsigned popped;
        SlotKind kr;
        if (!popValue(e, &popped, &kr)) return false;
        if (kind == SLOT_MAYBE_INST) {
            if (!pushValue3(e, kind, fcls->shapeId, fcls,
                            IS_INSTANCE(fieldVal) ? fieldVal : NULL_VAL,
                            -1)) {
                return false;
            }
            emit(e, jaiA64MovX(pushReg(e) - 1, JIT_SCRATCH_D));
        } else {
            if (!pushValue3(e, kind, 0, NULL,
                            (kind == SLOT_OBJ && rawObjValue(fieldVal)) ||
                                    (kind == SLOT_LIST && IS_LIST(fieldVal))
                                ? fieldVal : NULL_VAL,
                            -1)) {
                return false;
            }
            if (kind == SLOT_FLOAT && fpWorthLoading(e, code, off + 6, stop)) {
                unsigned idx = e->valueDepth - 1;
                emit(e, jaiA64LdrD(fpRegAt(e, idx), rr, fbase + 8));
                fpClaim(e, idx);
            } else if (kind == SLOT_BOOL) {
                emit(e, jaiA64LdrByte(pushReg(e) - 1, rr, fbase + 8));
            } else {
                emit(e, jaiA64LdrX(pushReg(e) - 1, rr, fbase + 8));
            }
        }
        off += 6;
        break;
    } while (0);
    *offp = off;
    return true;
}

#endif
