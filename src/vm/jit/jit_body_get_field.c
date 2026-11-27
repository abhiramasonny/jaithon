/* jit_body_get_field.c -- the field-read arm of the opcode walk. */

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
        /* Same as OP_GET_FIELD_LOCAL, but the receiver arrives on the
         * operand stack -- which is what a compound assignment emits,
         * since it pushes the receiver twice. */
        uint32_t nameIdx = jaiReadU24(code + off + 1);
        if (e->depth == 0) return false;
        /* A field of a sunk instance (jit_sink.c): the reference holds no
         * register, so dropping it emits nothing. */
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

        /* `Enum.Variant` for a payload-less variant, folded to the one
         * value that variant will ever have (EnumVariant::unit, made on
         * first mention and shared from then on so that `is` keeps
         * meaning identity). Without it the receiver is a global enum,
         * which globalKind classifies SLOT_OBJ, and the SLOT_INST
         * requirement below declined the whole enclosing function.
         *
         * The guard is the enum's shapeId, not its address: shapeId comes
         * from a monotonic counter precisely so that a freed enum whose
         * address is reused cannot be mistaken for the original, which is
         * what makes baking `unit` as a constant safe. `rcv` holds this
         * iteration's load of the global, so reading through it touches a
         * live object.
         *
         * The methods table is consulted first because enumMember does:
         * a method may shadow a variant name, and folding past that would
         * change what the program means.
         *
         * MEASURED. A loop dispatching on `k == Kind.X` over a token list
         * went 654 ms to 62 ms (10.5x, best of five alternating), and a
         * bare `Color.Red`/`Color.Green` compare loop 208 ms to 31 ms:
         * before this the whole loop was interpreted, and this was the
         * tier's single largest refusal on the self-hosted front end --
         * 189 distinct declining sites against 90 for the next reason,
         * the declined list being the whole of the lexer and the parser.
         *
         * RULED OUT: the front end itself does not get faster. It drops
         * 594 distinct declines to 540 and 469M interpreted instructions
         * to 459M (-2.0%), and 56 parser functions newly compile, but
         * `check` over ten large sources measured 3253 ms against 3253 ms
         * and `fmt --check lib` 3514 against 3471 -- both inside the
         * run-to-run spread. The functions that hold the time
         * (_parse_expression, _scan_punct, _punct_kind, keyword_lookup)
         * clear this refusal only to stop at the next one. Kept for the
         * loops it does unblock and as the prerequisite for that work,
         * not as a win on the compiler.
         *
         * REACH. Only an operand-stack enum receiver, which in practice
         * means a global: `Kind.X` written against a module-level enum.
         * The same mention through a LOCAL holding the enum arrives at
         * OP_GET_FIELD_LOCAL, which has no fold and still declines. That
         * is the next site, and the arm here ports to it unchanged. */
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
                /* A PINNED receiver is a compile-time constant that
                 * OP_GET_GLOBAL resolved out of the module and that
                 * ObjModule::version already covers, so both guards below have
                 * nothing left to prove and the deopt records they cost are
                 * pure loss. That is not a micro-saving: at four records a site
                 * `lexer._punct_kind`'s 51 `TokenKind.X` reads needed 316
                 * against a cap of 160, so the body did not compile at all. */
                if (!e->stackPinned[e->depth - 1]) {
                    /* This path guards, so nothing may still be deferred. */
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

        /* `Klass.STATIC_NAME`: a static field read off a class object
         * known at compile time. The receiver came from OP_GET_GLOBAL's
         * `globalClass` arm (the only producer of SLOT_CLASS -- see its
         * comment: "resolved now and pinned by the module version check
         * at entry" and "occupies no register, baked into the call
         * sequence"), so `klass` here is not a guess.
         *
         * What is NOT known at compile time is the static's VALUE: it
         * lives in `klass->statics`, a plain JaiTable exactly like a
         * module's globals table, reassignable at any point after class
         * definition (see staticFieldSlot's comment -- `isLet` is not
         * enforced by the interpreter or the checker for a static, only
         * for an INSTANCE field written through `self`). So this reads it
         * the same way OP_GET_GLOBAL reads a plain module global BY
         * ADDRESS: the JaiEntry* is baked, and two guards (the table
         * hasn't rehashed, the value still has the kind observed at
         * compile time) stand between the load and trusting it. A wrong
         * guess, or a rebind between compile and this call, deopts; nothing
         * here can return a stale or mistyped answer.
         *
         * REACH. `TokenFlags.AFTER_NEWLINE` in Lexer._push
         * (lib/jaithon/compile/lexer.jai) -- 10/10 attempts hit this
         * exact gap with no secondary reason (docs/agents/fix-1.md). */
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

            /* `Klass.static_fn` read as a VALUE. `return Span.none()` is
             * OP_GET_FIELD + OP_TAIL_CALL, not the OP_INVOKE emitClassCall
             * speaks, so the static that every `-> Span` default reaches
             * stopped `_default_field` with "`none` is not a field of
             * Span" once its returns had merged. The closure becomes a
             * SLOT_FUNC entry exactly as OP_GET_GLOBAL makes one for a
             * module function -- no register, the value baked -- behind
             * emitClassCall's own three guards (the statics table has not
             * rehashed, the tag, the pointer), so the call that follows
             * takes emitGlobalCall's path with everything it checks. The
             * same visibility rule as emitClassCall: a non-public static
             * would skip the check the interpreter makes per call. */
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
                /* emitClassCall's guard, not emitStaticsGuard: that one
                 * reads the table staticFieldSlot pinned for this body, and
                 * this arm pins nothing -- it compares the class's own
                 * keyVersion against the value baked now, so a second
                 * class's static in the same body is not a refusal here. */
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
                /* The class held no register; dropping it is the whole of
                 * popping it, and the function entry holds none either. */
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

            /* Named ahead of the guards, same reason as OP_GET_GLOBAL's
             * BY-ADDRESS arm: they run against the model as it is now. */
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

            /* The receiver held no register (SLOT_CLASS -- see its
             * comment on the enum): dropping it is the whole of popping
             * it. popValue would refuse it via holdsRegister. */
            e->depth--;
            if (!pushValue3(e, sk, sshape, sfcls, sseen, -1)) return false;
            emit(e, jaiA64MovX(dst, JIT_SCRATCH_C));
            off += 6;
            break;
        }

        /* And, as at the local-receiver arm, a maybe-instance reads like an
         * instance once known not-null -- which is what `a.b.c` needs, since
         * `.b` came back SLOT_MAYBE_INST and `.c` wants a receiver.
         *
         * This arm and the SLOT_MAYBE_INST field arm below were the two
         * halves of the same hole: the whole chain `a.b.c.d.v` declined its
         * enclosing loop, and it now compiles. Measured on a loop reading
         * one four-deep chain per iteration, alternating old/new binaries
         * and warmed by the clock, best of five each: 0.4356 s -> 0.1107 s,
         * 3.9x. What did NOT move is a self-hosted compile (`check` over
         * parser.jai + emit.jai): 1.4253 s -> 1.4353 s, inside the 2% a
         * base-against-base control shows -- only eleven of the compiler's
         * bodies decline for these two reasons. The enum receiver that stops
         * 110 more of them is the arm directly above, and it did not move
         * the compile either. */
        /* `module.MEMBER`. The receiver is a module the walk has a live
         * sample of, which is every imported module: OP_GET_GLOBAL just
         * read it out of this body's own globals. Reading a constant off
         * one used to decline the whole function. */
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
                /* Objects are deliberately left out. A module member that
                 * is a closure, class or native is a CALLEE, and the arms
                 * that bake one by value rely on ObjModule::version, which
                 * only retires a form at its next entry -- handing one out
                 * through this path would be a wrong answer rather than a
                 * decline. Scalars are inert and have no such problem. */
            }
            if (mk != SLOT_OPAQUE) {
                emitModuleGuard(e);
                unsigned mdrop;
                if (!popValue(e, &mdrop, NULL)) return false;
                if (!pushValue3(e, mk, 0, NULL, held, -1)) return false;
                unsigned mrd = pushReg(e) - 1;
                emitConst64(e, JIT_SCRATCH_D, (int64_t)(uintptr_t)mslot);
                /* The tag is re-checked every read: a module global is
                 * assignable, so `math.PI = 3` must deoptimise rather than
                 * hand back the old kind's payload. */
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
            /* No sample to classify the field from. The commonest cause
             * is a receiver OP_INVOKE itself predicted: `klass` came from
             * observedReturnKind's shape (or a compiled callee's
             * jitReturnShape) by way of jaiClassForShape, which pins the
             * class exactly, but pushValue leaves `seen` at NULL_VAL
             * because there is no actual instance behind a prediction,
             * only a shape id -- `self._peek().kind`, `self._chunk().depth`
             * and every other zero-arg-accessor-then-field-read chain in
             * the self-hosted front end is this shape, and it declined
             * outright before this arm existed. See declaredScalarFieldKind
             * for why only a scalar can be predicted from here. */
            SlotKind dkind;
            unsigned dtag;
            if (!jitDeclaredFieldKindEnabled() ||
                !declaredScalarFieldKind(info->typeId, &dkind, &dtag)) {
                /* The declared kind is NAMED, because which one it is
                 * decides the work: a scalar wants a row in
                 * declaredScalarFieldKind, an ANY wants nothing at all,
                 * and the census could not tell them apart. */
                return subWhy(e,
                    "no live receiver to read `%s` off, and its declared "
                    "kind (%u) is not one this predicts",
                    AS_STRING(nameVal)->chars, (unsigned)info->typeId);
            }
            unsigned dbase = (unsigned)offsetof(ObjInstance, fields) +
                             (unsigned)info->slot * (unsigned)sizeof(Value);
            unsigned drr = valueXReg(e, e->valueDepth - 1);
            /* Guard BEFORE the receiver comes off the model, as the
             * sampled path below does: a deopt here resumes at this
             * instruction, and the interpreter's stack still has the
             * receiver on it. */
            emit(e, jaiA64LdrW(JIT_SCRATCH_A, drr, dbase));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, dtag));
            branchOnDeopt(e, JAI_A64_NE);
            Value dprobe = NULL_VAL;
            if (dkind == SLOT_LIST || info->typeId == FIELD_KIND_STR ||
                info->typeId == FIELD_KIND_DICT) {
                /* VAL_OBJ said "a heap object" and no more. Prove the
                 * actual type before the entry claims to be one, or the
                 * next arm reads ObjList's count out of a string's header
                 * -- the hole that segfaulted the VM through the
                 * dict-index arm. */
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
                    /* A probe, not an observation: the arms below ask
                     * `stringOperand`, which reads the SAMPLE rather than
                     * the kind, so a string entry without one is a string
                     * nothing can do anything with. The guard just emitted
                     * is what makes the probe honest -- it chooses an arm
                     * and never removes a check. Same device the invoke
                     * arm uses for a receiver it knows only the type of. */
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
                /* One byte, for the reason given at the local-receiver
                 * arm: BOOL_VAL writes only the union's bool member. */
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
        /* A nullable instance field, same guess and same guards as the
         * local-receiver arm: a leaf's null has no class to read, so the
         * receiver's own class stands in and the class guard below deopts
         * if that was wrong. Without this arm `rawObjValue` (which excludes
         * OBJ_INSTANCE) let an instance-valued field fall off the end of
         * the chain and decline the whole function. */
        else if (IS_INSTANCE(fieldVal) || IS_NULL(fieldVal)) {
            kind = SLOT_MAYBE_INST;
            tag  = VAL_OBJ;
            fcls = IS_INSTANCE(fieldVal) ? AS_INSTANCE(fieldVal)->klass
                                         : klass;
            if (fcls == NULL) {
                return subWhy(e, "a nullable field with no class to guard");
            }
        }
        /* As in OP_GET_FIELD_LOCAL: an object-typed field is held raw
         * rather than declining the enclosing function, and a list earns
         * the stronger kind at the price of an OBJ_LIST check. */
        else if (IS_LIST(fieldVal))     { kind = SLOT_LIST; tag = VAL_OBJ; }
        /* A bool field. Most classes carry one, and without this arm the
         * whole enclosing function declined -- `_check_live` in jaicv's
         * cascade is a method whose only field read is a bool, and it cost
         * 107 ms against 11.8 ms for the byte-identical method over an int
         * field. The load below is a `ldrb`, because BOOL_VAL writes only
         * the union's one-byte member. */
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
            /* The same three guards the local arm emits, branch-free by the
             * same trick: a null payload redirects the loads at the receiver,
             * which the entry check above has already proved is a live
             * instance, so nothing ever dereferences zero. All of it stands
             * before the receiver comes off the model, since every deopt
             * here resumes at this instruction with it still on the stack. */
            emit(e, jaiA64LdrW(JIT_SCRATCH_A, rr, fbase));       /* tag */
            emit(e, jaiA64LdrX(JIT_SCRATCH_D, rr, fbase + 8));   /* value */
            emit(e, jaiA64MovzX(JIT_SCRATCH_B, 0, 0));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, VAL_OBJ));
            emit(e, jaiA64CselX(JIT_SCRATCH_D, JIT_SCRATCH_D,
                                JIT_SCRATCH_B, JAI_A64_EQ));
            emit(e, jaiA64CselX(JIT_SCRATCH_B, JIT_SCRATCH_B,
                                JIT_SCRATCH_A, JAI_A64_EQ));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_B, 0));
            branchOnDeopt(e, JAI_A64_NE);      /* neither object nor null */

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
            /* Guard BEFORE the receiver comes off the model: a deopt here
             * resumes at this instruction, and the interpreter's stack
             * still has the receiver on it. */
            emit(e, jaiA64LdrW(JIT_SCRATCH_A, rr, fbase));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, tag));
            branchOnDeopt(e, JAI_A64_NE);
            if (stackLocalCurrent(e, e->depth - 1)) {
                recordFieldRead(e, fromLocal, info->slot, kind);
            }
            /* And that it is a list, not merely an object -- same reason as
             * in OP_GET_FIELD_LOCAL, and likewise while the receiver is
             * still on the model, since this guard resumes here too. */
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
            /* Already in hand: the guards above loaded the payload (or a
             * zero) into D, so there is nothing left to read. */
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
                /* One byte, for the reason given at the local-receiver arm. */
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

#endif /* __aarch64__ || __arm64__ */
