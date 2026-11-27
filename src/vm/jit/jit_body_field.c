/* jit_body_field.c -- the local field read, field write and type-guard arms of
 * the opcode walk. */

#include "vm/jit/jit_arm64.h"
#include "vm/jit/jit_field_read.h"

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "vm/jit/jit_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

/* JAITHON_JIT_STR_GUARD=0 puts back the refusal "a `str` guard on a object",
 * for a one-binary A/B of the arm below. */
static bool jitStrGuard(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_STR_GUARD");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

/* Whether the module rebinds a builtin type name to a class, trait or enum.
 * valueMatchesType (vm_class.c) resolves a guard's name through the frame's
 * module before it falls back to the value's own type name, so `class dict`
 * at module level makes `-> dict` reject a builtin dict; every arm below that
 * reasons from the NAME would wave it through. Checked at compile time only:
 * defining or rebinding such a global bumps ObjModule::version, which retires
 * this form. */
static bool builtinTypeNameShadowed(const ObjFunction *fn, const char *tn) {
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

bool emitTypeGuard(Emit *e, ObjFunction *fn, const uint8_t *code, int *offp)
{
    int off = *offp;
    do {
        /* A declared boundary (parameter or return type). The kind is already known here, so the guard is
         * either nothing at all or the int-to-float widening the interpreter does at the same place (spec 2.2). Anything the kinds can't settle is declined, not guessed: `evalA` in spectral was refused outright for want of this. */
        uint32_t idx = jaiReadU24(code + off + 1);
        if (idx >= (uint32_t)fn->chunk.constants.count) return false;
        Value t = fn->chunk.constants.data[idx];
        if (!IS_STRING(t)) return false;
        if (e->depth == 0) return false;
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
            /* A declared `list` boundary on a value the model has only as
             * "some heap object". Unlike the cases below this one is not a
             * no-op: it NARROWS. Proving OBJ_LIST here turns the entry into
             * a SLOT_LIST, and every list arm downstream -- indexing,
             * iteration, `len` -- asks for exactly that.
             *
             * The guard is what makes the narrowing honest. VAL_OBJ covers
             * every heap object, so without the Obj.type check the next arm
             * would read ObjList's header off whatever this is, which is
             * the hole that segfaulted the VM through the dict-index arm.
             *
             * A deopt here resumes AT this instruction with the operand
             * still on the interpreter's stack, so a miss costs nothing
             * beyond the exit.
             *
             * WORTH ZERO ON ITS OWN, and recorded as such: it takes the
             * "a `list` guard on a object" refusal in the jaicv benchmark
             * from four to none, and `min_enclosing_circle`'s attributed
             * interpreted work does not move -- the body goes from
             * declining HERE to declining one instruction later, at
             * `OP_GET_INDEX: the container has kind int, not list`, after
             * which JAI_JIT_CHAIN says it compiles. Kept because it is six
             * guarded lines that narrow rather than guess, and because the
             * link it exposes is the one being worked next. */
            unsigned gr = valueXReg(e, e->valueDepth - 1);
            emit(e, jaiA64LdrW(JIT_SCRATCH_A, gr,
                               (unsigned)offsetof(Obj, type)));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, OBJ_LIST));
            branchOnDeopt(e, JAI_A64_NE);
            e->stack[e->depth - 1] = SLOT_LIST;
        } else if (jitAnyGuard() && strcmp(tn, "list") == 0 &&
                   k == SLOT_LIST) {
            /* SLOT_LIST is a guarded fact, not a hope: every arm that puts
             * one on the stack has already proved OBJ_LIST, because VAL_OBJ
             * covers every heap object and the shared return path says so
             * in as many words. `jaiTypeNameStatic` calls an ObjList "list"
             * (value.c), which is the name this guard compares against, so
             * there is nothing left to check.
             *
             * All of these arms reason from the type NAME, which is why
             * builtinTypeNameShadowed declines up front when the module
             * binds that name to a class of its own. */
        } else if (jitAnyGuard() && k == SLOT_INST &&
                   e->stackClass[e->depth - 1] != NULL &&
                   e->stackClass[e->depth - 1]->name != NULL &&
                   strcmp(e->stackClass[e->depth - 1]->name->chars, tn) == 0) {
            /* The pinned class IS the one the boundary names. Like
             * SLOT_LIST this is a guarded fact -- every arm that puts a
             * SLOT_INST on the stack with a class pinned has emitted the
             * shapeId check that proves it -- so the guard has nothing left
             * to do.
             *
             * An exact name match is sufficient, not necessary:
             * jaiValueMatchesType also accepts a subclass and a trait
             * implementer, so anything this does not recognise still
             * declines rather than being waved through. The names that
             * turn up are `Tensor`, `Mat` and `NDArray` -- the ML packages
             * annotate their boundaries, so one of these sat in the middle
             * of a hot body and declined all of it. */
        } else if (jitStrGuard() && k == SLOT_OBJ &&
                   (strcmp(tn, "str") == 0 || strcmp(tn, "dict") == 0)) {
            /* A declared `str` or `dict` boundary on "some heap object" -- a
             * function returning what `str(n)` gave it, or the dict it built.
             * The `list` arm above is the model: one Obj.type check and a
             * deopt that resumes here with the operand still on the
             * interpreter's stack, where a mismatch raises the TypeError it
             * owes. Emitted even when stackObjType already names the type,
             * because that is a PREDICTION -- an invoke's from its site's
             * feedback -- and a guard is a semantic check, not a hint; only
             * a character from the ASCII table, which is a string by
             * construction, skips it. A module that rebinds `str` or `dict`
             * to a class has already declined, in builtinTypeNameShadowed. */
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
            /* `any` is satisfied by every value, so this guard is a no-op
             * for every kind -- not a narrowing the tier is guessing at.
             * jaiValueMatchesType returns true for the name "any" before
             * looking at the subject at all (vm.c), which is what makes
             * emitting nothing here the same thing the interpreter does.
             *
             * It is common enough to matter because `dict[str, any]` is how
             * this compiler carries AST records: a parameter or return
             * declared `any` put one of these in the middle of a body and
             * declined all of it. */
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

        /* A sunk local's field is a load from its home (jit_sink.c). */
        if (slot <= JIT_MAX_SLOTS && e->sinkOf[slot] != 0) {
            if (!sinkFieldRead(e, e->sinkOf[slot] - 1u, fn, nameIdx,
                               code, off + 8, stop)) {
                return JIT_ARM_REFUSED;
            }
            off += 8;
            break;
        }

        /* A maybe-instance reads like an instance once known not-null. The program has usually just tested
         * it (`if node == null { return 0 }`) but the tier doesn't track that, so the guard stands and costs one compare against zero; a null arriving for real just deopts. */
        if (e->localKind[slot] != SLOT_INST &&
            e->localKind[slot] != SLOT_MAYBE_INST) {
            return subWhy(e, "receiver local %u has kind %s, not instance",
                          slot, slotKindName(e->localKind[slot]));
        }
        if (e->localClass[slot] == NULL) {
            return subWhy(e, "receiver local %u has no pinned class", slot);
        }
        /* The name is resolved BEFORE the receiver guard is emitted, so
         * that a name this arm cannot read reaches `unarmedOpcode` with
         * nothing half-emitted -- the unarmed path takes over at the start
         * of an instruction. */
        if (nameIdx >= (uint32_t)fn->chunk.constants.count) {
            return subWhy(e, "the field name is not in the pool");
        }
        Value nameVal = fn->chunk.constants.data[nameIdx];
        if (!IS_STRING(nameVal)) return subWhy(e, "the field name is not a string");

        const FieldInfo *info =
            jaiClassFieldInfo(e->localClass[slot], AS_STRING(nameVal));
        /* The commonest of the four by a wide margin, and the one that
         * reads as a puzzle without being named: `self.method` is a METHOD,
         * and jaiClassFieldInfo only knows fields, so every
         * `return self.m(x)` written as a value lands here.
         *
         * It is 88 of resolve.jai's 104 OP_GET_FIELD_LOCAL declines, and
         * every one is the same shape: a keyword call to a private method,
         * `self._error(code, start, end, msg, help: "...")`. A keyword
         * argument rules out OP_INVOKE, so codegen has to materialise the
         * callee, and reading a method name as a value lands here.
         *
         * Those calls are on ERROR paths -- the lexer reaching a malformed
         * token -- which is what makes the unarmed path the right answer
         * rather than a decline, and the same reason OP_GET_GLOBAL takes it
         * for `throw ValueError(...)`. Softening a HOT refusal is a loss:
         * the same change on OP_GET_INDEX's `d[k]` measured 18% slower,
         * because a body that deopts every iteration costs more than one
         * that is simply interpreted. Cold is the whole condition.
         *
         * `!e->osr` is the same rule again, and measured too: inside a loop
         * nothing is cold. Dropping that guard compiles six MORE bodies in
         * resolve.jai (277 -> 283) and cancels the win -- 0.272s becomes
         * 0.274-0.294s against 0.274-0.284s for the hard refusal, where the
         * non-OSR-only form was a clean 3%. A loop that deopts inside
         * itself pays the entry and the exit every iteration. */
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

        /* Field type is read off the LIVE receiver, so the tier specialises to what the program actually
         * stores rather than a declaration -- only possible for a parameter (hence the arity cap above): a local assigned further in has no value yet to look at. */
        Value seen = seenLocal(e, slot);
        if (!IS_INSTANCE(seen)) {
            /* No sample -- but the DECLARATION may still say enough, and
             * the receiver is a proven instance either way: localKind is
             * SLOT_INST or SLOT_MAYBE_INST with a pinned class, and the
             * null check above has already run. Only the field's own kind
             * was missing.
             *
             * The sibling arm at OP_GET_FIELD has had this since the
             * accessor-then-field-read chain was fixed; this one did not,
             * and the asymmetry was worth **5.2% of parser.jai's
             * interpreted work** by exact attribution -- the largest single
             * reason left once the declared-ANY fields were given a code.
             *
             * Everything below is the same shape as there: the tag is
             * guarded, a list or str is proved by Obj.type as well because
             * VAL_OBJ is every heap object, and a str carries an interned
             * empty string as a sample so the arms downstream that ask
             * `stringOperand` can fire. */
            SlotKind lkind;
            unsigned ltag;
            if (!jitDeclaredFieldKindEnabled() ||
                !declaredScalarFieldKind(info->typeId, &lkind, &ltag)) {
                /* Nothing to sample and nothing declared: the measuring
                 * walk reached this read without a live instance in the
                 * receiver's local, so there is no kind to predict.
                 * Interpreted from here rather than the whole body declined
                 * -- the soft rule the `not a field` arm above follows, with
                 * the same `!e->osr` (inside a loop every exit is paid each
                 * iteration). The condition is "no sample", not "cold": a
                 * hot read with an unsampled receiver takes this path too,
                 * and the unarmed path's own rule -- no unconditional stop
                 * before the body's first branch -- is what keeps that from
                 * deopting on every call.
                 *
                 * Unlike that arm, this one is reached AFTER the
                 * SLOT_MAYBE_INST null guard above has been emitted, so the
                 * "nothing half-emitted" rule does not hold here: the guard
                 * and the unarmed stop both deopt at this pc with the same
                 * stack, which is harmless, but the guard spends one record
                 * of JIT_MAX_DEOPT that it could not have needed.
                 *
                 * `token.value ?? 0.0` on the parser's float-literal path is
                 * the shape: one cold read of an `any` field kept
                 * `_parse_primary`, and through it every rung of the
                 * expression ladder above it, interpreted. */
                if (!e->osr && jitSoftAnyField()) goto unarmedOpcode;
                return subWhy(e,
                    "no live receiver to read local %u's field off, and its "
                    "declared kind (%u) is not one this predicts",
                    slot, (unsigned)info->typeId);
            }
            unsigned lbase = (unsigned)offsetof(ObjInstance, fields) +
                             (unsigned)info->slot * (unsigned)sizeof(Value);
            unsigned lrr = localIn(e, slot, JIT_SCRATCH_C);
            /* Guarded before anything is pushed, so a deopt resumes at this
             * instruction with the interpreter's stack untouched. */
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
                /* One byte: BOOL_VAL writes only the union's bool member. */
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
            /* A tree's `left` is a Node on one call and null on the next; a leaf has no class to read, so the
             * receiver's own class is the guess (a nullable instance field is usually a linked structure) -- safe because the class guard below just deopts if wrong, never miscompiles. */
            kind = SLOT_MAYBE_INST;
            tag  = VAL_OBJ;
            fcls = IS_INSTANCE(fieldVal) ? AS_INSTANCE(fieldVal)->klass
                                         : e->localClass[slot];
            if (fcls == NULL) return false;
        }
        /* A list field earns the stronger kind: SLOT_OBJ can be passed and stored but not iterated,
         * indexed or pushed to, and `for x in self.items` / `self.items.push(v)` is the commonest thing
         * a class holding a list does. Paid for with the OBJ_LIST check below, since VAL_OBJ alone
         * would let a str reach a header read. */
        else if (IS_LIST(fieldVal)) { kind = SLOT_LIST; tag = VAL_OBJ; }
        /* A str/dict/set field, held raw -- the same contract as a SLOT_OBJ global or list element:
         * the tag guard below says "an object", the sample says which type it was, and every consumer
         * (index, invoke, compare) re-checks Obj.type for itself before it does anything type-specific.
         * Refusing this declined the whole enclosing FUNCTION, which is most object-oriented code. */
        /* A bool field. Most classes carry one, and without this arm the
         * whole enclosing function declined -- `_check_live` in jaicv's
         * cascade is a method whose only field read is a bool, and it cost
         * 107 ms against 11.8 ms for the byte-identical method over an int
         * field. The load below is a `ldrb`, because BOOL_VAL writes only
         * the union's one-byte member. */
        else if (IS_BOOL(fieldVal)) { kind = SLOT_BOOL; tag = VAL_BOOL; }
        else if (rawObjValue(fieldVal)) { kind = SLOT_OBJ; tag = VAL_OBJ; }
        else return false;

        unsigned base = (unsigned)offsetof(ObjInstance, fields) +
                        (unsigned)info->slot * (unsigned)sizeof(Value);
        /* The tag is checked every time, unless this body wrote the field
         * itself. A field is not typed by the runtime, so a later int
         * where a float was seen must bail rather than be read as one. */
        unsigned recv = localIn(e, slot, JIT_SCRATCH_C);
        SlotKind already = knownFieldKind(e, (int)slot, info->slot);
        if (kind == SLOT_MAYBE_INST) {
            /* Three guards, branch-free via a trick: when the field is null, the loads below are redirected at
             * the receiver instead (already a live instance, per the entry guard/null check above) -- a real object of the right type, so nothing ever dereferences zero. */
            emit(e, jaiA64LdrW(JIT_SCRATCH_A, recv, base));       /* tag */
            emit(e, jaiA64LdrX(JIT_SCRATCH_D, recv, base + 8));   /* value */
            emit(e, jaiA64MovzX(JIT_SCRATCH_B, 0, 0));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, VAL_OBJ));
            emit(e, jaiA64CselX(JIT_SCRATCH_D, JIT_SCRATCH_D,
                                JIT_SCRATCH_B, JAI_A64_EQ));
            emit(e, jaiA64CselX(JIT_SCRATCH_B, JIT_SCRATCH_B,
                                JIT_SCRATCH_A, JAI_A64_EQ));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_B, 0));
            branchOnDeopt(e, JAI_A64_NE);      /* neither object nor null */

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
            /* "an object" is not "a list": every SLOT_LIST consumer reads the header with no check of
             * its own, so the object type is confirmed here, once, before the kind is handed out.
             * `already` is never SLOT_LIST (see recordFieldStore's caller), so this arm sees them all. */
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
            /* SLOT_OBJ needs the sample carried: it is the only record of which object type this was,
             * and a consumer with nothing to look at declines. NULL_VAL when `already` overrode the
             * observation, since then the stored kind and the sampled value need not agree. */
            if (!pushValue3(e, kind, 0, NULL,
                            kind == SLOT_OBJ && rawObjValue(fieldVal)
                                ? fieldVal : NULL_VAL,
                            -1)) {
                return false;
            }
            /* A float field goes straight to the FP bank when something
             * downstream will read it there: `ldr d` instead of `ldr x`
             * followed by the `fmov` its consumer would emit. */
            if (kind == SLOT_FLOAT &&
                fpWorthLoading(e, code, off + 8, stop)) {
                unsigned idx = e->valueDepth - 1;
                emit(e, jaiA64LdrD(fpRegAt(e, idx), recv, base + 8));
                fpClaim(e, idx);
            } else if (kind == SLOT_BOOL) {
                /* One byte: BOOL_VAL writes only the union's `boolean`
                 * member, so the seven above it are whatever the field
                 * held before, and every SLOT_BOOL consumer tests the
                 * whole register. */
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
        /* Receiver then value, both dropped. The receiver's class comes from its STACK entry, not guessed
         * from the locals: two instance locals of different classes would make any guess a silently wrong field offset. */
        if (e->depth < 2) return false;
        ObjClass *klass = e->stackClass[e->depth - 2];
        int recvLocal = e->stackLocal[e->depth - 2];
        /* Asked before the pops: the memo below is keyed on the local, and is
         * only about this object while the local still holds it. */
        if (!stackLocalCurrent(e, e->depth - 2) &&
            jitFieldReadMemoOn()) {
            recvLocal = -1;
        }

        unsigned rv, rr;
        SlotKind kv, kr;
        /* A float already in the FP bank is stored from there (`str d`, not popValue's `fmov x,d` + `str x`)
         * -- captured before the pop, since popping is what clears the bit and renames the index. */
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
        if (kr != SLOT_INST) return false;
        /* An object goes in as readily as a number. The collector is a plain mark-sweep with no write
         * barrier and nothing moves, so the only question is reachability: the receiver is rooted (it
         * is a live SLOT_INST here), and after the store the value hangs off it, while before the store
         * it was rooted in its own right by emitRootFill. What is refused is a kind with no payload
         * register to store (class/function/native/self) and SLOT_ITER, whose index lives in memory. */
        if (kv != SLOT_INT && kv != SLOT_FLOAT && kv != SLOT_BOOL &&
            kv != SLOT_OBJ && kv != SLOT_LIST && kv != SLOT_INST &&
            kv != SLOT_MAYBE_INST) {
            e->whyNot = "storing a field kind this tier cannot write";
            return false;
        }
        if (nameIdx >= (uint32_t)fn->chunk.constants.count) return false;
        Value nameVal = fn->chunk.constants.data[nameIdx];
        if (!IS_STRING(nameVal)) return false;

        if (klass == NULL) return false;
        const FieldInfo *info = jaiClassFieldInfo(klass, AS_STRING(nameVal));
        if (info == NULL || info->isStatic) return false;

        unsigned base = (unsigned)offsetof(ObjInstance, fields) +
                        (unsigned)info->slot * (unsigned)sizeof(Value);
        /* Not a constant tag any more: a maybe-instance's is null-or-object,
         * read off the payload, which is exactly what emitTagFor does.
         * Skipped when this edge already proved the field holds this kind
         * through the same local (a read's guard or an earlier store): the
         * tag in memory is the one it would write. */
        bool tagHeld = (kv == SLOT_INT || kv == SLOT_FLOAT ||
                        kv == SLOT_BOOL) &&
                       knownFieldKind(e, recvLocal, info->slot) == kv;
        if (!tagHeld) {
            emitTagFor(e, kv, rv, JIT_SCRATCH_A, JIT_SCRATCH_B);
            emit(e, jaiA64StrW(JIT_SCRATCH_A, rr, base));
        }
        if (vIsFp) emit(e, jaiA64StrD(dv, rr, base + 8));
        else       emit(e, jaiA64StrX(rv, rr, base + 8));
        /* Only a kind a later read can replay EXACTLY is remembered; the rest merely retire what was
         * known of this field (local -1), because the read side would otherwise take SLOT_INST with no
         * class behind it -- a shape every field offset it then resolved would be resolved against. */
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
