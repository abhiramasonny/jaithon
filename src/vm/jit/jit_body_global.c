/* jit_body_global.c -- the global read and write arms of the opcode walk. */

#include "vm/jit/jit_arm64.h"
/* For jaiJitFieldReadFor: which builtins are one load from their receiver. */
#include "vm/jit/jit_field_read.h"
#include "vm/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <string.h>
#include "vm/jit/jit_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

bool emitGetGlobal(Emit *e, ObjFunction *fn, ObjClosure *closure,
                   const uint8_t *code, int *offp, int stop) {
    int off = *offp;
    do {
        /* Two resolution paths with different obligations. BY VALUE (globalIsSelf/globalClass/globalFunction/
         * globalNative): resolved and baked at compile time, nothing rechecked at run time, so ObjModule::version must retire the whole form whenever such a binding could change (jaiModuleSet's jaiValueIsInertGlobal decides that) -- teaching any of the four a new value kind, or constant-folding a module int here, means updating jaiValueIsInertGlobal too. BY ADDRESS (the value case below): bakes the JaiEntry*, not the value, and re-loads it behind a tag guard (+ Obj.type/class-shape guards where needed) on EVERY access -- depends on JaiTable::keyVersion, not on ObjModule::version. */
        uint32_t nameIdx = jaiReadU24(code + off + 1);
        /* In a compiled LOOP, the function's own name is not "self" in the
         * sense pushSelf means it. A self-call `bl`s to instruction 0 of the
         * body being compiled, and an OSR form's instruction 0 is a loop
         * prologue that takes the interpreter's frame, not arguments -- so
         * the self arm cannot be used there, and it refused silently: a tree
         * walk's `for kid in node.kids { total += walk(kid) }` never compiled
         * as a loop. When the function has a whole-body form of its own,
         * calling that is an ordinary call to a compiled global, which the
         * arm below already makes. */
        if (globalIsSelf(closure, nameIdx) &&
            !(e->osr && fn->jitFunc != NULL && jitOsrSelfGlobal())) {
            if (!pushSelf(e)) return false;
            off += 6;
            break;
        }
        /* A class, resolved now and pinned by the module version check at
         * entry: rebinding the name retires the compiled form. It occupies
         * no register -- it is baked into the call sequence. */
        ObjClass *cls = globalClass(closure, nameIdx);
        if (cls != NULL) {
            if (e->depth >= JIT_MAX_STACK) return false;
            e->stackShape[e->depth] = cls->shapeId;
            e->stackClass[e->depth] = cls;
            e->stackSeen[e->depth]  = NULL_VAL;
            e->stackLocal[e->depth] = -1;
            e->stackAscii[e->depth] = false;
            e->stackNullLit[e->depth] = false;
            e->stackUnit[e->depth]  = false;
            e->stackPinned[e->depth] = false;
            e->stack[e->depth++]    = SLOT_CLASS;
            off += 6;
            break;
        }
        /* An ENUM, resolved now and pinned by the same module-version check
         * the class arm above relies on. `TokenKind.Plus` is OP_GET_GLOBAL
         * "TokenKind" followed by OP_GET_FIELD "Plus", and without this the
         * global goes down the BY-ADDRESS path: a JaiEntry load behind a tag
         * guard, and then the enum-variant fold in jit_body_field.c adds an
         * Obj.type check and a shapeId check of its own. Four deopt records per
         * site, and `lexer._punct_kind` is 51 such sites -- 316 records against
         * a JIT_MAX_DEOPT of 160, so it exhausted the table and died 25 field
         * reads in, taking the whole body with it.
         *
         * Baking the enum BY VALUE is sound for exactly the reason the class,
         * function and native arms are: jaiValueIsInertGlobal (value.h) returns
         * false for OBJ_ENUM, so rebinding the name bumps ObjModule::version and
         * retires this form. Teaching this arm a new kind means updating that
         * function too -- the comment above the four arms says so. */
        {
            ObjEnum *gen = jitGlobalEnum() ? globalEnum(closure, nameIdx) : NULL;
            if (gen != NULL) {
                if (e->depth >= JIT_MAX_STACK) return false;
                if (!pushValue3(e, SLOT_OBJ, 0, NULL, OBJ_VAL(gen), -1))
                    return false;
                e->stackPinned[e->depth - 1] = true;
                emitConst64(e, pushReg(e) - 1, (int64_t)(uintptr_t)gen);
                off += 6;
                break;
            }
        }

        /* A plain function, resolved now and pinned by the same
         * module-version check. Only one that has itself compiled -- and
         * the reason is NOT soundness, which is what this comment used to
         * say and what two separate investigations went looking for.
         *
         * The miscompile it used to warn about is real and is FIXED. It was
         * never a property of the callee: a descriptor `result` holding a
         * bool was loaded eight bytes wide where BOOL_VAL writes one, so
         * `false` came back with dirty high bytes and read as true. That is
         * why the corruption was one-directional and looked deterministic
         * in a lexer -- delta-debugging 63 admitted callees reduced it to
         * `_is_alpha` alone. Both sites are closed: the ordinary return in
         * 5036099, the verdict-4 slow stub in emitSelfSlowStubs above.
         * docs/agents/uncompiled-callee.md has the reduction.
         *
         * With both fixed, dropping the check is SOUND -- 1274 green plain,
         * under JAITHON_NO_JIT, deopt stress and split stress -- and it
         * does let the mutually recursive groups in: json_parse's `value`,
         * `object`, `array` and `integer` all reach the tier.
         *
         * It is kept because removing it does not pay, which nobody had
         * measured. Net on `check --no-cache parser.jai`, stable across
         * three runs each: 284 function-tier bodies with the check, 275
         * without -- five gained, fourteen lost. An independent measurement
         * at a different commit found the same direction (265 to 258, seven
         * gained and thirteen lost). json_parse's own wall clock does not
         * move (0.05s either way) and neither does the compiler's.
         *
         * TWO things make it come out that way, and the second is the one
         * that is easy to miss. Declining here falls into emitUnarmedDeopt
         * just below, which interprets from this instruction ONWARD rather
         * than giving the whole body up; admitting the callee skips that
         * escape hatch and the body walks on to a refusal that costs all of
         * it -- `value` itself then stops at "callee's return kind not
         * usable". AND: admitting callees earlier changes how much
         * interpreted work happens before OTHER, unrelated functions cross
         * their own call-count hotness threshold in a fixed workload, so
         * some fall short of a threshold they used to clear and others
         * clear one they used to miss. The name sets differ in both
         * directions for that reason, and neither count is a general
         * verdict about the tier.
         *
         * So: removable, and not worth removing. If the unarmed-deopt path
         * ever stops being the better half of that trade, this is one line.
         */
        Value gv;
        ObjFunction *gfn = globalFunction(closure, nameIdx, &gv);
        if (gfn == NULL || gfn->jitFunc == NULL) {
            Value nv;
            ObjNative *nat = globalNative(closure, nameIdx, &nv);
            if (nat == NULL) {
                /* `__prim__` and any other native namespace: not a native
                 * itself (globalNative already said so, correctly -- it
                 * is an ObjModule), and not found by globalSlot below
                 * either, because it lives in vm.builtins, not in this
                 * function's own module -- that lookup would always come
                 * back NULL for it, which is the whole reason every
                 * `__prim__.f64_*` body used to stop here. Pushed as
                 * SLOT_OBJ, register-resident, exactly the shape
                 * `math.sqrt`'s own receiver (an IMPORTED module) already
                 * reaches OP_INVOKE in -- except loaded as a bare
                 * constant rather than through a JaiEntry, since nothing
                 * re-binds the name `__prim__` itself the way an import
                 * can be reassigned. See emitModuleNativeCall for the
                 * guard that matters here: not this identity, but whether
                 * the MEMBER OP_INVOKE goes on to read has been rebound
                 * since compile. */
                ObjModule *ns =
                    (jitModuleNativeCalls() &&
                     primInvokePairFits(e, &fn->chunk, (uint32_t)off))
                        ? globalNamespace(closure, nameIdx)
                        : NULL;
                if (ns != NULL) {
                    if (e->depth >= JIT_MAX_STACK) return false;
                    unsigned dst = valueXReg(e, e->valueDepth);
                    if (!pushValue3(e, SLOT_OBJ, 0, NULL,
                                    OBJ_VAL((Obj *)ns), -1)) {
                        return false;
                    }
                    emitConst64(e, dst, (int64_t)(uintptr_t)ns);
                    off += 6;
                    break;
                }
                /* A global holding a plain value: storage is a JaiEntry whose address is fixed once it exists, so the
                 * load is one `ldr` behind two guards (table hasn't moved, value still has the compiled-for kind). Refusing this declined every loop reading a module-level variable -- most benchmarks, once they moved to module scope. */
                Value gvv = NULL_VAL;
                JaiEntry *gslot = globalSlot(e, closure, nameIdx, &gvv);
                SlotKind gk = SLOT_OPAQUE;
                uint32_t gshape = 0;
                ObjClass *gcls = NULL;
                if (gslot != NULL && globalKind(gvv, &gk, &gshape, &gcls)) {
                    /* The register the push BELOW will land in, named
                     * ahead of it because the guards have to run against
                     * the model as it is now. `pushReg` is one past the
                     * CURRENT top, which is the same register only while
                     * the bank is one contiguous run -- at a split
                     * boundary it is the last callee-saved one and the
                     * push goes to x0. That mismatch loaded a global into
                     * a register nothing then read, and bitops printed
                     * 68720029766 for 999625. */
                    unsigned dst = valueXReg(e, e->valueDepth);
                    unsigned tag = gk == SLOT_INT   ? VAL_INT
                                 : gk == SLOT_FLOAT ? VAL_FLOAT
                                 : gk == SLOT_BOOL  ? VAL_BOOL
                                                    : VAL_OBJ;
                    /* Every guard runs against the model as it is BEFORE
                     * the value is pushed, so a deopt here resumes at this
                     * instruction with the operand stack the interpreter
                     * expects. */
                    emitGlobalsGuard(e);
                    noteGlobalAccess(e, gslot, gk, false);
                    {
                        /* Promoted (planTagProofs): the value is in a hoist
                         * register nothing in the loop writes but the
                         * global's own stores, which settle every borrow
                         * first, so the entry borrows it. */
                        int pr = globalPromotedReg(e, gslot, gk);
                        if (pr >= 0) {
                            if (!pushValue3(e, gk, gshape, gcls, gvv, -1)) {
                                return false;
                            }
                            xBorrowLocal(e, e->valueDepth - 1, (unsigned)pr);
                            off += 6;
                            break;
                        }
                    }
                    emitConst64(e, JIT_SCRATCH_D,
                                (int64_t)(uintptr_t)gslot);
                    /* Proved at the loop head (planTagProofs). */
                    if (!globalTagProven(e, gslot, gk)) {
                        emit(e, jaiA64LdrW(JIT_SCRATCH_C, JIT_SCRATCH_D,
                                           (unsigned)offsetof(JaiEntry, value)));
                        emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_C, tag));
                        branchOnDeopt(e, JAI_A64_NE);
                    }
                    if (gk == SLOT_BOOL) {
                        /* A byte, not a word. BOOL_VAL writes the union's
                         * one-byte `bool` member and leaves the other seven
                         * bytes of the payload indeterminate, so an 8-byte
                         * load brings back whatever the slot held before.
                         * Every consumer tests the whole register against
                         * zero, so those bytes decide the answer.
                         *
                         * This read a module-level `var` as FALSE once the
                         * body compiled: `std.fmt`'s `_colors_enabled` is
                         * true, and `green()` returned uncoloured text from
                         * the 65th call onward -- exactly
                         * JAI_JIT_THRESHOLD. A silent wrong answer, not a
                         * crash, and it had been in the tree long enough
                         * that a parallel test run turned it up by
                         * accident. emitCallOutResult's SLOT_BOOL arm has
                         * always split the two; this site never did. */
                        emit(e, jaiA64LdrByte(JIT_SCRATCH_C, JIT_SCRATCH_D,
                                              (unsigned)offsetof(JaiEntry, value) + 8u));
                    } else {
                        emit(e, jaiA64LdrX(JIT_SCRATCH_C, JIT_SCRATCH_D,
                                           (unsigned)offsetof(JaiEntry, value) + 8u));
                    }
                    if (gk == SLOT_INST || gk == SLOT_LIST) {
                        /* VAL_OBJ is every heap object; the tag alone doesn't confirm the specific type, so it's checked before the class pointer is read. */
                        emit(e, jaiA64LdrByte(JIT_SCRATCH_B, JIT_SCRATCH_C,
                                              (unsigned)offsetof(Obj, type)));
                        emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_B,
                                               gk == SLOT_INST ? OBJ_INSTANCE
                                                               : OBJ_LIST));
                        branchOnDeopt(e, JAI_A64_NE);
                    }
                    if (gk == SLOT_INST) {
                        emit(e, jaiA64LdrX(JIT_SCRATCH_B, JIT_SCRATCH_C,
                                           (unsigned)offsetof(ObjInstance, klass)));
                        emit(e, jaiA64LdrW(JIT_SCRATCH_B, JIT_SCRATCH_B,
                                           (unsigned)offsetof(ObjClass, shapeId)));
                        emitConst64(e, JIT_SCRATCH_A, (int64_t)gshape);
                        emit(e, jaiA64SubsX(31, JIT_SCRATCH_B, JIT_SCRATCH_A));
                        branchOnDeopt(e, JAI_A64_NE);
                    }
                    if (!pushValue3(e, gk, gshape, gcls, gvv, -1)) return false;
                    emit(e, jaiA64MovX(dst, JIT_SCRATCH_C));
                    off += 6;
                    break;
                }
                /* Distinguish the two, because the census reads these and
                 * "a global of a kind the tier has no slot for" is a very
                 * different backlog item from an uncompiled callee. */
                /* Interpreted from here rather than the whole function
                 * declined. The case that matters is a global read on a
                 * branch that never runs: `throw ValueError(...)` in an
                 * argument check is the shape, there are hundreds of them
                 * in lib/std alone, and declining for one cost 110 ms
                 * against 14 ms for the same function guarded by a plain
                 * `return`. The unarmed path already exists for exactly
                 * this -- see emitUnarmedDeopt. */
                /* A loop that would interpret from here on every iteration,
                 * for a callee that is about to compile: wait for it. */
                if (gfn != NULL && jitOsrColdWait(e, gfn)) return false;
                if ((!e->osr || jitOsrGlobalSoft()) &&
                    emitUnarmedDeopt(e, &fn->chunk, &off, stop)) {
                    break;
                }
                if (e->failed) return false;
                /* Named, because this is the top state-level refusal by
                 * attempt count -- 406 in one file, 82 of them retries of
                 * a single loop -- and "callee is not a compiled global
                 * function" gave the reader nothing to act on. Which
                 * callee it is decides whether this is a tier-ordering
                 * problem that resolves itself or a function that never
                 * compiles at all. */
                Value gNameVal = nameIdx < (uint32_t)fn->chunk.constants.count
                                     ? fn->chunk.constants.data[nameIdx]
                                     : NULL_VAL;
                const char *gName = IS_STRING(gNameVal)
                                        ? AS_STRING(gNameVal)->chars
                                        : "?";
                if (gslot != NULL && !IS_CLOSURE(gvv) && !IS_CLASS(gvv) &&
                    !IS_NATIVE(gvv)) {
                    return subWhy(e, "`%s` is a global of a kind the tier "
                                  "has no slot for", gName);
                }
                return subWhy(e, "`%s` is not a compiled global function",
                              gName);
            }
            if (e->depth >= JIT_MAX_STACK) return false;
            e->stackShape[e->depth] = 0;
            e->stackClass[e->depth] = (ObjClass *)(void *)AS_OBJ(nv);
            e->stackSeen[e->depth]  = nv;
            e->stackLocal[e->depth] = -1;
            e->stackAscii[e->depth] = false;
            e->stackNullLit[e->depth] = false;
            e->stackUnit[e->depth]  = false;
            e->stackPinned[e->depth] = false;
            e->stack[e->depth++]    = SLOT_NATIVE;
            off += 6;
            break;
        }
        if (e->depth >= JIT_MAX_STACK) return false;
        e->stackShape[e->depth] = 0;
        /* The stub that writes a deopt record materialises a callee from
         * here, so it has to be the object and not NULL. */
        e->stackClass[e->depth] = (ObjClass *)(void *)AS_OBJ(gv);
        e->stackSeen[e->depth]  = gv;
        e->stackLocal[e->depth] = -1;
        e->stackAscii[e->depth] = false;
        e->stackNullLit[e->depth] = false;
        e->stackUnit[e->depth]  = false;
        e->stackPinned[e->depth] = false;
        e->stack[e->depth++]    = SLOT_FUNC;
        off += 6;
        break;
    } while (0);
    *offp = off;
    return true;
}

bool emitSetGlobal(Emit *e, ObjClosure *closure, const uint8_t *code,
                   int *offp) {
    int off = *offp;
    do {
        /* Assigns without popping, exactly as the interpreter does: the
         * value is the statement's result and an OP_POP follows. */
        uint32_t nameIdx = jaiReadU24(code + off + 1);
        Value gvv;
        JaiEntry *gslot = globalSlot(e, closure, nameIdx, &gvv);
        if (gslot == NULL) {
            /* The interpreter raises NameError for a name with no binding;
             * there is nothing to store into and nothing to compile. */
            e->whyNot = "a global with no storage to store into";
            return false;
        }
        if (e->depth == 0 || !holdsRegister(e->stack[e->depth - 1])) {
            e->whyNot = "nothing on the stack to store into a global";
            return false;
        }
        SlotKind sk = e->stack[e->depth - 1];
        if (sk != SLOT_INT && sk != SLOT_FLOAT && sk != SLOT_BOOL &&
            sk != SLOT_LIST && sk != SLOT_INST && sk != SLOT_MAYBE_INST) {
            /* SLOT_OBJ deliberately excluded: it covers a closure too, and storing a closure into a global
             * rebinds a callee some compiled form may have already baked BY VALUE -- ObjModule::version only retires that form at its next ENTRY, not mid-body, so this would be a silently wrong answer, not a decline. Every remaining kind is inert per jaiValueIsInertGlobal, which is what makes the bump rule below sound. */
            e->whyNot = "a global store of a kind that has no Value form";
            return false;
        }
        emitGlobalsGuard(e);
        noteGlobalAccess(e, gslot, sk, true);
        if (globalTagProven(e, gslot, sk)) {
            /* The tag is `sk` already and stays so (planTagProofs): the old
             * value is no object, so no version bump, and only the payload
             * changes. */
            unsigned src = pushReg(e) - 1;
            emitConst64(e, JIT_SCRATCH_D, (int64_t)(uintptr_t)gslot);
            emit(e, jaiA64StrX(src, JIT_SCRATCH_D,
                               (unsigned)offsetof(JaiEntry, value) + 8u));
            /* Written through: the entry above, and the promoted copy. */
            int pr = globalPromotedReg(e, gslot, sk);
            if (pr >= 0) emit(e, jaiA64MovX((unsigned)pr, src));
        } else {
            unsigned src = pushReg(e) - 1;
            emitConst64(e, JIT_SCRATCH_D, (int64_t)(uintptr_t)gslot);
            /* Version only needs to move when a class/closure/native leaves or arrives (jaiValueIsInertGlobal is
             * the authority). The incoming value is already provably inert (SLOT_OBJ refused above), so only what's overwritten matters -- this checks a STRICT SUBSET of the inert types (non-object, ObjInstance, ObjList); anything else conservatively bumps. Widening jaiValueIsInertGlobal needs no change here; narrowing it (removing OBJ_INSTANCE/OBJ_LIST) does. */
            unsigned skip[3];
            unsigned nskip = 0;
            emit(e, jaiA64LdrW(JIT_SCRATCH_B, JIT_SCRATCH_D,
                               (unsigned)offsetof(JaiEntry, value)));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_B, VAL_OBJ));
            skip[nskip++] = e->count;
            emit(e, jaiA64BCond(JAI_A64_NE, 0));
            emit(e, jaiA64LdrX(JIT_SCRATCH_B, JIT_SCRATCH_D,
                               (unsigned)offsetof(JaiEntry, value) + 8u));
            emit(e, jaiA64LdrByte(JIT_SCRATCH_C, JIT_SCRATCH_B,
                                  (unsigned)offsetof(Obj, type)));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_C, OBJ_INSTANCE));
            skip[nskip++] = e->count;
            emit(e, jaiA64BCond(JAI_A64_EQ, 0));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_C, OBJ_LIST));
            skip[nskip++] = e->count;
            emit(e, jaiA64BCond(JAI_A64_EQ, 0));
            emitVersionBump(e, closure->fn->module);
            for (unsigned si = 0; si < nskip; si++) {
                unsigned at = skip[si];
                if (at < JIT_MAX_INSTS && e->count > at) {
                    e->code[at] = jaiA64BCond(
                        si == 0 ? JAI_A64_NE : JAI_A64_EQ,
                        (int32_t)(e->count - at));
                }
            }
            /* No write barrier: mark-sweep traces module globals as a root every collection, so a raw store is
             * enough. Nothing between the tag and payload writes can allocate, so no collection can ever see them disagree. */
            emitTagFor(e, sk, src, JIT_SCRATCH_B, JIT_SCRATCH_A);
            emit(e, jaiA64StrW(JIT_SCRATCH_B, JIT_SCRATCH_D,
                               (unsigned)offsetof(JaiEntry, value)));
            emit(e, jaiA64StrX(src, JIT_SCRATCH_D,
                               (unsigned)offsetof(JaiEntry, value) + 8u));
        }
        /* Re-running this call interpreted would apply the store twice, so
         * from here a bail is no longer free. */
        e->wroteHeap = true;
        off += 6;
        break;
    } while (0);
    *offp = off;
    return true;
}

#endif /* __aarch64__ || __arm64__ */
