// Direct calls: branches straight to a compiled callee's entry and reads its result back.

#include "vm/jit/jit_arm64.h"
#include "vm/jit/jit_field_read.h"
#include "vm/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <string.h>
#include "vm/jit/jit_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

bool directCallArgsMatch(Emit *e, const ObjFunction *cfn,
                                unsigned firstIdx, unsigned argc) {
    for (unsigned i = 0; i < argc; i++) {
        unsigned idx = firstIdx + i;
        SlotKind have = e->stack[idx];
        SlotKind want = (SlotKind)cfn->jitParamKind[i];
        if (!holdsRegister(have)) {
            e->whyNot = "a direct call argument that is not in a register";
            return false;
        }
        if (want == SLOT_OPAQUE) continue;
        if (want == SLOT_MAYBE_INST) {
            if (have != SLOT_INST && have != SLOT_MAYBE_INST) {
                e->whyNot = "a direct call argument is not the parameter's kind";
                return false;
            }
        } else if (have != want) {
            e->whyNot = "a direct call argument is not the parameter's kind";
            return false;
        }
        if ((want == SLOT_INST || want == SLOT_MAYBE_INST) &&
            cfn->jitParamShape[i] != 0 &&
            e->stackShape[idx] != cfn->jitParamShape[i]) {
            e->whyNot = "a direct call passing a different class";
            return false;
        }
    }
    return true;
}

bool finishDropsAnArgument(const ObjFunction *cfn, unsigned nargs) {
    for (unsigned i = 0; i < nargs; i++) {
        if ((SlotKind)cfn->jitParamKind[i] == SLOT_OPAQUE) return true;
    }
    return false;
}

static void emitObjOrNullLoad(Emit *e, unsigned rat, uint32_t deoptIp) {
    emit(e, jaiA64LdrW(JIT_SCRATCH_A, 31, rat));
    emit(e, jaiA64LdrX(JIT_SCRATCH_D, 31, rat + 8));
    emit(e, jaiA64MovzX(JIT_SCRATCH_B, 0, 0));
    emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, VAL_OBJ));
    emit(e, jaiA64CselX(JIT_SCRATCH_D, JIT_SCRATCH_D, JIT_SCRATCH_B,
                        JAI_A64_EQ));
    emit(e, jaiA64CselX(JIT_SCRATCH_B, JIT_SCRATCH_B, JIT_SCRATCH_A,
                        JAI_A64_EQ));
    emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_B, 0));
    branchOnDeoptAt(e, JAI_A64_NE, deoptIp, true);
}

void emitMaybeObjResult(Emit *e, unsigned dst, unsigned rat,
                        uint32_t deoptIp) {
    emitObjOrNullLoad(e, rat, deoptIp);
    emit(e, jaiA64MovX(dst, JIT_SCRATCH_D));
}

void emitMaybeInstResult(Emit *e, unsigned dst, unsigned rat,
                                uint32_t rshape, uint32_t deoptIp) {
    emitObjOrNullLoad(e, rat, deoptIp);
    emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_D, 0));
    unsigned skip = e->count;
    emit(e, jaiA64BCond(JAI_A64_EQ, 0));
    emit(e, jaiA64LdrW(JIT_SCRATCH_A, JIT_SCRATCH_D,
                       (unsigned)offsetof(Obj, type)));
    emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, OBJ_INSTANCE));
    branchOnDeoptAt(e, JAI_A64_NE, deoptIp, true);
    if (rshape != 0) {
        emit(e, jaiA64LdrX(JIT_SCRATCH_A, JIT_SCRATCH_D,
                           (unsigned)offsetof(ObjInstance, klass)));
        emit(e, jaiA64LdrW(JIT_SCRATCH_A, JIT_SCRATCH_A,
                           (unsigned)offsetof(ObjClass, shapeId)));
        emitConst64(e, JIT_SCRATCH_B, (int64_t)rshape);
        emit(e, jaiA64SubsXReg(31, JIT_SCRATCH_A, JIT_SCRATCH_B));
        branchOnDeoptAt(e, JAI_A64_NE, deoptIp, true);
    }
    if (skip < e->count && e->count <= JIT_MAX_INSTS) {
        e->code[skip] = jaiA64BCond(JAI_A64_EQ, (int32_t)(e->count - skip));
    } else {
        e->failed = true;
    }
    emit(e, jaiA64MovX(dst, JIT_SCRATCH_D));
}

bool jitAnyGuard(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_ANY_GUARD");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

bool jitFdivGuard(void) {
    return true;
}

bool jitReturnKnownOn(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_RETURN_KNOWN");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

bool emitDirectCall(Emit *e, ObjFunction *caller, ObjFunction *cfn,
                           Value calleeVal, int calleeReg, unsigned cidx,
                           unsigned argc, uint32_t callOff, uint32_t after,
                           bool method) {
    bool protThrow = e->osr && e->inProtected;
    if (!protThrow &&
        !raiseExitAllowed(e, "a call that can raise inside a try")) return false;
    if (cfn->module != caller->module) {
        e->whyNot = "a direct callee from another module";
        return false;
    }
    if (cfn->jitArgBase != (method ? 0u : 1u)) {
        e->whyNot = method
            ? "a direct method that does not take its receiver in slot 0"
            : "a direct callee that is not a plain function";
        return false;
    }
    if (caller->module == NULL ||
        cfn->jitFuncModuleVersion != caller->module->version) {
        e->whyNot = "a direct callee compiled against an older module";
        return false;
    }
    bool writes = !cfn->jitFuncNoWrite;
    if (writes && (calleeReg >= 0 || !IS_CLOSURE(calleeVal))) {
        e->whyNot = "a direct callee that writes and is not known here";
        return false;
    }
    if (protThrow && writes) {
        e->whyNot = "a call that can raise inside a try";
        return false;
    }
    unsigned nargs = method ? argc + 1u : argc;
    unsigned firstIdx = method ? cidx : cidx + 1u;
    unsigned calleeArgs = (unsigned)cfn->jitArgCount;
    bool wantsClosure = calleeArgs == nargs + 1u;
    if (!wantsClosure && calleeArgs != nargs) {
        e->whyNot = "a direct callee with a different arity";
        return false;
    }
    if (calleeArgs > JIT_MAX_ARITY) {
        e->whyNot = "a direct callee with too many arguments";
        return false;
    }

    if (!directCallArgsMatch(e, cfn, firstIdx, nargs)) return false;
    if (writes && finishDropsAnArgument(cfn, nargs)) {
        e->whyNot = "a direct callee that writes and never reads a parameter";
        return false;
    }
    if (wantsClosure &&
        (SlotKind)cfn->jitParamKind[nargs] != SLOT_CLOSURE) {
        e->whyNot = "a direct callee whose trailing argument is not its closure";
        return false;
    }
    if (wantsClosure && calleeReg < 0 && !IS_CLOSURE(calleeVal)) {
        e->whyNot = "a direct callee that wants a closure it has not got";
        return false;
    }
    if (!cfn->jitReturnKnown && jitReturnKnownOn()) {
        e->whyNot = "a direct callee whose walk never reached a return";
        return false;
    }
    SlotKind rk = (SlotKind)cfn->jitReturnKind;
    uint32_t rshape = cfn->jitReturnShape;
    ObjClass *rcls = NULL;
    if (rk != SLOT_INT && rk != SLOT_FLOAT && rk != SLOT_BOOL &&
        rk != SLOT_INST && rk != SLOT_MAYBE_INST && rk != SLOT_LIST &&
        rk != SLOT_OBJ && rk != SLOT_NULL &&
        !(rk == SLOT_MAYBE_OBJ && jitMaybeObjStackOn())) {
        return subWhy(e, "a direct callee returning %s", slotKindName(rk));
    }
    if ((rk == SLOT_INST || rk == SLOT_MAYBE_INST) &&
        (rshape == 0 || !jaiClassForShape(rshape, &rcls) || rcls == NULL)) {
        rcls = NULL;
        rshape = 0;
    }
    if (writes && e->selfSlowCount >= JIT_MAX_SELF_SLOW) {
        e->whyNot = "more slow call sites than the tier tracks";
        return false;
    }

    unsigned callRoots = 0;
    bool leaf = jitCallSkipsRoots(e, cfn, writes);
    if (!leaf) {
        if (!emitRootFill(e, e->descOffset, &callRoots)) { e->failed = true; return false; }
        if (callRoots > 0) emitChainLink(e, callRoots);
    }

    unsigned firstArg = firstIdx - (e->depth - e->valueDepth);
    for (unsigned i = 0; i < nargs; i++) {
        emit(e, jaiA64MovX(i, valueXReg(e, firstArg + i)));
    }
    if (wantsClosure) {
        if (calleeReg >= 0) emit(e, jaiA64MovX(nargs, (unsigned)calleeReg));
        else emitConst64(e, nargs, (int64_t)(uintptr_t)AS_OBJ(calleeVal));
    }
    emitConst64(e, JIT_SCRATCH_D, (int64_t)(uintptr_t)cfn->jitFunc);
    noteScratchClobber(e);
    if (leaf) e->callExempt = true;
    emit(e, jaiA64Blr(JIT_SCRATCH_D));

    if (callRoots > 0) emitChainUnlink(e);

    unsigned si = 0;
    if (writes) {
        if (e->selfSlowCount >= JIT_MAX_SELF_SLOW) { e->failed = true; return false; }
        si = e->selfSlowCount++;
        e->selfSlow[si].roots    = callRoots;
        e->selfSlow[si].stub     = -1;
        e->selfSlow[si].callee   = AS_CLOSURE(calleeVal);
        bool instRet = rk == SLOT_INST || rk == SLOT_MAYBE_INST;
        e->selfSlow[si].retShape = instRet ? rshape : 0;
        e->selfSlow[si].retType  = instRet ? (int)OBJ_INSTANCE
                                 : rk == SLOT_LIST ? (int)OBJ_LIST
                                                   : -1;
        if (!deoptRecordAt(e, callOff, false, &e->selfSlow[si].deoptBail)) {
            e->failed = true;
            return false;
        }
        if (e->fixupCount >= JIT_MAX_FIXUPS) { e->failed = true; return false; }
        e->fixups[e->fixupCount].instIndex    = (int)e->count;
        e->fixups[e->fixupCount].targetOffset = FIXUP_SELFSLOW - si;
        e->fixups[e->fixupCount].conditional  = true;
        e->fixups[e->fixupCount].depth        = -1;
        e->fixupCount++;
        emit(e, jaiA64CbnzX(1, 0));
    } else {
        emit(e, jaiA64SubsXImm(31, 1, 2));
        if (protThrow) {
            if (!emitProtectedThrew(e, JAI_A64_NE, callOff)) {
                e->failed = true;
                return false;
            }
        } else {
            if (e->fixupCount >= JIT_MAX_FIXUPS) { e->failed = true; return false; }
            e->fixups[e->fixupCount].instIndex    = (int)e->count;
            e->fixups[e->fixupCount].targetOffset = FIXUP_THREW;
            e->fixups[e->fixupCount].conditional  = true;
            e->fixups[e->fixupCount].depth        = -1;
            e->fixupCount++;
            emit(e, jaiA64BCond(JAI_A64_EQ, 0));
        }
        emit(e, jaiA64SubsXImm(31, 1, 0));
        branchOnDeoptAt(e, JAI_A64_NE, callOff, false);
    }

    for (unsigned i = 0; i < nargs; i++) {
        unsigned r;
        if (!popValue(e, &r, NULL)) { e->failed = true; return false; }
    }
    if (!method) {
        if (e->depth == 0) { e->failed = true; return false; }
        e->depth--;
    }
    if (!pushValue(e, rk, rshape, rcls)) { e->failed = true; return false; }
    if (rk == SLOT_MAYBE_OBJ) {
        e->stackObjType[e->depth - 1] = feedbackObjType(cfn->obsReturnKind);
    }
    emit(e, jaiA64MovX(pushReg(e) - 1, 0));
    if (writes) {
        e->selfSlow[si].resultReg = pushReg(e) - 1;
        e->selfSlow[si].returnTo  = (int)e->count;
        e->selfSlow[si].tag = rk == SLOT_INT   ? VAL_INT
                            : rk == SLOT_FLOAT ? VAL_FLOAT
                            : rk == SLOT_BOOL  ? VAL_BOOL
                                               : VAL_OBJ;
        if (!deoptRecordAt(e, after, true, &e->selfSlow[si].deoptKind)) {
            e->failed = true;
            return false;
        }
        e->wroteHeap = true;
    }
    return true;
}

#endif /* __aarch64__ || __arm64__ */
