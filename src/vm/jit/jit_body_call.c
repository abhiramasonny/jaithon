// The call and tail-call arms of the arm64 JIT opcode walk.

#include "vm/jit/jit_arm64.h"
#include "vm/jit/jit_field_read.h"
#include "vm/gc.h"
#include "runtime/runtime.h"
#include "vm/vm.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "vm/jit/jit_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

static bool storeFollows(ObjFunction *fn, const uint8_t *code, int next) {
    if (next >= fn->chunk.count) return false;
    if (code[next] != OP_SET_LOCAL && code[next] != OP_BIND) return false;
    return !offsetIsBranchTarget(&fn->chunk, (uint32_t)next);
}

static JitArmResult emitClosureCallPoly(Emit *e, ObjFunction *fn,
                                        ObjClosure *callee, unsigned cidx,
                                        unsigned argc, unsigned rCallee,
                                        uint32_t callOff) {
    ObjFunction *cfn = callee->fn;
    SlotKind rkind;
    if (cfn->jitFunc != NULL && cfn->jitReturnKnown) {
        rkind = (SlotKind)cfn->jitReturnKind;
    } else {
        uint32_t oshape;
        if (!observedReturnKind(cfn, &rkind, &oshape, NULL)) {
            return JIT_ARM_UNARMED;
        }
    }
    if (rkind != SLOT_INT && rkind != SLOT_FLOAT && rkind != SLOT_BOOL) {
        return JIT_ARM_UNARMED;
    }
    unsigned rtag = rkind == SLOT_INT ? VAL_INT
                  : rkind == SLOT_FLOAT ? VAL_FLOAT : VAL_BOOL;
    if (cidx + argc + 1u > JIT_MAX_STACK) return JIT_ARM_UNARMED;
    settleAll(e);
    fpReleaseAll(e);
    if (e->fpLive != 0) return JIT_ARM_UNARMED;

    unsigned  saveDepth      = e->depth;
    unsigned  saveValueDepth = e->valueDepth;
    SlotKind  saveKind [JIT_MAX_STACK];
    uint32_t  saveShape[JIT_MAX_STACK];
    ObjClass *saveClass[JIT_MAX_STACK];
    Value     saveSeen [JIT_MAX_STACK];
    memcpy(saveKind,  e->stack,      sizeof saveKind);
    memcpy(saveShape, e->stackShape, sizeof saveShape);
    memcpy(saveClass, e->stackClass, sizeof saveClass);
    memcpy(saveSeen,  e->stackSeen,  sizeof saveSeen);

    emit(e, jaiA64LdrX(JIT_SCRATCH_A, rCallee,
                       (unsigned)offsetof(ObjClosure, fn)));
    emitConstCmp(e, JIT_SCRATCH_B, (int64_t)(uintptr_t)cfn);
    emit(e, jaiA64SubsXReg(31, JIT_SCRATCH_A, JIT_SCRATCH_B));
    int miss = (int)e->count;
    emit(e, jaiA64BCond(JAI_A64_NE, 0));

    int join = -1;
    bool arm = inlineGlobalCall(e, fn, callee, argc, callOff, (int)rCallee);
    if (e->failed) return JIT_ARM_REFUSED;
    if (arm) {
        if (e->depth == 0 || e->stack[e->depth - 1] != rkind) {
            gInlineFailed = true;
            e->failed = true;
            return JIT_ARM_REFUSED;
        }
        fpSyncAll(e);
        settleAll(e);
    } else if (cfn->jitFunc != NULL && cfn->jitReturnKind == (uint8_t)rkind) {
        const char *saved = e->whyNot;
        arm = emitDirectCall(e, fn, cfn, OBJ_VAL((Obj *)callee),
                             (int)rCallee, cidx, argc, callOff, callOff + 2u,
                             false);
        if (e->failed) return JIT_ARM_REFUSED;
        if (!arm) e->whyNot = saved;
    }
    if (arm) {
        join = (int)e->count;
        emit(e, jaiA64B(0));
    }
    if (e->count > JIT_MAX_INSTS) { e->failed = true; return JIT_ARM_REFUSED; }
    e->code[miss] = jaiA64BCond(JAI_A64_NE, (int32_t)((int)e->count - miss));

    e->depth      = saveDepth;
    e->valueDepth = saveValueDepth;
    memcpy(e->stack,      saveKind,  sizeof saveKind);
    memcpy(e->stackShape, saveShape, sizeof saveShape);
    memcpy(e->stackClass, saveClass, sizeof saveClass);
    memcpy(e->stackSeen,  saveSeen,  sizeof saveSeen);

    if (!emitDescriptorStatus(e, NULL_VAL, cidx + 1u, argc,
                              (void *)&jitCallOut, false, (int)rCallee)) {
        e->failed = true;
        return JIT_ARM_REFUSED;
    }
    for (unsigned i = 0; i <= argc; i++) {
        unsigned r;
        if (!popValue(e, &r, NULL)) { e->failed = true; return JIT_ARM_REFUSED; }
    }
    if (!pushValue(e, rkind, 0, NULL)) { e->failed = true; return JIT_ARM_REFUSED; }
    unsigned rat = e->descOffset + (unsigned)offsetof(JitCallDesc, result);
    emit(e, jaiA64LdrW(JIT_SCRATCH_A, 31, rat));
    emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, rtag));
    branchOnDeoptAt(e, JAI_A64_NE, callOff + 2u, true);
    if (rkind == SLOT_BOOL) {
        emit(e, jaiA64LdrByte(pushReg(e) - 1, 31, rat + 8));
    } else {
        emit(e, jaiA64LdrX(pushReg(e) - 1, 31, rat + 8));
    }
    e->wroteHeap = true;
    if (join >= 0) {
        if (e->count > JIT_MAX_INSTS) { e->failed = true; return JIT_ARM_REFUSED; }
        e->code[join] = jaiA64B((int32_t)((int)e->count - join));
    }
    return e->failed ? JIT_ARM_REFUSED : JIT_ARM_OK;
}

bool emitCall(Emit *e, ObjFunction *fn, const uint8_t *code, int *offp) {
    int off = *offp;
    if (e->sinkCount != 0) {
        int sunk = sinkConstructs(e, code, off);
        if (sunk < 0) return false;
        if (sunk > 0) {
            *offp = off + 5;
            return true;
        }
    }
    do {
        unsigned argc = code[off + 1];

        if (isClassCallee(e, argc)) {
            if (!emitCallOut(e, argc)) return false;
            off += 2;
            break;
        }
        if (e->depth >= argc + 1u &&
            e->stack[e->depth - argc - 1] == SLOT_FUNC) {
            Value cvv = e->stackSeen[e->depth - argc - 1];
            if (IS_CLOSURE(cvv) &&
                emitMathIntrinsic(e, AS_CLOSURE(cvv)->fn, NULL, argc)) {
                off += 2;
                break;
            }
            e->inlBorrowResult = storeFollows(fn, code, off + 2);
            bool inl = IS_CLOSURE(cvv) &&
                       inlineGlobalCall(e, fn, AS_CLOSURE(cvv), argc,
                                        (uint32_t)off, -1);
            e->inlBorrowResult = false;
            if (inl) {
                off += 2;
                break;
            }
            if (e->failed) return false;
            if (!emitGlobalCall(e, fn, argc, (uint32_t)off,
                                (uint32_t)(off + 2))) return false;
            off += 2;
            break;
        }
        if (e->depth >= argc + 1u &&
            e->stack[e->depth - argc - 1] == SLOT_NATIVE) {
            if (argc != 1 && argc != 2) {
                e->whyNot = "builtin arity"; return false;
            }
            Value cv = e->stackSeen[e->depth - argc - 1];
            ObjNative *nat = IS_NATIVE(cv) ? AS_NATIVE(cv) : NULL;
            const char *nm = nat != NULL && nat->name != NULL
                                 ? nat->name->chars : "";
            bool isMin = strcmp(nm, "min") == 0;
            bool isMax = strcmp(nm, "max") == 0;
            if (argc == 2) {
                if ((isMin || isMax) && emitFloatMinMax(e, isMax)) {
                    off += 2;
                    break;
                }
                if (!isMin && !isMax) {
                    int done = emitNativeResultCall(e, cv, nm, argc,
                                                    (uint32_t)(off + 2));
                    if (done < 0) return false;
                    if (done > 0) { off += 2; break; }
                    return subWhy(e, "`%s` has no known result kind", nm);
                }
                if (e->stack[e->depth - 1] != SLOT_INT ||
                    e->stack[e->depth - 2] != SLOT_INT) {
                    e->whyNot = "a builtin with no known result kind";
                    return false;
                }
                unsigned rb, ra2;
                if (!popValue(e, &rb, NULL)) return false;
                if (!popValue(e, &ra2, NULL)) return false;
                if (!pushValue(e, SLOT_INT, 0, NULL)) return false;
                unsigned rd = pushReg(e) - 1;
                emit(e, jaiA64SubsX(JAI_A64_XZR, rb, ra2));
                emit(e, jaiA64CselX(rd, rb, ra2,
                                    isMax ? JAI_A64_GT : JAI_A64_LT));
                dropCalleeEntry(e);
                off += 2;
                break;
            }
            if (emitMathIntrinsic(e, NULL, nm, argc)) {
                off += 2;
                break;
            }
            SlotKind ak = e->stack[e->depth - 1];
            unsigned ar = pushReg(e) - 1;
            if (strcmp(nm, "abs") == 0 && ak == SLOT_INT) {
                emit(e, jaiA64SubsX(JIT_SCRATCH_A, JAI_A64_XZR, ar));
                branchOnDeoptInstStart(e, JAI_A64_VS);
                emit(e, jaiA64CselX(ar, ar, JIT_SCRATCH_A, JAI_A64_MI));
                dropCalleeEntry(e);
                off += 2;
                break;
            }
            if (strcmp(nm, "ord") == 0 && ak == SLOT_OBJ &&
                IS_STRING(e->stackSeen[e->depth - 1])) {
                emit(e, jaiA64LdrW(JIT_SCRATCH_A, ar,
                                   (unsigned)offsetof(Obj, type)));
                emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, OBJ_STRING));
                branchOnDeoptInstStart(e, JAI_A64_NE);
                emit(e, jaiA64LdrW(JIT_SCRATCH_A, ar,
                                   (unsigned)offsetof(ObjString, length)));
                emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, 1));
                branchOnDeoptInstStart(e, JAI_A64_NE);
                emit(e, jaiA64LdrX(JIT_SCRATCH_A, ar,
                                   (unsigned)offsetof(ObjString, chars)));
                emit(e, jaiA64LdrByte(JIT_SCRATCH_A, JIT_SCRATCH_A, 0));
                emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, 128));
                branchOnDeoptInstStart(e, JAI_A64_HS);
                emit(e, jaiA64MovX(ar, JIT_SCRATCH_A));
                e->stack[e->depth - 1] = SLOT_INT;
                e->stackObjType[e->depth - 1] = 0;
                e->stackElem[e->depth - 1] = NULL_VAL;
                dropCalleeEntry(e);
                off += 2;
                break;
            }
            bool toFloat = strcmp(nm, "float") == 0;
            bool toInt   = strcmp(nm, "int") == 0;
            if (toFloat && ak == SLOT_INT) {
                unsigned fidx = e->valueDepth - 1;
                if (!e->fpOff) {
                    emit(e, jaiA64ScvtfDX(fpRegAt(e, fidx), ar));
                    fpClaim(e, fidx);
                } else {
                    emit(e, jaiA64ScvtfDX(JIT_FSCRATCH_A, ar));
                    emit(e, jaiA64FmovXD(ar, JIT_FSCRATCH_A));
                }
            } else if (toInt && ak == SLOT_FLOAT) {
                emit(e, jaiA64FcvtzsXD(ar, fpOperand(e, e->valueDepth - 1)));
            } else if (!((toFloat && ak == SLOT_FLOAT) ||
                         (toInt && ak == SLOT_INT))) {
                int done = emitNativeResultCall(e, cv, nm, argc,
                                                (uint32_t)(off + 2));
                if (done < 0) return false;
                if (done > 0) { off += 2; break; }
                return subWhy(e, "`%s` has no known result kind for an "
                                 "argument of kind %s", nm,
                              slotKindName(ak));
            }
            e->stack[e->depth - 1] = toFloat ? SLOT_FLOAT : SLOT_INT;
            e->stackObjType[e->depth - 1] = 0;
            e->stackElem[e->depth - 1] = NULL_VAL;
            dropCalleeEntry(e);
            off += 2;
            break;
        }

        if (e->depth >= argc + 1u &&
            e->stack[e->depth - argc - 1] == SLOT_OBJ) {
            unsigned cidx = e->depth - argc - 1;
            Value cv = e->stackSeen[cidx];
            if (!IS_CLOSURE(cv)) {
                e->whyNot = "an indirect callee that is not a closure";
                return false;
            }
            if (e->inlining) {
                e->whyNot = "an indirect call inside an inlined body";
                return false;
            }
            ObjFunction *cfn = AS_CLOSURE(cv)->fn;
            unsigned rCallee0 =
                valueBankReg(e, cidx - (e->depth - e->valueDepth));

            int cslot = (!e->inlining && stackLocalCurrent(e, cidx))
                            ? e->stackLocal[cidx] : -1;
            int ch = closHoistFor(e, cslot, (uint32_t)off, cfn);

            if (ch < 0 && cslot < 0) {
                JitArmResult pr = emitClosureCallPoly(e, fn, AS_CLOSURE(cv),
                                                      cidx, argc, rCallee0,
                                                      (uint32_t)off);
                if (pr == JIT_ARM_REFUSED) return false;
                if (pr == JIT_ARM_OK) {
                    off += 2;
                    break;
                }
            }
            if (ch < 0) {
                emit(e, jaiA64LdrX(JIT_SCRATCH_A, rCallee0,
                                   (unsigned)offsetof(ObjClosure, fn)));
                emitConstCmp(e, JIT_SCRATCH_B, (int64_t)(uintptr_t)cfn);
                emit(e, jaiA64SubsXReg(31, JIT_SCRATCH_A, JIT_SCRATCH_B));
                branchOnDeopt(e, JAI_A64_NE);
            }

            e->inlClosHoist = ch >= 0 ? (unsigned)ch + 1u : 0u;
            e->inlBorrowResult = storeFollows(fn, code, off + 2);
            bool inl = inlineGlobalCall(e, fn, AS_CLOSURE(cv), argc,
                                        (uint32_t)off, (int)rCallee0);
            e->inlClosHoist = 0;
            e->inlBorrowResult = false;
            if (inl) {
                noteClosureSite(e, cslot, (uint32_t)off, AS_CLOSURE(cv));
                off += 2;
                break;
            }
            if (e->failed) return false;

            bool protThrow = e->osr && e->inProtected;
            if (!protThrow &&
                !raiseExitAllowed(e, "a call that can raise inside a try")) {
                return false;
            }

            if (!directCallArgsMatch(e, cfn, cidx + 1u, argc)) return false;
            if (fn->module == NULL ||
                cfn->jitFuncModuleVersion != fn->module->version) {
                e->whyNot = "an indirect callee compiled against an older module";
                return false;
            }
            if (cfn->jitFunc == NULL || cfn->arity != argc) {
                e->whyNot = "the closure this calls has not compiled";
                return false;
            }
            SlotKind rkind = (SlotKind)cfn->jitReturnKind;
            if (rkind != SLOT_INT && rkind != SLOT_FLOAT &&
                rkind != SLOT_BOOL) {
                e->whyNot = "an indirect call whose result kind is not scalar";
                return false;
            }
            unsigned rCallee = rCallee0;

            unsigned calleeArgs = (unsigned)cfn->jitArgCount;
            bool wantsClosure = calleeArgs == argc + 1u;
            if (cfn->module != fn->module || cfn->jitArgBase != 1u ||
                (!wantsClosure && calleeArgs != argc)) {
                e->whyNot = "an indirect callee this tier cannot enter directly";
                return false;
            }
            if (calleeArgs > JIT_MAX_ARITY) {
                e->whyNot = "an indirect callee with too many arguments";
                return false;
            }

            bool writes = !cfn->jitFuncNoWrite;
            if (protThrow && writes) {
                e->whyNot = "a call that can raise inside a try";
                e->failed = true;
                return false;
            }
            if (writes) {
                if (e->selfSlowCount >= JIT_MAX_SELF_SLOW) {
                    e->whyNot = "more slow call sites than the tier tracks";
                    return false;
                }
                if (rCallee < JIT_FIRST_SAVED || rCallee > 28u) {
                    e->whyNot = "a writing indirect callee whose closure is "
                                "not in a saved register";
                    return false;
                }
                if (finishDropsAnArgument(cfn, argc)) {
                    e->whyNot = "a writing indirect callee with a "
                                "parameter it never reads";
                    return false;
                }
            }

            unsigned callRoots = 0;
            bool leaf = jitCallSkipsRoots(e, cfn, !cfn->jitFuncNoWrite);
            if (!leaf) {
                if (!emitRootFill(e, e->descOffset, &callRoots)) return false;
                if (callRoots > 0) emitChainLink(e, callRoots);
            }

            unsigned firstArg = cidx + 1u - (e->depth - e->valueDepth);
            for (unsigned i = 0; i < argc; i++) {
                emit(e, jaiA64MovX(i, valueBankReg(e, firstArg + i)));
            }
            if (wantsClosure) emit(e, jaiA64MovX(argc, rCallee));
            emitConst64(e, JIT_SCRATCH_D,
                        (int64_t)(uintptr_t)cfn->jitFunc);
            noteScratchClobber(e);
            if (leaf) e->callExempt = true;
            emit(e, jaiA64Blr(JIT_SCRATCH_D));

            if (callRoots > 0) emitChainUnlink(e);
            unsigned si = 0;
            if (writes) {
                si = e->selfSlowCount++;
                e->selfSlow[si].roots         = callRoots;
                e->selfSlow[si].stub          = -1;
                e->selfSlow[si].callee        = NULL;
                e->selfSlow[si].calleeFromReg = true;
                e->selfSlow[si].calleeReg     = rCallee;
                e->selfSlow[si].retShape      = 0;
                e->selfSlow[si].retType       = -1;
                if (!deoptRecordAt(e, (uint32_t)off, false,
                                   &e->selfSlow[si].deoptBail)) {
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
                    if (!emitProtectedThrew(e, JAI_A64_NE, (uint32_t)off)) {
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
                branchOnDeoptAt(e, JAI_A64_NE, (uint32_t)off, false);
            }

            for (unsigned i = 0; i <= argc; i++) {
                unsigned r;
                if (!popValue(e, &r, NULL)) return false;
            }
            if (!pushValue(e, rkind, 0, NULL)) return false;
            emit(e, jaiA64MovX(pushReg(e) - 1, 0));
            if (writes) {
                e->selfSlow[si].resultReg = pushReg(e) - 1;
                e->selfSlow[si].returnTo  = (int)e->count;
                e->selfSlow[si].tag = rkind == SLOT_INT   ? VAL_INT
                                    : rkind == SLOT_FLOAT ? VAL_FLOAT
                                                          : VAL_BOOL;
                if (!deoptRecordAt(e, (uint32_t)(off + 2), true,
                                   &e->selfSlow[si].deoptKind)) {
                    e->failed = true;
                    return false;
                }
                e->wroteHeap = true;
            }
            off += 2;
            break;
        }

        if (argc != e->arity) return false;
        if (argc > JIT_MAX_ARITY) {
            return subWhy(e, "a self-call with arguments past the registers");
        }
        e->hasSelfCall = true;
        if (e->dynamicReturn || e->returnKind == SLOT_DYNAMIC) {
            return subWhy(e, "a self-call in a body returning dynamic");
        }
        if (e->depth < argc + 1) return false;
        if (e->stack[e->depth - argc - 1] != SLOT_SELF) return false;

        {
            bool retry = false;
            for (unsigned i = 0; i < argc; i++) {
                unsigned pslot = 1u + i;
                unsigned aidx  = e->depth - argc + i;
                SlotKind ak = e->stack[aidx];
                SlotKind pk = e->localKind[pslot];
                if (ak == SLOT_MAYBE_INST && pk == SLOT_INST) {
                    e->needNullable[pslot] = true;
                    retry = true;
                    continue;
                }
                if (ak != pk) {
                    e->whyNot = "a self-call argument is not the parameter's kind";
                    return false;
                }
                if ((pk == SLOT_INST || pk == SLOT_MAYBE_INST) &&
                    e->localClass[pslot] != NULL &&
                    e->stackClass[aidx] != e->localClass[pslot]) {
                    e->whyNot = "a self-call passing a different class";
                    return false;
                }
            }
            if (retry) {
                e->whyNot = "a parameter is sometimes null";
                return false;
            }
        }

        unsigned selfRoots = 0;
        if (!emitRootFill(e, e->descOffset, &selfRoots)) return false;
        if (selfRoots > 0) emitChainLink(e, selfRoots);

        unsigned first = e->valueDepth - argc;
        for (unsigned i = 0; i < argc; i++) {
            emit(e, jaiA64MovX(i, valueBankReg(e, first + i)));
        }

        if (!e->sawReturn) e->assumedIntReturn = true;

        noteScratchClobber(e);
        branchTo(e, FIXUP_ENTRY, false, 0);
        e->code[e->count - 1] = jaiA64Bl(0);
        if (selfRoots > 0) emitChainUnlink(e);
        if (e->selfSlowCount >= JIT_MAX_SELF_SLOW) {
            e->whyNot = "more self-calls than the tier tracks";
            return false;
        }
        if (!raiseExitAllowed(e, "a call that can raise inside a try")) {
            return false;
        }
        unsigned si = e->selfSlowCount++;
        unsigned resultReg = valueXReg(e, e->valueDepth - argc);
        e->selfSlow[si].roots     = selfRoots;
        e->selfSlow[si].resultReg = resultReg;
        e->selfSlow[si].stub      = -1;
        e->selfSlow[si].callee    = NULL;
        bool instRet = e->returnKind == SLOT_INST ||
                       e->returnKind == SLOT_MAYBE_INST;
        e->selfSlow[si].retType   = instRet ? (int)OBJ_INSTANCE
                                   : e->returnKind == SLOT_LIST ? (int)OBJ_LIST
                                                                 : -1;
        e->selfSlow[si].retShape  = instRet ? e->returnShape : 0;
        if (!deoptRecordAt(e, (uint32_t)off, false,
                           &e->selfSlow[si].deoptBail)) {
            return false;
        }

        if (e->fixupCount >= JIT_MAX_FIXUPS) { e->failed = true; return false; }
        e->fixups[e->fixupCount].instIndex    = (int)e->count;
        e->fixups[e->fixupCount].targetOffset = FIXUP_SELFSLOW - si;
        e->fixups[e->fixupCount].conditional  = true;
        e->fixups[e->fixupCount].depth        = -1;
        e->fixupCount++;
        emit(e, jaiA64CbnzX(1, 0));
        emit(e, jaiA64MovX(resultReg, 0));
        e->selfSlow[si].returnTo = (int)e->count;

        e->depth      -= argc + 1;
        e->valueDepth -= argc;
        if (!pushValue(e, e->returnKind, e->returnShape, NULL)) return false;
        e->selfSlow[si].tag =
              e->returnKind == SLOT_INT   ? VAL_INT
            : e->returnKind == SLOT_FLOAT ? VAL_FLOAT
            : e->returnKind == SLOT_BOOL  ? VAL_BOOL
            : e->returnKind == SLOT_NULL  ? VAL_NULL
                                          : VAL_OBJ;
        if (!deoptRecordAt(e, (uint32_t)off + 2u, true,
                           &e->selfSlow[si].deoptKind)) {
            return false;
        }
        e->wroteHeap = true;
        off += 2;
        break;
    } while (0);
    *offp = off;
    return true;
}

bool emitTailCall(Emit *e, ObjFunction *fn, const uint8_t *code, int *offp,
                  int count) {
    int off = *offp;
    do {
        if (e->inlining) {
            unsigned iargc = code[off + 1];
            int sunk = sinkConstructInline(e, iargc);
            if (sunk < 0) return false;
            if (sunk > 0) {
                off += 2;
                break;
            }
            if (!isClassCallee(e, iargc) || !e->inlShared) {
                e->whyNot = "an inlined tail call that is not a construction";
                return false;
            }
            if (!emitCallOut(e, iargc)) return false;
            off += 2;
            break;
        }
        if (e->osr) {
            e->whyNot = "a return inside an OSR loop";
            return false;
        }
        unsigned argc = code[off + 1];

        if (isClassCallee(e, argc)) {
            if (!emitCallOut(e, argc)) return false;
        } else if (e->depth >= argc + 1u &&
                   e->stack[e->depth - argc - 1] == SLOT_FUNC) {
            if (!emitGlobalCall(e, fn, argc, (uint32_t)off,
                                (uint32_t)(off + 2))) return false;
        } else {
            e->whyNot = "tail callee is neither a class nor a compiled function";
            return false;
        }
        uint32_t tshape = e->depth > 0 ? e->stackShape[e->depth - 1] : 0;
        unsigned r;
        SlotKind k;
        if (!popValue(e, &r, &k)) return false;
        if (!mergeReturnKind(e, k, tshape)) return false;
        emit(e, jaiA64MovX(0, r));
        emitReturnLeave(e, k);
        off += 2;
        if (off < count && code[off] == OP_RETURN) off += 1;
        break;
    } while (0);
    *offp = off;
    return true;
}

#endif
