/* jit_body_invoke.c -- the method-invoke arm of the opcode walk. */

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

static bool siteInvokeReturnsNull(const Chunk *chunk, uint16_t cacheIdx) {
    if (chunk->caches == NULL || (int)cacheIdx >= chunk->cacheCount) {
        return false;
    }
    const InlineCache *ic = &chunk->caches[cacheIdx];
    bool any = false;
    for (int w = 0; w < ic->count && w < JAI_IC_WAYS; w++) {
        if (ic->resultKind[w] == JAI_FB_NONE) continue;
        if (ic->resultKind[w] != JAI_FB_NULL) return false;
        any = true;
    }
    return any;
}

JitArmResult emitClassMethodCall(Emit *e, ObjFunction *fn, Value method,
                                 ObjClass *rcls, ObjString *mname,
                                 unsigned ridx, unsigned argc,
                                 const uint8_t *code, int count,
                                 uint32_t callOff, uint32_t after,
                                 bool mayDiscard,
                                 unsigned startCount, unsigned startDepth,
                                 int *nextp, bool *afterUncondp) {
    if (!IS_CLOSURE(method)) return JIT_ARM_REFUSED;
    if (inlineMethodCall(e, fn, AS_CLOSURE(method), argc, callOff)) {
        *nextp = (int)after;
        return JIT_ARM_OK;
    }
    if (e->failed) return JIT_ARM_REFUSED;
    ObjFunction *mfn = AS_CLOSURE(method)->fn;
    SlotKind rkind = SLOT_NULL;
    uint32_t rshape = 0;
    uint8_t robj = 0;
    ObjClass *rrcls = NULL;
    bool haveKind;
    if (mfn->jitFunc != NULL) {
        rkind = (SlotKind)mfn->jitReturnKind;
        rshape = mfn->jitReturnShape;
        haveKind = true;
        robj = feedbackObjType(mfn->obsReturnKind);
    } else {
        haveKind = observedReturnKind(mfn, &rkind, &rshape, &robj);
    }
    const char *mwhy = NULL;
    if (!haveKind) {
        if (mfn->obsReturnKind == JAI_FB_NONE) e->coldCallee = true;
        mwhy = mfn->obsReturnKind == JAI_FB_NONE
             ? "a method that has not returned yet"
             : mfn->obsReturnKind == JAI_FB_MIXED
             ? "a method whose observed returns disagree"
             : jaiFeedbackIsNullable(mfn->obsReturnKind) && gNoNullableFb
             ? "a method returning a nullable object, on the retry "
               "that sets nullable feedback aside"
             : jaiFeedbackIsNullable(mfn->obsReturnKind)
             ? "a method returning a nullable object of a kind the "
               "stack does not hold"
             : "a method returning an object kind the tier does not model";
    } else if ((rkind == SLOT_INST || rkind == SLOT_MAYBE_INST) &&
               (rshape == 0 || !jaiClassForShape(rshape, &rrcls) ||
                rrcls == NULL)) {
        rrcls = NULL;
        rshape = 0;
    } else if (rkind != SLOT_INT && rkind != SLOT_FLOAT &&
               rkind != SLOT_BOOL && rkind != SLOT_INST &&
               rkind != SLOT_MAYBE_INST && rkind != SLOT_LIST &&
               rkind != SLOT_OBJ && rkind != SLOT_NULL &&
               !(rkind == SLOT_MAYBE_OBJ && jitMaybeObjStackOn())) {
        haveKind = false;
        mwhy = "a method returning %s";
    }
    DiscardKind mdisc = mayDiscard ? discardedAfter(code, (int)after, count)
                                   : DISCARD_NO;
    bool mdiscarded = mdisc != DISCARD_NO;
    if (!haveKind && !mdiscarded) {
        (void)subWhy(e, mwhy, slotKindName(rkind));
        if (dynamicMethodWanted(e, fn, mfn)) {
            JitArmResult dr = emitDynamicMethod(e, method, ridx, argc);
            if (dr == JIT_ARM_OK) {
                *nextp = (int)after;
                return JIT_ARM_OK;
            }
            if (dr == JIT_ARM_REFUSED) return JIT_ARM_REFUSED;
        }
        if (jitInvokeSoftCold() && !e->failed &&
            e->count == startCount && e->depth == startDepth) {
            fpSyncAll(e);
            settleAll(e);
            return JIT_ARM_UNARMED;
        }
        return JIT_ARM_REFUSED;
    }

    if (mfn->jitFunc != NULL) {
        const char *saved = e->whyNot;
        if (emitDirectCall(e, fn, mfn, method, -1, ridx, argc, callOff,
                           after, true)) {
            if (getenv("JAI_JIT_WHY")) {
                fprintf(stderr, "[jit] direct method %s.%s at %d\n",
                        rcls->name ? rcls->name->chars : "?",
                        mname->chars, (int)callOff);
            }
            *nextp = (int)after;
            return JIT_ARM_OK;
        }
        if (e->failed) return JIT_ARM_REFUSED;
        e->whyNot = saved;
    }
    if (mfn->jitFunc == NULL && jitOsrColdWait(e, mfn)) return JIT_ARM_REFUSED;

    if (!emitDescriptor(e, method, ridx, argc + 1,
                        (void *)&jitInvokeMethod)) {
        return JIT_ARM_REFUSED;
    }
    for (unsigned i = 0; i <= argc; i++) {
        unsigned r;
        if (!popValue(e, &r, NULL)) return JIT_ARM_REFUSED;
    }
    if (!haveKind) {
        e->wroteHeap = true;
        if (mdisc == DISCARD_POP_RETURN) {
            if (!emitFusedReturnNull(e, fn)) return JIT_ARM_REFUSED;
            *nextp = (int)after + 1;
            *afterUncondp = true;
            return JIT_ARM_OK;
        }
        *nextp = (int)after + 1;
        return JIT_ARM_OK;
    }
    if (!pushValue(e, rkind, rshape, rrcls)) return JIT_ARM_REFUSED;

    unsigned rat = e->descOffset +
                   (unsigned)offsetof(JitCallDesc, result);
    if (rkind == SLOT_MAYBE_INST) {
        emitMaybeInstResult(e, pushReg(e) - 1, rat, rshape, after);
        e->wroteHeap = true;
        *nextp = (int)after;
        return JIT_ARM_OK;
    }
    if (rkind == SLOT_MAYBE_OBJ) {
        e->stackObjType[e->depth - 1] = robj;
        emitMaybeObjResult(e, pushReg(e) - 1, rat, after);
        e->wroteHeap = true;
        *nextp = (int)after;
        return JIT_ARM_OK;
    }
    unsigned wantTag = rkind == SLOT_INT   ? VAL_INT
                     : rkind == SLOT_FLOAT ? VAL_FLOAT
                     : rkind == SLOT_BOOL  ? VAL_BOOL
                     : rkind == SLOT_NULL  ? VAL_NULL
                                           : VAL_OBJ;
    emit(e, jaiA64LdrW(JIT_SCRATCH_A, 31, rat));
    emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, wantTag));
    branchOnDeoptAt(e, JAI_A64_NE, after, true);
    if (rkind == SLOT_BOOL) {
        emit(e, jaiA64LdrByte(pushReg(e) - 1, 31, rat + 8));
    } else if (rkind == SLOT_NULL) {
        emit(e, jaiA64MovzX(pushReg(e) - 1, 0, 0));
    } else {
        emit(e, jaiA64LdrX(pushReg(e) - 1, 31, rat + 8));
    }
    if (rkind == SLOT_INST) {
        emit(e, jaiA64LdrW(JIT_SCRATCH_A, pushReg(e) - 1,
                           (unsigned)offsetof(Obj, type)));
        emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, OBJ_INSTANCE));
        branchOnDeoptAt(e, JAI_A64_NE, after, true);
    }
    if (rkind == SLOT_INST && rshape != 0) {
        emit(e, jaiA64LdrX(JIT_SCRATCH_A, pushReg(e) - 1,
                           (unsigned)offsetof(ObjInstance, klass)));
        emit(e, jaiA64LdrW(JIT_SCRATCH_A, JIT_SCRATCH_A,
                           (unsigned)offsetof(ObjClass, shapeId)));
        emitConst64(e, JIT_SCRATCH_B, (int64_t)rshape);
        emit(e, jaiA64SubsXReg(31, JIT_SCRATCH_A, JIT_SCRATCH_B));
        branchOnDeoptAt(e, JAI_A64_NE, after, true);
    } else if (rkind == SLOT_LIST) {
        emit(e, jaiA64LdrW(JIT_SCRATCH_A, pushReg(e) - 1,
                           (unsigned)offsetof(Obj, type)));
        emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, OBJ_LIST));
        branchOnDeoptAt(e, JAI_A64_NE, after, true);
    }

    e->wroteHeap = true;
    *nextp = (int)after;
    return JIT_ARM_OK;
}

JitArmResult emitInvoke(Emit *e, ObjFunction *fn, ObjClosure *closure,
                        const uint8_t *code, int *offp, int count,
                        bool *afterUncondp) {
    int off = *offp;
    bool afterUncond = *afterUncondp;
    const unsigned invCount = e->count;
    const unsigned invDepth = e->depth;
    if (e->sinkCount != 0) {
        JitArmResult sr = sinkInvoke(e, fn, code, offp);
        if (sr != JIT_ARM_UNARMED) return sr;
    }
    do {
        uint32_t nameIdx = jaiReadU24(code + off + 1);
        unsigned argc    = code[off + 4];
        if (argc > JIT_MAX_ARGS_OUT - 1) {
            return subWhy(e, "%u arguments, past the cap of %d",
                          argc, JIT_MAX_ARGS_OUT - 1);
        }
        if (!e->callsOut) return subWhy(e, "this region may not call out");
        if (e->depth < argc + 1) {
            return subWhy(e, "the model is %u deep for %u arguments",
                          e->depth, argc);
        }

        unsigned ridx = e->depth - argc - 1;
        SlotKind rk = e->stack[ridx];

        if (rk == SLOT_MAYBE_INST || rk == SLOT_MAYBE_OBJ) {
            settleAll(e);
            emit(e, jaiA64SubsXImm(31, valueXReg(e, ridx - (e->depth - e->valueDepth)), 0));
            branchOnDeopt(e, JAI_A64_EQ);
            rk = rk == SLOT_MAYBE_INST ? SLOT_INST : SLOT_OBJ;
            e->stack[ridx] = rk;
        }

        if (rk == SLOT_LIST && argc == 1 &&
            nameIdx < (uint32_t)fn->chunk.constants.count &&
            IS_STRING(fn->chunk.constants.data[nameIdx]) &&
            strcmp(AS_STRING(fn->chunk.constants.data[nameIdx])->chars,
                   "push") == 0) {
            if (!emitListStore(e, e->stack[e->depth - 1],
                               valueXReg(e, e->valueDepth - 2),
                               pushReg(e) - 1, e->stackLocal[ridx],
                               e->stackLocal[ridx] >= 0 ? e->stackLocal[ridx]
                                                        : JIT_PUSH_UNKNOWN)) {
                return false;
            }
            unsigned drop;
            if (!popValue(e, &drop, NULL)) return false;
            off += 7;
            break;
        }

        if (rk == SLOT_CLASS && jitClassCalls()) {
            ObjClass *scls = e->stackClass[ridx];
            if (scls == NULL) {
                return subWhy(e, "a class receiver the model did not pin");
            }
            if (nameIdx >= (uint32_t)fn->chunk.constants.count) {
                return subWhy(e, "the member name is not in the pool");
            }
            Value sname = fn->chunk.constants.data[nameIdx];
            if (!IS_STRING(sname)) {
                return subWhy(e, "the member name is not a string");
            }
            Value smember;
            if (!jaiTableGetInterned(&scls->statics, AS_STRING(sname),
                                     &smember)) {
                Value smeth;
                if (jaiTableGetInterned(&scls->methods, AS_STRING(sname),
                                        &smeth)) {
                    return subWhy(e, "`%s.%s` is an instance method reached "
                                     "through the class",
                                  scls->name != NULL ? scls->name->chars
                                                     : "?",
                                  AS_STRING(sname)->chars);
                }
                return subWhy(e, "`%s` is not a static of %s",
                              AS_STRING(sname)->chars,
                              scls->name != NULL ? scls->name->chars : "?");
            }
            MethodInfo smi;
            if (jaiClassRestrictedMethod(scls, AS_STRING(sname), &smi)) {
                return subWhy(e, "`%s.%s` is not public",
                              scls->name != NULL ? scls->name->chars : "?",
                              AS_STRING(sname)->chars);
            }
            if (!IS_CLOSURE(smember)) {
                return subWhy(e, "`%s.%s` is a %s, not a function",
                              scls->name != NULL ? scls->name->chars : "?",
                              AS_STRING(sname)->chars,
                              jaiTypeNameStatic(smember));
            }
            JaiEntry *sslot =
                jaiTableFindEntryInterned(&scls->statics, AS_STRING(sname));
            if (sslot == NULL) {
                return subWhy(e, "a static with no table entry");
            }
            if (!emitClassCall(e, scls, sslot, smember, ridx, argc,
                               (uint32_t)(off + 7))) {
                return false;
            }
            if (getenv("JAI_JIT_WHY")) {
                fprintf(stderr, "[jit] static call %s.%s at %d\n",
                        scls->name != NULL ? scls->name->chars : "?",
                        AS_STRING(sname)->chars, off);
            }
            off += 7;
            break;
        }

        if (rk == SLOT_INST) {
            if (inlineMethod(e, closure, nameIdx, argc, off)) {
                off += 7;
                break;
            }

            ObjClass *rcls = e->stackClass[ridx];
            if (nameIdx >= (uint32_t)fn->chunk.constants.count) return false;
            Value mname = fn->chunk.constants.data[nameIdx];
            if (!IS_STRING(mname)) return false;

            if (rcls == NULL) {
                SlotKind rkind;
                unsigned rtag;
                const DiscardKind udisc = discardedAfter(code, off + 7, count);
                const bool discarded = udisc != DISCARD_NO;
                const uint16_t invokeCache = jaiReadU16(code + off + 5);
                bool havePrediction =
                    siteInvokeResultKind(&fn->chunk, invokeCache,
                                         &rkind, &rtag);
                if (!havePrediction && udisc == DISCARD_POP &&
                    siteInvokeReturnsNull(&fn->chunk, invokeCache)) {
                    havePrediction = true;
                    rkind = SLOT_NULL;
                    rtag = VAL_NULL;
                }
                if (!havePrediction && !discarded) {
                    JitArmResult dr = emitDynamicInvoke(e, fn, nameIdx, argc);
                    if (dr == JIT_ARM_OK) { off += 7; break; }
                    if (dr == JIT_ARM_UNARMED) {
                        e->whyNot = "an unpinned receiver's result kind";
                    }
                    return false;
                }

                int picToEnd = -1;
                if (jitPicEnabled()) {
                    if (emitInvokePic1(e, fn, ridx, argc, (uint32_t)off,
                                      (uint32_t)(off + 7),
                                      (int)invokeCache, havePrediction,
                                      havePrediction ? rkind : SLOT_NULL,
                                      &picToEnd)) {
                        vm.jitPicAdmits++;
                    } else {
                        if (e->failed) return false;
                        vm.jitPicRefusals++;
                    }
                }

                bool learn = e->osr && jitPicUpgradeOn() &&
                             fn->chunk.caches != NULL &&
                             (int)invokeCache < fn->chunk.cacheCount;
                if (learn) {
                    emitConst64(e, JIT_SCRATCH_A, (int64_t)(uintptr_t)
                                &fn->chunk.caches[invokeCache]);
                    emit(e, jaiA64StrX(JIT_SCRATCH_A, 31, e->descOffset +
                                       (unsigned)offsetof(JitCallDesc, aux)));
                }
                if (!emitDescriptor(e, mname, ridx, argc + 1,
                                    learn ? (void *)&jitInvokeByNameLearn
                                          : (void *)&jitInvokeByName)) {
                    return false;
                }
                for (unsigned i = 0; i <= argc; i++) {
                    unsigned r;
                    if (!popValue(e, &r, NULL)) return false;
                }
                e->wroteHeap = true;
                if (!havePrediction) {
                    if (udisc == DISCARD_POP_RETURN) {
                        if (!emitFusedReturnNull(e, fn)) return false;
                        off += 8;
                        afterUncond = true;
                        continue;
                    }
                    off += 8;
                    break;
                }
                if (!pushValue(e, rkind, 0, NULL)) return false;
                unsigned rat = e->descOffset +
                               (unsigned)offsetof(JitCallDesc, result);
                emit(e, jaiA64LdrW(JIT_SCRATCH_A, 31, rat));
                emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, rtag));
                branchOnDeoptAt(e, JAI_A64_NE, (uint32_t)(off + 7), true);
                if (rkind == SLOT_BOOL) {
                    emit(e, jaiA64LdrByte(pushReg(e) - 1, 31, rat + 8));
                } else {
                    emit(e, jaiA64LdrX(pushReg(e) - 1, 31, rat + 8));
                }
                for (unsigned pw = 0; pw < e->picExitCount; pw++) {
                    const int at = e->picExits[pw];
                    if (at >= 0 && at < (int)e->count &&
                        e->count <= JIT_MAX_INSTS) {
                        e->code[at] =
                            jaiA64B((int32_t)((int)e->count - at));
                    }
                }
                e->picExitCount = 0;
                off += 7;
                break;
            }
            Value method;
            if (!jaiClassFindMethod(rcls, AS_STRING(mname), &method)) {
                return false;
            }
            int next = off;
            JitArmResult mr = emitClassMethodCall(
                e, fn, method, rcls, AS_STRING(mname), ridx, argc, code,
                count, (uint32_t)off, (uint32_t)(off + 7), true, invCount,
                invDepth, &next, &afterUncond);
            if (mr == JIT_ARM_UNARMED) goto unarmedOpcode;
            if (mr != JIT_ARM_OK) return mr;
            off = next;
            break;
        }

        if (rk == SLOT_OBJ) {
            Value oseen = e->stackSeen[ridx];
            bool  oProbe = false;
            Value oNameEarly =
                nameIdx < (uint32_t)fn->chunk.constants.count
                    ? fn->chunk.constants.data[nameIdx] : NULL_VAL;
            const char *oNameChars =
                IS_STRING(oNameEarly) ? AS_STRING(oNameEarly)->chars : "?";
            if (!IS_OBJ(oseen)) {
                if (e->stackObjType[ridx] == (uint8_t)(OBJ_STRING + 1)) {
                    ObjString *empty = jaiStringIntern("", 0);
                    if (empty == NULL) return false;
                    oseen = OBJ_VAL((Obj *)empty);
                    oProbe = true;
                } else if (listProbeOn() &&
                           e->stackObjType[ridx] == (uint8_t)(OBJ_LIST + 1)) {
                    ObjList *probe = jaiListNew(0);
                    if (probe == NULL) return false;
                    oseen = OBJ_VAL((Obj *)probe);
                    oProbe = true;
                } else if (jitDictProbeOn() &&
                           e->stackObjType[ridx] == (uint8_t)(OBJ_DICT + 1)) {
                    oseen = OBJ_VAL((Obj *)jitDictProbe());
                } else {
                    if (e->stackObjType[ridx] != 0) {
                        return subWhy(e,
                            "`.%s()` on a predicted %s with no sample to "
                            "probe", oNameChars,
                            jaiObjTypeName((ObjType)(e->stackObjType[ridx] - 1)));
                    }
                    return subWhy(e, "`.%s()` on an object with no sample "
                                  "and no known type", oNameChars);
                }
            }
            if (nameIdx >= (uint32_t)fn->chunk.constants.count) return false;
            Value oname = fn->chunk.constants.data[nameIdx];
            if (!IS_STRING(oname)) return false;
            if (IS_ENUM_VAL(oseen)) {
                return subWhy(e, "`.%s()` on an enum value, whose builtins its "
                                 "own methods and fields can shadow",
                              AS_STRING(oname)->chars);
            }
            Value obound;
            if (oProbe) jaiGCPushRoot(oseen);
            bool oFound = jaiBuiltinMethod(oseen, AS_STRING(oname), &obound);
            if (oProbe) jaiGCPopRoot();
            if (!oFound) {
                return subWhy(e, "`%s.%s` is not a builtin of the observed "
                                 "receiver's type",
                              jaiTypeNameStatic(oseen),
                              AS_STRING(oname)->chars);
            }
            if (IS_MODULE(oseen) && IS_BOUND(obound)) {
                return subWhy(e, "`%s` is a bound method stored in a module, "
                                 "whose receiver is not the module",
                              AS_STRING(oname)->chars);
            }
            Value onative = IS_BOUND(obound) ? AS_BOUND(obound)->method
                                             : obound;
            if (IS_MODULE(oseen) && !IS_BOUND(obound) &&
                IS_NATIVE(onative) && jitModuleNativeCalls()) {
                unsigned mnCount = e->count;
                unsigned mnDepth = e->depth;
                if (!emitModuleNativeCall(e, &fn->chunk, AS_MODULE(oseen),
                                          onative,
                                          ridx, argc,
                                          (uint32_t)(off + 7))) {
                    if (!e->failed && e->count == mnCount &&
                        e->depth == mnDepth) {
                        goto unarmedOpcode;
                    }
                    return false;
                }
                if (getenv("JAI_JIT_WHY")) {
                    fprintf(stderr, "[jit] module native call %s.%s at %d\n",
                            AS_MODULE(oseen)->name != NULL
                                ? AS_MODULE(oseen)->name->chars : "?",
                            AS_STRING(oname)->chars, off);
                }
                off += 7;
                break;
            }
            if (!IS_NATIVE(onative)) {
                if (IS_MODULE(oseen) && !IS_BOUND(obound) &&
                    IS_CLOSURE(onative) && jitModuleCalls()) {
                    if (!emitModuleCall(e, AS_MODULE(oseen), onative, ridx,
                                        argc, (uint32_t)(off + 7))) {
                        return false;
                    }
                    if (getenv("JAI_JIT_WHY")) {
                        fprintf(stderr, "[jit] module call %s.%s at %d\n",
                                AS_MODULE(oseen)->name != NULL
                                    ? AS_MODULE(oseen)->name->chars : "?",
                                AS_STRING(oname)->chars, off);
                    }
                    off += 7;
                    break;
                }
                return subWhy(e, "%s.%s is a %s, not a builtin",
                              jaiTypeNameStatic(oseen),
                              AS_STRING(oname)->chars,
                              jaiTypeNameStatic(onative));
            }

            const JaiJitFieldRead *ofr = jaiJitFieldReadFor(
                OBJ_TYPE(oseen), AS_STRING(oname)->chars,
                AS_STRING(oname)->length, argc);

            DiscardKind odisc = discardedAfter(code, off + 7, count);
            bool odiscarded = odisc != DISCARD_NO;
            SlotKind orkind = SLOT_INT;
            unsigned owantTag = VAL_INT;
            uint8_t  orObjType = 0;
            bool     orGuarded = false;
            bool     oDyn = false;
            if (ofr == NULL && !odiscarded) {
                uint8_t fb = jaiInvokeResultFeedback(
                    &fn->chunk, jaiReadU16(code + off + 5), oseen);
                if (!feedbackSlotKind(fb, &orkind, &owantTag, &orObjType) &&
                    !(orGuarded = objResultKind(fb, &orkind, &orObjType))) {
                    if (e->inlining || e->mapKernel) {
                        return subWhy(e, "`%s.%s` has no usable result kind (%s)",
                                      jaiTypeNameStatic(oseen),
                                      AS_STRING(oname)->chars,
                                      jaiFeedbackName(fb));
                    }
                    oDyn = true;
                }
            }

            emit(e, jaiA64LdrW(JIT_SCRATCH_A, pushReg(e) - argc - 1,
                               (unsigned)offsetof(Obj, type)));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A,
                                   (unsigned)OBJ_TYPE(oseen)));
            branchOnDeopt(e, JAI_A64_NE);

            if (ofr != NULL) {
                if (!emitFieldRead(e, ofr, onative, ridx, argc,
                                   (uint32_t)(off + 7))) {
                    return false;
                }
                off += 7;
                break;
            }

            if (OBJ_TYPE(oseen) == OBJ_DICT && argc == 2 && !odiscarded && !oDyn &&
                AS_STRING(oname)->length == 3 &&
                memcmp(AS_STRING(oname)->chars, "get", 3) == 0) {
                (void)emitDictAddFused(e, &fn->chunk, off, count, ridx);
            }
            LeafFix ofx;
            ofx.on = false;
            if (OBJ_TYPE(oseen) == OBJ_DICT && (argc == 1 || argc == 2) && !oDyn &&
                AS_STRING(oname)->length == 3 &&
                memcmp(AS_STRING(oname)->chars, "get", 3) == 0 &&
                dictLeafKeyAt(e, ridx + 1) &&
                holdsRegister(e->stack[ridx + argc])) {
                unsigned vd = e->valueDepth;
                emitDictLeafGet(e, valueXReg(e, vd - argc - 1),
                                valueXReg(e, vd - argc), e->stack[ridx + 1],
                                argc == 2 ? (int)(vd - 1) : -1,
                                argc == 2 ? e->stack[ridx + 2] : SLOT_NULL,
                                false, &ofx);
            }
            leafSlowHere(e, &ofx);
            if (!emitDescriptor(e, onative, ridx, argc + 1,
                                (void *)&jitInvokeNative)) {
                return false;
            }
            leafDoneHere(e, &ofx);
            for (unsigned i = 0; i <= argc; i++) {
                unsigned r;
                if (!popValue(e, &r, NULL)) return false;
            }
            e->wroteHeap = true;
            if (odiscarded) {
                if (odisc == DISCARD_POP_RETURN) {
                    if (!emitFusedReturnNull(e, fn)) return false;
                    off += 8;
                    afterUncond = true;
                    continue;
                }
                off += 8;
                break;
            }
            if (orGuarded) {
                if (!emitCallOutResult(e, orkind, 0, NULL,
                                       (uint32_t)(off + 7), orObjType)) {
                    return false;
                }
                off += 7;
                break;
            }
            if (oDyn) {
                if (!pushDynamicResult(e)) return false;
                off += 7;
                break;
            }
            if (!pushValue(e, orkind, 0, NULL)) return false;
            if (orkind == SLOT_OBJ) {
                e->stackObjType[e->depth - 1] = orObjType;
            }
            unsigned orat = e->descOffset +
                            (unsigned)offsetof(JitCallDesc, result);
            emit(e, jaiA64LdrW(JIT_SCRATCH_A, 31, orat));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, owantTag));
            branchOnDeoptAt(e, JAI_A64_NE, (uint32_t)(off + 7), true);
            if (orkind == SLOT_BOOL) {
                emit(e, jaiA64LdrByte(pushReg(e) - 1, 31, orat + 8));
            } else {
                emit(e, jaiA64LdrX(pushReg(e) - 1, 31, orat + 8));
            }
            off += 7;
            break;
        }

        if (rk != SLOT_LIST) {
            (void)subWhy(e, "a receiver of kind %s", slotKindName(rk));
            if (jitInvokeSoftRecv() && !e->failed &&
                e->count == invCount && e->depth == invDepth) {
                fpSyncAll(e);
                settleAll(e);
                goto unarmedOpcode;
            }
            return JIT_ARM_REFUSED;
        }
        if (nameIdx >= (uint32_t)fn->chunk.constants.count) return false;
        Value nameVal = fn->chunk.constants.data[nameIdx];
        if (!IS_STRING(nameVal)) return false;

        if (jaiLazyEnumerateOn() && argc == 0 &&
            off + 8 < count && code[off + 7] == OP_GET_ITER &&
            code[off + 8] == OP_FOR_ITER_PAIR &&
            AS_STRING(nameVal) == vm.strEnumerate) {
            Value probe = e->stackSeen[ridx];
            Value sample = NULL_VAL;
            if (IS_LIST(probe) && AS_LIST(probe)->count > 0) {
                bool mixed = false;
                if (!jitListHeadSample(AS_LIST(probe), 0, &sample, &mixed)) {
                    return subWhy(e, "enumerating a list whose elements are "
                                     "too often null");
                }
                if (mixed) {
                    return subWhy(e, "enumerating a list holding instances "
                                     "of several classes");
                }
            }
            if (IS_NULL(sample)) sample = e->stackElem[ridx];
            if (IS_NULL(sample)) {
                return subWhy(e, "enumerating a list with nothing to look at");
            }
            if (!emitDescriptor(e, NULL_VAL, ridx, 1,
                                (void *)&jitMakeEnumIter)) {
                return false;
            }
            unsigned edrop;
            if (!popValue(e, &edrop, NULL)) return false;
            if (!pushValue3(e, SLOT_ITER, 5, NULL, sample, -1)) return false;
            emit(e, jaiA64LdrX(pushReg(e) - 1, 31,
                               e->descOffset +
                                   (unsigned)offsetof(JitCallDesc, result) + 8));
            e->wroteHeap = true;
            off += 8;
            break;
        }

        Value probe = e->stackSeen[ridx];
        bool madeProbe = false;
        if (!IS_LIST(probe)) {
            ObjList *tmp = jaiListNew(0);
            probe = OBJ_VAL(tmp);
            jaiGCPushRoot(probe);
            madeProbe = true;
        }
        Value bound;
        bool found = jaiBuiltinMethod(probe, AS_STRING(nameVal), &bound);
        if (madeProbe) jaiGCPopRoot();
        if (!found) return false;
        Value nativeVal = IS_BOUND(bound) ? AS_BOUND(bound)->method : bound;
        if (!IS_NATIVE(nativeVal)) return false;

        DiscardKind ldisc = discardedAfter(code, off + 7, count);
        bool discarded = ldisc != DISCARD_NO;
        const JaiJitFieldRead *lfr = jaiJitFieldReadFor(
            OBJ_LIST, AS_STRING(nameVal)->chars, AS_STRING(nameVal)->length,
            argc);
        SlotKind lrkind = SLOT_INT;
        unsigned lrtag = VAL_INT;
        uint8_t lrObjType = 0;
        bool lDyn = false;
        if (lfr == NULL && !discarded) {
            if (!jitListResult()) {
                return subWhy(e, "`list.%s` is neither a field read nor "
                                 "discarded", AS_STRING(nameVal)->chars);
            }
            uint8_t lfb = jaiInvokeResultFeedback(
                &fn->chunk, jaiReadU16(code + off + 5), probe);
            if (!feedbackSlotKind(lfb, &lrkind, &lrtag, &lrObjType)) {
                if (e->inlining || e->mapKernel) {
                    return subWhy(e, "`list.%s` has no usable result kind (%s)",
                                  AS_STRING(nameVal)->chars,
                                  jaiFeedbackName(lfb));
                }
                lDyn = true;
            }
        }

        if (lfr != NULL) {
            if (!emitFieldRead(e, lfr, nativeVal, ridx, argc,
                               (uint32_t)(off + 7))) {
                return false;
            }
            off += 7;
            break;
        }

        if (!emitDescriptor(e, nativeVal, ridx, argc + 1,
                            (void *)&jitInvokeNative)) {
            return false;
        }

        for (unsigned i = 0; i <= argc; i++) {
            unsigned r;
            if (!popValue(e, &r, NULL)) return false;
        }
        e->wroteHeap = true;
        if (discarded) {
            if (ldisc == DISCARD_POP_RETURN) {
                if (!emitFusedReturnNull(e, fn)) return false;
                off += 8;
                afterUncond = true;
                continue;
            }
            off += 8;
            break;
        }
        if (lDyn) {
            if (!pushDynamicResult(e)) return false;
            off += 7;
            break;
        }
        if (!pushValue(e, lrkind, 0, NULL)) return false;
        if (lrkind == SLOT_OBJ) e->stackObjType[e->depth - 1] = lrObjType;
        unsigned lrat = e->descOffset +
                        (unsigned)offsetof(JitCallDesc, result);
        emit(e, jaiA64LdrW(JIT_SCRATCH_A, 31, lrat));
        emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, lrtag));
        branchOnDeoptAt(e, JAI_A64_NE, (uint32_t)(off + 7), true);
        if (lrkind == SLOT_BOOL) {
            emit(e, jaiA64LdrByte(pushReg(e) - 1, 31, lrat + 8));
        } else {
            emit(e, jaiA64LdrX(pushReg(e) - 1, 31, lrat + 8));
        }
        off += 7;
        break;
    } while (0);
    *offp = off;
    *afterUncondp = afterUncond;
    return JIT_ARM_OK;
unarmedOpcode:
    *offp = off;
    *afterUncondp = afterUncond;
    return JIT_ARM_UNARMED;
}

#endif
