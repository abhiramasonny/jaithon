// Inline cache for an OP_INVOKE whose receiver class could not be pinned: a guarded direct call per recorded way.

#include "vm/jit/jit_arm64.h"
#include "vm/jit/jit_field_read.h"
#include "vm/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <string.h>
#include "vm/jit/jit_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

static bool jitPicInlineOnlyOn(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("JAITHON_JIT_PIC_INLINE_ONLY");
        on = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return on != 0;
}

bool jitPicEnabled(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("JAITHON_JIT_PIC");
        on = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return on != 0;
}

static bool jitPic1Admissible(Emit *e, ObjFunction *caller, ObjFunction *cfn,
                              unsigned ridx, unsigned argc, uint32_t shape) {
    if (cfn->module != caller->module) return false;
    if (caller->module == NULL ||
        cfn->jitFuncModuleVersion != caller->module->version) {
        return false;
    }
    if (cfn->jitArgBase != 0u) return false;
    unsigned nargs = argc + 1u;
    unsigned calleeArgs = (unsigned)cfn->jitArgCount;
    bool wantsClosure = calleeArgs == nargs + 1u;
    if (!wantsClosure && calleeArgs != nargs) return false;
    if (calleeArgs > JIT_MAX_ARITY) return false;
    if (wantsClosure &&
        (SlotKind)cfn->jitParamKind[nargs] != SLOT_CLOSURE) {
        return false;
    }
    if ((SlotKind)cfn->jitParamKind[0] != SLOT_INST) return false;
    if (cfn->jitParamShape[0] != shape) return false;
    for (unsigned i = 1; i < nargs; i++) {
        unsigned idx = ridx + i;
        SlotKind have = e->stack[idx];
        SlotKind want = (SlotKind)cfn->jitParamKind[i];
        if (!holdsRegister(have)) return false;
        if (want == SLOT_OPAQUE) continue;
        if (want == SLOT_MAYBE_INST) {
            if (have != SLOT_INST && have != SLOT_MAYBE_INST) return false;
        } else if (have != want) {
            return false;
        }
        if ((want == SLOT_INST || want == SLOT_MAYBE_INST) &&
            cfn->jitParamShape[i] != 0 &&
            e->stackShape[idx] != cfn->jitParamShape[i]) {
            return false;
        }
    }
    if (!cfn->jitReturnKnown && jitReturnKnownOn()) return false;
    if (!cfn->jitFuncNoWrite && e->selfSlowCount >= JIT_MAX_SELF_SLOW) {
        return false;
    }
    if (!cfn->jitFuncNoWrite && finishDropsAnArgument(cfn, nargs)) {
        return false;
    }
    return true;
}

bool emitInvokePic1(Emit *e, ObjFunction *fn, unsigned ridx,
                           unsigned argc, uint32_t callOff, uint32_t after,
                           int siteCache, bool havePrediction, SlotKind rkind,
                           int *toEnd) {
    if (!havePrediction) {
        return subWhy(e, "no predicted result kind to join the arm on");
    }
    if (rkind != SLOT_INT && rkind != SLOT_FLOAT && rkind != SLOT_BOOL) {
        return subWhy(e, "an unpinned receiver returning something with a shape");
    }
    if (siteCache < 0 || fn->chunk.caches == NULL ||
        siteCache >= fn->chunk.cacheCount) {
        return subWhy(e, "no inline cache recorded for this site");
    }
    const InlineCache *ic = &fn->chunk.caches[siteCache];
    if (ic->state != IC_MONO && ic->state != IC_POLY &&
        ic->state != IC_MEGA) {
        return subWhy(e, "the site's cache is empty");
    }
    if (ic->count == 0) return subWhy(e, "the site's cache has no way filled");
    if (ridx + argc + 1u > JIT_MAX_STACK) {
        return subWhy(e, "past the stack depth the model can describe");
    }
    unsigned    wayShape[JAI_IC_WAYS];
    Value       wayVal  [JAI_IC_WAYS];
    ObjFunction *wayFn  [JAI_IC_WAYS];
    ObjClass    *wayCls [JAI_IC_WAYS];
    bool        wayInlineOnly[JAI_IC_WAYS];
    unsigned    ways = 0;
    unsigned    curable = 0;

    for (int w = 0; w < ic->count && w < JAI_IC_WAYS; w++) {
        const char *drop = NULL;
        Value cv = ic->cached[w];
        ObjFunction *cf = IS_CLOSURE(cv) ? AS_CLOSURE(cv)->fn : NULL;
        ObjClass *cc = NULL;
        bool later = false;
        if (ic->payload[w] != 0) drop = "not public";
        else if (cf == NULL) drop = "not a closure";
        else if (cf->jitFunc == NULL) {
            drop = "callee not compiled";
            later = true;
        } else if ((SlotKind)cf->jitReturnKind != rkind ||
                 cf->jitReturnShape != 0) {
            drop = "callee returns another kind";
        } else if (!jaiClassForShape(ic->shapeId[w], &cc) || cc == NULL) {
            drop = "class not on record";
            later = true;
        } else if (!jitPic1Admissible(e, fn, cf, ridx, argc, ic->shapeId[w])) {
            drop = "not admissible";
        }
        bool inlineOnly = false;
        if (drop != NULL && cf != NULL && ic->payload[w] == 0 &&
            jitPicInlineOnlyOn() && !e->noInline && cf->upvalueCount == 0 &&
            (cf->jitFunc == NULL || drop[0] == 'n')) {
            ObjClass *ic2 = NULL;
            SlotKind ok2;
            uint32_t oshape = 0;
            bool kindOk = cf->jitFunc != NULL
                ? ((SlotKind)cf->jitReturnKind == rkind &&
                   cf->jitReturnShape == 0)
                : (observedReturnKind(cf, &ok2, &oshape, NULL) &&
                   ok2 == rkind && oshape == 0);
            if (kindOk && jaiClassForShape(ic->shapeId[w], &ic2) && ic2 != NULL) {
                cc = ic2;
                inlineOnly = true;
                drop = NULL;
            }
        }
        if (drop != NULL) {
            if (later) curable++;
            if (getenv("JAI_JIT_WHY")) {
                fprintf(stderr, "[jit] pic way %d at %u dropped: %s\n",
                        w, callOff, drop);
            }
            continue;
        }
        wayShape[ways] = ic->shapeId[w];
        wayVal[ways]   = cv;
        wayFn[ways]    = cf;
        wayCls[ways]   = cc;
        wayInlineOnly[ways] = inlineOnly;
        ways++;
    }
    if (e->osr && (curable > 0 ||
                   (ic->state != IC_MEGA && ic->count < JAI_IC_WAYS))) {
        jitOsrPicShort(siteCache, ways, rkind);
    }
    if (ways == 0) return subWhy(e, "no way of this site's cache is usable");

    settleAll(e);
    fpReleaseAll(e);
    if (e->fpLive != 0) {
        return subWhy(e, "an unpinned receiver with a value in the float bank");
    }

    unsigned rreg = valueXReg(e, ridx - (e->depth - e->valueDepth));
    emit(e, jaiA64LdrX(JIT_SCRATCH_A, rreg,
                       (unsigned)offsetof(ObjInstance, klass)));
    emit(e, jaiA64LdrW(JIT_SCRATCH_A, JIT_SCRATCH_A,
                       (unsigned)offsetof(ObjClass, shapeId)));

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

    int armMiss[JAI_IC_WAYS];
    for (unsigned w = 0; w < ways; w++) {
        if (wayShape[w] <= 4095u) {
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_A, wayShape[w]));
        } else {
            emitConst64(e, JIT_SCRATCH_B, (int64_t)wayShape[w]);
            emit(e, jaiA64SubsXReg(31, JIT_SCRATCH_A, JIT_SCRATCH_B));
        }
        armMiss[w] = (int)e->count;
        emit(e, jaiA64BCond(JAI_A64_NE, 0));

        e->depth      = saveDepth;
        e->valueDepth = saveValueDepth;
        memcpy(e->stack,      saveKind,  sizeof saveKind);
        memcpy(e->stackShape, saveShape, sizeof saveShape);
        memcpy(e->stackClass, saveClass, sizeof saveClass);
        memcpy(e->stackSeen,  saveSeen,  sizeof saveSeen);
        e->stack[ridx]      = SLOT_INST;
        e->stackShape[ridx] = wayShape[w];
        e->stackClass[ridx] = wayCls[w];

        unsigned inlCount = e->count;
        if (inlineMethodCall(e, fn, AS_CLOSURE(wayVal[w]), argc, callOff)) {
            if (e->depth == 0 || e->stack[e->depth - 1] != rkind) {
                gInlineFailed = true;
                e->failed = true;
                return false;
            }
            fpSyncAll(e);
            settleAll(e);
            if (getenv("JAI_JIT_WHY")) {
                fprintf(stderr, "[jit] pic way %u inlined (%u instructions)\n",
                        w, e->count - inlCount);
            }
        } else if (e->failed) {
            return false;
        } else if (wayInlineOnly[w]) {
            if (e->count != inlCount) { e->failed = true; return false; }
            if (armMiss[w] < (int)e->count && e->count <= JIT_MAX_INSTS) {
                e->code[armMiss[w]] =
                    jaiA64BCond(JAI_A64_NE, (int32_t)((int)e->count - armMiss[w]));
            }
            continue;
        } else if (!emitDirectCall(e, fn, wayFn[w], wayVal[w], -1, ridx, argc,
                            callOff, after, true)) {
            e->failed = true;
            return false;
        }
        if (e->picExitCount >= JIT_MAX_PIC_EXITS) {
            e->failed = true;
            return false;
        }
        e->picExits[e->picExitCount++] = (int)e->count;
        emit(e, jaiA64B(0));

        // NE: a shape that does not match must skip this call, not take it.
        if (armMiss[w] < (int)e->count && e->count <= JIT_MAX_INSTS) {
            e->code[armMiss[w]] =
                jaiA64BCond(JAI_A64_NE, (int32_t)((int)e->count - armMiss[w]));
        }
    }

    e->depth      = saveDepth;
    e->valueDepth = saveValueDepth;
    memcpy(e->stack,      saveKind,  sizeof saveKind);
    memcpy(e->stackShape, saveShape, sizeof saveShape);
    memcpy(e->stackClass, saveClass, sizeof saveClass);
    memcpy(e->stackSeen,  saveSeen,  sizeof saveSeen);

    if (getenv("JAI_JIT_WHY")) {
        fprintf(stderr, "[jit] pic %u-way (of %u recorded, state %d) at %u\n",
                ways, (unsigned)ic->count, (int)ic->state, callOff);
    }

    e->depth      = saveDepth;
    e->valueDepth = saveValueDepth;
    memcpy(e->stack,      saveKind,  sizeof saveKind);
    memcpy(e->stackShape, saveShape, sizeof saveShape);
    memcpy(e->stackClass, saveClass, sizeof saveClass);
    memcpy(e->stackSeen,  saveSeen,  sizeof saveSeen);
    return true;
}

#endif
