// Resolves globals, static fields and module members for the arm64 JIT, along with the guards
// that keep those resolutions valid and the slot-kind inference built on them.

#include "vm/jit/jit_arm64.h"
#include "vm/jit/jit_field_read.h"
#include "vm/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <string.h>
#include "vm/jit/jit_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

ObjClass *globalClass(ObjClosure *closure, uint32_t nameIdx) {
    ObjFunction *fn = closure->fn;
    if (fn->module == NULL) return NULL;
    if (nameIdx >= (uint32_t)fn->chunk.constants.count) return NULL;
    Value name = fn->chunk.constants.data[nameIdx];
    if (!IS_STRING(name)) return NULL;
    Value bound;
    if (jaiModuleGet(fn->module, AS_STRING(name), &bound))
        return IS_CLASS(bound) ? AS_CLASS(bound) : NULL;
    if (vm.builtins == NULL) return NULL;
    if (!jitBuiltinClass()) return NULL;
    if (!jaiModuleGet(vm.builtins, AS_STRING(name), &bound)) return NULL;
    return IS_CLASS(bound) ? AS_CLASS(bound) : NULL;
}

ObjEnum *globalEnum(ObjClosure *closure, uint32_t nameIdx) {
    ObjFunction *fn = closure->fn;
    if (fn->module == NULL) return NULL;
    if (nameIdx >= (uint32_t)fn->chunk.constants.count) return NULL;
    Value name = fn->chunk.constants.data[nameIdx];
    if (!IS_STRING(name)) return NULL;
    Value bound;
    if (jaiModuleGet(fn->module, AS_STRING(name), &bound))
        return IS_ENUM(bound) ? (ObjEnum *)AS_OBJ(bound) : NULL;
    if (vm.builtins == NULL) return NULL;
    if (!jaiModuleGet(vm.builtins, AS_STRING(name), &bound)) return NULL;
    return IS_ENUM(bound) ? (ObjEnum *)AS_OBJ(bound) : NULL;
}

bool firstLiveEntry(const JaiTable *t, Value *key, Value *value) {
    if (t->entries == NULL) return false;
    for (int i = 0; i < t->orderCount; i++) {
        const int32_t slot = t->order[i];
        if (slot < 0) continue;
        *key   = t->entries[slot].key;
        *value = t->entries[slot].value;
        return true;
    }
    return false;
}

ObjFunction *globalFunction(ObjClosure *closure, uint32_t nameIdx,
                                   Value *out) {
    ObjFunction *fn = closure->fn;
    if (fn->module == NULL) return NULL;
    if (nameIdx >= (uint32_t)fn->chunk.constants.count) return NULL;
    Value name = fn->chunk.constants.data[nameIdx];
    if (!IS_STRING(name)) return NULL;
    Value bound;
    if (!jaiModuleGet(fn->module, AS_STRING(name), &bound)) return NULL;
    if (!IS_CLOSURE(bound)) return NULL;
    *out = bound;
    return AS_CLOSURE(bound)->fn;
}

ObjNative *globalNative(ObjClosure *closure, uint32_t nameIdx,
                               Value *out) {
    ObjFunction *fn = closure->fn;
    if (fn->module == NULL || vm.builtins == NULL) return NULL;
    if (nameIdx >= (uint32_t)fn->chunk.constants.count) return NULL;
    Value name = fn->chunk.constants.data[nameIdx];
    if (!IS_STRING(name)) return NULL;
    Value shadow;
    if (jaiModuleGet(fn->module, AS_STRING(name), &shadow)) return NULL;
    Value bound;
    if (!jaiModuleGet(vm.builtins, AS_STRING(name), &bound)) return NULL;
    if (!IS_NATIVE(bound)) return NULL;
    *out = bound;
    return AS_NATIVE(bound);
}

ObjModule *globalNamespace(ObjClosure *closure, uint32_t nameIdx) {
    ObjFunction *fn = closure->fn;
    if (fn->module == NULL || vm.builtins == NULL) return NULL;
    if (nameIdx >= (uint32_t)fn->chunk.constants.count) return NULL;
    Value name = fn->chunk.constants.data[nameIdx];
    if (!IS_STRING(name)) return NULL;
    Value shadow;
    if (jaiModuleGet(fn->module, AS_STRING(name), &shadow)) return NULL;
    Value bound;
    if (!jaiModuleGet(vm.builtins, AS_STRING(name), &bound)) return NULL;
    if (!IS_MODULE(bound)) return NULL;
    return AS_MODULE(bound);
}

bool globalIsSelf(ObjClosure *closure, uint32_t nameIdx) {
    ObjFunction *fn = closure->fn;
    if (fn->module == NULL) return false;
    if (nameIdx >= (uint32_t)fn->chunk.constants.count) return false;
    Value name = fn->chunk.constants.data[nameIdx];
    if (!IS_STRING(name)) return false;

    Value bound;
    if (!jaiModuleGet(fn->module, AS_STRING(name), &bound)) return false;
    return IS_CLOSURE(bound) && AS_CLOSURE(bound)->fn == fn;
}

// Entry addresses move only on the events keyVersion counts, so a compiled load can bake one.
JaiEntry *globalSlot(Emit *e, ObjClosure *closure, uint32_t nameIdx,
                            Value *out) {
    ObjFunction *fn = closure->fn;
    if (fn->module == NULL) return NULL;
    if (nameIdx >= (uint32_t)fn->chunk.constants.count) return NULL;
    Value name = fn->chunk.constants.data[nameIdx];
    if (!IS_STRING(name)) return NULL;
    JaiTable *t = &fn->module->globals;
    JaiEntry *slot = jaiTableFindEntryInterned(t, AS_STRING(name));
    if (slot == NULL) return NULL;
    if (e->globalsTable == NULL) {
        e->globalsTable = t;
        e->globalsKeyVersion = t->keyVersion;
    } else if (e->globalsTable != t) {
        return NULL;
    }
    if (out != NULL) *out = slot->value;
    return slot;
}

void emitGlobalsGuard(Emit *e) {
    uint32_t site = e->inlining ? e->inlIp : e->curOffset;
    if (e->measuring) {
        if (e->globalSiteCount < JIT_MAX_GLOBAL_SITES) {
            e->globalOff[e->globalSiteCount++] = site;
        } else {
            e->globalSiteSpill = true;
        }
    } else {
        for (unsigned i = 0; i < e->guardHoistCount; i++) {
            if (site >= e->guardHoist[i].top && site < e->guardHoist[i].end) {
                return;
            }
        }
    }
    uint32_t at = e->globalsKeyVersion;
    emitConst64(e, JIT_SCRATCH_D,
                (int64_t)(uintptr_t)&e->globalsTable->keyVersion);
    emit(e, jaiA64LdrW(JIT_SCRATCH_C, JIT_SCRATCH_D, 0));
    if (at <= 0xfffu) {
        emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_C, at));
    } else {
        emitConst64(e, JIT_SCRATCH_B, (int64_t)at);
        emit(e, jaiA64SubsX(31, JIT_SCRATCH_C, JIT_SCRATCH_B));
    }
    branchOnDeopt(e, JAI_A64_NE);
}

bool jitStaticFieldEnabled(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("JAITHON_JIT_STATIC_FIELD");
        on = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return on != 0;
}

JaiEntry *staticFieldSlot(Emit *e, ObjClass *klass, ObjString *name) {
    JaiTable *t = &klass->statics;
    JaiEntry *slot = jaiTableFindEntryInterned(t, name);
    if (slot == NULL) return NULL;
    if (e->staticsTable == NULL) {
        e->staticsTable = t;
        e->staticsKeyVersion = t->keyVersion;
    } else if (e->staticsTable != t) {
        return NULL;
    }
    return slot;
}

JaiEntry *moduleMemberSlot(Emit *e, ObjModule *m, ObjString *name) {
    JaiTable *t = &m->globals;
    JaiEntry *slot = jaiTableFindEntryInterned(t, name);
    if (slot == NULL) return NULL;
    if (e->modTable == NULL) {
        e->modTable = t;
        e->modKeyVersion = t->keyVersion;
    } else if (e->modTable != t) {
        return NULL;
    }
    return slot;
}

void emitModuleGuard(Emit *e) {
    uint32_t at = e->modKeyVersion;
    emitConst64(e, JIT_SCRATCH_D,
                (int64_t)(uintptr_t)&e->modTable->keyVersion);
    emit(e, jaiA64LdrW(JIT_SCRATCH_C, JIT_SCRATCH_D, 0));
    if (at <= 0xfffu) {
        emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_C, at));
    } else {
        emitConst64(e, JIT_SCRATCH_B, (int64_t)at);
        emit(e, jaiA64SubsX(31, JIT_SCRATCH_C, JIT_SCRATCH_B));
    }
    branchOnDeopt(e, JAI_A64_NE);
}

static bool retListKindOn(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("JAITHON_JIT_RET_LIST");
        on = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return on != 0;
}

bool listProbeOn(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("JAITHON_JIT_LIST_PROBE");
        on = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return on != 0;
}

bool retObjTypeOn(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("JAITHON_JIT_RET_OBJTYPE");
        on = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return on != 0;
}

bool moduleFieldOn(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("JAITHON_JIT_MODULE_FIELD");
        on = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return on != 0;
}

void emitStaticsGuard(Emit *e) {
    uint32_t at = e->staticsKeyVersion;
    emitConst64(e, JIT_SCRATCH_D,
                (int64_t)(uintptr_t)&e->staticsTable->keyVersion);
    emit(e, jaiA64LdrW(JIT_SCRATCH_C, JIT_SCRATCH_D, 0));
    if (at <= 0xfffu) {
        emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_C, at));
    } else {
        emitConst64(e, JIT_SCRATCH_B, (int64_t)at);
        emit(e, jaiA64SubsX(31, JIT_SCRATCH_C, JIT_SCRATCH_B));
    }
    branchOnDeopt(e, JAI_A64_NE);
}

void emitVersionBump(Emit *e, ObjModule *m) {
    emitConst64(e, JIT_SCRATCH_A, (int64_t)(uintptr_t)&m->version);
    emit(e, jaiA64LdrW(JIT_SCRATCH_B, JIT_SCRATCH_A, 0));
    emit(e, jaiA64AddXImm(JIT_SCRATCH_B, JIT_SCRATCH_B, 1));
    emit(e, jaiA64StrW(JIT_SCRATCH_B, JIT_SCRATCH_A, 0));
}

const char *jaiFeedbackName(uint8_t fb) {
    if (fb == JAI_FB_NONE) return "never observed";
    if (fb == JAI_FB_MIXED) return "mixed";
    if (fb >= JAI_FB_OBJ && fb < JAI_FB_OBJ + (unsigned)OBJ_TYPE_COUNT) {
        return jaiObjTypeName((ObjType)(fb - JAI_FB_OBJ));
    }
    switch ((ValueType)(fb - 1u)) {
    case VAL_NULL:  return "null";
    case VAL_BOOL:  return "bool";
    case VAL_INT:   return "int";
    case VAL_FLOAT: return "float";
    default: break;
    }
    return "something the tier does not name";
}

bool feedbackSlotKind(uint8_t fb, SlotKind *k, unsigned *tag,
                             uint8_t *objType) {
    *objType = 0;
    switch (fb) {
    case 1u + VAL_INT:   *k = SLOT_INT;   *tag = VAL_INT;   return true;
    case 1u + VAL_FLOAT: *k = SLOT_FLOAT; *tag = VAL_FLOAT; return true;
    case 1u + VAL_BOOL:  *k = SLOT_BOOL;  *tag = VAL_BOOL;  return true;
    default: break;
    }
    if (fb < JAI_FB_OBJ || fb >= JAI_FB_OBJ + (unsigned)OBJ_TYPE_COUNT) {
        return false;
    }
    switch ((ObjType)(fb - JAI_FB_OBJ)) {
    case OBJ_INSTANCE: case OBJ_CLASS: case OBJ_TRAIT:
    case OBJ_CLOSURE:  case OBJ_FUNCTION: case OBJ_NATIVE:
    case OBJ_BOUND:    case OBJ_ENUM: case OBJ_ENUM_CTOR:
        return false;
    default: break;
    }
    *k = SLOT_OBJ; *tag = VAL_OBJ;
    *objType = (uint8_t)(fb - JAI_FB_OBJ + 1u);
    return true;
}

static bool jitGrowKeepsLoopsOn(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("JAITHON_JIT_GROW_KEEPS_LOOPS");
        on = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return on != 0;
}

static bool growKeepsHere(const Emit *e) {
    if (!jitGrowKeepsLoopsOn() || e->osr) return true;
    uint32_t at = e->inlining ? e->inlIp : e->curOffset;
    return e->loopDepth != NULL && at < e->loopDepthCount &&
           e->loopDepth[at] > 0;
}

bool emitListStore(Emit *e, SlotKind vk, unsigned rList, unsigned rVal,
                          int slot, int target) {
    unsigned vtag = vk == SLOT_INT   ? VAL_INT
                  : vk == SLOT_FLOAT ? VAL_FLOAT
                  : vk == SLOT_BOOL  ? VAL_BOOL
                  : (vk == SLOT_INST || vk == SLOT_LIST ||
                     vk == SLOT_OBJ)  ? VAL_OBJ
                                      : 0xffffffffu;
    if (vtag == 0xffffffffu) {
        e->whyNot = "pushing a kind the tier cannot store";
        return false;
    }

    ListAccess pAcc = listAccessFor(e, rList, slot, vk, JIT_SCRATCH_A);
    if (!pAcc.dynamic && pAcc.stg != LIST_STORE_BOXED &&
        vk != listStgKind(pAcc.stg)) {
        return subWhy(e, "pushing kind %d onto storage %u", (int)vk, pAcc.stg);
    }

    int ph = e->inlining ? -1 : pushHoistFor(e, slot);
    unsigned rCount = ph >= 0 ? e->pushHoist[ph].countReg : JIT_SCRATCH_A;
    if (ph < 0) {
        emit(e, jaiA64LdrW(JIT_SCRATCH_A, rList,
                           (unsigned)offsetof(ObjList, count)));
    }
    emit(e, jaiA64LdrW(JIT_SCRATCH_B, rList,
                       (unsigned)offsetof(ObjList, capacity)));
    emit(e, jaiA64SubsXReg(31, rCount, JIT_SCRATCH_B));
    if (e->growCount >= JIT_MAX_GROW) {
        e->whyNot = "more list pushes than the tier tracks";
        return false;
    }
    if (!raiseExitAllowed(e, "a list growth inside a try")) return false;

    bool keeps = jitGrowKeeps() && growKeepsHere(e);
    if (keeps) {
        notePushTarget(e, target);
    } else {
        noteScratchClobber(e);
    }
    unsigned gi = e->growCount++;
    e->grow[gi].listReg  = rList;
    e->grow[gi].valReg   = rVal;
    e->grow[gi].tag      = vtag;
    e->grow[gi].countReg = rCount;
    e->grow[gi].stub     = -1;
    e->grow[gi].keeps    = keeps;
    e->grow[gi].shape    = pAcc.dynamic;
    e->grow[gi].target   = (int16_t)(e->inlining ? JIT_PUSH_UNKNOWN : target);
    if (e->fixupCount >= JIT_MAX_FIXUPS) { e->failed = true; return false; }
    e->fixups[e->fixupCount].instIndex    = (int)e->count;
    e->fixups[e->fixupCount].targetOffset = FIXUP_GROW - gi;
    e->fixups[e->fixupCount].conditional  = true;
    e->fixups[e->fixupCount].depth        = -1;
    e->fixupCount++;
    emit(e, jaiA64BCond(JAI_A64_GE, 0));
    e->grow[gi].returnTo = (int)e->count;

    emit(e, jaiA64LdrX(JIT_SCRATCH_C, rList,
                       (unsigned)offsetof(ObjList, items)));
    if (ph >= 0) emit(e, jaiA64MovX(JIT_SCRATCH_A, rCount));
    bool pCold = false;
    if (pAcc.dynamic && pAcc.stg == LIST_STORE_BOXED &&
        jitDispatchColdOn() && e->coldCount < JIT_MAX_COLD &&
        e->fixupCount < JIT_MAX_FIXUPS) {
        int dk = deoptRecordNow(e);
        if (dk >= 0) {
            emit(e, jaiA64LdrByte(JIT_SCRATCH_D, rList,
                                  (unsigned)offsetof(ObjList, stg)));
            emit(e, jaiA64SubsXImm(31, JIT_SCRATCH_D, pAcc.alt));
            unsigned ci = e->coldCount++;
            e->fixups[e->fixupCount].instIndex    = (int)e->count;
            e->fixups[e->fixupCount].targetOffset = FIXUP_COLD - ci;
            e->fixups[e->fixupCount].conditional  = true;
            e->fixups[e->fixupCount].depth        = -1;
            e->fixupCount++;
            emit(e, jaiA64BCond(JAI_A64_NE, 0));
            emitListElemStore(e, pAcc.alt, vtag, rVal);
            e->cold[ci].stub     = -1;
            e->cold[ci].returnTo = (int)e->count;
            e->cold[ci].insn     = 0;
            e->cold[ci].kind     = 3;
            e->cold[ci].deoptK   = dk;
            e->cold[ci].rOut     = (uint8_t)rVal;
            e->cold[ci].tag      = vtag;
            pCold = true;
        }
    }
    if (!pCold) {
    int pSkip = listDispatchBegin(e, &pAcc, rList, JIT_SCRATCH_D);
    emitListElemStore(e, pAcc.stg, vtag, rVal);
    if (pSkip >= 0) {
        int pJoin = listDispatchElse(e, pSkip);
        emitListElemStore(e, pAcc.alt, vtag, rVal);
        listDispatchEnd(e, pJoin);
    }
    }
    if (ph >= 0) {
        emit(e, jaiA64AddXImm(rCount, rCount, 1));
        emit(e, jaiA64StrW(rCount, rList,
                           (unsigned)offsetof(ObjList, count)));
        emit(e, jaiA64StrW(e->pushHoist[ph].verReg, rList,
                           (unsigned)offsetof(ObjList, version)));
        e->wroteHeap = true;
        return true;
    }
    emit(e, jaiA64AddXImm(JIT_SCRATCH_A, JIT_SCRATCH_A, 1));
    emit(e, jaiA64StrW(JIT_SCRATCH_A, rList,
                       (unsigned)offsetof(ObjList, count)));
    emit(e, jaiA64LdrW(JIT_SCRATCH_A, rList,
                       (unsigned)offsetof(ObjList, version)));
    emit(e, jaiA64AddXImm(JIT_SCRATCH_A, JIT_SCRATCH_A, 1));
    emit(e, jaiA64StrW(JIT_SCRATCH_A, rList,
                       (unsigned)offsetof(ObjList, version)));
    e->wroteHeap = true;
    return true;
}

bool siteInvokeResultKind(const Chunk *chunk, uint16_t cacheIdx,
                                 SlotKind *k, unsigned *tag) {
    if (chunk->caches == NULL || (int)cacheIdx >= chunk->cacheCount) {
        return false;
    }
    const InlineCache *ic = &chunk->caches[cacheIdx];
    uint8_t merged = JAI_FB_NONE;
    for (int w = 0; w < ic->count && w < JAI_IC_WAYS; w++) {
        if (ic->resultKind[w] == JAI_FB_NONE) continue;
        merged = jaiFeedbackMerge(merged, ic->resultKind[w]);
    }
    if (merged == JAI_FB_NONE || merged == JAI_FB_MIXED) return false;
    uint8_t objType;
    return feedbackSlotKind(merged, k, tag, &objType);
}

bool rawObjValue(Value v) {
    if (!IS_OBJ(v) || AS_OBJ(v) == NULL) return false;
    switch (OBJ_TYPE(v)) {
    case OBJ_INSTANCE: case OBJ_CLASS: case OBJ_TRAIT:
    case OBJ_CLOSURE:  case OBJ_FUNCTION: case OBJ_NATIVE:
    case OBJ_BOUND:    case OBJ_ENUM: case OBJ_ENUM_CTOR:
        return false;
    default: break;
    }
    return true;
}

bool gNullableFbUsed;
bool gNoNullableFb;

bool observedReturnKind(const ObjFunction *cfn, SlotKind *k,
                               uint32_t *shape, uint8_t *objType) {
    uint8_t fb = cfn->obsReturnKind;
    *shape = 0;
    if (objType != NULL) *objType = 0;
    if (fb == JAI_FB_NULL) { *k = SLOT_NULL; return true; }
    if (jaiFeedbackIsNullable(fb) && !gNoNullableFb && jitNullableFbOn()) {
        gNullableFbUsed = true;
        ObjType ot = (ObjType)(fb - JAI_FB_NULLABLE);
        if (ot == OBJ_INSTANCE) {
            if (cfn->obsReturnShape == 0) return false;
            *k = SLOT_MAYBE_INST;
            *shape = cfn->obsReturnShape;
            return true;
        }
        if (!jitMaybeObjStackOn()) return false;
        SlotKind base;
        unsigned btag;
        uint8_t btype = 0;
        if (!feedbackSlotKind((uint8_t)(JAI_FB_OBJ + (unsigned)ot), &base,
                              &btag, &btype)) {
            return false;
        }
        if (objType != NULL) *objType = btype;
        *k = SLOT_MAYBE_OBJ;
        return true;
    }
    if (fb == JAI_FB_OBJ + (unsigned)OBJ_INSTANCE) {
        if (cfn->obsReturnShape == 0) return false;
        *k = SLOT_INST;
        *shape = cfn->obsReturnShape;
        return true;
    }
    unsigned tag;
    uint8_t seenType = 0;
    if (!feedbackSlotKind(fb, k, &tag, &seenType)) return false;
    if (objType != NULL) *objType = seenType;
    if (retListKindOn() && *k == SLOT_OBJ &&
        seenType == (uint8_t)(OBJ_LIST + 1)) {
        *k = SLOT_LIST;
    }
    return true;
}

bool globalKind(Value v, SlotKind *k, uint32_t *shape, ObjClass **kls) {
    *shape = 0; *kls = NULL;
    if (IS_INT(v))      { *k = SLOT_INT;   return true; }
    if (IS_FLOAT(v))    { *k = SLOT_FLOAT; return true; }
    if (IS_BOOL(v))     { *k = SLOT_BOOL;  return true; }
    if (IS_LIST(v))     { *k = SLOT_LIST;  return true; }
    if (IS_INSTANCE(v)) {
        ObjInstance *inst = AS_INSTANCE(v);
        if (inst->klass == NULL) return false;
        *k = SLOT_INST; *kls = inst->klass; *shape = inst->klass->shapeId;
        return true;
    }
    if (IS_OBJ(v) && AS_OBJ(v) != NULL && !IS_CLASS(v) && !IS_CLOSURE(v) &&
        !IS_NATIVE(v)) {
        *k = SLOT_OBJ; return true;
    }
    return false;
}

bool declaredScalarFieldKind(uint32_t typeId, SlotKind *k, unsigned *tag) {
    switch (typeId) {
    case FIELD_KIND_INT:   *k = SLOT_INT;   *tag = VAL_INT;   return true;
    case FIELD_KIND_FLOAT: *k = SLOT_FLOAT; *tag = VAL_FLOAT; return true;
    case FIELD_KIND_BOOL:  *k = SLOT_BOOL;  *tag = VAL_BOOL;  return true;
    case FIELD_KIND_LIST:  *k = SLOT_LIST;  *tag = VAL_OBJ;   return true;
    case FIELD_KIND_STR:   *k = SLOT_OBJ;   *tag = VAL_OBJ;   return true;
    case FIELD_KIND_DECLARED: *k = SLOT_OBJ; *tag = VAL_OBJ;   return true;
    case FIELD_KIND_DICT:
        if (!jitFieldDict()) return false;
        *k = SLOT_OBJ; *tag = VAL_OBJ;   return true;
    default: return false;
    }
}

#else

#endif
