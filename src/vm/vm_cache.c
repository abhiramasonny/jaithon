// vm_cache.c: inline cache keys, the shared megamorphic method table and the shape-to-class cache.
#include <stddef.h>
#include <stdlib.h>

#include "vm/vm_internal.h"

static bool enumInvokeIcOn(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_ENUM_INVOKE_IC");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

uint32_t builtinShapeTag(Value v) {
    switch (jaiValueType(v)) {
    case VAL_INT:   return IC_BUILTIN_TAG | 1u;
    case VAL_FLOAT: return IC_BUILTIN_TAG | 2u;
    case VAL_OBJ:   break;
    default:        return 0;
    }
    switch (OBJ_TYPE(v)) {
    case OBJ_STRING: return IC_BUILTIN_TAG | 3u;
    case OBJ_LIST:   return IC_BUILTIN_TAG | 4u;
    case OBJ_DICT:   return IC_BUILTIN_TAG | 5u;
    case OBJ_SET:    return IC_BUILTIN_TAG | 6u;
    case OBJ_TUPLE:  return IC_BUILTIN_TAG | 7u;
    case OBJ_RANGE:  return IC_BUILTIN_TAG | 8u;
    case OBJ_BYTES:  return IC_BUILTIN_TAG | 9u;
    case OBJ_ITER:   return IC_BUILTIN_TAG | 10u;
    case OBJ_ENUM_VAL: {
        const ObjEnum *type = AS_ENUM_VAL(v)->type;
        if (type == NULL || type->shapeId >= 0x40000000u || !enumInvokeIcOn())
            return 0;
        return IC_BUILTIN_TAG | 0x40000000u | type->shapeId;
    }
    default:         return 0;
    }
}

MegaEntry sMegaCache[JAI_MEGA_WAYS];

bool jaiChunkCachesNow(Chunk *chunk);

InlineCache *jaiCacheAtSlow(Chunk *chunk, uint16_t index) {
    if (!jaiChunkCachesNow(chunk)) return NULL;
    ObjFunction *fn = (ObjFunction *)(void *)((char *)chunk -
                                              offsetof(ObjFunction, chunk));
    if (fn->flags & FN_TRACE) {
        for (int i = 0; i < chunk->cacheCount; i++)
            chunk->caches[i].obsBudget = JAI_IC_OBS_BUDGET_TRACE;
    }
    if ((int)index >= chunk->cacheCount) return NULL;
    return &chunk->caches[index];
}

unsigned sMegaMask = JAI_MEGA_WAYS - 1u;

void jaiMethodCacheInit(void) {
    const char *v = getenv("JAITHON_MEGA_STRESS");
    sMegaMask = (v != NULL && v[0] != '\0') ? 0u : JAI_MEGA_WAYS - 1u;
}

void jaiMethodCacheRemoveWhite(void) {
    for (unsigned i = 0; i < JAI_MEGA_WAYS; i++) {
        MegaEntry *e = &sMegaCache[i];
        if (e->klass == NULL) continue;
        if (!jaiGCIsMarked((Obj *)e->klass) ||
            !jaiGCIsMarked((Obj *)e->name) ||
            (IS_OBJ(e->method) && !jaiGCIsMarked(AS_OBJ(e->method)))) {
            e->klass = NULL;
            e->name = NULL;
            e->method = NULL_VAL;
        }
    }
}

static uint32_t invokeCacheKey(Value receiver) {
    if (IS_INSTANCE(receiver)) {
        ObjClass *klass = AS_INSTANCE(receiver)->klass;
        return klass != NULL ? klass->shapeId : 0u;
    }
    return builtinShapeTag(receiver);
}

uint8_t jaiInvokeResultFeedback(const Chunk *chunk, uint16_t cacheIdx,
                                Value receiver) {
    uint32_t tag = invokeCacheKey(receiver);
    if (tag == 0 || chunk->caches == NULL ||
        (int)cacheIdx >= chunk->cacheCount) {
        return JAI_FB_NONE;
    }
    const InlineCache *ic = &chunk->caches[cacheIdx];
    for (int w = 0; w < ic->count; w++) {
        if (ic->shapeId[w] == tag) return ic->resultKind[w];
    }
    return JAI_FB_NONE;
}

struct JaiResultSite sResultSite;

static ObjClass *sShapeCache[256];
void jaiClassRememberShape(ObjClass *c) {
    if (c == NULL) return;
    sShapeCache[c->shapeId & 255u] = c;
}
bool jaiClassForShape(uint32_t shape, ObjClass **out) {
    ObjClass *c = sShapeCache[shape & 255u];
    if (c == NULL || c->shapeId != shape) return false;
    *out = c;
    return true;
}

void jaiShapeCacheRemoveWhite(void) {
    for (unsigned i = 0; i < 256u; i++) {
        ObjClass *c = sShapeCache[i];
        if (c != NULL && !((Obj *)c)->isMarked) sShapeCache[i] = NULL;
    }
}
