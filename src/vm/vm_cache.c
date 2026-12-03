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
    unsigned mask = (v != NULL && v[0] != '\0') ? 0u : JAI_MEGA_WAYS - 1u;
    if (sMegaMask != mask) sMegaMask = mask;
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


static _Thread_local ObjClass **sShapeCache;
static _Thread_local uint32_t sShapeCap;
static _Thread_local uint32_t sShapeCount;

void jaiShapeCacheRelease(void) {
    free(sShapeCache);
    sShapeCache = NULL;
    sShapeCap = sShapeCount = 0;
}

static void shapeCachePlace(ObjClass **table, uint32_t cap, ObjClass *c) {
    uint32_t i = (c->shapeId * 2654435761u) & (cap - 1u);
    while (table[i] != NULL && table[i] != c) i = (i + 1u) & (cap - 1u);
    table[i] = c;
}

static bool shapeCacheResize(uint32_t cap) {
    ObjClass **table = calloc(cap, sizeof *table);
    if (table == NULL) return false;
    uint32_t count = 0;
    for (uint32_t i = 0; i < sShapeCap; i++) {
        if (sShapeCache[i] == NULL) continue;
        shapeCachePlace(table, cap, sShapeCache[i]);
        count++;
    }
    free(sShapeCache);
    sShapeCache = table;
    sShapeCap = cap;
    sShapeCount = count;
    return true;
}

void jaiClassRememberShape(ObjClass *c) {
    if (c == NULL) return;
    if (sShapeCap != 0) {
        uint32_t i = (c->shapeId * 2654435761u) & (sShapeCap - 1u);
        for (;;) {
            ObjClass *at = sShapeCache[i];
            if (at == c) return;
            if (at == NULL) break;
            if (at->shapeId == c->shapeId) {
                sShapeCache[i] = c;
                return;
            }
            i = (i + 1u) & (sShapeCap - 1u);
        }
    }
    if ((sShapeCount + 1u) * 2u > sShapeCap &&
        !shapeCacheResize(sShapeCap == 0 ? 256u : sShapeCap * 2u)) {
        return;
    }
    shapeCachePlace(sShapeCache, sShapeCap, c);
    sShapeCount++;
}

bool jaiClassForShape(uint32_t shape, ObjClass **out) {
    if (sShapeCap == 0) return false;
    uint32_t i = (shape * 2654435761u) & (sShapeCap - 1u);
    for (ObjClass *c; (c = sShapeCache[i]) != NULL;
         i = (i + 1u) & (sShapeCap - 1u)) {
        if (c->shapeId == shape) {
            jaiGCBarrierRef(c);
            *out = c;
            return true;
        }
    }
    return false;
}

void jaiShapeCacheRemoveWhite(void) {
    bool removed = false;
    for (uint32_t i = 0; i < sShapeCap; i++) {
        ObjClass *c = sShapeCache[i];
        if (c != NULL && !jaiGCIsMarked((Obj *)c)) {
            sShapeCache[i] = NULL;
            removed = true;
        }
    }
    if (removed) (void)shapeCacheResize(sShapeCap);
}
