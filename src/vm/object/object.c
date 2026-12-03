// Shared core of the object model: allocation, object freeing and finalizing, and type names for errors.
// Each object kind's own code lives in a sibling object_*.c file.

#include "vm/object/object.h"

#ifdef JAI_ALLOC_CENSUS
#  include <inttypes.h>
#endif

#include "vm/gc.h"
#include "vm/table.h"
#include "vm/vm.h"

#ifdef JAI_ALLOC_CENSUS
uint64_t jaiAllocByType[OBJ_TYPE_COUNT];
uint64_t jaiAllocBytesByType[OBJ_TYPE_COUNT];

void jaiAllocPrintCensus(FILE *out) {
    if (out == NULL) return;
    for (int i = 0; i < OBJ_TYPE_COUNT; i++) {
        if (jaiAllocByType[i] == 0) continue;
        fprintf(out, "alloc %-14s %12" PRIu64 " %14" PRIu64 " bytes\n",
                jaiObjTypeName((ObjType)i), jaiAllocByType[i],
                jaiAllocBytesByType[i]);
    }
}
#endif

JAI_INLINE Obj *allocObj(size_t size, ObjType type) {
#ifdef JAI_ALLOC_CENSUS
    jaiAllocByType[type]++;
    jaiAllocBytesByType[type] += size;
#endif
    if (JAI_UNLIKELY(jaiGCWanted())) jaiGCMaybeCollect();

    Obj *obj;
    if (JAI_LIKELY(jaiSmallServes(size))) {
        unsigned cls = (unsigned)((size + (JAI_SMALL_GRAIN - 1u)) >> 4);
        const uint8_t kind = jaiPageKind[type];
        if (JAI_LIKELY(kind != 0) &&
            JAI_LIKELY((obj = (Obj *)jaiPageNewAt(
                            kind == JAI_PAGE_FIN ? &jaiPageCursorFin[cls]
                                                 : &jaiPageCursor[cls])) != NULL)) {
            obj->type = type;
            obj->isMarked = jaiGCEpoch;
            obj->subFlag = false;
            obj->subFlag2 = false;
            return obj;
        }
        obj = (Obj *)jaiSmallNew(size);
    } else {
        obj = (Obj *)jaiRealloc(NULL, 0, size);
    }
    obj->type = type;
    obj->next = NULL;
    jaiGCTrackObject(obj);
    vm.allocCount++;
    return obj;
}

Obj *jaiAllocateObjectRaw(size_t size, ObjType type) {
    return allocObj(size, type);
}

Obj *jaiAllocateObject(size_t size, ObjType type) {
    Obj *obj = allocObj(size, type);
    memset((char *)obj + sizeof(Obj), 0, size - sizeof(Obj));
    return obj;
}

ObjList *jaiListSliceLeaf(ObjList *list, int64_t start, int64_t stop,
                          int64_t flags) {
    if (JAI_UNLIKELY(jaiGCWanted())) return NULL;
    const int64_t n = list->count;
    if ((flags & 1) == 0) start = 0;
    if ((flags & 2) == 0) stop = n;
    if (start < 0) start = start < -n ? 0 : start + n;
    else if (start > n) start = n;
    if (stop < 0) stop = stop < -n ? 0 : stop + n;
    else if (stop > n) stop = n;
    const int64_t count = stop > start ? stop - start : 0;

    ObjList *out = (ObjList *)allocObj(sizeof(ObjList), OBJ_LIST);
    out->items = NULL;
    out->count = 0;
    out->capacity = 0;
    out->version = 0;
    out->elemKind = list->elemKind;
    out->stg = list->stg;
    out->external = 0;
    if (count > 0) {
        const size_t w = jaiListStoreWidth(list->stg);
        const size_t bytes = w * (size_t)count;
        out->items = jaiSmallServes(bytes) ? jaiSmallNew(bytes)
                                           : jaiRealloc(NULL, 0, bytes);
        out->capacity = (int)count;
        const char *src = (const char *)list->items + w * (size_t)start;
        if ((w & 7u) == 0 && bytes <= 32) {
            uint64_t *d = (uint64_t *)out->items;
            const uint64_t *s = (const uint64_t *)(const void *)src;
            for (size_t i = 0; i < bytes / 8; i++) d[i] = s[i];
        } else {
            memcpy(out->items, src, bytes);
        }
        out->count = (int)count;
    }
    return out;
}

void jaiObjFinalize(Obj *obj) {
    switch (obj->type) {
    case OBJ_LIST: {
        ObjList *l = (ObjList *)obj;
        if (JAI_UNLIKELY(l->external)) {
            jaiListViewRelease(l);
            return;
        }
        if (JAI_UNLIKELY(JAI_LIST_DEVICE_OWNED(l))) {
            jaiListDeviceRelease(l);
            if (JAI_LIST_DEVICE_ITEMS(l)) return;
        }
        JAI_FREE_ARRAY(char, l->items,
                       (size_t)l->capacity * jaiListStoreWidth(l->stg));
        return;
    }
    case OBJ_DICT:
        jaiTableFree(&((ObjDict *)obj)->table);
        return;
    case OBJ_SET:
        jaiTableFree(&((ObjSet *)obj)->table);
        return;
    case OBJ_CLOSURE: {
        ObjClosure *c = (ObjClosure *)obj;
        JAI_FREE_ARRAY(ObjUpvalue *, c->upvalues, c->upvalueCount);
        return;
    }
    default:
        JAI_PANIC("jaiObjFinalize: a %s in a finalizing page",
                  jaiObjTypeName(obj->type));
    }
}

void jaiFreeObject(Obj *obj) {
    if (obj == NULL) return;

    size_t sole = jaiObjSoleBlock(obj);
    if (sole != 0) {
        (void)jaiRealloc(obj, sole, 0);
        return;
    }

    switch (obj->type) {
    case OBJ_LIST: {
        ObjList *l = (ObjList *)obj;
        if (JAI_UNLIKELY(l->external)) {
            jaiListViewRelease(l);
        } else {
            if (JAI_UNLIKELY(JAI_LIST_DEVICE_OWNED(l))) jaiListDeviceRelease(l);
            if (!JAI_LIST_DEVICE_ITEMS(l))
                JAI_FREE_ARRAY(char, l->items,
                               (size_t)l->capacity * jaiListStoreWidth(l->stg));
        }
        JAI_FREE(ObjList, obj);
        return;
    }
    case OBJ_DICT: {
        ObjDict *d = (ObjDict *)obj;
        jaiTableFree(&d->table);
        JAI_FREE(ObjDict, obj);
        return;
    }
    case OBJ_SET: {
        ObjSet *s = (ObjSet *)obj;
        jaiTableFree(&s->table);
        JAI_FREE(ObjSet, obj);
        return;
    }
    case OBJ_FUNCTION: {
        ObjFunction *fn = (ObjFunction *)obj;
        jaiChunkFree(&fn->chunk);
        JAI_FREE_ARRAY(ObjString *, fn->paramNames, fn->paramCount);
        JAI_FREE_ARRAY(ExceptionEntry, fn->exceptions, fn->exceptionCount);
        JAI_FREE_ARRAY(uint32_t, fn->defaultOffsets, fn->defaultCount);
        if (fn->osrForms != NULL)
            JAI_FREE_ARRAY(JaiOsrForm, fn->osrForms, JAI_OSR_MAX);
        jaiJitForgetFunction(fn);
        JAI_FREE(ObjFunction, obj);
        return;
    }
    case OBJ_CLOSURE: {
        ObjClosure *c = (ObjClosure *)obj;
        JAI_FREE_ARRAY(ObjUpvalue *, c->upvalues, c->upvalueCount);
        JAI_FREE(ObjClosure, obj);
        return;
    }
    case OBJ_CLASS: {
        ObjClass *c = (ObjClass *)obj;
        JAI_FREE_ARRAY(FieldInfo, c->fields, c->fieldCount);
        JAI_FREE_ARRAY(ObjTrait *, c->traits, c->traitCount);
        jaiTableFree(&c->methods);
        jaiTableFree(&c->statics);
        jaiTableFree(&c->getters);
        jaiTableFree(&c->setters);
        jaiTableFree(&c->restricted);
        JAI_FREE(ObjClass, obj);
        return;
    }
    case OBJ_TRAIT: {
        ObjTrait *t = (ObjTrait *)obj;
        jaiTableFree(&t->required);
        jaiTableFree(&t->defaults);
        JAI_FREE_ARRAY(ObjTrait *, t->supers, t->superCount);
        JAI_FREE(ObjTrait, obj);
        return;
    }
    case OBJ_MODULE: {
        ObjModule *m = (ObjModule *)obj;
        jaiTableFree(&m->globals);
        jaiTableFree(&m->exports);
        JAI_FREE(ObjModule, obj);
        return;
    }
    case OBJ_ENUM: {
        ObjEnum *e = (ObjEnum *)obj;
        for (uint16_t i = 0; i < e->variantCount; i++) {
            JAI_FREE_ARRAY(ObjString *, e->variants[i].fieldNames,
                           e->variants[i].arity);
        }
        JAI_FREE_ARRAY(EnumVariant, e->variants, e->variantCount);
        jaiTableFree(&e->methods);
        JAI_FREE(ObjEnum, obj);
        return;
    }
    case OBJ_FILE: {
        ObjFile *f = (ObjFile *)obj;
        if (f->handle != NULL && !f->closed && f->handle != stdin &&
            f->handle != stdout && f->handle != stderr) {
            (void)fclose(f->handle);
        }
        f->handle = NULL;
        f->closed = true;
        JAI_FREE(ObjFile, obj);
        return;
    }
    case OBJ_SHARED: {
        ObjShared *sh = (ObjShared *)obj;
        if (sh->ref != NULL) jaiSharedRelease(sh->ref);
        sh->ref = NULL;
        jaiHeapBytes = jaiHeapBytes > JAI_SHARED_WEIGHT ? jaiHeapBytes - JAI_SHARED_WEIGHT : 0;
        JAI_FREE(ObjShared, obj);
        return;
    }
    case OBJ_STRING:
    case OBJ_STRBUF:
    case OBJ_BYTES:
    case OBJ_TUPLE:
    case OBJ_INSTANCE:
    case OBJ_ENUM_VAL:
    case OBJ_RANGE:
    case OBJ_UPVALUE:
    case OBJ_NATIVE:
    case OBJ_BOUND:
    case OBJ_ITER:
    case OBJ_ENUM_CTOR:
    case OBJ_TYPE_COUNT:
        break;
    }

    JAI_PANIC("jaiFreeObject: object with invalid type tag %d", (int)obj->type);
}

bool jaiKindAccepts(uint32_t kind, Value v) {
    switch ((FieldKind)kind) {
    case FIELD_KIND_ANY:      return true;
    case FIELD_KIND_INT:      return IS_INT(v);
    case FIELD_KIND_FLOAT:    return IS_FLOAT(v) || IS_INT(v);
    case FIELD_KIND_BOOL:     return IS_BOOL(v);
    case FIELD_KIND_STR:      return IS_STRING(v);
    case FIELD_KIND_LIST:     return IS_LIST(v);
    case FIELD_KIND_DICT:     return IS_DICT(v);
    case FIELD_KIND_INSTANCE: return IS_INSTANCE(v) || IS_NULL(v);
    case FIELD_KIND_DECLARED: return true;
    }
    return true;
}

bool jaiCheckKind(uint32_t kind, Value v, const char *what) {
    if (kind == FIELD_KIND_ANY || jaiKindAccepts(kind, v)) return true;
    return jaiThrow(vm.cTypeError, "cannot put %s into %s of %s",
                    jaiTypeNameStatic(v), what, jaiFieldKindName(kind));
}

const char *jaiFieldKindName(uint32_t kind) {
    switch ((FieldKind)kind) {
    case FIELD_KIND_INT:      return "int";
    case FIELD_KIND_FLOAT:    return "float";
    case FIELD_KIND_BOOL:     return "bool";
    case FIELD_KIND_STR:      return "str";
    case FIELD_KIND_LIST:     return "list";
    case FIELD_KIND_DICT:     return "dict";
    case FIELD_KIND_INSTANCE: return "instance";
    case FIELD_KIND_DECLARED:
    case FIELD_KIND_ANY:      break;
    }
    return "any";
}

const char *jaiObjTypeName(ObjType t) {
    switch (t) {
    case OBJ_STRING:    return "str";
    case OBJ_STRBUF:    return "str";
    case OBJ_BYTES:     return "bytes";
    case OBJ_LIST:      return "list";
    case OBJ_DICT:      return "dict";
    case OBJ_SET:       return "set";
    case OBJ_TUPLE:     return "tuple";
    case OBJ_RANGE:     return "range";
    case OBJ_FUNCTION:  return "function";
    case OBJ_CLOSURE:   return "function";
    case OBJ_UPVALUE:   return "upvalue";
    case OBJ_NATIVE:    return "native function";
    case OBJ_BOUND:     return "method";
    case OBJ_CLASS:     return "class";
    case OBJ_TRAIT:     return "trait";
    case OBJ_INSTANCE:  return "instance";
    case OBJ_MODULE:    return "module";
    case OBJ_ENUM:      return "enum";
    case OBJ_ENUM_VAL:  return "enum value";
    case OBJ_ENUM_CTOR: return "function";
    case OBJ_ITER:      return "iterator";
    case OBJ_FILE:      return "file";
    case OBJ_SHARED:    return "shared";
    case OBJ_TYPE_COUNT: break;
    }
    return "object";
}

