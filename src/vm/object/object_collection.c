// The pure-data container kinds: ObjBytes, ObjList, ObjTuple, ObjDict, ObjSet and ObjRange.

#include "vm/object/object.h"
#include "vm/object/object_internal.h"

#include "vm/gc.h"
#include "vm/table.h"
#include "vm/vm.h"

#include <stdlib.h>

ObjBytes *jaiBytesNew(const uint8_t *data, size_t length) {
    if (length > UINT32_MAX) {
        jaiThrow(vm.cValueError,
                 "bytes of %zu bytes exceeds the maximum length", length);
        return NULL;
    }

    ObjBytes *b = (ObjBytes *)jaiAllocateObjectRaw(
        sizeof(ObjBytes) + length, OBJ_BYTES);
    b->length = (uint32_t)length;

    if (length != 0) {
        if (data != NULL)
            memcpy(b->data, data, length);
        else
            memset(b->data, 0, length);
    }

    return b;
}

ObjList *jaiListNew(int initialCapacity) {
    ObjList *list = JAI_ALLOCATE_OBJ(ObjList, OBJ_LIST);

    if (initialCapacity > 0) {
        jaiGCPushRoot(OBJ_VAL(list));
        jaiListReserve(list, initialCapacity);
        jaiGCPopRoot();
    }

    return list;
}

bool jaiListRefuseFixedSlow(void) {
    jaiThrow(vm.cValueError, "fixed-size shared view");
    return true;
}

void (*jaiListDeviceRelease)(ObjList *list);
bool jaiWideListsSeen;

JAI_NOINLINE Value jaiListGetWide(const ObjList *l, int i) {
    if (l->stg == LIST_STORE_F32) return FLOAT_VAL((double)((const float *)l->items)[i]);
    return INT_VAL((int64_t)((const int32_t *)l->items)[i]);
}

static void listSetWide(ObjList *l, int i, Value v) {
    if (l->stg == LIST_STORE_F32) {
        ((float *)l->items)[i] = (float)jaiAsDouble(v);
    } else {
        ((int32_t *)l->items)[i] = (int32_t)(uint32_t)AS_INT(v);
    }
}

JAI_NOINLINE void jaiListPutWide(ObjList *l, int i, Value v) {
    if (jaiListStoreAccepts(l, v)) {
        listSetWide(l, i, v);
        return;
    }
    jaiListBox(l)[i] = v;
}

static void listDetach(ObjList *list) {
    if (!JAI_LIST_DEVICE_ITEMS(list)) return;
    size_t bytes = jaiListStoreWidth(list->stg) * (size_t)list->capacity;
    void *fresh = bytes > 0 ? jaiRealloc(NULL, 0, bytes) : NULL;
    if (bytes > 0) memcpy(fresh, list->items, bytes);
    list->items = fresh;
    JAI_LIST_DEVICE_ITEMS(list) = false;
}

void jaiListReserve(ObjList *list, int capacity) {
    if (capacity <= list->capacity) return;
    if (jaiListRefuseFixed(list)) return;
    listDetach(list);
    size_t w = jaiListStoreWidth(list->stg);
    list->items = jaiRealloc(list->items, w * (size_t)list->capacity,
                             w * (size_t)capacity);
    list->capacity = capacity;
}

static bool unboxEnabled(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("JAITHON_LIST_UNBOX");
        on = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return on != 0;
}

bool jaiListUnboxOn(void) { return unboxEnabled(); }

void jaiListSpecialise(ObjList *list, uint8_t elemKind) {
    uint8_t stg;
    if (!unboxEnabled() || list->external) return;
    switch ((FieldKind)elemKind) {
    case FIELD_KIND_INT:   stg = LIST_STORE_I64; break;
    case FIELD_KIND_FLOAT: stg = LIST_STORE_F64; break;
    case FIELD_KIND_BOOL:  stg = LIST_STORE_U8;  break;
    case FIELD_KIND_DECLARED: return;
    default:               stg = LIST_STORE_BOXED; break;
    }
    if (stg == list->stg) return;
    if (stg == LIST_STORE_BOXED) { (void)jaiListBox(list); return; }

    if (list->count != 0) return;

    listDetach(list);
    if (list->capacity != 0) {
        JAI_FREE_ARRAY(char, list->items,
                       (size_t)list->capacity * jaiListStoreWidth(list->stg));
        list->items = NULL;
        list->capacity = 0;
    }
    list->stg = stg;
}

static _Thread_local Value *sViewScratch;
static _Thread_local int sViewScratchCap;

void jaiListScratchFree(void) {
    free(sViewScratch);
    sViewScratch = NULL;
    sViewScratchCap = 0;
}

static Value *viewBoxed(ObjList *list) {
    if (list->count > sViewScratchCap) {
        Value *grown = (Value *)realloc(sViewScratch, (size_t)list->count * sizeof(Value));
        if (grown == NULL) JAI_PANIC("out of memory reading a shared view");
        sViewScratch = grown;
        sViewScratchCap = list->count;
    }
    for (int i = 0; i < list->count; i++) sViewScratch[i] = jaiListGet(list, i);
    return sViewScratch;
}

void jaiListPutSlow(ObjList *list, int i, Value v) {
    if (!list->external) {
        ((Value *)jaiListBox(list))[i] = v;
        return;
    }
    if (list->stg == LIST_STORE_F64 && IS_INT(v)) {
        ((double *)list->items)[i] = (double)AS_INT(v);
        return;
    }
    jaiThrow(vm.cTypeError, "cannot put %s into a shared %s view", jaiTypeNameStatic(v),
             list->stg == LIST_STORE_F64 ? "f64" : list->stg == LIST_STORE_I64 ? "i64" : "u8");
}

Value *jaiListBox(ObjList *list) {
    if (list->stg == LIST_STORE_BOXED) return (Value *)list->items;
    if (JAI_UNLIKELY(list->external)) return viewBoxed(list);

    listDetach(list);
    uint8_t was = list->stg;
    int n = list->count, cap = list->capacity;
    jaiGCPushRoot(OBJ_VAL(list));
    Value *boxed = cap > 0 ? JAI_GROW_ARRAY(Value, NULL, 0, cap) : NULL;
    jaiGCPopRoot();

    for (int i = 0; i < n; i++) boxed[i] = jaiListGet(list, i);

    JAI_FREE_ARRAY(char, list->items, (size_t)cap * jaiListStoreWidth(was));
    list->items = boxed;
    list->stg = LIST_STORE_BOXED;
    return boxed;
}

bool jaiListReserveExact(ObjList *list, int count) {
    if (count < 0) return false;
    if (count == 0) return true;
    jaiGCPushRoot(OBJ_VAL(list));
    jaiListReserve(list, count);
    jaiGCPopRoot();
    return list->capacity >= count;
}

static bool listGrowFor(ObjList *list, Value pending) {
    if (jaiListRefuseFixed(list)) return false;
    if (JAI_UNLIKELY(JAI_LIST_DEVICE_ITEMS(list))) {
        jaiThrow(vm.cValueError, "fixed-size GPU array");
        return false;
    }
    if (list->capacity > INT32_MAX / 2) {
        jaiThrow(vm.cRuntimeError,
                 "list cannot grow beyond %d items", INT32_MAX);
        return false;
    }

    jaiGCPushRoot(OBJ_VAL(list));
    jaiGCPushRoot(pending);
    jaiListReserve(list, JAI_GROW_CAP(list->capacity));
    jaiGCPopRoots(2);
    return true;
}

void jaiListTouch(ObjList *list) {
    list->version++;
}

static bool shapeAtGrowthOn(void) {
    static int on = -1;
    if (on < 0) {
        const char *s = getenv("JAITHON_LIST_SHAPE_GROWN");
        on = (s != NULL && s[0] == '0') ? 0 : 1;
    }
    return on != 0;
}

bool jaiListShapeGrownOn(void) { return shapeAtGrowthOn(); }

bool jaiListShapeOnGrow(ObjList *list, Value v) {
    bool atShape = list->capacity == JAI_LIST_SHAPE_AT && list->count == JAI_LIST_SHAPE_AT;
    if (JAI_LIKELY(!atShape && list->count != 0) ||
        list->stg != LIST_STORE_BOXED || list->elemKind != FIELD_KIND_ANY) {
        return false;
    }
    if (!shapeAtGrowthOn() || !unboxEnabled()) return false;
    uint8_t stg;
    if (IS_INT(v))        stg = LIST_STORE_I64;
    else if (IS_FLOAT(v)) stg = LIST_STORE_F64;
    else if (IS_BOOL(v))  stg = LIST_STORE_U8;
    else return false;

    const Value *old = (const Value *)list->items;
    const int n = list->count;
    for (int i = 0; i < n; i++) {
        if (old[i].type != v.type) return false;
    }

    const int cap = JAI_GROW_CAP(list->capacity);
    const size_t w = jaiListStoreWidth(stg);
    jaiGCPushRoot(OBJ_VAL(list));
    jaiGCPushRoot(v);
    char *fresh = JAI_GROW_ARRAY(char, NULL, 0, (size_t)cap * w);
    jaiGCPopRoots(2);

    old = (const Value *)list->items;
    const int oldCap = list->capacity;
    list->items = fresh;
    list->capacity = cap;
    list->stg = stg;
    for (int i = 0; i < n; i++) jaiListSetRaw(list, i, old[i]);
    JAI_FREE_ARRAY(Value, (Value *)old, oldCap);
    return true;
}

static bool shapeForOn(void) {
    static int on = -1;
    if (on < 0) {
        const char *s = getenv("JAITHON_MAP_UNBOXED");
        on = (s != NULL && s[0] == '0') ? 0 : 1;
    }
    return on != 0;
}

bool jaiListShapeFor(ObjList *list, uint8_t stg) {
    if (list->stg == stg) return true;
    if (list->stg != LIST_STORE_BOXED || stg == LIST_STORE_BOXED ||
        list->elemKind != FIELD_KIND_ANY) {
        return false;
    }
    if (!shapeForOn() || !shapeAtGrowthOn() || !unboxEnabled()) return false;
    const Value *old = (const Value *)list->items;
    const int n = list->count;
    for (int i = 0; i < n; i++) {
        bool fits = stg == LIST_STORE_I64   ? IS_INT(old[i])
                  : stg == LIST_STORE_F64   ? IS_FLOAT(old[i])
                                            : IS_BOOL(old[i]);
        if (!fits) return false;
    }
    const int cap = list->capacity;
    char *fresh = NULL;
    if (cap > 0) {
        jaiGCPushRoot(OBJ_VAL(list));
        fresh = JAI_GROW_ARRAY(char, NULL, 0,
                               (size_t)cap * jaiListStoreWidth(stg));
        jaiGCPopRoot();
    }
    old = (const Value *)list->items;
    list->items = fresh;
    list->stg = stg;
    for (int i = 0; i < n; i++) jaiListSetRaw(list, i, old[i]);
    if (cap > 0) JAI_FREE_ARRAY(Value, (Value *)old, cap);
    return true;
}

uint8_t jaiListStoreOf(const Value *vals, int n) {
    if (n <= 0 || !unboxEnabled() || !shapeAtGrowthOn()) {
        return LIST_STORE_BOXED;
    }
    ValueType t = vals[0].type;
    uint8_t stg = t == VAL_INT   ? LIST_STORE_I64
                : t == VAL_FLOAT ? LIST_STORE_F64
                : t == VAL_BOOL  ? LIST_STORE_U8
                                 : LIST_STORE_BOXED;
    if (stg == LIST_STORE_BOXED) return stg;
    for (int i = 1; i < n; i++) {
        if (vals[i].type != t) return LIST_STORE_BOXED;
    }
    return stg;
}

ObjList *jaiListNewStored(int capacity, uint8_t stg) {
    if (stg > LIST_STORE_U8) jaiWideListsSeen = true;
    ObjList *list = jaiListNew(0);
    list->stg = stg;
    if (capacity > 0) {
        jaiGCPushRoot(OBJ_VAL(list));
        jaiListReserve(list, capacity);
        jaiGCPopRoot();
    }
    return list;
}

void jaiListPush(ObjList *list, Value v) {
    if (JAI_UNLIKELY(list->elemKind != FIELD_KIND_ANY) &&
        !jaiCheckKind(list->elemKind, v, "an element")) {
        return;
    }
    if (JAI_UNLIKELY(list->count >= list->capacity) &&
        !jaiListShapeOnGrow(list, v) && !listGrowFor(list, v)) {
        return;
    }

    if (JAI_UNLIKELY(!jaiListStoreAccepts(list, v))) (void)jaiListBox(list);
    jaiListSetRaw(list, list->count++, v);
    list->version++;
}

Value jaiListPop(ObjList *list) {
    if (jaiListRefuseFixed(list)) return NULL_VAL;
    if (list->count == 0) {
        jaiThrow(vm.cIndexError, "pop from empty list");
        return NULL_VAL;
    }
    list->version++;
    Value popped = jaiListGet(list, --list->count);
    jaiGCBarrier(popped);
    return popped;
}

void jaiListInsert(ObjList *list, int idx, Value v) {
    if (JAI_UNLIKELY(list->elemKind != FIELD_KIND_ANY) &&
        !jaiCheckKind(list->elemKind, v, "an element")) {
        return;
    }
    if (idx < 0) {
        idx += list->count;
        if (idx < 0) idx = 0;
    } else if (idx > list->count) {
        idx = list->count;
    }
    if (JAI_UNLIKELY(list->count >= list->capacity) &&
        !listGrowFor(list, v))
        return;

    if (JAI_UNLIKELY(!jaiListStoreAccepts(list, v))) (void)jaiListBox(list);
    size_t w = jaiListStoreWidth(list->stg);
    if (idx < list->count) {
        char *base = (char *)list->items;
        memmove(base + w * (size_t)(idx + 1), base + w * (size_t)idx,
                w * (size_t)(list->count - idx));
    }
    jaiListSetRaw(list, idx, v);
    list->count++;
    list->version++;
}

Value jaiListRemove(ObjList *list, int idx) {
    int at;
    if (jaiListRefuseFixed(list)) return NULL_VAL;
    if (!jaiNormalizeIndex(idx, list->count, &at)) {
        jaiThrow(vm.cIndexError, "list index %d out of range for length %d", idx,
                 list->count);
        return NULL_VAL;
    }
    Value removed = jaiListGet(list, at);
    jaiGCBarrierObj(list);
    if (at + 1 < list->count) {
        size_t w = jaiListStoreWidth(list->stg);
        char *base = (char *)list->items;
        memmove(base + w * (size_t)at, base + w * (size_t)(at + 1),
                w * (size_t)(list->count - at - 1));
    }
    list->count--;
    list->version++;
    return removed;
}

ObjList *jaiListSlice(ObjList *list, int64_t start,
                          int64_t stop, int64_t step) {
    if (step == 0) {
        jaiThrow(vm.cValueError, "slice step cannot be zero");
        return NULL;
    }

    const int64_t count =
        sliceCount((int64_t)list->count, &start, &stop, &step);

    jaiGCPushRoot(OBJ_VAL(list));
    ObjList *out = jaiListNew(0);
    // The source's storage width, not elemKind: a de-specialised list keeps its elemKind but holds boxed Values.
    out->elemKind = list->elemKind;
    out->stg = list->stg;
    jaiGCPushRoot(OBJ_VAL(out));
    jaiListReserve(out, (int)count);
    jaiGCPopRoot();

    if (count > 0) {
        size_t w = jaiListStoreWidth(list->stg);
        if (step == 1) {
            memcpy(out->items, (const char *)list->items + w * (size_t)start,
                   w * (size_t)count);
        } else {
            for (int64_t i = 0, idx = start; i < count; ++i, idx += step)
                jaiListSetRaw(out, (int)i, jaiListGet(list, (int)idx));
        }
        out->count = (int)count;
    }

    jaiGCPopRoot();
    return out;
}

ObjList *jaiListConcat(ObjList *a, ObjList *b) {
    const int aCount = a->count;
    const int bCount = b->count;
    const int64_t total = (int64_t)aCount + (int64_t)bCount;

    if (total > INT32_MAX) {
        jaiThrow(vm.cRuntimeError,
                 "list cannot grow beyond %d items", INT32_MAX);
        return NULL;
    }

    jaiGCPushRoot(OBJ_VAL(a));
    jaiGCPushRoot(OBJ_VAL(b));
    uint8_t stg = a->stg == b->stg ? a->stg : LIST_STORE_BOXED;
    ObjList *out = jaiListNew(0);
    if (stg != LIST_STORE_BOXED) {
        out->elemKind = a->elemKind == b->elemKind ? a->elemKind
                                                   : (uint8_t)FIELD_KIND_ANY;
        out->stg = stg;
    }
    jaiGCPushRoot(OBJ_VAL(out));
    jaiListReserve(out, (int)total);
    jaiGCPopRoot();

    size_t w = jaiListStoreWidth(stg);
    if (stg == LIST_STORE_BOXED && (a->stg | b->stg) != LIST_STORE_BOXED) {
        Value *dst = (Value *)out->items;
        for (int i = 0; i < aCount; i++) dst[i] = jaiListGet(a, i);
        for (int i = 0; i < bCount; i++) dst[aCount + i] = jaiListGet(b, i);
    } else {
        if (aCount != 0)
            memcpy(out->items, a->items, w * (size_t)aCount);

        if (bCount != 0)
            memcpy((char *)out->items + w * (size_t)aCount, b->items,
                   w * (size_t)bCount);
    }

    out->count = (int)total;
    jaiGCPopRoots(2);
    return out;
}

bool jaiNormalizeIndex(int64_t raw, int length, int *out) {
    if (raw < 0) raw += (int64_t)length;

    if ((uint64_t)raw >= (uint64_t)(unsigned)length)
        return false;

    *out = (int)raw;
    return true;
}

ObjTuple *jaiTupleNew(const Value *items, int count) {
    if (count < 0) count = 0;

    ObjTuple *t = (ObjTuple *)jaiAllocateObjectRaw(
        sizeof(ObjTuple) + sizeof(Value) * (size_t)count, OBJ_TUPLE);
    t->count = (uint32_t)count;
    t->hash = 0;

    if (count != 0) {
        if (items != NULL) {
            memcpy(t->items, items, sizeof(Value) * (size_t)count);
        } else {
            for (int i = 0; i < count; ++i)
                t->items[i] = NULL_VAL;
        }
    }

    return t;
}

ObjDict *jaiDictNew(void) {
    ObjDict *d = JAI_ALLOCATE_OBJ(ObjDict, OBJ_DICT);
    jaiTableInit(&d->table);
    return d;
}

static inline bool keyHash(Value key, const char *role, uint64_t *hash) {
    if (IS_NULL(key))
        return jaiThrow(vm.cTypeError, "a %s cannot be null", role);

    bool ok = true;
    *hash = jaiValueHashFast(key, &ok);
    if (ok) return true;
    if (vm.hasException) return false;

    return jaiThrow(vm.cTypeError, "unhashable type: '%s'",
                    jaiTypeNameStatic(key));
}

bool jaiDictGet(ObjDict *d, Value key, Value *out) {
    return jaiTableGet(&d->table, key, out);
}

bool jaiDictSet(ObjDict *d, Value key, Value value) {
    if (JAI_UNLIKELY(d->keyKind != FIELD_KIND_ANY) &&
        !jaiCheckKind(d->keyKind, key, "a key")) {
        return false;
    }
    if (JAI_UNLIKELY(d->valKind != FIELD_KIND_ANY) &&
        !jaiCheckKind(d->valKind, value, "a value")) {
        return false;
    }
    uint64_t hash;
    if (!keyHash(key, "dict key", &hash)) return false;
    return jaiTableSetHashed(&d->table, key, hash, value);
}

bool jaiDictDelete(ObjDict *d, Value key) {
    return jaiTableDelete(&d->table, key);
}

static ObjList *dictColumn(ObjDict *d, bool wantValues) {
    jaiGCPushRoot(OBJ_VAL(d));
    ObjList *out = jaiListNew(d->table.count);
    jaiGCPushRoot(OBJ_VAL(out));

    int slot = 0;
    int count = 0;
    Value key, value;

    while (jaiTableNext(&d->table, &slot, &key, &value))
        jaiListBox(out)[count++] = wantValues ? value : key;

    out->count = count;
    jaiGCPopRoots(2);
    return out;
}

ObjList *jaiDictKeys(ObjDict *d)   { return dictColumn(d, false); }
ObjList *jaiDictValues(ObjDict *d) { return dictColumn(d, true); }

ObjList *jaiDictItems(ObjDict *d) {
    jaiGCPushRoot(OBJ_VAL(d));
    ObjList *out = jaiListNew(d->table.count);
    jaiGCPushRoot(OBJ_VAL(out));

    int slot = 0;
    int count = 0;
    Value key, value;

    while (jaiTableNext(&d->table, &slot, &key, &value)) {
        Value pair[2] = {key, value};
        ObjTuple *tuple = jaiTupleNew(pair, 2);
        jaiListBox(out)[count++] = OBJ_VAL(tuple);
        out->count = count;
    }

    jaiGCPopRoots(2);
    return out;
}

ObjSet *jaiSetNew(void) {
    ObjSet *s = JAI_ALLOCATE_OBJ(ObjSet, OBJ_SET);
    jaiTableInit(&s->table);
    return s;
}

bool jaiSetAdd(ObjSet *s, Value v) {
    uint64_t hash;
    if (!keyHash(v, "set element", &hash)) return false;
    return jaiTableSetHashed(&s->table, v, hash, NULL_VAL);
}

bool jaiSetHas(ObjSet *s, Value v) {
    Value ignored;
    return jaiTableGet(&s->table, v, &ignored);
}

bool jaiSetDelete(ObjSet *s, Value v) {
    return jaiTableDelete(&s->table, v);
}

ObjRange *jaiRangeNew(int64_t start, int64_t stop, int64_t step,
                      bool inclusive) {
    ObjRange *r = JAI_ALLOCATE_OBJ(ObjRange, OBJ_RANGE);
    r->start = start;
    r->stop = stop;
    r->step = (step == 0) ? 1 : step;
    r->inclusive = inclusive;
    return r;
}

int64_t jaiRangeLength(ObjRange *r) {
    const int64_t step = r->step;
    if (step == 0) return 0;

    uint64_t span;

    if (step > 0) {
        if (r->start > r->stop) return 0;
        span = (uint64_t)r->stop - (uint64_t)r->start;
    } else {
        if (r->start < r->stop) return 0;
        span = (uint64_t)r->start - (uint64_t)r->stop;
    }

    if (span == 0) return r->inclusive ? 1 : 0;

    if (step == 1 || step == -1) {
        uint64_t n = span;
        if (r->inclusive) {
            if (n == UINT64_MAX) return INT64_MAX;
            ++n;
        }
        return n > (uint64_t)INT64_MAX ? INT64_MAX : (int64_t)n;
    }

    const uint64_t stride =
        step > 0 ? (uint64_t)step : 0u - (uint64_t)step;

    uint64_t n;
    if (r->inclusive) {
        n = span / stride + 1u;
    } else {
        n = span / stride + (span % stride != 0);
    }

    return n > (uint64_t)INT64_MAX ? INT64_MAX : (int64_t)n;
}
