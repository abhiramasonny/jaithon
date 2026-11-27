// ObjIter: iteration over the built-in sequence kinds, plus the __next__ and trait next protocols for user classes.

#include "vm/object/object.h"

#include "vm/gc.h"
#include "vm/table.h"
#include "vm/vm.h"

static inline ObjString *iterName(void) {
    return vm.strIter != NULL ? vm.strIter : jaiStringInternC("__iter__");
}

static inline ObjString *nextName(void) {
    return vm.strNext != NULL ? vm.strNext : jaiStringInternC("__next__");
}

static inline ObjString *traitIterName(void) {
    return jaiStringInternC("iter");
}

static inline ObjString *traitNextName(void) {
    return jaiStringInternC("next");
}

#ifdef JAI_ALLOC_CENSUS
#include <stdio.h>
#include <stdlib.h>
static uint64_t jaiIterCensus[16];
static void jaiIterCensusReport(void) {
    static const char *const names[] = {
        "LIST", "TUPLE", "STRING", "BYTES", "DICT_KEYS", "DICT_ITEMS",
        "SET", "RANGE", "USER", "TRAIT", "GENERATOR", "LIST_ENUM"
    };
    uint64_t total = 0;
    for (int i = 0; i < 16; i++) total += jaiIterCensus[i];
    fprintf(stderr, "iter-census: total=%llu", (unsigned long long)total);
    for (int i = 0; i < (int)(sizeof names / sizeof names[0]); i++)
        if (jaiIterCensus[i])
            fprintf(stderr, " %s=%llu", names[i],
                    (unsigned long long)jaiIterCensus[i]);
    fprintf(stderr, "\n");
}
static void jaiIterCensusBump(IterKind kind) {
    static bool armed = false;
    if (!armed) { armed = true; atexit(jaiIterCensusReport); }
    if ((unsigned)kind < 16) jaiIterCensus[(unsigned)kind]++;
}
#endif

ObjIter *jaiIterNew(IterKind kind, Value source) {
#ifdef JAI_ALLOC_CENSUS
    jaiIterCensusBump(kind);
#endif
    const bool rootSource = IS_OBJ(source);
    if (rootSource) jaiGCPushRoot(source);

    ObjIter *it = JAI_ALLOCATE_OBJ(ObjIter, OBJ_ITER);

    if (rootSource) jaiGCPopRoot();

    it->kind = kind;
    it->source = source;

    switch (kind) {
        case ITER_LIST:
            if (IS_LIST(source)) {
                ObjList *const list = AS_LIST(source);
                it->limit = list->count;
                it->version = list->version;
            }
            break;

        case ITER_TUPLE:
            if (IS_TUPLE(source))
                it->limit = (int64_t)AS_TUPLE(source)->count;
            break;

        case ITER_STRING:
            if (IS_STRING(source))
                it->limit = (int64_t)AS_STRING(source)->length;
            break;

        case ITER_BYTES:
            if (IS_BYTES(source))
                it->limit = (int64_t)AS_BYTES(source)->length;
            break;

        case ITER_DICT_KEYS:
        case ITER_DICT_ITEMS:
            if (IS_DICT(source)) {
                JaiTable *const table = &AS_DICT(source)->table;
                it->limit = table->count;
                it->version = table->version;
            }
            break;

        case ITER_SET:
            if (IS_SET(source)) {
                JaiTable *const table = &AS_SET(source)->table;
                it->limit = table->count;
                it->version = table->version;
            }
            break;

        case ITER_RANGE:
            if (IS_RANGE(source))
                it->limit = jaiRangeLength(AS_RANGE(source));
            break;

        case ITER_LIST_ENUM:
            if (IS_LIST(source))
                it->limit = AS_LIST(source)->count;
            break;

        case ITER_USER:
        case ITER_TRAIT:
        case ITER_GENERATOR:
            break;
    }

    return it;
}

ObjIter *jaiIterNewListEnum(ObjList *src) {
    const int n = src->count;
    ObjList *snap = jaiListNew(n);
    if (n > 0) {
        Value *items = (Value *)snap->items;
        for (int i = 0; i < n; i++) items[i] = jaiListGet(src, i);
        snap->count = n;
    }
    return jaiIterNew(ITER_LIST_ENUM, OBJ_VAL(snap));
}

static inline bool iterMutated(bool resized) {
    return jaiThrow(vm.cRuntimeError,
                    resized ? "container changed size during iteration"
                            : "container was modified during iteration");
}

static inline bool pendingIsStopIteration(void) {
    if (!vm.hasException || vm.cStopIteration == NULL)
        return false;

    const Value exception = vm.pendingException;

    if (IS_INSTANCE(exception))
        return jaiClassIsSubclassOf(AS_INSTANCE(exception)->klass,
                                    vm.cStopIteration);

    if (IS_CLASS(exception))
        return jaiClassIsSubclassOf(AS_CLASS(exception), vm.cStopIteration);

    return false;
}

static bool iterUserNext(ObjIter *it, Value *out) {
    Value result;
    if (!jaiInvokeMethod(it->source, nextName(), 0, NULL, &result)) {
        if (pendingIsStopIteration()) {
            jaiClearException();
            return false;
        }
        if (!vm.hasException) {
            jaiThrow(vm.cTypeError, "'%s' object has no __next__ method",
                     jaiTypeNameStatic(it->source));
        }
        return false;
    }
    *out = result;
    return true;
}

static bool iterTraitNext(ObjIter *it, Value *out) {
    Value result;
    if (!jaiInvokeMethod(it->source, traitNextName(), 0, NULL, &result)) {
        if (pendingIsStopIteration()) {
            jaiClearException();
            return false;
        }
        if (!vm.hasException) {
            jaiThrow(vm.cTypeError, "'%s' object has no `next` method",
                     jaiTypeNameStatic(it->source));
        }
        return false;
    }
    if (IS_NULL(result)) return false;
    *out = result;
    return true;
}

bool jaiIterNext(ObjIter *it, Value *out) {
    switch (it->kind) {
        case ITER_LIST: {
            ObjList *const list = AS_LIST(it->source);
            if (JAI_UNLIKELY(list->version != it->version))
                return iterMutated((int64_t)list->count != it->limit);

            const int64_t index = it->index;
            if (index >= it->limit) return false;

            *out = jaiListGet(list, index);
            it->index = index + 1;
            return true;
        }

        case ITER_TUPLE: {
            const int64_t index = it->index;
            if (index >= it->limit) return false;

            *out = AS_TUPLE(it->source)->items[index];
            it->index = index + 1;
            return true;
        }

        case ITER_BYTES: {
            const int64_t index = it->index;
            if (index >= it->limit) return false;

            *out = INT_VAL(AS_BYTES(it->source)->data[index]);
            it->index = index + 1;
            return true;
        }

        case ITER_STRING: {
            ObjString *const string = AS_STRING(it->source);
            const int64_t index = it->index;
            if (index >= it->limit) return false;

            const char *const p = string->chars + index;
            const unsigned char first = (unsigned char)*p;

            if (first < 0x80u) {
                it->index = index + 1;
                *out = OBJ_VAL(jaiAsciiCharTable()[first]);
                return true;
            }

            int len = 1;
            (void)jaiUtf8Decode(p, string->chars + string->length, &len);
            if (index + len > it->limit)
                len = (int)(it->limit - index);

            jaiGCPushRoot(OBJ_VAL(it));
            ObjString *scalar = jaiStringNew(p, (size_t)len);
            jaiGCPopRoot();
            if (scalar == NULL) return false;

            it->index = index + len;
            *out = OBJ_VAL(scalar);
            return true;
        }

        case ITER_DICT_KEYS:
        case ITER_DICT_ITEMS: {
            ObjDict *const dict = AS_DICT(it->source);
            JaiTable *const table = &dict->table;

            if (JAI_UNLIKELY(table->version != it->version))
                return iterMutated((int64_t)table->count != it->limit);

            int slot = (int)it->index;
            Value key, value;
            if (!jaiTableNext(table, &slot, &key, &value)) {
                it->index = slot;
                return false;
            }
            it->index = slot;

            if (it->kind == ITER_DICT_KEYS) {
                *out = key;
                return true;
            }

            Value pair[2] = {key, value};
            jaiGCPushRoot(OBJ_VAL(it));
            ObjTuple *tuple = jaiTupleNew(pair, 2);
            jaiGCPopRoot();
            *out = OBJ_VAL(tuple);
            return true;
        }

        case ITER_SET: {
            ObjSet *const set = AS_SET(it->source);
            JaiTable *const table = &set->table;

            if (JAI_UNLIKELY(table->version != it->version))
                return iterMutated((int64_t)table->count != it->limit);

            int slot = (int)it->index;
            Value key, ignored;
            if (!jaiTableNext(table, &slot, &key, &ignored)) {
                it->index = slot;
                return false;
            }

            it->index = slot;
            *out = key;
            return true;
        }

        case ITER_RANGE: {
            const int64_t index = it->index;
            if (index >= it->limit) return false;

            ObjRange *const range = AS_RANGE(it->source);
            uint64_t value;

            if (range->step == 1) {
                value = (uint64_t)range->start + (uint64_t)index;
            } else if (range->step == -1) {
                value = (uint64_t)range->start - (uint64_t)index;
            } else {
                value = (uint64_t)range->start +
                        (uint64_t)index * (uint64_t)range->step;
            }

            *out = INT_VAL((int64_t)value);
            it->index = index + 1;
            return true;
        }

        case ITER_LIST_ENUM: {
            const int64_t index = it->index;
            if (index >= it->limit) return false;

            Value pair[2] = {INT_VAL(index),
                             jaiListGet(AS_LIST(it->source), (int)index)};
            jaiGCPushRoot(OBJ_VAL(it));
            ObjTuple *tuple = jaiTupleNew(pair, 2);
            jaiGCPopRoot();
            it->index = index + 1;
            *out = OBJ_VAL(tuple);
            return true;
        }

        case ITER_USER:
        case ITER_GENERATOR:
            return iterUserNext(it, out);

        case ITER_TRAIT:
            return iterTraitNext(it, out);
    }

    return false;
}

bool jaiGetIter(Value v, Value *out) {

    if (IS_OBJ(v)) {
        switch (OBJ_TYPE(v)) {
            case OBJ_ITER:
                *out = v;
                return true;

            case OBJ_LIST:
                *out = OBJ_VAL(jaiIterNew(ITER_LIST, v));
                return true;

            case OBJ_TUPLE:
                *out = OBJ_VAL(jaiIterNew(ITER_TUPLE, v));
                return true;

            case OBJ_STRING:
                *out = OBJ_VAL(jaiIterNew(ITER_STRING, v));
                return true;

            case OBJ_BYTES:
                *out = OBJ_VAL(jaiIterNew(ITER_BYTES, v));
                return true;

            case OBJ_DICT:
                *out = OBJ_VAL(jaiIterNew(ITER_DICT_KEYS, v));
                return true;

            case OBJ_SET:
                *out = OBJ_VAL(jaiIterNew(ITER_SET, v));
                return true;

            case OBJ_RANGE:
                *out = OBJ_VAL(jaiIterNew(ITER_RANGE, v));
                return true;

            case OBJ_INSTANCE: {
                ObjInstance *const instance = AS_INSTANCE(v);
                ObjClass *const klass = instance->klass;

                const bool hasDunderIter =
                    klass != NULL && !IS_NULL(klass->dunderIter);
                ObjString *const method =
                    hasDunderIter ? iterName() : traitIterName();

                Value result;
                if (!jaiInvokeMethod(v, method, 0, NULL, &result)) {
                    if (!vm.hasException)
                        jaiThrow(vm.cTypeError,
                                 "'%s' object is not iterable",
                                 jaiTypeNameStatic(v));
                    return false;
                }

                if (IS_ITER(result)) {
                    *out = result;
                    return true;
                }

                if (IS_INSTANCE(result)) {
                    ObjInstance *const iterator = AS_INSTANCE(result);
                    ObjClass *const iteratorClass = iterator->klass;
                    const IterKind kind =
                        iteratorClass != NULL &&
                        !IS_NULL(iteratorClass->dunderNext)
                            ? ITER_USER
                            : ITER_TRAIT;

                    *out = OBJ_VAL(jaiIterNew(kind, result));
                    return true;
                }

                return jaiGetIter(result, out);
            }

            default:
                break;
        }
    }

    return jaiThrow(vm.cTypeError, "'%s' object is not iterable",
                    jaiTypeNameStatic(v));
}
