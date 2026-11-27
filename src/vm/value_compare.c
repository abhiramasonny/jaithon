// value_compare.c houses equality, hashing and ordering of Values.
#include <math.h>
#include <stdlib.h>

#include "vm/value.h"
#include "vm/object/object.h"
#include "vm/gc.h"
#include "vm/table.h"
#include "vm/table_inline.h"
#include "vm/vm.h"
#include "vm/value_internal.h"

#define JAI_EQ_MAX_DEPTH   256
#define JAI_HASH_MAX_DEPTH 256

JAI_INLINE bool intEqualsDouble(int64_t i, double d) {
    int64_t di;
    return doubleIsExactInt(d, &di) && di == i;
}

static bool compareIntDouble(int64_t i, double d, int *out) {
    if (isnan(d)) return false;
    if (d >= JAI_I64_SUP_D) { *out = -1; return true; }   /* covers +inf */
    if (d < JAI_I64_MIN_D)  { *out = 1;  return true; }   /* covers -inf */

    int64_t di = (int64_t)d;
    if (i < di) { *out = -1; return true; }
    if (i > di) { *out = 1;  return true; }
    double integral = (double)di;
    *out = d > integral ? -1 : d < integral ? 1 : 0;
    return true;
}

static bool compareDoubles(double x, double y, int *out) {
    if (x < y) { *out = -1; return true; }
    if (x > y) { *out = 1; return true; }
    if (x == y) { *out = 0; return true; }
    return false;
}

// type names

const char *classNameOf(const ObjClass *k) {
    if (k == NULL || k->name == NULL) return "object";
    return k->name->chars;
}

const char *jaiTypeNameStatic(Value v) {
    static const char *const scalarNames[VAL_OBJ] = {
        [VAL_NULL] = "null", [VAL_BOOL] = "bool",
        [VAL_INT] = "int",   [VAL_FLOAT] = "float",
    };
    static const char *const objectNames[OBJ_TYPE_COUNT] = {
        [OBJ_STRING] = "str",       [OBJ_STRBUF] = "str",
        [OBJ_BYTES] = "bytes",      [OBJ_LIST] = "list",
        [OBJ_DICT] = "dict",        [OBJ_SET] = "set",
        [OBJ_TUPLE] = "tuple",      [OBJ_RANGE] = "range",
        [OBJ_FUNCTION] = "fn",      [OBJ_CLOSURE] = "fn",
        [OBJ_NATIVE] = "fn",        [OBJ_BOUND] = "fn",
        [OBJ_CLASS] = "class",      [OBJ_TRAIT] = "trait",
        [OBJ_MODULE] = "module",    [OBJ_ENUM] = "enum",
        [OBJ_ITER] = "iterator",    [OBJ_FILE] = "file",
        [OBJ_UPVALUE] = "upvalue",  [OBJ_ENUM_CTOR] = "fn",
    };

    ValueType type = jaiValueType(v);
    if (JAI_LIKELY(type == VAL_INT)) return "int";
    if (type != VAL_OBJ) return scalarNames[type];

    ObjType objectType = OBJ_TYPE(v);
    if (objectType == OBJ_INSTANCE) return classNameOf(AS_INSTANCE(v)->klass);
    if (objectType == OBJ_ENUM_VAL) {
        ObjEnumVal *e = AS_ENUM_VAL(v);
        return e->type != NULL && e->type->name != NULL ? e->type->name->chars: "enum";
    }

    const char *name = objectType < OBJ_TYPE_COUNT ? objectNames[objectType] : NULL;
    return name != NULL ? name : "object";
}

ObjString *jaiTypeName(Value v) {
    return jaiStringInternC(jaiTypeNameStatic(v));
}

// equality
static int eqDepth = 0;

/* OBJ_INSTANCE only, and the compiled tier leans on that: an OP_EQ whose
 * operand it folded to a variant's shared `unit` is emitted as a bare pointer
 * compare, which is only equality if no enum value can route through a user
 * `__eq__` first. Widening this past OBJ_INSTANCE means revisiting the
 * stackUnit arms in src/vm/jit/jit_func.c. */
JAI_INLINE bool instanceHasEq(Value v) {
    if (!IS_OBJ(v)) return false;
    Obj *o = AS_OBJ(v);
    if (o->type != OBJ_INSTANCE) return false;
    ObjClass *k = ((ObjInstance *)o)->klass;
    return k != NULL && !IS_NULL(k->dunderEq);
}

static bool dispatchEq(Value a, Value b, bool *result, bool *missing) {
    Value out;
    Value arg = b;
    *missing = false;
    if (!jaiInvokeMethod(a, vm.strEq, 1, &arg, &out)) {
        if (!vm.hasException) *missing = true;
        return false;
    }
    if (!IS_BOOL(out)) {
        jaiThrow(vm.cTypeError, "__eq__ must return bool, not %s",
                 jaiTypeNameStatic(out));
        return false;
    }
    *result = AS_BOOL(out);
    return true;
}

static bool listsEqual(ObjList *a, ObjList *b) {
    if (a->count != b->count) return false;
    for (int i = 0; i < a->count; i++) {
        if (!jaiValuesEqual(jaiListGet(a, i), jaiListGet(b, i))) return false;
    }
    return true;
}

static bool tuplesEqual(ObjTuple *a, ObjTuple *b) {
    if (a->count != b->count) return false;
    for (uint32_t i = 0; i < a->count; i++) {
        if (!jaiValuesEqual(a->items[i], b->items[i])) return false;
    }
    return true;
}

static bool dictsEqual(ObjDict *a, ObjDict *b) {
    if (a->table.count != b->table.count) return false;
    int i = 0;
    Value k, v;
    while (jaiTableNext(&a->table, &i, &k, &v)) {
        Value other;
        if (!jaiTableGet(&b->table, k, &other)) return false;
        if (!jaiValuesEqual(v, other)) return false;
        if (vm.hasException) return false;
    }
    return true;
}

static bool setsEqual(ObjSet *a, ObjSet *b) {
    if (a->table.count != b->table.count) return false;
    int i = 0;
    Value k, v;
    while (jaiTableNext(&a->table, &i, &k, &v)) {
        if (!jaiSetHas(b, k)) return false;
        if (vm.hasException) return false;
    }
    return true;
}

static bool enumValsEqual(ObjEnumVal *a, ObjEnumVal *b) {
    if (a->type != b->type || a->tag != b->tag || a->count != b->count) return false;
    for (int i = 0; i < (int)a->count; i++) {
        if (!jaiValuesEqual(a->payload[i], b->payload[i])) return false;
    }
    return true;
}

static bool objectsEqual(Obj *ao, Obj *bo, Value a, Value b) {
    switch (ao->type) {
        case OBJ_LIST:     return listsEqual((ObjList *)ao, (ObjList *)bo);
        case OBJ_TUPLE:    return tuplesEqual((ObjTuple *)ao, (ObjTuple *)bo);
        case OBJ_DICT:     return dictsEqual((ObjDict *)ao, (ObjDict *)bo);
        case OBJ_SET:      return setsEqual((ObjSet *)ao, (ObjSet *)bo);
        case OBJ_ENUM_VAL: return enumValsEqual((ObjEnumVal *)ao, (ObjEnumVal *)bo);
        case OBJ_INSTANCE: {
            bool result = false, missing = false;
            if (instanceHasEq(a)) {
                if (dispatchEq(a, b, &result, &missing)) return result;
                if (!missing) return false;
            }
            return ao == bo;
        }
        default:
            return ao == bo;
    }
}

static bool valuesEqualInner(Value a, Value b) {
    ValueType ta = jaiValueType(a);
    ValueType tb = jaiValueType(b);
    if (ta == VAL_OBJ && tb ==VAL_OBJ) return objectsEqual(AS_OBJ(a), AS_OBJ(b), a, b);
    if (ta != tb) {
        bool result = false, missing = false;
        if (instanceHasEq(a)) {
            if (dispatchEq(a, b, &result, &missing)) return result;
            if (!missing) return false;
        }
        if (instanceHasEq(b)) {
            if (dispatchEq(b, a, &result, &missing)) return result;
            if (!missing) return false;
        }
        return false;
    }
    JAI_UNREACHABLE();
    return false;
}

bool jaiValuesEqual(Value a, Value b) {
    if (JAI_UNLIKELY(eqDepth >= JAI_EQ_MAX_DEPTH)) {
        if (vm.cRecursionError != NULL) {
            jaiThrow(vm.cRecursionError,
                     "maximum recursion depth exceeded while comparing values");
        }
        return false;
    }

    ValueType ta = jaiValueType(a);
    ValueType tb = jaiValueType(b);
    if (JAI_LIKELY(ta == VAL_INT && tb == VAL_INT))
        return AS_INT(a) == AS_INT(b);
    if (JAI_LIKELY(ta == tb)) {
        switch (ta) {
            case VAL_NULL:  return true;
            case VAL_BOOL:  return AS_BOOL(a) == AS_BOOL(b);
            case VAL_INT:   JAI_UNREACHABLE(); return false;
            case VAL_FLOAT: return AS_FLOAT(a) == AS_FLOAT(b);
            case VAL_OBJ: {
                Obj *ao = AS_OBJ(a), *bo = AS_OBJ(b);
                if (ao == bo && ao->type != OBJ_INSTANCE) return true;
                /* Two objects of different types are unequal, full stop. The
                 * tier's stackUnit arms depend on it: a folded variant compared
                 * against a string or a list must answer false, and a pointer
                 * compare only gives that because this line does. */
                if (ao->type != bo->type) return false;

                switch (ao->type) {
                    case OBJ_STRING:
                        return jaiStringEquals((ObjString *)ao, (ObjString *)bo);
                    case OBJ_BYTES: {
                        ObjBytes *ba = (ObjBytes *)ao, *bb = (ObjBytes *)bo;
                        return ba->length == bb->length &&
                               memcmp(ba->data, bb->data, ba->length) == 0;
                    }
                    case OBJ_RANGE: {
                        ObjRange *ra = (ObjRange *)ao, *rb = (ObjRange *)bo;
                        return ra->start == rb->start && ra->stop == rb->stop &&
                               ra->step == rb->step &&
                               ra->inclusive == rb->inclusive;
                    }
                    case OBJ_LIST:
                    case OBJ_DICT:
                    case OBJ_SET:
                    case OBJ_TUPLE:
                    case OBJ_INSTANCE:
                    case OBJ_ENUM_VAL:
                        break;
                    default:
                        return false;
                }
                break;
            }
        }
    } else {
        if (ta == VAL_INT && tb == VAL_FLOAT) return intEqualsDouble(AS_INT(a), AS_FLOAT(b));
        if (ta == VAL_FLOAT && tb == VAL_INT) return intEqualsDouble(AS_INT(b), AS_FLOAT(a));
        if (ta == VAL_NULL || tb == VAL_NULL) return false;
        if (!instanceHasEq(a) && !instanceHasEq(b)) return false;
    }

    eqDepth++;
    bool result = valuesEqualInner(a, b);
    eqDepth--;
    return result;
}

bool jaiValuesIdentical(Value a, Value b) {
    ValueType type = jaiValueType(a);
    if (type != jaiValueType(b)) return false;
    switch (type) {
        case VAL_NULL:  return true;
        case VAL_BOOL:  return AS_BOOL(a) == AS_BOOL(b);
        case VAL_INT:   return AS_INT(a) == AS_INT(b);
        case VAL_FLOAT: {
            uint64_t x, y;
            double da = AS_FLOAT(a), db = AS_FLOAT(b);
            memcpy(&x, &da, sizeof x);
            memcpy(&y, &db, sizeof y);
            return x == y;
        }
        case VAL_OBJ:   return AS_OBJ(a) == AS_OBJ(b);
    }
    JAI_UNREACHABLE();
    return false;
}

// hashing

static int hashDepth = 0;

JAI_INLINE uint64_t hashDouble(double d) {
    int64_t i;
    if (doubleIsExactInt(d, &i)) return jaiHashU64((uint64_t)i);
    uint64_t bits;
    memcpy(&bits, &d, sizeof bits);
    return jaiHashU64(bits);
}

JAI_INLINE uint64_t hashPointer(const void *p) {
    return jaiHashU64((uint64_t)(uintptr_t)p);
}

JAI_INLINE uint64_t hashCombine(uint64_t acc, uint64_t h) {
    return (acc ^ h) * 0x100000001b3ULL;
}

static uint64_t hashTuple(ObjTuple *t, bool *ok) {
    if (t->hash != 0) return t->hash;
    uint64_t h = 0xcbf29ce484222325ULL;
    for (uint32_t i = 0; i < t->count; i++) {
        bool elemOk = true;
        uint64_t eh = jaiValueHash(t->items[i], &elemOk);
        if (!elemOk) { *ok = false; return 0; }
        h = hashCombine(h, eh);
    }
    h = jaiHashU64(h ^ (uint64_t)t->count);
    if (h == 0) h = 1; // 0 is the not compute marker
    t->hash = h;
    return h;
}

static uint64_t hashEnumVal(ObjEnumVal *e, bool *ok) {
    uint64_t h = hashCombine(hashPointer(e->type), jaiHashU64(e->tag));
    for (int i = 0; i < (int)e->count; i++) {
        bool elemOk = true;
        uint64_t eh = jaiValueHash(e->payload[i], &elemOk);
        if (!elemOk) { *ok = false; return 0; }
        h = hashCombine(h, eh);
    }
    return jaiHashU64(h);
}

static uint64_t hashInstance(ObjInstance *inst, bool *ok) {
    ObjClass *k = inst->klass;
    if (k == NULL || IS_NULL(k->dunderHash)) { *ok = false; return 0; }

    Value out;
    if (!jaiInvokeMethod(OBJ_VAL(inst), vm.strHash, 0, NULL, &out)) {
        *ok = false; //exception pending
        return 0;
    }
    if (!IS_INT(out)) {
        jaiThrow(vm.cTypeError, "__hash__ must return int, not %s",
                 jaiTypeNameStatic(out));
        *ok = false;
        return 0;
    }
    return jaiHashU64((uint64_t)AS_INT(out));
}

static uint64_t valueHashInner(Value v, bool *ok) {
    switch (OBJ_TYPE(v)) {
        case OBJ_TUPLE:    return hashTuple(AS_TUPLE(v), ok);
        case OBJ_ENUM_VAL: return hashEnumVal(AS_ENUM_VAL(v), ok);
        case OBJ_INSTANCE: return hashInstance(AS_INSTANCE(v), ok);
        default:
            JAI_UNREACHABLE();
            *ok = false;
            return 0;
    }
}

uint64_t jaiValueHash(Value v, bool *ok) {
    bool localOk = true;
    if (ok == NULL) ok = &localOk;
    *ok = true;
    if (JAI_UNLIKELY(hashDepth >= JAI_HASH_MAX_DEPTH)) {
        *ok = false;
        return 0;
    }

    ValueType type = jaiValueType(v);
    if (JAI_LIKELY(type == VAL_INT))
        return jaiHashU64((uint64_t)AS_INT(v));

    switch (type) {
        case VAL_NULL:
            *ok = false;
            return 0;
        case VAL_BOOL:
            return jaiHashU64(AS_BOOL(v) ? 0x5851F42D4C957F2DULL
                                         : 0x14057B7EF767814FULL);
        case VAL_INT:
            JAI_UNREACHABLE();
            return 0;
        case VAL_FLOAT:
            return hashDouble(AS_FLOAT(v));
        case VAL_OBJ: break;
    }

    switch (OBJ_TYPE(v)) {
        case OBJ_STRING:
            return jaiStringHash(AS_STRING(v));
        case OBJ_BYTES:
            return jaiHashBytes(AS_BYTES(v)->data, AS_BYTES(v)->length);
        case OBJ_TUPLE:
            if (AS_TUPLE(v)->hash != 0) return AS_TUPLE(v)->hash;
            break;
        case OBJ_ENUM_VAL: {
            ObjEnumVal *e = AS_ENUM_VAL(v);
            if (e->count != 0) break;
            return jaiHashU64(hashCombine(hashPointer(e->type),
                                          jaiHashU64(e->tag)));
        }
        case OBJ_INSTANCE:
            break;
        case OBJ_RANGE: {
            ObjRange *r = AS_RANGE(v);
            uint64_t h = jaiHashU64((uint64_t)r->start);
            h = hashCombine(h, jaiHashU64((uint64_t)r->stop));
            h = hashCombine(h, jaiHashU64((uint64_t)r->step));
            return jaiHashU64(h ^ (r->inclusive ? 1u : 0u));
        }
        case OBJ_LIST:
        case OBJ_DICT:
        case OBJ_SET:
            *ok = false;
            return 0;
        default: return hashPointer(AS_OBJ(v));
    }

    hashDepth++;
    uint64_t h = valueHashInner(v, ok);
    hashDepth--;
    return *ok ? h : 0;
}

// ordering
JAI_INLINE bool instanceHasLt(Value v) {
    if (!IS_OBJ(v)) return false;
    Obj *o = AS_OBJ(v);
    if (o->type != OBJ_INSTANCE) return false;
    ObjClass *k = ((ObjInstance *)o)->klass;
    return k != NULL && !IS_NULL(k->dunderLt);
}

static bool dispatchLt(Value a, Value b, bool *result, bool *missing) {
    Value out;
    Value arg = b;
    *missing = false;
    if (!jaiInvokeMethod(a, vm.strLt, 1, &arg, &out)) {
        if (!vm.hasException) *missing = true;
        return false;
    }
    if (!IS_BOOL(out)) {
        jaiThrow(vm.cTypeError, "__lt__ must return bool, not %s",
                 jaiTypeNameStatic(out));
        return false;
    }
    *result = AS_BOOL(out);
    return true;
}

static bool compareWithLt(Value a, Value b, int *out) {
    bool less = false, missing = false;
    bool aHasLt = instanceHasLt(a);

    if (aHasLt) {
        if (!dispatchLt(a, b, &less, &missing)) return false;
        if (less) { *out = -1; return true; }
    }

    bool bHasLt = instanceHasLt(b);
    if (bHasLt) {
        if (!dispatchLt(b, a, &less, &missing)) return false;
        if (less) { *out = 1; return true; }
        *out = 0;
        return true;
    }
    if (!aHasLt) return false;

    bool eq = jaiValuesEqual(a, b);
    if (vm.hasException) return false;
    *out = eq ? 0 : 1;
    return true;
}

/* Declared in value.h, where the reason it is int64_t and the reason it is a
 * leaf are written down. Kept as the ONE string ordering in the tree: the
 * compiled tier calls this very function, so `a < b` cannot mean two things.
 *
 * `==` is the same question: order zero is exactly jaiStringEquals. Two
 * distinct interned strings, which that one answers false without reading a
 * byte, differ in their bytes by construction, so memcmp answers false too. */
int64_t jaiStringOrder(const ObjString *a, const ObjString *b) {
    if (a == b) return 0;
    uint32_t n = a->length < b->length ? a->length : b->length;
    int c = n == 0 ? 0 : memcmp(a->chars, b->chars, n);
    if (c != 0) return c < 0 ? -1 : 1;
    return a->length == b->length ? 0 : (a->length < b->length ? -1 : 1);
}

bool jaiValueCompare(Value a, Value b, int *out) {
    ValueType ta = jaiValueType(a);
    ValueType tb = jaiValueType(b);

    if (JAI_LIKELY(ta == VAL_INT && tb == VAL_INT)) {
        int64_t x = AS_INT(a), y = AS_INT(b);
        *out = (x < y) ? -1 : (x > y) ? 1 : 0;
        return true;
    }
    if ((ta == VAL_INT || ta == VAL_FLOAT) &&
        (tb == VAL_INT || tb == VAL_FLOAT)) {
        if (ta == VAL_INT) return compareIntDouble(AS_INT(a), AS_FLOAT(b), out);
        if (tb == VAL_INT) {
            int inverted;
            if (!compareIntDouble(AS_INT(b), AS_FLOAT(a), &inverted)) return false;
            *out = -inverted;
            return true;
        }
        return compareDoubles(AS_FLOAT(a), AS_FLOAT(b), out);
    }

    if (ta == VAL_BOOL && tb == VAL_BOOL) {
        *out = (int)AS_BOOL(a) - (int)AS_BOOL(b);
        return true;
    }

    if (ta == VAL_OBJ && tb == VAL_OBJ &&
        AS_OBJ(a)->type == OBJ_STRING && AS_OBJ(b)->type == OBJ_STRING) {
        *out = (int)jaiStringOrder(AS_STRING(a), AS_STRING(b));
        return true;
    }

    return compareWithLt(a, b, out);
}
