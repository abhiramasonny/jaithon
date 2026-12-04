// ObjShared: an isolate-local handle that holds one reference to a block living outside every heap.

#include <pthread.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <unistd.h>

#include "vm/object/object.h"
#include "vm/object/object_internal.h"

#include "vm/gc.h"
#include "vm/vm.h"

ObjShared *jaiSharedNew(JaiShared *ref) {
    ObjShared *sh = JAI_ALLOCATE_OBJ(ObjShared, OBJ_SHARED);
    sh->ref = ref;
    jaiHeapBytes += JAI_SHARED_WEIGHT;
    return sh;
}

const char *jaiSharedKindName(uint32_t kind) {
    switch ((JaiSharedKind)kind) {
    case JAI_SHARED_CHANNEL: return "channel";
    case JAI_SHARED_BUFFER:  return "buffer";
    case JAI_SHARED_ATOMIC:  return "atomic";
    case JAI_SHARED_MUTEX:   return "mutex";
    case JAI_SHARED_COND:    return "condition";
    case JAI_SHARED_ISOLATE: return "isolate";
    }
    return "shared";
}

static pthread_mutex_t sBufLock = PTHREAD_MUTEX_INITIALIZER;
static JaiSharedBuffer **sBufs;
static size_t sBufCount, sBufCap;
static _Atomic int64_t sBufLive;

static size_t bufSlot(const void *p) {
    size_t lo = 0, hi = sBufCount;
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        if ((const uint8_t *)p < sBufs[mid]->data) hi = mid;
        else lo = mid + 1;
    }
    return lo;
}

static void destroyBuffer(JaiShared *s) {
    JaiSharedBuffer *b = (JaiSharedBuffer *)s;
    pthread_mutex_lock(&sBufLock);
    size_t at = bufSlot(b->data);
    if (at > 0 && sBufs[at - 1] == b) {
        memmove(&sBufs[at - 1], &sBufs[at], (sBufCount - at) * sizeof *sBufs);
        sBufCount--;
    }
    pthread_mutex_unlock(&sBufLock);
    munmap(b->data, b->mapped);
    atomic_fetch_sub(&sBufLive, 1);
    free(b);
}

JaiSharedBuffer *jaiSharedBufferNew(size_t nbytes) {
    size_t page = (size_t)getpagesize();
    size_t mapped = nbytes == 0 ? page : (nbytes + page - 1) / page * page;
    void *data = mmap(NULL, mapped, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (data == MAP_FAILED) return NULL;
    JaiSharedBuffer *b = jaiSharedBufferAdopt(data, nbytes, mapped);
    if (b == NULL) munmap(data, mapped);
    return b;
}

JaiSharedBuffer *jaiSharedBufferAdopt(void *data, size_t size, size_t mapped) {
    JaiSharedBuffer *b = (JaiSharedBuffer *)calloc(1, sizeof *b);
    if (b == NULL) return NULL;
    atomic_init(&b->base.refs, 1);
    b->base.kind = JAI_SHARED_BUFFER;
    b->base.destroy = destroyBuffer;
    b->size = size;
    b->mapped = mapped;
    b->data = (uint8_t *)data;

    pthread_mutex_lock(&sBufLock);
    if (sBufCount == sBufCap) {
        size_t cap = sBufCap < 16 ? 16 : sBufCap * 2;
        JaiSharedBuffer **grown = (JaiSharedBuffer **)realloc(sBufs, cap * sizeof *sBufs);
        if (grown == NULL) JAI_PANIC("out of memory registering a shared buffer");
        sBufs = grown;
        sBufCap = cap;
    }
    size_t at = bufSlot(b->data);
    memmove(&sBufs[at + 1], &sBufs[at], (sBufCount - at) * sizeof *sBufs);
    sBufs[at] = b;
    sBufCount++;
    pthread_mutex_unlock(&sBufLock);
    atomic_fetch_add(&sBufLive, 1);
    return b;
}

JaiSharedBuffer *jaiSharedBufferAt(const void *p) {
    JaiSharedBuffer *found = NULL;
    pthread_mutex_lock(&sBufLock);
    size_t at = bufSlot(p);
    if (at > 0) {
        JaiSharedBuffer *b = sBufs[at - 1];
        if ((const uint8_t *)p < b->data + b->mapped) found = b;
    }
    pthread_mutex_unlock(&sBufLock);
    return found;
}

int64_t jaiSharedBufferLive(void) { return atomic_load(&sBufLive); }

ObjList *jaiListNewView(JaiSharedBuffer *b, uint8_t stg, size_t offset, int count) {
    ObjList *l = jaiListNew(0);
    jaiSharedRetain(&b->base);
    l->items = count > 0 ? b->data + offset : b->data;
    l->count = count;
    l->capacity = count;
    l->stg = stg;
    l->elemKind = stg == LIST_STORE_I64   ? FIELD_KIND_INT
                : stg == LIST_STORE_F64   ? FIELD_KIND_FLOAT
                                          : FIELD_KIND_BOOL;
    l->external = 1;
    return l;
}

void jaiListViewRelease(ObjList *list) {
    JaiSharedBuffer *b = jaiSharedBufferAt(list->items);
    list->items = NULL;
    list->count = 0;
    list->capacity = 0;
    if (b != NULL) jaiSharedRelease(&b->base);
}

enum { SF_INT = 1, SF_FLOAT, SF_BOOL, SF_ATOMIC_INT, SF_ATOMIC_FLOAT };

static int sharedFieldCode(ObjString *type, size_t *size) {
    static const struct { const char *text; int code; size_t size; } kinds[] = {
        { "int", SF_INT, 8 },     { "float", SF_FLOAT, 8 },
        { "bool", SF_BOOL, 1 },   { "atomic[int]", SF_ATOMIC_INT, 8 },
        { "atomic[float]", SF_ATOMIC_FLOAT, 8 },
    };
    for (size_t i = 0; i < sizeof kinds / sizeof kinds[0]; i++) {
        if (strcmp(type->chars, kinds[i].text) != 0) continue;
        *size = kinds[i].size;
        return kinds[i].code;
    }
    return 0;
}

bool jaiSharedClassBind(ObjClass *klass, ObjList *specs, ObjClass *atomicClass) {
    const char *cname = klass->name != NULL ? klass->name->chars : "?";
    if (klass->sharedSize != 0)
        return jaiThrow(vm.cTypeError, "@shared class '%s' is already shared", cname);
    if (klass->superclass != NULL)
        return jaiThrow(vm.cTypeError, "@shared class '%s' cannot extend another class", cname);
    if (specs->stg != LIST_STORE_BOXED || specs->count % 2 != 0)
        return jaiThrow(vm.cTypeError, "@shared class '%s': malformed field list", cname);
    const Value *items = (const Value *)specs->items;
    int n = specs->count / 2;
    if (n == 0) return jaiThrow(vm.cTypeError, "@shared class '%s' has no fields", cname);
    for (int i = 0; i < specs->count; i++)
        if (!IS_STRING(items[i]))
            return jaiThrow(vm.cTypeError, "@shared class '%s': malformed field list", cname);
    int64_t *codes = (int64_t *)malloc(sizeof(int64_t) * (size_t)n);
    if (codes == NULL) JAI_PANIC("out of memory binding a shared class");
    size_t offset = 0;
    for (int i = 0; i < n; i++) {
        ObjString *name = AS_STRING(items[2 * i]);
        ObjString *type = AS_STRING(items[2 * i + 1]);
        size_t size = 0;
        int code = sharedFieldCode(type, &size);
        if (code == 0 || ((code == SF_ATOMIC_INT || code == SF_ATOMIC_FLOAT) && atomicClass == NULL)) {
            free(codes);
            return jaiThrow(vm.cTypeError,
                            "@shared class '%s': field '%s' is declared '%s'; a shared field must be "
                            "int, float, bool, atomic[int] or atomic[float]",
                            cname, name->chars, type->length > 0 ? type->chars : "without a type");
        }
        offset = (offset + size - 1) / size * size;
        codes[i] = (int64_t)(offset << 3) | code;
        offset += size;
    }

    uint16_t statics = 0;
    for (uint16_t i = 0; i < klass->fieldCount; i++)
        if (klass->fields[i].isStatic) statics++;
    FieldInfo *fields = JAI_ALLOC(FieldInfo, (size_t)statics + 1);
    fields[0] = (FieldInfo){ .name = jaiStringInternC("__shared__"), .slot = 0,
                             .visibility = VIS_PRIVATE, .typeId = FIELD_KIND_ANY };
    uint16_t at = 1;
    for (uint16_t i = 0; i < klass->fieldCount; i++) {
        if (!klass->fields[i].isStatic) continue;
        fields[at] = klass->fields[i];
        fields[at].slot = at;
        at++;
    }
    JAI_FREE_ARRAY(FieldInfo, klass->fields, klass->fieldCount);
    klass->fields = fields;
    klass->fieldCount = at;
    klass->sharedSize = (uint32_t)((offset + 7) / 8 * 8);
    klass->shapeId = jaiFreshShapeId();
    klass->tierKey = 0;

    jaiGCPushRoot(OBJ_VAL(klass));
    for (int i = 0; i < n; i++) {
        ObjString *name = jaiStringIntern(AS_STRING(items[2 * i])->chars, AS_STRING(items[2 * i])->length);
        jaiGCPushRoot(OBJ_VAL(name));
        Value acc = INT_VAL(codes[i]);
        int code = (int)(codes[i] & 7);
        if (code == SF_ATOMIC_INT || code == SF_ATOMIC_FLOAT) {
            Value pair[2] = { acc, OBJ_VAL(atomicClass) };
            acc = OBJ_VAL(jaiTupleNew(pair, 2));
        }
        jaiGCPushRoot(acc);
        (void)jaiTableSetInterned(&klass->getters, name, acc);
        (void)jaiTableSetInterned(&klass->setters, name, acc);
        jaiGCPopRoots(2);
    }
    jaiGCPopRoot();
    free(codes);
    return true;
}

Value jaiSharedInstanceHandle(ObjInstance *inst) {
    if (inst->fieldCount == 0 || inst->klass->sharedSize == 0) {
        jaiThrow(vm.cTypeError, "this instance has no shared memory");
        return NULL_VAL;
    }
    if (JAI_LIKELY(IS_SHARED(inst->fields[0]))) return inst->fields[0];
    JaiSharedBuffer *b = jaiSharedBufferNew(inst->klass->sharedSize);
    if (b == NULL) {
        jaiThrow(vm.cOSError, "cannot map shared memory for a '%s'", inst->klass->name->chars);
        return NULL_VAL;
    }
    jaiGCPushRoot(OBJ_VAL(inst));
    Value h = OBJ_VAL(jaiSharedNew(&b->base));
    jaiGCPopRoot();
    inst->fields[0] = h;
    return h;
}

static void *sharedField(ObjInstance *inst, int64_t enc) {
    Value h = jaiSharedInstanceHandle(inst);
    if (IS_NULL(h)) return NULL;
    return ((JaiSharedBuffer *)AS_SHARED(h)->ref)->data + (enc >> 3);
}

bool jaiSharedFieldGet(ObjInstance *inst, Value accessor, Value *out) {
    int64_t enc = IS_INT(accessor) ? AS_INT(accessor) : AS_INT(AS_TUPLE(accessor)->items[0]);
    void *p = sharedField(inst, enc);
    if (p == NULL) return false;
    int64_t bits;
    double d;
    switch (enc & 7) {
    case SF_INT:
        *out = INT_VAL(__atomic_load_n((int64_t *)p, __ATOMIC_RELAXED));
        return true;
    case SF_FLOAT:
        bits = __atomic_load_n((int64_t *)p, __ATOMIC_RELAXED);
        memcpy(&d, &bits, 8);
        *out = FLOAT_VAL(d);
        return true;
    case SF_BOOL:
        *out = BOOL_VAL(__atomic_load_n((uint8_t *)p, __ATOMIC_RELAXED) != 0);
        return true;
    default:
        break;
    }
    ObjClass *atomicClass = AS_CLASS(AS_TUPLE(accessor)->items[1]);
    JaiSharedBuffer *b = (JaiSharedBuffer *)AS_SHARED(inst->fields[0])->ref;
    jaiGCPushRoot(OBJ_VAL(inst));
    ObjList *cell = jaiListNewView(b, (enc & 7) == SF_ATOMIC_INT ? LIST_STORE_I64 : LIST_STORE_F64,
                                   (size_t)(enc >> 3), 1);
    jaiGCPushRoot(OBJ_VAL(cell));
    ObjInstance *a = jaiInstanceNew(atomicClass);
    jaiGCPopRoots(2);
    if (a->fieldCount > 0) a->fields[0] = OBJ_VAL(cell);
    *out = OBJ_VAL(a);
    return true;
}

bool jaiSharedFieldSet(ObjInstance *inst, Value accessor, Value v) {
    int64_t enc = IS_INT(accessor) ? AS_INT(accessor) : AS_INT(AS_TUPLE(accessor)->items[0]);
    int code = (int)(enc & 7);
    bool ok = code == SF_INT || code == SF_ATOMIC_INT ? IS_INT(v)
            : code == SF_BOOL                         ? IS_BOOL(v)
                                                      : IS_FLOAT(v) || IS_INT(v);
    if (!ok)
        return jaiThrow(vm.cTypeError, "cannot assign %s to a shared %s field", jaiTypeNameStatic(v),
                        code == SF_BOOL ? "bool" : code == SF_INT || code == SF_ATOMIC_INT ? "int" : "float");
    void *p = sharedField(inst, enc);
    if (p == NULL) return false;
    if (code == SF_BOOL) {
        __atomic_store_n((uint8_t *)p, (uint8_t)(AS_BOOL(v) ? 1 : 0), __ATOMIC_RELAXED);
        return true;
    }
    int64_t bits = AS_INT(v);
    if (code != SF_INT && code != SF_ATOMIC_INT) {
        double d = IS_INT(v) ? (double)AS_INT(v) : AS_FLOAT(v);
        memcpy(&bits, &d, 8);
    }
    if (code == SF_INT || code == SF_FLOAT) __atomic_store_n((int64_t *)p, bits, __ATOMIC_RELAXED);
    else __atomic_store_n((int64_t *)p, bits, __ATOMIC_SEQ_CST);
    return true;
}
