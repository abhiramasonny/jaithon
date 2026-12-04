// Heap object layouts, constructors and accessors for the VM's garbage-collected values.
#ifndef JAI_OBJECT_H
#define JAI_OBJECT_H

#include <stdatomic.h>

#include "vm/value.h"
#include "vm/bytecode/chunk.h"
#include "vm/table.h"
#include "vm/gc.h"

struct ObjString {
    Obj      obj;
    uint32_t length;
    uint32_t scalars;
    uint32_t cursorScalar;
    uint32_t cursorByte;
    uint64_t hash;
    char    *chars;
    struct ObjStrBuf *owner;
};

#define JAI_STRING_ALLOC(length) (sizeof(ObjString) + (size_t)(length) + 1)

#define JAI_STR_INTERNED(s)      ((s)->obj.subFlag)
#define JAI_STR_UNTERMINATED(s)  ((s)->obj.subFlag2)

typedef struct ObjStrBuf {
    Obj      obj;
    uint32_t capacity;
    uint32_t used;
    char     data[];
} ObjStrBuf;

const char *jaiStringCStr(ObjString *s);
ObjString *jaiStringTerminated(ObjString *s);

ObjString *jaiStringIntern(const char *chars, size_t length);
ObjString *jaiStringInternC(const char *cstr);
ObjString *jaiStringCanonical(ObjString *s);
ObjString *jaiStringNew(const char *chars, size_t length);
ObjString *jaiStringTake(char *chars, size_t length);
ObjString *jaiStringConcat(ObjString *a, ObjString *b);
ObjString *jaiStringChar(unsigned char c);
void       jaiAsciiCharsFill(void);
void       jaiAsciiCharsReset(void);
void       jaiMarkAsciiChars(void);
ObjString *jaiStringFromParts(const char *const *runs, const uint32_t *lens,
                              int count, size_t total);
ObjString *jaiStringReserve(size_t length);
ObjString *jaiStringSeal(ObjString *s);
ObjString *jaiStringSlice(ObjString *s, int64_t start, int64_t stop, int64_t step);
uint32_t   jaiStringScalarCount(ObjString *s);
static inline uint64_t jaiStringHash(ObjString *s) {
    if (s->hash == 0) s->hash = jaiHashBytes(s->chars, s->length);
    return s->hash;
}
bool       jaiStringEqualsSlow(const ObjString *a, const ObjString *b);

static inline bool jaiStringEquals(const ObjString *a, const ObjString *b) {
    if (a == b) return true;
    if (a == NULL || b == NULL) return false;
    if (JAI_STR_INTERNED(a) && JAI_STR_INTERNED(b)) return false;
    return jaiStringEqualsSlow(a, b);
}

struct ObjBytes {
    Obj      obj;
    uint32_t length;
    uint8_t  data[];
};

ObjBytes *jaiBytesNew(const uint8_t *data, size_t length);

typedef enum {
    LIST_STORE_BOXED = 0,
    LIST_STORE_I64   = 1,
    LIST_STORE_F64   = 2,
    LIST_STORE_U8    = 3,
    LIST_STORE_F32   = 4,
    LIST_STORE_I32   = 5,
} ListStore;

#define LIST_STG_ANY 0x0Fu

JAI_INLINE size_t jaiListStoreWidth(uint8_t stg) {
    switch ((ListStore)stg) {
    case LIST_STORE_I64: return sizeof(int64_t);
    case LIST_STORE_F64: return sizeof(double);
    case LIST_STORE_U8:  return 1;
    case LIST_STORE_F32:
    case LIST_STORE_I32: return 4;
    case LIST_STORE_BOXED: break;
    }
    return sizeof(Value);
}

struct ObjList {
    Obj      obj;
    void    *items;
    int      count;
    int      capacity;
    uint32_t version;
    uint8_t  elemKind;
    uint8_t  stg;
    uint8_t  external;
};

Value jaiListGetWide(const ObjList *l, int i);
void  jaiListPutWide(ObjList *l, int i, Value v);

JAI_INLINE Value jaiListGet(const ObjList *l, int i) {
    switch ((ListStore)l->stg) {
    case LIST_STORE_I64: return INT_VAL(((const int64_t *)l->items)[i]);
    case LIST_STORE_F64: return FLOAT_VAL(((const double *)l->items)[i]);
    case LIST_STORE_U8:  return BOOL_VAL(((const uint8_t *)l->items)[i] != 0);
    case LIST_STORE_BOXED: break;
    default: return jaiListGetWide(l, i);
    }
    return ((const Value *)l->items)[i];
}

JAI_INLINE bool jaiListStoreAccepts(const ObjList *l, Value v) {
    switch ((ListStore)l->stg) {
    case LIST_STORE_I64: return IS_INT(v);
    case LIST_STORE_F64: return IS_FLOAT(v);
    case LIST_STORE_U8:  return IS_BOOL(v);
    case LIST_STORE_BOXED: break;
    default: return IS_INT(v) || (l->stg == LIST_STORE_F32 && IS_FLOAT(v));
    }
    return true;
}

JAI_INLINE void jaiListSetRaw(ObjList *l, int i, Value v) {
    switch ((ListStore)l->stg) {
    case LIST_STORE_I64: ((int64_t *)l->items)[i] = AS_INT(v);      return;
    case LIST_STORE_F64: ((double  *)l->items)[i] = jaiAsDouble(v); return;
    case LIST_STORE_U8:  ((uint8_t *)l->items)[i] = AS_BOOL(v);     return;
    case LIST_STORE_BOXED: break;
    default: jaiListPutWide(l, i, v); return;
    }
    ((Value *)l->items)[i] = v;
}

#define JAI_LIST_DEVICE_ITEMS(l) ((l)->obj.subFlag)
#define JAI_LIST_DEVICE_OWNED(l) ((l)->obj.subFlag2)
extern void (*jaiListDeviceRelease)(ObjList *list);
extern bool jaiWideListsSeen;
Value   *jaiListBox(ObjList *list);
void     jaiListPutSlow(ObjList *list, int i, Value v);
bool     jaiListRefuseFixedSlow(void);
void     jaiListScratchFree(void);
void     jaiListSpecialise(ObjList *list, uint8_t elemKind);
bool     jaiListUnboxOn(void);

JAI_INLINE void jaiListPut(ObjList *l, int i, Value v) {
    switch ((ListStore)l->stg) {
    case LIST_STORE_I64: if (!IS_INT(v))    break; goto raw;
    case LIST_STORE_F64: if (!IS_FLOAT(v))  break; goto raw;
    case LIST_STORE_U8:  if (!IS_BOOL(v))   break; goto raw;
    case LIST_STORE_BOXED: ((Value *)l->items)[i] = v; return;
    default: jaiListPutWide(l, i, v); return;
    }
    jaiListPutSlow(l, i, v);
    return;
raw:
    jaiListSetRaw(l, i, v);
}

JAI_INLINE bool jaiListRefuseFixed(const ObjList *l) {
    return JAI_UNLIKELY(l->external) && jaiListRefuseFixedSlow();
}

JAI_INLINE void jaiListStore(ObjList *l, int i, Value v) {
    if (JAI_UNLIKELY(jaiGCAnyMarking()) && l->stg == LIST_STORE_BOXED)
        jaiGCBarrierSlow(((Value *)l->items)[i]);
    jaiListPut(l, i, v);
}

ObjList *jaiListNew(int initialCapacity);
ObjList *jaiListNewStored(int capacity, uint8_t stg);
uint8_t  jaiListStoreOf(const Value *vals, int n);
void     jaiListPush(ObjList *list, Value v);
Value    jaiListPop(ObjList *list);
void     jaiListInsert(ObjList *list, int index, Value v);
Value    jaiListRemove(ObjList *list, int index);
void     jaiListReserve(ObjList *list, int capacity);
bool     jaiListReserveExact(ObjList *list, int count);
void     jaiListTouch(ObjList *list);
ObjList *jaiListSlice(ObjList *list, int64_t start, int64_t stop, int64_t step);
ObjList *jaiListConcat(ObjList *a, ObjList *b);
bool     jaiNormalizeIndex(int64_t raw, int length, int *out);

struct ObjTuple {
    Obj      obj;
    uint32_t count;
    uint64_t hash;
    Value    items[];
};

ObjTuple *jaiTupleNew(const Value *items, int count);

struct ObjDict {
    Obj      obj;
    JaiTable table;
    uint8_t  keyKind;
    uint8_t  valKind;
};

struct ObjSet {
    Obj      obj;
    JaiTable table;
};

ObjDict *jaiDictNew(void);
bool     jaiDictGet(ObjDict *d, Value key, Value *out);
bool     jaiDictSet(ObjDict *d, Value key, Value value);
bool     jaiDictDelete(ObjDict *d, Value key);
ObjList *jaiDictKeys(ObjDict *d);
ObjList *jaiDictValues(ObjDict *d);
ObjList *jaiDictItems(ObjDict *d);

ObjSet  *jaiSetNew(void);
bool     jaiSetAdd(ObjSet *s, Value v);
bool     jaiSetHas(ObjSet *s, Value v);
bool     jaiSetDelete(ObjSet *s, Value v);

struct ObjRange {
    Obj     obj;
    int64_t start, stop, step;
    bool    inclusive;
};

ObjRange *jaiRangeNew(int64_t start, int64_t stop, int64_t step, bool inclusive);
int64_t   jaiRangeLength(ObjRange *r);

typedef enum {
    FN_VARIADIC  = 1 << 0,
    FN_KWREST    = 1 << 1,
    FN_METHOD    = 1 << 2,
    FN_STATIC    = 1 << 3,
    FN_GENERATOR = 1 << 4,
    FN_ASYNC     = 1 << 5,
    FN_GETTER    = 1 << 6,
    FN_SETTER    = 1 << 7,
    FN_INIT      = 1 << 8,
    FN_TRACE       = 1 << 9,
    FN_GPU_KERNEL  = 1 << 10,
} FunctionFlags;

typedef struct {
    uint32_t start;
    uint32_t end;
    uint32_t handler;
    uint32_t typeConst;
} ExceptionEntry;

#define JAI_OSR_MAX 32
#define JAI_OSR_GIVE_UP 8

#define JAI_OSR_SHAPES 16

#define JAI_OSR_SLOTS 64

typedef struct {
    uint8_t  *code;
    uint32_t  top;
    uint8_t   slots;
    uint8_t   iterKind;
    uint8_t   kinds[JAI_OSR_SLOTS];
    uint8_t   iterStg;

    uint8_t   shapeSlot[JAI_OSR_SHAPES];
    uint32_t  shapeId[JAI_OSR_SHAPES];
    uint8_t   shapeCount;
    uint8_t   declines;
    bool      deadKnown;
    uint64_t  deadAtTop;
} JaiOsrForm;

struct ObjFunction {
    Obj         obj;
    ObjString  *name;
    ObjString  *qualifiedName;
    uint8_t     arity;
    uint8_t     defaultCount;
    uint32_t    flags;
    uint16_t    maxSlots;
    uint16_t    upvalueCount;
    Chunk       chunk;
    ObjString **paramNames;
    uint16_t    paramCount;
    ExceptionEntry *exceptions;
    uint16_t    exceptionCount;
    uint16_t    entryCount;
    uint8_t     obsReturnKind;
    uint32_t    obsReturnShape;
    void       *jitCode;
    uint8_t     jitKind;
    uint8_t    *jitFunc;
    uint32_t    jitFuncModuleVersion;
    uint32_t    jitOsrModuleVersion;
    uint32_t    jitBuiltinsVersion;
    uint8_t     jitParamKind[16];
    uint32_t    jitParamShape[16];
    uint64_t    interpCount;
    uint8_t     jitReturnKind;
    bool        jitReturnKnown;
    uint32_t    jitReturnShape;
    uint8_t     jitArgBase;
    uint8_t     jitArgCount;
    bool        jitFuncNoWrite;
    struct ObjFunction *jitBlockedOn;
    uint8_t     jitRecompiles;
    uint8_t     jitColdRetries;
    JaiOsrForm *osrForms;
    uint8_t     osrCount;
    uint16_t    osrAttempts;
    uint32_t    osrMissTop[JAI_OSR_MAX];
    uint8_t     osrMissAttempts[JAI_OSR_MAX];
    uint8_t     osrMissCount;
    uint8_t     jitAttempts;
    bool        osrRefused;
    bool        osrHot;
    bool        jitRefused;
    uint16_t    tickCount;
    void       *jitLoop;
    uint32_t    jitLoopExit;
    uint32_t    jitLoopTop;
    int64_t     jitLoopLimit;
    uint8_t     jitLoopKind;
    uint32_t   *defaultOffsets;
    ObjModule  *module;
    ObjClass   *owner;
};

ObjFunction *jaiFunctionNew(void);

bool jaiFunctionIsDeferThunk(const ObjFunction *fn);

struct ObjUpvalue {
    Obj         obj;
    Value      *location;
    Value       closed;
    ObjUpvalue *next;
};

ObjUpvalue *jaiUpvalueNew(Value *slot);
ObjUpvalue *jaiUpvalueClosed(Value v);

struct ObjClosure {
    Obj          obj;
    ObjFunction *fn;
    ObjUpvalue **upvalues;
    int          upvalueCount;
};

ObjClosure *jaiClosureNew(ObjFunction *fn);

typedef bool (*JaiNativeFn)(int argc, Value *args, Value *out);

struct ObjNative {
    Obj          obj;
    JaiNativeFn  fn;
    ObjString   *name;
    int8_t       minArity;
    int8_t       maxArity;
    const char *const *paramNames;
};

ObjNative *jaiNativeNew(JaiNativeFn fn, const char *name, int minArity, int maxArity,
                        const char *const *paramNames);

struct ObjBound {
    Obj    obj;
    Value  receiver;
    Value  method;
};

ObjBound *jaiBoundNew(Value receiver, Value method);

typedef enum { VIS_PRIVATE = 0, VIS_PROTECTED = 1, VIS_PUBLIC = 2 } Visibility;

typedef enum {
    FIELD_KIND_ANY      = 0,
    FIELD_KIND_INT      = 1,
    FIELD_KIND_FLOAT    = 2,
    FIELD_KIND_BOOL     = 3,
    FIELD_KIND_STR      = 4,
    FIELD_KIND_LIST     = 5,
    FIELD_KIND_DICT     = 6,
    FIELD_KIND_INSTANCE = 7,
    FIELD_KIND_DECLARED = 8,
} FieldKind;

const char *jaiFieldKindName(uint32_t kind);
bool jaiKindAccepts(uint32_t kind, Value v);
bool jaiCheckKind(uint32_t kind, Value v, const char *what);

typedef struct {
    ObjString *name;
    uint16_t   slot;
    Visibility visibility;
    bool       isStatic;
    bool       isLet;
    uint32_t   typeId;
} FieldInfo;

typedef struct {
    ObjString      *name;
    Visibility      visibility;
    uint32_t        flags;
    const ObjClass *owner;
} MethodInfo;

struct ObjClass {
    Obj         obj;
    ObjString  *name;
    ObjString  *qualifiedName;
    ObjClass   *superclass;
    uint32_t    shapeId;
    uint32_t    tierKey;
    FieldInfo  *fields;
    uint16_t    fieldCount;
    JaiTable    methods;
    JaiTable    statics;
    JaiTable    getters;
    JaiTable    setters;
    JaiTable    restricted;
    ObjTrait  **traits;
    uint16_t    traitCount;
    Value       initializer;
    bool        isAbstract;
    uint32_t    sharedSize;
    Value       dunderStr, dunderRepr, dunderEq, dunderLt, dunderHash;
    Value       dunderAdd, dunderSub, dunderMul, dunderDiv, dunderMod, dunderPow;
    Value       dunderNeg, dunderLen, dunderGetItem, dunderSetItem;
    Value       dunderContains, dunderIter, dunderNext, dunderCall;
    ObjModule  *module;
};

ObjClass *jaiClassNew(ObjString *name, ObjClass *superclass);
void      jaiClassInherit(ObjClass *sub, ObjClass *super);
void      jaiClassAddMethod(ObjClass *c, ObjString *name, Value method,
                            Visibility vis, uint32_t flags);
bool      jaiClassRestrictedMethod(ObjClass *c, ObjString *name, MethodInfo *out);
int       jaiClassFieldSlot(ObjClass *c, ObjString *name);
const FieldInfo *jaiClassFieldInfo(ObjClass *c, ObjString *name);
bool      jaiClassIsSubclassOf(const ObjClass *sub, const ObjClass *super);
bool      jaiClassImplements(const ObjClass *c, const ObjTrait *t);
void      jaiClassRefreshDunders(ObjClass *c);

struct ObjTrait {
    Obj        obj;
    ObjString *name;
    JaiTable   required;
    JaiTable   defaults;
    ObjTrait **supers;
    uint16_t   superCount;
};

ObjTrait *jaiTraitNew(ObjString *name);

struct ObjInstance {
    Obj       obj;
    ObjClass *klass;
    uint16_t  fieldCount;
    Value     fields[];
};

ObjInstance *jaiInstanceNew(ObjClass *klass);

typedef struct {
    ObjString  *name;
    uint8_t     arity;
    ObjString **fieldNames;
    ObjEnumVal *unit;
    ObjEnumCtor *ctor;
} EnumVariant;

struct ObjEnum {
    Obj          obj;
    ObjString   *name;
    EnumVariant *variants;
    uint16_t     variantCount;
    JaiTable     methods;
    uint32_t     shapeId;
    ObjModule   *module;
};

struct ObjEnumVal {
    Obj      obj;
    ObjEnum *type;
    uint16_t tag;
    uint8_t  count;
    Value    payload[];
};

struct ObjEnumCtor {
    Obj      obj;
    ObjEnum *type;
    uint16_t tag;
};

ObjEnum     *jaiEnumNew(ObjString *name);
uint32_t     jaiFreshShapeId(void);
ObjEnumVal  *jaiEnumValNew(ObjEnum *e, uint16_t tag, const Value *payload, int count);
ObjEnumCtor *jaiEnumCtorNew(ObjEnum *e, uint16_t tag);

typedef enum {
    MOD_UNLOADED, MOD_LOADING, MOD_LOADED, MOD_FAILED
} ModuleState;

struct ObjModule {
    Obj          obj;
    ObjString   *name;
    ObjString   *path;
    JaiTable     globals;
    JaiTable     exports;
    uint32_t     version;
    ModuleState  state;
    ObjClosure  *body;
    int          sourceFileId;
};

ObjModule *jaiModuleNew(ObjString *name, ObjString *path);
bool       jaiModuleGet(ObjModule *m, ObjString *name, Value *out);
void       jaiModuleSet(ObjModule *m, ObjString *name, Value v);
bool       jaiModuleIsExported(ObjModule *m, ObjString *name);

typedef enum {
    ITER_LIST, ITER_TUPLE, ITER_STRING, ITER_BYTES, ITER_DICT_KEYS,
    ITER_DICT_ITEMS, ITER_SET, ITER_RANGE, ITER_USER, ITER_TRAIT,
    ITER_GENERATOR, ITER_LIST_ENUM
} IterKind;

struct ObjIter {
    Obj      obj;
    IterKind kind;
    Value    source;
    int64_t  index;
    int64_t  limit;
    uint32_t version;
};

ObjIter *jaiIterNew(IterKind kind, Value source);
ObjIter *jaiIterNewListEnum(ObjList *src);
bool     jaiIterNext(ObjIter *it, Value *out);
bool     jaiGetIter(Value v, Value *out);

struct ObjFile {
    Obj        obj;
    FILE      *handle;
    ObjString *path;
    bool       readable, writable, binary, closed;
};

ObjFile *jaiFileNew(FILE *handle, ObjString *path, const char *mode);

typedef enum {
    JAI_SHARED_CHANNEL,
    JAI_SHARED_BUFFER,
    JAI_SHARED_ATOMIC,
    JAI_SHARED_MUTEX,
    JAI_SHARED_COND,
    JAI_SHARED_ISOLATE,
} JaiSharedKind;

typedef struct JaiShared {
    _Atomic int64_t refs;
    uint32_t        kind;
    void          (*destroy)(struct JaiShared *);
} JaiShared;

struct ObjShared {
    Obj        obj;
    JaiShared *ref;
};

static inline void jaiSharedRetain(JaiShared *s) {
    atomic_fetch_add_explicit(&s->refs, 1, memory_order_relaxed);
}

static inline void jaiSharedRelease(JaiShared *s) {
    if (atomic_fetch_sub_explicit(&s->refs, 1, memory_order_acq_rel) == 1)
        s->destroy(s);
}

#define JAI_SHARED_WEIGHT 4096u

typedef struct JaiSharedBuffer {
    JaiShared base;
    size_t    size;
    size_t    mapped;
    uint8_t  *data;
} JaiSharedBuffer;

ObjShared       *jaiSharedNew(JaiShared *ref);
JaiSharedBuffer *jaiSharedBufferNew(size_t nbytes);
JaiSharedBuffer *jaiSharedBufferAdopt(void *data, size_t size, size_t mapped);
JaiSharedBuffer *jaiSharedBufferAt(const void *p);
int64_t          jaiSharedBufferLive(void);
ObjList         *jaiListNewView(JaiSharedBuffer *b, uint8_t stg, size_t offset, int count);
void             jaiListViewRelease(ObjList *list);
bool             jaiSharedClassBind(ObjClass *klass, ObjList *specs, ObjClass *atomicClass);
Value            jaiSharedInstanceHandle(ObjInstance *inst);
bool             jaiSharedFieldGet(ObjInstance *inst, Value accessor, Value *out);
bool             jaiSharedFieldSet(ObjInstance *inst, Value accessor, Value v);

#define JAI_SHARED_ACCESSOR(v) (IS_INT(v) || IS_TUPLE(v))
const char *jaiSharedKindName(uint32_t kind);

Obj  *jaiAllocateObject(size_t size, ObjType type);
Obj  *jaiAllocateObjectRaw(size_t size, ObjType type);
#define JAI_ALLOCATE_OBJ(type, objType)                                        \
    ((type *)jaiAllocateObject(sizeof(type), objType))

void  jaiFreeObject(Obj *obj);
const char *jaiObjTypeName(ObjType t);

JAI_INLINE size_t jaiObjSoleBlock(const Obj *obj) {
    switch (obj->type) {
    case OBJ_STRING: {
        const ObjString *s = (const ObjString *)obj;
        return s->owner != NULL ? sizeof(ObjString) : JAI_STRING_ALLOC(s->length);
    }
    case OBJ_STRBUF:
        return sizeof(ObjStrBuf) + ((const ObjStrBuf *)obj)->capacity + 1;
    case OBJ_BYTES:
        return sizeof(ObjBytes) + ((const ObjBytes *)obj)->length;
    case OBJ_TUPLE:
        return sizeof(ObjTuple) +
               sizeof(Value) * (size_t)((const ObjTuple *)obj)->count;
    case OBJ_INSTANCE:
        return sizeof(ObjInstance) +
               sizeof(Value) * (size_t)((const ObjInstance *)obj)->fieldCount;
    case OBJ_ENUM_VAL:
        return sizeof(ObjEnumVal) +
               sizeof(Value) * (size_t)((const ObjEnumVal *)obj)->count;
    case OBJ_RANGE:     return sizeof(ObjRange);
    case OBJ_UPVALUE:   return sizeof(ObjUpvalue);
    case OBJ_NATIVE:    return sizeof(ObjNative);
    case OBJ_BOUND:     return sizeof(ObjBound);
    case OBJ_ITER:      return sizeof(ObjIter);
    case OBJ_ENUM_CTOR: return sizeof(ObjEnumCtor);

    case OBJ_LIST:
    case OBJ_DICT:
    case OBJ_SET:
    case OBJ_FUNCTION:
    case OBJ_CLOSURE:
    case OBJ_CLASS:
    case OBJ_TRAIT:
    case OBJ_MODULE:
    case OBJ_ENUM:
    case OBJ_FILE:
    case OBJ_SHARED:
    case OBJ_TYPE_COUNT:
        return 0;
    }
    return 0;
}

#ifdef JAI_ALLOC_CENSUS
void jaiAllocPrintCensus(FILE *out);
#endif

JAI_INLINE uint64_t jaiValueHashFast(Value v, bool *ok) {
    if (IS_STRING(v)) {
        *ok = true;
        return jaiStringHash(AS_STRING(v));
    }
    return jaiValueHash(v, ok);
}

#endif
