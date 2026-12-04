// jit_runtime.c: the C helpers compiled code calls back into, and the state it
// shares with the collector and the deopt path.
#include "vm/jit/jit.h"

#include "vm/jit/jit_field_read.h"
#include "vm/gc.h"
#include "vm/table_inline.h"
#include "vm/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <string.h>
#include "vm/jit/jit_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))


bool gJitRawRoots = true;
__attribute__((constructor)) static void jitRawRootsInit(void) {
    const char *v = getenv("JAITHON_JIT_RAW_ROOTS");
    gJitRawRoots = !(v != NULL && v[0] == '0');
}

static _Thread_local ObjDict *gDictExemplar;

ObjDict *jitDictExemplar(void) {
    if (gDictExemplar == NULL) gDictExemplar = jaiDictNew();
    return gDictExemplar;
}


void jaiJitExemplarsReset(void) {
    gDictExemplar = NULL;
    gJitIterSpare = NULL;
}

bool jitFieldDict(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_FIELD_DICT");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

bool jitIterSoft(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_ITER_SOFT");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

bool jitIterEmptySkip(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_ITER_EMPTY_SKIP");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

bool jitPairInstance(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_PAIR_INST");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

bool jitOsrSelfGlobal(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_OSR_SELF_GLOBAL");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}
void jaiJitMarkFrames(void) {
    for (JitCallDesc *f = gJitFrames; f != NULL; f = f->link) {
        if (gJitRawRoots) {
            Obj **raw = jitRawRootArray(f);
            for (int64_t i = 0; i < f->nroots; i++) jaiGCMark(raw[i]);
        } else {
            for (int64_t i = 0; i < f->nroots; i++) jaiGCMarkValue(f->roots[i]);
        }
    }
    if (gDictExemplar != NULL) jaiGCMarkObject((Obj *)gDictExemplar);
    if (gJitIterSpare != NULL) jaiGCMarkValue(OBJ_VAL((Obj *)gJitIterSpare));
}

bool jitIterRecycle(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_ITER_RECYCLE");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

void jitThrowOverflow(int64_t which) {
    static const char *ops[3]  = { "+",  "-",  "*"  };
    static const char *wrap[3] = { "+%", "-%", "*%" };
    int i = (which >= 0 && which < 3) ? (int)which : 0;
    (void)jaiThrow(vm.cOverflowError,
                   "integer overflow in '%s'; use '%s' to wrap", ops[i], wrap[i]);
}

_Thread_local JitDeoptRecord gDeopt;

static bool jitReconTrace(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAI_JIT_RECON");
        cached = (v != NULL && v[0] != '\0') ? 1 : 0;
    }
    return cached != 0;
}

bool jaiJitApplyDeopt(ObjClosure *closure, Value *slotBase) {
    ObjFunction *fn = closure->fn;
    if (gDeopt.ip < 0 || gDeopt.ip >= fn->chunk.count) return false;

    for (int64_t i = 0; i < gDeopt.nlocals; i++) {
        if (i < 64 && (((uint64_t)gDeopt.skipLocals >> i) & 1u) != 0) continue;
        slotBase[gDeopt.base + i] = gDeopt.locals[i];
    }
    for (int64_t i = 0; i < gDeopt.nstack; i++) {
        *vm.stackTop++ = gDeopt.stack[i];
    }
    CallFrame *frame = &vm.frames[vm.frameCount - 1];
    frame->ip = fn->chunk.code + gDeopt.ip;
    if ((JAI_UNLIKELY(jitLoopInlineNoteDeopt(fn, gDeopt.ip)) ||
         JAI_UNLIKELY(jitRepinNoteDeopt(fn, gDeopt.ip))) &&
        fn->jitFunc != NULL) {
        fn->jitFunc = NULL;
        jaiGCBarrierRef(fn->jitBlockedOn);
        fn->jitBlockedOn = NULL;
    }
    if (jitReconTrace()) {
        fprintf(stderr, "[deopt] %s ip=%lld base=%lld nlocals=%lld nstack=%lld\n",
                jitFnLabel(fn), (long long)gDeopt.ip,
                (long long)gDeopt.base, (long long)gDeopt.nlocals,
                (long long)gDeopt.nstack);
    }
    return true;
}

int64_t jaiJitTakeThrowIp(void) {
    int64_t ip = gJitThrowIp;
    gJitThrowIp = -1;
    return ip;
}

int jitInvokeMethod(JitCallDesc *d) {
    jitRootsIn(d);
    bool ok = jaiCallMethodWithReceiver(d->callee, d->args, (int)d->argc,
                                        &d->result);
    jitRootsOut(d);
    return ok ? 0 : 1;
}

int jitInvokeByName(JitCallDesc *d) {
    jitRootsIn(d);
    bool ok = jaiInvokeMethodByName(AS_STRING(d->callee), d->args,
                                    (int)d->argc, &d->result);
    jitRootsOut(d);
    return ok ? 0 : 1;
}

int jitInvokeByNameLearn(JitCallDesc *d) {
    Value receiver = d->args[0];
    jitRootsIn(d);
    bool ok = jaiInvokeMethodByName(AS_STRING(d->callee), d->args,
                                    (int)d->argc, &d->result);
    jitRootsOut(d);
    if (!ok) return 1;
    jaiInvokeCacheLearn((InlineCache *)(uintptr_t)d->aux, receiver,
                        AS_STRING(d->callee));
    return 0;
}

int jitInvokeNative(JitCallDesc *d) {
    jitRootsIn(d);
    bool ok = jaiInvokeNativeWithReceiver(d->callee, d->args, (int)d->argc,
                                          &d->result);
    jitRootsOut(d);
    return ok ? 0 : 1;
}

int jitBuildList(JitCallDesc *d) {
    jitRootsIn(d);
    ObjList *list = jaiListNewStored((int)d->argc,
                                     jaiListStoreOf(d->args, (int)d->argc));
    for (int64_t i = 0; i < d->argc; i++) jaiListPut(list, (int)i, d->args[i]);
    list->count = (int)d->argc;
    d->result = OBJ_VAL(list);
    jitRootsOut(d);
    return 0;
}

int jitContains(JitCallDesc *d) {
    bool contains = false;
    jitRootsIn(d);
    bool ok = jaiContainsOp(d->args[1], d->args[0], &contains);
    jitRootsOut(d);
    if (!ok) return 1;
    d->result = BOOL_VAL(contains);
    return 0;
}

int jitNotContains(JitCallDesc *d) {
    if (jitContains(d) != 0) return 1;
    d->result = BOOL_VAL(!AS_BOOL(d->result));
    return 0;
}

int jitBuildDict(JitCallDesc *d) {
    jitRootsIn(d);
    ObjDict *dict = jaiDictNew();
    jaiGCPushRoot(OBJ_VAL(dict));
    for (int64_t i = 0; i + 1 < d->argc; i += 2) {
        (void)jaiDictSet(dict, d->args[i], d->args[i + 1]);
        if (vm.hasException) {
            jaiGCPopRoot();
            jitRootsOut(d);
            return 1;
        }
    }
    jaiGCPopRoot();
    jitRootsOut(d);
    d->result = OBJ_VAL(dict);
    return 0;
}

int jitBuildSet(JitCallDesc *d) {
    jitRootsIn(d);
    ObjSet *set = jaiSetNew();
    jaiGCPushRoot(OBJ_VAL(set));
    for (int64_t i = 0; i < d->argc; i++) {
        (void)jaiSetAdd(set, d->args[i]);
        if (vm.hasException) {
            jaiGCPopRoot();
            jitRootsOut(d);
            return 1;
        }
    }
    jaiGCPopRoot();
    jitRootsOut(d);
    d->result = OBJ_VAL(set);
    return 0;
}

int jitBuildTuple(JitCallDesc *d) {
    jitRootsIn(d);
    ObjTuple *tuple = jaiTupleNew(d->args, (int)d->argc);
    jitRootsOut(d);
    d->result = OBJ_VAL(tuple);
    return 0;
}

int jitValuesEqual(JitCallDesc *d) {
    jitRootsIn(d);
    bool equal = jaiValuesEqual(d->args[0], d->args[1]);
    jitRootsOut(d);
    if (vm.hasException) return 1;
    d->result = BOOL_VAL(equal);
    return 0;
}

int jitCompareOrder(JitCallDesc *d) {
    static const char *symbols[] = { "<", "<=", ">", ">=" };
    jitRootsIn(d);
    int cmp = 0;
    bool ok = jaiValueCompare(d->args[0], d->args[1], &cmp);
    jitRootsOut(d);
    if (vm.hasException) return 1;
    OpCode op = (OpCode)d->aux;
    if (!ok) {
        unsigned at = op == OP_LT ? 0u : op == OP_LE ? 1u : op == OP_GT ? 2u : 3u;
        bool nan = IS_FLOAT(d->args[0]) && IS_FLOAT(d->args[1]);
        (void)jaiThrow(vm.cTypeError,
                       "'%s' is not supported between '%s' and '%s'%s",
                       symbols[at], jaiTypeNameStatic(d->args[0]),
                       jaiTypeNameStatic(d->args[1]),
                       nan ? " (one is NaN: test with is_nan, or mark the function @ieee)" : "");
        return 1;
    }
    d->result = BOOL_VAL(op == OP_LT ? cmp < 0
                       : op == OP_LE ? cmp <= 0
                       : op == OP_GT ? cmp > 0
                                     : cmp >= 0);
    return 0;
}

bool jitObjEquality(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("JAITHON_JIT_OBJ_EQ");
        cached = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

int jitStringConcat(JitCallDesc *d) {
    jitRootsIn(d);
    ObjString *s = jaiStringConcat(AS_STRING(d->args[0]), AS_STRING(d->args[1]));
    jitRootsOut(d);
    if (s == NULL) return 1;
    d->result = OBJ_VAL(s);
    return 0;
}

int jitMakeRangeIter(JitCallDesc *d) {
    jitRootsIn(d);
    ObjRange *r = jaiRangeNew(AS_INT(d->args[0]), AS_INT(d->args[1]), 1,
                              AS_INT(d->args[2]) != 0);
    jaiGCPushRoot(OBJ_VAL(r));
    ObjIter *it = jaiIterNew(ITER_RANGE, OBJ_VAL(r));
    jaiGCPopRoot();
    d->result = OBJ_VAL(it);
    jitRootsOut(d);
    return 0;
}

int jitMakeIter(JitCallDesc *d) {
    jitRootsIn(d);
    Value src = d->args[0];
    IterKind k;
    if (IS_LIST(src)) {
        k = ITER_LIST;
    } else if (IS_STRING(src)) {
        k = ITER_STRING;
    } else {
        jitRootsOut(d);
        (void)jaiThrow(vm.cTypeError, "'%s' is not iterable",
                       jaiTypeNameStatic(src));
        return 1;
    }
    ObjIter *it = NULL;
    if (k == ITER_LIST && gJitIterSpare != NULL) {
        ObjList *list = AS_LIST(src);
        it = gJitIterSpare;
        gJitIterSpare = NULL;
        it->kind    = ITER_LIST;
        jaiGCBarrier(it->source);
        it->source  = src;
        it->index   = 0;
        it->limit   = list->count;
        it->version = list->version;
    } else {
        it = jaiIterNew(k, src);
    }
    d->result = OBJ_VAL(it);
    jitRootsOut(d);
    return 0;
}

int jitMakeItemsIter(JitCallDesc *d) {
    jitRootsIn(d);
    Value src = d->args[0];
    ObjIter *it = IS_DICT(src) ? jaiIterNew(ITER_DICT_ITEMS, src) : NULL;
    if (it != NULL) d->result = OBJ_VAL(it);
    jitRootsOut(d);
    return it != NULL ? 0 : 1;
}

int jitMakeDictKeysIter(JitCallDesc *d) {
    jitRootsIn(d);
    Value src = d->args[0];
    ObjIter *it = IS_DICT(src) ? jaiIterNew(ITER_DICT_KEYS, src) : NULL;
    if (it != NULL) d->result = OBJ_VAL(it);
    jitRootsOut(d);
    return it != NULL ? 0 : 1;
}

int jitMakeEnumIter(JitCallDesc *d) {
    jitRootsIn(d);
    Value src = d->args[0];
    if (!IS_LIST(src)) {
        jitRootsOut(d);
        (void)jaiThrow(vm.cTypeError, "'%s' object has no method 'enumerate'",
                       jaiTypeNameStatic(src));
        return 1;
    }
    ObjIter *it = jaiIterNewListEnum(AS_LIST(src));
    d->result = OBJ_VAL(it);
    jitRootsOut(d);
    return 0;
}

int jitFormat(JitCallDesc *d) {
    jitRootsIn(d);
    ObjString *formatted = jaiValueFormat(d->args, (int)d->argc);
    jitRootsOut(d);
    if (formatted == NULL) return 1;
    d->result = OBJ_VAL(formatted);
    return 0;
}

bool jitListShapeable(Value v) {
    if (!IS_LIST(v)) return false;
    ObjList *l = AS_LIST(v);
    return l->capacity <= JAI_LIST_SHAPE_AT &&
           l->stg == LIST_STORE_BOXED && l->elemKind == FIELD_KIND_ANY &&
           jaiListShapeGrownOn();
}

int jitListGrow(ObjList *list, uint64_t tag, int64_t payload,
                int64_t mayShape) {
    Value pending;
    pending.type = (ValueType)tag;
    pending.as.integer = payload;
    if (jaiListRefuseFixed(list)) return 1;
    if (mayShape != 0 && jaiListShapeOnGrow(list, pending)) return 0;
    if (JAI_LIST_DEVICE_ITEMS(list)) {
        (void)jaiThrow(vm.cValueError, "fixed-size GPU array");
        return 1;
    }
    jaiGCPushRoot(OBJ_VAL(list));
    jaiGCPushRoot(pending);
    if (list->capacity > INT32_MAX / 2) {
        jaiGCPopRoots(2);
        (void)jaiThrow(vm.cRuntimeError,
                       "list cannot grow beyond %d items", INT32_MAX);
        return 1;
    }
    jaiListReserve(list, JAI_GROW_CAP(list->capacity));
    jaiGCPopRoots(2);
    return 0;
}

static JAI_NOINLINE ObjInstance *jitInstanceAllocSlow(ObjClass *cls);

JAI_INLINE ObjInstance *instanceAllocFast(ObjClass *cls, bool zero) {
    const unsigned count = cls->fieldCount;
    const unsigned c = 2u + count;
    if (JAI_LIKELY(c <= JAI_SMALL_CLASSES)) {
        JaiPageCursor *pc = &jaiPageCursor[c];
        uint64_t m = pc->freeMask;
        if (JAI_LIKELY(m != 0)) {
            pc->freeMask = m & (m - 1);
            uint64_t *w = (uint64_t *)(void *)(pc->wordBase +
                                               ((size_t)__builtin_ctzll(m) << 4));
            _Static_assert(offsetof(Obj, type) == 0 && offsetof(Obj, isMarked) == 4 &&
                           offsetof(Obj, subFlag) == 5 && offsetof(Obj, subFlag2) == 6 &&
                           offsetof(Obj, next) == 8,
                           "the header is written as two words");
            _Static_assert(offsetof(ObjInstance, klass) == 16 &&
                           offsetof(ObjInstance, fieldCount) == 24 &&
                           offsetof(ObjInstance, fields) == 32,
                           "an instance is written as words");
            _Static_assert(VAL_NULL == 0, "NULL_VAL is all zero bits");
            w[0] = (uint64_t)OBJ_INSTANCE | pc->epochHi;
            w[1] = 0;
            w[2] = (uint64_t)(uintptr_t)cls;
            w[3] = count;
            if (zero) {
                uint64_t *f = w + 4;
                for (unsigned i = 0; i < count; i++) {
                    __asm__("" : "+r"(f));
                    f[0] = 0;
                    f[1] = 0;
                    f += 2;
                }
            }
            return (ObjInstance *)(void *)w;
        }
    }
    return jitInstanceAllocSlow(cls);
}

__attribute__((used, noinline)) void jitGCShadeSlot(const Value *slot) {
    jaiGCBarrierSlow(*slot);
}

#if defined(__APPLE__)
#define JIT_ASM_SYM(name) "_" #name
#else
#define JIT_ASM_SYM(name) #name
#endif

__attribute__((naked)) void jitGCBarrierStub(void) {
    __asm__ volatile(
        "sub sp, sp, #672\n"
        "stp x1, x2, [sp, #0]\n"
        "stp x3, x4, [sp, #16]\n"
        "stp x5, x6, [sp, #32]\n"
        "stp x7, x8, [sp, #48]\n"
        "stp x9, x10, [sp, #64]\n"
        "stp x11, x12, [sp, #80]\n"
        "stp x13, x14, [sp, #96]\n"
        "stp x15, x16, [sp, #112]\n"
        "stp x17, x30, [sp, #128]\n"
        "mrs x16, nzcv\n"
        "str x16, [sp, #144]\n"
        "stp q0, q1, [sp, #160]\n"
        "stp q2, q3, [sp, #192]\n"
        "stp q4, q5, [sp, #224]\n"
        "stp q6, q7, [sp, #256]\n"
        "stp q8, q9, [sp, #288]\n"
        "stp q10, q11, [sp, #320]\n"
        "stp q12, q13, [sp, #352]\n"
        "stp q14, q15, [sp, #384]\n"
        "stp q16, q17, [sp, #416]\n"
        "stp q18, q19, [sp, #448]\n"
        "stp q20, q21, [sp, #480]\n"
        "stp q22, q23, [sp, #512]\n"
        "stp q24, q25, [sp, #544]\n"
        "stp q26, q27, [sp, #576]\n"
        "stp q28, q29, [sp, #608]\n"
        "stp q30, q31, [sp, #640]\n"
        "bl " JIT_ASM_SYM(jitGCShadeSlot) "\n"
        "ldp q0, q1, [sp, #160]\n"
        "ldp q2, q3, [sp, #192]\n"
        "ldp q4, q5, [sp, #224]\n"
        "ldp q6, q7, [sp, #256]\n"
        "ldp q8, q9, [sp, #288]\n"
        "ldp q10, q11, [sp, #320]\n"
        "ldp q12, q13, [sp, #352]\n"
        "ldp q14, q15, [sp, #384]\n"
        "ldp q16, q17, [sp, #416]\n"
        "ldp q18, q19, [sp, #448]\n"
        "ldp q20, q21, [sp, #480]\n"
        "ldp q22, q23, [sp, #512]\n"
        "ldp q24, q25, [sp, #544]\n"
        "ldp q26, q27, [sp, #576]\n"
        "ldp q28, q29, [sp, #608]\n"
        "ldp q30, q31, [sp, #640]\n"
        "ldr x16, [sp, #144]\n"
        "msr nzcv, x16\n"
        "ldp x1, x2, [sp, #0]\n"
        "ldp x3, x4, [sp, #16]\n"
        "ldp x5, x6, [sp, #32]\n"
        "ldp x7, x8, [sp, #48]\n"
        "ldp x9, x10, [sp, #64]\n"
        "ldp x11, x12, [sp, #80]\n"
        "ldp x13, x14, [sp, #96]\n"
        "ldp x15, x16, [sp, #112]\n"
        "ldp x17, x30, [sp, #128]\n"
        "add sp, sp, #672\n"
        "ret\n");
}

ObjInstance *jitInstanceAlloc(ObjClass *cls) {
    return instanceAllocFast(cls, true);
}

ObjInstance *jitInstanceAllocBare(ObjClass *cls) {
    return instanceAllocFast(cls, false);
}

static JAI_NOINLINE ObjInstance *jitInstanceAllocSlow(ObjClass *cls) {
    if (JAI_UNLIKELY(jaiGCWanted())) return NULL;

    GCState *g = jaiGCActive;
    if (JAI_UNLIKELY(g == NULL || cls == NULL)) return NULL;

    const uint16_t count = cls->fieldCount;
    const size_t size = sizeof(ObjInstance) + sizeof(Value) * (size_t)count;
    if (JAI_UNLIKELY(!jaiSmallServes(size))) return NULL;

    const unsigned c = (unsigned)((size + (JAI_SMALL_GRAIN - 1u)) >> 4);
    ObjInstance *inst = NULL;
    if (JAI_LIKELY(jaiPageKind[OBJ_INSTANCE]))
        inst = (ObjInstance *)jaiPageNew(c);
    const bool paged = inst != NULL;
    if (!paged) inst = (ObjInstance *)jaiSmallNew(size);
    Obj *obj = (Obj *)inst;

    obj->type = OBJ_INSTANCE;
    obj->isMarked = jaiGCEpoch;
    obj->subFlag = false;
    obj->subFlag2 = false;

    inst->klass = cls;
    inst->fieldCount = count;
    for (uint16_t i = 0; i < count; ++i) inst->fields[i] = NULL_VAL;

    if (!paged) {
        obj->next = g->objects;
        g->objects = obj;
        vm.allocCount++;
    }

    return inst;
}

bool jitIterAllocOn(void) {
    return true;
}

static bool jitIterSpareOn(void) {
    return true;
}

ObjIter *jitIterAlloc(Obj *source) {
#ifdef JAI_ALLOC_CENSUS
    (void)source;
    return NULL;
#else
    if (JAI_UNLIKELY(source == NULL)) return NULL;
    ObjIter *spare = jitIterSpareOn() ? gJitIterSpare : NULL;
    if (spare == NULL) {
        if (JAI_UNLIKELY(jaiGCWanted())) return NULL;
        GCState *g = jaiGCActive;
        if (JAI_UNLIKELY(g == NULL)) return NULL;
        if (JAI_UNLIKELY(!jaiSmallServes(sizeof(ObjIter)))) return NULL;
    }

    IterKind kind;
    int64_t limit;
    uint32_t version = 0;
    if (source->type == OBJ_LIST) {
        kind = ITER_LIST;
        limit = ((ObjList *)source)->count;
        version = ((ObjList *)source)->version;
    } else if (source->type == OBJ_STRING) {
        kind = ITER_STRING;
        limit = (int64_t)((ObjString *)source)->length;
    } else {
        return NULL;
    }

    ObjIter *it;
    if (spare != NULL) {
        it = spare;
        gJitIterSpare = NULL;
    } else {
        it = (ObjIter *)jaiAllocateObject(sizeof(ObjIter), OBJ_ITER);
    }
    it->kind = kind;
    jaiGCBarrier(it->source);
    it->source = OBJ_VAL(source);
    it->index = 0;
    it->limit = limit;
    it->version = version;
    return it;
#endif
}

int jitNewInstance(JitCallDesc *d) {
    jitRootsIn(d);
    ObjInstance *inst = jaiInstanceNew((ObjClass *)(uintptr_t)AS_OBJ(d->callee));
    d->result = OBJ_VAL(inst);
    jitRootsOut(d);
    return 0;
}

int jitGetSlice(JitCallDesc *d) {
    jitRootsIn(d);
    uint8_t flags = (uint8_t)d->aux;
    bool hasStart = (flags & 1) != 0, hasStop = (flags & 2) != 0,
         hasStep = (flags & 4) != 0;
    int at = 1;
    Value startV = hasStart ? d->args[at++] : NULL_VAL;
    Value stopV  = hasStop  ? d->args[at++] : NULL_VAL;
    Value stepV  = hasStep  ? d->args[at++] : NULL_VAL;
    bool ok = jaiSliceGet(d->args[0], startV, stopV, stepV,
                          hasStart, hasStop, hasStep, &d->result);
    jitRootsOut(d);
    return ok ? 0 : 1;
}

int jitGetIndexDict(JitCallDesc *d) {
    jitRootsIn(d);
    bool ok = jaiIndexGet(d->args[0], d->args[1], &d->result);
    jitRootsOut(d);
    return ok ? 0 : 1;
}

int jitSetIndexDict(JitCallDesc *d) {
    jitRootsIn(d);
    (void)jaiDictSet(AS_DICT(d->args[0]), d->args[1], d->args[2]);
    jitRootsOut(d);
    return vm.hasException ? 1 : 0;
}

bool jitDictProbeOn(void) {
    return true;
}

ObjDict *jitDictProbe(void) {
    static _Thread_local ObjDict *probe;
    if (probe == NULL) {
        probe = jaiDictNew();
        jaiGCAddPermanentRoot(OBJ_VAL((Obj *)probe));
    }
    return probe;
}

bool jitDictLeaf(void) {
    return true;
}

JAI_INLINE int64_t dictGetAnswer(JaiEntry *e, Value *result, uint64_t defTag,
                                  int64_t defPayload) {
    if (e != NULL) {
        *result = e->value;
        return 0;
    }
    if (defTag == JIT_DICT_ABSENT_SLOW) return 1;
    Value v;
    v.type = (ValueType)defTag;
    v.as.integer = defPayload;
    *result = v;
    return 0;
}

static JAI_NOINLINE int64_t dictGetStrSlow(ObjDict *d, ObjString *key,
                                           Value *result, uint64_t defTag,
                                           int64_t defPayload) {
    JaiEntry *e = jaiTableFindStr(&d->table, key);
    if (JAI_UNLIKELY(e == JAI_TABLE_SLOW)) return 1;
    return dictGetAnswer(e, result, defTag, defPayload);
}

int64_t jitDictGetStr(ObjDict *d, ObjString *key, Value *result,
                      uint64_t defTag, int64_t defPayload) {
    JaiEntry *e = jaiTableFindStrQuick(&d->table, key);
    if (JAI_UNLIKELY(e == JAI_TABLE_SLOW)) {
        return dictGetStrSlow(d, key, result, defTag, defPayload);
    }
    return dictGetAnswer(e, result, defTag, defPayload);
}

static JAI_NOINLINE int64_t dictSetStrSlow(ObjDict *d, ObjString *key,
                                           uint64_t tag, int64_t payload) {
    Value v;
    v.type = (ValueType)tag;
    v.as.integer = payload;
    if (JAI_UNLIKELY(d->keyKind != FIELD_KIND_ANY ||
                     d->valKind != FIELD_KIND_ANY) &&
        (!jaiKindAccepts(d->keyKind, OBJ_VAL(key)) ||
         !jaiKindAccepts(d->valKind, v))) {
        return 1;
    }
    JaiEntry *e = jaiTableFindStr(&d->table, key);
    if (JAI_UNLIKELY(e == JAI_TABLE_SLOW)) return 1;
    if (e != NULL) {
        jaiGCBarrier(e->value);
        e->value = v;
        ++d->table.version;
        return 0;
    }
    (void)jaiTableSetHashed(&d->table, OBJ_VAL(key), jaiStringHash(key), v);
    return 0;
}

int64_t jitDictSetStr(ObjDict *d, ObjString *key, uint64_t tag,
                      int64_t payload) {
    if (JAI_LIKELY(d->keyKind == FIELD_KIND_ANY &&
                   d->valKind == FIELD_KIND_ANY)) {
        JaiEntry *e = jaiTableFindStrQuick(&d->table, key);
        if (JAI_LIKELY(e != NULL && e != JAI_TABLE_SLOW)) {
            jaiGCBarrier(e->value);
            e->value.type = (ValueType)tag;
            e->value.as.integer = payload;
            ++d->table.version;
            return 0;
        }
    }
    return dictSetStrSlow(d, key, tag, payload);
}

static JAI_NOINLINE int64_t dictAddStrSlow(ObjDict *d, ObjString *key,
                                           int64_t defPayload,
                                           int64_t addend,
                                           int64_t absentSlow) {
    if (d->keyKind != FIELD_KIND_ANY || d->valKind != FIELD_KIND_ANY) {
        if (!jaiKindAccepts(d->keyKind, OBJ_VAL(key)) ||
            !jaiKindAccepts(d->valKind, INT_VAL(0))) {
            return 1;
        }
    }
    JaiEntry *e = jaiTableFindStr(&d->table, key);
    if (JAI_UNLIKELY(e == JAI_TABLE_SLOW)) return 1;
    int64_t base = defPayload;
    if (e != NULL) {
        if (e->value.type != VAL_INT) return 1;
        base = e->value.as.integer;
    } else if (absentSlow != 0) {
        return 1;
    }
    int64_t sum;
    if (__builtin_add_overflow(base, addend, &sum)) return 1;
    if (e != NULL) {
        e->value = INT_VAL(sum);
        ++d->table.version;
        return 0;
    }
    (void)jaiTableSetHashed(&d->table, OBJ_VAL(key), jaiStringHash(key),
                            INT_VAL(sum));
    return 0;
}

int64_t jitDictAddStr(Obj *dictObj, Obj *keyObj, int64_t defPayload,
                      int64_t addend, int64_t absentSlow) {
    if (JAI_UNLIKELY(dictObj->type != OBJ_DICT ||
                     keyObj->type != OBJ_STRING)) {
        return 1;
    }
    ObjDict *d = (ObjDict *)dictObj;
    ObjString *key = (ObjString *)keyObj;
    if (JAI_LIKELY(d->keyKind == FIELD_KIND_ANY &&
                   d->valKind == FIELD_KIND_ANY)) {
        JaiEntry *e = jaiTableFindStrQuick(&d->table, key);
        if (JAI_LIKELY(e != NULL && e != JAI_TABLE_SLOW &&
                       e->value.type == VAL_INT)) {
            int64_t sum;
            if (__builtin_add_overflow(e->value.as.integer, addend, &sum)) {
                return 1;
            }
            e->value.as.integer = sum;
            ++d->table.version;
            return 0;
        }
    }
    return dictAddStrSlow(d, key, defPayload, addend, absentSlow);
}

int64_t jitDictGetInt(ObjDict *d, int64_t key, Value *result, uint64_t defTag,
                      int64_t defPayload) {
    JaiEntry *e = jaiTableFindIntQuick(&d->table, key,
                                       jaiHashU64Inline((uint64_t)key));
    if (JAI_UNLIKELY(e == JAI_TABLE_SLOW)) return 1;
    return dictGetAnswer(e, result, defTag, defPayload);
}

static JAI_NOINLINE int64_t dictSetIntSlow(ObjDict *d, int64_t key,
                                           uint64_t tag, int64_t payload) {
    Value v;
    v.type = (ValueType)tag;
    v.as.integer = payload;
    if (!jaiKindAccepts(d->keyKind, INT_VAL(key)) ||
        !jaiKindAccepts(d->valKind, v)) {
        return 1;
    }
    const uint64_t hash = jaiHashU64Inline((uint64_t)key);
    JaiEntry *e = jaiTableFindIntQuick(&d->table, key, hash);
    if (JAI_UNLIKELY(e == JAI_TABLE_SLOW)) return 1;
    if (e != NULL) {
        jaiGCBarrier(e->value);
        e->value = v;
        ++d->table.version;
        return 0;
    }
    (void)jaiTableSetHashed(&d->table, INT_VAL(key), hash, v);
    return 0;
}

int64_t jitDictSetInt(ObjDict *d, int64_t key, uint64_t tag, int64_t payload) {
    if (JAI_UNLIKELY(d->keyKind != FIELD_KIND_ANY ||
                     d->valKind != FIELD_KIND_ANY)) {
        return dictSetIntSlow(d, key, tag, payload);
    }
    const uint64_t hash = jaiHashU64Inline((uint64_t)key);
    JaiEntry *e = jaiTableFindIntQuick(&d->table, key, hash);
    if (JAI_UNLIKELY(e == JAI_TABLE_SLOW)) return 1;
    Value v;
    v.type = (ValueType)tag;
    v.as.integer = payload;
    if (e != NULL) {
        jaiGCBarrier(e->value);
        e->value = v;
        ++d->table.version;
        return 0;
    }
    (void)jaiTableSetHashed(&d->table, INT_VAL(key), hash, v);
    return 0;
}

int64_t jitDictHasInt(Obj *container, int64_t key, Value *result,
                      int64_t negate) {
    if (container->type != OBJ_DICT) return 1;
    JaiEntry *e = jaiTableFindIntQuick(&((ObjDict *)container)->table, key,
                                       jaiHashU64Inline((uint64_t)key));
    if (JAI_UNLIKELY(e == JAI_TABLE_SLOW)) return 1;
    *result = BOOL_VAL((e != NULL) != (negate != 0));
    return 0;
}

static JAI_NOINLINE int64_t dictAddIntSlow(ObjDict *d, int64_t key,
                                           int64_t defPayload, int64_t addend,
                                           int64_t absentSlow) {
    if (!jaiKindAccepts(d->keyKind, INT_VAL(key)) ||
        !jaiKindAccepts(d->valKind, INT_VAL(0))) {
        return 1;
    }
    const uint64_t hash = jaiHashU64Inline((uint64_t)key);
    JaiEntry *e = jaiTableFindIntQuick(&d->table, key, hash);
    if (JAI_UNLIKELY(e == JAI_TABLE_SLOW)) return 1;
    int64_t base = defPayload;
    if (e != NULL) {
        if (e->value.type != VAL_INT) return 1;
        base = e->value.as.integer;
    } else if (absentSlow != 0) {
        return 1;
    }
    int64_t sum;
    if (__builtin_add_overflow(base, addend, &sum)) return 1;
    if (e != NULL) {
        e->value = INT_VAL(sum);
        ++d->table.version;
        return 0;
    }
    (void)jaiTableSetHashed(&d->table, INT_VAL(key), hash, INT_VAL(sum));
    return 0;
}

int64_t jitDictAddInt(Obj *dictObj, int64_t key, int64_t defPayload,
                      int64_t addend, int64_t absentSlow) {
    if (JAI_UNLIKELY(dictObj->type != OBJ_DICT)) return 1;
    ObjDict *d = (ObjDict *)dictObj;
    if (JAI_LIKELY(d->keyKind == FIELD_KIND_ANY &&
                   d->valKind == FIELD_KIND_ANY)) {
        JaiEntry *e = jaiTableFindIntQuick(&d->table, key,
                                           jaiHashU64Inline((uint64_t)key));
        if (JAI_LIKELY(e != NULL && e != JAI_TABLE_SLOW &&
                       e->value.type == VAL_INT)) {
            int64_t sum;
            if (__builtin_add_overflow(e->value.as.integer, addend, &sum)) {
                return 1;
            }
            e->value.as.integer = sum;
            ++d->table.version;
            return 0;
        }
    }
    return dictAddIntSlow(d, key, defPayload, addend, absentSlow);
}

int64_t jitDictHasStr(Obj *container, Obj *needle, Value *result,
                      int64_t negate) {
    if (container->type != OBJ_DICT || needle->type != OBJ_STRING) return 1;
    JaiEntry *e = jaiTableFindStrQuick(&((ObjDict *)container)->table,
                                       (ObjString *)needle);
    if (JAI_UNLIKELY(e == JAI_TABLE_SLOW)) return 1;
    *result = BOOL_VAL((e != NULL) != (negate != 0));
    return 0;
}

int jitDynBinary(JitCallDesc *d) {
    jitRootsIn(d);
    OpCode op = (OpCode)d->aux;
    bool ok;
    if (op == OP_GET_INDEX) {
        ok = jaiIndexGet(d->args[0], d->args[1], &d->result);
    } else if (op == OP_IN || op == OP_NOT_IN) {
        bool contains = false;
        ok = jaiContainsOp(d->args[1], d->args[0], &contains);
        if (ok) d->result = BOOL_VAL(contains == (op == OP_IN));
    } else {
        ok = jaiBinaryOp(op, d->args[0], d->args[1], &d->result);
    }
    jitRootsOut(d);
    return ok ? 0 : 1;
}

int jitDynSetField(JitCallDesc *d) {
    jitRootsIn(d);
    JaiAccessScope scope = jaiAccessEnter((ObjClass *)(uintptr_t)d->aux);
    bool ok = jaiSetProperty(d->args[0], AS_STRING(d->callee), d->args[1]);
    jaiAccessLeave(scope);
    jitRootsOut(d);
    return ok ? 0 : 1;
}

int jitDynGetField(JitCallDesc *d) {
    jitRootsIn(d);
    JaiAccessScope scope = jaiAccessEnter((ObjClass *)(uintptr_t)d->aux);
    bool ok = jaiGetProperty(d->args[0], AS_STRING(d->callee), &d->result);
    jaiAccessLeave(scope);
    jitRootsOut(d);
    return ok ? 0 : 1;
}

int jitDynInvoke(JitCallDesc *d) {
    jitRootsIn(d);
    JaiAccessScope scope = jaiAccessEnter((ObjClass *)(uintptr_t)d->aux);
    bool ok = jaiInvokeMethodByName(AS_STRING(d->callee), d->args,
                                    (int)d->argc, &d->result);
    jaiAccessLeave(scope);
    jitRootsOut(d);
    return ok ? 0 : 1;
}

int jitCallOut(JitCallDesc *d) {
    jitRootsIn(d);
    bool ok = jaiCallValue(d->callee, (int)d->argc, d->args, &d->result);
    jitRootsOut(d);
    return ok ? 0 : 1;
}

#else

bool jaiJitApplyDeopt(ObjClosure *closure, Value *slotBase) {
    (void)closure; (void)slotBase; return false;
}
int64_t jaiJitTakeThrowIp(void) { return -1; }
void jaiJitMarkFrames(void) {
}

void jaiJitExemplarsReset(void) {
}

#endif
