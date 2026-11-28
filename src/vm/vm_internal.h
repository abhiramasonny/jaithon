// Shared internals of the vm_*.c files: frames, exceptions, classes, operators, caches and lifecycle.
// Nothing outside src/vm includes this.
#ifndef JAI_VM_INTERNAL_H
#define JAI_VM_INTERNAL_H

#include <signal.h>

#include "vm/vm.h"
#include "vm/gc.h"
#include "vm/object/object.h"
#include "vm/table.h"

#define JAI_HANDLER_CATCH_ALL UINT32_MAX
#define JAI_HANDLER_FINALLY   (UINT32_MAX - 1u)

typedef enum {
    CALL_ERROR,
    CALL_DONE,
    CALL_FRAME,
} CallOutcome;

#define FRAME_HAS_DEFERS(f) (vm.defers.count > (f)->deferBase)

static inline CallFrame *topFrame(void) {
    return vm.frameCount > 0 ? &vm.frames[vm.frameCount - 1] : NULL;
}

static inline Chunk *frameChunk(CallFrame *frame) { return &frame->closure->fn->chunk; }

static inline void dropUnguardingHandlers(const CallFrame *frame, uint32_t offset) {
    while (vm.handlers.count > frame->handlerBase &&
           !jaiHandlerGuards(&vm.handlers.data[vm.handlers.count - 1], offset)) {
        vm.handlers.count--;
    }
}

// Deserialised chunks allocate their cache array on first use.
InlineCache *jaiCacheAtSlow(Chunk *chunk, uint16_t index);

static inline InlineCache *cacheAt(Chunk *chunk, uint16_t index) {
    if (JAI_UNLIKELY(chunk->caches == NULL)) return jaiCacheAtSlow(chunk, index);
    if ((int)index >= chunk->cacheCount) return NULL;
    return &chunk->caches[index];
}

#define IC_BUILTIN_TAG 0x80000000u

#define JAI_MEGA_WAYS 64u

typedef struct {
    ObjClass  *klass;
    ObjString *name;
    Value      method;
    uint32_t   tableVersion;
    bool       recheck;
} MegaEntry;

struct JaiResultSite {
    InlineCache   *ic;
    const uint8_t *resumeIp;
    int            depth;
    uint8_t        way;
};

#define JAI_FRAME_SLACK 256

static inline bool ensureRoom(const Value *from, int slots) {
    if (vm.stack != NULL && from + slots <= vm.stack + JAI_STACK_MAX) return true;
    return jaiThrow(vm.cRuntimeError, "value stack overflow (%d slots)",
                    JAI_STACK_MAX);
}

extern int sRunDepth;
extern int sThunkFrame;
extern volatile sig_atomic_t jaiInterrupted;
JaiRunResult run(int baseFrameCount);
#ifdef JAI_OPCODE_STATS
extern uint64_t jaiOpCounts[OP_COUNT];
extern uint64_t jaiOpPairs[OP_COUNT][OP_COUNT];
extern uint8_t  jaiPrevOp;
#endif
#ifdef JAI_PROP_STATS
extern uint64_t jaiPropRecv[32];
#endif

extern MegaEntry sMegaCache[JAI_MEGA_WAYS];
extern unsigned sMegaMask;
extern struct JaiResultSite sResultSite;
uint32_t builtinShapeTag(Value v);

void describeValue(Value v, char *buf, size_t size);
void freeSavedTraceback(void);
bool runFrameDefers(CallFrame *frame);
void popFrameForUnwind(void);
bool unwindToHandler(int base, uint32_t throwOffset);
void dropFinallyFrom(int frameIndex);
void enterFinallyBlock(uint32_t pushOffset);
PendingFinally *finallyEndedHere(void);

bool methodPermitted(ObjClass *klass, ObjString *name, bool raise);
bool findMethod(ObjClass *klass, ObjString *name, Value *out);
int jaiEnumVariantIndex(const ObjEnum *e, const ObjString *name);
bool enumMember(ObjEnum *e, ObjString *name, Value *out);
bool moduleMember(ObjModule *m, ObjString *name, Value *out, bool *outHidden);
bool getPropertyInto(Value receiver, ObjString *name, Value *out,
                     bool raise, InlineCache *ic);
bool throwFieldKind(const FieldInfo *info, Value v);
bool valueMatchesType(Value value, Value typeConstant);
bool valueIsTest(Value subject, Value target);
const char *typeConstantName(Value typeConstant);
bool classDeclareField(ObjClass *klass, ObjString *name, uint8_t info);
Obj *classSpecInstantiate(Value spec);

bool valueIsCallable(Value v);
bool ensureStack(int extra);
ObjUpvalue *captureUpvalue(Value *local);
void closeUpvalues(Value *last);
int frameWindowSize(const ObjFunction *fn);
int kwRestSlotOf(const ObjFunction *fn);
bool pushFrame(ObjClosure *closure, Value *slotBase);
bool bindCallArgsSlow(ObjClosure *closure, int argc, Value *slotBase);
CallOutcome callClosure(ObjClosure *closure, int argc);
bool callNativeAt(ObjNative *native, Value *args, int count, Value *resultSlot);
CallOutcome invokeCallable(Value callable, int argc);
CallOutcome invokeMethodOnStack(Value callable, int argc);
CallOutcome callValueOnStack(int argc);
bool resolveInvokeTarget(Value receiver, ObjString *name, Value *method,
                         Value *slotZero, bool *isMethod);
const char *callableName(Value v);
bool evalDefaultThunk(ObjClosure *closure, uint32_t codeOffset, Value *out);
int prepareKeywordCall(int posCount, ObjTuple *names, ObjDict **outKwRest);

bool arithmetic(OpCode op, Value a, Value b, Value *out);
bool bitwise(OpCode op, Value a, Value b, Value *out);
bool compareOp(OpCode op, Value a, Value b, Value *out);
bool unaryNegate(Value v, Value *out);
bool indexSet(Value container, Value index, Value value);
bool sliceBounds(Value startV, Value stopV, Value stepV, bool hasStart,
                 bool hasStop, bool hasStep, int64_t length,
                 int64_t *start, int64_t *stop, int64_t *step);

void attributeInstruction(CallFrame *frame);
void traceInstruction(CallFrame *frame, const uint8_t *ip);

static inline unsigned megaSlot(const ObjClass *k, const ObjString *n) {
    uint64_t h = ((uint64_t)(uintptr_t)k >> 4) ^ (n->hash * 0x9E3779B97F4A7C15ull);
    h ^= h >> 29;
    return (unsigned)(h & sMegaMask);
}

JAI_INLINE void recordInvokeResult(InlineCache *ic, unsigned way, Value result) {
    ic->resultKind[way] = jaiFeedbackMerge(ic->resultKind[way],
                                           jaiFeedbackKind(result));
}

JAI_INLINE void armInvokeResult(InlineCache *ic, unsigned way,
                                const uint8_t *resumeIp) {
    ic->obsBudget--;
    sResultSite.ic       = ic;
    sResultSite.resumeIp = resumeIp;
    sResultSite.depth    = vm.frameCount + 1;
    sResultSite.way      = (uint8_t)way;
}

static inline bool bindCallArgs(ObjClosure *closure, int argc, Value *slotBase) {
    ObjFunction *fn = closure->fn;
    int arity = (int)fn->arity;

    if (JAI_LIKELY(argc == arity && fn->defaultCount == 0 &&
                   (fn->flags & (FN_VARIADIC | FN_KWREST)) == 0)) {
        int window = (int)fn->maxSlots > 1 + arity ? (int)fn->maxSlots : 1 + arity;
        if (!ensureRoom(slotBase, window + JAI_FRAME_SLACK)) return false;
        for (int i = 1 + argc; i < window; i++) slotBase[i] = NULL_VAL;
        vm.stackTop = slotBase + window;
        return true;
    }
    return bindCallArgsSlow(closure, argc, slotBase);
}

JAI_INLINE bool valuesEqualFast(Value a, Value b, bool *equal) {
    if (JAI_UNLIKELY(!IS_OBJ(a) || !IS_OBJ(b))) return false;
    Obj *ao = AS_OBJ(a), *bo = AS_OBJ(b);
    if (JAI_UNLIKELY(ao->type != OBJ_STRING || bo->type != OBJ_STRING))
        return false;
    *equal = jaiStringEquals((ObjString *)ao, (ObjString *)bo);
    return true;
}

JAI_INLINE bool indexGetFast(Value container, Value index, Value *out) {
    if (JAI_UNLIKELY(!IS_OBJ(container) || !IS_INT(index))) return false;

    Obj *o = AS_OBJ(container);
    const int64_t raw = AS_INT(index);

    if (o->type == OBJ_LIST) {
        ObjList *list = (ObjList *)o;
        int at;
        if (JAI_UNLIKELY(!jaiNormalizeIndex(raw, list->count, &at))) return false;
        *out = jaiListGet(list, at);
        return true;
    }

    if (o->type == OBJ_STRING) {
        ObjString *s = (ObjString *)o;
        if (JAI_UNLIKELY(s->scalars != s->length)) return false;
        int at;
        if (JAI_UNLIKELY(!jaiNormalizeIndex(raw, (int)s->length, &at))) return false;
        const unsigned char c = (unsigned char)s->chars[at];
        if (JAI_UNLIKELY(c >= 128)) return false;
        *out = OBJ_VAL(jaiAsciiCharTable()[c]);
        return true;
    }

    if (o->type == OBJ_TUPLE) {
        ObjTuple *t = (ObjTuple *)o;
        int at;
        if (JAI_UNLIKELY(!jaiNormalizeIndex(raw, (int)t->count, &at))) return false;
        *out = t->items[at];
        return true;
    }

    return false;
}

typedef enum { ITER_STEP_DONE, ITER_STEP_VALUE, ITER_STEP_SLOW } IterStep;

JAI_INLINE IterStep iterStepFast(ObjIter *it, Value *out) {
    const int64_t index = it->index;

    switch (it->kind) {
        case ITER_RANGE: {
            if (index >= it->limit) return ITER_STEP_DONE;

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
            return ITER_STEP_VALUE;
        }

        case ITER_LIST: {
            ObjList *const list = AS_LIST(it->source);
            if (JAI_UNLIKELY(list->version != it->version))
                return ITER_STEP_SLOW;
            if (index >= it->limit) return ITER_STEP_DONE;

            *out = jaiListGet(list, index);
            it->index = index + 1;
            return ITER_STEP_VALUE;
        }

        case ITER_TUPLE:
            if (index >= it->limit) return ITER_STEP_DONE;

            *out = AS_TUPLE(it->source)->items[index];
            it->index = index + 1;
            return ITER_STEP_VALUE;

        default:
            return ITER_STEP_SLOW;
    }
}

typedef enum {
    PAIR_STEP_DONE, PAIR_STEP_VALUE, PAIR_STEP_BAD, PAIR_STEP_SLOW
} PairStep;

JAI_INLINE bool pairSplit(Value item, Value *a, Value *b) {
    if (IS_TUPLE(item)) {
        ObjTuple *const tuple = AS_TUPLE(item);
        if (tuple->count != 2) return false;
        *a = tuple->items[0];
        *b = tuple->items[1];
        return true;
    }
    if (IS_LIST(item)) {
        ObjList *const list = AS_LIST(item);
        if (list->count != 2) return false;
        *a = jaiListGet(list, 0);
        *b = jaiListGet(list, 1);
        return true;
    }
    return false;
}

JAI_INLINE PairStep iterStepPairFast(ObjIter *it, Value *a, Value *b) {
    if (it->kind == ITER_LIST_ENUM) {
        const int64_t index = it->index;
        if (index >= it->limit) return PAIR_STEP_DONE;
        *a = INT_VAL(index);
        *b = jaiListGet(AS_LIST(it->source), (int)index);
        it->index = index + 1;
        return PAIR_STEP_VALUE;
    }
    if (it->kind == ITER_DICT_ITEMS) {
        JaiTable *const table = &AS_DICT(it->source)->table;
        if (JAI_UNLIKELY(table->version != it->version)) return PAIR_STEP_SLOW;

        int slot = (int)it->index;
        Value key, value;
        if (!jaiTableNext(table, &slot, &key, &value)) {
            it->index = slot;
            return PAIR_STEP_DONE;
        }
        it->index = slot;
        *a = key;
        *b = value;
        return PAIR_STEP_VALUE;
    }

    Value item;
    switch (iterStepFast(it, &item)) {
    case ITER_STEP_VALUE:
        return pairSplit(item, a, b) ? PAIR_STEP_VALUE
                                     : (*a = item, PAIR_STEP_BAD);
    case ITER_STEP_DONE:
        return PAIR_STEP_DONE;
    default:
        return PAIR_STEP_SLOW;
    }
}

#endif
