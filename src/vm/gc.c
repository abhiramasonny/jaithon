// Precise mark-sweep collector: root marking, tracing, sweeping and the heap growth policy.

#include <stdlib.h>

#include "vm/gc.h"
#include "vm/bytecode/chunk.h"
#include "vm/object/object.h"
#include "vm/table.h"
#include "vm/vm.h"
#include "vm/jit/jit.h"

#define JAI_GC_DEFAULT_GROW_FACTOR 4.0
#define JAI_GC_DEFAULT_MIN_HEAP    ((size_t)1 << 20)

#define JAI_GC_GRAY_INIT 1024
#define JAI_GC_GRAY_MAX_PRE 65536
static _Thread_local int sGrayHighWater = JAI_GC_GRAY_INIT;

static double gcGrowthEnvOverride(void) {
    static double cached = -1.0;
    if (cached < 0.0) {
        const char *s = getenv("JAITHON_GC_GROWTH");
        double v = s != NULL ? strtod(s, NULL) : 0.0;
        cached = v > 1.0 ? v : 0.0;
    }
    return cached;
}

static GCState *activeGC(void) { return jaiGCActive != NULL ? jaiGCActive : vm.gc; }

void jaiGCSyncLimit(void) {
    const GCState *g = jaiGCActive;
    jaiGCLimit = (g != NULL && g->enabled && !jaiGCInCollect && !g->stress)
                     ? g->nextGC
                     : 0;
}

static bool gcStressDue(GCState *g) {
    if (!(g->stress || vm.gcStress)) return false;
    unsigned every = g->stressEvery ? g->stressEvery : vm.gcStressEvery;
    if (every <= 1) return true;
    if (++g->stressTick < every) return false;
    g->stressTick = 0;
    return true;
}
static bool gcVerboseOn(const GCState *g) {
    static int envOn = -1;
    if (envOn < 0) envOn = getenv("JAITHON_GC_VERBOSE") != NULL;
    return g->verbose || vm.debugGC || envOn;
}

static size_t gcLiveBytes(const GCState *g) { (void)g; return jaiHeapBytes; }

static size_t gcNextThreshold(const GCState *g, size_t live) {
    double envFactor = gcGrowthEnvOverride();
    double factor = envFactor > 1.0 ? envFactor
                  : g->growFactor > 1.0 ? g->growFactor
                  : JAI_GC_DEFAULT_GROW_FACTOR;
    double target = (double)live * factor;
    size_t next = target >= (double)SIZE_MAX ? SIZE_MAX : (size_t)target;
    size_t floorBytes = g->minHeap != 0 ? g->minHeap : JAI_GC_DEFAULT_MIN_HEAP;
    return next > floorBytes ? next : floorBytes;
}

void jaiGCInit(GCState *gc) {
    if (gc == NULL) JAI_PANIC("jaiGCInit: NULL collector state");

    gc->objects = NULL;
    gc->grayStack = NULL;
    gc->grayCount = 0;
    gc->grayCapacity = 0;
    gc->grayStack = (Obj **)malloc(sizeof(Obj *) * (size_t)JAI_GC_GRAY_INIT);
    if (gc->grayStack != NULL) gc->grayCapacity = JAI_GC_GRAY_INIT;

    gc->growFactor = JAI_GC_DEFAULT_GROW_FACTOR;
    gc->minHeap = JAI_GC_DEFAULT_MIN_HEAP;
    gc->nextGC = gcNextThreshold(gc, jaiHeapBytes);

    gc->tempRoots = NULL;
    gc->tempRootCount = 0;
    gc->tempRootCapacity = 0;
    gc->rootRanges = NULL;
    gc->rootRangeCount = 0;
    gc->rootRangeCapacity = 0;

    gc->permanentRoots = NULL;
    gc->permanentRootCount = 0;
    gc->permanentRootCapacity = 0;

    gc->enabled = true;
    gc->stress = false;
    gc->verbose = false;

    gc->collections = 0;
    gc->totalFreed = 0;
    gc->totalPauseSeconds = 0.0;

    jaiGCActive = gc;
    vm.gc = gc;
    jaiGCInCollect = false;
    jaiGCSyncLimit();
    jaiPageSpaceInit();
}

void jaiGCFree(GCState *gc) {
    if (gc == NULL) return;

    Obj *object = gc->objects;
    while (object != NULL) {
        Obj *next = object->next;
        jaiFreeObject(object);
        object = next;
    }
    gc->objects = NULL;
    jaiFmtMemoClear();
    jaiHeapAccountFreed(jaiPageSpaceReset());

    JAI_FREE_ARRAY(Value, gc->tempRoots, gc->tempRootCapacity);
    gc->tempRoots = NULL;
    gc->tempRootCount = 0;
    gc->tempRootCapacity = 0;
    JAI_FREE_ARRAY(JaiGCRootRange, gc->rootRanges,
                   gc->rootRangeCapacity);
    gc->rootRanges = NULL;
    gc->rootRangeCount = 0;
    gc->rootRangeCapacity = 0;

    JAI_FREE_ARRAY(Value, gc->permanentRoots, gc->permanentRootCapacity);
    gc->permanentRoots = NULL;
    gc->permanentRootCount = 0;
    gc->permanentRootCapacity = 0;

    if (jaiGCActive == gc) jaiGCActive = NULL;
    if (vm.gc == gc) vm.gc = NULL;
    jaiGCSyncLimit();

    free(gc->grayStack);
    gc->grayStack = NULL;
    gc->grayCount = 0;
    gc->grayCapacity = 0;
}

void jaiGCEnable(bool enabled) {
    GCState *g = activeGC();
    if (g != NULL) g->enabled = enabled;
    jaiGCSyncLimit();
}

void jaiGCCredit(size_t permanentBytes) {
    GCState *g = activeGC();
    if (g == NULL || permanentBytes == 0) return;
    size_t next = g->nextGC > SIZE_MAX - permanentBytes
                      ? SIZE_MAX : g->nextGC + permanentBytes;
    size_t floor = gcNextThreshold(g, permanentBytes);
    g->nextGC = next > floor ? next : floor;
    jaiGCSyncLimit();
}

#ifdef JAI_ALLOC_CENSUS
uint64_t jaiGCMarked, jaiGCSwept, jaiGCSweptDead;
double   jaiGCMarkSec, jaiGCInternSec, jaiGCSweepSec;
double   jaiGCRootSec, jaiGCTraceSec;
#endif

#ifdef JAI_GC_VERIFY
static _Thread_local bool sVerifying;
#endif

void jaiGCMarkObject(Obj *obj) {
    if (obj == NULL || obj->isMarked == jaiGCEpoch) return;
#ifdef JAI_GC_VERIFY
    if (sVerifying) JAI_PANIC("gc verify: a live object references a dead one");
#endif
    obj->isMarked = jaiGCEpoch;
    if (jaiInPageSpace(obj)) jaiPageMark(obj);
#ifdef JAI_ALLOC_CENSUS
    jaiGCMarked++;
#endif

    switch (obj->type) {
    case OBJ_STRING: {
        ObjString *s = (ObjString *)obj;
        if (s->owner != NULL) jaiGCMarkObject((Obj *)s->owner);
        return;
    }
    case OBJ_STRBUF:
    case OBJ_BYTES:
    case OBJ_RANGE:
        return;
    default:
        break;
    }

    GCState *g = jaiGCActive != NULL ? jaiGCActive : vm.gc;
    if (g == NULL) JAI_PANIC("jaiGCMarkObject called before jaiGCInit");

    if (g->grayCapacity < g->grayCount + 1) {
        int want = g->grayCount + 1;
        int newCapacity = g->grayCapacity > 0 ? g->grayCapacity : JAI_GC_GRAY_INIT;
        while (newCapacity < want) {
            int grown = newCapacity * 2;
            if (grown <= newCapacity) JAI_PANIC("GC gray stack overflow");
            newCapacity = grown;
        }

        Obj **grown = realloc(g->grayStack, sizeof(Obj *) * (size_t)newCapacity);
        if (grown == NULL) JAI_PANIC("out of memory growing the GC gray stack");
        g->grayStack = grown;
        g->grayCapacity = newCapacity;
    }
    g->grayStack[g->grayCount++] = obj;
    if (g->grayCount > sGrayHighWater && g->grayCount <= JAI_GC_GRAY_MAX_PRE)
        sGrayHighWater = g->grayCount;
}

void jaiGCMarkValue(Value v) { jaiGCMarkVal(v); }

void jaiGCMarkArray(const ValueArray *a) {
    if (a == NULL || a->data == NULL) return;
    for (int i = 0; i < a->count; i++) jaiGCMarkVal(a->data[i]);
}

static void markValues(const Value *values, int count) {
    if (values == NULL) return;
    for (int i = 0; i < count; i++) jaiGCMarkVal(values[i]);
}

static void markStrings(ObjString *const *names, int count) {
    if (names == NULL) return;
    for (int i = 0; i < count; i++) jaiGCMark((Obj *)names[i]);
}

static void markChunk(Chunk *chunk) {
    jaiGCMarkArray(&chunk->constants);

    if (chunk->caches == NULL) return;
    for (int i = 0; i < chunk->cacheCount; i++) {
        InlineCache *ic = &chunk->caches[i];
        for (int w = 0; w < JAI_IC_WAYS; w++) jaiGCMarkVal(ic->cached[w]);
    }
}

static void blackenFunction(ObjFunction *fn) {
    jaiGCMark((Obj *)fn->name);
    jaiGCMark((Obj *)fn->qualifiedName);
    jaiGCMark((Obj *)fn->module);
    jaiGCMark((Obj *)fn->owner);
    jaiGCMark((Obj *)fn->jitBlockedOn);
    markStrings(fn->paramNames, (int)fn->paramCount);
    markChunk(&fn->chunk);
}

static void blackenClass(ObjClass *c) {
    jaiGCMark((Obj *)c->name);
    jaiGCMark((Obj *)c->qualifiedName);
    jaiGCMark((Obj *)c->superclass);
    jaiGCMark((Obj *)c->module);

    jaiTableMark(&c->methods);
    jaiTableMark(&c->statics);
    jaiTableMark(&c->getters);
    jaiTableMark(&c->setters);
    jaiTableMark(&c->restricted);

    for (int i = 0; i < (int)c->traitCount; i++) jaiGCMark((Obj *)c->traits[i]);
    for (int i = 0; i < (int)c->fieldCount; i++) jaiGCMark((Obj *)c->fields[i].name);

    jaiGCMarkVal(c->initializer);
    jaiGCMarkVal(c->dunderStr);
    jaiGCMarkVal(c->dunderRepr);
    jaiGCMarkVal(c->dunderEq);
    jaiGCMarkVal(c->dunderLt);
    jaiGCMarkVal(c->dunderHash);
    jaiGCMarkVal(c->dunderAdd);
    jaiGCMarkVal(c->dunderSub);
    jaiGCMarkVal(c->dunderMul);
    jaiGCMarkVal(c->dunderDiv);
    jaiGCMarkVal(c->dunderMod);
    jaiGCMarkVal(c->dunderPow);
    jaiGCMarkVal(c->dunderNeg);
    jaiGCMarkVal(c->dunderLen);
    jaiGCMarkVal(c->dunderGetItem);
    jaiGCMarkVal(c->dunderSetItem);
    jaiGCMarkVal(c->dunderContains);
    jaiGCMarkVal(c->dunderIter);
    jaiGCMarkVal(c->dunderNext);
    jaiGCMarkVal(c->dunderCall);
}

static void blackenEnum(ObjEnum *e) {
    jaiGCMark((Obj *)e->name);
    jaiGCMark((Obj *)e->module);
    jaiTableMark(&e->methods);
    if (e->variants == NULL) return;
    for (int i = 0; i < (int)e->variantCount; i++) {
        EnumVariant *v = &e->variants[i];
        jaiGCMark((Obj *)v->name);
        jaiGCMark((Obj *)v->unit);
        jaiGCMark((Obj *)v->ctor);
        markStrings(v->fieldNames, (int)v->arity);
    }
}

static void blackenObject(Obj *obj) {
    switch (obj->type) {
    case OBJ_STRING:
    case OBJ_STRBUF:
    case OBJ_BYTES:
    case OBJ_RANGE:
        break;

    case OBJ_LIST: {
        ObjList *list = (ObjList *)obj;
        if (list->stg == LIST_STORE_BOXED)
            markValues((Value *)list->items, list->count);
        break;
    }
    case OBJ_DICT:
        jaiTableMark(&((ObjDict *)obj)->table);
        break;
    case OBJ_SET:
        jaiTableMark(&((ObjSet *)obj)->table);
        break;
    case OBJ_TUPLE: {
        ObjTuple *t = (ObjTuple *)obj;
        markValues(t->items, (int)t->count);
        break;
    }

    case OBJ_FUNCTION:
        blackenFunction((ObjFunction *)obj);
        break;
    case OBJ_CLOSURE: {
        ObjClosure *closure = (ObjClosure *)obj;
        jaiGCMark((Obj *)closure->fn);
        for (int i = 0; i < closure->upvalueCount; i++)
            jaiGCMark((Obj *)closure->upvalues[i]);
        break;
    }
    case OBJ_UPVALUE:
        jaiGCMarkVal(((ObjUpvalue *)obj)->closed);
        break;
    case OBJ_NATIVE:
        jaiGCMark((Obj *)((ObjNative *)obj)->name);
        break;
    case OBJ_BOUND: {
        ObjBound *bound = (ObjBound *)obj;
        jaiGCMarkVal(bound->receiver);
        jaiGCMarkVal(bound->method);
        break;
    }

    case OBJ_CLASS:
        blackenClass((ObjClass *)obj);
        break;
    case OBJ_TRAIT: {
        ObjTrait *trait = (ObjTrait *)obj;
        jaiGCMark((Obj *)trait->name);
        jaiTableMark(&trait->required);
        jaiTableMark(&trait->defaults);
        for (int i = 0; i < (int)trait->superCount; i++)
            jaiGCMark((Obj *)trait->supers[i]);
        break;
    }
    case OBJ_INSTANCE: {
        ObjInstance *inst = (ObjInstance *)obj;
        jaiGCMark((Obj *)inst->klass);
        markValues(inst->fields, (int)inst->fieldCount);
        break;
    }

    case OBJ_MODULE: {
        ObjModule *module = (ObjModule *)obj;
        jaiGCMark((Obj *)module->name);
        jaiGCMark((Obj *)module->path);
        jaiGCMark((Obj *)module->body);
        jaiTableMark(&module->globals);
        jaiTableMark(&module->exports);
        break;
    }

    case OBJ_ENUM:
        blackenEnum((ObjEnum *)obj);
        break;
    case OBJ_ENUM_VAL: {
        ObjEnumVal *ev = (ObjEnumVal *)obj;
        jaiGCMark((Obj *)ev->type);
        markValues(ev->payload, (int)ev->count);
        break;
    }

    case OBJ_ITER:
        jaiGCMarkVal(((ObjIter *)obj)->source);
        break;
    case OBJ_FILE:
        jaiGCMark((Obj *)((ObjFile *)obj)->path);
        break;
    case OBJ_SHARED:
        break;

    case OBJ_ENUM_CTOR:
        jaiGCMark((Obj *)((ObjEnumCtor *)obj)->type);
        break;

    case OBJ_TYPE_COUNT:
        JAI_UNREACHABLE();
        break;
    }
}

static void markInternedNames(void) {
    ObjString *const names[] = {
        vm.strInit, vm.strStr, vm.strRepr, vm.strEq, vm.strLt, vm.strHash,
        vm.strLen, vm.strGetItem, vm.strSetItem, vm.strContains, vm.strIter,
        vm.strNext, vm.strCall, vm.strAdd, vm.strSub, vm.strMul, vm.strDiv,
        vm.strMod, vm.strPow, vm.strNeg, vm.strMain, vm.strSelf, vm.strMessage,
        vm.strItems, vm.strEnumerate,
    };
    markStrings(names, (int)(sizeof names / sizeof names[0]));
}

static void markWellKnownClasses(void) {
    ObjClass *const classes[] = {
        vm.cError, vm.cTypeError, vm.cValueError, vm.cNameError, vm.cIndexError,
        vm.cKeyError, vm.cAttributeError, vm.cArithmeticError,
        vm.cDivisionByZeroError, vm.cOverflowError, vm.cIOError, vm.cOSError,
        vm.cRuntimeError, vm.cRecursionError, vm.cStopIteration,
        vm.cAssertionError, vm.cImportError, vm.cFileNotFoundError,
        vm.cPermissionError, vm.cParseError, vm.cLookupError,
        vm.cIsolateError, vm.cChannelClosed,
    };
    for (size_t i = 0; i < sizeof classes / sizeof classes[0]; i++)
        jaiGCMark((Obj *)classes[i]);
}

static void markRoots(GCState *g) {
    if (vm.stack != NULL) {
        for (Value *slot = vm.stack; slot < vm.stackTop; slot++)
            jaiGCMarkVal(*slot);
    }

    if (vm.frames != NULL) {
        for (int i = 0; i < vm.frameCount; i++) {
            jaiGCMark((Obj *)vm.frames[i].closure);
            jaiGCMark((Obj *)vm.frames[i].module);
        }
    }

    for (ObjUpvalue *uv = vm.openUpvalues; uv != NULL; uv = uv->next)
        jaiGCMark((Obj *)uv);

    jaiMarkAsciiChars();
    jaiJitMarkFrames();

    markValues(vm.defers.data, vm.defers.count);
    for (int i = 0; i < vm.finallyPending.count; i++) jaiGCMarkVal(vm.finallyPending.data[i].exception);
    markStrings(vm.modulePath.data, vm.modulePath.count);

    jaiTableMark(&vm.modules);
    jaiGCMark((Obj *)vm.mainModule);
    jaiGCMark((Obj *)vm.builtins);
    jaiGCMarkVal(vm.pendingException);

    markInternedNames();
    markWellKnownClasses();

    markValues(g->tempRoots, g->tempRootCount);
    for (int i = 0; i < g->rootRangeCount; i++) {
        markValues(g->rootRanges[i].values, g->rootRanges[i].count);
    }
    markValues(g->permanentRoots, g->permanentRootCount);
}

static void traceReferences(GCState *g) {
    while (g->grayCount > 0) blackenObject(g->grayStack[--g->grayCount]);
}

#ifdef JAI_GC_VERIFY
static void verifyHeap(GCState *g) {
    sVerifying = true;
    markRoots(g);
    for (Obj *o = g->objects; o != NULL; o = o->next) {
        if ((unsigned)o->type >= OBJ_TYPE_COUNT || o->isMarked != jaiGCEpoch)
            JAI_PANIC("gc verify: corrupt object on the heap list");
        blackenObject(o);
    }
    sVerifying = false;
}
#endif

static int sweep(GCState *g) {
    int freedObjects = 0;
    size_t freedBytes = 0;
    Obj *previous = NULL;
    Obj *object = g->objects;

    const bool epoch = jaiGCEpoch;

    while (object != NULL) {
        __builtin_prefetch(object->next, 0, 0);
#ifdef JAI_ALLOC_CENSUS
        jaiGCSwept++;
        if (object->isMarked != epoch) jaiGCSweptDead++;
#endif
        if (object->isMarked == epoch) {
            previous = object;
            object = object->next;
            continue;
        }

        Obj *unreached = object;
        object = object->next;
        if (previous != NULL) {
            previous->next = object;
        } else {
            g->objects = object;
        }
        size_t sole = jaiObjSoleBlock(unreached);
        if (JAI_LIKELY(sole != 0 && jaiSmallServes(sole))) {
            jaiSmallDeleteUnaccounted(unreached, sole);
            freedBytes += sole;
        } else {
            jaiFreeObject(unreached);
        }
        freedObjects++;
    }

    jaiHeapAccountFreed(freedBytes);
    return freedObjects;
}

void jaiGCCollect(void) {
    GCState *g = activeGC();
    if (g == NULL || !g->enabled || jaiGCInCollect) return;

    jaiGCInCollect = true;
    jaiGCSyncLimit();
    double started = jaiClockMonotonic();
    bool verbose = gcVerboseOn(g);
    size_t before = gcLiveBytes(g);
    if (verbose) fprintf(stderr, "-- gc begin\n");

    jaiGCEpoch = !jaiGCEpoch;
    jaiPageCollectBegin();

    if (g->grayCapacity < sGrayHighWater) {
        int want = sGrayHighWater <= JAI_GC_GRAY_MAX_PRE
                       ? sGrayHighWater : JAI_GC_GRAY_MAX_PRE;
        if (want > g->grayCapacity) {
            Obj **grown = realloc(g->grayStack, sizeof(Obj *) * (size_t)want);
            if (grown != NULL) {
                g->grayStack = grown;
                g->grayCapacity = want;
            }
        }
    }

#ifdef JAI_ALLOC_CENSUS
    double t0 = jaiClockMonotonic();
#endif
    markRoots(g);
#ifdef JAI_ALLOC_CENSUS
    double tRoot = jaiClockMonotonic();
#endif
    traceReferences(g);
#ifdef JAI_ALLOC_CENSUS
    double t1 = jaiClockMonotonic();
    jaiGCRootSec  += tRoot - t0;
    jaiGCTraceSec += t1 - tRoot;
#endif

    JaiTable *interned = jaiInternTable();
    if (interned != NULL) jaiTableRemoveWhite(interned);
    jaiMethodCacheRemoveWhite();
    jaiShapeCacheRemoveWhite();
    jaiFmtMemoClear();
#ifdef JAI_ALLOC_CENSUS
    double t2 = jaiClockMonotonic();
#endif

    int freedObjects = sweep(g);
    jaiHeapAccountFreed(jaiPageCollectEnd());
#ifdef JAI_ALLOC_CENSUS
    double t3 = jaiClockMonotonic();
    jaiGCMarkSec += t1 - t0;
    jaiGCInternSec += t2 - t1;
    jaiGCSweepSec += t3 - t2;
#endif

#ifdef JAI_GC_VERIFY
    verifyHeap(g);
#endif

    size_t after = gcLiveBytes(g);
    size_t freedBytes = before > after ? before - after : 0;

    g->nextGC = gcNextThreshold(g, after);
    jaiGCSyncLimit();
    g->collections++;
    g->totalFreed += freedBytes;
    g->totalPauseSeconds += jaiClockMonotonic() - started;

    if (verbose) {
        fprintf(stderr, "-- gc sweep: freed %zu bytes in %d objects\n",
                freedBytes, freedObjects);
        fprintf(stderr, "-- gc end: %zu -> %zu bytes (next at %zu)\n",
                before, after, g->nextGC);
    }

    jaiGCInCollect = false;
    jaiGCSyncLimit();
}

void jaiGCMaybeCollect(void) {
    GCState *g = activeGC();
    if (g == NULL || !g->enabled || jaiGCInCollect) return;
    if (gcStressDue(g) || gcLiveBytes(g) > g->nextGC) jaiGCCollect();
}

static void jaiGCGrowRoots(void);

void jaiGCTrackObject(Obj *obj) {
    GCState *g = jaiGCActive;
    if (JAI_UNLIKELY(g == NULL)) JAI_PANIC("jaiGCTrackObject before jaiGCInit");
    obj->isMarked = jaiGCEpoch;
    obj->next = g->objects;
    g->objects = obj;
}

void jaiGCPushRoot(Value v) {
    GCState *g = jaiGCActive;
    if (JAI_UNLIKELY(g == NULL)) JAI_PANIC("jaiGCPushRoot before jaiGCInit");
    if (JAI_UNLIKELY(g->tempRootCapacity < g->tempRootCount + 1))
        jaiGCGrowRoots();
    g->tempRoots[g->tempRootCount++] = v;
}

void jaiGCPopRoots(int n) {
    GCState *g = jaiGCActive;
    if (g == NULL || n <= 0) return;
    JAI_ASSERT(n <= g->tempRootCount, "unbalanced jaiGCPushRoot/jaiGCPopRoot");
    g->tempRootCount = n < g->tempRootCount ? g->tempRootCount - n : 0;
}

void jaiGCPopRoot(void) { jaiGCPopRoots(1); }

void jaiGCPushRootRange(const Value *values, int count) {
    GCState *g = jaiGCActive;
    if (JAI_UNLIKELY(g == NULL))
        JAI_PANIC("jaiGCPushRootRange before jaiGCInit");
    if (JAI_UNLIKELY(g->rootRangeCapacity < g->rootRangeCount + 1)) {
        int oldCapacity = g->rootRangeCapacity;
        int newCapacity = JAI_GROW_CAP(oldCapacity);
        if (newCapacity <= oldCapacity) JAI_PANIC("GC root-range overflow");
        g->rootRanges = JAI_GROW_ARRAY(JaiGCRootRange, g->rootRanges,
                                       oldCapacity, newCapacity);
        g->rootRangeCapacity = newCapacity;
    }
    g->rootRanges[g->rootRangeCount].values = values;
    g->rootRanges[g->rootRangeCount].count  = count;
    g->rootRangeCount++;
}

void jaiGCPopRootRange(void) {
    GCState *g = jaiGCActive;
    if (g == NULL || g->rootRangeCount <= 0) return;
    g->rootRangeCount--;
}

void jaiGCAddPermanentRoot(Value v) {
    GCState *g = jaiGCActive;
    if (JAI_UNLIKELY(g == NULL))
        JAI_PANIC("jaiGCAddPermanentRoot before jaiGCInit");
    if (g->permanentRootCapacity < g->permanentRootCount + 1) {
        int oldCapacity = g->permanentRootCapacity;
        int newCapacity = JAI_GROW_CAP(oldCapacity);
        if (newCapacity <= oldCapacity) JAI_PANIC("GC permanent-root overflow");
        g->permanentRoots = JAI_GROW_ARRAY(Value, g->permanentRoots, oldCapacity,
                                           newCapacity);
        g->permanentRootCapacity = newCapacity;
    }
    g->permanentRoots[g->permanentRootCount++] = v;
}

static void jaiGCGrowRoots(void) {
    GCState *g = jaiGCActive;
    int oldCapacity = g->tempRootCapacity;
    int newCapacity = JAI_GROW_CAP(oldCapacity);
    if (newCapacity <= oldCapacity) JAI_PANIC("GC temp-root stack overflow");
    g->tempRoots = JAI_GROW_ARRAY(Value, g->tempRoots, oldCapacity, newCapacity);
    g->tempRootCapacity = newCapacity;
}

void jaiGCPrintStats(FILE *out) {
    if (out == NULL) return;
    GCState *g = activeGC();
    if (g == NULL) {
        fprintf(out, "gc: not initialised\n");
        return;
    }

    double totalMs = g->totalPauseSeconds * 1000.0;
    double averageMs = g->collections > 0 ? totalMs / (double)g->collections : 0.0;

    fprintf(out, "gc statistics:\n");
    fprintf(out, "  collections     : %llu\n", (unsigned long long)g->collections);
    fprintf(out, "  live bytes      : %zu\n", gcLiveBytes(g));
    fprintf(out, "  next collection : %zu\n", g->nextGC);
    fprintf(out, "  total freed     : %llu bytes\n",
            (unsigned long long)g->totalFreed);
    fprintf(out, "  total pause     : %.3f ms\n", totalMs);
    fprintf(out, "  average pause   : %.3f ms\n", averageMs);
#ifdef JAI_ALLOC_CENSUS
    fprintf(out, "  marked total    : %llu\n", (unsigned long long)jaiGCMarked);
    fprintf(out, "  swept total     : %llu\n", (unsigned long long)jaiGCSwept);
    fprintf(out, "  swept dead      : %llu\n", (unsigned long long)jaiGCSweptDead);
    fprintf(out, "  mark ms         : %.3f\n", jaiGCMarkSec * 1000.0);
    fprintf(out, "    root-scan ms  : %.3f\n", jaiGCRootSec * 1000.0);
    fprintf(out, "    trace ms      : %.3f\n", jaiGCTraceSec * 1000.0);
    fprintf(out, "  intern ms       : %.3f\n", jaiGCInternSec * 1000.0);
    fprintf(out, "  sweep ms        : %.3f\n", jaiGCSweepSec * 1000.0);
#endif
    fprintf(out, "  gray capacity   : %d\n", g->grayCapacity);
    fprintf(out, "  temp roots      : %d\n", g->tempRootCount);
}
