// Precise mark-sweep collector: root marking, tracing, sweeping and the heap growth policy.

#include <stdlib.h>
#include <time.h>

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

static void setMarking(bool on);

static GCState *activeGC(void) { return jaiGCActive != NULL ? jaiGCActive : vm.gc; }

void jaiGCSyncLimit(void) {
    const GCState *g = jaiGCActive;
    jaiGCLimit = (g != NULL && g->enabled && !jaiGCInCollect && !g->stress &&
                  g->stressSlice == 0 && !jaiNoAlloc)
                     ? (g->phase != JAI_GC_IDLE ? g->sliceAt : g->nextGC)
                     : 0;
}

static uint64_t gcNowNs(void) {
#if defined(__APPLE__)
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (uint64_t)ts.tv_sec * 1000000000u + (uint64_t)ts.tv_nsec;
#endif
}

static uint64_t gcCpuNs(void) {
    struct timespec ts;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return (uint64_t)ts.tv_sec * 1000000000u + (uint64_t)ts.tv_nsec;
}

static void recordPause(GCState *g, uint64_t ns) {
    uint64_t now = gcCpuNs();
    uint64_t cpu = now > g->pauseCpuStart ? now - g->pauseCpuStart : 0;
    if (cpu > g->maxPauseCpuNs) g->maxPauseCpuNs = cpu;
    g->pauses++;
    g->totalPauseNs += ns;
    if (ns > g->maxPauseNs) g->maxPauseNs = ns;
    uint64_t us = ns / 1000u;
    g->pauseHist[us < JAI_GC_HIST ? us : JAI_GC_HIST - 1]++;
}

uint64_t jaiGCPauseQuantile(const GCState *g, double q) {
    if (g == NULL || g->pauses == 0) return 0;
    uint64_t want = (uint64_t)((double)g->pauses * q);
    if (want >= g->pauses) want = g->pauses - 1;
    uint64_t seen = 0;
    for (int i = 0; i < JAI_GC_HIST; i++) {
        seen += g->pauseHist[i];
        if (seen > want) return (uint64_t)(i + 1) * 1000u;
    }
    return g->maxPauseNs;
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

static unsigned incrementalStressSlice(void) {
    const char *s = getenv("JAITHON_GC_INCREMENTAL_STRESS");
    if (s == NULL || s[0] == '\0' || s[0] == '0') return 0;
    long n = strtol(s, NULL, 10);
    return n > 1 ? (unsigned)n : 8u;
}

void jaiGCInit(GCState *gc) {
    if (gc == NULL) JAI_PANIC("jaiGCInit: NULL collector state");

    memset(gc, 0, sizeof *gc);
    gc->stressSlice = incrementalStressSlice();
    gc->stressGap = 64;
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

    gc->phase = JAI_GC_IDLE;
    setMarking(false);
    free(gc->partial);
    gc->partial = NULL;
    gc->partialCount = gc->partialCapacity = 0;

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
_Thread_local bool jaiGCVerifying;
#endif

JAI_INLINE void markObjectInline(Obj *obj) {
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

void jaiGCMarkObject(Obj *obj) {
#ifdef JAI_GC_VERIFY
    if (jaiGCVerifying) {
        if (obj != NULL) jaiGCVerifyVisit(obj);
        return;
    }
#endif
    markObjectInline(obj);
}

void jaiGCMarkValue(Value v) { jaiGCMarkVal(v); }

void jaiGCMarkArray(const ValueArray *a) {
    if (a == NULL || a->data == NULL) return;
    for (int i = 0; i < a->count; i++) jaiGCMarkVal(a->data[i]);
}

JAI_INLINE void markValues(const Value *values, int count) {
    if (values == NULL) return;
#ifdef JAI_GC_VERIFY
    for (int i = 0; i < count; i++) jaiGCMarkVal(values[i]);
#else
    for (int i = 0; i < count; i++)
        if (IS_OBJ(values[i])) markObjectInline(AS_OBJ(values[i]));
#endif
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

JAI_INLINE void blackenObject(Obj *obj) {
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
        vm.cIsolateError, vm.cChannelClosed, vm.cNoAllocError,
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

static JAI_NOINLINE void blackenOne(Obj *obj) { blackenObject(obj); }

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
        blackenOne(o);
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

#ifdef JAI_GC_VERIFY
static _Thread_local uint64_t sVerifyNs;
static _Thread_local uint64_t sVerifyCpuNs;
static _Thread_local Obj **sVerStack;
static _Thread_local size_t sVerCount, sVerCap;
static _Thread_local Obj **sVerSet;
static _Thread_local size_t sVerSetCount, sVerSetCap;
static _Thread_local const Obj *sVerParent;

static bool verSetAdd(Obj *o) {
    if ((sVerSetCount + 1) * 2 > sVerSetCap) {
        size_t cap = sVerSetCap ? sVerSetCap * 2 : 4096;
        Obj **grown = calloc(cap, sizeof *grown);
        if (grown == NULL) JAI_PANIC("gc verify: out of memory");
        for (size_t i = 0; i < sVerSetCap; i++) {
            Obj *e = sVerSet[i];
            if (e == NULL) continue;
            size_t j = ((uintptr_t)e >> 4) * 0x9E3779B97F4A7C15ull & (cap - 1);
            while (grown[j] != NULL) j = (j + 1) & (cap - 1);
            grown[j] = e;
        }
        free(sVerSet);
        sVerSet = grown;
        sVerSetCap = cap;
    }
    size_t j = ((uintptr_t)o >> 4) * 0x9E3779B97F4A7C15ull & (sVerSetCap - 1);
    while (sVerSet[j] != NULL) {
        if (sVerSet[j] == o) return false;
        j = (j + 1) & (sVerSetCap - 1);
    }
    sVerSet[j] = o;
    sVerSetCount++;
    return true;
}

void jaiGCVerifyVisit(Obj *obj) {
    const char *from = sVerParent != NULL ? jaiObjTypeName(sVerParent->type) : "root";
    if (obj->isMarked != jaiGCEpoch)
        JAI_PANIC("gc verify: a white %s is reachable from a %s at the end of marking",
                  jaiObjTypeName(obj->type), from);
    if (jaiInPageSpace(obj)) {
        uintptr_t a = (uintptr_t)obj;
        const JaiPage *pg = (const JaiPage *)(a & ~(uintptr_t)(JAI_PAGE_BYTES - 1));
        unsigned gr = (unsigned)((a >> 4) & (JAI_PAGE_GRAINS - 1));
        if ((pg->mark[gr >> 6] & ((uint64_t)1 << (gr & 63u))) == 0)
            JAI_PANIC("gc verify: a marked %s reachable from a %s has no page mark bit",
                      jaiObjTypeName(obj->type), from);
    }
    if (!verSetAdd(obj)) return;
    if (sVerCount == sVerCap) {
        sVerCap = sVerCap ? sVerCap * 2 : 4096;
        sVerStack = realloc(sVerStack, sVerCap * sizeof *sVerStack);
        if (sVerStack == NULL) JAI_PANIC("gc verify: out of memory");
    }
    sVerStack[sVerCount++] = obj;
}

static void verifyReachable(GCState *g) {
    uint64_t started = gcNowNs();
    uint64_t startedCpu = gcCpuNs();
    jaiGCVerifying = true;
    sVerParent = NULL;
    markRoots(g);
    while (sVerCount > 0) {
        Obj *o = sVerStack[--sVerCount];
        sVerParent = o;
        if (o->type == OBJ_STRING && ((ObjString *)o)->owner != NULL)
            jaiGCVerifyVisit((Obj *)((ObjString *)o)->owner);
        blackenOne(o);
    }
    jaiGCVerifying = false;
    free(sVerSet);
    sVerSet = NULL;
    sVerSetCount = sVerSetCap = 0;
    sVerifyNs += gcNowNs() - started;
    sVerifyCpuNs += gcCpuNs() - startedCpu;
}
#endif

#define JAI_GC_CHUNK 128

static void purgeWeak(bool internDone) {
    JaiTable *interned = jaiInternTable();
    if (interned != NULL && !internDone) jaiTableRemoveWhite(interned);
    jaiMethodCacheRemoveWhite();
    jaiShapeCacheRemoveWhite();
    jaiFmtMemoClear();
}

static void reserveGrayFor(GCState *g, int want) {
    if (want <= g->grayCapacity) return;
    Obj **grown = realloc(g->grayStack, sizeof(Obj *) * (size_t)want);
    if (grown == NULL) return;
    g->grayStack = grown;
    g->grayCapacity = want;
}

static void reserveGray(GCState *g) {
    if (g->grayCapacity >= sGrayHighWater) return;
    int want = sGrayHighWater <= JAI_GC_GRAY_MAX_PRE ? sGrayHighWater : JAI_GC_GRAY_MAX_PRE;
    if (want <= g->grayCapacity) return;
    Obj **grown = realloc(g->grayStack, sizeof(Obj *) * (size_t)want);
    if (grown == NULL) return;
    g->grayStack = grown;
    g->grayCapacity = want;
}

static JaiTable *chunkTable(Obj *o) {
    if (o->type == OBJ_DICT) return &((ObjDict *)o)->table;
    if (o->type == OBJ_SET) return &((ObjSet *)o)->table;
    return NULL;
}

static bool chunked(Obj *o) {
    if (o->type == OBJ_LIST)
        return ((ObjList *)o)->stg == LIST_STORE_BOXED && ((ObjList *)o)->count > JAI_GC_CHUNK;
    if (o->type == OBJ_MODULE)
        return ((ObjModule *)o)->globals.orderCount + ((ObjModule *)o)->exports.orderCount >
               JAI_GC_CHUNK;
    const JaiTable *t = chunkTable(o);
    return t != NULL && t->orderCount > JAI_GC_CHUNK;
}

static void pushPartial(GCState *g, Obj *o, JaiTable *t) {
    if (g->partialCount == g->partialCapacity) {
        int cap = g->partialCapacity ? g->partialCapacity * 2 : 64;
        JaiGCPartial *grown = realloc(g->partial, sizeof *grown * (size_t)cap);
        if (grown == NULL) JAI_PANIC("out of memory growing the GC partial stack");
        g->partial = grown;
        g->partialCapacity = cap;
    }
    g->partial[g->partialCount].obj = o;
    g->partial[g->partialCount].table = t;
    g->partial[g->partialCount].from = 0;
    g->partialCount++;
}

static void pushChunked(GCState *g, Obj *o) {
    if (o->type != OBJ_MODULE) {
        pushPartial(g, o, chunkTable(o));
        return;
    }
    ObjModule *m = (ObjModule *)o;
    jaiGCMark((Obj *)m->name);
    jaiGCMark((Obj *)m->path);
    jaiGCMark((Obj *)m->body);
    pushPartial(g, o, &m->exports);
    pushPartial(g, o, &m->globals);
}

static void scanPartial(GCState *g, uint64_t deadline) {
    JaiGCPartial *p = &g->partial[g->partialCount - 1];
    int at = p->from, n, stop;
    do {
        if (p->table == NULL) {
            ObjList *l = (ObjList *)p->obj;
            n = l->stg == LIST_STORE_BOXED ? l->count : 0;
            stop = at + 16 < n ? at + 16 : n;
            if (stop > at) markValues((Value *)l->items + at, stop - at);
        } else {
            JaiTable *t = (JaiTable *)p->table;
            n = t->orderCount;
            stop = at + 16 < n ? at + 16 : n;
            for (int i = at; i < stop; i++) {
                int32_t slot = t->order[i];
                if (slot < 0) continue;
                jaiGCMarkVal(t->entries[slot].key);
                jaiGCMarkVal(t->entries[slot].value);
            }
        }
        at = stop;
    } while (at < n && at - p->from < JAI_GC_CHUNK &&
             (deadline == UINT64_MAX || gcNowNs() < deadline));
    if (at >= n) g->partialCount--;
    else p->from = at;
}

static bool markSlice(GCState *g, uint64_t deadline, unsigned objects) {
    unsigned n = 0;
    for (;;) {
        unsigned step = 1;
        if (g->partialCount > 0) {
            scanPartial(g, objects != 0 ? UINT64_MAX : deadline);
            step = 8;
        } else if (g->grayCount > 0) {
            Obj *o = g->grayStack[--g->grayCount];
            if (chunked(o)) pushChunked(g, o);
            else blackenOne(o);
        } else {
            return true;
        }
        if (g->grayCount > g->grayHighWater) g->grayHighWater = g->grayCount;
        n += step;
        if (objects != 0) {
            if (n >= objects) return false;
        } else if ((step > 1 || (n & 7u) == 0) && deadline != UINT64_MAX &&
                   gcNowNs() >= deadline) {
            return false;
        }
    }
}

uint32_t jaiGCMarkers;

static void setMarking(bool on) {
    if (jaiGCMarking == on) return;
    jaiGCMarking = on;
    if (on) __atomic_fetch_add(&jaiGCMarkers, 1u, __ATOMIC_RELAXED);
    else __atomic_fetch_sub(&jaiGCMarkers, 1u, __ATOMIC_RELAXED);
}

void jaiGCShadeSlow(Value old) {
    if (IS_OBJ(old)) jaiGCMark(AS_OBJ(old));
}

void jaiGCBarrierSlow(Value old) {
    if (jaiGCMarking && IS_OBJ(old)) jaiGCMark(AS_OBJ(old));
}

void jaiGCBarrierRefSlow(const void *old) {
    if (jaiGCMarking && old != NULL) jaiGCMark((Obj *)(void *)old);
}

ObjString *jaiGCShadeHit(ObjString *s) {
    jaiGCMark((Obj *)s);
    __asm__("" : "+r"(s));
    return s;
}

void jaiGCBarrierObjSlow(Obj *obj) {
    if (jaiGCMarking && obj != NULL) blackenOne(obj);
}

static size_t sliceBytes(const GCState *g) {
    size_t b = (size_t)(g->budgetNs / 1000u) * 1024u;
    return b > ((size_t)16 << 10) ? b : ((size_t)16 << 10);
}

static void finishPause(GCState *g, uint64_t t0) {
    size_t step = sliceBytes(g);
    size_t heap = gcLiveBytes(g);
    if (g->phase == JAI_GC_MARK && heap > g->nextGC + g->nextGC / 4)
        step = heap > g->nextGC + g->nextGC / 2 ? step / 16 : step / 4;
    g->sliceAt = jaiHeapBytes > SIZE_MAX - step ? SIZE_MAX : jaiHeapBytes + step;
    jaiGCInCollect = false;
    jaiGCSyncLimit();
    uint64_t ns = gcNowNs() - t0;
#ifdef JAI_GC_VERIFY
    ns = ns > sVerifyNs ? ns - sVerifyNs : 0;
    g->pauseCpuStart += sVerifyCpuNs;
    sVerifyNs = 0;
    sVerifyCpuNs = 0;
#endif
    recordPause(g, ns);
    g->totalPauseSeconds += (double)ns * 1e-9;
}

static JAI_NOINLINE void cycleBegin(GCState *g) {
    g->pauseCpuStart = gcCpuNs();
    uint64_t t0 = gcNowNs();
    jaiGCInCollect = true;
    jaiGCSyncLimit();
    if (gcVerboseOn(g)) fprintf(stderr, "-- gc begin (incremental)\n");
    g->cycleBefore = gcLiveBytes(g);
    jaiGCEpoch = !jaiGCEpoch;
    jaiPageCollectBegin();
    reserveGrayFor(g, g->grayHighWater);
    jaiFmtMemoClear();
    markRoots(g);
    g->phase = JAI_GC_MARK;
    g->internPurged = false;
    g->internPurgeAt = 0;
    g->internPurgeOrder = 0;
    g->internPurgeEntries = NULL;
    g->incCycles++;
    g->hardLimit = g->nextGC > SIZE_MAX / 2 ? SIZE_MAX : g->nextGC * 2;
    setMarking(true);
    finishPause(g, t0);
}

static void finishMark(GCState *g) {
    markRoots(g);
    (void)markSlice(g, UINT64_MAX, 0);
    jaiPageMarkEnd();
    setMarking(false);
#ifdef JAI_GC_VERIFY
    verifyReachable(g);
#endif
    purgeWeak(g->internPurged);
    jaiPageSweepBegin();
    g->sweepLink = &g->objects;
    g->phase = JAI_GC_SWEEP;
}

static bool sweepSlice(GCState *g, uint64_t deadline, unsigned objects, size_t *pageFreed) {
    const bool epoch = jaiGCEpoch;
    unsigned n = 0;
    size_t freedBytes = 0;
    bool stop = false;
    while (g->sweepLink != NULL && !stop) {
        Obj *o = *g->sweepLink;
        if (o == NULL) {
            g->sweepLink = NULL;
            break;
        }
        if (o->isMarked == epoch) {
            g->sweepLink = &o->next;
        } else {
            *g->sweepLink = o->next;
            size_t sole = jaiObjSoleBlock(o);
            if (JAI_LIKELY(sole != 0 && jaiSmallServes(sole))) {
                jaiSmallDeleteUnaccounted(o, sole);
                freedBytes += sole;
            } else {
                jaiFreeObject(o);
            }
        }
        n++;
        if (objects != 0) stop = n >= objects;
        else if ((n & 15u) == 0 && deadline != UINT64_MAX) stop = gcNowNs() >= deadline;
    }
    jaiHeapAccountFreed(freedBytes);
    if (g->sweepLink != NULL) return false;
    for (;;) {
        if (jaiPageSweepStep(objects != 0 ? objects : 1u, pageFreed)) return true;
        if (objects != 0) return false;
        if (deadline != UINT64_MAX && gcNowNs() >= deadline) return false;
    }
}

static void cycleEnd(GCState *g, size_t pageFreed) {
    jaiHeapAccountFreed(pageFreed);
    size_t after = gcLiveBytes(g);
    g->nextGC = gcNextThreshold(g, after);
    g->collections++;
    g->totalFreed += g->cycleBefore > after ? g->cycleBefore - after : 0;
    g->phase = JAI_GC_IDLE;
    if (gcVerboseOn(g))
        fprintf(stderr, "-- gc end (incremental): %zu -> %zu bytes (next at %zu)\n",
                g->cycleBefore, after, g->nextGC);
}

static bool purgeInternSlice(GCState *g, uint64_t deadline, unsigned objects) {
    JaiTable *t = jaiInternTable();
    if (t == NULL) return true;
    if (t->entries != g->internPurgeEntries || t->orderCount < g->internPurgeOrder)
        g->internPurgeAt = 0;
    for (;;) {
        bool done = jaiTableRemoveWhiteStep(t, &g->internPurgeAt, 64);
        g->internPurgeEntries = t->entries;
        g->internPurgeOrder = t->orderCount;
        if (done) return true;
        if (objects != 0) return false;
        if (deadline != UINT64_MAX && gcNowNs() >= deadline) return false;
    }
}

static JAI_NOINLINE void gcStep(GCState *g, uint64_t budgetNs) {
    g->pauseCpuStart = gcCpuNs();
    uint64_t t0 = gcNowNs();
    jaiGCInCollect = true;
    jaiGCSyncLimit();
    g->slices++;
    unsigned objects = g->stressSlice;
    uint64_t deadline = t0 + budgetNs - budgetNs * 2u / 5u;
    bool overrun = objects == 0 && g->phase == JAI_GC_MARK && gcLiveBytes(g) > g->hardLimit;
    if (overrun) {
        g->overruns++;
        deadline = UINT64_MAX;
    }
    if (g->phase == JAI_GC_MARK) {
        if (g->grayCount != 0 || g->partialCount != 0) {
            if (markSlice(g, deadline, objects) && overrun) finishMark(g);
        } else if (!g->internPurged && !overrun) {
            g->internPurged = purgeInternSlice(g, deadline, objects);
        } else {
            finishMark(g);
        }
    } else if (g->phase == JAI_GC_SWEEP) {
        size_t pageFreed = 0;
        if (sweepSlice(g, deadline, objects, &pageFreed)) cycleEnd(g, pageFreed);
    }
    finishPause(g, t0);
}

static JAI_NOINLINE void completeCycle(GCState *g) {
    g->pauseCpuStart = gcCpuNs();
    uint64_t t0 = gcNowNs();
    jaiGCInCollect = true;
    jaiGCSyncLimit();
    if (g->phase == JAI_GC_MARK) finishMark(g);
    size_t pageFreed = 0;
    while (!sweepSlice(g, UINT64_MAX, 0, &pageFreed)) {}
    cycleEnd(g, pageFreed);
    finishPause(g, t0);
}

void jaiGCSetBudget(uint64_t budgetNs) {
    GCState *g = activeGC();
    if (g == NULL) return;
    if (budgetNs == 0 && g->phase != JAI_GC_IDLE && g->stressSlice == 0 && !jaiGCInCollect)
        completeCycle(g);
    g->budgetNs = budgetNs;
    if (budgetNs != 0) reserveGrayFor(g, JAI_GC_GRAY_INIT * 32);
    jaiGCSyncLimit();
}

void jaiGCIdle(int64_t availableNs) {
    GCState *g = activeGC();
    if (g == NULL || g->budgetNs == 0 || !g->enabled || jaiGCInCollect || jaiNoAlloc ||
        availableNs <= 0)
        return;
    uint64_t span = (uint64_t)availableNs < 4u * g->budgetNs ? (uint64_t)availableNs
                                                             : 4u * g->budgetNs;
    uint64_t end = gcNowNs() + span;
    if (g->phase == JAI_GC_IDLE) reserveGrayFor(g, 2 * g->grayHighWater);
    if (g->phase == JAI_GC_IDLE && gcLiveBytes(g) > g->nextGC / 2 &&
        gcNowNs() + g->budgetNs <= end)
        cycleBegin(g);
    while (g->phase != JAI_GC_IDLE && gcNowNs() + g->budgetNs <= end) gcStep(g, g->budgetNs);
}

static _Thread_local unsigned sNoAllocDepth;

void jaiGCNoAllocBegin(void) {
    if (sNoAllocDepth++ > 0) return;
    jaiPageNoAllocSwap(true);
    jaiNoAlloc = 1;
    jaiGCSyncLimit();
}

static void noAllocTrip(void) { jaiNoAlloc |= 2u; }

void jaiGCNoAllocResume(uint8_t saved) {
    jaiNoAlloc = saved;
    if (saved == 0) return;
    jaiPageNoAllocRearm();
    jaiGCSyncLimit();
}

static void closeRegions(void) {
    sNoAllocDepth = 0;
    jaiNoAlloc = 0;
    jaiPageNoAllocSwap(false);
    jaiGCSyncLimit();
}

bool jaiGCNoAllocRaise(void) {
    if ((jaiNoAlloc & 2u) == 0) return true;
    closeRegions();
    ObjClass *cls = vm.cNoAllocError != NULL ? vm.cNoAllocError : vm.cRuntimeError;
    return jaiThrow(cls, "allocation on the managed heap inside a no_alloc region");
}

bool jaiGCNoAllocEnd(bool raise) {
    if (sNoAllocDepth == 0) return true;
    if (raise && (jaiNoAlloc & 2u) != 0) return jaiGCNoAllocRaise();
    if (--sNoAllocDepth == 0) closeRegions();
    return true;
}

void jaiGCCollect(void) {
    GCState *g = activeGC();
    if (g == NULL || !g->enabled || jaiGCInCollect) return;
    if (g->phase != JAI_GC_IDLE) completeCycle(g);

    g->pauseCpuStart = gcCpuNs();
    uint64_t t0 = gcNowNs();
    jaiGCInCollect = true;
    jaiGCSyncLimit();
    double started = jaiClockMonotonic();
    bool verbose = gcVerboseOn(g);
    size_t before = gcLiveBytes(g);
    if (verbose) fprintf(stderr, "-- gc begin\n");

    jaiGCEpoch = !jaiGCEpoch;
    jaiPageCollectBegin();

    reserveGray(g);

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

    purgeWeak(false);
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
    recordPause(g, gcNowNs() - t0);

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
    if (JAI_UNLIKELY(jaiNoAlloc)) {
        noAllocTrip();
        return;
    }
    if (g->phase != JAI_GC_IDLE) {
        if (g->stressSlice != 0 || jaiHeapBytes > g->sliceAt || gcStressDue(g))
            gcStep(g, g->budgetNs);
        return;
    }
    if (g->stressSlice != 0) {
        if (++g->stressGapTick >= g->stressGap) {
            g->stressGapTick = 0;
            cycleBegin(g);
        }
        return;
    }
    if (gcStressDue(g) || gcLiveBytes(g) > g->nextGC) {
        if (g->budgetNs != 0) cycleBegin(g);
        else jaiGCCollect();
    }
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
