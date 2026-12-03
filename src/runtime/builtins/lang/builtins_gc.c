// builtins_gc.c: the collector's natives: collection, statistics, pause budgets and no-allocation regions.

#include "runtime/runtime.h"
#include "runtime/builtins/io/builtins_io.h"

#include "vm/gc.h"

static size_t heapBytes(void) {
    return jaiAllocatedBytes();
}

static bool nGcCollect(int argc, Value *args, Value *out) {
    (void)argc;
    (void)args;
    size_t before = heapBytes();
    jaiGCCollect();
    size_t after = heapBytes();
    *out = INT_VAL(after < before ? (int64_t)(before - after) : 0);
    return true;
}

static bool nGcStats(int argc, Value *args, Value *out) {
    (void)argc;
    (void)args;
    GCState *gc = vm.gc;

    ObjDict *stats = jaiDictNew();
    jaiGCPushRoot(OBJ_VAL(stats));
    jaiIODictPut(stats, "bytes_allocated", INT_VAL((int64_t)heapBytes()));
    jaiIODictPut(stats, "next_gc", INT_VAL(gc != NULL ? (int64_t)gc->nextGC : 0));
    jaiIODictPut(stats, "min_heap", INT_VAL(gc != NULL ? (int64_t)gc->minHeap : 0));
    jaiIODictPut(stats, "grow_factor", FLOAT_VAL(gc != NULL ? gc->growFactor : 0.0));
    jaiIODictPut(stats, "collections", INT_VAL(gc != NULL ? (int64_t)gc->collections : 0));
    jaiIODictPut(stats, "total_freed", INT_VAL(gc != NULL ? (int64_t)gc->totalFreed : 0));
    jaiIODictPut(stats, "pause_seconds",
            FLOAT_VAL(gc != NULL ? gc->totalPauseSeconds : 0.0));
    jaiIODictPut(stats, "temp_roots", INT_VAL(gc != NULL ? gc->tempRootCount : 0));
    jaiIODictPut(stats, "enabled", BOOL_VAL(gc != NULL ? gc->enabled : false));
    jaiIODictPut(stats, "stress", BOOL_VAL(gc != NULL ? gc->stress : false));
    unsigned every = 0;
    if (gc != NULL && gc->stress) {
        every = gc->stressEvery ? gc->stressEvery : vm.gcStressEvery;
        if (every == 0) every = 1;
    }
    jaiIODictPut(stats, "stress_every", INT_VAL((int64_t)every));
    jaiGCPopRoot();

    *out = OBJ_VAL(stats);
    return true;
}

static bool nGcDisable(int argc, Value *args, Value *out) {
    (void)argc;
    (void)args;
    jaiGCEnable(false);
    *out = NULL_VAL;
    return true;
}

static bool nGcEnable(int argc, Value *args, Value *out) {
    (void)argc;
    (void)args;
    jaiGCEnable(true);
    *out = NULL_VAL;
    return true;
}

static bool nGcPauseBudget(int argc, Value *args, Value *out) {
    (void)argc;
    int64_t us;
    if (!jaiArgInt(args[0], 1, "gc_pause_budget", &us)) return false;
    if (us < 0 || us > 1000000000)
        return jaiThrow(vm.cValueError, "gc_pause_budget(): %lld microseconds is out of range",
                        (long long)us);
    jaiGCSetBudget((uint64_t)us * 1000u);
    *out = NULL_VAL;
    return true;
}

static bool nGcRtStats(int argc, Value *args, Value *out) {
    (void)argc;
    (void)args;
    GCState *gc = vm.gc;
    if (gc == NULL) return jaiThrow(vm.cRuntimeError, "gc_rt_stats(): no collector");
    ObjDict *stats = jaiDictNew();
    jaiGCPushRoot(OBJ_VAL(stats));
    jaiIODictPut(stats, "collections", INT_VAL((int64_t)gc->collections));
    jaiIODictPut(stats, "incremental", INT_VAL((int64_t)gc->incCycles));
    jaiIODictPut(stats, "pauses", INT_VAL((int64_t)gc->pauses));
    jaiIODictPut(stats, "slices", INT_VAL((int64_t)gc->slices));
    jaiIODictPut(stats, "overruns", INT_VAL((int64_t)gc->overruns));
    jaiIODictPut(stats, "max_pause_us", FLOAT_VAL((double)gc->maxPauseNs / 1000.0));
    jaiIODictPut(stats, "max_pause_cpu_us", FLOAT_VAL((double)gc->maxPauseCpuNs / 1000.0));
    jaiIODictPut(stats, "p99_pause_us",
                 FLOAT_VAL((double)jaiGCPauseQuantile(gc, 0.99) / 1000.0));
    jaiIODictPut(stats, "total_pause_us", FLOAT_VAL((double)gc->totalPauseNs / 1000.0));
    jaiIODictPut(stats, "budget_us", INT_VAL((int64_t)(gc->budgetNs / 1000u)));
    jaiIODictPut(stats, "marking", BOOL_VAL(gc->phase != JAI_GC_IDLE));
    jaiGCPopRoot();
    *out = OBJ_VAL(stats);
    return true;
}

static bool nGcResetStats(int argc, Value *args, Value *out) {
    (void)argc;
    (void)args;
    GCState *gc = vm.gc;
    if (gc != NULL) {
        gc->pauses = gc->slices = gc->overruns = 0;
        gc->maxPauseNs = gc->maxPauseCpuNs = gc->totalPauseNs = 0;
        memset(gc->pauseHist, 0, sizeof gc->pauseHist);
    }
    *out = NULL_VAL;
    return true;
}

static bool nGcNoAllocBegin(int argc, Value *args, Value *out) {
    (void)argc;
    (void)args;
    jaiGCNoAllocBegin();
    *out = NULL_VAL;
    return true;
}

static bool nGcNoAllocEnd(int argc, Value *args, Value *out) {
    (void)argc;
    (void)args;
    *out = NULL_VAL;
    return jaiGCNoAllocEnd(true);
}

static bool nGcNoAlloc(int argc, Value *args, Value *out) {
    (void)argc;
    jaiGCNoAllocBegin();
    bool ok = jaiCallValue(args[0], 0, NULL, out);
    return jaiGCNoAllocEnd(ok) && ok;
}

static bool nGcBindErrors(int argc, Value *args, Value *out) {
    (void)argc;
    if (!IS_CLASS(args[0]))
        return jaiThrow(vm.cTypeError, "gc_bind_errors() expects a class");
    vm.cNoAllocError = AS_CLASS(args[0]);
    *out = NULL_VAL;
    return true;
}

void jaiRegisterGCPrimitives(void) {
    jaiDefineNative("__prim__.gc_collect",   nGcCollect,  0, 0);
    jaiDefineNative("__prim__.gc_stats",     nGcStats,    0, 0);
    jaiDefineNative("__prim__.gc_disable",   nGcDisable,  0, 0);
    jaiDefineNative("__prim__.gc_enable",    nGcEnable,   0, 0);
    jaiDefineNative("__prim__.gc_pause_budget",   nGcPauseBudget,  1, 1);
    jaiDefineNative("__prim__.gc_rt_stats",       nGcRtStats,      0, 0);
    jaiDefineNative("__prim__.gc_reset_stats",    nGcResetStats,   0, 0);
    jaiDefineNative("__prim__.gc_no_alloc_begin", nGcNoAllocBegin, 0, 0);
    jaiDefineNative("__prim__.gc_no_alloc_end",   nGcNoAllocEnd,   0, 0);
    jaiDefineNative("__prim__.gc_no_alloc",       nGcNoAlloc,      1, 1);
    jaiDefineNative("__prim__.gc_bind_errors",    nGcBindErrors,   1, 1);
}
