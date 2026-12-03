// arm64 JIT map and filter runs that drive a list through a one-argument body, using its kernel when one compiled.

#include "vm/jit/jit.h"

#include "vm/jit/jit_arm64.h"
#include "vm/jit/jit_field_read.h"
#include "vm/bytecode/verify.h"
#include "vm/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <string.h>
#include "vm/jit/jit_internal.h"
#include "vm/jit/jit_marshal_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

bool jaiMapRunOn(void) {
    return true;
}

static JAI_NOINLINE int mapRunBailed(JaiPreparedFn1 *p, ObjList *dst,
                                     JitResult r, Value *base, int frameBase,
                                     int i, bool *ok) {
    Value mapped;
    JaiJitOutcome outcome = jitResultOut(p->fn, r, base);
    bool good;
    if (outcome == JAI_JIT_DONE) {
        mapped = base[0];
        good = true;
    } else if (outcome == JAI_JIT_ERROR) {
        good = false;
    } else if (outcome == JAI_JIT_DEOPT) {
        good = jaiFinishJitDeopt1(p->closure, base, frameBase, &mapped);
    } else {
        good = callFn1Rerun(base, &mapped);
    }
    vm.stackTop = base;
    if (!good) {
        *ok = false;
        return i;
    }
    if (JAI_LIKELY(dst->count < dst->capacity)) {
        jaiListPut(dst, dst->count++, mapped);
    } else {
        jaiGCPushRoot(mapped);
        jaiListPush(dst, mapped);
        jaiGCPopRoot();
    }
    dst->version++;
    if (vm.hasException) *ok = false;
    return i + 1;
}

JAI_INLINE JitResult callRunBody(const JaiPreparedFn1 *p, void *entry,
                                 int64_t a0) {
    if (p->nargs == 1) return ((Fn1)(uintptr_t)entry)(a0);
    return ((Fn2)(uintptr_t)entry)(a0, (int64_t)(uintptr_t)p->closure);
}

static bool mapRunTightOn(void) {
    return true;
}

typedef struct {
    ObjFunction *fn;
    uint8_t     *jitFunc;
    uint8_t     *kernel;
    uint32_t     mv;
    uint8_t      kind;
    uint8_t      compiles;
} MapKernelSlot;
static _Thread_local MapKernelSlot *gMapKernels;
static _Thread_local uint32_t       gMapKernelCap;
static _Thread_local uint32_t       gMapKernelCount;

#define MAP_KERNEL_COMPILES 4

#define MAP_KERNEL_MIN 16

static uint32_t mapKernelHash(const ObjFunction *fn, uint8_t kind) {
    uint64_t h = ((uint64_t)(uintptr_t)fn >> 4) ^ ((uint64_t)kind << 56);
    h *= 0x9E3779B97F4A7C15ull;
    return (uint32_t)(h >> 32);
}

void jitMapKernelsRelease(void) {
    free(gMapKernels);
    gMapKernels = NULL;
    gMapKernelCap = gMapKernelCount = 0;
}

static MapKernelSlot *mapKernelSlot(ObjFunction *fn, uint8_t kind) {
    if ((gMapKernelCount + 1) * 2 > gMapKernelCap) {
        uint32_t cap = gMapKernelCap ? gMapKernelCap * 2 : 64;
        MapKernelSlot *t = calloc(cap, sizeof *t);
        if (t == NULL) return NULL;
        for (uint32_t i = 0; i < gMapKernelCap; i++) {
            MapKernelSlot *o = &gMapKernels[i];
            if (o->fn == NULL) continue;
            uint32_t j = mapKernelHash(o->fn, o->kind) & (cap - 1);
            while (t[j].fn != NULL) j = (j + 1) & (cap - 1);
            t[j] = *o;
        }
        free(gMapKernels);
        gMapKernels = t;
        gMapKernelCap = cap;
    }
    uint32_t j = mapKernelHash(fn, kind) & (gMapKernelCap - 1);
    for (;;) {
        MapKernelSlot *s = &gMapKernels[j];
        if (s->fn == fn && s->kind == kind) return s;
        if (s->fn == NULL) {
            s->fn = fn;
            s->kind = kind;
            s->jitFunc = NULL;
            s->kernel = NULL;
            s->compiles = 0;
            s->mv = 0;
            gMapKernelCount++;
            return s;
        }
        j = (j + 1) & (gMapKernelCap - 1);
    }
}

static uint8_t *mapKernelFor(JaiPreparedFn1 *p, Value *base, uint8_t kind) {
    ObjFunction *fn = p->fn;
    MapKernelSlot *s = mapKernelSlot(fn, kind);
    if (s == NULL) return NULL;
    if (s->compiles > 0 && s->jitFunc == fn->jitFunc &&
        s->mv == p->moduleVersion) {
        return s->kernel;
    }
    uint8_t *k = NULL;
    if (s->compiles < MAP_KERNEL_COMPILES) {
        s->compiles++;
        k = jaiJitCompileMapKernel(p->closure, base, kind);
    } else if (getenv("JAI_JIT_WHY")) {
        fprintf(stderr, "[jit] map kernel for %s: out of compiles\n",
                jitFnLabel(fn));
    }
    s->jitFunc = fn->jitFunc;
    s->mv = p->moduleVersion;
    s->kernel = k;
    return k;
}

static int mapRunKernel(JaiPreparedFn1 *p, ObjList *src, int from,
                        ObjList *dst, bool *ok, Value *base, int frameBase,
                        SlotKind pk, SlotKind rk, uint8_t rawStg,
                        bool *took) {
    *took = false;
    if (rk != SLOT_INT && rk != SLOT_FLOAT) return from;
    uint8_t want = pk == SLOT_INT ? (uint8_t)LIST_STORE_I64
                                  : (uint8_t)LIST_STORE_F64;
    if (p->nargs != 1 || src->stg != want || dst->stg != rawStg ||
        dst->count != from ||
        dst->capacity < src->count || src->count - from < MAP_KERNEL_MIN ||
        p->fn->jitFunc != p->entry ||
        p->fn->module->version != p->moduleVersion ||
        !jaiJitMapKernelOn()) {
        return from;
    }
    uint8_t *kernel = mapKernelFor(p, base, (uint8_t)rk);
    if (kernel == NULL) return from;
    *took = true;
    gJitMapRun.src = src->items;
    gJitMapRun.dst = dst->items;
    gJitMapRun.i = from;
    gJitMapRun.n = src->count;
    JitResult r = ((Fn1)(uintptr_t)kernel)(0);
    int at = (int)gJitMapRun.i;
    dst->count = at;
    dst->version++;
    if (JAI_LIKELY(r.bailed == 0)) {
        vm.stackTop = base;
        return at;
    }
    memcpy(&base[1].as, &((const int64_t *)src->items)[at], sizeof(int64_t));
    return mapRunBailed(p, dst, r, base, frameBase, at, ok);
}

JAI_INLINE int mapRunLoop(JaiPreparedFn1 *p, ObjList *src, int from,
                          ObjList *dst, bool *ok, Value *base,
                          SlotKind pk, SlotKind rk, uint8_t rawStg) {
    ObjFunction *fn = p->fn;
    void *entry = p->entry;
    uint32_t mv = p->moduleVersion;
    int frameBase = vm.frameCount;
    bool took;
    int k = mapRunKernel(p, src, from, dst, ok, base, frameBase, pk, rk,
                         rawStg, &took);
    if (took) return k;
    int i = from;
    for (; i < src->count; i++) {
        if (JAI_UNLIKELY(fn->jitFunc != entry ||
                         fn->module->version != mv)) {
            break;
        }
        int64_t a0;
        uint8_t stg = src->stg;
        if (pk == SLOT_INT && stg == (uint8_t)LIST_STORE_I64) {
            a0 = ((const int64_t *)src->items)[i];
        } else if (pk == SLOT_FLOAT && stg == (uint8_t)LIST_STORE_F64) {
            memcpy(&a0, &((const double *)src->items)[i], sizeof a0);
        } else if (stg == (uint8_t)LIST_STORE_BOXED) {
            Value v = ((const Value *)src->items)[i];
            if (pk == SLOT_INT ? !IS_INT(v) : !IS_FLOAT(v)) break;
            memcpy(&a0, &v.as, sizeof a0);
        } else {
            break;
        }
        base[1].as.integer = a0;
        JitResult r = callRunBody(p, entry, a0);
        if (JAI_UNLIKELY(r.bailed != 0)) {
            dst->version++;
            return mapRunBailed(p, dst, r, base, frameBase, i, ok);
        }
        int at = dst->count;
        if (JAI_LIKELY(at < dst->capacity && dst->stg == rawStg)) {
            if (rk == SLOT_INT) {
                ((int64_t *)dst->items)[at] = r.value;
            } else if (rk == SLOT_FLOAT) {
                memcpy(&((double *)dst->items)[at], &r.value, sizeof(double));
            } else {
                ((uint8_t *)dst->items)[at] = r.value != 0;
            }
            dst->count = at + 1;
        } else {
            Value mapped;
            if (rk == SLOT_INT) {
                mapped = INT_VAL(r.value);
            } else if (rk == SLOT_FLOAT) {
                double d;
                memcpy(&d, &r.value, sizeof d);
                mapped = FLOAT_VAL(d);
            } else {
                mapped = BOOL_VAL(r.value != 0);
            }
            if (at < dst->capacity) {
                jaiListPut(dst, dst->count++, mapped);
            } else {
                jaiListPush(dst, mapped);
            }
        }
        if (JAI_UNLIKELY(vm.hasException)) {
            dst->version++;
            vm.stackTop = base;
            *ok = false;
            return i + 1;
        }
    }
    dst->version++;
    vm.stackTop = base;
    return i;
}

int jaiMapPreparedFn1Run(JaiPreparedFn1 *p, ObjList *src, int from,
                         ObjList *dst, bool *ok) {
    *ok = true;
    if (!p->flat) return from;
    ObjFunction *fn = p->fn;
    if (fn->jitArgBase != 1) return from;
    SlotKind pk = (SlotKind)fn->jitParamKind[0];
    SlotKind rk = (SlotKind)p->returnKind;
    if (pk != SLOT_INT && pk != SLOT_FLOAT) return from;
    if (rk != SLOT_INT && rk != SLOT_FLOAT && rk != SLOT_BOOL) return from;
    void *entry = p->entry;
    uint32_t mv = p->moduleVersion;
    uint8_t rawStg = rk == SLOT_INT   ? (uint8_t)LIST_STORE_I64
                   : rk == SLOT_FLOAT ? (uint8_t)LIST_STORE_F64
                                      : (uint8_t)LIST_STORE_U8;
    (void)jaiListShapeFor(dst, rawStg);
    Value *base = vm.stackTop;
    if (base > p->limit) return from;
    base[0] = p->callee;
    base[1] = pk == SLOT_INT ? INT_VAL(0) : FLOAT_VAL(0.0);
    vm.stackTop = base + 2;

    if (mapRunTightOn()) {
        if (pk == SLOT_INT) {
            if (rk == SLOT_INT) {
                return mapRunLoop(p, src, from, dst, ok, base, SLOT_INT,
                                  SLOT_INT, (uint8_t)LIST_STORE_I64);
            }
            if (rk == SLOT_FLOAT) {
                return mapRunLoop(p, src, from, dst, ok, base, SLOT_INT,
                                  SLOT_FLOAT, (uint8_t)LIST_STORE_F64);
            }
            return mapRunLoop(p, src, from, dst, ok, base, SLOT_INT,
                              SLOT_BOOL, (uint8_t)LIST_STORE_U8);
        }
        if (rk == SLOT_INT) {
            return mapRunLoop(p, src, from, dst, ok, base, SLOT_FLOAT,
                              SLOT_INT, (uint8_t)LIST_STORE_I64);
        }
        if (rk == SLOT_FLOAT) {
            return mapRunLoop(p, src, from, dst, ok, base, SLOT_FLOAT,
                              SLOT_FLOAT, (uint8_t)LIST_STORE_F64);
        }
        return mapRunLoop(p, src, from, dst, ok, base, SLOT_FLOAT,
                          SLOT_BOOL, (uint8_t)LIST_STORE_U8);
    }

    int i = from;
    for (; i < src->count; i++) {
        if (JAI_UNLIKELY(fn->jitFunc != entry ||
                         fn->module->version != mv)) {
            break;
        }
        int64_t a0;
        uint8_t stg = src->stg;
        if (stg == (uint8_t)LIST_STORE_I64 && pk == SLOT_INT) {
            a0 = ((const int64_t *)src->items)[i];
        } else if (stg == (uint8_t)LIST_STORE_F64 && pk == SLOT_FLOAT) {
            memcpy(&a0, &((const double *)src->items)[i], sizeof a0);
        } else if (stg == (uint8_t)LIST_STORE_BOXED) {
            Value v = ((const Value *)src->items)[i];
            if (pk == SLOT_INT ? !IS_INT(v) : !IS_FLOAT(v)) break;
            memcpy(&a0, &v.as, sizeof a0);
        } else {
            break;
        }
        base[1].as.integer = a0;
        int frameBase = vm.frameCount;
        JitResult r = callRunBody(p, entry, a0);
        Value mapped;
        if (JAI_LIKELY(r.bailed == 0)) {
            if (rk == SLOT_INT) {
                mapped = INT_VAL(r.value);
            } else if (rk == SLOT_FLOAT) {
                double d;
                memcpy(&d, &r.value, sizeof d);
                mapped = FLOAT_VAL(d);
            } else {
                mapped = BOOL_VAL(r.value != 0);
            }
        } else {
            return mapRunBailed(p, dst, r, base, frameBase, i, ok);
        }
        int at = dst->count;
        if (JAI_LIKELY(at < dst->capacity &&
                       dst->stg == (uint8_t)LIST_STORE_BOXED)) {
            ((Value *)dst->items)[at] = mapped;
            dst->count = at + 1;
        } else if (at < dst->capacity && dst->stg == rawStg) {
            jaiListSetRaw(dst, at, mapped);
            dst->count = at + 1;
        } else if (at < dst->capacity) {
            jaiListPut(dst, dst->count++, mapped);
        } else {
            jaiListPush(dst, mapped);
        }
        dst->version++;
        if (JAI_UNLIKELY(vm.hasException)) {
            vm.stackTop = base;
            *ok = false;
            return i + 1;
        }
    }
    vm.stackTop = base;
    return i;
}

static JAI_NOINLINE int filterRunBailed(JaiPreparedFn1 *p, ObjList *dst,
                                        JitResult r, Value *base,
                                        int frameBase, int i, Value item,
                                        bool *ok) {
    Value verdict;
    JaiJitOutcome outcome = jitResultOut(p->fn, r, base);
    bool good;
    if (outcome == JAI_JIT_DONE) {
        verdict = base[0];
        good = true;
    } else if (outcome == JAI_JIT_ERROR) {
        good = false;
    } else if (outcome == JAI_JIT_DEOPT) {
        good = jaiFinishJitDeopt1(p->closure, base, frameBase, &verdict);
    } else {
        good = callFn1Rerun(base, &verdict);
    }
    vm.stackTop = base;
    if (good && !IS_BOOL(verdict)) {
        (void)jaiThrow(vm.cTypeError,
                       "list.filter(): the predicate must return "
                       "bool, not %s", jaiTypeNameStatic(verdict));
        good = false;
    }
    if (!good) {
        *ok = false;
        return i;
    }
    if (AS_BOOL(verdict)) jaiListPush(dst, item);
    if (vm.hasException) *ok = false;
    return i + 1;
}

static int filterRunKernel(JaiPreparedFn1 *p, ObjList *src, int from,
                           ObjList *dst, bool *ok, Value *base,
                           SlotKind pk, bool *took) {
    *took = false;
    uint8_t want = pk == SLOT_INT ? (uint8_t)LIST_STORE_I64
                                  : (uint8_t)LIST_STORE_F64;
    if (p->nargs != 1 || src->stg != want ||
        src->count - from < MAP_KERNEL_MIN ||
        p->fn->jitFunc != p->entry ||
        p->fn->module->version != p->moduleVersion ||
        !jaiJitMapKernelOn()) {
        return from;
    }
    uint8_t *kernel = mapKernelFor(p, base, (uint8_t)SLOT_BOOL);
    if (kernel == NULL) return from;
    if (!jaiListShapeFor(dst, want)) return from;
    int need = dst->count + (src->count - from);
    if (need > dst->capacity) jaiListReserve(dst, need);
    if (dst->capacity < need || dst->stg != want) return from;
    *took = true;
    int frameBase = vm.frameCount;
    gJitMapRun.src = src->items;
    gJitMapRun.dst = dst->items;
    gJitMapRun.i = from;
    gJitMapRun.n = src->count;
    gJitMapRun.j = dst->count;
    JitResult r = ((Fn1)(uintptr_t)kernel)(0);
    int at = (int)gJitMapRun.i;
    dst->count = (int)gJitMapRun.j;
    dst->version++;
    if (JAI_LIKELY(r.bailed == 0)) {
        vm.stackTop = base;
        if (dst->capacity - dst->count > 1024 &&
            dst->capacity > 2 * dst->count) {
            size_t w = jaiListStoreWidth(dst->stg);
            dst->items = jaiRealloc(dst->items, w * (size_t)dst->capacity,
                                    w * (size_t)dst->count);
            dst->capacity = dst->count;
        }
        return at;
    }
    int64_t bits = ((const int64_t *)src->items)[at];
    Value item;
    if (pk == SLOT_INT) {
        item = INT_VAL(bits);
    } else {
        double d;
        memcpy(&d, &bits, sizeof d);
        item = FLOAT_VAL(d);
    }
    base[1].as.integer = bits;
    return filterRunBailed(p, dst, r, base, frameBase, at, item, ok);
}

int jaiFilterPreparedFn1(JaiPreparedFn1 *p, ObjList *src, int from,
                         ObjList *dst, bool *ok) {
    *ok = true;
    if (!p->flat || p->returnKind != (uint8_t)SLOT_BOOL) {
        return from;
    }
    ObjFunction *fn = p->fn;
    if (fn->jitArgBase != 1) return from;
    SlotKind pk = (SlotKind)fn->jitParamKind[0];
    if (pk != SLOT_INT && pk != SLOT_FLOAT) return from;
    void *entry = p->entry;
    uint32_t mv = p->moduleVersion;
    Value *base = vm.stackTop;
    if (base > p->limit) return from;
    base[0] = p->callee;
    base[1] = pk == SLOT_INT ? INT_VAL(0) : FLOAT_VAL(0.0);
    vm.stackTop = base + 2;

    if (mapRunTightOn()) {
        bool took;
        int k = filterRunKernel(p, src, from, dst, ok, base, pk, &took);
        if (took) return k;
    }

    int i = from;
    for (; i < src->count; i++) {
        if (JAI_UNLIKELY(fn->jitFunc != entry ||
                         fn->module->version != mv)) {
            break;
        }
        Value item;
        int64_t a0;
        uint8_t stg = src->stg;
        if (stg == (uint8_t)LIST_STORE_BOXED) {
            item = ((const Value *)src->items)[i];
            if (pk == SLOT_INT ? !IS_INT(item) : !IS_FLOAT(item)) break;
        } else if (stg == (uint8_t)LIST_STORE_I64 && pk == SLOT_INT) {
            item = INT_VAL(((const int64_t *)src->items)[i]);
        } else if (stg == (uint8_t)LIST_STORE_F64 && pk == SLOT_FLOAT) {
            item = FLOAT_VAL(((const double *)src->items)[i]);
        } else {
            break;
        }
        memcpy(&a0, &item.as, sizeof a0);
        base[1].as.integer = a0;
        int frameBase = vm.frameCount;
        JitResult r = callRunBody(p, entry, a0);
        bool keep;
        if (JAI_LIKELY(r.bailed == 0)) {
            keep = r.value != 0;
        } else {
            return filterRunBailed(p, dst, r, base, frameBase, i, item, ok);
        }
        if (keep) {
            jaiListPush(dst, item);
            if (JAI_UNLIKELY(vm.hasException)) {
                vm.stackTop = base;
                *ok = false;
                return i + 1;
            }
        }
    }
    vm.stackTop = base;
    return i;
}

int jaiReduceIntRun(Value combine, ObjList *src, int from, Value *acc,
                    bool *ok) {
    *ok = true;
    if (!IS_CLOSURE(combine) || !IS_INT(*acc)) return from;
    ObjClosure *closure = AS_CLOSURE(combine);
    ObjFunction *fn = closure->fn;
    void *entry = fn->jitFunc;
    unsigned nargs = fn->jitArgCount;
    if (entry == NULL || fn->arity != 2 || fn->jitArgBase != 1 ||
        !fn->jitFuncNoWrite || fn->module == NULL ||
        fn->module->version != fn->jitFuncModuleVersion ||
        (SlotKind)fn->jitParamKind[0] != SLOT_INT ||
        (SlotKind)fn->jitParamKind[1] != SLOT_INT ||
        (SlotKind)fn->jitReturnKind != SLOT_INT ||
        (nargs != 2 &&
         (nargs != 3 || (SlotKind)fn->jitParamKind[2] != SLOT_CLOSURE))) {
        return from;
    }
    Value *base = vm.stackTop;
    if (vm.stack == NULL || base + 3 > vm.stack + JAI_STACK_MAX) return from;
    base[0] = combine;
    vm.stackTop = base + 3;
    int64_t a = AS_INT(*acc);
    int i = from;
    for (; i < src->count; i++) {
        int64_t b;
        if (src->stg == (uint8_t)LIST_STORE_I64) {
            b = ((const int64_t *)src->items)[i];
        } else if (src->stg == (uint8_t)LIST_STORE_BOXED &&
                   IS_INT(((const Value *)src->items)[i])) {
            b = AS_INT(((const Value *)src->items)[i]);
        } else {
            break;
        }
        base[1] = INT_VAL(a);
        base[2] = INT_VAL(b);
        JitResult r = nargs == 2
            ? ((Fn2)(uintptr_t)entry)(a, b)
            : ((Fn3)(uintptr_t)entry)(a, b, (int64_t)(uintptr_t)closure);
        if (JAI_UNLIKELY(r.bailed != 0)) {
            if (jitResultOut(fn, r, base) == JAI_JIT_ERROR) *ok = false;
            break;
        }
        a = r.value;
    }
    vm.stackTop = base;
    *acc = INT_VAL(a);
    return i;
}

#else

int jaiReduceIntRun(Value combine, ObjList *src, int from, Value *acc,
                    bool *ok) {
    (void)combine; (void)src; (void)acc;
    *ok = true;
    return from;
}

int jaiFilterPreparedFn1(JaiPreparedFn1 *p, ObjList *src, int from,
                         ObjList *dst, bool *ok) {
    (void)p; (void)src; (void)dst;
    *ok = true;
    return from;
}

int jaiMapPreparedFn1Run(JaiPreparedFn1 *p, ObjList *src, int from,
                         ObjList *dst, bool *ok) {
    (void)p; (void)src; (void)dst;
    *ok = true;
    return from;
}
bool jaiMapRunOn(void) { return false; }

#endif
