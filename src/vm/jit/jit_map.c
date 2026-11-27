/* jit_map.c -- map and filter kernels: a one-argument body compiled again with
 * the loop moved inside it, and the runs that drive a list through it. */
#include "vm/jit/jit.h"

#include "vm/jit/jit_arm64.h"
/* For jaiJitFieldReadFor: which builtins are one load from their receiver. */
#include "vm/jit/jit_field_read.h"
/* For jaiOpBranchOperandAt: says which opcodes carry a branch target. */
#include "vm/bytecode/verify.h"
#include "vm/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <string.h>
#include "vm/jit/jit_internal.h"
#include "vm/jit/jit_marshal.h"

#if (defined(__aarch64__) || defined(__arm64__))

/* ---- Map kernels -----------------------------------------------------------
 *
 * `xs.map(|x| x * 2)` runs its lambda once per element through a full call:
 * the run in jaiMapPreparedFn1Run hoists every per-callee check out of its
 * loop, but each element still pays the callee's frame, its saves, its stack
 * check and its return -- 18 instructions for a body of one multiply, and the
 * whole of what a 10M-element map costs beyond the loads and stores.
 *
 * A kernel is the same body compiled once more with the loop moved inside it.
 * The prologue runs once; then the loop head loads element `i` of
 * gJitMapRun.src into the argument register and falls into the body as a call
 * would, and every return stores its value to element `i` of gJitMapRun.dst
 * and branches back to the head instead of leaving. Every other way out --
 * a deopt, the bail block, an exception, an overflow -- leaves as it always
 * did, with `i` naming the element it was on, and the run finishes that one
 * element exactly as it finishes a bailed call.
 *
 * Only for a body that can call nothing (callsOut off for both passes), so
 * nothing inside it can collect, move, box or shrink either list, or define a
 * global: the arrays and the count are fixed for the whole kernel. The rest of
 * what is refused is everything that assumes one entry per call -- a hoisted
 * list header, a self-call, a branch back to the entry -- and a partial
 * compile, which would deoptimise on every element. */
JitMapRun gJitMapRun;
bool    gMapKernel;
uint8_t gMapKernelKind;
uint8_t *gMapKernelEntry;

void emitMapKernelNext(Emit *e, SlotKind k) {
    if (k != (SlotKind)e->mapKernelKind) {
        e->whyNot = "a map kernel returning another kind";
        return;
    }
    unsigned rI = e->mapKernelReg, rG = rI + 2u, rJ = rI + 3u;
    if (k == SLOT_BOOL) {
        /* A filter: element `i` of the source goes to element `j` of the
         * result when the verdict is true. Both are eight bytes wide. */
        emit(e, jaiA64SubsXImm(31, 0, 0));
        emit(e, jaiA64BCond(JAI_A64_EQ, 6));
        emit(e, jaiA64LdrX(JIT_SCRATCH_C, rG,
                           (unsigned)offsetof(JitMapRun, src)));
        emit(e, jaiA64LdrXRegLsl3(JIT_SCRATCH_D, JIT_SCRATCH_C, rI));
        emit(e, jaiA64LdrX(JIT_SCRATCH_C, rG,
                           (unsigned)offsetof(JitMapRun, dst)));
        emit(e, jaiA64StrXIdx(JIT_SCRATCH_D, JIT_SCRATCH_C, rJ));
        emit(e, jaiA64AddXImm(rJ, rJ, 1));
        emit(e, jaiA64AddXImm(rI, rI, 1));
        emit(e, jaiA64B(e->mapKernelHead - (int)e->count));
        return;
    }
    emit(e, jaiA64LdrX(JIT_SCRATCH_C, rG, (unsigned)offsetof(JitMapRun, dst)));
    emit(e, jaiA64StrXIdx(0, JIT_SCRATCH_C, rI));
    emit(e, jaiA64AddXImm(rI, rI, 1));
    emit(e, jaiA64B(e->mapKernelHead - (int)e->count));
}

/* JAITHON_JIT_MAP_KERNEL=0 leaves every map run calling its callee once per
 * element. */
bool jaiJitMapKernelOn(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("JAITHON_JIT_MAP_KERNEL");
        on = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return on != 0;
}

/* See above. `slotBase` is the run's window, its argument the first element;
 * `kind` the result kind every return must have: an int or a float for a
 * map, a bool for a filter (each true verdict copies the element). The
 * function's own compiled form and everything recorded about it are left
 * exactly as they were. NULL when the body does not qualify. */
uint8_t *jaiJitCompileMapKernel(ObjClosure *closure, Value *slotBase,
                                uint8_t kind) {
    ObjFunction *fn = closure->fn;
    if (kind != (uint8_t)SLOT_INT && kind != (uint8_t)SLOT_FLOAT &&
        kind != (uint8_t)SLOT_BOOL) {
        return NULL;
    }
    if (fn->upvalueCount != 0 || fn->arity != 1) return NULL;
    if (!eligible(fn)) return NULL;
    /* A kernel is an extra -- the body it copies has a compiled form of its
     * own -- so kernels share at most an eighth of the arena between them
     * and none is compiled once it is three quarters full: however many
     * lambdas a program maps, they cannot starve a body that has no other
     * form. */
    static size_t kernelBytes;
    JaiCodeArena *arena = jaiJitArena();
    if (arena == NULL || kernelBytes >= arena->capacity / 8 ||
        arena->used >= arena->capacity / 4 * 3) {
        if (getenv("JAI_JIT_WHY")) {
            fprintf(stderr, "[jit] map kernel for %s: out of arena budget\n",
                    jitFnLabel(fn));
        }
        return NULL;
    }
    size_t usedBefore = arena->used;

    uint8_t *old       = fn->jitFunc;
    uint8_t  oldArgC   = fn->jitArgCount;
    uint8_t  oldArgB   = fn->jitArgBase;
    uint8_t  oldRet    = fn->jitReturnKind;
    bool     oldRetK   = fn->jitReturnKnown;
    uint32_t oldRetS   = fn->jitReturnShape;
    bool     oldNoWr   = fn->jitFuncNoWrite;
    ObjFunction *oldBlk = fn->jitBlockedOn;
    uint8_t  oldKind[8];
    uint32_t oldShape[8];
    memcpy(oldKind,  fn->jitParamKind,  sizeof oldKind);
    memcpy(oldShape, fn->jitParamShape, sizeof oldShape);

    bool dynamic[JIT_MAX_SLOTS + 1], need[JIT_MAX_SLOTS + 1];
    bool nullable[JIT_MAX_SLOTS + 1], needNull[JIT_MAX_SLOTS + 1];
    memset(dynamic, 0, sizeof dynamic);
    memset(nullable, 0, sizeof nullable);
    memset(need, 0, sizeof need);
    memset(needNull, 0, sizeof needNull);
    gMapKernel = true;
    gMapKernelKind = kind;
    gMapKernelEntry = NULL;
    bool ok = compileFuncOnce(closure, slotBase, dynamic, need, nullable,
                              needNull, false);
    gMapKernel = false;
    uint8_t *entry = ok ? gMapKernelEntry : NULL;
    if (arena->used > usedBefore) kernelBytes += arena->used - usedBefore;

    fn->jitBlockedOn   = oldBlk;
    fn->jitFunc        = old;
    fn->jitArgCount    = oldArgC;
    fn->jitArgBase     = oldArgB;
    fn->jitReturnKind  = oldRet;
    fn->jitReturnKnown = oldRetK;
    fn->jitReturnShape = oldRetS;
    fn->jitFuncNoWrite = oldNoWr;
    memcpy(fn->jitParamKind,  oldKind,  sizeof oldKind);
    memcpy(fn->jitParamShape, oldShape, sizeof oldShape);
    if (getenv("JAI_JIT_WHY")) {
        fprintf(stderr, "[jit] map kernel for %s: %s\n", jitFnLabel(fn),
                entry != NULL ? "compiled" : "declined");
    }
    return entry;
}

/* JAITHON_MAP_RUN=0 sends every element of a map back through
 * jaiCallPreparedFn1 one call at a time. On by default. */
bool jaiMapRunOn(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("JAITHON_MAP_RUN");
        on = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return on != 0;
}

/* See vm.h. jaiCallPreparedFn1's flat path, with the loop moved inside it.
 *
 * Per element, jaiCallPreparedFn1 is a non-inlined call with five callee-saved
 * pairs to save and restore, a staleness test of four loads, a window set up
 * and torn down, and then the caller boxes the element out of the source and
 * back into the result through two storage switches. None of that depends on
 * the element. Here the window is built once and the staleness test is the two
 * compares that CAN change between elements -- a body that bails or recompiles
 * moves fn->jitFunc, and one that defines a global moves the module version --
 * so what is left per element is the load, the call and the store.
 *
 * Taken for a callee whose one parameter is an int or a float and whose result
 * is an int, a float or a bool -- the kinds whose register form is the whole
 * value. Anything else stops the run, and the caller takes that element the
 * ordinary way. The one exception is a call that comes back with a non-zero
 * verdict, which has already happened and so cannot be handed back; it is
 * finished exactly as jaiCallPreparedFn1 would finish it. */
/* The run's slow exit: a call that came back with a non-zero verdict has
 * already happened, so it is finished exactly as jaiCallPreparedFn1 would
 * finish it, stored the ordinary way, and the rest handed back to the caller,
 * which will prepare again before the next run. */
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

/* JAITHON_MAP_RUN_TIGHT=0 keeps the run's one generic loop, which decides
 * the parameter and result kinds per element, re-reads the frame count before
 * every call and bumps the result's version on every store. */
static bool mapRunTightOn(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("JAITHON_MAP_RUN_TIGHT");
        on = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return on != 0;
}

/* One loop per (parameter kind, result kind), instantiated with constants so
 * the kind switches are decided once rather than per element; the storage
 * tests stay, since the callee may box or shrink the very list being mapped.
 * What is left per element is the staleness test, the load, the call and the
 * store.
 *
 * The frame count is read once: a call that returns with a zero verdict has
 * popped every frame it pushed. The result's version is bumped once per run
 * rather than per store: nothing can be iterating a list map has not
 * returned yet. */
/* Kernels by function, so a lambda mapped many times compiles one. Keyed
 * EXACTLY on (function, result kind), in a table that grows and never
 * evicts: a direct-mapped cache let two hot lambdas that shared a slot evict
 * each other on every run, and since the arena only ever grows, each of
 * those recompiles was code space spent for good -- 24 rotating lambdas
 * filled it and switched the JIT off for the rest of the process (0.07x on
 * an unrelated hot loop; tests/lang/test_jit_map_kernel.jai).
 *
 * An entry also records the compiled form and module version it was built
 * for: a recompile or a new global makes the kernel stale with it. A stale
 * entry compiles again at most MAP_KERNEL_COMPILES times in all, and a
 * declined body is remembered as NULL and not asked again until its form
 * changes. The arena only ever grows, so a function freed and another
 * allocated at its address cannot also match on `jitFunc`; it inherits the
 * old entry's count, which can cost it a kernel, never an answer. */
typedef struct {
    ObjFunction *fn;
    uint8_t     *jitFunc;
    uint8_t     *kernel;
    uint32_t     mv;
    uint8_t      kind;
    uint8_t      compiles;
} MapKernelSlot;
static MapKernelSlot *gMapKernels;
static uint32_t       gMapKernelCap;
static uint32_t       gMapKernelCount;

/* Compiles per (function, kind) over the life of the process, as the
 * regular tier caps its attempts. */
#define MAP_KERNEL_COMPILES 4

/* Below this many elements a run calls the body per element: not worth a
 * compile for a short map, and a long one pays it once. */
#define MAP_KERNEL_MIN 16

static uint32_t mapKernelHash(const ObjFunction *fn, uint8_t kind) {
    uint64_t h = ((uint64_t)(uintptr_t)fn >> 4) ^ ((uint64_t)kind << 56);
    h *= 0x9E3779B97F4A7C15ull;
    return (uint32_t)(h >> 32);
}

/* The entry for (fn, kind), inserted empty when absent; NULL only when the
 * table cannot grow. */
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

/* As much of the run as a kernel will take, from `from`; `from` itself when
 * there is no kernel to take it. The body calls nothing, so neither list can
 * change under it: the arrays and the count are read once. Elements up to the
 * one it stopped on are stored; a stop with a verdict is that one element's
 * call, finished as any bailed call is. */
static int mapRunKernel(JaiPreparedFn1 *p, ObjList *src, int from,
                        ObjList *dst, bool *ok, Value *base, int frameBase,
                        SlotKind pk, SlotKind rk, uint8_t rawStg,
                        bool *took) {
    *took = false;
    if (rk != SLOT_INT && rk != SLOT_FLOAT) return from;
    uint8_t want = pk == SLOT_INT ? (uint8_t)LIST_STORE_I64
                                  : (uint8_t)LIST_STORE_F64;
    if (src->stg != want || dst->stg != rawStg || dst->count != from ||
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
    /* The window a rerun reads its argument from. */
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
        JitResult r = ((Fn1)(uintptr_t)entry)(a0);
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
    if (!p->flat || p->nargs != 1) return from;
    ObjFunction *fn = p->fn;
    if (fn->jitArgBase != 1) return from;
    SlotKind pk = (SlotKind)fn->jitParamKind[0];
    SlotKind rk = (SlotKind)p->returnKind;
    if (pk != SLOT_INT && pk != SLOT_FLOAT) return from;
    if (rk != SLOT_INT && rk != SLOT_FLOAT && rk != SLOT_BOOL) return from;
    void *entry = p->entry;
    uint32_t mv = p->moduleVersion;
    /* The result storage that takes this kind as it is, if any. */
    uint8_t rawStg = rk == SLOT_INT   ? (uint8_t)LIST_STORE_I64
                   : rk == SLOT_FLOAT ? (uint8_t)LIST_STORE_F64
                                      : (uint8_t)LIST_STORE_U8;
    /* Before the window is built: this allocates, and so may collect. */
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
        /* Re-read every time: the callee may push onto, box, or shrink the
         * very list being mapped, and the loop bound above is live for the
         * same reason. */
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
        /* The cell's tag was written once, above the loop; only the payload
         * changes -- an int's value or a double's bits, which is also what
         * the compiled body takes in its argument register (jitArgIn). */
        base[1].as.integer = a0;
        int frameBase = vm.frameCount;
        JitResult r = ((Fn1)(uintptr_t)entry)(a0);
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
        /* Into the result at whichever width it has, without jaiListPut's
         * four-way switch: boxed is what jaiListNew made, and the one unboxed
         * storage this kind fits is the only other that takes it as it is. */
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

/* See vm.h. The same run for list.filter: a flat callee that takes an int or
 * a float and returns a bool, every per-callee check and the stack window
 * hoisted out of the loop, and the element itself appended when the verdict is
 * true -- through jaiListPush, which is what listFilter's own loop calls, so
 * the result is built the same way (and given the same storage) as before.
 * Anything else stops the run; a call that comes back with a non-zero verdict
 * is finished as jaiCallPreparedFn1 finishes it and its answer checked as
 * callPredicate checks it. */
/* A filter call that came back with a non-zero verdict: finished as
 * jaiCallPreparedFn1 finishes it, its answer checked as callPredicate checks
 * it, and `item` kept on a true one. The rest goes back to the caller. */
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

/* The filter run through a kernel (jaiJitCompileMapKernel with a bool
 * result): every element whose verdict is true copied into the result in one
 * call, the result first given the source's own storage and room for every
 * element left, since it can keep no more than that. As for a map, the body
 * calls nothing, so neither list changes under it, and an element the kernel
 * stops on with a verdict is that element's call, finished as any bailed
 * call is. */
static int filterRunKernel(JaiPreparedFn1 *p, ObjList *src, int from,
                           ObjList *dst, bool *ok, Value *base,
                           SlotKind pk, bool *took) {
    *took = false;
    uint8_t want = pk == SLOT_INT ? (uint8_t)LIST_STORE_I64
                                  : (uint8_t)LIST_STORE_F64;
    if (src->stg != want || src->count - from < MAP_KERNEL_MIN ||
        p->fn->jitFunc != p->entry ||
        p->fn->module->version != p->moduleVersion ||
        !jaiJitMapKernelOn()) {
        return from;
    }
    uint8_t *kernel = mapKernelFor(p, base, (uint8_t)SLOT_BOOL);
    if (kernel == NULL) return from;
    /* May allocate, and so collect: the window is on the VM stack, the
     * source is the receiver and the result is rooted by listFilter. */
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
        /* The room for every element is a guess at the top: a filter that
         * kept a few of a million would hold 8 MB for each result it
         * returned, and the collector would count every byte of it. A
         * shrink allocates nothing, so it cannot collect. */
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
    if (!p->flat || p->nargs != 1 ||
        p->returnKind != (uint8_t)SLOT_BOOL) {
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
        /* An int's payload, or a double's bits: what the compiled body
         * takes in its argument register either way (jitArgIn). */
        memcpy(&a0, &item.as, sizeof a0);
        base[1].as.integer = a0;
        int frameBase = vm.frameCount;
        JitResult r = ((Fn1)(uintptr_t)entry)(a0);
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

#else

uint8_t *jaiJitCompileMapKernel(ObjClosure *closure, Value *slotBase,
                                uint8_t kind) {
    (void)closure; (void)slotBase; (void)kind; return NULL;
}
bool jaiJitMapKernelOn(void) { return false; }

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
