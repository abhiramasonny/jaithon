// The interpreter's doors into compiled code: argument marshalling, result unpacking, and the flat one-argument call paths.
#include "vm/jit/jit.h"

#include "vm/jit/jit_field_read.h"
#include "vm/vm.h"
#include "vm/gc.h"

#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <string.h>
#include "vm/jit/jit_internal.h"
#include "vm/jit/jit_marshal_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

static JAI_NOINLINE void jitRecompileBlocked(ObjClosure *closure,
                                             ObjFunction *fn, Value *slotBase) {
    ObjFunction *blocker = fn->jitBlockedOn;
    if (blocker->jitFunc == NULL) return;

    uint8_t *old       = fn->jitFunc;
    uint8_t  oldArgC   = fn->jitArgCount;
    uint8_t  oldArgB   = fn->jitArgBase;
    uint8_t  oldRet    = fn->jitReturnKind;
    bool     oldRetK   = fn->jitReturnKnown;
    uint32_t oldRetS   = fn->jitReturnShape;
    bool     oldNoWr   = fn->jitFuncNoWrite;
    uint32_t oldVer    = fn->jitFuncModuleVersion;
    uint8_t  oldKind[JIT_MAX_PARAMS];
    uint32_t oldShape[JIT_MAX_PARAMS];
    memcpy(oldKind,  fn->jitParamKind,  sizeof oldKind);
    memcpy(oldShape, fn->jitParamShape, sizeof oldShape);

    fn->jitRecompiles++;
    fn->jitFunc = NULL;
    if (jaiJitCompileFunc(closure, slotBase)) {
        fn->jitFuncModuleVersion = fn->module->version;
        if (getenv("JAI_JIT_WHY")) {
            fprintf(stderr, "[jit] recompiled %s: `%s` has compiled since\n",
                    jitFnLabel(fn),
                    blocker->name ? blocker->name->chars : "<anon>");
        }
        if (fn->jitBlockedOn == blocker ||
            fn->jitRecompiles >= JAI_JIT_RECOMPILES) {
            jaiGCBarrierRef(fn->jitBlockedOn);
            fn->jitBlockedOn = NULL;
        }
        return;
    }

    jaiGCBarrierRef(fn->jitBlockedOn);

    fn->jitBlockedOn         = NULL;
    fn->jitFunc              = old;
    fn->jitArgCount          = oldArgC;
    fn->jitArgBase           = oldArgB;
    fn->jitReturnKind        = oldRet;
    fn->jitReturnKnown       = oldRetK;
    fn->jitReturnShape       = oldRetS;
    fn->jitFuncNoWrite       = oldNoWr;
    fn->jitFuncModuleVersion = oldVer;
    memcpy(fn->jitParamKind,  oldKind,  sizeof oldKind);
    memcpy(fn->jitParamShape, oldShape, sizeof oldShape);
    if (getenv("JAI_JIT_WHY")) {
        fprintf(stderr, "[jit] recompile of %s failed -- old form restored\n",
                jitFnLabel(fn));
    }
}

#define POLY_PARAM_DECLINES 32
#define POLY_PARAM_FNS      64

typedef struct {
    const ObjFunction *fn;
    uint32_t           mask;
    uint16_t           declines;
    bool               tried;
} PolyParamFn;

static _Thread_local PolyParamFn sPolyFns[POLY_PARAM_FNS];
static _Thread_local unsigned    sPolyNext;

static bool polyParamOn(void) {
    return true;
}

static PolyParamFn *polyFind(const ObjFunction *fn) {
    for (unsigned i = 0; i < POLY_PARAM_FNS; i++) {
        if (sPolyFns[i].fn == fn) return &sPolyFns[i];
    }
    return NULL;
}

uint32_t jitPolyParamMask(const ObjFunction *fn) {
    if (!polyParamOn()) return 0;
    const PolyParamFn *p = polyFind(fn);
    return p != NULL ? p->mask : 0;
}

static JAI_NOINLINE void polyParamDecline(ObjClosure *closure, ObjFunction *fn,
                                         unsigned i, Value *slotBase) {
    if (!polyParamOn()) return;
    unsigned slot = fn->jitArgBase + i;
    if (slot < 1 || slot >= 32) return;
    SlotKind k = (SlotKind)fn->jitParamKind[i];
    if (k != SLOT_INST) return;
    if (fn->jitParamShape[i] == 0) return;
    Value v = slotBase[slot];
    if (!IS_INSTANCE(v)) return;
    PolyParamFn *p = polyFind(fn);
    if (p == NULL) {
        p = &sPolyFns[sPolyNext++ % POLY_PARAM_FNS];
        p->fn = fn;
        p->mask = 0;
        p->declines = 0;
        p->tried = false;
    }
    if (p->tried) return;
    if (++p->declines < POLY_PARAM_DECLINES) return;
    p->tried = true;

    uint8_t *old       = fn->jitFunc;
    uint8_t  oldArgC   = fn->jitArgCount;
    uint8_t  oldArgB   = fn->jitArgBase;
    uint8_t  oldRet    = fn->jitReturnKind;
    bool     oldRetK   = fn->jitReturnKnown;
    uint32_t oldRetS   = fn->jitReturnShape;
    bool     oldNoWr   = fn->jitFuncNoWrite;
    uint32_t oldVer    = fn->jitFuncModuleVersion;
    ObjFunction *oldBlk = fn->jitBlockedOn;
    uint8_t  oldKind[JIT_MAX_PARAMS];
    uint32_t oldShape[JIT_MAX_PARAMS];
    memcpy(oldKind,  fn->jitParamKind,  sizeof oldKind);
    memcpy(oldShape, fn->jitParamShape, sizeof oldShape);

    p->mask |= 1u << slot;
    fn->jitFunc = NULL;
    if (jaiJitCompileFunc(closure, slotBase)) {
        fn->jitFuncModuleVersion = fn->module->version;
        if (getenv("JAI_JIT_WHY")) {
            fprintf(stderr, "[jit] recompiled %s with parameter %u unpinned\n",
                    jitFnLabel(fn), slot);
        }
        return;
    }
    p->mask &= ~(1u << slot);
    fn->jitFunc              = old;
    fn->jitArgCount          = oldArgC;
    fn->jitArgBase           = oldArgB;
    fn->jitReturnKind        = oldRet;
    fn->jitReturnKnown       = oldRetK;
    fn->jitReturnShape       = oldRetS;
    fn->jitFuncNoWrite       = oldNoWr;
    fn->jitFuncModuleVersion = oldVer;
    jaiGCBarrierRef(fn->jitBlockedOn);
    fn->jitBlockedOn         = oldBlk;
    memcpy(fn->jitParamKind,  oldKind,  sizeof oldKind);
    memcpy(fn->jitParamShape, oldShape, sizeof oldShape);
    if (getenv("JAI_JIT_WHY")) {
        fprintf(stderr, "[jit] %s would not compile with parameter %u "
                "unpinned -- old form kept\n", jitFnLabel(fn), slot);
    }
}

static JAI_NOINLINE JaiJitOutcome jitEnterFuncFull(ObjClosure *closure,
                                                   Value *slotBase);

bool gJitLeanEntry;

void jitLeanEntryInit(void) {
    const char *v = getenv("JAITHON_JIT_LEAN_ENTRY");
    bool lean = !(v != NULL && v[0] == '0');
    if (gJitLeanEntry != lean) gJitLeanEntry = lean;
}

JaiJitOutcome jaiJitEnterFunc(ObjClosure *closure, Value *slotBase) {
    ObjFunction *fn = closure->fn;
    if (!gJitLeanEntry || fn->jitArgCount > 4 ||
        (fn->jitBlockedOn != NULL && fn->jitBlockedOn->jitFunc != NULL))
        return jitEnterFuncFull(closure, slotBase);
    if (fn->jitFunc == NULL) return JAI_JIT_DECLINED;
    if (fn->module == NULL ||
        fn->module->version != fn->jitFuncModuleVersion) {
        jaiGCBarrierRef(fn->jitBlockedOn);
        fn->jitBlockedOn = NULL;
        return JAI_JIT_DECLINED;
    }
    int64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    unsigned arity = fn->jitArgCount;
    if (arity > 0 && !jitArgIn(closure, slotBase, 0, &a0))
        return jitEnterFuncFull(closure, slotBase);
    if (arity > 1 && !jitArgIn(closure, slotBase, 1, &a1))
        return jitEnterFuncFull(closure, slotBase);
    if (arity > 2 && !jitArgIn(closure, slotBase, 2, &a2))
        return jitEnterFuncFull(closure, slotBase);
    if (arity > 3 && !jitArgIn(closure, slotBase, 3, &a3))
        return jitEnterFuncFull(closure, slotBase);
    JitResult r = ((Fn4)(uintptr_t)fn->jitFunc)(a0, a1, a2, a3);
    return jitResultOut(fn, r, slotBase);
}

static JAI_NOINLINE JaiJitOutcome jitEnterWide(ObjClosure *closure,
                                               ObjFunction *fn,
                                               Value *slotBase) {
    unsigned arity = fn->jitArgCount;
    if (arity > JIT_MAX_PARAMS) return JAI_JIT_DECLINED;
    int64_t a[JIT_MAX_PARAMS] = {0};
    for (unsigned i = 0; i < arity; i++) {
        if (!jitArgIn(closure, slotBase, i, &a[i])) {
            polyParamDecline(closure, fn, i, slotBase);
            return JAI_JIT_DECLINED;
        }
    }
    JitResult r = ((FnWide)(uintptr_t)fn->jitFunc)(
        a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7],
        a[8], a[9], a[10], a[11], a[12], a[13], a[14], a[15]);
    return jitResultOut(fn, r, slotBase);
}

static JAI_NOINLINE JaiJitOutcome jitEnterFuncFull(ObjClosure *closure,
                                                   Value *slotBase) {
    ObjFunction *fn = closure->fn;
    if (fn->jitFunc == NULL) return JAI_JIT_DECLINED;

    if (JAI_UNLIKELY(fn->jitBlockedOn != NULL)) {
        if (fn->module == NULL ||
            fn->module->version != fn->jitFuncModuleVersion) {
            jaiGCBarrierRef(fn->jitBlockedOn);
            fn->jitBlockedOn = NULL;
            return JAI_JIT_DECLINED;
        }
        jitRecompileBlocked(closure, fn, slotBase);
    }

    if (fn->module == NULL || fn->module->version != fn->jitFuncModuleVersion) {
        return JAI_JIT_DECLINED;
    }

    unsigned arity = fn->jitArgCount;
    int64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
    if (arity > JIT_MAX_ARITY) return jitEnterWide(closure, fn, slotBase);
    if (arity > 0 && !jitArgIn(closure, slotBase, 0, &a0)) goto declined0;
    if (arity > 1 && !jitArgIn(closure, slotBase, 1, &a1)) goto declined1;
    if (arity > 2 && !jitArgIn(closure, slotBase, 2, &a2)) goto declined2;
    if (arity > 3 && !jitArgIn(closure, slotBase, 3, &a3)) goto declined3;
    if (arity > 4 && !jitArgIn(closure, slotBase, 4, &a4)) goto declined4;
    if (arity > 5 && !jitArgIn(closure, slotBase, 5, &a5)) goto declined5;
    if (arity > 6 && !jitArgIn(closure, slotBase, 6, &a6)) goto declined6;
    if (arity > 7 && !jitArgIn(closure, slotBase, 7, &a7)) goto declined7;

    JitResult r;
    switch (arity) {
    case 0: r = ((Fn0)(uintptr_t)fn->jitFunc)(); break;
    case 1: r = ((Fn1)(uintptr_t)fn->jitFunc)(a0); break;
    case 2: r = ((Fn2)(uintptr_t)fn->jitFunc)(a0, a1); break;
    case 3: r = ((Fn3)(uintptr_t)fn->jitFunc)(a0, a1, a2); break;
    case 4: r = ((Fn4)(uintptr_t)fn->jitFunc)(a0, a1, a2, a3); break;
    case 5: r = ((Fn5)(uintptr_t)fn->jitFunc)(a0, a1, a2, a3, a4); break;
    case 6: r = ((Fn6)(uintptr_t)fn->jitFunc)(a0, a1, a2, a3, a4, a5); break;
    case 7: r = ((Fn7)(uintptr_t)fn->jitFunc)(a0, a1, a2, a3, a4, a5, a6); break;
    default: r = ((Fn8)(uintptr_t)fn->jitFunc)(a0, a1, a2, a3, a4, a5, a6, a7); break;
    }
    return jitResultOut(fn, r, slotBase);

    unsigned bad;
declined0: bad = 0; goto declined;
declined1: bad = 1; goto declined;
declined2: bad = 2; goto declined;
declined3: bad = 3; goto declined;
declined4: bad = 4; goto declined;
declined5: bad = 5; goto declined;
declined6: bad = 6; goto declined;
declined7: bad = 7; goto declined;
declined:
    polyParamDecline(closure, fn, bad, slotBase);
    return JAI_JIT_DECLINED;
}

JAI_NOINLINE bool callFn1Rerun(Value *base, Value *out) {
    Value callee = base[0], arg = base[1];
    vm.stackTop = base;
    return jaiCallValue1(callee, arg, out);
}

bool jaiCallFn1(Value callee, Value arg, Value *out) {
    if (JAI_UNLIKELY(!IS_CLOSURE(callee))) return jaiCallValue1(callee, arg, out);
    ObjClosure *closure = AS_CLOSURE(callee);
    ObjFunction *fn = closure->fn;
    if (JAI_UNLIKELY(fn->jitFunc == NULL || fn->arity != 1))
        return jaiCallValue1(callee, arg, out);

    unsigned nargs = fn->jitArgCount;
    if (JAI_UNLIKELY(nargs == 0 || nargs > 2))
        return jaiCallValue1(callee, arg, out);
    if (nargs == 2 && (SlotKind)fn->jitParamKind[1] != SLOT_CLOSURE)
        return jaiCallValue1(callee, arg, out);

    if (JAI_UNLIKELY(fn->module == NULL ||
                     fn->module->version != fn->jitFuncModuleVersion)) {
        return jaiCallValue1(callee, arg, out);
    }

    if (JAI_UNLIKELY(vm.stack == NULL ||
                     vm.stackTop + 3 > vm.stack + JAI_STACK_MAX)) {
        return jaiCallValue1(callee, arg, out);
    }

    Value *base = vm.stackTop;
    base[0] = callee;
    base[1] = arg;
    vm.stackTop = base + 2;

    int64_t a0 = 0;
    if (JAI_UNLIKELY(!jitArgIn(closure, base, 0, &a0))) {
        vm.stackTop = base;
        return jaiCallValue1(callee, arg, out);
    }

    int frameBase = vm.frameCount;
    JitResult r = nargs == 1
                      ? ((Fn1)(uintptr_t)fn->jitFunc)(a0)
                      : ((Fn2)(uintptr_t)fn->jitFunc)(a0,
                                                      (int64_t)(uintptr_t)closure);
    JaiJitOutcome outcome = jitResultOut(fn, r, base);
    if (JAI_LIKELY(outcome == JAI_JIT_DONE)) {
        *out = base[0];
        vm.stackTop = base;
        return true;
    }
    if (outcome == JAI_JIT_ERROR) {
        vm.stackTop = base;
        return false;
    }
    if (outcome == JAI_JIT_DEOPT) {
        return jaiFinishJitDeopt1(closure, base, frameBase, out);
    }
    return callFn1Rerun(base, out);
}

void jaiPrepareFn1(Value callee, JaiPreparedFn1 *prepared) {
    prepared->callee = callee;
    prepared->flat   = false;
    if (!IS_CLOSURE(callee)) return;
    ObjClosure *closure = AS_CLOSURE(callee);
    ObjFunction *fn = closure->fn;
    if (fn->jitFunc == NULL || fn->arity != 1) return;

    unsigned nargs = fn->jitArgCount;
    if (nargs == 0 || nargs > 2) return;
    if (nargs == 2 && (SlotKind)fn->jitParamKind[1] != SLOT_CLOSURE) return;
    if (fn->module == NULL) return;
    if (fn->module->version != fn->jitFuncModuleVersion) return;
    if (vm.stack == NULL) return;
    switch ((SlotKind)fn->jitReturnKind) {
    case SLOT_INT: case SLOT_FLOAT: case SLOT_INST: case SLOT_LIST:
    case SLOT_OBJ: case SLOT_BOOL: case SLOT_NULL: case SLOT_MAYBE_INST:
    case SLOT_MAYBE_OBJ:
        break;
    default:
        return;
    }

    prepared->closure       = closure;
    prepared->fn            = fn;
    prepared->entry         = fn->jitFunc;
    prepared->limit         = vm.stack + JAI_STACK_MAX - 3;
    prepared->moduleVersion = fn->module->version;
    prepared->nargs         = (uint8_t)nargs;
    prepared->returnKind    = fn->jitReturnKind;
    prepared->intArg        = (SlotKind)fn->jitParamKind[0] == SLOT_INT &&
                              fn->jitArgBase == 1;
    prepared->flat          = true;
}

static JAI_NOINLINE bool preparedFn1Slow(JaiPreparedFn1 *p, Value arg,
                                         Value *out) {
    Value callee = p->callee;
    bool ok = jaiCallFn1(callee, arg, out);
    jaiPrepareFn1(callee, p);
    return ok;
}

bool jaiCallPreparedFn1(JaiPreparedFn1 *p, Value arg, Value *out) {
    ObjFunction *fn = p->fn;
    if (JAI_UNLIKELY(!p->flat || fn->jitFunc != p->entry ||
                     fn->module->version != p->moduleVersion)) {
        return preparedFn1Slow(p, arg, out);
    }
    Value *base = vm.stackTop;
    if (JAI_UNLIKELY(base > p->limit)) {
        return jaiCallFn1(p->callee, arg, out);
    }

    base[0] = p->callee;
    base[1] = arg;
    vm.stackTop = base + 2;

    int64_t a0;
    if (JAI_LIKELY(p->intArg)) {
        if (JAI_UNLIKELY(!IS_INT(arg))) {
            vm.stackTop = base;
            return jaiCallFn1(p->callee, arg, out);
        }
        a0 = AS_INT(arg);
    } else if (JAI_UNLIKELY(!jitArgIn(p->closure, base, 0, &a0))) {
        vm.stackTop = base;
        return jaiCallFn1(p->callee, arg, out);
    }

    int frameBase = vm.frameCount;
    JitResult r =
        p->nargs == 1
            ? ((Fn1)(uintptr_t)p->entry)(a0)
            : ((Fn2)(uintptr_t)p->entry)(a0, (int64_t)(uintptr_t)p->closure);

    if (JAI_LIKELY(r.bailed == 0 && p->returnKind == (uint8_t)SLOT_INT)) {
        *out = INT_VAL(r.value);
        vm.stackTop = base;
        return true;
    }

    JaiJitOutcome outcome = jitResultOut(fn, r, base);
    if (JAI_LIKELY(outcome == JAI_JIT_DONE)) {
        *out = base[0];
        vm.stackTop = base;
        return true;
    }
    if (outcome == JAI_JIT_ERROR) {
        vm.stackTop = base;
        return false;
    }
    if (outcome == JAI_JIT_DEOPT) {
        return jaiFinishJitDeopt1(p->closure, base, frameBase, out);
    }
    return callFn1Rerun(base, out);
}

#else

bool gJitLeanEntry;
void jitLeanEntryInit(void) {}

JaiJitOutcome jaiJitEnterFunc(ObjClosure *closure, Value *slotBase) {
    (void)closure; (void)slotBase; return JAI_JIT_DECLINED;
}
bool jaiCallFn1(Value callee, Value arg, Value *out) {
    return jaiCallValue1(callee, arg, out);
}
void jaiPrepareFn1(Value callee, JaiPreparedFn1 *prepared) {
    prepared->callee = callee;
    prepared->flat   = false;
}
bool jaiCallPreparedFn1(JaiPreparedFn1 *prepared, Value arg, Value *out) {
    return jaiCallValue1(prepared->callee, arg, out);
}

#endif
