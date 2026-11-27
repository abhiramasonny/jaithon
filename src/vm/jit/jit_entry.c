/* jit_entry.c -- the interpreter's doors into compiled code: argument marshalling,
 * result unpacking, and the flat one-argument call paths. */
#include "vm/jit/jit.h"

/* For jaiJitFieldReadFor: which builtins are one load from their receiver. */
#include "vm/jit/jit_field_read.h"
/* For jaiBuiltinMethod: resolving `xs.len()` to a native needs the runtime's name table. */
/* For jaiOpBranchOperandAt: says which opcodes carry a branch target. */
#include "vm/vm.h"
#include "vm/gc.h"

#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <string.h>
#include "vm/jit/jit_internal.h"
#include "vm/jit/jit_marshal_internal.h"

#if (defined(__aarch64__) || defined(__arm64__))

/* ------------------------------------------------------------------ */
/* Entry from the interpreter                                          */
/* ------------------------------------------------------------------ */

/* The callee this body's walk stopped at has a compiled form now. Compile the
 * body again, from nothing: the retried compile shares no state with the
 * truncated one -- jaiJitCompileFunc reseeds the model from this call's live
 * arguments exactly as the first compile did -- so the form it produces is
 * correct on its own terms or it is not produced.
 *
 * Out of line and called only from behind a NULL test, because this sits on the
 * path of every interpreted call into every compiled body.
 *
 * The old form is put back whenever the retry does not succeed, and that is not
 * a nicety: five of twenty retries on `check lib/std` fail outright, and
 * without the restore those bodies fall from partly-compiled to entirely
 * interpreted -- strictly worse than the truncated form they had. It is cheap
 * because a failed compile writes NOTHING to the function: every fn->jit* store
 * in compileFuncOnce is in its success tail, past the last `return false`, so
 * the only field to undo is the jitFunc pointer this cleared itself. The rest
 * is saved and restored anyway, so that stays true of whatever the tail writes
 * next.
 *
 * Guarantees fn->jitFunc is not NULL on return. */
static JAI_NOINLINE void jitRecompileBlocked(ObjClosure *closure,
                                             ObjFunction *fn, Value *slotBase) {
    ObjFunction *blocker = fn->jitBlockedOn;
    /* Still cold. Ask again next call -- that is the whole point, the callee
     * has not reached its own threshold yet. */
    if (blocker->jitFunc == NULL) return;

    uint8_t *old       = fn->jitFunc;
    uint8_t  oldArgC   = fn->jitArgCount;
    uint8_t  oldArgB   = fn->jitArgBase;
    uint8_t  oldRet    = fn->jitReturnKind;
    bool     oldRetK   = fn->jitReturnKnown;
    uint32_t oldRetS   = fn->jitReturnShape;
    bool     oldNoWr   = fn->jitFuncNoWrite;
    uint32_t oldVer    = fn->jitFuncModuleVersion;
    uint8_t  oldKind[8];
    uint32_t oldShape[8];
    memcpy(oldKind,  fn->jitParamKind,  sizeof oldKind);
    memcpy(oldShape, fn->jitParamShape, sizeof oldShape);

    /* jitFunc NULL for the duration, which is also what stops anything
     * reentering this body's compiled form while it has none; jitBlockedOn is
     * deliberately LEFT SET, because it is the only thing marking `blocker`
     * for a collector that may run inside the compile. The success tail
     * overwrites it with whatever stops the new walk, after the last
     * allocation, so the comparison below still reads the old value here. */
    fn->jitRecompiles++;
    fn->jitFunc = NULL;
    if (jaiJitCompileFunc(closure, slotBase)) {
        fn->jitFuncModuleVersion = fn->module->version;
        if (getenv("JAI_JIT_WHY")) {
            fprintf(stderr, "[jit] recompiled %s: `%s` has compiled since\n",
                    jitFnLabel(fn),
                    blocker->name ? blocker->name->chars : "<anon>");
        }
        /* One retry per (caller, callee) PAIR. The fresh walk has recorded
         * whatever stops it NOW, which is usually a different callee and is
         * where the second retry's win comes from; the same callee again is
         * not a new pair and asking twice would be a loop.
         *
         * Deliberately NOT gated on the new form having walked further. That
         * was built and measured and it is worse -- 308.35M against 300.22M --
         * because a bytecode offset is not a quality proxy: `_scan_token`'s
         * new stop offset is LOWER and its interpreted work falls from
         * 6,990,397 to 2,527. */
        if (fn->jitBlockedOn == blocker ||
            fn->jitRecompiles >= JAI_JIT_RECOMPILES) {
            fn->jitBlockedOn = NULL;
        }
        return;
    }

    /* A compile that failed on this callee fails again on it, so the pair is
     * spent whether or not it produced anything. */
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

/* ---- A parameter several classes pass through -----------------------------
 *
 * `fn weighted(s: Shape, k: float) -> float { return s.area() * k }` compiles
 * on the call that crosses the threshold, specialised to the class THAT call
 * passed -- and every later call passing another class is declined at entry
 * and runs interpreted, whole. Measured on a probe walking twelve shapes of
 * three classes: two calls in three interpreted, 156 cycles a call.
 *
 * Nothing about a parameter of instance kind needs the class except the field
 * reads and calls in the body, and a call can dispatch through its site's
 * cache instead (emitInvokePic1). So when a form keeps declining because a
 * parameter holds another class, the body is compiled again with that
 * parameter unpinned -- jitArgIn then asks only for an instance -- and the
 * old form is restored if the new one will not compile (a field read off the
 * parameter, say, which an unpinned receiver cannot do). Once per function.
 * The receiver of a method is never unpinned: everything it touches is laid
 * out by its class. JAITHON_JIT_POLY_PARAM=0 keeps every parameter pinned. */
#define POLY_PARAM_DECLINES 32
#define POLY_PARAM_FNS      64

typedef struct {
    const ObjFunction *fn;   /* identity: what to compare a call against */
    uint32_t           mask;      /* parameters to bind unpinned */
    uint16_t           declines;
    bool               tried;     /* the recompile has been attempted */
} PolyParamFn;

static PolyParamFn sPolyFns[POLY_PARAM_FNS];
static unsigned    sPolyNext;

static bool polyParamOn(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("JAITHON_JIT_POLY_PARAM");
        on = (v != NULL && v[0] == '0') ? 0 : 1;
    }
    return on != 0;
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

/* Argument `i` was declined; if it was an instance of the wrong class at a
 * pinned instance parameter often enough, compile again with it unpinned. */
static JAI_NOINLINE void polyParamDecline(ObjClosure *closure, ObjFunction *fn,
                                         unsigned i, Value *slotBase) {
    if (!polyParamOn()) return;
    unsigned slot = fn->jitArgBase + i;
    if (slot < 1 || slot >= 32) return;
    SlotKind k = (SlotKind)fn->jitParamKind[i];
    if (k != SLOT_INST) return;   /* a nullable one keeps its narrower arms */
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

    /* The same save/compile/restore jitRecompileBlocked makes. */
    uint8_t *old       = fn->jitFunc;
    uint8_t  oldArgC   = fn->jitArgCount;
    uint8_t  oldArgB   = fn->jitArgBase;
    uint8_t  oldRet    = fn->jitReturnKind;
    bool     oldRetK   = fn->jitReturnKnown;
    uint32_t oldRetS   = fn->jitReturnShape;
    bool     oldNoWr   = fn->jitFuncNoWrite;
    uint32_t oldVer    = fn->jitFuncModuleVersion;
    ObjFunction *oldBlk = fn->jitBlockedOn;
    uint8_t  oldKind[8];
    uint32_t oldShape[8];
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

/* JAITHON_JIT_LEAN_ENTRY=0 sends every entry through jitEnterFuncFull, as
 * before. Read once by jaiJitStartSampling, which runs before anything can
 * compile; until then nothing has a compiled form to enter. */
bool gJitLeanEntry;

void jitLeanEntryInit(void) {
    const char *v = getenv("JAITHON_JIT_LEAN_ENTRY");
    gJitLeanEntry = !(v != NULL && v[0] == '0');
}

/* The entry every interpreted call into a compiled body takes, for the
 * commonest shape -- up to four arguments, not due a recompile -- in a frame
 * that keeps only `fn` and `slotBase` across the call. jitEnterFuncFull holds
 * eight argument values and every slow path in one function, and clang saved
 * all twelve callee-saved registers on entry to it whatever the shape: 24
 * memory operations per crossing, on top of callClosure's own 24, for a body
 * that is often under twenty instructions. Anything unusual -- a body due a
 * recompile, more arguments, an argument that does not fit -- goes to
 * jitEnterFuncFull, which redoes the same checks from the top and owns every
 * decline. The checks here are side-effect free, so redoing them changes
 * nothing. */
JaiJitOutcome jaiJitEnterFunc(ObjClosure *closure, Value *slotBase) {
    ObjFunction *fn = closure->fn;
    /* A body blocked on a callee that is still cold is entered as it is --
     * jitRecompileBlocked would only look and return -- and that is the
     * steady state of a partly compiled hot body whose callee never
     * compiles, so it is worth not leaving this frame for. */
    if (!gJitLeanEntry || fn->jitArgCount > 4 ||
        (fn->jitBlockedOn != NULL && fn->jitBlockedOn->jitFunc != NULL))
        return jitEnterFuncFull(closure, slotBase);
    if (fn->jitFunc == NULL) return JAI_JIT_DECLINED;
    if (fn->module == NULL ||
        fn->module->version != fn->jitFuncModuleVersion) {
        /* Retired, as in jitEnterFuncFull: nothing will retry this form, so
         * it has no business keeping a blocking callee alive. */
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
    /* Every arm passes four: the body reads the ones it declared and the rest
     * are dead argument registers, so one call site serves all five arities
     * (AAPCS64 leaves x0-x7 the caller's either way). */
    JitResult r = ((Fn4)(uintptr_t)fn->jitFunc)(a0, a1, a2, a3);
    return jitResultOut(fn, r, slotBase);
}

static JAI_NOINLINE JaiJitOutcome jitEnterFuncFull(ObjClosure *closure,
                                                   Value *slotBase) {
    ObjFunction *fn = closure->fn;
    if (fn->jitFunc == NULL) return JAI_JIT_DECLINED;

    /* One load, and NULL for every body that compiled whole -- and for every
     * body at all once JAITHON_JIT_RECOMPILE=0 stops it being recorded. Both
     * the version test and the budget live inside the cold branch so this
     * stays the only thing the common path pays. */
    if (JAI_UNLIKELY(fn->jitBlockedOn != NULL)) {
        if (fn->module == NULL ||
            fn->module->version != fn->jitFuncModuleVersion) {
            /* This form is retired; rebuilding it is a different mechanism's
             * job and this one has no business holding the callee alive for a
             * retry that will never happen. */
            fn->jitBlockedOn = NULL;
            return JAI_JIT_DECLINED;
        }
        jitRecompileBlocked(closure, fn, slotBase);
    }

    /* Compiled code reads the global naming this function exactly once, at compile time, then calls it
     * directly. Rebinding the name must invalidate that; the module's version counter moves on every global mutation, so one comparison covers it -- conservative (any global write in the module retires the form), which is the safe direction. */
    if (fn->module == NULL || fn->module->version != fn->jitFuncModuleVersion) {
        return JAI_JIT_DECLINED;
    }

    unsigned arity = fn->jitArgCount;
    int64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
    /* Unrolled rather than a loop over `int64_t a[JIT_MAX_ARITY]` -- measured, not tidiness: an array of
     * int64 makes clang add a stack-protector prologue/epilogue and sends every argument out to the frame and back on its way to the register the call reads it from. This function sits on the path of every interpreted call into a compiled body, so both costs are paid per call. */
    if (arity > JIT_MAX_ARITY) return JAI_JIT_DECLINED;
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

    /* Declined at entry. Always DECLINED -- this call runs interpreted
     * whatever happens next -- but an argument of the wrong class may earn
     * the NEXT call a form that takes it. */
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

/* See vm.h. Everything jaiCallValue1 and jaiJitEnterFunc do for one argument,
 * in one frame: the checks are unchanged and in the same order, but the
 * callee-saved prologue, the argument's round trip through the caller's frame
 * and the second `bl` are gone. Higher-order builtins drive this once per
 * element, so all of that was per-element cost.
 *
 * Only jitArgCount 1 is taken, plus a trailing SLOT_CLOSURE for a callee that
 * reads an upvalue -- that is not a slot, it is the closure itself, so a
 * capturing lambda still gets the flat path. Anything else declines and
 * jaiCallValue1 handles it exactly as before. */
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

    /* Same guard jaiJitEnterFunc makes: compiled code read this module's
     * globals once, at compile time. */
    if (JAI_UNLIKELY(fn->module == NULL ||
                     fn->module->version != fn->jitFuncModuleVersion)) {
        return jaiCallValue1(callee, arg, out);
    }

    if (JAI_UNLIKELY(vm.stack == NULL ||
                     vm.stackTop + 3 > vm.stack + JAI_STACK_MAX)) {
        return jaiCallValue1(callee, arg, out);
    }

    /* The two cells are what keeps the closure and the argument reachable
     * while the compiled body runs, exactly as in jaiCallValue1: a compiled
     * body may allocate and a collection scans the VM stack. */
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
    /* Refused mid-flight (a bail retires the form), so re-run it interpreted.
     * Reading the callee and the argument back out of the two cells rather
     * than off the parameters is what keeps them dead across the `blr`: with
     * four live registers fewer, the callee-saved set this function has to
     * spill on every element drops from six pairs to two. */
    return callFn1Rerun(base, out);
}

/* See vm.h. The same tests jaiCallFn1 makes, in the same order, up to the
 * point where the answer stops depending on the callee alone. */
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
    /* jitResultOut has to be able to answer for whatever comes back; a kind it
     * would decline is not worth preparing, since every element would fall
     * through to jaiCallFn1 anyway. */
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
    /* Fixed for the life of the VM: the stack is one allocation made at start
     * up and freed at teardown, so the room test is a compare against a
     * constant rather than two loads and an add. */
    prepared->limit         = vm.stack + JAI_STACK_MAX - 3;
    prepared->moduleVersion = fn->module->version;
    prepared->nargs         = (uint8_t)nargs;
    prepared->returnKind    = fn->jitReturnKind;
    prepared->intArg        = (SlotKind)fn->jitParamKind[0] == SLOT_INT &&
                              fn->jitArgBase == 1;
    prepared->flat          = true;
}

/* This element the long way, and then another attempt to prepare. Two
 * different states arrive here and both want the same treatment: the callee
 * has not compiled YET (the ordinary state for the first sixty-four elements,
 * since that is when the tier first looks at it), or the form prepared against
 * has been retired under the loop. Out of line so the flat path's prologue
 * stays as small as the body it is calling. */
static JAI_NOINLINE bool preparedFn1Slow(JaiPreparedFn1 *p, Value arg,
                                         Value *out) {
    Value callee = p->callee;
    bool ok = jaiCallFn1(callee, arg, out);
    jaiPrepareFn1(callee, p);
    return ok;
}

bool jaiCallPreparedFn1(JaiPreparedFn1 *p, Value arg, Value *out) {
    ObjFunction *fn = p->fn;
    /* The whole of the staleness check. `entry` is never NULL in a prepared
     * struct, so a body that bailed -- jitResultOut sets jitFunc to NULL -- is
     * caught by the same compare as a body recompiled under it. */
    if (JAI_UNLIKELY(!p->flat || fn->jitFunc != p->entry ||
                     fn->module->version != p->moduleVersion)) {
        return preparedFn1Slow(p, arg, out);
    }
    Value *base = vm.stackTop;
    if (JAI_UNLIKELY(base > p->limit)) {
        return jaiCallFn1(p->callee, arg, out);
    }

    /* The two cells that keep the closure and the argument reachable while the
     * compiled body runs; see jaiCallFn1, whose window this is. */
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

    /* An int result needs no store into the window and no read back out of it:
     * nothing between here and the caller's use of it can collect, and an int
     * is not a root in any case. Every other kind goes the long way, which is
     * where the tag and the bail verdicts are decided. */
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
