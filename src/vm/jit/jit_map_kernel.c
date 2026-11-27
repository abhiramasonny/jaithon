/* jit_map_kernel.c -- compiling a map or filter kernel: a one-argument body
 * compiled again with the loop moved inside it. */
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

#else

uint8_t *jaiJitCompileMapKernel(ObjClosure *closure, Value *slotBase,
                                uint8_t kind) {
    (void)closure; (void)slotBase; (void)kind; return NULL;
}
bool jaiJitMapKernelOn(void) { return false; }

#endif
